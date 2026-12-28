"""Wall-clock stage measurements, independent of model calculations."""
from __future__ import annotations

import json
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from threading import Event, Lock, Thread
from time import perf_counter

from atomic_io import atomic_path

_active = ContextVar("stage_recorder", default=None)


class StageRecorder:
    """Collect exclusive times so nested stages do not double count."""

    def __init__(self, callback=None):
        self.times = {}
        self.stack = []
        self.callback = callback
        self._failure = None
        self.details = []
        self.start = perf_counter()
        self.lock = Lock()
        self.stopped = Event()
        self.active_operations = Counter()

    @contextmanager
    def stage(self, name):
        if self.callback:
            self.callback(name)
        entry = [name, perf_counter(), 0.0]
        with self.lock:
            self.stack.append(entry)
        try:
            yield
        except BaseException as exc:
            if self._failure is None or self._failure[0] is not exc:
                self._failure = (exc, name)
            raise
        finally:
            elapsed = perf_counter() - entry[1]
            with self.lock:
                self.stack.pop()
                if self.stack:
                    self.stack[-1][2] += elapsed
                self.times[name] = self.times.get(name, 0.0) + elapsed - entry[2]
            print(f"STAGE {name}: {elapsed:.3f}s (inclusive)", flush=True)

    def failure_stage(self, exc):
        return self._failure[1] if self._failure and self._failure[0] is exc else None

    def detail(self, **values):
        with self.lock:
            self.details.append(values)
        print("DETAIL " + json.dumps(values), flush=True)

    @contextmanager
    def operation(self, name):
        with self.lock:
            self.active_operations[name] += 1
        try:
            yield
        finally:
            with self.lock:
                self.active_operations[name] -= 1
                if not self.active_operations[name]:
                    del self.active_operations[name]

    def _snapshot(self, directory, status):
        with self.lock:
            now = perf_counter()
            stack = [entry.copy() for entry in self.stack]
            times = self.times.copy()
            operations = sorted(self.active_operations)
            details = self.details.copy()
        for index, (name, started, child_seconds) in enumerate(stack):
            active_child = now - stack[index + 1][1] if index + 1 < len(stack) else 0
            times[name] = times.get(name, 0.0) + now - started - child_seconds - active_child
        total = sum(times.values())
        rows = [{"stage": key, "seconds": seconds, "share_percent": seconds / total * 100 if total else 0}
                for key, seconds in times.items()]
        payload = {"status": status, "current_stage": stack[-1][0] if stack else None,
                   "active_operations": operations, "elapsed_seconds": now - self.start,
                   "stages": rows, "details": details}
        with atomic_path(directory / "run_timings.json") as temporary:
            temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    @contextmanager
    def record(self, directory, heartbeat_seconds=15):
        directory.mkdir(parents=True, exist_ok=True)
        self._snapshot(directory, "running")

        def heartbeat():
            while not self.stopped.wait(heartbeat_seconds):
                progress = self._snapshot(directory, "running")
                print(f"HEARTBEAT {progress['elapsed_seconds']:.1f}s {progress['current_stage']}"
                      f" {', '.join(progress['active_operations'])}", flush=True)

        worker = Thread(target=heartbeat, daemon=True, name="pipeline-heartbeat")
        worker.start()
        token = _active.set(self)
        status = "failed"
        try:
            yield
            status = "complete"
        finally:
            _active.reset(token)
            self.stopped.set()
            worker.join()
            self._snapshot(directory, status)
            self.write(directory)

    def write(self, directory):
        total = sum(self.times.values())
        rows = [{"stage": k, "seconds": v, "share_percent": v / total * 100 if total else 0}
                for k, v in self.times.items()]
        (directory / "stage_timings.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print("Stage timing table (exclusive seconds)", flush=True)
        for row in rows:
            print(f"{row['stage']:35} {row['seconds']:9.3f}s {row['share_percent']:6.2f}%", flush=True)
        print(f"TOTAL {total:.3f}s", flush=True)


def active_recorder():
    return _active.get()


def record_detail(**values):
    recorder = active_recorder()
    if recorder is not None:
        recorder.detail(**values)


@contextmanager
def observe(name):
    recorder = active_recorder()
    if recorder is None:
        yield
    else:
        with recorder.operation(name):
            yield


@contextmanager
def measure(name):
    recorder = _active.get()
    if recorder is None:
        yield
    else:
        with recorder.stage(name):
            yield


def timed(name):
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            with measure(name):
                return function(*args, **kwargs)
        return wrapped
    return decorate
