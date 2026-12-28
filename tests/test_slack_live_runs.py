"""Live-worker outcome tests. Process operations and the pipeline are mocked."""
import sqlite3
from contextlib import closing
from unittest.mock import Mock

import pytest

from app import _cancel_live_job
from core import live_worker
from slack_integration import live_runs
from slack_integration.config import Destination, Settings
from slack_integration.outbox import Outbox


@pytest.fixture
def tracked(tmp_path, monkeypatch):
    settings = Settings(active=True, outbox=tmp_path / "queue.sqlite3",
                        destinations={"alerts": Destination("C000000001"), "errors": Destination("C000000002")})
    monkeypatch.setattr(live_runs, "load_settings", lambda: settings)
    monkeypatch.setattr(live_runs, "_identity", lambda _pid: 33.0)
    monkeypatch.setattr(live_runs, "time", lambda: 10.0)
    return settings


def _events(settings):
    with closing(sqlite3.connect(settings.outbox)) as db:
        return db.execute("SELECT event FROM jobs ORDER BY rowid").fetchall()


def test_dashboard_and_worker_share_one_start_event(tracked, tmp_path):
    from slack_integration.messages import render

    run = live_runs.LiveRun.open(tmp_path, mode="live", period=("2018-03-01", "2021-04-01"), scale=20)
    live_runs.LiveRun.open(tmp_path, attempt=run.attempt)
    run.finish("finished")
    assert _events(tracked) == [("started",), ("finished",)]
    queue = Outbox(tracked.outbox)
    start = queue.claim(10)
    assert start.run_id == run.run_id
    details = render(start, tracked).message["blocks"][1]["text"]["text"]
    assert details.splitlines() == ["Input  Live Earth Engine",
                                    "Comparison dates  2018-03-01 to 2021-04-01", "Pixel size  20 m"]


def test_hard_stop_commits_before_terminate(tracked, tmp_path):
    run = live_runs.LiveRun.open(tmp_path)
    run.attach(183)
    process = Mock()
    process.poll.return_value = None

    def terminated():
        assert _events(tracked) == [("cancelled",)]
        process.poll.return_value = 1

    process.terminate.side_effect = terminated
    _cancel_live_job(process, run, "tile export")
    _cancel_live_job(process, run, "tile export")
    live_runs.reconcile(tracked, identity=lambda _pid: None)
    process.terminate.assert_called_once()
    assert _events(tracked) == [("cancelled",)]


@pytest.mark.parametrize(("error", "event", "code"), [(KeyboardInterrupt(), "cancelled", 130),
                                                     (RuntimeError("test"), "failed", 1)])
def test_worker_terminal_return_survives_reconciliation(tracked, tmp_path, monkeypatch, error, event, code):
    (tmp_path / "worker_settings.json").write_text('{"pipeline": {}, "past_date": "2021-01-01", "current_date": "2022-01-01"}')
    run = live_runs.LiveRun.open(tmp_path)
    monkeypatch.setattr(live_worker, "run_pipeline", Mock(side_effect=error))
    assert live_worker.main(tmp_path, run.attempt) == code
    live_runs.reconcile(tracked, identity=lambda _pid: None)
    assert _events(tracked) == [(event,)]


def test_external_kill_and_reused_pid_are_reconciled_once(tracked, tmp_path):
    run = live_runs.LiveRun.open(tmp_path)
    run.attach(183)
    live_runs.reconcile(tracked, identity=lambda _pid: 33.0)
    assert _events(tracked) == []
    live_runs.reconcile(tracked, identity=lambda _pid: 34.0)
    live_runs.reconcile(tracked, identity=lambda _pid: None)
    assert _events(tracked) == [("unexpected",)]


def test_kill_mid_transaction_leaves_no_partial_outcome(tracked, tmp_path, monkeypatch):
    run = live_runs.LiveRun.open(tmp_path)
    run.attach(183)
    insert = Outbox._insert

    def interrupted(db, *args, **kwargs):
        insert(db, *args, **kwargs)
        raise sqlite3.OperationalError("simulated interrupted commit")

    with monkeypatch.context() as patch:
        patch.setattr(Outbox, "_insert", staticmethod(interrupted))
        run.finish("cancelled", "tile export")
        assert _events(tracked) == []
    live_runs.reconcile(tracked, identity=lambda _pid: None)
    live_runs.reconcile(tracked, identity=lambda _pid: None)
    assert _events(tracked) == [("unexpected",)]


def test_missing_worker_start_uses_a_grace_period(tracked, tmp_path):
    live_runs.LiveRun.open(tmp_path)
    live_runs.reconcile(tracked, clock=lambda: 50, identity=lambda _pid: None)
    assert _events(tracked) == []
    live_runs.reconcile(tracked, clock=lambda: 140, identity=lambda _pid: None)
    assert _events(tracked) == [("unexpected",)]
