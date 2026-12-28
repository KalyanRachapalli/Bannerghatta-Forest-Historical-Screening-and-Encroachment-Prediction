"""A local, durable outbox. Queue operations never use the network."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from .secrets import protected

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY, run_id TEXT NOT NULL, event TEXT NOT NULL,
    purpose TEXT NOT NULL, payload TEXT NOT NULL, created REAL NOT NULL,
    due REAL NOT NULL, state TEXT NOT NULL DEFAULT 'pending',
    attempts INTEGER NOT NULL DEFAULT 0, receipt TEXT, error TEXT
);
CREATE TABLE IF NOT EXISTS threads (
    run_id TEXT NOT NULL, channel TEXT NOT NULL, ts TEXT NOT NULL,
    PRIMARY KEY (run_id, channel)
);
CREATE TABLE IF NOT EXISTS live_runs (
    attempt TEXT PRIMARY KEY, payload TEXT NOT NULL, created REAL NOT NULL,
    pid INTEGER, born REAL, terminal TEXT
);
CREATE INDEX IF NOT EXISTS pending_due ON jobs(state, due);
"""
LEASE_SECONDS = 300
# Waits between attempts: quick at first, then hourly, for about a day in total.
RETRY_DELAYS = (30, 60, 300, 900, 1800) + (3600,) * 23
MAX_ATTEMPTS = len(RETRY_DELAYS) + 1


@dataclass(frozen=True)
class Job:
    id: str
    run_id: str
    event: str
    purpose: str
    payload: dict
    attempts: int
    receipt: dict | None


class Outbox:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db:
            db.executescript(_SCHEMA)

    def _connect(self):
        return sqlite3.connect(self.path, timeout=0.075)

    def enqueue(self, run_id, event, purpose, payload, *, now, due, dedupe_hours=24, force=False):
        with closing(self._connect()) as db, db:
            return self._insert(db, run_id, event, purpose, payload, now=now, due=due,
                                dedupe_hours=dedupe_hours, force=force)

    @staticmethod
    def _insert(db, run_id, event, purpose, payload, *, now, due, dedupe_hours=24, force=False):
        scope = f"{run_id}:{event}:{purpose}".encode()
        key = hashlib.sha256(scope).hexdigest()
        cursor = db.execute(
            """INSERT INTO jobs(id, run_id, event, purpose, payload, created, due)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET payload=excluded.payload, created=excluded.created,
            due=excluded.due, state='pending', attempts=0, receipt=NULL, error=NULL
            WHERE jobs.state NOT IN ('pending', 'sending')
            AND (? OR (jobs.state != 'uncertain' AND jobs.created <= ?))""",
            (key, run_id, event, purpose, protected(json.dumps(payload)), now, due,
             int(force), now - dedupe_hours * 3600),
        )
        return cursor.rowcount == 1

    def claim(self, now: float) -> Job | None:
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            # A crashed worker may have reached Slack before it lost its lease.
            db.execute("UPDATE jobs SET state='uncertain', error='expired lease' WHERE state='sending' AND due <= ?", (now,))
            row = db.execute(
                """SELECT id, run_id, event, purpose, payload, attempts, receipt
                FROM jobs AS pending WHERE state='pending' AND due <= ?
                AND NOT EXISTS (SELECT 1 FROM jobs AS active WHERE active.run_id=pending.run_id AND active.state='sending')
                AND (pending.event='started' OR NOT EXISTS (
                    SELECT 1 FROM jobs AS starter WHERE starter.run_id=pending.run_id
                    AND starter.event='started' AND starter.state='pending'))
                ORDER BY due, rowid LIMIT 1""", (now,),
            ).fetchone()
            if row is None:
                return None
            key, run_id, event, purpose, payload, attempts, receipt = row
            db.execute("UPDATE jobs SET state='sending', due=?, attempts=attempts+1 WHERE id=?", (now + LEASE_SECONDS, key))
            return Job(key, run_id, event, purpose, json.loads(payload), attempts + 1,
                       json.loads(receipt) if receipt else None)

    def run_directory(self, run_id: str) -> Path | None:
        with closing(self._connect()) as db:
            row = db.execute("SELECT payload FROM jobs WHERE run_id=? ORDER BY created DESC LIMIT 1",
                             (run_id,)).fetchone()
        return Path(json.loads(row[0])["directory"]) if row else None

    def thread(self, run_id: str, channel: str) -> str | None:
        with closing(self._connect()) as db:
            row = db.execute("SELECT ts FROM threads WHERE run_id=? AND channel=?", (run_id, channel)).fetchone()
            return row[0] if row else None

    def checkpoint(self, job: Job, receipt: dict, channel: str) -> None:
        with closing(self._connect()) as db, db:
            result = db.execute("UPDATE jobs SET receipt=? WHERE id=? AND state='sending' AND attempts=?",
                                (protected(json.dumps(receipt)), job.id, job.attempts))
            if result.rowcount and channel and receipt.get("thread_ts"):
                db.execute("INSERT OR IGNORE INTO threads VALUES (?, ?, ?)",
                           (job.run_id, channel, receipt["thread_ts"]))

    def finish(self, job: Job, state: str, *, due: float = 0, error: str | None = None) -> None:
        with closing(self._connect()) as db, db:
            db.execute("UPDATE jobs SET state=?, due=?, error=? WHERE id=? AND state='sending' AND attempts=?",
                       (state, due, protected(error) if error else error, job.id, job.attempts))
