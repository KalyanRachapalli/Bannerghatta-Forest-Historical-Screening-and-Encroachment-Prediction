"""Preview completed runs or deliver queued Slack notifications."""
from __future__ import annotations

import argparse
import logging
import sqlite3
from pathlib import Path
from time import monotonic, sleep

from .client import SlackClient
from .config import load_settings
from .delivery import dry_run, work_once
from .live_runs import reconcile
from .messages import ARCHIVE, EVENTS, FORECAST, LIVE, STAGES, render
from .notify import descriptor, enqueue, job_for
from .outbox import Outbox

LOG = logging.getLogger(__name__)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    manual = commands.add_parser("notify", help="Preview or queue a saved run.")
    manual.add_argument("directory", type=Path)
    manual.add_argument("--dry-run", action="store_true", help="Print the card and files without side effects.")
    manual.add_argument("--patrol-only", action="store_true")
    manual.add_argument("--event", choices=("finished", "patrol", *EVENTS), help="Preview one card type with --dry-run.")
    manual.add_argument("--stage", choices=sorted(STAGES), help="Set the stage in a terminal-card preview.")
    manual.add_argument("--force", action="store_true", help="Requeue a prior delivery outside normal deduplication.")
    locate = commands.add_parser("locate", help="Find a run directory from the Slack log reference. Local use only.")
    locate.add_argument("run_id")
    worker = commands.add_parser("worker", help="Deliver pending notifications from the local queue.")
    worker.add_argument("--once", action="store_true", help="Process at most one eligible job.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        settings = load_settings(preview=args.command == "locate" or (args.command == "notify" and args.dry_run))
        if args.command == "locate":
            directory = Outbox(settings.outbox).run_directory(args.run_id) if settings.outbox.is_file() else None
            if directory is None:
                parser.error("That log reference is absent from the local Slack queue.")
            print(directory)
            for name in ("worker.log", "worker_failure.json", "run_timings.json", "stage_timings.json"):
                if (directory / name).is_file():
                    print(f"  {name}")
            return 0
        if args.command == "notify":
            artifact = next((name for name in (FORECAST, ARCHIVE, LIVE) if (args.directory / name).is_file()), None)
            if artifact is None:
                parser.error("Choose a completed forecast or historical run directory.")
            if (args.event or args.stage) and not args.dry_run:
                parser.error("Event and stage overrides are for --dry-run only.")
            if args.patrol_only and args.event:
                parser.error("Choose either --patrol-only or --event.")
            if (args.patrol_only or args.event == "patrol") and artifact == ARCHIVE:
                parser.error("Patrol digests require a forecast or a historical run with a susceptibility model.")
            events = ("patrol",) if args.patrol_only else ("finished",) if artifact == ARCHIVE else ("finished", "patrol")
            if args.event:
                events = (args.event,)
            payload = descriptor(args.directory, artifact)
            if args.dry_run:
                payload.update(preview=True, stage=args.stage)
            jobs = [job_for(event, payload) for event in events]
            if args.dry_run:
                for job in jobs:
                    delivery = render(job, settings)
                    if settings.destination(job.purpose).webhook and not settings.destination(job.purpose).channel:
                        delivery.attachments.clear()
                    print(dry_run(delivery, job.purpose))
                return 0
            if not settings.active:
                parser.error("Slack is disabled. Configure a destination or use --dry-run.")
            print(f"Queued {enqueue(settings, jobs, force=args.force)} Slack notification(s).")
            return 0
        if settings.auth_issue:
            LOG.warning("%s", settings.auth_issue)
        if not settings.active:
            print("Slack is disabled.")
            return 0
        outbox, client = Outbox(settings.outbox), SlackClient(settings)
        next_reconcile = 0.0
        while True:
            if monotonic() >= next_reconcile:
                reconcile(settings)
                next_reconcile = monotonic() + 10
            try:
                attempted = work_once(settings, outbox, lambda job: render(job, settings), client)
            except sqlite3.Error:
                LOG.warning("Slack outbox is temporarily unavailable")
                attempted = False
            if args.once:
                return 0
            if not attempted:
                sleep(2)
    except KeyboardInterrupt:
        return 130
    except (ValueError, sqlite3.Error, OSError, KeyError, RuntimeError):
        parser.error("Slack configuration, queue, or saved artifacts could not be read. Check the local setup guide.")


if __name__ == "__main__":
    raise SystemExit(main())
