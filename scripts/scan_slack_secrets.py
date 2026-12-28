"""Scan tracked and staged Git content for Slack credentials. Never print values."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from slack_integration.secrets import findings


def _git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root, stderr=subprocess.DEVNULL)


def _names(data):
    return (item.decode("utf-8", errors="surrogateescape") for item in data.split(b"\0") if item)


def scan(root: Path, *, staged_only: bool = False):
    staged = set(_names(_git(root, "diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z")))
    seen = set()
    for name in sorted(staged):
        for label, line in findings(_git(root, "show", f":{name}")):
            seen.add((name, label, line))
            yield "staged", name, label, line
    if not staged_only:
        for name in _names(_git(root, "ls-files", "-z")):
            path = root / name
            if not path.is_file() or path.is_symlink():
                continue
            for label, line in findings(path.read_bytes()):
                if (name, label, line) not in seen:
                    yield "tracked", name, label, line


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staged", action="store_true", help="Limit the scan to staged changes.")
    args = parser.parse_args(argv)
    try:
        matches = list(scan(ROOT, staged_only=args.staged))
    except (OSError, subprocess.SubprocessError):
        print("Slack secret scan could not read the repository.", file=sys.stderr)
        return 2
    for scope, name, label, line in matches:
        safe_name = "[credential-shaped filename]" if any(findings(name.encode("utf-8", errors="replace"))) else name
        print(f"{scope}: {safe_name}:{line}: {label}", file=sys.stderr)
    if not matches:
        print("Slack secret scan passed.")
    return int(bool(matches))


if __name__ == "__main__":
    raise SystemExit(main())
