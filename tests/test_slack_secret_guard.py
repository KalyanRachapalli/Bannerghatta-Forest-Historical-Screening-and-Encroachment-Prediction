"""Guard the Git index, queue, and worker logs without a Slack connection."""
import logging
import sqlite3
import subprocess
from contextlib import closing
from unittest.mock import Mock

import pytest

from scripts.scan_slack_secrets import ROOT, scan
from slack_integration import __main__ as cli
from slack_integration.client import DeliveryError
from slack_integration.config import Destination, Settings
from slack_integration.delivery import Delivery, work_once
from slack_integration.outbox import Outbox

FAKE_TOKEN = "xox" + "b-" + "test-token-never-real"
FAKE_WEBHOOK = "https://" + "hooks.slack.com/" + "services/" + "T123/B123/test"
SECRET_ASSIGNMENT = "SLACK_SIGNING" + "_SECRET = 'sample-not-a-secret-value'"


def _git(root, *args):
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


def test_repo_has_no_slack_credentials_and_local_state_is_ignored():
    assert not list(scan(ROOT))
    ignored = [".env", ".cache/slack/outbox.sqlite3", "slack-outbox.sqlite3-wal", "local.db",
               "worker.log", "work/viewer/viewer.err.log"]
    result = _git(ROOT, "check-ignore", *ignored).stdout.decode().splitlines()
    assert set(result) == set(ignored)


def test_scan_checks_index_and_tracked_worktree_separately(tmp_path):
    _git(tmp_path, "init")
    item = tmp_path / "example.txt"
    item.write_text(FAKE_TOKEN, encoding="utf-8")
    _git(tmp_path, "add", "example.txt")
    item.write_text(FAKE_WEBHOOK + "\n" + SECRET_ASSIGNMENT, encoding="utf-8")
    assert list(scan(tmp_path)) == [
        ("staged", "example.txt", "Slack token", 1),
        ("tracked", "example.txt", "Slack webhook", 1),
        ("tracked", "example.txt", "Signing secret assignment", 2),
    ]


def test_queue_rejects_credential_shaped_data(tmp_path):
    queue = Outbox(tmp_path / "outbox.sqlite3")
    with pytest.raises(ValueError, match="credential-shaped"):
        queue.enqueue("fixture", "failed", "errors", {"secret": FAKE_TOKEN}, now=1, due=1)
    with closing(sqlite3.connect(queue.path)) as db:
        assert db.execute("SELECT COUNT(*) FROM jobs").fetchone() == (0,)
    assert FAKE_TOKEN.encode() not in queue.path.read_bytes()


@pytest.mark.parametrize("token", ["", "malformed-value"])
def test_worker_warns_once_when_bot_token_unusable(monkeypatch, caplog, token):
    monkeypatch.setenv("SLACK_ENABLED", "1")
    monkeypatch.setenv("SLACK_BOT_TOKEN", token)
    monkeypatch.setenv("SLACK_ERRORS_CHANNEL", "C000000001")
    for purpose in ("ALERTS", "PATROL", "ERRORS"):
        monkeypatch.setenv(f"SLACK_{purpose}_WEBHOOK_URL", "")
    client = Mock(side_effect=AssertionError("missing credentials must not reach transport"))
    monkeypatch.setattr(cli, "SlackClient", client)
    with caplog.at_level(logging.WARNING):
        assert cli.main(["worker", "--once"]) == 0
    assert len(caplog.records) == 1
    assert "invalid or missing" in caplog.text
    assert "malformed-value" not in caplog.text
    client.assert_not_called()


def test_worker_records_invalid_auth_without_raw_response(tmp_path, caplog):
    queue = Outbox(tmp_path / "outbox.sqlite3")
    settings = Settings(active=True, bot_token=FAKE_TOKEN,
                        destinations={"errors": Destination("C000000001")})
    client = Mock()
    client.post.side_effect = DeliveryError("invalid_auth")
    queue.enqueue("fixture", "failed", "errors", {"workflow": "historical"}, now=1, due=1)
    assert work_once(settings, queue, lambda _: Delivery({"text": "fixture"}), client, clock=lambda: 1)
    assert len(caplog.records) == 1 and "invalid_auth" in caplog.text
    assert FAKE_TOKEN not in caplog.text
    assert FAKE_TOKEN.encode() not in queue.path.read_bytes()
