import http.client
import socket
import sqlite3
from contextlib import closing
from unittest.mock import MagicMock
from urllib.error import URLError

import pytest

from slack_integration.client import DeliveryError, SlackClient, never_sent
from slack_integration.config import Destination, Settings
from slack_integration.delivery import Delivery, work_once
from slack_integration.outbox import MAX_ATTEMPTS, RETRY_DELAYS, Outbox

# Split so the repository secret scan does not mistake this fake for a real webhook.
HOOK = Destination(webhook="https://hooks.slack.com/" + "services/T/B/x")


def queued(tmp_path):
    settings = Settings(active=True, outbox=tmp_path / "outbox.sqlite3", destinations={"alerts": HOOK})
    box = Outbox(settings.outbox)
    box.enqueue("run", "finished", "alerts", {"directory": "."}, now=0, due=0)
    return settings, box


def row(box):
    with closing(sqlite3.connect(box.path)) as db:
        return db.execute("SELECT state, attempts, due FROM jobs").fetchone()


def send(settings, box, client, now):
    return work_once(settings, box, lambda job: Delivery({"text": "x", "blocks": []}), client, clock=lambda: now)


def connection_mock(monkeypatch):
    connection = MagicMock()
    connection.getresponse.return_value.status = 200
    monkeypatch.setattr(http.client, "HTTPSConnection", lambda *args, **kwargs: connection)
    return connection


def test_offline_webhook_is_delivered_after_the_network_returns(tmp_path, monkeypatch):
    settings, box = queued(tmp_path)
    connection = connection_mock(monkeypatch)
    connection.connect.side_effect = socket.gaierror("offline")
    client = SlackClient(settings)
    assert send(settings, box, client, 0)
    assert row(box) == ("pending", 1, RETRY_DELAYS[0])
    connection.request.assert_not_called()
    assert not send(settings, box, client, RETRY_DELAYS[0] - 1)
    connection.connect.side_effect = None
    assert send(settings, box, client, RETRY_DELAYS[0])
    assert row(box)[:2] == ("sent", 2)
    connection.request.assert_called_once()


def test_failure_after_sending_is_not_repeated(tmp_path, monkeypatch):
    settings, box = queued(tmp_path)
    connection = connection_mock(monkeypatch)
    connection.getresponse.side_effect = TimeoutError()
    assert send(settings, box, SlackClient(settings), 0)
    assert row(box)[:2] == ("uncertain", 1)


def test_server_errors_are_retried_for_about_a_day_then_fail(tmp_path):
    settings, box = queued(tmp_path)
    client = MagicMock()
    client.post.side_effect = DeliveryError("Slack server unavailable", 0)
    now = 0
    for attempt in range(1, MAX_ATTEMPTS):
        assert send(settings, box, client, now)
        state, attempts, due = row(box)
        assert (state, attempts, due - now) == ("pending", attempt, RETRY_DELAYS[attempt - 1])
        now = due
    assert send(settings, box, client, now)
    assert row(box)[:2] == ("failed", MAX_ATTEMPTS)
    assert 23 * 3600 < now < 25 * 3600


@pytest.mark.parametrize(("error", "safe"), [
    (URLError(socket.gaierror("no address")), True),
    (ConnectionRefusedError(), True),
    (URLError(TimeoutError()), False),
    (ConnectionResetError(), False),
])
def test_only_unsent_network_errors_are_safe_to_retry(error, safe):
    assert never_sent(error) is safe
