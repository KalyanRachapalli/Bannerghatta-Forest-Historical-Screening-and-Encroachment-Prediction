"""Offline diagnostics and mocked read-only Slack API checks."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from slack_integration import doctor
from slack_integration.client import DeliveryError

TOKEN = "xox" + "b-" + "fake-doctor-test"
CHANNEL = "C000000001"
SCOPES = "channels:read,groups:read,files:write,chat:write"


@pytest.fixture
def settings_environment(tmp_path, monkeypatch):
    values = {
        "SLACK_ENABLED": "1",
        "SLACK_BOT_TOKEN": TOKEN,
        "SLACK_ALERTS_CHANNEL": CHANNEL,
        "SLACK_PATROL_CHANNEL": CHANNEL,
        "SLACK_ERRORS_CHANNEL": "",
        "SLACK_ALERTS_WEBHOOK_URL": "",
        "SLACK_PATROL_WEBHOOK_URL": "",
        "SLACK_ERRORS_WEBHOOK_URL": "",
        "SLACK_COORDINATE_PRIVACY": "coarse",
        "SLACK_QUIET_HOURS": "22:00-07:00",
        "SLACK_TIMEZONE": "UTC",
        "SLACK_OUTBOX": str(tmp_path / "outbox.sqlite3"),
    }
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    return values


def test_offline_checks_local_setup_without_creating_a_client(settings_environment, capsys):
    factory = Mock(side_effect=AssertionError("offline doctor contacted Slack"))
    assert doctor.main(["--offline"], client_factory=factory) == 0
    output = capsys.readouterr().out
    assert "Queue database writable." in output
    assert "Quiet hours configured." in output
    assert "Alerts channel ID format passed." in output
    assert TOKEN not in output and CHANNEL not in output
    assert settings_environment["SLACK_OUTBOX"] not in output
    factory.assert_not_called()


@pytest.mark.parametrize(("setting", "value", "expected"), [
    ("SLACK_QUIET_HOURS", "88:00-07:00", "valid 24-hour times"),
    ("SLACK_ALERTS_CHANNEL", "#mistaken", "Set SLACK_ALERTS_CHANNEL"),
    ("SLACK_TIMEZONE", "bad/private-value", "Set SLACK_TIMEZONE"),
    ("SLACK_BOT_TOKEN", "", "Slack bot token is invalid or missing"),
])
def test_offline_identifies_exact_local_fix(settings_environment, monkeypatch, capsys, setting, value, expected):
    monkeypatch.setenv(setting, value)
    assert doctor.main(["--offline"]) == 1
    output = capsys.readouterr().out
    assert expected in output
    assert TOKEN not in output and CHANNEL not in output
    assert not value or value not in output


def test_offline_reports_unwritable_db(settings_environment, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SLACK_OUTBOX", str(tmp_path))
    assert doctor.main(["--offline"]) == 1
    assert "Set SLACK_OUTBOX" in capsys.readouterr().out


def test_online_mock_uses_auth_scopes_and_verifies_each_distinct_channel(settings_environment, capsys):
    client = Mock()
    client.auth_test.return_value = SimpleNamespace(headers={"X-OAuth-Scopes": [SCOPES]})
    client.channel_info.return_value = {"channel": {"is_member": True}}
    assert doctor.main([], client_factory=lambda _settings: client) == 0
    client.auth_test.assert_called_once()
    client.channel_info.assert_called_once_with(CHANNEL)
    assert "Bot membership verified for alerts, patrol." in capsys.readouterr().out
    client.post.assert_not_called()


@pytest.mark.parametrize(("issue", "expected"), [("scope", "Missing bot scopes files:write"),
                                               ("not-in-channel", "Invite the app to the channel"),
                                               ("rejected", "replace SLACK_BOT_TOKEN")])
def test_online_mock_points_to_missing_access(settings_environment, capsys, issue, expected):
    client = Mock()
    client.auth_test.return_value = SimpleNamespace(headers={"x-oauth-scopes": SCOPES})
    client.channel_info.return_value = {"channel": {"is_member": False}}
    if issue == "scope":
        client.auth_test.return_value = SimpleNamespace(headers={"x-oauth-scopes": SCOPES.replace("files:write,", "")})
    if issue == "rejected":
        client.auth_test.side_effect = DeliveryError("invalid_auth")
    assert doctor.main([], client_factory=lambda _settings: client) == 1
    output = capsys.readouterr().out
    assert expected in output and TOKEN not in output and CHANNEL not in output
    client.post.assert_not_called()
