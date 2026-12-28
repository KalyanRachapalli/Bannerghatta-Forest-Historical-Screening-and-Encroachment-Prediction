"""Check Slack readiness. Offline mode performs no Slack API calls."""
from __future__ import annotations

import argparse
import sqlite3
from contextlib import closing

from .client import DeliveryError, SlackClient
from .config import PURPOSES, ConfigurationError, Settings, environment, load_settings
from .outbox import Outbox


def _local(settings: Settings, enabled: bool) -> bool:
    ready = True
    if not enabled:
        print("Delivery disabled. Set SLACK_ENABLED=1 in .env after configuring a private test channel.")
        ready = False
    if settings.auth_issue:
        print(settings.auth_issue)
        ready = False
    for purpose in PURPOSES:
        target = settings.destination(purpose)
        if target.channel:
            print(f"{purpose.title()} channel ID format passed.")
        elif target.webhook:
            print(f"{purpose.title()} uses a one-way webhook.")
        else:
            print(f"{purpose.title()} unset. Set SLACK_{purpose.upper()}_CHANNEL to enable it.")
    if not any(target.enabled for target in settings.destinations.values()):
        print("No usable destination. Set SLACK_BOT_TOKEN and a private Slack channel ID in .env.")
        ready = False
    print("Coordinate privacy configuration passed.")
    quiet = "configured" if settings.quiet_hours is not None else "off"
    print(f"Quiet hours {quiet}.")
    try:
        queue = Outbox(settings.outbox)
        with closing(queue._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            db.rollback()
        print("Queue database writable.")
    except (OSError, sqlite3.Error):
        print("Queue could not be opened for writing. Set SLACK_OUTBOX to a writable local SQLite file or release its lock.")
        ready = False
    return ready


def _scopes(response) -> set[str]:
    for key, values in response.headers.items():
        if key.lower() == "x-oauth-scopes":
            headers = values if isinstance(values, (list, tuple)) else (values,)
            return {scope.strip() for header in headers for scope in header.split(",") if scope.strip()}
    return set()


def _online(settings: Settings, client) -> bool:
    channels = {purpose: settings.destination(purpose).channel for purpose in PURPOSES
                if settings.destination(purpose).channel}
    if not channels:
        print("Online channel checks require a bot token and a channel ID. Webhook-only settings can use --offline.")
        return False
    try:
        response = client.auth_test()
    except DeliveryError as exc:
        if exc.code in {"invalid_auth", "not_authed", "account_inactive", "token_revoked"}:
            print("Slack rejected the bot token. Reinstall the app to the intended workspace and replace SLACK_BOT_TOKEN in .env.")
        elif exc.code == "optional Slack SDK unavailable":
            print("Install the optional SDK with python -m pip install -r slack_integration/requirements.txt.")
        else:
            print("Slack authentication could not be verified. Check connectivity and run the doctor again.")
        return False
    print("Slack authentication passed.")
    required = {"chat:write", "channels:read", "groups:read"}
    if "patrol" in channels and settings.privacy != "rank_only":
        required.add("files:write")
    if missing := required - _scopes(response):
        print(f"Missing bot scopes {', '.join(sorted(missing))}. Add these under OAuth & Permissions, reinstall the app, and update SLACK_BOT_TOKEN.")
        return False
    print("Required OAuth scopes passed.")
    by_id = {}
    for purpose, channel in channels.items():
        by_id.setdefault(channel, []).append(purpose)
    ready = True
    for channel, purposes in by_id.items():
        try:
            info = client.channel_info(channel).get("channel", {})
        except DeliveryError:
            info = {}
        purpose_list = ", ".join(purposes)
        if info.get("is_archived") or info.get("is_frozen"):
            print(f"Channel for {purpose_list} is read-only. Set a writable private or public channel ID for those purposes.")
            ready = False
        elif info.get("is_member") is not True:
            print(f"Membership not verified for {purpose_list}. Invite the app to the channel in Slack and check its configured channel ID.")
            ready = False
        else:
            print(f"Bot membership verified for {purpose_list}.")
    return ready


def main(argv=None, *, client_factory=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Validate only local configuration and queue state.")
    args = parser.parse_args(argv)
    try:
        enabled = environment().get("SLACK_ENABLED") == "1"
        settings = load_settings(preview=True)
    except ConfigurationError as exc:
        print(exc)
        return 1
    except (OSError, UnicodeError):
        print("Slack configuration is unreadable. Check that the local .env file is accessible.")
        return 1
    if not _local(settings, enabled):
        return 1
    if args.offline:
        print("Offline Slack checks passed.")
        return 0
    factory = client_factory or SlackClient
    return int(not _online(settings, factory(settings)))


if __name__ == "__main__":
    raise SystemExit(main())
