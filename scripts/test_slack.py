"""Preview or deliberately send one generic Slack test card."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from slack_integration.client import DeliveryError, SlackClient
from slack_integration.config import PURPOSES, load_settings

TEST_CARD = {"text": "Bannerghatta Forest Monitor test message. No analysis results are included."}


def main(argv=None, *, client_factory=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--purpose", choices=PURPOSES, default="alerts", help="Configured destination to test.")
    parser.add_argument("--send", action="store_true", help="Send the test card to the configured private channel.")
    args = parser.parse_args(argv)
    if not args.send:
        print(json.dumps({"purpose": args.purpose, "message": TEST_CARD}))
        return 0
    try:
        settings = load_settings()
    except (OSError, ValueError):
        print("Slack configuration could not be loaded. Run the offline doctor.")
        return 1
    target = settings.destination(args.purpose)
    if not settings.active or not target.channel:
        print("Enable Slack and configure a bot token and private channel for this destination.")
        return 1
    client = (client_factory or SlackClient)(settings)
    try:
        client.auth_test()
        info = client.channel_info(target.channel).get("channel", {})
        if info.get("is_private") is not True or info.get("is_member") is not True:
            print("Use a private test channel and invite the Slack bot.")
            return 1
        client.post(target, TEST_CARD, None)
    except DeliveryError as exc:
        if exc.uncertain:
            print("Slack could not confirm delivery. Check the test channel before retrying.")
        else:
            print("Slack did not accept the test. Run the Slack doctor for setup details.")
        return 1
    print("Slack test message sent.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
