"""Configuration kept separate from pipeline settings and saved runs."""

from __future__ import annotations

import ipaddress
import os
import re
import socket
from dataclasses import dataclass, field
from datetime import UTC, datetime, time, timedelta, tzinfo
from pathlib import Path
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
PURPOSES = ("alerts", "patrol", "errors")


class ConfigurationError(ValueError):
    """A configuration error with a fixed, credential-free explanation."""


def _dotenv(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    values = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        name, equals, value = line.strip().partition("=")
        if equals and re.fullmatch(r"SLACK_[A-Z0-9_]+", name):
            values[name] = value.strip().strip('"').strip("'")
    return values


def dashboard_base(value: str) -> str:
    """Accept an operator-configured HTTP(S) base and reject local-only hosts."""
    try:
        url = urlsplit(value)
        host = (url.hostname or "").rstrip(".").casefold()
        _ = url.port  # Reject malformed ports.
        if (url.scheme not in {"http", "https"} or not host or url.username is not None
                or url.password is not None or url.query or url.fragment or any(c.isspace() for c in value)
                or "\\" in value or "%" in url.netloc
                or host in {"localhost", "localhost.localdomain"} or host.endswith(".localhost")):
            return ""
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            try:
                address = ipaddress.ip_address(socket.inet_aton(host))
            except OSError:
                address = None
        if isinstance(address, ipaddress.IPv6Address):
            address = address.ipv4_mapped or address
        if address is not None and (address.is_loopback or address.is_unspecified or address.is_link_local):
            return ""
        return value.rstrip("/")
    except ValueError:
        return ""


def _webhook(value: str) -> str:
    pattern = r"https://hooks\.slack(?:-gov)?\.com/services/[A-Za-z0-9_/-]+"
    if value and not re.fullmatch(pattern, value):
        raise ConfigurationError("Set a valid Slack incoming webhook URL or leave the webhook setting empty.")
    return value


@dataclass(frozen=True)
class Destination:
    channel: str = ""
    webhook: str = field(default="", repr=False)

    @property
    def enabled(self) -> bool:
        return bool(self.channel or self.webhook)


@dataclass(frozen=True)
class Settings:
    active: bool = False
    bot_token: str = field(default="", repr=False)
    destinations: dict[str, Destination] = field(default_factory=dict)
    outbox: Path = ROOT / ".cache" / "slack" / "outbox.sqlite3"
    dashboard_url: str = ""
    timezone: tzinfo = UTC
    quiet_hours: tuple[time, time] | None = None
    dedupe_hours: int = 24
    top_n: int = 10
    privacy: str = "coarse"
    auth_issue: str = ""

    def destination(self, purpose: str) -> Destination:
        return self.destinations.get(purpose, Destination())

    def delivery_time(self, instant: float) -> float:
        if self.quiet_hours is None:
            return instant
        start, end = self.quiet_hours
        local = datetime.fromtimestamp(instant, self.timezone)
        current = local.time()
        inside = start <= current < end if start < end else current >= start or current < end
        if not inside:
            return instant
        day = local.date() + timedelta(days=int(start > end and current >= start))
        # In an autumn clock change, end quiet hours at the second occurrence.
        return datetime.combine(day, end, self.timezone).replace(fold=1).timestamp()


def environment() -> dict[str, str]:
    values = {**_dotenv(ROOT / ".env"), **os.environ}
    return {name: value.strip() for name, value in values.items() if name.startswith("SLACK_")}


def valid_bot_token(value: str) -> bool:
    return re.fullmatch(r"(?:xoxe\.)?xoxb-[A-Za-z0-9-]{8,}", value) is not None


def load_settings(*, preview: bool = False) -> Settings:
    merged = environment()

    def get(key: str, default: str = "") -> str:
        return merged.get(f"SLACK_{key}", default).strip()

    if not preview and get("ENABLED") != "1":
        return Settings()
    bot = get("BOT_TOKEN")
    usable_bot = valid_bot_token(bot)
    auth_issue = ""
    destinations = {}
    for purpose in PURPOSES:
        channel = get(f"{purpose.upper()}_CHANNEL")
        # Names and example placeholders cannot authorize a destination.
        if channel and not re.fullmatch(r"[CG][A-Z0-9]{8,}", channel):
            raise ConfigurationError(f"Set SLACK_{purpose.upper()}_CHANNEL to a conversation ID copied from Slack.")
        hook = _webhook(get(f"{purpose.upper()}_WEBHOOK_URL"))
        if channel and not usable_bot:
            auth_issue = "Slack bot token is invalid or missing. Set SLACK_BOT_TOKEN in the local configuration."
        destinations[purpose] = Destination(channel if usable_bot else "", hook)
    privacy = get("COORDINATE_PRIVACY", "coarse")
    privacy = "rank_only" if privacy == "none" else privacy
    if privacy not in {"coarse", "rank_only"}:
        raise ConfigurationError("Set SLACK_COORDINATE_PRIVACY to coarse or rank_only. Exact locations are disabled.")
    try:
        top_n, dedupe_hours = int(get("TOP_N", "10")), int(get("DEDUPE_HOURS", "24"))
    except ValueError:
        raise ConfigurationError("Set SLACK_TOP_N and SLACK_DEDUPE_HOURS to whole numbers.") from None
    if not 1 <= top_n <= 50 or not 1 <= dedupe_hours <= 720:
        raise ConfigurationError("Set SLACK_TOP_N to 1–50 and SLACK_DEDUPE_HOURS to 1–720.")
    quiet = None
    if hours := get("QUIET_HOURS"):
        if not re.fullmatch(r"\d{2}:\d{2}-\d{2}:\d{2}", hours):
            raise ConfigurationError("Set SLACK_QUIET_HOURS to HH:MM-HH:MM, or leave it empty.")
        try:
            start, end = map(time.fromisoformat, hours.split("-"))
        except ValueError:
            raise ConfigurationError("Set SLACK_QUIET_HOURS to valid 24-hour times.") from None
        if start == end:
            raise ConfigurationError("Choose different start and end times for SLACK_QUIET_HOURS.")
        quiet = (start, end)
    try:
        timezone = ZoneInfo(get("TIMEZONE", "Asia/Kolkata"))
    except (ValueError, KeyError):
        raise ConfigurationError("Set SLACK_TIMEZONE to an installed IANA zone such as Asia/Kolkata.") from None
    return Settings(
        active=get("ENABLED") == "1" and any(dest.enabled for dest in destinations.values()),
        bot_token=bot,
        destinations=destinations,
        outbox=Path(get("OUTBOX", str(Settings.outbox))).expanduser(),
        dashboard_url=dashboard_base(get("DASHBOARD_BASE_URL")),
        timezone=timezone,
        quiet_hours=quiet,
        dedupe_hours=dedupe_hours,
        top_n=top_n,
        privacy=privacy,
        auth_issue=auth_issue,
    )


def health_status() -> str:
    try:
        if environment().get("SLACK_ENABLED") != "1":
            return "disabled"
        settings = load_settings()
        return "enabled" if settings.active and not settings.auth_issue else "error"
    except (OSError, ValueError, KeyError):
        return "error"
