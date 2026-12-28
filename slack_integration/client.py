"""Optional outbound transports. No token or raw response is logged."""

from __future__ import annotations

import errno
import http.client
import json
import logging
import re
import socket
from dataclasses import dataclass
from urllib.parse import urlsplit

from .config import Destination, Settings

# Avoid SDK request diagnostics that can contain private metadata.
_SDK_LOGGER = logging.getLogger("bannerghatta.slack.transport")
_SDK_LOGGER.propagate = False
_SDK_LOGGER.addHandler(logging.NullHandler())

_SAFE_CODES = {
    "invalid_auth", "not_authed", "token_revoked", "account_inactive", "not_in_channel", "channel_not_found",
    "missing_scope", "is_archived", "invalid_blocks", "file_uploads_disabled", "restricted_action",
}


@dataclass
class DeliveryError(Exception):
    code: str
    retry_after: float | None = None
    uncertain: bool = False


def retry_delay(header) -> float:
    try:
        return max(0, int(header))
    except (TypeError, ValueError):
        return 0


_UNREACHABLE = {getattr(errno, name) for name in ("ENETUNREACH", "EHOSTUNREACH", "WSAENETUNREACH", "WSAEHOSTUNREACH")
                if hasattr(errno, name)}


def never_sent(exc: BaseException) -> bool:
    """True only when the connection failed before any request could leave."""
    reason = getattr(exc, "reason", exc)  # urllib wraps socket errors in URLError.
    return (isinstance(reason, (socket.gaierror, ConnectionRefusedError))
            or getattr(reason, "errno", None) in _UNREACHABLE)


class SlackClient:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._web = None

    def _api(self, method, **kwargs):
        try:
            from slack_sdk.errors import (
                SlackApiError,
                SlackClientError,
                SlackRequestError,
            )
            from slack_sdk.web import WebClient
        except ImportError:
            raise DeliveryError("optional Slack SDK unavailable") from None
        if self._web is None:
            self._web = WebClient(token=self.settings.bot_token, timeout=10, retry_handlers=[], logger=_SDK_LOGGER)
        try:
            return getattr(self._web, method)(**kwargs)
        except SlackApiError as exc:
            if exc.response.status_code == 429:
                header = next((v for k, v in exc.response.headers.items() if k.lower() == "retry-after"), None)
                if isinstance(header, (list, tuple)):
                    header = next(iter(header), None)
                raise DeliveryError("rate limited", retry_delay(header)) from None
            code = exc.response.get("error")
            if exc.response.status_code >= 500:
                raise DeliveryError("Slack server unavailable", 0) from None
            raise DeliveryError(code if isinstance(code, str) and code in _SAFE_CODES else "Slack rejected the request") from None
        except (SlackRequestError, OSError) as exc:
            if never_sent(exc):
                raise DeliveryError("Slack unreachable", 0) from None
            raise DeliveryError("transport outcome unknown", uncertain=True) from None
        except SlackClientError:
            raise DeliveryError("Slack client could not finish the request", uncertain=True) from None

    def auth_test(self):
        return self._api("auth_test")

    def channel_info(self, channel: str):
        return self._api("conversations_info", channel=channel)

    def post(self, target: Destination, message: dict, thread_ts: str | None) -> str | None:
        if target.channel:
            thread = {"thread_ts": thread_ts} if thread_ts else {}
            reply = self._api("chat_postMessage", channel=target.channel, unfurl_links=False,
                              unfurl_media=False, **thread, **message)
            ts = reply.get("ts")
            if not isinstance(ts, str) or not re.fullmatch(r"\d+\.\d+", ts):
                raise DeliveryError("Slack response missing timestamp", uncertain=True)
            return ts
        parts = urlsplit(target.webhook)
        connection = http.client.HTTPSConnection(parts.hostname, timeout=10)
        try:
            try:
                connection.connect()
            except (OSError, http.client.HTTPException):
                # Nothing has been sent yet, so trying again cannot duplicate a message.
                raise DeliveryError("Slack unreachable", 0) from None
            connection.request("POST", parts.path, body=json.dumps(message).encode(),
                               headers={"Content-Type": "application/json"})
            response = connection.getresponse()
            if response.status == 429:
                raise DeliveryError("rate limited", retry_delay(response.getheader("Retry-After")))
            if response.status >= 500:
                raise DeliveryError("Slack server unavailable", 0)
            if response.status != 200:
                raise DeliveryError("Slack rejected the webhook")
        except (OSError, http.client.HTTPException):
            raise DeliveryError("transport outcome unknown", uncertain=True) from None
        finally:
            connection.close()
        return None

    def upload(self, target: Destination, attachments: list[dict], thread_ts: str) -> dict[str, str]:
        response = self._api("files_upload_v2", channel=target.channel, thread_ts=thread_ts,
                             file_uploads=attachments, request_file_info=False)
        allowed = {item["filename"] for item in attachments}
        links = {}
        for file in response.get("files", []):
            url = file.get("url_private_download") or file.get("permalink")
            filename = file.get("name")
            if filename in allowed and isinstance(url, str) and re.fullmatch(
                r"https://(?:[a-z0-9-]+\.)+slack(?:-gov)?\.com/(?:files-pri|files)/[A-Za-z0-9_.%/-]+", url
            ):
                links[filename] = url
        return links

    def update(self, target: Destination, message: dict, ts: str) -> None:
        self._api("chat_update", channel=target.channel, ts=ts, as_user=True, **message)
