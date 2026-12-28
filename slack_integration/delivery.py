"""Advance the outbox with an injected renderer and delivery client."""

from __future__ import annotations

import base64
import json
import logging
import sqlite3
import time
from dataclasses import dataclass, field

from .client import DeliveryError
from .config import Settings
from .outbox import MAX_ATTEMPTS, RETRY_DELAYS, Job, Outbox

LOG = logging.getLogger(__name__)
ATTACHMENT_LIMIT = 20 * 1024 * 1024


@dataclass(frozen=True)
class Delivery:
    message: dict
    attachments: list[dict] = field(default_factory=list)


def dry_run(delivery: Delivery, purpose: str) -> str:
    """Serialize the outbound message and attachment contents without transport."""
    attachments = []
    for item in delivery.attachments:
        content = item["content"]
        attachments.append({**item, "content": base64.b64encode(content).decode("ascii"),
                            "encoding": "base64"} if isinstance(content, bytes) else item)
    return json.dumps({"purpose": purpose, "message": delivery.message,
                       "attachments": attachments}, indent=2, ensure_ascii=False)


def _uploadable(attachments: list[dict]) -> list[dict]:
    allowed = []
    for item in attachments:
        content = item.get("content")
        size = len(content.encode("utf-8")) if isinstance(content, str) else len(content) if isinstance(content, bytes) else 0
        if 0 < size <= ATTACHMENT_LIMIT:
            allowed.append(item)
        else:
            LOG.warning("A Slack attachment was skipped because it was empty or exceeded 20 MiB")
    return allowed


def _send(settings: Settings, outbox: Outbox, job: Job, render, client) -> None:
    target = settings.destination(job.purpose)
    if not target.enabled:
        raise DeliveryError("destination is not configured")
    try:
        delivery = render(job)
    except (OSError, ValueError, KeyError, TypeError):
        raise DeliveryError("saved result could not be rendered") from None
    if job.receipt is None:
        parent = outbox.thread(job.run_id, target.channel) if target.channel else None
        ts = client.post(target, delivery.message, parent)
        receipt = {"thread_ts": parent or ts, "channel": target.channel, "message_ts": ts}
        outbox.checkpoint(job, receipt, target.channel)
    else:
        receipt = job.receipt
    attachments = _uploadable(delivery.attachments) if target.channel else []
    if attachments:
        if receipt["channel"] != target.channel or not receipt["thread_ts"]:
            raise DeliveryError("attachment destination changed")
        if "file_links" not in receipt:
            links = client.upload(target, attachments, receipt["thread_ts"])
            receipt = {**receipt, "file_links": links or {}}
            outbox.checkpoint(job, receipt, target.channel)
        if receipt["file_links"] and receipt.get("message_ts"):
            blocks = list(delivery.message["blocks"])
            filenames = {item["filename"] for item in attachments}
            buttons = [{"type": "button", "text": {"type": "plain_text", "text": f"Download {extension.upper()}"},
                        "url": url, "action_id": f"download_{extension}"}
                       for filename, url in receipt["file_links"].items()
                       if filename in filenames and (extension := filename.rsplit(".", 1)[-1]) in ("gpx", "kml", "pdf")]
            if buttons:
                blocks.append({"type": "actions", "elements": buttons})
                client.update(target, {**delivery.message, "blocks": blocks}, receipt["message_ts"])


def work_once(settings: Settings, outbox: Outbox, render, client, *, clock=time.time) -> bool:
    if not settings.active:
        return False
    now = clock()
    if settings.delivery_time(now) > now:
        return False
    job = outbox.claim(now)
    if job is None:
        return False
    try:
        _send(settings, outbox, job, render, client)
    except DeliveryError as exc:
        if exc.retry_after is not None and job.attempts < MAX_ATTEMPTS and not exc.uncertain:
            # Follow Slack's delay when it gives one; otherwise wait longer each time.
            wait = (max(exc.retry_after, min(2 ** (job.attempts - 1), 3600)) if exc.retry_after
                    else RETRY_DELAYS[job.attempts - 1])
            due = clock() + wait
            outbox.finish(job, "pending", due=due, error=exc.code)
        else:
            outbox.finish(job, "uncertain" if exc.uncertain else "failed", error=exc.code)
        LOG.warning("Slack %s: %s", job.event, exc.code)
    except sqlite3.Error:
        # An unrecorded delivery is left leased rather than blindly retried.
        LOG.warning("Slack outbox checkpoint unavailable")
    else:
        outbox.finish(job, "sent")
    return True
