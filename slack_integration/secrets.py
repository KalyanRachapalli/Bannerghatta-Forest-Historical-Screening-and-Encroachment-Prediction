"""Detect credential-shaped values without displaying or retaining them."""
from __future__ import annotations

import re

PATTERNS = {
    "Slack token": re.compile(rb"\b(?:xox[a-z]|xapp)-[a-z0-9_.-]{6,}\b", re.IGNORECASE),
    "Slack webhook": re.compile(rb"https://hooks\.slack(?:-gov)?\.com/services/[a-z0-9_/-]+", re.IGNORECASE),
    "Signing secret assignment": re.compile(
        rb"""\b(?:slack[_-])?signing[_-]?secret["']?\s*[:=]\s*["']?[a-z0-9_-]{8,}(?=["' ,}{\t\r\n]|$)""",
        re.IGNORECASE,
    ),
}


def findings(data: bytes):
    for label, pattern in PATTERNS.items():
        for match in pattern.finditer(data):
            yield label, data.count(b"\n", 0, match.start()) + 1


def protected(value: str) -> str:
    if any(pattern.search(value.encode()) for pattern in PATTERNS.values()):
        raise ValueError("A credential-shaped value cannot be stored in the Slack queue.")
    return value
