"""Terminal-safe text for TUI diagnostics."""

from __future__ import annotations

import re
from typing import Optional

__all__ = ["sanitize_problem_text"]


_ANSI_OSC_RE = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")


_ANSI_CSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


_ANSI_ESC_RE = re.compile(r"\x1b[@-Z\\-_]")


_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")


_WHITESPACE_RE = re.compile(r"\s+")


def sanitize_problem_text(raw: object, *, max_chars: Optional[int] = None) -> str:
    """Strip terminal escapes and control characters, collapse multiline text; preserve full text unless `max_chars` is set."""
    if not isinstance(raw, str) or not raw:
        return ""
    cleaned = _ANSI_OSC_RE.sub("", raw)
    cleaned = _ANSI_CSI_RE.sub("", cleaned)
    cleaned = _ANSI_ESC_RE.sub("", cleaned)
    cleaned = _CONTROL_CHAR_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    if max_chars is None:
        return cleaned
    if max_chars <= 0:
        return ""
    if len(cleaned) <= max_chars:
        return cleaned
    if max_chars == 1:
        return "…"
    return cleaned[: max_chars - 1].rstrip() + "…"
