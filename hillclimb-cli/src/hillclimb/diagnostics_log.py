"""Structured, secret-safe diagnostic logging helpers for Hillclimb observation and TUI sessions.

Follows SynthStyle (`python.md`, `informative_errors`, `no_error_swallow`):
- Emits structured `key=value` log records via standard `logging.getLogger(...)` with zero stdout/stderr
  TUI chrome pollution.
- Preserves full untruncated error details/causes while redacting accidental bearer tokens or API keys.
- Configures a bounded rotating file handler (`~/.hillclimb/logs/tui.log` or `$HILLCLIMB_TUI_LOG`)
  for TUI sessions so observation anomalies, HTTP faults, spend rejections, and task/artifact blockers
  are immediately inspectable on disk.
"""

from __future__ import annotations

import logging
import os
import re
import time
from contextlib import suppress
from logging.handlers import RotatingFileHandler
from pathlib import Path

__all__ = [
    "TUI_LOG_BACKUP_COUNT",
    "TUI_LOG_MAX_BYTES",
    "configure_tui_file_logging",
    "ensure_hillclimb_null_handler",
    "format_diagnostic_fields",
    "redact_secrets",
    "resolve_tui_log_path",
    "restore_tui_file_logging",
    "sanitize_log_value",
]

TUI_LOG_MAX_BYTES = 10 * 1024 * 1024
TUI_LOG_BACKUP_COUNT = 3

_BEARER_RE = re.compile(r"(?i)\b(Bearer\s+)[A-Za-z0-9._~+/=-]{6,}")
_HEADER_SECRET_RE = re.compile(
    r"(?i)\b(authorization|x-api-key|api[_-]?key|access[_-]?token|refresh[_-]?token|secret)\s*([:=])\s*([^\s,;\"']+)"
)
_KNOWN_KEY_PREFIX_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{8,}|sk_[A-Za-z0-9_-]{8,}|synth_[A-Za-z0-9_-]{8,}|ghp_[A-Za-z0-9]{12,}|gho_[A-Za-z0-9]{12,})"
)
_CONTROL_WS_RE = re.compile(r"[\r\n\t]+")


def redact_secrets(text: str) -> str:
    """Redact bearer tokens and API key shapes without truncating diagnostic causes."""
    if not text:
        return ""
    cleaned = _BEARER_RE.sub(r"\1[REDACTED]", text)
    cleaned = _HEADER_SECRET_RE.sub(r"\1\2[REDACTED]", cleaned)
    cleaned = _KNOWN_KEY_PREFIX_RE.sub("[REDACTED]", cleaned)
    return cleaned


def sanitize_log_value(value: object) -> str:
    """Format a structured log field value as a single-line, secret-safe, untruncated string."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.6g}"
    raw = str(value)
    single_line = _CONTROL_WS_RE.sub(" ", raw).strip()
    return redact_secrets(single_line)


def format_diagnostic_fields(event: str, **fields: object) -> str:
    """Format a structured `event=... key=value` diagnostic message with zero arbitrary truncation."""
    parts: list[str] = [f"event={sanitize_log_value(event)}"]
    for key, value in fields.items():
        if value is None:
            continue
        rendered = sanitize_log_value(value)
        if not rendered:
            continue
        if any(ch in rendered for ch in (" ", "=", '"', "'")):
            escaped = rendered.replace("\\", "\\\\").replace('"', '\\"')
            parts.append(f'{key}="{escaped}"')
        else:
            parts.append(f"{key}={rendered}")
    return " ".join(parts)


def ensure_hillclimb_null_handler() -> logging.Logger:
    """Attach a `NullHandler` to the `hillclimb` package logger to avoid `lastResort` stderr noise."""
    pkg_logger = logging.getLogger("hillclimb")
    if not any(isinstance(h, logging.NullHandler) for h in pkg_logger.handlers):
        pkg_logger.addHandler(logging.NullHandler())
    return pkg_logger


def resolve_tui_log_path() -> Path:
    """Resolve the Hillclimb TUI diagnostic log file path."""
    override = os.environ.get("HILLCLIMB_TUI_LOG", "").strip()
    if override:
        return Path(override).expanduser()
    home = Path(os.environ.get("HILLCLIMB_HOME", Path.home() / ".hillclimb")).expanduser()
    return home / "logs" / "tui.log"


def _resolve_tui_log_level(level: int | None) -> int:
    if level is not None:
        return level
    raw = os.environ.get("HILLCLIMB_TUI_LOG_LEVEL", "").strip().upper()
    if raw:
        resolved = getattr(logging, raw, None)
        if isinstance(resolved, int):
            return resolved
    return logging.WARNING


class _UtcFormatter(logging.Formatter):
    converter = time.gmtime


def configure_tui_file_logging(
    *,
    log_path: Path | None = None,
    level: int | None = None,
) -> tuple[logging.Handler | None, bool]:
    """Attach a rotating file handler to `hillclimb` logger and suppress root stdout/stderr propagation."""
    pkg_logger = ensure_hillclimb_null_handler()
    prev_propagate = pkg_logger.propagate
    target = (log_path or resolve_tui_log_path()).expanduser()
    resolved_level = _resolve_tui_log_level(level)

    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with suppress(OSError):
            target.parent.chmod(0o700)
        handler = RotatingFileHandler(
            target,
            maxBytes=TUI_LOG_MAX_BYTES,
            backupCount=TUI_LOG_BACKUP_COUNT,
            encoding="utf-8",
        )
        with suppress(OSError):
            target.chmod(0o600)
    except OSError:
        pkg_logger.propagate = False
        return None, prev_propagate

    handler.setLevel(resolved_level)
    handler.setFormatter(
        _UtcFormatter("%(asctime)sZ %(levelname)s %(name)s %(message)s", datefmt="%Y-%m-%dT%H:%M:%S")
    )
    if pkg_logger.level == logging.NOTSET or pkg_logger.level > resolved_level:
        pkg_logger.setLevel(resolved_level)
    pkg_logger.addHandler(handler)
    pkg_logger.propagate = False
    return handler, prev_propagate


def restore_tui_file_logging(handler: logging.Handler | None, prev_propagate: bool) -> None:
    """Detach and close the TUI file handler and restore prior propagation on session exit."""
    pkg_logger = logging.getLogger("hillclimb")
    pkg_logger.propagate = prev_propagate
    if handler is not None:
        pkg_logger.removeHandler(handler)
        with suppress(OSError):
            handler.close()
