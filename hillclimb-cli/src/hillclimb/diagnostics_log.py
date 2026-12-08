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
from collections.abc import Callable
from contextlib import suppress
from logging.handlers import RotatingFileHandler
from pathlib import Path

__all__ = [
    "TUI_LOG_BACKUP_COUNT",
    "TUI_LOG_MAX_BYTES",
    "configure_tui_file_logging",
    "ensure_hillclimb_null_handler",
    "format_diagnostic_fields",
    "REDACTED",
    "redact_secrets",
    "redact_secrets_counted",
    "resolve_tui_log_path",
    "restore_tui_file_logging",
    "sanitize_log_value",
]

TUI_LOG_MAX_BYTES = 10 * 1024 * 1024
TUI_LOG_BACKUP_COUNT = 3

_CONTROL_WS_RE = re.compile(r"[\r\n\t]+")

# A port of `hillclimb_contracts::eval_diagnostics::redact_secrets`; both redactors are
# checked against `protocols/hillclimb-contracts/tests/fixtures/redaction_vectors.json`.
REDACTED = "[REDACTED]"
_SECRET_KEYS = tuple(key.replace("-", "_") for key in (
    "authorization", "x-api-key", "api_key", "api-key", "apikey", "access_token",
    "access-token", "refresh_token", "refresh-token", "client_secret", "secret",
    "password", "passwd", "token", "private_key", "access_key", "secret_key",
))
_SECRET_INFIXES = ("secret", "password", "passwd")
_SECRET_PREFIXES = ("sk-", "sk_", "synth_", "ghp_", "gho_", "github_pat_", "xoxb-", "xoxp-", "AKIA")
_MIN_SECRET_TAIL = 8
_ASCII_ALNUM = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
_WORD = _ASCII_ALNUM | {"_", "-"}
_TOKEN = _ASCII_ALNUM | set("._~+/=-")
_VALUE_STOP = frozenset(",;\"'")


def _run_end(text: str, start: int, pred: Callable[[str], bool]) -> int:
    end = start
    while end < len(text) and pred(text[end]):
        end += 1
    return end


def _is_secret_key(lower: str) -> bool:
    normalized = lower.replace("-", "_")
    return any(normalized.endswith(key) for key in _SECRET_KEYS) or any(
        infix in normalized for infix in _SECRET_INFIXES
    )


def redact_secrets_counted(text: str) -> tuple[str, int]:
    """Redact bearer/basic credentials, `key: value` secrets and known key shapes.

    Returns the cleaned text and the number of replacements; never truncates.
    """
    out: list[str] = []
    count = 0
    i = 0
    n = len(text)
    blank = lambda c: c in " \t"  # noqa: E731
    value_char = lambda c: not c.isspace() and c not in _VALUE_STOP  # noqa: E731
    while i < n:
        at_boundary = i == 0 or text[i - 1] not in _WORD
        if not at_boundary or text[i] not in _WORD:
            out.append(text[i])
            i += 1
            continue
        word_end = _run_end(text, i, _WORD.__contains__)
        word = text[i:word_end]
        if any(word.startswith(prefix) and len(word) >= len(prefix) + _MIN_SECRET_TAIL
               for prefix in _SECRET_PREFIXES):
            out.append(REDACTED)
            count += 1
            i = _run_end(text, i, _TOKEN.__contains__)
            continue
        lower = word.lower()
        if lower in ("bearer", "basic"):
            ws_end = _run_end(text, word_end, str.isspace)
            tok_end = _run_end(text, ws_end, _TOKEN.__contains__)
            if ws_end > word_end and tok_end - ws_end >= 6:
                out.append(text[i:ws_end])
                out.append(REDACTED)
                count += 1
                i = tok_end
                continue
        if _is_secret_key(lower):
            j = word_end
            if j < n and text[j] in "\"'":
                j += 1
            sep = _run_end(text, j, blank)
            is_sep = sep < n and text[sep] in ":=" and (sep + 1 >= n or text[sep + 1] != "=")
            if is_sep:
                v = _run_end(text, sep + 1, blank)
                if v < n and text[v] in "\"'":
                    v += 1
                v_end = _run_end(text, v, value_char)
                value = text[v:v_end]
                if value.lower() in ("bearer", "basic"):
                    tok = _run_end(text, v_end, str.isspace)
                    v_end = _run_end(text, tok, value_char)
                if v_end > v and value != REDACTED:
                    out.append(text[i:v])
                    out.append(REDACTED)
                    count += 1
                    i = v_end
                    continue
        out.append(word)
        i = word_end
    return "".join(out), count


def redact_secrets(text: str) -> str:
    """Redact secrets without truncating diagnostic causes (see `redact_secrets_counted`)."""
    if not text:
        return ""
    return redact_secrets_counted(text)[0]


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
