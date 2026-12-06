"""Rex terminal protocol helpers: OSC 7501 status, OSC 7577 resume, OSC 2 titles, and label sanitization.

Follows Rex integration guidelines from `docs/rex_ideas.md` (§6 & Protocol hooks):
- Stable root identity `app=hillclimb` in OSC 7501 records.
- Operator pane owns attention/activity notifications and OSC 7577 resume records;
  passive standalone viewers never emit attention/activity alerts or overwrite resume state.
- All labels and titles are stripped of control/escape sequences, raw file paths, and
  secret/bearer material, and bounded cleanly with an ellipsis.
"""

from __future__ import annotations

import os
import re
from typing import Any, Literal
from urllib.parse import quote, unquote

__all__ = [
    "OSC7501_STATES",
    "Osc7501Emitter",
    "Osc7501State",
    "Osc7577Emitter",
    "format_operator_tab_label",
    "format_osc2_title",
    "format_osc7501_clear",
    "format_osc7501_status",
    "format_osc7577_clear",
    "format_osc7577_resume",
    "format_viewer_pane_label",
    "parse_osc7501_status",
    "parse_osc7577_resume",
    "sanitize_terminal_label",
    "short_run_id",
    "write_osc_sequence",
]

Osc7501State = Literal["idle", "running", "attention", "error", "completed"]
OSC7501_STATES: frozenset[str] = frozenset({"idle", "running", "attention", "error", "completed"})

# Escape sequence and control character strippers (applied before control-char sweep).
_OSC_SEQ_RE = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
_DCS_APC_SEQ_RE = re.compile(r"\x1b[PX^_][^\x1b]*(?:\x1b\\)")
_CSI_SEQ_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_ESC_TWO_BYTE_RE = re.compile(r"\x1b[@-Z\\-_]")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")

# Secret / credential patterns that must never appear in terminal metadata or resume records.
_BEARER_SECRET_RE = re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]+")
_SK_SECRET_RE = re.compile(r"(?i)\bsk-[A-Za-z0-9._-]{3,}")
_HCSLOT_SECRET_RE = re.compile(r"(?i)\bhcslot1\.[A-Za-z0-9._~+/=-]+")
_KV_SECRET_RE = re.compile(
    r"(?i)\b(?:token|access_token|refresh_token|auth_token|api[_-]?key|secret|password|authorization)\s*=\s*[^\s&;,]+"
)
_SECRET_ENV_VARS: tuple[str, ...] = (
    "SYNTH_API_KEY",
    "SHOAL_API_KEY",
    "MORPH_API_KEY",
    "REFLECTION_API_KEY",
    "OPENROUTER_API_KEY",
    "OPENAI_API_KEY",
    "CHATGPT_CODEX_API_KEY",
)

# Raw filesystem path patterns stripped from human-facing terminal titles/labels.
_RAW_PATH_RE = re.compile(
    r"(?:^|(?<=[\s(\[\"'=]))"
    r"(?:"
    r"file://[^\s;,)\"']+"
    r"|~/[^\s;,)\"']*"
    r"|\.\.?/[^\s;,)\"']*"
    r"|/(?:[^\s/;,)\"']+/)[^\s;,)\"']*"
    r"|/(?:Users|home|tmp|var|etc|opt|private|root|mnt|srv|proc|sys|dev|Volumes)(?:/[^\s;,)\"']*)?"
    r"|[A-Za-z]:\\[^\s;,)\"']+"
    r")"
)
_MULTI_DOT_SEP_RE = re.compile(r"(?:\s*·\s*){2,}")
_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SAFE_RUN_ID_CHARS_RE = re.compile(r"[^A-Za-z0-9._-]")
_OSC7577_SAFE_QUOTE_CHARS = " :/._-~"


def _strip_escape_and_control(text: str) -> str:
    """Remove ANSI/OSC/DCS escape sequences and C0/C1 control characters."""
    cleaned = _OSC_SEQ_RE.sub("", text)
    cleaned = _DCS_APC_SEQ_RE.sub("", cleaned)
    cleaned = _CSI_SEQ_RE.sub("", cleaned)
    cleaned = _ESC_TWO_BYTE_RE.sub("", cleaned)
    cleaned = _CONTROL_CHARS_RE.sub(" ", cleaned)
    return cleaned


def _contains_secret(text: str) -> bool:
    """Return True if `text` contains bearer/API-key/slot-token or configured env secrets."""
    if (
        _BEARER_SECRET_RE.search(text)
        or _SK_SECRET_RE.search(text)
        or _HCSLOT_SECRET_RE.search(text)
        or _KV_SECRET_RE.search(text)
    ):
        return True
    for env_name in _SECRET_ENV_VARS:
        secret = os.environ.get(env_name, "").strip()
        if len(secret) >= 8 and secret in text:
            return True
    return False


def _strip_secrets(text: str) -> str:
    cleaned = _BEARER_SECRET_RE.sub("", text)
    cleaned = _SK_SECRET_RE.sub("", cleaned)
    cleaned = _HCSLOT_SECRET_RE.sub("", cleaned)
    cleaned = _KV_SECRET_RE.sub("", cleaned)
    for env_name in _SECRET_ENV_VARS:
        secret = os.environ.get(env_name, "").strip()
        if len(secret) >= 8 and secret in cleaned:
            cleaned = cleaned.replace(secret, "")
    return cleaned


def sanitize_terminal_label(text: str, *, max_len: int = 48) -> str:
    """Sanitize and bound a terminal title, tab label, or pane label.

    Strips ANSI/OSC escapes, control characters (`\\x00-\\x1f`, `\\x7f`), raw file paths,
    and bearer/API-key/slot secrets, collapses whitespace, and bounds length cleanly with `…`.
    """
    if not isinstance(text, str) or not text or max_len <= 0:
        return ""
    cleaned = _strip_escape_and_control(text)
    cleaned = _strip_secrets(cleaned)
    cleaned = _RAW_PATH_RE.sub(" ", cleaned)
    cleaned = " ".join(cleaned.split())
    cleaned = _MULTI_DOT_SEP_RE.sub(" · ", cleaned)
    cleaned = cleaned.strip(" ·")
    if not cleaned:
        return ""
    if len(cleaned) > max_len:
        if max_len == 1:
            return "…"
        return cleaned[: max_len - 1].rstrip(" ·") + "…"
    return cleaned


def short_run_id(run_id: str, *, length: int = 8) -> str:
    """Extract a clean short disambiguator (e.g. `run_AaIuvepQ...` -> `AaIuvepQ`)."""
    if not isinstance(run_id, str) or not run_id or length <= 0:
        return ""
    cleaned = _strip_escape_and_control(run_id)
    cleaned = _strip_secrets(cleaned).strip()
    if not cleaned:
        return ""
    if ":" in cleaned:
        _, _, suffix = cleaned.rpartition(":")
        cleaned = suffix.strip() or cleaned
    stripped = cleaned.removeprefix("run_")
    candidate = _SAFE_RUN_ID_CHARS_RE.sub("", stripped or cleaned)
    return candidate[:length]


def format_operator_tab_label(
    *,
    project: str | None = None,
    run_label: str | None = None,
    max_len: int = 48,
) -> str:
    """Format a bounded operator tab/window title such as `Hillclimb · Banking77`."""
    parts = ["Hillclimb"]
    clean_project = sanitize_terminal_label(project or "", max_len=max_len)
    clean_run = sanitize_terminal_label(run_label or "", max_len=max_len)
    if clean_project:
        parts.append(clean_project)
    if clean_run and clean_run.lower() != clean_project.lower():
        parts.append(clean_run)
    return sanitize_terminal_label(" · ".join(parts), max_len=max_len) or "Hillclimb"


def format_viewer_pane_label(
    view: str,
    run_id: str,
    *,
    source_name: str | None = None,
    max_len: int = 48,
) -> str:
    """Format a sanitized viewer pane label such as `Events · AaIuvepQ` or `Workers · lab:AaIuvepQ`."""
    clean_view = sanitize_terminal_label(view, max_len=24).title() or "Panel"
    raw_run = _strip_escape_and_control(run_id) if isinstance(run_id, str) else ""
    parsed_source, has_sep, bare_run = raw_run.partition(":")
    effective_source = source_name if source_name is not None else (parsed_source if has_sep else None)
    clean_source = sanitize_terminal_label(effective_source or "", max_len=16)
    clean_source = _SAFE_RUN_ID_CHARS_RE.sub("", clean_source)[:16]
    short_id = short_run_id(bare_run if has_sep else raw_run)

    if clean_source and short_id:
        identity = f"{clean_source}:{short_id}"
    elif short_id:
        identity = short_id
    elif clean_source:
        identity = clean_source
    else:
        identity = ""

    raw_label = f"{clean_view} · {identity}" if identity else clean_view
    return sanitize_terminal_label(raw_label, max_len=max_len) or clean_view


def format_osc2_title(title: str, *, max_len: int = 48) -> str:
    """Wrap a sanitized, bounded title in an OSC 2 sequence (`\\x1b]2;<title>\\x07`)."""
    clean = sanitize_terminal_label(title, max_len=max_len)
    return f"\x1b]2;{clean}\x07"


def _sanitize_osc_value(value: str, *, max_len: int = 48) -> str:
    """Sanitize a value for semicolon/equals-delimited OSC key=value fields."""
    cleaned = sanitize_terminal_label(value, max_len=max_len)
    cleaned = cleaned.replace(";", ",").replace("=", ":")
    return sanitize_terminal_label(cleaned, max_len=max_len)


def format_osc7501_status(
    state: Osc7501State,
    *,
    activity: bool | None = None,
    label: str | None = None,
    run_id: str | None = None,
    role: str | None = None,
    app: str = "hillclimb",
) -> str:
    """Format a Rex OSC 7501 program-status escape sequence (`\\x1b]7501;...\\x07`)."""
    if state not in OSC7501_STATES:
        raise ValueError(f"Unsupported OSC 7501 state: {state!r}")
    safe_app = _sanitize_osc_value(app, max_len=24) or "hillclimb"
    parts = [f"app={safe_app}"]
    if role:
        safe_role = _sanitize_osc_value(role, max_len=16)
        if safe_role:
            parts.append(f"role={safe_role}")
    parts.append(f"state={state}")
    if activity is not None:
        parts.append(f"activity={'true' if activity else 'false'}")
    if run_id:
        short = short_run_id(run_id)
        if short:
            parts.append(f"run={short}")
    if label:
        safe_label = _sanitize_osc_value(label, max_len=48)
        if safe_label:
            parts.append(f"label={safe_label}")
    return f"\x1b]7501;{';'.join(parts)}\x07"


def format_osc7501_clear(*, app: str = "hillclimb") -> str:
    """Format a Rex OSC 7501 clear/reset sequence emitted on clean exit."""
    safe_app = _sanitize_osc_value(app, max_len=24) or "hillclimb"
    return f"\x1b]7501;app={safe_app};state=idle;activity=false;clear=true\x07"


def _unwrap_osc(seq: str, code: str) -> str | None:
    if not isinstance(seq, str):
        return None
    prefix = f"\x1b]{code};"
    if not seq.startswith(prefix):
        return None
    body = seq[len(prefix) :]
    if body.endswith("\x07"):
        payload = body[:-1]
    elif body.endswith("\x1b\\"):
        payload = body[:-2]
    else:
        return None
    if _CONTROL_CHARS_RE.search(payload):
        return None
    return payload


def parse_osc7501_status(seq: str) -> dict[str, str] | None:
    """Parse a Rex OSC 7501 escape sequence into key/value fields, or return `None` if malformed."""
    payload = _unwrap_osc(seq, "7501")
    if not payload:
        return None
    fields: dict[str, str] = {}
    for token in payload.split(";"):
        if "=" not in token:
            return None
        key, val = token.split("=", 1)
        key = key.strip()
        if not key:
            return None
        fields[key] = val
    if "app" not in fields:
        return None
    return fields


class Osc7501Emitter:
    """Stateful deduplicating emitter for Rex OSC 7501 (`app=hillclimb`) status records.

    Per `docs/rex_ideas.md`, the operator pane owns attention/activity notifications for its
    chat and selected run. Passive viewers (`is_operator_pane=False`) only emit passive root
    identity (`app=hillclimb;role=viewer`) and NEVER emit attention/activity alerts.
    """

    def __init__(self, *, is_operator_pane: bool = True, app_name: str = "hillclimb") -> None:
        self._is_operator_pane = bool(is_operator_pane)
        self._app_name = _sanitize_osc_value(app_name, max_len=24) or "hillclimb"
        self._last_sequence: str | None = None

    @property
    def is_operator_pane(self) -> bool:
        return self._is_operator_pane

    @property
    def last_sequence(self) -> str | None:
        return self._last_sequence

    def emit_identity(self, *, run_id: str | None = None) -> str | None:
        """Emit a deduplicated root identity record (`app=hillclimb;role=...`)."""
        parts = [
            f"app={self._app_name}",
            f"role={'operator' if self._is_operator_pane else 'viewer'}",
        ]
        if run_id:
            short = short_run_id(run_id)
            if short:
                parts.append(f"run={short}")
        seq = f"\x1b]7501;{';'.join(parts)}\x07"
        if seq == self._last_sequence:
            return None
        self._last_sequence = seq
        return seq

    def emit(
        self,
        state: Osc7501State,
        *,
        activity: bool | None = None,
        label: str | None = None,
        run_id: str | None = None,
    ) -> str | None:
        """Return an OSC 7501 escape sequence on transition, or `None` if deduplicated/suppressed."""
        if state not in OSC7501_STATES:
            raise ValueError(f"Unsupported OSC 7501 state: {state!r}")
        if not self._is_operator_pane:
            if state != "idle" or activity is True:
                return None
            return self.emit_identity(run_id=run_id)
        seq = format_osc7501_status(
            state,
            activity=activity,
            label=label,
            run_id=run_id,
            app=self._app_name,
        )
        if seq == self._last_sequence:
            return None
        self._last_sequence = seq
        return seq

    def clear_sequence(self) -> str:
        """Return the OSC 7501 clear/idle reset sequence and reset deduplication state."""
        self._last_sequence = None
        return format_osc7501_clear(app=self._app_name)


def _validate_osc7577_session_id(session_id: str) -> str:
    if not isinstance(session_id, str):
        raise ValueError("session_id must be a string")
    cleaned = session_id.strip()
    if not cleaned or ".." in cleaned or "/" in cleaned or "\\" in cleaned or not _SESSION_ID_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid session_id for OSC 7577: {session_id!r}")
    return cleaned


def _sanitize_resume_command(command: str, *, max_len: int = 1024) -> str:
    if not isinstance(command, str):
        raise ValueError("Resume command must be a string")
    if _contains_secret(command):
        raise ValueError("Resume command must not contain secret credentials")
    cleaned = " ".join(_strip_escape_and_control(command).split())
    if not cleaned:
        raise ValueError("Resume command must be non-empty")
    if _contains_secret(cleaned):
        raise ValueError("Resume command must not contain secret credentials")
    if len(cleaned) > max_len:
        raise ValueError(f"Resume command exceeds maximum length ({max_len})")
    return cleaned


def _sanitize_resume_cwd(cwd: str, *, max_len: int = 512) -> str:
    if not isinstance(cwd, str):
        raise ValueError("cwd must be a string")
    if _contains_secret(cwd):
        raise ValueError("cwd must not contain secret credentials")
    cleaned = " ".join(_strip_escape_and_control(cwd).split())
    if not cleaned:
        return ""
    if len(cleaned) > max_len:
        raise ValueError(f"cwd exceeds maximum length ({max_len})")
    return cleaned


def format_osc7577_resume(
    command: str,
    *,
    session_id: str,
    cwd: str | None = None,
    app: str = "hillclimb",
    max_len: int = 1024,
) -> str:
    """Format a Rex OSC 7577 program-resume escape sequence (`\\x1b]7577;...\\x07`).

    Preserves safe command arguments and optional working directory while stripping
    control/escape sequences and rejecting embedded secrets.
    """
    clean_sid = _validate_osc7577_session_id(session_id)
    clean_cmd = _sanitize_resume_command(command, max_len=max_len)
    safe_app = _sanitize_osc_value(app, max_len=24) or "hillclimb"
    encoded_cmd = quote(clean_cmd, safe=_OSC7577_SAFE_QUOTE_CHARS)
    parts = [
        f"app={safe_app}",
        f"session={clean_sid}",
        f"cmd={encoded_cmd}",
    ]
    if cwd is not None:
        clean_cwd = _sanitize_resume_cwd(cwd)
        if clean_cwd:
            parts.append(f"cwd={quote(clean_cwd, safe=_OSC7577_SAFE_QUOTE_CHARS)}")
    return f"\x1b]7577;{';'.join(parts)}\x07"


def format_osc7577_clear(*, app: str = "hillclimb") -> str:
    """Format a Rex OSC 7577 clear sequence."""
    safe_app = _sanitize_osc_value(app, max_len=24) or "hillclimb"
    return f"\x1b]7577;app={safe_app};clear=true\x07"


def parse_osc7577_resume(seq: str) -> dict[str, str] | None:
    """Parse a Rex OSC 7577 resume sequence back into structured fields, or `None` if invalid."""
    payload = _unwrap_osc(seq, "7577")
    if not payload:
        return None
    raw_fields: dict[str, str] = {}
    for token in payload.split(";"):
        if "=" not in token:
            return None
        key, val = token.split("=", 1)
        key = key.strip()
        if not key:
            return None
        raw_fields[key] = val

    if raw_fields.get("clear") == "true":
        return {"app": raw_fields.get("app", "hillclimb"), "clear": "true"}

    raw_sid = raw_fields.get("session", "")
    raw_cmd = raw_fields.get("cmd", "")
    if not raw_sid or not raw_cmd:
        return None
    try:
        clean_sid = _validate_osc7577_session_id(unquote(raw_sid))
        clean_cmd = _sanitize_resume_command(unquote(raw_cmd))
    except ValueError:
        return None

    result: dict[str, str] = {
        "app": raw_fields.get("app", "hillclimb"),
        "session_id": clean_sid,
        "command": clean_cmd,
    }
    if "cwd" in raw_fields:
        try:
            clean_cwd = _sanitize_resume_cwd(unquote(raw_fields["cwd"]))
        except ValueError:
            return None
        if clean_cwd:
            result["cwd"] = clean_cwd
    return result


class Osc7577Emitter:
    """Stateful deduplicating emitter for Rex OSC 7577 operator resume records.

    Only emits from the operator pane (`is_operator_pane=True`). Passive viewers
    never emit OSC 7577 records so they cannot overwrite the operator's resume state.
    """

    def __init__(self, *, is_operator_pane: bool = True, app_name: str = "hillclimb") -> None:
        self._is_operator_pane = bool(is_operator_pane)
        self._app_name = _sanitize_osc_value(app_name, max_len=24) or "hillclimb"
        self._last_sequence: str | None = None

    @property
    def is_operator_pane(self) -> bool:
        return self._is_operator_pane

    @property
    def last_sequence(self) -> str | None:
        return self._last_sequence

    def emit(
        self,
        command: str,
        *,
        session_id: str,
        cwd: str | None = None,
    ) -> str | None:
        """Return an OSC 7577 sequence if changed, or `None` if deduplicated or passive viewer."""
        if not self._is_operator_pane:
            return None
        seq = format_osc7577_resume(
            command,
            session_id=session_id,
            cwd=cwd,
            app=self._app_name,
        )
        if seq == self._last_sequence:
            return None
        self._last_sequence = seq
        return seq

    def clear_sequence(self) -> str | None:
        """Return an OSC 7577 clear sequence (or `None` on passive viewers)."""
        self._last_sequence = None
        if not self._is_operator_pane:
            return None
        return format_osc7577_clear(app=self._app_name)


def write_osc_sequence(output: Any, sequence: str | None) -> bool:
    """Safely write an OSC escape sequence to a Prompt Toolkit output or TTY stub.

    Skips `None`, plain `DummyOutput`, objects without `write_raw`, and outputs backed by
    a non-TTY stream so redirected/plain CLI invocations stay free of escape sequences.
    """
    if output is None or not sequence:
        return False
    if type(output).__name__ == "DummyOutput":
        return False
    stdout = getattr(output, "stdout", None)
    if stdout is not None:
        isatty = getattr(stdout, "isatty", None)
        if callable(isatty) and not isatty():
            return False
    write_raw = getattr(output, "write_raw", None)
    if not callable(write_raw):
        return False
    write_raw(sequence)
    flush = getattr(output, "flush", None)
    if callable(flush):
        flush()
    return True
