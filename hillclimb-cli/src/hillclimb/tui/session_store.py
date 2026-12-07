"""Persistent TUI conversation session storage, interactive picker, and resume formatting.

Follows SynthStyle:
- `from __future__ import annotations` and explicit `__all__`.
- Frozen `SavedTuiSession(slots=True)` value object with `__post_init__` invariants.
- Atomic writes with `0o600` file permissions inside a `0o700` sessions directory.
- Fail-closed `ValueError` on missing, invalid, symlinked, or ambiguous session IDs.
- Never stores API keys, bearer tokens, or credential material on disk.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import builtins
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import inspect
import json
import logging
import os
from pathlib import Path
import re
import shlex
import shutil
import sys
import tempfile
from typing import Any, Optional
import uuid

from .. import launcher as _launcher_mod
from ..rex.panels import SavedRexPane
from ..temper_boxes import MAX_TEMPER_DELIVERY_RECEIPTS

__all__ = [
    "QuarantinedSessionFile",
    "SESSION_SCHEMA_VERSION",
    "SavedTuiSession",
    "format_resume_command",
    "list_sessions",
    "live_sessions_dir",
    "load_session",
    "new_session_id",
    "pick_session_interactive",
    "redact_secrets_in_text",
    "sanitize_session_payload",
    "save_session",
    "sessions_dir",
    "validate_session_id",
]

SESSION_SCHEMA_VERSION = 1
_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class QuarantinedSessionFile:
    """Observable record for one corrupt, schema-mismatched, or symlinked session file skipped by `list_sessions()`."""

    path: Path
    reason: str

_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_FORBIDDEN_SECRET_KEYS = frozenset(
    {
        "api_key",
        "auth_token",
        "access_token",
        "refresh_token",
        "authorization",
        "x-api-key",
        "client_secret",
        "private_key",
        "secret",
        "password",
        "credential",
        "bearer",
    }
)
_AUTH_CMD_RE = re.compile(r"(/providers\s+auth\s+\S+\s+)\S+", re.IGNORECASE)
_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}", re.IGNORECASE)
_SECRET_ENV_VARS: tuple[str, ...] = (
    "SYNTH_API_KEY",
    "SHOAL_API_KEY",
    "MORPH_API_KEY",
    "REFLECTION_API_KEY",
    "OPENROUTER_API_KEY",
    "OPENAI_API_KEY",
    "CHATGPT_CODEX_API_KEY",
)


def _validate_session_id(session_id: object, *, allow_prefix: bool = False) -> str:
    if not isinstance(session_id, str):
        raise ValueError(f"session_id must be a string; got {type(session_id).__name__}")
    cleaned = session_id.strip()
    if not cleaned or ".." in cleaned or "/" in cleaned or "\\" in cleaned or "\x00" in cleaned:
        raise ValueError(f"Invalid session_id: {session_id!r}")
    if not _SESSION_ID_RE.fullmatch(cleaned):
        label = "session_id prefix" if allow_prefix else "session_id"
        raise ValueError(f"Invalid {label}: {session_id!r}")
    return cleaned


def _redact_secrets_in_text(text: str) -> str:
    cleaned = _AUTH_CMD_RE.sub(r"\1[REDACTED]", text)
    cleaned = _BEARER_RE.sub(r"\1[REDACTED]", cleaned)
    for env_name in _SECRET_ENV_VARS:
        secret = os.environ.get(env_name, "").strip()
        if len(secret) >= 8 and secret in cleaned:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    return cleaned


def _sanitize_json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        sanitized: dict[str, Any] = {}
        for raw_key, raw_val in value.items():
            key = str(raw_key)
            if key.strip().lower() in _FORBIDDEN_SECRET_KEYS:
                continue
            sanitized[key] = _sanitize_json_value(raw_val)
        return sanitized
    if isinstance(value, list):
        return [_sanitize_json_value(item) for item in value]
    if isinstance(value, tuple):
        return [_sanitize_json_value(item) for item in value]
    if isinstance(value, str):
        return _redact_secrets_in_text(value)
    return value


def _parse_iso_utc(raw: str) -> Optional[datetime]:
    cleaned = raw.strip()
    if not cleaned:
        return None
    normalized = f"{cleaned[:-1]}+00:00" if cleaned.endswith("Z") else cleaned
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _format_relative_age(updated_at: str, *, now: Optional[datetime] = None) -> str:
    dt = _parse_iso_utc(updated_at)
    if dt is None:
        return updated_at
    ref = now if now is not None else datetime.now(timezone.utc)
    delta_s = max(0, int((ref - dt).total_seconds()))
    if delta_s < 60:
        return "just now"
    if delta_s < 3600:
        return f"{delta_s // 60}m ago"
    if delta_s < 86400:
        return f"{delta_s // 3600}h ago"
    return f"{delta_s // 86400}d ago"


def _session_sort_key(session: SavedTuiSession) -> tuple[int, float, str, str]:
    dt = _parse_iso_utc(session.updated_at)
    if dt is not None:
        return (1, dt.timestamp(), session.updated_at, session.session_id)
    return (0, 0.0, session.updated_at, session.session_id)


@dataclass(frozen=True, slots=True)
class SavedTuiSession:
    """Immutable persisted Hillclimb TUI conversation snapshot."""

    session_id: str
    created_at: str
    updated_at: str
    title: str
    model: Optional[str] = None
    effort: Optional[str] = None
    active_run_id: Optional[str] = None
    last_response_id: Optional[str] = None
    history: tuple[dict[str, Any], ...] = ()
    transcript: tuple[str, ...] = ()
    usage: dict[str, Any] = field(default_factory=dict)
    pinned_skills: tuple[str, ...] = ()
    approval_mode: str | None = None
    approval_workspace: str | None = None
    context_summary: str | None = None
    rex_panes: tuple[SavedRexPane, ...] = ()
    temper_delivery_receipts: tuple[str, ...] = ()
    codex_thread_id: str | None = None
    agent_handoff: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        _validate_session_id(self.session_id)
        if not isinstance(self.created_at, str) or not self.created_at.strip():
            raise ValueError("SavedTuiSession.created_at must be a non-empty string")
        if not isinstance(self.updated_at, str) or not self.updated_at.strip():
            raise ValueError("SavedTuiSession.updated_at must be a non-empty string")
        if not isinstance(self.title, str):
            raise TypeError("SavedTuiSession.title must be a string")
        for opt_field in ("model", "effort", "active_run_id", "last_response_id", "approval_workspace", "context_summary", "codex_thread_id"):
            val = getattr(self, opt_field)
            if val is not None and not isinstance(val, str):
                raise TypeError(f"SavedTuiSession.{opt_field} must be a string or None")
        if self.agent_handoff is not None and not isinstance(self.agent_handoff, dict):
            raise TypeError("SavedTuiSession.agent_handoff must be a dictionary or None")
        if self.approval_mode not in (None, "manual", "strict", "yolo"):
            raise ValueError("SavedTuiSession.approval_mode must be manual, strict, or yolo")
        if not isinstance(self.history, tuple) or any(
            not isinstance(item, dict) for item in self.history
        ):
            raise TypeError("SavedTuiSession.history must be a tuple of dicts")
        if not isinstance(self.transcript, tuple) or any(
            not isinstance(line, str) for line in self.transcript
        ):
            raise TypeError("SavedTuiSession.transcript must be a tuple of strings")
        if not isinstance(self.usage, dict):
            raise TypeError("SavedTuiSession.usage must be a dict")
        if not isinstance(self.pinned_skills, tuple) or any(
            not isinstance(skill, str) for skill in self.pinned_skills
        ):
            raise TypeError("SavedTuiSession.pinned_skills must be a tuple of strings")
        if not isinstance(self.rex_panes, tuple) or any(not isinstance(pane, SavedRexPane) for pane in self.rex_panes):
            raise TypeError("SavedTuiSession.rex_panes must be a tuple of saved Rex panes")
        if (
            not isinstance(self.temper_delivery_receipts, tuple)
            or len(self.temper_delivery_receipts) > MAX_TEMPER_DELIVERY_RECEIPTS
            or any(not isinstance(key, str) or not re.fullmatch(r"[0-9a-f]{64}", key)
                   for key in self.temper_delivery_receipts)
        ):
            raise ValueError("Invalid saved Temper delivery receipts")

    def to_dict(self) -> dict[str, Any]:
        """Serialize session into a JSON-safe dictionary with all secret fields stripped."""
        return {
            "schema_version": SESSION_SCHEMA_VERSION,
            "session_id": self.session_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "title": _redact_secrets_in_text(self.title),
            "model": self.model,
            "effort": self.effort,
            "active_run_id": self.active_run_id,
            "last_response_id": self.last_response_id,
            **({"codex_thread_id": self.codex_thread_id} if self.codex_thread_id else {}),
            **({"agent_handoff": _sanitize_json_value(self.agent_handoff)} if self.agent_handoff else {}),
            "history": [_sanitize_json_value(item) for item in self.history],
            "transcript": [_redact_secrets_in_text(line) for line in self.transcript],
            "usage": _sanitize_json_value(self.usage),
            "pinned_skills": list(self.pinned_skills),
            "rex_panes": [
                {key: value for key, value in asdict(pane).items() if key != "server_instance_id" or value is not None}
                for pane in self.rex_panes
            ],
            **({"temper_delivery_receipts": list(self.temper_delivery_receipts)} if self.temper_delivery_receipts else {}),
            "approval_mode": self.approval_mode,
            "approval_workspace": self.approval_workspace,
            "context_summary": (
                _redact_secrets_in_text(self.context_summary) if self.context_summary is not None else None
            ),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> SavedTuiSession:
        """Validate and construct a `SavedTuiSession` from a parsed JSON mapping."""
        if not isinstance(payload, Mapping):
            raise TypeError("Session payload must be a mapping")
        version = payload.get("schema_version", SESSION_SCHEMA_VERSION)
        if isinstance(version, bool) or not isinstance(version, int) or version != SESSION_SCHEMA_VERSION:
            raise ValueError(f"Unsupported session schema_version: {version!r}")

        raw_history = payload.get("history", ())
        if not isinstance(raw_history, (list, tuple)) or any(
            not isinstance(item, Mapping) for item in raw_history
        ):
            raise ValueError("Session 'history' must be a list of objects")

        raw_transcript = payload.get("transcript", ())
        if not isinstance(raw_transcript, (list, tuple)) or any(
            not isinstance(item, str) for item in raw_transcript
        ):
            raise ValueError("Session 'transcript' must be a list of strings")

        raw_usage = payload.get("usage", {})
        if not isinstance(raw_usage, Mapping):
            raise ValueError("Session 'usage' must be an object")

        raw_skills = payload.get("pinned_skills", ())
        if not isinstance(raw_skills, (list, tuple)) or any(
            not isinstance(item, str) for item in raw_skills
        ):
            raise ValueError("Session 'pinned_skills' must be a list of strings")

        raw_panes = payload.get("rex_panes", ())
        if not isinstance(raw_panes, (list, tuple)) or any(not isinstance(pane, dict) for pane in raw_panes):
            raise ValueError("Session 'rex_panes' must be a list of objects")
        try:
            panes = tuple(SavedRexPane(**pane) for pane in raw_panes)
        except TypeError as exc:
            raise ValueError("Invalid saved Rex pane fields") from exc
        raw_receipts = payload.get("temper_delivery_receipts", ())
        if not isinstance(raw_receipts, (list, tuple)):
            raise ValueError("Session Temper delivery receipts must be an array")

        return cls(
            session_id=_validate_session_id(payload.get("session_id")),
            created_at=str(payload.get("created_at") or ""),
            updated_at=str(payload.get("updated_at") or ""),
            title=payload.get("title") if isinstance(payload.get("title"), str) else "",
            model=payload.get("model"),
            effort=payload.get("effort"),
            active_run_id=payload.get("active_run_id"),
            last_response_id=payload.get("last_response_id"),
            codex_thread_id=payload.get("codex_thread_id"),
            agent_handoff=_sanitize_json_value(payload.get("agent_handoff")),
            history=tuple(_sanitize_json_value(dict(item)) for item in raw_history),
            transcript=tuple(raw_transcript),
            usage=_sanitize_json_value(dict(raw_usage)),
            pinned_skills=tuple(raw_skills),
            approval_mode=payload.get("approval_mode"),
            approval_workspace=payload.get("approval_workspace"),
            context_summary=payload.get("context_summary"),
            rex_panes=panes,
            temper_delivery_receipts=tuple(raw_receipts),
        )


def sessions_dir() -> Path:
    """Return the persistent TUI sessions directory (`$HILLCLIMB_HOME/sessions` or `~/.hillclimb/sessions`)."""
    configured = os.environ.get("HILLCLIMB_HOME", "").strip()
    base = Path(configured).expanduser() if configured else Path.home() / ".hillclimb"
    return base / "sessions"


def live_sessions_dir(*, root: Optional[Path] = None) -> Path:
    """Return the live opt-in session attach registry directory (`<sessions_dir>/live`)."""
    return _resolve_root(root) / "live"


def validate_session_id(session_id: object, *, allow_prefix: bool = False) -> str:
    """Validate a TUI session identifier (or prefix) and return the stripped ID."""
    return _validate_session_id(session_id, allow_prefix=allow_prefix)


def redact_secrets_in_text(text: str) -> str:
    """Redact bearer tokens, `/providers auth` secrets, and known provider env vars from text."""
    return _redact_secrets_in_text(text)


def sanitize_session_payload(value: Any) -> Any:
    """Recursively strip forbidden secret keys and redact secret strings in JSON-like values."""
    return _sanitize_json_value(value)


def new_session_id() -> str:
    """Generate a unique TUI session identifier (`ses_<12 hex>`)."""
    return f"ses_{uuid.uuid4().hex[:12]}"


def _resolve_root(root: Optional[Path]) -> Path:
    return (root if root is not None else sessions_dir()).expanduser()


def _read_session_file(path: Path) -> SavedTuiSession:
    if path.is_symlink():
        raise ValueError(f"Refusing symlinked session file: {path}")
    try:
        raw_text = path.read_text(encoding="utf-8")
        doc = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Failed to read session file {path}: {exc}") from exc
    return SavedTuiSession.from_dict(doc)


def save_session(session: SavedTuiSession, *, root: Optional[Path] = None) -> Path:
    """Atomically write `session` to `<root>/<session_id>.json` with `0o600` permissions."""
    if not isinstance(session, SavedTuiSession):
        raise TypeError("session must be a SavedTuiSession")
    directory = _resolve_root(root)
    if directory.is_symlink():
        raise ValueError(f"Refusing symlinked sessions directory: {directory}")
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(directory, 0o700)

    target = directory / f"{session.session_id}.json"
    if target.is_symlink():
        raise ValueError(f"Refusing to overwrite symlinked session file: {target}")

    payload = json.dumps(session.to_dict(), ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=directory)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return target


def load_session(session_id: str, *, root: Optional[Path] = None) -> SavedTuiSession:
    """Load a session by exact ID or unique prefix; fail closed if missing or ambiguous."""
    cleaned = _validate_session_id(session_id, allow_prefix=True)
    directory = _resolve_root(root)
    if not directory.exists():
        raise ValueError(f"Session not found: {cleaned!r}")
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(f"Invalid sessions directory: {directory}")

    exact = directory / f"{cleaned}.json"
    if exact.is_symlink():
        raise ValueError(f"Refusing symlinked session file: {exact}")
    if exact.is_file():
        return _read_session_file(exact)

    matches = sorted(
        entry
        for entry in directory.iterdir()
        if not entry.name.startswith(".")
        and entry.suffix == ".json"
        and entry.stem.startswith(cleaned)
    )
    if not matches:
        raise ValueError(f"Session not found: {cleaned!r}")
    if len(matches) > 1:
        matched_ids = ", ".join(entry.stem for entry in matches[:5])
        raise ValueError(f"Ambiguous session prefix {cleaned!r}; matches: {matched_ids}")
    return _read_session_file(matches[0])


def list_sessions(
    *,
    limit: int = 20,
    root: Optional[Path] = None,
    quarantined: Optional[list[QuarantinedSessionFile]] = None,
) -> list[SavedTuiSession]:
    """List saved sessions sorted newest `updated_at` first, quarantining invalid `*.json` entries individually."""
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError(f"limit must be an integer >= 1, got {limit!r}")
    directory = _resolve_root(root)
    if not directory.exists():
        return []
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(f"Invalid sessions directory: {directory}")

    sessions: list[SavedTuiSession] = []
    bad_entries: list[QuarantinedSessionFile] = []
    for entry in sorted(directory.iterdir(), key=lambda p: p.name):
        if entry.name.startswith(".") or entry.suffix != ".json":
            continue
        try:
            sessions.append(_read_session_file(entry))
        except (ValueError, TypeError) as exc:
            bad_entries.append(QuarantinedSessionFile(path=entry, reason=str(exc)))
    if bad_entries:
        if quarantined is not None:
            quarantined.extend(bad_entries)
        preview = "; ".join(f"{item.path.name} ({item.reason})" for item in bad_entries[:5])
        _LOGGER.warning(
            "Quarantined %d invalid session file(s) in %s: %s",
            len(bad_entries),
            directory,
            preview,
            extra={
                "quarantined_count": len(bad_entries),
                "quarantined_files": [item.path.name for item in bad_entries],
                "sessions_dir": str(directory),
            },
        )
    sessions.sort(key=_session_sort_key, reverse=True)
    return sessions[:limit]


def _call_input(input_fn: Callable[..., str], prompt: str) -> str:
    try:
        sig = inspect.signature(input_fn)
    except (TypeError, ValueError):
        return input_fn(prompt)
    takes_positional = any(
        param.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.VAR_POSITIONAL,
        )
        for param in sig.parameters.values()
    )
    return input_fn(prompt) if takes_positional else input_fn()


def _format_picker_row(idx: int, session: SavedTuiSession) -> str:
    age = _format_relative_age(session.updated_at)
    model_str = session.model or "default"
    parts = [age, model_str]
    if session.active_run_id:
        run_id = session.active_run_id.strip()
        short_run = run_id if len(run_id) <= 20 else f"{run_id[:16]}…"
        parts.append(short_run)
    single_line_title = " ".join(session.title.split())
    if not single_line_title:
        single_line_title = "untitled"
    if len(single_line_title) > 48:
        single_line_title = f"{single_line_title[:45]}..."
    parts.append(f'"{single_line_title}"')
    return f"[{idx}] {' · '.join(parts)}"


def pick_session_interactive(
    sessions: Sequence[SavedTuiSession],
    *,
    input_fn: Optional[Callable[..., str]] = None,
    output_fn: Optional[Callable[[str], Any]] = None,
) -> Optional[SavedTuiSession]:
    """Render a compact numbered session picker; Enter selects `#1`, `n` starts a new session."""
    read_input = input_fn if input_fn is not None else builtins.input
    write_output = output_fn if output_fn is not None else builtins.print
    if not sessions:
        write_output("No saved TUI sessions found; starting a new session.")
        return None

    for idx, session in enumerate(sessions, start=1):
        write_output(_format_picker_row(idx, session))
    write_output("[n] New session")

    prompt = "Select session [1] (or 'n' for new): "
    last_choice = ""
    for _ in range(3):
        try:
            raw_choice = _call_input(read_input, prompt)
        except EOFError:
            return None
        choice = raw_choice.strip()
        last_choice = choice
        if choice == "":
            return sessions[0]
        if choice.lower() in {"n", "new"}:
            return None
        if choice.isdigit():
            selected_idx = int(choice)
            if 1 <= selected_idx <= len(sessions):
                return sessions[selected_idx - 1]
        write_output(
            f"Invalid selection {choice!r}; enter 1-{len(sessions)}, Enter for 1, or 'n' for new."
        )
    raise ValueError(f"Invalid session selection: {last_choice!r}")


def _resolve_hillclimb_executable() -> str:
    """Return a copy-pasteable `hillclimb` executable, so a printed resume hint runs as pasted.

    Repo launchers export `HILLCLIMB_LAUNCHER` (absolute path to the script the user invoked); it wins unless
    the `hillclimb` on PATH already resolves to it. Otherwise `hillclimb` if on the user's PATH, else the
    local wrapper.
    """
    which_exe = shutil.which("hillclimb")
    launcher = os.environ.get("HILLCLIMB_LAUNCHER", "").strip()
    if launcher and not (which_exe and Path(which_exe).resolve() == Path(launcher).expanduser().resolve()):
        return shlex.quote(launcher)
    if which_exe is not None:
        resolved_which = str(Path(which_exe).resolve())
        venv_prefix = str(Path(sys.prefix).resolve())
        in_ephemeral_venv = (
            resolved_which.startswith(venv_prefix + os.sep)
            or "/.venv/" in resolved_which
            or "/.cache/uv/" in resolved_which
        )
        if not in_ephemeral_venv:
            return "hillclimb"
    candidates: list[Path] = []
    try:
        src = _launcher_mod.local_source()
    except (OSError, RuntimeError, ValueError) as exc:
        _LOGGER.debug("Unable to locate local checkout launcher: %s", exc)
        src = None
    if src is not None:
        candidates.append(src / ".hillclimb" / "bin" / "hillclimb")
        candidates.append(src / "hillclimb")
    argv0 = sys.argv[0] if sys.argv else ""
    if argv0 and Path(argv0).name == "hillclimb":
        cand_argv = Path(argv0).expanduser().resolve()
        if "/.venv/" not in str(cand_argv) and "/.cache/uv/" not in str(cand_argv):
            candidates.append(cand_argv)
    home_str = str(Path.home())
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            raw = str(cand)
            if raw.startswith(home_str + os.sep) and " " not in raw:
                return "~/" + raw[len(home_str) + 1 :]
            return shlex.quote(raw)
    return "hillclimb"


def format_resume_command(
    session_id: str,
    *,
    url: Optional[str] = None,
    cloud_url: Optional[str] = None,
    sources_config: Optional[Path] = None,
    pi_autoresearch: bool = False,
    agent_model: Optional[str] = None,
    executable: Optional[str] = None,
    rex_panel_mode: str = "auto",
    theme: str = "auto",
    enable_mcp_attach: bool = False,
    dev_mode: bool = False,
    cloud_backend: Optional[str] = None,
) -> str:
    """Build a copy-pasteable `<hillclimb> tui ... --resume <session_id>` CLI command."""
    cleaned_id = _validate_session_id(session_id)
    exe = executable.strip() if isinstance(executable, str) and executable.strip() else _resolve_hillclimb_executable()
    parts = [exe, "tui"]
    if pi_autoresearch:
        parts.append("--piautoresearch")
    if dev_mode:
        parts.append("--dev")
    if enable_mcp_attach:
        parts.append("--enable-mcp-attach")
    if theme in {"light", "dark"}:
        parts.extend(["--theme", theme])
    if rex_panel_mode == "embedded":
        parts.extend(["--rex-panels", "embedded"])
    if url is not None and url.strip():
        parts.extend(["--url", shlex.quote(url.strip())])
    if cloud_backend is not None and cloud_backend.strip():
        parts.extend(["--cloud-backend", shlex.quote(cloud_backend.strip())])
    elif cloud_url is not None and cloud_url.strip():
        parts.extend(["--cloud-url", shlex.quote(cloud_url.strip())])
    if sources_config is not None:
        parts.extend(["--sources-config", shlex.quote(str(sources_config))])
    if agent_model is not None and agent_model.strip():
        parts.extend(["--agent-model", shlex.quote(agent_model.strip())])
    parts.extend(["--resume", shlex.quote(cleaned_id)])
    return " ".join(parts)
