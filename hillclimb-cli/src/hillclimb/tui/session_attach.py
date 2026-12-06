"""Opt-in local live TUI session attach service, registry, and cursor-based transcript log.

Follows SynthStyle:
- `from __future__ import annotations` and explicit `__all__`.
- Frozen value objects (`slots=True`) with `__post_init__` invariants.
- Loopback-only (`127.0.0.1`) HTTP transport authenticated with a per-session bearer token
  stored atomically at `0o600` inside a `0o700` `<sessions_dir>/live/` directory.
- Fail-closed on missing, dead, symlinked, unauthorized, read-only, or queue-full sessions.
- Never leaks bearer tokens or provider secrets in discovery or transcript payloads.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
import errno
import hmac
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
import secrets
import socket
import tempfile
import threading
from typing import Any, Optional
import urllib.error
import urllib.parse
import urllib.request
import uuid

from .session_store import (
    live_sessions_dir,
    redact_secrets_in_text,
    sanitize_session_payload,
    validate_session_id,
)

__all__ = [
    "ATTACH_CAPABILITIES",
    "ATTACH_SCHEMA_VERSION",
    "AttributedPrompt",
    "DEFAULT_ATTACH_TIMEOUT_SECONDS",
    "DEFAULT_TRANSCRIPT_PAGE_LIMIT",
    "LiveSessionAttachServer",
    "LiveSessionHandle",
    "LiveSessionInfo",
    "MAX_TRANSCRIPT_PAGE_LIMIT",
    "PromptSubmissionReceipt",
    "SessionAttachError",
    "SessionQueueFullError",
    "SessionTranscriptLog",
    "TranscriptEntry",
    "TranscriptPage",
    "is_pid_alive",
    "list_live_sessions",
    "read_live_transcript",
    "submit_live_prompt",
]

ATTACH_SCHEMA_VERSION = 1
ATTACH_CAPABILITIES: tuple[str, ...] = ("read_transcript", "submit_prompt")
DEFAULT_TRANSCRIPT_PAGE_LIMIT = 50
MAX_TRANSCRIPT_PAGE_LIMIT = 200
DEFAULT_ATTACH_TIMEOUT_SECONDS = 5.0
_MAX_PROMPT_CHARS = 32_768
_MAX_AUTHOR_CHARS = 128
_MAX_IDEMPOTENCY_ENTRIES = 256
_MAX_HTTP_BODY_BYTES = 256 * 1024
_ATTACH_SOCKET_TIMEOUT_SECONDS = 2.0
_VALID_TURN_STATES = frozenset({"idle", "queued", "running", "waiting_for_approval", "closed"})
_LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class _InFlightOperation:
    """Per-operation_id in-flight reservation preventing duplicate concurrent execution."""

    done: threading.Event
    receipt: Optional[PromptSubmissionReceipt] = None
    error: Optional[BaseException] = None


class _AttachHTTPServer(ThreadingHTTPServer):
    """Loopback HTTP server that never deadlocks teardown on idle/keep-alive sockets."""

    daemon_threads = True
    block_on_close = False
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
    ) -> None:
        super().__init__(server_address, handler_cls)
        self._active_sockets_lock = threading.Lock()
        self._active_sockets: set[socket.socket] = set()

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        with self._active_sockets_lock:
            self._active_sockets.add(request)
        try:
            super().process_request_thread(request, client_address)
        finally:
            with self._active_sockets_lock:
                self._active_sockets.discard(request)

    def close_active_connections(self) -> None:
        with self._active_sockets_lock:
            active = tuple(self._active_sockets)
        for sock in active:
            if sock.fileno() == -1:
                continue
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError as exc:
                if exc.errno not in {errno.ENOTCONN, errno.EBADF, errno.EPIPE, errno.ECONNRESET}:
                    _LOGGER.debug("Socket shutdown failed during attach server teardown: %s", exc)
            try:
                sock.close()
            except OSError as exc:
                _LOGGER.debug("Socket close failed during attach server teardown: %s", exc)


class SessionAttachError(ValueError):
    """Fail-closed error raised when a live session attach operation cannot succeed."""


class SessionQueueFullError(SessionAttachError):
    """Raised when a live session's shared prompt queue is at capacity."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_cursor(value: int | str) -> int:
    if isinstance(value, bool):
        raise SessionAttachError("after_cursor must be a non-negative integer or integer string")
    if isinstance(value, int):
        if value < 0:
            raise SessionAttachError(f"after_cursor must be >= 0, got {value}")
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped or not stripped.isdigit():
            raise SessionAttachError(f"after_cursor must be a non-negative integer string, got {value!r}")
        return int(stripped)
    raise SessionAttachError(f"after_cursor must be an int or string, got {type(value).__name__}")


def _validate_limit(limit: object, *, maximum: int = MAX_TRANSCRIPT_PAGE_LIMIT) -> int:
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= maximum:
        raise SessionAttachError(f"limit must be an integer between 1 and {maximum}, got {limit!r}")
    return limit


def _validate_non_empty_text(value: object, *, field_name: str, max_chars: int) -> str:
    if not isinstance(value, str):
        raise SessionAttachError(f"{field_name} must be a string")
    cleaned = value.strip()
    if not cleaned:
        raise SessionAttachError(f"{field_name} must be non-empty")
    if len(cleaned) > max_chars:
        raise SessionAttachError(f"{field_name} exceeds maximum length of {max_chars} characters")
    return cleaned


def is_pid_alive(pid: int) -> bool:
    """Return True if a local process with `pid` is alive."""
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


@dataclass(frozen=True, slots=True)
class AttributedPrompt:
    """One attributed external prompt enqueued into a live TUI session."""

    turn_id: str
    text: str
    author: str
    client_id: str
    submitted_at: str
    operation_id: Optional[str] = None

    def __post_init__(self) -> None:
        _validate_non_empty_text(self.turn_id, field_name="turn_id", max_chars=64)
        _validate_non_empty_text(self.text, field_name="text", max_chars=_MAX_PROMPT_CHARS)
        _validate_non_empty_text(self.author, field_name="author", max_chars=_MAX_AUTHOR_CHARS)
        _validate_non_empty_text(self.client_id, field_name="client_id", max_chars=_MAX_AUTHOR_CHARS)
        _validate_non_empty_text(self.submitted_at, field_name="submitted_at", max_chars=64)
        if self.operation_id is not None:
            _validate_non_empty_text(self.operation_id, field_name="operation_id", max_chars=128)


@dataclass(frozen=True, slots=True)
class PromptSubmissionReceipt:
    """Receipt returned when an external client submits a prompt to a live TUI session."""

    session_id: str
    turn_id: str
    status: str
    author: str
    client_id: str
    queue_position: int
    turn_state: str
    pending_approvals: int = 0
    operation_id: Optional[str] = None

    def __post_init__(self) -> None:
        validate_session_id(self.session_id)
        _validate_non_empty_text(self.turn_id, field_name="turn_id", max_chars=64)
        if self.status not in ("queued", "running", "duplicate"):
            raise SessionAttachError(f"Invalid submission status: {self.status!r}")
        _validate_non_empty_text(self.author, field_name="author", max_chars=_MAX_AUTHOR_CHARS)
        _validate_non_empty_text(self.client_id, field_name="client_id", max_chars=_MAX_AUTHOR_CHARS)
        if isinstance(self.queue_position, bool) or not isinstance(self.queue_position, int) or self.queue_position < 0:
            raise SessionAttachError(f"queue_position must be >= 0, got {self.queue_position!r}")
        if self.turn_state not in _VALID_TURN_STATES:
            raise SessionAttachError(f"Invalid turn_state: {self.turn_state!r}")
        if isinstance(self.pending_approvals, bool) or not isinstance(self.pending_approvals, int) or self.pending_approvals < 0:
            raise SessionAttachError(f"pending_approvals must be >= 0, got {self.pending_approvals!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "turn_id": self.turn_id,
            "status": self.status,
            "author": redact_secrets_in_text(self.author),
            "client_id": redact_secrets_in_text(self.client_id),
            "queue_position": self.queue_position,
            "turn_state": self.turn_state,
            "pending_approvals": self.pending_approvals,
            "operation_id": self.operation_id,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> PromptSubmissionReceipt:
        return cls(
            session_id=validate_session_id(payload.get("session_id")),
            turn_id=str(payload.get("turn_id") or ""),
            status=str(payload.get("status") or ""),
            author=str(payload.get("author") or ""),
            client_id=str(payload.get("client_id") or ""),
            queue_position=int(payload.get("queue_position", 0)),
            turn_state=str(payload.get("turn_state") or "idle"),
            pending_approvals=int(payload.get("pending_approvals", 0)),
            operation_id=str(payload["operation_id"]) if payload.get("operation_id") is not None else None,
        )


@dataclass(frozen=True, slots=True)
class TranscriptEntry:
    """One cursor-indexed, secret-redacted entry in a live session transcript."""

    seq: int
    timestamp: str
    speaker: str
    text: str
    author: Optional[str] = None
    client_id: Optional[str] = None
    turn_id: Optional[str] = None
    kind: str = "message"

    def __post_init__(self) -> None:
        if isinstance(self.seq, bool) or not isinstance(self.seq, int) or self.seq < 1:
            raise SessionAttachError(f"TranscriptEntry.seq must be >= 1, got {self.seq!r}")
        if not isinstance(self.timestamp, str) or not self.timestamp.strip():
            raise SessionAttachError("TranscriptEntry.timestamp must be a non-empty string")
        if not isinstance(self.speaker, str) or not self.speaker.strip():
            raise SessionAttachError("TranscriptEntry.speaker must be a non-empty string")
        if not isinstance(self.text, str):
            raise SessionAttachError("TranscriptEntry.text must be a string")

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "timestamp": self.timestamp,
            "speaker": self.speaker,
            "text": redact_secrets_in_text(self.text),
            "author": redact_secrets_in_text(self.author) if self.author is not None else None,
            "client_id": redact_secrets_in_text(self.client_id) if self.client_id is not None else None,
            "turn_id": self.turn_id,
            "kind": self.kind,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> TranscriptEntry:
        return cls(
            seq=int(payload["seq"]),
            timestamp=str(payload.get("timestamp") or ""),
            speaker=str(payload.get("speaker") or ""),
            text=str(payload.get("text") or ""),
            author=str(payload["author"]) if payload.get("author") is not None else None,
            client_id=str(payload["client_id"]) if payload.get("client_id") is not None else None,
            turn_id=str(payload["turn_id"]) if payload.get("turn_id") is not None else None,
            kind=str(payload.get("kind") or "message"),
        )


@dataclass(frozen=True, slots=True)
class TranscriptPage:
    """Cursor-paginated slice of a live session transcript."""

    session_id: str
    entries: tuple[TranscriptEntry, ...]
    after_cursor: int
    next_cursor: int
    has_more: bool
    turn_state: str = "idle"
    pending_approvals: int = 0

    def __post_init__(self) -> None:
        validate_session_id(self.session_id)
        if not isinstance(self.entries, tuple):
            raise SessionAttachError("TranscriptPage.entries must be a tuple")
        if isinstance(self.after_cursor, bool) or not isinstance(self.after_cursor, int) or self.after_cursor < 0:
            raise SessionAttachError("TranscriptPage.after_cursor must be >= 0")
        if isinstance(self.next_cursor, bool) or not isinstance(self.next_cursor, int) or self.next_cursor < self.after_cursor:
            raise SessionAttachError("TranscriptPage.next_cursor must be >= after_cursor")
        if not isinstance(self.has_more, bool):
            raise SessionAttachError("TranscriptPage.has_more must be a bool")
        if self.turn_state not in _VALID_TURN_STATES:
            raise SessionAttachError(f"Invalid turn_state: {self.turn_state!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "entries": [entry.to_dict() for entry in self.entries],
            "after_cursor": self.after_cursor,
            "next_cursor": self.next_cursor,
            "has_more": self.has_more,
            "turn_state": self.turn_state,
            "pending_approvals": self.pending_approvals,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> TranscriptPage:
        raw_entries = payload.get("entries", ())
        if not isinstance(raw_entries, (list, tuple)):
            raise SessionAttachError("TranscriptPage.entries must be a list")
        entries = tuple(TranscriptEntry.from_dict(item) for item in raw_entries if isinstance(item, Mapping))
        return cls(
            session_id=validate_session_id(payload.get("session_id")),
            entries=entries,
            after_cursor=int(payload.get("after_cursor", 0)),
            next_cursor=int(payload.get("next_cursor", 0)),
            has_more=bool(payload.get("has_more", False)),
            turn_state=str(payload.get("turn_state") or "idle"),
            pending_approvals=int(payload.get("pending_approvals", 0)),
        )


@dataclass(frozen=True, slots=True)
class LiveSessionInfo:
    """Public, secret-free discovery metadata for a live attachable TUI session."""

    session_id: str
    pid: int
    model: Optional[str] = None
    active_run_id: Optional[str] = None
    title: str = "TUI session"
    turn_state: str = "idle"
    queue_depth: int = 0
    queue_capacity: int = 20
    pending_approvals: int = 0
    capabilities: tuple[str, ...] = ATTACH_CAPABILITIES
    approval_mode: Optional[str] = None
    started_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        validate_session_id(self.session_id)
        if isinstance(self.pid, bool) or not isinstance(self.pid, int) or self.pid <= 0:
            raise SessionAttachError(f"LiveSessionInfo.pid must be a positive int, got {self.pid!r}")
        if self.turn_state not in _VALID_TURN_STATES:
            raise SessionAttachError(f"Invalid turn_state: {self.turn_state!r}")
        if not isinstance(self.capabilities, tuple) or any(not isinstance(c, str) for c in self.capabilities):
            raise SessionAttachError("LiveSessionInfo.capabilities must be a tuple of strings")

    def to_dict(self) -> dict[str, Any]:
        return sanitize_session_payload(
            {
                "session_id": self.session_id,
                "pid": self.pid,
                "pid_alive": is_pid_alive(self.pid),
                "model": self.model,
                "active_run_id": self.active_run_id,
                "title": redact_secrets_in_text(self.title),
                "turn_state": self.turn_state,
                "queue_depth": self.queue_depth,
                "queue_capacity": self.queue_capacity,
                "pending_approvals": self.pending_approvals,
                "capabilities": list(self.capabilities),
                "approval_mode": self.approval_mode,
                "started_at": self.started_at,
                "updated_at": self.updated_at,
            }
        )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> LiveSessionInfo:
        raw_caps = payload.get("capabilities", ATTACH_CAPABILITIES)
        caps = tuple(str(c) for c in raw_caps) if isinstance(raw_caps, (list, tuple)) else ATTACH_CAPABILITIES
        return cls(
            session_id=validate_session_id(payload.get("session_id")),
            pid=int(payload["pid"]),
            model=str(payload["model"]) if payload.get("model") is not None else None,
            active_run_id=str(payload["active_run_id"]) if payload.get("active_run_id") is not None else None,
            title=str(payload.get("title") or "TUI session"),
            turn_state=str(payload.get("turn_state") or "idle"),
            queue_depth=int(payload.get("queue_depth", 0)),
            queue_capacity=int(payload.get("queue_capacity", 20)),
            pending_approvals=int(payload.get("pending_approvals", 0)),
            capabilities=caps,
            approval_mode=str(payload["approval_mode"]) if payload.get("approval_mode") is not None else None,
            started_at=str(payload.get("started_at") or ""),
            updated_at=str(payload.get("updated_at") or ""),
        )


@dataclass(frozen=True, slots=True)
class LiveSessionHandle:
    """On-disk `0o600` local attach handle for one running TUI session (never exposed directly)."""

    session_id: str
    pid: int
    host: str
    port: int
    bearer_token: str
    capabilities: tuple[str, ...] = ATTACH_CAPABILITIES
    started_at: str = ""
    schema_version: int = ATTACH_SCHEMA_VERSION

    def __post_init__(self) -> None:
        validate_session_id(self.session_id)
        if self.schema_version != ATTACH_SCHEMA_VERSION:
            raise SessionAttachError(f"Unsupported attach schema_version: {self.schema_version!r}")
        if isinstance(self.pid, bool) or not isinstance(self.pid, int) or self.pid <= 0:
            raise SessionAttachError(f"LiveSessionHandle.pid must be positive, got {self.pid!r}")
        if self.host != "127.0.0.1":
            raise SessionAttachError(f"LiveSessionHandle.host must be 127.0.0.1, got {self.host!r}")
        if isinstance(self.port, bool) or not isinstance(self.port, int) or not 1 <= self.port <= 65535:
            raise SessionAttachError(f"LiveSessionHandle.port must be in 1..65535, got {self.port!r}")
        if not isinstance(self.bearer_token, str) or len(self.bearer_token) < 16:
            raise SessionAttachError("LiveSessionHandle.bearer_token must be at least 16 characters")

    def to_disk_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "session_id": self.session_id,
            "pid": self.pid,
            "host": self.host,
            "port": self.port,
            "bearer_token": self.bearer_token,
            "capabilities": list(self.capabilities),
            "started_at": self.started_at,
        }

    @classmethod
    def from_disk_dict(cls, payload: Mapping[str, Any]) -> LiveSessionHandle:
        if not isinstance(payload, Mapping):
            raise SessionAttachError("Attach handle payload must be a mapping")
        raw_caps = payload.get("capabilities", ATTACH_CAPABILITIES)
        caps = tuple(str(c) for c in raw_caps) if isinstance(raw_caps, (list, tuple)) else ATTACH_CAPABILITIES
        return cls(
            schema_version=int(payload.get("schema_version", 0)),
            session_id=validate_session_id(payload.get("session_id")),
            pid=int(payload.get("pid", 0)),
            host=str(payload.get("host") or ""),
            port=int(payload.get("port", 0)),
            bearer_token=str(payload.get("bearer_token") or ""),
            capabilities=caps,
            started_at=str(payload.get("started_at") or ""),
        )


class SessionTranscriptLog:
    """Thread-safe, append-only, cursor-indexed transcript log with secret redaction."""

    def __init__(self, *, max_entries: int = 4000) -> None:
        if isinstance(max_entries, bool) or not isinstance(max_entries, int) or max_entries < 1:
            raise ValueError(f"max_entries must be >= 1, got {max_entries!r}")
        self._lock = threading.Lock()
        self._entries: list[TranscriptEntry] = []
        self._next_seq = 1
        self._max_entries = max_entries
        self._extra_secrets: set[str] = set()

    def register_redacted_secret(self, secret: str) -> None:
        """Register an additional secret string (such as a session bearer token) to redact."""
        cleaned = secret.strip()
        if len(cleaned) >= 8:
            with self._lock:
                self._extra_secrets.add(cleaned)

    def _redact(self, text: str) -> str:
        cleaned = redact_secrets_in_text(text)
        with self._lock:
            extras = tuple(self._extra_secrets)
        for secret in extras:
            if secret in cleaned:
                cleaned = cleaned.replace(secret, "[REDACTED]")
        return cleaned

    def append(
        self,
        speaker: str,
        text: str,
        *,
        author: Optional[str] = None,
        client_id: Optional[str] = None,
        turn_id: Optional[str] = None,
        kind: str = "message",
        timestamp: Optional[str] = None,
    ) -> TranscriptEntry:
        """Append one sanitized entry and return it with its assigned monotonic cursor `seq`."""
        clean_text = self._redact(text)
        clean_author = self._redact(author) if author is not None else None
        clean_client = self._redact(client_id) if client_id is not None else None
        ts = timestamp if timestamp else _utc_now_iso()
        with self._lock:
            entry = TranscriptEntry(
                seq=self._next_seq,
                timestamp=ts,
                speaker=speaker.strip() or "System",
                text=clean_text,
                author=clean_author,
                client_id=clean_client,
                turn_id=turn_id,
                kind=kind,
            )
            self._next_seq += 1
            self._entries.append(entry)
            if len(self._entries) > self._max_entries:
                del self._entries[: len(self._entries) - self._max_entries]
            return entry

    def read_page(
        self,
        *,
        after_cursor: int | str = 0,
        limit: int = DEFAULT_TRANSCRIPT_PAGE_LIMIT,
    ) -> tuple[tuple[TranscriptEntry, ...], int, bool]:
        """Return `(entries, next_cursor, has_more)` strictly after `after_cursor`."""
        cursor = _parse_cursor(after_cursor)
        bounded_limit = _validate_limit(limit)
        with self._lock:
            matching = [entry for entry in self._entries if entry.seq > cursor]
        page = tuple(matching[:bounded_limit])
        next_cursor = page[-1].seq if page else cursor
        has_more = len(matching) > bounded_limit
        return page, next_cursor, has_more


def _write_handle_file(handle: LiveSessionHandle, *, root: Optional[Path] = None) -> Path:
    directory = live_sessions_dir(root=root)
    if directory.parent.is_symlink():
        raise SessionAttachError(f"Refusing symlinked sessions root: {directory.parent}")
    directory.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(directory.parent, 0o700)
    if directory.is_symlink():
        raise SessionAttachError(f"Refusing symlinked live sessions directory: {directory}")
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(directory, 0o700)

    target = directory / f"{handle.session_id}.json"
    if target.is_symlink():
        raise SessionAttachError(f"Refusing symlinked attach handle: {target}")

    payload = json.dumps(handle.to_disk_dict(), ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=directory)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_name, target)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return target


def _read_handle_file(path: Path) -> LiveSessionHandle:
    if path.is_symlink():
        raise SessionAttachError(f"Refusing symlinked attach handle: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SessionAttachError(f"Invalid attach handle {path}: {exc}") from exc
    return LiveSessionHandle.from_disk_dict(raw)


def _load_live_handle(session_id: str, *, root: Optional[Path] = None) -> LiveSessionHandle:
    cleaned_id = validate_session_id(session_id)
    directory = live_sessions_dir(root=root)
    if not directory.exists():
        raise SessionAttachError(f"No live attachable session found: {cleaned_id!r}")
    if directory.is_symlink() or not directory.is_dir():
        raise SessionAttachError(f"Invalid live sessions directory: {directory}")
    target = directory / f"{cleaned_id}.json"
    if target.is_symlink():
        raise SessionAttachError(f"Refusing symlinked attach handle: {target}")
    if not target.is_file():
        raise SessionAttachError(f"Live attachable session not found: {cleaned_id!r}")
    handle = _read_handle_file(target)
    if handle.session_id != cleaned_id:
        raise SessionAttachError(f"Attach handle session_id mismatch for {cleaned_id!r}")
    if not is_pid_alive(handle.pid):
        raise SessionAttachError(f"Live session {cleaned_id!r} (pid={handle.pid}) is no longer running")
    return handle


def _loopback_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _http_json_request(
    handle: LiveSessionHandle,
    *,
    method: str,
    path: str,
    body: Optional[Mapping[str, Any]] = None,
    timeout: float = DEFAULT_ATTACH_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    url = f"http://{handle.host}:{handle.port}{path}"
    headers = {
        "Authorization": f"Bearer {handle.bearer_token}",
        "Accept": "application/json",
    }
    data: Optional[bytes] = None
    if body is not None:
        data = json.dumps(dict(body), ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    opener = _loopback_opener()
    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = resp.read(_MAX_HTTP_BODY_BYTES)
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            err_body = exc.read(4096).decode("utf-8", errors="replace")
            parsed = json.loads(err_body)
            if isinstance(parsed, Mapping) and isinstance(parsed.get("error"), str):
                detail = parsed["error"]
            else:
                detail = err_body.strip()
        except Exception:
            detail = str(exc)
        if exc.code == HTTPStatus.CONFLICT:
            raise SessionQueueFullError(detail or "Session prompt queue is full") from exc
        raise SessionAttachError(
            f"Session attach request failed (HTTP {exc.code}): {detail or exc.reason}"
        ) from exc
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        raise SessionAttachError(f"Failed to reach live session {handle.session_id!r}: {exc}") from exc

    try:
        decoded = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SessionAttachError(f"Invalid JSON from live session {handle.session_id!r}: {exc}") from exc
    if not isinstance(decoded, dict):
        raise SessionAttachError(f"Unexpected response payload from live session {handle.session_id!r}")
    return decoded


class LiveSessionAttachServer:
    """Opt-in loopback HTTP attach server owned by a running TUI session."""

    def __init__(
        self,
        *,
        session_id: str,
        get_status: Callable[[], Mapping[str, Any]],
        transcript_log: SessionTranscriptLog,
        submit_prompt: Optional[Callable[[AttributedPrompt], PromptSubmissionReceipt]] = None,
        capabilities: Optional[tuple[str, ...]] = None,
        sessions_root: Optional[Path] = None,
        bearer_token: Optional[str] = None,
        pid: Optional[int] = None,
    ) -> None:
        self._session_id = validate_session_id(session_id)
        self._get_status = get_status
        self._transcript_log = transcript_log
        self._submit_prompt = submit_prompt
        default_caps = ATTACH_CAPABILITIES if submit_prompt is not None else ("read_transcript",)
        self._capabilities = tuple(capabilities) if capabilities is not None else default_caps
        self._sessions_root = sessions_root
        self._bearer_token = bearer_token if bearer_token is not None else secrets.token_urlsafe(32)
        if len(self._bearer_token) < 16:
            raise SessionAttachError("bearer_token must be at least 16 characters")
        self._transcript_log.register_redacted_secret(self._bearer_token)
        self._pid = pid if pid is not None else os.getpid()
        self._started_at = _utc_now_iso()

        self._lock = threading.Lock()
        self._operation_receipts: dict[str, PromptSubmissionReceipt] = {}
        self._inflight_operations: dict[str, _InFlightOperation] = {}
        self._httpd: Optional[_AttachHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._handle_path: Optional[Path] = None
        self._handle: Optional[LiveSessionHandle] = None
        self._closed = False

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def handle(self) -> Optional[LiveSessionHandle]:
        with self._lock:
            return self._handle

    @property
    def handle_path(self) -> Optional[Path]:
        with self._lock:
            return self._handle_path

    def _build_status_info(self) -> LiveSessionInfo:
        raw = dict(self._get_status())
        turn_state = str(raw.get("turn_state") or "idle")
        if turn_state not in _VALID_TURN_STATES:
            turn_state = "idle"
        return LiveSessionInfo(
            session_id=self._session_id,
            pid=self._pid,
            model=str(raw["model"]) if raw.get("model") is not None else None,
            active_run_id=str(raw["active_run_id"]) if raw.get("active_run_id") is not None else None,
            title=str(raw.get("title") or "TUI session"),
            turn_state=turn_state,
            queue_depth=max(0, int(raw.get("queue_depth", 0))),
            queue_capacity=max(1, int(raw.get("queue_capacity", 20))),
            pending_approvals=max(0, int(raw.get("pending_approvals", 0))),
            capabilities=self._capabilities,
            approval_mode=str(raw["approval_mode"]) if raw.get("approval_mode") is not None else None,
            started_at=self._started_at,
            updated_at=_utc_now_iso(),
        )

    def _duplicate_receipt(
        self,
        cached: PromptSubmissionReceipt,
        operation_id: str,
    ) -> PromptSubmissionReceipt:
        status_info = self._build_status_info()
        return PromptSubmissionReceipt(
            session_id=self._session_id,
            turn_id=cached.turn_id,
            status="duplicate",
            author=cached.author,
            client_id=cached.client_id,
            queue_position=cached.queue_position,
            turn_state=status_info.turn_state,
            pending_approvals=status_info.pending_approvals,
            operation_id=operation_id,
        )

    def _handle_submit(self, payload: Mapping[str, Any]) -> PromptSubmissionReceipt:
        if "submit_prompt" not in self._capabilities or self._submit_prompt is None:
            raise PermissionError("Session does not grant submit_prompt capability")
        prompt_text = _validate_non_empty_text(payload.get("prompt"), field_name="prompt", max_chars=_MAX_PROMPT_CHARS)
        author = _validate_non_empty_text(payload.get("author"), field_name="author", max_chars=_MAX_AUTHOR_CHARS)
        raw_client = payload.get("client_id")
        client_id = (
            _validate_non_empty_text(raw_client, field_name="client_id", max_chars=_MAX_AUTHOR_CHARS)
            if raw_client is not None
            else author
        )
        raw_op = payload.get("operation_id")
        operation_id = (
            _validate_non_empty_text(raw_op, field_name="operation_id", max_chars=128)
            if raw_op is not None
            else None
        )

        inflight_entry: Optional[_InFlightOperation] = None
        if operation_id is not None:
            while True:
                with self._lock:
                    cached = self._operation_receipts.get(operation_id)
                    existing_inflight: Optional[_InFlightOperation] = None
                    if cached is None:
                        existing_inflight = self._inflight_operations.get(operation_id)
                        if existing_inflight is None:
                            inflight_entry = _InFlightOperation(done=threading.Event())
                            self._inflight_operations[operation_id] = inflight_entry
                if cached is not None:
                    return self._duplicate_receipt(cached, operation_id)
                if existing_inflight is not None:
                    existing_inflight.done.wait()
                    if existing_inflight.receipt is not None:
                        return self._duplicate_receipt(existing_inflight.receipt, operation_id)
                    if existing_inflight.error is not None:
                        raise existing_inflight.error
                    continue
                break

        attributed = AttributedPrompt(
            turn_id=f"trn_{uuid.uuid4().hex[:10]}",
            text=prompt_text,
            author=author,
            client_id=client_id,
            submitted_at=_utc_now_iso(),
            operation_id=operation_id,
        )
        try:
            receipt = self._submit_prompt(attributed)
        except BaseException as exc:
            if operation_id is not None and inflight_entry is not None:
                with self._lock:
                    inflight_entry.error = exc
                    self._inflight_operations.pop(operation_id, None)
                    inflight_entry.done.set()
            raise

        if operation_id is not None and inflight_entry is not None:
            with self._lock:
                if len(self._operation_receipts) >= _MAX_IDEMPOTENCY_ENTRIES:
                    oldest = next(iter(self._operation_receipts))
                    self._operation_receipts.pop(oldest, None)
                self._operation_receipts[operation_id] = receipt
                inflight_entry.receipt = receipt
                self._inflight_operations.pop(operation_id, None)
                inflight_entry.done.set()
        return receipt

    def start(self) -> LiveSessionHandle:
        """Bind loopback server, start serving thread, and publish `0o600` attach handle."""
        with self._lock:
            if self._handle is not None:
                return self._handle
            self._closed = False

        owner = self

        class _AttachHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            timeout = _ATTACH_SOCKET_TIMEOUT_SECONDS

            def log_message(self, format: str, *args: object) -> None:
                del format, args

            def _send_json(self, status: HTTPStatus, payload: Mapping[str, Any]) -> None:
                encoded = json.dumps(dict(payload), ensure_ascii=False).encode("utf-8")
                self.close_connection = True
                self.send_response(int(status))
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(encoded)

            def _require_auth(self) -> bool:
                raw_auth = self.headers.get("Authorization", "")
                if not raw_auth.startswith("Bearer "):
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Missing or invalid bearer token"})
                    return False
                presented = raw_auth[len("Bearer ") :]
                if not hmac.compare_digest(presented, owner._bearer_token):
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Invalid bearer token"})
                    return False
                return True

            def do_GET(self) -> None:
                if not self._require_auth():
                    return
                parsed = urllib.parse.urlsplit(self.path)
                if parsed.path == "/v1/session/status":
                    info = owner._build_status_info()
                    self._send_json(HTTPStatus.OK, info.to_dict())
                    return
                if parsed.path == "/v1/session/transcript":
                    if "read_transcript" not in owner._capabilities:
                        self._send_json(HTTPStatus.FORBIDDEN, {"error": "read_transcript capability not granted"})
                        return
                    qs = urllib.parse.parse_qs(parsed.query)
                    raw_cursor = qs.get("after_cursor", ["0"])[0]
                    raw_limit = qs.get("limit", [str(DEFAULT_TRANSCRIPT_PAGE_LIMIT)])[0]
                    try:
                        cursor = _parse_cursor(raw_cursor)
                        if not raw_limit.strip().isdigit():
                            raise SessionAttachError(f"limit must be a positive integer, got {raw_limit!r}")
                        limit = _validate_limit(int(raw_limit.strip()))
                    except SessionAttachError as exc:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                        return
                    entries, next_cursor, has_more = owner._transcript_log.read_page(
                        after_cursor=cursor, limit=limit
                    )
                    info = owner._build_status_info()
                    page = TranscriptPage(
                        session_id=owner._session_id,
                        entries=entries,
                        after_cursor=cursor,
                        next_cursor=next_cursor,
                        has_more=has_more,
                        turn_state=info.turn_state,
                        pending_approvals=info.pending_approvals,
                    )
                    self._send_json(HTTPStatus.OK, page.to_dict())
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {parsed.path}"})

            def do_POST(self) -> None:
                if not self._require_auth():
                    return
                parsed = urllib.parse.urlsplit(self.path)
                if parsed.path != "/v1/session/prompts":
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {parsed.path}"})
                    return
                raw_len = self.headers.get("Content-Length", "0")
                try:
                    length = int(raw_len)
                except ValueError:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length"})
                    return
                if length < 0 or length > _MAX_HTTP_BODY_BYTES:
                    self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "Request body too large"})
                    return
                raw_body = self.rfile.read(length)
                try:
                    body = json.loads(raw_body.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON body: {exc}"})
                    return
                if not isinstance(body, Mapping):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Request body must be a JSON object"})
                    return
                try:
                    receipt = owner._handle_submit(body)
                except PermissionError as exc:
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": str(exc)})
                    return
                except SessionQueueFullError as exc:
                    self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
                    return
                except SessionAttachError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                except Exception as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.ACCEPTED, receipt.to_dict())

        httpd = _AttachHTTPServer(("127.0.0.1", 0), _AttachHandler)
        port = int(httpd.server_address[1])
        handle = LiveSessionHandle(
            session_id=self._session_id,
            pid=self._pid,
            host="127.0.0.1",
            port=port,
            bearer_token=self._bearer_token,
            capabilities=self._capabilities,
            started_at=self._started_at,
        )
        thread = threading.Thread(
            target=httpd.serve_forever,
            kwargs={"poll_interval": 0.1},
            name=f"hillclimb-attach-{self._session_id}",
            daemon=True,
        )
        thread.start()
        try:
            handle_path = _write_handle_file(handle, root=self._sessions_root)
        except Exception:
            httpd.shutdown()
            httpd.close_active_connections()
            httpd.server_close()
            raise

        with self._lock:
            self._httpd = httpd
            self._thread = thread
            self._handle = handle
            self._handle_path = handle_path
        return handle

    def close(self) -> None:
        """Stop the attach server and remove its on-disk handle file."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            httpd = self._httpd
            thread = self._thread
            handle_path = self._handle_path
            self._httpd = None
            self._thread = None
            self._handle = None
            self._handle_path = None

        if handle_path is not None and not handle_path.is_symlink():
            try:
                handle_path.unlink(missing_ok=True)
            except OSError as exc:
                _LOGGER.warning("Failed to remove live session handle %s: %s", handle_path, exc)
        if httpd is not None:
            try:
                httpd.shutdown()
            except OSError as exc:
                _LOGGER.debug("Attach server shutdown returned OS error: %s", exc)
            httpd.close_active_connections()
            try:
                httpd.server_close()
            except OSError as exc:
                _LOGGER.debug("Attach server socket close returned OS error: %s", exc)
        if thread is not None and thread.is_alive():
            thread.join(timeout=0.5)

    def __enter__(self) -> LiveSessionAttachServer:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb
        self.close()


def list_live_sessions(
    *,
    limit: int = 20,
    root: Optional[Path] = None,
    timeout: float = 2.0,
) -> list[LiveSessionInfo]:
    """Discover live, reachable opt-in TUI sessions; stale or dead handles are hidden."""
    bounded_limit = _validate_limit(limit, maximum=100)
    directory = live_sessions_dir(root=root)
    if not directory.exists():
        return []
    if directory.is_symlink() or not directory.is_dir():
        raise SessionAttachError(f"Invalid live sessions directory: {directory}")

    found: list[LiveSessionInfo] = []
    for entry in sorted(directory.iterdir()):
        if entry.name.startswith(".") or entry.suffix != ".json" or entry.is_symlink():
            continue
        try:
            handle = _read_handle_file(entry)
        except SessionAttachError:
            continue
        if not is_pid_alive(handle.pid):
            continue
        try:
            status_payload = _http_json_request(
                handle,
                method="GET",
                path="/v1/session/status",
                timeout=timeout,
            )
            found.append(LiveSessionInfo.from_dict(status_payload))
        except SessionAttachError:
            continue
        if len(found) >= bounded_limit:
            break
    found.sort(key=lambda item: (item.updated_at, item.session_id), reverse=True)
    return found


def read_live_transcript(
    session_id: str,
    *,
    after_cursor: int | str = 0,
    limit: int = DEFAULT_TRANSCRIPT_PAGE_LIMIT,
    root: Optional[Path] = None,
    timeout: float = DEFAULT_ATTACH_TIMEOUT_SECONDS,
) -> TranscriptPage:
    """Read cursor-paginated transcript entries from a live opt-in TUI session."""
    cursor = _parse_cursor(after_cursor)
    bounded_limit = _validate_limit(limit)
    handle = _load_live_handle(session_id, root=root)
    query = urllib.parse.urlencode({"after_cursor": str(cursor), "limit": str(bounded_limit)})
    payload = _http_json_request(
        handle,
        method="GET",
        path=f"/v1/session/transcript?{query}",
        timeout=timeout,
    )
    return TranscriptPage.from_dict(payload)


def submit_live_prompt(
    session_id: str,
    *,
    prompt: str,
    author: str,
    client_id: Optional[str] = None,
    operation_id: Optional[str] = None,
    root: Optional[Path] = None,
    timeout: float = DEFAULT_ATTACH_TIMEOUT_SECONDS,
) -> PromptSubmissionReceipt:
    """Submit an attributed prompt into a live opt-in TUI session's shared prompt queue."""
    clean_prompt = _validate_non_empty_text(prompt, field_name="prompt", max_chars=_MAX_PROMPT_CHARS)
    clean_author = _validate_non_empty_text(author, field_name="author", max_chars=_MAX_AUTHOR_CHARS)
    clean_client = (
        _validate_non_empty_text(client_id, field_name="client_id", max_chars=_MAX_AUTHOR_CHARS)
        if client_id is not None
        else clean_author
    )
    clean_op = (
        _validate_non_empty_text(operation_id, field_name="operation_id", max_chars=128)
        if operation_id is not None
        else None
    )
    handle = _load_live_handle(session_id, root=root)
    body: dict[str, Any] = {
        "prompt": clean_prompt,
        "author": clean_author,
        "client_id": clean_client,
    }
    if clean_op is not None:
        body["operation_id"] = clean_op
    payload = _http_json_request(
        handle,
        method="POST",
        path="/v1/session/prompts",
        body=body,
        timeout=timeout,
    )
    return PromptSubmissionReceipt.from_dict(payload)
