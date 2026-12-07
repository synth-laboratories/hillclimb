"""Per-run MCP session state, SSE watcher, and push notification dispatch."""

from __future__ import annotations

import re
import threading
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union
from uuid import UUID

import httpx

from ..client import Client, Event, HillclimbError, Run, _event_frames
from ..logs import TERMINAL_STATUSES, HttpClient, format_event_line
from ..run_id_errors import MCP_EXPECTED_FORM, MCP_NEXT_ACTION, InvalidRunIdError
from .wire_ids import decode_wire_run_id, now_rfc3339

_MAX_BUFFER_EVENTS = 500
_PROGRESS_MILESTONE_KINDS = frozenset(
    {
        "created",
        "generation_start",
        "settled",
        "cache_hit",
        "frontier_accepted",
        "frontier_rejected",
        "minibatch_rejected",
        "perfect_parent",
        "decision",
        "budget_warning",
        "budget_refused",
        "paused",
        "in_doubt",
        "reservation_breached",
        "completed",
        "cancelled",
        "cap_reached",
    }
)
_MESSAGE_EVENT_KINDS = frozenset(
    {
        "frontier_accepted",
        "budget_warning",
        "budget_refused",
        "in_doubt",
        "reservation_breached",
        "completed",
        "cancelled",
        "cap_reached",
    }
)
_TERMINAL_STATUSES = TERMINAL_STATUSES
_RESOURCE_URI_RE = re.compile(
    r"^hillclimb://runs/([0-9a-fA-F-]{36}|run_[A-Za-z0-9_-]{22})/(status|events|research-log|research-log\.jsonl|knowledge-brief|research-log-verify)$"
)


class _JsonRpcError(Exception):
    def __init__(self, code: int, message: str, *, data: Optional[object] = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data


@dataclass
class _RunSession:
    """Mutable per-run tracking state guarded by `lock` inside `McpServer`."""

    run_id: str
    run: Optional[Run]
    base_url: Optional[str]
    headers: dict[str, str]
    directory: Optional[Path]
    events: deque[dict[str, object]] = field(default_factory=lambda: deque(maxlen=_MAX_BUFFER_EVENTS))
    cursor: int = 0
    progress_tokens: set[Union[str, int]] = field(default_factory=set)
    latest_status: dict[str, object] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)
    condition: threading.Condition = field(init=False)
    stop_event: threading.Event = field(default_factory=threading.Event)
    watcher_thread: Optional[threading.Thread] = None
    stream_http: Optional[httpx.Client] = None
    autoresearch_session: Optional[Any] = None
    plan: Optional[Any] = None
    created_at: str = field(default_factory=now_rfc3339)
    labels: dict[str, str] = field(default_factory=dict)
    labels_revision: int = 1
    limits_revision: int = 0
    limits_overrides: dict[str, object] = field(default_factory=dict)
    messages: list[dict[str, object]] = field(default_factory=list)
    message_idempotency: dict[str, dict[str, object]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.condition = threading.Condition(self.lock)

    def open_client(self, *, timeout: float = 10.0) -> Union[Client, HttpClient]:
        if self.base_url is not None:
            return HttpClient(self.base_url, headers=self.headers, timeout=timeout)
        assert self.run is not None, "local run session requires a Run handle"
        return Client(self.run, timeout=timeout)


def _new_run_id() -> UUID:
    from ..cli import _new_run_id as cli_new_run_id

    return cli_new_run_id()


def _parse_uuid(value: object, *, field_name: str, require_v7: bool = False) -> UUID:
    if field_name == "run_id":
        try:
            if not isinstance(value, str) or not value.strip():
                raise ValueError("empty or non-string run_id")
            parsed = decode_wire_run_id(value)
        except (ValueError, TypeError):
            raise InvalidRunIdError(value, expected=MCP_EXPECTED_FORM, next_action=MCP_NEXT_ACTION) from None
    else:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field_name} must be a UUID string")
        try:
            parsed = UUID(value.strip())
        except ValueError as error:
            raise ValueError(f"{field_name} must be a valid UUID: {error}") from error
    if require_v7 and parsed.version != 7:
        raise ValueError(f"{field_name} must be a UUIDv7")
    return parsed


def _parse_resource_uri(uri: object) -> tuple[UUID, str]:
    if not isinstance(uri, str):
        raise _JsonRpcError(-32602, "resource uri must be a string")
    match = _RESOURCE_URI_RE.fullmatch(uri.strip())
    if match is None:
        raise _JsonRpcError(
            -32602,
            f"Unsupported resource URI {uri!r}; expected hillclimb://runs/{{run_id}}/(status|events|research-log|research-log.jsonl)",
        )
    run_id = _parse_uuid(match.group(1), field_name="run_id")
    kind = match.group(2)
    return run_id, kind


class _SessionWatcherMixin:
    """Session resolution, background SSE tailing, and push notification helpers."""

    _state_lock: threading.Lock
    _runs: dict[str, _RunSession]
    _subscriptions: set[str]
    _default_url: Optional[str]
    _default_headers: dict[str, str]
    _closed: bool

    def _emit_notification(self, method: str, params: Mapping[str, object]) -> None:
        raise NotImplementedError

    def _resolve_session(
        self,
        *,
        run_id_value: Optional[object] = None,
        directory_value: Optional[object] = None,
    ) -> _RunSession:
        directory = Path(str(directory_value)).expanduser().resolve() if directory_value is not None else None
        if run_id_value is not None:
            parsed = _parse_uuid(run_id_value, field_name="run_id")
            key = str(parsed)
            with self._state_lock:
                session = self._runs.get(key)
                if session is not None:
                    return session
                run = None if self._default_url is not None else Run.locate(parsed, directory)
                session = _RunSession(
                    run_id=key,
                    run=run,
                    base_url=self._default_url,
                    headers=dict(self._default_headers),
                    directory=directory or (run.directory if run else None),
                )
                self._runs[key] = session
                return session

        with self._state_lock:
            if len(self._runs) == 1:
                return next(iter(self._runs.values()))
            if len(self._runs) > 1:
                raise ValueError("Multiple runs are active; specify run_id")

        if self._default_url is not None:
            with HttpClient(self._default_url, headers=self._default_headers) as client:
                status = dict(client.status())
            parsed = _parse_uuid(status.get("run_id"), field_name="run_id")
            key = str(parsed)
            with self._state_lock:
                session = _RunSession(
                    run_id=key,
                    run=None,
                    base_url=self._default_url,
                    headers=dict(self._default_headers),
                    directory=Path(str(status["directory"])) if status.get("directory") else directory,
                    latest_status=status,
                )
                self._runs[key] = session
                return session

        raise ValueError("No active run; call run_launch or specify run_id")

    def _ensure_watcher(self, session: _RunSession) -> None:
        if session.autoresearch_session is not None:
            return
        with session.lock:
            if session.watcher_thread is not None and session.watcher_thread.is_alive():
                return
            if session.stop_event.is_set() or self._closed:
                return
            thread = threading.Thread(
                target=self._watch_sse,
                args=(session,),
                name=f"hillclimb-mcp-sse-{session.run_id[:8]}",
                daemon=True,
            )
            session.watcher_thread = thread
            thread.start()

    def _watch_sse(self, session: _RunSession) -> None:
        while not session.stop_event.is_set() and not self._closed:
            with session.lock:
                after_seq = session.cursor
            try:
                if session.base_url is not None:
                    http = httpx.Client(
                        base_url=session.base_url.rstrip("/"),
                        headers=session.headers,
                        timeout=None,
                        trust_env=False,
                    )
                else:
                    assert session.run is not None
                    http = httpx.Client(
                        base_url="http://localhost",
                        transport=httpx.HTTPTransport(uds=str(session.run.socket)),
                        timeout=None,
                        trust_env=False,
                    )
                with session.lock:
                    session.stream_http = http
                with http:
                    with http.stream(
                        "GET", "/v1/events", headers={"Last-Event-ID": str(after_seq)}
                    ) as response:
                        if response.is_error:
                            response.read()
                            raise HillclimbError(f"HTTP {response.status_code}: {response.text}")
                        for frame in _event_frames(response.iter_lines(), after_seq):
                            if session.stop_event.is_set() or self._closed:
                                return
                            if frame is None:
                                continue
                            self._handle_sse_event(session, frame)
            except (HillclimbError, httpx.RequestError, OSError):
                if session.stop_event.is_set() or self._closed:
                    return
                with session.lock:
                    latest_state = str(session.latest_status.get("status", ""))
                if latest_state in _TERMINAL_STATUSES:
                    return
                session.stop_event.wait(0.2)
            finally:
                with session.lock:
                    session.stream_http = None

            with session.lock:
                latest_state = str(session.latest_status.get("status", ""))
            if latest_state in _TERMINAL_STATUSES:
                return
            session.stop_event.wait(0.1)

    def _handle_sse_event(self, session: _RunSession, frame: Event) -> None:
        envelope = dict(frame.envelope)
        envelope["seq"] = frame.seq
        kind = str(envelope.get("kind", "event"))
        status_uri = f"hillclimb://runs/{session.run_id}/status"
        events_uri = f"hillclimb://runs/{session.run_id}/events"

        with session.lock:
            if frame.seq <= session.cursor:
                return
            session.cursor = frame.seq
            session.events.append(envelope)
            for key in (
                "status",
                "step",
                "epoch",
                "reason",
                "spent_micros",
                "cap_micros",
                "rollouts_completed",
                "policy_id",
            ):
                if key in envelope:
                    session.latest_status[key] = envelope[key]
            session.latest_status["event_seq"] = frame.seq
            tokens = list(session.progress_tokens)
            latest_snapshot = dict(session.latest_status)
            session.condition.notify_all()

        with self._state_lock:
            subscribed_status = status_uri in self._subscriptions
            subscribed_events = events_uri in self._subscriptions

        if tokens and kind in _PROGRESS_MILESTONE_KINDS:
            progress = envelope.get("rollouts_completed")
            if not isinstance(progress, int):
                progress = envelope.get("step")
            if not isinstance(progress, int):
                progress = frame.seq
            total = envelope.get("total_steps") or latest_snapshot.get("iterations")
            progress_params: dict[str, object] = {
                "progress": progress,
                "message": format_event_line(envelope),
            }
            if isinstance(total, int) and total > 0:
                progress_params["total"] = total
            for token in tokens:
                self._emit_notification(
                    "notifications/progress",
                    {"progressToken": token, **progress_params},
                )

        decision = str(envelope.get("decision") or "")
        if kind in _MESSAGE_EVENT_KINDS or decision == "frontier_accepted":
            level = "info"
            if kind in {"in_doubt", "reservation_breached"}:
                level = "error"
            elif kind in {"budget_warning", "budget_refused", "cancelled", "cap_reached"}:
                level = "warning"
            bounded_data = {
                key: envelope[key]
                for key in (
                    "kind",
                    "seq",
                    "run_id",
                    "step",
                    "epoch",
                    "status",
                    "policy_id",
                    "child",
                    "decision",
                    "val_score",
                    "delta",
                    "spent_micros",
                    "cap_micros",
                    "reason",
                )
                if key in envelope
            }
            bounded_data["summary"] = format_event_line(envelope)
            self._emit_notification(
                "notifications/message",
                {"level": level, "logger": "hillclimb", "data": bounded_data},
            )

        if subscribed_events:
            self._emit_notification("notifications/resources/updated", {"uri": events_uri})
        if subscribed_status:
            self._emit_notification("notifications/resources/updated", {"uri": status_uri})
