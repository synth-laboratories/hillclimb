"""Stdlib-only UDS HTTP/1.1 + SSE daemon-observer bridge for Autoresearch runs.

Publishes a daemon-compatible run directory (`status.json`, `events.jsonl`, and
bounded `visuals/{core,candidates,algo,edits}.json`) and serves `/v1/status`,
`/v1/visuals`, `/v1/events`, `/v1/commands`, and `/v1/capabilities` over a local
`AF_UNIX` socket (`run.sock`) for `hillclimb status`, `logs -f`, and `attach`.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import hashlib
from http.server import BaseHTTPRequestHandler
import json
import os
from pathlib import Path
import socket
import socketserver
import tempfile
import threading
import time
from typing import Any, Optional
from urllib.parse import parse_qs, urlsplit

from .ledger import append_jsonl_record
from .provenance import sandbox_provider_uses_sandbox

__all__ = ["AutoresearchDaemonBridge", "MAX_COMMAND_BYTES", "MAX_VISUAL_BYTES", "MAX_VISUAL_ROWS"]

MAX_VISUAL_BYTES = 512 * 1024
MAX_VISUAL_ROWS = 20_000
MAX_TEXT_CHARACTERS = 1024
STATE_RAIL_ROWS = 8
MAX_COMMAND_BYTES = 1024 * 1024
DEFAULT_HEARTBEAT_SECONDS = 0.5
UNIX_PATH_MAX_BYTES = 100
_TERMINAL_STATUSES = frozenset({"completed", "cancelled", "failed", "cap_reached"})
_STATE_RAIL_STATES = ("running", "paused", "in_doubt", "completed", "cancelled", "failed")
_VISUAL_NAMES = ("core", "candidates", "algo", "edits")
_SEALED_HELDOUT_KEYS = ("heldout", "heldout_scores", "heldout_metrics", "final_scores")


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _bound_value(value: Any, rows: list[int], *, in_array: bool = False) -> Any:
    if isinstance(value, Mapping):
        return {
            str(k): _bound_value(v, [STATE_RAIL_ROWS] if k == "state_rail" else rows, in_array=False)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        items: list[Any] = []
        for child in value:
            if rows[0] <= 0:
                break
            rows[0] -= 1
            items.append(_bound_value(child, rows, in_array=True))
        return items
    if isinstance(value, str) and (in_array or len(value) > MAX_TEXT_CHARACTERS):
        return value[:MAX_TEXT_CHARACTERS]
    return value


def _encode_bounded_visual(document: Mapping[str, Any]) -> bytes:
    budget = MAX_VISUAL_ROWS
    while budget >= 0:
        payload = json.dumps(_bound_value(document, [budget]), separators=(",", ":"), allow_nan=False).encode("utf-8")
        if len(payload) <= MAX_VISUAL_BYTES:
            return payload
        if budget == 0:
            raise ValueError("Visual document metadata exceeds 512 KiB limit")
        budget //= 2
    raise ValueError("Visual document metadata exceeds 512 KiB limit")


def _parse_non_negative_int(raw: str, label: str) -> int:
    text = raw.strip()
    if not text or not text.isdigit():
        raise ValueError(f"invalid {label}: {raw!r}")
    return int(text)


class _ThreadingUnixHttpServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: str, handler_cls: type[BaseHTTPRequestHandler], bridge: AutoresearchDaemonBridge) -> None:
        self.bridge = bridge
        super().__init__(server_address, handler_cls)


class _DaemonBridgeHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _ThreadingUnixHttpServer

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        del format, args

    def _send_json(self, status_code: int, payload: Mapping[str, Any]) -> None:
        body = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()

    def _send_error_json(self, status_code: int, message: str) -> None:
        self._send_json(status_code, {"error": message})

    def do_GET(self) -> None:
        parsed = urlsplit(self.path)
        bridge = self.server.bridge
        if parsed.path == "/v1/status":
            self._send_json(200, bridge.status_snapshot())
        elif parsed.path == "/v1/visuals":
            self._send_json(200, bridge.visuals_snapshot())
        elif parsed.path == "/v1/capabilities":
            self._send_json(200, bridge.capabilities_snapshot())
        elif parsed.path == "/v1/events":
            self._handle_events(parsed.query)
        else:
            self._send_error_json(404, f"unknown route: {parsed.path}")

    def do_POST(self) -> None:
        parsed = urlsplit(self.path)
        if parsed.path != "/v1/commands":
            self._send_error_json(404, f"unknown route: {parsed.path}")
            return
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            self._send_error_json(400, "missing Content-Length header")
            return
        try:
            length = _parse_non_negative_int(raw_len, "Content-Length")
        except ValueError as exc:
            self._send_error_json(400, str(exc))
            return
        if length > MAX_COMMAND_BYTES:
            self._send_error_json(413, "command payload exceeds maximum size")
            return
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._send_error_json(400, f"invalid JSON payload: {exc}")
            return
        if not isinstance(body, Mapping):
            self._send_error_json(400, "command envelope must be a JSON object")
            return
        enqueue = parse_qs(parsed.query).get("enqueue", ["false"])[0].lower() in {"1", "true", "yes"}
        code, resp = self.server.bridge.handle_command(body, enqueue=enqueue)
        self._send_json(code, resp)

    def _handle_events(self, query_string: str) -> None:
        query = parse_qs(query_string)
        try:
            query_after = _parse_non_negative_int(query["after_seq"][0], "after_seq") if "after_seq" in query else None
            header_raw = self.headers.get("Last-Event-ID")
            header_after = _parse_non_negative_int(header_raw, "Last-Event-ID") if header_raw is not None else None
        except ValueError as exc:
            self._send_error_json(400, str(exc))
            return
        if query_after is not None and header_after is not None and query_after != header_after:
            self._send_error_json(400, "after_seq differs from Last-Event-ID")
            return
        cursor = query_after if query_after is not None else (header_after or 0)

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        bridge = self.server.bridge
        try:
            while True:
                batch, stopped = bridge.wait_for_events_after(cursor)
                if batch:
                    for envelope in batch:
                        seq = int(envelope["seq"])
                        if seq <= cursor:
                            continue
                        frame = (
                            f"id: {seq}\nevent: hillclimb.event.v1\n"
                            f"data: {json.dumps(envelope, separators=(',', ':'), allow_nan=False)}\n\n"
                        ).encode("utf-8")
                        self.wfile.write(frame)
                        cursor = seq
                    self.wfile.flush()
                    if stopped:
                        break
                    continue
                if stopped:
                    break
                self.wfile.write(b": heartbeat\n\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            return


class AutoresearchDaemonBridge:
    """In-process daemon-observer bridge for live `AR-SINGLE` and `AR-SWARM` runs."""

    def __init__(
        self,
        *,
        run_id: str,
        run_dir: Path,
        algorithm_id: str,
        topology: str,
        topology_spec: str,
        total_steps: int,
        actors_planned: int,
        max_cost_usd: float,
        socket_path: Optional[Path] = None,
        register_home_socket: bool = True,
        heartbeat_seconds: float = DEFAULT_HEARTBEAT_SECONDS,
        stop_event: Optional[threading.Event] = None,
        pause_event: Optional[threading.Event] = None,
        sandbox_provider: Optional[str] = None,
        uses_sandbox: Optional[bool] = None,
    ) -> None:
        self.run_id = str(run_id)
        self.run_dir = Path(run_dir).expanduser().resolve()
        self.visuals_dir = self.run_dir / "visuals"
        self.events_jsonl = self.run_dir / "events.jsonl"
        self.status_json = self.run_dir / "status.json"
        self.algorithm_id = str(algorithm_id)
        self.optimizer_type = "autoresearch"
        self.topology = str(topology)
        self.topology_spec = str(topology_spec)
        self.heartbeat_seconds = max(0.05, float(heartbeat_seconds))
        self.stop_event = stop_event if stop_event is not None else threading.Event()
        self.pause_event = pause_event if pause_event is not None else threading.Event()
        self._register_home_socket = bool(register_home_socket)

        self._requested_socket = (
            Path(socket_path).expanduser().resolve() if socket_path is not None else (self.run_dir / "run.sock")
        )
        self._bound_socket: Path = self._requested_socket
        self._socket_symlink: Optional[Path] = None
        self._home_socket_link: Optional[Path] = None
        self._server: Optional[_ThreadingUnixHttpServer] = None
        self._thread: Optional[threading.Thread] = None

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._closed = False
        self._started_monotonic = time.monotonic()

        self._status = "running"
        self._phase = "init"
        self._stop_reason: Optional[str] = None
        self._epoch = 0
        self._step = 0
        self._total_steps = max(0, int(total_steps))
        self._event_seq = 0
        self._rollouts_completed = 0
        self._actors_active = 0
        self._actors_done = 0
        self._actors_planned = max(0, int(actors_planned))
        self._total_tokens = 0
        self._in_doubt_count = 0
        self._max_cost_usd = float(max_cost_usd)
        self._llm_spend_usd: Optional[float] = None
        self._compute_spend_usd: Optional[float] = None
        self._sandbox_provider: Optional[str] = sandbox_provider
        self._uses_sandbox: bool = (
            uses_sandbox
            if uses_sandbox is not None
            else sandbox_provider_uses_sandbox(sandbox_provider)
        )
        self._spend_unknown: bool = False
        self._sandbox_spend_unknown: bool = False
        self._spend_state: Optional[str] = None
        self._seed_score: Optional[float] = None
        self._champion_score: Optional[float] = None
        self._champion_policy_id: Optional[str] = None
        self._heldout_score: Optional[float] = None
        self._seed_heldout_score: Optional[float] = None

        self._events: list[dict[str, Any]] = []
        self._candidates: list[dict[str, Any]] = []
        self._artifact_ids: set[str] = set()
        self._dead_ends_count = 0
        self._rejected_proposals = 0
        self._cost_series: list[dict[str, Any]] = []
        self._active_workers: list[dict[str, Any]] = []
        self._commands: list[dict[str, Any]] = []
        self._command_receipts: dict[str, dict[str, Any]] = {}
        self._steering: list[dict[str, Any]] = []
        self._steering_cursor = 0

        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.visuals_dir.mkdir(parents=True, exist_ok=True)

    @property
    def socket_path(self) -> Path:
        return self._bound_socket

    @property
    def max_cost_usd(self) -> float:
        with self._lock:
            return self._max_cost_usd

    @property
    def event_seq(self) -> int:
        with self._lock:
            return self._event_seq

    def start(self) -> Path:
        """Bind the AF_UNIX HTTP/1.1 + SSE server and write initial durable state."""
        if self._server is not None:
            return self._bound_socket
        self._bound_socket = self._prepare_socket_path(self._requested_socket)
        self._bound_socket.parent.mkdir(parents=True, exist_ok=True)
        self._bound_socket.unlink(missing_ok=True)
        self._server = _ThreadingUnixHttpServer(str(self._bound_socket), _DaemonBridgeHandler, self)
        try:
            os.chmod(self._bound_socket, 0o600)
        except OSError:
            pass
        if self._bound_socket != self._requested_socket:
            self._requested_socket.unlink(missing_ok=True)
            try:
                self._requested_socket.symlink_to(self._bound_socket)
                self._socket_symlink = self._requested_socket
            except OSError:
                self._socket_symlink = None
        if self._register_home_socket:
            self._register_home_symlink()
        self._persist_all_locked_safe()
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.05},
            name=f"hillclimb-ar-bridge-{self.run_id[:12]}",
            daemon=True,
        )
        self._thread.start()
        return self._bound_socket

    def close(self) -> None:
        """Flush final status/visuals, close SSE streams, and stop the UDS server."""
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        self._persist_all_locked_safe()
        server, self._server = self._server, None
        if server is not None:
            server.shutdown()
            server.server_close()
        thread, self._thread = self._thread, None
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        for link in (self._home_socket_link, self._socket_symlink):
            if link is not None:
                self._unlink_if_target(link, self._bound_socket)
        self._home_socket_link = None
        self._socket_symlink = None
        self._bound_socket.unlink(missing_ok=True)

    def __enter__(self) -> AutoresearchDaemonBridge:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _prepare_socket_path(self, requested: Path) -> Path:
        if len(str(requested).encode("utf-8")) <= UNIX_PATH_MAX_BYTES:
            return requested
        digest = hashlib.sha256(str(requested).encode("utf-8")).hexdigest()[:16]
        return Path(tempfile.gettempdir()) / f"hc-{digest}.sock"

    def _register_home_symlink(self) -> None:
        home = Path(os.environ.get("HILLCLIMB_HOME", Path.home() / ".hillclimb")).expanduser()
        sockets_dir = home / "sockets"
        try:
            sockets_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            link_path = sockets_dir / f"{self.run_id}.sock"
            if link_path.is_symlink() or link_path.exists():
                if link_path.resolve() == self._bound_socket:
                    self._home_socket_link = link_path
                    return
                if self._is_live_unix_socket(link_path):
                    return
                link_path.unlink(missing_ok=True)
            link_path.symlink_to(self._bound_socket)
            self._home_socket_link = link_path
        except OSError:
            self._home_socket_link = None

    @staticmethod
    def _is_live_unix_socket(path: Path) -> bool:
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
                probe.settimeout(0.1)
                probe.connect(str(path))
            return True
        except OSError:
            return False

    @staticmethod
    def _unlink_if_target(link: Path, expected_target: Path) -> None:
        try:
            if link.is_symlink() and link.resolve() == expected_target:
                link.unlink(missing_ok=True)
        except OSError:
            pass

    def emit(self, kind: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Append a durable event to `events.jsonl`, update projections, and notify SSE clients."""
        with self._cond:
            envelope = self._append_event_locked(kind, payload)
            self._cond.notify_all()
            status_doc, visuals_doc = self._build_status_locked(), self._build_visuals_locked()
        self._persist_documents(status_doc, visuals_doc)
        return envelope

    def update_state(self, *, persist: bool = True, **fields: Any) -> None:
        """Update live run metrics and optionally flush `status.json` + `visuals/*.json`."""
        with self._lock:
            for attr, val in fields.items():
                if val is None:
                    continue
                if attr == "active_workers":
                    self._active_workers = [dict(w) for w in val]
                elif attr == "sandbox_spend_unknown":
                    self._sandbox_spend_unknown = bool(val)
                    if self._sandbox_spend_unknown:
                        self._compute_spend_usd = None
                elif attr == "spend_unknown":
                    self._spend_unknown = bool(val)
                elif hasattr(self, f"_{attr}"):
                    setattr(self, f"_{attr}", val)
            if self._sandbox_spend_unknown:
                self._compute_spend_usd = None
            docs = (self._build_status_locked(), self._build_visuals_locked()) if persist else None
        if docs is not None:
            self._persist_documents(*docs)

    def record_candidate(
        self,
        *,
        candidate_id: str,
        score: Optional[float],
        eval_status: str,
        role: str,
        slot_tag: str,
        step: int,
        promoted: bool,
        persist: bool = False,
    ) -> None:
        """Record an evaluated candidate row and append a `cost_series` observation."""
        with self._lock:
            self._artifact_ids.add(candidate_id)
            if not promoted:
                self._rejected_proposals += 1
                if eval_status != "ok":
                    self._dead_ends_count += 1
            self._candidates.append(
                {
                    "candidate_id": candidate_id,
                    "score": score,
                    "status": eval_status,
                    "role": role,
                    "slot_tag": slot_tag,
                    "step": int(step),
                    "promoted": bool(promoted),
                }
            )
            self._cost_series.append({"step": int(step), "spent_usd": self._combined_spend_locked(), "score": score})
            self._active_workers = [w for w in self._active_workers if w.get("worker_id") != slot_tag]
            docs = (self._build_status_locked(), self._build_visuals_locked()) if persist else None
        if docs is not None:
            self._persist_documents(*docs)

    def on_step_start(self, step: int, batch: Sequence[Any]) -> None:
        workers = [
            {"worker_id": s.tag, "role": s.role, "family": s.model, "experiment_id": f"r{step}-{s.tag}", "aborted": False}
            for s in batch
        ]
        self.update_state(status="running", phase="running", step=step, actors_active=len(batch), active_workers=workers, persist=False)

    def steering_inbox(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(item) for item in self._steering]

    def drain_steering(self) -> list[dict[str, Any]]:
        with self._lock:
            items = [dict(item) for item in self._steering[self._steering_cursor :]]
            self._steering_cursor = len(self._steering)
            return items

    def wait_for_events_after(self, cursor: int) -> tuple[list[dict[str, Any]], bool]:
        with self._cond:
            batch = [ev for ev in self._events if int(ev["seq"]) > cursor]
            if batch or self._closed:
                return batch, self._closed
            self._cond.wait(timeout=self.heartbeat_seconds)
            return [ev for ev in self._events if int(ev["seq"]) > cursor], self._closed

    def handle_command(self, envelope: Mapping[str, Any], *, enqueue: bool = False) -> tuple[int, dict[str, Any]]:
        """Validate, apply, and record a `/v1/commands` control request."""
        del enqueue
        raw_op_id = envelope.get("op_id")
        if not isinstance(raw_op_id, str) or not raw_op_id.strip():
            return 400, {"error": "command envelope requires non-empty op_id"}
        op_id = raw_op_id.strip()
        raw_cmd = envelope.get("command")
        if raw_cmd is None:
            return 400, {"error": "command envelope requires command"}
        expected_epoch = envelope.get("expected_epoch")
        if expected_epoch is not None and (not isinstance(expected_epoch, int) or isinstance(expected_epoch, bool)):
            return 400, {"error": "expected_epoch must be an integer or null"}

        with self._cond:
            if op_id in self._command_receipts:
                return 200, dict(self._command_receipts[op_id])
            if expected_epoch is not None and expected_epoch != self._epoch:
                return 409, {"error": f"epoch mismatch: expected {expected_epoch}, current {self._epoch}"}
            cmd_name, cmd_value = self._parse_command(raw_cmd)
            if cmd_name is None:
                return 400, {"error": f"unsupported command format: {raw_cmd!r}"}

            self._epoch += 1
            event_kind = "command_admitted"
            ev_payload: dict[str, Any] = {"causal_op_id": op_id, "epoch": self._epoch, "command": cmd_name}
            if cmd_name == "pause":
                self.pause_event.set()
                if self._status == "running":
                    self._status, self._phase = "paused", "paused"
                event_kind = "paused"
                ev_payload.update({"status": self._status, "reason": "operator_pause"})
            elif cmd_name == "resume":
                self.pause_event.clear()
                if self._status == "paused":
                    self._status, self._phase = "running", "running"
                event_kind = "resumed"
                ev_payload["status"] = self._status
            elif cmd_name in {"cancel", "stop"}:
                self.stop_event.set()
                self.pause_event.clear()
                self._stop_reason = "cancelled"
                ev_payload["reason"] = "operator_stop"
            elif cmd_name in {"steer", "steer_proposer"}:
                direction = cmd_value if isinstance(cmd_value, str) else json.dumps(cmd_value, sort_keys=True)
                ev_payload["direction"] = direction
                self._steering.append({"op_id": op_id, "seq": self._event_seq + 1, "direction": direction, "timestamp_utc": _utc_now()})
            elif cmd_name == "cap":
                if not isinstance(cmd_value, int) or isinstance(cmd_value, bool) or cmd_value < 0:
                    self._epoch -= 1
                    return 400, {"error": "cap requires a non-negative integer micros value"}
                self._max_cost_usd = round(cmd_value / 1_000_000.0, 6)
                ev_payload.update({"cap_micros": cmd_value, "cap_usd": self._max_cost_usd})
            elif cmd_value is not None:
                ev_payload["value"] = cmd_value

            seq = int(self._append_event_locked(event_kind, ev_payload)["seq"])
            receipt: dict[str, Any] = {
                "op_id": op_id, "admitted_seq": seq, "resolution_seq": seq,
                "epoch": self._epoch, "status": "applied", "command": raw_cmd,
            }
            self._command_receipts[op_id] = receipt
            self._commands.append(receipt)
            self._cond.notify_all()
            docs = (self._build_status_locked(), self._build_visuals_locked())
        self._persist_documents(*docs)
        return 200, dict(receipt)

    @staticmethod
    def _parse_command(raw_cmd: Any) -> tuple[Optional[str], Any]:
        if isinstance(raw_cmd, str) and raw_cmd.strip():
            return raw_cmd.strip().lower(), None
        if isinstance(raw_cmd, Mapping) and len(raw_cmd) == 1:
            key, val = next(iter(raw_cmd.items()))
            if isinstance(key, str) and key.strip():
                return key.strip().lower(), val
        return None, None

    def status_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._build_status_locked()

    def visuals_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._build_visuals_locked()

    def capabilities_snapshot(self) -> dict[str, Any]:
        return {
            "schema": "hillclimb.capabilities.v1",
            "optimizer_types": ["specialty", "autoresearch"],
            "algorithms": ["autoresearch", "autoresearch-swarms"],
            "algorithm_types": {"autoresearch": "autoresearch", "autoresearch-swarms": "autoresearch"},
            "endpoints": ["/v1/status", "/v1/visuals", "/v1/events", "/v1/commands", "/v1/capabilities"],
        }

    def _spend_unknown_locked(self) -> bool:
        if (
            self._spend_unknown
            or self._sandbox_spend_unknown
            or self._spend_state in ("unavailable", "unknown")
        ):
            return True
        if self._uses_sandbox and self._compute_spend_usd is None:
            return True
        return self._llm_spend_usd is None

    def _combined_spend_locked(self) -> Optional[float]:
        if self._spend_unknown_locked():
            return None
        assert self._llm_spend_usd is not None
        return round(self._llm_spend_usd + (self._compute_spend_usd or 0.0), 6)

    def _spend_state_locked(self) -> str:
        if self._spend_unknown_locked():
            if self._spend_state in ("unavailable", "unknown"):
                return self._spend_state
            return "unavailable"
        return self._spend_state or "final"

    def _append_event_locked(self, kind: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        self._event_seq += 1
        envelope: dict[str, Any] = {
            "seq": self._event_seq, "kind": kind, "run_id": self.run_id,
            "optimizer_type": self.optimizer_type, "algorithm_id": self.algorithm_id,
            "topology": self.topology_spec, "timestamp_utc": _utc_now(), **dict(payload),
        }
        self._events.append(envelope)
        append_jsonl_record(self.events_jsonl, envelope)
        return envelope

    def _build_status_locked(self) -> dict[str, Any]:
        combined = self._combined_spend_locked()
        spend_state = self._spend_state_locked()
        completed = self._status == "completed"
        return {
            "schema": "hillclimb.status.v1", "run_id": self.run_id, "pid": os.getpid(),
            "directory": str(self.run_dir), "socket": str(self._bound_socket),
            "optimizer_type": self.optimizer_type, "algorithm_id": self.algorithm_id,
            "topology": self.topology, "topology_spec": self.topology_spec,
            **(
                {"sandbox_provider": self._sandbox_provider}
                if self._sandbox_provider is not None
                else {}
            ),
            "status": self._status, "reason": self._stop_reason, "stop_reason": self._stop_reason,
            "epoch": self._epoch, "step": self._step, "total_steps": self._total_steps,
            "event_seq": self._event_seq, "rollouts_completed": self._rollouts_completed,
            "actors_active": self._actors_active, "actors_done": self._actors_done,
            "actors_planned": self._actors_planned, "total_tokens": self._total_tokens,
            "spent_micros": int(round(combined * 1_000_000)) if combined is not None else None,
            "reserved_micros": 0, "in_doubt_micros": 0,
            "cap_micros": int(round(self._max_cost_usd * 1_000_000)),
            "spent_usd": combined, "combined_spend_usd": combined, "spend_state": spend_state,
            "llm_spend_usd": self._llm_spend_usd,
            "sandbox_spend_usd": None if self._sandbox_spend_unknown else self._compute_spend_usd,
            "cap_usd": self._max_cost_usd,
            "unknown_cost_ops": self._in_doubt_count, "seed_score": self._seed_score,
            "champion_score": self._champion_score, "champion_policy_id": self._champion_policy_id,
            "frozen_policy": self._champion_policy_id if completed else None,
            "heldout_score": self._heldout_score if completed else None,
            "optimizer_commands": {}, "updated_at_utc": _utc_now(),
        }

    def _build_visuals_locked(self) -> dict[str, Any]:
        combined = self._combined_spend_locked()
        elapsed = max(0.0, time.monotonic() - self._started_monotonic)
        completed = self._status == "completed"
        rps = (
            round(self._rollouts_completed / elapsed, 4)
            if (elapsed > 0.0 and self._status == "running" and self._rollouts_completed > 0)
            else None
        )
        role_counts = Counter(str(w.get("role", "worker")) for w in self._active_workers if not w.get("aborted"))
        frontier = (
            [{"policy": self._champion_policy_id, "scores": [self._champion_score]}]
            if (self._champion_policy_id is not None and self._champion_score is not None)
            else []
        )
        summary_fields: tuple[tuple[str, Any], ...] = (
            ("Phase", self._phase), ("Step", self._step), ("Incumbent", self._champion_policy_id),
            ("Reward", self._champion_score), ("Utility", self._champion_score),
            ("Experiments", self._actors_done), ("Artifacts", len(self._artifact_ids)),
            ("Dead ends", self._dead_ends_count), ("Rejected", self._rejected_proposals),
        )
        if self.algorithm_id == "autoresearch-swarms":
            summary_fields = (*summary_fields, ("Wave", self._step), ("Board messages", len(self._steering)))
        algo_doc: dict[str, Any] = {
            "optimizer_type": self.optimizer_type, "algorithm_id": self.algorithm_id,
            "topology": self.topology, "topology_spec": self.topology_spec,
            "phase": self._phase, "step": self._step,
            "incumbent_policy": self._champion_policy_id,
            "incumbent_reward": self._champion_score, "incumbent_utility": self._champion_score,
            "experiments_completed": self._actors_done, "artifact_count": len(self._artifact_ids),
            "active_dead_ends_count": self._dead_ends_count, "rejected_proposals": self._rejected_proposals,
            "wave_seq": self._step, "board_messages_count": len(self._steering),
            "ar_summary": [{"metric": k, "value": v if v is not None else "—"} for k, v in summary_fields],
            "active_workers": [dict(w) for w in self._active_workers], "frontier": frontier,
            "heldout": self._heldout_score if completed else None,
            "heldout_scores": [self._heldout_score] if (completed and self._heldout_score is not None) else None,
            "heldout_metrics": (
                {"score": self._heldout_score, "seed_score": self._seed_heldout_score}
                if (completed and self._heldout_score is not None) else None
            ),
            "final_scores": [self._heldout_score] if (completed and self._heldout_score is not None) else None,
        }
        if not completed:
            for sealed_key in _SEALED_HELDOUT_KEYS:
                algo_doc[sealed_key] = None
        return {
            "core": {
                "event_seq": self._event_seq, "optimizer_type": self.optimizer_type, "algorithm_id": self.algorithm_id,
                "observation": {"observedAt": time.time(), "staleAfterSeconds": 2, "terminal": self._status in _TERMINAL_STATUSES},
                "state_rail": {"states": list(_STATE_RAIL_STATES), "current": self._status},
                "active_agents": [{"role": r, "count": c} for r, c in sorted(role_counts.items())],
                "summary_metrics": {
                    "status": self._status, "dev": self._champion_score,
                    "heldout": self._heldout_score if completed else None,
                    "spent_usd": combined, "reserved_usd": 0.0, "in_doubt_usd": 0.0,
                    "cap_usd": self._max_cost_usd, "rollouts_completed": self._rollouts_completed,
                    "rollouts_total": self._actors_planned + 1 if self._actors_planned > 0 else None,
                    "rollouts_per_second": rps, "active_rollouts": self._actors_active,
                    "cache_hits": 0, "unknown_cost_ops": self._in_doubt_count, "eta_s": None,
                },
                "cost_series": [dict(pt) for pt in self._cost_series],
            },
            "candidates": {"rows": [dict(row) for row in self._candidates], "frontier": frontier},
            "algo": algo_doc,
            "edits": {
                "inbox": [dict(cmd) for cmd in self._commands], "commands": [dict(cmd) for cmd in self._commands],
                "runtime_edits": [], "steering": [dict(item) for item in self._steering],
            },
        }

    def _persist_all_locked_safe(self) -> None:
        with self._lock:
            docs = (self._build_status_locked(), self._build_visuals_locked())
        self._persist_documents(*docs)

    def _persist_documents(self, status_doc: Mapping[str, Any], visuals_doc: Mapping[str, Mapping[str, Any]]) -> None:
        _atomic_write_bytes(self.status_json, (json.dumps(status_doc, indent=2, sort_keys=True) + "\n").encode("utf-8"))
        self.visuals_dir.mkdir(parents=True, exist_ok=True)
        for name in _VISUAL_NAMES:
            _atomic_write_bytes(self.visuals_dir / f"{name}.json", _encode_bounded_visual(visuals_doc[name]))
