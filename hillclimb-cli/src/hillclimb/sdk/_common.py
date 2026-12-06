"""Shared constants, hashing, socket, and loopback HTTP helpers for ``hillclimb.sdk``."""

from __future__ import annotations

import hashlib
import json
import os
import signal
import socket
import tempfile
import threading
import time
from collections.abc import Mapping
from contextlib import ExitStack
from pathlib import Path
from secrets import randbits
from typing import Any, Optional
from uuid import UUID

from ..client import Client, HillclimbError, Run, unix_socket_address
from ..logs import TERMINAL_STATUSES

_POLICY_SCHEMA = "synth.policy-revision.v1"
_PROFILE = "next_rollout_update.v1"
_TRACE_SCHEMA = "synth.trace.v5"
_TERMINAL_STATUSES = TERMINAL_STATUSES
_MAX_SUN_PATH_BYTES = 95


def _new_run_id() -> UUID:
    timestamp = time.time_ns() // 1_000_000
    return UUID(
        int=(timestamp << 80)
        | (7 << 76)
        | (randbits(12) << 64)
        | (2 << 62)
        | randbits(62)
    )


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _sha256_hex(value: object) -> str:
    return hashlib.sha256(_canonical_json(value)).hexdigest()


def _policy_digest(policy_content: Mapping[str, object]) -> str:
    """Compute the Rust-compatible ``PolicyContent::id()`` digest (struct field order, sorted maps)."""
    ordered = {
        "prompts": dict(sorted((str(k), str(v)) for k, v in (policy_content.get("prompts") or {}).items())),  # type: ignore[union-attr]
        "harness": dict(sorted((str(k), str(v)) for k, v in (policy_content.get("harness") or {}).items())),  # type: ignore[union-attr]
        "environment": dict(sorted((str(k), str(v)) for k, v in (policy_content.get("environment") or {}).items())),  # type: ignore[union-attr]
        "model_route": str(policy_content["model_route"]),
        "sampler_weights": policy_content.get("sampler_weights"),
    }
    raw = json.dumps(
        ordered,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def _temp_socket(name: str) -> Path:
    candidate = Path(tempfile.gettempdir()) / name
    return candidate if len(os.fsencode(str(candidate))) <= _MAX_SUN_PATH_BYTES else Path("/tmp") / name


def _allocate_socket(run_id: UUID, explicit_socket: Optional[Path] = None, *, attach: bool = False) -> Path:
    if explicit_socket is not None:
        return unix_socket_address(explicit_socket)
    located = Run.locate(run_id)
    if len(os.fsencode(str(located.socket))) <= _MAX_SUN_PATH_BYTES:
        return located.socket
    short = _temp_socket(f"hc-{run_id.hex}.sock")
    if attach and not short.exists():
        legacy = _temp_socket(f"hc-{run_id.hex[:12]}.sock")
        if legacy.is_socket():
            try:
                with Client(Run(run_id, located.directory, legacy), timeout=1.0) as client:
                    if client.status().get("run_id") == str(run_id):
                        return legacy
            except HillclimbError:
                pass
    return short


def _terminate_daemon_pid(pid: object) -> None:
    if not isinstance(pid, int) or pid <= 0:
        return
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        return
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except OSError:
            return
        time.sleep(0.02)


def _serve_fastapi(app: Any, stack: ExitStack) -> str:
    import uvicorn

    listener = socket.socket()
    listener.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        listener.bind(("127.0.0.1", 0))
    except OSError:
        listener.close()
        raise
    port = int(listener.getsockname()[1])
    origin = f"http://127.0.0.1:{port}"
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="critical", access_log=False)
    )
    worker = threading.Thread(
        target=server.run, kwargs={"sockets": [listener]}, daemon=True, name="hc-loopback-http"
    )
    worker.start()

    def _stop() -> None:
        server.should_exit = True
        worker.join(5.0)
        listener.close()

    stack.callback(_stop)
    for _ in range(250):
        if server.started:
            return origin
        if not worker.is_alive():
            break
        time.sleep(0.01)
    raise HillclimbError("loopback HTTP server failed to start")


def _normalize_eval_output(raw: object) -> tuple[float, str, dict[str, float], int, int]:
    if isinstance(raw, tuple) and len(raw) == 2:
        score, feedback = raw
        return float(score), str(feedback), {}, 0, 0
    if isinstance(raw, Mapping):
        score = float(raw["score"])
        feedback = str(raw.get("feedback", ""))
        metrics = {
            str(k): float(v)
            for k, v in (raw.get("metrics") or {}).items()
            if isinstance(v, (int, float))
        }
        cost_micros = int(raw.get("cost_micros", 0))
        tokens = int(raw.get("tokens", 0))
        return score, feedback, metrics, cost_micros, tokens
    if isinstance(raw, (int, float, bool)):
        return float(raw), "", {}, 0, 0
    raise HillclimbError(
        "evaluate(policy, row) must return float, (score, feedback), or a mapping with 'score'"
    )
