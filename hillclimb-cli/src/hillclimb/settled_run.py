"""Shared, fail-closed offline readback for settled local Hillclimb runs (SDK, CLI, MCP)."""

from __future__ import annotations

import json
import math
import os
import stat
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import UUID

from .client import Event, LaunchRefusal
from .logs import TERMINAL_STATUSES
from .sdk.receipt import RUN_RECEIPT_SCHEMA_V2
from .typed_errors import ErrorCode

if TYPE_CHECKING:
    from .request.plan_types import ResolvedRunPlan
    from .sdk.campaign import OptimizationResult
    from .sdk.receipt import RunReceipt

__all__ = [
    "MAX_LOCAL_DOC_BYTES",
    "SettledRunSnapshot",
    "persist_sdk_run_evidence",
    "read_regular_json",
    "read_settled_events",
    "read_settled_snapshot",
    "read_verified_receipt",
]

MAX_LOCAL_DOC_BYTES = 32 * 1024 * 1024
_VISUAL_NAMES = ("core", "candidates", "algo", "edits")


def _atomic_write_json(path: Path, payload: object) -> None:
    """Atomically write JSON to a regular, run-local file without following symlinks."""
    if path.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink: {path}")
    data = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    _atomic_write_bytes(path, data)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def read_regular_json(path: Path, *, max_bytes: int = MAX_LOCAL_DOC_BYTES) -> dict[str, Any]:
    """Read a bounded, regular, non-symlink JSON object from disk."""
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    descriptor = os.open(path, flags)
    with os.fdopen(descriptor, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > max_bytes:
            raise ValueError(f"{path.name} must be a bounded regular file")
        raw = stream.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError(f"{path.name} exceeds read bound")
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise TypeError(f"{path.name} must contain a JSON object")
    return parsed


def _optional_finite_number(value: object, *, field: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"Invalid finite numeric field {field}")
    return float(value)


def _parse_measured_spend_micros(receipt: Mapping[str, Any]) -> int | None:
    spend = receipt.get("spent_usd_micros")
    if spend is None:
        return None
    if not isinstance(spend, Mapping):
        raise TypeError("receipt.json has invalid spent_usd_micros")
    state = spend.get("state")
    if state in ("measured", "known"):
        val = spend.get("value")
        if type(val) is not int or not 0 <= val <= (1 << 64) - 1:
            raise ValueError("receipt.json has invalid measured spent_usd_micros")
        return val
    if state == "unavailable" and isinstance(spend.get("reason_code"), str) and spend["reason_code"]:
        return None
    raise ValueError("receipt.json has invalid spent_usd_micros state")


def read_verified_receipt(directory: Path, run_id: UUID) -> dict[str, Any] | None:
    """Read and validate a terminal v2 `receipt.json` bound to `run_id`, or `None` if absent."""
    receipt_path = directory / "receipt.json"
    try:
        doc = read_regular_json(receipt_path)
    except FileNotFoundError:
        if receipt_path.is_symlink():
            raise ValueError("receipt.json must not be a symlink") from None
        return None
    if doc.get("schema_version") != RUN_RECEIPT_SCHEMA_V2:
        raise ValueError("receipt.json must contain a v2 run receipt")
    raw_id = doc.get("run_id")
    if not isinstance(raw_id, str):
        raise TypeError("receipt.json is missing run_id")
    if UUID(raw_id) != run_id:
        raise LaunchRefusal(ErrorCode.INVALID_REQUEST, "Run receipt belongs to a different run", 2)
    status = doc.get("status")
    if not isinstance(status, str) or status not in TERMINAL_STATUSES:
        raise ValueError("receipt.json must describe a terminal run")
    _optional_finite_number(doc.get("best_score"), field="best_score")
    _optional_finite_number(doc.get("seed_score"), field="seed_score")
    _optional_finite_number(doc.get("heldout_score"), field="heldout_score")
    _optional_finite_number(doc.get("seed_heldout_score"), field="seed_heldout_score")
    _parse_measured_spend_micros(doc)
    return doc


def read_settled_events(
    directory: Path,
    run_id: UUID,
    *,
    after_seq: int = 0,
    max_bytes: int = MAX_LOCAL_DOC_BYTES,
) -> list[Event]:
    """Read durable `events.jsonl` entries with `seq > after_seq` bound to `run_id`."""
    path = directory / "events.jsonl"
    try:
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        descriptor = os.open(path, flags)
    except FileNotFoundError:
        if path.is_symlink():
            raise LaunchRefusal(ErrorCode.OPERATION_UNAVAILABLE, "Event log must be a regular file.", 2) from None
        return []
    except OSError as error:
        raise LaunchRefusal(ErrorCode.OPERATION_UNAVAILABLE, f"Event log unreadable: {error}", 2) from error
    identity = str(run_id)
    events: list[Event] = []
    with os.fdopen(descriptor, "r", encoding="utf-8") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > max_bytes:
            raise LaunchRefusal(ErrorCode.OPERATION_UNAVAILABLE, "Event log must be a bounded regular file.", 2)
        for idx, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as error:
                raise LaunchRefusal(ErrorCode.INVALID_REQUEST, "Durable event log could not be parsed.", 2) from error
            if not isinstance(row, dict):
                raise LaunchRefusal(ErrorCode.INVALID_REQUEST, "Durable event entry must be an object.", 2)
            row_run = row.get("run_id")
            if row_run is not None and str(row_run) != identity:
                raise LaunchRefusal(ErrorCode.INVALID_REQUEST, "Event belongs to a different campaign.", 2)
            seq = row.get("seq")
            if type(seq) is not int:
                seq = idx
                row = {**row, "seq": seq}
            if row_run is None:
                row = {**row, "run_id": identity}
            if seq > after_seq:
                events.append(Event(seq, row))
    return events


@dataclass(frozen=True, slots=True)
class SettledRunSnapshot:
    """Verified terminal local run evidence readable without a live daemon."""

    run_id: UUID
    directory: Path
    status: dict[str, Any]
    visuals: dict[str, Any]
    receipt: dict[str, Any] | None


def _load_visuals(directory: Path) -> dict[str, Any]:
    visuals: dict[str, Any] = {}
    visuals_dir = directory / "visuals"
    for name in _VISUAL_NAMES:
        doc_path = visuals_dir / f"{name}.json"
        if doc_path.is_file() and not doc_path.is_symlink():
            try:
                visuals[name] = read_regular_json(doc_path)
            except (OSError, ValueError, TypeError):
                visuals[name] = {}
        else:
            visuals[name] = {}
    return visuals


def read_settled_snapshot(directory: Path, run_id: UUID) -> SettledRunSnapshot | None:
    """Return verified terminal run state from disk, or `None` when not a settled local run."""
    if not directory.is_dir():
        return None
    identity = str(run_id)
    status_path = directory / "status.json"
    status_doc: dict[str, Any] | None = None
    if status_path.exists() or status_path.is_symlink():
        try:
            status_doc = read_regular_json(status_path)
        except (OSError, ValueError, TypeError):
            return None
        raw_status_id = status_doc.get("run_id")
        if raw_status_id is not None:
            try:
                if UUID(str(raw_status_id)) != run_id:
                    raise LaunchRefusal(ErrorCode.INVALID_REQUEST, "Run snapshot belongs to a different run", 2)
            except ValueError:
                return None
        raw_state = status_doc.get("status")
        if not isinstance(raw_state, str) or raw_state not in TERMINAL_STATUSES:
            # Never reopen a running/paused unmanaged snapshot as settled.
            return None

    receipt_doc: dict[str, Any] | None = None
    try:
        receipt_doc = read_verified_receipt(directory, run_id)
    except LaunchRefusal:
        raise
    except (OSError, ValueError, TypeError):
        return None

    if status_doc is None and receipt_doc is None:
        return None

    if (
        status_doc is not None
        and receipt_doc is not None
        and status_doc.get("status") != receipt_doc.get("status")
    ):
        return None

    visuals = _load_visuals(directory)
    core = visuals.get("core") if isinstance(visuals.get("core"), dict) else {}
    summary_metrics = core.get("summary_metrics") if isinstance(core.get("summary_metrics"), dict) else {}
    algo_visual = visuals.get("algo") if isinstance(visuals.get("algo"), dict) else {}

    events = read_settled_events(directory, run_id, after_seq=0)
    last_event_seq = max((ev.seq for ev in events), default=0)

    final_status = str((receipt_doc or status_doc or {})["status"])
    algorithm_id = (
        (receipt_doc.get("algorithm") if receipt_doc else None)
        or (status_doc.get("algorithm_id") if status_doc else None)
        or "hillclimb"
    )
    optimizer_type = (
        (receipt_doc.get("optimizer_type") if receipt_doc else None)
        or (status_doc.get("optimizer_type") if status_doc else None)
    )
    champion_id = (
        (receipt_doc.get("champion_policy_id") if receipt_doc else None)
        or (status_doc.get("frozen_policy") if status_doc else None)
        or (status_doc.get("champion_policy_id") if status_doc else None)
        or algo_visual.get("selected_policy")
    )
    best_score = (
        _optional_finite_number(receipt_doc.get("best_score"), field="best_score")
        if receipt_doc is not None
        else None
    )
    if best_score is None:
        best_score = _optional_finite_number(
            (status_doc.get("best_score") if status_doc else None)
            if (status_doc and status_doc.get("best_score") is not None)
            else summary_metrics.get("dev"),
            field="best_score",
        )
    seed_score = (
        _optional_finite_number(receipt_doc.get("seed_score"), field="seed_score")
        if receipt_doc is not None
        else None
    )
    if seed_score is None and status_doc is not None:
        seed_score = _optional_finite_number(status_doc.get("seed_score"), field="seed_score")

    heldout_score = (
        _optional_finite_number(receipt_doc.get("heldout_score"), field="heldout_score")
        if receipt_doc is not None
        else None
    )
    if heldout_score is None:
        raw_ho = status_doc.get("heldout") if status_doc and status_doc.get("heldout") is not None else summary_metrics.get("heldout")
        heldout_score = _optional_finite_number(raw_ho, field="heldout")

    seed_heldout = (
        _optional_finite_number(receipt_doc.get("seed_heldout_score"), field="seed_heldout_score")
        if receipt_doc is not None
        else None
    )
    if seed_heldout is None and status_doc is not None:
        seed_heldout = _optional_finite_number(status_doc.get("seed_heldout"), field="seed_heldout")

    spent_micros = _parse_measured_spend_micros(receipt_doc) if receipt_doc is not None else None
    if spent_micros is None and status_doc is not None:
        raw_spent = status_doc.get("spent_micros")
        if type(raw_spent) is int and raw_spent >= 0:
            spent_micros = raw_spent
    spend_state = "final" if spent_micros is not None else "unknown"

    merged_status: dict[str, Any] = {
        **(status_doc or {}),
        "run_id": identity,
        "status": final_status,
        "algorithm_id": str(algorithm_id),
        "directory": str(directory),
        "event_seq": max(
            int(status_doc.get("event_seq", 0)) if status_doc and type(status_doc.get("event_seq")) is int else 0,
            last_event_seq,
        ),
        "frozen_policy": champion_id,
        "best_score": best_score,
        "dev": best_score,
        "seed_score": seed_score,
        "heldout": heldout_score,
        "spent_micros": spent_micros,
        "spend_state": spend_state,
        "source": "local_snapshot",
    }
    if optimizer_type is not None:
        merged_status["optimizer_type"] = str(optimizer_type)
    if seed_heldout is not None:
        merged_status["seed_heldout"] = seed_heldout
    if receipt_doc is not None:
        if "heldout_status" in receipt_doc:
            merged_status["heldout_status"] = receipt_doc["heldout_status"]
        if "heldout_error" in receipt_doc:
            merged_status["heldout_error"] = receipt_doc["heldout_error"]
        if receipt_doc.get("stop_reason") is not None and "reason" not in merged_status:
            merged_status["reason"] = receipt_doc["stop_reason"]
        if type(receipt_doc.get("steps")) is int and "step" not in merged_status:
            merged_status["step"] = receipt_doc["steps"]
        if type(receipt_doc.get("metric_calls")) is int and "rollouts_completed" not in merged_status:
            merged_status["rollouts_completed"] = receipt_doc["metric_calls"]

    # Keep visuals coherent with the verified receipt/status snapshot.
    merged_summary = {
        **summary_metrics,
        **({"dev": best_score} if best_score is not None else {}),
        **({"heldout": heldout_score} if heldout_score is not None else {}),
        **({"spent_usd": round(spent_micros / 1_000_000.0, 6)} if spent_micros is not None else {}),
    }
    merged_visuals: dict[str, Any] = {
        **visuals,
        "core": {**core, "summary_metrics": merged_summary},
        "algo": {
            **algo_visual,
            **({"selected_policy": champion_id} if champion_id is not None else {}),
        },
    }
    if receipt_doc is not None and receipt_doc.get("best_candidate") is not None:
        merged_visuals.setdefault("champion_policy", receipt_doc["best_candidate"])
    if champion_id is not None:
        merged_visuals.setdefault("champion_policy_id", champion_id)

    return SettledRunSnapshot(
        run_id=run_id,
        directory=directory,
        status=merged_status,
        visuals=merged_visuals,
        receipt=receipt_doc,
    )


def persist_sdk_run_evidence(
    result: OptimizationResult,
    plan: ResolvedRunPlan,
    receipt: RunReceipt,
) -> None:
    """Persist durable terminal `receipt.json`, `resolved_plan.json`, `status.json`, and `events.jsonl`."""
    run_dir = result.run_directory
    if run_dir is None or not run_dir.is_dir():
        return
    receipt_doc = receipt.to_dict()
    _atomic_write_json(run_dir / "receipt.json", receipt_doc)
    plan_path = run_dir / "resolved_plan.json"
    if not plan_path.exists() and not plan_path.is_symlink():
        _atomic_write_json(plan_path, plan.to_dict())
    events_path = run_dir / "events.jsonl"
    if result.events and not events_path.exists() and not events_path.is_symlink():
        lines = []
        for idx, ev in enumerate(result.events, start=1):
            row = dict(ev)
            row.setdefault("run_id", receipt.run_id)
            row.setdefault("seq", idx)
            lines.append(json.dumps(row, separators=(",", ":"), sort_keys=True))
        _atomic_write_bytes(events_path, ("\n".join(lines) + "\n").encode("utf-8"))
    status_path = run_dir / "status.json"
    if not status_path.exists() and not status_path.is_symlink():
        spent_known = (
            receipt.spent_usd_micros.state == "measured"
            and receipt.spent_usd_micros.value is not None
        )
        spent_val = receipt.spent_usd_micros.value if spent_known else None
        spend_state = "final" if spent_known else "unknown"
        status_doc: dict[str, object] = {
            "run_id": receipt.run_id,
            "status": receipt.status,
            "algorithm_id": receipt.algorithm,
            "optimizer_type": receipt.optimizer_type.value if receipt.optimizer_type is not None else None,
            "frozen_policy": receipt.champion_policy_id,
            "seed_score": receipt.seed_score,
            "best_score": receipt.best_score,
            "heldout": receipt.heldout_score,
            "seed_heldout": receipt.seed_heldout_score,
            "spent_micros": spent_val,
            "spend_state": spend_state,
            "cap_micros": plan.cost_usd_max_micros,
            "step": receipt.steps,
            "rollouts_completed": receipt.metric_calls,
            "reason": receipt.stop_reason,
            "event_seq": len(result.events),
            "directory": str(run_dir),
        }
        if not spent_known and receipt.spent_usd_micros.reason_code is not None:
            status_doc["spend_reason_code"] = receipt.spent_usd_micros.reason_code
        if receipt.heldout_status is not None:
            status_doc["heldout_status"] = receipt.heldout_status.value
        if "heldout_error" in receipt_doc:
            status_doc["heldout_error"] = receipt_doc["heldout_error"]
        _atomic_write_json(status_path, status_doc)
