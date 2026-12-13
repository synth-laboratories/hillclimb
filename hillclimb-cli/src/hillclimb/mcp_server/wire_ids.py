"""Wire ID codecs and `synth-v1`/`v2` snapshot & result builders for operator MCP."""

from __future__ import annotations

import base64
from collections.abc import Mapping
from datetime import datetime, timezone
import hashlib
from typing import Any, Optional
from uuid import UUID

__all__ = [
    "MAX_EVENT_LIMIT",
    "MAX_INLINE_OUTPUT_BYTES",
    "SYNTH_V1_API_VERSION",
    "build_event_page",
    "build_run_result_doc",
    "build_run_snapshot",
    "decode_wire_run_id",
    "encode_wire_event_id",
    "encode_wire_message_id",
    "encode_wire_output_id",
    "encode_wire_run_id",
    "encode_wire_thread_id",
    "format_charge",
    "format_money_micros",
    "map_status_to_state",
    "now_rfc3339",
]

SYNTH_V1_API_VERSION = "2.0.0"
MAX_EVENT_LIMIT = 200
MAX_INLINE_OUTPUT_BYTES = 262_144


def _b64_token(raw_16_bytes: bytes) -> str:
    return base64.urlsafe_b64encode(raw_16_bytes).decode("ascii").rstrip("=")


def encode_wire_run_id(run_uuid: UUID) -> str:
    return f"run_{_b64_token(run_uuid.bytes)}"


def decode_wire_run_id(value: str) -> UUID:
    raw = value.strip()
    if raw.startswith("run_") and len(raw) == 26:
        raw_bytes = base64.urlsafe_b64decode((raw[4:] + "==").encode("ascii"))
        if len(raw_bytes) != 16:
            raise ValueError(f"Invalid wire run_id: {value!r}")
        return UUID(bytes=raw_bytes)
    return UUID(raw)


def encode_wire_event_id(run_uuid: UUID, seq: int) -> str:
    raw = run_uuid.bytes[:8] + int(seq).to_bytes(8, "big", signed=False)
    return f"evt_{_b64_token(raw)}"


def encode_wire_message_id(run_uuid: UUID, seq: int) -> str:
    raw = run_uuid.bytes[:8] + int(seq).to_bytes(8, "big", signed=False)
    return f"msg_{_b64_token(raw)}"


def encode_wire_thread_id(run_uuid: UUID) -> str:
    digest = hashlib.sha256(b"thread:" + run_uuid.bytes).digest()[:16]
    return f"thr_{_b64_token(digest)}"


def encode_wire_output_id(run_uuid: UUID, filename: str) -> str:
    digest = hashlib.sha256(b"output:" + run_uuid.bytes + b":" + filename.encode("utf-8")).digest()[:16]
    return f"out_{_b64_token(digest)}"


def now_rfc3339() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def map_status_to_state(raw_status: str, *, has_error: bool) -> tuple[str, Optional[str]]:
    if has_error:
        return "failed", "failed"
    mapping: dict[str, tuple[str, Optional[str]]] = {
        "queued": ("queued", None),
        "running": ("running", None),
        "starting": ("running", None),
        "initializing": ("running", None),
        "paused": ("paused", None),
        "completed": ("completed", "completed"),
        "cap_reached": ("partial", "partial"),
        "cancelled": ("cancelled", "cancelled"),
        "failed": ("failed", "failed"),
        "in_doubt": ("failed", "failed"),
    }
    return mapping.get(raw_status, ("failed", "failed"))


def format_money_micros(micros: int) -> dict[str, object]:
    whole, frac = divmod(micros, 1_000_000)
    return {"amount": f"{whole}.{frac:06d}", "currency": "USD"}


def format_charge(status: Mapping[str, object], *, is_final: bool) -> Optional[dict[str, object]]:
    spent_micros = status.get("spent_micros")
    if type(spent_micros) is not int or spent_micros < 0:
        return None
    return {"amount": format_money_micros(spent_micros), "final": is_final}


def build_run_snapshot(
    run_uuid: UUID,
    status: Mapping[str, object],
    *,
    plan: Optional[Any] = None,
    labels: Optional[Mapping[str, str]] = None,
    labels_revision: int = 1,
    limits_revision: int = 0,
    created_at: Optional[str] = None,
) -> dict[str, object]:
    raw_status = str(status.get("status") or "failed")
    has_error = status.get("daemon_error") is not None
    state, terminal_status = map_status_to_state(raw_status, has_error=has_error)
    is_terminal = terminal_status is not None
    algorithm_id = str(status.get("algorithm_id") or (plan.algorithm if plan is not None else "hillclimb"))
    optimizer_type_val: Optional[str] = None
    if plan is not None and getattr(plan, "optimizer_type", None) is not None:
        raw_opt = plan.optimizer_type
        optimizer_type_val = raw_opt.value if hasattr(raw_opt, "value") else str(raw_opt)
    elif isinstance(status.get("optimizer_type"), str) and str(status["optimizer_type"]).strip():
        optimizer_type_val = str(status["optimizer_type"]).strip().lower()
    else:
        from ..launcher import ALGORITHM_CHOICES, optimizer_type_for

        if algorithm_id.strip().lower() in ALGORITHM_CHOICES:
            optimizer_type_val = optimizer_type_for(algorithm_id).value
    started = created_at or now_rfc3339()
    closed = now_rfc3339() if is_terminal else None

    objectives_list: list[dict[str, object]] = []
    guidance_cov: list[dict[str, object]] = []
    if plan is not None:
        for m in getattr(plan.objectives, "metrics", ()) or ():
            objectives_list.append(
                {
                    "sensor_id": m.sensor_id,
                    "direction": m.direction.value,
                    "weight": m.weight,
                }
            )
        for idx, g in enumerate(getattr(plan, "guidance", ()) or ()):
            guidance_cov.append(
                {
                    "index": idx,
                    "priority": g.priority.value,
                    "text": g.text,
                    "status": "projected",
                }
            )

    metadata: dict[str, object] = {
        "hillclimb_run_id": str(run_uuid),
        "hillclimb_status": raw_status,
        "algorithm_id": algorithm_id,
    }
    if optimizer_type_val is not None:
        metadata["optimizer_type"] = optimizer_type_val
    if plan is not None:
        metadata["plan_digest_sha256"] = plan.plan_digest_sha256
        metadata["topology"] = plan.topology
    for key in ("event_seq", "step", "epoch", "rollouts_completed"):
        val = status.get(key)
        if type(val) is int:
            metadata[key] = val

    from ..proposer_guidance import attach_proposer_guidance_fields

    pg_holder: dict[str, object] = {}
    plan_doc = plan.to_dict() if plan is not None and hasattr(plan, "to_dict") else None
    attach_proposer_guidance_fields(pg_holder, sources=[status, plan_doc])
    if "proposer_guidance" in pg_holder:
        metadata["proposer_guidance"] = pg_holder["proposer_guidance"]
        metadata["proposer_guidance_sha256"] = pg_holder["proposer_guidance_sha256"]

    snapshot: dict[str, object] = {
        "api_version": SYNTH_V1_API_VERSION,
        "run_id": encode_wire_run_id(run_uuid),
        "hillclimb_run_id": str(run_uuid),
        "metadata": metadata,
        "labels": dict(labels or {}),
        "labels_revision": labels_revision,
        "limits_revision": limits_revision,
        "objectives": objectives_list,
        "guidance_coverage": guidance_cov,
        "state": state,
        "model": f"hillclimb/{algorithm_id}",
        "provider": "hillclimb-local",
        "result_available": is_terminal,
        "execution_closed": is_terminal,
        "accounting_final": is_terminal,
        "cleanup_complete": is_terminal,
        "problems": [],
        "problems_observed": has_error,
        "created_at": started,
        "started_at": started,
        "closed_at": closed,
    }
    charge = format_charge(status, is_final=is_terminal)
    snapshot["charge"] = charge
    if "proposer_guidance" in pg_holder:
        snapshot["proposer_guidance"] = pg_holder["proposer_guidance"]
        snapshot["proposer_guidance_sha256"] = pg_holder["proposer_guidance_sha256"]
    if has_error:
        snapshot["failure"] = status.get("daemon_error")
    return snapshot


def build_event_page(run_uuid: UUID, tail_payload: Mapping[str, object]) -> dict[str, object]:
    wire_run_id = encode_wire_run_id(run_uuid)
    raw_events = tail_payload.get("events")
    items: list[dict[str, object]] = []
    if isinstance(raw_events, list):
        for ev in raw_events:
            if not isinstance(ev, Mapping):
                continue
            seq = ev.get("seq")
            seq_int = seq if type(seq) is int and seq >= 0 else 0
            raw_kind = str(ev.get("kind") or "event")
            observed = ev.get("observed_at") or ev.get("timestamp") or ev.get("timestamp_utc")
            items.append(
                {
                    "event_id": encode_wire_event_id(run_uuid, seq_int),
                    "run_id": wire_run_id,
                    "sequence": seq_int,
                    "kind": f"hillclimb.{raw_kind}",
                    "original_kind": raw_kind,
                    "observed_at": observed if isinstance(observed, str) else None,
                    "hillclimb_event": dict(ev),
                }
            )
    next_seq = tail_payload.get("next_seq")
    has_more = bool(tail_payload.get("has_more", False))
    resume_cursor = str(next_seq) if type(next_seq) is int and next_seq > 0 else None
    page: dict[str, object] = {
        "run_id": wire_run_id,
        "has_more": has_more,
        "items": items,
        "resume_cursor": resume_cursor,
    }
    if has_more and resume_cursor is not None:
        page["next_cursor"] = resume_cursor
    return page


def build_run_result_doc(
    run_uuid: UUID,
    status: Mapping[str, object],
    champion: Mapping[str, object],
    *,
    plan: Optional[Any] = None,
    receipt: Optional[Any] = None,
    labels: Optional[Mapping[str, str]] = None,
    labels_revision: int = 1,
    limits_revision: int = 0,
    created_at: Optional[str] = None,
) -> dict[str, object]:
    raw_status = str(status.get("status") or "failed")
    has_error = status.get("daemon_error") is not None
    state, terminal_status = map_status_to_state(raw_status, has_error=has_error)
    if terminal_status is None:
        raise ValueError(f"result_not_ready: run result is not available while state is {state}")
    snapshot = build_run_snapshot(
        run_uuid,
        status,
        plan=plan,
        labels=labels,
        labels_revision=labels_revision,
        limits_revision=limits_revision,
        created_at=created_at,
    )
    wire_run_id = encode_wire_run_id(run_uuid)
    charge = format_charge(status, is_final=True)
    doc: dict[str, object] = {
        "run_id": wire_run_id,
        "hillclimb_run_id": str(run_uuid),
        "status": terminal_status,
        "state": state,
        "charge": charge,
        "spent_usd": champion.get("spent_usd"),
        "champion_policy_id": champion.get("champion_policy_id"),
        "val_score": champion.get("val_score"),
        "heldout_score": champion.get("heldout_score"),
        "policy_preview": champion.get("policy_preview"),
        "run": snapshot,
    }
    if receipt is not None:
        if hasattr(receipt, "to_dict"):
            doc["receipt"] = receipt.to_dict()
        elif isinstance(receipt, Mapping):
            doc["receipt"] = dict(receipt)
    from ..proposer_guidance import attach_proposer_guidance_fields

    receipt_map = doc.get("receipt") if isinstance(doc.get("receipt"), Mapping) else None
    plan_doc = plan.to_dict() if plan is not None and hasattr(plan, "to_dict") else None
    attach_proposer_guidance_fields(doc, sources=[status, receipt_map, snapshot, plan_doc])
    if "proposer_guidance" in doc and "proposer_guidance" not in snapshot:
        snapshot["proposer_guidance"] = doc["proposer_guidance"]
        snapshot["proposer_guidance_sha256"] = doc["proposer_guidance_sha256"]
        meta = snapshot.get("metadata")
        if isinstance(meta, dict):
            meta["proposer_guidance"] = doc["proposer_guidance"]
            meta["proposer_guidance_sha256"] = doc["proposer_guidance_sha256"]
    return doc
