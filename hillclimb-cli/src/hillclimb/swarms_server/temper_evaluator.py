"""Run-owned server-side Temper Box evaluator and durable wake router."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import time
from typing import Any, Optional

from ..domain.run_projection import is_excluded_accepted_log_status
from ..temper_boxes import (
    BoxPhase,
    NotifyUserIntent,
    OwnerKind,
    TemperBoxValidationError,
    WakeAgentIntent,
    step_temper_box,
)
from .store import SwarmsStore
from .temper_boxes_store import (
    BoxNotFoundError,
    RevisionConflictError,
    TemperBoxFiring,
    TemperBoxStore,
)
from .wire import utc_now_rfc3339

__all__ = [
    "ROUTE_OPERATOR_EVENT_STREAM",
    "ROUTE_RUN_INBOX",
    "TemperBoxEvaluationResult",
    "build_gateway_observation",
    "compute_firing_id",
    "evaluate_run_temper_boxes",
    "resolve_wake_route",
]

ROUTE_RUN_INBOX = "run_inbox"
ROUTE_OPERATOR_EVENT_STREAM = "operator_event_stream"
_STOP_STATES = frozenset({"completed", "partial", "failed", "cancelled", "in_doubt"})


@dataclass(frozen=True, slots=True)
class TemperBoxEvaluationResult:
    """Summary of one server-side Temper Box evaluation pass for a run."""

    run_id: str
    evaluated_count: int
    firings: tuple[TemperBoxFiring, ...] = ()
    paused_box_ids: tuple[str, ...] = ()


def compute_firing_id(box_id: str, trigger_event_id: str) -> str:
    """Return a deterministic firing ID for `(box_id, trigger_event_id)`."""
    digest = hashlib.sha256(f"{box_id}:{trigger_event_id}".encode("utf-8")).hexdigest()[:22]
    return f"fir_{digest}"


def resolve_wake_route(recipient_kind: OwnerKind) -> str:
    """Resolve the authorized wake delivery route for a Temper Box recipient."""
    if recipient_kind is OwnerKind.AR_WORKER:
        return ROUTE_RUN_INBOX
    return ROUTE_OPERATOR_EVENT_STREAM


def _parse_iso_dt(raw: Any) -> Optional[datetime]:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        dt = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def _wall_cutoff_seconds(record: Mapping[str, Any]) -> Optional[float]:
    metadata = record.get("metadata")
    cutoff = metadata.get("wall_cutoff") if isinstance(metadata, Mapping) else None
    elapsed_ms = cutoff.get("elapsed_ms") if isinstance(cutoff, Mapping) else None
    if type(elapsed_ms) is int and elapsed_ms >= 0:
        return elapsed_ms / 1000.0
    return None


def _duration_seconds(record: Mapping[str, Any], *, now_epoch_s: float) -> Optional[float]:
    run_state = str(record.get("state") or "").strip().lower()
    cutoff_s = _wall_cutoff_seconds(record)
    if run_state == "in_doubt" or cutoff_s is not None:
        if cutoff_s is not None:
            return cutoff_s
        end = _parse_iso_dt(record.get("closed_at"))
        start = _parse_iso_dt(record.get("started_at"))
        if start is not None and end is not None:
            return max(0.0, end.timestamp() - start.timestamp())
        return None
    start = _parse_iso_dt(record.get("started_at"))
    if start is None:
        return None
    end = _parse_iso_dt(record.get("closed_at"))
    if end is not None:
        return max(0.0, end.timestamp() - start.timestamp())
    if run_state in _STOP_STATES or run_state == "paused":
        return None
    return max(0.0, now_epoch_s - start.timestamp())


def _entry_status(entry: Mapping[str, Any]) -> str:
    meta = entry.get("metadata")
    meta_status = meta.get("status") if isinstance(meta, Mapping) else None
    return str(entry.get("outcome") or entry.get("status") or meta_status or entry.get("verdict") or "")


def _extract_scores(store: SwarmsStore, snapshot: Mapping[str, Any]) -> list[float]:
    scores: list[float] = []
    for out in snapshot.get("research_log_outputs") or ():
        if out.get("filename") != "research_log.jsonl":
            continue
        raw = store.get_cas_bytes(str(out.get("digest_sha256") or ""))
        if raw is None:
            continue
        for line in raw.decode("utf-8", errors="replace").splitlines()[-250:]:
            text = line.strip()
            if not text:
                continue
            try:
                entry = json.loads(text)
            except json.JSONDecodeError:
                continue
            if isinstance(entry, Mapping):
                if is_excluded_accepted_log_status(_entry_status(entry)):
                    continue
                val = entry.get("score")
                if not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val)):
                    scores.append(float(val))
        if scores:
            return scores
    for ev in snapshot.get("objective_measurements") or ():
        payload = ev.get("payload") if isinstance(ev, Mapping) else None
        if not isinstance(payload, Mapping):
            continue
        if str(payload.get("split") or "").strip().lower() == "public":
            continue
        val = payload.get("value")
        if val is None:
            val = payload.get("score")
        if not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val)):
            scores.append(float(val))
    return scores


def build_gateway_observation(
    store: SwarmsStore,
    run_id: str,
    *,
    now_epoch_s: Optional[float] = None,
) -> Optional[tuple[dict[str, Any], Optional[str]]]:
    """Build a `step_temper_box`-compatible observation dict directly from gateway SQLite state."""
    snapshot = store.get_run_snapshot_data(run_id, events_limit=20, tasks_limit=100, outputs_limit=20, messages_limit=1)
    if snapshot is None:
        return None
    now_s = time.time() if now_epoch_s is None else float(now_epoch_s)
    record = snapshot["run"]
    run_state = str(record.get("state") or "queued").strip().lower()
    cfg = record.get("config") if isinstance(record.get("config"), Mapping) else {}
    metadata = record.get("metadata") if isinstance(record.get("metadata"), Mapping) else {}
    raw_live_slots = metadata.get("live_slots")
    live_slots = (
        [dict(entry) for entry in raw_live_slots if isinstance(entry, Mapping)]
        if (isinstance(raw_live_slots, list) and run_state not in _STOP_STATES)
        else []
    )

    events = snapshot.get("events") or ()
    latest_event_id: Optional[str] = None
    if events:
        last_ev = events[-1]
        raw_eid = last_ev.get("event_id") if isinstance(last_ev, Mapping) else None
        if isinstance(raw_eid, str) and raw_eid.strip():
            latest_event_id = raw_eid.strip()

    raw_objectives = cfg.get("objectives")
    objectives = (
        [dict(o) for o in raw_objectives if isinstance(o, Mapping)]
        if isinstance(raw_objectives, list)
        else []
    )
    scores = _extract_scores(store, snapshot)
    workers = [
        {
            "worker_id": str(t.get("task_id") or ""),
            "role": str(t.get("role") or ""),
            "state": str(t.get("state") or "pending"),
        }
        for t in (snapshot.get("tasks") or ())
        if isinstance(t, Mapping)
    ]
    best_score = record.get("best_score")
    obs: dict[str, Any] = {
        "summary": {
            "run_id": str(record["run_id"]),
            "state": run_state,
            "best_score": best_score,
        },
        "budget": {
            "spent_usd": record.get("spent_usd"),
            "cap_usd": record.get("budget_usd"),
            "reserved_usd": record.get("reserved_usd"),
            "in_doubt_usd": record.get("unknown_reserved_usd"),
            "tokens_total": record.get("total_tokens"),
        },
        "objectives": objectives,
        "research": metadata.get("research") or {},
        "scores": scores,
        "workers": workers,
        "live_slots": live_slots,
        "dev_score": best_score,
        "duration_seconds": _duration_seconds(record, now_epoch_s=now_s),
        "event_seq": int(snapshot.get("snapshot_seq") or 0),
        "epoch": int(record.get("limits_revision") or 0),
        "failure_code": record.get("failure_code"),
        "raw_status": {
            name: record.get(name)
            for name in ("execution_closed", "accounting_final", "cleanup_complete")
        },
    }
    return obs, latest_event_id


def evaluate_run_temper_boxes(
    *,
    store: SwarmsStore,
    box_store: TemperBoxStore,
    run_id: str,
    emit_event: Callable[..., Any],
    deliver_inbox_wake: Optional[Callable[..., Any]] = None,
    trigger_event_id: Optional[str] = None,
    now_epoch_s: Optional[float] = None,
) -> TemperBoxEvaluationResult:
    """Evaluate all Temper Boxes bound to `run_id`, persist durable firings, and route wakes."""
    boxes = box_store.list_boxes(run_id=run_id)
    if not boxes:
        return TemperBoxEvaluationResult(run_id=run_id, evaluated_count=0)

    now_s = time.time() if now_epoch_s is None else float(now_epoch_s)
    built = build_gateway_observation(store, run_id, now_epoch_s=now_s)
    if built is None:
        return TemperBoxEvaluationResult(run_id=run_id, evaluated_count=0)
    obs, latest_event_id = built

    firings_out: list[TemperBoxFiring] = []
    paused_ids: list[str] = []
    evaluated = 0

    for box in boxes:
        if box.phase is BoxPhase.PAUSED or box.phase.is_terminal:
            continue
        evaluated += 1
        try:
            next_box, intents, receipt = step_temper_box(box, obs, now_epoch_s=now_s)
        except (TemperBoxValidationError, ValueError, TypeError):
            continue

        if receipt is None:
            if next_box == box:
                continue
            try:
                updated = box_store.commit_step(
                    box.box_id,
                    expected_revision=box.revision,
                    next_box=next_box,
                    receipt=None,
                )
            except (BoxNotFoundError, RevisionConflictError):
                continue
            if updated.phase is not box.phase:
                if updated.phase is BoxPhase.PAUSED:
                    paused_ids.append(updated.box_id)
                emit_event(
                    run_id,
                    kind="temper_box.updated",
                    original_kind="temper_box.updated",
                    payload={
                        "box_id": updated.box_id,
                        "template": updated.template,
                        "revision": updated.revision,
                        "phase": updated.phase.value,
                        "updated_by": updated.updated_by,
                        "box": updated.to_dict(),
                    },
                )
            continue

        wake_intent = next((i for i in intents if isinstance(i, WakeAgentIntent)), None)
        has_alert = wake_intent is not None or any(isinstance(i, NotifyUserIntent) for i in intents)

        if not has_alert:
            try:
                updated = box_store.commit_step(
                    box.box_id,
                    expected_revision=box.revision,
                    next_box=next_box,
                    receipt=receipt,
                )
            except (BoxNotFoundError, RevisionConflictError):
                continue
            emit_event(
                run_id,
                kind="temper_box.updated",
                original_kind="temper_box.updated",
                payload={
                    "box_id": updated.box_id,
                    "template": updated.template,
                    "revision": updated.revision,
                    "phase": updated.phase.value,
                    "updated_by": updated.updated_by,
                    "receipt_id": receipt.receipt_id,
                    "box": updated.to_dict(),
                },
            )
            continue

        eff_trigger_id = (
            trigger_event_id.strip()
            if isinstance(trigger_event_id, str) and trigger_event_id.strip()
            else f"tick:{latest_event_id or 'none'}:fire:{next_box.fire_count}"
        )
        firing_id = compute_firing_id(box.box_id, eff_trigger_id)
        recipient_kind = wake_intent.target_owner_kind if wake_intent is not None else box.owner_kind
        recipient_id = wake_intent.target_owner_id if wake_intent is not None else box.owner_id
        route = resolve_wake_route(recipient_kind)
        firing_payload: dict[str, Any] = {
            "template": next_box.template,
            "title": next_box.title,
            "summary": receipt.summary,
            "fire_count": next_box.fire_count,
            "box_revision": next_box.revision,
            "intents": list(receipt.intents),
            "output": dict(receipt.output),
            "wake_prompt": wake_intent.prompt if wake_intent is not None else None,
        }
        firing = TemperBoxFiring(
            firing_id=firing_id,
            box_id=box.box_id,
            run_id=run_id,
            trigger_event_id=eff_trigger_id,
            receipt_id=receipt.receipt_id,
            recipient_kind=recipient_kind,
            recipient_id=recipient_id,
            route=route,
            payload=firing_payload,
            fired_at_epoch_s=receipt.fired_at_epoch_s,
            created_at=utc_now_rfc3339(),
        )
        try:
            updated, committed = box_store.commit_step_with_firing(
                box.box_id,
                expected_revision=box.revision,
                next_box=next_box,
                receipt=receipt,
                firing=firing,
            )
        except (BoxNotFoundError, RevisionConflictError):
            continue

        if not committed:
            continue

        firings_out.append(firing)
        emit_event(
            run_id,
            kind="temper_box.fired",
            original_kind="temper_box.fired",
            payload={
                "firing_id": firing.firing_id,
                "trigger_event_id": firing.trigger_event_id,
                "receipt_id": receipt.receipt_id,
                "box_id": updated.box_id,
                "template": updated.template,
                "title": updated.title,
                "revision": updated.revision,
                "phase": updated.phase.value,
                "fire_count": updated.fire_count,
                "recipient_kind": firing.recipient_kind.value,
                "recipient_id": firing.recipient_id,
                "route": firing.route,
                "summary": receipt.summary,
                "intents": list(receipt.intents),
                "output": dict(receipt.output),
                "fired_at": receipt.fired_at_epoch_s,
                "box": updated.to_dict(),
            },
        )
        if (
            route == ROUTE_RUN_INBOX
            and wake_intent is not None
            and updated.run_id == run_id
            and deliver_inbox_wake is not None
        ):
            deliver_inbox_wake(run_id, firing=firing, wake=wake_intent)

    return TemperBoxEvaluationResult(
        run_id=run_id,
        evaluated_count=evaluated,
        firings=tuple(firings_out),
        paused_box_ids=tuple(paused_ids),
    )
