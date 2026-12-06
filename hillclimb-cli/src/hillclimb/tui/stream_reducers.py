"""Event-kind classification and frame-level sub-reducers for `tui.stream_protocol`.

Split from `stream_protocol.py` to satisfy the SynthStyle <= 800 LOC module ceiling.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from ..ar_phase import AR_PHASE_EVENT
from ..candidate_handoff import CANDIDATE_HANDOFF, DRAIN_ACTOR_EVENT, WALL_DRAIN_EVENT
from ..diagnostics_log import format_diagnostic_fields
from ..evaluation_progress import EVALUATION_PROGRESS_EVENT
from ..spend_authority import (
    SpendAuthoritySnapshot,
    reconcile_spend_authority,
    record_reconcile_merge_decision,
)
from ..tui_model import (
    BudgetSnapshot,
    EventEntry,
    LimitProgress,
    LiveSlotProgress,
    ModelTokenUsage,
    RunLifecycleState,
    RunObservation,
    TemperBoxSnapshot,
    optional_finite_float,
    optional_non_negative_int,
    parse_lifecycle_state,
)
from .resource_stream_reducer import RESOURCE_EVENT_KINDS
from .sse_transport import SseFrame
from .stream_parsers import (
    _sync_spend_limit_row,
    effective_observation_spend_authority,
    parse_live_slot_list,
    parse_live_slot_progress,
    parse_temper_box_snapshot,
    parse_temper_summary,
    sync_wire_charge_final,
)

__all__ = [
    "_CLOSURE_FLAGS",
    "_EVENT_KIND_ALIASES",
    "_KNOWN_NON_TERMINAL_KINDS",
    "_RESYNC_TRIGGER_KINDS",
    "_RESYNC_TRIGGER_PREFIXES",
    "_TERMINAL_KIND_TO_STATE",
    "_apply_final_spend_sync",
    "_build_event_entry",
    "_fold_temper_box_event",
    "_is_better_score",
    "_log_terminal_revert_blocked",
    "_parse_settled_model_usage",
    "_reduce_milestone_or_unknown",
    "_reduce_settled",
    "_resolve_event_kind_and_body",
    "_upsert_live_slots",
]

_CLOSURE_FLAGS = ("execution_closed", "accounting_final", "cleanup_complete")
_LOGGER = logging.getLogger(__name__)

_EVENT_KIND_ALIASES: Mapping[str, str] = {
    "slot_progress": "run.slot_progress",
    "champion_promoted": "run.champion_promoted",
    "temper_transition": "run.temper_transition",
    "settled": "run.settled",
    "started": "run.started",
    "running": "run.started",
    "run.state": "state",
    "paused": "run.paused",
    "resumed": "run.resumed",
    "limit.reached": "run.limit_reached",
    "completed": "run.completed",
    "partial": "run.partial",
    "failed": "run.failed",
    "cancelled": "run.cancelled",
    "in_doubt": "run.in_doubt",
}

_TERMINAL_KIND_TO_STATE: Mapping[str, RunLifecycleState] = {
    "run.completed": RunLifecycleState.COMPLETED,
    "run.partial": RunLifecycleState.PARTIAL,
    "run.failed": RunLifecycleState.FAILED,
    "run.cancelled": RunLifecycleState.CANCELLED,
}

_RESYNC_TRIGGER_PREFIXES: tuple[str, ...] = (
    "objective.",
    "approval.",
    "output.",
    "artifact.",
    "research.",
    "candidate.",
    "evaluation.",
    "wait.",
    "limit.",
)

_RESYNC_TRIGGER_KINDS: frozenset[str] = frozenset(
    {
        "cancel_requested",
        "host_cancelled",
        "run.cancel_requested",
        "actor.parked",
        "actor.unparked",
        "usage_updated",
    }
)

_KNOWN_NON_TERMINAL_KINDS: frozenset[str] = frozenset(
    {
        "heartbeat",
        "run.queued",
        "run.started",
        "run.paused",
        "run.pause_drained",
        "run.limit_reached",
        WALL_DRAIN_EVENT,
        DRAIN_ACTOR_EVENT,
        "run.resumed",
        "run.message.accepted",
        "run.message.delivered",
        "run.message.disposed",
        "run.message.expired",
        "run.message.posted",
        "run.step_started",
        "run.step_end",
        "run.step_completed",
        "run.wave_end",
        "run.wave_completed",
        "run.slot_progress",
        CANDIDATE_HANDOFF,
        AR_PHASE_EVENT,
        EVALUATION_PROGRESS_EVENT,
        "run.champion_promoted",
        "run.temper_transition",
        "run.settled",
        "run.algorithm_evidence",
        "limits.revised",
        "actor.action",
        "owner.observation",
        "resource.observation",
        "timer.fired",
        *RESOURCE_EVENT_KINDS,
    }
)


def _log_terminal_revert_blocked(
    obs: RunObservation,
    *,
    source: str,
    event_kind: str,
    incoming_state: str,
    incoming_seq: int,
) -> None:
    if _LOGGER.isEnabledFor(logging.WARNING):
        _LOGGER.warning(
            format_diagnostic_fields(
                "observation.terminal_revert_blocked",
                run_id=obs.summary.run_id,
                origin=obs.summary.origin.value,
                source=source,
                code="terminal_revert_blocked",
                event_kind=event_kind,
                current_state=obs.summary.state.value,
                incoming_state=incoming_state,
                incoming_seq=incoming_seq,
                kept_seq=obs.event_seq,
                reason=(
                    f"blocked late non-terminal {event_kind} ({incoming_state}) "
                    f"from reverting terminal {obs.summary.state.value} run"
                ),
            )
        )


def _apply_final_spend_sync(
    obs: RunObservation,
    raw_status: Mapping[str, Any],
    *,
    force_charge_final: bool = False,
) -> tuple[Mapping[str, Any], BudgetSnapshot, tuple[LimitProgress, ...]]:
    finalized = force_charge_final or raw_status.get("accounting_final") is True
    synced_raw = sync_wire_charge_final(raw_status, charge_final=finalized) if finalized else raw_status
    next_budget = obs.budget
    next_limits = obs.limits
    if finalized:
        if obs.budget.spend_authority is not None and not obs.budget.spend_authority.charge_final:
            next_budget = replace(
                obs.budget,
                spend_authority=replace(obs.budget.spend_authority, charge_final=True),
            )
        next_limits = _sync_spend_limit_row(
            obs.limits,
            used=obs.budget.spent_usd,
            cap=obs.budget.cap_usd,
            charge_final=True,
        )
    return synced_raw, next_budget, next_limits


def _resolve_event_kind_and_body(frame: SseFrame) -> tuple[str, dict[str, Any]]:
    data = frame.data
    if frame.event == "milestone":
        raw_kind: object = "milestone"
    elif frame.event == "error":
        raw_kind = "error"
    elif frame.event in {"event", "message"}:
        raw_kind = data.get("kind") or data.get("type") or data.get("original_kind") or frame.event
    else:
        raw_kind = data.get("kind") or frame.event
    norm = str(raw_kind).strip().lower()
    if norm == "unknown":
        orig = data.get("original_kind")
        if isinstance(orig, str) and orig.strip() and orig.strip().lower() != "unknown":
            norm = orig.strip().lower()
    kind = _EVENT_KIND_ALIASES.get(norm, norm)
    payload = data.get("payload")
    body = {**data, **payload} if isinstance(payload, Mapping) else dict(data)
    return kind, body


def _parse_settled_model_usage(raw_list: object) -> tuple[ModelTokenUsage, ...]:
    if not isinstance(raw_list, list):
        return ()
    entries: list[ModelTokenUsage] = []
    for item in raw_list:
        if not isinstance(item, Mapping):
            continue
        model_name = str(item.get("model") or item.get("model_id") or "").strip()
        if not model_name:
            continue
        inp = optional_non_negative_int(item.get("input_tokens"), field_name="model_usage.input")
        cached = optional_non_negative_int(item.get("cached_tokens"), field_name="model_usage.cached")
        out = optional_non_negative_int(item.get("output_tokens"), field_name="model_usage.output")
        uncached = optional_non_negative_int(item.get("uncached_tokens"), field_name="model_usage.uncached")
        if uncached is None and inp is not None:
            uncached = max(0, inp - (cached or 0)) + (out or 0)
        entries.append(
            ModelTokenUsage(
                model=model_name,
                uncached_tokens=uncached,
                cached_tokens=cached,
                total_tokens=optional_non_negative_int(item.get("total_tokens"), field_name="model_usage.total"),
                calls=optional_non_negative_int(item.get("calls"), field_name="model_usage.calls"),
                cost_usd=optional_finite_float(item.get("cost_usd"), field_name="model_usage.cost"),
                median_tps=optional_finite_float(item.get("median_tps"), field_name="model_usage.median_tps"),
            )
        )
    return tuple(entries)


def _upsert_live_slots(
    existing: tuple[LiveSlotProgress, ...], body: Mapping[str, Any]
) -> tuple[LiveSlotProgress, ...]:
    raw_list = body.get("live_slots")
    if isinstance(raw_list, list):
        return parse_live_slot_list(raw_list)
    slot_tag = str(body.get("slot_tag") or "").strip()
    if not slot_tag:
        return existing
    prev = next((slot for slot in existing if slot.slot_tag == slot_tag), None)
    updated = parse_live_slot_progress(body, fallback=prev)
    if prev is None:
        return existing + (updated,)
    return tuple(updated if slot.slot_tag == slot_tag else slot for slot in existing)


def _fold_temper_box_event(
    existing: tuple[TemperBoxSnapshot, ...], kind: str, body: Mapping[str, Any]
) -> tuple[TemperBoxSnapshot, ...]:
    box_raw = body.get("box") if isinstance(body.get("box"), Mapping) else body
    box_id = str(box_raw.get("box_id") or box_raw.get("id") or "").strip()
    if not box_id:
        return existing
    if kind == "temper_box.deleted":
        return tuple(b for b in existing if b.box_id != box_id)
    prev = next((b for b in existing if b.box_id == box_id), None)
    if prev is not None:
        incoming_rev = optional_non_negative_int(box_raw.get("revision"), field_name="temper_box.revision")
        if incoming_rev is not None and incoming_rev < prev.revision:
            return existing
        updated = parse_temper_box_snapshot(box_raw, fallback=prev)
        return tuple(updated if b.box_id == box_id else b for b in existing)
    if not str(box_raw.get("template") or "").strip():
        return existing
    return existing + (parse_temper_box_snapshot(box_raw),)


def _build_event_entry(
    seq: int, kind: str, body: Mapping[str, Any], raw_ts: object, *, journal_id: str | None,
) -> EventEntry:
    parts = [
        str(body[k]).strip()
        for k in ("slot_tag", "name", "box_id", "phase", "service_id", "trial_id", "deployment_revision")
        if isinstance(body.get(k), str) and str(body[k]).strip()
    ]
    val_score = body.get("val_score")
    if isinstance(val_score, (int, float)) and not isinstance(val_score, bool):
        parts.append(f"score={float(val_score):.3f}")
    if isinstance(body.get("sandbox_id"), str) and body["sandbox_id"].strip():
        parts.append(f"sbx={body['sandbox_id'].strip()}")
    reason = body.get("reason") or body.get("message") or body.get("summary")
    if isinstance(reason, str) and reason.strip():
        parts.append(reason.strip())
    if parts:
        summary = "  ".join(parts)[:200]
    else:
        fallback_parts: list[str] = []
        for key in ("actor", "actor_id", "role", "source"):
            raw_val = body.get(key)
            if isinstance(raw_val, str) and raw_val.strip():
                val = raw_val.strip()
                if val not in fallback_parts:
                    fallback_parts.append(val)
        state_or_status = body.get("state") or body.get("status")
        if isinstance(state_or_status, str) and state_or_status.strip():
            val = state_or_status.strip()
            if val not in fallback_parts:
                fallback_parts.append(val)
        orig_kind = body.get("original_kind")
        if isinstance(orig_kind, str) and orig_kind.strip() and orig_kind.strip() != kind:
            val = orig_kind.strip()
            if val not in fallback_parts:
                fallback_parts.append(val)
        if not fallback_parts and kind in {"actor.action", "resource.observation", "owner.observation"}:
            fallback_parts.append(kind.replace(".", " "))
        summary = "  ".join(fallback_parts)[:200]
    severity = "error" if any(tok in kind for tok in ("error", "fail", "timeout", "refused", "rejected")) else "info"
    return EventEntry(
        seq=seq,
        kind=kind,
        timestamp=str(raw_ts) if isinstance(raw_ts, str) else "",
        summary=summary,
        severity=severity,
        journal_id=journal_id,
        slot_tag=str(body.get("slot_tag") or "").strip() or None,
        public_score=(
            optional_finite_float(body.get("public_score"), field_name="event.public_score")
            if kind in {"run.slot_progress", "slot_progress"} else None
        ),
        public_episodes=optional_non_negative_int(body.get("public_episodes"), field_name="event.public_episodes"),
        public_attempt=str(body.get("public_attempt") or "").strip() or None,
        attempt_status=str(body.get("eval_status") or "").strip() or None if kind == "run.settled" else None,
        attempt_score=optional_finite_float(body.get("val_score"), field_name="event.val_score") if kind == "run.settled" else None,
        slot_progress=parse_live_slot_progress(body) if kind == "run.slot_progress" and str(body.get("slot_tag") or "").strip() else None,
    )


def _is_better_score(obs: RunObservation, candidate: float) -> bool:
    if obs.dev_score is None:
        return True
    if obs.objectives and obs.objectives[0].direction == "minimize":
        return candidate < obs.dev_score
    return candidate > obs.dev_score


def _reduce_settled(
    obs: RunObservation, base: RunObservation, body: Mapping[str, Any], next_progress: float
) -> tuple[RunObservation, bool]:
    raw_live = body.get("live_slots")
    if isinstance(raw_live, list):
        next_live_slots = _upsert_live_slots((), body)
    else:
        settled_tag = str(body.get("slot_tag") or "").strip()
        next_live_slots = (
            tuple(slot for slot in obs.live_slots if slot.slot_tag != settled_tag)
            if settled_tag
            else obs.live_slots
        )
    next_rollouts = (
        optional_non_negative_int(body.get("rollouts_completed"), field_name="settled.rollouts_completed")
        if body.get("rollouts_completed") is not None
        else obs.rollouts_completed
    )
    authoritative_settled = bool(
        body.get("accounting_final") is True or body.get("charge_final") is True or body.get("final") is True
    )
    raw_tokens = optional_non_negative_int(body.get("total_tokens"), field_name="settled.total_tokens")
    if raw_tokens is not None and obs.budget.tokens_total is not None and not authoritative_settled:
        next_tokens: int | None = max(obs.budget.tokens_total, raw_tokens)
    else:
        next_tokens = raw_tokens if raw_tokens is not None else obs.budget.tokens_total

    cur_auth = effective_observation_spend_authority(obs)
    raw_micros = body.get("spent_micros")
    next_auth = cur_auth
    keep_charge = False
    if raw_micros is not None:
        micros_val = optional_non_negative_int(raw_micros, field_name="settled.spent_micros")
        candidate_spent: float | None = micros_val / 1_000_000.0 if micros_val is not None else None
        if candidate_spent is not None:
            inc_rev = optional_non_negative_int(
                body.get("accounting_revision") or body.get("charge_revision"),
                field_name="settled.accounting_revision",
            )
            inc_auth = SpendAuthoritySnapshot(
                provisional_charge_usd=candidate_spent,
                charge_final=authoritative_settled,
                charge_revision=inc_rev,
                charge_supersedes=bool(body.get("correction") is True or body.get("supersedes_revision") is not None),
            )
            merged_auth, keep_charge, _, _ = reconcile_spend_authority(cur_auth, inc_auth)
            assert merged_auth is not None
            next_auth = merged_auth
            if keep_charge:
                next_spent = obs.budget.spent_usd
                if obs.budget.spent_usd is not None and candidate_spent < obs.budget.spent_usd:
                    record_reconcile_merge_decision(
                        run_id=obs.summary.run_id,
                        source="sse",
                        incoming_seq=base.event_seq,
                        kept_seq=base.event_seq,
                        incoming_spend=candidate_spent,
                        kept_spend=obs.budget.spent_usd,
                        authority="charge",
                        decision="rejected_stale_usage",
                        reason="late_sse_settled_spend_below_confirmed",
                    )
            else:
                next_spent = candidate_spent
                if obs.budget.spent_usd is not None and candidate_spent < obs.budget.spent_usd:
                    record_reconcile_merge_decision(
                        run_id=obs.summary.run_id,
                        source="sse",
                        incoming_seq=base.event_seq,
                        kept_seq=base.event_seq,
                        incoming_spend=candidate_spent,
                        kept_spend=obs.budget.spent_usd,
                        authority="charge",
                        decision="superseded_downward",
                        reason="sse_authoritative_billing_correction",
                    )
        else:
            next_spent = obs.budget.spent_usd
    else:
        next_spent = obs.budget.spent_usd

    next_raw_status = obs.raw_status
    next_limits = obs.limits
    if authoritative_settled and (raw_micros is None or not keep_charge):
        if next_auth is not None and not next_auth.charge_final:
            next_auth = replace(next_auth, charge_final=True)
        patched_raw = dict(obs.raw_status) if isinstance(obs.raw_status, Mapping) else {}
        if body.get("accounting_final") is True or body.get("charge_final") is True:
            patched_raw["accounting_final"] = True
        next_raw_status = sync_wire_charge_final(patched_raw, charge_final=True)
        next_limits = _sync_spend_limit_row(
            obs.limits, used=next_spent, cap=obs.budget.cap_usd, charge_final=True
        )
    elif raw_micros is not None and not keep_charge and next_spent is not None:
        next_limits = _sync_spend_limit_row(
            obs.limits, used=next_spent, cap=obs.budget.cap_usd, charge_final=False
        )

    parsed_mu = _parse_settled_model_usage(body.get("model_usage"))
    next_budget = replace(
        obs.budget,
        spent_usd=next_spent,
        tokens_total=next_tokens,
        uncached_tokens_by_model=parsed_mu or obs.budget.uncached_tokens_by_model,
        spend_authority=next_auth,
    )
    next_dev = obs.dev_score
    next_summary = replace(obs.summary, spent_usd=next_spent)
    eval_status = str(body.get("eval_status") or "").strip().lower()
    val_score = optional_finite_float(body.get("val_score"), field_name="settled.val_score")
    if body.get("promoted") is True and val_score is not None and eval_status != "disqualified" and _is_better_score(obs, val_score):
        next_dev = val_score
        next_summary = replace(next_summary, best_score=val_score)
    temper_raw = body.get("temper")
    next_temper = (
        parse_temper_summary(temper_raw, fallback=obs.temper)
        if isinstance(temper_raw, Mapping)
        else obs.temper
    )
    return (
        replace(
            base,
            summary=next_summary,
            budget=next_budget,
            limits=next_limits,
            raw_status=next_raw_status,
            dev_score=next_dev,
            rollouts_completed=next_rollouts,
            live_slots=next_live_slots,
            temper=next_temper if next_temper is not None else obs.temper,
            last_progress_at_epoch_s=next_progress,
        ),
        True,
    )


def _reduce_milestone_or_unknown(
    obs: RunObservation, base: RunObservation, kind: str, body: Mapping[str, Any]
) -> tuple[RunObservation, bool]:
    raw_state = body.get("state")
    if kind == "milestone":
        next_summary = obs.summary
        next_live = obs.live_slots
        unrecognized = raw_state is None
        terminal_reverted = False
        if raw_state is not None:
            try:
                parsed_state = parse_lifecycle_state(raw_state)
            except ValueError:
                unrecognized = True
            else:
                if obs.summary.state.is_terminal and not parsed_state.is_terminal:
                    terminal_reverted = True
                    _log_terminal_revert_blocked(
                        obs,
                        source="sse",
                        event_kind="milestone",
                        incoming_state=parsed_state.value,
                        incoming_seq=base.event_seq,
                    )
                else:
                    next_summary = replace(obs.summary, state=parsed_state)
                    if parsed_state.is_terminal:
                        next_live = ()
        closure = {
            flag: body[flag] for flag in _CLOSURE_FLAGS
            if type(body.get(flag)) is bool and obs.raw_status.get(flag) is not True
        }
        merged_raw = {**obs.raw_status, **closure} if closure else obs.raw_status
        next_raw_status, next_budget, next_limits = _apply_final_spend_sync(obs, merged_raw)
        return replace(
            base,
            summary=next_summary,
            live_slots=next_live,
            budget=next_budget,
            limits=next_limits,
            raw_status=next_raw_status,
        ), bool(
            body.get("final") is True
            or unrecognized
            or terminal_reverted
            or closure.get("accounting_final") is True
        )

    if kind in _RESYNC_TRIGGER_KINDS or kind.startswith(_RESYNC_TRIGGER_PREFIXES):
        return base, True

    if kind in _KNOWN_NON_TERMINAL_KINDS:
        return base, False

    is_terminal_signal = bool(body.get("final") is True or body.get("execution_closed") is True)
    if raw_state is not None:
        try:
            parsed_state = parse_lifecycle_state(raw_state)
        except ValueError:
            is_terminal_signal = True
        else:
            if parsed_state.is_terminal:
                is_terminal_signal = True
    elif kind.startswith("run."):
        is_terminal_signal = True
    return base, is_terminal_signal
