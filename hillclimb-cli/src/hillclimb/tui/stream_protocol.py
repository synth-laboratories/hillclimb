"""Typed SSE framing, monotonic cursor tracking, and pure observation delta reducer.

Implements M1 Data-Systems Stream & Projection Protocol (`SYN-6163`, `SYN-6166`):
- `MAX_SSE_FRAME_BYTES = 1_048_576 + 512` bounded incremental `SseFrameParser`.
- Per-run monotonic `StreamCursor` detecting duplicates and sequence gaps.
- Pure zero-I/O `reduce_observation(obs, frame)` folding high-frequency SSE deltas
  without triggering HTTP GET storms.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from ..ar_phase import AR_PHASE_EVENT, ARPhase
from ..candidate_handoff import (
    CANDIDATE_HANDOFF,
    DRAIN_ACTOR_EVENT,
    WALL_DRAIN_EVENT,
    CandidateHandoff,
    best_handoff,
    drain_actor_outcomes,
    drain_receipt_counts,
)
from ..diagnostics_log import format_diagnostic_fields
from ..evaluation_progress import (
    EVALUATION_PROGRESS_EVENT,
    EvaluationProgress,
    merge_evaluation_progress,
)
from ..gateway_observation import retain_newer_polled_metrics
from ..research_work import RESEARCH_EVENT, SCHEMA as RESEARCH_SCHEMA
from ..objective_measurements import (
    MAX_OBJECTIVE_MEASUREMENTS,
    OBJECTIVE_MEASURED,
    ObjectiveMeasurement,
)
from ..spend_authority import record_reconcile_merge_decision
from ..synth_v1_extractors import extract_wire_pause_reason
from ..tui_model import (
    MAX_EVENT_ENTRIES,
    ConnectionState,
    FieldAvailability,
    QualifiedCursor,
    QualifiedRunId,
    RunLifecycleState,
    RunObservation,
    RunOrigin,
    optional_finite_float,
    optional_non_negative_int,
    parse_lifecycle_state,
)
from .resource_stream_reducer import (
    fold_resource_event,
    mark_all_readback_stale,
    reconcile_readback_directories,
)
from .sse_transport import (
    MAX_SSE_FRAME_BYTES,
    CursorDisposition,
    ResyncRequired,
    SseFrame,
    SseFrameParseError,
    SseFrameParser,
    SseFrameTooLargeError,
    SseProtocolError,
    StreamCursor,
    parse_canonical_sse_id,
    parse_iso_timestamp_epoch_s,
)
from .stream_parsers import (
    ServerTemperBoxWakeConsumer,
    apply_authority_fences,
    merge_unfenced_poll_onto_current,
    parse_live_slot_list,
    parse_live_slot_progress,
    parse_temper_box_snapshot,
    parse_temper_summary,
    raw_status_updated_epoch,
    sync_wire_charge_final,
)
from .stream_reconcile import (
    has_fresher_polled_authority,
    has_regressed_polled_authority,
    is_wire_billing_supersession,
    reconcile_temper_boxes,
)
from .stream_reducers import (
    _CLOSURE_FLAGS,
    _KNOWN_NON_TERMINAL_KINDS,
    _RESYNC_TRIGGER_PREFIXES,
    _TERMINAL_KIND_TO_STATE,
    _apply_final_spend_sync,
    _build_event_entry,
    _fold_temper_box_event,
    _log_terminal_revert_blocked,
    _reduce_milestone_or_unknown,
    _reduce_settled,
    _resolve_event_kind_and_body,
    _upsert_live_slots,
)

__all__ = [
    "MAX_SSE_FRAME_BYTES",
    "_KNOWN_NON_TERMINAL_KINDS",
    "_RESYNC_TRIGGER_PREFIXES",
    "CursorDisposition",
    "QualifiedCursor",
    "QualifiedRunId",
    "ResyncRequired",
    "ServerTemperBoxWakeConsumer",
    "SseFrame",
    "SseFrameParseError",
    "SseFrameParser",
    "SseFrameTooLargeError",
    "SseProtocolError",
    "StreamCursor",
    "parse_canonical_sse_id",
    "parse_iso_timestamp_epoch_s",
    "parse_live_slot_list",
    "parse_live_slot_progress",
    "parse_temper_box_snapshot",
    "parse_temper_summary",
    "reconcile_run_observation",
    "reduce_observation",
]

_LOGGER = logging.getLogger(__name__)


def reconcile_run_observation(
    current: RunObservation,
    incoming: RunObservation,
    *,
    source: str | None = None,
) -> RunObservation | None:
    """Apply a refresh without giving unfenced status reads or resource pages an event cursor.

    Charge, guard usage, and allocation usage are fenced independently of journal `event_seq`
    and `metadata.updated_at` so late/stale usage frames never regress confirmed charges while
    authoritative billing corrections (superseding revision or finality) are honored.
    """
    if current.summary.qualified_run_id != incoming.summary.qualified_run_id:
        return None
    resolved_source = source or ("poll" if incoming.unfenced_poll else "snapshot")
    if incoming.cached_snapshot and incoming.event_seq <= current.event_seq:
        record_reconcile_merge_decision(
            run_id=current.summary.run_id,
            source=resolved_source,
            incoming_seq=incoming.event_seq,
            kept_seq=current.event_seq,
            incoming_spend=incoming.budget.spent_usd,
            kept_spend=current.budget.spent_usd,
            authority="snapshot",
            decision="merged",
            reason="cached_snapshot_marked_stale",
        )
        return replace(
            current,
            temper_boxes=incoming.temper_boxes or current.temper_boxes,
            connection_state=incoming.connection_state,
            connection_detail=incoming.connection_detail,
            cached_snapshot=True,
            **mark_all_readback_stale(current),
        )
    if any(
        current.raw_status.get(flag) is True and incoming.raw_status.get(flag) is not True
        for flag in _CLOSURE_FLAGS
    ):
        record_reconcile_merge_decision(
            run_id=current.summary.run_id,
            source=resolved_source,
            incoming_seq=incoming.event_seq,
            kept_seq=current.event_seq,
            incoming_spend=incoming.budget.spent_usd,
            kept_spend=current.budget.spent_usd,
            authority="closure",
            decision="rejected_stale_usage",
            reason="closure_flag_regression_rejected",
        )
        return None
    if current.summary.state.is_terminal and not incoming.summary.state.is_terminal:
        _log_terminal_revert_blocked(
            current,
            source=resolved_source,
            event_kind="reconcile_observation",
            incoming_state=incoming.summary.state.value,
            incoming_seq=incoming.event_seq,
        )
        return None
    if incoming.research.get("revision", -1) < current.research.get("revision", -1):
        incoming = replace(incoming, research=current.research)
    merged_readback = reconcile_readback_directories(current, incoming)
    incoming = replace(incoming, **merged_readback)
    reconciled_boxes = reconcile_temper_boxes(
        current.temper_boxes,
        incoming.temper_boxes,
        incoming_reported=incoming.temper_boxes_reported,
    )
    authoritative_billing = is_wire_billing_supersession(
        current.raw_status,
        incoming.raw_status,
        current_epoch=current.epoch,
        incoming_epoch=incoming.epoch,
    )
    before_ts = raw_status_updated_epoch(current) if incoming.unfenced_poll else None
    after_ts = raw_status_updated_epoch(incoming) if incoming.unfenced_poll else None
    if incoming.unfenced_poll:
        if before_ts is not None and after_ts is not None and after_ts < before_ts:
            record_reconcile_merge_decision(
                run_id=current.summary.run_id,
                source=resolved_source,
                incoming_seq=incoming.event_seq,
                kept_seq=current.event_seq,
                incoming_spend=incoming.budget.spent_usd,
                kept_spend=current.budget.spent_usd,
                authority="updated_at",
                decision="rejected_stale_usage",
                reason="older_status_updated_at_rejected",
            )
            return None
        run, cached_metrics = retain_newer_polled_metrics(incoming.raw_status, current.raw_status)
        if cached_metrics:
            readings = dict(incoming.objective_metric_states)
            for objective_id in cached_metrics:
                if previous := current.objective_metric_states.get(objective_id):
                    readings[objective_id] = replace(previous, cached=True)
            incoming = replace(incoming, raw_status=run, objective_metric_states=readings)
    if incoming.unfenced_poll and incoming.event_seq <= current.event_seq:
        if not incoming.terminal_result_only:
            if incoming.event_seq == current.event_seq:
                if not incoming.events and current.events:
                    candidate = replace(
                        incoming,
                        events=current.events,
                        last_event_at_epoch_s=current.last_event_at_epoch_s,
                    )
                else:
                    candidate = incoming
                return apply_authority_fences(current, candidate, incoming, source=resolved_source)
            updated_advanced = before_ts is not None and after_ts is not None and after_ts > before_ts
            if (
                not updated_advanced
                and not authoritative_billing
                and has_regressed_polled_authority(current, incoming)
                and not has_fresher_polled_authority(
                    current,
                    incoming,
                    authoritative_billing=authoritative_billing,
                    reconciled_boxes=reconciled_boxes,
                )
            ):
                return None
            candidate = merge_unfenced_poll_onto_current(current, incoming, merged_readback)
            return apply_authority_fences(current, candidate, incoming, source=resolved_source)
        spent = incoming.budget.spent_usd
        if spent is None:
            spent = current.budget.spent_usd
        has_objectives = "objectives" in incoming.raw_status
        candidate = replace(
            current,
            summary=replace(
                current.summary,
                state=incoming.summary.state,
                completed_at=incoming.summary.completed_at,
                stop_reason=incoming.summary.stop_reason or current.summary.stop_reason,
                spent_usd=spent,
            ),
            budget=replace(current.budget, spent_usd=spent),
            objectives=incoming.objectives if has_objectives else current.objectives,
            objective_metric_states=incoming.objective_metric_states if has_objectives else {
                key: replace(reading, cached=True) for key, reading in current.objective_metric_states.items()
            },
            raw_status=sync_wire_charge_final({**current.raw_status, **incoming.raw_status}),
            live_slots=(),
            last_observed_slots=incoming.last_observed_slots or current.live_slots or current.last_observed_slots,
            temper_boxes=incoming.temper_boxes or current.temper_boxes,
            workers_availability=(
                FieldAvailability.STALE if any(worker.state.is_active for worker in current.workers)
                else current.workers_availability
            ),
            sandboxes_availability=(
                FieldAvailability.STALE
                if incoming.terminal_result_only and current.sandboxes_availability is FieldAvailability.AVAILABLE
                and current.summary.state is not incoming.summary.state
                else current.sandboxes_availability
            ),
            **merged_readback,
            failure_code=incoming.failure_code,
            failure_detail=incoming.failure_detail,
            problems=incoming.problems,
            problem_records=incoming.problem_records,
            tasks=incoming.tasks if incoming.tasks else current.tasks,
            observed_at_epoch_s=incoming.observed_at_epoch_s,
            confirmed_at_epoch_s=incoming.confirmed_at_epoch_s,
            connection_state=incoming.connection_state,
            connection_detail=incoming.connection_detail,
        )
        return apply_authority_fences(current, candidate, incoming, source=resolved_source)
    if incoming.event_seq >= current.event_seq:
        return apply_authority_fences(current, incoming, incoming, source=resolved_source)
    return None


def reduce_observation(obs: RunObservation, frame: SseFrame) -> tuple[RunObservation, bool]:
    """Purely fold one `SseFrame` into a frozen `RunObservation`; returns `(next_obs, needs_resync)`."""
    raw_run_id = frame.data.get("run_id")
    if isinstance(raw_run_id, str) and raw_run_id.strip() and raw_run_id.strip() != obs.summary.run_id:
        raise ValueError(
            f"SseFrame run_id {raw_run_id!r} does not match RunObservation {obs.summary.run_id!r}"
        )
    raw_source = frame.data.get("source_name")
    if (
        isinstance(raw_source, str)
        and raw_source.strip()
        and obs.summary.source_name is not None
        and raw_source.strip() != obs.summary.source_name
    ):
        raise ValueError(
            f"SseFrame source_name {raw_source!r} does not match RunObservation {obs.summary.source_name!r}"
        )

    frame_seq = frame.sequence
    if frame_seq is not None and frame_seq < obs.event_seq:
        return obs, False

    milestone = frame.milestone_disposition(obs.event_seq)
    if milestone != "apply":
        return obs, milestone == "gap"
    kind, body = _resolve_event_kind_and_body(frame)
    next_seq = max(obs.event_seq, frame_seq) if frame_seq is not None else obs.event_seq
    raw_ts = body.get("observed_at") or body.get("created_at") or body.get("timestamp")
    parsed_epoch = parse_iso_timestamp_epoch_s(raw_ts)
    event_epoch = parsed_epoch if parsed_epoch is not None else frame.received_at_epoch_s
    next_last_event = (
        max(obs.last_event_at_epoch_s, event_epoch)
        if obs.last_event_at_epoch_s is not None
        else event_epoch
    )
    next_events = obs.events
    if frame_seq is not None and frame_seq > 0:
        journal_id = frame.journal_id
        duplicate = any(
            entry.seq == frame_seq and (
                not obs.sparse_event_sequences or not journal_id
                or not entry.journal_id or entry.journal_id == journal_id
            )
            for entry in obs.events
        )
        if not duplicate:
            entry = _build_event_entry(frame_seq, kind, body, raw_ts, journal_id=journal_id)
            next_events = (obs.events + (entry,))[-MAX_EVENT_ENTRIES:]

    if kind == "error":
        code = str(body.get("code") or body.get("error_code") or "").strip()
        detail = str(body.get("detail") or body.get("message") or body.get("error") or "").strip()
        if code and detail and code not in detail:
            conn_detail = f"{code}: {detail}"
        else:
            conn_detail = detail or code or "stream error"
        if _LOGGER.isEnabledFor(logging.WARNING):
            _LOGGER.warning(
                format_diagnostic_fields(
                    "sse.error_frame_reduced",
                    run_id=obs.summary.run_id,
                    origin=obs.summary.origin.value,
                    source="sse",
                    code=code or "stream_error",
                    reason=conn_detail,
                    retryable=body.get("retryable"),
                    seq=next_seq,
                )
            )
        return (
            replace(
                obs,
                event_seq=next_seq,
                events=next_events,
                last_event_at_epoch_s=next_last_event,
                connection_state=ConnectionState.DEGRADED,
                connection_detail=conn_detail,
            ),
            True,
        )

    base = replace(
        obs, event_seq=next_seq, events=next_events, last_event_at_epoch_s=next_last_event,
        confirmed_at_epoch_s=max(obs.confirmed_at_epoch_s or 0, frame.received_at_epoch_s),
        cached_snapshot=False,
        connection_state=ConnectionState.CONNECTED,
        connection_detail=None,
    )
    next_progress = (
        max(obs.last_progress_at_epoch_s, event_epoch)
        if obs.last_progress_at_epoch_s is not None
        else event_epoch
    )

    ownership_uncertain = obs.summary.state is RunLifecycleState.IN_DOUBT
    if ownership_uncertain and (
        kind in {"run.started", "run.resumed", "run.paused", "run.pause_drained", "run.limit_reached"} or kind in _TERMINAL_KIND_TO_STATE
    ):
        return base, True

    if (resource_folded := fold_resource_event(obs, base, kind, body, next_progress)) is not None:
        return resource_folded

    if kind == CANDIDATE_HANDOFF:
        if frame.data.get("run_id") not in (None, obs.summary.run_id):
            return obs, False
        if checkpoint := CandidateHandoff.parse(body):
            return replace(base, best_public_checkpoint=best_handoff(obs.best_public_checkpoint, checkpoint)), False
        return base, False

    if kind == AR_PHASE_EVENT:
        if ownership_uncertain or obs.summary.state.is_terminal:
            return base, False
        phase = ARPhase.parse(body)
        if phase is not None and (obs.ar_phase is None or phase > obs.ar_phase):
            live_slots = obs.live_slots if phase is ARPhase.SEED else tuple(
                slot for slot in obs.live_slots if slot.slot_tag != "seed"
            )
            return replace(
                base, ar_phase=phase, live_slots=live_slots, last_progress_at_epoch_s=next_progress,
            ), False
        return base, False

    if kind == EVALUATION_PROGRESS_EVENT:
        if frame.data.get("run_id") not in (None, obs.summary.run_id):
            return obs, False
        if progress := EvaluationProgress.parse(body):
            merged_ep = merge_evaluation_progress(obs.evaluation_progress, progress)
            return replace(base, evaluation_progress=merged_ep, last_progress_at_epoch_s=next_progress), False
        return base, False

    if kind == RESEARCH_EVENT:
        body = frame.data.get("payload")
        if (
            isinstance(body, Mapping) and body.get("schema_version") == RESEARCH_SCHEMA
            and type(body.get("revision")) is int and body["revision"] > obs.research.get("revision", -1)
        ):
            if body.get("refresh_snapshot") is True:
                return base, True
            return replace(base, research=dict(body)), False
        return base, False

    if kind == OBJECTIVE_MEASURED:
        if frame.data.get("run_id") not in (None, obs.summary.run_id):
            return obs, False
        try:
            point = ObjectiveMeasurement.from_event({**frame.data, "sequence": frame_seq})
        except (ValueError, OverflowError):
            return base, False
        if any(existing.identity == point.identity for existing in obs.objective_measurements):
            return base, False
        history = (*obs.objective_measurements, point)[-MAX_OBJECTIVE_MEASUREMENTS:]
        refresh_decisions = obs.summary.algorithm_id in {"gepa", "mipro", "mapo", "ohco"} and point.split == "validation" and point.kind == "promotion"
        return replace(base, objective_measurements=history, last_progress_at_epoch_s=next_progress), refresh_decisions

    if kind == "run.slot_progress":
        if ownership_uncertain or obs.summary.state.is_terminal:
            return base, False
        if body.get("slot_tag") == "seed" and obs.ar_phase not in {None, ARPhase.SEED}:
            return base, False
        live_slots = _upsert_live_slots(obs.live_slots, body)
        needs_resync = False
        if obs.summary.origin is RunOrigin.LOCAL_AR_BRIDGE:
            before = {
                (slot.slot_tag, slot.sandbox_phase, slot.sandbox_id)
                for slot in obs.live_slots if slot.sandbox_phase or slot.sandbox_id
            }
            after = {
                (slot.slot_tag, slot.sandbox_phase, slot.sandbox_id)
                for slot in live_slots if slot.sandbox_phase or slot.sandbox_id
            }
            needs_resync = before != after
        return replace(base, live_slots=live_slots, last_progress_at_epoch_s=next_progress), needs_resync

    if kind == "run.champion_promoted":
        score_raw = body.get("val_score") if body.get("val_score") is not None else (
            body.get("score") if body.get("score") is not None else body.get("best_score")
        )
        new_score = optional_finite_float(score_raw, field_name="champion_promoted.val_score")
        if new_score is not None:
            return (
                replace(
                    base, summary=replace(obs.summary, best_score=new_score),
                    dev_score=new_score, last_progress_at_epoch_s=next_progress,
                ),
                False,
            )
        return replace(base, last_progress_at_epoch_s=next_progress), False

    if kind == "run.temper_transition":
        temper_raw = body.get("temper") if isinstance(body.get("temper"), Mapping) else body
        new_temper = parse_temper_summary(temper_raw, fallback=obs.temper)
        return replace(base, temper=new_temper if new_temper is not None else obs.temper, last_progress_at_epoch_s=next_progress), False

    if kind in {"temper_box.created", "temper_box.updated", "temper_box.fired", "temper_box.deleted"}:
        return replace(base, temper_boxes=_fold_temper_box_event(obs.temper_boxes, kind, body)), False

    if kind == "run.algorithm_evidence":
        return replace(base, last_progress_at_epoch_s=next_progress), True

    if kind == "run.settled":
        return _reduce_settled(obs, base, body, next_progress)

    if kind == "run.pause_drained":
        return replace(base, summary=replace(obs.summary, pause_pending=False)), False

    if kind == WALL_DRAIN_EVENT:
        deadline_ms = body.get("deadline_ms")
        if frame.data.get("run_id") not in (None, obs.summary.run_id):
            return obs, False
        if type(deadline_ms) is int and deadline_ms > 0:
            requested_at = body.get("requested_at_ms")
            if requested_at is not None and requested_at == obs.summary.drain_requested_at_ms:
                return base, False
            summary = replace(
                obs.summary, drain_deadline_ms=deadline_ms,
                drain_requested_at_ms=requested_at if type(requested_at) is int else None,
                drain_receipts=drain_receipt_counts(body),
                drain_actor_outcomes=drain_actor_outcomes(body),
            )
            return replace(base, summary=summary), False
        return base, False

    if kind == DRAIN_ACTOR_EVENT:
        if frame.data.get("run_id") not in (None, obs.summary.run_id):
            return obs, False
        if (
            obs.summary.drain_requested_at_ms is not None
            and body.get("requested_at_ms") == obs.summary.drain_requested_at_ms
            and (counts := drain_receipt_counts(body)) is not None
        ):
            current = obs.summary.drain_receipts
            if current is None or (counts[0] == current[0] and counts[1] >= current[1] and counts[2] >= current[2]):
                outcomes = {**obs.summary.drain_actor_outcomes, **drain_actor_outcomes(body)}
                return replace(base, summary=replace(obs.summary, drain_receipts=counts, drain_actor_outcomes=outcomes)), False
        return base, False

    if kind == "state":
        raw_state = body.get("state")
        next_state = obs.summary.state
        unrecognized = False
        if raw_state is not None:
            try:
                next_state = parse_lifecycle_state(raw_state)
            except ValueError:
                unrecognized = True
        if obs.summary.state.is_terminal and not next_state.is_terminal:
            _log_terminal_revert_blocked(
                obs,
                source="sse",
                event_kind="state",
                incoming_state=next_state.value,
                incoming_seq=base.event_seq,
            )
            return base, True
        pause = body.get("pause")
        raw_state_lower = str(raw_state or "").strip().lower()
        pause_pending = (
            raw_state_lower == "pausing"
            or (isinstance(pause, Mapping) and pause.get("drained_at_ms") is None)
            if next_state is RunLifecycleState.PAUSED
            else False
        )
        pause_reason = (
            extract_wire_pause_reason(
                pause,
                raw_pause_reason=body.get("pause_reason"),
                trigger=body.get("trigger"),
            )
            or (obs.summary.pause_reason if next_state is RunLifecycleState.PAUSED else None)
        )
        raw_stop = body.get("stop_reason")
        stop_code = (
            raw_stop.get("code")
            if isinstance(raw_stop, Mapping) and isinstance(raw_stop.get("code"), str)
            else (raw_stop if isinstance(raw_stop, str) and raw_stop.strip() else obs.summary.stop_reason)
        )
        raw_rev = optional_non_negative_int(body.get("limits_revision"), field_name="state.limits_revision")
        rev_changed = raw_rev is not None and raw_rev > obs.epoch
        next_epoch = raw_rev if rev_changed else obs.epoch
        raw_patch: dict[str, Any] = {}
        if isinstance(raw_state, str) and raw_state.strip():
            raw_patch["state"] = raw_state.strip()
        if next_state is RunLifecycleState.PAUSED and isinstance(pause, Mapping):
            raw_patch["pause"] = dict(pause)
        if raw_rev is not None:
            raw_patch["limits_revision"] = raw_rev
        if raw_stop is not None:
            raw_patch["stop_reason"] = raw_stop
        for flag in _CLOSURE_FLAGS:
            if type(body.get(flag)) is bool and obs.raw_status.get(flag) is not True:
                raw_patch[flag] = body[flag]
        clear_pause = next_state is not RunLifecycleState.PAUSED or pause is None
        merged_raw = {**obs.raw_status, **raw_patch} if (raw_patch or clear_pause) else obs.raw_status
        if clear_pause and isinstance(merged_raw, dict):
            merged_raw.pop("pause", None)
            merged_raw.pop("pause_expires_at_ms", None)
        next_raw_status, next_budget, next_limits = _apply_final_spend_sync(obs, merged_raw)
        next_summary = replace(
            obs.summary,
            state=next_state,
            pause_pending=pause_pending,
            pause_reason=pause_reason,
            stop_reason=stop_code,
        )
        needs_resync = bool(
            unrecognized
            or rev_changed
            or next_state is RunLifecycleState.PAUSED
            or pause_pending
            or next_state.is_terminal
            or next_state is RunLifecycleState.IN_DOUBT
        )
        return (
            replace(
                base,
                summary=next_summary,
                epoch=next_epoch,
                budget=next_budget,
                limits=next_limits,
                live_slots=() if next_state.is_terminal else obs.live_slots,
                raw_status=next_raw_status,
            ),
            needs_resync,
        )

    if kind == "run.limit_reached":
        raw_stop = body.get("stop_reason")
        reason = (
            raw_stop.get("code")
            if isinstance(raw_stop, Mapping) and isinstance(raw_stop.get("code"), str)
            else (raw_stop if isinstance(raw_stop, str) and raw_stop.strip() else obs.summary.stop_reason)
        )
        pause_reason = (
            extract_wire_pause_reason(
                body.get("pause"),
                raw_pause_reason=body.get("pause_reason"),
                trigger=body.get("trigger"),
            )
            or obs.summary.pause_reason
        )
        if reason is None and pause_reason is not None:
            reason = pause_reason
        raw_patch = {"pause": dict(body["pause"])} if isinstance(body.get("pause"), Mapping) else {}
        summary = replace(obs.summary, stop_reason=reason, pause_reason=pause_reason)
        return (
            replace(
                base,
                summary=summary,
                raw_status={**obs.raw_status, **raw_patch} if raw_patch else obs.raw_status,
            ),
            True,
        )

    if kind in {"run.started", "run.resumed", "run.paused"}:
        if obs.summary.state.is_terminal:
            _log_terminal_revert_blocked(
                obs,
                source="sse",
                event_kind=kind,
                incoming_state="paused" if kind == "run.paused" else "running",
                incoming_seq=base.event_seq,
            )
            return base, True
        new_state = RunLifecycleState.PAUSED if kind == "run.paused" else RunLifecycleState.RUNNING
        if kind == "run.started" and obs.summary.state is RunLifecycleState.PAUSED:
            new_state = RunLifecycleState.PAUSED
        pause = body.get("pause")
        pause_pending = obs.summary.pause_pending
        pause_reason = obs.summary.pause_reason
        raw_patch = {}
        if kind == "run.paused":
            pause_pending = isinstance(pause, Mapping) and pause.get("drained_at_ms") is None
            pause_reason = (
                extract_wire_pause_reason(
                    pause,
                    raw_pause_reason=body.get("pause_reason"),
                    trigger=body.get("trigger"),
                )
                or pause_reason
            )
            if isinstance(pause, Mapping):
                raw_patch["pause"] = dict(pause)
        elif kind == "run.resumed":
            pause_pending = False
            pause_reason = None
        clear_pause = kind == "run.resumed"
        next_raw_status = {**obs.raw_status, **raw_patch} if (raw_patch or clear_pause) else obs.raw_status
        if clear_pause and isinstance(next_raw_status, dict):
            next_raw_status.pop("pause", None)
            next_raw_status.pop("pause_expires_at_ms", None)
        seed = optional_finite_float(body.get("seed_score"), field_name="started.seed_score") if kind == "run.started" else None
        next_live_slots = obs.live_slots
        needs_resync = kind == "run.paused"
        if kind == "run.started":
            had_seed_slot = any(slot.slot_tag == "seed" for slot in obs.live_slots)
            had_seed_worker = any(
                worker.role.strip().lower() == "seed" or worker.worker_id.strip().lower() == "seed"
                for worker in obs.workers
            )
            if had_seed_slot:
                next_live_slots = tuple(slot for slot in obs.live_slots if slot.slot_tag != "seed")
            if had_seed_slot or had_seed_worker:
                needs_resync = True
        return (
            replace(
                base,
                summary=replace(
                    obs.summary,
                    state=new_state,
                    pause_pending=pause_pending,
                    pause_reason=pause_reason,
                ),
                seed_score=seed if seed is not None else obs.seed_score,
                live_slots=next_live_slots,
                raw_status=next_raw_status,
            ),
            needs_resync,
        )

    if kind == "run.in_doubt":
        if obs.summary.state.is_terminal:
            _log_terminal_revert_blocked(
                obs,
                source="sse",
                event_kind=kind,
                incoming_state="in_doubt",
                incoming_seq=base.event_seq,
            )
            return base, True
        detail_raw = body.get("detail")
        code_raw = body.get("code")
        return replace(
            base,
            summary=replace(obs.summary, state=RunLifecycleState.IN_DOUBT, pause_pending=False),
            live_slots=(),
            last_observed_slots=(
                parse_live_slot_list(body["last_observed_slots"])
                if isinstance(body.get("last_observed_slots"), list)
                else obs.last_observed_slots or obs.live_slots
            ),
            workers=(),
            workers_availability=FieldAvailability.UNAVAILABLE,
            sandboxes=(),
            sandboxes_availability=FieldAvailability.UNAVAILABLE,
            sandbox_teardown=None,
            failure_code=code_raw if isinstance(code_raw, str) else obs.failure_code,
            failure_detail=str(detail_raw) if detail_raw else obs.failure_detail,
        ), False

    if kind in _TERMINAL_KIND_TO_STATE:
        detail_raw = body.get("detail")
        next_detail = detail_raw.strip() if isinstance(detail_raw, str) and detail_raw.strip() else obs.failure_detail
        return (
            replace(base, summary=replace(obs.summary, state=_TERMINAL_KIND_TO_STATE[kind]), live_slots=(), failure_detail=next_detail),
            True,
        )

    if kind == "limits.revised":
        rev = optional_non_negative_int(body.get("revision"), field_name="limits.revision")
        if rev is not None and rev > obs.epoch:
            return replace(base, epoch=rev), True
        return base, False

    return _reduce_milestone_or_unknown(obs, base, kind, body)
