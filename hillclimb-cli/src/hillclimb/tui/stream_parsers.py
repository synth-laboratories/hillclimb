"""Wire parsers and wake consumer for synth-v1 SSE stream protocol."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from ..spend_authority import (
    SpendAuthoritySnapshot,
    extract_spend_authority,
    reconcile_spend_authority,
    record_reconcile_merge_decision,
)
from ..tui_model import (
    FieldAvailability,
    LimitDimension,
    LimitProgress,
    RunLifecycleState,
    RunObservation,
)
from ..tui_problems import (
    extract_artifact_custody_failures,
    format_problem_legacy_line,
    log_observed_problem_diagnostics,
    reconcile_problem_records,
)
from .sse_transport import parse_iso_timestamp_epoch_s
from .stream_reconcile import (
    is_wire_billing_supersession,
    is_wire_charge_final,
    reconcile_limits,
    reconcile_model_token_usage,
    reconcile_run_problems,
    reconcile_sandboxes,
    reconcile_swarm_actors,
    reconcile_task_states,
    reconcile_temper_boxes,
    reconcile_workers,
)
from .stream_wake import (
    ServerTemperBoxWakeConsumer,
    parse_live_slot_list,
    parse_live_slot_progress,
    parse_temper_box_snapshot,
    parse_temper_summary,
)

__all__ = [
    "ServerTemperBoxWakeConsumer",
    "apply_authority_fences",
    "effective_observation_spend_authority",
    "merge_unfenced_poll_onto_current",
    "parse_live_slot_list",
    "parse_live_slot_progress",
    "parse_temper_box_snapshot",
    "parse_temper_summary",
    "raw_status_updated_epoch",
    "sync_wire_charge_final",
]


def sync_wire_charge_final(
    raw_status: Mapping[str, Any],
    *,
    charge_final: bool = False,
) -> dict[str, Any]:
    """Keep `raw_status['charge']['final'] = True` synchronized when accounting settles."""
    out = dict(raw_status)
    if charge_final or out.get("accounting_final") is True:
        charge = out.get("charge")
        if isinstance(charge, Mapping) and charge.get("final") is not True:
            out["charge"] = {**charge, "final": True}
    return out


def raw_status_updated_epoch(obs: RunObservation) -> float | None:
    raw = obs.raw_status
    if not isinstance(raw, Mapping):
        return None
    metadata = raw.get("metadata")
    nested = metadata.get("updated_at") if isinstance(metadata, Mapping) else None
    return parse_iso_timestamp_epoch_s(raw.get("updated_at") or nested)


def effective_observation_spend_authority(obs: RunObservation) -> SpendAuthoritySnapshot:
    """Resolve spend authority from `obs.budget.spend_authority` or synthesize from `obs` fields."""
    if obs.budget.spend_authority is not None:
        return obs.budget.spend_authority
    raw_status = obs.raw_status if isinstance(obs.raw_status, Mapping) else {}
    extracted = extract_spend_authority(raw_status)
    recorded_spend = next((lim for lim in obs.limits if lim.dimension is LimitDimension.SPEND), None)
    provisional = (
        extracted.provisional_charge_usd
        if extracted.provisional_charge_usd is not None
        else obs.budget.spent_usd
    )
    guard_used = (
        extracted.guard_used_usd
        if extracted.guard_used_usd is not None
        else (
            obs.budget.guard_used_usd
            if obs.budget.guard_used_usd is not None
            else (recorded_spend.used if recorded_spend is not None else None)
        )
    )
    return replace(
        extracted,
        provisional_charge_usd=provisional,
        guard_used_usd=guard_used,
        guard_reserved_usd=(
            extracted.guard_reserved_usd
            if extracted.guard_reserved_usd is not None
            else obs.budget.reserved_usd
        ),
        guard_in_doubt_usd=(
            extracted.guard_in_doubt_usd
            if extracted.guard_in_doubt_usd is not None
            else obs.budget.in_doubt_usd
        ),
    )


def _sync_spend_limit_row(
    limits: tuple[LimitProgress, ...],
    *,
    used: float | None,
    cap: float | None,
    charge_final: bool = False,
) -> tuple[LimitProgress, ...]:
    if used is None and not charge_final:
        return limits
    updated: list[LimitProgress] = []
    replaced = False
    for lim in limits:
        if lim.dimension is LimitDimension.SPEND:
            eff_used = used if used is not None else lim.used
            eff_cap = lim.cap if lim.cap is not None else cap
            eff_state = lim.state
            if charge_final and eff_state in {"lower_bound", "estimated"}:
                reached = eff_used is not None and eff_cap is not None and eff_cap > 0 and eff_used >= eff_cap
                eff_state = "reached" if reached else "measured"
            updated.append(
                LimitProgress(
                    dimension=LimitDimension.SPEND,
                    used=eff_used,
                    cap=eff_cap,
                    state=eff_state,
                )
            )
            replaced = True
        else:
            updated.append(lim)
    return tuple(updated) if replaced else limits


def _reattach_task_problems(
    tasks: tuple[Any, ...],
    problem_records: tuple[Any, ...],
) -> tuple[Any, ...]:
    if not tasks or not problem_records:
        return tasks
    by_task: dict[str, list[Any]] = {}
    for rec in problem_records:
        if rec.task_id:
            by_task.setdefault(rec.task_id, []).append(rec)
    return tuple(
        replace(task, problems=tuple(by_task.get(task.task_id, task.problems)))
        for task in tasks
    )


def apply_authority_fences(
    current: RunObservation,
    candidate: RunObservation,
    incoming: RunObservation,
    *,
    source: str,
) -> RunObservation:
    """Enforce independent charge/guard/allocation freshness and problem resolution across merges."""
    cur_auth = effective_observation_spend_authority(current)
    inc_auth = effective_observation_spend_authority(incoming)
    merged_auth, keep_charge, keep_guard, keep_alloc = reconcile_spend_authority(cur_auth, inc_auth)
    assert merged_auth is not None

    # Determine reconciled effective spent_usd
    if merged_auth.charge_final and merged_auth.provisional_charge_usd is not None:
        reconciled_spent: float | None = merged_auth.provisional_charge_usd
    elif merged_auth.provisional_charge_usd is not None and merged_auth.guard_used_usd is not None:
        reconciled_spent = max(merged_auth.provisional_charge_usd, merged_auth.guard_used_usd)
    elif merged_auth.provisional_charge_usd is not None:
        reconciled_spent = merged_auth.provisional_charge_usd
    elif merged_auth.guard_used_usd is not None:
        reconciled_spent = merged_auth.guard_used_usd
    else:
        reconciled_spent = (
            candidate.budget.spent_usd
            if candidate.budget.spent_usd is not None
            else current.budget.spent_usd
        )

    authoritative_billing = is_wire_billing_supersession(
        current.raw_status,
        incoming.raw_status,
        current_epoch=current.epoch,
        incoming_epoch=incoming.epoch,
    )
    current_charge_final = is_wire_charge_final(current.raw_status) or cur_auth.charge_final
    incoming_charge_final = is_wire_charge_final(incoming.raw_status) or inc_auth.charge_final
    epoch_advanced = incoming.epoch > current.epoch
    allow_wall_clamp = (
        incoming.summary.state != current.summary.state
        and (
            incoming.summary.state in {RunLifecycleState.PAUSED, RunLifecycleState.IN_DOUBT}
            or incoming.summary.state.is_terminal
        )
    )

    # Check if allocation usage / tokens regressed
    cur_tokens = current.budget.tokens_total
    inc_tokens = incoming.budget.tokens_total
    if keep_alloc:
        tokens_total = cur_tokens if cur_tokens is not None else candidate.budget.tokens_total
        by_model = reconcile_model_token_usage(
            current.budget.uncached_tokens_by_model,
            candidate.budget.uncached_tokens_by_model,
            authoritative_billing=False,
        )
        actor_usage = current.actor_usage if current.actor_usage else candidate.actor_usage
    else:
        if not merged_auth.allocation_final and cur_tokens is not None and inc_tokens is not None and inc_tokens < cur_tokens:
            tokens_total = cur_tokens
            by_model = reconcile_model_token_usage(
                current.budget.uncached_tokens_by_model,
                candidate.budget.uncached_tokens_by_model,
                authoritative_billing=False,
            )
            actor_usage = current.actor_usage if current.actor_usage else candidate.actor_usage
            keep_alloc = True
        else:
            tokens_total = candidate.budget.tokens_total
            by_model = reconcile_model_token_usage(
                current.budget.uncached_tokens_by_model,
                candidate.budget.uncached_tokens_by_model,
                authoritative_billing=authoritative_billing or merged_auth.allocation_final,
            )
            actor_usage = candidate.actor_usage

    keep_explicit_authority = (
        current.budget.spend_authority is not None
        or incoming.budget.spend_authority is not None
        or candidate.budget.spend_authority is not None
    )
    next_cap = (
        candidate.budget.cap_usd
        if (epoch_advanced and candidate.budget.cap_usd is not None)
        else (candidate.budget.cap_usd if candidate.budget.cap_usd is not None else current.budget.cap_usd)
    )
    next_budget = replace(
        candidate.budget,
        spent_usd=reconciled_spent,
        reserved_usd=(
            merged_auth.guard_reserved_usd
            if merged_auth.guard_reserved_usd is not None
            else candidate.budget.reserved_usd
        ),
        in_doubt_usd=(
            merged_auth.guard_in_doubt_usd
            if merged_auth.guard_in_doubt_usd is not None
            else candidate.budget.in_doubt_usd
        ),
        cap_usd=next_cap,
        tokens_total=tokens_total,
        uncached_tokens_by_model=by_model,
        guard_used_usd=(
            merged_auth.guard_used_usd
            if keep_explicit_authority
            else candidate.budget.guard_used_usd
        ),
        spend_authority=merged_auth if keep_explicit_authority else None,
    )
    next_summary = candidate.summary
    if reconciled_spent != next_summary.spent_usd and (keep_charge or next_summary.spent_usd is not None):
        next_summary = replace(next_summary, spent_usd=reconciled_spent)
    if next_cap != next_summary.cap_usd and next_cap is not None:
        next_summary = replace(next_summary, cap_usd=next_cap)

    next_raw_status = dict(candidate.raw_status)
    if keep_charge and "charge" in current.raw_status:
        next_raw_status["charge"] = current.raw_status["charge"]
    if keep_charge and current.raw_status.get("accounting_final") is True or candidate.raw_status.get("accounting_final") is True or current.raw_status.get("accounting_final") is True:
        next_raw_status["accounting_final"] = True
    finalized_spend = bool(merged_auth.charge_final or next_raw_status.get("accounting_final") is True or is_wire_charge_final(next_raw_status))
    next_raw_status = sync_wire_charge_final(next_raw_status, charge_final=finalized_spend)

    next_limits = reconcile_limits(
        current.limits,
        candidate.limits,
        authoritative_billing=authoritative_billing or (not keep_charge and incoming_charge_final),
        current_charge_final=current_charge_final,
        incoming_charge_final=incoming_charge_final,
        epoch_advanced=epoch_advanced,
        allow_wall_clamp=allow_wall_clamp,
        reconciled_spent_usd=reconciled_spent,
    )
    if keep_guard and current.limits:
        cur_spend_lim = next((lim for lim in current.limits if lim.dimension is LimitDimension.SPEND), None)
        if cur_spend_lim is not None:
            next_limits = _sync_spend_limit_row(
                next_limits,
                used=cur_spend_lim.used,
                cap=next_budget.cap_usd or cur_spend_lim.cap,
                charge_final=finalized_spend,
            )
    elif reconciled_spent is not None and not (current_charge_final and not incoming_charge_final):
        guard_lim_used = (
            reconciled_spent
            if (authoritative_billing or (not keep_charge and incoming_charge_final))
            else (
                merged_auth.guard_used_usd
                if merged_auth.guard_used_usd is not None
                else reconciled_spent
            )
        )
        next_limits = _sync_spend_limit_row(
            next_limits, used=guard_lim_used, cap=next_budget.cap_usd, charge_final=finalized_spend
        )
    elif finalized_spend:
        next_limits = _sync_spend_limit_row(
            next_limits, used=reconciled_spent, cap=next_budget.cap_usd, charge_final=True
        )

    reconciled_actors = reconcile_swarm_actors(
        current.swarm_actors,
        candidate.swarm_actors,
        authoritative_billing=authoritative_billing,
        current_charge_final=current_charge_final,
        incoming_charge_final=incoming_charge_final,
    )
    reconciled_sandboxes, sandboxes_avail, sandbox_teardown = reconcile_sandboxes(current, candidate)
    reconciled_workers, workers_avail = reconcile_workers(current, candidate, reconciled_sandboxes)
    reconciled_tasks = reconcile_task_states(current.task_states, candidate.task_states)
    reconciled_boxes = reconcile_temper_boxes(
        current.temper_boxes,
        candidate.temper_boxes,
        incoming_reported=candidate.temper_boxes_reported,
    )
    problems_observed = (
        isinstance(incoming.raw_status.get("problems"), list)
        and not incoming.terminal_result_only
    )
    merged_run_problems = reconcile_run_problems(
        current.run_problems,
        incoming.run_problems,
        problems_observed=problems_observed,
    )
    duration_seconds = candidate.duration_seconds
    if (
        not allow_wall_clamp
        and current.duration_seconds is not None
        and (duration_seconds is None or duration_seconds < current.duration_seconds)
    ):
        duration_seconds = current.duration_seconds

    merged_problems = reconcile_problem_records(
        current.problem_records,
        incoming.problem_records,
        problems_observed=problems_observed,
    )
    if merged_problems:
        legacy_problems = tuple(format_problem_legacy_line(rec) for rec in merged_problems)
    else:
        legacy_problems = candidate.problems
    next_tasks = _reattach_task_problems(
        candidate.tasks if candidate.tasks else current.tasks,
        merged_problems,
    )
    next_custody = extract_artifact_custody_failures(
        merged_problems,
        events=candidate.events,
        raw_status=next_raw_status,
    )
    if not next_custody and current.artifact_custody_failures and not any(r.resolved for r in merged_problems):
        next_custody = current.artifact_custody_failures
    log_observed_problem_diagnostics(
        current.summary.run_id,
        merged_problems,
        next_custody,
        origin=current.summary.origin.value,
        source=source,
    )

    inc_spend = inc_auth.provisional_charge_usd if inc_auth.provisional_charge_usd is not None else incoming.budget.spent_usd
    cur_spend = cur_auth.provisional_charge_usd if cur_auth.provisional_charge_usd is not None else current.budget.spent_usd
    rejected_parts: list[str] = []
    if keep_charge and inc_spend is not None and cur_spend is not None and inc_spend < cur_spend:
        rejected_parts.append("charge")
    if (
        keep_guard
        and inc_auth.guard_used_usd is not None
        and cur_auth.guard_used_usd is not None
        and inc_auth.guard_used_usd < cur_auth.guard_used_usd
    ):
        rejected_parts.append("guard")
    if keep_alloc and (
        (
            inc_auth.allocation_sequence is not None
            and cur_auth.allocation_sequence is not None
            and inc_auth.allocation_sequence < cur_auth.allocation_sequence
        )
        or (cur_tokens is not None and inc_tokens is not None and inc_tokens < cur_tokens)
    ):
        rejected_parts.append("allocation")

    downward_correction = (
        not keep_charge
        and inc_spend is not None
        and cur_spend is not None
        and inc_spend < cur_spend
    )
    if rejected_parts:
        decision = "rejected_stale_usage"
        authority_label = "/".join(rejected_parts)
        reason = f"retained fresher {', '.join(rejected_parts)} independent of event_seq"
    elif downward_correction:
        decision = "superseded_downward"
        authority_label = "charge"
        reason = (
            "charge_final_supersedes_provisional"
            if inc_auth.charge_final and not cur_auth.charge_final
            else "charge_revision_supersedes_prior"
        )
    else:
        decision = "merged" if candidate.event_seq <= current.event_seq else "accepted"
        authority_label = "charge+guard+allocation"
        reason = "fresher_or_equal_authorities"

    record_reconcile_merge_decision(
        run_id=current.summary.run_id,
        source=source,
        incoming_seq=incoming.event_seq,
        kept_seq=candidate.event_seq,
        incoming_spend=inc_spend,
        kept_spend=reconciled_spent,
        authority=authority_label,
        decision=decision,
        reason=reason,
    )

    return replace(
        candidate,
        summary=next_summary,
        epoch=max(current.epoch, candidate.epoch),
        budget=next_budget,
        limits=next_limits,
        duration_seconds=duration_seconds,
        sandboxes=reconciled_sandboxes,
        sandboxes_availability=sandboxes_avail,
        sandbox_teardown=sandbox_teardown,
        workers=reconciled_workers,
        workers_availability=workers_avail,
        swarm_actors=reconciled_actors,
        task_states=reconciled_tasks,
        temper_boxes=reconciled_boxes,
        temper_boxes_reported=current.temper_boxes_reported or candidate.temper_boxes_reported,
        raw_status=next_raw_status,
        actor_usage=actor_usage,
        run_problems=merged_run_problems,
        problem_records=merged_problems,
        problems=legacy_problems,
        tasks=next_tasks,
        artifact_custody_failures=next_custody,
    )


def merge_unfenced_poll_onto_current(
    current: RunObservation,
    incoming: RunObservation,
    merged_readback: Mapping[str, Any],
) -> RunObservation:
    """Merge fresher polled status/budget/workers/sandboxes/outputs while preserving event cursor."""
    spent = incoming.budget.spent_usd if incoming.budget.spent_usd is not None else current.budget.spent_usd
    reserved = incoming.budget.reserved_usd if incoming.budget.reserved_usd is not None else current.budget.reserved_usd
    in_doubt = incoming.budget.in_doubt_usd if incoming.budget.in_doubt_usd is not None else current.budget.in_doubt_usd
    cap = incoming.budget.cap_usd if incoming.budget.cap_usd is not None else current.budget.cap_usd
    if incoming.budget.tokens_total is not None and current.budget.tokens_total is not None:
        tokens_total: int | None = max(current.budget.tokens_total, incoming.budget.tokens_total)
    else:
        tokens_total = (
            incoming.budget.tokens_total
            if incoming.budget.tokens_total is not None
            else current.budget.tokens_total
        )
    by_model = (
        incoming.budget.uncached_tokens_by_model
        if incoming.budget.uncached_tokens_by_model
        else current.budget.uncached_tokens_by_model
    )
    next_budget = replace(
        current.budget,
        spent_usd=spent,
        reserved_usd=reserved,
        in_doubt_usd=in_doubt,
        cap_usd=cap,
        tokens_total=tokens_total,
        uncached_tokens_by_model=by_model,
        guard_used_usd=(
            incoming.budget.guard_used_usd
            if incoming.budget.guard_used_usd is not None
            else current.budget.guard_used_usd
        ),
        spend_authority=incoming.budget.spend_authority or current.budget.spend_authority,
    )
    next_pause_reason = (
        incoming.summary.pause_reason
        if incoming.summary.pause_reason is not None
        else (current.summary.pause_reason if incoming.summary.state is current.summary.state else None)
    )
    next_summary = replace(
        current.summary,
        state=incoming.summary.state,
        pause_pending=incoming.summary.pause_pending,
        pause_reason=next_pause_reason,
        completed_at=incoming.summary.completed_at or current.summary.completed_at,
        stop_reason=incoming.summary.stop_reason or current.summary.stop_reason,
        provenance_label=incoming.summary.provenance_label or current.summary.provenance_label,
        spent_usd=spent,
        cap_usd=cap,
        best_score=(
            incoming.summary.best_score
            if incoming.summary.best_score is not None
            else current.summary.best_score
        ),
        drain_deadline_ms=(
            incoming.summary.drain_deadline_ms
            if incoming.summary.drain_deadline_ms is not None
            else current.summary.drain_deadline_ms
        ),
        drain_requested_at_ms=(
            incoming.summary.drain_requested_at_ms
            if incoming.summary.drain_requested_at_ms is not None
            else current.summary.drain_requested_at_ms
        ),
        drain_receipts=(
            incoming.summary.drain_receipts
            if incoming.summary.drain_receipts is not None
            else current.summary.drain_receipts
        ),
    )

    if incoming.workers_availability is FieldAvailability.AVAILABLE:
        next_workers, next_workers_avail = incoming.workers, incoming.workers_availability
    elif (
        incoming.summary.state.is_terminal
        and incoming.raw_status.get("execution_closed") is True
        and any(worker.state.is_active for worker in current.workers)
    ):
        next_workers, next_workers_avail = current.workers, FieldAvailability.STALE
    else:
        next_workers, next_workers_avail = current.workers, current.workers_availability

    if incoming.sandboxes_availability is FieldAvailability.AVAILABLE:
        next_sandboxes = incoming.sandboxes
        next_sandboxes_avail = incoming.sandboxes_availability
        next_teardown = incoming.sandbox_teardown or current.sandbox_teardown
    else:
        next_sandboxes = current.sandboxes
        next_sandboxes_avail = current.sandboxes_availability
        next_teardown = current.sandbox_teardown

    if incoming.outputs_availability is FieldAvailability.AVAILABLE:
        next_outputs, next_outputs_avail = incoming.outputs, incoming.outputs_availability
    elif current.outputs and current.outputs_availability is FieldAvailability.AVAILABLE:
        next_outputs, next_outputs_avail = current.outputs, FieldAvailability.STALE
    else:
        next_outputs, next_outputs_avail = current.outputs, incoming.outputs_availability

    if incoming.research_log_availability is FieldAvailability.AVAILABLE:
        next_research_log = incoming.research_log
        next_research_log_avail = incoming.research_log_availability
    else:
        next_research_log = current.research_log
        next_research_log_avail = current.research_log_availability

    next_inbox = incoming.inbox if incoming.inbox else current.inbox
    if incoming.rollouts_completed is not None and current.rollouts_completed is not None:
        next_rollouts: int | None = max(current.rollouts_completed, incoming.rollouts_completed)
    else:
        next_rollouts = (
            incoming.rollouts_completed
            if incoming.rollouts_completed is not None
            else current.rollouts_completed
        )
    next_temper = incoming.temper if incoming.temper is not None else current.temper
    next_temper_boxes = incoming.temper_boxes if incoming.temper_boxes else current.temper_boxes

    merged_raw_status = {**current.raw_status, **incoming.raw_status}
    if current.raw_status.get("accounting_final") is True:
        merged_raw_status["accounting_final"] = True
    if incoming.summary.state is not RunLifecycleState.PAUSED or incoming.raw_status.get("pause") is None:
        merged_raw_status.pop("pause", None)
        merged_raw_status.pop("pause_expires_at_ms", None)
    merged_raw_status = sync_wire_charge_final(merged_raw_status)

    has_objectives = "objectives" in incoming.raw_status
    next_objectives = incoming.objectives if has_objectives else current.objectives
    next_obj_states = (
        incoming.objective_metric_states if has_objectives else current.objective_metric_states
    )
    if incoming.summary.state.is_terminal:
        next_live_slots = ()
        next_last_slots = incoming.last_observed_slots or current.live_slots or current.last_observed_slots
    else:
        next_live_slots = incoming.live_slots if incoming.live_slots else current.live_slots
        next_last_slots = incoming.last_observed_slots or current.last_observed_slots

    next_last_event = current.last_event_at_epoch_s
    if incoming.last_event_at_epoch_s is not None:
        next_last_event = (
            max(next_last_event, incoming.last_event_at_epoch_s)
            if next_last_event is not None
            else incoming.last_event_at_epoch_s
        )
    next_last_progress = current.last_progress_at_epoch_s
    if incoming.last_progress_at_epoch_s is not None:
        next_last_progress = (
            max(next_last_progress, incoming.last_progress_at_epoch_s)
            if next_last_progress is not None
            else incoming.last_progress_at_epoch_s
        )
    next_confirmed = incoming.confirmed_at_epoch_s
    if current.confirmed_at_epoch_s is not None and next_confirmed is not None:
        next_confirmed = max(current.confirmed_at_epoch_s, next_confirmed)
    elif next_confirmed is None:
        next_confirmed = current.confirmed_at_epoch_s

    problems_observed = (
        isinstance(incoming.raw_status.get("problems"), list)
        and not incoming.terminal_result_only
    )
    merged_poll_problems = reconcile_problem_records(
        current.problem_records,
        incoming.problem_records,
        problems_observed=problems_observed,
    )
    merged_poll_run_problems = reconcile_run_problems(
        current.run_problems,
        incoming.run_problems,
        problems_observed=problems_observed,
    )
    merged_poll_legacy_problems = (
        tuple(format_problem_legacy_line(rec) for rec in merged_poll_problems)
        if merged_poll_problems
        else (incoming.problems if incoming.problems else current.problems)
    )

    return replace(
        current,
        summary=next_summary,
        epoch=max(current.epoch, incoming.epoch),
        budget=next_budget,
        limits=incoming.limits if incoming.limits else current.limits,
        objectives=next_objectives,
        objective_metric_states=next_obj_states,
        dev_score=incoming.dev_score if incoming.dev_score is not None else current.dev_score,
        heldout_score=incoming.heldout_score if incoming.heldout_score is not None else current.heldout_score,
        duration_seconds=(
            incoming.duration_seconds
            if incoming.duration_seconds is not None
            else current.duration_seconds
        ),
        workers=next_workers,
        workers_availability=next_workers_avail,
        sandboxes=next_sandboxes,
        sandboxes_availability=next_sandboxes_avail,
        sandbox_teardown=next_teardown,
        outputs=next_outputs,
        outputs_availability=next_outputs_avail,
        research_log=next_research_log,
        research_log_availability=next_research_log_avail,
        inbox=next_inbox,
        rollouts_completed=next_rollouts,
        temper=next_temper,
        temper_boxes=next_temper_boxes,
        live_slots=next_live_slots,
        last_observed_slots=next_last_slots,
        raw_status=merged_raw_status,
        failure_code=incoming.failure_code if incoming.failure_code is not None else current.failure_code,
        failure_detail=incoming.failure_detail if incoming.failure_detail is not None else current.failure_detail,
        problems=merged_poll_legacy_problems,
        run_problems=merged_poll_run_problems,
        pause_reason=(
            incoming.pause_reason
            if incoming.pause_reason is not None
            else (current.pause_reason if incoming.summary.state is RunLifecycleState.PAUSED else None)
        ),
        problem_records=merged_poll_problems,
        tasks=incoming.tasks if incoming.tasks else current.tasks,
        actor_usage=incoming.actor_usage if incoming.actor_usage else current.actor_usage,
        artifact_custody_failures=(
            incoming.artifact_custody_failures
            if incoming.artifact_custody_failures
            else current.artifact_custody_failures
        ),
        swarm_findings=incoming.swarm_findings if incoming.swarm_findings else current.swarm_findings,
        swarm_actors=incoming.swarm_actors if incoming.swarm_actors else current.swarm_actors,
        task_states=incoming.task_states if incoming.task_states else current.task_states,
        swarm_services=incoming.swarm_services if not incoming.terminal_result_only else current.swarm_services,
        observation_resources={**current.observation_resources, **incoming.observation_resources, "events": "cached"},
        pause_drain_seconds=(
            incoming.pause_drain_seconds
            if incoming.pause_drain_seconds is not None
            else current.pause_drain_seconds
        ),
        temper_boxes_reported=current.temper_boxes_reported or incoming.temper_boxes_reported,
        temper_firing_events=incoming.temper_firing_events or current.temper_firing_events,
        last_event_at_epoch_s=next_last_event,
        last_progress_at_epoch_s=next_last_progress,
        observed_at_epoch_s=incoming.observed_at_epoch_s or current.observed_at_epoch_s,
        confirmed_at_epoch_s=next_confirmed,
        cached_snapshot=incoming.cached_snapshot,
        connection_state=incoming.connection_state,
        connection_detail=(
            "Polling · cached event history"
            if incoming.event_seq < current.event_seq
            and incoming.connection_detail == "Polling · unfenced observation"
            else incoming.connection_detail
        ),
        **merged_readback,
    )
