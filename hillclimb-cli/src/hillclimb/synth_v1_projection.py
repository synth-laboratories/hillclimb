"""Pure projection builder mapping a raw synth-v1 bundle dict into `RunObservation`."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
import math
from pathlib import Path
import time
from typing import Any, Optional

from .ar_phase import ARPhase
from .research_work import SCHEMA as RESEARCH_SCHEMA
from .candidate_handoff import CandidateHandoff
from .direct_sandboxes import DirectSandboxDirectory
from .evaluation_progress import EvaluationProgress
from .objective_measurements import objective_measurement_history
from .objectives import parse_objective_declaration
from .spend_authority import extract_actor_usage_from_synth_v1
from .synth_v1_extractors import (
    _extract_duration_seconds,
    _extract_limits_budget,
    _extract_pause_reason,
    _extract_research_log_from_synth_v1,
    _extract_research_log_from_visuals,
    _extract_run_problems_from_synth_v1,
    _extract_sandboxes_from_synth_v1,
    _extract_uncached_tokens_by_model,
    _extract_workers_from_synth_v1,
    _parse_objective_metric_state,
    _parse_snapshot_summary,
)
from .synth_v1_streams import (
    _PROGRESS_EVENT_KINDS,
    _extract_events_from_synth_v1,
    _extract_messages_as_inbox,
    _extract_outputs_from_synth_v1,
    _extract_temper_boxes_with_reported,
    extract_private_services_from_bundle,
    extract_scorer_readiness_from_bundle,
    extract_trial_comparisons_from_bundle,
)
from .tui_model import (
    BudgetSnapshot,
    ConnectionState,
    FieldAvailability,
    MAX_RUN_LIST_ITEMS,
    ObjectiveDeclaration,
    ObjectiveMetricState,
    RunLifecycleState,
    RunObservation,
    RunOrigin,
    optional_finite_float,
    optional_non_negative_int,
)
from .tui_problems import (
    extract_artifact_custody_failures,
    extract_problem_records,
    extract_tasks_with_problems,
    format_problem_legacy_line,
    log_observed_problem_diagnostics,
)

__all__ = ["build_synth_v1_observation"]

_RESULT_RECOVERY_KEYS = frozenset(
    {"run", "sandboxes", "private_services", "scorer_readiness", "trial_comparisons"}
)


def build_synth_v1_observation(
    bundle: Mapping[str, Any],
    *,
    origin: RunOrigin,
    observer_socket: Optional[Path],
    sparse_event_sequences: bool,
    output_pins: dict[str, tuple[str, str]],
    now_epoch_s: Optional[float] = None,
) -> RunObservation:
    """Project a gateway observation bundle into a customer-safe `RunObservation`."""
    from .tui.run_header import parse_limits_progress
    from .tui.swarm_panels import (
        parse_swarm_actors,
        parse_swarm_findings,
        parse_swarm_services,
        parse_swarm_tasks,
    )
    from .tui.stream_protocol import (
        parse_iso_timestamp_epoch_s,
        parse_live_slot_list,
        parse_temper_summary,
    )

    snap = bundle["run"]
    limits = bundle.get("limits") if isinstance(bundle.get("limits"), Mapping) else None
    allocation = bundle.get("allocation") if isinstance(bundle.get("allocation"), Mapping) else None
    tasks = bundle.get("tasks") if isinstance(bundle.get("tasks"), Mapping) else None
    sandboxes = bundle.get("sandboxes") if isinstance(bundle.get("sandboxes"), Mapping) else None
    rlog = bundle.get("research_log") if isinstance(bundle.get("research_log"), Mapping) else None
    raw_events = bundle.get("events") if bundle.get("events") is not None else bundle.get("recent_events")
    events_doc = raw_events if isinstance(raw_events, Mapping) else None
    outputs_doc = bundle.get("outputs") if isinstance(bundle.get("outputs"), Mapping) else None
    messages_doc = bundle.get("messages") if isinstance(bundle.get("messages"), Mapping) else None
    visuals_doc = bundle.get("visuals") if isinstance(bundle.get("visuals"), Mapping) else None
    report_doc = bundle.get("report") if isinstance(bundle.get("report"), Mapping) else None

    budget = _extract_limits_budget(snap, limits, allocation=allocation)
    meta = snap.get("metadata") if isinstance(snap.get("metadata"), Mapping) else {}
    run_tokens_total = budget.tokens_total
    if run_tokens_total is None:
        run_tokens_total = optional_non_negative_int(
            meta.get("total_tokens"), field_name="metadata.total_tokens"
        )
    by_model = _extract_uncached_tokens_by_model(
        snap,
        visuals_doc,
        allocation=allocation,
        report=report_doc,
        run_tokens_total=run_tokens_total,
    )
    vis_core = (
        visuals_doc.get("core")
        if isinstance(visuals_doc, Mapping) and isinstance(visuals_doc.get("core"), Mapping)
        else {}
    )
    vis_sm = vis_core.get("summary_metrics") if isinstance(vis_core.get("summary_metrics"), Mapping) else {}
    tokens_total = run_tokens_total
    if by_model:
        totals = [m.total_tokens for m in by_model if m.total_tokens is not None]
        if totals:
            model_sum = sum(totals)
            tokens_total = max(tokens_total, model_sum) if tokens_total is not None else model_sum
    if by_model or tokens_total != budget.tokens_total:
        budget = BudgetSnapshot(
            spent_usd=budget.spent_usd,
            reserved_usd=budget.reserved_usd,
            in_doubt_usd=budget.in_doubt_usd,
            cap_usd=budget.cap_usd,
            tokens_total=tokens_total,
            uncached_tokens_by_model=by_model,
            guard_used_usd=budget.guard_used_usd,
            spend_authority=budget.spend_authority,
        )
    rollouts_completed = optional_non_negative_int(
        vis_sm.get("rollouts_completed") if vis_sm.get("rollouts_completed") is not None else meta.get("metric_calls"),
        field_name="rollouts_completed",
    )
    heldout_score = optional_finite_float(vis_sm.get("heldout"), field_name="summary_metrics.heldout")
    summary = replace(_parse_snapshot_summary(snap, origin=origin), spent_usd=budget.spent_usd, cap_usd=budget.cap_usd)
    shared = bundle.get("shared_observation") if observer_socket is not None else None
    confirmation = shared.get("confirmed_at_epoch_s") if isinstance(shared, Mapping) else None
    observed_at = (
        float(confirmation)
        if type(confirmation) in (float, int) and math.isfinite(confirmation) and confirmation > 0
        else (now_epoch_s if now_epoch_s is not None else time.time())
    )
    stale_shared = isinstance(shared, Mapping) and shared.get("stale") is True
    duration_seconds = _extract_duration_seconds(
        snap, limits, summary.state, observed_at_epoch_s=observed_at,
    )
    raw_live_slots = bundle.get("live_slots") if isinstance(bundle.get("live_slots"), list) else meta.get("live_slots")
    live_slots = parse_live_slot_list(raw_live_slots) if summary.state is not RunLifecycleState.IN_DOUBT else ()
    failure = snap.get("failure")
    owner_unavailable = (
        summary.state is RunLifecycleState.IN_DOUBT
        and isinstance(failure, Mapping)
        and failure.get("code") == "run_owner_unavailable"
    )
    if owner_unavailable:
        workers, workers_avail = (), FieldAvailability.UNAVAILABLE
        sandbox_items, sandboxes_avail = (), FieldAvailability.UNAVAILABLE
        sandbox_teardown = None
    else:
        sandbox_items, sandboxes_avail, sandbox_teardown = _extract_sandboxes_from_synth_v1(
            sandboxes, allocation=allocation, observed_at_epoch_s=observed_at, run_state=summary.state
        )
        workers, workers_avail = _extract_workers_from_synth_v1(
            limits,
            tasks,
            sandboxes,
            allocation=allocation,
            sandbox_snapshots=sandbox_items,
            live_slots=live_slots,
        )
    actor_usage = (
        ()
        if owner_unavailable
        else extract_actor_usage_from_synth_v1(
            allocation, workers=workers, sandboxes=sandbox_items, limits=limits
        )
    )
    research_log, rl_avail = _extract_research_log_from_synth_v1(rlog)
    if not research_log:
        fallback_log, fallback_avail = _extract_research_log_from_visuals(visuals_doc)
        if fallback_log:
            research_log, rl_avail = fallback_log, fallback_avail
    seed_score = optional_finite_float(meta.get("seed_score"), field_name="metadata.seed_score")
    if seed_score is None:
        for node in research_log:
            if node.kind.lower() == "seed" and node.score is not None:
                seed_score = node.score
                break
    events = _extract_events_from_synth_v1(events_doc)
    from .temper_boxes import MAX_TEMPER_FIRING_EVENTS

    firing_rows = bundle.get("temper_firing_events")
    if not isinstance(firing_rows, list):
        firing_rows = events_doc.get("items") if events_doc else None
    firing_events = (
        tuple(
            dict(row)
            for row in firing_rows
            if isinstance(row, Mapping) and row.get("kind") == "temper_box.fired" and row.get("run_id") == summary.run_id
        )[-MAX_TEMPER_FIRING_EVENTS:]
        if isinstance(firing_rows, list)
        else ()
    )
    outputs = _extract_outputs_from_synth_v1(outputs_doc)
    if isinstance(outputs_doc, Mapping) and isinstance(outputs_doc.get("items"), list):
        for item in outputs_doc["items"][:MAX_RUN_LIST_ITEMS]:
            if not isinstance(item, Mapping):
                continue
            oid = str(item.get("output_id") or "")
            ref = item.get("reference") if isinstance(item.get("reference"), Mapping) else {}
            rev = str(ref.get("revision_id") or "")
            digest = str(ref.get("digest_sha256") or "")
            if oid and rev and digest:
                output_pins[oid] = (rev, digest)
    inbox = _extract_messages_as_inbox(messages_doc)
    event_seq = max((e.seq for e in events), default=0)
    snap_seq = optional_non_negative_int(bundle.get("snapshot_seq"), field_name="snapshot_seq")
    if snap_seq is not None:
        event_seq = max(event_seq, snap_seq)

    last_event_at_epoch_s = parse_iso_timestamp_epoch_s(bundle.get("last_event_at"))
    if last_event_at_epoch_s is None:
        for ev in reversed(events):
            parsed_ev_ts = parse_iso_timestamp_epoch_s(ev.timestamp)
            if parsed_ev_ts is not None:
                last_event_at_epoch_s = parsed_ev_ts
                break
    last_progress_at_epoch_s = parse_iso_timestamp_epoch_s(bundle.get("last_progress_at"))
    if last_progress_at_epoch_s is None:
        for ev in reversed(events):
            if ev.kind.strip().lower() in _PROGRESS_EVENT_KINDS:
                parsed_prog_ts = parse_iso_timestamp_epoch_s(ev.timestamp)
                if parsed_prog_ts is not None:
                    last_progress_at_epoch_s = parsed_prog_ts
                    break

    objectives: list[ObjectiveDeclaration] = []
    objective_metric_states: dict[str, ObjectiveMetricState] = {}
    observation = bundle.get("observation")
    cached_metrics = observation.get("cached_objective_metrics") if isinstance(observation, Mapping) else None
    raw_objs = snap.get("objectives")
    if isinstance(raw_objs, list):
        for obj in raw_objs[:8]:
            if isinstance(obj, Mapping):
                try:
                    wire_state = obj.get("state")
                    declaration = parse_objective_declaration({**obj, "status": obj.get("status") or wire_state})
                except ValueError:
                    continue
                objectives.append(declaration)
                reading = obj.get("metric_state")
                if declaration.metric is not None and isinstance(reading, Mapping):
                    try:
                        objective_metric_states[declaration.id] = _parse_objective_metric_state(
                            reading, cached=isinstance(cached_metrics, list) and declaration.id in cached_metrics,
                        )
                    except (ValueError, OverflowError):
                        continue

    raw_goal = meta.get("goal_message") or snap.get("message") or snap.get("goal") or snap.get("prompt") or ""
    task_goal = str(raw_goal).strip() or None
    raw_labels = snap.get("labels") if isinstance(snap.get("labels"), Mapping) else {}
    task_labels = tuple(
        (str(k), str(v))
        for k, v in raw_labels.items()
        if not str(k).startswith("hillclimb.") and str(v).strip()
    )
    raw_failure = snap.get("failure")
    failure_code: Optional[str] = None
    failure_detail: Optional[str] = None
    if isinstance(raw_failure, Mapping):
        failure_code = str(raw_failure.get("code") or raw_failure.get("reason") or "").strip() or None
        failure_detail = str(
            raw_failure.get("detail") or raw_failure.get("message") or raw_failure.get("assessment") or ""
        ).strip() or None
    elif isinstance(raw_failure, str) and raw_failure.strip():
        failure_detail = raw_failure.strip()
    problem_records = extract_problem_records(snap.get("problems"))
    run_problems, run_problem_lines = _extract_run_problems_from_synth_v1(snap)
    problems_list = [format_problem_legacy_line(rec) for rec in problem_records] or list(run_problem_lines)
    pause_reason = _extract_pause_reason(snap, limits)
    task_items = extract_tasks_with_problems(tasks, problem_records)
    artifact_custody_failures = extract_artifact_custody_failures(
        problem_records,
        events=events,
        raw_status=snap,
        report=report_doc,
    )
    log_observed_problem_diagnostics(
        summary.run_id,
        problem_records,
        artifact_custody_failures,
        origin=origin.value,
        source="projection",
    )

    raw_temper = meta.get("temper")
    temper_summary = parse_temper_summary(raw_temper) if isinstance(raw_temper, Mapping) else None
    temper_boxes, temper_boxes_reported = _extract_temper_boxes_with_reported(bundle.get("temper_boxes"))

    connection_detail = None
    terminal_result_only = False
    unfenced_poll = isinstance(observation, Mapping) and observation.get("mode") == "polling"
    statuses = observation.get("resources") if isinstance(observation, Mapping) and isinstance(observation.get("resources"), Mapping) else None
    resource_states = (
        {key: value for key, value in statuses.items() if isinstance(key, str) and isinstance(value, str)}
        if isinstance(statuses, Mapping) else
        {key: "available" for key in ("tasks", "outputs", "allocation", "events") if isinstance(bundle.get(key), Mapping)}
    )
    raw_outputs_status = statuses.get("outputs") if statuses is not None else None
    if isinstance(raw_outputs_status, str):
        if raw_outputs_status == "available":
            outputs_avail = FieldAvailability.AVAILABLE
        elif raw_outputs_status in {"cached", "stale"}:
            outputs_avail = FieldAvailability.STALE
        else:
            outputs_avail = FieldAvailability.UNAVAILABLE
    elif outputs_doc is not None:
        outputs_avail = FieldAvailability.AVAILABLE
    elif "outputs" in bundle and bundle["outputs"] is None:
        outputs_avail = FieldAvailability.UNAVAILABLE
    else:
        outputs_avail = FieldAvailability.AVAILABLE
    direct_sandboxes = DirectSandboxDirectory.from_sandboxes(
        sandboxes, read_status=statuses.get("sandboxes") if statuses is not None else None,
    )
    private_services = extract_private_services_from_bundle(bundle, statuses=statuses)
    scorer_readiness = extract_scorer_readiness_from_bundle(bundle, statuses=statuses)
    trial_comparisons = extract_trial_comparisons_from_bundle(bundle, statuses=statuses)

    if unfenced_poll:
        event_status = statuses.get("events") if statuses is not None else None
        if not isinstance(event_status, str):
            event_status = None
        is_terminal_finalized = summary.state.is_terminal and bool(
            (budget.spend_authority is not None and budget.spend_authority.charge_final)
            or snap.get("accounting_final") is True
            or (isinstance(snap.get("charge"), Mapping) and snap["charge"].get("final") is True)
        )
        connection_detail = {
            "available": None if is_terminal_finalized else "Polling · unfenced observation",
            "cached": "Polling · cached event history",
            "partial": "Polling · catching up event history",
        }.get(event_status, "Polling · event history unavailable")
        if statuses is not None and statuses.get("run") == "closed_result":
            connection_detail = "Polling · terminal result recovered"
            terminal_result_only = (
                observation.get("terminal_result_only") is True
                or set(statuses).issubset(_RESULT_RECOVERY_KEYS)
            )
        if terminal_result_only:
            if observer_socket is not None:
                cached_event_seq = optional_non_negative_int(
                    observation.get("cached_event_seq"), field_name="observation.cached_event_seq",
                )
                if cached_event_seq is not None:
                    event_seq = max(event_seq, cached_event_seq)
            if workers_avail is FieldAvailability.AVAILABLE:
                workers_avail = FieldAvailability.STALE
            if sandboxes_avail is FieldAvailability.AVAILABLE:
                sandboxes_avail = FieldAvailability.STALE
            if outputs_avail is FieldAvailability.AVAILABLE and (statuses or {}).get("outputs") != "available":
                outputs_avail = FieldAvailability.STALE
    if stale_shared and outputs_avail is FieldAvailability.AVAILABLE:
        outputs_avail = FieldAvailability.STALE

    if direct_sandboxes is not None and (
        stale_shared or (terminal_result_only and (statuses or {}).get("sandboxes") != "available")
    ):
        direct_sandboxes = direct_sandboxes.mark_stale()
    if private_services is not None and (
        stale_shared or (terminal_result_only and (statuses or {}).get("private_services") != "available")
    ):
        private_services = private_services.mark_stale()
    if scorer_readiness is not None and (
        stale_shared or (terminal_result_only and (statuses or {}).get("scorer_readiness") != "available")
    ):
        scorer_readiness = scorer_readiness.mark_stale()
    if trial_comparisons is not None and (
        stale_shared or (terminal_result_only and (statuses or {}).get("trial_comparisons") != "available")
    ):
        trial_comparisons = trial_comparisons.mark_stale()

    pause = limits.get("pause") if isinstance(limits, Mapping) else None
    if not isinstance(pause, Mapping):
        pause = snap.get("pause") if isinstance(snap.get("pause"), Mapping) else None
    requested = None
    drained = None
    if isinstance(pause, Mapping):
        requested = optional_non_negative_int(pause.get("requested_at_ms"), field_name="limits.pause.requested_at_ms")
        drained = optional_non_negative_int(pause.get("drained_at_ms"), field_name="limits.pause.drained_at_ms")

    return RunObservation(
        summary=summary,
        event_seq=event_seq,
        epoch=int(snap.get("limits_revision") or 0),
        budget=budget,
        task_goal=task_goal,
        task_labels=task_labels,
        objectives=tuple(objectives),
        objective_metric_states=objective_metric_states,
        research=research if (
            isinstance(research := meta.get("research"), Mapping)
            and research.get("schema_version") == RESEARCH_SCHEMA
            and type(research.get("revision")) is int
        ) else {},
        objective_measurements=objective_measurement_history(bundle.get("objective_measurements")),
        best_public_checkpoint=CandidateHandoff.parse(meta.get("best_public_checkpoint")),
        ar_phase=ARPhase.parse(bundle.get("ar_phase", meta.get("ar_phase"))),
        evaluation_progress=EvaluationProgress.parse(
            bundle.get("evaluation_progress")
            if bundle.get("evaluation_progress") is not None
            else meta.get("evaluation_progress")
        ),
        dev_score=summary.best_score,
        seed_score=seed_score,
        heldout_score=heldout_score,
        duration_seconds=duration_seconds,
        rollouts_completed=rollouts_completed,
        workers=workers,
        workers_availability=workers_avail,
        sandboxes=sandbox_items,
        sandboxes_availability=sandboxes_avail,
        sandbox_teardown=sandbox_teardown,
        direct_sandboxes=direct_sandboxes,
        private_services=private_services,
        scorer_readiness=scorer_readiness,
        trial_comparisons=trial_comparisons,
        research_log=research_log,
        research_log_availability=rl_avail,
        events=events,
        temper_firing_events=firing_events,
        unfenced_poll=unfenced_poll,
        terminal_result_only=terminal_result_only,
        outputs=outputs,
        outputs_availability=outputs_avail,
        inbox=inbox,
        raw_visuals=visuals_doc if visuals_doc is not None else {},
        raw_status=dict(snap),
        observed_at_epoch_s=observed_at,
        confirmed_at_epoch_s=observed_at,
        cached_snapshot=stale_shared,
        connection_state=ConnectionState.DEGRADED if stale_shared else ConnectionState.CONNECTED,
        connection_detail="Shared snapshot cached" if stale_shared else connection_detail,
        sparse_event_sequences=sparse_event_sequences,
        failure_code=failure_code,
        failure_detail=failure_detail,
        problems=tuple(problems_list),
        run_problems=run_problems,
        pause_reason=pause_reason,
        problem_records=problem_records,
        tasks=task_items,
        actor_usage=actor_usage,
        artifact_custody_failures=artifact_custody_failures,
        temper=temper_summary,
        live_slots=() if terminal_result_only else live_slots,
        last_observed_slots=(
            parse_live_slot_list(meta.get("last_observed_slots"))
            or (live_slots if terminal_result_only else ())
        ),
        last_event_at_epoch_s=last_event_at_epoch_s,
        last_progress_at_epoch_s=last_progress_at_epoch_s,
        temper_boxes=temper_boxes,
        temper_boxes_reported=temper_boxes_reported,
        limits=parse_limits_progress(limits),
        swarm_findings=parse_swarm_findings(
            visuals_doc.get("swarm_findings") if isinstance(visuals_doc, Mapping) else None
        ),
        swarm_actors=parse_swarm_actors(allocation),
        task_states=parse_swarm_tasks(tasks),
        observation_resources=resource_states,
        swarm_services=parse_swarm_services(bundle.get("report"), bundle.get("result"), snap),
        pause_drain_seconds=(drained - requested) / 1000 if requested is not None and drained is not None and drained >= requested else None,
    )
