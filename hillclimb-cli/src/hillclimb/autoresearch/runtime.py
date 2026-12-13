"""Unified Gen-3 Autoresearch & Swarms coordinator returning standard `OptimizationResult`."""

from __future__ import annotations

import inspect
import json
import sqlite3
import threading
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

from ..ar_phase import ARPhase
from ..removed_knobs import WALL_STOP_REASON
from ..sdk.heldout import HeldoutStatus, evaluate_heldout_splits, format_heldout_unavailable_log
from .daemon_bridge import AutoresearchDaemonBridge
from .ledger import append_jsonl_record, record_run_summary, sandbox_usage_count, sandbox_usage_unmeasured
from .plan_result import SPEND_UNKNOWN_REASON
from .plan_seed import sandbox_spend_unknown_for_result
from .proposers import ProposerFn, default_loopback_proposer, no_candidate_reason, policy_sha
from .provenance import (
    append_actor_research_entries,
    build_autoresearch_summary_doc,
    build_checkpoint_snapshot,
    build_controller_provenance,
    record_slot_model_usage,
    resolve_run_accounting,
    restore_checkpoint_state,
    sandbox_provider_uses_sandbox,
)
from .request import OptimizationRequest
from .research_log import ResearchLogTree
from .runtime_setup import (
    add_optional_usd,
    evaluate_legacy_slot,
    prepare_run_directory,
    resolve_legacy_topology,
    settle_legacy_slot_llm_cost,
)
from .specialty_log import NullRunLog, SpecialtyRunLog
from .target import (
    AutoresearchTarget,
    CallbackTargetAdapter,
    ContainerTargetAdapter,
    HarborTargetAdapter,
    TargetEvalResult,
    TargetEvalStatus,
    WorkspaceTargetAdapter,
)
from .topologies import (
    AgentOutcome,
    AgentSlot,
    TopologyState,
    get_topology,
)
from .verification_schedule import (
    ScheduleDecisionKind,
    VerificationScheduleContext,
    VerificationScheduler,
)

__all__ = [
    "AUTORESEARCH_RUN_SCHEMA",
    "ProposerFn",
    "default_loopback_proposer",
    "run_autoresearch",
]

AUTORESEARCH_RUN_SCHEMA = "hillclimb.autoresearch_run.v1"

def run_autoresearch(
    request: OptimizationRequest,
    *,
    target: AutoresearchTarget,
    proposer: Optional[ProposerFn] = None,
    output_dir: Optional[Path] = None,
    run_id: Optional[str] = None,
    seed_was_str: bool = False,
    on_event: Optional[Callable[[Mapping[str, object]], None]] = None,
    ledger_path: Optional[Path] = None,
    record_ledger: bool = False,
    stop_event: Optional[threading.Event] = None,
    pause_event: Optional[threading.Event] = None,
    write_mask: Optional[Any] = None,
    target_score: Optional[float] = None,
    enable_daemon_bridge: bool = True,
    daemon_socket_path: Optional[Path] = None,
    on_bridge_ready: Optional[Callable[[AutoresearchDaemonBridge], None]] = None,
    run_log: Optional[SpecialtyRunLog] = None,
    scheduler: Optional[VerificationScheduler] = None,
    enforce_verification_reserve: bool = False,
    base_reserve_seconds: int = 120,
    min_actor_seconds: int = 30,
    promotion_epsilon: float = 1e-9,
    fail_on_invalid_baseline: bool = False,
    checkpoint_state: Optional[Mapping[str, Any]] = None,
    on_checkpoint: Optional[Callable[[dict[str, Any]], None]] = None,
    use_native_daemon: bool = False,
) -> Any:
    """Run unified `AR-SINGLE` or `AR-SWARM` over any `AutoresearchTarget` and return `OptimizationResult`."""
    from ..sdk import OptimizationResult

    request.validate()
    if request.role_models is not None:
        from .role_roster import RoleRosterError

        raise RoleRosterError("autoresearch.role_models requires a native campaign bound to a role gateway")
    if use_native_daemon:
        from .native_daemon_exec import run_request_via_native_daemon

        return run_request_via_native_daemon(
            request,
            output_dir=output_dir,
            run_id=run_id,
            on_event=on_event,
            stop_event=stop_event,
            pause_event=pause_event,
        )
    run_log = run_log if run_log is not None else NullRunLog()
    if not request.loopback:
        if isinstance(target, WorkspaceTargetAdapter):
            raise ValueError(
                "Live autoresearch (loopback=False) cannot use WorkspaceTargetAdapter; "
                "wire a real container, harbor, or callback target"
            )
        if proposer is None:
            raise ValueError(
                "Live autoresearch (loopback=False) requires an explicit proposer; "
                "refusing to run steps with proposer=None"
            )
    resolved_run_id = run_id or f"ar-{request.mode}-{uuid4().hex[:12]}"
    resolved_out = prepare_run_directory(request, output_dir, resolved_run_id)
    work_root = resolved_out / "work"
    work_root.mkdir(parents=True, exist_ok=True)
    events_jsonl = resolved_out / "events.jsonl"

    topology = get_topology(request.topology).configured(request.topology_options)
    topo_prov = topology.provenance()
    topo_cfg = resolve_legacy_topology(request, topology)
    total_steps = topology.total_steps(topo_cfg)
    req_doc = request.to_dict()
    req_doc["ar_semantics_version"] = topo_prov.ar_semantics_version
    req_doc["swarm"]["provenance"] = topo_prov.to_dict()
    (resolved_out / "request.json").write_text(json.dumps(req_doc, indent=2) + "\n", encoding="utf-8")

    collected_events: list[dict[str, object]] = []
    event_seq = 0
    event_lock = threading.Lock()
    planned_agents = topology.planned_total_agents(topo_cfg)
    eff_stop_event = stop_event if stop_event is not None else threading.Event()
    eff_pause_event = pause_event if pause_event is not None else threading.Event()
    effective_sandbox_provider = (
        "loopback"
        if request.loopback
        else (target.sandbox_provider if isinstance(target, HarborTargetAdapter) else request.sandbox_provider)
    )
    if request.loopback or isinstance(
        target, (CallbackTargetAdapter, WorkspaceTargetAdapter, ContainerTargetAdapter)
    ):
        uses_sandbox = False
    elif isinstance(target, HarborTargetAdapter):
        uses_sandbox = sandbox_provider_uses_sandbox(target.sandbox_provider, loopback=target.loopback)
    else:
        uses_sandbox = sandbox_provider_uses_sandbox(
            request.sandbox_provider, loopback=request.loopback, target_kind=request.target_kind
        )
    bridge: Optional[AutoresearchDaemonBridge] = None
    if enable_daemon_bridge:
        bridge = AutoresearchDaemonBridge(
            run_id=resolved_run_id, run_dir=resolved_out, algorithm_id=request.canonical_algorithm_id,
            topology=topology.name, topology_spec=topo_prov.spec_id, total_steps=total_steps,
            actors_planned=planned_agents, max_cost_usd=request.max_cost_usd,
            socket_path=daemon_socket_path, stop_event=eff_stop_event, pause_event=eff_pause_event,
            sandbox_provider=effective_sandbox_provider, uses_sandbox=uses_sandbox,
        )
        bridge.start()
        if on_bridge_ready is not None:
            on_bridge_ready(bridge)

    def _emit(kind: str, payload: Mapping[str, object]) -> None:
        nonlocal event_seq
        if bridge is not None:
            ev: dict[str, object] = bridge.emit(kind, payload)
            with event_lock:
                event_seq = int(ev["seq"])
                collected_events.append(ev)
        else:
            with event_lock:
                event_seq += 1
                ev = {
                    "seq": event_seq,
                    "kind": kind,
                    "run_id": resolved_run_id,
                    "algorithm_id": request.canonical_algorithm_id,
                    "topology": topo_prov.spec_id,
                    "ar_semantics_version": topo_prov.ar_semantics_version,
                    "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    **dict(payload),
                }
                collected_events.append(ev)
                append_jsonl_record(events_jsonl, ev)
        if on_event is not None:
            on_event(ev)

    # Resolve the target's image/evaluator identity before any trial: a pin mismatch refuses here.
    target_identity = (
        target.run_identity_receipt()
        if isinstance(target, (HarborTargetAdapter, ContainerTargetAdapter))
        else None
    )
    program_spec = target.describe_program()
    minimize = program_spec.objective_direction.strip().lower() == "minimize"
    active_scheduler = scheduler if scheduler is not None else VerificationScheduler()
    decision_trace: list[dict[str, object]] = []
    attempt_counter = 0
    expected_generation = 1
    observed_verification_seconds = 0.0

    def _reached_target(score_val: Optional[float]) -> bool:
        if target_score is None or score_val is None:
            return False
        return (score_val <= target_score) if minimize else (score_val >= target_score)

    seed_map = target.initial_candidate()
    seed_policy_id = policy_sha(seed_map)
    t_start = time.monotonic()
    deadline = t_start + float(request.max_wall_seconds)

    if bridge is not None:
        bridge.update_state(status="running", phase="seed_eval", step=0, persist=False)

    evaluation_limits: dict[str, Any] = {}
    eval_params = inspect.signature(target.evaluate_slot).parameters
    if "stop_event" in eval_params:
        evaluation_limits["stop_event"] = eff_stop_event
    if "remaining_wall" in eval_params:
        evaluation_limits["remaining_wall"] = lambda: max(0.0, deadline - time.monotonic())
    # Evaluate baseline seed candidate once unless resuming from checkpoint_state.
    rem_wall = max(0.0, deadline - time.monotonic())
    seed_timeout = (
        min(topo_cfg.agent_timeout_sec, max(5, int(rem_wall)))
        if request.max_wall_seconds is not None and request.max_wall_seconds > 0
        else topo_cfg.agent_timeout_sec
    )
    seed_slot = AgentSlot(
        tag="seed", role="seed", model=topo_cfg.models[0], effort=request.effort,
        timeout_sec=seed_timeout, cost_budget_usd=request.max_cost_usd,
        seed_policy_code=next(iter(seed_map.values()), None),
    )
    seed_eval_ok = False
    spend_unknown = False  # a metered slot's charge is unknown: the total is never a known amount
    sandbox_spend_unknown = False
    if checkpoint_state is not None:
        (
            seed_score, observed_verification_seconds, attempt_counter, baseline_invalid,
            champion_map, champion_id, champion_score, val_scores, llm_spend_total,
            compute_spend_total, total_tokens, actors_done, metric_calls, start_step,
            spend_unknown, sandbox_spend_unknown,
        ) = restore_checkpoint_state(checkpoint_state, seed_map=seed_map, seed_policy_id=seed_policy_id)
        if sandbox_spend_unknown:
            compute_spend_total = None
            spend_unknown = True
        seed_eval_ok = seed_score is not None and not baseline_invalid
        in_doubt_count, timed_out_count = 0, 0
        last_improve_ts = time.monotonic()
        _emit("ar_phase", ARPhase.AWAITING_SEARCH.to_payload())
    else:
        _emit("ar_phase", ARPhase.SEED.to_payload())
        run_log.phase("seed", f"seed evaluation started (target={target.name}, steps={total_steps})")
        seed_eval = target.evaluate_slot(seed_slot, seed_map, work_dir=work_root / "seed", step=0, **evaluation_limits)
        _emit("ar_phase", ARPhase.AWAITING_SEARCH.to_payload())
        seed_score = seed_eval.score
        seed_eval_ok = seed_eval.status is TargetEvalStatus.OK
        observed_verification_seconds = max(
            observed_verification_seconds,
            float(seed_eval.metadata.get("verification_seconds", seed_eval.wall_seconds)),
        )
        baseline_decision = active_scheduler.on_baseline_result(
            status=seed_eval.status.value, score=seed_score,
            observed_verification_seconds=observed_verification_seconds,
        )
        decision_trace.append(baseline_decision.to_dict())
        baseline_invalid = baseline_decision.kind is ScheduleDecisionKind.FAIL_BASELINE
        last_improve_ts = time.monotonic()
        run_log.candidate(
            slot_tag="seed", role="seed", model=seed_slot.model, step=0, candidate_id=seed_policy_id,
            candidate_map=seed_map, res=seed_eval, promoted=seed_score is not None, champion_score=seed_score,
        )
        champion_map, champion_id, champion_score = dict(seed_map), seed_policy_id, seed_score
        val_scores = {seed_policy_id: seed_score} if seed_score is not None else {}
        llm_spend_total = seed_eval.llm_cost_usd
        compute_spend_total = seed_eval.compute_cost_usd
        if sandbox_spend_unknown_for_result(
            seed_eval, uses_sandbox=uses_sandbox, is_loopback=request.loopback
        ):
            sandbox_spend_unknown = True
            spend_unknown = True
            compute_spend_total = None
        total_tokens = (seed_eval.input_tokens or 0) + (seed_eval.output_tokens or 0)
        actors_done, metric_calls = 0, 1
        in_doubt_count = 1 if seed_eval.in_doubt else 0
        timed_out_count = 1 if seed_eval.timed_out else 0
        start_step = 1
        if bridge is not None:
            bridge.update_state(
                phase="running", rollouts_completed=metric_calls, total_tokens=total_tokens,
                in_doubt_count=in_doubt_count, llm_spend_usd=llm_spend_total, compute_spend_usd=compute_spend_total,
                spend_unknown=spend_unknown, sandbox_spend_unknown=sandbox_spend_unknown,
                seed_score=seed_score, champion_score=champion_score, champion_policy_id=champion_id, persist=False,
            )
            bridge.record_candidate(
                candidate_id=seed_policy_id, score=seed_score, eval_status=seed_eval.status.value,
                role="seed", slot_tag="seed", step=0, promoted=(seed_score is not None), persist=True,
            )

    topo_state = TopologyState(
        config=topo_cfg,
        champion_score=float(champion_score) if champion_score is not None else 0.0,
        champion_code=next(iter(champion_map.values()), None),
        champion_tag="seed" if champion_id == seed_policy_id else "resumed",
    )
    rlog = ResearchLogTree(resolved_out / "research_log.jsonl")
    root_log_entry = rlog.append(
        "run_start", f"{target.name} — {topo_prov.spec_id}",
        text=f"run_id={resolved_run_id} algo={request.algorithm} steps={total_steps} planned={planned_agents}",
        score=seed_score, meta={"run_id": resolved_run_id, "target": target.name, "topology_spec": topo_prov.spec_id},
    )
    session_entry_ids: dict[str, str] = {}
    effective_proposer: Optional[ProposerFn] = proposer or (default_loopback_proposer if request.loopback else None)
    write_mask_refusals = 0
    steps_completed = start_step - 1
    stop_reason = "completed"
    model_usage: dict[str, dict[str, Any]] = {}

    def _spent_micros() -> Optional[int]:
        if spend_unknown or (llm_spend_total is None and compute_spend_total is None and not request.loopback):
            return None
        return int(round(((llm_spend_total or 0.0) + (compute_spend_total or 0.0)) * 1_000_000))

    _emit(
        "started",
        {
            "status": "running",
            "step": 0,
            "total_steps": total_steps,
            "actors_active": 0,
            "actors_done": 0,
            "actors_planned": planned_agents,
            "total_tokens": total_tokens,
            "spent_micros": _spent_micros(),
            "seed_score": seed_score if seed_eval_ok else None,
            "live_slots": [],
            "target": target.name,
            "levers": list(program_spec.levers),
            "sensors": list(program_spec.sensors),
        },
    )

    def _run_slot(slot: AgentSlot, step: int) -> tuple[AgentSlot, dict[str, str], TargetEvalResult]:
        return evaluate_legacy_slot(
            slot, step, champion_map=champion_map, effective_proposer=effective_proposer,
            topo_state=topo_state, write_mask=write_mask, target=target, work_root=work_root,
            evaluation_limits=evaluation_limits,
        )

    search_started = False
    if baseline_invalid and fail_on_invalid_baseline:
        stop_reason = "baseline_failed"
    for step in range(start_step, total_steps + 1):
        if baseline_invalid and fail_on_invalid_baseline:
            break
        while eff_pause_event.is_set() and time.monotonic() < deadline:
            if eff_stop_event.is_set():
                break
            time.sleep(0.05)
        if _reached_target(champion_score):
            stop_reason = "target_score"
            break
        remaining_wall = deadline - time.monotonic()
        sched_decision = active_scheduler.should_dispatch_next(
            VerificationScheduleContext(
                step=step,
                remaining_wall_seconds=remaining_wall,
                observed_verification_seconds=observed_verification_seconds,
                base_reserve_seconds=base_reserve_seconds,
                min_actor_seconds=min_actor_seconds,
                cancel_requested=eff_stop_event.is_set(),
            )
        )
        decision_trace.append(sched_decision.to_dict())
        if sched_decision.kind is ScheduleDecisionKind.CANCEL_STOP or eff_stop_event.is_set():
            stop_reason = "cancelled"
            break
        if sched_decision.kind is ScheduleDecisionKind.TIMEOUT_STOP or remaining_wall <= 0.0:
            stop_reason = WALL_STOP_REASON
            break
        if enforce_verification_reserve and sched_decision.kind is ScheduleDecisionKind.RESERVE_STOP:
            stop_reason = "verification_time_reserved"
            break
        combined_now = (llm_spend_total or 0.0) + (compute_spend_total or 0.0)
        eff_max_cost = bridge.max_cost_usd if bridge is not None else request.max_cost_usd
        if (eff_max_cost > 0.0 and combined_now >= eff_max_cost) or (
            eff_max_cost == 0.0 and combined_now > 0.0
        ):
            stop_reason = "cap_usd"
            break
        if spend_unknown and eff_max_cost > 0.0:
            stop_reason = SPEND_UNKNOWN_REASON
            break
        if request.max_tokens and total_tokens >= request.max_tokens:
            stop_reason = "tokens_max"
            break
        if 0 < request.plateau_seconds <= time.monotonic() - last_improve_ts and steps_completed >= 1:
            stop_reason = "plateau_seconds_max"
            break
        if bridge is not None:
            new_steering = bridge.drain_steering()
            if new_steering:
                existing_steer = list(topo_state.meta.get("steering", []))
                existing_steer.extend(new_steering)
                topo_state.meta["steering"] = existing_steer

        batch = topology.plan_step(step, topo_state)
        if not batch:
            break

        if bridge is not None:
            bridge.on_step_start(step, batch)
        run_log.phase(
            "step", f"step {step}/{total_steps} started with {len(batch)} candidates",
            step=step, slots=len(batch),
        )
        if not search_started:
            _emit("ar_phase", ARPhase.SEARCH.to_payload())
            search_started = True
        _emit(
            "step_started",
            {
                "status": "running",
                "step": step,
                "total_steps": total_steps,
                "slots": len(batch),
                "actors_active": len(batch),
                "actors_done": actors_done,
                "actors_planned": planned_agents,
                "total_tokens": total_tokens,
            },
        )
        champ_before = champion_score
        step_outcomes: list[AgentOutcome] = []
        remaining_in_step = len(batch)
        warm_planned = sum(1 for s in batch if s.fork_session_id)
        step_note = f", {warm_planned} warm-fork / {len(batch) - warm_planned} fresh" if warm_planned else ""
        step_log_entry = rlog.append(
            "step",
            f"Step {step}/{total_steps} ({len(batch)} actors{step_note})",
            parent_id=root_log_entry.entry_id,
            step=step,
            meta={"actors": len(batch), "warm_forks": warm_planned},
        )
        step_parent_sessions = dict(session_entry_ids)
        step_session_best: dict[str, tuple[float, str]] = {}
        step_kept = 0
        step_discarded = 0

        with ThreadPoolExecutor(max_workers=max(1, len(batch))) as pool:
            futs = [pool.submit(_run_slot, slot, step) for slot in batch]
            for fut in as_completed(futs):
                slot, cand_map, res = fut.result()
                remaining_in_step = max(0, remaining_in_step - 1)
                actors_done += 1
                if res.metadata.get("write_mask_refused"):
                    write_mask_refusals += 1
                elif no_candidate_reason(res) is None:
                    metric_calls += 1
                slot_llm_cost, slot_unknown = settle_legacy_slot_llm_cost(res, slot.model, is_loopback=request.loopback)
                slot_skipped = bool(res.metadata.get("write_mask_refused")) or no_candidate_reason(res) is not None
                if sandbox_spend_unknown_for_result(
                    res, uses_sandbox=uses_sandbox, is_loopback=request.loopback, skipped=slot_skipped
                ):
                    sandbox_spend_unknown = True
                    compute_spend_total = None
                elif not sandbox_spend_unknown:
                    compute_spend_total = add_optional_usd(compute_spend_total, res.compute_cost_usd)
                spend_unknown = spend_unknown or slot_unknown or sandbox_spend_unknown
                llm_spend_total = add_optional_usd(llm_spend_total, slot_llm_cost)
                in_t = res.input_tokens or 0
                ca_t = res.cached_tokens or 0
                out_t = res.output_tokens or 0
                total_tokens += in_t + out_t
                if res.in_doubt:
                    in_doubt_count += 1
                if res.timed_out:
                    timed_out_count += 1

                record_slot_model_usage(
                    model_usage,
                    model=slot.model,
                    input_tokens=in_t,
                    cached_tokens=ca_t,
                    output_tokens=out_t,
                    llm_cost_usd=slot_llm_cost,
                    wall_seconds=res.wall_seconds,
                )

                cand_id = policy_sha(cand_map)
                prior_champ_score = champion_score
                promoted = False
                attempt_counter += 1
                observed_verification_seconds = max(
                    observed_verification_seconds,
                    float(res.metadata.get("verification_seconds", res.wall_seconds)),
                )
                cand_decision = active_scheduler.decide_candidate(
                    step=step,
                    attempt_id=attempt_counter,
                    generation=int(res.metadata.get("generation", expected_generation)),
                    expected_generation=expected_generation,
                    candidate_status=res.status.value,
                    candidate_score=res.score,
                    champion_score=champion_score,
                    minimize=minimize,
                    promotion_epsilon=promotion_epsilon,
                    is_late=bool(res.metadata.get("is_late", False)),
                    terminal_latched=eff_stop_event.is_set(),
                    cancel_requested=eff_stop_event.is_set(),
                    observed_verification_seconds=observed_verification_seconds,
                )
                decision_trace.append(cand_decision.to_dict())
                if (
                    res.status is TargetEvalStatus.OK
                    and res.score is not None
                    and cand_decision.kind is not ScheduleDecisionKind.IGNORE_LATE_SCORE
                ):
                    val_scores[cand_id] = res.score
                    if cand_decision.kind is ScheduleDecisionKind.PROMOTE:
                        promoted = True
                        last_improve_ts = time.monotonic()
                        champion_score = res.score
                        champion_map = dict(cand_map)
                        champion_id = cand_id
                        topo_state.champion_score = res.score
                        topo_state.champion_code = res.artifact_code or next(iter(cand_map.values()), None)
                        topo_state.champion_tag = slot.tag
                        _emit(
                            "champion_promoted",
                            {
                                "status": "running",
                                "step": step,
                                "policy_id": champion_id,
                                "decision": "frontier_accepted",
                                "val_score": champion_score,
                                "slot_tag": slot.tag,
                            },
                        )

                run_log.candidate(
                    slot_tag=slot.tag, role=slot.role, model=slot.model, step=step,
                    candidate_id=cand_id, candidate_map=cand_map, res=res, promoted=promoted,
                    champion_score=champion_score,
                )
                if promoted:
                    step_kept += 1
                else:
                    step_discarded += 1
                append_actor_research_entries(
                    rlog=rlog,
                    step_log_entry_id=step_log_entry.entry_id,
                    step=step,
                    slot=slot,
                    cand_id=cand_id,
                    res=res,
                    promoted=promoted,
                    prior_champ_score=prior_champ_score,
                    fork_parent_entry=(
                        step_parent_sessions.get(slot.fork_session_id) if slot.fork_session_id else None
                    ),
                    step_session_best=step_session_best,
                )

                raw_sid = getattr(res, "session_id", None)
                if raw_sid is None and isinstance(res.metadata, Mapping):
                    raw_sid = res.metadata.get("codex_session_id")
                raw_sjsonl = getattr(res, "session_jsonl_path", None)
                if raw_sjsonl is None and isinstance(res.metadata, Mapping):
                    raw_sjsonl = res.metadata.get("codex_session_jsonl_path")
                raw_rejection = getattr(res, "rejection_reason", None)
                outcome = AgentOutcome(
                    step=step,
                    tag=slot.tag,
                    role=slot.role,
                    model=slot.model,
                    score=res.score,
                    wall_seconds=res.wall_seconds,
                    cost_usd=slot_llm_cost,
                    policy_code=res.artifact_code or next(iter(cand_map.values()), None),
                    status=res.status.value,
                    session_id=str(raw_sid) if isinstance(raw_sid, str) and raw_sid.strip() else None,
                    session_jsonl_path=(
                        str(raw_sjsonl) if isinstance(raw_sjsonl, str) and raw_sjsonl.strip() else None
                    ),
                    rejection_reason=(
                        str(raw_rejection)
                        if isinstance(raw_rejection, str) and raw_rejection.strip()
                        else None
                    ),
                )
                step_outcomes.append(outcome)
                topo_state.outcomes.append(outcome)
                if bridge is not None:
                    bridge.update_state(
                        step=step, rollouts_completed=metric_calls, actors_active=remaining_in_step,
                        actors_done=actors_done, total_tokens=total_tokens, in_doubt_count=in_doubt_count,
                        llm_spend_usd=llm_spend_total, compute_spend_usd=compute_spend_total,
                        spend_unknown=spend_unknown, sandbox_spend_unknown=sandbox_spend_unknown,
                        champion_score=champion_score, champion_policy_id=champion_id, persist=False,
                    )
                    bridge.record_candidate(
                        candidate_id=cand_id, score=res.score, eval_status=res.status.value,
                        role=slot.role, slot_tag=slot.tag, step=step, promoted=promoted, persist=False,
                    )
                _emit(
                    "settled",
                    {
                        "status": "running",
                        "step": step,
                        "total_steps": total_steps,
                        "rollouts_completed": metric_calls,
                        "actors_active": remaining_in_step,
                        "actors_done": actors_done,
                        "actors_planned": planned_agents,
                        "total_tokens": total_tokens,
                        "spent_micros": _spent_micros(),
                        "slot_tag": slot.tag,
                        "eval_status": res.status.value,
                        "val_score": res.score,
                        "in_doubt": res.in_doubt,
                        "timed_out": res.timed_out,
                    },
                )

        topology.on_step_complete(step, step_outcomes, topo_state)
        for sid_key, (_, best_eid) in step_session_best.items():
            session_entry_ids[sid_key] = best_eid
        valid_scores = [o.score for o in step_outcomes if o.score is not None]
        step_best = (min(valid_scores) if minimize else max(valid_scores)) if valid_scores else None
        step_delta = (
            (champion_score - champ_before)
            if (champion_score is not None and champ_before is not None)
            else None
        )
        rlog.append(
            "summary",
            f"Step {step} complete ({step_kept} kept, {step_discarded} discarded)",
            parent_id=step_log_entry.entry_id,
            step=step,
            score=step_best,
            delta=step_delta,
            text=f"champ={champion_score:.4f} ({topo_state.champion_tag or 'seed'})" if champion_score is not None else "",
        )
        topo_state.meta["knowledge_brief"] = rlog.render_knowledge_brief(max_items=10)
        steps_completed = step
        if on_checkpoint is not None:
            on_checkpoint(
                build_checkpoint_snapshot(
                    next_step=step + 1,
                    seed_score=seed_score,
                    champion_map=champion_map,
                    champion_id=champion_id,
                    champion_score=champion_score,
                    val_scores=val_scores,
                    llm_spend_total=llm_spend_total,
                    compute_spend_total=compute_spend_total,
                    total_tokens=total_tokens,
                    metric_calls=metric_calls,
                    actors_done=actors_done,
                    attempt_counter=attempt_counter,
                    observed_verification_seconds=observed_verification_seconds,
                    baseline_invalid=baseline_invalid,
                    spend_unknown=spend_unknown,
                    sandbox_spend_unknown=sandbox_spend_unknown,
                )
            )
        if _reached_target(champion_score):
            stop_reason = "target_score"
            break

    heldout_score: Optional[float] = None
    seed_heldout_score: Optional[float] = None
    heldout_status: Optional[HeldoutStatus] = None
    heldout_error: Optional[dict[str, object]] = None
    if isinstance(target, CallbackTargetAdapter) and target.heldout:
        heldout_eval = evaluate_heldout_splits(
            seed_map=seed_map,
            champion_map=champion_map,
            heldout=target.heldout,
            score_row=lambda cand, row: target.evaluate_split(cand, (row,)),
        )
        heldout_score, seed_heldout_score = heldout_eval.heldout_score, heldout_eval.seed_heldout_score
        heldout_status, heldout_error = heldout_eval.status, heldout_eval.error
        if heldout_error is not None:
            status_val = heldout_status.value if heldout_status is not None else None
            run_log.phase("heldout", format_heldout_unavailable_log(heldout_error), heldout_status=status_val, heldout_error=heldout_error)
    close_target = getattr(target, "close", None)
    if callable(close_target):
        close_target()
    sandbox_usage_rows: list[dict[str, Any]] = []
    get_sb_usage = getattr(target, "sandbox_usage", None)
    if callable(get_sb_usage):
        sb_usage_obj = get_sb_usage()
        if sb_usage_obj is not None:
            row = sb_usage_obj.to_dict() if hasattr(sb_usage_obj, "to_dict") else dict(sb_usage_obj)
            sandbox_usage_rows.append(row)
            if sandbox_usage_unmeasured(row, sandbox_usage_count(row)):
                sandbox_spend_unknown = True
                spend_unknown = True
                compute_spend_total = None

    total_wall = time.monotonic() - t_start
    final_status, combined_spend = resolve_run_accounting(
        stop_reason=stop_reason,
        in_doubt_count=in_doubt_count,
        champion_score=champion_score,
        llm_spend_total=llm_spend_total,
        compute_spend_total=None if sandbox_spend_unknown else compute_spend_total,
        uses_sandbox=uses_sandbox,
        spend_unknown=spend_unknown,
    )
    combined_spend = None if spend_unknown else combined_spend
    final_spend_state = "unavailable" if (spend_unknown or combined_spend is None) else "final"

    log_path = rlog.write_markdown(
        resolved_out / "RESEARCH_LOG.md",
        header=f"Research Log — {request.algorithm} ({topo_prov.spec_id})",
    )
    rlog_verify = rlog.verify()
    rlog_tree_compact = rlog.render_tree(compact=True, max_lines=100)
    ctrl_provenance = build_controller_provenance(
        scheduler=active_scheduler,
        decision_trace=decision_trace,
        runtime_file=Path(__file__).resolve(),
        schedule_file=Path(__file__).with_name("verification_schedule.py").resolve(),
        ar_semantics_version=topo_prov.ar_semantics_version,
    )
    summary_doc = build_autoresearch_summary_doc(
        schema=AUTORESEARCH_RUN_SCHEMA,
        run_id=resolved_run_id,
        final_status=final_status,
        stop_reason=stop_reason,
        request=request,
        topology_name=topology.name,
        topo_prov=topo_prov,
        task_id=program_spec.task,
        seed_score=seed_score,
        champion_score=champion_score,
        champion_id=champion_id,
        heldout_score=heldout_score,
        seed_heldout_score=seed_heldout_score,
        llm_spend_total=llm_spend_total,
        compute_spend_total=None if sandbox_spend_unknown else compute_spend_total,
        combined_spend=combined_spend,
        total_wall=total_wall,
        steps_completed=steps_completed,
        planned_agents=planned_agents,
        actors_done=actors_done,
        total_tokens=total_tokens,
        metric_calls=metric_calls,
        in_doubt_count=in_doubt_count,
        timed_out_count=timed_out_count,
        model_usage=list(model_usage.values()),
        rlog=rlog,
        rlog_verify=rlog_verify,
        rlog_tree_compact=rlog_tree_compact,
        resolved_out=resolved_out,
        log_path=log_path,
        events_jsonl=events_jsonl,
        controller_provenance=ctrl_provenance,
        uses_sandbox=uses_sandbox,
        spend_state=final_spend_state,
        sandbox_usage=sandbox_usage_rows,
    )
    if target_identity is not None:
        summary_doc["target_identity"] = target_identity
    if heldout_status is not None:
        summary_doc["heldout_status"] = heldout_status.value
    if heldout_error is not None:
        summary_doc["heldout_error"] = heldout_error
    (resolved_out / "summary.json").write_text(json.dumps(summary_doc, indent=2) + "\n", encoding="utf-8")

    if record_ledger or ledger_path is not None:
        try:
            record_run_summary(
                summary_doc,
                request_doc=req_doc,
                output_dir=resolved_out,
                ledger_path=ledger_path,
            )
        except (sqlite3.Error, OSError, ValueError) as exc:
            _emit("ledger_warning", {"warning": str(exc)})

    if bridge is not None:
        bridge.update_state(
            status=final_status, phase=final_status, stop_reason=stop_reason, step=steps_completed,
            rollouts_completed=metric_calls, actors_active=0, actors_done=actors_done, total_tokens=total_tokens,
            in_doubt_count=in_doubt_count, llm_spend_usd=llm_spend_total,
            compute_spend_usd=None if sandbox_spend_unknown else compute_spend_total,
            spend_unknown=spend_unknown, sandbox_spend_unknown=sandbox_spend_unknown,
            spend_state=final_spend_state,
            champion_score=champion_score, champion_policy_id=champion_id, heldout_score=heldout_score,
            seed_heldout_score=seed_heldout_score, active_workers=(), persist=False,
        )
    champ_txt = "none" if champion_score is None else f"{champion_score:.4f}"
    run_log.phase(
        "stopped", f"run {final_status}: reason={stop_reason} champion={champ_txt} steps={steps_completed}",
        stop_reason=stop_reason, status=final_status, champion_score=champion_score,
    )
    _emit(
        "cancelled" if final_status == "cancelled" else "completed",
        {
            "status": final_status,
            "step": steps_completed,
            "total_steps": total_steps,
            "actors_active": 0,
            "actors_done": actors_done,
            "actors_planned": planned_agents,
            "total_tokens": total_tokens,
            "policy_id": champion_id,
            "val_score": champion_score,
            "spent_micros": int(round(combined_spend * 1_000_000)) if combined_spend is not None else None,
            "reason": stop_reason,
            **({"heldout_status": heldout_status.value} if heldout_status is not None else {}),
            **({"heldout_error": heldout_error} if heldout_error is not None else {}),
        },
    )
    if bridge is not None:
        bridge.close()

    best_candidate: dict[str, str] | str = (
        champion_map[next(iter(champion_map))]
        if seed_was_str and len(champion_map) == 1
        else dict(champion_map)
    )
    objective_metrics = {
        pid: {"score": sc}
        for pid, sc in val_scores.items()
    }
    return OptimizationResult(
        run_id=resolved_run_id,
        status=final_status,
        algorithm=request.canonical_algorithm_id,
        best_candidate=best_candidate,
        best_candidate_map=dict(champion_map),
        champion_policy_id=champion_id,
        seed_score=seed_score,
        best_score=champion_score if champion_score is not None else 0.0,
        val_scores=val_scores,
        heldout_score=heldout_score,
        seed_heldout_score=seed_heldout_score,
        spent_usd=combined_spend,
        total_tokens=total_tokens,
        steps=steps_completed,
        metric_calls=metric_calls,
        stop_reason=stop_reason,
        pareto_frontier=(champion_id,),
        objective_metrics=objective_metrics,
        fell_back_to_seed=(champion_id == seed_policy_id),
        write_mask_refusals=write_mask_refusals,
        run_directory=resolved_out,
        events=tuple(collected_events),
        heldout_status=heldout_status,
        heldout_error=heldout_error,
    )
