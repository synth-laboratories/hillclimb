"""Lossless ``ResolvedRunPlan`` execution bridge for Autoresearch & Swarms (`AR-SINGLE` / `AR-SWARM`)."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from uuid import UUID, uuid4

from ..ar_phase import ARPhase
from ..candidate_handoff import (
    CRAFTAX_MIN_ACTOR_SECONDS,
    CRAFTAX_SWARM_DRAIN_SECONDS,
    CRAFTAX_VERIFICATION_RESERVE,
    WALL_DRAIN_REASON,
    CandidateHandoff,
    craftax_swarm_verification_floor,
    craftax_verification_reserve,
)
from ..objective_measurements import ObjectiveMeasurement
from ..provider_policy import SUBSCRIPTION_PROVIDERS
from ..request.errors import RequestRefusalError, known_u64, unavailable_u64
from ..request.model_routes import RouteRole
from ..request.pillars import ExecutionMode
from ..request.plan_types import ResolvedRunPlan
from ..research_work import ResearchBoard, snapshot_view
from ..sdk.heldout import HeldoutStatus, evaluate_heldout_splits
from ..sdk.receipt import RunReceipt
from ..typed_errors import ErrorCode
from . import slot_wait as _slot_wait
from .ledger import append_jsonl_record
from .plan_actor import evaluate_plan_actor
from .plan_progress import PlanProgress
from .plan_result import (
    SPEND_UNKNOWN_REASON,
    build_candidate_row,
    extract_slot_summary,
    publish_plan_result,
    select_plan_champion,
    settlement_event_annotations,
    write_plan_research_log,
)
from .plan_seed import (
    UnpricedCharge,
    abandoned_result,
    candidate_metric_items,
    evaluate_plan_seed,
    resolve_slot_llm_cost,
    sandbox_spend_unknown_for_result,
    seed_metered_spend_state,
    settle_slot_llm_cost,
    slot_metered_spend_unknown,
)
from .provenance import sandbox_provider_uses_sandbox
from .plan_setup import (
    build_plan_preregistration,
    build_plan_target_adapter,
    check_sensor_constraints,
    checkpoint_lane_turns,
    plan_primary_objective,
)
from .proposers import (
    ProposerFn,
    bind_proposer,
    default_loopback_proposer,
    no_candidate_reason,
)
from .proposers import policy_sha as _policy_sha
from .role_roster import RoleModelRoster
from .sandboxes.base import SandboxCleanupError, SandboxExecutionResult, SandboxStatus
from .sandboxes.research_mailbox import ResearchHooks, role_permissions
from .slot_refill import (
    SlotRefillTracker,
    is_extendable_non_eval_slot,
    parse_max_agents,
    resolved_candidate,
    select_balanced_batch,
)
from .specialty_log import SpecialtyRunLog
from .target import (
    AutoresearchTarget,
    CallbackTargetAdapter,
    ContainerTargetAdapter,
    HarborTargetAdapter,
    TargetEvalResult,
    TargetEvalStatus,
    WorkspaceTargetAdapter,
)
from .temper_checkpoint import (
    AttemptState,
    TemperCheckpoint,
    TemperCheckpointError,
    TemperTransition,
    attempt_states,
    claim_attempt,
    commit_transition,
    committed_temper_events,
    lane_turns_seen,
    last_event_seq,
    plan_digest,
    repair_transition_projection,
    unsettled_slot_tags,
    write_checkpoint,
)
from .temper_machine import (
    DispatchLaneIntent,
    FinalizeRunIntent,
    SwarmInput,
    SwarmInputKind,
    SwarmIntent,
    SwarmPhase,
    SwarmRuntimeMachine,
)
from .temper_operator import (
    ControlAction,
    PromotionReview,
    ReviewDecision,
    ReviewVerdict,
    TemperOperator,
)
from .temper_operator_factory import build_temper_operator
from .temper_prereg import freeze_preregistration
from .temper_results import attempt_id, settlement_id
from .topologies import (
    AgentOutcome,
    AgentSlot,
    TopologyConfig,
    TopologyState,
    get_topology,
)

__all__ = ["build_plan_target_adapter", "run_plan_autoresearch"]

_SWARM_CHECKPOINT_QUEUE_LIMIT = 4

# Consecutive lane crashes (per pool lane) after which the swarm stops instead of churning.
LANE_FAILURE_STOP_THRESHOLD = 2

RERUN_DISPATCH_BLOCKED = "rerun dispatch blocked: run stopped"


def run_plan_autoresearch(plan: ResolvedRunPlan, **options: Any) -> tuple[RunReceipt, tuple[dict[str, object], ...]]:
    """Run `_run_plan_autoresearch`, then close the operator it built, whether or not the run fails."""
    built: list[TemperOperator] = []
    try:
        return _run_plan_autoresearch(plan, _built_operators=built, **options)
    finally:
        for owned in built:
            close = getattr(owned, "close", None)
            if callable(close):
                close()


def _run_plan_autoresearch(
    plan: ResolvedRunPlan,
    *,
    _built_operators: Optional[list[TemperOperator]] = None,
    target: Optional[AutoresearchTarget] = None,
    proposer: Optional[ProposerFn] = None,
    evaluate: Optional[Callable[..., Any]] = None,
    seed_map: Optional[Mapping[str, str]] = None,
    seed_was_str: bool = False,
    train: Sequence[Any] = (),
    val: Sequence[Any] = (),
    heldout: Optional[Sequence[Any]] = None,
    output_dir: Optional[Path] = None,
    run_id: Optional[str] = None,
    on_event: Optional[Callable[[Mapping[str, object]], None]] = None,
    stop_event: Optional[threading.Event] = None,
    pause_event: Optional[threading.Event] = None,
    run_log: Optional[SpecialtyRunLog] = None,
    limit_stop: Optional[Callable[[], Optional[str]]] = None,
    admit_dispatch: Optional[Callable[[Callable[[], bool]], AbstractContextManager[bool]]] = None,
    wall_deadline_epoch: Optional[float] = None,
    remaining_wall_seconds: Optional[Callable[[], float]] = None,
    use_native_daemon: Optional[bool] = None,
    project_id: UUID | None = None,
    operator: Optional[TemperOperator] = None,
    resume: Optional[TemperCheckpoint] = None,
    operator_roster: Optional[RoleModelRoster] = None,
    require_verified_seed: bool = False,
    operator_roster_pinned: bool = False,
) -> tuple[RunReceipt, tuple[dict[str, object], ...]]:
    """Execute a ``ResolvedRunPlan`` across ``autoresearch`` enforcing all 6 declarative pillars.

    ``operator`` connects a Temper-path run to the operator layer (critic review, Glyph and
    report sinks, budget control, user replies); see ``temper_operator``. ``resume`` continues
    a Temper-path run from its last checkpoint after a gateway restart; see ``temper_checkpoint``.

    ``limit_stop`` names the limit that set ``stop_event`` (e.g. a supervisor wall watchdog);
    without one a set ``stop_event`` means ``cancelled``. The gateway supplies
    ``remaining_wall_seconds`` so a committed wall-limit revision applies to dispatch and drain.
    """
    from ..launcher import require_temper_backend
    from .native_daemon_exec import (
        run_plan_via_native_daemon,
        should_route_plan_to_native_daemon,
    )

    proposer = bind_proposer(proposer) if proposer is not None else None  # refuses a bad signature
    if plan.execution_mode is not ExecutionMode.SYNTHETIC:
        require_temper_backend(plan.algorithm, plan.topology)

    if should_route_plan_to_native_daemon(
        plan,
        target=target,
        evaluate=evaluate,
        proposer=proposer,
        use_native_daemon=use_native_daemon,
    ):
        return run_plan_via_native_daemon(
            plan,
            output_dir=output_dir,
            run_id=run_id,
            on_event=on_event,
            stop_event=stop_event,
            pause_event=pause_event,
            **({"project_id": project_id} if project_id is not None else {}),
        )
    is_loopback = plan.execution_mode in (ExecutionMode.LOOPBACK, ExecutionMode.SYNTHETIC)
    adapter = target or build_plan_target_adapter(
        plan,
        evaluate=evaluate,
        seed_map=seed_map,
        seed_was_str=seed_was_str,
        train=train,
        val=val,
        heldout=heldout,
    )
    if not is_loopback:
        if isinstance(adapter, WorkspaceTargetAdapter):
            raise RequestRefusalError(
                "The selected target has no live evaluator for autoresearch.",
                code=ErrorCode.TARGET_CAPABILITY_MISSING, field="affordances.target",
            )
        if proposer is None and not isinstance(adapter, HarborTargetAdapter):
            raise RequestRefusalError(
                "Live autoresearch with this target requires an explicit proposer callable.",
                code=ErrorCode.PROPOSER_REQUIRED,
                field="affordances.target",
            )
    # Resolve the target's image/evaluator identity before any trial: a pin mismatch refuses here.
    target_identity = (
        adapter.run_identity_receipt()
        if isinstance(adapter, (HarborTargetAdapter, ContainerTargetAdapter))
        else None
    )

    if run_id is None and project_id is not None:
        # Project membership is keyed by a UUIDv7 run ID (Glyph `project_run`), as the CLI mints.
        from ..sdk._common import _new_run_id

        run_id = str(_new_run_id())
    resolved_run_id = run_id or f"ar-{plan.topology or 'single'}-{uuid4().hex[:12]}"
    resolved_out = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else (
            Path(os.environ.get("HILLCLIMB_HOME", Path.home() / ".hillclimb")).expanduser()
            / "runs"
            / resolved_run_id
        ).resolve()
    )
    resolved_out.mkdir(parents=True, exist_ok=True)
    work_root = resolved_out / "work"
    work_root.mkdir(parents=True, exist_ok=True)
    events_jsonl = resolved_out / "events.jsonl"
    (resolved_out / "resolved_plan.json").write_text(
        json.dumps(plan.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    primary_sensor, minimize = plan_primary_objective(plan)
    ctrl_opts = (
        dict(plan.request.execution_override.controller_options)
        if (plan.request.execution_override and plan.request.execution_override.controller_options)
        else {}
    )
    max_agents = parse_max_agents(ctrl_opts)
    topology = get_topology(plan.topology or "agy-inspired").configured(ctrl_opts)
    topo_prov = topology.provenance()
    ar_semantics_version = topo_prov.ar_semantics_version
    topo_cfg = TopologyConfig(
        models=plan.role_models.model_pool,
        effort=plan.role_models.reasoning_effort,
        workers=plan.workers,
        steps=plan.planned_waves,
        agent_timeout_sec=plan.slot_timeout_seconds,
        max_cost_usd=plan.cost_usd_max_micros / 1_000_000.0,
        options={**ctrl_opts, "minimize": minimize},
    )
    total_waves = topology.total_steps(topo_cfg)
    planned_agents = topology.planned_total_agents(topo_cfg)
    if max_agents is not None:
        planned_agents = min(planned_agents, max_agents)
    roster = plan.role_models
    run_models = {
        *roster.model_pool,
        roster.explorer_fast,
        roster.author_balanced,
        roster.synthesizer_strong,
        roster.verifier_judge,
    }

    plan_routes = plan.model_routes

    def _slot_routes(proposer_model: str) -> dict[str, Optional[str]]:
        """The three route ids one settled slot ran under (SYN-6472)."""
        return {
            "proposer": proposer_model,
            "executor": plan_routes.route_id_for(RouteRole.EXECUTOR),
            "verifier": plan_routes.route_id_for(RouteRole.VERIFIER),
        }

    collected_events: list[dict[str, object]] = []
    # Every Temper-path run gets the operator layer; tests and embedders may pass their own.
    op: TemperOperator = operator if operator is not None else build_temper_operator(
        plan, run_dir=resolved_out, run_id=resolved_run_id, project_id=project_id,
        roster=operator_roster, resolve_project_roster=not operator_roster_pinned,
        # The critic compares against the runner's live incumbent, which survives a resume.
        incumbent=lambda: dict(champion_map),
    )
    if operator is None and _built_operators is not None:
        _built_operators.append(op)
    # Candidates the critic rejected (or asked to rerun): excluded from final selection.
    critic_withheld: set[str] = set()
    # Candidates the critic accepted as incumbents; with a critic, only these can win selection.
    critic_accepted: set[str] = set()
    # User replies already applied to this run, folded into every later slot's brief.
    operator_guidance: list[dict[str, object]] = []
    # A resumed run continues after every event already on disk, including ones written
    # between its last checkpoint and the restart.
    event_seq = max(resume.event_seq, last_event_seq(events_jsonl)) if resume is not None else 0
    event_lock = threading.Lock()
    controller_thread = threading.get_ident()
    pending_decisions: list[tuple[str, dict[str, object]]] | None = None

    def _event(kind: str, payload: Mapping[str, object], seq: int) -> dict[str, object]:
        return {
            "seq": seq,
            "kind": kind,
            "run_id": resolved_run_id,
            "algorithm_id": plan.algorithm,
            "topology": topo_prov.spec_id,
            "ar_semantics_version": ar_semantics_version,
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            **dict(payload),
        }

    def _notify_event(event: dict[str, object]) -> None:
        op.observe(event)
        if on_event is not None:
            on_event(event)

    def _emit(kind: str, payload: Mapping[str, object]) -> None:
        nonlocal event_seq
        if (
            pending_decisions is not None and threading.get_ident() == controller_thread
            and kind in {"settled", "champion_promoted", "promotion_reviewed", "objective_measured"}
        ):
            pending_decisions.append((kind, dict(payload)))
            return
        with event_lock:
            event_seq += 1
            ev = _event(kind, payload, event_seq)
            collected_events.append(ev)
            append_jsonl_record(events_jsonl, ev)
        _notify_event(ev)

    if resume is not None:
        exported = last_event_seq(events_jsonl)
        for settlement in committed_temper_events(resolved_out):
            if settlement["seq"] > exported:
                append_jsonl_record(events_jsonl, settlement)
                collected_events.append(settlement)
                op.observe(settlement)
            if on_event is not None:
                on_event(settlement)

    initial_map = adapter.initial_candidate()
    seed_policy_id = _policy_sha(initial_map)
    commit_eps = (
        plan.request.preferences.risk_tolerance.commit_delta_min
        if (
            plan.request.preferences
            and plan.request.preferences.risk_tolerance
            and plan.request.preferences.risk_tolerance.commit_delta_min is not None
        )
        else 1e-9
    )
    # Operator-pinned pre-registration, frozen before the seed and the first slot.
    preregistration = build_plan_preregistration(
        plan, adapter, run_id=resolved_run_id, baseline_policy_id=seed_policy_id,
        primary_metric=primary_sensor, minimize=minimize, commit_delta_min=commit_eps,
    )
    if resume is not None and resume.preregistration_digest != preregistration.digest:
        raise TemperCheckpointError(
            "temper_checkpoint_mismatch",
            f"Checkpoint was pre-registered as {resume.preregistration_digest or 'nothing'}, "
            f"this run as {preregistration.digest}",
        )
    preregistration_citation = preregistration.citation()
    if freeze_preregistration(resolved_out, preregistration):
        _emit("preregistered", preregistration.to_dict())
    t_start = time.monotonic()
    deadline = t_start + float(plan.wall_time_seconds_max)
    epoch_deadline = (time.time() + plan.wall_time_seconds_max if wall_deadline_epoch is None else wall_deadline_epoch)
    craftax_checkpoints = (
        not is_loopback and isinstance(adapter, HarborTargetAdapter) and adapter.supports_craftax_checkpoint
    )
    craftax_handoff = craftax_checkpoints and plan.topology == "single"
    # AR-SINGLE keeps its inline Craftax handoff verification on the one-lane machine.
    swarm_verification = craftax_checkpoints and topology.supports_continuous_pool and not craftax_handoff
    research = None
    if not is_loopback and isinstance(adapter, HarborTargetAdapter) and adapter.sandbox_provider != "local":
        board = ResearchBoard(resolved_out)
        board.initialize(primary=plan.objectives.primary or "reward", craftax=craftax_checkpoints,
                         roles=role_permissions(ctrl_opts))
        research_lock = threading.Lock()
        last_revision = -1

        def research_changed() -> None:
            nonlocal last_revision
            with research_lock:
                state = snapshot_view(board.state(), operator_view=True)
                if state["revision"] > last_revision:
                    changes = board.changes(last_revision, state["revision"])
                    _emit("research", {**state, "changes": changes})
                    last_revision = state["revision"]

        research = ResearchHooks(board, research_changed, seed_policy_id)
        research.changed()
    def emit_handoff(handoff: CandidateHandoff) -> None:
        _emit("candidate_handoff", handoff.to_payload())
        if research is not None and handoff.state != "saved":
            research.board.record_trial_verification(
                handoff.slot_tag, handoff.attempt, handoff.policy_sha256,
                state=handoff.state, score=handoff.sealed_score, reason=handoff.reason,
            )
            research.changed()

    checkpoint_lock = threading.Lock()
    handoff_lock = threading.Lock()
    wall_drain_latched = threading.Event()
    drain_notice_ms: int | None = None
    accepting_handoffs = True
    queued_checkpoints: list[CandidateHandoff] = []
    queued_digests: set[str] = set()
    reserve_exhausted = False

    def remaining_wall() -> float:
        if remaining_wall_seconds is not None:
            return remaining_wall_seconds()
        # The epoch clock also accounts for host sleep on clocks where monotonic time pauses.
        return min(deadline - time.monotonic(), epoch_deadline - time.time())

    def _wall_drain_due() -> bool:
        return swarm_verification and (
            wall_drain_latched.is_set() or remaining_wall() <= CRAFTAX_SWARM_DRAIN_SECONDS
        )

    # Wall time includes pauses. Once a stop or the deadline trips, in-flight slots are told
    # to quit (`slot_stop`) and are abandoned rather than joined.
    slot_stop = threading.Event()

    def _external_stop_reason() -> str:
        return (limit_stop() if limit_stop is not None else None) or "cancelled"

    def _hard_stop() -> bool:
        if (stop_event is not None and stop_event.is_set()) or remaining_wall() <= 0:
            slot_stop.set()
        return slot_stop.is_set()

    def _evaluate_slot(slot: AgentSlot, candidate: Mapping[str, str], **kwargs: Any) -> TargetEvalResult:
        @contextmanager
        def admit() -> Iterator[bool]:
            def stop_admission() -> bool:
                return _hard_stop() or (slot.role != "seed" and _wall_drain_due())

            guard = admit_dispatch(stop_admission) if admit_dispatch is not None else nullcontext(not stop_admission())
            with guard as admitted:
                if not admitted and not _wall_drain_due():
                    slot_stop.set()
                yield admitted

        if admit_dispatch is not None and isinstance(adapter, HarborTargetAdapter):
            return adapter.evaluate_slot(slot, candidate, admit_dispatch=admit, **kwargs)
        with admit() as admitted:
            if admitted:
                return adapter.evaluate_slot(slot, candidate, **kwargs)
        return abandoned_result(candidate, RERUN_DISPATCH_BLOCKED if slot.role == "rerun" else "dispatch blocked: run stopped")

    seed_slot = AgentSlot(
        tag="seed",
        role="seed",
        model=plan.role_models.explorer_fast,
        effort=plan.role_models.reasoning_effort,
        timeout_sec=plan.slot_timeout_seconds,
        cost_budget_usd=max(0.01, plan.cost_usd_max_micros / 1_000_000.0),
        seed_policy_code=next(iter(initial_map.values()), None),
    )
    adapter_supports_progress = "on_progress" in inspect.signature(adapter.evaluate_slot).parameters
    progress = PlanProgress(_emit, research)

    live_single_harbor = (
        isinstance(adapter, HarborTargetAdapter) and not is_loopback
        and (plan.topology == "single" or (
            topology.supports_continuous_pool and (swarm_verification or max_agents is not None)
            and adapter.supports_baseline_verifier
        ))
    )
    abandoned_spend = _slot_wait.AbandonedSpend()
    seed_slot, seed_eval, seed_abandoned = evaluate_plan_seed(
        seed_slot, initial_map, seed_policy_id=seed_policy_id, resume=resume, adapter=adapter,
        live_single_harbor=live_single_harbor, craftax_checkpoints=craftax_checkpoints,
        adapter_supports_progress=adapter_supports_progress, slot_stop=slot_stop,
        hard_stop=_hard_stop, remaining_wall=remaining_wall, slot_timeout_seconds=plan.slot_timeout_seconds,
        progress=progress, research=research, run_log=run_log, topology_spec=topo_prov.spec_id,
        total_waves=total_waves, emit=_emit, evaluate_slot=_evaluate_slot, work_root=work_root,
        abandoned_spend=abandoned_spend, is_loopback=is_loopback,
        require_verified_seed=require_verified_seed,
    )
    seed_score = seed_eval.score
    verification_reserve_seconds = (
        craftax_verification_reserve(seed_eval.metadata.get("sealed_wall_seconds", seed_eval.wall_seconds))
        if craftax_handoff and seed_eval.status is TargetEvalStatus.OK and seed_eval.score is not None
        else CRAFTAX_VERIFICATION_RESERVE
    )
    swarm_checkpoint_floor = craftax_swarm_verification_floor(
        seed_eval.metadata.get("sealed_wall_seconds", seed_eval.wall_seconds)
        if swarm_verification and seed_eval.status is TargetEvalStatus.OK else 0.0
    )
    last_improve_ts = time.monotonic()


    def _extract_candidate_metrics(res: TargetEvalResult) -> dict[str, float]:
        out: dict[str, float] = {}
        if res.score is not None:
            out[primary_sensor] = float(res.score)
            out.setdefault("reward", float(res.score))
        out["latency_ms"] = res.wall_seconds * 1000.0
        out.update(candidate_metric_items(res))
        return out

    candidates_by_id: dict[str, dict[str, str]] = {seed_policy_id: dict(initial_map)}
    metrics_by_id: dict[str, dict[str, float]] = {
        seed_policy_id: _extract_candidate_metrics(seed_eval)
    }
    measured_objectives = tuple(dict.fromkeys(
        (primary_sensor, *(metric.sensor_id for metric in (plan.objectives.metrics or ())))
    ))

    def _emit_measurements(kind: str, evidence_id: str, values: Mapping[str, float]) -> None:
        for objective_id in measured_objectives:
            value = values.get(objective_id)
            if value is not None and math.isfinite(value):
                point = ObjectiveMeasurement(0, objective_id, value, "verification", kind, evidence_id)
                _emit("objective_measured", point.to_payload())
    feasible_ids: set[str] = {seed_policy_id}
    val_scores: dict[str, float] = (
        {seed_policy_id: seed_score} if seed_score is not None else {}
    )
    champion_map = dict(initial_map)
    champion_id = seed_policy_id
    champion_score: Optional[float] = seed_score

    topo_state = TopologyState(
        config=topo_cfg,
        champion_score=float(seed_score) if seed_score is not None else 0.0,
        champion_code=next(iter(initial_map.values()), None),
        champion_tag="seed",
        meta={
            "loopback": is_loopback,
            "output_dir": str(resolved_out),
            "guidance": [g.text for g in plan.guidance],
            "question_mode": plan.question_mode.value,
            "questions_remaining": plan.questions_max,
            "skills_pinned": [s.skill_id for s in plan.skills],
        },
    )

    effective_proposer: Optional[ProposerFn] = proposer or (
        default_loopback_proposer if is_loopback else None
    )

    seed_llm_cost = resolve_slot_llm_cost(seed_eval, seed_slot.model)
    saw_llm_spend = seed_llm_cost is not None
    saw_sb_spend = seed_eval.compute_cost_usd is not None
    saw_spend = saw_llm_spend or saw_sb_spend
    raw_target_metered = getattr(adapter, "evaluation_metered", None)
    target_eval_metered: bool | None = raw_target_metered if isinstance(raw_target_metered, bool) else None
    eval_route: str | None = plan_routes.executor.route_id if plan_routes.executor is not None else None
    uses_sandbox = (
        not is_loopback and isinstance(adapter, HarborTargetAdapter)
        and sandbox_provider_uses_sandbox(adapter.sandbox_provider, loopback=adapter.loopback)
    )
    unpriced_tokens, unmeasured_llm_slot, metered_spend_unknown = seed_metered_spend_state(
        seed_eval, seed_slot.model, seed_llm_cost=seed_llm_cost, seed_abandoned=seed_abandoned,
        is_loopback=is_loopback, target_metered=target_eval_metered, evaluation_route=eval_route,
        uses_sandbox=uses_sandbox,
    )
    llm_micros = int(round((seed_llm_cost or 0.0) * 1_000_000))
    sb_micros = int(round((seed_eval.compute_cost_usd or 0.0) * 1_000_000))
    saw_tokens = seed_eval.input_tokens is not None or seed_eval.output_tokens is not None
    input_tokens_acc = seed_eval.input_tokens or 0
    cached_tokens_acc = seed_eval.cached_tokens or 0
    output_tokens_acc = seed_eval.output_tokens or 0
    tokens_acc = input_tokens_acc + output_tokens_acc
    model_usage: dict[str, dict[str, Any]] = {}

    def measured_spend_micros() -> Optional[int]:
        total = llm_micros + sb_micros
        if total > 0:
            return total
        if unpriced_tokens or metered_spend_unknown or (unmeasured_llm_slot and not saw_llm_spend and not is_loopback):
            return None
        if saw_spend:
            return total
        return None

    def measured_spend_usd() -> Optional[float]:
        micros = measured_spend_micros()
        return micros / 1_000_000.0 if micros is not None else None

    visuals_dir = resolved_out / "visuals"
    visuals_dir.mkdir(parents=True, exist_ok=True)
    candidate_rows: list[dict[str, Any]] = [
        build_candidate_row(
            candidate_id=seed_policy_id, score=seed_score, status=seed_eval.status.value,
            role="seed", slot_tag="seed", step=0, promoted=True,
            wall_seconds=seed_eval.wall_seconds, cost_usd=seed_eval.llm_cost_usd,
            summary=extract_slot_summary(seed_eval),
        )
    ]
    metric_calls = 1
    pending_evaluations = 0
    planned_slot_budget = planned_agents

    def evaluation_capacity(reserved: int = 0) -> int | None:
        if plan.evaluations_max is None:
            return None
        return max(0, plan.evaluations_max - metric_calls - reserved)

    def _public_model_usage() -> list[dict[str, Any]]:
        return [
            {k: v for k, v in row.items() if not k.startswith("_")}
            for row in model_usage.values()
        ]

    temper_snapshot_holder: list[Optional[dict[str, Any]]] = [None]
    warm_forks_count = 0
    launch_failure: str | None = None

    def _write_live_visuals(phase: str = "running") -> None:
        (visuals_dir / "candidates.json").write_text(
            json.dumps({"rows": candidate_rows}, indent=2) + "\n", encoding="utf-8"
        )
        summary_metrics: dict[str, Any] = {
            "status": phase,
            "dev": champion_score,
            "heldout": None,
            "spent_usd": measured_spend_usd(),
            "cap_usd": plan.cost_usd_max_micros / 1_000_000.0,
            "rollouts_completed": metric_calls,
            "model_usage": _public_model_usage(),
        }
        if temper_snapshot_holder[0] is not None:
            summary_metrics["temper"] = dict(temper_snapshot_holder[0])
        (visuals_dir / "core.json").write_text(
            json.dumps({"summary_metrics": summary_metrics}, indent=2) + "\n",
            encoding="utf-8",
        )

    _write_live_visuals("running")
    write_mask_refusals = 0
    disqualified_count = 0
    steps_completed = 0
    stop_reason = "completed"

    cand_constraints = plan.constraints.candidate
    fmt_constraints = cand_constraints.format if cand_constraints else None
    sensor_constraints = cand_constraints.sensors if cand_constraints else None

    def _is_better(cand_sc: float, cur_best: Optional[float]) -> bool:
        if cur_best is None:
            return True
        return (cand_sc < cur_best - commit_eps) if minimize else (cand_sc > cur_best + commit_eps)

    def _reached_target(sc_val: Optional[float]) -> bool:
        if plan.target_score is None or sc_val is None:
            return False
        return (sc_val <= plan.target_score) if minimize else (sc_val >= plan.target_score)

    def _short_verification_window() -> str:
        return (
            f"Insufficient time for sealed verification "
            f"({max(0.0, remaining_wall()):.0f}s left, {swarm_checkpoint_floor}s needed)"
        )

    def _queue_swarm_checkpoint(handoff: CandidateHandoff) -> None:
        with checkpoint_lock:
            if handoff.policy_sha256 in queued_digests or handoff.public_score <= 0:
                return
            if remaining_wall() < swarm_checkpoint_floor or slot_stop.is_set():
                emit_handoff(replace(
                    handoff, state="skipped", reason=_short_verification_window(),
                ))
                return
            queued_digests.add(handoff.policy_sha256)
            checkpoint = replace(handoff, state="queued")
            queued_checkpoints.append(checkpoint)
            queued_checkpoints.sort(key=lambda row: row.public_score, reverse=True)
            if len(queued_checkpoints) > _SWARM_CHECKPOINT_QUEUE_LIMIT:
                evicted = queued_checkpoints.pop()
                emit_handoff(replace(
                    evicted, state="skipped", reason="Verification queue full of higher-ranked checkpoints",
                ))
                if evicted is checkpoint:
                    return
            emit_handoff(checkpoint)

    search_started = False

    def _mark_search_started() -> None:
        nonlocal search_started
        if not search_started:
            _emit("ar_phase", ARPhase.SEARCH.to_payload())
            search_started = True

    def _run_slot(slot: AgentSlot, wave_num: int, lane_id: int):
        return evaluate_plan_actor(
            slot, wave_num, lane_id, champion=lambda: (champion_id, champion_map, champion_score),
            plan=plan, topology=topology, topo_state=topo_state, resolved_run_id=resolved_run_id,
            resolved_out=resolved_out, work_root=work_root, primary_sensor=primary_sensor, minimize=minimize,
            fmt_constraints=fmt_constraints, operator_guidance=operator_guidance,
            with_operator_guidance=_with_operator_guidance, effective_proposer=effective_proposer,
            adapter=adapter, adapter_supports_progress=adapter_supports_progress, progress=progress,
            research=research, mark_search_started=_mark_search_started, craftax_checkpoints=craftax_checkpoints,
            craftax_handoff=craftax_handoff, swarm_verification=swarm_verification,
            verification_reserve_seconds=lambda: verification_reserve_seconds, slot_stop=slot_stop,
            handoff_lock=handoff_lock, accepting_handoffs=lambda: accepting_handoffs, emit=_emit,
            emit_handoff=emit_handoff, queue_swarm_checkpoint=_queue_swarm_checkpoint,
            drain_notice=lambda: drain_notice_ms, wall_drain_due=_wall_drain_due, hard_stop=_hard_stop,
            remaining_wall=remaining_wall, evaluate_slot=_evaluate_slot,
        )

    _emit("started", {
        "status": "running", "step": 0, "total_steps": total_waves, "actors_planned": planned_agents,
        "seed_score": seed_score if seed_eval.status is TargetEvalStatus.OK else None,
        "live_slots": progress.snapshot(),
    })
    if seed_eval.status is TargetEvalStatus.OK and seed_score is not None:
        _emit_measurements("baseline", f"seed:{seed_policy_id}", metrics_by_id[seed_policy_id])

    operator_pause: Optional[str] = None

    def _apply_operator_replies(step: int) -> None:
        """Fold user replies into every later slot's context; each reply applies once."""
        replies = op.take_replies()
        if not replies:
            return
        for reply in replies:
            operator_guidance.append({
                "operation_id": reply.operation_id, "report_id": reply.report_id,
                "text": reply.text, "step": step,
            })
            _emit("reply_applied", {
                "operation_id": reply.operation_id, "report_id": reply.report_id, "step": step,
            })
        op.replies_applied(replies, step=step)

    def _with_operator_guidance(slot: AgentSlot) -> AgentSlot:
        if not operator_guidance:
            return slot
        lines = "\n".join(f"- {entry['text']}" for entry in operator_guidance[-8:])
        block = f"### Operator guidance (user replies, newest last)\n{lines}"
        # Workers read `startup_brief`; a forked session reads `resume_prompt` instead.
        brief = f"{slot.startup_brief}\n\n{block}" if slot.startup_brief else block
        resume = f"{slot.resume_prompt}\n\n{block}" if slot.resume_prompt else None
        return replace(slot, startup_brief=brief, resume_prompt=resume)

    def _pause_requested() -> bool:
        """A user pause, or the operator's budget pause (emitted once per change)."""
        nonlocal operator_pause
        control = op.control()
        reason = control.reason if control is not None and control.action is ControlAction.PAUSE else None
        if reason != operator_pause:
            if reason is not None:
                _emit("operator_paused", {"reason": reason, "detail": dict(control.detail)})
            else:
                _emit("operator_resumed", {"reason": operator_pause})
            operator_pause = reason
        return (pause_event is not None and pause_event.is_set()) or reason is not None

    def _wait_if_paused() -> None:
        while (
            launch_failure is None and _pause_requested()
            and remaining_wall() > 0 and not _wall_drain_due()
        ):
            if stop_event is not None and stop_event.is_set():
                break
            time.sleep(0.05)

    def _check_stop_reason() -> Optional[str]:
        if stop_event is not None and stop_event.is_set():
            return _external_stop_reason()
        if launch_failure is not None:
            return "agent_launch_failed"
        control = op.control()
        if control is not None and control.action is ControlAction.STOP:
            return control.reason
        if _reached_target(champion_score):
            return "target_score"
        now = time.monotonic()
        if slot_stop.is_set() or remaining_wall() <= 0:
            return "wall_time_seconds_max"
        if _wall_drain_due():
            return WALL_DRAIN_REASON
        plateau_eligible = (
            len(topo_state.outcomes) >= max(1, min(plan.workers, plan.evaluations_concurrent_max))
            if topology.supports_continuous_pool
            else steps_completed >= 1
        )
        if plateau_eligible and (now - last_improve_ts >= plan.plateau_seconds_max):
            return "plateau_seconds_max"
        total_micros = llm_micros + sb_micros
        if (
            (plan.cost_usd_max_micros > 0 and total_micros >= plan.cost_usd_max_micros)
            or (plan.llm_cost_usd_max_micros is not None and llm_micros >= plan.llm_cost_usd_max_micros)
            or (plan.sandbox_cost_usd_max_micros is not None and sb_micros >= plan.sandbox_cost_usd_max_micros)
        ):
            return "cost_usd_max"
        if metered_spend_unknown and (
            plan.cost_usd_max_micros > 0
            or plan.llm_cost_usd_max_micros is not None
            or plan.sandbox_cost_usd_max_micros is not None
        ):
            return SPEND_UNKNOWN_REASON
        if plan.tokens_max is not None and tokens_acc >= plan.tokens_max:
            return "tokens_max"
        if plan.evaluations_max is not None and metric_calls >= plan.evaluations_max:
            return "evaluations_max"
        if craftax_handoff and (reserve_exhausted or remaining_wall() < verification_reserve_seconds + CRAFTAX_MIN_ACTOR_SECONDS):
            return "verification_time_reserved"
        return None

    rerun_slots_used: set[str] = set()

    def _rerun_blocker(handoff: CandidateHandoff | None) -> Optional[str]:
        """Why a RERUN verdict cannot re-evaluate now, or None when it can."""
        if handoff is not None:
            return "checkpoint handoffs are verified once on the sealed split"
        if not getattr(adapter, "rescores_fixed_candidate", False):
            return f"target {getattr(adapter, 'name', type(adapter).__name__)} cannot re-score a fixed candidate"
        if evaluation_capacity(pending_evaluations) == 0:
            return f"evaluations_max {plan.evaluations_max} is settled or reserved"
        reason = _check_stop_reason()
        return f"run is stopping: {reason}" if reason is not None else None

    def _rerun_evaluation(tag: str, step_num: int, candidate: Mapping[str, str]) -> Optional[TargetEvalResult]:
        """Re-score the same candidate text once; counted toward evaluations and spend.

        None when dispatch admission refused the re-evaluation (nothing ran, nothing counted).
        """
        nonlocal metric_calls, llm_micros, sb_micros, saw_spend, saw_llm_spend, saw_sb_spend, metered_spend_unknown
        rerun_tag = f"{tag}-rerun"
        slot = replace(seed_slot, tag=rerun_tag, role="rerun", seed_policy_code=next(iter(candidate.values()), None))
        arguments: dict[str, Any] = (
            {"baseline_only": True, "stop_event": slot_stop, "remaining_wall": remaining_wall}
            if isinstance(adapter, HarborTargetAdapter) else {}
        )
        work_dir = work_root / rerun_tag
        work_dir.mkdir(parents=True, exist_ok=True)
        res = _evaluate_slot(slot, dict(candidate), work_dir=work_dir, step=step_num, **arguments)
        if res.diagnostics == (RERUN_DISPATCH_BLOCKED,):
            return None
        metric_calls += 1
        if res.llm_cost_usd is not None:
            saw_llm_spend = saw_spend = True
            llm_micros += int(round(res.llm_cost_usd * 1_000_000))
        if res.compute_cost_usd is not None:
            saw_sb_spend = saw_spend = True
            sb_micros += int(round(res.compute_cost_usd * 1_000_000))
        elif sandbox_spend_unknown_for_result(res, uses_sandbox=uses_sandbox, is_loopback=is_loopback):
            metered_spend_unknown = True
        return res

    def _review(
        *, tag: str, step_num: int, cand_id: str, candidate: dict[str, str], metrics: dict[str, float],
        score: float, split_scores: Mapping[str, float], review_round: int = 0,
        rerun_scores: tuple[float, ...] = (),
    ) -> ReviewDecision:
        nonlocal llm_micros, saw_spend, saw_llm_spend, unpriced_tokens, metered_spend_unknown
        try:
            decision = op.review(PromotionReview(
                candidate_id=cand_id, slot_tag=tag, step=step_num, score=score,
                incumbent_score=champion_score, metrics=dict(metrics),
                split_scores=split_scores, candidate=dict(candidate),
                preregistration=preregistration_citation, review_round=review_round,
                rerun_scores=rerun_scores,
            ))
        except Exception as error:  # the critic gate fails closed
            decision = ReviewDecision(
                ReviewVerdict.REJECT, "critic_unavailable", f"{type(error).__name__}: {error}"[:500],
            )
        if decision.consult is not None:
            consult = decision.consult
            # The critic's model call is run spend: a known charge counts; a metered route
            # that reports no charge leaves the run's spend unavailable, never zero.
            if consult.charge_micros is not None:
                saw_llm_spend = saw_spend = True
                llm_micros += consult.charge_micros
            elif consult.provider is not None and consult.provider not in SUBSCRIPTION_PROVIDERS:
                unpriced_tokens = True
                metered_spend_unknown = True
            _emit("critic_consulted", {
                "step": step_num, "slot_tag": tag, "policy_id": cand_id, "review_round": review_round,
                **consult.to_payload(),
                "route": f"{consult.provider}/{consult.model}" if consult.provider and consult.model else None,
                "verdict": decision.verdict.value, "reason": decision.reason,
            })
        return decision

    def _emit_review(
        *, tag: str, step_num: int, cand_id: str, score: float, decision: ReviewDecision,
        review_round: int, scores: Sequence[float],
    ) -> None:
        _emit("promotion_reviewed", {
            "step": step_num, "slot_tag": tag, "policy_id": cand_id, "val_score": score,
            "verdict": decision.verdict.value, "reason": decision.reason,
            "detail": decision.detail, "reviewer": decision.reviewer,
            "review_round": review_round, "scores": list(scores),
            "preregistration_digest": preregistration.digest,
        })

    def _record_verified(
        *, tag: str, step_num: int, cand_id: str, candidate: dict[str, str],
        metrics: dict[str, float], score: float, handoff: CandidateHandoff | None,
    ) -> bool:
        nonlocal champion_score, champion_map, champion_id, last_improve_ts
        if cand_id in critic_withheld:
            return False
        feasible_ids.add(cand_id)
        val_scores[cand_id] = score
        split_scores = (
            {"public": handoff.public_score, "sealed": score}
            if handoff is not None and handoff.sealed_score is not None
            else {"evaluation": score}
        )
        better = _is_better(score, champion_score)
        public_gain = "public" in split_scores and _is_better(split_scores["public"], champion_score)
        if not better and not public_gain:
            return False
        # A public-only gain is reviewed too, so the critic records why it is not promoted.
        scores: list[float] = [score]
        review_round = 0
        decision = _review(
            tag=tag, step_num=step_num, cand_id=cand_id, candidate=candidate, metrics=metrics,
            score=score, split_scores=split_scores,
        )
        if decision.verdict is ReviewVerdict.RERUN:
            # One bounded re-evaluation of this same candidate, then one more review.
            _emit_review(tag=tag, step_num=step_num, cand_id=cand_id, score=score, decision=decision,
                         review_round=0, scores=scores)
            blocker = (
                "candidate was already re-evaluated once" if cand_id in rerun_slots_used
                else _rerun_blocker(handoff)
            )
            review_round = 1
            if blocker is not None:
                decision = ReviewDecision(ReviewVerdict.REJECT, "rerun_unavailable", blocker, decision.reviewer)
            else:
                rerun_slots_used.add(cand_id)
                rerun = _rerun_evaluation(tag, step_num, candidate)
                if rerun is None:
                    decision = ReviewDecision(
                        ReviewVerdict.REJECT, "rerun_unavailable", "dispatch admission refused the re-evaluation",
                        decision.reviewer,
                    )
                elif rerun.status is not TargetEvalStatus.OK or rerun.score is None:
                    detail = f"re-evaluation ended {rerun.status.value}: {' '.join(rerun.diagnostics)}"[:500]
                    _emit("candidate_rerun", {
                        "step": step_num, "slot_tag": tag, "policy_id": cand_id,
                        "status": rerun.status.value, "scores": scores, "val_score": score, "detail": detail,
                    })
                    decision = ReviewDecision(ReviewVerdict.REJECT, "rerun_failed", detail, decision.reviewer)
                else:
                    scores.append(float(rerun.score))
                    # Promotion uses the worse of the two scores under the pre-registered direction.
                    score = max(scores) if minimize else min(scores)
                    val_scores[cand_id] = score
                    # Final selection reads these metrics: they carry the decided score too.
                    if metrics.get("reward") == metrics.get(primary_sensor):
                        metrics["reward"] = score
                    metrics[primary_sensor] = score
                    split_scores = {"evaluation": score}
                    better = _is_better(score, champion_score)
                    _emit("candidate_rerun", {
                        "step": step_num, "slot_tag": tag, "policy_id": cand_id,
                        "status": rerun.status.value, "scores": list(scores), "val_score": score,
                    })
                    if not better:
                        decision = ReviewDecision(
                            ReviewVerdict.REJECT, "rerun_below_incumbent",
                            f"scores {scores} give {score:.6g}; incumbent {champion_score}", decision.reviewer,
                        )
                    else:
                        decision = _review(
                            tag=tag, step_num=step_num, cand_id=cand_id, candidate=candidate,
                            metrics=metrics, score=score, split_scores=split_scores,
                            review_round=1, rerun_scores=tuple(scores[1:]),
                        )
                        if decision.verdict is ReviewVerdict.RERUN:
                            decision = ReviewDecision(
                                ReviewVerdict.REJECT, "rerun_exhausted",
                                f"critic asked for a second rerun: {decision.detail}"[:500], decision.reviewer,
                            )
        if not better and decision.verdict is ReviewVerdict.ACCEPT:
            # The critic cannot promote a candidate whose sealed score does not beat the incumbent.
            decision = ReviewDecision(
                ReviewVerdict.REJECT, "train_only_gain",
                f"public {split_scores['public']} beats incumbent {champion_score}; sealed {score} does not",
                decision.reviewer,
            )
        if decision.verdict is not ReviewVerdict.ACCEPT:
            # A candidate the critic did not accept can never become the champion later.
            feasible_ids.discard(cand_id)
            critic_withheld.add(cand_id)
            _emit_review(tag=tag, step_num=step_num, cand_id=cand_id, score=score, decision=decision,
                         review_round=review_round, scores=scores)
            if handoff is not None:
                # Verified but not promoted: the handoff keeps `verified` with the critic's reason.
                emit_handoff(replace(handoff, state="verified", reason=decision.reason))
            return False
        if decision.reviewer is not None or review_round:
            _emit_review(tag=tag, step_num=step_num, cand_id=cand_id, score=score, decision=decision,
                         review_round=review_round, scores=scores)
        critic_accepted.add(cand_id)
        champion_score = score
        champion_map = dict(candidate)
        champion_id = cand_id
        last_improve_ts = time.monotonic()
        topo_state.champion_score = score
        topo_state.champion_code = next(iter(candidate.values()), None)
        topo_state.champion_tag = tag
        _emit("champion_promoted", {
            "step": step_num, "slot_tag": tag, "policy_id": cand_id, "val_score": score,
            "decision": "frontier_accepted",
        })
        _emit_measurements("promotion", f"{tag}:{cand_id}", metrics)
        if handoff is not None:
            emit_handoff(replace(handoff, state="accepted"))
        return True

    def _settle_slot_result(
        slot: AgentSlot,
        cand_map: dict[str, str],
        res: TargetEvalResult,
        pre_disq: Optional[str],
        step_num: int,
    ) -> AgentOutcome:
        nonlocal write_mask_refusals, disqualified_count, metric_calls
        nonlocal saw_spend, saw_llm_spend, saw_sb_spend, unpriced_tokens, unmeasured_llm_slot, metered_spend_unknown
        nonlocal llm_micros, sb_micros, saw_tokens, tokens_acc, input_tokens_acc, cached_tokens_acc, output_tokens_acc
        nonlocal warm_forks_count, launch_failure, verification_reserve_seconds

        progress.pop(slot.tag)
        if slot.fork_session_id:
            warm_forks_count += 1
        verification_seconds = res.metadata.get("verification_seconds")
        if craftax_handoff and isinstance(verification_seconds, (int, float)) and math.isfinite(verification_seconds):
            verification_reserve_seconds = max(
                verification_reserve_seconds, craftax_verification_reserve(verification_seconds),
            )

        proposal_refusal = no_candidate_reason(res)  # refused, proposer error or malformed: no candidate
        if res.metadata.get("write_mask_refused"):
            write_mask_refusals += 1
        elif pre_disq is not None:
            disqualified_count += 1
        elif proposal_refusal is None:
            metric_calls += 1

        charge = settle_slot_llm_cost(res, slot.model, is_loopback=is_loopback, pre_disq=pre_disq)
        slot_llm_cost, slot_unpriced = charge.cost_usd, charge.unpriced is not None
        if charge.priced_cost_usd is not None:
            saw_llm_spend = saw_spend = True
            llm_micros += round(charge.priced_cost_usd * 1_000_000)
        unpriced_tokens = unpriced_tokens or charge.unpriced is UnpricedCharge.TOKENS
        unmeasured_llm_slot = unmeasured_llm_slot or charge.unpriced is UnpricedCharge.UNMEASURED
        if slot_metered_spend_unknown(
            res, slot.model, charge, is_loopback=is_loopback,
            target_metered=target_eval_metered, evaluation_route=eval_route,
        ):
            metered_spend_unknown = True
        if res.compute_cost_usd is not None:
            saw_sb_spend = True
            saw_spend = True
            sb_micros += int(round(res.compute_cost_usd * 1_000_000))
        elif sandbox_spend_unknown_for_result(
            res, uses_sandbox=uses_sandbox, is_loopback=is_loopback,
            skipped=pre_disq is not None or proposal_refusal is not None,
        ):
            metered_spend_unknown = True
        if res.input_tokens is not None or res.output_tokens is not None:
            saw_tokens = True
            input_tokens_acc += res.input_tokens or 0
            cached_tokens_acc += res.cached_tokens or 0
            output_tokens_acc += res.output_tokens or 0
            tokens_acc += (res.input_tokens or 0) + (res.output_tokens or 0)
        mu = model_usage.setdefault(slot.model, _slot_wait.new_model_usage_row(slot.model))
        _slot_wait.add_model_usage(
            mu, calls=1, input_tokens=res.input_tokens, cached_tokens=res.cached_tokens,
            output_tokens=res.output_tokens, cost_usd=charge.priced_cost_usd, unpriced=slot_unpriced,
        )
        _slot_wait.record_model_tps(mu, res)

        effective_cand_map, cand_id = resolved_candidate(cand_map, res)
        is_measured_ok = res.status is TargetEvalStatus.OK and res.score is not None
        if proposal_refusal is None and (is_measured_ok or cand_id not in candidates_by_id):
            candidates_by_id[cand_id] = effective_cand_map
        c_metrics = _extract_candidate_metrics(res)
        # Never overwrite an already-measured candidate (e.g. the incumbent echoed back by a failed slot).
        if proposal_refusal is None and (is_measured_ok or cand_id not in metrics_by_id):
            metrics_by_id[cand_id] = c_metrics

        sensor_disq = None if proposal_refusal is not None else check_sensor_constraints(c_metrics, sensor_constraints)
        if pre_disq is None and sensor_disq is not None:
            disqualified_count += 1

        is_feasible = pre_disq is None and sensor_disq is None
        promoted_now = False
        if res.status is TargetEvalStatus.OK and res.score is not None and is_feasible:
            promoted_now = _record_verified(
                tag=slot.tag, step_num=step_num, cand_id=cand_id, candidate=effective_cand_map,
                metrics=c_metrics, score=res.score, handoff=CandidateHandoff.parse(res.metadata.get("candidate_handoff")),
            )

        # A re-evaluated candidate settles with the score its promotion decision used.
        settled_score = val_scores.get(cand_id, res.score) if cand_id in rerun_slots_used else res.score
        summary = extract_slot_summary(res, proposal_refusal=proposal_refusal)
        candidate_rows.append(
            build_candidate_row(
                candidate_id=cand_id, score=settled_score,
                status="disqualified" if not is_feasible else res.status.value,
                role=slot.role, slot_tag=slot.tag, step=step_num, promoted=promoted_now,
                wall_seconds=res.wall_seconds, cost_usd=slot_llm_cost, summary=summary,
            )
        )
        if run_log is not None:
            run_log.candidate(
                slot_tag=slot.tag, role=slot.role, model=slot.model, step=step_num, candidate_id=cand_id,
                candidate_map=effective_cand_map, res=res, promoted=promoted_now, champion_score=champion_score,
            )
        _write_live_visuals("running")
        annotations = settlement_event_annotations(res, temper_snapshot_holder[0])
        settled_payload: dict[str, Any] = {
            "step": step_num,
            "total_steps": plan.planned_waves,
            "slot_tag": slot.tag,
            "val_score": settled_score,
            "promoted": promoted_now,
            "eval_status": "disqualified" if not is_feasible else res.status.value,
            "rollouts_completed": metric_calls,
            "candidate_id": cand_id,
            "input_tokens": input_tokens_acc if saw_tokens else None,
            "cached_tokens": cached_tokens_acc if saw_tokens else None,
            "output_tokens": output_tokens_acc if saw_tokens else None,
            "total_tokens": tokens_acc if saw_tokens else None,
            "live_slots": progress.snapshot(),
            "spent_micros": measured_spend_micros(),
            "model_usage": _public_model_usage(),
            "routes": _slot_routes(slot.model),
            **annotations,
        }
        launch_error = annotations.get("detail")
        if launch_error and res.status is TargetEvalStatus.FAILED and run_models == {slot.model}:
            launch_failure = f"Worker {slot.tag} could not start: {launch_error}"
        _emit("settled", settled_payload)
        raw_sid = res.metadata.get("codex_session_id")
        raw_sjsonl = res.metadata.get("codex_session_jsonl_path")
        return AgentOutcome(
            step=step_num,
            tag=slot.tag,
            role=slot.role,
            model=slot.model,
            score=settled_score if is_feasible else None,
            wall_seconds=res.wall_seconds,
            cost_usd=slot_llm_cost,
            policy_code=res.artifact_code or next(iter(cand_map.values()), None),
            status="disqualified" if not is_feasible else res.status.value,
            session_id=str(raw_sid) if isinstance(raw_sid, str) and raw_sid.strip() else None,
            session_jsonl_path=str(raw_sjsonl) if isinstance(raw_sjsonl, str) and raw_sjsonl.strip() else None,
            summary=summary,
            rejection_reason=annotations.get("rejection_reason"),
        )

    # Reset plateau clock once seed completes so seed compilation/evaluation time
    # never triggers a premature plateau before initial worker lanes can settle.
    last_improve_ts = time.monotonic()

    def _abandon_slots(abandoned: Sequence[tuple[AgentSlot, int, Future[Any]]], pool: ThreadPoolExecutor) -> str:
        nonlocal stop_reason
        _slot_wait.abandon_pool(pool)
        snaps = progress.take_abandoned(abandoned)
        abandoned_spend.collect(snaps, strict=not is_loopback)
        abandoned_spend.merge_model_usage(model_usage)
        spent = llm_micros + sb_micros + abandoned_spend.llm_micros + abandoned_spend.sb_micros
        for slot, step_num, _ in abandoned:
            topo_state.outcomes.append(AgentOutcome(
                step=step_num, tag=slot.tag, role=slot.role, model=slot.model, score=None,
                wall_seconds=0.0, cost_usd=None, status="cancelled", summary="run stopped before the slot settled",
            ))
            _emit("settled", {
                "step": step_num, "total_steps": plan.planned_waves, "slot_tag": slot.tag, "val_score": None,
                "eval_status": "cancelled", "rollouts_completed": metric_calls, "live_slots": progress.snapshot(),
                "spent_micros": spent if (saw_spend or abandoned_spend.saw_spend) else None,
                "model_usage": _public_model_usage(),
                "routes": _slot_routes(slot.model),
            })
        stop_reason = _check_stop_reason() or _external_stop_reason()
        return stop_reason

    if resume is not None:
        if resume.seed_policy_id != seed_policy_id:
            raise TemperCheckpointError(
                "temper_checkpoint_mismatch", "Checkpoint seed differs from this run's seed",
            )
        candidates_by_id = {key: dict(value) for key, value in resume.candidates.items()}
        metrics_by_id = {key: dict(value) for key, value in resume.metrics.items()}
        val_scores = dict(resume.val_scores)
        feasible_ids = set(resume.feasible_ids)
        critic_accepted.update(resume.critic_accepted)
        critic_withheld.update(resume.critic_withheld)
        operator_guidance.extend(dict(entry) for entry in resume.operator_guidance)
        champion_id = resume.champion_id
        champion_score = resume.champion_score
        champion_map = dict(candidates_by_id.get(champion_id, initial_map))
        topo_state.outcomes = list(resume.outcomes)
        topo_state.champion_score = float(champion_score) if champion_score is not None else 0.0
        topo_state.champion_code = next(iter(champion_map.values()), None)
        topo_state.champion_tag = resume.machine.champion_tag or "seed"
        counters = resume.counters
        metric_calls = counters.get("metric_calls", 0)
        planned_slot_budget = counters.get("planned_slot_budget", resume.machine.max_slots)
        steps_completed = counters.get("steps_completed", 0)
        llm_micros = counters.get("llm_micros", 0)
        sb_micros = counters.get("sb_micros", 0)
        input_tokens_acc = counters.get("input_tokens", 0)
        cached_tokens_acc = counters.get("cached_tokens", 0)
        output_tokens_acc = counters.get("output_tokens", 0)
        tokens_acc = input_tokens_acc + output_tokens_acc
        disqualified_count = counters.get("disqualified", 0)
        write_mask_refusals = counters.get("write_mask_refusals", 0)
        warm_forks_count = counters.get("warm_forks", 0)
        saw_llm_spend = resume.flags.get("saw_llm_spend", False)
        saw_sb_spend = resume.flags.get("saw_sb_spend", False)
        saw_spend = saw_llm_spend or saw_sb_spend
        saw_tokens = resume.flags.get("saw_tokens", False)
        unpriced_tokens = resume.flags.get("unpriced_tokens", False)
        unmeasured_llm_slot = resume.flags.get("unmeasured_llm_slot", False)
        metered_spend_unknown = resume.flags.get("metered_spend_unknown", False)
        # Per-model usage is cumulative across restarts: `inference:<provider>` budget meters
        # read these rows, so a resumed run must not restart them at zero.
        model_usage.update({key: dict(row) for key, row in resume.model_usage.items()})
        # Swarm tags `r{turn}-w{lane}` name work directories and board entries: never reuse one.
        # A lane in flight at the crash may have issued its tag after the last checkpoint, so
        # its counter also covers every tag the events log saw, plus one for that lane.
        restored_turns = {int(lane): int(turn) for lane, turn in resume.lane_turns.items()}
        for lane, turn in lane_turns_seen(events_jsonl).items():
            restored_turns[lane] = max(restored_turns.get(lane, 0), turn)
        for lane in resume.machine.active_lanes:
            restored_turns[lane.lane_id] = restored_turns.get(lane.lane_id, 0) + 1
        if restored_turns:
            topo_state.meta["lane_turns"] = restored_turns
        _emit("run_resumed", {
            "from": "temper_checkpoint", "machine_phase": resume.machine.phase.value,
            "abandoned_lanes": [lane.lane_id for lane in resume.machine.active_lanes],
            "settled": resume.machine.settled, "dispatched": resume.machine.dispatched,
        })

    refill_tracker: SlotRefillTracker | None = None

    def _temper_checkpoint() -> TemperCheckpoint:
        return TemperCheckpoint(
            run_id=resolved_run_id, plan_digest=plan_digest(plan), machine=m_state,
            seed_policy_id=seed_policy_id, seed_score=seed_score,
            champion_id=champion_id, champion_score=champion_score,
            candidates=candidates_by_id, metrics=metrics_by_id, val_scores=val_scores,
            feasible_ids=tuple(sorted(feasible_ids)),
            critic_accepted=tuple(sorted(critic_accepted)),
            critic_withheld=tuple(sorted(critic_withheld)),
            operator_guidance=tuple(operator_guidance), outcomes=tuple(topo_state.outcomes),
            counters={
                "metric_calls": metric_calls, "steps_completed": steps_completed,
                "planned_slot_budget": planned_slot_budget,
                "llm_micros": llm_micros, "sb_micros": sb_micros,
                "input_tokens": input_tokens_acc, "cached_tokens": cached_tokens_acc,
                "output_tokens": output_tokens_acc, "disqualified": disqualified_count,
                "write_mask_refusals": write_mask_refusals, "warm_forks": warm_forks_count,
                **(refill_tracker.to_counters() if refill_tracker is not None else {}),
            },
            flags={
                "saw_llm_spend": saw_llm_spend, "saw_sb_spend": saw_sb_spend,
                "saw_tokens": saw_tokens, "unpriced_tokens": unpriced_tokens,
                "unmeasured_llm_slot": unmeasured_llm_slot,
                "metered_spend_unknown": metered_spend_unknown,
            },
            event_seq=event_seq,
            preregistration_digest=preregistration.digest,
            model_usage={
                key: {k: v for k, v in row.items() if not k.startswith("_")}
                for key, row in model_usage.items()
            },
            lane_turns=checkpoint_lane_turns(topo_state.meta.get("lane_turns")),
        )

    if seed_abandoned:
        abandoned_spend.merge_model_usage(model_usage)
        stop_reason = _check_stop_reason() or _external_stop_reason()
    elif topology.supports_continuous_pool:
        # Temper state machine (`hillclimb.ar-swarm-runtime.v1`) driving the continuous pool:
        # AR-SWARM (agy-inspired) with W lanes, AR-SINGLE with exactly one sequential lane.
        max_pool = (
            1 if topology.name == "single"
            else max(1, min(plan.workers, plan.evaluations_concurrent_max))
        )
        refill_tracker = SlotRefillTracker.for_continuous_pool(
            plan.evaluations_max, max_pool=max_pool, max_agents=max_agents,
        )
        if resume is not None:
            refill_tracker.restore_counters(resume.counters)
        stagger_s = 0.0 if is_loopback else min(8.0, max(3.0, max_pool * 0.6))
        machine = SwarmRuntimeMachine()
        m_state = machine.initial_state(max_workers=max_pool, max_slots=planned_slot_budget)
        verification: Future[tuple[CandidateHandoff, bytes, SandboxExecutionResult]] | None = None
        transitions_jsonl = resolved_out / "temper_transitions.jsonl"

        def _apply(
            inp: SwarmInput, *, before: tuple[SwarmInput, ...] = (),
            events: list[tuple[str, dict[str, object]]] | None = None,
        ) -> tuple[SwarmIntent, ...]:
            nonlocal m_state, stop_reason, event_seq
            transitions: list[TemperTransition] = []
            intents: list[SwarmIntent] = []
            settled_slot = None
            for command in (*before, inp):
                if command.kind in {
                    SwarmInputKind.SEED_SETTLED, SwarmInputKind.SLOT_SETTLED,
                    SwarmInputKind.REQUEST_RESUME,
                }:
                    # The transition can refill immediately. Keep a reservation for every
                    # other lane and the sealed verifier until their outcomes settle.
                    occupied = len(m_state.active_lanes) - int(command.kind is SwarmInputKind.SLOT_SETTLED)
                    available = evaluation_capacity(occupied + int(verification is not None))
                    frontier = planned_slot_budget
                    if available is not None:
                        frontier = min(frontier, m_state.dispatched + available)
                    m_state = replace(m_state, max_slots=frontier)
                decision = machine.transition(m_state, command)
                if command.kind is SwarmInputKind.SLOT_SETTLED:
                    settled_slot = next(
                        lane.slot_index for lane in m_state.active_lanes if lane.lane_id == command.lane_id
                    )
                m_state = decision.state
                intents.extend(decision.intents)
                transitions.append(TemperTransition.from_decision(command, decision))
            with event_lock:
                committed_events = []
                for kind, payload in events or ():
                    event_seq += 1
                    if kind == "settled" and settled_slot is not None:
                        payload = {
                            **payload, "slot_index": settled_slot,
                            "attempt_id": attempt_id(resolved_run_id, settled_slot),
                            "settlement_id": settlement_id(resolved_run_id, event_seq),
                        }
                    committed_events.append(_event(
                        kind, {**payload, "temper_source_seq": event_seq}, event_seq,
                    ))
                checkpoint = _temper_checkpoint()
                commit_transition(
                    resolved_out, checkpoint, transitions,
                    settled_slot=settled_slot, events=committed_events,
                )
                write_checkpoint(resolved_out, checkpoint)
                for transition in transitions:
                    append_jsonl_record(transitions_jsonl, transition.to_dict())
                for event in committed_events:
                    append_jsonl_record(events_jsonl, event)
                    collected_events.append(event)
            for event in committed_events:
                _notify_event(event)
            temper_doc: dict[str, Any] = {
                "phase": m_state.phase.value,
                "seq": int(decision.receipt.seq),
                "active_lanes": len(m_state.active_lanes),
                "max_workers": int(m_state.max_workers),
                "dispatched": int(m_state.dispatched),
                "settled": int(m_state.settled),
                "max_slots": int(m_state.max_slots),
                "warm_forks": int(warm_forks_count),
                "stop_reason": m_state.stop_reason,
                "machine_family": decision.receipt.definition_family,
            }
            temper_snapshot_holder[0] = temper_doc
            _emit(
                "temper_transition",
                {
                    "phase": temper_doc["phase"],
                    "temper_seq": temper_doc["seq"],
                    "active_lanes": temper_doc["active_lanes"],
                    "settled": temper_doc["settled"],
                    "dispatched": temper_doc["dispatched"],
                    "temper": temper_doc,
                },
            )
            for intent in intents:
                if isinstance(intent, FinalizeRunIntent):
                    stop_reason = intent.stop_reason
            return tuple(intents)

        in_flight: dict[Future[Any], tuple[int, int]] = {}
        in_flight_slots: dict[Future[Any], AgentSlot] = {}
        drain_outcomes: dict[str, str] = {}

        def _announce_wall_drain() -> None:
            nonlocal drain_notice_ms
            if wall_drain_latched.is_set():
                return
            wall_drain_latched.set()
            now = time.time()
            requested_at_ms = int(now * 1000)
            drain_outcomes.update(
                (slot.tag, "interrupted") for future, slot in in_flight_slots.items() if not future.done()
            )
            _emit("drain_requested", {
                "stop_reason": WALL_DRAIN_REASON,
                "requested_at_ms": requested_at_ms,
                "deadline_ms": int((now + max(0, remaining_wall())) * 1000),
                "active_lanes": len(drain_outcomes),
                "targets": sorted(drain_outcomes),
            })
            drain_notice_ms = requested_at_ms

        if resume is not None:
            m_state = resume.machine
            repair_transition_projection(resolved_out, m_state.version)
            if m_state.phase is SwarmPhase.SEEDING:
                initial_intents = _apply(
                    SwarmInput(SwarmInputKind.SEED_SETTLED, score=seed_score, tag="seed")
                )
            elif m_state.phase in {SwarmPhase.COMPLETED, SwarmPhase.CANCELLED, SwarmPhase.FAILED}:
                stop_reason = m_state.stop_reason
                initial_intents = ()
            else:
                # Lanes in flight at the restart lost their work: settle them, then refill.
                restored_intents: list[Any] = []
                known_attempts = attempt_states(resolved_out)
                for lane in tuple(m_state.active_lanes):
                    if known_attempts.get(lane.slot_index) is AttemptState.PLANNED:
                        restored_intents.append(DispatchLaneIntent(lane.lane_id, lane.slot_index, lane.step_num))
                        continue
                    # The abandoned slot never produced work, yet its settle counts it as
                    # settled: grow the slot budget by one just before it, so the refill
                    # dispatches every planned slot (the pinned machine is unchanged). The
                    # checkpoint written by that settle carries both, so a crash during this
                    # loop never grows the budget twice for one lane.
                    planned_slot_budget += 1
                    refill_tracker.note_restart_recovery()
                    _emit("lane_abandoned_on_restart", {
                        "lane_id": lane.lane_id, "step": lane.step_num,
                        "slot_tags": list(unsettled_slot_tags(events_jsonl, step=lane.step_num)),
                    })
                    restored_intents.extend(_apply(SwarmInput(
                        SwarmInputKind.SLOT_SETTLED, lane_id=lane.lane_id, score=None,
                        tag=f"restart-abandoned-lane-{lane.lane_id}", promoted=False,
                    )))
                initial_intents = tuple(restored_intents)
        else:
            _apply(SwarmInput(SwarmInputKind.BEGIN_SEED))
            _wait_if_paused()
            reason = _check_stop_reason()
            if reason is not None:
                if reason == WALL_DRAIN_REASON:
                    _announce_wall_drain()
                _apply(SwarmInput(SwarmInputKind.REQUEST_STOP, reason=reason))
                stop_reason = reason
                initial_intents = ()
            else:
                initial_intents = _apply(
                    SwarmInput(SwarmInputKind.SEED_SETTLED, score=seed_score, tag="seed")
                )
        def _execute_dispatch_intents(
            pool: ThreadPoolExecutor, intents: tuple[Any, ...], *, stagger: bool = False
        ) -> None:
            nonlocal pending_evaluations
            dispatch_list = [i for i in intents if isinstance(i, DispatchLaneIntent)]
            for idx, intent in enumerate(dispatch_list):
                _wait_if_paused()
                reason = _check_stop_reason() or m_state.stop_reason
                if reason is not None:
                    if m_state.phase in {SwarmPhase.RUNNING, SwarmPhase.PAUSED}:
                        if reason == WALL_DRAIN_REASON:
                            _announce_wall_drain()
                        _apply(SwarmInput(SwarmInputKind.REQUEST_STOP, reason=reason))
                    for pending in dispatch_list[idx:]:
                        if any(lane.slot_index == pending.slot_index for lane in m_state.active_lanes):
                            _apply(SwarmInput(
                                SwarmInputKind.SLOT_SETTLED, lane_id=pending.lane_id,
                                tag=f"not-dispatched-{pending.slot_index}",
                            ))
                    break
                slot = topology.plan_next_slot(intent.slot_index, intent.lane_id, topo_state)
                if slot is None:
                    raise TemperCheckpointError(
                        "temper_attempt_invalid",
                        f"Topology omitted Temper's admitted slot {intent.slot_index}",
                    )
                assert evaluation_capacity(pending_evaluations) != 0
                claim_attempt(resolved_out, intent.slot_index, slot_tag=slot.tag, model=slot.model)
                fut = pool.submit(_run_slot, slot, intent.step_num, intent.lane_id)
                pending_evaluations += 1
                in_flight[fut] = (intent.lane_id, intent.step_num)
                in_flight_slots[fut] = slot
                if stagger and stagger_s > 0.0 and idx + 1 < len(dispatch_list):
                    ready_at = time.monotonic() + stagger_s
                    while not _hard_stop() and not _wall_drain_due():
                        wait_seconds = ready_at - time.monotonic()
                        if wait_seconds <= 0:
                            break
                        slot_stop.wait(min(wait_seconds, _slot_wait.SLOT_POLL_SECONDS))
                    if stop_event is not None and stop_event.is_set():
                        _apply(SwarmInput(SwarmInputKind.REQUEST_STOP, reason="cancelled"))
                        break

        verifier_pool = ThreadPoolExecutor(max_workers=1) if swarm_verification else None
        verifying: CandidateHandoff | None = None

        def public_diagnostics_budget(sealed_elapsed: float) -> int:
            with checkpoint_lock:
                if queued_checkpoints:
                    return 0
            if _hard_stop():
                return 0
            reserved = 0 if _wall_drain_due() else max(
                swarm_checkpoint_floor, craftax_swarm_verification_floor(sealed_elapsed),
            )
            return max(0, int(remaining_wall()) - reserved)

        def _verify_checkpoint(record: CandidateHandoff) -> tuple[CandidateHandoff, bytes, SandboxExecutionResult]:
            checkpoint_dir = resolved_out / "public-candidates" / record.slot_tag / f"{record.attempt}-{record.policy_sha256}"
            policy = (checkpoint_dir / "policy.rs").read_bytes()
            if hashlib.sha256(policy).hexdigest() != record.policy_sha256:
                raise ValueError("Saved policy digest does not match its checkpoint")
            policy.decode("utf-8")
            assert isinstance(adapter, HarborTargetAdapter)

            def stop_admission() -> bool:
                return _hard_stop() or _wall_drain_due() or remaining_wall() < swarm_checkpoint_floor

            guard = admit_dispatch(stop_admission) if admit_dispatch is not None else nullcontext(not stop_admission())
            with guard as admitted:
                if not admitted or stop_admission():
                    reason = (
                        _short_verification_window() if remaining_wall() < swarm_checkpoint_floor
                        else "Run stopped before sealed verification"
                    )
                    result = SandboxExecutionResult(
                        SandboxStatus.TIMED_OUT, None, None, None, 0.0,
                        diagnostics=(reason,),
                        metadata={"verification_not_started": True},
                    )
                else:
                    result = adapter.verify_craftax_checkpoint(
                        bundle_dir=work_root / record.slot_tag / "bundle",
                        work_dir=checkpoint_dir / "sealed", policy=policy, remaining_wall=remaining_wall,
                        stop_event=slot_stop,
                        on_progress=lambda payload: progress.observe_evaluation(payload.get("evaluation_progress")),
                        evaluation_id=f"eval-{record.slot_tag}-{record.policy_sha256[:16]}-sealed",
                        slot_tag=record.slot_tag,
                        research=research, public_diagnostics_budget=public_diagnostics_budget,
                        minimum_wall_for_admission=swarm_checkpoint_floor,
                    )
            return record, policy, result

        def _settle_verification() -> None:
            nonlocal verification, verifying, metric_calls, disqualified_count, swarm_checkpoint_floor
            nonlocal pending_evaluations
            assert verification is not None and verifying is not None
            pending_evaluations -= 1
            try:
                record, policy, result = verification.result()
            except Exception as exc:
                emit_handoff(replace(
                    verifying, state="failed", reason=f"Sealed verifier error: {type(exc).__name__}",
                ))
                return
            finally:
                verification = None
                verifying = None
            if result.metadata.get("verification_not_started"):
                emit_handoff(replace(
                    record, state="skipped", reason=next(iter(result.diagnostics), "Verification did not start"),
                ))
                return
            metric_calls += 1
            if result.status is not SandboxStatus.COMPLETED or result.score is None:
                detail = next(iter(result.diagnostics), "Sealed verification failed")
                emit_handoff(replace(record, state="failed", reason=detail))
                return
            swarm_checkpoint_floor = max(swarm_checkpoint_floor, craftax_swarm_verification_floor(
                result.metadata.get("sealed_wall_seconds", result.wall_seconds)
            ))
            score = result.score
            metrics = {primary_sensor: score, "reward": score, "latency_ms": result.wall_seconds * 1000}
            sensor_reason = check_sensor_constraints(metrics, sensor_constraints)
            record = replace(record, state="verified", sealed_score=score, reason=sensor_reason)
            emit_handoff(record)
            if sensor_reason is not None:
                disqualified_count += 1
                return
            cand_id = record.policy_sha256[:16]
            candidate = {**initial_map, "submission/policy.rs": policy.decode("utf-8")}
            candidates_by_id[cand_id], metrics_by_id[cand_id] = candidate, metrics
            _record_verified(
                tag=record.slot_tag, step_num=steps_completed, cand_id=cand_id,
                candidate=candidate, metrics=metrics, score=score, handoff=record,
            )

        pool = ThreadPoolExecutor(max_workers=max_pool)
        consecutive_lane_failures = 0
        try:
            _execute_dispatch_intents(pool, initial_intents, stagger=True)

            while in_flight or verification is not None or queued_checkpoints:
                if _wall_drain_due() and not _hard_stop() and m_state.phase in {SwarmPhase.RUNNING, SwarmPhase.PAUSED}:
                    _announce_wall_drain()
                    _apply(SwarmInput(SwarmInputKind.REQUEST_STOP, reason=WALL_DRAIN_REASON))
                    stop_reason = WALL_DRAIN_REASON
                if verifier_pool is None:
                    done = _slot_wait.wait_for_slots(in_flight, should_stop=_hard_stop)
                else:
                    no_evals_left = evaluation_capacity() == 0
                    verifier_can_reserve = evaluation_capacity(pending_evaluations) != 0
                    if (
                        verification is None
                        and (no_evals_left or verifier_can_reserve)
                        and (_wall_drain_due() or not _pause_requested())
                    ):
                        with checkpoint_lock:
                            verifying = queued_checkpoints.pop(0) if queued_checkpoints else None
                        if verifying is not None:
                            if _hard_stop() or remaining_wall() < swarm_checkpoint_floor or no_evals_left:
                                reason = "Evaluation limit reached" if no_evals_left else _short_verification_window()
                                emit_handoff(replace(
                                    verifying, state="skipped", reason=reason,
                                ))
                                verifying = None
                            else:
                                verifying = replace(verifying, state="verifying")
                                emit_handoff(verifying)
                                verification = verifier_pool.submit(_verify_checkpoint, verifying)
                                pending_evaluations += 1
                    futures = [*in_flight, *([verification] if verification is not None else [])]
                    if not futures:
                        _wait_if_paused()
                    done, _ = wait(futures, timeout=_slot_wait.SLOT_POLL_SECONDS, return_when=FIRST_COMPLETED)
                    if verification is not None and verification in done:
                        done.remove(verification)
                        _settle_verification()
                    if not done and not _hard_stop():
                        continue
                if not done:
                    _abandon_slots([(in_flight_slots.pop(f), in_flight.pop(f)[1], f) for f in list(in_flight)], pool)
                    break
                for fut in done:
                    lane_id, step_num = in_flight.pop(fut)
                    pending_evaluations -= 1
                    lane_slot = in_flight_slots.pop(fut, None)
                    try:
                        slot, cand_map, res, pre_disq = fut.result()
                    except Exception as error:
                        # One lane's crash settles that lane as failed; the other lanes continue.
                        consecutive_lane_failures += 1
                        failed_tag = lane_slot.tag if lane_slot is not None else f"lane-{lane_id}"
                        progress.pop(failed_tag)
                        _emit("lane_failed", {
                            "lane_id": lane_id, "tag": failed_tag, "step": step_num,
                            "error_type": type(error).__name__, "error": str(error)[:500],
                            "consecutive": consecutive_lane_failures,
                        })
                        if (
                            consecutive_lane_failures >= LANE_FAILURE_STOP_THRESHOLD * max_pool
                            and m_state.phase in {SwarmPhase.RUNNING, SwarmPhase.PAUSED}
                        ):
                            stop_reason = "lane_failures"
                            _apply(SwarmInput(SwarmInputKind.REQUEST_STOP, reason=stop_reason))
                        _execute_dispatch_intents(pool, _apply(SwarmInput(
                            SwarmInputKind.SLOT_SETTLED, lane_id=lane_id, score=None,
                            tag=failed_tag, promoted=False,
                        )))
                        continue
                    if res.metadata.get("wall_reserve_exhausted"):
                        # Same disposition as the wave loop: no outcome, stop to keep the
                        # verification reserve, and settle the lane so the machine stays conserved.
                        reserve_exhausted = True
                        progress.pop(slot.tag)
                        if m_state.phase in {SwarmPhase.RUNNING, SwarmPhase.PAUSED}:
                            stop_reason = _check_stop_reason() or "verification_time_reserved"
                            _apply(SwarmInput(SwarmInputKind.REQUEST_STOP, reason=stop_reason))
                        _apply(SwarmInput(
                            SwarmInputKind.SLOT_SETTLED, lane_id=lane_id, score=None,
                            tag=slot.tag, promoted=False,
                        ))
                        continue
                    if res.status in {TargetEvalStatus.FAILED, TargetEvalStatus.TIMED_OUT}:
                        consecutive_lane_failures += 1
                    elif res.status is TargetEvalStatus.OK:
                        consecutive_lane_failures = 0
                    prev_champ = champion_score
                    staged_events: list[tuple[str, dict[str, object]]] = []
                    pending_decisions = staged_events
                    slot_metric_before = metric_calls
                    try:
                        outcome = _settle_slot_result(slot, cand_map, res, pre_disq, step_num)
                    finally:
                        pending_decisions = None
                    evals_advanced = metric_calls > slot_metric_before
                    if slot.tag in drain_outcomes:
                        drain_outcomes[slot.tag] = _slot_wait.classify_drain_outcome(res)
                    if res.metadata.get("rate_limited"):
                        cooldowns = topo_state.meta.setdefault("model_cooldown_until", {})
                        if isinstance(cooldowns, dict):
                            cooldowns[slot.model] = time.monotonic() + 30.0
                    topo_state.outcomes.append(outcome)
                    topology.on_slot_complete(outcome, topo_state)
                    steps_completed = max(steps_completed, step_num)
                    controls: list[SwarmInput] = []
                    reason = _check_stop_reason() or ("lane_failures" if consecutive_lane_failures >= LANE_FAILURE_STOP_THRESHOLD * max_pool else None)
                    granted_ext, empty_stop = refill_tracker.record_continuous_slot(
                        res,
                        evals_advanced=evals_advanced,
                        metered_spend_unknown=metered_spend_unknown,
                        current_slot_budget=planned_slot_budget,
                        has_stop_reason=reason is not None,
                        has_eval_capacity=evaluation_capacity(pending_evaluations) != 0,
                    )
                    if empty_stop is not None:
                        reason = reason or empty_stop
                    elif granted_ext:
                        planned_slot_budget += 1
                    if reason is not None and m_state.phase in {SwarmPhase.RUNNING, SwarmPhase.PAUSED}:
                        if reason in {"lane_failures", "consecutive_empty_waves"}:
                            stop_reason = reason
                        elif reason == WALL_DRAIN_REASON:
                            _announce_wall_drain()
                        controls.append(SwarmInput(SwarmInputKind.REQUEST_STOP, reason=reason))
                    elif _pause_requested() and m_state.phase is SwarmPhase.RUNNING:
                        controls.append(SwarmInput(SwarmInputKind.REQUEST_PAUSE))

                    promoted_flag = (
                        outcome.score is not None
                        and (prev_champ is None or outcome.score != prev_champ)
                        and topo_state.champion_tag == outcome.tag
                    )
                    next_intents = _apply(
                        SwarmInput(
                            SwarmInputKind.SLOT_SETTLED,
                            lane_id=lane_id,
                            score=outcome.score,
                            tag=outcome.tag,
                            promoted=promoted_flag,
                        ),
                        before=tuple(controls),
                        events=staged_events,
                    )
                    _apply_operator_replies(step_num)
                    _execute_dispatch_intents(pool, next_intents)
                if m_state.phase is SwarmPhase.PAUSED:
                    _wait_if_paused()
                    if not _pause_requested() and not _hard_stop():
                        _execute_dispatch_intents(pool, _apply(SwarmInput(SwarmInputKind.REQUEST_RESUME)))
        except Exception as error:
            # A fatal runtime error ends the machine in FAILED so the journal has a terminal receipt.
            if m_state.phase not in {SwarmPhase.COMPLETED, SwarmPhase.CANCELLED, SwarmPhase.FAILED}:
                _apply(SwarmInput(
                    SwarmInputKind.RUNTIME_FAILED, reason=f"{type(error).__name__}: {error}"[:500],
                ))
            raise
        finally:
            _slot_wait.abandon_pool(pool)
            if verifier_pool is not None:
                if verifying is not None:
                    emit_handoff(replace(
                        verifying, state="skipped", reason="Run stopped during sealed verification",
                    ))
                with checkpoint_lock:
                    for checkpoint in queued_checkpoints:
                        emit_handoff(replace(
                            checkpoint, state="skipped", reason="Run stopped before sealed verification",
                        ))
                    queued_checkpoints.clear()
                _slot_wait.abandon_pool(verifier_pool)
            if drain_notice_ms is not None:
                _emit("drain_finished", {
                    "requested_at_ms": drain_notice_ms, "actor_outcomes": drain_outcomes,
                })
    else:
        wave_lane_failures = 0
        wave_limit = total_waves
        wave_slots_dispatched = 0
        wave_role_counts: dict[str, int] = {}
        wave_refill = SlotRefillTracker.for_wave_loop(plan.evaluations_max, max_agents=max_agents)
        wave_num = 1
        while wave_num <= wave_limit:
            _wait_if_paused()
            reason = _check_stop_reason()
            if reason is not None:
                stop_reason = reason
                break

            batch = topology.plan_step(wave_num, topo_state)
            if not batch:
                break
            available = evaluation_capacity()
            wave_cap = len(batch)
            if available is not None:
                wave_cap = min(wave_cap, available)
            if max_agents is not None:
                remaining_agents = max(0, max_agents - wave_slots_dispatched)
                if remaining_agents == 0:
                    stop_reason = "max_agents_reached"
                    break
                wave_cap = min(wave_cap, remaining_agents)
            if wave_cap < len(batch):
                batch = select_balanced_batch(batch, wave_cap, wave_role_counts)
            for slot in batch:
                wave_role_counts[slot.role] = wave_role_counts.get(slot.role, 0) + 1
            max_pool = max(1, min(len(batch), plan.evaluations_concurrent_max))
            wave_outcomes: list[AgentOutcome] = []
            wave_metric_calls_before = metric_calls
            wave_had_extendable_non_eval = False

            pool = ThreadPoolExecutor(max_workers=max_pool)
            pending = {
                pool.submit(_run_slot, slot, wave_num, lane_id): slot
                for lane_id, slot in enumerate(batch, start=1)
            }
            wave_slots_dispatched += len(pending)
            pending_evaluations = len(pending)
            try:
                while pending:
                    done = _slot_wait.wait_for_slots(pending, should_stop=_hard_stop)
                    if not done:
                        break
                    for fut in done:
                        wave_slot = pending.pop(fut)
                        pending_evaluations -= 1
                        try:
                            slot, cand_map, res, pre_disq = fut.result()
                        except Exception as error:
                            # One lane's crash fails that lane; the wave's other lanes continue.
                            wave_lane_failures += 1
                            progress.pop(wave_slot.tag)
                            _emit("lane_failed", {
                                "tag": wave_slot.tag, "step": wave_num,
                                "error_type": type(error).__name__, "error": str(error)[:500],
                                "consecutive": wave_lane_failures,
                            })
                            continue
                        wave_lane_failures = 0
                        if res.metadata.get("wall_reserve_exhausted"):
                            reserve_exhausted = True
                            progress.pop(slot.tag)
                            continue
                        slot_metric_before = metric_calls
                        outcome = _settle_slot_result(slot, cand_map, res, pre_disq, wave_num)
                        if is_extendable_non_eval_slot(
                            res,
                            evals_advanced=(metric_calls > slot_metric_before),
                            metered_spend_unknown=metered_spend_unknown,
                        ):
                            wave_had_extendable_non_eval = True
                        wave_outcomes.append(outcome)
                        topo_state.outcomes.append(outcome)
            finally:
                _slot_wait.abandon_pool(pool)
            if pending:
                _abandon_slots([(slot, wave_num, fut) for fut, slot in pending.items()], pool)
                break

            if reserve_exhausted:
                stop_reason = _check_stop_reason() or "verification_time_reserved"
                break
            if wave_lane_failures >= LANE_FAILURE_STOP_THRESHOLD * max_pool:
                stop_reason = "lane_failures"
                break
            topology.on_step_complete(wave_num, wave_outcomes, topo_state)
            steps_completed = wave_num
            if _reached_target(champion_score):
                stop_reason = "target_score"
                break
            if plan.evaluations_max is not None and metric_calls >= plan.evaluations_max:
                stop_reason = "evaluations_max"
                break
            end_reason = _check_stop_reason()
            if end_reason is not None:
                stop_reason = end_reason
                break
            granted_ext, empty_stop = wave_refill.record_wave(
                wave_evals_advanced=(metric_calls > wave_metric_calls_before),
                wave_had_extendable_non_eval=wave_had_extendable_non_eval,
                dispatched_slots_total=wave_slots_dispatched,
                has_stop_reason=False,
                has_eval_capacity=(plan.evaluations_max is not None and metric_calls < plan.evaluations_max),
            )
            if empty_stop is not None:
                stop_reason = empty_stop
                break
            if max_agents is not None and wave_slots_dispatched >= max_agents:
                stop_reason = "max_agents_reached"
                break
            if granted_ext:
                wave_limit += 1
            wave_num += 1

    with handoff_lock:
        accepting_handoffs = False

    interim_champion_id = champion_id
    champion_id, champion_map, champion_score, fell_back, frontier, feasible_non_seed = select_plan_champion(
        plan, champion_id, champion_map, champion_score, feasible_ids=feasible_ids,
        critic_accepted=critic_accepted, candidates_by_id=candidates_by_id, metrics_by_id=metrics_by_id,
        initial_map=initial_map, seed_policy_id=seed_policy_id, seed_score=seed_score,
        disqualified_count=disqualified_count, write_mask_refusals=write_mask_refusals,
    )
    if champion_id != interim_champion_id and champion_score is not None:
        _emit_measurements("promotion", f"selection:{champion_id}", metrics_by_id[champion_id])

    heldout_score: Optional[float] = None
    seed_heldout_score: Optional[float] = None
    heldout_status: Optional[HeldoutStatus] = None
    heldout_error: Optional[dict[str, object]] = None
    if isinstance(adapter, CallbackTargetAdapter) and adapter.heldout:
        heldout_eval = evaluate_heldout_splits(
            seed_map=initial_map,
            champion_map=champion_map,
            heldout=adapter.heldout,
            score_row=lambda cand, row: adapter.evaluate_split(cand, (row,)),
        )
        heldout_score = heldout_eval.heldout_score
        seed_heldout_score = heldout_eval.seed_heldout_score
        heldout_status = heldout_eval.status
        heldout_error = heldout_eval.error
    close_fn = getattr(adapter, "close", None)
    try:
        cleanup_confirmed = not callable(close_fn) or _slot_wait.bounded_close(
            close_fn, timeout_seconds=_slot_wait.ADAPTER_CLOSE_TIMEOUT_SECONDS, label=resolved_run_id[:12]
        )
    except SandboxCleanupError as exc:  # unconfirmed removal is recorded, not a lost result
        cleanup_confirmed = False
        if run_log is not None:
            run_log.phase("cleanup", f"sandbox removal unconfirmed: {exc}")
    if stop_event is not None and stop_event.is_set():
        stop_reason = _external_stop_reason()
    if launch_failure is not None and stop_reason != "cancelled":
        raise RuntimeError(launch_failure)
    if not is_loopback and isinstance(adapter, HarborTargetAdapter) and topo_state.outcomes:
        failures = {TargetEvalStatus.FAILED.value, TargetEvalStatus.TIMED_OUT.value}
        if not slot_stop.is_set() and stop_reason not in {"cancelled", "verification_time_reserved", WALL_DRAIN_REASON} and not (swarm_verification and feasible_non_seed) and all(outcome.status in failures for outcome in topo_state.outcomes):
            last = topo_state.outcomes[-1]
            raise RuntimeError(
                f"Every Harbor worker failed for run {resolved_run_id}. "
                f"Last slot {last.tag} used {last.model} and ended {last.status}: {last.summary or 'see agent log'}"
            )

    write_plan_research_log(
        resolved_out, plan=plan, resolved_run_id=resolved_run_id, target_name=adapter.name, topology_spec=topo_prov.spec_id,
        seed_policy_id=seed_policy_id, seed_score=seed_score, outcomes=topo_state.outcomes,
        champion_id=champion_id, champion_score=champion_score, stop_reason=stop_reason, steps_completed=steps_completed,
        heldout_status=heldout_status, heldout_error=heldout_error, ar_semantics_version=ar_semantics_version,
    )

    llm_micros, sb_micros = llm_micros + abandoned_spend.llm_micros, sb_micros + abandoned_spend.sb_micros
    if abandoned_spend.llm_micros > 0:
        saw_llm_spend = True
    tokens_acc += abandoned_spend.tokens
    for _ab_row in abandoned_spend.by_model.values():
        input_tokens_acc += int(_ab_row.get("input_tokens") or 0)
        cached_tokens_acc += int(_ab_row.get("cached_tokens") or 0)
        output_tokens_acc += int(_ab_row.get("output_tokens") or 0)
    saw_spend, saw_tokens = saw_spend or abandoned_spend.saw_spend, saw_tokens or abandoned_spend.saw_tokens
    abandoned_partial = (
        unavailable_u64(_slot_wait.ABANDONED_SPEND_REASON) if abandoned_spend.unmeasured else None
    )
    metered_spend_unknown = metered_spend_unknown or abandoned_spend.unmeasured
    spend_micros = measured_spend_micros()
    # Unknown USD charge never mutates or erases measured raw token usage telemetry.
    spend_partial = abandoned_partial or (
        unavailable_u64(SPEND_UNKNOWN_REASON) if metered_spend_unknown else None
    )
    spent_measured = spend_partial or (
        known_u64(spend_micros or 0)
        if spend_micros is not None or is_loopback
        else unavailable_u64("provider_usage_unreported")
    )
    tokens_measured = abandoned_partial or (
        known_u64(tokens_acc) if saw_tokens else unavailable_u64("tokens_unreported_in_verifier_or_loopback")
    )
    receipt = publish_plan_result(
        plan=plan, resolved_out=resolved_out, resolved_run_id=resolved_run_id, topology_name=topology.name,
        topology_spec=topo_prov.spec_id, ar_semantics_version=ar_semantics_version, stop_reason=stop_reason, run_log=run_log, research=research,
        emit=_emit, write_live_visuals=_write_live_visuals, latest_evaluation=progress.latest_evaluation,
        temper_snapshot=temper_snapshot_holder[0], cleanup_confirmed=cleanup_confirmed, target_identity=target_identity,
        champion_id=champion_id, champion_map=champion_map, champion_score=champion_score, seed_was_str=seed_was_str,
        seed_score=seed_score, heldout_score=heldout_score, seed_heldout_score=seed_heldout_score, val_scores=val_scores,
        heldout_status=heldout_status, heldout_error=heldout_error,
        spent_measured=spent_measured, tokens_measured=tokens_measured, steps_completed=steps_completed,
        metric_calls=metric_calls, frontier=frontier, metrics_by_id=metrics_by_id, candidates_by_id=candidates_by_id,
        fell_back=fell_back, disqualified_count=disqualified_count, write_mask_refusals=write_mask_refusals,
        saw_tokens=saw_tokens, input_tokens_acc=input_tokens_acc, cached_tokens_acc=cached_tokens_acc,
        output_tokens_acc=output_tokens_acc, tokens_acc=tokens_acc, metered_spend_unknown=metered_spend_unknown,
        llm_micros=llm_micros, sb_micros=sb_micros, measured_spend_usd=measured_spend_usd, model_usage=_public_model_usage,
    )
    return receipt, tuple(collected_events)


run_plan_autoresearch.__doc__ = _run_plan_autoresearch.__doc__
run_plan_autoresearch.__wrapped__ = _run_plan_autoresearch  # type: ignore[attr-defined]
