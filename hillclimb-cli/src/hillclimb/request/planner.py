"""Stage A Admission ``RunPlanner`` (`hc.plan`) engine, topology, and schedule selector."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
from types import MappingProxyType
from typing import Optional

from ..autoresearch.sandboxes.placement import SandboxPlacement
from ..autoresearch.topologies import TOPOLOGIES, get_topology
from ..launcher import (
    ALGORITHM_CHOICES, GEPA_RELEASE, RELEASE_BUILD, OptimizerType, ReleaseAlgorithmRefusal,
    algorithm_version, canonical_algorithm, optimizer_type_for, require_shipped_algorithm,
    require_temper_backend,
)
from ..program import Program
from .errors import Money, RequestRefusalError
from .parse import run_request_from_mapping, run_request_to_dict
from .pillars import (
    Affordances,
    Communication,
    Constraints,
    ExecutionMode,
    ExecutionOverride,
    IsolationFloor,
    Limits,
    Posture,
    Preferences,
    QuestionMode,
    QuestionTimeoutAction,
    ReportingLevel,
    ResolutionSource,
    RunRequest,
    SteeringDelivery,
    TargetKind,
)
from .plan_types import (
    DEFAULT_MODEL_CATALOG,
    DEFAULT_SANDBOX_BACKENDS,
    RESOLVED_PLAN_SCHEMA_V2,
    ModelCandidate,
    ResolvedRunPlan,
    RoleModelRoster,
    merge_run_requests,
)
from .model_routes import ModelRoute, RunModelRoutes, model_route_from_id, require_separation
from .planner_preflight import run_admission_preflight
from .skills import SkillBundle, SkillNamespace, resolve_skill_catalog

__all__ = [
    "DEFAULT_MODEL_CATALOG",
    "DEFAULT_SANDBOX_BACKENDS",
    "ModelCandidate",
    "RESOLVED_PLAN_SCHEMA_V2",
    "ResolvedRunPlan",
    "RoleModelRoster",
    "merge_run_requests",
    "plan",
    "plan_run",
]


# Shortest useful wave; bounds planned waves so limits, not wave counts, end runs.
_MIN_WAVE_SECONDS = 60


def _sha256_canonical(doc: Mapping[str, object]) -> str:
    raw = json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def plan_run(
    request: RunRequest,
    *,
    overrides: RunRequest | Mapping[str, object] | None = None,
    program: Optional[Program] = None,
    available_models: Optional[Sequence[ModelCandidate]] = None,
    available_sandboxes: Optional[Sequence[str]] = None,
    topology_skills: Sequence[SkillBundle] = (),
    base_dir: Optional[Path] = None,
    interactive_tty: bool = False,
    org_cost_tranche_usd_max: str | Decimal | Money | None = "50.00",
) -> ResolvedRunPlan:
    """Run deterministic `$0` Stage A preflight and execution planning (`hc.plan`)."""
    if overrides is not None:
        over_req = (
            run_request_from_mapping(overrides) if isinstance(overrides, Mapping) else overrides
        )
        eff_req = merge_run_requests(request, over_req)
    else:
        eff_req = request

    pre = run_admission_preflight(
        eff_req,
        program=program,
        available_models=available_models,
        available_sandboxes=available_sandboxes,
        topology_skills=topology_skills,
        base_dir=base_dir,
        org_cost_tranche_usd_max=org_cost_tranche_usd_max,
    )
    sources = pre.sources
    aff = eff_req.affordances or Affordances()
    lim = eff_req.limits or Limits()
    con = eff_req.constraints or Constraints()
    pref = eff_req.preferences or Preferences()
    com = eff_req.communication or Communication()
    ov = eff_req.execution_override

    budget_usd = pre.cost_money.usd_micros / 1_000_000.0
    is_open_code = (
        pre.target_spec is not None
        and pre.target_spec.kind in (TargetKind.HARBOR, TargetKind.WORKSPACE)
    ) or pre.allow_shell

    if ov and (ov.algorithm or ov.topology or ov.optimizer_type or ov.engine_family):
        ov_opt_type = ov.optimizer_type
        if ov.topology:
            if ov_opt_type is OptimizerType.SPECIALTY:
                raise RequestRefusalError(
                    f"execution_override.topology ({ov.topology!r}) cannot be combined with optimizer_type='specialty'",
                    code="conflicting_constraints",
                    field="execution_override.topology",
                )
            try:
                topo_inst = get_topology(ov.topology)
            except ValueError as exc:
                raise RequestRefusalError(
                    str(exc),
                    code="unknown_topology",
                    field="execution_override.topology",
                ) from exc
            topology: Optional[str] = topo_inst.name
            topology_spec: Optional[str] = topo_inst.provenance().spec_id
            optimizer_type = ov_opt_type or OptimizerType.AUTORESEARCH
            algorithm = (ov.algorithm or (
                "autoresearch" if topology == "single" else "autoresearch-swarms"
            )).strip().lower()
            if algorithm in ALGORITHM_CHOICES and optimizer_type_for(algorithm) is not optimizer_type:
                raise RequestRefusalError(
                    f"execution_override.algorithm ({algorithm!r}) conflicts with optimizer_type={optimizer_type.value!r}",
                    code="conflicting_constraints",
                    field="execution_override.algorithm",
                )
            engine_family = optimizer_type.value
            sources["topology"] = ResolutionSource.EXECUTION_OVERRIDE
            sources["algorithm"] = ResolutionSource.EXECUTION_OVERRIDE
            sources["optimizer_type"] = ResolutionSource.EXECUTION_OVERRIDE
            sources["engine_family"] = ResolutionSource.EXECUTION_OVERRIDE
        else:
            algo_clean = (
                ov.algorithm.strip().lower()
                if ov.algorithm
                else ("autoresearch-swarms" if ov_opt_type is OptimizerType.AUTORESEARCH else "gepa")
            )
            inferred_opt = (
                optimizer_type_for(algo_clean)
                if algo_clean in ALGORITHM_CHOICES
                else (
                    OptimizerType.AUTORESEARCH
                    if algo_clean in ("autoresearch", "ar-single", "autoresearch-swarms", "ar-swarm")
                    else None
                )
            )
            if ov_opt_type is not None and inferred_opt is not None and ov_opt_type is not inferred_opt:
                raise RequestRefusalError(
                    f"execution_override.algorithm ({algo_clean!r}) requires optimizer_type={inferred_opt.value!r}, not {ov_opt_type.value!r}",
                    code="conflicting_constraints",
                    field="execution_override.algorithm",
                )
            optimizer_type = ov_opt_type or inferred_opt or OptimizerType.SPECIALTY
            engine_family = optimizer_type.value
            if optimizer_type is OptimizerType.AUTORESEARCH:
                topo_name = (
                    "single" if algo_clean in ("autoresearch", "ar-single") else "agy-inspired"
                )
                topo_inst = get_topology(topo_name)
                topology = topo_inst.name
                topology_spec = topo_inst.provenance().spec_id
                algorithm = "autoresearch" if topology == "single" else "autoresearch-swarms"
            else:
                algorithm = algo_clean
                topology = None
                topology_spec = None
            sources["algorithm"] = ResolutionSource.EXECUTION_OVERRIDE
            sources["optimizer_type"] = ResolutionSource.EXECUTION_OVERRIDE
            sources["engine_family"] = ResolutionSource.EXECUTION_OVERRIDE
    elif program is not None and program.pipeline is not None:
        optimizer_type = OptimizerType.SPECIALTY
        engine_family = optimizer_type.value
        algorithm = "mapo"
        topology = None
        topology_spec = None
        sources["optimizer_type"] = ResolutionSource.PROGRAM_DERIVED
        sources["engine_family"] = ResolutionSource.PROGRAM_DERIVED
        sources["algorithm"] = ResolutionSource.PROGRAM_DERIVED
    elif not is_open_code or GEPA_RELEASE or (RELEASE_BUILD and not eff_req.experimental):
        # Release builds plan the supported algorithm unless the caller opted into experimental AR.
        optimizer_type = OptimizerType.SPECIALTY
        engine_family = optimizer_type.value
        algorithm = "mipro" if (not RELEASE_BUILD and pre.posture is Posture.MAX_REWARD and budget_usd >= 5.0) else "gepa"
        topology = None
        topology_spec = None
        sources["optimizer_type"] = ResolutionSource.PLANNER_SELECTED
        sources["engine_family"] = ResolutionSource.PLANNER_SELECTED
        sources["algorithm"] = ResolutionSource.PLANNER_SELECTED
    else:
        optimizer_type = OptimizerType.AUTORESEARCH
        engine_family = optimizer_type.value
        if (
            eff_req.execution_mode is ExecutionMode.LIVE and budget_usd < 0.50
        ) or pre.wall_seconds < 240:
            chosen_topo = "single"
        elif pre.posture is Posture.FAST or pre.tradeoffs.time >= 0.50:
            chosen_topo = "parallel-relay"
        elif (pre.posture is Posture.MAX_REWARD or pre.tradeoffs.reward >= 0.70) and budget_usd >= 8.00:
            chosen_topo = "tournament-synth" if budget_usd >= 15.00 else "islands"
        else:
            chosen_topo = "agy-inspired"
        if RELEASE_BUILD and chosen_topo not in ("single", "agy-inspired"):
            # Release AR runs only on the Temper machine (AR-SINGLE or agy-inspired AR-SWARM).
            chosen_topo = "agy-inspired"
        topo_inst = get_topology(chosen_topo if chosen_topo in TOPOLOGIES else "agy-inspired")
        topology = topo_inst.name
        topology_spec = topo_inst.provenance().spec_id
        algorithm = "autoresearch" if topology == "single" else "autoresearch-swarms"
        sources["optimizer_type"] = ResolutionSource.PLANNER_SELECTED
        sources["engine_family"] = ResolutionSource.PLANNER_SELECTED
        sources["algorithm"] = ResolutionSource.PLANNER_SELECTED
        sources["topology"] = ResolutionSource.PLANNER_SELECTED

    try:
        require_shipped_algorithm(algorithm, experimental=eff_req.experimental)
        if engine_family == "autoresearch":
            require_temper_backend(algorithm, topology)
    except ReleaseAlgorithmRefusal as refusal:
        field_name = {
            "experimental_opt_in_required": "experimental",
            "topology_not_temper_backed": "execution_override.topology",
        }.get(refusal.code, "execution_override.algorithm")
        raise RequestRefusalError(str(refusal), code=refusal.code, field=field_name) from refusal

    sensor_p95_ms: Optional[int] = None
    if program is not None:
        primary_sensor = next((s for s in program.sensors if s.id == pre.resolved_primary), None)
        if primary_sensor is not None and primary_sensor.latency_p95_ms is not None:
            sensor_p95_ms = primary_sensor.latency_p95_ms

    if ov and ov.agent_timeout_seconds is not None:
        slot_timeout = ov.agent_timeout_seconds
        sources["schedule.slot_timeout_seconds"] = ResolutionSource.EXECUTION_OVERRIDE
    elif sensor_p95_ms is not None:
        eval_sec = max(5, math.ceil(sensor_p95_ms / 1000.0))
        slot_timeout = min(pre.wall_seconds, max(60, eval_sec * 8 + 60))
        sources["schedule.slot_timeout_seconds"] = ResolutionSource.PROGRAM_DERIVED
    elif topology == "single":
        slot_timeout = max(
            60,
            min(3300, pre.wall_seconds - 60 if pre.wall_seconds > 120 else pre.wall_seconds),
        )
        sources["schedule.slot_timeout_seconds"] = ResolutionSource.PLANNER_SELECTED
    elif pre.wall_seconds <= 600:
        slot_timeout = min(pre.wall_seconds, 210)
        sources["schedule.slot_timeout_seconds"] = ResolutionSource.PLANNER_SELECTED
    elif pre.wall_seconds <= 1500:
        slot_timeout = 360 if pre.tradeoffs.time >= 0.50 else 420
        sources["schedule.slot_timeout_seconds"] = ResolutionSource.PLANNER_SELECTED
    else:
        slot_timeout = 450 if pre.tradeoffs.time >= 0.50 else 600
        sources["schedule.slot_timeout_seconds"] = ResolutionSource.PLANNER_SELECTED

    if ov and ov.workers is not None:
        workers = ov.workers
        sources["schedule.workers"] = ResolutionSource.EXECUTION_OVERRIDE
    elif engine_family == "specialty":
        workers = min(pre.evals_concurrent, 8)
        sources["schedule.workers"] = ResolutionSource.PLANNER_SELECTED
    elif topology == "single":
        workers = 1
        sources["schedule.workers"] = ResolutionSource.PLANNER_SELECTED
    else:
        effective_budget = budget_usd if eff_req.execution_mode is ExecutionMode.LIVE else 2.0
        if effective_budget < 1.50:
            base_w = 3
        elif effective_budget < 4.00:
            base_w = 4
        elif effective_budget < 8.00:
            base_w = 6
        elif effective_budget < 15.00:
            base_w = 10
        else:
            base_w = 12
        if pre.tradeoffs.time >= 0.50:
            base_w += 2
        elif pre.tradeoffs.cost >= 0.50:
            base_w = max(2, base_w - 2)
        if pre.sandbox_backend == "boat":
            base_w = min(base_w, 4)
        elif pre.sandbox_backend == "docker" and eff_req.execution_mode is ExecutionMode.LIVE:
            base_w = min(base_w, 3)
        workers = max(1, min(pre.evals_concurrent, base_w))
        sources["schedule.workers"] = ResolutionSource.PLANNER_SELECTED

    if pre.target_spec and pre.target_spec.seed_harness and (
        engine_family != "specialty"
        or eff_req.execution_mode is ExecutionMode.SYNTHETIC
    ):
        raise RequestRefusalError(
            "affordances.target.seed_harness requires a daemon-backed specialty container target",
            field="affordances.target.seed_harness",
        )

    if topology == "single":
        # Waves are only a loose upper bound; wall time, spend and plateau end the run.
        # Sizing waves by the slot *timeout* starved runs (2400s / 930s = 2 waves).
        planned_waves = max(1, pre.wall_seconds // _MIN_WAVE_SECONDS)
        sources["schedule.planned_waves"] = ResolutionSource.PLANNER_SELECTED
    else:
        wall_waves = max(1, int((pre.wall_seconds - 20) // _MIN_WAVE_SECONDS))
        eff_b = budget_usd if eff_req.execution_mode is ExecutionMode.LIVE else 2.0
        cost_waves = max(1, int(eff_b // max(0.05, workers * 0.03)))
        planned_waves = max(1, min(wall_waves, max(2, cost_waves)))
        sources["schedule.planned_waves"] = ResolutionSource.PLANNER_SELECTED

    fast_cands = [c.model_id for c in pre.surviving_models if c.tier == "fast"] or [
        pre.surviving_models[0].model_id
    ]
    bal_cands = [c.model_id for c in pre.surviving_models if c.tier == "balanced"] or fast_cands
    strong_cands = [c.model_id for c in pre.surviving_models if c.tier == "strong"] or bal_cands

    if ov and ov.model_pool:
        pool = ov.model_pool
        effort = ov.reasoning_effort or "medium"
        roster = RoleModelRoster(
            explorer_fast=pool[0],
            author_balanced=pool[min(1, len(pool) - 1)],
            synthesizer_strong=pool[-1],
            verifier_judge=pool[-1],
            model_pool=pool,
            reasoning_effort=effort,
        )
        sources["role_models"] = ResolutionSource.EXECUTION_OVERRIDE
    else:
        frugal_mode = (
            eff_req.execution_mode is ExecutionMode.LIVE and budget_usd < 0.60
        ) or pre.posture is Posture.FRUGAL
        explorer_m = fast_cands[0]
        author_m = fast_cands[0] if frugal_mode else bal_cands[0]
        synth_m = bal_cands[0] if frugal_mode else strong_cands[0]
        judge_m = author_m if frugal_mode else strong_cands[0]
        pool = tuple(dict.fromkeys((explorer_m, author_m, synth_m)))
        effort = (
            ov.reasoning_effort
            if (ov and ov.reasoning_effort)
            else (
                "low"
                if pre.posture is Posture.FAST
                else ("high" if pre.posture is Posture.MAX_REWARD else "medium")
            )
        )
        roster = RoleModelRoster(
            explorer_fast=explorer_m,
            author_balanced=author_m,
            synthesizer_strong=synth_m,
            verifier_judge=judge_m,
            model_pool=pool,
            reasoning_effort=effort,
        )
        sources["role_models"] = ResolutionSource.PLANNER_SELECTED

    model_routes = _resolve_model_routes(
        roster,
        ov,
        catalog=tuple(available_models) if available_models is not None else DEFAULT_MODEL_CATALOG,
    )
    if model_routes.verifier_pinned:
        roster = replace(roster, verifier_judge=model_routes.verifier.route_id)
    if model_routes.is_request_pinned:
        sources["model_routes"] = ResolutionSource.EXECUTION_OVERRIDE

    if ov and ov.sandbox_placement is not None:
        sp_ov = ov.sandbox_placement
        sp_topo = (sp_ov.topology or "isolated").lower()
        sp_batch = (
            sp_ov.batch_size
            if sp_ov.batch_size is not None
            else (1 if sp_topo == "isolated" else min(workers, 4))
        )
        sp_scope = (sp_ov.lease_scope or ("worker" if sp_topo == "isolated" else "run")).lower()
        placement = SandboxPlacement(
            topology=sp_topo,
            lease_scope=sp_scope,
            batch_size=1 if sp_topo == "isolated" else sp_batch,
            cpus=sp_ov.cpus if sp_ov.cpus is not None else 4.0,
            memory_mb=sp_ov.memory_mb if sp_ov.memory_mb is not None else 8192,
        )
        placement.validate()
        sources["sandbox.placement"] = ResolutionSource.EXECUTION_OVERRIDE
    elif (
        pre.isolation is IsolationFloor.SHARED_PERMITTED
        and (pre.posture is Posture.FRUGAL or pre.tradeoffs.cost >= 0.45)
        and workers > 1
    ):
        batch_sz = min(workers, 4)
        placement = SandboxPlacement(
            topology="batch",
            lease_scope="run",
            batch_size=batch_sz,
            cpus=min(16.0, max(4.0, 2.0 * batch_sz)),
            memory_mb=min(32768, max(8192, 4096 * batch_sz)),
        )
        placement.validate()
        sources["sandbox.placement"] = ResolutionSource.PLANNER_SELECTED
    else:
        placement = SandboxPlacement(
            topology="isolated", lease_scope="worker", batch_size=1, cpus=4.0, memory_mb=8192
        )
        placement.validate()
        sources["sandbox.placement"] = ResolutionSource.PLANNER_SELECTED

    default_qmode = QuestionMode.ASK_NONBLOCKING if interactive_tty else QuestionMode.AUTONOMOUS
    q_mode = com.question_mode if com.question_mode is not None else default_qmode
    sources["communication.question_mode"] = (
        ResolutionSource.CALLER_EXPLICIT
        if com.question_mode is not None
        else ResolutionSource.SCHEMA_DEFAULT
    )
    q_max = (
        com.questions_max
        if com.questions_max is not None
        else (0 if q_mode is QuestionMode.AUTONOMOUS else 3)
    )
    q_timeout = com.question_timeout_seconds if com.question_timeout_seconds is not None else 600
    on_q_timeout = (
        com.on_question_timeout
        if com.on_question_timeout is not None
        else QuestionTimeoutAction.PROCEED_WITH_ASSUMPTION
    )
    allow_steering = com.allow_steering if com.allow_steering is not None else True
    steering_deliv = (
        com.steering_delivery if com.steering_delivery is not None else SteeringDelivery.NEXT_BOUNDARY
    )
    reporting = com.reporting_level if com.reporting_level is not None else ReportingLevel.MILESTONES
    research_log = com.include_research_log if com.include_research_log is not None else True

    random_seed = eff_req.random_seed if eff_req.random_seed is not None else 0
    sources["random_seed"] = (
        ResolutionSource.CALLER_EXPLICIT
        if eff_req.random_seed is not None
        else ResolutionSource.SCHEMA_DEFAULT
    )
    llm_micros = (
        Money.parse(lim.llm_cost_usd_max).usd_micros if lim.llm_cost_usd_max is not None else None
    )
    sb_micros = (
        Money.parse(lim.sandbox_cost_usd_max).usd_micros
        if lim.sandbox_cost_usd_max is not None
        else None
    )

    final_skills = pre.resolved_skills
    if topology is not None and not topology_skills:
        topo_declared = get_topology(topology).declare_skills()
        if topo_declared:
            caller_only = tuple(
                s for s in pre.resolved_skills if s.namespace is SkillNamespace.CALLER
            )
            allow_topo_override = bool(ov and ov.allow_topology_skill_override)
            merged_skills, skill_errs = resolve_skill_catalog(
                bundles=caller_only,
                topology_skills=topo_declared,
                allow_topology_override=allow_topo_override,
                allow_scripts=pre.allow_skill_scripts,
                allow_shell_in_sandbox=pre.allow_shell,
            )
            if skill_errs:
                raise RequestRefusalError(
                    skill_errs[0].message,
                    code=skill_errs[0].code,
                    field=skill_errs[0].field,
                    violations=skill_errs,
                )
            final_skills = merged_skills

    req_digest = _sha256_canonical(run_request_to_dict(eff_req))
    rationale = (
        f"engine={engine_family}/{algorithm}"
        + (f" topology={topology}" if topology else "")
        + f" schedule={workers}w x {planned_waves} waves x {slot_timeout}s"
        + f" posture={pre.posture.value} budget=${pre.cost_money.amount}"
        + f" sandbox={pre.sandbox_backend}/{placement.topology}"
    )

    provisional = ResolvedRunPlan(
        schema_version=RESOLVED_PLAN_SCHEMA_V2,
        plan_digest_sha256="",
        request_digest_sha256=req_digest,
        execution_mode=eff_req.execution_mode,
        optimizer_type=optimizer_type,
        engine_family=engine_family,
        algorithm=algorithm,
        algorithm_version=algorithm_version(algorithm),
        topology=topology,
        topology_spec_id=topology_spec,
        is_pinned_override=ov is not None,
        random_seed=random_seed,
        target=pre.target_spec,
        target_obj=aff.target,
        continue_from=pre.continue_from,
        workers=workers,
        planned_waves=planned_waves,
        slot_timeout_seconds=slot_timeout,
        role_models=roster,
        sandbox_backend=pre.sandbox_backend,
        sandbox_placement=placement,
        cost_usd_max=pre.cost_money.amount,
        cost_usd_max_micros=pre.cost_money.usd_micros,
        llm_cost_usd_max_micros=llm_micros,
        sandbox_cost_usd_max_micros=sb_micros,
        wall_time_seconds_max=pre.wall_seconds,
        pause_retention_seconds_max=pre.pause_retention,
        tokens_max=lim.tokens_max,
        evaluations_max=lim.evaluations_max,
        target_score=lim.target_score,
        plateau_seconds_max=pre.plateau_sec,
        stop_on_root_verified=pre.stop_root,
        requests_per_minute_max=pre.rpm_max,
        tokens_per_minute_max=pre.tpm_max,
        evaluations_concurrent_max=pre.evals_concurrent,
        retries_429_max=pre.retries_429,
        posture=pre.posture,
        explore_bias=pre.explore_bias,
        tradeoffs=pre.tradeoffs,
        objectives=pre.resolved_objectives,
        constraints=con,
        write_mask=pre.resolved_wm,
        isolation=pre.isolation,
        network=pre.network,
        verifier_phase_gate=pre.verifier_gate,
        allow_shell_in_sandbox=pre.allow_shell,
        allow_web_search=pre.allow_web,
        allow_index_search=pre.allow_index,
        index_deep_max_charge_usd_micros=pre.index_deep_max_charge_usd_micros,
        allow_skill_scripts=pre.allow_skill_scripts,
        question_mode=q_mode,
        questions_max=q_max,
        question_timeout_seconds=q_timeout,
        on_question_timeout=on_q_timeout,
        allow_steering=allow_steering,
        steering_delivery=steering_deliv,
        reporting_level=reporting,
        include_research_log=research_log,
        skills=final_skills,
        guidance=pref.guidance or (),
        field_sources=MappingProxyType(sources),
        rationale=rationale,
        request=eff_req,
        model_routes=model_routes,
    )
    plan_digest = _sha256_canonical(provisional.to_body_dict())
    return replace(provisional, plan_digest_sha256=plan_digest)


plan = plan_run


def _resolve_model_routes(
    roster: RoleModelRoster,
    ov: Optional[ExecutionOverride],
    *,
    catalog: Sequence[ModelCandidate],
) -> RunModelRoutes:
    """Pin proposer, executor and verifier routes; refuse a verifier that is the executor."""
    providers = {c.model_id: c.provider for c in catalog}

    def derived(model_id: str) -> ModelRoute:
        return model_route_from_id(model_id, catalog_provider=providers.get(model_id))

    executor_spec = ov.executor_route if ov is not None else None
    verifier_spec = ov.verifier_route if ov is not None else None
    routes = RunModelRoutes(
        proposer=tuple(derived(m) for m in roster.model_pool),
        reasoning_effort=roster.reasoning_effort,
        executor=executor_spec.resolve() if executor_spec is not None else None,
        verifier=(
            verifier_spec.resolve() if verifier_spec is not None else derived(roster.verifier_judge)
        ),
        separation_required=bool(ov is not None and ov.require_separate_verifier),
        executor_pinned=executor_spec is not None,
        verifier_pinned=verifier_spec is not None,
    )
    require_separation(routes)
    return routes
