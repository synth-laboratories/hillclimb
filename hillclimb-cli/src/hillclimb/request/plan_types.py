"""Immutable ``ResolvedRunPlan`` (`synth.run.resolved-plan.v2`), catalog types, and request merger."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Optional

from ..autoresearch.sandboxes.placement import SandboxPlacement
from ..config_toml.write_mask import WriteMaskConfig
from .pillars import (
    AllowOnly,
    Constraints,
    Exclude,
    ExecutionMode,
    ExploreBias,
    Guidance,
    IsolationFloor,
    NetworkPolicy,
    Objectives,
    OptimizerType,
    Posture,
    QuestionMode,
    QuestionTimeoutAction,
    ReportingLevel,
    ResolutionSource,
    RunRequest,
    SteeringDelivery,
    TargetSpec,
    Tradeoffs,
)
from .model_routes import RunModelRoutes
from .planner_model_catalog import DEFAULT_MODEL_CATALOG, ModelCandidate
from .skills import SkillBundle

__all__ = [
    "DEFAULT_MODEL_CATALOG",
    "DEFAULT_SANDBOX_BACKENDS",
    "ModelCandidate",
    "RESOLVED_PLAN_SCHEMA_V2",
    "ResolvedRunPlan",
    "RoleModelRoster",
    "merge_run_requests",
]

RESOLVED_PLAN_SCHEMA_V2 = "synth.run.resolved-plan.v2"
DEFAULT_SANDBOX_BACKENDS: tuple[str, ...] = ("modal", "daytona", "e2b", "boat", "docker")


@dataclass(frozen=True, slots=True)
class RoleModelRoster:
    """Tiered model selection assigned by ``RunPlanner`` across swarm agent roles."""

    explorer_fast: str
    author_balanced: str
    synthesizer_strong: str
    verifier_judge: str
    model_pool: tuple[str, ...]
    reasoning_effort: str

    def to_dict(self) -> dict[str, object]:
        return {
            "explorer_fast": self.explorer_fast,
            "author_balanced": self.author_balanced,
            "synthesizer_strong": self.synthesizer_strong,
            "verifier_judge": self.verifier_judge,
            "model_pool": list(self.model_pool),
            "reasoning_effort": self.reasoning_effort,
        }


@dataclass(frozen=True, slots=True)
class ResolvedRunPlan:
    """Immutable Stage A admission plan (`synth.run.resolved-plan.v2`) with per-field attribution."""

    schema_version: str
    plan_digest_sha256: str
    request_digest_sha256: str
    execution_mode: ExecutionMode
    optimizer_type: OptimizerType
    engine_family: str
    algorithm: str
    algorithm_version: Optional[str]
    topology: Optional[str]
    topology_spec_id: Optional[str]
    is_pinned_override: bool
    random_seed: int
    target: Optional[TargetSpec]
    target_obj: object | None
    continue_from: Optional[str]
    workers: int
    planned_waves: int
    slot_timeout_seconds: int
    role_models: RoleModelRoster
    sandbox_backend: str
    sandbox_placement: SandboxPlacement
    cost_usd_max: str
    cost_usd_max_micros: int
    llm_cost_usd_max_micros: Optional[int]
    sandbox_cost_usd_max_micros: Optional[int]
    wall_time_seconds_max: int
    pause_retention_seconds_max: int
    tokens_max: Optional[int]
    evaluations_max: Optional[int]
    target_score: Optional[float]
    plateau_seconds_max: int
    stop_on_root_verified: bool
    requests_per_minute_max: int
    tokens_per_minute_max: int
    evaluations_concurrent_max: int
    retries_429_max: int
    posture: Posture
    explore_bias: ExploreBias
    tradeoffs: Tradeoffs
    objectives: Objectives
    constraints: Constraints
    write_mask: WriteMaskConfig
    isolation: IsolationFloor
    network: NetworkPolicy
    verifier_phase_gate: bool
    allow_shell_in_sandbox: bool
    allow_web_search: bool
    allow_index_search: bool
    # Index Deep per-search maximum charge (USD micros); 0 = Deep not granted (SYN-6222).
    index_deep_max_charge_usd_micros: int
    allow_skill_scripts: bool
    question_mode: QuestionMode
    questions_max: int
    question_timeout_seconds: int
    on_question_timeout: QuestionTimeoutAction
    allow_steering: bool
    steering_delivery: SteeringDelivery
    reporting_level: ReportingLevel
    include_research_log: bool
    skills: tuple[SkillBundle, ...]
    guidance: tuple[Guidance, ...]
    field_sources: Mapping[str, ResolutionSource]
    rationale: str
    request: RunRequest
    # Proposer/executor/verifier routes (SYN-6472). Digest-covered only when the request pins one.
    model_routes: RunModelRoutes
    # Canonical AR semantics version stamp (`ar-v1`, `ar-v2-lane-anchored`) for autoresearch runs.
    ar_semantics_version: Optional[str] = None
    # Typed per-request GEPA proposer guidance and its canonical SHA-256 digest (omitted when None).
    proposer_guidance: Optional[object] = None
    proposer_guidance_sha256: Optional[str] = None

    def to_body_dict(self) -> dict[str, object]:
        body: dict[str, object] = {
            "schema_version": self.schema_version,
            "request_digest_sha256": self.request_digest_sha256,
            "execution_mode": self.execution_mode.value,
            "optimizer_type": self.optimizer_type.value,
            "engine_family": self.engine_family,
            "algorithm": self.algorithm,
            "algorithm_version": self.algorithm_version,
            "topology": self.topology,
            "topology_spec_id": self.topology_spec_id,
            "is_pinned_override": self.is_pinned_override,
            "random_seed": self.random_seed,
            "target": {
                "kind": self.target.kind.value,
                "workspace": self.target.workspace,
                "base_url": self.target.base_url,
                "suite": self.target.suite,
                "timeout_seconds": self.target.timeout_seconds,
                # Present only when pinned so unpinned plan digests are unchanged.
                **(
                    {"pins": self.target.pins.to_dict()}
                    if self.target.pins is not None and not self.target.pins.is_empty
                    else {}
                ),
            }
            if self.target is not None
            else None,
            "continue_from": self.continue_from,
            "schedule": {
                "workers": self.workers,
                "planned_waves": self.planned_waves,
                "slot_timeout_seconds": self.slot_timeout_seconds,
            },
            "role_models": self.role_models.to_dict(),
            "sandbox": {
                "backend": self.sandbox_backend,
                "placement": self.sandbox_placement.to_dict(),
                "isolation": self.isolation.value,
                "network": self.network.value,
                "verifier_phase_gate": self.verifier_phase_gate,
            },
            "limits": {
                "cost_usd_max": self.cost_usd_max,
                "cost_usd_max_micros": self.cost_usd_max_micros,
                "llm_cost_usd_max_micros": self.llm_cost_usd_max_micros,
                "sandbox_cost_usd_max_micros": self.sandbox_cost_usd_max_micros,
                "wall_time_seconds_max": self.wall_time_seconds_max,
                "pause_retention_seconds_max": self.pause_retention_seconds_max,
                "tokens_max": self.tokens_max,
                "evaluations_max": self.evaluations_max,
                "target_score": self.target_score,
                "plateau_seconds_max": self.plateau_seconds_max,
                "stop_on_root_verified": self.stop_on_root_verified,
                "requests_per_minute_max": self.requests_per_minute_max,
                "tokens_per_minute_max": self.tokens_per_minute_max,
                "evaluations_concurrent_max": self.evaluations_concurrent_max,
                "retries_429_max": self.retries_429_max,
            },
            "preferences": {
                "posture": self.posture.value,
                "explore_bias": self.explore_bias.value,
                "tradeoffs": {
                    "reward": self.tradeoffs.reward,
                    "cost": self.tradeoffs.cost,
                    "time": self.tradeoffs.time,
                },
                "guidance_ids": [g.id for g in self.guidance],
            },
            "affordances": {
                "allow_shell_in_sandbox": self.allow_shell_in_sandbox,
                "allow_web_search": self.allow_web_search,
                "allow_index_search": self.allow_index_search,
                "index_deep_max_charge_usd_micros": self.index_deep_max_charge_usd_micros,
                "allow_skill_scripts": self.allow_skill_scripts,
                "skills_pinned": [s.to_dict(include_content=False) for s in self.skills],
            },
            "communication": {
                "question_mode": self.question_mode.value,
                "questions_max": self.questions_max,
                "question_timeout_seconds": self.question_timeout_seconds,
                "on_question_timeout": self.on_question_timeout.value,
                "allow_steering": self.allow_steering,
                "steering_delivery": self.steering_delivery.value,
                "reporting_level": self.reporting_level.value,
                "include_research_log": self.include_research_log,
            },
            "field_sources": {k: v.value for k, v in sorted(self.field_sources.items())},
            "rationale": self.rationale,
        }
        if self.model_routes.is_request_pinned:
            body["model_routes"] = self.model_routes.to_dict()
        if self.ar_semantics_version is not None:
            body["ar_semantics_version"] = self.ar_semantics_version
        if self.proposer_guidance is not None:
            from ..proposer_guidance import normalize_proposer_guidance

            pg_spec = normalize_proposer_guidance(self.proposer_guidance)
            if pg_spec is not None:
                body["proposer_guidance"] = pg_spec.to_dict()
                body["proposer_guidance_sha256"] = self.proposer_guidance_sha256 or pg_spec.sha256()
        return body

    def model_routes_dict(self) -> dict[str, object]:
        """Every run's routes, pinned or derived; receipts and events carry this."""
        return self.model_routes.to_dict()

    def to_dict(self) -> dict[str, object]:
        body = self.to_body_dict()
        body["plan_digest_sha256"] = self.plan_digest_sha256
        return body


def _merge_dataclass(base_obj: object | None, over_obj: object | None) -> object | None:
    if over_obj is None:
        return base_obj
    if base_obj is None:
        return over_obj
    updates: dict[str, object] = {}
    for slot in getattr(type(over_obj), "__slots__", ()):
        over_val = getattr(over_obj, slot)
        base_val = getattr(base_obj, slot)
        if over_val is not None:
            if hasattr(type(over_val), "__slots__") and not isinstance(
                over_val, (AllowOnly, Exclude, TargetSpec, SkillBundle)
            ):
                updates[slot] = _merge_dataclass(base_val, over_val)
            else:
                updates[slot] = over_val
    return replace(base_obj, **updates)  # type: ignore[type-var]


def merge_run_requests(base: RunRequest, override: RunRequest) -> RunRequest:
    """Merge call-site ``override`` onto ``base`` profile/TOML (Layer 4 over Layer 3)."""
    merged_aff = _merge_dataclass(base.affordances, override.affordances)
    merged_labels: Optional[dict[str, str]] = None
    if base.labels or override.labels:
        merged_labels = {**(base.labels or {}), **(override.labels or {})}
    return RunRequest(
        schema_version=override.schema_version,
        execution_mode=override.execution_mode
        if override.execution_mode is not ExecutionMode.LIVE
        else base.execution_mode,
        operation_id=override.operation_id or base.operation_id,
        random_seed=override.random_seed if override.random_seed is not None else base.random_seed,
        labels=merged_labels,
        objectives=_merge_dataclass(base.objectives, override.objectives),  # type: ignore[arg-type]
        constraints=_merge_dataclass(base.constraints, override.constraints),  # type: ignore[arg-type]
        limits=_merge_dataclass(base.limits, override.limits),  # type: ignore[arg-type]
        preferences=_merge_dataclass(base.preferences, override.preferences),  # type: ignore[arg-type]
        affordances=merged_aff,  # type: ignore[arg-type]
        communication=_merge_dataclass(base.communication, override.communication),  # type: ignore[arg-type]
        execution_override=_merge_dataclass(base.execution_override, override.execution_override),  # type: ignore[arg-type]
        proposer_guidance=(
            override.proposer_guidance
            if override.proposer_guidance is not None
            else base.proposer_guidance
        ),
        source_path=override.source_path or base.source_path,
    )
