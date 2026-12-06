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
    Domicile,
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
class ModelCandidate:
    """Catalog entry used by ``RunPlanner`` to intersect routing, domicile, and role tiers."""

    model_id: str
    provider: str
    domicile: Domicile
    tier: str  # "fast" | "balanced" | "strong"
    relative_cost: float


DEFAULT_MODEL_CATALOG: tuple[ModelCandidate, ...] = (
    ModelCandidate("morph/morph-dsv41flash", "morph", Domicile.US_ONLY, "fast", 0.12),
    ModelCandidate("morph/morph-kimik31", "morph", Domicile.US_ONLY, "balanced", 0.60),
    ModelCandidate("morph/morph-glm53-744b", "morph", Domicile.US_ONLY, "strong", 0.50),
    ModelCandidate("anthropic/claude-haiku-4", "anthropic", Domicile.US_ONLY, "fast", 0.80),
    ModelCandidate("anthropic/claude-sonnet-4", "anthropic", Domicile.US_ONLY, "strong", 3.00),
    ModelCandidate("google/gemini-2.5-flash", "google", Domicile.US_ONLY, "fast", 0.30),
    ModelCandidate("google/gemini-2.5-pro", "google", Domicile.US_ONLY, "strong", 1.25),
    ModelCandidate("openrouter/deepseek-v3", "openrouter", Domicile.UNRESTRICTED, "balanced", 0.27),
    ModelCandidate("openrouter/qwen3-235b", "openrouter", Domicile.US_OR_EUROPE, "strong", 0.90),
    ModelCandidate("openai/gpt-5-mini", "openai", Domicile.US_ONLY, "fast", 0.25),
    ModelCandidate("openai/gpt-5", "openai", Domicile.US_ONLY, "strong", 1.25),
    ModelCandidate("synth/inkling-2-mini", "synth", Domicile.US_ONLY, "balanced", 0.25),
    ModelCandidate("synth/inkling-2-mini-dedicated", "synth", Domicile.US_ONLY, "strong", 0.50),
    ModelCandidate("shoal/inkling-2-mini", "shoal", Domicile.US_ONLY, "balanced", 0.25),
    ModelCandidate("shoal/inkling-2-mini-dedicated", "shoal", Domicile.US_ONLY, "strong", 0.50),
)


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

    def to_body_dict(self) -> dict[str, object]:
        return {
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
        source_path=override.source_path or base.source_path,
    )
