"""Declarative 6-pillar ``RunRequest`` (`synth.run.request.v2`) ontology."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from decimal import Decimal
import math
from pathlib import Path
from types import MappingProxyType
from typing import Optional

from .enums import (
    RUN_REQUEST_SCHEMA_V2,
    AggregationMode,
    ApprovalGate,
    Comparator,
    Domicile,
    ExecutionMode,
    ExploreBias,
    GuidancePriority,
    IsolationFloor,
    MetricDirection,
    MetricSource,
    MissingPolicy,
    NetworkPolicy,
    OptimizerType,
    Posture,
    QuestionMode,
    QuestionTimeoutAction,
    ReportingLevel,
    ResolutionSource,
    ScoringMode,
    SteeringDelivery,
    TargetKind,
)
from .errors import Money, RequestRefusalError
from .model_routes import ModelRouteSpec
from .pillars_core import (
    AllowOnly,
    CandidateConstraints,
    Constraints,
    Exclude,
    FormatConstraints,
    Limits,
    ObjectiveMetric,
    Objectives,
    ResourceLimits,
    RoutingConstraints,
    SandboxConstraints,
    Scoring,
    SensorConstraint,
    WriteMask,
    _clean_str_tuple,
)
from .skills import SkillBundle
from .targets import CallbackTarget, TargetSpec, WorkspaceTarget, normalize_target_spec

__all__ = [
    "Affordances",
    "AggregationMode",
    "AllowOnly",
    "ApprovalGate",
    "CallbackTarget",
    "CandidateConstraints",
    "Communication",
    "Comparator",
    "ComputeAffordances",
    "Constraints",
    "ContextAffordances",
    "Domicile",
    "Exclude",
    "ExecutionMode",
    "ExecutionOverride",
    "ExploreBias",
    "FormatConstraints",
    "Guidance",
    "GuidancePriority",
    "IsolationFloor",
    "Limits",
    "LineageAffordances",
    "MetricDirection",
    "MetricSource",
    "MissingPolicy",
    "NetworkPolicy",
    "ObjectiveMetric",
    "Objectives",
    "OptimizerType",
    "Posture",
    "Preferences",
    "QuestionMode",
    "QuestionTimeoutAction",
    "RUN_REQUEST_SCHEMA_V2",
    "ReportingLevel",
    "ResolutionSource",
    "ResourceGrant",
    "ResourceLimits",
    "RiskTolerance",
    "RoutingConstraints",
    "RunRequest",
    "SandboxConstraints",
    "SandboxPlacementOverride",
    "Scoring",
    "ScoringMode",
    "SensorConstraint",
    "SkillAffordances",
    "SteeringDelivery",
    "TargetKind",
    "TargetSpec",
    "ToolAffordances",
    "Tradeoffs",
    "WorkspaceTarget",
    "WriteMask",
    "normalize_target_spec",
]


@dataclass(frozen=True, slots=True)
class Tradeoffs:
    reward: float = 0.50
    cost: float = 0.25
    time: float = 0.25

    def __post_init__(self) -> None:
        for attr in ("reward", "cost", "time"):
            val = getattr(self, attr)
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(float(val))
                or float(val) < 0.0
            ):
                raise RequestRefusalError(
                    f"preferences.tradeoffs.{attr} must be finite >= 0",
                    field=f"preferences.tradeoffs.{attr}",
                )
            object.__setattr__(self, attr, float(val))
        if self.reward + self.cost + self.time <= 0.0:
            raise RequestRefusalError(
                "preferences.tradeoffs sum must be > 0", field="preferences.tradeoffs"
            )

    def normalized(self) -> Tradeoffs:
        total = self.reward + self.cost + self.time
        return Tradeoffs(
            reward=round(self.reward / total, 6),
            cost=round(self.cost / total, 6),
            time=round(self.time / total, 6),
        )

    @classmethod
    def for_posture(cls, posture: Posture) -> Tradeoffs:
        if posture is Posture.FAST:
            return cls(reward=0.25, cost=0.15, time=0.60)
        if posture is Posture.FRUGAL:
            return cls(reward=0.30, cost=0.55, time=0.15)
        if posture is Posture.MAX_REWARD:
            return cls(reward=0.75, cost=0.10, time=0.15)
        return cls(reward=0.50, cost=0.25, time=0.25)


@dataclass(frozen=True, slots=True)
class RiskTolerance:
    risk_aversion_lambda: Optional[float] = None
    commit_confidence: Optional[float] = None
    commit_delta_min: Optional[float] = None

    def __post_init__(self) -> None:
        if self.risk_aversion_lambda is not None:
            if (
                isinstance(self.risk_aversion_lambda, bool)
                or not isinstance(self.risk_aversion_lambda, (int, float))
                or float(self.risk_aversion_lambda) < 0.0
            ):
                raise RequestRefusalError(
                    "preferences.risk_tolerance.risk_aversion_lambda must be >= 0",
                    field="preferences.risk_tolerance.risk_aversion_lambda",
                )
            object.__setattr__(self, "risk_aversion_lambda", float(self.risk_aversion_lambda))
        if self.commit_confidence is not None:
            if (
                isinstance(self.commit_confidence, bool)
                or not isinstance(self.commit_confidence, (int, float))
                or not (0.0 < float(self.commit_confidence) <= 1.0)
            ):
                raise RequestRefusalError(
                    "preferences.risk_tolerance.commit_confidence must be in (0.0, 1.0]",
                    field="preferences.risk_tolerance.commit_confidence",
                )
            object.__setattr__(self, "commit_confidence", float(self.commit_confidence))
        if self.commit_delta_min is not None:
            if (
                isinstance(self.commit_delta_min, bool)
                or not isinstance(self.commit_delta_min, (int, float))
                or float(self.commit_delta_min) < 0.0
            ):
                raise RequestRefusalError(
                    "preferences.risk_tolerance.commit_delta_min must be >= 0",
                    field="preferences.risk_tolerance.commit_delta_min",
                )
            object.__setattr__(self, "commit_delta_min", float(self.commit_delta_min))


@dataclass(frozen=True, slots=True)
class Guidance:
    id: str
    text: str
    priority: GuidancePriority = GuidancePriority.SHOULD

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise RequestRefusalError(
                "preferences.guidance.id must be non-empty", field="preferences.guidance.id"
            )
        if not isinstance(self.text, str) or not self.text.strip():
            raise RequestRefusalError(
                "preferences.guidance.text must be non-empty", field="preferences.guidance.text"
            )
        if str(self.priority).strip().lower() == "must":
            raise RequestRefusalError(
                "preferences.guidance.priority cannot be 'must'; declare hard invariants under [constraints]",
                code="must_guidance_belongs_in_constraints",
                field="preferences.guidance.priority",
            )
        object.__setattr__(self, "priority", GuidancePriority(self.priority))


@dataclass(frozen=True, slots=True)
class Preferences:
    posture: Optional[Posture] = None
    explore_bias: Optional[ExploreBias] = None
    marginal_usd_per_point_max: str | Decimal | Money | int | None = None
    tradeoffs: Optional[Tradeoffs] = None
    risk_tolerance: Optional[RiskTolerance] = None
    guidance: Optional[tuple[Guidance, ...]] = None

    def __post_init__(self) -> None:
        if self.posture is not None:
            object.__setattr__(self, "posture", Posture(self.posture))
        if self.explore_bias is not None:
            object.__setattr__(self, "explore_bias", ExploreBias(self.explore_bias))
        if self.marginal_usd_per_point_max is not None:
            parsed = Money.parse(
                self.marginal_usd_per_point_max,
                field="preferences.marginal_usd_per_point_max",
                allow_zero=False,
            )
            object.__setattr__(self, "marginal_usd_per_point_max", parsed.amount)
        if self.guidance is not None:
            tup = tuple(self.guidance)
            ids = [g.id for g in tup]
            if len(set(ids)) != len(ids):
                raise RequestRefusalError(
                    "preferences.guidance has duplicate id", field="preferences.guidance"
                )
            object.__setattr__(self, "guidance", tup)


@dataclass(frozen=True, slots=True)
class ResourceGrant:
    plugin: str
    selection: Mapping[str, object] = field(default_factory=dict)
    evaluation_templates: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.plugin, str) or not self.plugin.strip():
            raise RequestRefusalError(
                "affordances.compute.resources.plugin must be non-empty",
                field="affordances.compute.resources",
            )
        object.__setattr__(self, "selection", MappingProxyType(dict(self.selection)))
        object.__setattr__(
            self,
            "evaluation_templates",
            _clean_str_tuple(
                self.evaluation_templates, "affordances.compute.resources.evaluation_templates"
            ),
        )


@dataclass(frozen=True, slots=True)
class ComputeAffordances:
    sandbox_backends: Optional[tuple[str, ...]] = None
    allow_gpu: Optional[bool] = None
    resources: Optional[tuple[ResourceGrant, ...]] = None

    def __post_init__(self) -> None:
        if self.sandbox_backends is not None:
            cleaned = tuple(
                s.lower()
                for s in _clean_str_tuple(
                    self.sandbox_backends, "affordances.compute.sandbox_backends", non_empty=True
                )
            )
            object.__setattr__(self, "sandbox_backends", cleaned)
        if self.resources is not None:
            object.__setattr__(self, "resources", tuple(self.resources))


@dataclass(frozen=True, slots=True)
class ContextAffordances:
    files: Optional[tuple[str, ...]] = None
    bytes_max: Optional[int] = None
    allow_search: Optional[bool] = None

    def __post_init__(self) -> None:
        if self.files is not None:
            object.__setattr__(
                self, "files", _clean_str_tuple(self.files, "affordances.context.files")
            )
        if self.bytes_max is not None and (type(self.bytes_max) is not int or self.bytes_max < 1):
            raise RequestRefusalError(
                "affordances.context.bytes_max must be an int >= 1",
                field="affordances.context.bytes_max",
            )


@dataclass(frozen=True, slots=True)
class SkillAffordances:
    paths: Optional[tuple[str, ...]] = None
    bundles: Optional[tuple[SkillBundle, ...]] = None
    bytes_max: Optional[int] = None
    allow_scripts: Optional[bool] = None

    def __post_init__(self) -> None:
        if self.paths is not None:
            object.__setattr__(
                self, "paths", _clean_str_tuple(self.paths, "affordances.skills.paths")
            )
        if self.bundles is not None:
            object.__setattr__(self, "bundles", tuple(self.bundles))
        if self.bytes_max is not None and (type(self.bytes_max) is not int or self.bytes_max < 1):
            raise RequestRefusalError(
                "affordances.skills.bytes_max must be an int >= 1",
                field="affordances.skills.bytes_max",
            )


@dataclass(frozen=True, slots=True)
class ToolAffordances:
    allow_web_search: Optional[bool] = None
    allow_shell_in_sandbox: Optional[bool] = None
    allow_index_search: Optional[bool] = None
    # Index Deep opt-in (SYN-6222): the per-search maximum charge in USD; absent = Deep off.
    index_deep_max_charge_usd: Optional[str] = None
    mcp_servers: Optional[tuple[str, ...]] = None

    def __post_init__(self) -> None:
        if self.mcp_servers is not None:
            object.__setattr__(
                self, "mcp_servers", _clean_str_tuple(self.mcp_servers, "affordances.tools.mcp_servers")
            )


@dataclass(frozen=True, slots=True)
class LineageAffordances:
    continue_from: Optional[str] = None
    allow_checkpoint_fork: Optional[bool] = None


@dataclass(frozen=True, slots=True)
class Affordances:
    target: object | None = None
    compute: Optional[ComputeAffordances] = None
    context: Optional[ContextAffordances] = None
    skills: Optional[SkillAffordances] = None
    tools: Optional[ToolAffordances] = None
    lineage: Optional[LineageAffordances] = None

    def __post_init__(self) -> None:
        if self.target is not None:
            normalize_target_spec(self.target)


@dataclass(frozen=True, slots=True)
class Communication:
    question_mode: Optional[QuestionMode] = None
    questions_max: Optional[int] = None
    question_timeout_seconds: Optional[int] = None
    on_question_timeout: Optional[QuestionTimeoutAction] = None
    allow_steering: Optional[bool] = None
    steering_delivery: Optional[SteeringDelivery] = None
    require_approval_for: Optional[tuple[ApprovalGate, ...]] = None
    reporting_level: Optional[ReportingLevel] = None
    include_research_log: Optional[bool] = None

    def __post_init__(self) -> None:
        if self.question_mode is not None:
            object.__setattr__(self, "question_mode", QuestionMode(self.question_mode))
        if self.on_question_timeout is not None:
            object.__setattr__(
                self, "on_question_timeout", QuestionTimeoutAction(self.on_question_timeout)
            )
        if self.steering_delivery is not None:
            object.__setattr__(self, "steering_delivery", SteeringDelivery(self.steering_delivery))
        if self.reporting_level is not None:
            object.__setattr__(self, "reporting_level", ReportingLevel(self.reporting_level))
        if self.require_approval_for is not None:
            object.__setattr__(
                self,
                "require_approval_for",
                tuple(ApprovalGate(g) for g in self.require_approval_for),
            )
        if self.questions_max is not None and (
            type(self.questions_max) is not int or self.questions_max < 0
        ):
            raise RequestRefusalError(
                "communication.questions_max must be an int >= 0",
                field="communication.questions_max",
            )
        if self.question_timeout_seconds is not None and (
            type(self.question_timeout_seconds) is not int or self.question_timeout_seconds < 1
        ):
            raise RequestRefusalError(
                "communication.question_timeout_seconds must be >= 1",
                field="communication.question_timeout_seconds",
            )


@dataclass(frozen=True, slots=True)
class SandboxPlacementOverride:
    topology: Optional[str] = None
    lease_scope: Optional[str] = None
    batch_size: Optional[int] = None
    cpus: Optional[float] = None
    memory_mb: Optional[int] = None


@dataclass(frozen=True, slots=True)
class ExecutionOverride:
    optimizer_type: Optional[OptimizerType] = None
    engine_family: Optional[str] = None
    algorithm: Optional[str] = None
    topology: Optional[str] = None
    workers: Optional[int] = None
    agent_timeout_seconds: Optional[int] = None
    model_pool: Optional[tuple[str, ...]] = None
    reasoning_effort: Optional[str] = None
    sandbox_placement: Optional[SandboxPlacementOverride] = None
    allow_topology_skill_override: bool = False
    controller_options: Optional[Mapping[str, object]] = None
    # Pinned candidate-executor and verifier routes (SYN-6472).
    executor_route: Optional[ModelRouteSpec] = None
    verifier_route: Optional[ModelRouteSpec] = None
    require_separate_verifier: Optional[bool] = None

    def __post_init__(self) -> None:
        if self.executor_route is not None:
            self.executor_route.validate(field="execution_override.executor_route")
        if self.verifier_route is not None:
            self.verifier_route.validate(field="execution_override.verifier_route")
        resolved_opt: Optional[OptimizerType] = None
        if self.optimizer_type is not None:
            if isinstance(self.optimizer_type, OptimizerType):
                resolved_opt = self.optimizer_type
            elif isinstance(self.optimizer_type, str):
                try:
                    resolved_opt = OptimizerType(self.optimizer_type.strip().lower())
                except ValueError as exc:
                    raise RequestRefusalError(
                        f"execution_override.optimizer_type must be one of {[m.value for m in OptimizerType]}, got {self.optimizer_type!r}",
                        code="invalid_field",
                        field="execution_override.optimizer_type",
                    ) from exc
            else:
                raise RequestRefusalError(
                    f"execution_override.optimizer_type must be OptimizerType or string, got {type(self.optimizer_type).__name__}",
                    code="invalid_field",
                    field="execution_override.optimizer_type",
                )
        resolved_fam: Optional[OptimizerType] = None
        if self.engine_family is not None:
            if isinstance(self.engine_family, OptimizerType):
                resolved_fam = self.engine_family
            elif isinstance(self.engine_family, str):
                try:
                    resolved_fam = OptimizerType(self.engine_family.strip().lower())
                except ValueError as exc:
                    raise RequestRefusalError(
                        f"execution_override.engine_family must be one of {[m.value for m in OptimizerType]}, got {self.engine_family!r}",
                        code="invalid_field",
                        field="execution_override.engine_family",
                    ) from exc
            else:
                raise RequestRefusalError(
                    f"execution_override.engine_family must be string, got {type(self.engine_family).__name__}",
                    code="invalid_field",
                    field="execution_override.engine_family",
                )
        if resolved_opt is not None and resolved_fam is not None and resolved_opt is not resolved_fam:
            raise RequestRefusalError(
                f"execution_override.optimizer_type ({resolved_opt.value!r}) conflicts with execution_override.engine_family ({resolved_fam.value!r})",
                code="conflicting_constraints",
                field="execution_override.optimizer_type",
            )
        final_opt = resolved_opt or resolved_fam
        if final_opt is not None:
            object.__setattr__(self, "optimizer_type", final_opt)
            object.__setattr__(self, "engine_family", final_opt.value)
        if self.model_pool is not None:
            object.__setattr__(
                self,
                "model_pool",
                _clean_str_tuple(self.model_pool, "execution_override.model_pool", non_empty=True),
            )
        if self.controller_options is not None:
            max_agents = self.controller_options.get("max_agents")
            if "max_agents" in self.controller_options and (type(max_agents) is not int or max_agents < 1):
                raise RequestRefusalError(
                    "execution_override.controller_options.max_agents must be a positive integer",
                    code="invalid_field", field="execution_override.controller_options.max_agents",
                )
            from ..autoresearch.topologies.lane_diversity import parse_lane_diversity_config
            from ..proposer_guidance import normalize_proposer_guidance

            try:
                parse_lane_diversity_config(self.controller_options)
            except ValueError as exc:
                raise RequestRefusalError(
                    str(exc),
                    code="invalid_field",
                    field="execution_override.controller_options",
                ) from exc
            cleaned_opts = dict(self.controller_options)
            if cleaned_opts.get("proposer_guidance") is not None:
                pg_spec = normalize_proposer_guidance(
                    cleaned_opts["proposer_guidance"],
                    field="execution_override.controller_options.proposer_guidance",
                )
                assert pg_spec is not None
                cleaned_opts["proposer_guidance"] = pg_spec.to_dict()
            object.__setattr__(
                self, "controller_options", MappingProxyType(cleaned_opts)
            )


@dataclass(frozen=True, slots=True)
class RunRequest:
    """Canonical caller-owned optimization & swarm contract (`synth.run.request.v2`)."""

    schema_version: str = RUN_REQUEST_SCHEMA_V2
    execution_mode: ExecutionMode = ExecutionMode.LIVE
    operation_id: Optional[str] = None
    random_seed: Optional[int] = None
    labels: Optional[Mapping[str, str]] = None
    objectives: Optional[Objectives] = None
    constraints: Optional[Constraints] = None
    limits: Optional[Limits] = None
    preferences: Optional[Preferences] = None
    affordances: Optional[Affordances] = None
    communication: Optional[Communication] = None
    execution_override: Optional[ExecutionOverride] = None
    proposer_guidance: Optional[object] = None
    # Explicit opt-in to experimental release algorithms (AR-SINGLE, AR-SWARM in 0.3.0).
    experimental: bool = False
    source_path: Optional[Path] = None
    target: object | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.schema_version != RUN_REQUEST_SCHEMA_V2:
            raise RequestRefusalError(
                f"Unsupported RunRequest schema_version {self.schema_version!r}; expected {RUN_REQUEST_SCHEMA_V2!r}",
                code="unsupported_schema_version",
                field="schema_version",
            )
        object.__setattr__(self, "execution_mode", ExecutionMode(self.execution_mode))
        if type(self.experimental) is not bool:
            raise RequestRefusalError("experimental must be a boolean", field="experimental")
        if self.random_seed is not None and (
            type(self.random_seed) is not int or self.random_seed < 0
        ):
            raise RequestRefusalError("random_seed must be an int >= 0", field="random_seed")
        if self.labels is not None:
            clean_labels: dict[str, str] = {}
            for k, v in self.labels.items():
                if not isinstance(k, str) or not k.strip() or not isinstance(v, str):
                    raise RequestRefusalError(
                        "labels must map non-empty string keys to string values", field="labels"
                    )
                if k.strip().lower().startswith("hillclimb."):
                    raise RequestRefusalError(
                        f"Label key {k!r} uses reserved 'hillclimb.*' control namespace; declare typed fields instead",
                        code="reserved_label_namespace",
                        field=f"labels.{k}",
                    )
                clean_labels[k.strip()] = v
            object.__setattr__(self, "labels", MappingProxyType(clean_labels))
        if self.target is not None:
            if self.affordances is None:
                object.__setattr__(self, "affordances", Affordances(target=self.target))
            elif self.affordances.target is None:
                object.__setattr__(
                    self, "affordances", replace(self.affordances, target=self.target)
                )
            elif self.affordances.target != self.target:
                raise RequestRefusalError(
                    "Conflicting target passed via both top-level target= and affordances.target",
                    code="conflicting_target",
                    field="affordances.target",
                )
        elif self.affordances is not None and self.affordances.target is not None:
            object.__setattr__(self, "target", self.affordances.target)
        from ..proposer_guidance import normalize_proposer_guidance, resolve_proposer_guidance_conflict

        norm_pg = normalize_proposer_guidance(self.proposer_guidance, field="proposer_guidance")
        object.__setattr__(self, "proposer_guidance", norm_pg)
        ctrl_pg = (
            self.execution_override.controller_options.get("proposer_guidance")
            if self.execution_override is not None
            and self.execution_override.controller_options is not None
            else None
        )
        if norm_pg is not None and ctrl_pg is not None:
            resolve_proposer_guidance_conflict(
                norm_pg,
                ctrl_pg,
                top_field="proposer_guidance",
                nested_field="execution_override.controller_options.proposer_guidance",
            )

    @property
    def target_obj(self) -> object | None:
        return self.affordances.target if self.affordances is not None else None
