"""Uploadable `ar_single_workload_manifest.v1` schema and strict split/budget validators (Gap 2)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from .controller_target import sha256_bytes
from .pricing import FORBIDDEN_MODELS
from .source_manifest import (
    ManifestValidationError,
    PinnedFileInput,
    _canonical_json_bytes,
    _check_exact_keys,
    _require_float,
    _require_int,
    _require_nonempty_str,
    _require_sha256,
    _validate_no_local_checkout_path,
    _validate_rel_posix_path,
)

__all__ = [
    "WORKLOAD_MANIFEST_SCHEMA",
    "BaselinePolicyPin",
    "CaseGroupSpec",
    "CaseGroupsPin",
    "ComparisonRulesPin",
    "DeadlinePin",
    "EditableInputPin",
    "ModelSettingsPin",
    "ObjectiveDirection",
    "RetryPolicyPin",
    "ScorerPin",
    "SetupCostAccountingRule",
    "SpendLimitsPin",
    "WorkloadManifestV1",
]

WORKLOAD_MANIFEST_SCHEMA = "ar_single_workload_manifest.v1"


class SetupCostAccountingRule(StrEnum):
    """Explicit setup-cost attribution rule applied symmetrically to both arms."""

    INCLUDE_IN_COMPARISON = "include_setup_in_comparison"
    EXCLUDE_SHARED_WITH_RECEIPT = "exclude_shared_setup_with_receipt"
    AMORTIZE_SHARED_SETUP = "amortize_shared_setup"


class ObjectiveDirection(StrEnum):
    MAXIMIZE = "maximize"
    MINIMIZE = "minimize"


@dataclass(frozen=True, slots=True)
class BaselinePolicyPin:
    policy_id: str
    relative_path: str
    sha256: str

    def __post_init__(self) -> None:
        _require_nonempty_str(self.policy_id, field_name="baseline_policy.policy_id")
        object.__setattr__(
            self,
            "relative_path",
            _validate_rel_posix_path(self.relative_path, field_name="baseline_policy.relative_path"),
        )
        _require_sha256(self.sha256, field_name="baseline_policy.sha256")

    def to_dict(self) -> dict[str, Any]:
        return {"policy_id": self.policy_id, "relative_path": self.relative_path, "sha256": self.sha256}

    @classmethod
    def from_mapping(cls, raw: object) -> BaselinePolicyPin:
        obj = _check_exact_keys(raw, required={"policy_id", "relative_path", "sha256"}, context="baseline_policy")
        return cls(
            policy_id=str(obj["policy_id"]),
            relative_path=str(obj["relative_path"]),
            sha256=str(obj["sha256"]),
        )


@dataclass(frozen=True, slots=True)
class EditableInputPin:
    lever_id: str
    relative_path: str
    max_bytes: int
    required_markers: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_nonempty_str(self.lever_id, field_name="editable_input.lever_id")
        object.__setattr__(
            self,
            "relative_path",
            _validate_rel_posix_path(self.relative_path, field_name="editable_input.relative_path"),
        )
        _require_int(self.max_bytes, field_name="editable_input.max_bytes", minimum=1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "lever_id": self.lever_id,
            "relative_path": self.relative_path,
            "max_bytes": self.max_bytes,
            "required_markers": list(self.required_markers),
        }

    @classmethod
    def from_mapping(cls, raw: object) -> EditableInputPin:
        obj = _check_exact_keys(
            raw,
            required={"lever_id", "relative_path", "max_bytes"},
            optional={"required_markers"},
            context="editable_input",
        )
        markers = obj.get("required_markers", ())
        if not isinstance(markers, (list, tuple)) or not all(isinstance(m, str) for m in markers):
            raise ManifestValidationError("editable_input.required_markers must be a list of strings")
        return cls(
            lever_id=str(obj["lever_id"]),
            relative_path=str(obj["relative_path"]),
            max_bytes=obj["max_bytes"],
            required_markers=tuple(markers),
        )


@dataclass(frozen=True, slots=True)
class ScorerPin:
    scorer_id: str
    entrypoint: str
    sha256: str
    grader_id: str
    grader_sha256: str
    metric_name: str
    objective_direction: ObjectiveDirection
    aggregation: str
    score_min: float = 0.0
    score_max: float = 1.0

    def __post_init__(self) -> None:
        _require_nonempty_str(self.scorer_id, field_name="scorer.scorer_id")
        _validate_no_local_checkout_path(self.entrypoint, field_name="scorer.entrypoint")
        _require_sha256(self.sha256, field_name="scorer.sha256")
        _require_nonempty_str(self.grader_id, field_name="scorer.grader_id")
        _require_sha256(self.grader_sha256, field_name="scorer.grader_sha256")
        _require_nonempty_str(self.metric_name, field_name="scorer.metric_name")
        if not isinstance(self.objective_direction, ObjectiveDirection):
            object.__setattr__(self, "objective_direction", ObjectiveDirection(str(self.objective_direction)))
        if self.aggregation not in ("mean", "median", "min"):
            raise ManifestValidationError(f"unsupported scorer.aggregation {self.aggregation!r}")
        smin = _require_float(self.score_min, field_name="scorer.score_min", minimum=-1e9)
        smax = _require_float(self.score_max, field_name="scorer.score_max", minimum=smin, strict_gt=True)
        object.__setattr__(self, "score_min", smin)
        object.__setattr__(self, "score_max", smax)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scorer_id": self.scorer_id,
            "entrypoint": self.entrypoint,
            "sha256": self.sha256,
            "grader_id": self.grader_id,
            "grader_sha256": self.grader_sha256,
            "metric_name": self.metric_name,
            "objective_direction": self.objective_direction.value,
            "aggregation": self.aggregation,
            "score_min": self.score_min,
            "score_max": self.score_max,
        }

    @classmethod
    def from_mapping(cls, raw: object) -> ScorerPin:
        obj = _check_exact_keys(
            raw,
            required={
                "scorer_id",
                "entrypoint",
                "sha256",
                "grader_id",
                "grader_sha256",
                "metric_name",
                "objective_direction",
                "aggregation",
                "score_min",
                "score_max",
            },
            context="scorer",
        )
        return cls(
            scorer_id=str(obj["scorer_id"]),
            entrypoint=str(obj["entrypoint"]),
            sha256=str(obj["sha256"]),
            grader_id=str(obj["grader_id"]),
            grader_sha256=str(obj["grader_sha256"]),
            metric_name=str(obj["metric_name"]),
            objective_direction=ObjectiveDirection(str(obj["objective_direction"])),
            aggregation=str(obj["aggregation"]),
            score_min=obj["score_min"],
            score_max=obj["score_max"],
        )


@dataclass(frozen=True, slots=True)
class CaseGroupSpec:
    group_id: str
    split: str
    case_ids: tuple[str, ...]
    seeds: tuple[int, ...]
    digest_sha256: str
    sealed: bool

    def __post_init__(self) -> None:
        _require_nonempty_str(self.group_id, field_name="case_group.group_id")
        if self.split not in ("development", "selection", "heldout"):
            raise ManifestValidationError(f"invalid case_group.split {self.split!r}")
        if not self.case_ids or len(self.case_ids) != len(self.seeds):
            raise ManifestValidationError("case_ids and seeds must be non-empty and have equal length")
        if len(set(self.case_ids)) != len(self.case_ids):
            raise ManifestValidationError(f"duplicate case_ids in group {self.group_id!r}")
        if len(set(self.seeds)) != len(self.seeds):
            raise ManifestValidationError(f"duplicate seeds in group {self.group_id!r}")
        _require_sha256(self.digest_sha256, field_name="case_group.digest_sha256")
        if type(self.sealed) is not bool:
            raise ManifestValidationError("case_group.sealed must be bool")

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_id": self.group_id,
            "split": self.split,
            "case_ids": list(self.case_ids),
            "seeds": list(self.seeds),
            "digest_sha256": self.digest_sha256,
            "sealed": self.sealed,
        }

    @classmethod
    def from_mapping(cls, raw: object, *, context: str) -> CaseGroupSpec:
        obj = _check_exact_keys(
            raw,
            required={"group_id", "split", "case_ids", "seeds", "digest_sha256", "sealed"},
            context=context,
        )
        cids, seeds = obj["case_ids"], obj["seeds"]
        if not isinstance(cids, list) or not all(isinstance(x, str) and x for x in cids):
            raise ManifestValidationError(f"{context}.case_ids must be a list of strings")
        if not isinstance(seeds, list) or not all(type(x) is int for x in seeds):
            raise ManifestValidationError(f"{context}.seeds must be a list of ints")
        return cls(
            group_id=str(obj["group_id"]),
            split=str(obj["split"]),
            case_ids=tuple(cids),
            seeds=tuple(seeds),
            digest_sha256=str(obj["digest_sha256"]),
            sealed=obj["sealed"],
        )


@dataclass(frozen=True, slots=True)
class CaseGroupsPin:
    """Disjoint development, selection, and sealed held-out case groups."""

    development: CaseGroupSpec
    selection: CaseGroupSpec
    heldout: CaseGroupSpec

    def __post_init__(self) -> None:
        if self.development.split != "development" or self.development.sealed:
            raise ManifestValidationError("development group must have split='development' and sealed=False")
        if self.selection.split != "selection" or self.selection.sealed:
            raise ManifestValidationError("selection group must have split='selection' and sealed=False")
        if self.heldout.split != "heldout" or not self.heldout.sealed:
            raise ManifestValidationError("heldout group must have split='heldout' and sealed=True")
        dev_c, sel_c, hold_c = set(self.development.case_ids), set(self.selection.case_ids), set(self.heldout.case_ids)
        if (dev_c & sel_c) or (dev_c & hold_c) or (sel_c & hold_c):
            raise ManifestValidationError("development, selection, and heldout case_ids must be pairwise disjoint")
        dev_s, sel_s, hold_s = set(self.development.seeds), set(self.selection.seeds), set(self.heldout.seeds)
        if (dev_s & sel_s) or (dev_s & hold_s) or (sel_s & hold_s):
            raise ManifestValidationError("development, selection, and heldout seeds must be pairwise disjoint")

    def to_dict(self) -> dict[str, Any]:
        return {
            "development": self.development.to_dict(),
            "selection": self.selection.to_dict(),
            "heldout": self.heldout.to_dict(),
        }

    @classmethod
    def from_mapping(cls, raw: object) -> CaseGroupsPin:
        obj = _check_exact_keys(raw, required={"development", "selection", "heldout"}, context="case_groups")
        return cls(
            development=CaseGroupSpec.from_mapping(obj["development"], context="case_groups.development"),
            selection=CaseGroupSpec.from_mapping(obj["selection"], context="case_groups.selection"),
            heldout=CaseGroupSpec.from_mapping(obj["heldout"], context="case_groups.heldout"),
        )


@dataclass(frozen=True, slots=True)
class RetryPolicyPin:
    max_attempts: int
    base_delay_seconds: float
    max_delay_seconds: float
    retryable_statuses: tuple[int, ...] = (429, 502, 503, 504)

    def __post_init__(self) -> None:
        _require_int(self.max_attempts, field_name="retry_policy.max_attempts", minimum=1)
        b = _require_float(
            self.base_delay_seconds, field_name="retry_policy.base_delay_seconds", minimum=0.0, strict_gt=True
        )
        _require_float(self.max_delay_seconds, field_name="retry_policy.max_delay_seconds", minimum=b)

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_attempts": self.max_attempts,
            "base_delay_seconds": self.base_delay_seconds,
            "max_delay_seconds": self.max_delay_seconds,
            "retryable_statuses": list(self.retryable_statuses),
        }

    @classmethod
    def from_mapping(cls, raw: object) -> RetryPolicyPin:
        obj = _check_exact_keys(
            raw,
            required={"max_attempts", "base_delay_seconds", "max_delay_seconds", "retryable_statuses"},
            context="retry_policy",
        )
        statuses = obj["retryable_statuses"]
        if not isinstance(statuses, list) or not all(type(x) is int for x in statuses):
            raise ManifestValidationError("retry_policy.retryable_statuses must be a list of ints")
        return cls(
            max_attempts=obj["max_attempts"],
            base_delay_seconds=obj["base_delay_seconds"],
            max_delay_seconds=obj["max_delay_seconds"],
            retryable_statuses=tuple(statuses),
        )


@dataclass(frozen=True, slots=True)
class ModelSettingsPin:
    model: str
    route: str
    effort: str
    temperature: float
    top_p: float
    max_output_tokens: int
    seed: int
    retry_policy: RetryPolicyPin

    def __post_init__(self) -> None:
        model = _require_nonempty_str(self.model, field_name="model_settings.model")
        if any(banned in model.lower() for banned in FORBIDDEN_MODELS):
            raise ManifestValidationError(f"forbidden model in manifest: {model!r}")
        _require_nonempty_str(self.route, field_name="model_settings.route")
        _require_nonempty_str(self.effort, field_name="model_settings.effort")
        _require_float(self.temperature, field_name="model_settings.temperature", minimum=0.0)
        tp = _require_float(self.top_p, field_name="model_settings.top_p", minimum=0.0, strict_gt=True)
        if tp > 1.0:
            raise ManifestValidationError("model_settings.top_p must be <= 1.0")
        _require_int(self.max_output_tokens, field_name="model_settings.max_output_tokens", minimum=1)
        _require_int(self.seed, field_name="model_settings.seed", minimum=0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "route": self.route,
            "effort": self.effort,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_output_tokens": self.max_output_tokens,
            "seed": self.seed,
            "retry_policy": self.retry_policy.to_dict(),
        }

    @classmethod
    def from_mapping(cls, raw: object) -> ModelSettingsPin:
        obj = _check_exact_keys(
            raw,
            required={"model", "route", "effort", "temperature", "top_p", "max_output_tokens", "seed", "retry_policy"},
            context="model_settings",
        )
        return cls(
            model=str(obj["model"]),
            route=str(obj["route"]),
            effort=str(obj["effort"]),
            temperature=obj["temperature"],
            top_p=obj["top_p"],
            max_output_tokens=obj["max_output_tokens"],
            seed=obj["seed"],
            retry_policy=RetryPolicyPin.from_mapping(obj["retry_policy"]),
        )


@dataclass(frozen=True, slots=True)
class DeadlinePin:
    wall_time_seconds_max: float
    agent_timeout_seconds: int
    verifier_timeout_seconds: int
    verification_reserve_seconds: int
    plateau_seconds_max: float

    def __post_init__(self) -> None:
        _require_float(
            self.wall_time_seconds_max, field_name="deadlines.wall_time_seconds_max", minimum=0.0, strict_gt=True
        )
        _require_int(self.agent_timeout_seconds, field_name="deadlines.agent_timeout_seconds", minimum=5)
        _require_int(self.verifier_timeout_seconds, field_name="deadlines.verifier_timeout_seconds", minimum=5)
        _require_int(self.verification_reserve_seconds, field_name="deadlines.verification_reserve_seconds", minimum=0)
        _require_float(self.plateau_seconds_max, field_name="deadlines.plateau_seconds_max", minimum=0.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "wall_time_seconds_max": self.wall_time_seconds_max,
            "agent_timeout_seconds": self.agent_timeout_seconds,
            "verifier_timeout_seconds": self.verifier_timeout_seconds,
            "verification_reserve_seconds": self.verification_reserve_seconds,
            "plateau_seconds_max": self.plateau_seconds_max,
        }

    @classmethod
    def from_mapping(cls, raw: object) -> DeadlinePin:
        obj = _check_exact_keys(
            raw,
            required={
                "wall_time_seconds_max",
                "agent_timeout_seconds",
                "verifier_timeout_seconds",
                "verification_reserve_seconds",
                "plateau_seconds_max",
            },
            context="deadlines",
        )
        return cls(**obj)


@dataclass(frozen=True, slots=True)
class SpendLimitsPin:
    max_cost_usd: float
    setup_cost_accounting: SetupCostAccountingRule
    max_llm_cost_usd: float | None = None
    max_sandbox_cost_usd: float | None = None
    max_tokens: int | None = None
    max_evaluations: int | None = None

    def __post_init__(self) -> None:
        _require_float(self.max_cost_usd, field_name="spend_limits.max_cost_usd", minimum=0.0)
        if not isinstance(self.setup_cost_accounting, SetupCostAccountingRule):
            object.__setattr__(self, "setup_cost_accounting", SetupCostAccountingRule(str(self.setup_cost_accounting)))
        if self.max_llm_cost_usd is not None:
            _require_float(self.max_llm_cost_usd, field_name="spend_limits.max_llm_cost_usd", minimum=0.0)
        if self.max_sandbox_cost_usd is not None:
            _require_float(self.max_sandbox_cost_usd, field_name="spend_limits.max_sandbox_cost_usd", minimum=0.0)
        if self.max_tokens is not None:
            _require_int(self.max_tokens, field_name="spend_limits.max_tokens", minimum=1)
        if self.max_evaluations is not None:
            _require_int(self.max_evaluations, field_name="spend_limits.max_evaluations", minimum=1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_cost_usd": self.max_cost_usd,
            "setup_cost_accounting": self.setup_cost_accounting.value,
            "max_llm_cost_usd": self.max_llm_cost_usd,
            "max_sandbox_cost_usd": self.max_sandbox_cost_usd,
            "max_tokens": self.max_tokens,
            "max_evaluations": self.max_evaluations,
        }

    @classmethod
    def from_mapping(cls, raw: object) -> SpendLimitsPin:
        obj = _check_exact_keys(
            raw,
            required={"max_cost_usd", "setup_cost_accounting"},
            optional={"max_llm_cost_usd", "max_sandbox_cost_usd", "max_tokens", "max_evaluations"},
            context="spend_limits",
        )
        return cls(
            max_cost_usd=obj["max_cost_usd"],
            setup_cost_accounting=SetupCostAccountingRule(str(obj["setup_cost_accounting"])),
            max_llm_cost_usd=obj.get("max_llm_cost_usd"),
            max_sandbox_cost_usd=obj.get("max_sandbox_cost_usd"),
            max_tokens=obj.get("max_tokens"),
            max_evaluations=obj.get("max_evaluations"),
        )


@dataclass(frozen=True, slots=True)
class ComparisonRulesPin:
    primary_metric: str = "best_verified_improvement_within_budget"
    min_case_coverage: float = 1.0
    promotion_epsilon: float = 1e-9
    require_valid_baseline: bool = True
    pilot_repeat_count: int = 3
    significance_margin: float = 0.0
    bootstrap_draws: int = 1000
    bootstrap_seed: int = 17

    def __post_init__(self) -> None:
        if self.primary_metric != "best_verified_improvement_within_budget":
            raise ManifestValidationError(f"unsupported primary_metric {self.primary_metric!r}")
        cov = _require_float(
            self.min_case_coverage, field_name="comparison_rules.min_case_coverage", minimum=0.0, strict_gt=True
        )
        if cov > 1.0:
            raise ManifestValidationError("comparison_rules.min_case_coverage must be <= 1.0")
        _require_float(self.promotion_epsilon, field_name="comparison_rules.promotion_epsilon", minimum=0.0)
        if type(self.require_valid_baseline) is not bool or not self.require_valid_baseline:
            raise ManifestValidationError("comparison_rules.require_valid_baseline must be True")
        _require_int(self.pilot_repeat_count, field_name="comparison_rules.pilot_repeat_count", minimum=1)
        _require_float(self.significance_margin, field_name="comparison_rules.significance_margin", minimum=0.0)
        _require_int(self.bootstrap_draws, field_name="comparison_rules.bootstrap_draws", minimum=100)
        _require_int(self.bootstrap_seed, field_name="comparison_rules.bootstrap_seed", minimum=0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "primary_metric": self.primary_metric,
            "min_case_coverage": self.min_case_coverage,
            "promotion_epsilon": self.promotion_epsilon,
            "require_valid_baseline": self.require_valid_baseline,
            "pilot_repeat_count": self.pilot_repeat_count,
            "significance_margin": self.significance_margin,
            "bootstrap_draws": self.bootstrap_draws,
            "bootstrap_seed": self.bootstrap_seed,
        }

    @classmethod
    def from_mapping(cls, raw: object) -> ComparisonRulesPin:
        obj = _check_exact_keys(
            raw,
            required={
                "primary_metric",
                "min_case_coverage",
                "promotion_epsilon",
                "require_valid_baseline",
                "pilot_repeat_count",
                "significance_margin",
                "bootstrap_draws",
                "bootstrap_seed",
            },
            context="comparison_rules",
        )
        return cls(**obj)


@dataclass(frozen=True, slots=True)
class WorkloadManifestV1:
    """Versioned, digest-pinned uploadable workload manifest (`ar_single_workload_manifest.v1`)."""

    workload_id: str
    suite: str
    task_id: str
    baseline_policy: BaselinePolicyPin
    editable_inputs: tuple[EditableInputPin, ...]
    runtime_inputs: tuple[PinnedFileInput, ...]
    scorer: ScorerPin
    case_groups: CaseGroupsPin
    model_settings: ModelSettingsPin
    deadlines: DeadlinePin
    spend_limits: SpendLimitsPin
    comparison_rules: ComparisonRulesPin
    schema_version: str = WORKLOAD_MANIFEST_SCHEMA
    manifest_sha256: str = ""

    def __post_init__(self) -> None:
        if self.schema_version != WORKLOAD_MANIFEST_SCHEMA:
            raise ManifestValidationError(f"invalid schema_version {self.schema_version!r}")
        _require_nonempty_str(self.workload_id, field_name="workload_id")
        _require_nonempty_str(self.suite, field_name="suite")
        _require_nonempty_str(self.task_id, field_name="task_id")
        if not self.editable_inputs:
            raise ManifestValidationError("editable_inputs must be non-empty")
        computed = self.compute_digest()
        if not self.manifest_sha256:
            object.__setattr__(self, "manifest_sha256", computed)
        elif self.manifest_sha256 != computed:
            raise ManifestValidationError(
                f"WorkloadManifestV1 manifest_sha256 mismatch: {self.manifest_sha256} != {computed}"
            )

    def _unsigned_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "workload_id": self.workload_id,
            "suite": self.suite,
            "task_id": self.task_id,
            "baseline_policy": self.baseline_policy.to_dict(),
            "editable_inputs": [item.to_dict() for item in self.editable_inputs],
            "runtime_inputs": [item.to_dict() for item in self.runtime_inputs],
            "scorer": self.scorer.to_dict(),
            "case_groups": self.case_groups.to_dict(),
            "model_settings": self.model_settings.to_dict(),
            "deadlines": self.deadlines.to_dict(),
            "spend_limits": self.spend_limits.to_dict(),
            "comparison_rules": self.comparison_rules.to_dict(),
        }

    def compute_digest(self) -> str:
        return sha256_bytes(_canonical_json_bytes(self._unsigned_dict()))

    def to_dict(self) -> dict[str, Any]:
        return {**self._unsigned_dict(), "manifest_sha256": self.manifest_sha256}

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return path

    @classmethod
    def from_mapping(cls, raw: object) -> WorkloadManifestV1:
        obj = _check_exact_keys(
            raw,
            required={
                "schema_version",
                "workload_id",
                "suite",
                "task_id",
                "baseline_policy",
                "editable_inputs",
                "runtime_inputs",
                "scorer",
                "case_groups",
                "model_settings",
                "deadlines",
                "spend_limits",
                "comparison_rules",
                "manifest_sha256",
            },
            context="WorkloadManifestV1",
        )
        if not isinstance(obj["editable_inputs"], list) or not isinstance(obj["runtime_inputs"], list):
            raise ManifestValidationError("editable_inputs and runtime_inputs must be lists")
        return cls(
            schema_version=str(obj["schema_version"]),
            workload_id=str(obj["workload_id"]),
            suite=str(obj["suite"]),
            task_id=str(obj["task_id"]),
            baseline_policy=BaselinePolicyPin.from_mapping(obj["baseline_policy"]),
            editable_inputs=tuple(EditableInputPin.from_mapping(x) for x in obj["editable_inputs"]),
            runtime_inputs=tuple(
                PinnedFileInput.from_mapping(x, context="runtime_inputs[]") for x in obj["runtime_inputs"]
            ),
            scorer=ScorerPin.from_mapping(obj["scorer"]),
            case_groups=CaseGroupsPin.from_mapping(obj["case_groups"]),
            model_settings=ModelSettingsPin.from_mapping(obj["model_settings"]),
            deadlines=DeadlinePin.from_mapping(obj["deadlines"]),
            spend_limits=SpendLimitsPin.from_mapping(obj["spend_limits"]),
            comparison_rules=ComparisonRulesPin.from_mapping(obj["comparison_rules"]),
            manifest_sha256=str(obj["manifest_sha256"]),
        )

    @classmethod
    def load(cls, path: Path) -> WorkloadManifestV1:
        return cls.from_mapping(json.loads(path.read_text(encoding="utf-8")))
