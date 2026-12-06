"""Core declarative pillars 1–3 (`Objectives`, `Constraints`, `Limits`)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
import math
from types import MappingProxyType
from typing import Optional

from ..config_toml.write_mask import WriteMaskConfig
from .enums import (
    AggregationMode,
    Comparator,
    Domicile,
    IsolationFloor,
    MetricDirection,
    MetricSource,
    MissingPolicy,
    NetworkPolicy,
    ScoringMode,
)
from .errors import Money, RequestRefusalError

__all__ = [
    "AllowOnly",
    "CandidateConstraints",
    "Constraints",
    "Exclude",
    "FormatConstraints",
    "Limits",
    "ObjectiveMetric",
    "Objectives",
    "ResourceLimits",
    "RoutingConstraints",
    "SandboxConstraints",
    "Scoring",
    "SensorConstraint",
    "WriteMask",
    "_clean_str_tuple",
]


def _clean_str_tuple(
    items: Sequence[str] | str, field_name: str, *, non_empty: bool = False
) -> tuple[str, ...]:
    if isinstance(items, (str, bytes)) or not isinstance(items, Sequence):
        raise RequestRefusalError(f"{field_name} must be a sequence of strings", field=field_name)
    cleaned: list[str] = []
    for item in items:
        if not isinstance(item, str) or not item.strip() or "\x00" in item:
            raise RequestRefusalError(
                f"{field_name} entries must be non-empty strings", field=field_name
            )
        cleaned.append(item.strip())
    if non_empty and not cleaned:
        raise RequestRefusalError(
            f"{field_name} must contain at least one entry", field=field_name
        )
    return tuple(dict.fromkeys(cleaned))


@dataclass(frozen=True, slots=True)
class ObjectiveMetric:
    sensor_id: str
    direction: MetricDirection = MetricDirection.MAXIMIZE
    weight: float = 1.0
    source: MetricSource = MetricSource.VERIFIER

    def __post_init__(self) -> None:
        if not isinstance(self.sensor_id, str) or not self.sensor_id.strip():
            raise RequestRefusalError(
                "objectives.metrics.sensor_id must be non-empty", field="objectives.metrics"
            )
        object.__setattr__(self, "direction", MetricDirection(self.direction))
        object.__setattr__(self, "source", MetricSource(self.source))
        if (
            isinstance(self.weight, bool)
            or not isinstance(self.weight, (int, float))
            or not math.isfinite(float(self.weight))
            or float(self.weight) <= 0.0
        ):
            raise RequestRefusalError(
                f"objectives.metrics[{self.sensor_id}].weight must be finite and > 0",
                field="objectives.metrics.weight",
            )
        object.__setattr__(self, "weight", float(self.weight))


@dataclass(frozen=True, slots=True)
class Scoring:
    mode: Optional[ScoringMode] = None
    verifier_weight: Optional[float] = None
    rubric_weight: Optional[float] = None
    rubric_file: Optional[str] = None

    def __post_init__(self) -> None:
        if self.mode is not None:
            object.__setattr__(self, "mode", ScoringMode(self.mode))
        for attr in ("verifier_weight", "rubric_weight"):
            val = getattr(self, attr)
            if val is not None:
                if (
                    isinstance(val, bool)
                    or not isinstance(val, (int, float))
                    or not math.isfinite(float(val))
                    or float(val) < 0.0
                ):
                    raise RequestRefusalError(
                        f"objectives.scoring.{attr} must be finite >= 0",
                        field=f"objectives.scoring.{attr}",
                    )
                object.__setattr__(self, attr, float(val))
        if (
            self.mode is ScoringMode.HYBRID
            and self.verifier_weight == 0.0
            and self.rubric_weight == 0.0
        ):
            raise RequestRefusalError(
                "hybrid scoring requires positive verifier_weight or rubric_weight",
                field="objectives.scoring",
            )


@dataclass(frozen=True, slots=True)
class Objectives:
    goal: Optional[str] = None
    aggregation: Optional[AggregationMode] = None
    primary: Optional[str] = None
    metrics: Optional[tuple[ObjectiveMetric, ...]] = None
    scoring: Optional[Scoring] = None
    python_callable: Optional[str] = None

    def __post_init__(self) -> None:
        if self.aggregation is not None:
            object.__setattr__(self, "aggregation", AggregationMode(self.aggregation))
        if self.metrics is not None:
            tup = tuple(self.metrics)
            if not tup:
                raise RequestRefusalError(
                    "objectives.metrics cannot be empty when specified", field="objectives.metrics"
                )
            ids = [m.sensor_id for m in tup]
            if len(set(ids)) != len(ids):
                raise RequestRefusalError(
                    "objectives.metrics contains duplicate sensor_id", field="objectives.metrics"
                )
            object.__setattr__(self, "metrics", tup)
            if self.primary is not None and self.primary not in ids:
                raise RequestRefusalError(
                    f"objectives.primary={self.primary!r} must appear in objectives.metrics",
                    field="objectives.primary",
                )


class AllowOnly:
    """Routing allowlist filter (``{ only = [...] }``)."""

    __slots__ = ("items",)

    def __init__(self, *items: str | Sequence[str]) -> None:
        if (
            len(items) == 1
            and isinstance(items[0], Sequence)
            and not isinstance(items[0], (str, bytes))
        ):
            seq: Sequence[str] = items[0]
        else:
            seq = tuple(str(x) for x in items)  # type: ignore[arg-type]
        self.items: tuple[str, ...] = _clean_str_tuple(
            seq, "constraints.routing.only", non_empty=True
        )

    def __setattr__(self, name: str, value: object) -> None:
        if hasattr(self, name):
            raise AttributeError("AllowOnly is immutable")
        object.__setattr__(self, name, value)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, AllowOnly) and self.items == other.items

    def __hash__(self) -> int:
        return hash(("AllowOnly", self.items))

    def __repr__(self) -> str:
        return f"AllowOnly({list(self.items)!r})"


class Exclude:
    """Routing blocklist filter (``{ exclude = [...] }``)."""

    __slots__ = ("items",)

    def __init__(self, *items: str | Sequence[str]) -> None:
        if (
            len(items) == 1
            and isinstance(items[0], Sequence)
            and not isinstance(items[0], (str, bytes))
        ):
            seq: Sequence[str] = items[0]
        else:
            seq = tuple(str(x) for x in items)  # type: ignore[arg-type]
        self.items: tuple[str, ...] = _clean_str_tuple(
            seq, "constraints.routing.exclude", non_empty=True
        )

    def __setattr__(self, name: str, value: object) -> None:
        if hasattr(self, name):
            raise AttributeError("Exclude is immutable")
        object.__setattr__(self, name, value)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Exclude) and self.items == other.items

    def __hash__(self) -> int:
        return hash(("Exclude", self.items))

    def __repr__(self) -> str:
        return f"Exclude({list(self.items)!r})"


@dataclass(frozen=True, slots=True)
class RoutingConstraints:
    providers: AllowOnly | Exclude | None = None
    models: AllowOnly | Exclude | None = None

    def __post_init__(self) -> None:
        for axis in ("providers", "models"):
            val = getattr(self, axis)
            if val is not None and not isinstance(val, (AllowOnly, Exclude)):
                raise RequestRefusalError(
                    f"constraints.routing.{axis} must be AllowOnly or Exclude",
                    field=f"constraints.routing.{axis}",
                )


@dataclass(frozen=True, slots=True)
class WriteMask:
    mutable_levers: Optional[tuple[str, ...]] = None
    locked_levers: Optional[tuple[str, ...]] = None
    harness_fields: Optional[tuple[str, ...]] = None
    allow_harness: Optional[bool] = None
    allow_environment: Optional[bool] = None
    allow_model_route: Optional[bool] = None
    allow_weights: Optional[bool] = None

    def __post_init__(self) -> None:
        if self.mutable_levers is not None:
            object.__setattr__(
                self,
                "mutable_levers",
                _clean_str_tuple(self.mutable_levers, "constraints.write_mask.mutable_levers"),
            )
        if self.locked_levers is not None:
            object.__setattr__(
                self,
                "locked_levers",
                _clean_str_tuple(self.locked_levers, "constraints.write_mask.locked_levers"),
            )
        if self.harness_fields is not None:
            object.__setattr__(
                self,
                "harness_fields",
                _clean_str_tuple(self.harness_fields, "constraints.write_mask.harness_fields"),
            )
        overlap = set(self.mutable_levers or ()) & set(self.locked_levers or ())
        if overlap:
            raise RequestRefusalError(
                f"constraints.write_mask mutable_levers and locked_levers overlap: {sorted(overlap)}",
                code="conflicting_write_mask",
                field="constraints.write_mask",
            )
        if self.harness_fields and self.allow_harness is False:
            raise RequestRefusalError(
                "constraints.write_mask.harness_fields cannot be set when allow_harness=false",
                code="conflicting_write_mask",
                field="constraints.write_mask.harness_fields",
            )

    def to_write_mask_config(self) -> WriteMaskConfig:
        mutable = self.mutable_levers or ()
        locked = self.locked_levers or ()
        harness = self.harness_fields or ()
        restrict = self.mutable_levers is not None or not bool(locked)
        return WriteMaskConfig(
            mutable_levers=mutable,
            locked_levers=locked,
            restrict_to_mutable=restrict,
            allow_harness=bool(self.allow_harness) or bool(harness),
            harness_fields=harness,
            allow_environment=bool(self.allow_environment),
            allow_model_route=bool(self.allow_model_route),
            allow_weights=bool(self.allow_weights),
        )


@dataclass(frozen=True, slots=True)
class SandboxConstraints:
    isolation: Optional[IsolationFloor] = None
    verifier_phase_gate: Optional[bool] = None
    network: Optional[NetworkPolicy] = None
    egress_allowlist: Optional[tuple[str, ...]] = None

    def __post_init__(self) -> None:
        if self.isolation is not None:
            object.__setattr__(self, "isolation", IsolationFloor(self.isolation))
        if self.network is not None:
            object.__setattr__(self, "network", NetworkPolicy(self.network))
        if self.egress_allowlist is not None:
            object.__setattr__(
                self,
                "egress_allowlist",
                _clean_str_tuple(self.egress_allowlist, "constraints.sandbox.egress_allowlist"),
            )
        if self.network is NetworkPolicy.ALLOWLIST and not self.egress_allowlist:
            raise RequestRefusalError(
                "constraints.sandbox.network='allowlist' requires non-empty egress_allowlist",
                code="missing_egress_allowlist",
                field="constraints.sandbox.egress_allowlist",
            )
        if self.network is NetworkPolicy.NO_EGRESS and self.egress_allowlist:
            raise RequestRefusalError(
                "constraints.sandbox.egress_allowlist must be empty when network='no_egress'",
                code="conflicting_network_policy",
                field="constraints.sandbox.egress_allowlist",
            )


@dataclass(frozen=True, slots=True)
class SensorConstraint:
    constraint_id: str
    sensor_id: str
    comparator: Comparator
    threshold: float
    missing_policy: MissingPolicy = MissingPolicy.FAIL_CLOSED

    def __post_init__(self) -> None:
        if not isinstance(self.constraint_id, str) or not self.constraint_id.strip():
            raise RequestRefusalError(
                "constraints.candidate.sensors.constraint_id must be non-empty",
                field="constraints.candidate.sensors",
            )
        if not isinstance(self.sensor_id, str) or not self.sensor_id.strip():
            raise RequestRefusalError(
                "constraints.candidate.sensors.sensor_id must be non-empty",
                field="constraints.candidate.sensors",
            )
        object.__setattr__(self, "comparator", Comparator(self.comparator))
        object.__setattr__(self, "missing_policy", MissingPolicy(self.missing_policy))
        if (
            isinstance(self.threshold, bool)
            or not isinstance(self.threshold, (int, float))
            or not math.isfinite(float(self.threshold))
        ):
            raise RequestRefusalError(
                "constraints.candidate.sensors.threshold must be finite",
                field="constraints.candidate.sensors.threshold",
            )
        object.__setattr__(self, "threshold", float(self.threshold))

    def evaluate(self, reading: Optional[float]) -> tuple[bool, str]:
        if reading is None or not math.isfinite(reading):
            if self.missing_policy is MissingPolicy.INCONCLUSIVE:
                return True, "inconclusive_permitted"
            return False, f"missing_sensor:{self.sensor_id}"
        val = float(reading)
        passed = (
            (self.comparator is Comparator.EQ and math.isclose(val, self.threshold, rel_tol=1e-9, abs_tol=1e-9))
            or (self.comparator is Comparator.GE and val >= self.threshold)
            or (self.comparator is Comparator.GT and val > self.threshold)
            or (self.comparator is Comparator.LE and val <= self.threshold)
            or (self.comparator is Comparator.LT and val < self.threshold)
        )
        return passed, ("ok" if passed else f"violated:{self.constraint_id}")


@dataclass(frozen=True, slots=True)
class FormatConstraints:
    characters_max: Optional[int] = None
    required_placeholders: Optional[tuple[str, ...]] = None
    parse_fail_rate_max: Optional[float] = None

    def __post_init__(self) -> None:
        if self.characters_max is not None and (
            type(self.characters_max) is not int or self.characters_max < 1
        ):
            raise RequestRefusalError(
                "constraints.candidate.format.characters_max must be an int >= 1",
                field="constraints.candidate.format.characters_max",
            )
        if self.required_placeholders is not None:
            object.__setattr__(
                self,
                "required_placeholders",
                _clean_str_tuple(
                    self.required_placeholders, "constraints.candidate.format.required_placeholders"
                ),
            )
        if self.parse_fail_rate_max is not None:
            if (
                isinstance(self.parse_fail_rate_max, bool)
                or not isinstance(self.parse_fail_rate_max, (int, float))
                or not (0.0 <= float(self.parse_fail_rate_max) <= 1.0)
            ):
                raise RequestRefusalError(
                    "constraints.candidate.format.parse_fail_rate_max must be in [0.0, 1.0]",
                    field="constraints.candidate.format.parse_fail_rate_max",
                )
            object.__setattr__(self, "parse_fail_rate_max", float(self.parse_fail_rate_max))


@dataclass(frozen=True, slots=True)
class CandidateConstraints:
    sensors: Optional[tuple[SensorConstraint, ...]] = None
    format: Optional[FormatConstraints] = None

    def __post_init__(self) -> None:
        if self.sensors is not None:
            tup = tuple(self.sensors)
            ids = [s.constraint_id for s in tup]
            if len(set(ids)) != len(ids):
                raise RequestRefusalError(
                    "constraints.candidate.sensors has duplicate constraint_id",
                    field="constraints.candidate.sensors",
                )
            object.__setattr__(self, "sensors", tup)


@dataclass(frozen=True, slots=True)
class Constraints:
    domicile: Optional[Domicile] = None
    routing: Optional[RoutingConstraints] = None
    write_mask: Optional[WriteMask] = None
    sandbox: Optional[SandboxConstraints] = None
    candidate: Optional[CandidateConstraints] = None

    def __post_init__(self) -> None:
        if self.domicile is not None:
            object.__setattr__(self, "domicile", Domicile(self.domicile))


@dataclass(frozen=True, slots=True)
class ResourceLimits:
    cost_usd_max: str | Decimal | Money | int | None = None
    evaluations_max: Optional[int] = None
    sandbox_seconds_max: Optional[int] = None

    def __post_init__(self) -> None:
        if self.cost_usd_max is not None:
            parsed = Money.parse(
                self.cost_usd_max, field="limits.per_resource.cost_usd_max", allow_zero=True
            )
            object.__setattr__(self, "cost_usd_max", parsed.amount)
        for attr in ("evaluations_max", "sandbox_seconds_max"):
            val = getattr(self, attr)
            if val is not None and (type(val) is not int or val < 1):
                raise RequestRefusalError(
                    f"limits.per_resource.{attr} must be an int >= 1",
                    field=f"limits.per_resource.{attr}",
                )


@dataclass(frozen=True, slots=True)
class Limits:
    cost_usd_max: str | Decimal | Money | int | None = None
    llm_cost_usd_max: str | Decimal | Money | int | None = None
    sandbox_cost_usd_max: str | Decimal | Money | int | None = None
    wall_time_seconds_max: Optional[int] = None
    pause_retention_seconds_max: Optional[int] = None
    tokens_max: Optional[int] = None
    evaluations_max: Optional[int] = None
    target_score: Optional[float] = None
    plateau_seconds_max: Optional[int] = None
    stop_on_root_verified: Optional[bool] = None
    requests_per_minute_max: Optional[int] = None
    tokens_per_minute_max: Optional[int] = None
    evaluations_concurrent_max: Optional[int] = None
    retries_429_max: Optional[int] = None
    per_resource: Optional[Mapping[str, ResourceLimits]] = None

    def __post_init__(self) -> None:
        total_m: Optional[int] = None
        for attr in ("cost_usd_max", "llm_cost_usd_max", "sandbox_cost_usd_max"):
            raw = getattr(self, attr)
            if raw is not None:
                parsed = Money.parse(raw, field=f"limits.{attr}", allow_zero=True)
                object.__setattr__(self, attr, parsed.amount)
                if attr == "cost_usd_max":
                    total_m = parsed.usd_micros
                elif total_m is not None and parsed.usd_micros > total_m:
                    raise RequestRefusalError(
                        f"limits.{attr} ({parsed.amount}) cannot exceed limits.cost_usd_max ({self.cost_usd_max})",
                        code="sublimit_exceeds_total_cost",
                        field=f"limits.{attr}",
                    )
        for attr in (
            "wall_time_seconds_max",
            "pause_retention_seconds_max",
            "tokens_max",
            "evaluations_max",
            "plateau_seconds_max",
            "requests_per_minute_max",
            "tokens_per_minute_max",
            "evaluations_concurrent_max",
        ):
            val = getattr(self, attr)
            if val is not None and (type(val) is not int or val < 1):
                raise RequestRefusalError(
                    f"limits.{attr} must be an integer >= 1", field=f"limits.{attr}"
                )
        if self.retries_429_max is not None and (
            type(self.retries_429_max) is not int or not 0 <= self.retries_429_max <= 32
        ):
            raise RequestRefusalError(
                "limits.retries_429_max must be an integer in 0..=32",
                field="limits.retries_429_max",
            )
        if self.target_score is not None:
            if (
                isinstance(self.target_score, bool)
                or not isinstance(self.target_score, (int, float))
                or not math.isfinite(float(self.target_score))
            ):
                raise RequestRefusalError(
                    "limits.target_score must be a finite number", field="limits.target_score"
                )
            object.__setattr__(self, "target_score", float(self.target_score))
        if self.per_resource is not None:
            object.__setattr__(self, "per_resource", MappingProxyType(dict(self.per_resource)))

    @property
    def cost_usd_max_micros(self) -> Optional[int]:
        return (
            Money.parse(self.cost_usd_max, field="limits.cost_usd_max").usd_micros
            if self.cost_usd_max is not None
            else None
        )
