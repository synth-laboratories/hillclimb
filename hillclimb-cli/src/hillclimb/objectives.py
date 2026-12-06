"""Typed run-scoped Objective Declaration data model.

Pure data contracts with zero I/O, aligned with Sublinear's ObjectiveDefinition
and Synth Swarms' PublicObjective / Preference schemas (without requiring a
planner/worker role split):
- Strict StrEnum vocabularies with fail-closed validation.
- Missing measurements stay None (missing_measurement_is_never_zero).
- Anti-weakening revision checks: once declared, metric identity is fixed,
  targets may only tighten, and prior criteria cannot be silently dropped.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
import math
from typing import Any, Optional

__all__ = [
    "MetricDirection",
    "ObjectiveDeclaration",
    "ObjectiveKind",
    "ObjectiveMetric",
    "parse_objective_declaration",
]

MAX_TITLE_CHARS = 512
MAX_STATEMENT_CHARS = 16_384
MAX_CRITERIA_ITEMS = 64
MAX_CRITERION_CHARS = 1024
MAX_DEPENDS_ON_ITEMS = 64
MAX_STATUS_CHARS = 64
MAX_VERDICT_CHARS = 512


class ObjectiveKind(StrEnum):
    """Whether the objective is directly evaluable (deo) or open-ended (oeq)."""

    DEO = "deo"
    OEQ = "oeq"


class MetricDirection(StrEnum):
    """Optimization direction for a measured objective metric."""

    MAXIMIZE = "maximize"
    MINIMIZE = "minimize"


def _parse_direction(raw: object) -> MetricDirection:
    if isinstance(raw, MetricDirection):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"missing or non-string metric direction: {raw!r}")
    normalized = raw.strip().lower()
    try:
        return MetricDirection(normalized)
    except ValueError as exc:
        valid = tuple(d.value for d in MetricDirection)
        raise ValueError(f"unknown metric direction {raw!r}; expected one of {valid}") from exc


def _parse_kind(raw: object) -> ObjectiveKind:
    if isinstance(raw, ObjectiveKind):
        return raw
    if raw is None:
        return ObjectiveKind.DEO
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"invalid objective kind: {raw!r}")
    normalized = raw.strip().lower()
    try:
        return ObjectiveKind(normalized)
    except ValueError as exc:
        valid = tuple(k.value for k in ObjectiveKind)
        raise ValueError(f"unknown objective kind {raw!r}; expected one of {valid}") from exc


def _parse_optional_target(raw: object) -> Optional[float]:
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise ValueError("metric.target must be numeric or null, got bool")
    if isinstance(raw, (int, float)):
        val = float(raw)
    elif isinstance(raw, str) and raw.strip():
        try:
            val = float(raw.strip())
        except ValueError as exc:
            raise ValueError(f"metric.target is not a valid number: {raw!r}") from exc
    else:
        raise ValueError(f"metric.target must be numeric or null, got {type(raw).__name__}")
    if not math.isfinite(val):
        raise ValueError(f"metric.target must be finite, got {raw!r}")
    return val


@dataclass(frozen=True, slots=True)
class ObjectiveMetric:
    """Metric contract an autoresearcher optimizes against."""

    name: str
    direction: MetricDirection = MetricDirection.MAXIMIZE
    target: Optional[float] = None
    source: str = "rollout_score"
    unit: str = ""

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("ObjectiveMetric.name must be non-empty")
        if not self.source.strip():
            raise ValueError("ObjectiveMetric.source must be non-empty")
        if self.target is not None and not math.isfinite(self.target):
            raise ValueError(f"ObjectiveMetric.target must be finite, got {self.target!r}")

    def to_dict(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "name": self.name,
            "direction": self.direction.value,
            "source": self.source,
        }
        if self.target is not None:
            doc["target"] = self.target
        if self.unit:
            doc["unit"] = self.unit
        return doc

    def check_weakening(self, prior: ObjectiveMetric) -> tuple[str, ...]:
        """Return rule violations if `self` weakens `prior`."""
        reasons: list[str] = []
        if self.name != prior.name:
            reasons.append(f"metric.name changed ({prior.name!r} -> {self.name!r})")
        if self.direction is not prior.direction:
            reasons.append(
                f"metric.direction changed ({prior.direction.value} -> {self.direction.value})"
            )
        if self.source != prior.source:
            reasons.append(f"metric.source changed ({prior.source!r} -> {self.source!r})")
        if prior.target is not None:
            if self.target is None:
                reasons.append("metric.target removed")
            elif self.direction is MetricDirection.MAXIMIZE and self.target < prior.target:
                reasons.append(
                    f"metric.target lowered for maximize ({prior.target} -> {self.target})"
                )
            elif self.direction is MetricDirection.MINIMIZE and self.target > prior.target:
                reasons.append(
                    f"metric.target raised for minimize ({prior.target} -> {self.target})"
                )
        return tuple(reasons)


@dataclass(frozen=True, slots=True)
class ObjectiveDeclaration:
    """Run-scoped declaration of what the optimizer/agent is working toward."""

    id: str
    title: str = ""
    statement: str = ""
    kind: ObjectiveKind = ObjectiveKind.DEO
    metric: Optional[ObjectiveMetric] = None
    criteria: tuple[str, ...] = ()
    parent_id: Optional[str] = None
    depends_on: tuple[str, ...] = ()
    status: Optional[str] = None
    verdict: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("ObjectiveDeclaration.id must be non-empty")
        if len(self.title) > MAX_TITLE_CHARS:
            raise ValueError(f"ObjectiveDeclaration.title exceeds {MAX_TITLE_CHARS} chars")
        if len(self.statement) > MAX_STATEMENT_CHARS:
            raise ValueError(f"ObjectiveDeclaration.statement exceeds {MAX_STATEMENT_CHARS} chars")
        if len(self.criteria) > MAX_CRITERIA_ITEMS:
            raise ValueError(f"ObjectiveDeclaration.criteria exceeds {MAX_CRITERIA_ITEMS} items")
        for item in self.criteria:
            if not item.strip() or len(item) > MAX_CRITERION_CHARS:
                raise ValueError("each criterion must be non-empty and within length limit")
        if self.parent_id is not None:
            if not self.parent_id.strip():
                raise ValueError("ObjectiveDeclaration.parent_id must be non-empty when set")
            if self.parent_id.strip() == self.id.strip():
                raise ValueError("ObjectiveDeclaration.parent_id cannot reference itself")
        if len(self.depends_on) > MAX_DEPENDS_ON_ITEMS:
            raise ValueError(f"ObjectiveDeclaration.depends_on exceeds {MAX_DEPENDS_ON_ITEMS} items")
        for dep in self.depends_on:
            if not dep.strip():
                raise ValueError("ObjectiveDeclaration.depends_on entries must be non-empty")
            if dep.strip() == self.id.strip():
                raise ValueError("ObjectiveDeclaration.depends_on cannot reference itself")
        if self.status is not None and (not self.status.strip() or len(self.status) > MAX_STATUS_CHARS):
            raise ValueError("ObjectiveDeclaration.status must be non-empty and within length limit")
        if self.verdict is not None and len(self.verdict) > MAX_VERDICT_CHARS:
            raise ValueError(f"ObjectiveDeclaration.verdict exceeds {MAX_VERDICT_CHARS} chars")

    @property
    def direction(self) -> str:
        return self.metric.direction.value if self.metric is not None else MetricDirection.MAXIMIZE.value

    @property
    def sensor_id(self) -> str:
        return self.metric.source if self.metric is not None else self.id

    def to_dict(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "id": self.id,
            "kind": self.kind.value,
        }
        if self.metric is not None or self.kind is ObjectiveKind.DEO:
            doc["direction"] = self.direction
            doc["sensor_id"] = self.sensor_id
        if self.title:
            doc["title"] = self.title
        if self.statement:
            doc["statement"] = self.statement
        if self.metric is not None:
            doc["metric"] = self.metric.to_dict()
        if self.criteria:
            doc["criteria"] = list(self.criteria)
        if self.parent_id is not None:
            doc["parent_id"] = self.parent_id
        if self.depends_on:
            doc["depends_on"] = list(self.depends_on)
        if self.status is not None:
            doc["status"] = self.status
        if self.verdict is not None:
            doc["verdict"] = self.verdict
        return doc

    def check_revision_weakening(self, prior: ObjectiveDeclaration) -> tuple[str, ...]:
        """Return rule violations if revising `prior` to `self` weakens the contract."""
        reasons: list[str] = []
        if self.kind is not prior.kind:
            reasons.append(f"kind changed ({prior.kind.value} -> {self.kind.value})")
        if prior.statement and self.statement != prior.statement:
            reasons.append("statement changed; add new detail as criteria instead")
        if prior.metric is not None:
            if self.metric is None:
                reasons.append("metric removed")
            else:
                reasons.extend(self.metric.check_weakening(prior.metric))
        for prior_crit in prior.criteria:
            if prior_crit not in self.criteria:
                reasons.append(f"criterion removed or reworded: {prior_crit!r}")
        return tuple(reasons)


def parse_objective_declaration(raw: Mapping[str, Any]) -> ObjectiveDeclaration:
    """Parse either a rich ObjectiveDeclaration or a minimal synth-v1 PublicObjective."""
    if not isinstance(raw, Mapping):
        raise ValueError(f"objective must be a mapping, got {type(raw).__name__}")
    obj_id = str(raw.get("id") or raw.get("objective_id") or raw.get("sensor_id") or "").strip()
    if not obj_id:
        raise ValueError("objective requires a non-empty id or sensor_id")

    kind = _parse_kind(raw.get("kind"))
    title = str(raw.get("title") or "").strip()
    statement = str(raw.get("statement") or raw.get("description") or "").strip()

    raw_metric = raw.get("metric")
    metric: Optional[ObjectiveMetric] = None
    if isinstance(raw_metric, Mapping):
        metric_name = str(raw_metric.get("name") or obj_id).strip()
        metric = ObjectiveMetric(
            name=metric_name,
            direction=_parse_direction(raw_metric.get("direction") or raw.get("direction") or "maximize"),
            target=_parse_optional_target(raw_metric.get("target")),
            source=str(raw_metric.get("source") or raw.get("sensor_id") or "rollout_score").strip(),
            unit=str(raw_metric.get("unit") or "").strip(),
        )
    elif raw.get("direction") is not None or raw.get("sensor_id") is not None or raw.get("target") is not None:
        metric = ObjectiveMetric(
            name=str(raw.get("metric_name") or obj_id).strip(),
            direction=_parse_direction(raw.get("direction") or "maximize"),
            target=_parse_optional_target(raw.get("target")),
            source=str(raw.get("sensor_id") or raw.get("source") or "rollout_score").strip(),
            unit=str(raw.get("unit") or "").strip(),
        )

    raw_criteria = raw.get("criteria")
    criteria: tuple[str, ...] = ()
    if isinstance(raw_criteria, Sequence) and not isinstance(raw_criteria, (str, bytes)):
        criteria = tuple(str(c).strip() for c in raw_criteria if str(c).strip())

    raw_parent = raw.get("parent_id")
    parent_id = str(raw_parent).strip() if isinstance(raw_parent, str) and raw_parent.strip() else None

    raw_deps = raw.get("depends_on")
    depends_on: tuple[str, ...] = ()
    if isinstance(raw_deps, Sequence) and not isinstance(raw_deps, (str, bytes)):
        depends_on = tuple(dict.fromkeys(str(d).strip() for d in raw_deps if str(d).strip()))

    raw_status = raw.get("status")
    status = str(raw_status).strip() if isinstance(raw_status, str) and raw_status.strip() else None

    raw_verdict = raw.get("verdict")
    verdict = str(raw_verdict).strip() if isinstance(raw_verdict, str) and raw_verdict.strip() else None

    return ObjectiveDeclaration(
        id=obj_id,
        title=title,
        statement=statement,
        kind=kind,
        metric=metric,
        criteria=criteria,
        parent_id=parent_id,
        depends_on=depends_on,
        status=status,
        verdict=verdict,
    )
