"""Typed input selectors and effect policies for stream Temper boxes."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .contracts import EventKind, StreamError, validate_stream_id

__all__ = [
    "DerivedThresholdRule",
    "PairedSeedRule",
    "ScoreMeasurementRule",
    "TemperStreamError",
]

_MAX_SAMPLE_SLOTS = 50_000


class TemperStreamError(StreamError):
    """Invalid stream rule, input, or revision."""


@dataclass(frozen=True, slots=True, kw_only=True)
class _Rule:
    box_id: str
    input_stream_id: str
    output_stream_id: str
    output_name: str
    effect_kind: str | None = None
    effect_threshold: float | None = None

    def __post_init__(self) -> None:
        for name in ("box_id", "output_name"):
            _validate_identifier(getattr(self, name), name)
        validate_stream_id(self.input_stream_id)
        validate_stream_id(self.output_stream_id)
        if self.input_stream_id == self.output_stream_id:
            raise TemperStreamError(
                "dependency_cycle", "a box cannot read its output stream"
            )
        if self.effect_kind is None and self.effect_threshold is None:
            return
        if self.effect_kind not in ("notify_user", "wake_agent") or not _is_number(
            self.effect_threshold
        ):
            raise TemperStreamError(
                "invalid_rule",
                "effects require notify_user or wake_agent and a finite threshold",
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class PairedSeedRule(_Rule):
    """Mean candidate minus baseline across matching seeds, cohorts, and units."""

    objective_id: str
    candidate_id: str
    baseline_id: str
    split: str = "dev"
    cohort: str | None = None
    min_pairs: int = 1
    measurement_kind: str | None = None

    def __post_init__(self) -> None:
        _Rule.__post_init__(self)
        for name in ("objective_id", "candidate_id", "baseline_id", "split"):
            _validate_identifier(getattr(self, name), name)
        for name in ("cohort", "measurement_kind"):
            if getattr(self, name) is not None:
                _validate_identifier(getattr(self, name), name)
        if self.candidate_id == self.baseline_id or (
            type(self.min_pairs) is not int
            or not 1 <= self.min_pairs <= _MAX_SAMPLE_SLOTS // 2
        ):
            raise TemperStreamError(
                "invalid_rule", "paired seeds require distinct arms and valid min_pairs"
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class ScoreMeasurementRule(_Rule):
    """Project the latest measurement for a typed score selector."""

    objective_id: str
    split: str
    measurement_kind: str
    candidate_id: str | None = None

    def __post_init__(self) -> None:
        _Rule.__post_init__(self)
        for name in ("objective_id", "split", "measurement_kind"):
            _validate_identifier(getattr(self, name), name)
        if self.candidate_id is not None:
            _validate_identifier(self.candidate_id, "candidate_id")


@dataclass(frozen=True, slots=True, kw_only=True)
class DerivedThresholdRule(_Rule):
    """Project a previously named scalar output and optionally emit a threshold intent."""

    source_box_id: str
    source_output_name: str

    def __post_init__(self) -> None:
        _Rule.__post_init__(self)
        _validate_identifier(self.source_box_id, "source_box_id")
        _validate_identifier(self.source_output_name, "source_output_name")


_RuleType = PairedSeedRule | ScoreMeasurementRule | DerivedThresholdRule


def _validate_identifier(value: object, name: str) -> None:
    if (
        not isinstance(value, str)
        or not 1 <= len(value) <= 256
        or any(char.isspace() or not char.isprintable() for char in value)
    ):
        raise TemperStreamError("invalid_rule", f"{name} must be a bounded identifier")


def _is_number(value: object) -> bool:
    return (
        type(value) is float
        and math.isfinite(value)
        or (type(value) is int and abs(value) < (1 << 53))
    )


_MODES = {
    "paired_seed": PairedSeedRule,
    "score_measurement": ScoreMeasurementRule,
    "derived_threshold": DerivedThresholdRule,
}


def _select_score(
    rule: ScoreMeasurementRule, event: dict[str, Any]
) -> dict[str, Any] | None:
    if event["kind"] != EventKind.MEASUREMENT:
        return None
    payload = event["payload"]
    if (
        payload["objective_id"] != rule.objective_id
        or payload["split"] != rule.split
        or payload["measurement_kind"] != rule.measurement_kind
        or (
            rule.candidate_id is not None
            and payload.get("candidate_id") != rule.candidate_id
        )
    ):
        return None
    return {
        "value": payload["value"],
        "unit": payload["unit"],
        "availability": str(payload.get("availability", "observed")),
    }


def _select_output(
    rule: DerivedThresholdRule,
    event: dict[str, Any],
    upstream_revision: int | None,
) -> tuple[str | None, dict[str, Any]] | None:
    if event["kind"] != EventKind.DERIVED:
        return None
    payload = event["payload"]
    if payload["box_id"] != rule.source_box_id or (
        upstream_revision is not None and payload["box_revision"] != upstream_revision
    ):
        return None
    output = payload["value"]
    if not isinstance(output, dict) or output.get("name") != rule.source_output_name:
        return None
    if output["availability"] not in (
        "observed",
        "pending",
        "provisional",
        "stale",
        "unavailable",
    ):
        raise TemperStreamError(
            "invalid_dependency_output", "invalid upstream availability"
        )
    if output["value"] is not None and not _is_number(output["value"]):
        raise TemperStreamError(
            "invalid_dependency_output", "upstream output must be a scalar"
        )
    scalar = {name: output[name] for name in ("value", "unit", "availability")}
    return output["source_phase"], scalar
