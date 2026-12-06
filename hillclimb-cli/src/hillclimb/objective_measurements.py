"""Typed objective measurements shared by run producers and view projections."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

OBJECTIVE_MEASURED = "run.objective_measured"
MEASUREMENT_SCHEMA = "hillclimb.objective-measurement.v1"
MAX_OBJECTIVE_MEASUREMENTS = 256

__all__ = [
    "MAX_OBJECTIVE_MEASUREMENTS",
    "MEASUREMENT_SCHEMA",
    "OBJECTIVE_MEASURED",
    "ObjectiveMeasurement",
    "accepted_objective_series",
    "objective_measurement_history",
    "public_objective_series",
    "settled_objective_series",
]


@dataclass(frozen=True, slots=True)
class ObjectiveMeasurement:
    sequence: int
    objective_id: str
    value: float
    split: str
    kind: str
    evidence_id: str
    unit: str = ""
    observed_at: str | None = None

    @classmethod
    def from_event(cls, event: Mapping[str, object]) -> ObjectiveMeasurement:
        # Stored rows nest the measurement; the synth-v1 wire lifts it to the top level.
        nested = event.get("payload")
        payload = nested if isinstance(nested, Mapping) else event
        sequence = event.get("sequence")
        if type(sequence) is not int or sequence <= 0 or not isinstance(payload, Mapping):
            raise ValueError("Objective measurement requires a positive event sequence and payload")
        if payload.get("schema_version") != MEASUREMENT_SCHEMA:
            raise ValueError("Unsupported objective measurement schema")
        value = payload.get("value")
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("Objective measurement must have a finite value")
        objective_id, split, evidence_id = (payload.get(key) for key in ("objective_id", "split", "evidence_id"))
        if any(not isinstance(field, str) or not field.strip() or len(field) > 160 for field in (objective_id, split, evidence_id)):
            raise ValueError("Objective measurement is missing its series or evidence identity")
        kind = payload.get("measurement_kind")
        unit = payload.get("unit", "")
        if kind not in ("baseline", "promotion", "evaluation") or not isinstance(unit, str) or len(unit) > 40:
            raise ValueError("Invalid objective measurement kind or unit")
        observed_at = event.get("observed_at")
        return cls(
            sequence, objective_id, float(value), split, kind, evidence_id, unit,
            observed_at=observed_at if isinstance(observed_at, str) else None,
        )

    def to_payload(self) -> dict[str, str | float]:
        return {
            "schema_version": MEASUREMENT_SCHEMA,
            "objective_id": self.objective_id,
            "value": self.value,
            "split": self.split,
            "measurement_kind": self.kind,
            "evidence_id": self.evidence_id,
            "unit": self.unit,
        }

    @property
    def identity(self) -> tuple[str, str, str, str, str]:
        return self.objective_id, self.split, self.unit, self.kind, self.evidence_id


def objective_measurement_history(rows: object) -> tuple[ObjectiveMeasurement, ...]:
    if not isinstance(rows, list):
        return ()
    measurements: dict[tuple[str, str, str, str, str], ObjectiveMeasurement] = {}
    for row in rows[:MAX_OBJECTIVE_MEASUREMENTS]:
        if isinstance(row, Mapping):
            try:
                point = ObjectiveMeasurement.from_event(row)
            except (ValueError, OverflowError):
                continue
            measurements.setdefault(point.identity, point)
    return tuple(sorted(measurements.values(), key=lambda point: point.sequence))


def accepted_objective_series(
    measurements: tuple[ObjectiveMeasurement, ...], objective_id: str,
) -> tuple[ObjectiveMeasurement, ...]:
    """Return accepted incumbent/frontier measurements (baseline & promotion) on non-public splits."""
    points = tuple(
        point for point in measurements
        if point.objective_id == objective_id and point.split != "public"
        and point.kind in {"baseline", "promotion"}
    )
    if not points:
        return ()
    latest = points[-1]
    return tuple(point for point in points if (point.split, point.unit) == (latest.split, latest.unit))


def settled_objective_series(
    measurements: tuple[ObjectiveMeasurement, ...], objective_id: str,
) -> tuple[ObjectiveMeasurement, ...]:
    """Return all settled non-public evaluations (baseline, promotion, and settled evaluation)."""
    points = tuple(
        point for point in measurements
        if point.objective_id == objective_id and point.split != "public"
        and point.kind in {"baseline", "promotion", "evaluation"}
    )
    if not points:
        return ()
    latest = points[-1]
    return tuple(point for point in points if (point.split, point.unit) == (latest.split, latest.unit))


def public_objective_series(
    measurements: tuple[ObjectiveMeasurement, ...], objective_id: str,
) -> tuple[ObjectiveMeasurement, ...]:
    """Return provisional public-split observations separate from settled/accepted series."""
    points = tuple(
        point for point in measurements
        if point.objective_id == objective_id and point.split == "public"
    )
    if not points:
        return ()
    latest = points[-1]
    return tuple(point for point in points if point.unit == latest.unit)
