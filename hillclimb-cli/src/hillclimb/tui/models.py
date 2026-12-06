"""SynthStyle hierarchical domain models for the Hillclimb TUI.

Enforces:
- `missing_measurement_is_never_zero` (Rule #20): `Measurement[T]` distinguishes
  measured values from pending / unavailable / in_doubt readings.
- `wire_envelopes_separate_semantics_from_telemetry` (Rule #34): `TemperSummary`
  models lifecycle/authority separately from `ModelTokenUsage` economics.
- `projections_preserve_authority_and_uncertainty` (Rule #19): immutable frozen
  value objects with explicit state enums.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Generic, Optional, TypeVar

__all__ = [
    "CommandReceipt",
    "Measurement",
    "MeasurementStatus",
    "TemperSummary",
    "UiClockState",
]

T = TypeVar("T")


class MeasurementStatus(StrEnum):
    MEASURED = "measured"
    PENDING = "pending"
    UNAVAILABLE = "unavailable"
    IN_DOUBT = "in_doubt"


@dataclass(frozen=True, slots=True)
class Measurement(Generic[T]):
    """Explicit measured value that never coalesces missing data to zero."""

    value: Optional[T] = None
    status: MeasurementStatus = MeasurementStatus.UNAVAILABLE
    source: str = ""

    @classmethod
    def measured(cls, value: T, *, source: str = "") -> Measurement[T]:
        return cls(value=value, status=MeasurementStatus.MEASURED, source=source)

    @classmethod
    def pending(cls, *, source: str = "") -> Measurement[T]:
        return cls(value=None, status=MeasurementStatus.PENDING, source=source)

    @classmethod
    def unavailable(cls, *, source: str = "") -> Measurement[T]:
        return cls(value=None, status=MeasurementStatus.UNAVAILABLE, source=source)

    @property
    def is_measured(self) -> bool:
        return self.status is MeasurementStatus.MEASURED and self.value is not None


@dataclass(frozen=True, slots=True)
class TemperSummary:
    """Authoritative Temper runtime state projected from `temper_transitions.jsonl`."""

    phase: str
    seq: int
    active_lanes: int
    settled: int
    dispatched: int
    stop_reason: Optional[str] = None
    warm_forks: Optional[int] = None
    machine_family: Optional[str] = None


@dataclass(frozen=True, slots=True)
class CommandReceipt:
    """Durable receipt returned by executing an `OperatorCommand`."""

    command: str
    status: str
    detail: str
    operation_id: Optional[str] = None
    request_status: Optional[str] = None
    run_state: Optional[str] = None
    pause_pending: Optional[bool] = None
    execution_closed: Optional[bool] = None
    accounting_final: Optional[bool] = None
    cleanup_complete: Optional[bool] = None


@dataclass(slots=True)
class UiClockState:
    """Ephemeral client-side clock state for 1-second live duration ticking."""

    now_epoch_s: float = 0.0
