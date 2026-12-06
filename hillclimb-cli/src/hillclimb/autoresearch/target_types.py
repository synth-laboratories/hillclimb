"""Shared protocol and value types for Autoresearch target adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Optional, Protocol, runtime_checkable

from ..program import Program
from .topologies.base import AgentSlot

__all__ = [
    "AutoresearchTarget",
    "TargetEvalResult",
    "TargetEvalStatus",
    "TargetProgramSpec",
]


class TargetEvalStatus(StrEnum):
    """Authoritative evaluation disposition for one autoresearch candidate slot."""

    OK = "ok"
    TIMED_OUT = "timed_out"
    IN_DOUBT = "in_doubt"
    FAILED = "failed"
    REJECTED = "rejected"


@dataclass(frozen=True, slots=True)
class TargetProgramSpec:
    """Mutable levers, sensor commands/IDs, and objective negotiated from a target."""

    task: str
    levers: tuple[str, ...]
    sensors: tuple[str, ...]
    sensor_commands: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    objective_sensor: str = "reward"
    objective_direction: str = "maximize"
    contract_digest: Optional[str] = None
    program: Optional[Program] = None


@dataclass(frozen=True, slots=True)
class TargetEvalResult:
    """Typed measurement returned by an `AutoresearchTarget` for one agent slot."""

    status: TargetEvalStatus
    score: Optional[float]
    raw_score: Optional[float]
    passed: bool
    wall_seconds: float
    candidate_map: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    input_tokens: Optional[int] = None
    cached_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    llm_cost_micros: Optional[int] = None
    llm_cost_usd: Optional[float] = None
    compute_cost_micros: Optional[int] = None
    compute_cost_usd: Optional[float] = None
    artifact_code: Optional[str] = None
    artifact_sha256: str = ""
    diagnostics: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    @property
    def timed_out(self) -> bool:
        return self.status is TargetEvalStatus.TIMED_OUT

    @property
    def in_doubt(self) -> bool:
        return self.status is TargetEvalStatus.IN_DOUBT


@runtime_checkable
class AutoresearchTarget(Protocol):
    """Uniform target interface consumed by the Gen-3 Autoresearch & Swarms runtime."""

    name: str

    def describe_program(self) -> TargetProgramSpec:
        """Return declared mutable levers, sensors, and objective contract."""

    def initial_candidate(self) -> dict[str, str]:
        """Return initial candidate mapping (`lever_id -> text`)."""

    def evaluate_slot(
        self,
        slot: AgentSlot,
        candidate: Mapping[str, str],
        *,
        work_dir: Path,
        step: int,
    ) -> TargetEvalResult:
        """Evaluate `candidate` for `slot` and return a typed `TargetEvalResult`."""
