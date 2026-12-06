"""Core sandbox backend contracts with deterministic teardown and exact spend accounting."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Optional

__all__ = [
    "SandboxBackend",
    "SandboxCleanupError",
    "SandboxExecutionResult",
    "SandboxStatus",
    "SandboxUsage",
    "usd_to_micros",
]


class SandboxCleanupError(RuntimeError):
    """The backend has not confirmed that this sandbox was removed."""


class SandboxStatus(StrEnum):
    """Authoritative outcome classification for a sandboxed agent/verifier run."""

    COMPLETED = "completed"
    TIMED_OUT = "timed_out"
    IN_DOUBT = "in_doubt"
    FAILED = "failed"


def usd_to_micros(value_usd: Optional[float]) -> Optional[int]:
    """Convert USD to integer microdollars, preserving `None` when unmeasured."""
    if value_usd is None:
        return None
    return int(round(float(value_usd) * 1_000_000))


@dataclass(frozen=True, slots=True)
class SandboxUsage:
    """Aggregated compute and LLM spend receipt for a sandbox lifecycle.

    Unmeasured monetary or resource fields remain `None` rather than silent `0`.
    """

    provider: str
    sandboxes: int = 0
    sandbox_seconds: Optional[float] = None
    vcpu_hours: Optional[float] = None
    gib_hours: Optional[float] = None
    compute_cost_micros: Optional[int] = None
    compute_cost_usd: Optional[float] = None
    llm_cost_micros: Optional[int] = None
    llm_cost_usd: Optional[float] = None
    billing_source: str = "unmeasured"  # "exact" | "estimated" | "unmeasured"

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "sandboxes": self.sandboxes,
            "sandbox_seconds": self.sandbox_seconds,
            "vcpu_hours": self.vcpu_hours,
            "gib_hours": self.gib_hours,
            "compute_cost_micros": self.compute_cost_micros,
            "compute_cost_usd": self.compute_cost_usd,
            "llm_cost_micros": self.llm_cost_micros,
            "llm_cost_usd": self.llm_cost_usd,
            "billing_source": self.billing_source,
        }


@dataclass(frozen=True, slots=True)
class SandboxExecutionResult:
    """Result of executing one isolated agent/verifier bundle inside a sandbox."""

    status: SandboxStatus
    exit_code: Optional[int]
    score: Optional[float]
    raw_score: Optional[float]
    wall_seconds: float
    input_tokens: Optional[int] = None
    cached_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    llm_cost_micros: Optional[int] = None
    llm_cost_usd: Optional[float] = None
    compute_cost_micros: Optional[int] = None
    compute_cost_usd: Optional[float] = None
    artifact_text: Optional[str] = None
    artifact_sha256: str = ""
    diagnostics: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    @property
    def timed_out(self) -> bool:
        return self.status is SandboxStatus.TIMED_OUT

    @property
    def in_doubt(self) -> bool:
        return self.status is SandboxStatus.IN_DOUBT

    @property
    def passed(self) -> bool:
        return self.status is SandboxStatus.COMPLETED and self.score is not None and self.score > 0.0


class SandboxBackend(ABC):
    """Context-managed ephemeral execution backend with deterministic cleanup."""

    provider: str

    def __enter__(self) -> SandboxBackend:
        self.provision()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb
        self.teardown()

    @abstractmethod
    def provision(self) -> None:
        """Provision or verify the sandbox execution environment."""

    @abstractmethod
    def execute_bundle(
        self,
        *,
        tag: str,
        bundle_dir: Path,
        work_dir: Path,
        model: str,
        reasoning_effort: str,
        agent_timeout_sec: int,
        verifier_network_disabled: bool = True,
    ) -> SandboxExecutionResult:
        """Execute an isolated coding-agent + verifier bundle and return typed receipts."""

    @abstractmethod
    def teardown(self) -> None:
        """Deterministically stop/destroy all ephemeral resources owned by this sandbox."""

    @abstractmethod
    def usage(self) -> SandboxUsage:
        """Return measured or explicitly unmeasured (`None`) compute/LLM usage."""
