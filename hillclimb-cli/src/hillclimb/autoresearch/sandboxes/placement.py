"""Swarms-aligned sandbox placement configuration (`isolated`, `batch`, `shared`)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

__all__ = [
    "SandboxPlacement",
    "VALID_SANDBOX_LEASE_SCOPES",
    "VALID_SANDBOX_TOPOLOGIES",
    "resolve_sandbox_placement",
]

VALID_SANDBOX_TOPOLOGIES: frozenset[str] = frozenset({"isolated", "batch", "shared"})
VALID_SANDBOX_LEASE_SCOPES: frozenset[str] = frozenset({"worker", "actor", "run"})


@dataclass(frozen=True, slots=True)
class SandboxPlacement:
    """Declarative sandbox placement matching Swarms `SandboxSpec` semantics."""

    topology: str = "isolated"  # "isolated" | "batch" | "shared"
    lease_scope: str = "worker"  # "worker" | "actor" | "run"
    batch_size: int = 1
    cpus: float = 4.0
    memory_mb: int = 8192

    def validate(self) -> None:
        if self.topology not in VALID_SANDBOX_TOPOLOGIES:
            raise ValueError(
                f"Invalid sandbox_topology {self.topology!r}; expected one of {sorted(VALID_SANDBOX_TOPOLOGIES)}"
            )
        if self.lease_scope not in VALID_SANDBOX_LEASE_SCOPES:
            raise ValueError(
                f"Invalid sandbox_lease_scope {self.lease_scope!r}; expected one of {sorted(VALID_SANDBOX_LEASE_SCOPES)}"
            )
        if self.batch_size < 1:
            raise ValueError(f"sandbox_batch_size must be >= 1, got {self.batch_size}")
        if self.cpus <= 0:
            raise ValueError(f"sandbox_cpus must be > 0, got {self.cpus}")
        if self.memory_mb < 512:
            raise ValueError(f"sandbox_memory_mb must be >= 512, got {self.memory_mb}")

    def describe(self, provider: str = "modal") -> str:
        if self.topology == "isolated":
            return f"{provider}(isolated/{self.lease_scope})"
        if self.topology == "batch":
            return f"{provider}(batch={self.batch_size})"
        return f"{provider}(shared)"

    def to_dict(self) -> dict[str, Any]:
        return {
            "topology": self.topology,
            "lease_scope": self.lease_scope,
            "batch_size": self.batch_size,
            "cpus": self.cpus,
            "memory_mb": self.memory_mb,
        }


def resolve_sandbox_placement(
    *,
    topology: Optional[str] = None,
    lease_scope: Optional[str] = None,
    batch_size: Optional[int] = None,
    workers: int = 1,
    cpus: Optional[float] = None,
    memory_mb: Optional[int] = None,
) -> SandboxPlacement:
    """Resolve and validate `(topology, lease_scope, batch_size, cpus, memory_mb)` without env side-channels."""
    raw_topo = (topology or "isolated").strip().lower()
    if raw_topo in ("per_actor", "per-actor", "one_per_actor"):
        raw_topo = "isolated"
    elif raw_topo in ("batched", "packed"):
        raw_topo = "batch"
    if raw_topo not in VALID_SANDBOX_TOPOLOGIES:
        raise ValueError(
            f"Unsupported sandbox_topology {raw_topo!r}; expected 'isolated', 'batch', or 'shared'"
        )

    raw_scope = (lease_scope or "").strip().lower()
    if not raw_scope:
        raw_scope = "worker" if raw_topo == "isolated" else "run"

    if batch_size is not None and batch_size > 0:
        eff_batch = int(batch_size)
    elif raw_topo == "isolated":
        eff_batch = 1
    elif raw_topo == "batch":
        eff_batch = min(max(1, int(workers)), 4)
    else:
        eff_batch = max(1, int(workers))

    if raw_topo == "isolated":
        eff_batch = 1
        eff_cpus = float(cpus) if cpus is not None else 4.0
        eff_mem = int(memory_mb) if memory_mb is not None else 8192
    else:
        eff_cpus = float(cpus) if cpus is not None else min(16.0, max(4.0, 2.0 * eff_batch))
        eff_mem = int(memory_mb) if memory_mb is not None else min(32768, max(8192, 4096 * eff_batch))

    placement = SandboxPlacement(
        topology=raw_topo,
        lease_scope=raw_scope,
        batch_size=eff_batch,
        cpus=eff_cpus,
        memory_mb=eff_mem,
    )
    placement.validate()
    return placement
