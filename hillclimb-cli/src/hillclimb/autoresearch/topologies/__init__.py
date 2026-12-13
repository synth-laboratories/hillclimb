"""Registry of pluggable `AR-SINGLE` and `AR-SWARM` Autoresearch topologies."""

from __future__ import annotations

from typing import Mapping

from .base import (
    AgentOutcome,
    AgentSlot,
    SwarmTopology,
    TopologyConfig,
    TopologyProvenance,
    TopologyState,
    topology_provenance,
)
from .agy_inspired import AgyInspiredTopology
from .island import IslandsTopology
from .lane_diversity import (
    AR_SEMANTICS_V1,
    AR_SEMANTICS_V2_LANE_ANCHORED,
    LaneDiversityConfig,
    SwarmDiversityMode,
    parse_lane_diversity_config,
    parse_swarm_diversity_mode,
    resolve_ar_semantics_version,
)
from .parallel_relay import ParallelRelayTopology
from .single import SingleAgentTopology
from .slot_context import (
    MAX_STARTUP_BRIEF_BYTES,
    SlotContextBundle,
    build_builtin_skill,
    build_slot_context_bundle,
    default_topology_skills,
    materialize_sandbox_skill_scripts,
)
from .specialist_roles import SpecialistRolesTopology
from .tournament_synth import TournamentSynthTopology

__all__ = [
    "AR_SEMANTICS_V1",
    "AR_SEMANTICS_V2_LANE_ANCHORED",
    "AgentOutcome",
    "AgentSlot",
    "AgyInspiredTopology",
    "IslandsTopology",
    "LaneDiversityConfig",
    "MAX_STARTUP_BRIEF_BYTES",
    "ParallelRelayTopology",
    "SingleAgentTopology",
    "SlotContextBundle",
    "SpecialistRolesTopology",
    "SwarmDiversityMode",
    "SwarmTopology",
    "TOPOLOGIES",
    "TopologyConfig",
    "TopologyProvenance",
    "TopologyState",
    "TournamentSynthTopology",
    "build_builtin_skill",
    "build_slot_context_bundle",
    "default_topology_skills",
    "get_topology",
    "list_topologies",
    "materialize_sandbox_skill_scripts",
    "parse_lane_diversity_config",
    "parse_swarm_diversity_mode",
    "resolve_ar_semantics_version",
    "topology_provenance",
]

TOPOLOGIES: Mapping[str, type[SwarmTopology]] = {
    SingleAgentTopology.name: SingleAgentTopology,
    ParallelRelayTopology.name: ParallelRelayTopology,
    AgyInspiredTopology.name: AgyInspiredTopology,
    IslandsTopology.name: IslandsTopology,
    SpecialistRolesTopology.name: SpecialistRolesTopology,
    TournamentSynthTopology.name: TournamentSynthTopology,
}

_TOPOLOGY_ALIASES: Mapping[str, str] = {
    "ar-single": "single",
    "autoresearch": "single",
    "ar-swarm": "parallel-relay",
    "autoresearch-swarms": "parallel-relay",
    "island": "islands",
    "agy": "agy-inspired",
}


def get_topology(name: str, *, options: Mapping[str, object] | None = None) -> SwarmTopology:
    """Resolve a topology name or canonical alias to a SwarmTopology instance."""
    key = (name or "").strip().lower().replace("_", "-")
    key = _TOPOLOGY_ALIASES.get(key, key)
    cls = TOPOLOGIES.get(key)
    if cls is None:
        valid = ", ".join(sorted(TOPOLOGIES))
        raise ValueError(f"Unknown swarm topology {name!r}; available: {valid}")
    topo = cls()
    return topo.configured(options) if options is not None else topo


def list_topologies() -> list[tuple[str, str]]:
    """Return `(spec_id, description)` tuples for every registered topology."""
    return [(cls().provenance().spec_id, cls.description) for cls in TOPOLOGIES.values()]
