"""Proposer contract for the legacy autoresearch loop plus the deterministic $0 loopback proposer."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .topologies import AgentSlot, TopologyState

__all__ = ["ProposerFn", "default_loopback_proposer", "normalize_proposal", "policy_sha"]

ProposerFn = Callable[
    ["AgentSlot", Mapping[str, str], "TopologyState", int],
    Mapping[str, str] | str,
]

_LOOPBACK_STRATEGIES: tuple[str, ...] = (
    "structured planner with explicit verify checks",
    "optimize cache reuse and structured verify invariants",
    "adversarial edge-case verify with deterministic planner",
    "architect clean modular state and optimize verify path",
)


def policy_sha(candidate: Mapping[str, str]) -> str:
    raw = json.dumps(dict(sorted(candidate.items())), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def default_loopback_proposer(
    slot: AgentSlot,
    base_candidate: Mapping[str, str],
    state: TopologyState,
    step: int,
) -> dict[str, str]:
    """Deterministic $0 proposer for loopback tests and dry runs (never touches network)."""
    del state
    updated = dict(base_candidate)
    if not updated:
        updated["stage2_system"] = ""
    first_key = next(iter(updated))
    idx = (step + len(slot.tag) + sum(ord(ch) for ch in slot.role)) % len(_LOOPBACK_STRATEGIES)
    strategy = _LOOPBACK_STRATEGIES[idx]
    existing = updated[first_key].rstrip()
    updated[first_key] = f"{existing}\n[{slot.tag}/{slot.role}/step-{step}] {strategy}\n".lstrip("\n")
    return updated


def normalize_proposal(
    raw: Mapping[str, str] | str,
    base_candidate: Mapping[str, str],
) -> dict[str, str]:
    if isinstance(raw, str):
        first_key = next(iter(base_candidate), "stage2_system")
        updated = dict(base_candidate)
        updated[first_key] = raw
        return updated
    if isinstance(raw, Mapping):
        updated = dict(base_candidate)
        for key, value in raw.items():
            updated[str(key)] = str(value)
        return updated
    raise TypeError(f"Proposer must return a string or mapping, got {type(raw).__name__}")
