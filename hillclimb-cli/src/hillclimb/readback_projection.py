"""Canonical 4-surface readback payload projection shared by SDK, MCP, TUI, and Rex."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .direct_sandboxes import DirectSandboxReadState

if TYPE_CHECKING:
    from .tui_model import RunObservation

__all__ = [
    "directory_surface_state",
    "project_readback_payload",
]


def directory_surface_state(directory: Any) -> str:
    """Return single canonical surface state (`missing|empty|truncated|stale|refused|...`)."""
    if directory is None:
        return DirectSandboxReadState.MISSING.value
    conds = directory.surface_conditions
    if "stale" in conds:
        return DirectSandboxReadState.STALE.value
    return conds[0]


def project_readback_payload(obs: RunObservation) -> dict[str, Any]:
    """Build deterministic customer-safe readback payload matching MCP `inspect_run` and UI panels."""
    direct = obs.direct_sandboxes.to_payload() if obs.direct_sandboxes is not None else None
    services = obs.private_services.to_payload() if obs.private_services is not None else None
    scorer = obs.scorer_readiness.to_payload() if obs.scorer_readiness is not None else None
    trials = obs.trial_comparisons.to_payload() if obs.trial_comparisons is not None else None

    return {
        "observation_cursor": obs.event_seq,
        "direct_sandbox_custody": direct,
        "private_sandbox_services": services,
        "scorer_readiness": scorer,
        "trial_comparisons": trials,
        "resource_cursors": {
            "direct_sandboxes": obs.direct_sandboxes.next_after if obs.direct_sandboxes is not None else None,
            "private_services": obs.private_services.next_after if obs.private_services is not None else None,
            "scorer_readiness": obs.scorer_readiness.next_after if obs.scorer_readiness is not None else None,
            "trial_comparisons": obs.trial_comparisons.next_after if obs.trial_comparisons is not None else None,
        },
        "readback_states": {
            "direct_sandboxes": directory_surface_state(obs.direct_sandboxes),
            "private_services": directory_surface_state(obs.private_services),
            "scorer_readiness": directory_surface_state(obs.scorer_readiness),
            "trial_comparisons": directory_surface_state(obs.trial_comparisons),
        },
    }
