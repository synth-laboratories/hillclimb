"""Prepare a legacy AR runtime and evaluate one candidate with its write mask."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from ..config_toml import WriteMaskViolation
from ..removed_knobs import derived_step_bound
from .plan_seed import settle_slot_llm_cost, slot_metered_spend_unknown
from .proposers import (
    ProposerFn,
    apply_proposal_usage,
    policy_sha,
    propose_candidate,
)
from .request import OptimizationRequest
from .scaler import compute_adaptive_plan
from .target import AutoresearchTarget, TargetEvalResult, TargetEvalStatus
from .topologies import AgentSlot, TopologyConfig, TopologyState
from .topologies.base import SwarmTopology

__all__ = [
    "add_optional_usd",
    "evaluate_legacy_slot",
    "prepare_run_directory",
    "resolve_legacy_topology",
    "settle_legacy_slot_llm_cost",
]


def add_optional_usd(current: float | None, delta: float | None) -> float | None:
    """Add a USD amount to a running total; an unknown amount leaves the total as is."""
    if delta is None:
        return current
    return round((current or 0.0) + float(delta), 6)


def settle_legacy_slot_llm_cost(
    res: TargetEvalResult,
    model: str,
    *,
    is_loopback: bool,
    target_metered: bool | None = None,
    evaluation_route: str | None = None,
) -> tuple[float | None, bool]:
    """A legacy slot's LLM charge and whether it leaves the run's spend unknown.

    Mirrors the plan runner: the proposal and evaluation sides are priced
    separately (tokens are estimated), and an unknown charge on a metered
    proposer or metered evaluator marks spend unknown instead of counting it as $0.
    """
    charge = settle_slot_llm_cost(res, model, is_loopback=is_loopback, pre_disq=None)
    return charge.cost_usd, slot_metered_spend_unknown(
        res,
        model,
        charge,
        is_loopback=is_loopback,
        target_metered=target_metered,
        evaluation_route=evaluation_route,
    )


def prepare_run_directory(
    request: OptimizationRequest, output_dir: Path | None, resolved_run_id: str
) -> Path:
    resolved_out = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else (
            request.output_dir.resolve()
            if request.output_dir is not None
            else (
                Path(
                    os.environ.get("HILLCLIMB_HOME", Path.home() / ".hillclimb")
                ).expanduser()
                / "runs"
                / resolved_run_id
            ).resolve()
        )
    )
    resolved_out.mkdir(parents=True, exist_ok=True)
    return resolved_out


def resolve_legacy_topology(
    request: OptimizationRequest, topology: SwarmTopology
) -> TopologyConfig:
    wave_bound = request.steps or derived_step_bound(request.max_wall_seconds)
    if request.auto_scale:
        plan = compute_adaptive_plan(
            topology=topology.name,
            max_wall_seconds=request.max_wall_seconds,
            max_cost_usd=request.max_cost_usd,
            sandbox_provider=request.sandbox_provider,
            explicit_workers=request.workers,
            explicit_steps=wave_bound,
            explicit_timeout_sec=request.agent_timeout_sec,
            explicit_models=request.models,
            stop_on_root_verified=request.stop_on_root_verified,
        )
        eff_workers, eff_steps, eff_timeout, eff_models = (
            plan.workers,
            plan.steps,
            plan.agent_timeout_sec,
            plan.models,
        )
    else:
        eff_workers, eff_steps, eff_timeout, eff_models = (
            request.workers,
            wave_bound,
            request.agent_timeout_sec,
            request.models,
        )

    return TopologyConfig(
        models=eff_models,
        effort=request.effort,
        workers=1 if topology.name == "single" else max(1, eff_workers),
        steps=max(1, eff_steps),
        agent_timeout_sec=eff_timeout,
        max_cost_usd=request.max_cost_usd,
        options=request.topology_options,
    )


def evaluate_legacy_slot(
    slot: AgentSlot,
    step: int,
    *,
    champion_map: Mapping[str, str],
    effective_proposer: ProposerFn | None,
    topo_state: TopologyState,
    write_mask: Any,
    target: AutoresearchTarget,
    work_root: Path,
    evaluation_limits: Mapping[str, Any],
) -> tuple[AgentSlot, dict[str, str], TargetEvalResult]:
    base = dict(champion_map)
    if slot.seed_policy_code and base:
        first_key = next(iter(base))
        base[first_key] = slot.seed_policy_code
    candidate, proposal, settled = propose_candidate(
        effective_proposer, slot, base, topo_state, step
    )
    if settled is not None:
        return slot, base, settled
    if write_mask is not None:
        changed = {k: v for k, v in candidate.items() if base.get(k) != v}
        if changed:
            try:
                write_mask.validate_patch(changed)
            except WriteMaskViolation as exc:
                return (
                    slot,
                    candidate,
                    apply_proposal_usage(
                        TargetEvalResult(
                            status=TargetEvalStatus.REJECTED,
                            score=None,
                            raw_score=None,
                            passed=False,
                            wall_seconds=0.0,
                            candidate_map=dict(candidate),
                            artifact_sha256=policy_sha(candidate),
                            diagnostics=(f"write_mask refused {slot.tag}: {exc}",),
                            metadata={"write_mask_refused": True, "evaluation_charge_micros": 0},
                        ),
                        proposal,
                    ),
                )
    res = target.evaluate_slot(
        slot, candidate, work_dir=work_root / slot.tag, step=step, **evaluation_limits
    )
    raw_target_metered = getattr(target, "evaluation_metered", None)
    if isinstance(raw_target_metered, bool) and "evaluation_metered" not in res.metadata:
        res = replace(res, metadata={**res.metadata, "evaluation_metered": raw_target_metered})
    return slot, candidate, apply_proposal_usage(res, proposal)
