"""Dispatch the seed evaluation and retain its accounting evidence."""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Optional

from ..ar_phase import ARPhase
from ..client import LaunchRefusal
from ..logs import ExitCode
from ..provider_policy import SUBSCRIPTION_PROVIDERS
from ..typed_errors import ErrorCode
from . import slot_wait as _slot_wait
from .plan_progress import PlanProgress
from .pricing import estimate_agent_cost_usd
from .proposers import evaluation_charge_micros, evaluation_usage_micros, policy_sha
from .provenance import sandbox_provider_uses_sandbox
from .sandboxes.research_mailbox import ResearchHooks
from .specialty_log import SpecialtyRunLog
from .target import (
    AutoresearchTarget,
    HarborTargetAdapter,
    TargetEvalResult,
    TargetEvalStatus,
)
from .temper_checkpoint import TemperCheckpoint
from .topologies import AgentSlot

__all__ = [
    "SlotLLMSettlement",
    "UnpricedCharge",
    "abandoned_result",
    "candidate_metric_items",
    "evaluate_plan_seed",
    "evaluation_is_metered",
    "metered_route",
    "resolve_slot_llm_cost",
    "sandbox_spend_unknown_for_result",
    "seed_metered_spend_state",
    "settle_slot_llm_cost",
    "slot_metered_spend_unknown",
]

# Pricing markers in result metadata, never candidate metrics.
_NON_METRIC_KEYS = frozenset({"evaluation_charge_micros", "evaluation_metered"})


class UnpricedCharge(StrEnum):
    TOKENS = "tokens"
    UNMEASURED = "unmeasured"


@dataclass(frozen=True, slots=True)
class SlotLLMSettlement:
    """A complete charge, its measured contribution, and any missing charge evidence."""

    cost_usd: float | None
    priced_cost_usd: float | None
    unpriced: UnpricedCharge | None = None


def candidate_metric_items(res: TargetEvalResult) -> dict[str, float]:
    """Numeric result metadata that is a candidate metric (pricing markers excluded)."""
    return {
        str(key): float(value)
        for key, value in res.metadata.items()
        if key not in _NON_METRIC_KEYS
        and isinstance(value, (int, float))
        and not isinstance(value, bool)
    }


def metered_route(model: str, *, is_loopback: bool) -> bool:
    """A paid model route: not loopback, and not a subscription provider."""
    provider = model.split("/", 1)[0] if "/" in model else model
    return not is_loopback and provider not in SUBSCRIPTION_PROVIDERS


def abandoned_result(cand: Mapping[str, str], why: str) -> TargetEvalResult:
    return TargetEvalResult(
        status=TargetEvalStatus.REJECTED,
        score=None,
        raw_score=None,
        passed=False,
        wall_seconds=0.0,
        candidate_map=MappingProxyType(dict(cand)),
        artifact_sha256=policy_sha(dict(cand)),
        diagnostics=(why,),
        # No evaluation ran, so its LLM charge is a measured zero; a proposal
        # usage applied on top keeps its settled charge (SYN-6787).
        metadata={"evaluation_charge_micros": 0},
    )


def _proposal_split(
    res: TargetEvalResult, model: str
) -> Optional[tuple[TargetEvalResult, Optional[float]]]:
    """Separate an external proposal's usage from the evaluation's own usage.

    Returns the evaluation-only result and the proposal's charge in USD: the
    reported charge, else an estimate from its tokens, else ``None`` (unknown).
    """
    ev, pu = res.metadata.get("evaluation_usage"), res.metadata.get("proposal_usage")
    if not isinstance(ev, Mapping) or not isinstance(pu, Mapping):
        return None
    marker = {
        k: v
        for k, v in res.metadata.items()
        if k in {"evaluation_charge_micros", "evaluation_metered"}
    }
    evaluation = replace(
        res, input_tokens=ev.get("input_tokens"), cached_tokens=ev.get("cached_tokens"),
        output_tokens=ev.get("output_tokens"), llm_cost_usd=ev.get("llm_cost_usd"),
        llm_cost_micros=evaluation_usage_micros(ev), metadata=marker,
    )
    charge = pu.get("charge_micros")
    if charge is not None:
        return evaluation, charge / 1_000_000
    proposal_only = replace(
        evaluation, input_tokens=pu.get("input_tokens"), cached_tokens=pu.get("cached_tokens"),
        output_tokens=pu.get("output_tokens"), llm_cost_usd=None, llm_cost_micros=None, metadata={},
    )
    return evaluation, _result_llm_cost(proposal_only, model)


def _slot_llm_costs(res: TargetEvalResult, model: str) -> tuple[float | None, float | None]:
    """Project the complete charge and the priced components from one settlement."""
    split = _proposal_split(res, model)
    if split is None:
        cost = _result_llm_cost(res, model)
        return cost, cost
    evaluation, proposal_cost = split
    evaluation_cost = _result_llm_cost(evaluation, model)
    if evaluation_cost is None and evaluation_charge_micros(evaluation) == 0:
        evaluation_cost = 0.0
    if evaluation_cost is None:
        return None, proposal_cost
    if proposal_cost is None:
        return None, evaluation_cost
    combined = evaluation_cost + proposal_cost
    return combined, combined


def resolve_slot_llm_cost(res: TargetEvalResult, model: str) -> float | None:
    return _slot_llm_costs(res, model)[0]


def _result_llm_cost(res: TargetEvalResult, model: str) -> float | None:
    cost = res.llm_cost_usd
    has_tokens = (res.input_tokens is not None or res.output_tokens is not None) and (
        (res.input_tokens or 0) + (res.output_tokens or 0) > 0
    )
    if res.llm_cost_micros is not None and (res.llm_cost_micros != 0 or not has_tokens):
        return res.llm_cost_micros / 1_000_000
    if has_tokens and (cost is None or cost == 0.0):
        est_usd, _, _, _ = estimate_agent_cost_usd(
            {
                "n_input_tokens": res.input_tokens or 0,
                "n_cache_tokens": res.cached_tokens or 0,
                "n_output_tokens": res.output_tokens or 0,
            },
            model,
        )
        if est_usd is not None and (cost is None or est_usd > 0.0):
            cost = est_usd
    return cost



def settle_slot_llm_cost(
    res: TargetEvalResult, model: str, *, is_loopback: bool, pre_disq: str | None
) -> SlotLLMSettlement:
    """Preserve known usage while distinguishing complete and partial charges."""
    cost, priced = _slot_llm_costs(res, model)
    if cost is not None:
        return SlotLLMSettlement(cost, priced)
    if (res.input_tokens or 0) + (res.output_tokens or 0) > 0:
        return SlotLLMSettlement(None, priced, UnpricedCharge.TOKENS)
    if res.metadata.get("external_proposal"):
        return SlotLLMSettlement(None, priced, UnpricedCharge.UNMEASURED)
    if (
        pre_disq is None
        and not res.metadata.get("write_mask_refused")
        and evaluation_charge_micros(res) is None
        and (not is_loopback or res.metadata.get("evaluation_metered") is True)
    ):
        return SlotLLMSettlement(None, priced, UnpricedCharge.UNMEASURED)
    return SlotLLMSettlement(None, priced)


def evaluation_is_metered(
    res: TargetEvalResult,
    model: str,
    *,
    is_loopback: bool,
    target_metered: bool | None = None,
    evaluation_route: str | None = None,
) -> bool:
    """Whether the evaluation side of a slot runs on a billed/metered evaluator."""
    explicit = res.metadata.get("evaluation_metered")
    if isinstance(explicit, bool):
        return explicit
    if isinstance(target_metered, bool):
        return target_metered
    eval_model = res.metadata.get("evaluation_model")
    if isinstance(eval_model, str) and eval_model.strip():
        return metered_route(eval_model.strip(), is_loopback=is_loopback)
    if evaluation_route is not None:
        return metered_route(evaluation_route, is_loopback=is_loopback)
    return metered_route(model, is_loopback=is_loopback)


def slot_metered_spend_unknown(
    res: TargetEvalResult,
    model: str,
    charge: SlotLLMSettlement,
    *,
    is_loopback: bool,
    target_metered: bool | None = None,
    evaluation_route: str | None = None,
) -> bool:
    """Whether an unpriced slot leaves metered run spend unknown.

    Proposer metering comes from `model`; evaluation metering comes from the
    evaluator itself (metadata, target flag, or pinned executor route), never
    letting a subscription proposer mask an unknown charge from a billed evaluator.
    """
    if charge.unpriced is None:
        return False
    proposer_metered = metered_route(model, is_loopback=is_loopback)
    eval_metered = evaluation_is_metered(
        res,
        model,
        is_loopback=is_loopback,
        target_metered=target_metered,
        evaluation_route=evaluation_route,
    )
    split = _proposal_split(res, model)
    if split is not None:
        evaluation, proposal_cost = split
        evaluation_cost = _result_llm_cost(evaluation, model)
        if evaluation_cost is None and evaluation_charge_micros(evaluation) == 0:
            evaluation_cost = 0.0
        return (proposal_cost is None and proposer_metered) or (
            evaluation_cost is None and eval_metered
        )
    if res.metadata.get("proposer_error") is not None:
        return proposer_metered
    return eval_metered


def sandbox_spend_unknown_for_result(
    res: TargetEvalResult,
    *,
    uses_sandbox: bool,
    is_loopback: bool,
    skipped: bool = False,
) -> bool:
    """Return True when a metered sandbox evaluation completed without measuring compute cost."""
    if is_loopback or skipped or res.compute_cost_usd is not None:
        return False
    if res.metadata.get("write_mask_refused") or res.metadata.get("dispatch_blocked"):
        return False
    result_used_sandbox = sandbox_provider_uses_sandbox(
        res.metadata.get("sandbox_provider"), loopback=is_loopback
    )
    return uses_sandbox or result_used_sandbox


def seed_metered_spend_state(
    seed_eval: TargetEvalResult,
    seed_model: str,
    *,
    seed_llm_cost: float | None,
    seed_abandoned: bool,
    is_loopback: bool,
    target_metered: bool | None = None,
    evaluation_route: str | None = None,
    uses_sandbox: bool = False,
) -> tuple[bool, bool, bool]:
    """Return `(unpriced_tokens, unmeasured_llm_slot, metered_spend_unknown)` for seed."""
    unpriced_tokens = seed_llm_cost is None and bool(
        (seed_eval.input_tokens or 0) + (seed_eval.output_tokens or 0)
    )
    skipped_or_restored = seed_abandoned or seed_eval.diagnostics in {
        ("seed-restored:checkpoint",),
        ("seed-skipped:single-harbor-live",),
    }
    if skipped_or_restored:
        return unpriced_tokens, False, False
    seed_eval_metered = evaluation_is_metered(
        seed_eval,
        seed_model,
        is_loopback=is_loopback,
        target_metered=target_metered,
        evaluation_route=evaluation_route,
    )
    explicit_metered = (
        seed_eval.metadata.get("evaluation_metered") is True
        or target_metered is True
        or (evaluation_route is not None and metered_route(evaluation_route, is_loopback=is_loopback))
    )
    unmeasured_llm_slot = (
        seed_llm_cost is None
        and not unpriced_tokens
        and explicit_metered
        and evaluation_charge_micros(seed_eval) is None
    )
    sandbox_unknown = sandbox_spend_unknown_for_result(
        seed_eval,
        uses_sandbox=uses_sandbox,
        is_loopback=is_loopback,
    )
    metered_spend_unknown = (
        (unpriced_tokens and seed_eval_metered) or unmeasured_llm_slot or sandbox_unknown
    )
    return unpriced_tokens, unmeasured_llm_slot, metered_spend_unknown

def evaluate_plan_seed(
    seed_slot: AgentSlot,
    initial_map: Mapping[str, str],
    *,
    seed_policy_id: str,
    resume: TemperCheckpoint | None,
    adapter: AutoresearchTarget,
    live_single_harbor: bool,
    craftax_checkpoints: bool,
    adapter_supports_progress: bool,
    slot_stop: threading.Event,
    hard_stop: Callable[[], bool],
    remaining_wall: Callable[[], float],
    slot_timeout_seconds: int,
    progress: PlanProgress,
    research: ResearchHooks | None,
    run_log: SpecialtyRunLog | None,
    topology_spec: str,
    total_waves: int,
    emit: Callable[[str, Mapping[str, object]], None],
    evaluate_slot: Callable[..., TargetEvalResult],
    work_root: Path,
    abandoned_spend: _slot_wait.AbandonedSpend,
    is_loopback: bool,
    require_verified_seed: bool = False,
) -> tuple[AgentSlot, TargetEvalResult, bool]:
    seed_abandoned = False
    if resume is not None:
        # The seed was evaluated before the restart; its spend is restored with the meters.
        seed_eval = TargetEvalResult(
            status=TargetEvalStatus.OK,
            score=resume.seed_score,
            raw_score=resume.seed_score,
            passed=resume.seed_score is not None,
            wall_seconds=0.0,
            candidate_map=MappingProxyType(dict(initial_map)),
            artifact_code=next(iter(initial_map.values()), None),
            artifact_sha256=seed_policy_id,
            diagnostics=("seed-restored:checkpoint",),
        )
    elif live_single_harbor and not adapter.supports_baseline_verifier:
        seed_eval = TargetEvalResult(
            status=TargetEvalStatus.OK,
            score=None,
            raw_score=None,
            passed=False,
            wall_seconds=0.0,
            candidate_map=MappingProxyType(dict(initial_map)),
            artifact_code=next(iter(initial_map.values()), None),
            artifact_sha256=seed_policy_id,
            diagnostics=("seed-skipped:single-harbor-live",),
            metadata={"hypothesis_summary": "Baseline evaluation skipped"},
        )
    elif hard_stop():
        seed_abandoned = True
        seed_eval = abandoned_result(
            initial_map, "seed-abandoned:wall-expired-before-dispatch"
        )
    else:
        seed_slot = replace(
            seed_slot,
            timeout_sec=min(slot_timeout_seconds, max(5, int(remaining_wall()))),
        )
        emit("ar_phase", ARPhase.SEED.to_payload())
        if run_log is not None:
            run_log.phase(
                "seed",
                f"seed evaluation started (topology={topology_spec}, waves={total_waves})",
            )
        seed_arguments: dict[str, Any] = (
            {"stop_event": slot_stop}
            if isinstance(adapter, HarborTargetAdapter)
            else {}
        )
        if live_single_harbor:
            seed_arguments["baseline_only"] = True
            if research is not None and craftax_checkpoints:
                seed_arguments.update(research=research, remaining_wall=remaining_wall)
        elif isinstance(adapter, HarborTargetAdapter):
            seed_arguments["remaining_wall"] = remaining_wall
        seed_progress_lock = threading.Lock()
        seed_progress_open = True
        if adapter_supports_progress:

            def _on_seed_progress(payload: dict[str, Any]) -> None:
                with seed_progress_lock:
                    if not seed_progress_open or slot_stop.is_set():
                        return
                    if "evaluation_progress" in payload:
                        progress.observe_evaluation(payload.get("evaluation_progress"))
                        return
                    if "candidate_handoff" in payload or "drain_status" in payload:
                        # Public seed checkpoints are never promoted to accepted/champion verifier scores.
                        return
                    if (
                        "slot_tag" in payload
                        and payload.get("slot_tag") != seed_slot.tag
                    ):
                        return
                    progress.observe(seed_slot, step=0, payload=payload)

            seed_arguments["on_progress"] = _on_seed_progress
        progress.start(
            seed_slot,
            step=0,
            last_action="starting seed…",
            sandbox_phase="starting",
        )
        seed_pool = ThreadPoolExecutor(max_workers=1)
        seed_future = seed_pool.submit(
            evaluate_slot,
            seed_slot,
            initial_map,
            work_dir=work_root / "seed",
            step=0,
            **seed_arguments,
        )
        seed_abandoned = not _slot_wait.wait_for_slots(
            (seed_future,), should_stop=hard_stop
        )
        with seed_progress_lock:
            seed_progress_open = False
        _slot_wait.abandon_pool(seed_pool)
        seed_last_snap = progress.pop(seed_slot.tag)
        if seed_abandoned:
            abandoned_spend.collect(
                [_slot_wait.AbandonedSlot(seed_future, seed_slot.model, seed_last_snap)],
                strict=not is_loopback,
            )
        seed_eval = (
            abandoned_result(initial_map, "seed-abandoned:run-stopped")
            if seed_abandoned
            else seed_future.result()
        )
        if run_log is not None:
            run_log.candidate(
                slot_tag="seed",
                role="seed",
                model=seed_slot.model,
                step=0,
                candidate_id=seed_policy_id,
                candidate_map=initial_map,
                res=seed_eval,
                promoted=seed_eval.score is not None,
                champion_score=seed_eval.score,
            )
        if not seed_abandoned:
            if require_verified_seed and (
                seed_eval.status is not TargetEvalStatus.OK or seed_eval.score is None
            ):
                raise LaunchRefusal(
                    ErrorCode.AR_BASELINE_FAILED,
                    "The sealed baseline produced no verified score. "
                    "Inspect the run events and seed verifier logs before retrying.",
                    int(ExitCode.INFRA_UNAVAILABLE),
                )
            emit("ar_phase", ARPhase.AWAITING_SEARCH.to_payload())
    return seed_slot, seed_eval, seed_abandoned
