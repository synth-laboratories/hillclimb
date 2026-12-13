"""Select the final champion and publish the Temper run result."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Optional

from ..config_toml import ObjectiveCandidate, select_champion
from ..evaluation_progress import EvaluationProgress
from ..request.errors import MeasuredU64
from ..request.plan_types import ResolvedRunPlan
from ..sdk.heldout import HeldoutStatus, copy_heldout_error, format_heldout_unavailable_log
from ..sdk.receipt import RunReceipt
from .daemon_bridge import _atomic_write_bytes
from .plan_setup import to_legacy_objectives_cfg
from .research_log import ResearchLogTree
from .sandboxes.research_mailbox import ResearchHooks
from .specialty_log import SpecialtyRunLog
from .target_types import TargetEvalResult, TargetEvalStatus
from .topologies import AgentOutcome

__all__ = [
    "SPEND_UNKNOWN_REASON",
    "build_candidate_row",
    "extract_slot_summary",
    "finite_wall_seconds",
    "publish_plan_result",
    "select_plan_champion",
    "settlement_event_annotations",
    "write_plan_research_log",
]

SPEND_UNKNOWN_REASON = "spend_unknown"
SPEND_UNKNOWN_NEXT_ACTION = (
    "Inspect model_usage (unpriced_calls) in summary.json, then add a price for the route or "
    "start a new run on a priced route; the unknown charge stays recorded as unknown."
)


def terminal_status(stop_reason: Optional[str]) -> str:
    """`failed` when every lane kept crashing; `cancelled` on cancel; otherwise `completed`."""
    return {"cancelled": "cancelled", "lane_failures": "failed"}.get(
        stop_reason or "", "completed"
    )


def finite_wall_seconds(wall_seconds: object) -> Optional[float]:
    """Return `wall_seconds` rounded to 2 decimal places when finite numeric, else None."""
    if (
        isinstance(wall_seconds, (int, float))
        and not isinstance(wall_seconds, bool)
        and math.isfinite(float(wall_seconds))
    ):
        return round(float(wall_seconds), 2)
    return None


def extract_slot_summary(
    res: TargetEvalResult,
    *,
    proposal_refusal: Optional[str] = None,
) -> Optional[str]:
    """Extract the operator-facing one-line summary for a settled candidate row."""
    raw_summary = res.metadata.get("hypothesis_summary")
    summary = (
        raw_summary.strip()
        if isinstance(raw_summary, str) and raw_summary.strip()
        else None
    )
    if isinstance(proposal_refusal, str):
        return f"Proposal refused: {proposal_refusal}"
    if res.status in {TargetEvalStatus.FAILED, TargetEvalStatus.TIMED_OUT}:
        verdict_detail = res.metadata.get("verifier_error")
        if isinstance(verdict_detail, str) and verdict_detail:
            return verdict_detail
        if summary is None:
            return " ".join(res.diagnostics)
    return summary


def build_candidate_row(
    *,
    candidate_id: str,
    score: Optional[float],
    status: str,
    role: str,
    slot_tag: str,
    step: int,
    promoted: bool,
    wall_seconds: object,
    cost_usd: Optional[float],
    summary: Optional[str],
) -> dict[str, Any]:
    """Construct one visual candidate ledger row."""
    return {
        "candidate_id": candidate_id,
        "score": score,
        "status": status,
        "role": role,
        "slot_tag": slot_tag,
        "step": step,
        "promoted": promoted,
        "wall_seconds": finite_wall_seconds(wall_seconds),
        "cost_usd": cost_usd,
        "summary": summary,
    }


def select_plan_champion(
    plan: ResolvedRunPlan,
    champion_id: str,
    champion_map: dict[str, str],
    champion_score: float | None,
    *,
    feasible_ids: set[str],
    critic_accepted: set[str],
    candidates_by_id: Mapping[str, Mapping[str, str]],
    metrics_by_id: Mapping[str, Mapping[str, float]],
    initial_map: Mapping[str, str],
    seed_policy_id: str,
    seed_score: float | None,
    disqualified_count: int,
    write_mask_refusals: int,
) -> tuple[str, dict[str, str], float | None, bool, tuple[str, ...], list[str]]:
    # Multi-objective champion selection exclusively over feasible candidates (falling back to seed)
    obj_cfg = to_legacy_objectives_cfg(plan)
    # Final selection never promotes a candidate the critic did not review and accept.
    allowed_ids = critic_accepted | {seed_policy_id}
    eligible_ids = sorted(cid for cid in feasible_ids if cid in allowed_ids)
    feasible_non_seed = [cid for cid in eligible_ids if cid != seed_policy_id]
    has_non_seed = any(cid != seed_policy_id for cid in candidates_by_id) or any(
        cid != seed_policy_id for cid in feasible_ids
    )
    rejected_to_seed = (disqualified_count + write_mask_refusals) > 0 or has_non_seed
    if not feasible_non_seed and rejected_to_seed:
        return (
            seed_policy_id,
            dict(initial_map),
            seed_score,
            True,
            (seed_policy_id,),
            feasible_non_seed,
        )
    usable = [
        ObjectiveCandidate(
            candidate_id=cid,
            metrics=metrics_by_id[cid],
            is_seed=(cid == seed_policy_id),
        )
        for cid in eligible_ids
        if cid in metrics_by_id
        and (cid in candidates_by_id or cid == seed_policy_id)
        and all(spec.name in metrics_by_id[cid] for spec in obj_cfg.objectives)
    ]
    if usable:
        sel = select_champion(usable, obj_cfg, seed_id=seed_policy_id)
        champion_id = sel.candidate_id
        champion_map = (
            dict(candidates_by_id[champion_id])
            if champion_id in candidates_by_id
            else dict(initial_map)
        )
        # Preserve the raw primary objective metric instead of weighted-sum's
        # min-max normalized ranking score (which collapses the winner to 1.0).
        champion_score = float(sel.metrics[obj_cfg.primary])
        fell_back = sel.fell_back_to_seed or (
            rejected_to_seed and not any(not cand.is_seed for cand in usable)
        )
        frontier = sel.frontier
    else:
        champion_id = seed_policy_id
        champion_map = dict(initial_map)
        champion_score = seed_score
        fell_back = rejected_to_seed
        frontier = (seed_policy_id,)
    return (
        champion_id,
        champion_map,
        champion_score,
        fell_back,
        frontier,
        feasible_non_seed,
    )


def settlement_event_annotations(
    result: TargetEvalResult, temper: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Project optional evidence shared by settled events and outcomes."""
    annotations: dict[str, Any] = {}
    if temper is not None:
        annotations["temper"] = dict(temper)
    if result.status is TargetEvalStatus.REJECTED and result.rejection_reason is not None:
        annotations["rejection_reason"] = result.rejection_reason
    launch_error = result.metadata.get("agent_launch_error")
    if isinstance(launch_error, str) and launch_error:
        annotations["detail"] = launch_error
    return annotations


def write_plan_research_log(
    resolved_out: Path,
    *,
    plan: ResolvedRunPlan,
    resolved_run_id: str,
    target_name: str,
    topology_spec: str,
    seed_policy_id: str,
    seed_score: float | None,
    outcomes: Sequence[AgentOutcome],
    champion_id: str,
    champion_score: float | None,
    stop_reason: str,
    steps_completed: int,
    heldout_status: HeldoutStatus | None = None,
    heldout_error: Mapping[str, object] | None = None,
    ar_semantics_version: str | None = None,
) -> None:
    if plan.include_research_log:
        eff_semantics = ar_semantics_version or plan.ar_semantics_version
        rlog = ResearchLogTree(resolved_out / "research_log.jsonl")
        root_entry = rlog.append(
            "run_start",
            f"{target_name} — {topology_spec}",
            text=f"run_id={resolved_run_id} optimizer_type={plan.optimizer_type.value} algo={plan.algorithm}",
            score=seed_score,
            meta={
                "run_id": resolved_run_id,
                "optimizer_type": plan.optimizer_type.value,
                "target": target_name,
                "topology_spec": topology_spec,
                **({"ar_semantics_version": eff_semantics} if eff_semantics is not None else {}),
            },
        )
        rlog.append(
            "observation",
            f"seed ({seed_policy_id[:15]})",
            parent_id=root_entry.entry_id,
            score=seed_score,
            text=f"seed_policy_id={seed_policy_id}",
        )
        for out in outcomes:
            out_wall = (
                round(float(out.wall_seconds), 2)
                if isinstance(out.wall_seconds, (int, float))
                and not isinstance(out.wall_seconds, bool)
                and math.isfinite(float(out.wall_seconds))
                else None
            )
            entry_text = (
                out.rejection_reason or out.summary or f"step={out.step} status={out.status}"
            )
            rlog.append(
                "experiment",
                f"{out.tag} ({out.role})",
                parent_id=root_entry.entry_id,
                author=out.tag,
                role=out.role,
                model=out.model,
                step=out.step,
                score=out.score,
                text=entry_text,
                meta={
                    "cost_usd": out.cost_usd,
                    "wall_s": out.wall_seconds,
                    "wall_seconds": out_wall,
                    "status": out.status,
                    "summary": out.summary,
                    **({"rejection_reason": out.rejection_reason} if out.rejection_reason else {}),
                },
            )
        summary_text = f"stop_reason={stop_reason} steps={steps_completed}"
        summary_meta: dict[str, object] | None = None
        if heldout_status is not None:
            summary_meta = {"heldout_status": heldout_status.value}
            if heldout_error is not None:
                summary_meta["heldout_error"] = copy_heldout_error(heldout_error)
                summary_text = f"{summary_text} {format_heldout_unavailable_log(heldout_error)}"
        rlog.append(
            "summary",
            f"champion ({champion_id[:15]})",
            parent_id=root_entry.entry_id,
            score=champion_score,
            text=summary_text,
            meta=summary_meta,
        )
        rlog.write_markdown(
            resolved_out / "RESEARCH_LOG.md",
            header=f"Research Log — {plan.algorithm} ({topology_spec})",
        )


def publish_plan_result(
    *,
    plan: ResolvedRunPlan,
    resolved_out: Path,
    resolved_run_id: str,
    topology_name: str,
    topology_spec: str,
    ar_semantics_version: str | None = None,
    stop_reason: str,
    run_log: SpecialtyRunLog | None,
    research: ResearchHooks | None,
    emit: Callable[[str, Mapping[str, object]], None],
    write_live_visuals: Callable[[str], None],
    latest_evaluation: EvaluationProgress | None,
    temper_snapshot: Mapping[str, object] | None,
    cleanup_confirmed: bool,
    target_identity: dict[str, object] | None,
    champion_id: str,
    champion_map: dict[str, str],
    champion_score: float | None,
    seed_was_str: bool,
    seed_score: float | None,
    heldout_score: float | None,
    seed_heldout_score: float | None,
    val_scores: dict[str, float],
    heldout_status: HeldoutStatus | None = None,
    heldout_error: Mapping[str, object] | None = None,
    spent_measured: MeasuredU64,
    tokens_measured: MeasuredU64,
    steps_completed: int,
    metric_calls: int,
    frontier: tuple[str, ...],
    metrics_by_id: dict[str, dict[str, float]],
    candidates_by_id: dict[str, dict[str, str]],
    fell_back: bool,
    disqualified_count: int,
    write_mask_refusals: int,
    saw_tokens: bool,
    input_tokens_acc: int,
    cached_tokens_acc: int,
    output_tokens_acc: int,
    tokens_acc: int,
    metered_spend_unknown: bool,
    llm_micros: int,
    sb_micros: int,
    measured_spend_usd: Callable[[], float | None],
    model_usage: Callable[[], list[dict[str, Any]]],
) -> RunReceipt:
    best_cand: dict[str, str] | str = (
        champion_map[next(iter(champion_map))]
        if seed_was_str and len(champion_map) == 1
        else dict(champion_map)
    )
    plain_heldout_error = copy_heldout_error(heldout_error)
    if run_log is not None:
        if plain_heldout_error is not None:
            run_log.phase(
                "heldout",
                format_heldout_unavailable_log(plain_heldout_error),
                heldout_status=heldout_status.value if heldout_status is not None else None,
                heldout_error=plain_heldout_error,
            )
        champ_txt = "none" if champion_score is None else f"{champion_score:.4f}"
        run_log.phase(
            "stopped",
            f"run stopped: reason={stop_reason} champion={champ_txt} steps={steps_completed}",
            stop_reason=stop_reason,
            champion_score=champion_score,
        )
    if research is not None:
        research.board.close()
        research.changed()
    final_phase = terminal_status(stop_reason)
    resolved_semantics = ar_semantics_version or plan.ar_semantics_version
    needs_spend_next_action = stop_reason == SPEND_UNKNOWN_REASON or metered_spend_unknown
    emit(
        "completed",
        {
            "status": final_phase,
            "step": steps_completed,
            "policy_id": champion_id,
            "val_score": champion_score,
            "reason": stop_reason,
            **(
                {"ar_semantics_version": resolved_semantics}
                if resolved_semantics is not None
                else {}
            ),
            **(
                {"next_action": SPEND_UNKNOWN_NEXT_ACTION}
                if needs_spend_next_action
                else {}
            ),
            **(
                {"heldout_status": heldout_status.value}
                if heldout_status is not None
                else {}
            ),
            **(
                {"heldout_error": plain_heldout_error}
                if plain_heldout_error is not None
                else {}
            ),
        },
    )
    skills_read_ids: tuple[str, ...] = ()
    from ..mcp_server.slot_board import SlotBoardStore, resolve_research_board_path

    slot_db = resolve_research_board_path(resolved_out)
    if slot_db.is_file():
        store = SlotBoardStore(slot_db)
        try:
            skills_read_ids = store.distinct_skills_read()
        finally:
            store.close()
    from ..mcp_server.index_ledger import run_index_spend_line

    index_spend = run_index_spend_line(resolved_out, granted=plan.allow_index_search)

    receipt = RunReceipt(
        run_id=resolved_run_id,
        status=final_phase,
        algorithm=plan.algorithm,
        topology=topology_name,
        topology_spec_id=topology_spec,
        best_candidate=best_cand,
        best_candidate_map=champion_map,
        champion_policy_id=champion_id,
        seed_score=seed_score,
        best_score=champion_score,
        val_scores=val_scores,
        heldout_score=heldout_score,
        seed_heldout_score=seed_heldout_score,
        spent_usd_micros=spent_measured,
        tokens_used=tokens_measured,
        steps=steps_completed,
        metric_calls=metric_calls,
        stop_reason=stop_reason,
        pareto_frontier=frontier,
        objective_metrics=metrics_by_id,
        fell_back_to_seed=fell_back,
        disqualified_candidates=disqualified_count,
        write_mask_refusals=write_mask_refusals,
        run_directory=resolved_out,
        plan=plan,
        optimizer_type=plan.optimizer_type,
        skills_pinned=tuple(f"{s.skill_id}@{s.digest_sha256}" for s in plan.skills),
        skills_read=skills_read_ids,
        candidate_maps=candidates_by_id,
        index_spend=index_spend,
        target_identity=target_identity,
        heldout_status=heldout_status,
        heldout_error=plain_heldout_error,
        ar_semantics_version=resolved_semantics,
    )
    write_live_visuals(final_phase)
    spend_known = not metered_spend_unknown and spent_measured.state == "measured"
    if spend_known:
        raw_combined = measured_spend_usd()
        combined_spend_usd = (
            raw_combined
            if raw_combined is not None
            else (
                spent_measured.value / 1_000_000.0
                if spent_measured.value is not None
                else None
            )
        )
    else:
        combined_spend_usd = None
    spend_known = spend_known and combined_spend_usd is not None
    summary_spend_state = "final" if spend_known else "unavailable"
    summary_doc: dict[str, Any] = {
        "run_id": resolved_run_id,
        "status": final_phase,
        "algorithm": plan.algorithm,
        "topology": topology_name,
        "topology_spec_id": topology_spec,
        **(
            {"ar_semantics_version": resolved_semantics}
            if resolved_semantics is not None
            else {}
        ),
        "seed_score": seed_score,
        "best_score": champion_score,
        "heldout_score": heldout_score,
        "steps": steps_completed,
        "metric_calls": metric_calls,
        "input_tokens": input_tokens_acc if saw_tokens else None,
        "cached_tokens": cached_tokens_acc if saw_tokens else None,
        "output_tokens": output_tokens_acc if saw_tokens else None,
        "total_tokens": tokens_acc if saw_tokens else None,
        # Unknown is never shown as a total: the priced part is reported as a lower bound.
        "combined_spend_usd": combined_spend_usd,
        "priced_spend_lower_bound_usd": (llm_micros + sb_micros) / 1_000_000.0
        if metered_spend_unknown
        else None,
        "spend_state": summary_spend_state,
        "spend_reason_code": spent_measured.reason_code,
        "model_usage": model_usage(),
        "stop_reason": stop_reason,
        "cleanup_confirmed": cleanup_confirmed,
    }
    if needs_spend_next_action:
        summary_doc["next_action"] = SPEND_UNKNOWN_NEXT_ACTION
    if index_spend is not None:
        # Kept apart from combined_spend_usd: Index charges settle on the Synth org, not the provider.
        summary_doc["index_spend"] = index_spend
    if target_identity is not None:
        summary_doc["target_identity"] = target_identity
    if heldout_status is not None:
        summary_doc["heldout_status"] = heldout_status.value
    if plain_heldout_error is not None:
        summary_doc["heldout_error"] = plain_heldout_error
    if latest_evaluation is not None:
        summary_doc["evaluation_progress"] = latest_evaluation.to_payload()
    if temper_snapshot is not None:
        summary_doc["temper"] = dict(temper_snapshot)
    _atomic_write_bytes(
        resolved_out / "summary.json",
        (json.dumps(summary_doc, indent=2) + "\n").encode("utf-8"),
    )
    _atomic_write_bytes(
        resolved_out / "receipt.json",
        (json.dumps(receipt.to_dict(), indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )
    # The plan runtime can run without a daemon. Publish its terminal snapshot
    # after the receipt and visuals so a fresh local observer can open the run.
    status_doc = {
        "run_id": resolved_run_id,
        "status": final_phase,
        "algorithm_id": plan.algorithm,
        "algorithm_version": plan.algorithm_version,
        "optimizer_type": plan.optimizer_type.value,
        **(
            {"ar_semantics_version": resolved_semantics}
            if resolved_semantics is not None
            else {}
        ),
        "seed_score": seed_score,
        "spent_micros": spent_measured.value if spend_known else None,
        "spend_state": summary_spend_state,
        "cap_micros": plan.cost_usd_max_micros,
    }
    _atomic_write_bytes(
        resolved_out / "status.json",
        (json.dumps(status_doc, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )
    return receipt
