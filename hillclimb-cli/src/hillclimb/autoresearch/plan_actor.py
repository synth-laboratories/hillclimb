"""Prepare, dispatch, and observe one Temper actor slot."""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from ..candidate_handoff import CandidateHandoff
from ..config_toml import WriteMaskViolation
from ..request.pillars import FormatConstraints
from ..request.plan_types import ResolvedRunPlan
from .plan_progress import PlanProgress
from .plan_seed import abandoned_result
from .proposers import (
    ProposerFn,
    apply_proposal_usage,
    policy_sha,
    propose_candidate,
)
from .sandboxes.research_mailbox import ResearchHooks
from .target import (
    AutoresearchTarget,
    HarborTargetAdapter,
    TargetEvalResult,
    TargetEvalStatus,
)
from .topologies import AgentSlot, TopologyState, materialize_sandbox_skill_scripts
from .topologies.base import SwarmTopology

__all__ = ["evaluate_plan_actor"]


def _check_format_constraints(
    candidate: Mapping[str, str], fmt: FormatConstraints | None
) -> str | None:
    if fmt is None:
        return None
    for lever_id, text in candidate.items():
        if fmt.characters_max is not None and len(text) > fmt.characters_max:
            return (
                f"format_characters_max:{lever_id} ({len(text)} > {fmt.characters_max})"
            )
        for ph in fmt.required_placeholders or ():
            if ph not in text:
                return f"missing_placeholder:{lever_id}:{ph}"
    return None


def evaluate_plan_actor(
    slot: AgentSlot,
    wave_num: int,
    lane_id: int,
    *,
    champion: Callable[[], tuple[str, Mapping[str, str], float | None]],
    plan: ResolvedRunPlan,
    topology: SwarmTopology,
    topo_state: TopologyState,
    resolved_run_id: str,
    resolved_out: Path,
    work_root: Path,
    primary_sensor: str,
    minimize: bool,
    fmt_constraints: FormatConstraints | None,
    operator_guidance: Sequence[Mapping[str, Any]],
    with_operator_guidance: Callable[[AgentSlot], AgentSlot],
    effective_proposer: ProposerFn | None,
    adapter: AutoresearchTarget,
    adapter_supports_progress: bool,
    progress: PlanProgress,
    research: ResearchHooks | None,
    mark_search_started: Callable[[], None],
    craftax_checkpoints: bool,
    craftax_handoff: bool,
    swarm_verification: bool,
    verification_reserve_seconds: Callable[[], float],
    slot_stop: threading.Event,
    handoff_lock: threading.Lock,
    accepting_handoffs: Callable[[], bool],
    emit: Callable[[str, Mapping[str, object]], None],
    emit_handoff: Callable[[CandidateHandoff], None],
    queue_swarm_checkpoint: Callable[[CandidateHandoff], None],
    drain_notice: Callable[[], int | None],
    wall_drain_due: Callable[[], bool],
    hard_stop: Callable[[], bool],
    remaining_wall: Callable[[], float],
    evaluate_slot: Callable[..., TargetEvalResult],
) -> tuple[AgentSlot, dict[str, str], TargetEvalResult, str | None]:
    from ..mcp_server.agent_slot import build_slot_manifest
    from ..mcp_server.slot_board import write_slot_bundle_manifest

    if wall_drain_due():
        _, champion_map, _ = champion()
        reason = "Wall drain prevents actor dispatch"
        return slot, dict(champion_map), abandoned_result(champion_map, reason), None
    slot_work_dir = work_root / slot.tag
    slot_work_dir.mkdir(parents=True, exist_ok=True)
    ctx_bundle = topology.project_slot_context(
        slot,
        plan,
        topo_state,
        wave_num=wave_num,
        run_id=resolved_run_id,
    )
    materialize_sandbox_skill_scripts(
        ctx_bundle.visible_skills,
        slot_work_dir,
        allow_skill_scripts=plan.allow_skill_scripts,
        allow_shell_in_sandbox=plan.allow_shell_in_sandbox,
    )
    temper_boxes_db = os.environ.get("HILLCLIMB_TEMPER_BOXES_DB", "").strip() or None
    champion_id, _, champion_score = champion()
    slot_manifest = build_slot_manifest(
        context_bundle=ctx_bundle,
        run_dir=resolved_out,
        objectives={"primary": primary_sensor, "minimize": minimize},
        constraints={
            "format": (
                {
                    "characters_max": fmt_constraints.characters_max,
                    "required_placeholders": list(
                        fmt_constraints.required_placeholders or ()
                    ),
                }
                if fmt_constraints is not None
                else None
            )
        },
        preferences={
            "posture": plan.posture.value,
            "guidance": [
                *(g.text for g in plan.guidance),
                *(str(entry["text"]) for entry in operator_guidance),
            ],
        },
        questions_max=plan.questions_max,
        champion={"val_score": champion_score, "policy_id": champion_id},
        workspace_root=slot_work_dir,
        temper_boxes_db=temper_boxes_db,
    )
    _, slot_token = write_slot_bundle_manifest(
        resolved_out, slot_manifest=slot_manifest
    )
    bound_slot = with_operator_guidance(
        replace(
            slot,
            slot_token=slot_token,
            startup_brief=ctx_bundle.startup_brief,
            timeout_sec=min(slot.timeout_sec, max(5, int(remaining_wall()))),
        )
    )

    _, champion_map, _ = champion()
    base = dict(champion_map)
    if bound_slot.seed_policy_code and base:
        base[next(iter(base))] = bound_slot.seed_policy_code
    candidate, proposal, settled = propose_candidate(
        effective_proposer, bound_slot, base, topo_state, wave_num
    )
    if settled is not None:
        return bound_slot, base, settled, None
    changed = {k: v for k, v in candidate.items() if base.get(k) != v}
    if changed and (
        plan.write_mask.restrict_to_mutable or plan.write_mask.locked_levers
    ):
        try:
            plan.write_mask.validate_patch(changed)
        except WriteMaskViolation as exc:
            return (
                bound_slot,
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
                        diagnostics=(str(exc),),
                        metadata={"write_mask_refused": True, "evaluation_charge_micros": 0},
                    ),
                    proposal,
                ),
                f"write_mask:{exc}",
            )
    fmt_err = _check_format_constraints(candidate, fmt_constraints)
    if fmt_err is not None:
        return (
            bound_slot,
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
                    diagnostics=(fmt_err,),
                    metadata={"constraint_disqualified": fmt_err, "evaluation_charge_micros": 0},
                ),
                proposal,
            ),
            fmt_err,
        )

    def _on_slot_progress(payload: dict[str, Any]) -> None:
        if handoff := CandidateHandoff.parse(payload.get("candidate_handoff")):
            with handoff_lock:
                if not accepting_handoffs():
                    return
                stopped = hard_stop()
                if stopped and handoff.state != "saved":
                    return
                emit_handoff(handoff)
                if (
                    research is not None
                    and craftax_checkpoints
                    and handoff.state == "saved"
                ):
                    evidence = f"public-candidates/{handoff.slot_tag}/{handoff.attempt}-{handoff.policy_sha256}/summary.json"
                    research.board.record_candidate(
                        handoff.slot_tag,
                        handoff.policy_sha256,
                        handoff.attempt,
                        evidence,
                    )
                    path = resolved_out / evidence
                    try:
                        report = json.loads(path.read_bytes())
                        if isinstance(report, dict):
                            research.board.measure_public(
                                attempt=handoff.slot_tag,
                                candidate=handoff.policy_sha256,
                                evaluation_id=f"public-{handoff.slot_tag}-{handoff.attempt}",
                                evidence=evidence,
                                report=report,
                                evaluator_owned=False,
                            )
                            research.changed()
                    except (OSError, ValueError):
                        pass
                if stopped:
                    emit_handoff(
                        replace(
                            handoff,
                            state="skipped",
                            reason="Run stopped before sealed verification",
                        )
                    )
                elif swarm_verification and handoff.state == "saved":
                    queue_swarm_checkpoint(handoff)
            return
        if slot_stop.is_set():
            return
        if isinstance((drain_status := payload.get("drain_status")), Mapping):
            emit("drain_actor_status", {**drain_status, "slot_tag": bound_slot.tag})
            return
        if "evaluation_progress" in payload:
            progress.observe_evaluation(payload.get("evaluation_progress"))
            return
        progress.observe(bound_slot, step=wave_num, payload=payload)

    progress.start(
        bound_slot,
        step=wave_num,
        last_action="starting sandbox…",
        sandbox_phase="starting",
        on_before_insert=mark_search_started,
        proposal=proposal,
    )

    if adapter_supports_progress:
        slot_arguments: dict[str, Any] = (
            {"stop_event": slot_stop}
            if isinstance(adapter, HarborTargetAdapter)
            else {}
        )
        if craftax_handoff or swarm_verification:
            slot_arguments["remaining_wall"] = remaining_wall
            slot_arguments["verification_reserve_seconds"] = (
                verification_reserve_seconds()
            )
        if research is not None:
            slot_arguments["research"] = replace(
                research,
                starting_policy=policy_sha(base),
                role=bound_slot.role,
                lane=f"worker-{lane_id}",
            )
        if swarm_verification:
            slot_arguments["checkpoint_only"] = True
            slot_arguments["drain_notice"] = drain_notice
        res = evaluate_slot(
            bound_slot,
            candidate,
            work_dir=slot_work_dir,
            step=wave_num,
            on_progress=_on_slot_progress,
            **slot_arguments,
        )
    else:
        res = evaluate_slot(
            bound_slot, candidate, work_dir=slot_work_dir, step=wave_num
        )
    return bound_slot, candidate, apply_proposal_usage(res, proposal), None
