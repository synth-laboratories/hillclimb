"""Capture, open-evidence, compare, and lifecycle handlers for `TuiMcpBridge`."""

from __future__ import annotations

import logging
import math
import re
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import httpx

from .. import bench, launcher
from ..client import HillclimbError
from ..diagnostics_log import format_diagnostic_fields
from ..domain.run_projection import project_run
from ..gateway_observation import ObservationRateLimit
from ..logs import PreflightError
from ..readback_projection import project_readback_payload
from ..spend_authority import get_reconcile_merge_trace
from ..tui_model import (
    FieldAvailability,
    RunLifecycleState,
    RunObservation,
    TemperBoxSnapshot,
)
from ..tui_sources import observe_run_source, source_run_reference
from ..tui_synth_v1 import SynthV1RunSource
from .commands import (
    CancelRunCmd,
    PauseRunCmd,
    ResumeRunCmd,
    SteerRunCmd,
    execute_lifecycle_command,
)
from .evidence import EvidenceTarget, format_evidence_citation, infer_evidence_summary
from .mcp_tool_specs import CAPTURE_PANELS
from .mcp_tools_extended import compare_run_observations
from .pi_mode import compute_marginal_confidence, extract_pi_ledger_rows
from .run_header import extract_pause_reason, observation_age_seconds
from .sections import render_temper_boxes_panel
from .task_readiness import NON_TASK_UTILITY_DIRS, validate_task_workspace

__all__ = [
    "capture_panel_tool",
    "format_inspect_run_payload",
    "list_tasks_tool",
    "open_evidence_tool",
    "tool_compare_runs",
    "tool_control_or_steer",
    "validate_task_workspace",
]

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_LOGGER = logging.getLogger(__name__)


def tool_control_or_steer(bridge: Any, name: str, args: Mapping[str, Any]) -> dict[str, Any]:
    cmd = (
        {"pause": PauseRunCmd(), "resume": ResumeRunCmd(), "cancel": CancelRunCmd()}.get(
            str(args.get("action") or "").strip().lower()
        )
        if name == "control_run"
        else SteerRunCmd(
            message=str(args.get("message") or "").strip(),
            recipient=str(args.get("recipient") or "run").strip(),
        )
    )
    if name == "control_run" and cmd is None:
        raise ValueError(f"unsupported control action: {args.get('action')!r}")
    if isinstance(cmd, SteerRunCmd) and not cmd.message:
        raise ValueError("steer_run requires a non-empty message")
    src, should_close = bridge._resolve_target_source(str(args.get("run_id") or "").strip() or None)
    try:
        if not isinstance(src, SynthV1RunSource):
            raise ValueError(f"{name} requires a synth-v1 run source")
        assert cmd is not None
        r = execute_lifecycle_command(cmd, src)
        result = {
            "run_id": src.run_id,
            "command": r.command,
            "status": r.status,
            "detail": r.detail,
            "operation_id": r.operation_id,
        }
        if name == "control_run":
            result.update(
                run_reference=source_run_reference(src),
                request_status=r.request_status,
                run_state=r.run_state,
                pause_pending=r.pause_pending,
                execution_closed=r.execution_closed,
                accounting_final=r.accounting_final,
                cleanup_complete=r.cleanup_complete,
            )
            if bridge._hooks.apply_observation is not None:
                active_obs = bridge._hooks.get_observation()
                if active_obs is None or active_obs.summary.run_id == src.run_id:
                    try:
                        fresh_obs = observe_run_source(src, force=True)
                    except (HillclimbError, ObservationRateLimit, httpx.HTTPError, OSError, ValueError) as exc:
                        if _LOGGER.isEnabledFor(logging.WARNING):
                            _LOGGER.warning(
                                format_diagnostic_fields(
                                    "mcp.post_control_refresh_failed",
                                    run_id=src.run_id,
                                    endpoint=src.endpoint.url.rstrip("/"),
                                    origin=src.origin.value,
                                    source="control_run",
                                    code=type(exc).__name__,
                                    reason=(
                                        f"post-control observation refresh failed after {r.command}: {exc}"
                                    ),
                                )
                            )
                    else:
                        if active_obs is None or active_obs.summary.qualified_run_id == fresh_obs.summary.qualified_run_id:
                            bridge._hooks.apply_observation(fresh_obs)
        return result
    finally:
        if should_close:
            src.close()


def tool_compare_runs(bridge: Any, args: Mapping[str, Any]) -> dict[str, Any]:
    raw_ids = args.get("run_ids")
    if not isinstance(raw_ids, list) or not all(isinstance(r, str) and r.strip() for r in raw_ids):
        raise ValueError("compare_runs requires run_ids array of non-empty strings")
    observations: list[RunObservation] = []
    for rid in raw_ids:
        src, should_close, obs = bridge._resolve_obs_and_source(rid)
        try:
            observations.append(obs)
        finally:
            if should_close and src is not None:
                src.close()
    return compare_run_observations(observations)


def capture_panel_tool(bridge: Any, args: Mapping[str, Any]) -> dict[str, Any]:
    panel = str(args.get("panel") or "all").strip().lower()
    fmt = str(args.get("format") or "text").strip().lower()
    if panel not in CAPTURE_PANELS:
        raise ValueError(f"unsupported capture panel: {panel!r}")
    if fmt not in {"text", "image"}:
        raise ValueError(f"unsupported capture format: {fmt!r}")
    raw_panels = bridge._hooks.get_rendered_panels() if bridge._hooks.get_rendered_panels is not None else {}
    selected: dict[str, str] = {}
    for k in (("ledger", "right", "chat", "boxes") if panel == "all" else (panel,)):
        txt = _ANSI_RE.sub("", str(raw_panels.get(k, "") or ""))
        if k == "boxes":
            if (obs := bridge._hooks.get_observation()) is not None:
                merged_boxes = bridge._merged_observation_boxes(obs)
                stale_empty = bool(merged_boxes) and (
                    "none configured" in txt.lower() or "inventory unavailable" in txt.lower()
                )
                if not txt.strip() or stale_empty or merged_boxes != obs.temper_boxes:
                    merged_obs = replace(
                        obs,
                        temper_boxes=merged_boxes,
                        temper_boxes_reported=obs.temper_boxes_reported or bool(merged_boxes),
                    )
                    txt = "\n".join(
                        line.plain
                        for line in render_temper_boxes_panel(
                            merged_obs, width=int(raw_panels.get("width") or 100)
                        )
                    )
        selected[k] = txt
    combined_text = "\n\n".join(f"=== {k.upper()} ===\n{txt}" for k, txt in selected.items() if txt.strip())
    doc = {
        "panel": panel,
        "format": fmt,
        "width": raw_panels.get("width"),
        "height": raw_panels.get("height"),
        "panels": selected,
        "text": combined_text[:12000],
    }
    if fmt == "image":
        import io

        from rich.console import Console

        obs = bridge._hooks.get_observation()
        rid = obs.summary.run_id if obs is not None else "tui"
        relative = f".hillclimb/captures/{rid}_{panel}_{uuid.uuid4().hex}.svg"
        dest = (
            bridge._workspace.resolve(relative)
            if bridge._workspace is not None
            else Path.home() / relative
        )
        dest.parent.mkdir(parents=True, exist_ok=True)
        console = Console(
            record=True,
            file=io.StringIO(),
            width=int(raw_panels.get("width") or 120),
        )
        console.print(combined_text or "(empty panel)")
        dest.write_text(console.export_svg(title=f"Hillclimb {panel}"), encoding="utf-8")
        doc["image_path"] = str(dest)
    return doc


def open_evidence_tool(bridge: Any, args: Mapping[str, Any]) -> dict[str, Any]:
    req_run = str(args.get("run_id") or "").strip() or None
    worker_id = str(args.get("worker_id") or "").strip() or None
    stream = str(args.get("stream") or "").strip() or None
    raw_cursor = args.get("cursor")
    node_id = str(args.get("node_id") or "").strip() or None
    artifact_name = str(args.get("artifact_name") or "").strip() or None
    raw_follow = args.get("follow", False)
    if type(raw_follow) is not bool:
        raise ValueError(f"follow must be a boolean, got {raw_follow!r}")
    raw_label = args.get("label")
    label = str(raw_label).strip() or None if raw_label is not None else None

    if not any((req_run, worker_id, stream, raw_cursor is not None, node_id, artifact_name)):
        raise ValueError(
            "open_evidence requires run_id or at least one coordinate "
            "(worker_id, stream, cursor, node_id, artifact_name)"
        )
    if bridge._hooks.open_evidence is not None:
        return bridge._hooks.open_evidence(args)

    src, should_close, obs = bridge._resolve_obs_and_source(req_run)
    try:
        target = EvidenceTarget(
            run_id=obs.summary.run_reference,
            worker_id=worker_id,
            stream=stream,
            cursor=raw_cursor,
            node_id=node_id,
            artifact_name=artifact_name,
            follow=raw_follow,
            label=label,
        )
        citation = format_evidence_citation(target, summary=infer_evidence_summary(obs, target))
    finally:
        if should_close and src is not None:
            src.close()

    embedded_panel = (
        "outputs"
        if target.artifact_name is not None
        else ("log_tree" if target.node_id is not None else ("workers" if target.worker_id is not None and target.cursor is None and target.stream is None else "events"))
    )
    panel_res = bridge._hooks.open_panel(embedded_panel)
    return {
        "panel": "evidence",
        "embedded_panel": embedded_panel,
        "run_id": target.run_reference,
        "presentation": "embedded",
        "reused": False,
        "block_id": None,
        "target": target.to_dict(),
        "citation": citation,
        **{k: v for k, v in panel_res.items() if k in {"active_tab", "side_visible", "changed"}},
    }


HARBOR_TASK_ROOTS: tuple[tuple[Path, str], ...] = (
    (Path.home() / "GitHub" / "cybernetics-rs" / "tasks", "cybernetics-rs-classic"),
    (Path.home() / "GitHub" / "hillclimb-beta" / "tasks", "hillclimb-tasks"),
)


def list_tasks_tool(
    args: Mapping[str, Any],
    *,
    harbor_roots: Sequence[tuple[Path, str]] | None = None,
) -> dict[str, Any]:
    """Discover Harbor task workspaces and local presets, reporting workspace readiness."""
    query = str(args.get("query") or "").strip().lower()
    tokens = [tok for tok in query.replace("-", " ").replace("_", " ").split() if tok]

    def _matches(text: str) -> bool:
        low = text.lower()
        norm = low.replace("-", " ").replace("_", " ")
        return not tokens or all(tok in low or tok in norm for tok in tokens)

    found: list[dict[str, Any]] = []
    roots = HARBOR_TASK_ROOTS if harbor_roots is None else harbor_roots
    for root, suite in roots:
        if not root.is_dir():
            continue
        harbor_count = 0
        for child in sorted(root.iterdir()):
            if (
                not child.is_dir()
                or child.name.startswith(".")
                or child.name in NON_TASK_UTILITY_DIRS
            ):
                continue
            if _matches(f"{child.name} {suite}"):
                readiness = validate_task_workspace(child)
                found.append(
                    {
                        "name": child.name,
                        "suite": suite,
                        "workspace": str(child),
                        "kind": "harbor",
                        "runnable": readiness["runnable"],
                        "blocked_reason": readiness["blocked_reason"],
                        "missing_paths": list(readiness["missing_paths"]),
                    }
                )
                harbor_count += 1
                if harbor_count >= 30:
                    break
    try:
        presets = bench.discover_presets()
    except PreflightError:
        presets = ()
    for p in presets:
        if _matches(f"{p.id} {p.suite} {p.algorithm} {p.description} {p.runner.value}"):
            if p.harbor_workspace is not None:
                readiness = validate_task_workspace(p.harbor_workspace)
                runnable = bool(readiness["runnable"])
                blocked_reason = readiness["blocked_reason"]
                missing_paths = list(readiness["missing_paths"])
            else:
                runnable = p.script is None or p.script.is_file()
                blocked_reason = (
                    None
                    if runnable
                    else f"Missing preset script: {p.script}"
                )
                missing_paths = [] if runnable or p.script is None else [str(p.script)]
            found.append({
                "name": p.id, "preset": p.id, "suite": p.suite, "algorithm": p.algorithm,
                "runner": p.runner.value, "description": p.description, "workspace": str(p.path), "kind": "preset",
                "runnable": runnable,
                "blocked_reason": blocked_reason,
                "missing_paths": missing_paths,
            })
    repo_root = launcher.local_source()
    if (
        repo_root is not None
        and (ohco_bin := repo_root / "craftax-hh-ohco").is_file()
        and _matches("craftax-hh-ohco craftax ohco half-horizon specialty")
    ):
        found.append({
            "name": "craftax-hh-ohco", "preset": "craftax-hh-ohco", "suite": "craftax", "algorithm": "ohco",
            "runner": "binary", "description": "Craftax half-horizon OHCO specialty benchmark",
            "workspace": str(ohco_bin), "kind": "preset",
            "runnable": True, "blocked_reason": None, "missing_paths": [],
        })
    tasks_out = found[:60]
    return {"count": len(tasks_out), "tasks": tasks_out}


def format_inspect_run_payload(
    obs: RunObservation,
    boxes: Sequence[TemperBoxSnapshot],
    *,
    include_merge_trace: bool = False,
) -> dict[str, Any]:
    """Build the structured `inspect_run` MCP payload including Cloud events, workers, pause & limits."""
    rows = extract_pi_ledger_rows(obs)
    scores = [r.score for r in rows if r.score is not None]
    last_ev = getattr(obs, "last_event_at_epoch_s", None)
    now_s = time.time()
    last_event_age_s = (
        round(max(0.0, now_s - float(last_ev)), 1)
        if isinstance(last_ev, (int, float)) and not isinstance(last_ev, bool) and math.isfinite(float(last_ev))
        else None
    )
    raw_pause = obs.raw_status.get("pause")
    raw_stop = obs.raw_status.get("stop_reason")
    stop_reason_detail = (
        str(raw_stop.get("detail") or raw_stop.get("message") or "").strip() or None
        if isinstance(raw_stop, Mapping)
        else None
    )
    proj = project_run(obs, now_epoch_s=now_s)
    workers_unavail = obs.workers_availability is FieldAvailability.UNAVAILABLE and not obs.workers
    workers_active = None if workers_unavail else proj.workers.lanes_active
    workers_done = None if workers_unavail else proj.workers.lanes_done
    workers_pending = None if workers_unavail else proj.workers.lanes_pending
    workers_configured = None if workers_unavail else proj.workers.lanes_configured
    seed_active = proj.workers.seed_active
    if obs.summary.state.is_terminal:
        phase = obs.summary.state.value
    elif obs.summary.state is RunLifecycleState.PAUSED:
        phase = obs.summary.display_state
    elif obs.summary.state is RunLifecycleState.IN_DOUBT:
        phase = "in_doubt"
    elif obs.summary.is_draining:
        phase = "draining"
    elif seed_active:
        phase = "seed"
    elif obs.temper is not None and obs.temper.phase:
        phase = obs.temper.phase
    elif (workers_active or 0) > 0:
        phase = "running"
    elif (workers_pending or 0) > 0 or obs.summary.state is RunLifecycleState.PENDING:
        phase = "pending"
    else:
        phase = obs.summary.state.value
    return {
        "run_id": obs.summary.run_reference,
        "origin": obs.summary.origin.value,
        "algorithm": obs.summary.algorithm_id,
        "algorithm_version": obs.summary.algorithm_version,
        "provenance": obs.summary.provenance_label,
        "state": obs.summary.state.value,
        "phase": phase,
        "seed_active": seed_active,
        "duration_seconds": proj.clock.wall_seconds,
        "pause": dict(raw_pause) if isinstance(raw_pause, Mapping) else None,
        "pause_pending": obs.summary.pause_pending,
        "pause_reason": obs.pause_reason or extract_pause_reason(obs),
        "pause_drain_seconds": obs.pause_drain_seconds,
        "stop_reason": obs.summary.stop_reason,
        "stop_reason_detail": stop_reason_detail,
        "limits": [
            {
                "dimension": lim.dimension.value,
                "used": lim.used,
                "cap": lim.cap,
                "state": lim.state,
            }
            for lim in obs.limits
        ],
        "execution_closed": obs.raw_status.get("execution_closed"),
        "accounting_final": obs.raw_status.get("accounting_final"),
        "cleanup_complete": obs.raw_status.get("cleanup_complete"),
        "failure_code": obs.failure_code,
        "failure_detail": obs.failure_detail,
        "problems": list(obs.problems),
        "problem_records": [asdict(rec) for rec in obs.problem_records],
        "tasks": [
            {
                "task_id": task.task_id,
                "state": task.state,
                "actor_id": task.actor_id,
                "problems": [asdict(rec) for rec in task.problems],
            }
            for task in obs.tasks
        ],
        "artifact_custody_failures": [asdict(f) for f in obs.artifact_custody_failures],
        "actor_usage": [
            {
                **asdict(actor),
                "usage_authority": actor.usage_authority.value,
                "usage_coverage": actor.usage_coverage.value,
            }
            for actor in obs.actor_usage
        ],
        "swarm_findings": [asdict(item) for item in obs.swarm_findings],
        "swarm_services": asdict(obs.swarm_services),
        "swarm_actors": [asdict(actor) for actor in obs.swarm_actors],
        "output_artifacts": [asdict(output) for output in obs.outputs],
        "observation_resources": dict(obs.observation_resources),
        **(
            {
                "merge_trace": [
                    entry.to_dict()
                    for entry in get_reconcile_merge_trace(run_id=obs.summary.run_id)
                ]
            }
            if include_merge_trace
            else {}
        ),
        "last_event_age_seconds": last_event_age_s,
        "observation_cursor": obs.event_seq,
        "outputs_availability": obs.outputs_availability.value,
        "outputs_count": len(obs.outputs) if obs.outputs_availability is not FieldAvailability.UNAVAILABLE else None,
        "actor_sandbox_teardown": obs.sandbox_teardown,
        "actor_sandboxes_availability": obs.sandboxes_availability.value,
        "actor_sandboxes": [
            {
                "sandbox_id": sandbox.sandbox_id,
                "role": sandbox.role,
                "provider": sandbox.provider,
                "actor_id": sandbox.actor_id,
                "state": sandbox.state.value,
                "observation": sandbox.observation,
                "uptime_seconds": sandbox.uptime_seconds,
                "image_digest": sandbox.image_digest,
            }
            for sandbox in obs.sandboxes
        ],
        **project_readback_payload(obs),
        "observation_age_seconds": observation_age_seconds(obs, now_s),
        "connection_state": obs.connection_state.value,
        "controls_enabled": obs.summary.controls_enabled,
        "spent_usd": proj.spend.amount_usd,
        "spend_certainty": proj.spend.certainty.value,
        "cap_usd": proj.spend.cap_usd,
        "tokens_total": proj.tokens_total,
        "best_score": obs.dev_score,
        "primary_objective_best": proj.primary_objective.best,
        "seed_score": obs.seed_score,
        "confidence_vs_noise": compute_marginal_confidence(scores),
        "objective_metric_states": {
            key: asdict(reading) for key, reading in obs.objective_metric_states.items()
        },
        "temper": (
            {
                "phase": obs.temper.phase,
                "active_lanes": obs.temper.active_lanes,
                "settled": obs.temper.settled,
                "dispatched": obs.temper.dispatched,
                "warm_forks": obs.temper.warm_forks,
            }
            if obs.temper is not None
            else None
        ),
        "temper_boxes": [
            {
                "box_id": b.box_id,
                "name": b.name,
                "template": b.template,
                "owner_kind": b.owner_kind,
                "owner_id": b.owner_id,
                "revision": b.revision,
                "phase": b.phase,
                "fire_count": b.fire_count,
                "max_fires": b.max_fires,
                "last_fired_at": b.last_fired_at,
                "last_evaluated_at": b.last_evaluated_at,
                "last_sample": b.last_sample,
                "last_sample_at_epoch_s": b.last_sample_at_epoch_s,
                "last_output": dict(b.last_output) if isinstance(b.last_output, Mapping) else b.last_output,
            }
            for b in boxes
        ],
        "models": [
            {
                "model": u.model,
                "uncached_tokens": u.uncached_tokens,
                "cached_tokens": u.cached_tokens,
                "median_tps": u.median_tps,
                "cost_usd": u.cost_usd,
            }
            for u in obs.budget.uncached_tokens_by_model
        ],
        "workers_availability": obs.workers_availability.value,
        "workers_active": workers_active,
        "workers_pending": workers_pending,
        "workers_configured": workers_configured,
        "workers_done": workers_done,
        "workers": [
            {
                "worker_id": w.worker_id,
                "role": w.role,
                "family": w.family,
                "experiment_id": w.experiment_id,
                "state": w.state.value,
                "sandbox_id": w.sandbox_id,
            }
            for w in obs.workers[:20]
        ],
        "recent_events": [
            {
                "seq": ev.seq,
                "kind": ev.kind,
                "timestamp": ev.timestamp,
                "summary": ev.summary,
                "severity": ev.severity,
            }
            for ev in obs.events[-10:]
        ],
        "live_slots": [
            {
                "slot_tag": s.slot_tag,
                "model": s.model,
                "role": s.role,
                "step": s.step,
                "elapsed_seconds": s.elapsed_seconds,
                "turns": s.turns,
                "total_tokens": s.total_tokens,
                "cached_tokens": s.cached_tokens,
                "cost_usd": s.cost_usd,
                "public_score": s.public_score,
                "public_score_verified": False if s.public_score is not None else None,
                "public_episodes": s.public_episodes,
                "public_attempt": s.public_attempt,
                "sandbox_id": s.sandbox_id,
                "sandbox_phase": s.sandbox_phase,
                "last_action": s.last_action,
            }
            for s in obs.live_slots
        ],
        "recent_experiments": [
            {
                "index": r.index,
                "commit": r.commit,
                "lane": r.lane,
                "score": r.score,
                "delta": r.delta,
                "status": r.status,
                "description": r.description,
            }
            for r in rows[-10:]
        ],
    }
