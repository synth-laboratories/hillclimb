"""Native Rust `hillclimb-daemon` execution bridge for `AR-SINGLE` and `AR-SWARM`.

Routes eligible Autoresearch plans and requests through the native Rust `hillclimb-daemon`
using event-driven UDS SSE streaming (`DaemonEventStream`), persisting the unified SQLite
WAL `research_board.sqlite` and structured `<run_dir>/turns/` receipts.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Optional
from uuid import UUID

from .. import config_toml as _cfg_toml
from .. import launcher as _launcher
from ..client import Client, Command, HillclimbError, Run
from ..request.errors import known_u64, unavailable_u64
from ..request.pillars import ExecutionMode
from ..request.plan_types import ResolvedRunPlan
from ..sdk import _common as _sdk_common
from ..sdk.campaign import Campaign
from ..sdk.heldout import copy_heldout_error
from ..sdk.receipt import RunReceipt
from ..swarms_server.daemon_event_stream import DaemonEventStream
from ..swarms_server.specialty_daemon_runner import _stop_daemon_pid

__all__ = [
    "is_native_daemon_available",
    "run_plan_via_native_daemon",
    "run_request_via_native_daemon",
    "should_route_plan_to_native_daemon",
]

_LOGGER = logging.getLogger(__name__)


def _new_uuid7() -> UUID:
    return _sdk_common._new_run_id()


def is_native_daemon_available(daemon_bin: Optional[str] = None) -> bool:
    resolved = daemon_bin or _launcher.default_daemon()
    path = Path(resolved)
    return (path.is_file() and os.access(path, os.X_OK)) or (shutil.which(resolved) is not None)


def should_route_plan_to_native_daemon(
    plan: ResolvedRunPlan,
    *,
    target: Any = None,
    evaluate: Any = None,
    proposer: Any = None,
    use_native_daemon: Optional[bool] = None,
) -> bool:
    """Decide whether a `ResolvedRunPlan` should execute on the native Rust `hillclimb-daemon`."""
    if use_native_daemon is False:
        return False
    if _launcher.pinned_temper_backend() is not None and plan.execution_mode is ExecutionMode.LIVE:
        # Release AR is Temper-backed: live runs execute only on the pinned Temper machine.
        return False
    if target is not None or evaluate is not None or proposer is not None:
        return False
    if use_native_daemon is True:
        return is_native_daemon_available()
    env_flag = os.environ.get("HILLCLIMB_NATIVE_AR_DAEMON", "").strip().lower()
    if env_flag in {"1", "true", "yes"}:
        return is_native_daemon_available()
    return plan.execution_mode is ExecutionMode.SYNTHETIC and is_native_daemon_available()


def _coerce_uuid(run_id: Optional[str]) -> UUID:
    if run_id:
        try:
            parsed = UUID(run_id)
            if parsed.version == 7:
                return parsed
        except ValueError:
            _LOGGER.debug("Allocating UUIDv7 for non-UUIDv7 run_id=%s", run_id)
    return _new_uuid7()


def run_plan_via_native_daemon(
    plan: ResolvedRunPlan,
    *,
    output_dir: Optional[Path] = None,
    run_id: Optional[str] = None,
    on_event: Optional[Callable[[Mapping[str, object]], None]] = None,
    stop_event: Optional[threading.Event] = None,
    pause_event: Optional[threading.Event] = None,
    daemon_bin: Optional[str] = None,
    project_id: UUID | None = None,
) -> tuple[RunReceipt, tuple[dict[str, object], ...]]:
    """Compile `plan` to a native Rust `hillclimb-daemon` AR campaign and stream SSE until terminal."""
    resolved_daemon = daemon_bin or _launcher.default_daemon()
    if not is_native_daemon_available(resolved_daemon):
        raise HillclimbError(f"native hillclimb-daemon binary not found at {resolved_daemon!r}")

    camp_uuid = _coerce_uuid(run_id)
    resolved_run_id = run_id or str(camp_uuid)
    resolved_out = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else (
            Path(os.environ.get("HILLCLIMB_HOME", Path.home() / ".hillclimb")).expanduser()
            / "runs"
            / resolved_run_id
        ).resolve()
    )
    resolved_out.mkdir(parents=True, exist_ok=True)
    sock = _sdk_common._allocate_socket(camp_uuid)
    is_tmp_sock = sock.parent != resolved_out and sock.name.startswith("hc-")

    payload = _cfg_toml.compile_plan_to_daemon_campaign(plan, run_id=camp_uuid)
    if getattr(plan.request, "experimental", False):
        payload["experimental"] = True
    quota_watch = None
    watch_codex_quota = False
    if project_id is not None:
        from ..operator_glyph import operator_root
        from ..operator_projects import bind_run
        from ..operator_spend import CodexQuotaWatch, SpendReceiptSink, compile_spend_policy

        bind_run(
            project_id,
            run_id=camp_uuid,
            algorithm=str(payload["algorithm_id"]),
            directory=resolved_out,
        )
        payload["project_id"] = str(project_id)
        spend_policy = compile_spend_policy(operator_root(), project_id)
        payload["spend_policy"] = spend_policy
        watch_codex_quota = plan.execution_mode is ExecutionMode.LIVE and any(
            rule["meter"] in {"subscription:codex:primary", "subscription:codex:secondary"}
            for rule in spend_policy["rules"]
        )
    reporter = None
    next_report_tick = 0.0
    t0 = time.monotonic()
    deadline = t0 + max(30.0, float(plan.wall_time_seconds_max) + 15.0)
    collected: list[dict[str, object]] = []
    after_seq = 0
    daemon_pid: Optional[int] = None
    status: dict[str, Any] = {}
    visuals: dict[str, Any] = {}
    champion_doc: Optional[dict[str, Any]] = None
    event_stream: Optional[DaemonEventStream] = None
    daemon_paused = False

    def _record_env(seq: int, env: Mapping[str, Any]) -> None:
        nonlocal after_seq
        if seq <= after_seq:
            return
        after_seq = seq
        item: dict[str, object] = {"seq": seq, **dict(env)}
        collected.append(item)
        if on_event is not None:
            on_event(item)

    try:
        if payload.get("runtime") == "synthetic" and plan.execution_mode is not ExecutionMode.LIVE:
            camp = Campaign._start_daemon(
                payload,
                run=Run(camp_uuid, resolved_out, sock),
                daemon=resolved_daemon,
                tick_millis=2,
            )
        else:
            camp = Campaign.start(
                payload,
                daemon=resolved_daemon,
                directory=resolved_out,
                run_id=camp_uuid,
                socket_path=sock,
                tick_millis=2,
            )
        spawned_pid = getattr(camp, "daemon_pid", None)
        if type(spawned_pid) is int and spawned_pid > 0:
            daemon_pid = spawned_pid
        if project_id is not None:
            from ..operator_report_runtime import NativeReportDispatch

            reporter = NativeReportDispatch(
                project_id=project_id,
                run_id=camp_uuid,
                live=plan.execution_mode is ExecutionMode.LIVE,
            )
        if watch_codex_quota and project_id is not None:
            quota_watch = CodexQuotaWatch(SpendReceiptSink(project_id, camp_uuid), resolved_out)
            quota_watch.tick(time.monotonic())
        with Client(camp.run, timeout=10.0) as client:
            status = dict(client.status())
            if isinstance(status.get("pid"), int) and status["pid"] > 0:
                daemon_pid = int(status["pid"])
            event_stream = DaemonEventStream(camp.run, after_seq=0).start()
            while time.monotonic() < deadline:
                sse_events, sse_eof = event_stream.next_batch(timeout=0.25)
                status = dict(client.status())
                if isinstance(status.get("pid"), int) and status["pid"] > 0:
                    daemon_pid = int(status["pid"])
                if stop_event is not None and stop_event.is_set():
                    client.command(Command.CANCEL, enqueue=True)
                    break
                if pause_event is not None:
                    if pause_event.is_set() and not daemon_paused:
                        daemon_paused = True
                        client.command(Command.PAUSE, enqueue=True)
                    elif not pause_event.is_set() and daemon_paused:
                        daemon_paused = False
                        client.command(Command.RESUME, enqueue=True)
                for ev in sse_events:
                    _record_env(int(ev.seq), ev.envelope)
                ending = (
                    status.get("daemon_error") is not None
                    or status.get("status") in _sdk_common._TERMINAL_STATUSES
                )
                if (sse_eof or ending) and int(status.get("event_seq") or 0) > after_seq:
                    for row in camp.ledger_rows(
                        "SELECT seq, envelope_json FROM event_log WHERE seq > ? ORDER BY seq",
                        (after_seq,),
                    ):
                        _record_env(int(row["seq"]), json.loads(str(row["envelope_json"])))
                report_tick = time.monotonic()
                if quota_watch is not None and not ending:
                    quota_watch.tick(report_tick)
                if reporter is not None and (ending or report_tick >= next_report_tick):
                    reporter.tick(status, client)
                    next_report_tick = report_tick + 1.0
                if status.get("daemon_error") is not None:
                    raise HillclimbError(f"native AR daemon failed: {status['daemon_error']}")
                if status.get("status") in _sdk_common._TERMINAL_STATUSES:
                    break
            else:
                raise HillclimbError(f"native AR daemon {camp_uuid} exceeded wall deadline")

            if stop_event is None or not stop_event.is_set():
                visuals = dict(client.visuals())
                champion_doc = camp.champion()
    finally:
        if event_stream is not None:
            event_stream.close()
        _stop_daemon_pid(daemon_pid, fast=bool(stop_event and stop_event.is_set()))
        if quota_watch is not None:
            quota_watch.close()
        for artifact in (
            sock,
            sock.with_suffix(".lock"),
            sock.with_suffix(".launch"),
            Path(f"{sock}.lock"),
            Path(f"{sock}.launch"),
        ):
            if (is_tmp_sock or sock.parent != resolved_out) and (artifact.exists() or artifact.is_symlink()):
                try:
                    artifact.unlink()
                except OSError as err:
                    _LOGGER.debug("Native AR socket cleanup skipped for %s: %s", artifact, err)

    seed_map = (
        {str(k): str(v) for k, v in plan.target.seed_policy.items()}
        if plan.target and plan.target.seed_policy
        else {"stage2_system": "Seed instruction."}
    )
    raw_prompts = champion_doc.get("prompts") if isinstance(champion_doc, Mapping) else None
    best_map = (
        {str(k): str(v) for k, v in raw_prompts.items()}
        if isinstance(raw_prompts, Mapping) and raw_prompts
        else dict(seed_map)
    )
    champion_id = str(
        (champion_doc or {}).get("policy_id")
        or status.get("frozen_policy")
        or payload["search"]["seed_policy"]  # type: ignore[index]
    )
    core_sum = (visuals.get("core") or {}).get("summary_metrics") or {} if isinstance(visuals, Mapping) else {}
    val_scores = {
        str(r["candidate_id"]): float(r["score"])
        for r in ((visuals.get("candidates") or {}).get("rows") or ())
        if isinstance(r, Mapping) and isinstance(r.get("candidate_id"), str) and isinstance(r.get("score"), (int, float))
    }
    seed_pid = str(payload["search"]["seed_policy"])  # type: ignore[index]
    spent_micros = int(status.get("spent_micros") or 0)
    cancelled = bool((stop_event and stop_event.is_set()) or status.get("status") == "cancelled")
    receipt = RunReceipt(
        run_id=resolved_run_id,
        status="cancelled" if cancelled else "completed",
        algorithm=str(payload["algorithm_id"]),
        topology=plan.topology or ("single" if payload["algorithm_id"] == "autoresearch" else "swarm"),
        topology_spec_id=plan.topology_spec_id,
        best_candidate=dict(best_map),
        best_candidate_map=dict(best_map),
        champion_policy_id=champion_id,
        seed_score=val_scores.get(seed_pid),
        best_score=val_scores.get(champion_id, core_sum.get("dev")),
        val_scores=val_scores,
        heldout_score=float(core_sum["heldout"]) if isinstance(core_sum.get("heldout"), (int, float)) else None,
        seed_heldout_score=None,
        spent_usd_micros=known_u64(spent_micros) if payload.get("runtime") != "synthetic" else unavailable_u64("synthetic_runtime"),
        tokens_used=unavailable_u64("native_daemon_summary"),
        steps=int(status.get("step") or 0),
        metric_calls=int(status.get("rollouts_completed") or 0),
        stop_reason="cancelled" if cancelled else str(status.get("reason") or status.get("status") or "completed"),
        pareto_frontier=tuple(val_scores) if val_scores else (champion_id,),
        objective_metrics={},
        fell_back_to_seed=(champion_id == seed_pid),
        write_mask_refusals=0,
        run_directory=resolved_out,
        plan=plan,
        optimizer_type=_launcher.OptimizerType.AUTORESEARCH,
        skills_pinned=tuple(f"{s.skill_id}@{s.digest_sha256}" for s in plan.skills),
        candidate_maps={champion_id: dict(best_map)},
    )
    (resolved_out / "receipt.json").write_text(
        json.dumps(receipt.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return receipt, tuple(collected)


def run_request_via_native_daemon(
    request: Any,
    *,
    output_dir: Optional[Path] = None,
    run_id: Optional[str] = None,
    on_event: Optional[Callable[[Mapping[str, object]], None]] = None,
    stop_event: Optional[threading.Event] = None,
    pause_event: Optional[threading.Event] = None,
    daemon_bin: Optional[str] = None,
) -> Any:
    """Route a legacy `OptimizationRequest` through native Rust `hillclimb-daemon` and return `OptimizationResult`."""
    from ..request import plan_run, run_request_from_mapping
    from ..sdk import OptimizationResult

    req_v2 = run_request_from_mapping(
        {
            "schema_version": "synth.run.request.v2",
            "execution_mode": "synthetic",
            "experimental": bool(request.experimental),
            "objectives": {"goal": f"Autoresearch {request.suite}", "primary": "reward"},
            "limits": {
                "cost_usd_max": f"{max(0.01, float(request.max_cost_usd)):.2f}",
                "wall_time_seconds_max": max(10, int(request.max_wall_seconds)),
            },
            "affordances": {
                "target": {
                    "kind": "workspace",
                    "suite": request.suite,
                    "seed_policy": {"stage2_system": f"Optimize {request.suite}."},
                }
            },
            "execution_override": {
                "algorithm": request.canonical_algorithm_id,
                "topology": request.topology,
                "workers": max(1, int(request.workers)),
            },
        }
    )
    resolved_plan = plan_run(req_v2)
    receipt, events = run_plan_via_native_daemon(
        resolved_plan,
        output_dir=output_dir or request.output_dir,
        run_id=run_id,
        on_event=on_event,
        stop_event=stop_event,
        pause_event=pause_event,
        daemon_bin=daemon_bin,
    )
    return OptimizationResult(
        run_id=receipt.run_id,
        status=receipt.status,
        algorithm=receipt.algorithm,
        best_candidate=dict(receipt.best_candidate_map),
        best_candidate_map=dict(receipt.best_candidate_map),
        champion_policy_id=receipt.champion_policy_id,
        seed_score=receipt.seed_score,
        best_score=receipt.best_score,
        val_scores=dict(receipt.val_scores),
        heldout_score=receipt.heldout_score,
        seed_heldout_score=receipt.seed_heldout_score,
        spent_usd=receipt.spent_usd,
        total_tokens=receipt.total_tokens,
        steps=receipt.steps,
        metric_calls=receipt.metric_calls,
        stop_reason=receipt.stop_reason,
        pareto_frontier=tuple(receipt.pareto_frontier),
        objective_metrics=dict(receipt.objective_metrics),
        run_directory=receipt.run_directory,
        events=tuple(events),
        plan=resolved_plan,
        receipt=receipt,
        heldout_status=receipt.heldout_status,
        heldout_error=copy_heldout_error(receipt.heldout_error),
    )
