"""Specialty plan dispatch helpers (all specialty engines route through native Rust hillclimb-daemon)."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import UUID

from .. import config_toml as _cfg_toml
from .. import launcher as _launcher
from .. import request as _req
from ..autoresearch.plan_runner import build_plan_target_adapter
from ..autoresearch.target import CallbackTargetAdapter
from ..autoresearch.topologies import AgentSlot
from ..client import HillclimbError
from ..target_admission import require_container_target_capabilities
from ..objective_measurements import ObjectiveMeasurement
from ..sdk import _common as _sdk_common
from ..sdk import loopback as _sdk_loopback
from ..sdk.inprocess import _run_inprocess_loopback, loopback_policy_id
from ..sdk.receipt import RunReceipt
from .ar_event_projector import _is_num
from .specialty_daemon_runner import (
    _cancelled_specialty_receipt,
    _is_daemon_executable,
    _run_daemon_specialty_loop,
    _write_specialty_artifacts,
)
from .store import SwarmsStore

if TYPE_CHECKING:
    from .executor import LiveRun

__all__ = [
    "_execute_specialty_plan",
    "_legacy_specialty_plan",
]


def _execute_specialty_plan(
    active_plan: _req.ResolvedRunPlan,
    *,
    store: SwarmsStore,
    emit_event: Callable[..., dict[str, Any]],
    run_id: str,
    hillclimb_run_id: str,
    run_dir: Path,
    live: LiveRun,
    publish_objective: Callable[[ObjectiveMeasurement], None],
    build_adapter: Callable[[_req.ResolvedRunPlan], Any] = build_plan_target_adapter,
) -> RunReceipt:
    """Compile and execute a specialty (`gepa|gepa-ai|mipro|go-ex|mapo|ohco`) plan."""
    canon_algo = _launcher.canonical_algorithm(active_plan.algorithm)
    daemon_plan = replace(active_plan, algorithm=canon_algo)
    if live.native_campaign is not None:
        seed_map = dict(daemon_plan.target.seed_policy or {}) if daemon_plan.target else {}
        return _run_daemon_specialty_loop(
            payload={"runtime": "reattached"}, plan=daemon_plan, canon_algo=canon_algo, seed_map=seed_map,
            daemon_bin=_launcher.default_daemon(), camp_uuid=UUID(hillclimb_run_id), run_dir=run_dir,
            store=store, emit_event=emit_event, run_id=run_id, live=live, publish_objective=publish_objective,
        )
    adapter = build_adapter(daemon_plan)
    seed_map = {str(k): str(v) for k, v in adapter.initial_candidate().items()} or {"stage2_system": "Optimize target."}
    eff_mask = daemon_plan.write_mask
    if not eff_mask.mutable_levers and not eff_mask.locked_levers:
        eff_mask = replace(eff_mask, mutable_levers=tuple(seed_map), restrict_to_mutable=True)
    daemon_plan = replace(daemon_plan, write_mask=eff_mask)
    if (cur_rec := store.get_run(run_id)) is not None and dict(cur_rec.get("config") or {}).get("levers") != list(seed_map):
        store.update_run(run_id, config={**dict(cur_rec.get("config") or {}), "levers": list(seed_map)})

    camp_uuid, model_route = UUID(hillclimb_run_id), daemon_plan.role_models.author_balanced
    seed_pid = _sdk_common._policy_digest({
        "prompts": dict(sorted(seed_map.items())), "harness": {}, "environment": {},
        "model_route": model_route, "sampler_weights": None,
    })
    if live.stop_event.is_set():
        return _cancelled_specialty_receipt(
            run_dir=run_dir, hillclimb_run_id=hillclimb_run_id, plan=daemon_plan,
            canon_algo=canon_algo, seed_pid=seed_pid, seed_map=seed_map,
        )

    daemon_bin = _launcher.default_daemon()
    daemon_ok = _is_daemon_executable(daemon_bin)
    if daemon_plan.execution_mode is not _req.ExecutionMode.LOOPBACK:
        if not daemon_ok:
            raise HillclimbError(f"hillclimb-daemon binary not found at {daemon_bin!r}")
        payload = _cfg_toml.compile_plan_to_daemon_campaign(daemon_plan, run_id=camp_uuid)
        # Refuse a container target that cannot serve a fresh rollout before the daemon books spend.
        require_container_target_capabilities(payload)
        return _run_daemon_specialty_loop(
            payload=payload, plan=daemon_plan,
            canon_algo=canon_algo, seed_map=seed_map, daemon_bin=daemon_bin, camp_uuid=camp_uuid,
            run_dir=run_dir, store=store, emit_event=emit_event, run_id=run_id, live=live,
            publish_objective=publish_objective,
        )

    opt_cfg = _cfg_toml.OptimizerConfig(
        algorithm=canon_algo, optimizer_type=_launcher.OptimizerType.SPECIALTY, seed=daemon_plan.random_seed,
        minibatch=3 if canon_algo == "gepa-ai" else 4,
        proposer=_cfg_toml.ProposerConfig(model=model_route, provider="loopback", effort=daemon_plan.role_models.reasoning_effort),
        policy=_cfg_toml.PolicyConfig(model=model_route, write_mask=eff_mask), target=_cfg_toml.TargetConfig(kind="python_callback"),
        limits=_cfg_toml.LimitsConfig(max_rpm=daemon_plan.requests_per_minute_max, max_tpm=daemon_plan.tokens_per_minute_max, rollout_parallelism=daemon_plan.evaluations_concurrent_max, max_retries_429=daemon_plan.retries_429_max),
        stop=_cfg_toml.StopConfig(cap_usd=max(1.0, daemon_plan.cost_usd_max_micros / 1_000_000.0), max_metric_calls=daemon_plan.evaluations_max, max_wall_seconds=float(daemon_plan.wall_time_seconds_max), plateau_seconds=float(daemon_plan.plateau_seconds_max) or None, tokens_max=daemon_plan.tokens_max),
    )
    if daemon_ok and daemon_plan.target is not None and daemon_plan.target.tasks and daemon_plan.target.kind in (_req.TargetKind.CONTAINER, _req.TargetKind.HARBOR):
        with ExitStack() as stack:
            prop_srv = _sdk_loopback._LoopbackProposerServer(proposer_fn=None, seed_map=seed_map, write_mask=eff_mask, guidelines=opt_cfg.proposer)
            prop_origin = _sdk_common._serve_fastapi(prop_srv.build_app(), stack)
            payload = _cfg_toml.compile_plan_to_daemon_campaign(daemon_plan, run_id=camp_uuid, proposer_url=prop_origin, proposer_provider="loopback")
            require_container_target_capabilities(payload)
            return _run_daemon_specialty_loop(
                payload=payload, plan=daemon_plan, canon_algo=canon_algo, seed_map=seed_map,
                daemon_bin=daemon_bin, camp_uuid=camp_uuid, run_dir=run_dir, store=store,
                emit_event=emit_event, run_id=run_id, live=live, proposer_srv=prop_srv,
                publish_objective=publish_objective,
            )
    if daemon_ok and canon_algo == "go-ex":
        return _run_daemon_specialty_loop(
            payload=_cfg_toml.compile_plan_to_daemon_campaign(replace(daemon_plan, execution_mode=_req.ExecutionMode.SYNTHETIC), run_id=camp_uuid),
            plan=daemon_plan, canon_algo=canon_algo, seed_map=seed_map, daemon_bin=daemon_bin, camp_uuid=camp_uuid,
            run_dir=run_dir, store=store, emit_event=emit_event, run_id=run_id, live=live,
        )

    if isinstance(adapter, CallbackTargetAdapter):
        train_rows = list(adapter.train or ({"id": "train-0", "step": 0}, {"id": "train-1", "step": 1}))
        val_rows = list(adapter.val or ({"id": "val-0", "step": 0},))
        eval_fn, heldout_rows = adapter.evaluate, list(adapter.heldout) if adapter.heldout else None
    else:
        train_rows, val_rows, heldout_rows = [{"id": f"train-{i}", "step": i} for i in range(4)], [{"id": f"val-{i}", "step": i} for i in range(2)], None

        def eval_fn(prompts: Any, row: Any) -> dict[str, Any]:
            cand = {str(k): str(v) for k, v in prompts.items()} if isinstance(prompts, Mapping) else {next(iter(seed_map)): str(prompts)}
            slot = AgentSlot(
                tag=str(row.get("id", "eval") if isinstance(row, Mapping) else "eval"), role="worker",
                model=model_route, effort=daemon_plan.role_models.reasoning_effort,
                timeout_sec=max(5, daemon_plan.slot_timeout_seconds),
                cost_budget_usd=max(0.01, daemon_plan.cost_usd_max_micros / 1_000_000.0),
            )
            ev_res = adapter.evaluate_slot(slot, cand, work_dir=run_dir / "eval", step=int(row.get("step", 0) if isinstance(row, Mapping) else 0))
            return {
                "score": float(ev_res.score or 0.0), "feedback": "; ".join(ev_res.diagnostics) or f"score={ev_res.score}",
                "cost_micros": int((ev_res.llm_cost_micros or 0) + (ev_res.compute_cost_micros or 0)),
                "tokens": int((ev_res.input_tokens or 0) + (ev_res.output_tokens or 0)),
            }

    if not daemon_ok:
        t0 = time.monotonic()
        store.upsert_task(run_id, "seed", "completed")
        emit_event(run_id, kind="run.started", original_kind="started", extra={"algorithm": canon_algo})

        def _on_ev(ev: Mapping[str, object]) -> None:
            store.upsert_task(run_id, f"step-{int(ev.get('step') or 0)}", "completed")
            if _is_num(ev.get("val_score")) and (cur := store.get_run(run_id)) is not None and (cur["best_score"] is None or float(ev["val_score"]) > float(cur["best_score"])):  # type: ignore[arg-type]
                store.update_run(run_id, best_score=float(ev["val_score"]))  # type: ignore[arg-type]
            emit_event(run_id, kind="run.settled", original_kind=str(ev.get("kind") or "step_completed"), extra={k: v for k, v in ev.items() if isinstance(v, (str, int, float, bool, type(None)))})

        res = _run_inprocess_loopback(
            run_id=camp_uuid, run_dir=run_dir, seed_map=seed_map, seed_was_str=False, evaluate=eval_fn,
            train=train_rows, val=val_rows, heldout=heldout_rows, opt_cfg=opt_cfg,
            proposer=None, objective_aggregator=None, on_event=_on_ev,
        )
        cancelled = live.stop_event.is_set() and live.limit_stop_reason is None
        return _write_specialty_artifacts(
            run_dir=run_dir, hillclimb_run_id=hillclimb_run_id, plan=daemon_plan, canon_algo=canon_algo,
            status="cancelled" if cancelled else res.status,
            # The in-process driver keys val_scores by its own policy ids, not the daemon digest.
            champion_id=res.champion_policy_id, best_map=res.best_candidate_map,
            seed_policy_id=loopback_policy_id(seed_map), seed_score=res.seed_score,
            best_score=res.best_score, val_scores=res.val_scores, heldout_score=res.heldout_score,
            seed_heldout_score=res.seed_heldout_score, heldout_status=res.heldout_status, heldout_error=res.heldout_error,
            spent_usd=res.spent_usd,
            total_tokens=res.total_tokens, steps=res.steps, metric_calls=res.metric_calls,
            stop_reason="cancelled" if cancelled else (live.limit_stop_reason or res.stop_reason),
            wall_seconds=time.monotonic() - t0, refusals=res.write_mask_refusals,
        )

    train_tasks, val_tasks = {f"train-{i}": r for i, r in enumerate(train_rows)}, {f"val-{i}": r for i, r in enumerate(val_rows)}
    sentinel_id = _sdk_loopback._CLOSEOUT_SENTINEL_ID
    final_ids = [] if canon_algo in {"gepa", "gepa-ai"} else [sentinel_id]
    all_tasks: dict[str, dict[str, str]] = {k: {"row_id": k} for k in (*train_tasks, *val_tasks)}
    if final_ids:
        all_tasks[sentinel_id] = {"row_id": sentinel_id}
    cb_target = _sdk_loopback._LoopbackCallbackTarget(
        seed_map=seed_map, seed_was_str=False, evaluate=eval_fn, train_tasks=train_tasks, val_tasks=val_tasks,
        write_mask=eff_mask, guidelines=opt_cfg.proposer, algo=canon_algo, seed_policy_id=seed_pid, model_route=model_route,
    )
    prop_srv = _sdk_loopback._LoopbackProposerServer(proposer_fn=None, seed_map=seed_map, write_mask=eff_mask, guidelines=opt_cfg.proposer)
    with ExitStack() as stack:
        target_origin, prop_origin = _sdk_common._serve_fastapi(cb_target.build_app(), stack), _sdk_common._serve_fastapi(prop_srv.build_app(), stack)
        loop_cfg = replace(opt_cfg, target=_cfg_toml.TargetConfig(kind="container", base_url=target_origin, provider="loopback", timeout_seconds=max(5, int(opt_cfg.limits.request_timeout_seconds))))
        payload = _cfg_toml.compile_optimizer_toml_to_campaign(
            loop_cfg, run_id=camp_uuid, seed_prompts=seed_map, train_tasks=list(train_tasks), val_tasks=list(val_tasks),
            final_test_tasks=final_ids, tasks=all_tasks, target_metadata_sha256=cb_target.metadata_sha256,
            proposer_url=prop_origin, proposer_provider="loopback", proposer_model=model_route,
            proposer_effort=daemon_plan.role_models.reasoning_effort, iterations_override=max(1, daemon_plan.planned_waves),
        )
        if canon_algo == "mapo" and isinstance(payload["search"]["options"], dict):  # type: ignore[index]
            payload["search"]["options"]["stages"] = ["prompt"]  # type: ignore[index]
        return _run_daemon_specialty_loop(
            payload=payload, plan=daemon_plan, canon_algo=canon_algo, seed_map=seed_map, daemon_bin=daemon_bin,
            camp_uuid=camp_uuid, run_dir=run_dir, store=store, emit_event=emit_event, run_id=run_id, live=live,
            callback_target=cb_target, proposer_srv=prop_srv, publish_objective=publish_objective,
        )


def _legacy_specialty_plan(
    rec: Mapping[str, Any], cfg: Mapping[str, Any], state_dir: Path, is_loopback: bool
) -> _req.ResolvedRunPlan:
    del cfg
    ws = rec.get("labels", {}).get("hillclimb.target_workspace") or str(state_dir)
    t_url = rec.get("labels", {}).get("hillclimb.target_url")
    target: Any = (
        _req.TargetSpec(kind=_req.TargetKind.CONTAINER, base_url=str(t_url))
        if t_url
        else _req.WorkspaceTarget(
            workspace=str(ws),
            suite=f"swarms-{rec['profile']}",
            seed_policy={"stage2_system": f"Goal: {rec['goal_message'][:240]}"},
        )
    )
    return _req.plan_run(_req.RunRequest(
        execution_mode=_req.ExecutionMode.LOOPBACK if is_loopback else _req.ExecutionMode.LIVE,
        objectives=_req.Objectives(goal=str(rec["goal_message"]), primary="reward"),
        limits=_req.Limits(
            cost_usd_max=f"{max(0.01, float(rec['budget_usd'])):.6f}",
            wall_time_seconds_max=max(30, int(rec.get("wall_time_seconds") or 1200)),
            tokens_max=int(rec["maximum_tokens"]) if rec.get("maximum_tokens") else None,
        ),
        affordances=_req.Affordances(target=target),
        execution_override=_req.ExecutionOverride(
            optimizer_type=_launcher.OptimizerType.SPECIALTY, algorithm=str(rec["algorithm"]),
            workers=max(1, int(rec.get("parallel_workers") or 1)), model_pool=(str(rec["model"]),),
        ),
    ))
