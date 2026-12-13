"""Direct ContainerTarget and HarborTarget campaign execution for ``hillclimb.sdk``."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Optional
from uuid import UUID

from ..client import Event, HillclimbError
from ..config_toml.compile import derive_spend_ceilings
from ..config_toml import (
    OptimizerConfig,
    build_role_profile,
    build_search_options,
    resolve_proposer_endpoint,
)
from ..removed_knobs import WALL_STOP_REASON, effective_wall_seconds, public_stop_reason
from ._common import (
    _TERMINAL_STATUSES,
    _policy_digest,
    _serve_fastapi,
    _terminate_daemon_pid,
)
from .campaign import Campaign, OptimizationResult
from .loopback import _LoopbackProposerServer
from .targets import ContainerTarget, HarborTarget

_LOGGER = logging.getLogger(__name__)


def _resolve_target_splits(
    target: ContainerTarget | HarborTarget,
    train: Sequence[Any],
    val: Sequence[Any],
    heldout: Optional[Sequence[Any]],
) -> tuple[list[str], list[str], list[str]]:
    train_ids = [str(item) for item in train]
    val_ids = [str(item) for item in val]
    final_ids = [str(item) for item in (heldout or ())]
    if train_ids and val_ids:
        return train_ids, val_ids, final_ids
    for task_id, spec in target.tasks.items():
        split = str(spec.get("split", "")).lower() if isinstance(spec, Mapping) else ""
        if split in {"train", "train_reflect"}:
            train_ids.append(str(task_id))
        elif split in {"val", "validation", "val_pareto"}:
            val_ids.append(str(task_id))
        elif split in {"test", "final_test", "heldout"}:
            final_ids.append(str(task_id))
    if train_ids and val_ids:
        return train_ids, val_ids, final_ids
    all_ids = [str(tid) for tid in target.tasks]
    if len(all_ids) < 2:
        raise HillclimbError(
            "ContainerTarget/HarborTarget requires at least 2 tasks (or explicit train/val task IDs)"
        )
    split_at = max(1, len(all_ids) // 2)
    return all_ids[:split_at], all_ids[split_at:], final_ids


def _run_direct_target(
    *,
    run_id: UUID,
    run_dir: Path,
    seed_map: Mapping[str, str],
    seed_was_str: bool,
    target: ContainerTarget | HarborTarget,
    train: Sequence[Any],
    val: Sequence[Any],
    heldout: Optional[Sequence[Any]],
    opt_cfg: OptimizerConfig,
    proposer: Optional[Callable[..., Any]],
    proposer_url: Optional[str],
    proposer_provider: Optional[str],
    proposer_api_key_env: Optional[str],
    proposer_model: Optional[str],
    proposer_effort: Optional[str],
    resolved_daemon: str,
    loopback: bool,
    on_event: Optional[Callable[[Mapping[str, object]], None]],
    proposer_guidance: Optional[Any] = None,
) -> OptimizationResult:
    train_ids, val_ids, final_ids = _resolve_target_splits(target, train, val, heldout)
    model_route = opt_cfg.policy.model or opt_cfg.proposer.model or "default"
    seed_policy_content: dict[str, object] = (
        dict(target.seed_policy)
        if isinstance(target, ContainerTarget) and target.seed_policy is not None
        else {
            "prompts": dict(sorted(seed_map.items())),
            "harness": {},
            "environment": {},
            "model_route": model_route,
            "sampler_weights": None,
        }
    )
    if isinstance(target, ContainerTarget) and target.seed_harness:
        from ..request.targets import normalize_target_spec

        harness = dict(normalize_target_spec(target).seed_harness or {})
        if seed_policy_content.get("harness") and seed_policy_content["harness"] != harness:
            raise HillclimbError("ContainerTarget.seed_harness conflicts with the seed policy's harness")
        seed_policy_content["harness"] = harness
    seed_policy_id = _policy_digest(seed_policy_content)
    cap_micros = max(1, int(round(opt_cfg.stop.cap_usd * 1_000_000)))
    queue = opt_cfg.limits.to_queue_limits()
    rollout_ceiling_micros, effect_ceiling_micros = derive_spend_ceilings(cap_micros, queue)
    rollout_tokens_max = min(8192, queue["tokens_per_minute"] - queue["proposer_tokens_per_minute"])
    rollout_admission = {
        "ceiling_micros": rollout_ceiling_micros,
        "tokens_max": rollout_tokens_max,
        "queue": queue,
    }
    iterations = opt_cfg.stop.step_bound()
    effective_minibatch = max(1, min(len(train_ids), opt_cfg.minibatch))
    prompt_levers = tuple(opt_cfg.policy.write_mask.mutable_levers or tuple(seed_map))
    search_options = build_search_options(
        opt_cfg,
        prompt_levers=prompt_levers,
        train_count=len(train_ids),
        iterations=iterations,
        minibatch=effective_minibatch,
        callback_only=False,
    )
    if proposer_guidance is not None:
        from ..proposer_guidance import normalize_proposer_guidance

        pg_spec = normalize_proposer_guidance(
            proposer_guidance, allowed_levers=list(prompt_levers) or None
        )
        if pg_spec is not None:
            search_options["proposer_guidance"] = pg_spec.to_dict()

    with ExitStack() as stack:
        resolved_origin, resolved_auth_env = resolve_proposer_endpoint(
            opt_cfg,
            proposer_url=proposer_url,
            proposer_provider=proposer_provider,
            proposer_api_key_env=proposer_api_key_env,
            proposer_model=proposer_model,
        )
        loopback_proposer: Optional[_LoopbackProposerServer] = None
        if resolved_origin is not None:
            upstream_origin = resolved_origin
            upstream_auth_env = resolved_auth_env
        else:
            if not loopback and proposer is None:
                raise HillclimbError(
                    "optimize with ContainerTarget/HarborTarget requires `proposer_url`, "
                    "`proposer_provider`, `proposer` callable, or `loopback=True`"
                )
            loopback_proposer = _LoopbackProposerServer(
                proposer_fn=proposer,
                seed_map=seed_map,
                write_mask=opt_cfg.policy.write_mask,
                guidelines=opt_cfg.proposer,
            )
            upstream_origin = _serve_fastapi(loopback_proposer.build_app(), stack)
            upstream_auth_env = None

        role_profile = build_role_profile(
            opt_cfg,
            upstream_origin=upstream_origin,
            upstream_authorization_env=upstream_auth_env,
            effect_ceiling_micros=effect_ceiling_micros,
            queue=queue,
            proposer_model=proposer_model,
            proposer_effort=proposer_effort,
            proposer_provider=proposer_provider if loopback_proposer is None else "loopback",
        )
        runtime_mask = opt_cfg.policy.write_mask
        if opt_cfg.algorithm == "mipro":
            runtime_mask = runtime_mask.with_mipro_demonstrations()
        runtime_cfg = target.to_runtime_config(
            seed_policy_content=seed_policy_content,
            write_mask=runtime_mask,
            role_profile=role_profile,
            rollout_admission=rollout_admission,
        )
        target_identity = target.run_identity_receipt()
        campaign_config: dict[str, object] = {
            "algorithm_id": opt_cfg.algorithm,
            "run_id": str(run_id),
            "search": {
                "seed": opt_cfg.seed,
                "seed_policy": seed_policy_id,
                "train": train_ids,
                "validation": val_ids,
                "final_test": final_ids,
                "iterations": iterations,
                "minibatch": effective_minibatch,
                "options": search_options,
            },
            "runtime": runtime_cfg,
            "cap_micros": cap_micros,
            "effect_ceiling_micros": effect_ceiling_micros,
            "cache_mode": "off",
            "cache_dir": None,
        }
        if opt_cfg.algorithm == "gepa" and not final_ids:
            campaign_config["final_evaluation"] = "external_sealed"
        if target_identity is not None:
            campaign_config["target_identity"] = target_identity

        campaign = Campaign.start(
            campaign_config,
            daemon=resolved_daemon,
            directory=run_dir,
            run_id=run_id,
            tick_millis=2,
            optimizer_config=opt_cfg,
        )
        initial_pid: Optional[int] = None
        try:
            raw_pid = campaign.status().get("pid")
            if isinstance(raw_pid, int) and raw_pid > 0:
                initial_pid = raw_pid
        except HillclimbError as error:
            _LOGGER.debug("initial status probe failed for %s: %s", run_id, error)

        collected_events: list[dict[str, object]] = []

        def _collect(ev: Event) -> None:
            collected_events.append(dict(ev.envelope))
            if on_event is not None:
                on_event(ev.envelope)

        wait_started = time.monotonic()

        def _wall_stop(status: dict[str, object]) -> Optional[str]:
            # The daemon has no clock: enforce the (default) wall limit from the supervisor.
            elapsed = time.monotonic() - wait_started
            return WALL_STOP_REASON if elapsed >= effective_wall_seconds(opt_cfg.stop.max_wall_seconds) else None

        try:
            final_status = campaign.wait(
                timeout=max(30.0, effective_wall_seconds(opt_cfg.stop.max_wall_seconds) + 15.0),
                on_event=_collect,
                stop_check=_wall_stop,
            )
            visuals = campaign.visuals()
            champion_doc = campaign.champion()
        finally:
            daemon_pid = initial_pid
            try:
                status_now = campaign.status()
                raw_pid = status_now.get("pid")
                if isinstance(raw_pid, int) and raw_pid > 0:
                    daemon_pid = raw_pid
                if status_now.get("status") not in _TERMINAL_STATUSES:
                    campaign.cancel()
            except HillclimbError as error:
                _LOGGER.debug("cleanup status/cancel failed for %s: %s", run_id, error)
            _terminate_daemon_pid(daemon_pid)

    if final_status.get("status") in {"failed", "in_doubt"}:
        raise HillclimbError(
            f"campaign {run_id} ended with status {final_status.get('status')}: "
            f"{final_status.get('reason')}"
        )

    champion_id = str(
        (champion_doc.get("policy_id") if isinstance(champion_doc, Mapping) else None)
        or final_status.get("frozen_policy")
        or seed_policy_id
    )
    raw_prompts = champion_doc.get("prompts") if isinstance(champion_doc, Mapping) else None
    best_map = (
        {str(k): str(v) for k, v in raw_prompts.items()}
        if isinstance(raw_prompts, Mapping) and raw_prompts
        else dict(seed_map)
    )
    best_candidate: dict[str, str] | str = (
        best_map[next(iter(seed_map))] if seed_was_str and len(seed_map) == 1 else dict(best_map)
    )
    core = visuals.get("core", {}) if isinstance(visuals, Mapping) else {}
    summary = core.get("summary_metrics", {}) if isinstance(core, Mapping) else {}
    val_scores: dict[str, float] = {}
    cand_rows = (
        visuals.get("candidates", {}).get("rows", [])  # type: ignore[union-attr]
        if isinstance(visuals, Mapping) and isinstance(visuals.get("candidates"), Mapping)
        else []
    )
    for row in cand_rows:
        if (
            isinstance(row, Mapping)
            and isinstance(row.get("candidate_id"), str)
            and isinstance(row.get("score"), (int, float))
            and not isinstance(row.get("score"), bool)
        ):
            val_scores[str(row["candidate_id"])] = float(row["score"])

    raw_dev = summary.get("dev")
    best_score: Optional[float] = (
        val_scores[champion_id]
        if champion_id in val_scores
        else (
            float(raw_dev)
            if isinstance(raw_dev, (int, float)) and not isinstance(raw_dev, bool)
            else None
        )
    )
    raw_heldout = summary.get("heldout")
    heldout_score: Optional[float] = (
        float(raw_heldout)
        if isinstance(raw_heldout, (int, float)) and not isinstance(raw_heldout, bool)
        else None
    )
    raw_spent = final_status.get("spent_micros")
    spent_usd: Optional[float] = (
        int(raw_spent) / 1_000_000.0
        if isinstance(raw_spent, (int, float)) and not isinstance(raw_spent, bool)
        else None
    )
    proposer_tokens: Optional[int] = (
        loopback_proposer.prompt_tokens + loopback_proposer.completion_tokens
        if loopback_proposer is not None
        else None
    )
    rollouts_done = final_status.get("rollouts_completed")
    metric_calls = (
        int(rollouts_done)
        if isinstance(rollouts_done, int) and not isinstance(rollouts_done, bool)
        else 0
    )
    step_val = final_status.get("step")
    steps = int(step_val) if isinstance(step_val, int) and not isinstance(step_val, bool) else 0
    return OptimizationResult(
        run_id=str(run_id),
        status=str(final_status.get("status", "completed")),
        algorithm=opt_cfg.algorithm,
        best_candidate=best_candidate,
        best_candidate_map=best_map,
        champion_policy_id=champion_id,
        seed_score=val_scores.get(seed_policy_id),
        best_score=best_score,
        val_scores=val_scores,
        heldout_score=heldout_score,
        seed_heldout_score=None,
        spent_usd=spent_usd,
        total_tokens=proposer_tokens,
        steps=steps,
        metric_calls=metric_calls,
        stop_reason=public_stop_reason(final_status.get("_sdk_stop_reason") or final_status.get("reason") or final_status.get("status")),
        pareto_frontier=tuple(val_scores) if val_scores else (champion_id,),
        objective_metrics={},
        fell_back_to_seed=(champion_id == seed_policy_id),
        write_mask_refusals=loopback_proposer.write_mask_refusals if loopback_proposer is not None else 0,
        run_directory=run_dir,
        events=tuple(collected_events),
        candidate_maps={champion_id: dict(best_map)},
        target_identity=target_identity,
    )
