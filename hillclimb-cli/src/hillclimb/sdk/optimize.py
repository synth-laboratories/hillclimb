"""High-level ``optimize()`` entrypoint unified onto ``RunRequest`` and ``ResolvedRunPlan``."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import replace
from decimal import Decimal
import logging
import os
from pathlib import Path
import shutil
import time
from typing import Any, Optional

from ..client import Event, HillclimbError, Run
from ..typed_errors import live_execution_required
from ..config_toml.compile import derive_spend_ceilings
from ..config_toml import (
    OptimizerConfig, WriteMaskConfig, WriteMaskViolation,
    build_role_profile, build_search_options, load_optimizer_toml, resolve_proposer_endpoint,
)
from ..launcher import ALGORITHM_CHOICES, OptimizerType, default_daemon, optimizer_type_for, require_shipped_algorithm
from ..proposer_guidance import normalize_proposer_guidance, resolve_proposer_guidance_conflict
from ..removed_knobs import ROUND_KEYS, effective_wall_seconds, public_stop_reason, reject_plateau_rounds, rounds_removed
from ..request import (
    Affordances, CallbackTarget, ExecutionMode, Limits, Money, Posture, Preferences,
    ResolvedRunPlan, RunRequest, from_legacy_optimizer_config, load_run_request, plan_run,
)
from ._common import _TERMINAL_STATUSES, _new_run_id, _policy_digest, _serve_fastapi, _terminate_daemon_pid
from ._target_runner import _run_direct_target
from .campaign import Campaign, OptimizationResult
from .heldout import copy_heldout_error, format_heldout_unavailable_log
from .inprocess import _build_optimizer_config, _evaluate_heldout, _run_inprocess_loopback, _select_from_target_metrics
from .loopback import _CLOSEOUT_SENTINEL_ID, _LoopbackCallbackTarget, _LoopbackProposerServer
from .proposer_preflight import proposer_required, require_codex_sign_in
from .receipt import RunReceipt
from .targets import ContainerTarget, HarborTarget

__all__ = ["_run_inprocess_loopback", "optimize"]

_LOGGER = logging.getLogger(__name__)


def _is_daemon_executable(resolved_daemon: str) -> bool:
    candidate = Path(resolved_daemon)
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return True
    return shutil.which(resolved_daemon) is not None


def _attach_plan_and_receipt(
    res: OptimizationResult,
    plan: ResolvedRunPlan,
) -> OptimizationResult:
    from ..settled_run import persist_sdk_run_evidence

    pg_spec = normalize_proposer_guidance(getattr(plan, "proposer_guidance", None))
    if pg_spec is not None and res.proposer_guidance is None:
        res = replace(
            res,
            proposer_guidance=pg_spec.to_dict(),
            proposer_guidance_sha256=plan.proposer_guidance_sha256 or pg_spec.sha256(),
        )
    receipt = RunReceipt.from_optimization_result(res, plan=plan)
    try:
        persist_sdk_run_evidence(res, plan, receipt)
    except OSError as error:
        _LOGGER.warning("campaign %s: failed to persist SDK run evidence: %s", res.run_id, error)
    return replace(res, plan=plan, receipt=receipt)


def _result_from_plan_receipt(
    receipt: RunReceipt,
    events: Sequence[Mapping[str, object]],
    plan: ResolvedRunPlan,
) -> OptimizationResult:
    spent = receipt.spent_usd_micros
    tokens = receipt.tokens_used
    return OptimizationResult(
        run_id=receipt.run_id,
        status=receipt.status,
        algorithm=receipt.algorithm,
        best_candidate=receipt.best_candidate,
        best_candidate_map=dict(receipt.best_candidate_map),
        champion_policy_id=receipt.champion_policy_id,
        seed_score=receipt.seed_score,
        best_score=receipt.best_score,
        val_scores=dict(receipt.val_scores),
        heldout_score=receipt.heldout_score,
        seed_heldout_score=receipt.seed_heldout_score,
        spent_usd=(spent.value / 1_000_000) if spent.value is not None else None,
        total_tokens=tokens.value,
        steps=receipt.steps,
        metric_calls=receipt.metric_calls,
        stop_reason=receipt.stop_reason,
        pareto_frontier=receipt.pareto_frontier,
        objective_metrics={k: dict(v) for k, v in receipt.objective_metrics.items()},
        fell_back_to_seed=receipt.fell_back_to_seed,
        write_mask_refusals=receipt.write_mask_refusals,
        run_directory=receipt.run_directory,
        events=tuple(dict(e) for e in events),
        candidate_maps={k: dict(v) for k, v in receipt.candidate_maps.items()},
        plan=plan,
        receipt=receipt,
        target_identity=dict(receipt.target_identity) if receipt.target_identity is not None else None,
        heldout_status=receipt.heldout_status,
        heldout_error=copy_heldout_error(receipt.heldout_error),
        proposer_guidance=dict(receipt.proposer_guidance) if receipt.proposer_guidance is not None else None,
        proposer_guidance_sha256=receipt.proposer_guidance_sha256,
    )


def _run_declarative_request(
    request_or_plan: RunRequest | ResolvedRunPlan,
    *,
    evaluate: Optional[Callable[[Any, Any], Any]],
    train: Sequence[Any],
    validation: Sequence[Any],
    heldout: Optional[Sequence[Any]],
    proposer: Optional[Callable[..., Any]],
    rubric_judge: Optional[Callable[[str, str], tuple[str, Mapping[str, object]]]],
    daemon: Optional[str],
    directory: Optional[Path | str],
    on_event: Optional[Callable[[Mapping[str, object]], None]],
    proposer_guidance: Optional[Any] = None,
) -> RunReceipt:
    if request_or_plan.execution_mode is not ExecutionMode.LIVE:
        raise live_execution_required("Only live execution is supported for new SDK runs.", HillclimbError)
    if isinstance(request_or_plan, ResolvedRunPlan):
        if proposer_guidance is not None:
            resolve_proposer_guidance_conflict(
                proposer_guidance, request_or_plan.proposer_guidance,
                top_field="proposer_guidance", nested_field="plan.proposer_guidance",
            )
        plan = request_or_plan
    else:
        req = request_or_plan
        if proposer_guidance is not None:
            merged_pg = resolve_proposer_guidance_conflict(
                proposer_guidance, req.proposer_guidance,
                top_field="proposer_guidance", nested_field="request.proposer_guidance",
            )
            req = replace(req, proposer_guidance=merged_pg)
        plan = plan_run(req)
    require_shipped_algorithm(plan.algorithm, experimental=plan.request.experimental)
    run_id = _new_run_id()
    run_dir = (
        Path(directory).expanduser().resolve()
        if directory is not None
        else Run.locate(run_id).directory
    )
    if plan.engine_family == "autoresearch":
        from ..autoresearch.plan_runner import run_plan_autoresearch

        receipt, _ = run_plan_autoresearch(
            plan,
            proposer=proposer,
            evaluate=evaluate,
            train=train,
            val=validation,
            heldout=heldout,
            output_dir=run_dir,
            run_id=str(run_id),
            on_event=on_event,
        )
        return receipt

    cb_target = plan.target_obj if isinstance(plan.target_obj, CallbackTarget) else None
    eff_eval = evaluate or (cb_target.evaluate if cb_target else None)
    eff_train = list(train) or list(cb_target.train or ()) if cb_target else list(train)
    eff_val = list(validation) or list(cb_target.validation or ()) if cb_target else list(validation)
    eff_heldout = heldout if heldout is not None else (cb_target.heldout if cb_target else None)
    seed_raw = (
        dict(cb_target.seed_policy)
        if (cb_target and cb_target.seed_policy)
        else (
            dict(plan.target.seed_policy)
            if (plan.target and plan.target.seed_policy)
            else {"stage2_system": "Seed instruction."}
        )
    )
    seed_map = {str(k): str(v) for k, v in seed_raw.items()}
    res = optimize(
        seed_map,
        evaluate=eff_eval,
        train=eff_train,
        val=eff_val,
        heldout=eff_heldout,
        algo=plan.algorithm,
        cost_usd_max=plan.cost_usd_max,
        wall_time_seconds_max=plan.wall_time_seconds_max,
        target=plan.target_obj if isinstance(plan.target_obj, (ContainerTarget, HarborTarget)) else None,
        proposer=proposer,
        rubric_judge=rubric_judge,
        daemon=daemon,
        directory=run_dir,
        max_metric_calls=plan.evaluations_max,
        seed_num=plan.random_seed,
        write_mask=plan.write_mask,
        proposer_guidance=plan.proposer_guidance,
        on_event=on_event,
    )
    return RunReceipt.from_optimization_result(res, plan=plan)


def optimize(
    seed: RunRequest | ResolvedRunPlan | Path | str | Mapping[str, str],
    evaluate: Optional[Callable[[Any, Any], Any]] = None,
    train: Sequence[Any] = (),
    val: Sequence[Any] = (),
    *,
    validation: Sequence[Any] = (),
    heldout: Optional[Sequence[Any]] = None,
    cost_usd_max: str | Decimal | Money | None = None,
    wall_time_seconds_max: Optional[int] = None,
    posture: Posture | str | None = None,
    random_seed: Optional[int] = None,
    algo: Optional[str] = None,
    cap_usd: Optional[float] = None,
    config: Optional[OptimizerConfig | RunRequest | Path | str] = None,
    target: Optional[ContainerTarget | HarborTarget | Any] = None,
    proposer: Optional[Callable[..., Any]] = None,
    proposer_url: Optional[str] = None,
    proposer_provider: Optional[str] = None,
    proposer_api_key_env: Optional[str] = None,
    proposer_model: Optional[str] = None,
    proposer_effort: Optional[str] = None,
    proposer_guidance: Optional[Any] = None,
    rubric_judge: Optional[Callable[[str, str], tuple[str, Mapping[str, object]]]] = None,
    daemon: Optional[str] = None,
    directory: Optional[Path | str] = None,
    minibatch: Optional[int] = None,
    max_metric_calls: Optional[int] = None,
    seed_num: Optional[int] = None,
    write_mask: Optional[WriteMaskConfig] = None,
    objective_aggregator: Optional[Callable[[Mapping[str, float]], float]] = None,
    loopback: bool = False,
    on_event: Optional[Callable[[Mapping[str, object]], None]] = None,
    experimental: bool = False,
    **removed: Any,
) -> Any:
    """Optimize a ``RunRequest`` (returning ``RunReceipt``) or ergonomic callback/target seed.

    ``experimental=True`` opts in to experimental release algorithms (AR-SINGLE,
    AR-SWARM in Hillclimb 0.3.0); a ``ResolvedRunPlan`` carries its request's opt-in.

    Runs stop on ``cap_usd``/``cost_usd_max``, ``wall_time_seconds_max``, plateau, or
    ``max_metric_calls``; removed iteration-count knobs raise.
    """
    if type(experimental) is not bool:
        raise TypeError("optimize() experimental must be a boolean")
    if algo is not None:
        require_shipped_algorithm(algo, experimental=experimental)
    for key in removed:
        if key in ROUND_KEYS:
            raise rounds_removed(f"optimize({key}=...)")
        reject_plateau_rounds({key: None}, "optimize()")
        raise TypeError(f"optimize() got an unexpected keyword argument {key!r}")
    if loopback:
        raise live_execution_required("Only live execution is supported for new SDK runs.", HillclimbError)
    eff_val = validation if validation else val

    if isinstance(seed, RunRequest) and experimental:
        seed = replace(seed, experimental=True)
    if isinstance(seed, Path) or (
        isinstance(seed, str)
        and evaluate is None
        and not train
        and seed.strip().lower().endswith((".toml", ".json"))
        and Path(seed).expanduser().is_file()
    ):
        seed = load_run_request(seed, allow_legacy=True)
        if experimental:
            seed = replace(seed, experimental=True)
    if isinstance(seed, (RunRequest, ResolvedRunPlan)):
        return _run_declarative_request(
            seed, evaluate=evaluate, train=train, validation=eff_val, heldout=heldout,
            proposer=proposer, rubric_judge=rubric_judge, daemon=daemon,
            directory=directory, on_event=on_event, proposer_guidance=proposer_guidance,
        )

    loaded_config: Optional[OptimizerConfig] = None
    if isinstance(config, (Path, str)):
        loaded_config = load_optimizer_toml(config)
    elif isinstance(config, OptimizerConfig):
        loaded_config = config

    eff_cap_usd = cap_usd
    if cost_usd_max is not None:
        eff_cap_usd = Money.parse(cost_usd_max, field="cost_usd_max").usd_micros / 1_000_000.0
    eff_seed_num = random_seed if random_seed is not None else seed_num

    effective_algo_hint = (
        algo.strip().lower()
        if algo is not None and algo.strip()
        else (loaded_config.algorithm if loaded_config is not None else "gepa")
    )
    is_ar_algo = effective_algo_hint in ALGORITHM_CHOICES and (
        optimizer_type_for(effective_algo_hint) is OptimizerType.AUTORESEARCH
    )

    if isinstance(seed, str):
        if not seed.strip():
            if target is not None and is_ar_algo:
                seed_map: dict[str, str] = {}
                seed_was_str = False
            else:
                raise HillclimbError("seed prompt must be non-empty")
        else:
            seed_map = {"stage2_system": seed}
            seed_was_str = True
    elif isinstance(seed, Mapping) and seed:
        seed_map = {str(k): str(v) for k, v in seed.items()}
        seed_was_str = False
    elif isinstance(seed, Mapping) and not seed and target is not None and is_ar_algo:
        seed_map = {}
        seed_was_str = False
    else:
        raise HillclimbError("seed must be a non-empty string or mapping of lever -> text")

    opt_cfg = _build_optimizer_config(
        seed_map=seed_map,
        algo=algo,
        cap_usd=eff_cap_usd,
        config=loaded_config,
        minibatch=minibatch,
        max_metric_calls=max_metric_calls,
        seed_num=eff_seed_num,
        write_mask=write_mask,
    )
    if wall_time_seconds_max is not None:
        opt_cfg = replace(
            opt_cfg,
            stop=replace(opt_cfg.stop, max_wall_seconds=float(wall_time_seconds_max)),
        )

    if evaluate is None and target is None:
        raise HillclimbError("optimize requires either an `evaluate` callback or a `target`")
    if evaluate is not None and (not train or not eff_val):
        raise HillclimbError("optimize with a callback requires non-empty `train` and `val` splits")

    if opt_cfg.algorithm == "go-ex" and evaluate is not None and target is None:
        raise HillclimbError(
            "Algorithm 'go-ex' (GELO) requires a checkpoint-capable ContainerTarget or HarborTarget, "
            "not a Python evaluate callback; use algo='gepa', 'mipro', or 'mapo' for callback targets."
        )

    base_v2_req = from_legacy_optimizer_config(opt_cfg)
    if experimental:
        base_v2_req = replace(base_v2_req, experimental=True)
    if base_v2_req.execution_mode is not ExecutionMode.LIVE or (
        opt_cfg.autoresearch is not None and opt_cfg.autoresearch.loopback
    ):
        raise live_execution_required("Only live execution is supported for new SDK runs.", HillclimbError)
    if posture is not None:
        base_v2_req = replace(base_v2_req, preferences=Preferences(posture=Posture(posture)))
    new_target: Any = None
    if target is not None:
        new_target = target
    elif evaluate is not None:
        new_target = CallbackTarget(
            evaluate=evaluate,
            seed_policy=seed_map,
            train=train,
            validation=eff_val,
            heldout=heldout,
        )
    if new_target is not None:
        eff_aff = (
            replace(base_v2_req.affordances, target=new_target)
            if base_v2_req.affordances is not None
            else Affordances(target=new_target)
        )
        base_v2_req = replace(base_v2_req, target=new_target, affordances=eff_aff)
    if base_v2_req.execution_mode is ExecutionMode.LIVE and (
        base_v2_req.limits is None or base_v2_req.limits.cost_usd_max_micros == 0
    ):
        base_v2_req = replace(base_v2_req, limits=Limits(cost_usd_max="1.00"))
    if proposer_guidance is not None:
        base_v2_req = replace(
            base_v2_req,
            proposer_guidance=normalize_proposer_guidance(proposer_guidance),
        )
    resolved_plan = plan_run(base_v2_req, org_cost_tranche_usd_max=None)

    run_id = _new_run_id()
    run_dir = (
        Path(directory).expanduser().resolve()
        if directory is not None
        else Run.locate(run_id).directory
    )

    if opt_cfg.optimizer_type is OptimizerType.AUTORESEARCH:
        # Execute exactly the plan `plan_run` validated (topology, Temper backend), never a
        # separately-defaulted legacy runtime.
        from ..autoresearch.plan_runner import run_plan_autoresearch

        receipt, events = run_plan_autoresearch(
            resolved_plan,
            proposer=proposer,
            evaluate=evaluate,
            seed_map=seed_map,
            seed_was_str=seed_was_str,
            train=train,
            val=eff_val,
            heldout=heldout,
            output_dir=run_dir,
            run_id=str(run_id),
            on_event=on_event,
        )
        return _result_from_plan_receipt(receipt, events, resolved_plan)

    resolved_daemon = daemon or default_daemon()
    daemon_available = _is_daemon_executable(resolved_daemon)

    if evaluate is None:
        assert target is not None
        if not daemon_available:
            raise HillclimbError(
                f"hillclimb-daemon binary not found at {resolved_daemon!r}; pass daemon=... "
                "for ContainerTarget/HarborTarget optimization"
            )
        res = _run_direct_target(
            run_id=run_id,
            run_dir=run_dir,
            seed_map=seed_map,
            seed_was_str=seed_was_str,
            target=target,
            train=train,
            val=eff_val,
            heldout=heldout,
            opt_cfg=opt_cfg,
            proposer=proposer,
            proposer_url=proposer_url,
            proposer_provider=proposer_provider,
            proposer_api_key_env=proposer_api_key_env,
            proposer_model=proposer_model,
            proposer_effort=proposer_effort,
            resolved_daemon=resolved_daemon,
            loopback=False,
            on_event=on_event,
            proposer_guidance=resolved_plan.proposer_guidance,
        )
        return _attach_plan_and_receipt(res, resolved_plan)

    if not daemon_available:
        raise HillclimbError(
            f"hillclimb-daemon binary not found at {resolved_daemon!r}; pass daemon=..."
        )

    train_tasks = {f"train-{idx}": row for idx, row in enumerate(train)}
    val_tasks = {f"val-{idx}": row for idx, row in enumerate(eff_val)}
    model_route = opt_cfg.policy.model or opt_cfg.proposer.model or "default"
    seed_policy_content = {
        "prompts": dict(sorted(seed_map.items())),
        "harness": {},
        "environment": {},
        "model_route": model_route,
        "sampler_weights": None,
    }
    seed_policy_id = _policy_digest(seed_policy_content)

    effective_mask = opt_cfg.policy.write_mask
    daemon_mask = (
        effective_mask.with_mipro_demonstrations() if opt_cfg.algorithm == "mipro" else effective_mask
    ).to_rust_write_mask()

    callback_target = _LoopbackCallbackTarget(
        seed_map=seed_map,
        seed_was_str=seed_was_str,
        evaluate=evaluate,
        train_tasks=train_tasks,
        val_tasks=val_tasks,
        write_mask=effective_mask,
        guidelines=opt_cfg.proposer,
        algo=opt_cfg.algorithm,
        seed_policy_id=seed_policy_id,
        model_route=model_route,
        scoring=opt_cfg.scoring,
        rubric_judge=rubric_judge,
    )

    with ExitStack() as stack:
        target_origin = _serve_fastapi(callback_target.build_app(), stack)
        resolved_origin, resolved_auth_env = resolve_proposer_endpoint(
            opt_cfg,
            proposer_url=proposer_url,
            proposer_provider=proposer_provider,
            proposer_api_key_env=proposer_api_key_env,
            proposer_model=proposer_model,
        )
        if resolved_origin is not None:
            require_codex_sign_in(resolved_origin)
            upstream_origin = resolved_origin
            upstream_auth_env = resolved_auth_env
            loopback_proposer = None
        else:
            if proposer is None:
                raise proposer_required()
            loopback_proposer = _LoopbackProposerServer(
                proposer_fn=proposer,
                seed_map=seed_map,
                write_mask=effective_mask,
                guidelines=opt_cfg.proposer,
            )
            upstream_origin = _serve_fastapi(loopback_proposer.build_app(), stack)
            upstream_auth_env = None

        cap_micros = max(1, int(round(opt_cfg.stop.cap_usd * 1_000_000)))
        queue = opt_cfg.limits.to_queue_limits()
        rollout_ceiling_micros, effect_ceiling_micros = derive_spend_ceilings(cap_micros, queue)
        effective_minibatch = max(1, min(len(train_tasks), opt_cfg.minibatch))
        iterations = opt_cfg.stop.step_bound()
        prompt_levers = tuple(effective_mask.mutable_levers or tuple(seed_map))
        search_options = build_search_options(
            opt_cfg,
            prompt_levers=prompt_levers,
            train_count=len(train_tasks),
            iterations=iterations,
            minibatch=effective_minibatch,
            callback_only=True,
        )
        if resolved_plan.proposer_guidance is not None:
            pg_spec = normalize_proposer_guidance(
                resolved_plan.proposer_guidance, allowed_levers=list(prompt_levers) or None
            )
            if pg_spec is not None:
                search_options["proposer_guidance"] = pg_spec.to_dict()

        final_test_ids: list[str] = []
        final_evaluation = "external_sealed"
        all_target_tasks: dict[str, dict[str, str]] = {
            **{k: {"row_id": k} for k in train_tasks},
            **{k: {"row_id": k} for k in val_tasks},
        }
        if opt_cfg.algorithm != "gepa":
            final_evaluation = "internal"
            final_test_ids = [_CLOSEOUT_SENTINEL_ID]
            all_target_tasks[_CLOSEOUT_SENTINEL_ID] = {"row_id": _CLOSEOUT_SENTINEL_ID}

        rollout_tokens_max = min(
            8192, queue["tokens_per_minute"] - queue["proposer_tokens_per_minute"]
        )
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

        campaign_config: dict[str, object] = {
            "algorithm_id": opt_cfg.algorithm,
            "run_id": str(run_id),
            "search": {
                "seed": opt_cfg.seed,
                "seed_policy": seed_policy_id,
                "train": list(train_tasks),
                "validation": list(val_tasks),
                "final_test": final_test_ids,
                "iterations": iterations,
                "minibatch": effective_minibatch,
                "options": search_options,
            },
            "runtime": {
                "container": {
                    "seed_policy": seed_policy_content,
                    "write_mask": daemon_mask,
                    "target": {
                        "base_url": target_origin,
                        "timeout_seconds": max(5, int(opt_cfg.limits.request_timeout_seconds)),
                        "namespace": opt_cfg.target.namespace,
                        "harness": opt_cfg.target.harness,
                        "provider": opt_cfg.target.provider,
                        "tasks": all_target_tasks,
                    },
                    "target_metadata_sha256": callback_target.metadata_sha256,
                    "rollout": {
                        "ceiling_micros": rollout_ceiling_micros,
                        "tokens_max": rollout_tokens_max,
                        "queue": queue,
                    },
                    "role": role_profile,
                }
            },
            "cap_micros": cap_micros,
            "effect_ceiling_micros": effect_ceiling_micros,
            "cache_mode": "off",
            "cache_dir": None,
        }
        if opt_cfg.algorithm == "gepa":
            campaign_config["final_evaluation"] = final_evaluation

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

        started_at = time.monotonic()
        collected_events: list[dict[str, object]] = []
        last_best_val: Optional[float] = None
        last_gain_at = time.monotonic()
        observed_candidates = 0

        def _measured_tokens() -> int:
            prop = loopback_proposer.prompt_tokens + loopback_proposer.completion_tokens if loopback_proposer is not None else 0
            return int(callback_target.total_tokens) + int(prop)

        def _check_stop(status: dict[str, object]) -> Optional[str]:
            nonlocal last_best_val, last_gain_at, observed_candidates
            if status.get("status") == "paused" and any(
                tok in str(status.get("reason") or "").lower()
                for tok in ("budget", "cap", "reservation")
            ):
                return "cap_usd"
            if status.get("frozen_policy") is not None:
                return None
            with callback_target._lock:
                calls = callback_target.metric_calls
                vals = [
                    sum(scores.values()) / len(scores)
                    for scores in callback_target.val_scores_by_policy.values()
                    if len(scores) == len(val_tasks)
                ]
                if len(vals) > observed_candidates:
                    observed_candidates = len(vals)
                    latest = vals[-1]
                    if last_best_val is None or latest > last_best_val:
                        last_best_val = latest
                        last_gain_at = time.monotonic()
            if loopback_proposer is not None and loopback_proposer.write_mask_refusals > 0:
                return "write_mask_refusal"
            raw_spent = status.get("spent_micros")
            measured_spent_usd = (
                float(raw_spent) / 1_000_000.0
                if isinstance(raw_spent, (int, float)) and not isinstance(raw_spent, bool)
                else None
            )
            return opt_cfg.stop.check_stop(
                spent_usd=measured_spent_usd,
                metric_calls=calls,
                elapsed_seconds=time.monotonic() - started_at,
                best_score=last_best_val,
                seconds_since_improvement=time.monotonic() - last_gain_at,
                total_tokens=_measured_tokens(),
            )

        def _collect(ev: Event) -> None:
            collected_events.append(dict(ev.envelope))
            if on_event is not None:
                on_event(ev.envelope)

        try:
            final_status = campaign.wait(
                timeout=max(30.0, effective_wall_seconds(opt_cfg.stop.max_wall_seconds) + 15.0),
                on_event=_collect,
                stop_check=_check_stop,
            )
            visuals = campaign.visuals()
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

    if callback_target.write_mask_refusals > 0 or (
        loopback_proposer is not None and loopback_proposer.write_mask_refusals > 0
    ):
        detail = (
            loopback_proposer.last_refusal
            if loopback_proposer is not None and loopback_proposer.last_refusal
            else "proposer or target revision violated [policy.write_mask]"
        )
        raise WriteMaskViolation(detail)

    if final_status.get("status") in {"failed", "in_doubt"}:
        raise HillclimbError(
            f"campaign {run_id} ended with status {final_status.get('status')}: "
            f"{final_status.get('reason')}"
        )

    champion_id, metric_table, val_scores, fell_back, frontier = _select_from_target_metrics(
        callback_target, seed_policy_id, opt_cfg.objectives, objective_aggregator
    )
    best_map = dict(callback_target.prompts_by_id.get(champion_id, seed_map))
    heldout_eval = _evaluate_heldout(
        evaluate=evaluate,
        seed_map=seed_map,
        best_map=best_map,
        seed_was_str=seed_was_str,
        heldout=heldout,
    )
    if heldout_eval.error is not None:
        _LOGGER.warning("campaign %s: %s", run_id, format_heldout_unavailable_log(heldout_eval.error))
    best_candidate: dict[str, str] | str = (
        best_map[next(iter(seed_map))] if seed_was_str and len(seed_map) == 1 else dict(best_map)
    )
    algo_visual = visuals.get("algo", {}) if isinstance(visuals, Mapping) else {}
    raw_gen = algo_visual.get("generation") if isinstance(algo_visual, Mapping) else None
    steps = (
        int(raw_gen)
        if isinstance(raw_gen, int) and not isinstance(raw_gen, bool)
        else max(0, len(callback_target.candidate_order) - 1)
    )
    stop_reason = public_stop_reason(
        final_status.get("_sdk_stop_reason")
        or (algo_visual.get("search_stop_reason") if isinstance(algo_visual, Mapping) else None)
        or final_status.get("reason")
        or final_status.get("status")
        or "completed"
    )
    proposer_tokens: Optional[int] = (
        loopback_proposer.prompt_tokens + loopback_proposer.completion_tokens
        if loopback_proposer is not None
        else None
    )
    total_tokens: Optional[int] = (
        callback_target.total_tokens + proposer_tokens
        if proposer_tokens is not None
        else (callback_target.total_tokens if callback_target.total_tokens > 0 else None)
    )
    raw_final_spent = final_status.get("spent_micros")
    final_spent_usd: Optional[float] = (
        int(raw_final_spent) / 1_000_000.0
        if isinstance(raw_final_spent, (int, float)) and not isinstance(raw_final_spent, bool)
        else None
    )
    candidate_maps = {
        cid: dict(callback_target.prompts_by_id[cid])
        for cid in val_scores
        if cid in callback_target.prompts_by_id
    }
    res = OptimizationResult(
        run_id=str(run_id),
        status=str(final_status.get("status", "completed")),
        algorithm=opt_cfg.algorithm,
        best_candidate=best_candidate,
        best_candidate_map=best_map,
        champion_policy_id=champion_id,
        seed_score=val_scores.get(seed_policy_id),
        best_score=val_scores.get(champion_id),
        val_scores=val_scores,
        heldout_score=heldout_eval.heldout_score,
        seed_heldout_score=heldout_eval.seed_heldout_score,
        spent_usd=final_spent_usd,
        total_tokens=total_tokens,
        steps=steps,
        metric_calls=callback_target.metric_calls,
        stop_reason=stop_reason,
        pareto_frontier=frontier,
        objective_metrics=metric_table,
        fell_back_to_seed=fell_back,
        write_mask_refusals=(
            callback_target.write_mask_refusals
            + (loopback_proposer.write_mask_refusals if loopback_proposer is not None else 0)
        ),
        run_directory=run_dir,
        events=tuple(collected_events),
        candidate_maps=candidate_maps,
        heldout_status=heldout_eval.status,
        heldout_error=heldout_eval.error,
    )
    return _attach_plan_and_receipt(res, resolved_plan)
