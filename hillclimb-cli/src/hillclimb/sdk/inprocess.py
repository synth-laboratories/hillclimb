"""Configuration normalization, selection helpers, and in-process loopback optimization."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Optional
from uuid import UUID

from ..config_toml import (
    ObjectiveCandidate,
    ObjectivesConfig,
    OptimizerConfig,
    OptimizerConfigError,
    PolicyConfig,
    ScoringMode,
    StopConfig,
    WriteMaskConfig,
    WriteMaskViolation,
    load_optimizer_toml,
    materialize_problem_context,
    score_hybrid,
    select_champion,
)
from ..launcher import (
    ALGORITHM_CHOICES,
    OptimizerType,
    canonical_algorithm,
    optimizer_type_for,
)
from ..removed_knobs import SAFETY_CAP_REASON, public_stop_reason, safety_iteration_cap
from ._common import _normalize_eval_output, _sha256_hex
from .campaign import OptimizationResult
from .heldout import HeldoutEvaluation, evaluate_heldout_splits, format_heldout_unavailable_log
from .loopback import _LoopbackCallbackTarget, optimized_step_marker

_LOGGER = logging.getLogger(__name__)


def _build_optimizer_config(
    *,
    seed_map: Mapping[str, str],
    algo: Optional[str],
    cap_usd: Optional[float],
    config: Optional[OptimizerConfig | Path | str],
    minibatch: Optional[int],
    max_metric_calls: Optional[int],
    seed_num: Optional[int],
    write_mask: Optional[WriteMaskConfig],
) -> OptimizerConfig:
    if isinstance(config, (Path, str)):
        base = load_optimizer_toml(config)
    elif isinstance(config, OptimizerConfig):
        base = config
    else:
        raw_algo = (algo or "gepa").strip().lower()
        canonical = canonical_algorithm(raw_algo) if raw_algo in ALGORITHM_CHOICES else raw_algo
        opt_type = optimizer_type_for(canonical) if canonical in ALGORITHM_CHOICES else OptimizerType.SPECIALTY
        base = OptimizerConfig(
            algorithm=canonical,
            optimizer_type=opt_type,
            seed=seed_num if seed_num is not None else 0,
            minibatch=minibatch if minibatch is not None else 4,
            policy=PolicyConfig(
                write_mask=write_mask or WriteMaskConfig(mutable_levers=tuple(seed_map)),
            ),
            stop=StopConfig(
                cap_usd=cap_usd if cap_usd is not None else 1.0,
                max_metric_calls=max_metric_calls,
            ),
        )
        return base

    effective_algo = (
        canonical_algorithm(algo.strip().lower())
        if algo is not None and algo.strip()
        else base.algorithm
    )
    effective_type = (
        optimizer_type_for(effective_algo) if effective_algo in ALGORITHM_CHOICES else base.optimizer_type
    )
    effective_stop = StopConfig(
        cap_usd=cap_usd if cap_usd is not None else base.stop.cap_usd,
        max_metric_calls=(
            max_metric_calls if max_metric_calls is not None else base.stop.max_metric_calls
        ),
        max_wall_seconds=base.stop.max_wall_seconds,
        plateau_seconds=base.stop.plateau_seconds,
        tokens_max=base.stop.tokens_max,
        target_score=base.stop.target_score,
    )
    effective_policy = PolicyConfig(
        model=base.policy.model,
        provider=base.policy.provider,
        url=base.policy.url,
        api_key_env=base.policy.api_key_env,
        write_mask=write_mask if write_mask is not None else base.policy.write_mask,
    )
    return OptimizerConfig(
        schema_version=base.schema_version,
        algorithm=effective_algo,
        optimizer_type=effective_type,
        seed=seed_num if seed_num is not None else base.seed,
        minibatch=minibatch if minibatch is not None else base.minibatch,
        proposer=base.proposer,
        scoring=base.scoring,
        objectives=base.objectives,
        policy=effective_policy,
        target=base.target,
        limits=base.limits,
        stop=effective_stop,
        autoresearch=base.autoresearch,
        swarm=base.swarm,
        mapo=base.mapo,
        gelo=base.gelo,
        source_path=base.source_path,
    )


def _select_from_target_metrics(
    target: _LoopbackCallbackTarget,
    seed_policy_id: str,
    objectives: ObjectivesConfig,
    aggregator: Optional[Callable[[Mapping[str, float]], float]],
) -> tuple[str, dict[str, dict[str, float]], dict[str, float], bool, tuple[str, ...]]:
    candidates: list[ObjectiveCandidate] = []
    metric_table: dict[str, dict[str, float]] = {}
    val_scores: dict[str, float] = {}

    for pid in target.candidate_order:
        raw_metrics = target.val_metrics_by_policy.get(pid)
        if not raw_metrics:
            continue
        means = {
            metric_name: sum(values) / len(values)
            for metric_name, values in raw_metrics.items()
            if values
        }
        if not means:
            continue
        if "reward" in means:
            val_scores[pid] = means["reward"]
        metric_table[pid] = means
        candidates.append(
            ObjectiveCandidate(
                candidate_id=pid,
                metrics=means,
                is_seed=(pid == seed_policy_id),
                payload=target.prompts_by_id.get(pid),
            )
        )

    if not candidates:
        return (
            seed_policy_id,
            {},
            {},
            True,
            (seed_policy_id,),
        )

    can_use_objectives = all(
        spec.name in c.metrics
        for c in candidates
        for spec in objectives.objectives
    )
    if can_use_objectives:
        selection = select_champion(
            candidates,
            objectives,
            seed_id=seed_policy_id,
            aggregator=aggregator,
        )
        return (
            selection.candidate_id,
            metric_table,
            val_scores,
            selection.fell_back_to_seed,
            selection.frontier,
        )

    if not val_scores:
        return seed_policy_id, metric_table, val_scores, True, (seed_policy_id,)

    best_pid = max(val_scores, key=lambda pid: (val_scores[pid], pid))
    return best_pid, metric_table, val_scores, False, tuple(val_scores)


def _evaluate_heldout(
    *,
    evaluate: Callable[[Any, Any], Any],
    seed_map: Mapping[str, str],
    best_map: Mapping[str, str],
    seed_was_str: bool,
    heldout: Optional[Sequence[Any]],
) -> HeldoutEvaluation:
    def _arg(prompts: Mapping[str, str]) -> Any:
        if seed_was_str and len(seed_map) == 1:
            return prompts[next(iter(seed_map))]
        return dict(prompts)

    def _score_row(prompts: Mapping[str, str], row: Any) -> float:
        score, *_ = _normalize_eval_output(evaluate(_arg(prompts), row))
        return score

    return evaluate_heldout_splits(
        seed_map=seed_map,
        champion_map=best_map,
        heldout=heldout,
        score_row=_score_row,
    )


def loopback_policy_id(prompts: Mapping[str, str]) -> str:
    """Policy id the in-process loopback driver keys `val_scores` and the champion by."""
    return "sha256:" + _sha256_hex({"prompts": dict(sorted(prompts.items()))})


def _run_inprocess_loopback(
    *,
    run_id: UUID,
    run_dir: Path,
    seed_map: Mapping[str, str],
    seed_was_str: bool,
    evaluate: Callable[[Any, Any], Any],
    train: Sequence[Any],
    val: Sequence[Any],
    heldout: Optional[Sequence[Any]],
    opt_cfg: OptimizerConfig,
    proposer: Optional[Callable[..., Any]],
    objective_aggregator: Optional[Callable[[Mapping[str, float]], float]],
    on_event: Optional[Callable[[Mapping[str, object]], None]],
    rubric_judge: Optional[Callable[[str, str], tuple[str, Mapping[str, object]]]] = None,
    clock: Callable[[], float] = time.monotonic,
) -> OptimizationResult:
    """Fast deterministic loopback driver used when no external daemon/proposer is attached.

    Stops on spend, tokens, evaluations, wall time (default enforced) or plateau time; the
    iteration guard is a last-resort `safety_cap`, generous enough not to bind first in practice.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    if opt_cfg.proposer.context.files:
        materialize_problem_context(opt_cfg, run_dir / "native-role-context" / "problem_context")

    def _arg(prompts: Mapping[str, str]) -> Any:
        if seed_was_str and len(seed_map) == 1:
            return prompts[next(iter(seed_map))]
        return dict(prompts)

    events: list[dict[str, object]] = []
    started = clock()
    metric_calls = 0
    total_tokens = 0
    spent_micros = 0
    write_mask_refusals = 0
    candidates_by_id: dict[str, dict[str, str]] = {}
    metrics_by_id: dict[str, dict[str, float]] = {}
    val_scores: dict[str, float] = {}

    def _eval_split(prompts: Mapping[str, str], rows: Sequence[Any]) -> tuple[dict[str, float], list[str]]:
        nonlocal metric_calls, total_tokens, spent_micros
        scores: list[float] = []
        costs: list[float] = []
        tokens_list: list[float] = []
        latencies: list[float] = []
        extra_acc: dict[str, list[float]] = {}
        feedbacks: list[str] = []
        for row in rows:
            t0 = time.perf_counter()
            raw = evaluate(_arg(prompts), row)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            sc, fb, extras, c_mic, tok = _normalize_eval_output(raw)
            if opt_cfg.scoring.mode is not ScoringMode.VERIFIER:
                response_text = (
                    str(raw.get("response") or raw.get("output") or fb)
                    if isinstance(raw, Mapping)
                    else fb
                )
                hybrid = score_hybrid(
                    opt_cfg.scoring,
                    verifier_score=sc if opt_cfg.scoring.mode is ScoringMode.HYBRID else None,
                    verifier_feedback=fb,
                    response_text=response_text,
                    task_context=str(row),
                    judge=rubric_judge,
                )
                sc = hybrid.score
                fb = hybrid.feedback
                if hybrid.cost_micros is not None:
                    c_mic += hybrid.cost_micros
                if hybrid.total_tokens is not None:
                    tok += hybrid.total_tokens
                if hybrid.rubric_score is not None:
                    extras["rubric_score"] = hybrid.rubric_score
                if hybrid.verifier_score is not None:
                    extras["verifier_score"] = hybrid.verifier_score
            metric_calls += 1
            total_tokens += max(0, tok)
            spent_micros += max(0, c_mic)
            scores.append(sc)
            costs.append(c_mic / 1_000_000.0)
            tokens_list.append(float(tok))
            latencies.append(elapsed_ms)
            if fb:
                feedbacks.append(fb)
            for mk, mv in extras.items():
                extra_acc.setdefault(mk, []).append(mv)
        n = max(1, len(rows))
        summary = {
            "reward": sum(scores) / n,
            "cost_usd": sum(costs) / n,
            "tokens": sum(tokens_list) / n,
            "latency_ms": sum(latencies) / n,
            **{k: sum(vs) / len(vs) for k, vs in extra_acc.items()},
        }
        return summary, feedbacks

    seed_id = loopback_policy_id(seed_map)
    candidates_by_id[seed_id] = dict(seed_map)
    seed_metrics, _ = _eval_split(seed_map, val)
    metrics_by_id[seed_id] = seed_metrics
    val_scores[seed_id] = seed_metrics["reward"]
    seed_score = seed_metrics["reward"]

    steps = 0
    safety_cap = safety_iteration_cap(opt_cfg.stop.max_wall_seconds)
    last_gain_at = clock()
    best_so_far = seed_score
    stop_reason = SAFETY_CAP_REASON
    parent_prompts = dict(seed_map)
    lever = (
        opt_cfg.policy.write_mask.mutable_levers[0]
        if opt_cfg.policy.write_mask.mutable_levers
        else next(iter(seed_map))
    )

    while True:
        reason = opt_cfg.stop.check_stop(
            spent_usd=spent_micros / 1_000_000.0,
            metric_calls=metric_calls,
            elapsed_seconds=clock() - started,
            best_score=best_so_far,
            seconds_since_improvement=clock() - last_gain_at,
            total_tokens=total_tokens,
        )
        if reason is not None:
            stop_reason = reason
            break
        if steps >= safety_cap:
            stop_reason = public_stop_reason("step_limit")  # logs the safety-cap warning
            break

        steps += 1
        mb_rows = list(train[: min(len(train), opt_cfg.minibatch)])
        _, mb_feedback = _eval_split(parent_prompts, mb_rows)

        if proposer is not None:
            proposed = proposer(
                {
                    "step": steps,
                    "lever": lever,
                    "parent": dict(parent_prompts),
                    "feedback": mb_feedback,
                    "guidelines": opt_cfg.proposer.guidelines.to_manifest(),
                }
            )
            patch = (
                {lever: proposed}
                if isinstance(proposed, str)
                else dict(proposed.get("patch", proposed))
                if isinstance(proposed, Mapping)
                else {}
            )
        else:
            rules = " ".join(opt_cfg.proposer.guidelines.rules[:2])
            patch = {lever: f"{parent_prompts[lever].rstrip()} {optimized_step_marker(steps, rules)}"}

        try:
            clean_patch = opt_cfg.policy.write_mask.validate_patch(patch)
            for value in clean_patch.values():
                opt_cfg.proposer.guidelines.validate_output(value)
        except OptimizerConfigError as error:
            write_mask_refusals += 1
            raise WriteMaskViolation(str(error)) from error

        child_prompts = {**parent_prompts, **clean_patch}
        child_id = loopback_policy_id(child_prompts)
        candidates_by_id[child_id] = child_prompts
        child_metrics, _ = _eval_split(child_prompts, val)
        metrics_by_id[child_id] = child_metrics
        val_scores[child_id] = child_metrics["reward"]

        if child_metrics["reward"] > best_so_far:
            best_so_far = child_metrics["reward"]
            parent_prompts = child_prompts
            last_gain_at = clock()

        event = {
            "kind": "step_completed",
            "step": steps,
            "candidate_id": child_id,
            "val_score": child_metrics["reward"],
        }
        events.append(event)
        if on_event is not None:
            on_event(event)

    obj_candidates = [
        ObjectiveCandidate(
            candidate_id=cid,
            metrics=metrics_by_id[cid],
            is_seed=(cid == seed_id),
        )
        for cid in candidates_by_id
    ]
    if all(
        spec.name in metrics_by_id[cid]
        for cid in candidates_by_id
        for spec in opt_cfg.objectives.objectives
    ):
        selection = select_champion(
            obj_candidates,
            opt_cfg.objectives,
            seed_id=seed_id,
            aggregator=objective_aggregator,
        )
        champion_id = selection.candidate_id
        fell_back = selection.fell_back_to_seed
        frontier = selection.frontier
    else:
        champion_id = max(val_scores, key=lambda cid: (val_scores[cid], cid))
        fell_back = False
        frontier = tuple(val_scores)

    best_map = candidates_by_id[champion_id]
    heldout_eval = _evaluate_heldout(
        evaluate=evaluate,
        seed_map=seed_map,
        best_map=best_map,
        seed_was_str=seed_was_str,
        heldout=heldout,
    )
    if heldout_eval.error is not None:
        _LOGGER.warning("run %s: %s", run_id, format_heldout_unavailable_log(heldout_eval.error))
    best_candidate: dict[str, str] | str = (
        best_map[next(iter(seed_map))] if seed_was_str and len(seed_map) == 1 else dict(best_map)
    )
    return OptimizationResult(
        run_id=str(run_id),
        status="completed",
        algorithm=opt_cfg.algorithm,
        best_candidate=best_candidate,
        best_candidate_map=dict(best_map),
        champion_policy_id=champion_id,
        seed_score=seed_score,
        best_score=val_scores[champion_id],
        val_scores=val_scores,
        heldout_score=heldout_eval.heldout_score,
        seed_heldout_score=heldout_eval.seed_heldout_score,
        spent_usd=spent_micros / 1_000_000.0,
        total_tokens=total_tokens,
        steps=steps,
        metric_calls=metric_calls,
        stop_reason=stop_reason,
        pareto_frontier=frontier,
        objective_metrics=metrics_by_id,
        fell_back_to_seed=fell_back,
        write_mask_refusals=write_mask_refusals,
        run_directory=run_dir,
        events=tuple(events),
        candidate_maps={cid: dict(candidates_by_id[cid]) for cid in val_scores if cid in candidates_by_id},
        heldout_status=heldout_eval.status,
        heldout_error=heldout_eval.error,
    )
