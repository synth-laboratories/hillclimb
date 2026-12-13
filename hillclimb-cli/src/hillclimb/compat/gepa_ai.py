"""Zero-import structural drop-in compatibility shim for ``gepa-ai`` adapters."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
import inspect
from pathlib import Path
from typing import Any, Optional, Protocol, get_type_hints, runtime_checkable

import httpx

from ..client import HillclimbError
from ..config_toml import OptimizerConfig, WriteMaskConfig, load_optimizer_toml
from ..removed_knobs import ROUND_KEYS, ROUNDS_REMOVED_MESSAGE
from ..sdk import OptimizationResult
from ..sdk import optimize as sdk_optimize
from ..sdk.heldout import HeldoutStatus, copy_heldout_error

__all__ = [
    "AdapterProtocol",
    "EvaluationBatchProtocol",
    "GepaResult",
    "optimize",
]


@runtime_checkable
class EvaluationBatchProtocol(Protocol):
    outputs: Sequence[Any]
    scores: Sequence[float]


@runtime_checkable
class AdapterProtocol(Protocol):
    def evaluate(
        self,
        batch: Sequence[Any],
        candidate: Mapping[str, str],
        capture_traces: bool = False,
    ) -> EvaluationBatchProtocol: ...


@dataclass(frozen=True, slots=True)
class GepaResult:
    """Drop-in result object matching ``gepa-ai`` result accessors plus Hillclimb receipts."""

    best_candidate: dict[str, str]
    candidates: tuple[dict[str, str], ...]
    val_aggregate_scores: tuple[float, ...]
    best_idx: int
    spent_usd: Optional[float]
    total_metric_calls: int
    run_id: str
    stop_reason: str
    heldout_score: Optional[float]
    optimization_result: OptimizationResult
    heldout_status: Optional[HeldoutStatus] = None
    heldout_error: Optional[Mapping[str, Any]] = None
    seed_heldout_score: Optional[float] = None


def _adapt_reflection_lm(reflection_lm: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap callables whose first parameter is explicitly annotated ``str`` to receive prompt text.

    Unannotated callables (e.g. ``lambda ctx: ...``) stay untouched to avoid colliding with
    Hillclimb's ``(context: Mapping[str, Any])`` proposer signature or double-invoking on error.
    """
    try:
        params = list(inspect.signature(reflection_lm).parameters.values())
    except (TypeError, ValueError):
        return reflection_lm
    if not params or params[0].kind not in (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
    ):
        return reflection_lm
    first = params[0]
    hint: Any = first.annotation
    if isinstance(hint, str):
        try:
            hint = get_type_hints(reflection_lm).get(first.name, hint)
        except (TypeError, ValueError, NameError, AttributeError):
            pass
    if hint is not str and hint != "str":
        return reflection_lm

    def _prompt_proposer(context: Mapping[str, Any]) -> Any:
        system = str(context.get("system") or "").strip()
        user = str(context.get("user") or "").strip()
        prompt = f"{system}\n\n{user}" if system and user else (user or system or str(context))
        return reflection_lm(prompt)

    return _prompt_proposer


def _extract_feedback(output: Any, trajectory: Any = None) -> str:
    if isinstance(output, Mapping):
        for key in ("Feedback", "feedback", "reason", "message"):
            if key in output and output[key]:
                return str(output[key])
    for attr in ("feedback", "Feedback", "reason"):
        val = getattr(output, attr, None)
        if val:
            return str(val)
    if trajectory is not None:
        return str(trajectory)
    return str(output) if output is not None else ""


def _build_target_url_evaluator(
    target_url: str,
    *,
    seed_candidate: Mapping[str, str],
    timeout: float = 30.0,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    stack: Optional[ExitStack] = None,
) -> Callable[[Mapping[str, str], Any], Any]:
    del seed_candidate
    base = target_url.rstrip("/")
    client = httpx.Client(base_url=base, timeout=timeout, trust_env=False)
    if stack is not None:
        stack.callback(client.close)

    policy_cfg: dict[str, str] = {}
    if provider:
        policy_cfg["provider"] = provider
    if model:
        policy_cfg["model"] = model

    def evaluate(candidate: Mapping[str, str], row: Any) -> Any:
        task_id = str(row["task_id"]) if isinstance(row, Mapping) and "task_id" in row else str(row)
        task_payload = dict(row) if isinstance(row, Mapping) else {"row_id": task_id}
        components: dict[str, object] = {"prompt_fields": dict(candidate)}
        if policy_cfg:
            components["config"] = {"policy": dict(policy_cfg)}
        revision_body = {
            "schema_version": "synth.policy-revision.v1",
            "namespace": "gepa_compat",
            "name": "hillclimb",
            "harness": "prompt_program",
            "components": components,
        }
        pub = client.post("/policy-revisions", json=revision_body)
        pub.raise_for_status()
        revision_id = pub.json()["policy_revision_id"]
        prep = client.post(
            f"/policy-revisions/{revision_id}/prepare",
            json={
                "operation_id": f"compat-{revision_id}",
                "profile": "next_rollout_update.v1",
                "timeout_s": int(timeout),
            },
        )
        prep.raise_for_status()
        roll = client.post(
            "/rollout",
            json={
                "policy_revision_id": revision_id,
                "seed": 0,
                "task_id": task_id,
                "task": task_payload,
                "submission_mode": "sync",
            },
        )
        roll.raise_for_status()
        rollout_id = roll.json()["rollout_id"]
        rew = client.get(f"/rollouts/{rollout_id}/reward")
        rew.raise_for_status()
        rew_payload = rew.json()
        score = float(rew_payload["reward"])
        raw_cost = rew_payload.get("cost_micros")
        raw_tokens = rew_payload.get("tokens")
        raw_diagnostics = rew_payload.get("diagnostics")
        tr = client.get(f"/rollouts/{rollout_id}/trace")
        feedback = ""
        if tr.is_success:
            events = tr.json().get("events") or []
            if events:
                feedback = str(events[-1].get("payload", {}))
        if raw_cost is not None or raw_tokens is not None or raw_diagnostics is not None:
            result: dict[str, object] = {"score": score, "feedback": feedback}
            if raw_cost is not None:
                result["cost_micros"] = int(raw_cost)
            if raw_tokens is not None:
                result["tokens"] = int(raw_tokens)
            if raw_diagnostics is not None:
                result["diagnostics"] = raw_diagnostics
            return result
        return score, feedback

    return evaluate


def optimize(
    seed_candidate: Mapping[str, str],
    trainset: Sequence[Any],
    valset: Optional[Sequence[Any]] = None,
    *,
    adapter: Optional[AdapterProtocol] = None,
    task_lm: Optional[Callable[..., Any]] = None,
    evaluator: Optional[Callable[[Any, Any], Any]] = None,
    reflection_lm: Optional[Callable[..., Any] | str] = None,
    max_metric_calls: Optional[int] = None,
    algo: Optional[str] = None,
    cap_usd: Optional[float] = None,
    candidate_selection_strategy: str = "pareto",
    reflection_minibatch_size: Optional[int] = None,
    seed: Optional[int] = None,
    config: Optional[OptimizerConfig | Path | str] = None,
    heldout: Optional[Sequence[Any]] = None,
    proposer_url: Optional[str] = None,
    proposer_provider: Optional[str] = None,
    proposer_api_key_env: Optional[str] = None,
    proposer_effort: Optional[str] = None,
    target_provider: Optional[str] = None,
    target_model: Optional[str] = None,
    daemon: Optional[str] = None,
    directory: Optional[Path | str] = None,
    write_mask: Optional[WriteMaskConfig] = None,
    loopback: bool = False,
    target_url: Optional[str] = None,
    on_event: Optional[Callable[[Mapping[str, object]], None]] = None,
    **extra_options: Any,
) -> GepaResult:
    """Drop-in ``gepa-ai``-compatible ``optimize(...)`` shim routed through Hillclimb."""
    for key in extra_options:
        if key in ROUND_KEYS:  # hillclimb-only extension, never part of upstream gepa.optimize
            raise HillclimbError(f"gepa_ai.optimize({key}=...): {ROUNDS_REMOVED_MESSAGE}")
    if extra_options:
        unknown = ", ".join(sorted(extra_options))
        raise HillclimbError(f"Unsupported gepa_ai.optimize option(s): {unknown}")
    if candidate_selection_strategy != "pareto":
        detail = (
            "compat.gepa_ai.optimize does not support candidate_selection_strategy='current_best' "
            "(hillclimb.sdk.optimize only exposes 'pareto')"
            if candidate_selection_strategy == "current_best"
            else f"Unsupported candidate_selection_strategy {candidate_selection_strategy!r}; expected 'pareto'"
        )
        err = HillclimbError(detail)
        err.code = "unsupported_candidate_selection_strategy"  # type: ignore[attr-defined]
        raise err
    if task_lm is not None:
        raise HillclimbError(
            "compat.gepa_ai.optimize does not support standalone `task_lm`; "
            "pass `adapter`, `evaluator`, or `target_url`"
        )
    if not isinstance(seed_candidate, Mapping) or not seed_candidate:
        raise HillclimbError("seed_candidate must be a non-empty mapping of component -> text")
    seed_map = {str(k): str(v) for k, v in seed_candidate.items()}

    if not trainset:
        raise HillclimbError("trainset must be non-empty")
    if valset is None:
        if len(trainset) < 2:
            raise HillclimbError("valset is required when trainset has fewer than 2 examples")
        mid = max(1, len(trainset) // 2)
        effective_train = list(trainset[:mid])
        effective_val = list(trainset[mid:])
    else:
        effective_train = list(trainset)
        effective_val = list(valset)

    loaded_cfg: Optional[OptimizerConfig] = None
    if isinstance(config, (Path, str)):
        loaded_cfg = load_optimizer_toml(config)
    elif isinstance(config, OptimizerConfig):
        loaded_cfg = config

    custom_proposer: Optional[Callable[..., Any]] = (
        _adapt_reflection_lm(reflection_lm) if callable(reflection_lm) else None
    )
    proposer_model = reflection_lm if isinstance(reflection_lm, str) else None

    with ExitStack() as stack:
        if adapter is not None:
            if not callable(getattr(adapter, "evaluate", None)):
                raise HillclimbError(
                    "adapter must implement evaluate(batch, candidate, capture_traces=...)"
                )

            def evaluate_row(candidate: Any, row: Any) -> Any:
                cand_dict = (
                    {next(iter(seed_map)): str(candidate)}
                    if isinstance(candidate, str)
                    else {str(k): str(v) for k, v in candidate.items()}
                )
                batch_result = adapter.evaluate([row], cand_dict, capture_traces=True)
                scores = list(batch_result.scores)
                outputs = list(batch_result.outputs)
                trajectories = getattr(batch_result, "trajectories", None)
                if not scores:
                    raise HillclimbError("adapter.evaluate returned empty scores")
                output = outputs[0] if outputs else None
                trajectory = trajectories[0] if trajectories else None
                feedback = _extract_feedback(output, trajectory)
                if isinstance(output, Mapping) and (
                    "cost_micros" in output or "tokens" in output or "diagnostics" in output
                ):
                    payload: dict[str, object] = {"score": float(scores[0]), "feedback": feedback}
                    if output.get("cost_micros") is not None:
                        payload["cost_micros"] = int(output["cost_micros"])
                    if output.get("tokens") is not None:
                        payload["tokens"] = int(output["tokens"])
                    if output.get("diagnostics") is not None:
                        payload["diagnostics"] = output["diagnostics"]
                    return payload
                return float(scores[0]), feedback

            propose_hook = getattr(adapter, "propose_new_texts", None)
            if custom_proposer is None and callable(propose_hook):
                def _adapter_proposer(context: Mapping[str, Any]) -> Mapping[str, str]:
                    lever = str(context.get("lever") or next(iter(seed_map)))
                    parent = dict(context.get("parent") or seed_map)
                    feedback_items = list(context.get("feedback") or ())
                    reflective_dataset = {
                        lever: [{"Feedback": fb} for fb in feedback_items]
                    }
                    return dict(propose_hook(parent, reflective_dataset, [lever]))

                custom_proposer = _adapter_proposer
        elif evaluator is not None:
            evaluate_row = evaluator
        elif target_url is not None:
            eff_provider = (
                target_provider
                or (loaded_cfg.policy.provider if loaded_cfg is not None else None)
                or (
                    loaded_cfg.target.provider
                    if loaded_cfg is not None and loaded_cfg.target.provider != "default"
                    else None
                )
            )
            eff_model = target_model or (loaded_cfg.policy.model if loaded_cfg is not None else None)
            evaluate_row = _build_target_url_evaluator(
                target_url,
                seed_candidate=seed_map,
                provider=eff_provider,
                model=eff_model,
                stack=stack,
            )
        else:
            raise HillclimbError(
                "compat.gepa_ai.optimize requires `adapter`, `evaluator`, or `target_url`"
            )

        effective_minibatch = (
            max(1, reflection_minibatch_size)
            if reflection_minibatch_size is not None
            else (None if loaded_cfg is not None else 3)
        )
        result = sdk_optimize(
            seed=seed_map,
            evaluate=evaluate_row,
            train=effective_train,
            val=effective_val,
            heldout=heldout,
            algo=algo,
            cap_usd=cap_usd,
            config=loaded_cfg if loaded_cfg is not None else config,
            proposer=custom_proposer,
            proposer_url=proposer_url,
            proposer_provider=proposer_provider,
            proposer_api_key_env=proposer_api_key_env,
            proposer_model=proposer_model,
            proposer_effort=proposer_effort,
            daemon=daemon,
            directory=directory,
            minibatch=effective_minibatch,
            max_metric_calls=max_metric_calls,
            seed_num=seed,
            write_mask=write_mask,
            loopback=loopback,
            on_event=on_event,
        )

    ordered_ids = list(result.val_scores)
    if ordered_ids:
        scores_tuple = tuple(float(result.val_scores[cid]) for cid in ordered_ids)
        candidates = [
            dict(
                result.candidate_maps.get(cid)
                or (result.best_candidate_map if cid == result.champion_policy_id else seed_map)
            )
            for cid in ordered_ids
        ]
        best_idx = (
            ordered_ids.index(result.champion_policy_id)
            if result.champion_policy_id in ordered_ids
            else 0
        )
    else:
        scores_tuple = (result.best_score,) if result.best_score is not None else ()
        candidates = [dict(result.best_candidate_map)] if scores_tuple else []
        best_idx = 0

    return GepaResult(
        best_candidate=dict(result.best_candidate_map),
        candidates=tuple(candidates),
        val_aggregate_scores=scores_tuple,
        best_idx=best_idx,
        spent_usd=result.spent_usd,
        total_metric_calls=result.metric_calls,
        run_id=result.run_id,
        stop_reason=result.stop_reason,
        heldout_score=result.heldout_score,
        optimization_result=result,
        heldout_status=result.heldout_status,
        heldout_error=copy_heldout_error(result.heldout_error),
        seed_heldout_score=result.seed_heldout_score,
    )
