"""Translate resolved plans into target adapters and objective configuration."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Optional

from ..config_toml import AggregationMode as LegacyAggMode
from ..config_toml import ObjectiveDirection, ObjectivesConfig
from ..config_toml.objectives import ObjectiveSpec
from ..request.pillars import CallbackTarget, ExecutionMode, SensorConstraint, TargetKind
from ..request.plan_types import ResolvedRunPlan
from ..sdk.targets import HarborTarget
from .sandboxes import resolve_sandbox_placement
from .target import (
    AutoresearchTarget,
    CallbackTargetAdapter,
    ContainerTargetAdapter,
    HarborTargetAdapter,
    WorkspaceTargetAdapter,
)
from .temper_checkpoint import plan_digest
from .temper_prereg import PreRegistration, evaluator_identity, preregister

__all__ = [
    "build_plan_preregistration",
    "build_plan_target_adapter",
    "check_sensor_constraints",
    "checkpoint_lane_turns",
    "plan_primary_objective",
    "to_legacy_objectives_cfg",
]


def to_legacy_objectives_cfg(plan: ResolvedRunPlan) -> ObjectivesConfig:
    agg_val = (plan.objectives.aggregation or "constrained_argmax")
    agg_str = agg_val.value if hasattr(agg_val, "value") else str(agg_val)
    agg = LegacyAggMode(agg_str)
    specs = tuple(
        ObjectiveSpec(
            name=m.sensor_id,
            direction=ObjectiveDirection(m.direction.value),
            weight=m.weight,
        )
        for m in (plan.objectives.metrics or ())
    ) or (ObjectiveSpec(name="reward"),)
    primary = plan.objectives.primary or specs[0].name
    return ObjectivesConfig(
        aggregation=agg,
        primary=primary,
        objectives=specs,
        callable_ref=plan.objectives.python_callable,
    )


def build_plan_target_adapter(
    plan: ResolvedRunPlan,
    *,
    evaluate: Optional[Callable[..., Any]] = None,
    seed_map: Optional[Mapping[str, str]] = None,
    seed_was_str: bool = False,
    train: Sequence[Any] = (),
    val: Sequence[Any] = (),
    heldout: Optional[Sequence[Any]] = None,
) -> AutoresearchTarget:
    """Build an ``AutoresearchTarget`` from a ``ResolvedRunPlan`` without legacy request loss."""
    raw_target = plan.target_obj
    if isinstance(raw_target, CallbackTarget) and evaluate is None:
        evaluate = raw_target.evaluate
        if not seed_map and raw_target.seed_policy:
            seed_map = {str(k): str(v) for k, v in raw_target.seed_policy.items()}
        if not train and raw_target.train:
            train = raw_target.train
        if not val and raw_target.validation:
            val = raw_target.validation
        if heldout is None and raw_target.heldout is not None:
            heldout = raw_target.heldout

    if evaluate is not None:
        eff_seed = dict(seed_map) if seed_map else {"stage2_system": "Seed instruction."}
        return CallbackTargetAdapter(
            evaluate=evaluate,
            seed_map=eff_seed,
            seed_was_str=seed_was_str,
            train=train,
            val=val if val else train,
            heldout=heldout,
        )

    suite_name = (plan.target.suite if plan.target and plan.target.suite else "cybernetics-rs-classic")
    ws_path = Path(plan.target.workspace).expanduser().resolve() if (plan.target and plan.target.workspace) else None
    seed_pol = (
        {str(k): str(v) for k, v in plan.target.seed_policy.items()}
        if (plan.target and plan.target.seed_policy)
        else (dict(seed_map) if seed_map else None)
    )
    is_loopback = plan.execution_mode in (ExecutionMode.LOOPBACK, ExecutionMode.SYNTHETIC)
    if plan.target is not None and plan.target.kind is TargetKind.CONTAINER and plan.target.base_url:
        return ContainerTargetAdapter(
            base_url=plan.target.base_url,
            tasks=dict(plan.target.tasks or {}),
            seed_policy=seed_pol,
            pins=plan.target.pins,
        )
    if (
        plan.target is not None
        and plan.target.kind is TargetKind.HARBOR
        and ws_path is not None
        and ws_path.is_dir()
        and (ws_path / "tests" / "test.sh").is_file()
    ):
        placement = resolve_sandbox_placement(
            topology=plan.sandbox_placement.topology,
            lease_scope=plan.sandbox_placement.lease_scope,
            batch_size=plan.sandbox_placement.batch_size,
            workers=plan.workers,
        )
        return HarborTargetAdapter(
            workspace=ws_path,
            sandbox_provider=plan.sandbox_backend,
            loopback=is_loopback,
            seed_policy=seed_pol,
            timeout_seconds=plan.slot_timeout_seconds,
            placement=placement,
            workers=plan.workers,
            max_wall_seconds=float(plan.wall_time_seconds_max),
            pins=plan.target.pins,
            image_resolver=raw_target.image_resolver if isinstance(raw_target, HarborTarget) else None,
        )
    return WorkspaceTargetAdapter(
        suite=suite_name,
        seed_policy=seed_pol,
    )


def plan_primary_objective(plan: ResolvedRunPlan) -> tuple[str, bool]:
    """Return `(primary_sensor, minimize)` matching the primary metric in `plan.objectives`."""
    primary_sensor = str(plan.objectives.primary or "reward")
    if not plan.objectives.metrics:
        return primary_sensor, False
    matched = next(
        (m for m in plan.objectives.metrics if m.sensor_id == primary_sensor),
        plan.objectives.metrics[0],
    )
    return primary_sensor, matched.direction.value == "minimize"


def checkpoint_lane_turns(raw: object) -> dict[int, int]:
    """A swarm topology's `lane_turns` meta as the checkpoint stores it (empty otherwise)."""
    if not isinstance(raw, Mapping):
        return {}
    return {int(lane): int(turn) for lane, turn in raw.items()}


def check_sensor_constraints(
    metrics: Mapping[str, float], sensors: Optional[Sequence[SensorConstraint]]
) -> Optional[str]:
    """Return the first violated sensor constraint reason, or None when all constraints pass."""
    if not sensors:
        return None
    for sc in sensors:
        ok, reason = sc.evaluate(metrics.get(sc.sensor_id))
        if not ok:
            return reason
    return None


def build_plan_preregistration(
    plan: ResolvedRunPlan,
    adapter: object,
    *,
    run_id: str,
    baseline_policy_id: str,
    primary_metric: str,
    minimize: bool,
    commit_delta_min: float,
) -> PreRegistration:
    """The run's pre-registration: baseline, evaluator digest, success criterion and limits."""

    def micros(value: Optional[int]) -> Optional[float]:
        return None if value is None else value / 1_000_000.0

    return preregister(
        run_id=run_id,
        plan_digest=plan_digest(plan),
        baseline_policy_id=baseline_policy_id,
        evaluator=evaluator_identity(adapter),
        primary_metric=primary_metric,
        minimize=minimize,
        commit_delta_min=float(commit_delta_min),
        limits={
            "wall_time_seconds_max": float(plan.wall_time_seconds_max),
            "cost_usd_max": micros(plan.cost_usd_max_micros),
            "llm_cost_usd_max": micros(plan.llm_cost_usd_max_micros),
            "sandbox_cost_usd_max": micros(plan.sandbox_cost_usd_max_micros),
            "tokens_max": None if plan.tokens_max is None else float(plan.tokens_max),
            "evaluations_max": None if plan.evaluations_max is None else float(plan.evaluations_max),
            "plateau_seconds_max": float(plan.plateau_seconds_max),
        },
    )
