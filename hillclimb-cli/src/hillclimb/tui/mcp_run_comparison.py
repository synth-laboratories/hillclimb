"""Compare run telemetry and accounting for MCP."""

from __future__ import annotations

import math
import statistics
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any, Optional

from ..domain.run_projection import project_run
from ..tui_model import (
    RunObservation,
)
from .pi_mode import compute_marginal_confidence
from .sections import compute_cache_hit_pct

__all__ = [
    "MAX_COMPARE_RUNS",
    "MIN_COMPARE_RUNS",
    "RunComparisonRow",
    "compare_run_observations",
]


MIN_COMPARE_RUNS = 2


MAX_COMPARE_RUNS = 6


def _dataclass_to_dict(obj: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for f in fields(obj):
        val = getattr(obj, f.name)
        if isinstance(val, tuple):
            out[f.name] = list(val)
        elif isinstance(val, Mapping):
            out[f.name] = dict(val)
        else:
            out[f.name] = val
    return out


@dataclass(frozen=True, slots=True)
class RunComparisonRow:
    """Honest side-by-side comparison row preserving `None` for unmeasured metrics."""

    run_id: str
    origin: str
    algorithm: str
    optimizer_type: str
    state: str
    models: tuple[str, ...]
    seed_score: Optional[float]
    best_score: Optional[float]
    gain: Optional[float]
    confidence_vs_noise: Optional[float]
    spent_usd: Optional[float]
    tokens_total: Optional[int]
    cache_hit_pct: Optional[float]
    median_tps: Optional[float]
    duration_seconds: Optional[float]
    gain_per_usd: Optional[float]
    gain_per_minute: Optional[float]

    def to_dict(self) -> dict[str, Any]:
        return _dataclass_to_dict(self)


def _primary_metric_meta(obs: RunObservation) -> tuple[str, bool]:
    if obs.objectives:
        obj = obs.objectives[0]
        name = obj.metric.name if obj.metric is not None else obj.id
        return name or "score", obj.direction == "minimize"
    return "reward", False


def _aggregate_cache_hit_pct(obs: RunObservation) -> Optional[float]:
    usages = obs.budget.uncached_tokens_by_model
    if not usages:
        return None
    if len(usages) == 1:
        return compute_cache_hit_pct(usages[0])
    total_cached = 0
    total_denom = 0
    has_measured = False
    for u in usages:
        if u.cached_tokens is None:
            continue
        if u.uncached_tokens is not None:
            denom = u.cached_tokens + u.uncached_tokens
            if denom > 0:
                total_cached += u.cached_tokens
                total_denom += denom
                has_measured = True
        elif u.total_tokens is not None and u.total_tokens > 0:
            total_cached += u.cached_tokens
            total_denom += u.total_tokens
            has_measured = True
    return (
        round((total_cached / total_denom) * 100.0, 1)
        if (has_measured and total_denom > 0)
        else None
    )


def _aggregate_median_tps(obs: RunObservation) -> Optional[float]:
    vals = [
        float(u.median_tps)
        for u in obs.budget.uncached_tokens_by_model
        if u.median_tps is not None and math.isfinite(float(u.median_tps))
    ]
    if not vals:
        return None
    return round(vals[0], 1) if len(vals) == 1 else round(statistics.median(vals), 1)


def _resolve_tokens_total(obs: RunObservation) -> Optional[int]:
    if obs.budget.tokens_total is not None:
        return obs.budget.tokens_total
    model_totals = [
        u.total_tokens
        for u in obs.budget.uncached_tokens_by_model
        if u.total_tokens is not None
    ]
    return sum(model_totals) if model_totals else None


def _build_comparison_row(obs: RunObservation) -> RunComparisonRow:
    proj = project_run(obs, now_epoch_s=time.time())
    primary = proj.primary_objective
    minimize = primary.minimize
    score_series = (
        list(primary.accepted_values)
        if primary.accepted_values
        else list(primary.settled_values)
    )
    seed_score = primary.baseline
    best_score = primary.best

    gain = (
        round((seed_score - best_score) if minimize else (best_score - seed_score), 6)
        if (best_score is not None and seed_score is not None)
        else None
    )
    spent_usd = proj.spend.amount_usd
    duration_seconds = proj.clock.wall_seconds
    gain_per_usd = (
        round(gain / spent_usd, 4)
        if gain is not None and spent_usd is not None and spent_usd > 0.0
        else None
    )
    gain_per_minute = (
        round(gain / (duration_seconds / 60.0), 4)
        if gain is not None and duration_seconds is not None and duration_seconds > 0.0
        else None
    )
    models_list = [
        u.model.strip() for u in obs.budget.uncached_tokens_by_model if u.model.strip()
    ]
    if not models_list and obs.summary.label.strip():
        models_list = [obs.summary.label.strip()]

    return RunComparisonRow(
        run_id=obs.summary.run_id,
        origin=obs.summary.origin.value,
        algorithm=obs.summary.algorithm_id,
        optimizer_type=obs.summary.optimizer_type.value,
        state=obs.summary.state.value,
        models=tuple(dict.fromkeys(models_list)),
        seed_score=seed_score,
        best_score=best_score,
        gain=gain,
        confidence_vs_noise=compute_marginal_confidence(
            score_series, minimize=minimize
        ),
        spent_usd=spent_usd,
        tokens_total=proj.tokens_total,
        cache_hit_pct=_aggregate_cache_hit_pct(obs),
        median_tps=_aggregate_median_tps(obs),
        duration_seconds=duration_seconds,
        gain_per_usd=gain_per_usd,
        gain_per_minute=gain_per_minute,
    )


def compare_run_observations(observations: Sequence[RunObservation]) -> dict[str, Any]:
    """Build a structured comparison table across 2-6 local/specialty/Cloud Swarms runs."""
    count = len(observations)
    if count < MIN_COMPARE_RUNS or count > MAX_COMPARE_RUNS:
        raise ValueError(
            f"compare_run_observations requires {MIN_COMPARE_RUNS} to {MAX_COMPARE_RUNS} runs, got {count}"
        )

    rows = [_build_comparison_row(obs) for obs in observations]
    scored_rows = [r for r in rows if r.best_score is not None]
    gained_rows = [r for r in rows if r.gain is not None]
    eff_rows = [r for r in rows if r.gain_per_usd is not None]
    cost_rows = [r for r in rows if r.spent_usd is not None]

    def _req_float(val: Optional[float]) -> float:
        assert val is not None
        return val

    directions = {_primary_metric_meta(obs)[1] for obs in observations}
    if len(directions) == 1 and scored_rows:
        only_min = next(iter(directions))
        best_score_run_id = (
            min(scored_rows, key=lambda r: _req_float(r.best_score)).run_id
            if only_min
            else max(scored_rows, key=lambda r: _req_float(r.best_score)).run_id
        )
    else:
        best_score_run_id = None

    return {
        "count": len(rows),
        "runs": [r.to_dict() for r in rows],
        "origins_present": sorted({r.origin for r in rows}),
        "algorithms_present": sorted({r.algorithm for r in rows}),
        "leaders": {
            "best_score_run_id": best_score_run_id,
            "highest_gain_run_id": (
                max(gained_rows, key=lambda r: _req_float(r.gain)).run_id
                if gained_rows
                else None
            ),
            "best_efficiency_run_id": (
                max(eff_rows, key=lambda r: _req_float(r.gain_per_usd)).run_id
                if eff_rows
                else None
            ),
            "lowest_cost_run_id": (
                min(cost_rows, key=lambda r: _req_float(r.spent_usd)).run_id
                if cost_rows
                else None
            ),
        },
    }
