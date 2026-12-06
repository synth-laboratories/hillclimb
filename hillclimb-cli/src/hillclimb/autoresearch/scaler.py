"""Adaptive budget and wall-clock scaler for Autoresearch & Swarms.

Translates `(max_wall_seconds, max_cost_usd, sandbox_provider, topology)` into
compute-optimal `workers`, `steps`, `agent_timeout_sec`, and budget-aware model mix
while respecting explicit user overrides.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .pricing import DEFAULT_AUTORESEARCH_MODEL, DEFAULT_MODEL_POOL, validate_allowed_model

__all__ = [
    "AdaptivePlan",
    "compute_adaptive_plan",
]


@dataclass(frozen=True, slots=True)
class AdaptivePlan:
    """Resolved execution schedule derived from time and cost limits."""

    workers: int
    steps: int
    agent_timeout_sec: int
    models: tuple[str, ...]
    stop_on_root_verified: bool
    rationale: str


def compute_adaptive_plan(
    *,
    topology: str,
    max_wall_seconds: float,
    max_cost_usd: float,
    sandbox_provider: str = "modal",
    explicit_workers: Optional[int] = None,
    explicit_steps: Optional[int] = None,
    explicit_timeout_sec: Optional[int] = None,
    explicit_models: Optional[tuple[str, ...]] = None,
    stop_on_root_verified: bool = True,
) -> AdaptivePlan:
    """Compute an adaptive `(workers, steps, agent_timeout_sec, models)` plan."""
    topo = (topology or "parallel-relay").strip().lower()
    is_single = topo in ("single", "ar-single", "autoresearch")
    wall = max(180.0, float(max_wall_seconds))
    budget = max(0.10, float(max_cost_usd))
    sb = (sandbox_provider or "modal").strip().lower()

    if explicit_models:
        models = tuple(validate_allowed_model(m) for m in explicit_models)
    elif is_single or budget < 0.50:
        models = (DEFAULT_AUTORESEARCH_MODEL,)
    elif budget < 3.00:
        models = (DEFAULT_AUTORESEARCH_MODEL, DEFAULT_AUTORESEARCH_MODEL, "morph/morph-kimik31")
    else:
        models = DEFAULT_MODEL_POOL

    if is_single:
        workers = 1
        if explicit_timeout_sec and explicit_timeout_sec > 0:
            timeout_sec = max(60, min(3600, int(explicit_timeout_sec)))
        else:
            timeout_sec = max(120, min(3300, int(wall - 90)))
        if explicit_steps and explicit_steps > 0:
            steps = int(explicit_steps)
        else:
            steps = max(1, int(wall // max(180, timeout_sec + 60)))
        return AdaptivePlan(
            workers=workers,
            steps=steps,
            agent_timeout_sec=timeout_sec,
            models=models,
            stop_on_root_verified=stop_on_root_verified,
            rationale=f"single: {steps} wave(s) x {timeout_sec}s within wall={int(wall)}s & ${budget:.2f}",
        )

    if explicit_timeout_sec and explicit_timeout_sec > 0:
        timeout_sec = max(60, min(3600, int(explicit_timeout_sec)))
    elif wall <= 600:
        timeout_sec = 210
    elif wall <= 1500:
        timeout_sec = 420
    elif wall <= 3600:
        timeout_sec = 600
    else:
        timeout_sec = 900

    if explicit_workers and explicit_workers > 0:
        workers = int(explicit_workers)
    else:
        if budget < 0.40:
            workers = 2
        elif budget < 1.50:
            workers = 4
        elif budget < 4.00:
            workers = 6
        elif budget < 8.00:
            workers = 8
        elif budget < 15.00:
            workers = 12
        else:
            workers = min(32, max(12, int(budget // 1.0)))
        if sb == "boat":
            workers = min(workers, 4)
        elif sb == "docker":
            workers = min(workers, 3)

    if explicit_steps and explicit_steps > 0:
        steps = int(explicit_steps)
    else:
        est_wave_sec = timeout_sec + 45.0
        wall_steps = max(1, int((wall - 30.0) // est_wave_sec))
        est_cost_per_agent = 0.015 if models == (DEFAULT_AUTORESEARCH_MODEL,) else 0.035
        cost_steps = max(1, int(budget // max(0.05, workers * est_cost_per_agent)))
        steps = max(2, min(12, wall_steps, max(2, cost_steps)))

    return AdaptivePlan(
        workers=workers,
        steps=steps,
        agent_timeout_sec=timeout_sec,
        models=models,
        stop_on_root_verified=stop_on_root_verified,
        rationale=(
            f"adaptive({topo}): {workers}w x up to {steps}r x {timeout_sec}s "
            f"(wall={int(wall)}s, budget=${budget:.2f}, sandbox={sb}, models={len(set(models))} unique)"
        ),
    )
