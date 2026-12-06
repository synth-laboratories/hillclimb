"""Single-source-of-truth pure projections over `RunObservation`.

Follows SynthStyle:
- `one_authoritative_source` (#22): TUI surfaces, Temper Boxes, and MCP summaries project
  spend, workers, objectives, and clocks through `project_run`.
- `projections_preserve_authority_and_uncertainty` (#19): spend carries `SpendCertainty`,
  and clocks freeze cleanly on `PAUSED`, `IN_DOUBT`, disconnected, and terminal states.
- `missing_measurement_is_never_zero` (#20): unmeasured amounts stay `None` while
  measured `$0.00` stays `0.0`.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

from ..objective_measurements import accepted_objective_series, settled_objective_series
from ..tui_model import (
    ConnectionState,
    LimitDimension,
    LiveSlotProgress,
    RunLifecycleState,
    RunObservation,
    SandboxLifecycleState,
    SandboxSnapshot,
    WorkerLifecycleState,
    WorkerSnapshot,
    estimate_run_spend,
)

__all__ = [
    "ClockView",
    "EffectiveSpend",
    "ObjectiveSeriesView",
    "RunProjection",
    "SpendCertainty",
    "WorkerCounts",
    "is_excluded_accepted_log_status",
    "is_rejected_or_failed_log_status",
    "is_seed_worker",
    "is_seed_worker_identity",
    "live_sandbox_uptime_seconds",
    "live_slot_elapsed_seconds",
    "project_clock",
    "project_effective_spend",
    "project_primary_objective",
    "project_run",
    "project_worker_counts",
]

_REJECTED_OR_FAILED_STATUSES: frozenset[str] = frozenset({
    "rejected", "disqualified", "failed", "fail", "crash", "crashed", "error",
    "timeout", "timed_out", "aborted", "cancelled", "canceled", "checks", "checks_failed",
})
_EXCLUDED_ACCEPTED_STATUSES: frozenset[str] = _REJECTED_OR_FAILED_STATUSES | frozenset({"discard", "discarded"})
_ACCEPTED_LOG_STATUSES: frozenset[str] = frozenset({"accepted", "keep", "kept", "promoted", "ok"})
_FAILURE_SUBSTRINGS: tuple[str, ...] = (
    "disqualified", "rejected", "checks_failed", "crash", "error", "fail", "timeout", "abort",
)


class SpendCertainty(StrEnum):
    """Authority classification for an effective run spend figure."""

    MEASURED = "measured"
    ESTIMATED_LIVE = "estimated_live"
    LOWER_BOUND = "lower_bound"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True, slots=True)
class WorkerCounts:
    """Canonical worker counts keeping seed actors separate from configured search lanes."""

    seed_active: bool
    seed_state: str | None
    lanes_configured: int
    lanes_active: int
    lanes_pending: int
    lanes_done: int


@dataclass(frozen=True, slots=True)
class EffectiveSpend:
    """Unified run spend, cap, certainty, and burn percentage."""

    amount_usd: float | None
    cap_usd: float | None
    certainty: SpendCertainty
    burn_pct: float | None


@dataclass(frozen=True, slots=True)
class ObjectiveSeriesView:
    """Authoritative view of an objective's accepted series, extrema, and settled evaluations."""

    objective_id: str | None
    name: str
    minimize: bool
    baseline: float | None
    accepted_values: tuple[float, ...]
    best: float | None
    latest: float | None
    measurement_count: int
    settled_values: tuple[float, ...] = ()


@dataclass(frozen=True, slots=True)
class ClockView:
    """Wall clock projection with explicit live-ticking authority."""

    wall_seconds: float | None
    is_live_ticking: bool
    live_tick_delta_s: float


@dataclass(frozen=True, slots=True)
class RunProjection:
    """Single-source-of-truth domain projection for a `RunObservation`."""

    run_id: str
    state: RunLifecycleState
    workers: WorkerCounts
    spend: EffectiveSpend
    primary_objective: ObjectiveSeriesView
    clock: ClockView
    tokens_total: int | None = None


def _finite_float(raw: object) -> float | None:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    val = float(raw)
    return val if math.isfinite(val) else None


def _finite_nonneg(raw: object) -> float | None:
    val = _finite_float(raw)
    return val if (val is not None and val >= 0.0) else None


def is_seed_worker_identity(worker_id: str, role: str = "") -> bool:
    """Return True when a worker identity represents a seed actor rather than a search lane."""
    return worker_id.strip().lower() == "seed" or role.strip().lower() == "seed"


def is_seed_worker(worker: WorkerSnapshot) -> bool:
    """Return True when `worker` is a seed actor (case-insensitive id or role)."""
    return is_seed_worker_identity(worker.worker_id, worker.role)


def is_rejected_or_failed_log_status(status: str) -> bool:
    """Return True when a research-log status denotes a rejected, disqualified, or failed attempt."""
    norm = status.strip().lower()
    if not norm:
        return False
    return norm in _REJECTED_OR_FAILED_STATUSES or any(tok in norm for tok in _FAILURE_SUBSTRINGS)


def is_excluded_accepted_log_status(status: str) -> bool:
    """Return True when a research-log status must be excluded from accepted incumbent history."""
    norm = status.strip().lower()
    if not norm:
        return False
    return norm in _EXCLUDED_ACCEPTED_STATUSES or any(tok in norm for tok in _FAILURE_SUBSTRINGS)


def project_worker_counts(obs: RunObservation) -> WorkerCounts:
    """Project canonical seed state and non-seed lane counts from `obs`."""
    seed_workers = tuple(w for w in obs.workers if is_seed_worker(w))
    lane_workers = tuple(w for w in obs.workers if not is_seed_worker(w))
    seed_slot = next((s for s in obs.live_slots if is_seed_worker_identity(s.slot_tag, s.role)), None)
    seed_active = (not obs.summary.state.is_terminal) and (
        any(w.state.is_active for w in seed_workers)
        or (seed_slot is not None and not any(w.state.is_terminal for w in seed_workers))
    )
    seed_pending = (not seed_active) and any(w.state is WorkerLifecycleState.PENDING for w in seed_workers)
    seed_state: str | None = (
        "active" if seed_active else ("pending" if seed_pending else (seed_workers[-1].state.value if seed_workers else None))
    )
    return WorkerCounts(
        seed_active=seed_active,
        seed_state=seed_state,
        lanes_configured=len(lane_workers),
        lanes_active=sum(1 for w in lane_workers if w.state.is_active),
        lanes_pending=sum(1 for w in lane_workers if w.state is WorkerLifecycleState.PENDING),
        lanes_done=sum(1 for w in lane_workers if w.state.is_terminal),
    )


def project_effective_spend(obs: RunObservation) -> EffectiveSpend:
    """Unify budget, limits, live slot estimates, and accounting finality without dropping `$0.00`."""
    recorded = next((lim for lim in obs.limits if lim.dimension is LimitDimension.SPEND), None)
    cap = _finite_nonneg(obs.budget.cap_usd)
    if cap is None and recorded is not None:
        cap = _finite_nonneg(recorded.cap)
    if cap is None:
        cap = _finite_nonneg(obs.summary.cap_usd)

    settled = _finite_nonneg(obs.budget.spent_usd)
    if settled is None and recorded is not None and recorded.state != "unavailable":
        cand = _finite_nonneg(recorded.used)
        if cand is not None and (cand > 0.0 or obs.budget.spend_authority is None):
            settled = cand
    if settled is None:
        settled = _finite_nonneg(obs.summary.spent_usd)

    limit_state = recorded.state if recorded is not None else "ok"
    raw_status = obs.raw_status if isinstance(obs.raw_status, Mapping) else {}
    charge = raw_status.get("charge")
    auth = obs.budget.spend_authority
    accounting_final = raw_status.get("accounting_final")
    charge_final = bool(
        (auth is not None and auth.charge_final)
        or accounting_final is True
        or (isinstance(charge, Mapping) and charge.get("final") is True)
    )
    unfinalized = (not charge_final) and (
        limit_state == "lower_bound"
        or accounting_final is False
        or (isinstance(charge, Mapping) and charge.get("final") is False)
    )

    if obs.summary.state.is_terminal or obs.summary.state in {
        RunLifecycleState.IN_DOUBT,
        RunLifecycleState.PAUSED,
    } or limit_state == "reached":
        amount = settled
        certainty = (
            SpendCertainty.UNAVAILABLE if settled is None
            else (SpendCertainty.LOWER_BOUND if unfinalized else SpendCertainty.MEASURED)
        )
    else:
        amount, estimated = estimate_run_spend(
            settled, ((slot.slot_tag, _finite_nonneg(slot.cost_usd)) for slot in obs.live_slots)
        )
        certainty = (
            SpendCertainty.ESTIMATED_LIVE if estimated
            else (SpendCertainty.MEASURED if amount is not None else SpendCertainty.UNAVAILABLE)
        )

    burn_pct = (amount / cap) * 100.0 if (amount is not None and cap is not None and cap > 0.0) else None
    return EffectiveSpend(amount_usd=amount, cap_usd=cap, certainty=certainty, burn_pct=burn_pct)


def project_primary_objective(obs: RunObservation) -> ObjectiveSeriesView:
    """Project canonical primary objective series from typed measurements, gateway states, and log."""
    if obs.objectives:
        obj0 = obs.objectives[0]
        objective_id: str | None = obj0.id
        name = (obj0.metric.name if obj0.metric is not None else obj0.id) or "score"
        minimize = str(obj0.direction).lower() == "minimize"
    else:
        objective_id, name, minimize = None, "reward", False

    lookup_id = objective_id or "reward"
    settled_pts = settled_objective_series(obs.objective_measurements, lookup_id)
    settled_values = (
        tuple(point.value for point in settled_pts) if settled_pts else tuple(
            float(node.score) for node in obs.research_log
            if node.score is not None and math.isfinite(node.score)
            and not is_rejected_or_failed_log_status(node.status)
        )
    )

    accepted_pts = accepted_objective_series(obs.objective_measurements, lookup_id)
    if accepted_pts:
        vals = tuple(point.value for point in accepted_pts)
        baseline = next((point.value for point in accepted_pts if point.kind == "baseline"), None)
        best: float | None = min(vals) if minimize else max(vals)
        return ObjectiveSeriesView(objective_id, name, minimize, baseline, vals, best, vals[-1], len(vals), settled_values)

    baseline = _finite_float(obs.seed_score)
    if baseline is None:
        baseline = next(
            (
                float(node.score) for node in obs.research_log
                if node.kind.strip().lower() == "seed" and not is_excluded_accepted_log_status(node.status)
                and node.score is not None and math.isfinite(node.score)
            ),
            None,
        )

    series: list[float] = [baseline] if baseline is not None else []
    for node in obs.research_log:
        if node.kind.strip().lower() == "seed" or node.score is None or not math.isfinite(node.score):
            continue
        if is_excluded_accepted_log_status(node.status):
            continue
        norm_status = node.status.strip().lower()
        if norm_status == "" or norm_status in _ACCEPTED_LOG_STATUSES:
            series.append(float(node.score))

    dev_val = _finite_float(obs.dev_score)
    if dev_val is not None and (not series or series[-1] != dev_val):
        series.append(dev_val)

    if series:
        vals = tuple(series)
        best = dev_val if dev_val is not None else (min(vals) if minimize else max(vals))
        return ObjectiveSeriesView(
            objective_id, name, minimize, baseline, vals, best, vals[-1], max(len(vals), len(settled_values)), settled_values
        )

    gateway_reading = obs.objective_metric_states.get(lookup_id)
    if gateway_reading is not None and (
        gateway_reading.best is not None or gateway_reading.current is not None or gateway_reading.samples is not None
    ):
        gw_best, gw_curr = _finite_float(gateway_reading.best), _finite_float(gateway_reading.current)
        best = gw_best if gw_best is not None else gw_curr
        latest = gw_curr if gw_curr is not None else gw_best
        samples = (
            gateway_reading.samples if (type(gateway_reading.samples) is int and gateway_reading.samples >= 0)
            else (1 if best is not None else 0)
        )
        return ObjectiveSeriesView(
            objective_id, name, minimize, baseline, (), best, latest, max(samples, len(settled_values)), settled_values
        )

    summary_best = _finite_float(obs.summary.best_score)
    count = len(settled_values) if settled_values else (1 if summary_best is not None else 0)
    return ObjectiveSeriesView(objective_id, name, minimize, baseline, (), summary_best, summary_best, count, settled_values)


def project_clock(obs: RunObservation, *, now_epoch_s: float | None = None) -> ClockView:
    """Project live or frozen wall clock; freezes on PAUSED, IN_DOUBT, disconnected, and terminal."""
    is_live = (
        obs.connection_state is ConnectionState.CONNECTED
        and obs.observed_at_epoch_s is not None
        and math.isfinite(obs.observed_at_epoch_s)
        and obs.summary.state in {RunLifecycleState.RUNNING, RunLifecycleState.PENDING}
    )
    delta_s = 0.0
    if is_live:
        now = time.time() if now_epoch_s is None else _finite_float(now_epoch_s)
        if now is not None and obs.observed_at_epoch_s is not None:
            delta_s = max(0.0, now - obs.observed_at_epoch_s)
    base_dur = _finite_nonneg(obs.duration_seconds)
    return ClockView((base_dur + delta_s) if base_dur is not None else None, is_live, delta_s)


def live_sandbox_uptime_seconds(
    obs: RunObservation, sandbox: SandboxSnapshot, *, now_epoch_s: float | None = None,
) -> float | None:
    """Return live-ticking sandbox uptime while connected and running, frozen otherwise."""
    uptime = _finite_nonneg(sandbox.uptime_seconds)
    if uptime is None:
        return None
    if sandbox.observation in {"unavailable", "contradicted"}:
        return uptime
    clock = project_clock(obs, now_epoch_s=now_epoch_s)
    if clock.is_live_ticking and sandbox.state in {SandboxLifecycleState.READY, SandboxLifecycleState.RUNNING}:
        return uptime + clock.live_tick_delta_s
    return uptime


def live_slot_elapsed_seconds(
    obs: RunObservation, slot: LiveSlotProgress, *, now_epoch_s: float | None = None,
) -> float | None:
    """Return live-ticking slot elapsed time while connected and running, frozen otherwise."""
    elapsed = _finite_nonneg(slot.elapsed_seconds)
    if elapsed is None:
        return None
    clock = project_clock(obs, now_epoch_s=now_epoch_s)
    return (elapsed + clock.live_tick_delta_s) if clock.is_live_ticking else elapsed


def _project_tokens_total(obs: RunObservation) -> int | None:
    if type(obs.budget.tokens_total) is int and obs.budget.tokens_total > 0:
        return obs.budget.tokens_total
    model_totals = [
        u.total_tokens for u in obs.budget.uncached_tokens_by_model
        if type(u.total_tokens) is int and u.total_tokens > 0
    ]
    if model_totals:
        return sum(model_totals)
    actor_totals = [
        a.total_tokens for a in obs.actor_usage
        if type(a.total_tokens) is int and a.total_tokens > 0
    ]
    if actor_totals:
        return sum(actor_totals)
    if type(obs.budget.tokens_total) is int and obs.budget.tokens_total == 0:
        return 0
    zero_model_totals = [
        u.total_tokens for u in obs.budget.uncached_tokens_by_model
        if type(u.total_tokens) is int and u.total_tokens >= 0
    ]
    return sum(zero_model_totals) if zero_model_totals else None


def project_run(obs: RunObservation, *, now_epoch_s: float | None = None) -> RunProjection:
    """Compute the canonical pure `RunProjection` for any `RunObservation`."""
    return RunProjection(
        run_id=obs.summary.run_id,
        state=obs.summary.state,
        workers=project_worker_counts(obs),
        spend=project_effective_spend(obs),
        primary_objective=project_primary_objective(obs),
        clock=project_clock(obs, now_epoch_s=now_epoch_s),
        tokens_total=_project_tokens_total(obs),
    )
