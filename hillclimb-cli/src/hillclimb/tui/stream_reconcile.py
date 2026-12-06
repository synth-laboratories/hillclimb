"""Pure per-authority monotonic reconciliation helpers for `RunObservation` refreshes.

Zero I/O. Preserves monotonic terminal sandboxes, workers, swarm actors, limits,
per-model token usage, task states, Temper Boxes, and RunProblems while allowing
authoritative billing corrections (`accounting_final`, `charge.final`, or higher
billing revision).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any, Optional

from ..tui_model import (
    FieldAvailability,
    LimitDimension,
    LimitProgress,
    ModelTokenUsage,
    RunLifecycleState,
    RunObservation,
    RunProblem,
    SandboxLifecycleState,
    SandboxSnapshot,
    SwarmActorUsage,
    TemperBoxSnapshot,
    WorkerSnapshot,
    optional_finite_float,
)
from .sse_transport import parse_iso_timestamp_epoch_s

__all__ = [
    "has_fresher_polled_authority",
    "has_regressed_polled_authority",
    "is_wire_billing_supersession",
    "is_wire_charge_final",
    "reconcile_limits",
    "reconcile_model_token_usage",
    "reconcile_run_problems",
    "reconcile_sandboxes",
    "reconcile_swarm_actors",
    "reconcile_task_states",
    "reconcile_temper_boxes",
    "reconcile_workers",
]

_CLOSURE_FLAGS = ("execution_closed", "accounting_final", "cleanup_complete")

_SANDBOX_STATE_RANK: Mapping[SandboxLifecycleState, int] = {
    SandboxLifecycleState.PENDING: 0,
    SandboxLifecycleState.STARTING: 1,
    SandboxLifecycleState.READY: 2,
    SandboxLifecycleState.RUNNING: 2,
    SandboxLifecycleState.STOPPING: 3,
    SandboxLifecycleState.STOPPED: 4,
    SandboxLifecycleState.DESTROYED: 4,
    SandboxLifecycleState.TERMINATED: 4,
    SandboxLifecycleState.FAILED: 4,
}

_TASK_STATE_RANK: Mapping[str, int] = {
    "unstarted": 0,
    "pending": 0,
    "queued": 0,
    "planned": 0,
    "started": 1,
    "running": 1,
    "active": 1,
    "verifying": 2,
    "completed": 3,
    "done": 3,
    "succeeded": 3,
    "failed": 3,
    "cancelled": 3,
    "canceled": 3,
    "stopped": 3,
}

_TERMINAL_TEARDOWN_STATES: frozenset[str] = frozenset({"complete", "completed", "done"})


def _sandbox_state_rank(state: SandboxLifecycleState) -> int:
    return _SANDBOX_STATE_RANK.get(state, 0)


def _max_opt_int(current: int | None, incoming: int | None) -> int | None:
    if current is None:
        return incoming
    if incoming is None:
        return current
    return max(current, incoming)


def _max_opt_float(current: float | None, incoming: float | None) -> float | None:
    if current is None:
        return incoming
    if incoming is None:
        return current
    return max(current, incoming)


def parse_wire_money_amount(raw: object) -> float | None:
    if not isinstance(raw, Mapping):
        return None
    if "amount" in raw:
        inner = raw.get("amount")
        if isinstance(inner, Mapping):
            return parse_wire_money_amount(inner)
        try:
            value = optional_finite_float(inner, field_name="charge.amount")
        except ValueError:
            return None
        return value if value is not None and value >= 0.0 else None
    if isinstance(raw.get("total"), Mapping):
        return parse_wire_money_amount(raw["total"])
    return None


def is_wire_charge_final(raw_status: Mapping[str, Any]) -> bool:
    charge = raw_status.get("charge")
    return bool(
        raw_status.get("accounting_final") is True
        or (isinstance(charge, Mapping) and charge.get("final") is True)
    )


def _wire_billing_revision(raw_status: Mapping[str, Any]) -> int | None:
    charge = raw_status.get("charge")
    candidates = (
        charge.get("revision") if isinstance(charge, Mapping) else None,
        raw_status.get("billing_revision"),
        raw_status.get("accounting_revision"),
    )
    for candidate in candidates:
        if type(candidate) is int and candidate >= 0:
            return candidate
    return None


def is_wire_billing_supersession(
    current_status: Mapping[str, Any],
    incoming_status: Mapping[str, Any],
    *,
    current_epoch: int,
    incoming_epoch: int,
) -> bool:
    """Return True only when `incoming_status` explicitly supersedes prior billing authority."""
    cur_final = is_wire_charge_final(current_status)
    inc_final = is_wire_charge_final(incoming_status)
    if inc_final and not cur_final:
        return True
    cur_rev = _wire_billing_revision(current_status)
    inc_rev = _wire_billing_revision(incoming_status)
    if inc_rev is not None and (cur_rev is None or inc_rev > cur_rev):
        return True
    if incoming_epoch > current_epoch:
        if inc_final or incoming_status.get("execution_closed") is True or inc_rev is not None:
            return True
    return False


def reconcile_model_token_usage(
    current: tuple[ModelTokenUsage, ...],
    incoming: tuple[ModelTokenUsage, ...],
    *,
    authoritative_billing: bool,
) -> tuple[ModelTokenUsage, ...]:
    if authoritative_billing:
        return incoming if incoming else current
    if not current:
        return incoming
    if not incoming:
        return current
    cur_by_model = {entry.model: entry for entry in current}
    merged: list[ModelTokenUsage] = []
    seen: set[str] = set()
    for entry in incoming:
        if entry.model in seen:
            continue
        prev = cur_by_model.get(entry.model)
        if prev is None:
            merged.append(entry)
        else:
            inc_advanced = (
                (entry.total_tokens is not None and (prev.total_tokens is None or entry.total_tokens > prev.total_tokens))
                or (entry.uncached_tokens is not None and (prev.uncached_tokens is None or entry.uncached_tokens > prev.uncached_tokens))
                or (entry.calls is not None and (prev.calls is None or entry.calls > prev.calls))
                or (entry.cost_usd is not None and (prev.cost_usd is None or entry.cost_usd > prev.cost_usd))
            )
            inc_regressed = (
                (prev.total_tokens is not None and (entry.total_tokens is None or entry.total_tokens < prev.total_tokens))
                or (prev.uncached_tokens is not None and (entry.uncached_tokens is None or entry.uncached_tokens < prev.uncached_tokens))
                or (prev.calls is not None and (entry.calls is None or entry.calls < prev.calls))
                or (prev.cost_usd is not None and (entry.cost_usd is None or entry.cost_usd < prev.cost_usd))
            )
            median_tps = (
                prev.median_tps
                if inc_regressed and not inc_advanced and prev.median_tps is not None
                else (entry.median_tps if entry.median_tps is not None else prev.median_tps)
            )
            merged.append(
                replace(
                    entry,
                    uncached_tokens=_max_opt_int(prev.uncached_tokens, entry.uncached_tokens),
                    cached_tokens=_max_opt_int(prev.cached_tokens, entry.cached_tokens),
                    total_tokens=_max_opt_int(prev.total_tokens, entry.total_tokens),
                    calls=_max_opt_int(prev.calls, entry.calls),
                    cost_usd=_max_opt_float(prev.cost_usd, entry.cost_usd),
                    median_tps=median_tps,
                )
            )
        seen.add(entry.model)
    for prev in current:
        if prev.model not in seen:
            merged.append(prev)
            seen.add(prev.model)
    return tuple(merged)


def reconcile_limits(
    current: tuple[LimitProgress, ...],
    incoming: tuple[LimitProgress, ...],
    *,
    authoritative_billing: bool,
    current_charge_final: bool,
    incoming_charge_final: bool,
    epoch_advanced: bool,
    allow_wall_clamp: bool,
    reconciled_spent_usd: float | None,
) -> tuple[LimitProgress, ...]:
    if not current:
        return incoming
    if not incoming:
        if authoritative_billing and reconciled_spent_usd is not None:
            return tuple(
                replace(lim, used=reconciled_spent_usd) if lim.dimension is LimitDimension.SPEND else lim
                for lim in current
            )
        return current
    cur_by_dim = {lim.dimension: lim for lim in current}
    inc_by_dim = {lim.dimension: lim for lim in incoming}
    ordered_dims: list[LimitDimension] = []
    for lim in incoming:
        if lim.dimension not in ordered_dims:
            ordered_dims.append(lim.dimension)
    for lim in current:
        if lim.dimension not in ordered_dims:
            ordered_dims.append(lim.dimension)

    merged: list[LimitProgress] = []
    for dim in ordered_dims:
        cur = cur_by_dim.get(dim)
        inc = inc_by_dim.get(dim)
        if cur is None:
            assert inc is not None
            merged.append(inc)
            continue
        if inc is None:
            if dim is LimitDimension.SPEND and authoritative_billing and reconciled_spent_usd is not None:
                merged.append(replace(cur, used=reconciled_spent_usd))
            else:
                merged.append(cur)
            continue
        cap = inc.cap if (epoch_advanced or inc.cap is not None) else cur.cap
        if dim is LimitDimension.SPEND:
            if current_charge_final and not incoming_charge_final:
                merged.append(replace(cur, cap=cap if epoch_advanced and inc.cap is not None else cur.cap))
                continue
            if authoritative_billing:
                used = reconciled_spent_usd if reconciled_spent_usd is not None else inc.used
                merged.append(LimitProgress(dim, used=used, cap=cap, state=inc.state))
                continue
            if cur.used is not None and (inc.used is None or inc.used < cur.used):
                state = cur.state if cur.state == "reached" or inc.state == "unavailable" else inc.state
                merged.append(LimitProgress(dim, used=cur.used, cap=cap, state=state))
                continue
            merged.append(LimitProgress(dim, used=inc.used, cap=cap, state=inc.state))
            continue
        if dim is LimitDimension.WALL_TIME and allow_wall_clamp:
            merged.append(LimitProgress(dim, used=inc.used, cap=cap, state=inc.state))
            continue
        if not authoritative_billing and cur.used is not None and (inc.used is None or inc.used < cur.used):
            state = cur.state if cur.state == "reached" or inc.state == "unavailable" else inc.state
            merged.append(LimitProgress(dim, used=cur.used, cap=cap, state=state))
            continue
        merged.append(LimitProgress(dim, used=inc.used, cap=cap, state=inc.state))
    return tuple(merged)


def reconcile_swarm_actors(
    current: tuple[SwarmActorUsage, ...],
    incoming: tuple[SwarmActorUsage, ...],
    *,
    authoritative_billing: bool,
    current_charge_final: bool,
    incoming_charge_final: bool,
) -> tuple[SwarmActorUsage, ...]:
    if not current:
        return incoming
    if not incoming:
        return current
    if authoritative_billing:
        return incoming
    cur_by_id = {actor.actor_id: actor for actor in current}
    merged: list[SwarmActorUsage] = []
    seen: set[str] = set()
    for actor in incoming:
        if actor.actor_id in seen:
            continue
        prev = cur_by_id.get(actor.actor_id)
        if prev is None:
            merged.append(actor)
        elif current_charge_final and not incoming_charge_final:
            merged.append(prev)
        else:
            calls = _max_opt_int(prev.calls, actor.calls)
            tokens = _max_opt_int(prev.tokens, actor.tokens)
            cost_usd = _max_opt_float(prev.cost_usd, actor.cost_usd)
            inc_advanced = (
                (actor.calls is not None and (prev.calls is None or actor.calls > prev.calls))
                or (actor.tokens is not None and (prev.tokens is None or actor.tokens > prev.tokens))
                or (actor.cost_usd is not None and (prev.cost_usd is None or actor.cost_usd > prev.cost_usd))
            )
            inc_regressed = (
                (prev.calls is not None and (actor.calls is None or actor.calls < prev.calls))
                or (prev.tokens is not None and (actor.tokens is None or actor.tokens < prev.tokens))
                or (prev.cost_usd is not None and (actor.cost_usd is None or actor.cost_usd < prev.cost_usd))
            )
            tps = (
                prev.output_tokens_per_second
                if inc_regressed and not inc_advanced and prev.output_tokens_per_second is not None
                else (
                    actor.output_tokens_per_second
                    if actor.output_tokens_per_second is not None
                    else prev.output_tokens_per_second
                )
            )
            merged.append(
                SwarmActorUsage(
                    actor_id=actor.actor_id,
                    role=actor.role or prev.role,
                    model=actor.model or prev.model,
                    effort=actor.effort or prev.effort,
                    calls=calls,
                    tokens=tokens,
                    output_tokens_per_second=tps,
                    cost_usd=cost_usd,
                )
            )
        seen.add(actor.actor_id)
    for prev in current:
        if prev.actor_id not in seen:
            merged.append(prev)
            seen.add(prev.actor_id)
    return tuple(merged)


def reconcile_sandboxes(
    current: RunObservation,
    incoming: RunObservation,
) -> tuple[tuple[SandboxSnapshot, ...], FieldAvailability, str | None]:
    if (
        incoming.summary.state is RunLifecycleState.IN_DOUBT
        and incoming.sandboxes_availability is FieldAvailability.UNAVAILABLE
    ):
        return incoming.sandboxes, incoming.sandboxes_availability, incoming.sandbox_teardown
    if not incoming.sandboxes and incoming.sandboxes_availability is not FieldAvailability.AVAILABLE:
        return current.sandboxes, current.sandboxes_availability, current.sandbox_teardown
    if not current.sandboxes:
        return incoming.sandboxes, incoming.sandboxes_availability, incoming.sandbox_teardown

    cur_by_id = {sb.sandbox_id: sb for sb in current.sandboxes}
    inc_by_id = {sb.sandbox_id: sb for sb in incoming.sandboxes}
    overlaps = any(sb.sandbox_id in cur_by_id for sb in incoming.sandboxes)
    merged: list[SandboxSnapshot] = []
    seen: set[str] = set()
    for prev in current.sandboxes:
        if prev.sandbox_id in seen:
            continue
        inc = inc_by_id.get(prev.sandbox_id)
        if inc is None:
            if prev.state.is_terminal or overlaps or incoming.sandboxes_availability is not FieldAvailability.AVAILABLE:
                merged.append(prev)
        else:
            prev_rank = _sandbox_state_rank(prev.state)
            inc_rank = _sandbox_state_rank(inc.state)
            if (prev.state.is_terminal and not inc.state.is_terminal) or inc_rank < prev_rank:
                if inc.observation in {"unavailable", "contradicted"} and prev.observation != inc.observation:
                    merged.append(replace(prev, observation=inc.observation))
                else:
                    merged.append(prev)
            elif prev.state.is_terminal and inc.state.is_terminal:
                chosen_state = (
                    prev.state
                    if prev.state is SandboxLifecycleState.DESTROYED
                    and inc.state is SandboxLifecycleState.STOPPED
                    else inc.state
                )
                merged.append(
                    replace(
                        inc,
                        role=inc.role or prev.role,
                        state=chosen_state,
                        provider=inc.provider if inc.provider != "—" else prev.provider,
                        cpu_millis=inc.cpu_millis if inc.cpu_millis is not None else prev.cpu_millis,
                        memory_bytes=inc.memory_bytes if inc.memory_bytes is not None else prev.memory_bytes,
                        uptime_seconds=(
                            inc.uptime_seconds if inc.uptime_seconds is not None else prev.uptime_seconds
                        ),
                        actor_id=inc.actor_id or prev.actor_id,
                        image=inc.image or prev.image,
                        image_digest=inc.image_digest or prev.image_digest,
                        observation=inc.observation,
                    )
                )
            elif (
                inc_rank == prev_rank
                and prev.uptime_seconds is not None
                and inc.uptime_seconds is not None
                and inc.uptime_seconds < prev.uptime_seconds
            ):
                if inc.observation in {"unavailable", "contradicted"} and prev.observation != inc.observation:
                    merged.append(replace(prev, observation=inc.observation))
                else:
                    merged.append(prev)
            else:
                merged.append(
                    replace(
                        inc,
                        role=inc.role or prev.role,
                        provider=inc.provider if inc.provider != "—" else prev.provider,
                        cpu_millis=inc.cpu_millis if inc.cpu_millis is not None else prev.cpu_millis,
                        memory_bytes=inc.memory_bytes if inc.memory_bytes is not None else prev.memory_bytes,
                        uptime_seconds=(
                            inc.uptime_seconds if inc.uptime_seconds is not None else prev.uptime_seconds
                        ),
                        actor_id=inc.actor_id or prev.actor_id,
                        image=inc.image or prev.image,
                        image_digest=inc.image_digest or prev.image_digest,
                        observation=inc.observation,
                    )
                )
        seen.add(prev.sandbox_id)
    for inc in incoming.sandboxes:
        if inc.sandbox_id not in seen:
            merged.append(inc)
            seen.add(inc.sandbox_id)

    teardown = incoming.sandbox_teardown
    if (
        isinstance(current.sandbox_teardown, str)
        and current.sandbox_teardown.strip().lower() in _TERMINAL_TEARDOWN_STATES
        and (
            teardown is None
            or teardown.strip().lower() not in _TERMINAL_TEARDOWN_STATES
        )
    ):
        teardown = current.sandbox_teardown
    elif teardown is None:
        teardown = current.sandbox_teardown
    availability = incoming.sandboxes_availability
    if availability is not FieldAvailability.AVAILABLE and merged and current.sandboxes_availability is FieldAvailability.AVAILABLE:
        availability = FieldAvailability.AVAILABLE
    return tuple(merged), availability, teardown


def reconcile_workers(
    current: RunObservation,
    incoming: RunObservation,
    reconciled_sandboxes: tuple[SandboxSnapshot, ...],
) -> tuple[tuple[WorkerSnapshot, ...], FieldAvailability]:
    if (
        incoming.summary.state is RunLifecycleState.IN_DOUBT
        and incoming.workers_availability is FieldAvailability.UNAVAILABLE
    ):
        return incoming.workers, incoming.workers_availability
    if not incoming.workers and incoming.workers_availability is not FieldAvailability.AVAILABLE:
        return current.workers, current.workers_availability
    if not current.workers:
        return incoming.workers, incoming.workers_availability
    live_sandbox_ids = {sb.sandbox_id for sb in reconciled_sandboxes if not sb.state.is_terminal}
    cur_by_id = {worker.worker_id: worker for worker in current.workers}
    merged: list[WorkerSnapshot] = []
    for worker in incoming.workers:
        prev = cur_by_id.get(worker.worker_id)
        if prev is None:
            merged.append(worker)
            continue
        if prev.state.is_terminal and not worker.state.is_terminal and prev.experiment_id == worker.experiment_id:
            merged.append(prev)
            continue
        sandbox_id = worker.sandbox_id
        if (
            sandbox_id is None
            and prev.sandbox_id is not None
            and prev.experiment_id == worker.experiment_id
            and prev.sandbox_id in live_sandbox_ids
        ):
            sandbox_id = prev.sandbox_id
        merged.append(replace(worker, sandbox_id=sandbox_id))
    return tuple(merged), incoming.workers_availability


def reconcile_task_states(
    current: tuple[tuple[str, str], ...],
    incoming: tuple[tuple[str, str], ...],
) -> tuple[tuple[str, str], ...]:
    if not incoming:
        return current
    if not current:
        return incoming
    cur_by_task = dict(current)
    merged: list[tuple[str, str]] = []
    seen: set[str] = set()
    for task_id, inc_state in incoming:
        if task_id in seen:
            continue
        prev_state = cur_by_task.get(task_id)
        if prev_state is not None:
            prev_rank = _TASK_STATE_RANK.get(prev_state.strip().lower(), -1)
            inc_rank = _TASK_STATE_RANK.get(inc_state.strip().lower(), -1)
            if prev_rank >= 3 and inc_rank < prev_rank:
                merged.append((task_id, prev_state))
                seen.add(task_id)
                continue
        merged.append((task_id, inc_state))
        seen.add(task_id)
    for task_id, prev_state in current:
        if task_id not in seen:
            merged.append((task_id, prev_state))
            seen.add(task_id)
    return tuple(merged)


def reconcile_run_problems(
    current: tuple[RunProblem, ...],
    incoming: tuple[RunProblem, ...],
    *,
    problems_observed: bool = False,
) -> tuple[RunProblem, ...]:
    if not current:
        return incoming
    if not incoming and not problems_observed:
        return current
    inc_ids = {item.problem_id for item in incoming}
    by_id: dict[str, RunProblem] = {}
    order: list[str] = []
    for p in current:
        if problems_observed and p.problem_id not in inc_ids and not p.resolved:
            by_id[p.problem_id] = replace(p, resolved=True)
        else:
            by_id[p.problem_id] = p
        order.append(p.problem_id)
    for item in incoming:
        prev = by_id.get(item.problem_id)
        if prev is None:
            by_id[item.problem_id] = item
            order.append(item.problem_id)
            continue
        prev_ts = parse_iso_timestamp_epoch_s(prev.last_seen) or parse_iso_timestamp_epoch_s(prev.since)
        new_ts = parse_iso_timestamp_epoch_s(item.last_seen) or parse_iso_timestamp_epoch_s(item.since)
        if prev_ts is not None and new_ts is not None:
            if new_ts < prev_ts:
                continue
            if new_ts == prev_ts and prev.resolved and not item.resolved:
                continue
        elif prev.resolved and not item.resolved:
            continue
        by_id[item.problem_id] = item
    return tuple(by_id[pid] for pid in order)


def reconcile_temper_boxes(
    current_boxes: tuple[TemperBoxSnapshot, ...],
    incoming_boxes: tuple[TemperBoxSnapshot, ...],
    *,
    incoming_reported: bool,
) -> tuple[TemperBoxSnapshot, ...]:
    if not incoming_boxes and not incoming_reported:
        return current_boxes
    current_by_id = {b.box_id: b for b in current_boxes}
    merged: list[TemperBoxSnapshot] = []
    seen: set[str] = set()
    for box in incoming_boxes:
        if box.box_id in seen:
            continue
        prev = current_by_id.get(box.box_id)
        if prev is not None and prev.storage == box.storage:
            if box.revision < prev.revision:
                merged.append(prev)
            else:
                chosen = box
                if (
                    chosen.last_sample is None
                    and prev.last_sample is not None
                    and (prev.revision, prev.template, prev.params)
                    == (chosen.revision, chosen.template, chosen.params)
                ):
                    chosen = replace(
                        chosen,
                        last_sample=prev.last_sample,
                        last_sample_at_epoch_s=prev.last_sample_at_epoch_s,
                    )
                if (
                    not chosen.state_cursor
                    and prev.state_cursor
                    and (prev.template, prev.params) == (chosen.template, chosen.params)
                ):
                    chosen = replace(chosen, state_cursor=dict(prev.state_cursor))
                merged.append(chosen)
        else:
            merged.append(box)
        seen.add(box.box_id)
    for prev in current_boxes:
        if prev.box_id not in seen and prev.storage == "local_tui":
            merged.append(prev)
            seen.add(prev.box_id)
    return tuple(merged)


def has_fresher_polled_authority(
    current: RunObservation,
    incoming: RunObservation,
    *,
    authoritative_billing: bool,
    reconciled_boxes: tuple[TemperBoxSnapshot, ...],
) -> bool:
    """Return True when a polled observation advances any independent authority beyond `current`."""
    if authoritative_billing:
        return True
    if any(
        incoming.raw_status.get(flag) is True and current.raw_status.get(flag) is not True
        for flag in _CLOSURE_FLAGS
    ):
        return True
    if incoming.epoch > current.epoch:
        return True
    if incoming.summary.state != current.summary.state and not (
        current.summary.state.is_terminal and not incoming.summary.state.is_terminal
    ):
        return True
    if incoming.summary.pause_pending != current.summary.pause_pending:
        return True
    if incoming.summary.pause_reason != current.summary.pause_reason and incoming.summary.pause_reason is not None:
        return True
    if incoming.summary.stop_reason and not current.summary.stop_reason:
        return True
    if incoming.budget.spent_usd is not None and (
        current.budget.spent_usd is None or incoming.budget.spent_usd > current.budget.spent_usd
    ):
        return True
    if incoming.budget.tokens_total is not None and (
        current.budget.tokens_total is None or incoming.budget.tokens_total > current.budget.tokens_total
    ):
        return True
    cur_models = {entry.model: entry for entry in current.budget.uncached_tokens_by_model}
    for entry in incoming.budget.uncached_tokens_by_model:
        prev_model = cur_models.get(entry.model)
        if prev_model is None:
            return True
        if (
            (entry.total_tokens is not None and (prev_model.total_tokens is None or entry.total_tokens > prev_model.total_tokens))
            or (entry.uncached_tokens is not None and (prev_model.uncached_tokens is None or entry.uncached_tokens > prev_model.uncached_tokens))
            or (entry.calls is not None and (prev_model.calls is None or entry.calls > prev_model.calls))
            or (entry.cost_usd is not None and (prev_model.cost_usd is None or entry.cost_usd > prev_model.cost_usd))
        ):
            return True
    cur_limits = {lim.dimension: lim for lim in current.limits}
    for lim in incoming.limits:
        prev_lim = cur_limits.get(lim.dimension)
        if prev_lim is None:
            return True
        if lim.used is not None and (prev_lim.used is None or lim.used > prev_lim.used):
            return True
        if lim.state == "reached" and prev_lim.state != "reached":
            return True
    cur_actors = {actor.actor_id: actor for actor in current.swarm_actors}
    for actor in incoming.swarm_actors:
        prev_actor = cur_actors.get(actor.actor_id)
        if prev_actor is None:
            return True
        if (
            (actor.calls is not None and (prev_actor.calls is None or actor.calls > prev_actor.calls))
            or (actor.tokens is not None and (prev_actor.tokens is None or actor.tokens > prev_actor.tokens))
            or (actor.cost_usd is not None and (prev_actor.cost_usd is None or actor.cost_usd > prev_actor.cost_usd))
        ):
            return True
    cur_actor_usage = {actor.actor_id: actor for actor in current.actor_usage}
    for usage in incoming.actor_usage:
        prev_usage = cur_actor_usage.get(usage.actor_id)
        if prev_usage is None:
            return True
        if (
            (usage.calls is not None and (prev_usage.calls is None or usage.calls > prev_usage.calls))
            or (
                usage.total_tokens is not None
                and (prev_usage.total_tokens is None or usage.total_tokens > prev_usage.total_tokens)
            )
            or (
                usage.input_tokens is not None
                and (prev_usage.input_tokens is None or usage.input_tokens > prev_usage.input_tokens)
            )
            or (
                usage.output_tokens is not None
                and (prev_usage.output_tokens is None or usage.output_tokens > prev_usage.output_tokens)
            )
            or (
                getattr(usage, "cost_usd", None) is not None
                and (
                    getattr(prev_usage, "cost_usd", None) is None
                    or getattr(usage, "cost_usd", 0.0) > getattr(prev_usage, "cost_usd", 0.0)
                )
            )
        ):
            return True
    cur_sandboxes = {sb.sandbox_id: sb for sb in current.sandboxes}
    for sb in incoming.sandboxes:
        prev_sb = cur_sandboxes.get(sb.sandbox_id)
        if prev_sb is None:
            return True
        if _sandbox_state_rank(sb.state) > _sandbox_state_rank(prev_sb.state):
            return True
    cur_workers = {worker.worker_id: worker for worker in current.workers}
    for worker in incoming.workers:
        prev_worker = cur_workers.get(worker.worker_id)
        if prev_worker is None:
            return True
        if (
            (worker.state != prev_worker.state and not (prev_worker.state.is_terminal and not worker.state.is_terminal))
            or (worker.sandbox_id is not None and prev_worker.sandbox_id is None)
            or (worker.experiment_id not in {"", "—"} and prev_worker.experiment_id in {"", "—"})
        ):
            return True
    cur_tasks = dict(current.task_states)
    for task_id, state in incoming.task_states:
        prev_task_state = cur_tasks.get(task_id)
        if prev_task_state is None:
            return True
        if state != prev_task_state:
            prev_rank = _TASK_STATE_RANK.get(prev_task_state.strip().lower(), -1)
            inc_rank = _TASK_STATE_RANK.get(state.strip().lower(), -1)
            if not (prev_rank >= 3 and inc_rank < prev_rank):
                return True
    if set(incoming.problems) - set(current.problems):
        return True
    if incoming.problem_records != current.problem_records and (
        incoming.problem_records
        or (
            isinstance(incoming.raw_status.get("problems"), list)
            and not incoming.terminal_result_only
            and any(not rec.resolved for rec in current.problem_records)
        )
    ):
        return True
    if incoming.run_problems != current.run_problems and incoming.run_problems:
        return True
    if incoming.artifact_custody_failures != current.artifact_custody_failures and incoming.artifact_custody_failures:
        return True
    if (incoming.failure_code and not current.failure_code) or (
        incoming.failure_detail and not current.failure_detail
    ):
        return True
    if len(incoming.outputs) > len(current.outputs) or len(incoming.swarm_findings) > len(current.swarm_findings):
        return True
    if reconciled_boxes != current.temper_boxes:
        return True
    if (
        incoming.research_log_availability is FieldAvailability.AVAILABLE
        and incoming.research_log != current.research_log
    ):
        return True
    if (
        incoming.direct_sandboxes != current.direct_sandboxes
        or incoming.private_services != current.private_services
        or incoming.scorer_readiness != current.scorer_readiness
        or incoming.trial_comparisons != current.trial_comparisons
    ):
        return True
    for obj_id, reading in incoming.objective_metric_states.items():
        prev_reading = current.objective_metric_states.get(obj_id)
        if prev_reading is None:
            return True
        if reading.samples is not None and (
            prev_reading.samples is None or reading.samples > prev_reading.samples
        ):
            return True
    return False


def has_regressed_polled_authority(
    current: RunObservation,
    incoming: RunObservation,
) -> bool:
    """Return True when a flat-timestamp lagged poll strictly regresses confirmed authority counters."""
    if (
        current.budget.spent_usd is not None
        and incoming.budget.spent_usd is not None
        and incoming.budget.spent_usd < current.budget.spent_usd
    ):
        return True
    if (
        current.budget.tokens_total is not None
        and incoming.budget.tokens_total is not None
        and incoming.budget.tokens_total < current.budget.tokens_total
    ):
        return True
    cur_limits = {lim.dimension: lim for lim in current.limits}
    for lim in incoming.limits:
        prev_lim = cur_limits.get(lim.dimension)
        if (
            prev_lim is not None
            and prev_lim.used is not None
            and lim.used is not None
            and lim.used < prev_lim.used
        ):
            return True
    cur_sandboxes = {sb.sandbox_id: sb for sb in current.sandboxes}
    for sb in incoming.sandboxes:
        prev_sb = cur_sandboxes.get(sb.sandbox_id)
        if prev_sb is not None and _sandbox_state_rank(sb.state) < _sandbox_state_rank(prev_sb.state):
            return True
    return False
