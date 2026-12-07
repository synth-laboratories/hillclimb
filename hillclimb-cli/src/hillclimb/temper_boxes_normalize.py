"""Observation normalization and progress signature helpers for Temper Boxes.

Split from `temper_boxes.py` to satisfy the SynthStyle <= 800 LOC module ceiling.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from .domain.run_projection import (
    SpendCertainty,
    is_excluded_accepted_log_status,
    is_seed_worker_identity,
    project_run,
)
from .tui_model import RunObservation, estimate_run_spend

__all__ = [
    "_NormalizedObs",
    "_field",
    "_normalize_obs",
    "_opt_float",
    "_opt_int",
    "_progress_signature",
]

_TERMINAL_RUN_STATES: frozenset[str] = frozenset({"completed", "partial", "failed", "cancelled"})
_STOP_RUN_STATES: frozenset[str] = _TERMINAL_RUN_STATES | frozenset({"in_doubt"})
_TERMINAL_WORKER_STATES: frozenset[str] = frozenset(
    {
        "completed",
        "closed",
        "failed",
        "cancelled",
        "stopped",
        "terminated",
        "disqualified",
        "rejected",
        "error",
    }
)
_ACTIVE_WORKER_STATES: frozenset[str] = frozenset({"running", "active", "starting", "verifying"})
_FIELD_ALIASES: Mapping[str, str] = {
    "summary.state": "state",
    "summary.run_id": "run_id",
    "best_score": "dev_score",
    "summary.best_score": "dev_score",
    "budget.spent_usd": "spent_usd",
    "budget.cap_usd": "cap_usd",
    "budget.reserved_usd": "reserved_usd",
    "budget.in_doubt_usd": "in_doubt_usd",
    "budget.tokens_total": "tokens_total",
    "budget.burn_pct": "budget_burn_pct",
}


@dataclass(frozen=True, slots=True)
class _NormalizedObs:
    run_id: str
    state: str
    is_terminal: bool
    is_paused: bool
    is_blocked: bool
    minimize_primary: bool
    primary_metric_name: str
    scores: tuple[float, ...]
    live_slots: tuple[dict[str, Any], ...]
    fields: Mapping[str, Any]
    spend_certainty: SpendCertainty = SpendCertainty.UNAVAILABLE
    objective_measurements_count: int = 0
    actor_usage: tuple[tuple[str, int | None, int | None, float | None], ...] = ()
    swarm_actors: tuple[tuple[str, int | None, int | None, float | None], ...] = ()
    guard_used_usd: float | None = None
    outputs_count: int = 0
    outputs_sig: tuple[tuple[str, str | None, str | None, str | None], ...] = ()
    tasks_sig: tuple[tuple[str, str], ...] = ()
    findings_sig: tuple[tuple[str, str, str | None, str | None], ...] = ()
    evaluation_progress_sig: tuple[str, str, str, int | None, int | None] | None = None
    scorer_readiness_sig: tuple[
        tuple[str, str, str | None, str | None, str | None, str | None], ...
    ] = ()
    sandboxes_sig: tuple[tuple[str, str, str], ...] = ()
    objective_metric_states_sig: tuple[tuple[str, int | None, float | None, float | None], ...] = ()
    pending_closure: tuple[str, ...] = ()

    @property
    def is_stopped(self) -> bool:
        """True when the watched run is terminal or otherwise unrecoverable (in_doubt)."""
        return self.state in _STOP_RUN_STATES


def _field(obj: Any, name: str, default: Any = None) -> Any:
    return obj.get(name, default) if isinstance(obj, Mapping) else getattr(obj, name, default)


def _opt_float(val: object) -> float | None:
    return (
        float(val)
        if (not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val)))
        else None
    )


def _opt_int(val: object) -> int | None:
    return val if (type(val) is int and val >= 0) else None


def _opt_str(val: object) -> str | None:
    if not isinstance(val, str):
        return None
    cleaned = val.strip()
    return cleaned or None


def _is_active_worker_state(raw_state: Any) -> bool:
    is_active_attr = getattr(raw_state, "is_active", None)
    if isinstance(is_active_attr, bool):
        return is_active_attr
    state_str = (
        raw_state.value.strip().lower()
        if isinstance(raw_state, StrEnum)
        else str(raw_state or "").strip().lower()
    )
    return state_str in _ACTIVE_WORKER_STATES


def _normalize_slots(
    raw_slots: Any, *, requires_public_episode_count: bool
) -> tuple[dict[str, Any], ...]:
    slots: list[dict[str, Any]] = []
    for s in raw_slots or ():
        if not (isinstance(s, Mapping) or hasattr(s, "slot_tag")):
            continue
        in_tok, ca_tok = _opt_int(_field(s, "input_tokens")), _opt_int(_field(s, "cached_tokens"))
        hit = (
            round(max(0.0, min(100.0, (ca_tok / in_tok) * 100.0)), 1)
            if (in_tok and ca_tok is not None and in_tok > 0)
            else None
        )
        pub_ep = _opt_int(_field(s, "public_episodes"))
        raw_pub = _opt_float(_field(s, "public_score"))
        pub_score = (
            raw_pub
            if (
                raw_pub is not None
                and (not requires_public_episode_count or (pub_ep is not None and pub_ep > 0))
            )
            else None
        )
        slots.append(
            {
                "slot_tag": str(_field(s, "slot_tag", "")),
                "model": str(_field(s, "model", "")),
                "role": str(_field(s, "role", "agent")),
                "step": _opt_int(_field(s, "step")),
                "turns": _opt_int(_field(s, "turns")) or 0,
                "total_tokens": _opt_int(_field(s, "total_tokens")),
                "cache_hit_pct": hit,
                "public_score": pub_score,
                "public_episodes": pub_ep,
                "cost_usd": _opt_float(_field(s, "cost_usd")),
                "elapsed_seconds": _opt_float(_field(s, "elapsed_seconds")),
                "sandbox_phase": _opt_str(_field(s, "sandbox_phase")),
                "last_action": _opt_str(_field(s, "last_action")),
            }
        )
    return tuple(slots)


def _normalize_actor_usage(
    raw_usage: Any,
    *,
    tokens_attr: str = "total_tokens",
) -> tuple[tuple[str, int | None, int | None, float | None], ...]:
    if not isinstance(raw_usage, Sequence) or isinstance(raw_usage, (str, bytes)):
        return ()
    rows: list[tuple[str, int | None, int | None, float | None]] = []
    for item in raw_usage:
        if not (isinstance(item, Mapping) or hasattr(item, "actor_id")):
            continue
        aid = str(_field(item, "actor_id", "") or "").strip()
        calls = _opt_int(_field(item, "calls"))
        tot = _opt_int(_field(item, tokens_attr))
        chg = _opt_float(_field(item, "charge_usd"))
        if chg is None:
            chg = _opt_float(_field(item, "cost_usd"))
        rows.append((aid, calls, tot, round(chg, 6) if chg is not None else None))
    return tuple(sorted(rows))


def _fold_actor_usage_tokens(
    tokens_total: int | None,
    actor_usage: Sequence[tuple[str, int | None, int | None, float | None]],
) -> int | None:
    if tokens_total is not None and tokens_total > 0:
        return tokens_total
    actor_toks = [tot for _, _, tot, _ in actor_usage if tot is not None and tot > 0]
    return sum(actor_toks) if actor_toks else tokens_total


def _normalize_outputs_sig(
    raw_outputs: Any,
) -> tuple[int, tuple[tuple[str, str | None, str | None, str | None], ...]]:
    if not isinstance(raw_outputs, Sequence) or isinstance(raw_outputs, (str, bytes)):
        return 0, ()
    rows = [
        (
            str(_field(item, "name", "") or "").strip(),
            _opt_str(_field(item, "publication")),
            _opt_str(_field(item, "revision_id")),
            _opt_str(_field(item, "digest_sha256")),
        )
        for item in raw_outputs
    ]
    return len(raw_outputs), tuple(sorted(rows))


def _normalize_tasks_sig(raw_tasks: Any, raw_task_states: Any) -> tuple[tuple[str, str], ...]:
    merged: dict[str, str] = {}
    if isinstance(raw_tasks, Sequence) and not isinstance(raw_tasks, (str, bytes)):
        for item in raw_tasks:
            tid = str(_field(item, "task_id", "") or "").strip()
            st = str(_field(item, "state", "") or "").strip().lower()
            if tid:
                merged[tid] = st
    if isinstance(raw_task_states, Sequence) and not isinstance(raw_task_states, (str, bytes)):
        for item in raw_task_states:
            if isinstance(item, (tuple, list)) and len(item) >= 2:
                tid = str(item[0] or "").strip()
                st = str(item[1] or "").strip().lower()
                if tid:
                    merged[tid] = st
    return tuple(sorted(merged.items()))


def _normalize_findings_sig(
    raw_findings: Any,
) -> tuple[tuple[str, str, str | None, str | None], ...]:
    if not isinstance(raw_findings, Sequence) or isinstance(raw_findings, (str, bytes)):
        return ()
    rows = [
        (
            str(_field(item, "finding_id", "") or "").strip(),
            str(_field(item, "publication", "") or "").strip().lower(),
            _opt_str(_field(item, "review")),
            _opt_str(_field(item, "artifact_id")),
        )
        for item in raw_findings
    ]
    return tuple(sorted(rows))


def _normalize_eval_progress_sig(
    raw_ep: Any,
) -> tuple[str, str, str, int | None, int | None] | None:
    if raw_ep is None:
        return None
    eval_id = _opt_str(_field(raw_ep, "evaluation_id"))
    phase = _opt_str(_field(raw_ep, "phase"))
    split = _opt_str(_field(raw_ep, "split"))
    if eval_id is None and phase is None:
        return None
    return (
        eval_id or "",
        phase or "",
        split or "",
        _opt_int(_field(raw_ep, "completed_episodes")),
        _opt_int(_field(raw_ep, "total_episodes")),
    )


def _normalize_scorer_sig(
    raw_dir: Any,
) -> tuple[tuple[str, str, str | None, str | None, str | None, str | None], ...]:
    items = _field(raw_dir, "items") if raw_dir is not None else None
    if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
        return ()
    rows: list[tuple[str, str, str | None, str | None, str | None, str | None]] = []
    for item in items:
        ident = _opt_str(_field(item, "identity")) or _opt_str(_field(item, "deployment_id")) or ""
        raw_st = _field(item, "state", "")
        st = raw_st.value if isinstance(raw_st, StrEnum) else str(raw_st or "").strip().lower()
        rows.append(
            (
                ident,
                st,
                _opt_str(_field(item, "deployment_revision")),
                _opt_str(_field(item, "build_digest")),
                _opt_str(_field(item, "package_digest")),
                _opt_str(_field(item, "updated_at")),
            )
        )
    return tuple(sorted(rows))


def _normalize_sandboxes_sig(raw_sandboxes: Any, raw_direct: Any) -> tuple[tuple[str, str, str], ...]:
    rows: list[tuple[str, str, str]] = []
    if isinstance(raw_sandboxes, Sequence) and not isinstance(raw_sandboxes, (str, bytes)):
        for sb in raw_sandboxes:
            sid = str(_field(sb, "sandbox_id", "") or "").strip()
            raw_st = _field(sb, "state", "")
            st = raw_st.value if isinstance(raw_st, StrEnum) else str(raw_st or "").strip().lower()
            if sid:
                rows.append(("sb", sid, st))
    direct_items = _field(raw_direct, "items") if raw_direct is not None else None
    if isinstance(direct_items, Sequence) and not isinstance(direct_items, (str, bytes)):
        for sb in direct_items:
            rid = str(_field(sb, "resource_id", "") or "").strip()
            ph = str(_field(sb, "phase", "") or "").strip().lower()
            if rid:
                rows.append(("direct", rid, ph))
    return tuple(sorted(rows))


def _normalize_metric_states_sig(
    raw_states: Any,
) -> tuple[tuple[str, int | None, float | None, float | None], ...]:
    if not isinstance(raw_states, Mapping):
        return ()
    rows = [
        (
            str(obj_id),
            _opt_int(_field(reading, "samples")),
            _opt_float(_field(reading, "best")),
            _opt_float(_field(reading, "current")),
        )
        for obj_id, reading in raw_states.items()
    ]
    return tuple(sorted(rows))


def _pending_panel_closure(status: Mapping[str, Any]) -> tuple[str, ...]:
    """Require positive accounting and cleanup receipts to freeze a terminal panel."""
    pending = []
    if status.get("execution_closed") is False:
        pending.append("execution unconfirmed")
    if status.get("accounting_final") is not True:
        pending.append("accounting unconfirmed")
    if status.get("cleanup_complete") is not True:
        pending.append("cleanup unconfirmed")
    return tuple(pending)


def _normalize_obs(obs: Any, *, now_epoch_s: float | None = None) -> _NormalizedObs:
    if isinstance(obs, RunObservation):
        proj = project_run(obs, now_epoch_s=now_epoch_s)
        temper = obs.temper
        slots = _normalize_slots(
            obs.live_slots, requires_public_episode_count=obs.requires_public_episode_count
        )
        actor_usage = _normalize_actor_usage(obs.actor_usage)
        swarm_actors = _normalize_actor_usage(obs.swarm_actors, tokens_attr="tokens")
        tokens_total = _fold_actor_usage_tokens(proj.tokens_total, actor_usage)
        guard_used_usd = _opt_float(obs.budget.guard_used_usd)
        outputs_count, outputs_sig = _normalize_outputs_sig(obs.outputs)
        raw_state = proj.state.value
        event_seq: int | None = None if (obs.unfenced_poll and obs.event_seq == 0) else obs.event_seq
        fields: dict[str, Any] = {
            "research": obs.research,
            "state": raw_state,
            "run_id": proj.run_id,
            "research": obs.research,
            "workers_active": proj.workers.lanes_active,
            "workers_done": proj.workers.lanes_done,
            "workers_total": proj.workers.lanes_configured,
            "live_slots_count": len(slots),
            "experiments_count": len(obs.research_log),
            "failure_code": str(obs.failure_code) if obs.failure_code else None,
            "temper.phase": str(temper.phase) if temper and temper.phase else None,
            "temper.active_lanes": _opt_int(temper.active_lanes) if temper else None,
            "temper.settled": _opt_int(temper.settled) if temper else None,
            "temper.dispatched": _opt_int(temper.dispatched) if temper else None,
            "dev_score": proj.primary_objective.best,
            "seed_score": proj.primary_objective.baseline,
            "heldout_score": _opt_float(obs.heldout_score),
            "duration_seconds": proj.clock.wall_seconds,
            "rollouts_per_second": _opt_float(obs.rollouts_per_second),
            "rollouts_completed": _opt_int(obs.rollouts_completed),
            "active_rollouts": _opt_int(obs.active_rollouts),
            "cache_hits": _opt_int(obs.cache_hits),
            "event_seq": event_seq,
            "epoch": _opt_int(obs.epoch),
            "spent_usd": proj.spend.amount_usd,
            "cap_usd": proj.spend.cap_usd,
            "reserved_usd": _opt_float(obs.budget.reserved_usd),
            "in_doubt_usd": _opt_float(obs.budget.in_doubt_usd),
            "tokens_total": tokens_total,
            "budget_burn_pct": proj.spend.burn_pct,
        }
        for alias, target in _FIELD_ALIASES.items():
            fields[alias] = fields[target]
        return _NormalizedObs(
            proj.run_id,
            raw_state,
            proj.state.is_terminal,
            raw_state == "paused",
            raw_state == "blocked",
            proj.primary_objective.minimize,
            proj.primary_objective.name,
            proj.primary_objective.accepted_values,
            slots,
            fields,
            proj.spend.certainty,
            proj.primary_objective.measurement_count,
            actor_usage,
            swarm_actors,
            guard_used_usd,
            outputs_count,
            outputs_sig,
            _normalize_tasks_sig(obs.tasks, obs.task_states),
            _normalize_findings_sig(obs.swarm_findings),
            _normalize_eval_progress_sig(obs.evaluation_progress),
            _normalize_scorer_sig(obs.scorer_readiness),
            _normalize_sandboxes_sig(obs.sandboxes, obs.direct_sandboxes),
            _normalize_metric_states_sig(obs.objective_metric_states),
            _pending_panel_closure(obs.raw_status),
        )

    if not isinstance(obs, Mapping) and not (hasattr(obs, "summary") and hasattr(obs, "budget")):
        raise TypeError(f"Expected RunObservation or Mapping, got {type(obs).__name__}")
    summary_obj = _field(obs, "summary") or obs
    budget_obj = _field(obs, "budget") or obs
    temper = _field(obs, "temper")
    raw_st = _field(summary_obj, "state", "pending")
    raw_state = raw_st.value if isinstance(raw_st, StrEnum) else str(raw_st).strip().lower()
    run_id = str(_field(summary_obj, "run_id", ""))
    primary_name, minimize = "score", False
    objectives = _field(obs, "objectives") or ()
    if isinstance(objectives, Sequence) and not isinstance(objectives, (str, bytes)) and objectives:
        obj0 = objectives[0]
        primary_name = str(
            _field(_field(obj0, "metric"), "name")
            or _field(obj0, "sensor_id")
            or _field(obj0, "id")
            or "score"
        )
        minimize = str(_field(obj0, "direction") or "").lower() == "minimize"

    raw_log = _field(obs, "research_log")
    if isinstance(raw_log, Sequence) and not isinstance(raw_log, (str, bytes)):
        scores = tuple(
            sc
            for item in raw_log
            if not is_excluded_accepted_log_status(str(_field(item, "status", "") or ""))
            and (sc := _opt_float(_field(item, "score"))) is not None
        )
        log_count = len(raw_log)
    else:
        raw_scores = _field(obs, "scores") or ()
        scores = (
            tuple(sc for s in raw_scores if (sc := _opt_float(s)) is not None)
            if isinstance(raw_scores, Sequence) and not isinstance(raw_scores, (str, bytes))
            else ()
        )
        log_count = len(scores)

    raw_workers = _field(obs, "workers") or ()
    all_workers = (
        raw_workers
        if (isinstance(raw_workers, Sequence) and not isinstance(raw_workers, (str, bytes)))
        else ()
    )
    workers = tuple(
        w
        for w in all_workers
        if not is_seed_worker_identity(
            str(_field(w, "worker_id", "") or ""), str(_field(w, "role", "") or "")
        )
    )
    w_total = len(workers)
    w_done = sum(
        1
        for w in workers
        if getattr(_field(w, "state", ""), "is_terminal", False) is True
        or str(_field(w, "state", "")).strip().lower() in _TERMINAL_WORKER_STATES
    )
    w_active = sum(1 for w in workers if _is_active_worker_state(_field(w, "state", "")))
    slots = _normalize_slots(
        _field(obs, "live_slots"),
        requires_public_episode_count=bool(_field(obs, "requires_public_episode_count", False)),
    )

    fields = {
        "research": _field(obs, "research", {}),
        "state": raw_state,
        "run_id": run_id,
        "research": _field(obs, "research", {}),
        "workers_active": w_active,
        "workers_done": w_done,
        "workers_total": w_total,
        "live_slots_count": len(slots),
        "experiments_count": log_count,
        "failure_code": str(_field(obs, "failure_code")) if _field(obs, "failure_code") else None,
        "temper.phase": str(_field(temper, "phase")) if temper and _field(temper, "phase") else None,
        "temper.active_lanes": _opt_int(_field(temper, "active_lanes")) if temper else None,
        "temper.settled": _opt_int(_field(temper, "settled")) if temper else None,
        "temper.dispatched": _opt_int(_field(temper, "dispatched")) if temper else None,
    }
    for k in ("dev_score", "seed_score", "heldout_score", "duration_seconds", "rollouts_per_second"):
        fields[k] = _opt_float(_field(obs, k))
    if fields["dev_score"] is None:
        fields["dev_score"] = _opt_float(_field(summary_obj, "best_score"))
    for k in ("rollouts_completed", "active_rollouts", "cache_hits", "event_seq", "epoch"):
        fields[k] = _opt_int(_field(obs, k))
    for k in ("spent_usd", "cap_usd", "reserved_usd", "in_doubt_usd"):
        fields[k] = _opt_float(_field(budget_obj, k))
    actor_usage = _normalize_actor_usage(_field(obs, "actor_usage"))
    swarm_actors = _normalize_actor_usage(_field(obs, "swarm_actors"), tokens_attr="tokens")
    guard_used_usd = _opt_float(_field(budget_obj, "guard_used_usd"))
    outputs_count, outputs_sig = _normalize_outputs_sig(_field(obs, "outputs"))
    fields["tokens_total"] = _fold_actor_usage_tokens(
        _opt_int(_field(budget_obj, "tokens_total")), actor_usage
    )
    settled_spent, cap = fields["spent_usd"], fields["cap_usd"]
    if raw_state in _STOP_RUN_STATES:
        eff_spent = settled_spent
        certainty = SpendCertainty.MEASURED if eff_spent is not None else SpendCertainty.UNAVAILABLE
    else:
        eff_spent, estimated = estimate_run_spend(
            settled_spent, ((slot["slot_tag"], slot["cost_usd"]) for slot in slots)
        )
        if estimated:
            certainty = SpendCertainty.ESTIMATED_LIVE
        elif eff_spent is not None:
            certainty = SpendCertainty.MEASURED
        else:
            certainty = SpendCertainty.UNAVAILABLE
    fields["spent_usd"] = eff_spent
    fields["budget_burn_pct"] = (
        (eff_spent / cap) * 100.0
        if (eff_spent is not None and cap is not None and cap > 0)
        else None
    )
    for alias, target in _FIELD_ALIASES.items():
        fields[alias] = fields[target]
    raw_status = _field(obs, "raw_status")
    if not isinstance(raw_status, Mapping):
        raw_status = obs if isinstance(obs, Mapping) else {}
    return _NormalizedObs(
        run_id,
        raw_state,
        raw_state in _TERMINAL_RUN_STATES,
        raw_state == "paused",
        raw_state == "blocked",
        minimize,
        primary_name,
        scores,
        slots,
        fields,
        certainty,
        len(scores),
        actor_usage,
        swarm_actors,
        guard_used_usd,
        outputs_count,
        outputs_sig,
        _normalize_tasks_sig(_field(obs, "tasks"), _field(obs, "task_states")),
        _normalize_findings_sig(_field(obs, "swarm_findings")),
        _normalize_eval_progress_sig(_field(obs, "evaluation_progress")),
        _normalize_scorer_sig(_field(obs, "scorer_readiness")),
        _normalize_sandboxes_sig(_field(obs, "sandboxes"), _field(obs, "direct_sandboxes")),
        _normalize_metric_states_sig(_field(obs, "objective_metric_states")),
        _pending_panel_closure(raw_status),
    )


def _progress_signature(nobs: _NormalizedObs) -> str:
    """Hash meaningful execution progress independent of raw cursor/heartbeat advances."""
    spent = nobs.fields["spent_usd"]
    guard_used = nobs.guard_used_usd
    reserved = nobs.fields["reserved_usd"]
    payload = {
        "log": nobs.fields["experiments_count"],
        "rollouts": nobs.fields["rollouts_completed"],
        "active_rollouts": nobs.fields["active_rollouts"],
        "slots": [
            [
                s["slot_tag"],
                s["turns"],
                s["total_tokens"],
                s["step"],
                s["public_episodes"],
                s["sandbox_phase"],
                s["last_action"],
            ]
            for s in nobs.live_slots
        ],
        "actor_usage": [[aid, calls, tot, chg] for aid, calls, tot, chg in nobs.actor_usage],
        "swarm_actors": [[aid, calls, tot, chg] for aid, calls, tot, chg in nobs.swarm_actors],
        "workers_active": nobs.fields["workers_active"],
        "workers_done": nobs.fields["workers_done"],
        "tasks": [list(item) for item in nobs.tasks_sig],
        "findings": [list(item) for item in nobs.findings_sig],
        "outputs": nobs.outputs_count,
        "outputs_sig": [list(item) for item in nobs.outputs_sig],
        "evaluation_progress": (
            list(nobs.evaluation_progress_sig) if nobs.evaluation_progress_sig is not None else None
        ),
        "scorer_readiness": [list(item) for item in nobs.scorer_readiness_sig],
        "sandboxes": [list(item) for item in nobs.sandboxes_sig],
        "temper": [
            nobs.fields["temper.phase"],
            nobs.fields["temper.settled"],
            nobs.fields["temper.dispatched"],
        ],
        "spent_usd": round(spent, 6) if spent is not None else None,
        "guard_used_usd": round(guard_used, 6) if guard_used is not None else None,
        "reserved_usd": round(reserved, 6) if reserved is not None else None,
        "tokens_total": nobs.fields["tokens_total"],
        "objective_measurements_count": nobs.objective_measurements_count,
        "objective_metric_states": [list(item) for item in nobs.objective_metric_states_sig],
        "dev_score": nobs.fields["dev_score"],
        "heldout_score": nobs.fields["heldout_score"],
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:16]
