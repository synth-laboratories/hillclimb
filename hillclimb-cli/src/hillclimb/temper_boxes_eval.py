"""Pure deterministic watcher/panel step evaluation for Temper Boxes.

Split from `temper_boxes.py` to satisfy the SynthStyle <= 800 LOC module ceiling.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from .domain.run_projection import SpendCertainty
from .temper_boxes_normalize import (
    _normalize_obs,
    _NormalizedObs,
    _opt_float,
    _opt_int,
    _progress_signature,
)

if TYPE_CHECKING:
    from .temper_boxes import BoxIntent, BoxPhase, BoxReceipt, TemperBoxState

__all__ = [
    "step_temper_box",
    "temper_box_sample",
]

_SPARK_BLOCKS = "▁▂▃▄▅▆▇█"
_ORDERING_OPS: frozenset[str] = frozenset({"gt", "gte", "lt", "lte"})
_DEFAULT_CARD_FIELDS: tuple[dict[str, str], ...] = (
    {"label": "State", "field": "summary.state"},
    {"label": "Best", "field": "dev_score"},
    {"label": "Spent", "field": "budget.spent_usd"},
    {"label": "Duration", "field": "duration_seconds"},
)
_STALL_CURSOR_KEYS: tuple[str, ...] = (
    "last_progress_sig",
    "last_progress_at",
    "last_tokens_total",
    "last_spent_usd",
    "last_tokens_delta",
    "last_spent_delta_usd",
)


def _eval_predicate(observed: Any, op: str, threshold: Any) -> bool:
    if observed is None:
        return False
    if op in _ORDERING_OPS:
        if (
            isinstance(observed, bool)
            or not isinstance(observed, (int, float))
            or not math.isfinite(float(observed))
        ):
            return False
        o_val, t_val = float(observed), float(threshold)
        return {
            "gt": o_val > t_val,
            "gte": o_val >= t_val,
            "lt": o_val < t_val,
            "lte": o_val <= t_val,
        }[op]
    if op in {"eq", "ne"}:
        return bool(observed == threshold) if op == "eq" else bool(observed != threshold)
    if op == "contains":
        return isinstance(observed, str) and isinstance(threshold, str) and threshold in observed
    return op == "in" and isinstance(threshold, (list, tuple)) and (observed in threshold)


def _render_unicode_sparkline(scores: Sequence[float], *, max_points: int) -> str:
    if not scores:
        return "—"
    if len(scores) == 1:
        return _SPARK_BLOCKS[4]
    sampled = (
        list(scores)
        if len(scores) <= max_points
        else [scores[round(i * ((len(scores) - 1) / float(max_points - 1)))] for i in range(max_points)]
    )
    lo, hi = min(sampled), max(sampled)
    return (
        (_SPARK_BLOCKS[4] * len(sampled))
        if hi - lo <= 1e-12
        else "".join(_SPARK_BLOCKS[min(7, int(((v - lo) / (hi - lo)) * 7))] for v in sampled)
    )


def _format_card_value(field_name: str | None, value: Any) -> str:
    if value is None:
        return "—"
    if field_name and "usd" in field_name and isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"${float(value):.2f}"
    if field_name == "duration_seconds" and isinstance(value, (int, float)) and not isinstance(value, bool):
        secs = float(value)
        return f"{secs:.1f}s" if secs < 60.0 else f"{int(secs) // 60}m {int(secs) % 60:02d}s"
    if isinstance(value, float):
        return f"{value:.4f}"
    return f"{value:,}" if (isinstance(value, int) and not isinstance(value, bool)) else str(value)


def _build_intents(
    box: TemperBoxState,
    *,
    run_id: str | None,
    output: Mapping[str, Any],
    summary: str,
    severity: str,
    next_fire_count: int,
) -> tuple[BoxIntent, ...]:
    from .temper_boxes import NotifyUserIntent, RenderPanelIntent, WakeAgentIntent

    lines = tuple(str(x) for x in output.get("lines", (summary,)))
    out: list[BoxIntent] = []
    for act in box.actions:
        if act == "notify_user":
            out.append(
                NotifyUserIntent(box.box_id, run_id, box.template, box.title, summary, severity, dict(output))
            )
        elif act == "wake_agent":
            assert box.max_fires is not None
            out.append(
                WakeAgentIntent(
                    box.box_id,
                    run_id,
                    box.template,
                    box.title,
                    box.owner_kind,
                    box.owner_id,
                    f"[TemperBox:{box.template}] {box.title}: {summary}",
                    next_fire_count,
                    box.max_fires,
                    dict(output),
                )
            )
        elif act == "render_panel":
            out.append(RenderPanelIntent(box.box_id, run_id, box.template, box.title, lines, dict(output)))
    return tuple(out)


def _intent_to_dict(intent: BoxIntent) -> dict[str, Any]:
    from .temper_boxes import _to_wire_dict

    doc = _to_wire_dict(intent)
    doc.pop("payload", None)
    doc.pop("run_id", None)
    return doc


def _evaluate_panel(box: TemperBoxState, nobs: _NormalizedObs) -> dict[str, Any]:
    tpl, params = box.template, box.params
    dev_score, seed_score = nobs.fields["dev_score"], nobs.fields["seed_score"]
    spent, cap, tokens = nobs.fields["spent_usd"], nobs.fields["cap_usd"], nobs.fields["tokens_total"]

    if tpl == "metric_sparkline":
        metric = str(params.get("metric") or nobs.primary_metric_name or "score")
        scores = list(nobs.scores)
        if not scores:
            scores = (
                [s["public_score"] for s in nobs.live_slots if s["public_score"] is not None]
                if metric == "public_score"
                else [seed_score, dev_score]
                if (seed_score is not None and dev_score is not None)
                else [dev_score]
                if dev_score is not None
                else []
            )
        spark = _render_unicode_sparkline(scores, max_points=int(params.get("max_points", 24)))
        best_val = (min(scores) if nobs.minimize_primary else max(scores)) if scores else dev_score
        latest_val = scores[-1] if scores else dev_score
        best_txt = f"{best_val:.4f}" if best_val is not None else "—"
        latest_txt = f"{latest_val:.4f}" if latest_val is not None else "—"
        line = f"{metric}  {spark}  best={best_txt}  latest={latest_txt}  n={len(scores)}"
        return {
            "template": tpl,
            "metric": metric,
            "sparkline": spark,
            "best": best_val,
            "latest": latest_val,
            "count": len(scores),
            "lines": [line],
            "summary": line,
        }

    if tpl == "slot_telemetry":
        rows_out = [dict(s) for s in nobs.live_slots[: int(params.get("max_rows", 8))]]
        lines = (
            [f"{'SLOT':<12} {'MODEL':<20} {'TURNS':>5} {'TOKENS':>8} {'CACHE':>6} {'PUBLIC SCORE':<26} {'COST':>7}  ACTION"]
            if rows_out
            else [
                f"No active slots (workers: {nobs.fields['workers_active']} active / {nobs.fields['workers_done']} done)"
            ]
        )
        for s in rows_out:
            tok_s = f"{s['total_tokens']:,}" if s["total_tokens"] is not None else "—"
            hit_s = f"{s['cache_hit_pct']:.0f}%" if s["cache_hit_pct"] is not None else "—"
            sc_s = f"public {s['public_score']:.4f} (unverified)" if s["public_score"] is not None else "—"
            cost_s = f"${s['cost_usd']:.2f}" if s["cost_usd"] is not None else "—"
            lines.append(
                f"{s['slot_tag'][:12]:<12} {(s['model'] or '—')[:20]:<20} {s['turns']:>5} "
                f"{tok_s:>8} {hit_s:>6} {sc_s:<26} {cost_s:>7}  {(s['last_action'] or '—')[:32]}"
            )
        return {
            "template": tpl,
            "slot_count": len(rows_out),
            "slots": rows_out,
            "lines": lines,
            "summary": f"{len(rows_out)} live slots",
        }

    if tpl == "budget_burn":
        bar_width, remaining = int(params.get("bar_width", 20)), None
        burn_pct = (
            round(nobs.fields["budget_burn_pct"], 1)
            if nobs.fields["budget_burn_pct"] is not None
            else None
        )
        spend_prefix = {
            SpendCertainty.ESTIMATED_LIVE: "~",
            SpendCertainty.LOWER_BOUND: "≥",
        }.get(nobs.spend_certainty, "")
        spent_s = f"{spend_prefix}${spent:.2f}" if spent is not None else "—"
        cap_s = f"${cap:.2f}" if cap is not None else "—"
        if spent is not None and cap is not None and cap > 0 and burn_pct is not None:
            remaining = round(max(0.0, cap - spent), 6)
            filled = round(max(0.0, min(1.0, spent / cap)) * bar_width)
            bar = "█" * filled + "░" * (bar_width - filled)
            line1 = f"[{bar}] {burn_pct:5.1f}%  {spent_s} / {cap_s}  (rem ${remaining:.2f})"
        else:
            bar = "░" * bar_width
            line1 = f"[{bar}] —%  {spent_s} / {cap_s}"
        lines = [line1] + ([f"Tokens: {tokens:,}"] if tokens is not None else [])
        return {
            "template": tpl,
            "spent_usd": spent,
            "cap_usd": cap,
            "remaining_usd": remaining,
            "burn_pct": burn_pct,
            "certainty": nobs.spend_certainty.value,
            "tokens_total": tokens,
            "bar": bar,
            "lines": lines,
            "summary": line1,
        }

    entries, lines = [], []
    for item in params.get("fields") or _DEFAULT_CARD_FIELDS:
        label, fname = str(item["label"]), item.get("field")
        val = nobs.fields.get(str(fname)) if fname else item.get("value")
        display = _format_card_value(str(fname) if fname else None, val)
        entries.append({"label": label, "field": fname, "value": val, "display": display})
        lines.append(f"{label:<14} {display}")
    return {"template": tpl, "entries": entries, "lines": lines, "summary": f"{box.title} ({len(entries)} fields)"}


def _fire(
    tpl: str,
    msg: str,
    cursor: dict[str, Any],
    *,
    sev: str = "info",
    phase: BoxPhase | None = None,
    **extra: Any,
) -> tuple[bool, dict[str, Any], dict[str, Any], str, BoxPhase]:
    from .temper_boxes import BoxPhase

    resolved_phase = BoxPhase.ARMED if phase is None else phase
    return True, {"template": tpl, "lines": [msg], "summary": msg, **extra}, cursor, sev, resolved_phase


def _champion_score(box: TemperBoxState, obs: _NormalizedObs) -> tuple[float | None, bool]:
    direction = box.params.get("direction")
    minimize = direction == "minimize" if direction is not None else obs.minimize_primary
    score = obs.fields["dev_score"]
    if score is None and obs.scores:
        score = min(obs.scores) if minimize else max(obs.scores)
    return score, minimize


def temper_box_sample(box: TemperBoxState, obs: Any) -> str | None:
    """Summarize the sampled input without changing a box or issuing an action."""
    from .temper_boxes import _TEMPLATES

    if _TEMPLATES[box.template].category == "panel":
        summary = (box.last_output or {}).get("summary")
        return str(summary) if summary else None
    nobs = _normalize_obs(obs)
    if box.template == "champion_watch":
        score, _ = _champion_score(box, nobs)
        return f"Best score {score:.4f}" if score is not None else None
    if box.template == "stall_watchdog":
        if nobs.is_paused or nobs.is_blocked or nobs.is_terminal:
            return f"Run {nobs.state}"
        seq = nobs.fields["event_seq"]
        threshold = float(box.params.get("stall_seconds", 120.0))
        parts: list[str] = []
        if seq is not None and seq > 0:
            parts.append(f"Event #{seq}")
        else:
            w_active, w_done = nobs.fields["workers_active"], nobs.fields["workers_done"]
            if w_active or w_done:
                parts.append(f"{w_active} active / {w_done} done")
        cur_tok = nobs.fields["tokens_total"]
        if cur_tok is not None:
            tok_delta = _opt_int(box.state_cursor.get("last_tokens_delta"))
            if tok_delta is not None and tok_delta > 0:
                parts.append(f"{cur_tok:,} tok (+{tok_delta:,})")
            else:
                parts.append(f"{cur_tok:,} tok")
        cur_spent = nobs.fields["spent_usd"]
        if cur_spent is not None:
            spend_delta = _opt_float(box.state_cursor.get("last_spent_delta_usd"))
            if spend_delta is not None and spend_delta > 0:
                parts.append(f"${float(cur_spent):.2f} (+${spend_delta:.2f})")
            else:
                parts.append(f"${float(cur_spent):.2f}")
        if not (seq is not None and seq > 0):
            if nobs.fields["dev_score"] is not None:
                parts.append(f"best {float(nobs.fields['dev_score']):.4f}")
            elif nobs.objective_measurements_count > 0:
                parts.append(f"{nobs.objective_measurements_count} measurements")
        if parts:
            return f"{' · '.join(parts)} · {threshold:g}s stall threshold"
        return f"Watching · {threshold:g}s stall threshold"
    if box.template == "budget_guard":
        spend, estimated = _budget_guard_spend(nobs)
        cap = nobs.fields["cap_usd"]
        if spend is None:
            return None
        prefix = "~" if estimated else ("≥" if nobs.spend_certainty is SpendCertainty.LOWER_BOUND else "")
        amount = f"{prefix}${spend:.2f}"
        return f"{amount} of ${cap:.2f}" if cap is not None else f"{amount} spent"
    if box.template == "plateau_watch":
        window = box.params.get("window", 5)
        scored = len(nobs.scores)
        if scored < window:
            return f"{scored} scored · {window} needed"
        return f"Latest score {nobs.scores[-1]:.4f} · {window}-score window"
    if box.template == "completion_wake":
        return f"Run {nobs.state}"
    field = str(box.params["field"])
    label = field.rpartition(".")[2].replace("_", " ").capitalize()
    value = nobs.fields.get(field)
    if value is None:
        return None
    threshold = _format_card_value(field, box.params["value"])
    operator = str(box.params["op"])
    operator = {"eq": "=", "ne": "≠", "gte": "≥", "lte": "≤", "gt": ">", "lt": "<"}.get(operator, operator)
    return f"{label} {_format_card_value(field, value)} · target {operator} {threshold}"


def _budget_guard_spend(obs: _NormalizedObs) -> tuple[float | None, bool]:
    return obs.fields["spent_usd"], obs.spend_certainty is SpendCertainty.ESTIMATED_LIVE


def _clear_stall_cursor(cursor: dict[str, Any]) -> dict[str, Any]:
    for k in _STALL_CURSOR_KEYS:
        cursor.pop(k, None)
    return cursor


def _update_stall_progress_cursor(
    cursor: dict[str, Any],
    nobs: _NormalizedObs,
    sig: str,
    now_epoch_s: float,
) -> dict[str, Any]:
    prev_tok = _opt_int(cursor.get("last_tokens_total"))
    cur_tok = nobs.fields["tokens_total"]
    prev_spent = _opt_float(cursor.get("last_spent_usd"))
    cur_spent = nobs.fields["spent_usd"]
    if cur_tok is not None and prev_tok is not None:
        cursor["last_tokens_delta"] = max(0, cur_tok - prev_tok)
    else:
        cursor.pop("last_tokens_delta", None)
    if cur_spent is not None and prev_spent is not None:
        cursor["last_spent_delta_usd"] = round(max(0.0, float(cur_spent) - prev_spent), 6)
    else:
        cursor.pop("last_spent_delta_usd", None)
    if cur_tok is not None:
        cursor["last_tokens_total"] = cur_tok
    if cur_spent is not None:
        cursor["last_spent_usd"] = round(float(cur_spent), 6)
    cursor["last_progress_sig"] = sig
    cursor["last_progress_at"] = now_epoch_s
    return cursor


def _evaluate_watcher(
    box: TemperBoxState, nobs: _NormalizedObs, *, now_epoch_s: float
) -> tuple[bool, dict[str, Any], dict[str, Any], str, BoxPhase]:
    from .temper_boxes import BoxPhase

    tpl, params, cursor = box.template, box.params, dict(box.state_cursor)
    dev_score, cap = nobs.fields["dev_score"], nobs.fields["cap_usd"]

    if tpl == "stall_watchdog":
        stall_s = float(params.get("stall_seconds", 120.0))
        if nobs.is_terminal or nobs.is_paused or nobs.is_blocked:
            _clear_stall_cursor(cursor)
            return False, {}, cursor, "info", BoxPhase.ARMED
        sig = _progress_signature(nobs)
        if cursor.get("last_progress_sig") != sig or cursor.get("last_progress_at") is None:
            _update_stall_progress_cursor(cursor, nobs, sig, now_epoch_s)
            return False, {}, cursor, "info", BoxPhase.ARMED
        stalled = max(0.0, now_epoch_s - float(cursor["last_progress_at"]))
        if stalled >= stall_s:
            prev_tok = _opt_int(cursor.get("last_tokens_total"))
            cur_tok = nobs.fields["tokens_total"]
            prev_spent = _opt_float(cursor.get("last_spent_usd"))
            cur_spent = nobs.fields["spent_usd"]
            tok_delta = max(0, cur_tok - prev_tok) if (cur_tok is not None and prev_tok is not None) else 0
            spend_delta = (
                round(max(0.0, float(cur_spent) - prev_spent), 6)
                if (cur_spent is not None and prev_spent is not None)
                else 0.0
            )
            cursor["last_progress_at"] = now_epoch_s
            cursor["last_tokens_delta"] = 0
            cursor["last_spent_delta_usd"] = 0.0
            if cur_tok is not None:
                cursor["last_tokens_total"] = cur_tok
            if cur_spent is not None:
                cursor["last_spent_usd"] = round(float(cur_spent), 6)
            seq_val = nobs.fields["event_seq"]
            details = [f"threshold {stall_s:.0f}s"]
            if seq_val is not None:
                details.append(f"Event #{seq_val}")
            if cur_tok is not None:
                details.append(f"tokens={cur_tok:,} (+{tok_delta:,})")
            if cur_spent is not None:
                details.append(f"spend=${float(cur_spent):.2f} (+${spend_delta:.2f})")
            msg = f"Run stalled for {stalled:.0f}s ({', '.join(details)})"
            return _fire(
                tpl,
                msg,
                cursor,
                sev="warning",
                stalled_seconds=round(stalled, 2),
                stall_seconds=stall_s,
                event_seq=seq_val,
                tokens_total=cur_tok,
                tokens_delta=tok_delta,
                spent_usd=cur_spent,
                spend_delta_usd=spend_delta,
            )
        return False, {}, cursor, "info", BoxPhase.ARMED

    if tpl == "champion_watch":
        min_delta = float(params.get("min_delta", 0.0))
        cur_best, minimize = _champion_score(box, nobs)
        if cur_best is None:
            return False, {}, cursor, "info", BoxPhase.ARMED
        prev = cursor.get("last_champion_score")
        if prev is None and params.get("baseline_score") is None:
            cursor["last_champion_score"] = cur_best
            return False, {}, cursor, "info", BoxPhase.ARMED
        prev_f = float(prev if prev is not None else params["baseline_score"])
        gain = (prev_f - cur_best) if minimize else (cur_best - prev_f)
        if gain > 0.0 and gain >= min_delta:
            cursor["last_champion_score"] = cur_best
            delta = cur_best - prev_f
            return _fire(
                tpl,
                f"New champion {cur_best:.4f} (prev {prev_f:.4f}, Δ {delta:+.4f})",
                cursor,
                previous_score=prev_f,
                champion_score=cur_best,
                delta=round(delta, 6),
            )
        return False, {}, cursor, "info", BoxPhase.ARMED

    if tpl == "budget_guard":
        spent, estimated = _budget_guard_spend(nobs)
        if spent is None:
            return False, {}, cursor, "warning", BoxPhase.ARMED
        thr_pct, thr_usd = params.get("threshold_pct"), params.get("threshold_usd")
        burn_pct = ((spent / cap) * 100.0) if (cap is not None and cap > 0) else None
        if (thr_pct is not None and burn_pct is not None and burn_pct >= float(thr_pct)) or (
            thr_usd is not None and spent >= float(thr_usd)
        ):
            title = "Estimated budget threshold reached" if estimated else "Budget threshold reached"
            cap_str = f"${cap:.2f}" if cap is not None else "—"
            pct_str = f"{burn_pct:.1f}%" if burn_pct is not None else "—"
            msg = f"{title}: ${spent:.2f} / {cap_str} ({pct_str})"
            return _fire(
                tpl,
                msg,
                cursor,
                sev="warning",
                spent_usd=spent,
                estimated=estimated,
                cap_usd=cap,
                burn_pct=round(burn_pct, 2) if burn_pct is not None else None,
                threshold_pct=thr_pct,
                threshold_usd=thr_usd,
            )
        return False, {}, cursor, "warning", BoxPhase.ARMED

    if tpl == "plateau_watch":
        window, min_imp, direction = (
            int(params.get("window", 5)),
            float(params.get("min_improvement", 0.005)),
            params.get("direction"),
        )
        minimize = (direction == "minimize") if direction is not None else nobs.minimize_primary
        scores = nobs.scores
        if len(scores) < window or (
            cursor.get("last_fired_score_count") is not None
            and len(scores) <= int(cursor["last_fired_score_count"])
        ):
            return False, {}, cursor, "warning", BoxPhase.ARMED
        tail, prior = scores[-window:], scores[:-window]
        improvement = (
            ((min(prior) - min(tail)) if minimize else (max(tail) - max(prior)))
            if prior
            else (max(tail) - min(tail))
        )
        plateaued = (improvement < min_imp) if (prior or min_imp > 0.0) else (improvement <= 1e-12)
        if plateaued:
            cursor["last_fired_score_count"] = len(scores)
            return _fire(
                tpl,
                f"Plateau over last {window} experiments (improvement {improvement:.4f} < {min_imp:.4f})",
                cursor,
                sev="warning",
                window=window,
                score_count=len(scores),
                tail_scores=list(tail),
                improvement=round(improvement, 6),
                min_improvement=min_imp,
            )
        return False, {}, cursor, "warning", BoxPhase.ARMED

    if tpl == "experiment_review_due":
        research = nobs.fields.get("research")
        if isinstance(research, Mapping):
            trials = research.get("trials") or {}
            for key, experiment in (research.get("experiments") or {}).items():
                if not experiment.get("closed") or params.get("experiment_id", key) != key:
                    continue
                tested = [t for t in trials.values() if t.get("experiment_id") == key]
                if tested and not any(t.get("finding_ids") for t in tested):
                    return _fire(
                        tpl,
                        f"Experiment {key} closed with no finding",
                        cursor,
                        sev="warning",
                        phase=BoxPhase.COMPLETED,
                        experiment_id=key,
                        trial_ids=[trial["id"] for trial in tested],
                    )
        return False, {}, cursor, "info", BoxPhase.ARMED

    if tpl == "research_milestone":
        objective_id = params["objective_id"]
        research = nobs.fields.get("research")
        milestones = research.get("milestones") if isinstance(research, Mapping) else None
        point = milestones.get(objective_id) if isinstance(milestones, Mapping) else None
        if isinstance(point, Mapping) and point.get("authority") == "evaluator":
            return _fire(
                tpl,
                f"Research objective {objective_id} reached its target",
                cursor,
                phase=BoxPhase.COMPLETED,
                objective_id=objective_id,
                evidence=dict(point),
            )
        return False, {}, cursor, "info", BoxPhase.ARMED

    if tpl == "completion_wake":
        states = {
            str(s).lower()
            for s in params.get("states", ("completed", "failed", "cancelled", "partial", "in_doubt"))
        }
        if (box.run_id is None or nobs.run_id == box.run_id) and nobs.state in states:
            msg = f"Run {nobs.run_id or box.run_id or ''} entered terminal state {nobs.state}".strip()
            return _fire(
                tpl,
                msg,
                cursor,
                phase=BoxPhase.COMPLETED,
                run_state=nobs.state,
                best_score=dev_score,
                spent_usd=nobs.fields["spent_usd"],
            )
        return False, {}, cursor, "info", BoxPhase.ARMED

    fname, op, thr = str(params["field"]), str(params["op"]), params["value"]
    obs_val = nobs.fields.get(fname)
    if _eval_predicate(obs_val, op, thr):
        return _fire(
            tpl,
            f"Predicate matched: {fname} ({obs_val!r}) {op} {thr!r}",
            cursor,
            field=fname,
            op=op,
            threshold=thr,
            observed=obs_val,
        )
    return False, {}, cursor, "info", BoxPhase.ARMED


def step_temper_box(
    box: TemperBoxState, obs: Any, *, now_epoch_s: float
) -> tuple[TemperBoxState, tuple[BoxIntent, ...], BoxReceipt | None]:
    """Pure deterministic transition step for one Temper Box over a `RunObservation`."""
    from .temper_boxes import (
        _TEMPLATES,
        FLEET_ROWS_TEMPLATE,
        BoxPhase,
        BoxReceipt,
        RenderPanelIntent,
        _require_finite_number,
    )

    now = _require_finite_number(now_epoch_s, "now_epoch_s")
    # Fleet templates receive the TUI's fleet rows rather than any single run observation.
    if box.template == FLEET_ROWS_TEMPLATE:
        return box, (), None
    if box.phase is BoxPhase.PAUSED or box.phase.is_terminal:
        return box, (), None
    if box.max_fires is not None and box.fire_count >= box.max_fires:
        return replace(box, phase=BoxPhase.EXHAUSTED), (), None

    panel = _TEMPLATES[box.template].category == "panel"
    unavailable = panel and obs is None
    nobs = _normalize_obs(
        {"run_id": box.run_id or "", "state": "unavailable"} if unavailable else obs,
        now_epoch_s=now,
    )
    # Stop ordinary watchers when the watched run stops. Completion-style watchers are
    # exempt: their job is to fire and self-complete on the same signal.
    watched_run_id = box.run_id or nobs.run_id
    if (
        not panel
        and watched_run_id
        and nobs.run_id == watched_run_id
        and nobs.is_stopped
        and box.template not in {"completion_wake", "research_milestone", "experiment_review_due"}
    ):
        return replace(box, phase=BoxPhase.PAUSED), (), None
    before_phase, working_box = box.phase, box
    render_only = panel and (nobs.is_stopped or unavailable)
    if box.phase is BoxPhase.COOLDOWN:
        if not render_only and box.last_fired_at is not None and now < box.last_fired_at + float(box.cooldown_seconds):
            if box.template == "stall_watchdog":
                if nobs.is_paused or nobs.is_blocked:
                    cleared = _clear_stall_cursor(dict(box.state_cursor))
                    if cleared != dict(box.state_cursor):
                        return replace(box, state_cursor=cleared), (), None
                elif not nobs.is_terminal:
                    sig = _progress_signature(nobs)
                    if box.state_cursor.get("last_progress_sig") != sig:
                        next_cursor = _update_stall_progress_cursor(
                            dict(box.state_cursor), nobs, sig, now
                        )
                        return replace(box, state_cursor=next_cursor), (), None
            return box, (), None
        working_box = replace(box, phase=BoxPhase.ARMED)

    target_run_id = working_box.run_id or (nobs.run_id or None)
    if panel:
        output = _evaluate_panel(working_box, nobs)
        final = nobs.is_terminal and not nobs.pending_closure
        if unavailable:
            output_status, line = "unavailable", "Observation unavailable"
        elif nobs.is_stopped and not final:
            reasons = ", ".join(nobs.pending_closure) or "execution unconfirmed"
            output_status, line = "provisional", f"{nobs.state}: provisional ({reasons})"
        elif final:
            output_status, line = "final", f"{nobs.state}: final"
        elif nobs.is_paused:
            output_status, line = "paused", "Paused"
        else:
            output_status, line = "", ""
        if output_status:
            output["observation_status"] = output_status
            output["lines"] = [line, *output["lines"]]
        changed = working_box.last_output != output
        next_fire_count = working_box.fire_count + (1 if changed else 0)
        intents = _build_intents(
            working_box,
            run_id=target_run_id,
            output=output,
            summary=str(output["summary"]),
            severity="info",
            next_fire_count=max(1, next_fire_count),
        )
        if render_only:
            intents = tuple(intent for intent in intents if isinstance(intent, RenderPanelIntent))
        if not changed:
            return working_box, intents, None
        if final:
            after_phase = BoxPhase.COMPLETED
        elif working_box.max_fires is not None and next_fire_count >= working_box.max_fires:
            after_phase = BoxPhase.EXHAUSTED
        elif (
            not render_only
            and working_box.cooldown_seconds > 0
            and ("wake_agent" in working_box.actions or "notify_user" in working_box.actions)
        ):
            after_phase = BoxPhase.COOLDOWN
        else:
            after_phase = BoxPhase.ARMED
        next_cursor = dict(working_box.state_cursor)
    else:
        fired, output, next_cursor, severity, complete_phase = _evaluate_watcher(
            working_box, nobs, now_epoch_s=now
        )
        if not fired:
            next_phase = (
                BoxPhase.ARMED if working_box.phase is BoxPhase.TRIGGERED else working_box.phase
            )
            return (
                (box, (), None)
                if (next_cursor == dict(working_box.state_cursor) and next_phase is box.phase)
                else (replace(working_box, phase=next_phase, state_cursor=next_cursor), (), None)
            )
        next_fire_count = working_box.fire_count + 1
        after_phase = (
            BoxPhase.COMPLETED
            if complete_phase is BoxPhase.COMPLETED
            else (
                BoxPhase.EXHAUSTED
                if (working_box.max_fires is not None and next_fire_count >= working_box.max_fires)
                else (BoxPhase.COOLDOWN if working_box.cooldown_seconds > 0 else BoxPhase.TRIGGERED)
            )
        )
        intents = _build_intents(
            working_box,
            run_id=target_run_id,
            output=output,
            summary=str(output["summary"]),
            severity=severity,
            next_fire_count=next_fire_count,
        )

    receipt_id = (
        "rcpt_"
        + hashlib.sha256(
            f"{working_box.box_id}:{working_box.revision}:{next_fire_count}:{now:.6f}".encode()
        ).hexdigest()[:22]
    )
    next_box = replace(
        working_box,
        phase=after_phase,
        fire_count=next_fire_count,
        last_fired_at=now,
        last_output=output,
        state_cursor=next_cursor,
    )
    receipt = BoxReceipt(
        receipt_id,
        working_box.box_id,
        target_run_id,
        working_box.template,
        working_box.revision,
        before_phase,
        after_phase,
        next_fire_count,
        now,
        tuple(_intent_to_dict(i) for i in intents),
        output,
        str(output["summary"]),
    )
    return next_box, intents, receipt
