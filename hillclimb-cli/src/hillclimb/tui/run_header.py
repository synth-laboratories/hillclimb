"""Limits and objectives strip shown first in every algorithm panel.

Pure projections over `RunObservation`:
- `parse_limits_progress`: `synth.limits-progress.v1` document -> `LimitProgress` tuple.
- `effective_limits`: merge wire limits with live client measurements (spend, wall, tokens).
- `render_run_header_lines`: progress bars for every bounded limit, then each objective with its
  best value, seed, delta, and target progress.

SynthStyle `missing_measurement_is_never_zero`: unmeasured usage renders as `—`, never `0`.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from typing import Any

from rich.text import Text

from ..domain.run_projection import (
    SpendCertainty,
    project_clock,
)
from ..domain.run_projection import (
    project_effective_spend as _project_domain_spend,
)
from ..launcher import ALGORITHMS
from ..spend_authority import (
    format_spend_authority_detail,
    project_effective_spend,
)
from ..synth_v1_extractors import extract_wire_pause_reason
from ..tui_model import (
    ConnectionState,
    LimitDimension,
    LimitProgress,
    RunLifecycleState,
    RunObservation,
    format_optional_duration,
    format_usd_measured,
)
from .run_header_objectives import (
    _LABEL_W,
    OBJECTIVE_CONTEXT_MAX_CHARS,
    _bar,
    _fraction,
    _pack_cells,
    format_ar_phase,
    format_drain_status,
    format_gateway_objective_score,
    format_reported_rollout_scores,
    is_non_scoring_objective,
    metric_sparkline,
    missing_objective_label,
    objective_baseline_label,
    objective_score_history,
    render_objective_lines,
)

__all__ = [
    "OBJECTIVE_CONTEXT_MAX_CHARS",
    "_bar",
    "_fraction",
    "effective_limits",
    "extract_pause_reason",
    "format_ar_phase",
    "format_drain_status",
    "format_gateway_objective_score",
    "format_reported_rollout_scores",
    "format_run_spend",
    "is_non_scoring_objective",
    "live_wall_seconds",
    "metric_sparkline",
    "missing_objective_label",
    "objective_baseline_label",
    "objective_score_history",
    "observation_age_seconds",
    "observation_status_note",
    "parse_limits_progress",
    "project_effective_spend",
    "render_objective_lines",
    "render_run_header_lines",
    "run_closure_warnings",
]

_COMPACT_BAR_CELLS = 12
_ALGORITHM_NAMES = {
    name: entry["name"] for entry in ALGORITHMS for name in (entry["id"], *entry["aliases"])
}

_WIRE_DIMENSIONS: Mapping[str, tuple[LimitDimension, float]] = {
    "spend_micros": (LimitDimension.SPEND, 1_000_000.0),
    "maximum_charge": (LimitDimension.SPEND, 1_000_000.0),
    "wall_time_seconds": (LimitDimension.WALL_TIME, 1.0),
    "execution_ms": (LimitDimension.WALL_TIME, 1_000.0),
    "steps": (LimitDimension.STEPS, 1.0),
    "maximum_tokens": (LimitDimension.TOKENS, 1.0),
    "tokens": (LimitDimension.TOKENS, 1.0),
    "evaluations": (LimitDimension.EVALUATIONS, 1.0),
    "maximum_evaluations": (LimitDimension.EVALUATIONS, 1.0),
}

_ORDER = (
    LimitDimension.SPEND,
    LimitDimension.WALL_TIME,
    LimitDimension.STEPS,
    LimitDimension.TOKENS,
    LimitDimension.EVALUATIONS,
)


def _finite(raw: Any) -> float | None:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    val = float(raw)
    return val if math.isfinite(val) else None


def parse_limits_progress(doc: Mapping[str, Any] | None) -> tuple[LimitProgress, ...]:
    """Parse run-scoped dimensions from a `synth.limits-progress.v1` document."""
    if not isinstance(doc, Mapping):
        return ()
    found: dict[LimitDimension, LimitProgress] = {}
    pause = doc.get("pause")
    trigger = pause.get("limit") if isinstance(pause, Mapping) else None
    for bucket in (doc.get("primary"), doc.get("secondary")):
        if not isinstance(bucket, list):
            continue
        for dim in bucket:
            if not isinstance(dim, Mapping):
                continue
            mapped = _WIRE_DIMENSIONS.get(str(dim.get("dimension") or "").strip())
            if mapped is None or str(dim.get("scope") or "run") not in {"", "run"}:
                continue
            kind, scale = mapped
            if kind is LimitDimension.SPEND and str(dim.get("unit") or "").lower() == "usd":
                scale = 1.0
            if kind in found:
                continue
            raw_state = dim.get("state") if dim.get("state") is not None else dim.get("status")
            state = str(raw_state or "ok").strip().lower() or "ok"
            if dim.get("reached") is True and state not in {"reached", "unavailable"} or state == "exhausted":
                state = "reached"
            raw_cap = dim.get("effective_cap") if dim.get("effective_cap") is not None else dim.get("cap")
            cap = _finite(raw_cap)
            used = None if state == "unavailable" else _finite(dim.get("used"))
            if (used is not None and kind is LimitDimension.WALL_TIME
                    and isinstance(trigger, Mapping) and trigger.get("dimension") == "execution_ms"
                    and dim.get("dimension") == "execution_ms"):
                cutoff = _finite(trigger.get("used"))
                if cutoff is not None and cutoff >= 0:
                    used = cutoff
            found[kind] = LimitProgress(
                dimension=kind,
                used=used / scale if used is not None else None,
                cap=cap / scale if cap is not None and cap > 0 else None,
                state=state,
            )
    return tuple(found[k] for k in _ORDER if k in found)


_LIMIT_PAUSE_LABELS: Mapping[LimitDimension, str] = {
    LimitDimension.WALL_TIME: "wall_time limit reached",
    LimitDimension.SPEND: "spend limit reached",
    LimitDimension.TOKENS: "tokens limit reached",
    LimitDimension.STEPS: "steps limit reached",
    LimitDimension.EVALUATIONS: "evaluations limit reached",
}


def extract_pause_reason(obs: RunObservation) -> str | None:
    """Extract an explicit pause or reached-limit reason when a run is paused."""
    if obs.summary.state is not RunLifecycleState.PAUSED:
        return None
    if obs.summary.pause_reason and obs.summary.pause_reason.strip():
        return obs.summary.pause_reason.strip()
    raw = obs.raw_status if isinstance(obs.raw_status, Mapping) else {}
    metadata = raw.get("metadata") if isinstance(raw.get("metadata"), Mapping) else {}
    wire_reason = extract_wire_pause_reason(
        raw.get("pause"),
        raw_pause_reason=raw.get("pause_reason") or metadata.get("pause_reason"),
    )
    if wire_reason is not None:
        return wire_reason
    if obs.summary.stop_reason and obs.summary.stop_reason.strip():
        code = obs.summary.stop_reason.strip()
        return "wall_time limit reached" if code == "wall_time_seconds_max" else code
    for lim in obs.limits:
        if lim.state in {"reached", "exhausted"} or (
            lim.cap is not None and lim.used is not None and lim.cap > 0 and lim.used >= lim.cap
        ):
            return _LIMIT_PAUSE_LABELS.get(lim.dimension, f"{lim.dimension.value} limit reached")
    if obs.failure_detail and obs.failure_detail.strip():
        return obs.failure_detail.strip()
    if obs.failure_code and obs.failure_code.strip():
        return obs.failure_code.strip()
    return None


def live_wall_seconds(obs: RunObservation, now_epoch_s: float) -> float | None:
    return project_clock(obs, now_epoch_s=now_epoch_s).wall_seconds


def observation_age_seconds(obs: RunObservation, now_epoch_s: float) -> float | None:
    confirmed_at = obs.confirmed_at_epoch_s or obs.observed_at_epoch_s
    return None if confirmed_at is None else max(0.0, now_epoch_s - confirmed_at)


def _is_terminal_accounting_final(obs: RunObservation) -> bool:
    return obs.summary.state.is_terminal and project_effective_spend(obs).charge_final


def observation_status_note(obs: RunObservation, *, now_epoch_s: float | None = None) -> str | None:
    if obs.connection_state is not ConnectionState.CONNECTED:
        age = observation_age_seconds(obs, now_epoch_s if now_epoch_s is not None else time.time())
        label = "age unavailable" if age is None else f"{format_optional_duration(age)} old"
        cursor = obs.event_seq if not obs.unfenced_poll or obs.event_seq else "unavailable"
        return f"Cached · cursor {cursor} · {label}"
    if obs.connection_detail and obs.connection_detail.startswith("Polling ·"):
        if obs.connection_detail == "Polling · unfenced observation" and _is_terminal_accounting_final(obs):
            return None
        return obs.connection_detail
    return None


def effective_limits(obs: RunObservation, *, now_epoch_s: float | None = None) -> tuple[LimitProgress, ...]:
    """Merge wire limits with the client's freshest measurements for spend, wall time, tokens."""
    now = now_epoch_s if now_epoch_s is not None else time.time()
    by_dim: dict[LimitDimension, LimitProgress] = {lim.dimension: lim for lim in obs.limits}

    spend = _effective_spend(obs, by_dim.get(LimitDimension.SPEND))
    if spend.cap is not None or spend.used is not None:
        by_dim[LimitDimension.SPEND] = spend

    wall = by_dim.get(LimitDimension.WALL_TIME)
    live_wall = live_wall_seconds(obs, now)
    if wall is not None or live_wall is not None:
        by_dim[LimitDimension.WALL_TIME] = LimitProgress(
            LimitDimension.WALL_TIME,
            used=live_wall if live_wall is not None else (wall.used if wall else None),
            cap=wall.cap if wall else None,
            state=wall.state if wall else "ok",
        )

    tokens = by_dim.get(LimitDimension.TOKENS)
    if tokens is not None and obs.budget.tokens_total is not None:
        by_dim[LimitDimension.TOKENS] = LimitProgress(
            LimitDimension.TOKENS, used=float(obs.budget.tokens_total), cap=tokens.cap, state=tokens.state
        )
    return tuple(by_dim[k] for k in _ORDER if k in by_dim)


def _effective_spend(obs: RunObservation, recorded: LimitProgress | None) -> LimitProgress:
    spend_limit = project_effective_spend(obs, recorded).limit
    domain_spend = _project_domain_spend(obs)
    if domain_spend.certainty is SpendCertainty.MEASURED:
        used = domain_spend.amount_usd if domain_spend.amount_usd is not None else spend_limit.used
        cap = spend_limit.cap if spend_limit.cap is not None else domain_spend.cap_usd
        state = spend_limit.state
        if state in {"lower_bound", "estimated"} or (state == "unavailable" and used is not None):
            reached = used is not None and cap is not None and cap > 0 and used >= cap
            state = "reached" if reached else "measured"
        if (spend_limit.used is None and used is not None) or cap != spend_limit.cap or state != spend_limit.state:
            return LimitProgress(LimitDimension.SPEND, used=used, cap=cap, state=state)
    elif (
        domain_spend.certainty is SpendCertainty.LOWER_BOUND
        and spend_limit.used is not None
        and spend_limit.state != "lower_bound"
        and obs.summary.state.is_terminal
    ):
        return LimitProgress(
            LimitDimension.SPEND,
            used=spend_limit.used,
            cap=spend_limit.cap,
            state="lower_bound",
        )
    return spend_limit


def _format_spend(lim: LimitProgress) -> str:
    if lim.used is None:
        return "—"
    if lim.state == "lower_bound" and lim.used > 0:
        if lim.used < 0.01:
            return f"≥{format_usd_measured(lim.used)}"
        whole, _, cents = f"{lim.used:,.6f}".partition(".")
        return f"≥${whole}.{cents.rstrip('0').ljust(2, '0')}"
    prefix = {"estimated": "~", "lower_bound": "≥"}.get(lim.state, "")
    return f"{prefix}{format_usd_measured(lim.used)}"


def format_run_spend(obs: RunObservation) -> str:
    recorded = next((lim for lim in obs.limits if lim.dimension is LimitDimension.SPEND), None)
    return _format_spend(_effective_spend(obs, recorded))


def run_closure_warnings(obs: RunObservation) -> tuple[str, ...]:
    if obs.summary.state is RunLifecycleState.PAUSED:
        flags = (
            ("accounting_final", "Accounting unconfirmed"),
            ("cleanup_complete", "Cleanup unconfirmed"),
        )
    elif obs.summary.state.is_terminal or obs.summary.state is RunLifecycleState.IN_DOUBT:
        flags = (
            ("execution_closed", "Execution unconfirmed"),
            ("accounting_final", "Accounting unconfirmed"),
            ("cleanup_complete", "Cleanup unconfirmed"),
        )
    else:
        return ()
    return tuple(label for flag, label in flags if obs.raw_status.get(flag) is False)


def _fmt_count(val: float | None) -> str:
    if val is None:
        return "—"
    if val >= 1_000_000:
        return f"{val / 1_000_000:.1f}M"
    if val >= 10_000:
        return f"{val / 1_000:.0f}k"
    return f"{int(val)}"


def _fmt_limit_values(lim: LimitProgress) -> str:
    if lim.dimension is LimitDimension.SPEND:
        return f"{_format_spend(lim)} / {format_usd_measured(lim.cap)}"
    if lim.dimension is LimitDimension.WALL_TIME:
        return f"{format_optional_duration(lim.used)} / {format_optional_duration(lim.cap)}"
    return f"{_fmt_count(lim.used)} / {_fmt_count(lim.cap)}"


_LIMIT_LABELS: Mapping[LimitDimension, str] = {
    LimitDimension.SPEND: "Spend",
    LimitDimension.WALL_TIME: "Wall",
    LimitDimension.STEPS: "Steps",
    LimitDimension.TOKENS: "Tokens",
    LimitDimension.EVALUATIONS: "Evals",
}


def _limit_cell(lim: LimitProgress) -> Text:
    frac = _fraction(lim.used, lim.cap)
    bar, bar_style = _bar(frac)
    is_progress = lim.dimension is LimitDimension.STEPS
    reached = lim.state in {"reached", "exhausted"} or (lim.state != "estimated" and frac is not None and frac >= 1.0)
    if is_progress and frac is not None:
        bar_style = "bold cyan"
    elif lim.state in {"reached", "exhausted"}:
        bar_style = "bold red"
    cell = Text()
    cell.append(f"{_LIMIT_LABELS[lim.dimension]} ", style="dim")
    cell.append(bar, style=bar_style)
    cell.append(f" {_fmt_limit_values(lim)}", style="white" if lim.used is not None else "dim")
    if frac is not None:
        cell.append(f" {frac * 100:.0f}%", style=bar_style)
    if reached:
        cell.append(" DONE" if is_progress else " REACHED", style=bar_style)
    return cell


def _stacked_limit_lines(
    limits: Sequence[LimitProgress], width: int, *, terminal: bool, paused: bool = False
) -> list[Text]:
    lines = [Text("Limits", style="bold cyan")]
    value_width = max((len(_fmt_limit_values(lim)) for lim in limits), default=0)
    for lim in limits:
        label = _LIMIT_LABELS[lim.dimension]
        row = Text(f"  {label:<7}", style="dim")
        values = _fmt_limit_values(lim)
        row.append(values, style="white" if lim.used is not None else "dim")
        frac = _fraction(lim.used, lim.cap)
        reached = lim.state in {"reached", "exhausted"} or (lim.state != "estimated" and frac is not None and frac >= 1.0)
        if reached:
            is_steps = lim.dimension is LimitDimension.STEPS
            status = "done" if is_steps else "limit reached"
            style = "cyan" if is_steps else "bold red"
        else:
            _, style = _bar(frac)
            status = f"{frac:.0%}" if frac is not None else ""
        if status:
            padding = " " * (value_width - len(values) + 2)
            if frac is not None and row.cell_len + len(padding) + _COMPACT_BAR_CELLS + 2 + len(status) <= width:
                filled = max(int(frac > 0), round(min(1.0, frac) * _COMPACT_BAR_CELLS))
                row.append(padding)
                row.append("█" * filled, style=style)
                row.append("░" * (_COMPACT_BAR_CELLS - filled), style=style)
                padding = "  "
            if row.cell_len + len(status) + 2 <= width:
                if row.cell_len + len(padding) + len(status) > width:
                    padding = "  "
                row.append(padding + status, style=style)
            elif reached:
                lines.append(row)
                row = Text(f"         {status}", style=style)
        if (
            lim.dimension is LimitDimension.WALL_TIME
            and not terminal
            and not paused
            and not reached
            and lim.cap is not None
            and lim.used is not None
        ):
            left = f" · {format_optional_duration(max(0, lim.cap - lim.used))} left"
            if row.cell_len + len(left) <= width:
                row.append(left, style="bold")
        lines.append(row)
    return lines


def render_run_header_lines(
    obs: RunObservation,
    *,
    width: int = 100,
    now_epoch_s: float | None = None,
    stack_limits: bool = False,
    include_objectives: bool = True,
    include_steps: bool = True,
) -> list[Text]:
    """Render `Limits` bars and `Objective` progress rows for the top of a run panel."""
    usable = max(24, width)
    limits = [
        limit for limit in effective_limits(obs, now_epoch_s=now_epoch_s)
        if (limit.cap is not None or limit.used is not None)
        and (include_steps or limit.dimension is not LimitDimension.STEPS)
    ]
    cells = [_limit_cell(lim) for lim in limits]
    if limits and (stack_limits or any(cell.cell_len + _LABEL_W > usable for cell in cells)):
        lines = _stacked_limit_lines(
            limits,
            usable,
            terminal=obs.summary.state.is_terminal,
            paused=obs.summary.state is RunLifecycleState.PAUSED,
        )
    else:
        lines = _pack_cells("Limits", cells, usable, "bold cyan")
    if not lines:
        lines = [Text(f"{'Limits':<{_LABEL_W}}", style="bold cyan") + Text("—", style="dim")]
    if phase := format_ar_phase(obs):
        label = Text(f"{'Phase':<{_LABEL_W}}{phase}", style="cyan")
        label.truncate(usable, overflow="ellipsis")
        lines.insert(0, label)
    spend_proj = project_effective_spend(obs)
    if spend_proj.has_separate_guard_usage and (spend_detail := format_spend_authority_detail(spend_proj)):
        detail_line = Text(f"  {spend_detail}", style="dim")
        detail_line.truncate(usable, overflow="ellipsis")
        lines.append(detail_line)
    for warning in run_closure_warnings(obs):
        lines.append(Text(f"  {warning}", style="yellow"))
    if pause_reason := extract_pause_reason(obs):
        pause_label = "Pausing" if obs.summary.display_state == "pausing" else "Paused"
        pause_line = Text(f"  {pause_label} · {pause_reason}", style="bold yellow")
        pause_line.truncate(usable, overflow="ellipsis")
        lines.append(pause_line)
    if note := observation_status_note(obs, now_epoch_s=now_epoch_s):
        transport = Text(f"  {note}", style="yellow")
        transport.truncate(usable, overflow="ellipsis")
        lines.append(transport)
    if obs.summary.is_draining or (obs.summary.state.is_terminal and obs.summary.drain_receipts is not None):
        message = Text(f"  {format_drain_status(obs.summary)}", style="yellow" if obs.summary.is_draining else "dim")
        message.truncate(usable, overflow="ellipsis")
        lines.append(message)
    if include_objectives:
        lines.extend(render_objective_lines(obs, usable))
    summary = obs.summary
    name = _ALGORITHM_NAMES.get(summary.algorithm_id, summary.algorithm_id)
    from .swarm_panels import swarm_program_label

    program = swarm_program_label(obs)
    if summary.algorithm_version:
        version = f"version {summary.algorithm_version}"
    elif summary.provenance_label:
        version = summary.provenance_label
    elif summary.optimizer_revision:
        version = summary.optimizer_revision
    elif program:
        version = f"program {program}"
    else:
        version = "version unreported"
    identity = Text(f"{'Algorithm':<{_LABEL_W}}", style="bold cyan")
    identity.append(f"{name} · {summary.optimizer_type.value} · {summary.origin.badge.lower()} · {version}")
    identity.truncate(usable, overflow="ellipsis")
    lines.append(identity)
    topology_name = summary.topology_spec_id or summary.execution_topology
    if topology_name:
        topology = Text(f"{'Topology':<{_LABEL_W}}", style="dim")
        topology.append(topology_name)
        topology.truncate(usable, overflow="ellipsis")
        lines.append(topology)
    if summary.optimizer_revision and version != summary.optimizer_revision:
        optimizer = Text(f"Optimizer pin {summary.optimizer_revision}", style="dim")
        optimizer.truncate(usable, overflow="ellipsis")
        lines.append(optimizer)
    return lines
