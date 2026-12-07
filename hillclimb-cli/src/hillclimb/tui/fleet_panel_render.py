"""Reloadable render code for the built-in Temper fleet panel."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING

from rich.cells import cell_len
from rich.console import Console
from rich.text import Text

from ..domain.run_projection import project_primary_objective
from ..objective_measurements import accepted_objective_series
from ..tui_model import (
    ConnectionState,
    LimitDimension,
    LimitProgress,
    RunOrigin,
    TemperBoxSnapshot,
    format_optional_duration,
    format_usd_measured,
)
from .run_header import effective_limits, format_run_spend

if TYPE_CHECKING:
    from .fleet_panel import FleetPanelCache, _Row

_UNAVAILABLE = "unavailable"
_WRAP_CONSOLE = Console()
_SOURCE_LABELS = {"local_ar": "LOCAL", "cloud_swarms": "CLOUD"}
_STATE_STYLES = {
    "running": "bold cyan",
    "completed": "bold green",
    "partial": "yellow",
    "failed": "bold red",
    "cancelled": "yellow",
    "paused": "yellow",
    "pausing": "yellow",
    "draining": "yellow",
    "in_doubt": "bold yellow",
}


def _duration(value: float | None) -> str:
    if value is None:
        return _UNAVAILABLE
    if value >= 60.0 and value % 60.0 == 0.0 and value < 3600.0:
        return f"{int(value // 60)}m"
    return format_optional_duration(value)


def _progress(used: str, cap: str, limit: LimitProgress) -> str:
    if limit.used is None or limit.cap is None or limit.cap <= 0:
        return f"{used} / {cap}"
    return f"{used} / {cap} ({limit.used / limit.cap:.0%})"


def _money(value: float | None) -> str:
    return format_usd_measured(value) if value is not None else _UNAVAILABLE


def _metric(label: str, value: str) -> Text:
    cell = Text()
    cell.append(f"{label} ", style="dim")
    cell.append(value, style="dim" if value == _UNAVAILABLE else "bold")
    return cell


def collect_fleet_row_fields(row: _Row, now_epoch_s: float) -> dict[str, Text]:
    obs = row.observation
    freshness = row.freshness(now_epoch_s)
    if obs is not None:
        state = ConnectionState.DEGRADED if freshness == "stale" else obs.connection_state
        obs = replace(obs, summary=row.summary, connection_state=state)
    limits = (
        {limit.dimension: limit for limit in effective_limits(obs, now_epoch_s=now_epoch_s)}
        if obs
        else {}
    )
    wall = limits.get(LimitDimension.WALL_TIME, LimitProgress(LimitDimension.WALL_TIME))
    spend = limits.get(LimitDimension.SPEND, LimitProgress(LimitDimension.SPEND))
    elapsed, wall_cap = _duration(wall.used), _duration(wall.cap)
    amount = format_run_spend(obs) if obs is not None and spend.used is not None else _UNAVAILABLE
    spend_cap = _money(spend.cap)
    score = _UNAVAILABLE
    if obs is not None:
        if obs.heldout_score is not None and math.isfinite(obs.heldout_score):
            score = f"{obs.heldout_score:.4f} held-out"
        else:
            best = project_primary_objective(obs).best
            if best is not None:
                score = f"{best:.4f}"
    state = "draining" if row.summary.is_draining else row.summary.display_state
    state_style = _STATE_STYLES.get(state, "dim")
    if row.summary.state.is_terminal and freshness != "final":
        state = f"{state} (provisional)"
        state_style = "yellow"
    run_key = row.summary.qualified_run_id
    source = run_key.source_name
    source_style = "bold magenta" if row.summary.origin is RunOrigin.CLOUD_SWARMS else "bold cyan"
    run = Text()
    run.append(_SOURCE_LABELS.get(source, source), style=source_style)
    run.append(f" {run_key.run_id}")
    freshness_style = "yellow" if freshness in {"stale", "provisional", _UNAVAILABLE} else "dim"
    models = set()
    if obs is not None:
        models.update(slot.model for slot in obs.live_slots if slot.model)
        models.update(
            usage.model
            for usage in obs.budget.uncached_tokens_by_model
            if usage.model and (
                usage.calls or usage.total_tokens or usage.uncached_tokens or usage.cached_tokens
            )
        )
    return {
        "run": run,
        "state": Text(state, style=state_style),
        "elapsed": _metric("Wall", elapsed),
        "wall_cap": _metric("Wall cap", wall_cap),
        "wall_progress": _metric("Wall", _progress(elapsed, wall_cap, wall)),
        "spend": _metric("Spend", amount),
        "spend_cap": _metric("Spend cap", spend_cap),
        "spend_progress": _metric("Spend", _progress(amount, spend_cap, spend)),
        "score": _metric("Score", score),
        "models": _metric("Models", ", ".join(sorted(models)) if models else _UNAVAILABLE),
        "freshness": Text(freshness, style=freshness_style),
    }


def _wrap_cells(cells: list[Text], *, separator: str, width: int) -> list[Text]:
    # Keep progress and score intact when a field fits on a fresh line.
    lines: list[Text] = []
    current = Text()
    for cell in cells:
        if current and current.cell_len + cell_len(separator) + cell.cell_len <= width:
            current.append(separator, style="dim")
            current.append_text(cell)
            continue
        if current:
            lines.append(current)
        if cell.cell_len <= width:
            current = cell.copy()
        else:
            lines.extend(cell.wrap(_WRAP_CONSOLE, width=width, overflow="fold"))
            current = Text()
    if current:
        lines.append(current)
    return lines


def _score_aggregates(rows: tuple[_Row, ...], now_epoch_s: float) -> list[Text]:
    groups: dict[str, list[float]] = {"AR-SINGLE": [], "AR-SWARM": []}
    for row in rows:
        if row.summary.origin is not RunOrigin.LOCAL_AR_BRIDGE or row.observation is None:
            continue
        if row.freshness(now_epoch_s) not in {"current", "final"}:
            continue
        if dict(row.observation.task_labels).get("benchmark_preset") not in {"ar-single-classic", "ar-swarm-classic"}:
            continue
        algorithm = row.summary.algorithm_id.lower()
        group = ("AR-SINGLE" if algorithm in {"autoresearch", "ar-single"} else
                 "AR-SWARM" if algorithm in {"autoresearch-swarms", "ar-swarm"} else None)
        if group is None:
            continue
        objective = project_primary_objective(row.observation)
        if objective.objective_id != "reward" or objective.minimize:
            continue
        points = accepted_objective_series(row.observation.objective_measurements, "reward")
        scores = [point.value for point in points if point.split == "verification" and math.isfinite(point.value)]
        if scores:
            groups[group].append(max(scores))
    lines = [Text("Craftax verified reward · local runs", style="bold cyan")]
    for label, scores in groups.items():
        detail = (f"mean {sum(scores) / len(scores):.4f} · max {max(scores):.4f} · n={len(scores)}"
                  if scores else "no scores · n=0")
        lines.append(Text(f"{label}  {detail}"))
    return lines


def render_fleet_panel(
    cache: FleetPanelCache,
    definition: TemperBoxSnapshot | None,
    *,
    width: int,
    now_epoch_s: float,
    definition_unavailable: bool = False,
) -> list[Text]:
    if definition_unavailable:
        return [Text("Temper fleet definition unavailable", style="yellow")]
    if definition is None:
        return [Text("No Temper fleet panel", style="dim")]
    width = max(1, width)
    if definition.phase in {"paused", "disabled"}:
        return []
    lines: list[Text] = []
    params = definition.params
    if cache.history_truncated:
        lines.append(Text("Fleet history incomplete", style="yellow"))
    rows = cache._selected(params["selection"])
    if not rows:
        empty = "Fleet sources unavailable" if cache.discovery_unavailable else "No matching runs"
        return [*lines, Text(empty, style="dim")]
    for line in _score_aggregates(rows, now_epoch_s):
        lines.extend(line.wrap(_WRAP_CONSOLE, width=width, overflow="fold"))
    lines.append(Text(""))
    columns = params["columns"]
    compact = params["layout"] == "compact"
    group_metrics = not compact and columns[:2] == ["run", "state"]
    for row in rows:
        fields = collect_fleet_row_fields(row, now_epoch_s)
        cells = [
            fields[column] if column in fields else _metric(column, _UNAVAILABLE)
            for column in columns
        ]
        if (
            row.freshness(now_epoch_s) in {"loading", "stale", _UNAVAILABLE}
            and "freshness" not in columns
        ):
            cells.append(fields["freshness"])
        if group_metrics:
            indent = "  " if width > 2 else ""
            lines.extend(_wrap_cells(cells[:2], separator=" · ", width=width))
            for detail in _wrap_cells(cells[2:], separator="  ", width=width - len(indent)):
                lines.append(Text(indent).append_text(detail))
        else:
            lines.extend(_wrap_cells(cells, separator=" · ", width=width))
    return lines
