"""Objective, phase, and sparkline rendering helpers for `tui.run_header`.

Split from `run_header.py` to satisfy the SynthStyle <= 800 LOC module ceiling.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from rich.text import Text

from ..ar_phase import ARPhase
from ..domain.run_projection import project_primary_objective
from ..evaluation_progress import format_evaluation_progress
from ..launcher import OptimizerType
from ..objective_measurements import accepted_objective_series, settled_objective_series
from ..objectives import ObjectiveDeclaration, ObjectiveKind
from ..tui_model import (
    RunObservation,
    RunOrigin,
    RunSummary,
)

__all__ = [
    "OBJECTIVE_CONTEXT_MAX_CHARS",
    "_BAR_CELLS",
    "_LABEL_W",
    "_bar",
    "_fraction",
    "_pack_cells",
    "_primary_best",
    "_target_fraction",
    "format_ar_phase",
    "format_drain_status",
    "format_gateway_objective_score",
    "format_reported_rollout_scores",
    "is_non_scoring_objective",
    "metric_sparkline",
    "missing_objective_label",
    "objective_baseline_label",
    "objective_score_history",
    "render_objective_lines",
]

_BAR_CELLS = 10
_LABEL_W = 10
OBJECTIVE_CONTEXT_MAX_CHARS = 88
_SPARK_BLOCKS = "▁▂▃▄▅▆▇█"


def _fraction(used: float | None, cap: float | None) -> float | None:
    if used is None or cap is None or cap <= 0:
        return None
    return max(0.0, used / cap)


def _bar(frac: float | None) -> tuple[str, str]:
    if frac is None:
        return "▕" + "·" * _BAR_CELLS + "▏", "dim"
    filled = min(_BAR_CELLS, round(min(1.0, frac) * _BAR_CELLS))
    if frac > 0 and filled == 0:
        filled = 1
    style = "green" if frac < 0.7 else ("yellow" if frac < 0.9 else "bold red")
    return "▕" + "█" * filled + "░" * (_BAR_CELLS - filled) + "▏", style


def _pack_cells(label: str, cells: Sequence[Text], width: int, label_style: str) -> list[Text]:
    lines: list[Text] = []
    current = Text(f"{label:<{_LABEL_W}}", style=label_style)
    has_cell = False
    indent = " " * _LABEL_W
    for cell in cells:
        sep = "   " if has_cell else ""
        if has_cell and len(current.plain) + len(sep) + len(cell.plain) > width:
            lines.append(current)
            current = Text(indent)
            sep = ""
        current.append(sep)
        current.append_text(cell)
        has_cell = True
    if has_cell:
        lines.append(current)
    return lines


def metric_sparkline(scores: Sequence[float], *, max_points: int = 24) -> str:
    """Render a compact Unicode sparkline across finite objective values."""
    if not scores:
        return ""
    if len(scores) == 1:
        return "●"
    if len(scores) <= max_points:
        sampled = list(scores)
    else:
        step = (len(scores) - 1) / float(max_points - 1)
        sampled = [scores[round(i * step)] for i in range(max_points)]
    lo, hi = min(sampled), max(sampled)
    span = hi - lo
    if span <= 1e-12:
        return _SPARK_BLOCKS[4] * len(sampled)
    return "".join(
        _SPARK_BLOCKS[min(len(_SPARK_BLOCKS) - 1, int(((val - lo) / span) * (len(_SPARK_BLOCKS) - 1)))]
        for val in sampled
    )


def is_non_scoring_objective(
    objective: ObjectiveDeclaration | None,
    *,
    obs: RunObservation | None = None,
) -> bool:
    """True for objectives without a scalar metric (open-ended OEQ or deliverable-only DEO)."""
    if objective is None or objective.metric is not None:
        return False
    if objective.kind is ObjectiveKind.OEQ:
        return True
    if objective.kind is not ObjectiveKind.DEO:
        return False
    if obs is not None and obs.requires_public_episode_count and objective.id == "reward":
        return False
    return not (
        objective.id == "reward"
        and not objective.title
        and not objective.statement
        and not objective.criteria
        and objective.status is None
        and objective.verdict is None
        and (obs is None or obs.summary.origin is not RunOrigin.CLOUD_SWARMS)
    )


def objective_score_history(obs: RunObservation) -> tuple[float | None, list[float]]:
    """Return the primary baseline and accepted scores in research-log order.

    Discarded, rejected, disqualified, and failed nodes never feed the accepted history.
    """
    primary = project_primary_objective(obs)
    return primary.baseline, list(primary.accepted_values)


def _primary_best(obs: RunObservation, series: Sequence[float], minimize: bool) -> float | None:
    if obs.dev_score is not None:
        return obs.dev_score
    return (min(series) if minimize else max(series)) if series else None


def missing_objective_label(obs: RunObservation) -> str:
    """Return an explicit empty/unreported objective label without fabricating scores."""
    if (
        obs.summary.origin is RunOrigin.CLOUD_SWARMS
        and obs.raw_status.get("objectives_read") == "ok"
        and obs.raw_status.get("objectives") == []
    ):
        return "No objective declared"
    return "Objective unavailable"


def format_gateway_objective_score(obs: RunObservation, objective_id: str) -> str:
    """Format gateway metric_state best/current summary for a Cloud objective."""
    reading = obs.objective_metric_states.get(objective_id)
    if reading is None:
        return ""
    if reading.best is None:
        if reading.current is not None:
            text = f"gateway current {reading.current:.4f}"
        else:
            text = "no gateway score" if obs.summary.state.is_terminal else "awaiting gateway score"
    else:
        text = f"gateway best {reading.best:.4f}"
        if reading.current is not None and reading.current != reading.best:
            text += f" · current {reading.current:.4f}"
    if reading.samples is not None:
        text += f" · {reading.samples} {'sample' if reading.samples == 1 else 'samples'}"
    return f"cached {text}" if reading.cached else text


def format_reported_rollout_scores(obs: RunObservation) -> str:
    """Show Cloud stop evidence separately from measured objective history."""
    if obs.summary.origin is not RunOrigin.CLOUD_SWARMS:
        return ""
    failure = obs.raw_status.get("failure")
    evidence = failure.get("evidence") if isinstance(failure, Mapping) else None
    if not isinstance(evidence, Mapping):
        return ""
    samples = evidence.get("score_samples")
    if not isinstance(samples, str) or len(samples) > 10 or not samples.isascii() or not samples.isdecimal():
        return ""
    count = int(samples)
    if not count:
        return ""
    label = "rollout" if count == 1 else "rollouts"
    text = f"{count:,} scored {label} reported at stop"
    best = evidence.get("score_best")
    if isinstance(best, str):
        try:
            score = float(best)
        except ValueError:
            return text
        if math.isfinite(score):
            text += f" · best {score:.4f}"
    return text


def objective_baseline_label(split: str, *, specialty: bool) -> str:
    """Format baseline split label distinguishing specialty vs sealed verification runs."""
    if split == "verification":
        return "baseline" if specialty else "sealed baseline"
    return f"{split} baseline"


def _target_fraction(
    best: float | None, seed: float | None, target: float, minimize: bool
) -> float | None:
    """Fraction of the seed->target gap closed; falls back to best/target with no seed."""
    if best is None:
        return None
    if seed is not None and abs(target - seed) > 1e-12:
        gained = (seed - best) if minimize else (best - seed)
        return max(0.0, gained / abs(target - seed))
    if not minimize and target > 0:
        return max(0.0, best / target)
    return None


def format_ar_phase(obs: RunObservation) -> str | None:
    """Format current or last Autoresearch lifecycle phase."""
    if obs.ar_phase is None:
        return None
    label = {
        ARPhase.SEED: "Seed preparation",
        ARPhase.AWAITING_SEARCH: "Awaiting first search dispatch",
        ARPhase.SEARCH: "Search",
    }[obs.ar_phase]
    if obs.summary.state.is_terminal:
        return f"Last phase · {label}"
    return label


def format_drain_status(summary: RunSummary) -> str:
    """Format graceful shutdown drain progress and checkpoint acknowledgements."""
    if summary.drain_receipts is None:
        return "Draining · saving completed checkpoints"
    lanes, delivered, acknowledged = summary.drain_receipts
    label = "Draining" if summary.is_draining else "Drain receipts"
    if lanes == 0:
        return f"{label} · no active worker lanes"
    receipts = f"{label} · {acknowledged}/{lanes} acknowledged · {delivered}/{lanes} delivered"
    if summary.drain_actor_outcomes:
        outcomes = tuple(summary.drain_actor_outcomes.values())
        for outcome in ("exited", "timed_out", "failed", "interrupted"):
            if (count := outcomes.count(outcome)) > 0:
                receipts += f" · {count} {outcome.replace('_', ' ')}"
    return receipts


def render_objective_lines(
    obs: RunObservation, width: int = 100, *, full: bool = False, section_header: bool = False,
) -> list[Text]:
    """Render objective progress bars, trend sparklines, and gateway/rollout summaries."""
    width = max(24, width)
    lines = [Text("Objective", style="bold cyan")] if section_header else []
    objectives = list(obs.objectives)
    seed, history = objective_score_history(obs)
    objectives_view: list[tuple[str, str, float | None, float | None, float | None]] = []
    if not objectives:
        if not history and obs.summary.origin is RunOrigin.CLOUD_SWARMS:
            lines.append(Text(missing_objective_label(obs), style="dim"))
        else:
            objectives_view.append(("reward", "maximize", _primary_best(obs, history, minimize=False), seed, None))
    else:
        for idx, obj in enumerate(objectives if full else objectives[:4]):
            name = obj.metric.name if obj.metric is not None else obj.id
            minimize = obj.direction == "minimize"
            best = _primary_best(obs, history, minimize) if idx == 0 else None
            target = obj.metric.target if obj.metric is not None else None
            objectives_view.append((name, obj.direction, best, seed if idx == 0 else None, target))

    for idx, (name, direction, best, seed, target) in enumerate(objectives_view):
        minimize = direction == "minimize"
        objective = objectives[idx] if objectives else None
        is_qualitative = is_non_scoring_objective(objective, obs=obs)
        label = "Objective" if idx == 0 and not section_header else ""
        if is_qualitative and objective is not None:
            q_label = objective.title or objective.id
            if objective.kind is ObjectiveKind.OEQ:
                status_str = objective.status or ("resolved" if objective.verdict else "open")
                badge = "?"
            else:
                status_str = objective.status or ("achieved" if objective.verdict else "deliverable")
                badge = "◆"
            q_cell = Text(f"{badge} {q_label} ", style="bold magenta")
            q_cell.append(
                f"[{status_str}]",
                style="bold green" if status_str in {"resolved", "achieved", "met", "completed"} else "yellow",
            )
            if objective.verdict:
                q_cell.append(f"  {objective.verdict}", style="white")
            if objective.parent_id:
                q_cell.append(f"  (sub of {objective.parent_id})", style="dim")
            for row in _pack_cells(label, [q_cell], width, "bold cyan"):
                if len(row.plain) > width:
                    row.truncate(width)
                lines.append(row)
            if objective.statement:
                detail_text = " ".join(objective.statement.split())
                if len(detail_text) > OBJECTIVE_CONTEXT_MAX_CHARS:
                    detail_text = detail_text[:OBJECTIVE_CONTEXT_MAX_CHARS - 1].rstrip() + "…"
                context = Text(detail_text, style="dim")
                context.truncate(width - _LABEL_W, overflow="ellipsis")
                lines.append(Text(" " * _LABEL_W) + context)
            continue

        points = accepted_objective_series(obs.objective_measurements, objective.id if objective else "reward")
        settled_points = settled_objective_series(obs.objective_measurements, objective.id if objective else "reward")
        gateway_score = format_gateway_objective_score(obs, objective.id) if objective else ""
        gateway_reading = obs.objective_metric_states.get(objective.id) if objective else None
        trend_history = history if idx == 0 else []
        if points:
            trend_history = [point.value for point in points]
            seed = next((point.value for point in points if point.kind == "baseline"), None)
            best = min(trend_history) if minimize else max(trend_history)
        arrow = "↓" if minimize else "↑"
        score_cell = Text(f"★ {name} {arrow} ", style="bold yellow")
        baseline_only = bool(points) and all(point.kind == "baseline" for point in points)
        specialty = obs.summary.optimizer_type is OptimizerType.SPECIALTY
        baseline_label = objective_baseline_label(points[-1].split, specialty=specialty) if baseline_only else "best"
        score_cell.append(f"{baseline_label} ", style="dim")
        score_cell.append(
            f"{best:.4f}" if best is not None else "—",
            style="bold bright_green" if best is not None else "dim",
        )
        if gateway_score and best is None:
            score_cell = Text(f"★ {name} {arrow} ", style="bold yellow")
            score_cell.append(gateway_score, style="cyan")
        if baseline_only:
            status = "no selected candidate" if specialty else "no verified candidate"
            score_cell.append(f" · {status}" + ("" if obs.summary.state.is_terminal else " yet"))
        elif seed is not None:
            score_cell.append("  seed ", style="dim")
            score_cell.append(f"{seed:.4f}", style="white")
            if best is not None:
                delta = best - seed
                improved = (delta < 0) if minimize else (delta > 0)
                d_style = "bold green" if improved else ("bold red" if delta != 0 else "dim")
                score_cell.append(f" ({delta:+.4f})", style=d_style)
        if not points and settled_points and best is None:
            reading = settled_points[-1]
            score_cell.append(f"  {reading.split} {reading.value:.4f}", style="cyan")
        target_cell = Text()
        if target is not None:
            target_cell.append(f"target {'≤' if minimize else '≥'} {target:g} ", style="dim")
            bounded_score = best if best is not None or gateway_reading is None else gateway_reading.best
            frac = _target_fraction(bounded_score, seed, target, minimize)
            reached = bounded_score is not None and ((bounded_score <= target) if minimize else (bounded_score >= target))
            if best is None and bounded_score is not None and gateway_reading is not None:
                if gateway_reading.percent is not None:
                    frac = gateway_reading.percent / 100
                if gateway_reading.met is not None:
                    reached = gateway_reading.met
            bar, bar_style = _bar(frac)
            target_style = "bold green" if reached else "cyan"
            target_cell.append(bar, style=target_style if frac is not None else bar_style)
            if frac is not None:
                target_cell.append(f" {min(frac, 1.0) * 100:.0f}%", style=target_style)
            if reached:
                target_cell.append(" MET", style="bold green")
        elif obs.requires_public_episode_count and idx == 0 and name == "reward" and best is not None:
            bar, _ = _bar(max(0, min(1, best)))
            target_cell.append(bar, style="bold cyan")
            target_cell.append(" 0–1 scale", style="dim")
        else:
            target_cell.append("no target", style="dim")
        for row in _pack_cells(label, [score_cell, target_cell], width, "bold cyan"):
            if len(row.plain) > width:
                row.truncate(width)
            lines.append(row)
        if full and gateway_reading is not None and gateway_reading.best is not None:
            if gateway_reading.best_rollout_id:
                line = Text(f"Rollout · {gateway_reading.best_rollout_id}", style="dim")
                line.truncate(width, overflow="ellipsis")
                lines.append(line)
            if receipt := gateway_reading.best_receipt:
                line = Text(f"Score receipt · {receipt['authority']} {receipt['record_id']}@{receipt['revision']}", style="dim")
                line.truncate(width, overflow="ellipsis")
                lines.append(line)
        statement = " ".join((objective.statement or "").split()) if objective is not None else ""
        if statement and statement.casefold() != name.casefold():
            details = statement
        elif idx == 0 and name == "reward" and dict(obs.task_labels).get("benchmark_preset") in {
            "ar-single-classic", "ar-swarm-classic",
        }:
            details = "100 sealed episodes · mean reward ÷ 22 · clamped to [0, 1]"
        else:
            details = ""
        if details:
            detail_text = " ".join(details.split())
            if len(detail_text) > OBJECTIVE_CONTEXT_MAX_CHARS:
                detail_text = detail_text[:OBJECTIVE_CONTEXT_MAX_CHARS - 1].rstrip() + "…"
            context = Text(detail_text)
            context.truncate(width - _LABEL_W, overflow="ellipsis")
            lines.append(Text(" " * _LABEL_W) + context)
        if trend_history:
            score = f"{trend_history[-1]:.4g}"
            trend = Text(f"{'Trend':<{_LABEL_W}}", style="dim")
            point_limit = max(2, min(24, width - trend.cell_len - len(score) - 2))
            trend.append(metric_sparkline(trend_history, max_points=point_limit), style="bright_cyan")
            trend.append(f"  {score}", style="bold")
            if points:
                scope = points[-1].split
                if points[-1].unit:
                    scope += f" · {points[-1].unit}"
                trend.append(f" · {scope}", style="dim")
            trend.truncate(width, overflow="ellipsis")
            lines.append(trend)
        elif section_header and not gateway_score:
            status = "no accepted score" if obs.summary.state.is_terminal else "awaiting accepted score"
            waiting = Text(f"{'Trend':<{_LABEL_W}}{status}", style="dim")
            waiting.truncate(width, overflow="ellipsis")
            lines.append(waiting)
        if specialty and points and settled_points and settled_points[-1].split == "heldout":
            line = Text(f"{'Heldout':<{_LABEL_W}}{settled_points[-1].value:.4f}", style="dim")
            line.truncate(width, overflow="ellipsis")
            lines.append(line)
    if rollouts := format_reported_rollout_scores(obs):
        line = Text(rollouts, style="dim")
        line.truncate(width, overflow="ellipsis")
        lines.append(line)
    if progress := obs.evaluation_progress:
        line = Text(f"{'Evaluation':<{_LABEL_W}} ", style="dim")
        line.append(format_evaluation_progress(progress))
        fraction = _fraction(progress.completed_episodes, progress.total_episodes)
        if fraction is not None:
            bar, _ = _bar(fraction)
            if line.cell_len + len(bar) + 2 <= width:
                line.append(f"  {bar}", style="cyan")
        line.truncate(width, overflow="ellipsis")
        lines.append(line)
    return lines
