"""List, fleet, sidebar, event, output, research-log, and box renderers for `tui_project`."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import accumulate
import math
from typing import Optional

from rich.text import Text

from .launcher import OptimizerType
from .objective_measurements import accepted_objective_series, settled_objective_series
from .objectives import ObjectiveKind
from .tui_model import (
    CloudAuthState,
    ConnectionState,
    FieldAvailability,
    FleetSnapshot,
    OutputArtifact,
    RunLifecycleState,
    RunObservation,
    RunOrigin,
    SandboxLifecycleState,
    format_optional_usd,
)
from .tui_problems import format_artifact_custody_summary

__all__ = [
    "_event_kind_style",
    "_objective_plot_rows",
    "_resolve_sandbox_backend",
    "_sandbox_state_style",
    "_short_ts",
    "_state_rail_style",
    "render_boxes_lines",
    "render_events_lines",
    "render_fleet_lines",
    "render_outputs_lines",
    "render_research_log_lines",
    "render_runs_sidebar_lines",
]


def _state_rail_style(state: RunLifecycleState) -> str:
    if state is RunLifecycleState.COMPLETED:
        return "bold green"
    if state is RunLifecycleState.FAILED:
        return "bold red"
    if state in {
        RunLifecycleState.PAUSED,
        RunLifecycleState.IN_DOUBT,
        RunLifecycleState.BLOCKED,
        RunLifecycleState.PARTIAL,
        RunLifecycleState.CANCELLED,
    }:
        return "bold yellow"
    return "bold cyan"


def _sandbox_state_style(state: SandboxLifecycleState) -> str:
    if state is SandboxLifecycleState.FAILED:
        return "bold red"
    if state in {SandboxLifecycleState.READY, SandboxLifecycleState.RUNNING}:
        return "bold green"
    if state.is_terminal:
        return "dim"
    return "yellow"


def _short_ts(ts: str) -> str:
    if not ts:
        return ""
    if "T" in ts:
        time_part = ts.split("T", 1)[1]
        return time_part[:8]
    return ts[:8]


def _event_kind_style(kind: str, severity: str) -> str:
    kl = kind.lower()
    if severity == "error" or "fail" in kl or "error" in kl:
        return "bold red"
    if "cancel" in kl:
        return "bold yellow"
    if "completed" in kl or "promoted" in kl:
        return "bold green"
    if "started" in kl:
        return "bold cyan"
    if "sandbox" in kl or "teardown" in kl:
        return "magenta"
    return "white"


def render_fleet_lines(
    fleet: FleetSnapshot,
    *,
    selected_index: int = 0,
    width: int = 100,
    filter_type: Optional[OptimizerType] = None,
) -> list[Text]:
    """Render unified local (+ future cloud) run switcher table."""
    del width
    lines: list[Text] = []
    filter_label = filter_type.value if filter_type is not None else "all"
    header = f"Runs  (filter: {filter_label} · local: {fleet.local_status.value}"
    if fleet.cloud_status is not ConnectionState.OFFLINE or fleet.cloud_auth is not CloudAuthState.UNCONFIGURED:
        header += f" · cloud: {fleet.cloud_status.value} · key: {fleet.cloud_auth.value}"
    header += ")"
    lines.append(Text(header, style="bold"))
    if fleet.local_detail:
        lines.append(Text(f"local degraded: {fleet.local_detail}", style="yellow"))
    if fleet.cloud_auth is CloudAuthState.VALID:
        lines.append(Text("cloud key: valid", style="green"))
    elif fleet.cloud_auth in {CloudAuthState.INVALID_KEY, CloudAuthState.MISSING_KEY}:
        detail = f" ({fleet.cloud_detail})" if fleet.cloud_detail else ""
        lines.append(Text(f"cloud key: {fleet.cloud_auth.value}{detail}", style="red"))
    elif fleet.cloud_auth is CloudAuthState.UNREACHABLE or fleet.cloud_detail:
        detail = f" ({fleet.cloud_detail})" if fleet.cloud_detail else ""
        lines.append(Text(f"cloud: {fleet.cloud_auth.value}{detail}", style="yellow"))
    for source in fleet.source_health:
        row = f"{source.source_name} · {source.status.value} · {source.run_count} runs"
        if source.detail:
            row += f" · {source.detail}"
        status = Text(row, style="dim" if source.status is ConnectionState.CONNECTED else "yellow")
        lines.append(status)
    lines.append(Text(""))

    visible = [
        run
        for run in fleet.runs
        if filter_type is None or run.optimizer_type is filter_type
    ]
    if not visible:
        lines.append(Text("No runs found.", style="dim"))
        return lines

    lines.append(
        Text(
            f"  {'ORIGIN':<7} {'TYPE':<13} {'ALGO':<20} {'STATE':<10} {'SPENT':<8} {'CAP':<8} {'RUN ID'}",
            style="bold",
        )
    )
    for idx, run in enumerate(visible):
        marker = "▸" if idx == selected_index else " "
        row = Text()
        if idx == selected_index:
            row.append(f"{marker} ", style="bold bright_cyan")
        else:
            row.append("  ")
        origin_style = "bold magenta" if run.origin is RunOrigin.CLOUD_SWARMS else "bold cyan"
        row.append(f"{run.origin.badge:<7} ", style=origin_style)
        type_style = "bright_blue" if run.optimizer_type is OptimizerType.AUTORESEARCH else "yellow"
        row.append(f"{run.optimizer_type.value:<13} ", style=type_style)
        row.append(f"{run.algorithm_id:<20} ", style="bold white")
        row.append(f"{run.state.value:<10} ", style=_state_rail_style(run.state))
        spent_s = format_optional_usd(run.spent_usd)
        cap_s = format_optional_usd(run.cap_usd)
        row.append(f"{spent_s:<8} ", style="dim" if spent_s == "—" else "yellow")
        row.append(f"{cap_s:<8} ", style="dim" if cap_s == "—" else "white")
        row.append(run.run_reference, style="bright_cyan" if idx == selected_index else "dim")
        if idx == selected_index:
            row.stylize("reverse")
        lines.append(row)
    return lines


def render_runs_sidebar_lines(
    fleet: FleetSnapshot,
    *,
    selected_index: int = 0,
    active_run_id: Optional[str] = None,
    filter_type: Optional[OptimizerType] = None,
) -> list[Text]:
    """Render compact, color-coded run list for the always-visible left sidebar."""
    visible = [
        run
        for run in fleet.runs
        if filter_type is None or run.optimizer_type is filter_type
    ]
    if not visible:
        return [Text("no runs", style="dim")]
    lines: list[Text] = []
    for idx, run in enumerate(visible):
        is_selected = idx == selected_index
        is_active = active_run_id is not None and run.run_reference == active_run_id
        row = Text()
        row.append(
            "▸ " if is_selected else ("● " if is_active else "  "),
            style="bold bright_cyan" if is_selected else ("bold green" if is_active else "dim"),
        )
        origin_tag = {RunOrigin.CLOUD_SWARMS: "C", RunOrigin.SELF_HOSTED: "S"}.get(run.origin, "L")
        row.append(f"[{origin_tag}] ", style="bold magenta" if origin_tag == "C" else "bold cyan")
        row.append(f"{run.algorithm_id[:12]:<12} ", style="bold white")
        short_state = "DONE" if run.state is RunLifecycleState.COMPLETED else run.state.value[:4].upper()
        row.append(f"{short_state:<4} ", style=_state_rail_style(run.state))
        short_id = run.run_id[-8:]
        row.append(
            f"{run.source_name}:{short_id}" if run.source_name is not None else short_id,
            style="bright_cyan" if is_selected else "dim",
        )
        if is_selected:
            row.stylize("reverse")
        lines.append(row)
    return lines


def render_research_log_lines(obs: RunObservation, *, width: int = 100) -> list[Text]:
    """Render hillclimb.research_log.v2 entries as a chronological fork/experiment tree."""
    del width
    from .tui.sections import render_research_log_tree

    return render_research_log_tree(obs)


def render_events_lines(obs: RunObservation, *, width: int = 100) -> list[Text]:
    """Render recent events and command receipts (highlighting in_doubt / errors)."""
    from .tui.run_preview import render_run_preview

    lines: list[Text] = [Text(f"Events  (seq={obs.event_seq})", style="bold")]
    lines.extend(render_run_preview(obs.summary, obs, width=width, one_line=True, fields=("objective",)))
    if obs.inbox:
        lines.append(Text("Command Queue:", style="bold"))
        for receipt in obs.inbox:
            reason = f"  {receipt.reason}" if receipt.reason else ""
            style = "yellow" if receipt.in_doubt else ""
            lines.append(
                Text(f"  {receipt.op_id:<14} {receipt.command:<16} {receipt.status}{reason}", style=style)
            )
        lines.append(Text(""))

    if not obs.events:
        lines.append(Text("no events recorded", style="dim"))
        return lines

    for event in reversed(obs.events):
        ev_line = Text()
        ev_line.append(f"#{event.seq:<5} ", style="dim")
        ts_short = _short_ts(event.timestamp)
        if ts_short:
            ev_line.append(f"{ts_short} ", style="dim")
        ev_line.append(f"{event.kind:<22} ", style=_event_kind_style(event.kind, event.severity))
        if event.summary:
            ev_line.append(event.summary, style="white")
        lines.append(ev_line)
    return lines


def render_outputs_lines(
    obs: RunObservation,
    *,
    selected_output: Optional[OutputArtifact] = None,
    preview_text: Optional[str] = None,
    preview_error: Optional[str] = None,
    width: int = 100,
) -> list[Text]:
    """Render output artifacts list and optional bounded preview."""
    del width
    if obs.outputs_availability is FieldAvailability.UNAVAILABLE:
        return [
            Text("Outputs  (unavailable)", style="bold"),
            Text("status: unavailable", style="dim"),
        ]
    stale_tag = " · stale" if obs.outputs_availability is FieldAvailability.STALE else ""
    lines: list[Text] = [Text(f"Outputs  ({len(obs.outputs)} files{stale_tag})", style="bold")]
    if not obs.outputs:
        lines.append(Text("no output artifacts", style="dim"))
        if obs.artifact_custody_failures:
            lines.append(Text(""))
            lines.append(Text("Artifact custody failures", style="bold red"))
            for failure in obs.artifact_custody_failures:
                lines.append(Text(f"  ! {format_artifact_custody_summary(failure)}", style="bold yellow"))
        return lines

    for idx, item in enumerate(obs.outputs):
        marker = ">" if (selected_output is not None and item.name == selected_output.name) else " "
        size_str = f"{item.size_bytes} B" if item.size_bytes is not None else "—"
        lines.append(Text(f"{marker} [{idx + 1}] {item.name:<22} {item.media_type:<18} {size_str}"))
    if obs.artifact_custody_failures:
        lines.append(Text(""))
        lines.append(Text("Artifact custody failures", style="bold red"))
        for failure in obs.artifact_custody_failures:
            lines.append(Text(f"  ! {format_artifact_custody_summary(failure)}", style="bold yellow"))

    if preview_error:
        lines.append(Text(""))
        lines.append(Text(f"read error: {preview_error}", style="red"))
    elif preview_text is not None:
        lines.append(Text(""))
        title = selected_output.name if selected_output is not None else "preview"
        lines.append(Text(f"--- {title} ---", style="bold"))
        for raw_line in preview_text.splitlines()[:200]:
            lines.append(Text(raw_line))
    return lines


def render_boxes_lines(
    obs: RunObservation,
    *,
    width: int = 100,
    now_epoch_s: Optional[float] = None,
) -> list[Text]:
    """Render declarative Temper Boxes status table and live evaluated visual panels."""
    from .tui.sections import render_temper_boxes_panel

    return render_temper_boxes_panel(obs, width=width, now_epoch_s=now_epoch_s)


def _score_plot(label: str, scores: Sequence[float], detail: str, *, width: int, style: str) -> Text:
    from .tui.run_header import metric_sparkline

    line = Text(f"  {label:<13}", style="dim")
    latest = f"{scores[-1]:.4g}"
    detail_width = len(detail) + 3 if detail else 0
    chart_width = max(2, min(24, width - line.cell_len - len(latest) - detail_width - 2))
    line.append(metric_sparkline(scores, max_points=chart_width), style=style)
    line.append(f"  {latest}", style="bold white")
    if detail:
        line.append(f" · {detail}", style="dim")
    line.truncate(width, overflow="ellipsis")
    return line


def _resolve_sandbox_backend(obs: RunObservation) -> Optional[str]:
    """Resolve the execution sandbox backend (e.g. docker, local, modal) separate from gateway origin."""
    backends: list[str] = []
    for slot in obs.live_slots:
        if slot.sandbox_backend and slot.sandbox_backend.strip():
            backends.append(slot.sandbox_backend.strip().lower())
    for sb in obs.sandboxes:
        prov = sb.provider.strip().lower()
        if prov and prov not in {"—", "hillclimb-local"}:
            backends.append(prov)
    raw_meta = obs.raw_status.get("metadata") if isinstance(obs.raw_status, dict) else None
    if isinstance(raw_meta, dict):
        sb_meta = raw_meta.get("sandbox_backend")
        if isinstance(sb_meta, str) and sb_meta.strip():
            backends.append(sb_meta.strip().lower())
    unique = list(dict.fromkeys(backends))
    return ", ".join(unique) if unique else None


def _objective_plot_rows(obs: RunObservation, scores: Sequence[float], *, width: int) -> list[Text]:
    """Plot settled objective scores, accepted secondary objectives, and live public checks."""
    from .tui.run_header import is_non_scoring_objective, objective_score_history

    primary_obj = obs.objectives[0] if obs.objectives else None
    primary = primary_obj.metric if primary_obj is not None else None
    primary_label = primary.name if primary is not None else (primary_obj.id if primary_obj else "reward")
    primary_is_qualitative = is_non_scoring_objective(primary_obj, obs=obs)

    rows: list[Text] = []
    if primary_is_qualitative and primary_obj is not None:
        q_status = primary_obj.status or ("resolved" if primary_obj.verdict else "open")
        q_detail = f" · {primary_obj.verdict}" if primary_obj.verdict else ""
        q_row = Text(f"  {primary_obj.title or primary_obj.id} · {q_status}{q_detail}", style="magenta")
        q_row.truncate(width, overflow="ellipsis")
        rows.append(q_row)
    else:
        if scores:
            rows.append(_score_plot("Evaluations", scores, f"{len(scores)} scored", width=width, style="bright_cyan"))
        if primary is not None and primary.target is not None:
            _, accepted = objective_score_history(obs)
            if accepted:
                minimize = primary.direction == "minimize"
                best_series = tuple(accumulate(accepted, min if minimize else max))
                gap = best_series[-1] - primary.target if minimize else primary.target - best_series[-1]
                target_status = f"{gap:.4g} to target" if gap > 0 else "target met"
                rows.append(_score_plot("Best so far", best_series, target_status, width=width, style="bright_green"))

    if not obs.summary.state.is_terminal:
        slot_history: dict[str, list[float]] = {}
        for event in sorted(obs.events, key=lambda event: event.seq):
            if (event.slot_tag and event.public_score is not None and math.isfinite(event.public_score)
                    and (event.public_episodes or not obs.requires_public_episode_count)):
                points = slot_history.setdefault(event.slot_tag, [])
                if not points or points[-1] != event.public_score:
                    points.append(event.public_score)
        for slot in obs.live_slots:
            score = slot.public_score
            if score is None or not math.isfinite(score) or (obs.requires_public_episode_count and not slot.public_episodes):
                continue
            points = slot_history.get(slot.slot_tag, [])
            if not points or points[-1] != score:
                points = [*points, score]
            detail = f"{slot.slot_tag} · {slot.public_episodes} episodes" if slot.public_episodes else slot.slot_tag
            rows.append(_score_plot("Public score", points, detail, width=width, style="bright_yellow"))

    if (
        obs.objectives
        and not primary_is_qualitative
        and not rows
        and not accepted_objective_series(obs.objective_measurements, obs.objectives[0].id)
    ):
        row = Text(f"  {primary_label} · Awaiting score", style="dim")
        row.truncate(width, overflow="ellipsis")
        rows.append(row)

    for obj in obs.objectives[1:]:
        label = obj.metric.name if obj.metric is not None else (obj.title or obj.id)
        if is_non_scoring_objective(obj, obs=obs):
            q_status = obj.status or (
                ("resolved" if obj.verdict else "open")
                if obj.kind is ObjectiveKind.OEQ
                else ("achieved" if obj.verdict else "deliverable")
            )
            q_detail = f" · {obj.verdict}" if obj.verdict else ""
            row = Text(f"  {label} · {q_status}{q_detail}", style="magenta")
            row.truncate(width, overflow="ellipsis")
            rows.append(row)
            continue
        sec_accepted = accepted_objective_series(obs.objective_measurements, obj.id)
        if sec_accepted:
            sec_scores = [p.value for p in sec_accepted]
            minimize = obj.direction == "minimize"
            best_sec = min(sec_scores) if minimize else max(sec_scores)
            detail_bits = [sec_accepted[-1].split]
            unit = sec_accepted[-1].unit or (obj.metric.unit if obj.metric is not None else "")
            if unit:
                detail_bits.append(unit)
            if obj.metric is not None and obj.metric.target is not None:
                reached = (best_sec <= obj.metric.target) if minimize else (best_sec >= obj.metric.target)
                detail_bits.append("target met" if reached else f"target {'≤' if minimize else '≥'} {obj.metric.target:g}")
            rows.append(_score_plot(label[:13], sec_scores, " · ".join(detail_bits), width=width, style="bright_green"))
            continue
        sec_settled = settled_objective_series(obs.objective_measurements, obj.id)
        if sec_settled:
            sec_scores = [p.value for p in sec_settled]
            detail_bits = [f"{len(sec_scores)} settled", sec_settled[-1].split]
            if sec_settled[-1].unit:
                detail_bits.append(sec_settled[-1].unit)
            rows.append(_score_plot(label[:13], sec_scores, " · ".join(detail_bits), width=width, style="bright_cyan"))
            continue
        row = Text(f"  {label} · Awaiting score", style="dim")
        row.truncate(width, overflow="ellipsis")
        rows.append(row)
    return rows
