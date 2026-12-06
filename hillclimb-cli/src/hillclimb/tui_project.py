"""Pure projection functions mapping RunObservation & FleetSnapshot to TUI views.

Zero I/O in this module. All rendering functions take frozen models from `tui_model.py`
and return Rich `Text` lines or plain formatted strings.
"""

from __future__ import annotations

import time
from collections.abc import Sequence

from rich.text import Text

from .domain.run_projection import project_run
from .launcher import OptimizerType
from .objective_measurements import accepted_objective_series
from .tui.overview_status import (
    render_overview_status_section,
    render_overview_tasks_progress,
)
from .tui_model import (
    CloudAuthState,
    ConnectionState,
    FieldAvailability,
    FleetSnapshot,
    OutputArtifact,
    RunObservation,
    RunOrigin,
    TuiTab,
    format_optional_duration,
    format_optional_number,
    format_optional_usd,
)
from .tui_project_lists import (
    _event_kind_style,
    _objective_plot_rows,
    _resolve_sandbox_backend,
    _short_ts,
    _state_rail_style,
    render_boxes_lines,
    render_events_lines,
    render_fleet_lines,
    render_outputs_lines,
    render_research_log_lines,
    render_runs_sidebar_lines,
)
from .tui_project_workers import (
    _format_workers_counts_line,
    _render_sandbox_table_rows,
    render_workers_summary_lines,
)

__all__ = [
    "format_footer",
    "format_header",
    "format_tab_bar",
    "render_algorithm_lines",
    "render_boxes_lines",
    "render_events_lines",
    "render_fleet_lines",
    "render_outputs_lines",
    "render_overview_lines",
    "render_research_log_lines",
    "render_runs_sidebar_lines",
    "render_tab_lines",
    "render_workers_summary_lines",
]

_TAB_LABELS: tuple[tuple[str, TuiTab, str], ...] = (
    ("1", TuiTab.OVERVIEW, "Overview"),
    ("2", TuiTab.ALGO, "Algo/Workers"),
    ("3", TuiTab.RESEARCH_LOG, "Log Tree"),
    ("4", TuiTab.EVENTS, "Events"),
    ("5", TuiTab.OUTPUTS, "Outputs"),
    ("6", TuiTab.BOXES, "Boxes"),
)


def format_header(obs: RunObservation) -> str:
    """Format single-line top status bar with origin, taxonomy, state, budget, and link health."""
    from .tui.run_header import extract_pause_reason, format_run_spend

    summary = obs.summary
    budget_text = (
        f"{format_run_spend(obs)} / {format_optional_usd(obs.budget.cap_usd)}"
    )
    state_label = summary.display_state.upper()
    if pause_reason := extract_pause_reason(obs):
        state_label = f"{state_label} ({pause_reason})"
    conn = obs.connection_state.value.upper()
    if obs.connection_state is not ConnectionState.CONNECTED and obs.connection_detail:
        conn = f"{conn} ({obs.connection_detail[:40]})"
    return (
        f"[{summary.origin.badge}] "
        f"{summary.algorithm_id} ({summary.optimizer_type.value})   "
        f"{summary.run_reference}   "
        f"{state_label}   "
        f"{budget_text}   "
        f"{conn}"
    )


def format_tab_bar(
    active_tab: TuiTab,
    fleet: FleetSnapshot | None = None,
    *,
    show_runs: bool = False,
) -> str:
    """Format concise tab strip with run counts (no instructional prose)."""
    parts: list[str] = []
    if fleet is not None:
        local_count = sum(1 for r in fleet.runs if r.origin in {RunOrigin.LOCAL_AR_BRIDGE, RunOrigin.LOCAL_DAEMON})
        hosted_count = sum(1 for r in fleet.runs if r.origin is RunOrigin.SELF_HOSTED)
        cloud_count = sum(1 for r in fleet.runs if r.origin is RunOrigin.CLOUD_SWARMS)
        counts = f"{local_count} local"
        if hosted_count:
            counts += f" · {hosted_count} self-hosted"
        if cloud_count > 0 or fleet.cloud_status is not ConnectionState.OFFLINE:
            counts += f" · {cloud_count} cloud"
        runs_label = f"[r] Runs ({counts})"
        parts.append(f"*{runs_label}*" if show_runs else runs_label)
    for key, tab, label in _TAB_LABELS:
        token = f"[{key}] {label}"
        parts.append(f"*{token}*" if (not show_runs and tab is active_tab) else token)
    if fleet is not None and fleet.cloud_auth is not CloudAuthState.UNCONFIGURED:
        parts.append(f"cloud key: {fleet.cloud_auth.value}")
    return "   ".join(parts)


def format_footer(*, fleet_enabled: bool = True) -> str:
    """Concise keybinding strip."""
    if fleet_enabled:
        return "Tab focus · 1-6 tabs · r runs · f filter · q/Ctrl-D quit"
    return "Tab focus · 1-6 tabs · q/Ctrl-D quit"


_EXCLUDED_LOG_STATUSES = frozenset({
    "discard",
    "discarded",
    "rejected",
    "disqualified",
    "failed",
    "fail",
    "crash",
    "crashed",
    "error",
    "timeout",
    "checks",
    "checks_failed",
    "aborted",
    "cancelled",
})
def render_overview_lines(
    obs: RunObservation, *, width: int = 100, now_epoch_s: float | None = None
) -> list[Text]:
    """Render rich campaign overview dashboard for board-less / synth-v1 runs."""
    from .tui.direct_sandbox_panel import render_unified_readback_sections
    from .tui.run_header import format_run_spend, render_run_header_lines
    from .tui.sections import render_model_economics_rows, render_temper_strip

    summary = obs.summary
    budget = obs.budget

    rail = Text("State: ", style="bold")
    rail.append(f"[{summary.display_state.upper()}]", style=_state_rail_style(summary.state))

    used_models = [u.model.strip() for u in budget.uncached_tokens_by_model if u.model.strip()]
    if not used_models and summary.label.strip():
        used_models = [summary.label.strip()]
    models_label = ", ".join(dict.fromkeys(used_models)) if used_models else "—"
    dev_text = format_optional_number(obs.dev_score)
    heldout_text = format_optional_number(obs.heldout_score)
    live_now = now_epoch_s if now_epoch_s is not None else time.time()
    proj = project_run(obs, now_epoch_s=live_now)
    duration_text = format_optional_duration(proj.clock.wall_seconds)
    spent_text = format_run_spend(obs)
    reserved_text = format_optional_usd(budget.reserved_usd)
    in_doubt_text = format_optional_usd(budget.in_doubt_usd)
    cap_text = format_optional_usd(proj.spend.cap_usd)
    tokens_text = format_optional_number(budget.tokens_total)
    live_token_counts = [
        slot.total_tokens for slot in obs.live_slots if slot.total_tokens is not None
    ]
    if live_token_counts:
        tokens_text += f" · {format_optional_number(sum(live_token_counts))} live"
    rollouts_text = format_optional_number(obs.rollouts_completed)

    if obs.workers_availability is FieldAvailability.AVAILABLE:
        wc = proj.workers
        actors_text = f"{wc.lanes_configured} ({wc.lanes_active} active · {wc.lanes_done} done)"
    else:
        actors_text = "—"

    primary = proj.primary_objective
    primary_id = primary.objective_id or "reward"
    score_series = list(primary.settled_values)
    seed_val = primary.baseline
    accepted_scores = list(primary.accepted_values)
    minimize = primary.minimize
    has_typed_scores = bool(accepted_objective_series(obs.objective_measurements, primary_id))
    best_val = primary.best if has_typed_scores else obs.dev_score
    if best_val is None and accepted_scores:
        best_val = min(accepted_scores) if minimize else max(accepted_scores)
    has_scalar_scores = not (
        seed_val is None
        and best_val is None
        and obs.dev_score is None
        and obs.heldout_score is None
    )
    metric_line = Text("  ")
    metric_line.append(f"{'Progress':<12}", style="dim")
    if seed_val is not None and best_val is not None:
        gain = best_val - seed_val
        metric_line.append(f"{seed_val:.3f}", style="white")
        metric_line.append(" → ", style="dim")
        metric_line.append(f"{best_val:.3f}", style="bold bright_green")
        improved = gain < 0 if minimize else gain > 0
        gain_style = "bold green" if improved else ("bold red" if gain != 0 else "dim")
        metric_line.append(f" ({gain:+.3f})", style=gain_style)
    elif best_val is not None:
        metric_line.append(f"{best_val:.3f}", style="bold bright_green")
    else:
        metric_line.append("—", style="dim")

    def _kv_row(
        k1: str, v1: str, s1: str, k2: str | None = None, v2: str = "", s2: str = ""
    ) -> Text:
        row = Text("  ")
        row.append(f"{k1:<12}", style="dim")
        row.append(f"{v1:<20}", style="dim" if v1 == "—" else s1)
        if k2 is not None:
            row.append(f"  {k2:<10}", style="dim")
            row.append(v2, style="dim" if v2 == "—" else s2)
        return row

    origin_style = "bold magenta" if summary.origin is RunOrigin.CLOUD_SWARMS else "bold cyan"
    type_style = (
        "bold bright_blue"
        if summary.optimizer_type is OptimizerType.AUTORESEARCH
        else "bold yellow"
    )

    title_line = Text("Overview  ", style="bold cyan")
    title_line.append(summary.run_id, style="bright_white")

    if obs.objectives:
        from .tui.run_header import is_non_scoring_objective

        obj_parts: list[str] = []
        for obj in obs.objectives:
            if is_non_scoring_objective(obj, obs=obs):
                obj_label = obj.title or obj.id
                obj_parts.append(f"{obj_label} ({obj.kind.value})")
                continue
            arrow = "↓" if obj.direction == "minimize" else "↑"
            m_name = obj.metric.name if obj.metric is not None else obj.id
            tgt = (
                f" · target {'≤' if obj.direction == 'minimize' else '≥'} {obj.metric.target:g}"
                if obj.metric is not None and obj.metric.target is not None
                else ""
            )
            label = f"{obj.title}: {m_name}" if obj.title else m_name
            obj_parts.append(f"{label} ({obj.direction} {arrow}{tgt})")
        objectives_text = " · ".join(obj_parts)
    else:
        objectives_text = "—"

    lines: list[Text] = [
        title_line,
        rail,
        *render_run_header_lines(obs, width=width, now_epoch_s=now_epoch_s, stack_limits=True),
    ]
    if obs.pause_reason:
        pause_prefix = "Pausing" if obs.summary.display_state == "pausing" else "Paused"
        pause_row = Text(f"  {pause_prefix} · {obs.pause_reason}", style="bold yellow")
        pause_row.truncate(max(24, width), overflow="ellipsis")
        lines.append(pause_row)
    status_lines = render_overview_status_section(obs, width=width)
    lines.extend(status_lines)
    lines.extend(
        [
            Text(""),
            Text("── Objectives & Progress ───────────────────────────────", style="bold cyan"),
        ]
    )
    if obs.task_goal:
        task_row = Text("  ")
        task_row.append(f"{'Task':<12}", style="dim")
        task_row.append(obs.task_goal[:140], style="bold bright_white")
        lines.append(task_row)
    if obs.task_labels:
        lbl_row = Text("  ")
        lbl_row.append(f"{'Labels':<12}", style="dim")
        for idx, (k, v) in enumerate(obs.task_labels[:6]):
            if idx > 0:
                lbl_row.append(" · ", style="dim")
            lbl_row.append(f"{k}=", style="dim")
            lbl_row.append(v, style="bright_cyan")
        lines.append(lbl_row)
    lines.append(_kv_row("Objectives", objectives_text, "bold bright_white"))
    for obj in obs.objectives:
        if obj.statement:
            st_row = Text("  ")
            st_row.append(f"{'Statement':<12}", style="dim")
            st_row.append(obj.statement[:140], style="white")
            lines.append(st_row)
        for crit in obj.criteria[:4]:
            c_row = Text("  ")
            c_row.append(f"{'':<12}• ", style="dim")
            c_row.append(crit[:120], style="bright_white")
            lines.append(c_row)
    lines.extend(_objective_plot_rows(obs, score_series, width=width))
    if has_scalar_scores:
        lines.extend(
            [
                metric_line,
                _kv_row("Dev / Best", dev_text, "bold bright_green", "Held out", heldout_text, "bold green"),
            ]
        )
    lines.extend(
        [
            _kv_row("Duration", duration_text, "bright_white", "Actors", actors_text, "bright_cyan"),
            _kv_row("Spent", spent_text, "bold yellow", "Cap", cap_text, "white"),
            (
                _kv_row("Tokens", tokens_text, "bright_cyan", "Rollouts", rollouts_text, "white")
                if obs.rollouts_completed is not None
                else _kv_row("Tokens", tokens_text, "bright_cyan")
            ),
            Text(""),
            Text("── Campaign ────────────────────────────────────────────", style="bold cyan"),
            _kv_row(
                "Origin",
                f"{summary.origin.badge} ({summary.origin.value})",
                origin_style,
                "Sandbox" if _resolve_sandbox_backend(obs) is not None else None,
                _resolve_sandbox_backend(obs) or "",
                "bright_cyan",
            ),
            _kv_row(
                "Algorithm",
                summary.algorithm_id,
                "bold white",
                "Type",
                summary.optimizer_type.value,
                type_style,
            ),
            *(
                [_kv_row("Provenance", summary.provenance_label, "bright_white")]
                if summary.provenance_label
                else []
            ),
            _kv_row("Models", models_label, "bright_white"),
            _kv_row("Reserved", reserved_text, "white", "In doubt", in_doubt_text, "yellow" if (budget.in_doubt_usd or 0) > 0 else "dim"),
            _kv_row("Event seq", str(obs.event_seq), "dim"),
            *render_temper_strip(obs.temper, width=width),
            Text(""),
            Text("── Uncached Tokens by Model ────────────────────────────", style="bold cyan"),
        ]
    )

    lines.extend(
        render_model_economics_rows(
            budget.uncached_tokens_by_model,
            fallback_models_label=models_label,
            width=width,
        )
    )

    if obs.sandboxes_availability is FieldAvailability.AVAILABLE and obs.sandboxes:
        td_txt = f" · teardown: {obs.sandbox_teardown}" if obs.sandbox_teardown else ""
        sandbox_heading = "Actor sandboxes" if obs.direct_sandboxes is not None else "Sandboxes"
        lines.append(Text(""))
        lines.append(
            Text(
                f"── {sandbox_heading} ({len(obs.sandboxes)}{td_txt}) ─────────────────────────────",
                style="bold cyan",
            )
        )
        lines.extend(
            _render_sandbox_table_rows(
                obs,
                width=width,
                now_epoch_s=now_epoch_s,
                split_cpu_mem=False,
            )
        )

    for section in render_unified_readback_sections(obs, width=width, compact=True):
        lines.extend((Text(""), *section))

    lines.extend(
        [
            Text(""),
            Text("── Recent Progress ─────────────────────────────────────", style="bold cyan"),
        ]
    )

    if obs.workers_availability is FieldAvailability.AVAILABLE:
        lines.append(_format_workers_counts_line(obs))
    else:
        lines.append(Text(f"  Workers  {obs.workers_availability.value}", style="dim"))
    if not status_lines and (task_rows := render_overview_tasks_progress(obs)):
        lines.extend(task_rows)

    if obs.research_log_availability is FieldAvailability.AVAILABLE and obs.research_log:
        recent_nodes = list(reversed(obs.research_log[-5:]))
        lines.append(
            Text(
                f"  Research Log (latest {len(recent_nodes)} of {len(obs.research_log)})",
                style="bold white",
            )
        )
        for node in recent_nodes:
            score_txt = format_optional_number(node.score)
            delta_txt = f" ({node.delta:+.3f})" if node.delta is not None else ""
            status_txt = f" {node.status}" if node.status else ""
            title_txt = f"  {node.title}" if node.title else ""
            style = (
                "bold green"
                if (node.delta is not None and node.delta > 0)
                else ("bold red" if "fail" in node.status.lower() else "white")
            )
            lines.append(
                Text(
                    f"    {node.entry_id} [{node.kind}] score={score_txt}{delta_txt}{status_txt}{title_txt}",
                    style=style,
                )
            )
    if obs.events:
        max_ev = 5 if not obs.research_log else 4
        recent_events = list(reversed(obs.events[-max_ev:]))
        lines.append(
            Text(
                f"  Events (latest {len(recent_events)} of {len(obs.events)})",
                style="bold white",
            )
        )
        for ev in recent_events:
            ev_line = Text("    ")
            ev_line.append(f"#{ev.seq:<4} ", style="dim")
            ts_short = _short_ts(ev.timestamp)
            if ts_short:
                ev_line.append(f"{ts_short} ", style="dim")
            ev_line.append(f"{ev.kind:<22}", style=_event_kind_style(ev.kind, ev.severity))
            if ev.summary:
                ev_line.append(f"  {ev.summary}", style="white")
            lines.append(ev_line)
    else:
        lines.append(Text("  no progress entries", style="dim"))

    from .observation_visuals import render_observation_canvas_lines

    canvas_lines = render_observation_canvas_lines(
        obs,
        width=width,
        tiers=("core", "target", "joint"),
        include_core_metrics=False,
        now_epoch_s=now_epoch_s,
    )
    if canvas_lines:
        lines.append(Text(""))
        lines.extend(canvas_lines)

    return lines


def render_algorithm_lines(
    obs: RunObservation, *, width: int = 100, now_epoch_s: float | None = None,
    evidence_fields: Sequence[str] | None = None,
) -> list[Text]:
    """Render standalone algorithm state, lineage, workers, and model economics."""
    from .tui.run_header import render_run_header_lines
    from .tui.sections import render_model_economics_rows, render_temper_strip

    usable = max(24, width)
    summary = obs.summary
    title = Text("Algorithm  ", style="bold cyan")
    title.append(f"{summary.algorithm_id} ", style="bold white")
    title.append(f"({summary.optimizer_type.value})  ", style="dim")
    title.append(f"[{summary.display_state.upper()}]", style=_state_rail_style(summary.state))
    title.append(f"  {summary.run_id}", style="dim")
    title.truncate(usable, overflow="ellipsis")

    lines: list[Text] = [
        title,
        *render_run_header_lines(obs, width=usable, now_epoch_s=now_epoch_s, stack_limits=True),
    ]
    from .tui.specialty_evidence import render_specialty_evidence

    if evidence := render_specialty_evidence(obs, width=usable, fields=evidence_fields):
        lines.extend((Text(""), *evidence))
    temper_rows = render_temper_strip(obs.temper, width=usable)
    if temper_rows:
        lines.append(Text(""))
        lines.extend(temper_rows)

    lines.append(Text(""))
    lines.append(Text("── Experiments & Lineage ───────────────────────────────", style="bold cyan"))
    if obs.research_log:
        promoted = sum(
            1
            for node in obs.research_log
            if "promot" in node.status.lower() or "keep" in node.status.lower()
        )
        if summary.optimizer_type is OptimizerType.SPECIALTY and obs.objective_measurements:
            promoted = sum(
                point.kind == "promotion" and point.split == "validation"
                for point in obs.objective_measurements
            )
        failed = sum(
            1
            for node in obs.research_log
            if any(tok in node.status.lower() for tok in ("fail", "crash", "disqualified", "reject"))
        )
        counts = Text("  Experiments  ", style="dim")
        counts.append(str(len(obs.research_log)), style="bold bright_white")
        counts.append(f" · {promoted} promoted", style="bold green" if promoted else "dim")
        if failed:
            counts.append(f" · {failed} failed", style="bold red")
        if obs.dev_score is not None:
            counts.append(f" · best {obs.dev_score:.4f}", style="bold bright_green")
        if obs.heldout_score is not None:
            counts.append(f" · heldout {obs.heldout_score:.4f}", style="green")
        counts.truncate(usable, overflow="ellipsis")
        lines.append(counts)
        for node in reversed(obs.research_log[-8:]):
            score_txt = format_optional_number(node.score)
            delta_txt = f" ({node.delta:+.3f})" if node.delta is not None else ""
            status_txt = f" {node.status}" if node.status else ""
            title_txt = f"  {node.title}" if node.title else ""
            style = (
                "bold green"
                if (node.delta is not None and node.delta > 0)
                else ("bold red" if "fail" in node.status.lower() else "white")
            )
            entry = Text(
                f"    {node.entry_id} [{node.kind}] score={score_txt}{delta_txt}{status_txt}{title_txt}",
                style=style,
            )
            entry.truncate(usable, overflow="ellipsis")
            lines.append(entry)
    else:
        status_note = (
            obs.research_log_availability.value
            if obs.research_log_availability is not FieldAvailability.AVAILABLE
            else "awaiting experiments"
        )
        lines.append(Text(f"  Experiments  {status_note}", style="dim"))

    lines.append(Text(""))
    lines.append(Text("── Active Lanes ────────────────────────────────────────", style="bold cyan"))
    if obs.live_slots:
        for slot in obs.live_slots[:8]:
            row = Text(f"  {slot.slot_tag:<14}", style="cyan")
            bits: list[str] = []
            if slot.role:
                bits.append(slot.role)
            if slot.turns > 0:
                bits.append(f"{slot.turns}t")
            if slot.public_score is not None and (
                slot.public_episodes or not obs.requires_public_episode_count
            ):
                if slot.public_episodes:
                    bits.append(f"public {slot.public_score:.4f} ({slot.public_episodes} ep, unverified)")
                else:
                    bits.append(f"public {slot.public_score:.4f} (unverified)")
            if slot.sandbox_phase:
                bits.append(slot.sandbox_phase)
            if bits:
                row.append(" · ".join(bits), style="white")
            if slot.last_action:
                row.append(f"  {slot.last_action}", style="dim")
            row.truncate(usable, overflow="ellipsis")
            lines.append(row)
    elif obs.workers_availability is FieldAvailability.AVAILABLE and obs.workers:
        lines.append(_format_workers_counts_line(obs))
    else:
        lines.append(Text(f"  Workers  {obs.workers_availability.value}", style="dim"))

    from .tui.direct_sandbox_panel import (
        render_scorer_readiness_lines,
        render_trial_comparison_lines,
    )

    if scorer_rows := render_scorer_readiness_lines(obs.scorer_readiness, width=usable):
        lines.extend((Text(""), *scorer_rows))
    if trial_rows := render_trial_comparison_lines(obs.trial_comparisons, width=usable):
        lines.extend((Text(""), *trial_rows))

    if obs.budget.uncached_tokens_by_model:
        lines.append(Text(""))
        lines.append(Text("── Model Economics ─────────────────────────────────────", style="bold cyan"))
        lines.extend(
            render_model_economics_rows(
                obs.budget.uncached_tokens_by_model,
                fallback_models_label=summary.label or "—",
                width=usable,
            )
        )
    from .observation_visuals import render_observation_canvas_lines

    lens_lines = render_observation_canvas_lines(
        obs,
        width=usable,
        tiers=("target", "joint"),
        include_core_metrics=False,
        now_epoch_s=now_epoch_s,
    )
    if lens_lines:
        lines.append(Text(""))
        lines.extend(lens_lines)
    return lines


def render_tab_lines(
    tab: TuiTab,
    obs: RunObservation,
    *,
    width: int = 100,
    selected_output: OutputArtifact | None = None,
    preview_text: str | None = None,
    preview_error: str | None = None,
    now_epoch_s: float | None = None,
) -> list[Text]:
    """Dispatch any `TuiTab` directly to its pure projection renderer."""
    if tab is TuiTab.OVERVIEW:
        return render_overview_lines(obs, width=width, now_epoch_s=now_epoch_s)
    if tab is TuiTab.ALGO:
        return render_workers_summary_lines(obs, width=width, now_epoch_s=now_epoch_s)
    if tab is TuiTab.RESEARCH_LOG:
        return render_research_log_lines(obs, width=width)
    if tab is TuiTab.EVENTS:
        return render_events_lines(obs, width=width)
    if tab is TuiTab.BOXES:
        return render_boxes_lines(obs, width=width, now_epoch_s=now_epoch_s)
    return render_outputs_lines(
        obs,
        selected_output=selected_output,
        preview_text=preview_text,
        preview_error=preview_error,
        width=width,
    )
