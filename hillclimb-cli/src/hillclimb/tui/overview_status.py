"""Pure status, task-issue, active-recovery, and terminal-failure renderers for Overview."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from rich.text import Text

from ..tui_model import (
    FieldAvailability,
    RunLifecycleState,
    RunObservation,
    TaskSnapshot,
)
from ..tui_problems import (
    format_artifact_custody_summary,
    format_task_problem_line,
)

__all__ = [
    "ACTIVE_TASK_STATES",
    "FAILED_TASK_STATES",
    "PENDING_TASK_STATES",
    "SUCCEEDED_TASK_STATES",
    "collect_overview_tasks",
    "is_run_recovering",
    "render_artifact_custody_section",
    "render_overview_status_section",
    "render_overview_tasks_progress",
    "render_problem_records_section",
    "render_tasks_status_section",
    "task_state_style",
]

FAILED_TASK_STATES: frozenset[str] = frozenset({"failed", "blocked", "error", "timed_out"})
ACTIVE_TASK_STATES: frozenset[str] = frozenset(
    {"running", "active", "started", "starting", "verifying", "recovering"}
)
PENDING_TASK_STATES: frozenset[str] = frozenset({"pending", "queued", "planned", "unstarted"})
SUCCEEDED_TASK_STATES: frozenset[str] = frozenset({"completed", "done", "succeeded", "resolved"})


def collect_overview_tasks(obs: RunObservation) -> tuple[TaskSnapshot, ...]:
    """Return ordered `TaskSnapshot`s combining `obs.tasks` with any missing `obs.task_states`."""
    tasks = list(obs.tasks)
    seen_ids = {task.task_id for task in tasks}
    if obs.task_states:
        by_task: dict[str, list[Any]] = {}
        for rec in obs.problem_records:
            if rec.task_id:
                by_task.setdefault(rec.task_id, []).append(rec)
        for task_id, state in obs.task_states:
            if task_id and task_id not in seen_ids:
                seen_ids.add(task_id)
                tasks.append(
                    TaskSnapshot(
                        task_id=task_id,
                        state=state,
                        problems=tuple(by_task.get(task_id, ())),
                    )
                )
    return tuple(tasks)


def task_state_style(state: str, *, non_terminal: bool = False) -> str:
    """Return consistent Rich style for a task lifecycle state."""
    low = state.strip().lower()
    if low in FAILED_TASK_STATES:
        return "bold yellow" if non_terminal else "bold red"
    if low in ACTIVE_TASK_STATES:
        return "bold cyan"
    if low in PENDING_TASK_STATES:
        return "yellow"
    if low in SUCCEEDED_TASK_STATES:
        return "green"
    return "white"


def _task_marker(state: str) -> str:
    low = state.strip().lower()
    if low in FAILED_TASK_STATES:
        return "!"
    if low in ACTIVE_TASK_STATES:
        return "↻"
    if low in PENDING_TASK_STATES:
        return "…"
    if low in SUCCEEDED_TASK_STATES:
        return "✓"
    return "•"


def is_run_recovering(obs: RunObservation, tasks: Sequence[TaskSnapshot]) -> bool:
    """Return True when an active run has ongoing recovery tasks or active workers/slots."""
    if obs.summary.state not in {RunLifecycleState.RUNNING, RunLifecycleState.PENDING}:
        return False
    if any(t.state.strip().lower() in (ACTIVE_TASK_STATES | PENDING_TASK_STATES) for t in tasks):
        return True
    return any(w.state.is_active for w in obs.workers) or bool(obs.live_slots)


def _resolve_banner_spec(
    obs: RunObservation,
    tasks: Sequence[TaskSnapshot],
) -> tuple[str, str, str, str] | None:
    """Return `(title, header_style, detail_style, custody_style)` or None if clean."""
    in_doubt = obs.summary.state is RunLifecycleState.IN_DOUBT
    is_terminal_failed = obs.summary.state is RunLifecycleState.FAILED
    failed_tasks = [t for t in tasks if t.state.strip().lower() in FAILED_TASK_STATES]
    unresolved_records = [r for r in obs.problem_records if not r.resolved]
    unresolved_run_problems = [r for r in obs.run_problems if not r.resolved]
    has_unresolved_problems = bool(
        unresolved_records
        or (unresolved_run_problems and not obs.problem_records)
        or (obs.problems and not obs.problem_records and not obs.run_problems)
    )
    has_any_issue = bool(
        in_doubt
        or obs.failure_code
        or obs.failure_detail
        or obs.problems
        or obs.problem_records
        or obs.run_problems
        or obs.artifact_custody_failures
        or failed_tasks
    )
    if not has_any_issue:
        return None

    if in_doubt:
        return ("OWNERSHIP IN DOUBT", "bold yellow", "yellow", "bold yellow")
    if is_terminal_failed:
        return ("FAILURE", "bold white on red", "bold red", "bold red")

    resolved_only = (
        not has_unresolved_problems
        and not failed_tasks
        and not obs.artifact_custody_failures
        and not obs.failure_code
        and not obs.failure_detail
    )
    if resolved_only:
        return ("RESOLVED ISSUES", "yellow", "yellow", "bold yellow")
    if not obs.summary.state.is_terminal:
        title = "TASK ISSUES / RECOVERING" if is_run_recovering(obs, tasks) else "ACTIVE ISSUES"
        return (title, "bold yellow", "yellow", "bold yellow")
    return ("PROBLEMS & BLOCKERS", "bold yellow", "yellow", "bold yellow")


def _render_task_row(task: TaskSnapshot, *, non_terminal: bool, indent: str = "    ") -> Text:
    low = task.state.strip().lower()
    t_style = task_state_style(task.state, non_terminal=non_terminal)
    row = Text(indent)
    row.append(f"{_task_marker(task.state)} ", style=t_style)
    row.append(
        task.task_id,
        style="bold white" if low in (FAILED_TASK_STATES | ACTIVE_TASK_STATES) else "white",
    )
    row.append(" · ", style="dim")
    row.append(task.state, style=t_style)
    if task.actor_id and task.actor_id != task.task_id:
        row.append(f" ({task.actor_id})", style="dim")
    return row


def render_overview_status_section(obs: RunObservation, *, width: int = 100) -> list[Text]:
    """Render Overview issues, active recovery, ownership-in-doubt, or terminal failure banner."""
    del width
    tasks = collect_overview_tasks(obs)
    spec = _resolve_banner_spec(obs, tasks)
    if spec is None:
        return []

    title, header_style, detail_style, custody_style = spec
    in_doubt = obs.summary.state is RunLifecycleState.IN_DOUBT
    is_terminal_failed = obs.summary.state is RunLifecycleState.FAILED
    non_terminal_style = not is_terminal_failed
    header_tag = f" ({obs.failure_code})" if obs.failure_code else ""

    lines: list[Text] = [
        Text(""),
        Text(f"── {title}{header_tag} ────────────────────────", style=header_style),
    ]
    if in_doubt:
        lifecycle = (
            ("Execution closure", "execution_closed"),
            ("Accounting finalization", "accounting_final"),
            ("Cleanup", "cleanup_complete"),
        )
        for label, key in lifecycle:
            status = "confirmed" if obs.raw_status.get(key) is True else "unconfirmed"
            lines.append(Text(f"  {label} {status}", style="yellow"))
    if obs.failure_detail:
        for chunk in obs.failure_detail.splitlines():
            lines.append(Text(f"  {chunk}", style=detail_style))

    if tasks:
        lines.append(Text("  Tasks", style="bold white" if is_terminal_failed else "bold cyan"))
        for task in tasks:
            lines.append(_render_task_row(task, non_terminal=non_terminal_style, indent="    "))

    has_active_tasks = any(t.state.strip().lower() in ACTIVE_TASK_STATES for t in tasks)
    if not obs.summary.state.is_terminal and not has_active_tasks:
        active_labels = [w.worker_id for w in obs.workers if w.state.is_active]
        if not active_labels:
            active_labels = [s.slot_tag for s in obs.live_slots if s.slot_tag]
        if active_labels:
            lines.append(
                Text(f"    ↻ Active actors: {', '.join(dict.fromkeys(active_labels))}", style="bold cyan")
            )

    if obs.problem_records:
        for rec in obs.problem_records:
            prefix = (
                f"  ✓ {rec.task_id + ' · ' if rec.task_id else ''}"
                if rec.resolved
                else f"  ! {rec.task_id + ' · ' if rec.task_id else ''}"
            )
            lines.append(
                Text(
                    f"{prefix}{format_task_problem_line(rec)}",
                    style="dim" if rec.resolved else "bold yellow",
                )
            )
    elif obs.problems:
        for prob in obs.problems:
            lines.append(Text(f"  ! {prob}", style="bold yellow"))
    elif obs.run_problems:
        for prob in obs.run_problems:
            prefix = "✓" if prob.resolved else "!"
            parts = [p for p in (prob.task_id, prob.code) if p]
            head = " · ".join(parts)
            summary_txt = f"{head}: {prob.cause}" if head and prob.cause else (head or prob.cause or "problem")
            lines.append(
                Text(
                    f"  {prefix} {summary_txt}",
                    style="dim" if prob.resolved else "bold yellow",
                )
            )

    for failure in obs.artifact_custody_failures:
        lines.append(
            Text(
                f"  ! Artifact custody · {format_artifact_custody_summary(failure)}",
                style=custody_style,
            )
        )
    return lines


def render_tasks_status_section(obs: RunObservation, *, non_terminal: bool) -> list[Text]:
    """Render shared `Tasks` subsection with nested task problem lines."""
    if not obs.tasks:
        return []
    lines: list[Text] = [Text(""), Text("Tasks", style="bold cyan")]
    for task in obs.tasks:
        t_style = task_state_style(task.state, non_terminal=non_terminal)
        trow = Text(f"  {task.task_id} · ")
        trow.append(task.state, style=t_style)
        lines.append(trow)
        for rec in task.problems:
            lines.append(
                Text(
                    f"    {'✓' if rec.resolved else '!'} {format_task_problem_line(rec)}",
                    style="dim" if rec.resolved else "bold yellow",
                )
            )
    return lines


def render_problem_records_section(obs: RunObservation) -> list[Text]:
    """Render shared `Problems & blockers` subsection for secondary panels."""
    if not obs.problem_records:
        return []
    lines: list[Text] = [Text(""), Text("Problems & blockers", style="bold cyan")]
    for rec in obs.problem_records:
        task_tag = f"{rec.task_id} · " if rec.task_id else ""
        lines.append(
            Text(
                f"  {'✓' if rec.resolved else '!'} {task_tag}{format_task_problem_line(rec)}",
                style="dim" if rec.resolved else "bold yellow",
            )
        )
    return lines


def render_artifact_custody_section(obs: RunObservation, *, non_terminal: bool) -> list[Text]:
    """Render shared `Artifact custody` subsection respecting non-terminal warning styling."""
    if not obs.artifact_custody_failures:
        return []
    lines: list[Text] = [Text(""), Text("Artifact custody", style="bold cyan")]
    if not obs.outputs and obs.outputs_availability is FieldAvailability.AVAILABLE:
        lines.append(Text("  0 published outputs", style="dim"))
    custody_style = "bold yellow" if non_terminal else "bold red"
    for failure in obs.artifact_custody_failures:
        lines.append(
            Text(f"  ! {format_artifact_custody_summary(failure)}", style=custody_style)
        )
    return lines


def render_overview_tasks_progress(obs: RunObservation) -> list[Text]:
    """Render compact task rows under Recent Progress when no issues banner was emitted."""
    tasks = collect_overview_tasks(obs)
    if not tasks:
        return []
    non_terminal = obs.summary.state is not RunLifecycleState.FAILED
    lines = [Text("  Tasks", style="bold white")]
    lines.extend(_render_task_row(task, non_terminal=non_terminal, indent="    ") for task in tasks)
    return lines
