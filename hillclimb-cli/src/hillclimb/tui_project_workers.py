"""Worker summary, worker counts, and sandbox table projections for `tui_project`."""

from __future__ import annotations

from collections.abc import Sequence

from rich.text import Text

from .domain.run_projection import (
    live_sandbox_uptime_seconds as _domain_live_sandbox_uptime_seconds,
)
from .domain.run_projection import project_worker_counts
from .spend_authority import format_actor_usage_line
from .tui.overview_status import (
    render_artifact_custody_section,
    render_problem_records_section,
    render_tasks_status_section,
)
from .tui_model import (
    ConnectionState,
    FieldAvailability,
    RunLifecycleState,
    RunObservation,
    RunOrigin,
    SandboxLifecycleState,
    SandboxSnapshot,
    format_optional_duration,
)
from .tui_project_lists import _sandbox_state_style, _short_ts

__all__ = [
    "_format_sandbox_state_cell",
    "_format_workers_counts_line",
    "_live_sandbox_uptime_seconds",
    "_render_sandbox_table_rows",
    "_truncate_sbx_cell",
    "render_workers_summary_lines",
]


def _live_sandbox_uptime_seconds(
    obs: RunObservation,
    sb: SandboxSnapshot,
    now_epoch_s: float | None,
) -> float | None:
    return _domain_live_sandbox_uptime_seconds(obs, sb, now_epoch_s=now_epoch_s)


def _format_workers_counts_line(obs: RunObservation) -> Text:
    wc = project_worker_counts(obs)
    seed_active = wc.seed_active
    seed_pending = wc.seed_state == "pending"
    has_seed = wc.seed_state is not None
    completed_count = wc.lanes_done
    active_count = wc.lanes_active
    pending_count = wc.lanes_pending
    total_lanes = wc.lanes_configured

    w_line = Text("  Workers  ", style="dim")
    if not seed_active and not seed_pending and pending_count == 0 and not has_seed:
        w_line.append(f"{active_count} active", style="bold green" if active_count > 0 else "dim")
        w_line.append(" · ", style="dim")
        w_line.append(f"{completed_count} completed", style="bright_cyan")
        w_line.append(f" ({total_lanes} total)", style="dim")
        return w_line

    parts: list[tuple[str, str]] = []
    if seed_active:
        parts.append(("seed active", "bold cyan"))
    elif seed_pending:
        parts.append(("seed pending", "yellow"))
    parts.append((f"{active_count} active", "bold green" if active_count > 0 else "dim"))
    if pending_count > 0:
        parts.append((f"{pending_count} pending", "yellow"))
    if completed_count > 0 or (pending_count == 0 and not seed_active and not seed_pending):
        parts.append((f"{completed_count} completed", "bright_cyan"))
    for idx, (text, style) in enumerate(parts):
        if idx > 0:
            w_line.append(" · ", style="dim")
        w_line.append(text, style=style)
    if total_lanes > 0:
        unit = "lanes" if has_seed else "total"
        w_line.append(f" ({total_lanes} {unit})", style="dim")
    return w_line


def _truncate_sbx_cell(value: str, max_chars: int) -> str:
    if len(value) <= max_chars:
        return value
    if max_chars <= 1:
        return value[:max_chars]
    return f"{value[: max_chars - 1]}…"


def _format_sandbox_state_cell(sb: SandboxSnapshot) -> tuple[str, str]:
    obs_tag = (sb.observation or "").strip().lower()
    if obs_tag == "contradicted":
        return f"{sb.state.value} (contradicted)", "bold red"
    if obs_tag == "unavailable":
        return f"{sb.state.value} (unavailable)", "bold yellow"
    return sb.state.value, _sandbox_state_style(sb.state)


def _render_sandbox_table_rows(
    obs: RunObservation,
    *,
    width: int,
    now_epoch_s: float | None,
    split_cpu_mem: bool,
) -> list[Text]:
    eff_width = max(24, width)
    stale_uptime = obs.connection_state is not ConnectionState.CONNECTED or obs.cached_snapshot
    if eff_width < 82:
        rows: list[Text] = []
        for sandbox in obs.sandboxes:
            state_txt, state_style = _format_sandbox_state_cell(sandbox)
            row = Text(f"  {sandbox.sandbox_id} · ", style="magenta")
            row.append(state_txt, style=state_style)
            role_actor = (
                f"{sandbox.role} ({sandbox.actor_id})"
                if sandbox.actor_id and sandbox.actor_id != sandbox.role
                else (sandbox.actor_id or sandbox.role)
            )
            details = Text(f"    {sandbox.provider} · {role_actor}", style="white")
            if sandbox.cpu_millis is not None:
                details.append(f" · {sandbox.cpu_millis / 1000:.1f}c")
            if sandbox.memory_bytes is not None:
                details.append(f" · {sandbox.memory_bytes / (1024 ** 3):.1f}G")
            uptime = _live_sandbox_uptime_seconds(obs, sandbox, now_epoch_s)
            if uptime is not None:
                up_str = format_optional_duration(uptime)
                if stale_uptime and not sandbox.state.is_terminal:
                    up_str = f"{up_str} (stale)"
                details.append(f" · up {up_str}")
            for line in (row, details):
                line.truncate(eff_width, overflow="ellipsis")
                rows.append(line)
            if split_cpu_mem and sandbox.image_digest:
                digest_line = Text(f"    Image {sandbox.image_digest}", style="dim")
                digest_line.truncate(eff_width, overflow="ellipsis")
                rows.append(digest_line)
        return rows

    max_sb = max((len(sb.sandbox_id) for sb in obs.sandboxes), default=10)
    max_actor = max((len(sb.actor_id) for sb in obs.sandboxes if sb.actor_id), default=5)
    max_role = max((len(sb.role) for sb in obs.sandboxes if sb.role), default=4)
    max_prov = max((len(sb.provider) for sb in obs.sandboxes if sb.provider), default=8)
    max_state = max((len(_format_sandbox_state_cell(sb)[0]) for sb in obs.sandboxes), default=10)
    sb_w = max(14, min(26, max_sb))
    actor_w = max(5, min(14, max_actor))
    role_w = max(4, min(10, max_role))
    prov_w = max(8, min(18, max_prov))
    state_w = max(10, min(24, max_state))
    spec_total = 13
    up_w = 7
    gaps = 7 if split_cpu_mem else 6
    total = 2 + gaps + sb_w + actor_w + role_w + prov_w + state_w + spec_total + up_w
    if total > eff_width:
        excess = total - eff_width
        shrink_sb = min(excess, max(0, sb_w - 16))
        sb_w -= shrink_sb
        excess -= shrink_sb
        if excess > 0:
            shrink_prov = min(excess, max(0, prov_w - 10))
            prov_w -= shrink_prov
            excess -= shrink_prov
        if excess > 0:
            shrink_actor = min(excess, max(0, actor_w - 7))
            actor_w -= shrink_actor

    rows = []
    if split_cpu_mem:
        header = Text(
            f"  {'SANDBOX':<{sb_w}} {'ACTOR':<{actor_w}} {'ROLE':<{role_w}} "
            f"{'PROVIDER':<{prov_w}} {'STATE':<{state_w}} {'CPU':<6} {'MEM':<6} {'UPTIME'}",
            style="bold",
        )
    else:
        header = Text(
            f"  {'SANDBOX':<{sb_w}} {'ACTOR':<{actor_w}} {'ROLE':<{role_w}} "
            f"{'PROVIDER':<{prov_w}} {'STATE':<{state_w}} {'SPEC':<13} {'UPTIME'}",
            style="bold",
        )
    header.truncate(eff_width, overflow="ellipsis")
    rows.append(header)

    for sb in obs.sandboxes:
        state_txt, sb_style = _format_sandbox_state_cell(sb)
        actor_txt = sb.actor_id or "—"
        up_txt = format_optional_duration(_live_sandbox_uptime_seconds(obs, sb, now_epoch_s))
        if stale_uptime and up_txt != "—" and not sb.state.is_terminal:
            up_txt = f"{up_txt} (stale)"
        srow = Text("  ")
        srow.append(f"{_truncate_sbx_cell(sb.sandbox_id, sb_w):<{sb_w}} ", style="magenta")
        srow.append(
            f"{_truncate_sbx_cell(actor_txt, actor_w):<{actor_w}} ",
            style="bright_cyan" if actor_txt != "—" else "dim",
        )
        srow.append(f"{_truncate_sbx_cell(sb.role, role_w):<{role_w}} ", style="white")
        srow.append(
            f"{_truncate_sbx_cell(sb.provider, prov_w):<{prov_w}} ",
            style="bright_white" if sb.provider != "—" else "dim",
        )
        srow.append(f"{_truncate_sbx_cell(state_txt, state_w):<{state_w}} ", style=sb_style)
        if split_cpu_mem:
            cpu_txt = f"{sb.cpu_millis / 1000:.1f}c" if sb.cpu_millis is not None else "—"
            mem_txt = f"{sb.memory_bytes / (1024 ** 3):.1f}G" if sb.memory_bytes is not None else "—"
            srow.append(f"{cpu_txt:<6} ", style="bright_cyan" if cpu_txt != "—" else "dim")
            srow.append(f"{mem_txt:<6} ", style="bright_cyan" if mem_txt != "—" else "dim")
        else:
            if sb.cpu_millis is not None and sb.memory_bytes is not None:
                spec_txt = f"{sb.cpu_millis / 1000:.1f}c / {sb.memory_bytes / (1024 ** 3):.1f}G"
            else:
                spec_txt = "—"
            srow.append(f"{spec_txt:<13} ", style="bright_cyan" if spec_txt != "—" else "dim")
        srow.append(up_txt, style="dim" if (up_txt == "—" or stale_uptime) else "white")
        srow.truncate(eff_width, overflow="ellipsis")
        rows.append(srow)
        if split_cpu_mem and sb.image_digest:
            digest_line = Text(f"    Image {sb.image_digest}", style="dim")
            digest_line.truncate(eff_width, overflow="ellipsis")
            rows.append(digest_line)
    return rows


def render_workers_summary_lines(
    obs: RunObservation,
    *,
    width: int = 100,
    worker_fields: str | None = None,
    evidence_fields: Sequence[str] | None = None,
    now_epoch_s: float | None = None,
) -> list[Text]:
    """Render live worker/lane swimlanes alongside sandboxes and explicit FieldAvailability."""
    from .tui.candidates import render_public_candidate_line
    from .tui.direct_sandbox_panel import render_unified_readback_sections
    from .tui.run_header import render_objective_lines, render_run_header_lines
    from .tui.sections import render_worker_attempts, render_worker_swimlanes
    from .tui.specialty_evidence import render_specialty_evidence
    from .tui.swarm_panels import (
        is_swarm_findings_run,
        render_run_problem_lines,
        render_swarm_actor_usage,
    )

    lines = [] if is_swarm_findings_run(obs) else render_objective_lines(obs, width, section_header=True)
    if public := render_public_candidate_line(obs, width=width):
        lines.append(public)
    if evidence := render_specialty_evidence(obs, width=width, fields=evidence_fields):
        lines.extend((Text(""), *evidence))
    if attempts := render_worker_attempts(obs, width=width):
        lines.append(Text(""))
        lines.extend(attempts)
    lines.append(Text(""))
    lines.extend(render_run_header_lines(
        obs,
        width=width,
        now_epoch_s=now_epoch_s,
        stack_limits=True,
        include_objectives=False,
        include_steps=False,
    ))
    if obs.pause_reason:
        pause_prefix = "Pausing" if obs.summary.display_state == "pausing" else "Paused"
        pause_line = Text(f"  {pause_prefix} · {obs.pause_reason}", style="bold yellow")
        pause_line.truncate(max(24, width), overflow="ellipsis")
        lines.append(pause_line)
    active_problems = tuple(prob for prob in obs.run_problems if not prob.resolved)
    is_terminal_failed = obs.summary.state is RunLifecycleState.FAILED
    if active_problems:
        lines.append(Text(""))
        lines.append(
            Text(
                f"Blockers ({len(active_problems)})",
                style="bold red" if is_terminal_failed else "bold yellow",
            )
        )
        for prob in active_problems[:8]:
            lines.extend(
                render_run_problem_lines(
                    prob,
                    indent="  ",
                    width=width,
                    include_task=True,
                    non_terminal=not is_terminal_failed,
                )
            )
    lines.append(Text(""))
    lines.extend(render_worker_swimlanes(
        obs, width=width, worker_fields=worker_fields, now_epoch_s=now_epoch_s,
    ))
    if usage := render_swarm_actor_usage(obs, width=width, fields=worker_fields):
        lines.extend((Text(""), *usage))
    if is_swarm_findings_run(obs):
        recent = [
            event for event in obs.events
            if event.timestamp or event.summary or event.kind.startswith(("run.", "objective.", "output."))
        ][-6:]
        if recent:
            lines.extend((Text(""), Text("Recent run activity", style="bold cyan")))
            for event in reversed(recent):
                parts = (f"#{event.seq}", _short_ts(event.timestamp), event.kind, event.summary)
                row = Text("  " + " · ".join(part for part in parts if part))
                row.truncate(width, overflow="ellipsis")
                lines.append(row)

    if obs.actor_usage:
        lines.extend((Text(""), Text("Actor usage", style="bold cyan")))
        for actor in obs.actor_usage:
            lines.append(Text(f"  {format_actor_usage_line(actor)}", style="white" if actor.calls else "dim"))

    lines.extend(render_tasks_status_section(obs, non_terminal=not is_terminal_failed))
    lines.extend(render_problem_records_section(obs))
    lines.extend(render_artifact_custody_section(obs, non_terminal=not is_terminal_failed))

    observed = {}
    for slot in obs.live_slots:
        if slot.sandbox_id:
            actor = f"{slot.slot_tag} [{slot.sandbox_phase}]" if slot.sandbox_phase else slot.slot_tag
            observed.setdefault((slot.sandbox_backend or "—", slot.sandbox_id), []).append(actor)
    if observed:
        lines.extend((Text(""), Text(f"Observed worker sandboxes ({len(observed)})", style="bold cyan")))
        for (backend, sandbox_id), tags in observed.items():
            row = Text(f"  {backend} · {', '.join(tags)} · {sandbox_id}", style="dim")
            row.truncate(max(24, width), overflow="ellipsis")
            lines.append(row)
    elif obs.summary.origin is RunOrigin.LOCAL_AR_BRIDGE and any(worker.state.is_active for worker in obs.workers):
        lines.append(Text("  Worker sandbox placement unreported", style="dim"))

    teardown_tag = f" · teardown: {obs.sandbox_teardown}" if obs.sandbox_teardown else ""
    sandbox_summary = obs.sandboxes_availability.value
    if obs.sandboxes_availability is FieldAvailability.AVAILABLE:
        active = sum(sb.state in (SandboxLifecycleState.READY, SandboxLifecycleState.RUNNING) for sb in obs.sandboxes)
        record_kind = "gateway records" if obs.summary.origin is RunOrigin.LOCAL_AR_BRIDGE else "records"
        sandbox_summary = f"{active} ready/running · {len(obs.sandboxes)} {record_kind}"
    lines.append(Text(""))
    sandbox_heading = "Actor sandboxes" if obs.direct_sandboxes is not None else "Sandboxes"
    sandbox_header = Text(
        f"── {sandbox_heading} ({sandbox_summary}{teardown_tag}) ──────────────────",
        style="bold cyan",
    )
    sandbox_header.truncate(max(24, width), overflow="ellipsis")
    lines.append(sandbox_header)
    if obs.sandboxes_availability is not FieldAvailability.AVAILABLE:
        lines.append(Text(f"  status: {obs.sandboxes_availability.value}", style="dim"))
    elif not obs.sandboxes:
        lines.append(Text("  none allocated", style="dim"))
    else:
        lines.extend(
            _render_sandbox_table_rows(
                obs,
                width=width,
                now_epoch_s=now_epoch_s,
                split_cpu_mem=True,
            )
        )
    for section in render_unified_readback_sections(obs, width=width):
        lines.extend((Text(""), *section))
    from .observation_visuals import render_observation_canvas_lines

    lens_lines = render_observation_canvas_lines(
        obs,
        width=width,
        tiers=("target", "joint"),
        include_core_metrics=False,
        now_epoch_s=now_epoch_s,
    )
    if lens_lines:
        lines.append(Text(""))
        lines.extend(lens_lines)
    return lines
