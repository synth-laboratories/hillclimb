"""Compact run cards over the same observation as the full panels."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence

from rich.text import Text

from ..ar_phase import ARPhase
from ..candidate_handoff import WALL_DRAIN_REASON
from ..domain.run_projection import SpendCertainty, project_run
from ..evaluation_progress import format_evaluation_progress
from ..launcher import OptimizerType
from ..objective_measurements import accepted_objective_series
from ..objectives import ObjectiveKind
from ..spend_authority import format_spend_authority_detail, project_effective_spend
from ..temper_boxes import BoxPhase
from ..tui_model import (
    LimitDimension,
    RunLifecycleState,
    RunObservation,
    RunProblem,
    RunSummary,
    format_optional_duration,
    format_usd_measured,
)
from ..tui_problems import (
    format_artifact_custody_summary,
    format_preview_blocker,
    select_preview_blocker,
)
from .research import trial_preview
from .candidates import best_public_candidate, public_candidates
from .presentation_model import resolve_visual_profile
from .research import trial_preview
from .run_header import (
    effective_limits,
    extract_pause_reason,
    format_ar_phase,
    format_drain_status,
    format_gateway_objective_score,
    format_reported_rollout_scores,
    format_run_spend,
    metric_sparkline,
    missing_objective_label,
    objective_baseline_label,
    observation_status_note,
    run_closure_warnings,
)
from .specialty_evidence import specialty_evidence
from .swarm_panels import (
    is_swarm_findings_run,
    swarm_findings_summary,
    swarm_program_label,
)

_STOP_LABELS = {
    "wall_time_seconds_max": "Wall-time limit reached",
    "verification_time_reserved": "Search ended to reserve time for sealed verification",
    WALL_DRAIN_REASON: "Finished in wall-time drain window",
    "pause_retention_seconds_max": "Pause retention limit reached",
    "cost_usd_max": "Spend limit reached",
    "tokens_max": "Token limit reached",
    "evaluations_max": "Evaluation limit reached",
}


def _temper_box_status(observation: RunObservation) -> str:
    phases = Counter(box.phase.strip().lower() for box in observation.temper_boxes)
    phases[BoxPhase.COOLDOWN] += phases.pop("cooling", 0)
    known_phases = (*BoxPhase, "disabled")
    phases["unknown"] = sum(count for phase, count in phases.items() if phase not in known_phases)
    status = [f"{phases[phase]} {phase}" for phase in (*known_phases, "unknown") if phases[phase]]
    fires = sum(box.fire_count for box in observation.temper_boxes)
    status.append(f"{fires} {'fire' if fires == 1 else 'fires'}")
    return "Temper " + " · ".join(status)


def _format_preview_blocker(
    problems: Sequence[RunProblem], *, width: int, wrap: bool = False,
) -> str:
    first = problems[0]
    if first.code and first.upstream_code and first.upstream_code != first.code:
        code_part = f"{first.code} ({first.upstream_code})"
    else:
        code_part = first.code or first.upstream_code or ""
    head = " · ".join(part for part in (first.task_id, code_part) if part)
    prefix = f"{head}: " if head else ""
    doubt_tag = " [in doubt]" if first.in_doubt else ""
    more_tag = f" (+{len(problems) - 1} more)" if len(problems) > 1 else ""
    cause_txt = first.cause
    if wrap:
        return f"{prefix}{cause_txt}{doubt_tag}{more_tag}".strip()
    budget = width - 2 - len(prefix) - len(doubt_tag) - len(more_tag)
    if budget < 8:
        return f"{head}{doubt_tag}{more_tag}".strip()
    if cause_txt and len(cause_txt) > budget:
        cause_txt = f"{cause_txt[: max(1, budget - 1)].rstrip()}…"
    return f"{prefix}{cause_txt}{doubt_tag}{more_tag}".strip()


def render_run_preview(
    summary: RunSummary,
    observation: RunObservation | None,
    *,
    width: int = 100,
    one_line: bool = False,
    stack_details: bool = False,
    selected: bool = False,
    fields: Sequence[str] | None = None,
    now_epoch_s: float | None = None,
) -> list[Text]:
    heading = Text(f"{'▸ ' if selected else '  '}{summary.origin.badge}  {summary.display_state.upper()}  ", style="bold cyan")
    heading.append(summary.run_reference, style="bold" if selected else "")
    if not summary.controls_enabled:
        heading.append(" · read-only", style="yellow")
    if summary.label and not one_line:
        heading.append(f" · {summary.label}", style="dim")
    if observation and not one_line and (program := swarm_program_label(observation)):
        heading.append(f" · {program}", style="dim")

    evidence = specialty_evidence(observation) if observation is not None else None
    if fields is None:
        if evidence is not None:
            profile = resolve_visual_profile("preview", algorithm=summary.algorithm_id, run_id=summary.run_id)
            fields = tuple(dict.fromkeys(("temper_boxes", *profile.fields[:profile.max_fields])))
        else:
            fields = (
                ("objective", "trial", "limits", "temper_boxes") if stack_details
                else ("temper_boxes", "objective", "trial", "limits", "sandbox")
            )
    specialty = evidence.preview(fields) if evidence is not None else ""

    details = Text()
    phase = ""
    if observation is None:
        values = {
            "objective": "Objective unavailable · summary only",
            "limits": f"Spend {format_usd_measured(summary.spent_usd)} / {format_usd_measured(summary.cap_usd)}",
        }
        if summary.best_score is not None:
            values["objective"] = f"best {summary.best_score:.4f} · metric unreported · summary only"
    else:
        proj = project_run(observation, now_epoch_s=now_epoch_s)
        objective = observation.objectives[0] if observation.objectives else None
        primary_id = proj.primary_objective.objective_id or "reward"
        is_qualitative = (
            objective is not None
            and objective.kind is ObjectiveKind.OEQ
            and objective.metric is None
        )
        points = accepted_objective_series(observation.objective_measurements, primary_id)
        history = list(proj.primary_objective.accepted_values)
        minimize = proj.primary_objective.minimize
        if is_swarm_findings_run(observation):
            objective_text = swarm_findings_summary(observation) or "Findings unavailable"
        elif is_qualitative and objective is not None:
            q_name = objective.title or objective.id
            q_status = objective.status or ("resolved" if objective.verdict else "open")
            objective_text = f"{q_name} · {q_status}"
            if objective.verdict:
                objective_text += f" · {objective.verdict}"
        else:
            if objective is not None:
                name = objective.metric.name if objective.metric else objective.id
                objective_text = f"{name} {'↓' if minimize else '↑'}"
            else:
                objective_text = ""
            if history:
                best = min(history) if minimize else max(history)
                chart = metric_sparkline(history, max_points=8)
                if objective_text:
                    objective_text += " · "
                if points and all(point.kind == "baseline" for point in points):
                    label = objective_baseline_label(
                        points[-1].split, specialty=summary.optimizer_type is OptimizerType.SPECIALTY,
                    )
                    objective_text += f"{label} {best:.4f}"
                else:
                    objective_text += f"best {best:.4f} {chart}"
                if points and any(point.kind == "promotion" for point in points):
                    objective_text += f" · {points[-1].split}"
            else:
                if objective is not None:
                    score = format_gateway_objective_score(observation, objective.id) or (
                        "no accepted score" if summary.state.is_terminal else "awaiting accepted score"
                    )
                    objective_text += f" · {score}"
                else:
                    objective_text = missing_objective_label(observation)

        if best_public := best_public_candidate(observation, public_candidates(observation)):
            if not history and objective is not None:
                if summary.state.is_terminal:
                    pending = "no accepted score"
                else:
                    pending = "sealed pending" if observation.requires_public_episode_count else "accepted pending"
                objective_text = f"public best {best_public.score:.4f} · {pending}"
            else:
                objective_text += f" · public best {best_public.score:.4f}"

        limits = {limit.dimension: limit for limit in effective_limits(observation, now_epoch_s=now_epoch_s)}
        spend = limits.get(LimitDimension.SPEND)
        wall = limits.get(LimitDimension.WALL_TIME)
        spend_proj = project_effective_spend(observation, spend)
        limit_text = f"Spend {format_run_spend(observation)} / {format_usd_measured(spend.cap if spend else None)}"
        raw_charge = observation.raw_status.get("charge")
        unfinalized = (not spend_proj.charge_final) and (
            proj.spend.certainty is SpendCertainty.LOWER_BOUND
            or observation.raw_status.get("accounting_final") is False
            or (isinstance(raw_charge, Mapping) and raw_charge.get("final") is False)
        )
        if unfinalized and (
            is_swarm_findings_run(observation) or observation.summary.state is RunLifecycleState.PAUSED
        ):
            limit_text += " (provisional)"
        if spend_proj.has_separate_guard_usage and (spend_detail := format_spend_authority_detail(spend_proj)):
            limit_text += f" · {spend_detail}"
        if wall is not None:
            limit_text += f" · Wall {format_optional_duration(wall.used)} / {format_optional_duration(wall.cap)}"
        if observation.pause_drain_seconds is not None:
            limit_text += f" · Drain {format_optional_duration(observation.pause_drain_seconds)}"
        backends = sorted({slot.sandbox_backend for slot in observation.live_slots if slot.sandbox_id and slot.sandbox_backend})
        values = {
            "objective": objective_text,
            "trial": trial_preview(observation.research),
            "limits": limit_text,
            "sandbox": f"Sandbox {', '.join(backends)}" if backends else "",
        }
        if "temper_boxes" in fields:
            if observation.temper_boxes:
                values["temper_boxes"] = _temper_box_status(observation)
            elif observation.temper_boxes_reported:
                values["temper_boxes"] = "Temper · none configured"

    pause_notice: str | None = None
    if observation and not summary.is_draining:
        eff_pause_reason = observation.pause_reason or extract_pause_reason(observation)
        if eff_pause_reason:
            pause_prefix = "Pausing" if summary.display_state == "pausing" else "Paused"
            pause_sep = ": " if ":" in eff_pause_reason else " · "
            pause_notice = f"{pause_prefix}{pause_sep}{eff_pause_reason}"

    if summary.pause_pending and summary.display_state == "pausing":
        pause_before_update = False
        if observation:
            relevant = [event.kind for event in observation.events if event.kind in {
                "run.paused", "run.resumed", "run.slot_progress",
            }]
            pause_before_update = "run.paused" in relevant and relevant[-1] == "run.slot_progress"
        details.append(
            "Worker updates received after pause request" if pause_before_update else "Waiting for admitted work to finish",
            style="yellow",
        )
    if summary.is_draining:
        if details:
            details.append(" · ", style="dim")
        details.append(format_drain_status(summary), style="yellow")
    elif summary.stop_reason and summary.stop_reason != "completed":
        if details:
            details.append(" · ", style="dim")
        details.append(_STOP_LABELS.get(summary.stop_reason, summary.stop_reason.replace("_", " ")), style="yellow")
    if observation and observation.summary.state.is_terminal and observation.ar_phase is not None:
        last_phase = format_ar_phase(observation)
        if last_phase and (not details or observation.ar_phase is not ARPhase.SEARCH):
            if details:
                details.append(" · ", style="dim")
            details.append(last_phase, style="cyan")
    finding_problem = next(
        (finding.problem for finding in observation.swarm_findings if finding.publication == "failed" and finding.problem),
        None,
    ) if observation else None
    active_run_problems = (
        tuple(p for p in observation.run_problems if not p.resolved) if observation else ()
    )
    preview_blocker = select_preview_blocker(observation.problem_records) if observation else None
    custody_failures = observation.artifact_custody_failures if observation else ()
    blocker_line: str | None = None
    if observation and (failure := (observation.failure_detail or finding_problem or "").strip()):
        blocker_line = failure.splitlines()[0]
    elif active_run_problems:
        blocker_line = f"Blocker: {_format_preview_blocker(active_run_problems, width=width, wrap=stack_details and not one_line)}"
    elif preview_blocker is not None:
        blocker_line = f"Blocker: {format_preview_blocker(preview_blocker, max_chars=None if (stack_details and not one_line) else max(40, width - 16))}"
    custody_text: str | None = None
    if observation and custody_failures:
        outputs_prefix = f"{len(observation.outputs)} outputs · " if not observation.outputs else ""
        custody_text = (
            f"{outputs_prefix}Artifact custody: "
            f"{format_artifact_custody_summary(custody_failures[0], max_chars=None if (stack_details and not one_line) else max(40, width - 24))}"
        )
    if observation and not details and not pause_notice and not blocker_line and "objective" in fields and not summary.state.is_terminal:
        progress = observation.evaluation_progress
        if progress is not None and progress.phase in {"preparing_policy", "public_eval", "sealed_verification"}:
            phase = format_evaluation_progress(progress)
        elif observation.ar_phase is ARPhase.SEED or not observation.live_slots:
            phase = format_ar_phase(observation)
        elif observation.live_slots:
            slot = observation.live_slots[0]
            if slot.sandbox_phase == "preparing" or slot.last_action == "starting sandbox…":
                phase = "Setting up sandbox"
            elif slot.sandbox_phase == "verifying":
                phase = "Sealed evaluation"
            elif slot.turns or slot.output_tokens:
                phase = "Actor working"

    warnings = run_closure_warnings(observation) if observation else ()
    status_note = observation_status_note(observation, now_epoch_s=now_epoch_s) if observation else None
    rollouts = format_reported_rollout_scores(observation) if observation and "objective" in fields else ""

    if stack_details:
        import textwrap

        eff_width = max(24, width)

        def _append_wrapped(target: list[Text], text: str, *, style: str = "") -> None:
            chunks = textwrap.wrap(
                text,
                width=eff_width,
                initial_indent="  ",
                subsequent_indent="    ",
                break_long_words=True,
                break_on_hyphens=False,
            )
            if not chunks:
                return
            target.extend(Text(chunk, style=style) for chunk in chunks)

        rows = [heading]
        blocker_style = "red" if summary.state is RunLifecycleState.FAILED else "yellow"
        if blocker_line and summary.state.is_terminal:
            _append_wrapped(rows, blocker_line, style=blocker_style)
        if status_note:
            _append_wrapped(rows, status_note, style="yellow")
        for field in fields:
            if value := values.get(field):
                _append_wrapped(rows, value, style="bold" if field in {"objective", "temper_boxes"} else "")
            if field == "objective" and rollouts:
                _append_wrapped(rows, rollouts, style="dim")
        if specialty:
            _append_wrapped(rows, specialty, style="cyan")
        if pause_notice:
            _append_wrapped(rows, pause_notice, style="yellow")
        if details or phase:
            if details:
                rows.append(Text("  ") + details)
            else:
                _append_wrapped(rows, phase, style="dim")
        if blocker_line and not summary.state.is_terminal:
            _append_wrapped(rows, blocker_line, style=blocker_style)
        if custody_text:
            _append_wrapped(rows, custody_text, style="bold yellow")
        for warning in warnings:
            _append_wrapped(rows, warning, style="yellow")
        return rows

    if pause_notice:
        if details:
            details.append(" · ", style="dim")
        details.append(pause_notice, style="yellow")
    blocker_style = "red" if summary.state is RunLifecycleState.FAILED else "yellow"
    if blocker_line:
        if details:
            details.append(" · ", style="dim")
        details.append(blocker_line, style=blocker_style)
    if custody_text:
        if details:
            details.append(" · ", style="dim")
        details.append(custody_text, style="bold yellow")

    if status_note:
        warnings = (status_note, *warnings)
    if warnings:
        warning_text = Text(" · ".join(warnings), style="yellow")
        if details:
            warning_text.append(" · ", style="dim")
            warning_text.append_text(details)
        details = warning_text
    if specialty:
        if details:
            details.append(" · ", style="dim")
        details.append(specialty, style="cyan")
    for field in fields:
        if value := values.get(field):
            if details:
                details.append(" · ", style="dim")
            details.append(value, style="bright_cyan" if field == "objective" else "dim")
        if field == "objective" and rollouts:
            if details:
                details.append(" · ", style="dim")
            details.append(rollouts, style="dim")
    phase_suffix = f"{' · ' if details else ''}{phase}"
    available = width - (heading.cell_len + 3 if one_line else 2)
    if phase and details.cell_len + len(phase_suffix) <= available:
        details.append(phase_suffix, style="dim")
    if one_line and details:
        heading.append(" · ", style="dim")
        heading.append_text(details)
    rows = [heading] if one_line or not details else [heading, Text("  ") + details]
    for row in rows:
        row.truncate(width, overflow="ellipsis")
    return rows


def render_run_preview_panel(
    observation: RunObservation, *, width: int = 100, fields: Sequence[str] | None = None,
) -> list[Text]:
    return render_run_preview(observation.summary, observation, width=width, stack_details=True, fields=fields)
