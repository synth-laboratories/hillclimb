"""Render customer-safe readback projections: direct custody, private services, scorer, and trials."""

from __future__ import annotations

from typing import Any, Optional

from rich.text import Text

from ..autoresearch.comparison import ComparisonTerminalState
from ..direct_sandboxes import DirectSandboxDirectory, DirectSandboxReadState
from ..private_services import PrivateServiceDirectory, PrivateServiceRecord
from ..scorer_readiness import ScorerDeploymentRecord, ScorerDeploymentState, ScorerReadinessDirectory
from ..trial_comparisons import TrialComparisonDirectory, TrialComparisonReceipt
from ..tui_model import format_optional_duration, format_optional_number, format_optional_usd

__all__ = [
    "render_direct_sandbox_lines",
    "render_private_service_lines",
    "render_scorer_readiness_lines",
    "render_trial_comparison_lines",
    "render_unified_readback_sections",
]


def _truncate_all(lines: list[Text], width: int) -> list[Text]:
    cap = max(1, width)
    for line in lines:
        line.truncate(cap, overflow="ellipsis")
    return lines


def _render_directory_issue(title: str, directory: Any, *, width: int) -> list[Text]:
    state: DirectSandboxReadState = directory.state
    refusal = getattr(directory, "refusal_code", None)
    if state is DirectSandboxReadState.REFUSED and refusal:
        issue = f"Refused · {refusal}"
    elif state is DirectSandboxReadState.REFUSED:
        issue = "Refused"
    else:
        issue = state.value.replace("_", " ").capitalize()
    return _truncate_all(
        [Text(title, style="bold cyan"), Text(f"  {issue}", style="yellow")],
        width,
    )


def _directory_suffix(directory: Any) -> str:
    tags: list[str] = []
    if directory.state is DirectSandboxReadState.STALE:
        tags.append("stale")
    if directory.is_empty:
        tags.append("empty")
    return "".join(f" · {tag}" for tag in tags)


def _bool_token(value: Optional[bool]) -> str:
    if value is True:
        return "yes"
    if value is False:
        return "no"
    return "—"


def _signed_delta(value: Optional[float]) -> str:
    if value is None:
        return "—"
    return f"{value:+.4f}"


def render_direct_sandbox_lines(
    directory: DirectSandboxDirectory | None,
    *,
    width: int,
    compact: bool = False,
) -> list[Text]:
    if directory is None:
        return []
    if directory.state not in (DirectSandboxReadState.AVAILABLE, DirectSandboxReadState.STALE):
        return _render_directory_issue("Direct sandbox custody", directory, width=width)

    count = f"{len(directory.items)}{'+' if directory.truncated else ''} records"
    lines = [Text(f"Direct sandbox custody · {count}{_directory_suffix(directory)}", style="bold cyan")]
    if not compact:
        if directory.is_empty:
            lines.append(Text("  Empty", style="dim"))
        for item in directory.items:
            lines.append(Text(f"  {item.resource_id}", style="magenta"))
            lines.append(Text(f"    {item.provider} · {item.scope} scope · Phase {item.phase}"))
            lines.append(Text(f"    Owner {item.owner_actor_id} · Offer {item.offer_id}", style="dim"))
            if item.refusal is not None:
                lines.append(Text(f"    Refusal {item.refusal}", style="yellow"))
            if item.created_at is not None:
                lines.append(Text(f"    Created {item.created_at}", style="dim"))
            if item.expires_at is not None:
                lines.append(Text(f"    Expires {item.expires_at}", style="dim"))
        if directory.truncated:
            cursor = f" · next_after {directory.next_after}" if directory.next_after else ""
            lines.append(Text(f"  Partial page{cursor}", style="dim"))
    return _truncate_all(lines, width)


def _service_detail_lines(svc: PrivateServiceRecord) -> list[Text]:
    lines: list[Text] = [
        Text(f"  {svc.service_id} · {svc.name}:{svc.port}", style="magenta"),
        Text(f"    {svc.provider} · Owner {svc.owner_actor_id}", style="dim"),
        Text(f"    Resource {svc.resource_id}", style="dim"),
        Text(
            f"    Publication {svc.publication_status.value} · Custody {svc.custody_phase or '—'}",
            style="white",
        ),
    ]
    probe_bits = [f"Probe {svc.probe_health.value}"]
    if svc.probe_refusal:
        probe_bits.append(f"({svc.probe_refusal})")
    if svc.probe_observed_at:
        probe_bits.append(f"@ {svc.probe_observed_at}")
    probe_style = "yellow" if svc.probe_health.value in {"unhealthy", "degraded", "refused", "stale"} else "white"
    lines.append(Text(f"    {' '.join(probe_bits)}", style=probe_style))

    absence_bits = [f"Provider {svc.provider_absence.value}"]
    if svc.provider_absence_checked_at:
        absence_bits.append(f"@ {svc.provider_absence_checked_at}")
    lines.append(Text(f"    {' '.join(absence_bits)}", style="dim"))

    acct_bit = f"Accounting {svc.accounting_state.value}"
    if svc.accounting_final is not None:
        acct_bit += f" (final={_bool_token(svc.accounting_final)})"
    td_bit = f"Teardown {svc.teardown_state.value}"
    if svc.revoked_at:
        td_bit += f" · revoked {svc.revoked_at}"
    if svc.teardown_confirmed_at:
        td_bit += f" · confirmed {svc.teardown_confirmed_at}"
    lines.append(Text(f"    {acct_bit} · {td_bit}", style="dim"))

    if svc.refusal_code:
        lines.append(Text(f"    Refusal {svc.refusal_code}", style="yellow"))
    for inv in svc.invocations:
        lines.extend(_invocation_lines(inv))
    return lines


def _invocation_lines(inv: Any) -> list[Text]:
    style = "yellow" if inv.state.value in {"in_doubt", "refused"} else "bright_cyan"
    rows = [
        Text(f"    Invocation {inv.invocation_id} · {inv.state.value}", style=style),
        Text(f"      Accounting {inv.accounting_state.value}", style="dim"),
    ]
    if inv.result_ref:
        rows.append(Text(f"      Result {inv.result_ref}", style="dim"))
    if inv.refusal_code:
        rows.append(Text(f"      Refusal {inv.refusal_code}", style="yellow"))
    return rows


def render_private_service_lines(
    directory: PrivateServiceDirectory | None,
    *,
    width: int,
    compact: bool = False,
) -> list[Text]:
    if directory is None:
        return []
    if directory.state not in (DirectSandboxReadState.AVAILABLE, DirectSandboxReadState.STALE):
        return _render_directory_issue("Private sandbox services", directory, width=width)

    count = f"{len(directory.items)}{'+' if directory.truncated else ''} services"
    lines = [Text(f"Private sandbox services · {count}{_directory_suffix(directory)}", style="bold cyan")]
    if compact:
        for svc in directory.items[:4]:
            inv_tag = f" · inv {svc.invocations[-1].state.value}" if svc.invocations else ""
            lines.append(
                Text(
                    f"  {svc.name}:{svc.port} · Pub {svc.publication_status.value}"
                    f" · Custody {svc.custody_phase or '—'} · Probe {svc.probe_health.value}"
                    f" · Acct {svc.accounting_state.value} · Provider {svc.provider_absence.value}{inv_tag}",
                    style="white",
                )
            )
        for inv in directory.invocations[:3]:
            lines.extend(_invocation_lines(inv))
        if directory.truncated:
            cursor = f" · next_after {directory.next_after}" if directory.next_after else ""
            lines.append(Text(f"  Partial page{cursor}", style="dim"))
        return _truncate_all(lines, width)

    if directory.is_empty:
        lines.append(Text("  Empty", style="dim"))
    for svc in directory.items:
        lines.extend(_service_detail_lines(svc))
    for inv in directory.invocations:
        lines.extend(_invocation_lines(inv))
    if directory.truncated:
        cursor = f" · next_after {directory.next_after}" if directory.next_after else ""
        lines.append(Text(f"  Partial page{cursor}", style="dim"))
    return _truncate_all(lines, width)


def _scorer_state_style(state: ScorerDeploymentState) -> str:
    if state is ScorerDeploymentState.READY:
        return "bold green"
    if state in {
        ScorerDeploymentState.PLACEMENT_REJECTED,
        ScorerDeploymentState.BUILD_FAILED,
        ScorerDeploymentState.READINESS_FAILED,
        ScorerDeploymentState.INVALID_SCORE,
        ScorerDeploymentState.REFUSED,
    }:
        return "bold red"
    return "yellow"


def _scorer_detail_lines(rec: ScorerDeploymentRecord) -> list[Text]:
    lines: list[Text] = [
        Text(f"  {rec.pool_id}:{rec.task_id} · State {rec.state.value}", style=_scorer_state_style(rec.state)),
        Text(
            f"    Revision {rec.deployment_revision or '—'} · Build {rec.build_digest or '—'}",
            style="white",
        ),
    ]
    meta_bits: list[str] = []
    if rec.deployment_id:
        meta_bits.append(f"Deployment {rec.deployment_id}")
    if rec.interface_mode:
        meta_bits.append(f"Mode {rec.interface_mode}")
    if rec.provider:
        meta_bits.append(f"Provider {rec.provider}")
    if rec.package_digest:
        meta_bits.append(f"Package {rec.package_digest}")
    if rec.source_content_hash:
        meta_bits.append(f"Source {rec.source_content_hash}")
    if meta_bits:
        lines.append(Text(f"    {' · '.join(meta_bits)}", style="dim"))
    if rec.error_code or rec.stage or rec.failure_detail:
        err_bits = []
        if rec.error_code:
            err_bits.append(f"Error {rec.error_code}")
        if rec.stage:
            err_bits.append(f"Stage {rec.stage}")
        if rec.failure_detail:
            err_bits.append(rec.failure_detail)
        lines.append(Text(f"    {' · '.join(err_bits)}", style="yellow"))
    if rec.updated_at:
        lines.append(Text(f"    Updated {rec.updated_at}", style="dim"))
    return lines


def render_scorer_readiness_lines(
    directory: ScorerReadinessDirectory | None,
    *,
    width: int,
    compact: bool = False,
) -> list[Text]:
    if directory is None:
        return []
    if directory.state not in (DirectSandboxReadState.AVAILABLE, DirectSandboxReadState.STALE):
        return _render_directory_issue("Scorer readiness", directory, width=width)

    count = f"{len(directory.items)}{'+' if directory.truncated else ''} deployments"
    lines = [Text(f"Scorer readiness · {count}{_directory_suffix(directory)}", style="bold cyan")]
    if compact:
        for rec in directory.items[:4]:
            err_tag = f" · Error {rec.error_code}" if rec.error_code else ""
            lines.append(
                Text(
                    f"  {rec.pool_id}:{rec.task_id} · State {rec.state.value}"
                    f" · Rev {rec.deployment_revision or '—'} · Digest {rec.build_digest or '—'}{err_tag}",
                    style=_scorer_state_style(rec.state),
                )
            )
        if directory.truncated:
            cursor = f" · next_after {directory.next_after}" if directory.next_after else ""
            lines.append(Text(f"  Partial page{cursor}", style="dim"))
        return _truncate_all(lines, width)

    if directory.is_empty:
        lines.append(Text("  Empty", style="dim"))
    for rec in directory.items:
        lines.extend(_scorer_detail_lines(rec))
    if directory.truncated:
        cursor = f" · next_after {directory.next_after}" if directory.next_after else ""
        lines.append(Text(f"  Partial page{cursor}", style="dim"))
    return _truncate_all(lines, width)


def _trial_state_style(state: ComparisonTerminalState | None) -> str:
    if state is ComparisonTerminalState.IMPROVED:
        return "bold green"
    if state in {ComparisonTerminalState.FAILED, ComparisonTerminalState.TIMED_OUT}:
        return "bold red"
    if state in {
        ComparisonTerminalState.NO_IMPROVEMENT,
        ComparisonTerminalState.CANCELED,
        ComparisonTerminalState.UNKNOWN_CHARGE,
    }:
        return "yellow"
    return "white"


def _trial_detail_lines(trial: TrialComparisonReceipt) -> list[Text]:
    state_label = trial.terminal_state.value if trial.terminal_state is not None else "pending"
    verdict_label = trial.promotion_verdict or ("promoted" if trial.promoted is True else "—")
    lines: list[Text] = [
        Text(
            f"  Trial {trial.trial_id} · State {state_label} · Verdict {verdict_label}",
            style=_trial_state_style(trial.terminal_state),
        ),
        Text(
            f"    Parent {trial.parent_trial_id or '—'} ({trial.parent_status})"
            f" · Child {trial.child_run_id or '—'} ({trial.child_status})"
            + (f" · Winner {trial.winner}" if trial.winner else ""),
            style="white",
        ),
    ]
    lim = trial.limits
    wall_max = float(lim.wall_time_seconds_max) if lim.wall_time_seconds_max is not None else None
    lines.append(
        Text(
            f"    Limits cost {format_optional_usd(lim.cost_used_usd)}/{format_optional_usd(lim.cost_usd_max)}"
            f" · wall {format_optional_duration(lim.wall_seconds_used)}/{format_optional_duration(wall_max)}"
            f" · tok {format_optional_number(lim.tokens_used)}/{format_optional_number(lim.tokens_max)}"
            f" · evals {format_optional_number(lim.evaluations_used)}/{format_optional_number(lim.evaluations_max)}",
            style="dim",
        )
    )
    obj = trial.objective
    lines.append(
        Text(
            f"    Objective {obj.name} ({obj.direction})"
            f" · pub {format_optional_number(obj.baseline_public_score)}→{format_optional_number(obj.candidate_public_score)}"
            f" ({_signed_delta(obj.public_delta)})"
            f" · heldout {format_optional_number(obj.baseline_heldout_score)}→{format_optional_number(obj.candidate_heldout_score)}"
            f" ({_signed_delta(obj.heldout_delta)})",
            style="bright_cyan",
        )
    )
    if any(
        val is not None
        for val in (obj.significance_threshold, obj.case_coverage, obj.ci95_lower, obj.ci95_upper)
    ):
        lines.append(
            Text(
                f"    Uncertainty threshold {format_optional_number(obj.significance_threshold)}"
                f" · coverage {format_optional_number(obj.case_coverage)}"
                f" · CI95 [{format_optional_number(obj.ci95_lower)}, {format_optional_number(obj.ci95_upper)}]",
                style="dim",
            )
        )
    lines.append(
        Text(
            f"    Accounting final={_bool_token(trial.accounting_final)}"
            f" · Cleanup {_bool_token(trial.cleanup_complete)}"
            + (f" · Refusal {trial.refusal_reason}" if trial.refusal_reason else ""),
            style="yellow" if trial.refusal_reason else "dim",
        )
    )
    for k, v in trial.retained_digests[:6]:
        lines.append(Text(f"    Digest {k}={v or '—'}", style="dim"))
    if trial.evidence_links:
        ev = ", ".join(f"{k}={v}" for k, v in trial.evidence_links[:6])
        lines.append(Text(f"    Evidence {ev}", style="dim"))
    return lines


def render_trial_comparison_lines(
    directory: TrialComparisonDirectory | None,
    *,
    width: int,
    compact: bool = False,
) -> list[Text]:
    if directory is None:
        return []
    if directory.state not in (DirectSandboxReadState.AVAILABLE, DirectSandboxReadState.STALE):
        return _render_directory_issue("AR-SINGLE trial comparisons", directory, width=width)

    count = f"{len(directory.items)}{'+' if directory.truncated else ''} trials"
    lines = [Text(f"AR-SINGLE trial comparisons · {count}{_directory_suffix(directory)}", style="bold cyan")]
    if compact:
        for trial in directory.items[:4]:
            state_label = trial.terminal_state.value if trial.terminal_state is not None else "pending"
            verdict_label = trial.promotion_verdict or "—"
            score_txt = format_optional_number(
                trial.objective.candidate_heldout_score
                if trial.objective.candidate_heldout_score is not None
                else trial.objective.candidate_public_score
            )
            lines.append(
                Text(
                    f"  {trial.trial_id} · {state_label} · Verdict {verdict_label}"
                    f" · Parent {trial.parent_status} · Child {trial.child_status} · Score {score_txt}",
                    style=_trial_state_style(trial.terminal_state),
                )
            )
        if directory.truncated:
            cursor = f" · next_after {directory.next_after}" if directory.next_after else ""
            lines.append(Text(f"  Partial page{cursor}", style="dim"))
        return _truncate_all(lines, width)

    if directory.is_empty:
        lines.append(Text("  Empty", style="dim"))
    for trial in directory.items:
        lines.extend(_trial_detail_lines(trial))
    if directory.truncated:
        cursor = f" · next_after {directory.next_after}" if directory.next_after else ""
        lines.append(Text(f"  Partial page{cursor}", style="dim"))
    return _truncate_all(lines, width)


def render_unified_readback_sections(
    obs: Any,
    *,
    width: int,
    compact: bool = False,
) -> list[list[Text]]:
    """Return non-empty rendered readback sections (custody, services, scorer, trials)."""
    sections: list[list[Text]] = []
    for lines in (
        render_direct_sandbox_lines(getattr(obs, "direct_sandboxes", None), width=width, compact=compact),
        render_private_service_lines(getattr(obs, "private_services", None), width=width, compact=compact),
        render_scorer_readiness_lines(getattr(obs, "scorer_readiness", None), width=width, compact=compact),
        render_trial_comparison_lines(getattr(obs, "trial_comparisons", None), width=width, compact=compact),
    ):
        if lines:
            sections.append(lines)
    return sections
