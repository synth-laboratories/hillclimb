"""Shared run readback for Rex's swarm preview, activity and findings."""

from __future__ import annotations

import json
import math
import textwrap
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

from rich.text import Text

from ..evaluation_progress import format_evaluation_progress
from ..tui_model import (
    ForgeTrial,
    RhodesEvaluation,
    RunLifecycleState,
    RunObservation,
    RunProblem,
    SwarmActorUsage,
    SwarmFinding,
    SwarmServiceEvidence,
    format_usd_measured,
)
from .overview_status import task_state_style

_PUBLICATION = {"draft", "pending", "failed", "published"}
_MAX_ITEMS = 100
_MAX_REPLAY_BYTES = 262144


def _label(value: object, limit: int = 160) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join("".join(c for c in value if c.isprintable() or c.isspace()).split())[:limit]


def _count(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _aggregate_score(item: Mapping[str, object]) -> float | None:
    aggregate = item.get("aggregate")
    raw = aggregate.get("score") if isinstance(aggregate, Mapping) else None
    return float(raw) if type(raw) in (float, int) and math.isfinite(raw) else None


def parse_swarm_findings(raw: object, *, recovered: bool = False) -> tuple[SwarmFinding, ...]:
    if not isinstance(raw, list):
        return ()
    findings: dict[str, SwarmFinding] = {}
    for row in raw[-_MAX_ITEMS:]:
        if not isinstance(row, Mapping):
            continue
        identity = _label(row.get("finding_id"))
        task = _label(row.get("task_id"))
        title = _label(row.get("title"))
        publication = _label(row.get("publication"))
        evidence = _label(row.get("evidence_id"))
        artifact = _label(row.get("artifact_id"))
        operation = _label(row.get("operation_id"))
        if not (identity and task and title and publication in _PUBLICATION):
            continue
        if publication == "published" and (recovered or not artifact):
            continue
        if recovered and not evidence:
            continue
        review = _label(row.get("review")) if publication == "published" and row.get("review_receipt_id") else ""
        findings[operation or identity] = SwarmFinding(
            finding_id=identity, task_id=task, title=title, publication=publication,
            evidence_id=evidence or None, artifact_id=artifact or None,
            operation_id=operation or None, review=review or None,
            problem=_label(row.get("problem")) or None, recovered=recovered,
        )
    return tuple(findings.values())


def parse_swarm_actors(allocation: object) -> tuple[SwarmActorUsage, ...]:
    if not isinstance(allocation, Mapping) or not isinstance(actors := allocation.get("actors"), list):
        return ()
    result = []
    for actor in actors[:_MAX_ITEMS]:
        if not isinstance(actor, Mapping) or not (actor_id := _label(actor.get("actor_id"))):
            continue
        assignment = actor.get("inference_assignment")
        assignment = assignment if isinstance(assignment, Mapping) else {}
        usage = actor.get("usage")
        usage = usage if isinstance(usage, Mapping) else {}
        charge = usage.get("charge")
        amount = charge.get("amount") if isinstance(charge, Mapping) else None
        try:
            cost = float(amount) if isinstance(amount, (str, int, float)) else None
        except ValueError:
            cost = None
        if cost is not None and not (0 <= cost < float("inf")):
            cost = None
        model_time_ms = _count(usage.get("model_time_ms"))
        output = _count(usage.get("output_tokens"))
        input_tokens = _count(usage.get("input_tokens"))
        result.append(SwarmActorUsage(
            actor_id=actor_id, role=_label(actor.get("role")) or "actor",
            model=_label(assignment.get("model")) or None,
            effort=_label(assignment.get("effort")) or None,
            calls=_count(usage.get("calls")),
            tokens=input_tokens + output if input_tokens is not None and output is not None else None,
            output_tokens_per_second=output * 1000 / model_time_ms if output is not None and model_time_ms else None,
            cost_usd=cost,
        ))
    return tuple(result)


def parse_swarm_tasks(tasks: object) -> tuple[tuple[str, str], ...]:
    if not isinstance(tasks, Mapping) or not isinstance(items := tasks.get("items"), list):
        return ()
    return tuple(
        (task_id, _label(item.get("state")) or "unreported")
        for item in items[:_MAX_ITEMS]
        if isinstance(item, Mapping) and (task_id := _label(item.get("task_id") or item.get("id")))
    )


def parse_swarm_services(report: object, result: object, run: Mapping[str, object]) -> SwarmServiceEvidence:
    report = report if isinstance(report, Mapping) and report.get("run_id") == run.get("run_id") else {}
    result = result if isinstance(result, Mapping) and result.get("run_id") == run.get("run_id") else {}
    evaluations = report.get("evaluations")
    parsed_evaluations = None
    if isinstance(evaluations, list):
        parsed_evaluations = tuple(
            RhodesEvaluation(
                evaluation_id=evaluation_id, status=_label(item.get("status")) or "unreported",
                revisions=tuple(
                    (kind, value) for kind in ("policy", "evaluator", "dataset")
                    if (value := _label(item.get(f"{kind}_revision_id")))
                ),
                attestation_digest=_label(item.get("attestation_digest")) or None,
                score=_aggregate_score(item),
            )
            for item in evaluations[-_MAX_ITEMS:]
            if isinstance(item, Mapping) and (evaluation_id := _label(item.get("evaluation_id")))
        )
    tree = result.get("attempt_tree")
    tree = tree if isinstance(tree, Mapping) and tree.get("run_id") in (None, run.get("run_id")) else {}
    trials = tree.get("attempts")
    parsed_trials = None
    if tree.get("state") == "available" and isinstance(trials, list):
        rows = []
        for item in trials[-_MAX_ITEMS:]:
            if not isinstance(item, Mapping) or not isinstance(trial := item.get("trial"), Mapping):
                continue
            trial_id, revision = _label(trial.get("record_id")), _label(trial.get("revision"))
            if not trial_id or not revision:
                continue
            parent = item.get("parent_trial")
            scores, reviews = item.get("scores"), item.get("reviews")
            rows.append(ForgeTrial(
                trial_id=trial_id, revision=revision, state=_label(item.get("state")) or "unreported",
                parent_id=_label(parent.get("record_id")) or None if isinstance(parent, Mapping) else None,
                arm=_label(item.get("arm")) or None,
                score_count=len(scores) if isinstance(scores, list) else 0,
                review_count=len(reviews) if isinstance(reviews, list) else 0,
            ))
        parsed_trials = tuple(rows)
    lineage = result.get("lineage") or report.get("lineage")
    lineage = lineage if isinstance(lineage, Mapping) else {}
    inherited = lineage.get("inherited_artifacts")
    forge_status = _label(tree.get("reason") or tree.get("state"))
    if not forge_status and run.get("result_available") is False:
        forge_status = "Retained trials unavailable in current run result"
    return SwarmServiceEvidence(
        evaluations=parsed_evaluations, forge_trials=parsed_trials, forge_status=forge_status or None,
        parent_run=_label(lineage.get("parent_run_id")) or None,
        inherited_artifact_count=len(inherited) if isinstance(inherited, list) else None,
    )


def load_swarm_evidence(path: Path, run_id: str) -> tuple[SwarmFinding, ...]:
    with path.open("rb") as stream:
        data = stream.read(_MAX_REPLAY_BYTES + 1)
    if len(data) > _MAX_REPLAY_BYTES:
        raise ValueError("Swarm evidence replay exceeds the size limit")
    doc = json.loads(data)
    if (not isinstance(doc, dict) or doc.get("schema") != "hillclimb.swarm-evidence.v1"
            or doc.get("run_id") != run_id):
        raise ValueError("Swarm evidence replay must match the selected run")
    findings = parse_swarm_findings(doc.get("findings"), recovered=True)
    if not findings:
        raise ValueError("Swarm evidence replay contains no valid recovered findings")
    return findings


def with_swarm_evidence(obs: RunObservation, evidence: Sequence[SwarmFinding]) -> RunObservation:
    # Live publication receipts supersede matching recovered evidence.
    findings = {finding.finding_id: finding for finding in (*evidence, *obs.swarm_findings)}
    return replace(obs, swarm_findings=tuple(findings.values()))


def is_swarm_findings_run(obs: RunObservation) -> bool:
    profile = obs.raw_status.get("profile")
    variant = obs.raw_status.get("variant")
    general = (
        isinstance(variant, Mapping) and variant.get("id") == "swarms.general"
        and isinstance(profile, Mapping) and profile.get("program_id") == "swarms_v2"
    )
    # Numeric objectives keep the existing public/sealed candidate view.
    return bool((general or obs.swarm_findings) and obs.summary.best_score is None
                and not any(item.metric is not None for item in obs.objectives))


def swarm_program_label(obs: RunObservation) -> str:
    profile = obs.raw_status.get("profile")
    if not isinstance(profile, Mapping) or not (program := _label(profile.get("program_id"))):
        return ""
    version = _label(profile.get("program_version"))
    return f"{program} v{version}" if version else program


def swarm_findings_summary(obs: RunObservation) -> str:
    findings = obs.swarm_findings
    parts = [f"{len(findings)} tracked findings"] if findings else []
    if findings:
        labels = {"draft": "draft", "pending": "pending publication",
                  "failed": "failed to publish", "published": "published"}
        for stage, label in labels.items():
            if count := sum(item.publication == stage for item in findings):
                parts.append(f"{count} {label}")
        if reviewed := sum(item.review is not None for item in findings):
            parts.append(f"{reviewed} reviewed")
        if any(item.recovered for item in findings):
            parts.append("includes recovered evidence")
    elif obs.observation_resources.get("outputs") == "available":
        parts.append(f"{len(obs.outputs)} published outputs")
    if obs.task_states:
        parts.append(f"{len(obs.task_states)} tasks")
    return " · ".join(parts)


def _wrap_panel_lines(
    text: str,
    *,
    width: int,
    indent: str,
    continuation_indent: str | None = None,
    style: str = "",
) -> list[Text]:
    """Word-wrap text cleanly to `width` without ellipsis truncation."""
    eff_width = max(24, width)
    cont = continuation_indent if continuation_indent is not None else indent
    chunks = textwrap.wrap(
        text,
        width=eff_width,
        initial_indent=indent,
        subsequent_indent=cont,
        break_long_words=True,
        break_on_hyphens=False,
    )
    if not chunks:
        return [Text(indent, style=style)]
    return [Text(chunk, style=style) for chunk in chunks]


def render_run_problem_lines(
    prob: RunProblem,
    *,
    indent: str,
    width: int,
    include_task: bool = False,
    non_terminal: bool = False,
) -> list[Text]:
    """Render one sanitized RunProblem with wrapped header, full cause, doubt marker, and reference."""
    eff_width = max(24, width)
    if prob.upstream_code and prob.upstream_status is not None:
        upstream = f"{prob.upstream_code} · HTTP {prob.upstream_status}"
    elif prob.upstream_code:
        upstream = prob.upstream_code
    elif prob.upstream_status is not None:
        upstream = f"HTTP {prob.upstream_status}"
    else:
        upstream = ""
    if prob.code and upstream and upstream != prob.code:
        code_part = f"{prob.code} ({upstream})"
    else:
        code_part = prob.code or upstream or "problem"

    header_parts: list[str] = []
    if include_task and prob.task_id:
        header_parts.append(prob.task_id)
    header_parts.append(code_part)
    origin = "/".join(part for part in (prob.source, prob.stage) if part)
    if origin:
        header_parts.append(origin)
    if prob.in_doubt:
        header_parts.append("in doubt")

    sev_style = (
        "bold red"
        if not non_terminal and prob.severity in {"error", "critical", "fatal"}
        else "bold yellow"
    )
    cause_indent = indent + "  "
    out = _wrap_panel_lines(
        "! " + " · ".join(header_parts),
        width=eff_width,
        indent=indent,
        continuation_indent=cause_indent,
        style=sev_style,
    )
    if prob.cause:
        out.extend(
            _wrap_panel_lines(
                prob.cause,
                width=eff_width,
                indent=cause_indent,
                continuation_indent=cause_indent,
                style="yellow",
            )
        )
    if prob.reference:
        out.extend(
            _wrap_panel_lines(
                f"ref {prob.reference}",
                width=eff_width,
                indent=cause_indent,
                continuation_indent=cause_indent,
                style="dim",
            )
        )
    return out


def render_swarm_findings(obs: RunObservation, *, width: int) -> list[Text]:
    rows = [Text("Findings & review", style="bold cyan")]
    summary = swarm_findings_summary(obs)
    if summary:
        rows.append(Text(f"  {summary}", style="dim"))
    for finding in obs.swarm_findings:
        status = {"draft": "Draft", "pending": "Publication pending",
                  "failed": "Publication failed", "published": "Published"}[finding.publication]
        if finding.recovered:
            status = f"Recovered draft · {status}" if finding.publication != "draft" else "Recovered draft"
        rows.append(Text(f"  {finding.title} · {status}", style="yellow" if finding.publication == "failed" else ""))
        if finding.problem:
            rows.append(Text(f"    {finding.problem}", style="yellow"))
        detail = [finding.task_id, finding.evidence_id, finding.artifact_id, finding.operation_id]
        if finding.review:
            detail.append(f"Review {finding.review}")
        rows.append(Text("    " + " · ".join(value for value in detail if value), style="dim"))
    rows.extend(render_swarm_services(obs, width=width))
    active_problems = tuple(prob for prob in obs.run_problems if not prob.resolved)
    known_tasks = {task for task, _ in obs.task_states}
    problems_by_task: dict[str, list[RunProblem]] = {}
    unattached_problems: list[RunProblem] = []
    for prob in active_problems:
        if prob.task_id and prob.task_id in known_tasks:
            problems_by_task.setdefault(prob.task_id, []).append(prob)
        else:
            unattached_problems.append(prob)
    is_terminal_failed = obs.summary.state is RunLifecycleState.FAILED
    if obs.task_states:
        rows.append(Text("Tasks", style="bold cyan"))
        for task, state in obs.task_states:
            task_style = task_state_style(state, non_terminal=not is_terminal_failed)
            rows.append(Text(f"  {task} · {state}", style=task_style if task_style != "white" else ""))
            for prob in problems_by_task.get(task, ())[:4]:
                rows.extend(
                    render_run_problem_lines(
                        prob,
                        indent="    ",
                        width=width,
                        include_task=False,
                        non_terminal=not is_terminal_failed,
                    )
                )
    if unattached_problems:
        rows.append(Text("Blockers", style="bold red" if is_terminal_failed else "bold yellow"))
        for prob in unattached_problems[:8]:
            rows.extend(
                render_run_problem_lines(
                    prob,
                    indent="  ",
                    width=width,
                    include_task=True,
                    non_terminal=not is_terminal_failed,
                )
            )
    if obs.objectives:
        rows.append(Text("Objectives", style="bold cyan"))
        rows.extend(
            line
            for item in obs.objectives
            for line in _wrap_panel_lines(
                f"{item.title or item.id} · {item.verdict or item.status or 'unreported'}",
                width=width,
                indent="  ",
                continuation_indent="    ",
            )
        )
    return rows


def render_swarm_services(obs: RunObservation, *, width: int) -> list[Text]:
    services = obs.swarm_services
    rows = [Text("Rhodes · evaluations", style="bold cyan")]
    if obs.evaluation_progress is not None:
        rows.append(Text(f"  {format_evaluation_progress(obs.evaluation_progress)}"))
    if services.evaluations is None:
        rows.append(Text("  Evaluation records unavailable", style="dim"))
    elif not services.evaluations:
        rows.append(Text("  No evaluations recorded", style="dim"))
    else:
        for evaluation in services.evaluations:
            score = "" if evaluation.score is None else f" · reported score {evaluation.score:.4g}"
            rows.append(Text(f"  {evaluation.evaluation_id} · {evaluation.status}{score}"))
            for kind, revision in evaluation.revisions:
                rows.append(Text(f"    {kind} revision {revision}", style="dim"))
            if evaluation.attestation_digest:
                rows.append(Text(f"    Attestation {evaluation.attestation_digest}", style="dim"))
    rows.append(Text("Forge · trial lineage", style="bold cyan"))
    if services.parent_run:
        rows.append(Text(f"  Parent run {services.parent_run}"))
    if services.inherited_artifact_count is not None:
        rows.append(Text(f"  {services.inherited_artifact_count} inherited artifacts", style="dim"))
    if services.forge_trials is None:
        rows.append(Text(f"  {services.forge_status or 'Trial records unavailable'}", style="dim"))
    elif not services.forge_trials:
        rows.append(Text("  No trials recorded", style="dim"))
    else:
        for trial in services.forge_trials:
            title = f"  {trial.trial_id}@{trial.revision} · {trial.state}"
            if trial.arm:
                title += f" · {trial.arm}"
            rows.append(Text(title))
            detail = f"    {trial.score_count} score records · {trial.review_count} reviews"
            if trial.parent_id:
                detail += f" · parent {trial.parent_id}"
            rows.append(Text(detail, style="dim"))
    rows.append(Text("Artifacts · custody", style="bold cyan"))
    if not obs.outputs:
        status = "No published outputs" if obs.observation_resources.get("outputs") == "available" else "Output records unavailable"
        rows.append(Text(f"  {status}", style="dim"))
    for output in obs.outputs:
        state = "Published" if output.publication == "available" else (output.publication or "state unreported")
        rows.append(Text(f"  {output.name} · {state}"))
        if output.path_or_id:
            rows.append(Text(f"    {output.path_or_id}", style="dim"))
        if output.revision_id:
            rows.append(Text(f"    Revision {output.revision_id}", style="dim"))
        if output.digest_sha256:
            rows.extend(
                _wrap_panel_lines(
                    f"SHA-256 {output.digest_sha256}",
                    width=width,
                    indent="    ",
                    continuation_indent="      ",
                    style="dim",
                )
            )
    return rows


def render_swarm_actor_usage(obs: RunObservation, *, width: int, fields: str | None = None) -> list[Text]:
    if not obs.swarm_actors:
        return []
    active_actor_ids: set[str] = set()
    for worker in obs.workers:
        if worker.state.is_active:
            wid = worker.worker_id.strip()
            if wid:
                active_actor_ids.add(wid)
                active_actor_ids.add(wid.partition("/")[0].strip())
    rows = [Text("Actor usage", style="bold cyan")]
    order = fields.split(",") if fields else ("calls", "tokens", "tps", "cost", "model")
    for actor in obs.swarm_actors:
        is_active = actor.actor_id in active_actor_ids
        if actor.calls is None:
            calls_label = ""
        elif actor.calls == 0 and is_active:
            calls_label = "0 settled calls (pending)"
        else:
            calls_label = f"{actor.calls} calls"
        values = {
            "model": " ".join(value for value in (actor.model, actor.effort) if value),
            "calls": calls_label,
            "tokens": f"{actor.tokens:,} tokens" if actor.tokens is not None else "",
            "cost": format_usd_measured(actor.cost_usd) if actor.cost_usd is not None else "",
            "tps": f"{actor.output_tokens_per_second:.1f} avg out tok/s" if actor.output_tokens_per_second is not None else "",
        }
        details = [values[field.strip()] for field in order if values.get(field.strip())]
        rows.extend(
            _wrap_panel_lines(
                " · ".join((actor.actor_id, actor.role, *details)),
                width=width,
                indent="  ",
                continuation_indent="    ",
            )
        )
    return rows
