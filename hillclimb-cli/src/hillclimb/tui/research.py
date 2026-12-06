"""Render the authoritative AR research projection alongside existing run panes."""

from __future__ import annotations

from collections.abc import Mapping

from rich.text import Text

from ..evaluation_progress import EvaluationProgress, format_evaluation_progress
from ..tui_model import RunObservation
from .run_header import metric_sparkline


def _label(value: object) -> str:
    return "".join(char for char in str(value or "") if char.isprintable())


def recent_trials(research: Mapping) -> list[dict]:
    trials = research.get("trials") or {}
    return sorted(trials.values(), key=lambda row: (row.get("started_at", 0), row["id"]), reverse=True)


def _trial_plan(research: Mapping, trial: Mapping) -> dict:
    experiment = (research.get("experiments") or {}).get(trial.get("experiment_id"), {})
    return next((plan for plan in experiment.get("revisions", ()) if plan["revision"] == trial.get("plan_revision")), {})


def trial_preview(research: Mapping) -> str:
    trials = recent_trials(research)
    if not trials:
        return ""
    trial = next((trial for trial in trials if trial.get("status") != "running"), trials[0])
    return _trial_label(research, trial)


def _trial_label(research: Mapping, trial: Mapping) -> str:
    plan = _trial_plan(research, trial)
    title = _label(plan.get("title") or "Exploratory")
    status = _label(trial.get("status")).replace("_", " ")
    text = f"Trial {trial['id']} · {title} · {status}"
    if (metric := (trial.get("metrics") or {}).get(plan.get("objective_id"))) and metric["value"] is not None:
        text += f" · {metric['numerator']}/{metric['denominator']}"
        if type(baseline := plan.get("baseline_value")) in (int, float):
            text += f" ({(metric['value'] - baseline) * 100:+.1f} pp)"
    elif type(score := trial.get("score")) in (int, float):
        text += f" · public {score:.4f}"
        if plan.get("objective_id") == "primary" and type(baseline := plan.get("baseline_value")) in (int, float):
            text += f" ({score - baseline:+.4f})"
    return text


def trial_detail_lines(research: Mapping, trial: Mapping) -> list[Text]:
    plan = _trial_plan(research, trial)
    rows = [Text(f"Trial {trial['id']} · {_label(plan.get('title') or 'Exploratory')}", "bold cyan")]
    if plan:
        choice = "preregistered" if trial.get("explicit_experiment") else "legacy implicit link"
        rows.append(Text(f"Plan {_label(trial.get('experiment_id'))} r{plan['revision']} · {choice}"))
        rows.append(Text(f"Hypothesis · {_label(plan['hypothesis'])}"))
        rows.append(Text(f"Decision rule · {_label(plan['decision_rule'])}"))
        baseline_id = _label(plan.get("baseline_trial_id"))
        baseline_value = plan.get("baseline_value")
        measurement = plan.get("baseline_measurement")
        value_text = ""
        if measurement is not None:
            numerator, denominator = measurement["numerator"], measurement["denominator"]
            value_text = f" · {numerator}/{denominator} ({baseline_value:.1%})" if denominator else " · 0 eligible episodes"
        elif type(baseline_value) in (int, float):
            value_text = f" · {baseline_value:.4f}"
        elif baseline_id:
            value_text = " · objective value unavailable"
        label = f"trial {baseline_id}" if baseline_id else _label(plan["baseline_policy_sha256"])
        rows.append(Text(f"Baseline · {label}{value_text}"))
        if source := plan.get("derived_from"):
            rows.append(Text(f"Derived from · {_label(source['run_id'])} / {_label(source['finding_id'])}", "cyan"))
    rows.append(Text(f"Policy · {_label(trial.get('policy_sha256'))}"))
    rows.append(Text(f"Suite · {_label(trial.get('suite_sha256'))}"))
    state = _label(trial.get("status")).replace("_", " ")
    if type(score := trial.get("score")) in (int, float):
        state += f" · Public reward {score:.4f} · {trial['episodes']} episodes"
    rows.append(Text(f"State · {state}"))
    if trial.get("detail"):
        rows.append(Text(_label(trial["detail"]), "yellow"))
    for key, metric in (trial.get("metrics") or {}).items():
        count = f"{metric['numerator']}/{metric['denominator']}"
        rows.append(Text(f"{_label(key)} · {count} · {_label(metric.get('authority')).replace('_', ' ')}"))
    if verification := trial.get("verification"):
        score = verification.get("score")
        rows.append(Text(f"Sealed · {verification['state']}" + (f" · {score:.4f}" if score is not None else "")))
    for finding in research.get("findings") or ():
        if finding.get("trial_id") == trial["id"]:
            rows.append(Text(f"{_label(finding.get('verdict'))} · {_label(finding.get('disposition'))} · {_label(finding.get('text'))}"))
    if plan and trial.get("status") != "running" and not trial.get("finding_ids"):
        rows.append(Text("Finding pending", "dim"))
    return rows


def render_research_lines(obs: RunObservation, *, width: int = 100) -> list[Text]:
    research = obs.research
    if not research:
        return [Text("Research state awaiting data", style="dim")]
    objectives = research.get("objectives") or {}
    points = research.get("measurements") or []
    tasks = research.get("tasks") or {}
    messages = research.get("message_counts") or {}
    rows = [
        Text(f"Inbox · {messages.get('stored', 0)} stored · {messages.get('read', 0)} read · {messages.get('acted', 0)} acted"),
    ]
    trials = recent_trials(research)
    trial_rows = [
        Text(f"  {_trial_label(research, trial)}" + (" · finding" if trial.get("finding_ids") else ""))
        for trial in trials
    ]
    if trials:
        planned = sum(bool(trial.get("explicit_experiment")) for trial in trials)
        legacy = sum(bool(trial.get("experiment_id")) and not trial.get("explicit_experiment") for trial in trials)
        scored = sum(trial.get("status") == "scored" for trial in trials)
        reviewed = sum(bool(trial.get("finding_ids")) for trial in trials)
        rows += [Text(), Text(f"Trials · {len(trials)} total · {planned} preregistered · {scored} scored · {reviewed} with findings", "bold cyan")]
        if legacy:
            rows.append(Text(f"  {legacy} historical trial links inferred from active plans", "dim"))
        rows.extend(trial_rows[:5])
    if handoffs := research.get("handoffs"):
        rows += [Text(), Text("Inherited findings", "bold cyan")]
        for handoff in handoffs:
            source = handoff["source"]
            linked = handoff.get("trial_ids", [])
            scored = sum(research["trials"].get(trial, {}).get("status") == "scored" for trial in linked)
            rows.append(Text(
                f"  {_label(source['run_id'])} / {_label(source['finding_id'])} · {len(linked)} linked trials · {scored} scored"
            ))
    rows += [Text(), Text("Research objectives", "bold cyan")]
    primary = objectives.get("primary")
    if isinstance(primary, Mapping):
        rows.append(Text(f"  {_label(primary.get('title'))} · selection · sealed", "bold"))
    milestones = research.get("milestones") or {}
    for key, objective in objectives.items():
        if key == "primary" or not isinstance(objective, Mapping):
            continue
        history = [
            p for p in points if isinstance(p, Mapping) and p.get("objective_id") == key
            and p.get("authority") == "evaluator"
        ]
        values = [float(p["value"]) for p in history if type(p.get("value")) in (int, float)]
        line = f"  {_label(objective.get('title'))} · {_label(objective.get('state'))}"
        latest = history[-1] if history else None
        if latest is not None:
            if type(latest.get("value")) in (float, int):
                line += f" · {latest['value']:.1%} ({latest['numerator']}/{latest['denominator']})"
            elif latest.get("denominator") == 0:
                line += " · 0 eligible episodes"
        elif objective.get("state") != "proposed":
            line += " · awaiting evaluation"
        target = objective.get("target")
        if type(target) in (float, int):
            line += f" · target {target:.0%}"
        if values:
            line += f" · {metric_sparkline(values, max_points=12)}"
        rows.append(Text(line, "green" if objective.get("state") == "completed" else ""))
        if (parent := objectives.get(objective.get("parent_id"))) and parent is not primary:
            rows.append(Text(f"    Under {_label(parent.get('title'))}", "dim"))
        if formula := _label(objective.get("formula")):
            rows.append(Text(f"    Public · {formula}", "dim"))
        if (achieved := milestones.get(key)) and achieved.get("value") is not None:
            rows.append(Text(f"    Target reached · {achieved['value']:.1%} ({achieved['numerator']}/{achieved['denominator']})", "green"))
        provisional = next((
            p for p in reversed(points) if isinstance(p, Mapping) and p.get("objective_id") == key
            and p.get("authority") == "actor_public_report" and type(p.get("value")) in (int, float)
            and (latest is None or p.get("policy_sha256") != latest.get("policy_sha256"))
        ), None)
        if provisional is not None:
            rows.append(Text(f"    Worker report · {provisional['value']:.1%} ({provisional['numerator']}/{provisional['denominator']})", "yellow"))

    if tasks:
        rows += [Text(), Text("Tasks", "bold cyan")]
        for task in tasks.values():
            if isinstance(task, Mapping):
                actor = _label(task.get("actor"))
                text = f"  {_label(task.get('title'))} · {_label(task.get('state'))}"
                if actor:
                    text += f" · {actor}"
                rows.append(Text(text))
    active = [
        progress for raw in (research.get("evaluations") or {}).values()
        if (progress := EvaluationProgress.parse(raw)) is not None and progress.phase not in {"settled", "failed", "timed_out"}
    ]
    if active:
        rows += [Text(), Text("Active evaluations", "bold cyan")]
        rows.extend(Text(f"  {item.split} · {format_evaluation_progress(item)}") for item in active)
    if notes := research.get("coordination"):
        rows += [Text(), Text("Recent coordination", "bold cyan")]
        for message in notes[-6:]:
            if isinstance(message, Mapping):
                rows.append(Text(f"  {_label(message.get('sender'))} → {_label(message.get('recipient'))} · {_label(message.get('text'))}"))
    if findings := research.get("findings"):
        rows += [Text(), Text("Findings", "bold cyan")]
        for item in findings[-8:]:
            if isinstance(item, Mapping):
                rows.append(Text(f"  {_label(item.get('actor'))} · {_label(item.get('text'))}"))
                rows.append(Text(f"    {_label(item.get('evidence'))} · worker-reported", "dim"))
    if len(trials) > 5:
        rows += [Text(), Text("Earlier trials", "bold cyan")]
        rows.extend(trial_rows[5:])
    for row in rows:
        row.truncate(max(1, width), overflow="ellipsis")
    return rows
