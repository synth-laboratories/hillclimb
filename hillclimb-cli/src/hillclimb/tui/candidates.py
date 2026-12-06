"""Candidate evidence presentation and pure parsing for the standalone run panel."""

from __future__ import annotations

import math
from dataclasses import dataclass

from rich.text import Text

from ..objective_measurements import accepted_objective_series
from ..tui_model import (
    RunLifecycleState,
    RunObservation,
    optional_finite_float,
)
from .evidence_fetcher import read_craftax_details
from .overview_status import (
    render_artifact_custody_section,
    render_problem_records_section,
    render_tasks_status_section,
)
from .run_header import _bar, metric_sparkline
from .specialty_evidence import render_specialty_evidence

__all__ = [
    "CraftaxDetails",
    "PublicCandidate",
    "best_public_candidate",
    "parse_craftax_details",
    "public_candidates",
    "read_craftax_details",
    "render_candidates_lines",
    "render_public_candidate_line",
]


@dataclass(frozen=True, slots=True)
class PublicCandidate:
    slot: str
    attempt: str
    score: float
    episodes: int | None


@dataclass(frozen=True, slots=True)
class CraftaxDetails:
    candidate: PublicCandidate
    mean_reward: float
    mean_achievements: float
    deaths: int
    achievement_counts: tuple[int, ...]


def public_candidates(obs: RunObservation) -> tuple[PublicCandidate, ...]:
    candidates: dict[tuple[str, str], PublicCandidate] = {}
    for item in (*obs.events, *obs.live_slots):
        slot, attempt, score, episodes = item.slot_tag, item.public_attempt, item.public_score, item.public_episodes
        if not slot or not attempt or score is None or not math.isfinite(score):
            continue
        if obs.requires_public_episode_count and not episodes:
            continue
        candidates[slot, attempt] = PublicCandidate(slot, attempt, score, episodes)
    if checkpoint := obs.best_public_checkpoint:
        key = checkpoint.slot_tag, checkpoint.attempt
        saved = PublicCandidate(*key, checkpoint.public_score, checkpoint.public_episodes)
        if key not in candidates:
            return (saved, *candidates.values())
        candidates[key] = saved
    return tuple(candidates.values())


def best_public_candidate(obs: RunObservation, candidates: tuple[PublicCandidate, ...]) -> PublicCandidate | None:
    if not candidates:
        return None
    minimize = bool(obs.objectives and obs.objectives[0].direction == "minimize")
    return (min if minimize else max)(candidates, key=lambda candidate: candidate.score)


def render_public_candidate_line(obs: RunObservation, *, width: int) -> Text | None:
    candidates = public_candidates(obs)
    best = best_public_candidate(obs, candidates)
    if best is None:
        return None
    line = Text("Public     ", style="bold yellow")
    line.append(f"best {best.score:.4f}", style="bold")
    if best.episodes:
        line.append(f" · {best.episodes} episodes", style="dim")
    checkpoint = obs.best_public_checkpoint
    if checkpoint is not None and (checkpoint.slot_tag, checkpoint.attempt) == (best.slot, best.attempt):
        if checkpoint.state in {"verified", "accepted"}:
            line.append(f" · #{best.attempt} {checkpoint.state}", style="green")
        elif checkpoint.state:
            line.append(f" · {checkpoint.state}", style="dim")
        else:
            line.append(" · unverified", style="dim")
    else:
        line.append(" · unverified", style="dim")
    if obs.requires_public_episode_count:
        bar, _ = _bar(max(0, min(1, best.score)))
        line.append(f" · {bar}", style="bold yellow")
    if len(candidates) > 1:
        chart = metric_sparkline([candidate.score for candidate in candidates], max_points=12)
        line.append(f" · {chart}", style="bright_yellow")
    line.truncate(width, overflow="ellipsis")
    return line


def parse_craftax_details(report: object, candidate: PublicCandidate) -> CraftaxDetails | None:
    if not isinstance(report, dict) or report.get("schema") != "cybernetics-rs.craftax-classic-rust-policy.summary.v1":
        return None
    score = optional_finite_float(report.get("score"), field_name="craftax.score")
    mean_reward = optional_finite_float(report.get("mean_reward"), field_name="craftax.mean_reward")
    mean_achievements = optional_finite_float(report.get("mean_achievements"), field_name="craftax.mean_achievements")
    deaths, rows = report.get("deaths"), report.get("per_episode")
    if (
        score is None or not math.isclose(score, candidate.score, abs_tol=1e-8)
        or mean_reward is None or mean_achievements is None
        or type(deaths) is not int or not isinstance(rows, list)
        or not candidate.episodes or report.get("episodes") != candidate.episodes or len(rows) != candidate.episodes
        or not 0 <= deaths <= len(rows)
    ):
        return None
    counts = [row.get("achievements") if isinstance(row, dict) else None for row in rows]
    if any(type(count) is not int or not 0 <= count <= 22 for count in counts):
        return None
    return CraftaxDetails(candidate, mean_reward, mean_achievements, deaths, tuple(counts))


def render_candidates_lines(
    obs: RunObservation, *, width: int = 100, details: CraftaxDetails | None = None,
) -> list[Text]:
    from .swarm_panels import (
        is_swarm_findings_run,
        render_swarm_findings,
        render_swarm_services,
        swarm_program_label,
    )

    if is_swarm_findings_run(obs):
        return render_swarm_findings(obs, width=width)
    rows = _render_candidate_scores(obs, width=width, details=details)
    if swarm_program_label(obs):
        rows.extend((Text(""), *render_swarm_services(obs, width=width)))
    return rows


def _render_candidate_scores(
    obs: RunObservation, *, width: int, details: CraftaxDetails | None,
) -> list[Text]:
    if specialty_rows := render_specialty_evidence(obs, width=width):
        for objective in obs.objectives:
            points = accepted_objective_series(obs.objective_measurements, objective.id)
            if not points:
                continue
            name = objective.metric.name if objective.metric is not None else objective.id
            trend = metric_sparkline([point.value for point in points], max_points=16)
            row = Text(f"  {name} · {points[-1].split} · {trend} {points[-1].value:.4f}", style="dim")
            row.truncate(width, overflow="ellipsis")
            specialty_rows.append(row)
        return specialty_rows

    candidates = public_candidates(obs)
    best = best_public_candidate(obs, candidates)
    if details is not None and details.candidate not in candidates:
        candidates = (details.candidate, *candidates)
        best = best_public_candidate(obs, candidates)
    rows = [Text("Best public candidate", style="bold cyan")]
    if best is None:
        rows.append(Text("  Awaiting a public evaluation", style="dim"))
    else:
        episodes = f" · {best.episodes} episodes" if best.episodes else ""
        rows.append(Text(f"  {best.score:.4f}{episodes} · {best.slot} #{best.attempt}", style="bold"))
        if details is not None and details.candidate == best:
            counts = details.achievement_counts
            with_achievements = sum(count > 0 for count in counts)
            bands = ((0, 4), (5, 9), (10, 14), (15, 19), (20, 22))
            distribution = [
                f"{low}–{high}: {sum(low <= count <= high for count in counts)}"
                for low, high in bands
            ]
            rows.extend((
                Text(f"  Mean achievements {details.mean_achievements:.2f}/episode"),
                Text(f"  Mean reward {details.mean_reward:.2f}"),
                Text(f"  Episodes with achievements {with_achievements}/{len(counts)} ({with_achievements / len(counts):.0%})"),
                Text("  Episodes by achievement count"),
            ))
            band_row = Text("    ")
            for count in distribution:
                divider = " · " if band_row.plain.strip() else ""
                if divider and band_row.cell_len + len(divider) + len(count) > width:
                    rows.append(band_row)
                    band_row = Text("    ")
                    divider = ""
                band_row.append(divider + count)
            rows.extend((
                band_row,
                Text(f"  Survived {len(counts) - details.deaths}/{len(counts)} · max achievements {max(counts)}"),
            ))
        if len(candidates) > 1:
            chart = metric_sparkline([candidate.score for candidate in candidates], max_points=16)
            rows.append(Text(f"  Public scores {chart} · {len(candidates)} observed attempts", style="dim"))
            scores_by_candidate = {(row.slot, row.attempt): row.score for row in candidates}
            chronological = dict.fromkeys(
                (event.slot_tag, event.public_attempt) for event in obs.events
                if (event.slot_tag, event.public_attempt) in scores_by_candidate
            )
            if len(chronological) > 1:
                better = min if obs.objectives and obs.objectives[0].direction == "minimize" else max
                best_so_far: list[float] = []
                for key in chronological:
                    value = scores_by_candidate[key]
                    best_so_far.append(better(best_so_far[-1], value) if best_so_far else value)
                growth = metric_sparkline(best_so_far, max_points=16)
                rows.append(Text(f"  Public best by observed candidate order {growth} {best_so_far[-1]:.4f}", style="dim"))
    if checkpoint := obs.best_public_checkpoint:
        state = checkpoint.state.capitalize()
        if obs.summary.state.is_terminal and checkpoint.state in ("saved", "queued", "verifying"):
            state = "Run ended before verification finished"
        rows.extend((
            Text(""),
            Text(f"Checkpoint #{checkpoint.attempt} · {checkpoint.policy_sha256[:12]}", style="bold cyan"),
            Text(f"  {state}" + (f" · {checkpoint.reason}" if checkpoint.reason else "")),
        ))
        if checkpoint.sealed_score is not None:
            rows.append(Text(f"  Sealed score {checkpoint.sealed_score:.4f}", style="bold"))
        if checkpoint.policy_output_id and checkpoint.report_output_id:
            rows.append(Text("  Public policy and evaluation report archived", style="dim"))
            if details is None or details.candidate != best:
                rows.append(Text("  Report details unavailable", style="dim"))
    objective_id = obs.objectives[0].id if obs.objectives else "reward"
    accepted = accepted_objective_series(obs.objective_measurements, objective_id)
    promoted = next((point for point in reversed(accepted) if point.kind == "promotion"), None)
    checkpoint = obs.best_public_checkpoint
    same_candidate = checkpoint is not None and checkpoint.state == "accepted" and promoted is not None and (
        promoted.evidence_id in {
            f"{checkpoint.slot_tag}:{checkpoint.policy_sha256[:16]}",
            f"selection:{checkpoint.policy_sha256[:16]}",
        }
    )
    if same_candidate:
        for row in rows:
            row.truncate(width, overflow="ellipsis")
        return rows
    rows.extend((Text(""), Text("Accepted candidate", style="bold cyan")))
    if promoted is None:
        status = "No verified promotion" if obs.summary.state.is_terminal else "Awaiting a verified promotion"
        rows.append(Text(f"  {status}", style="dim"))
    else:
        rows.append(Text(f"  {promoted.value:.4f} · {promoted.split} · {promoted.evidence_id}"))
    for row in rows:
        row.truncate(width, overflow="ellipsis")
    non_terminal = obs.summary.state is not RunLifecycleState.FAILED
    rows.extend(render_artifact_custody_section(obs, non_terminal=non_terminal))
    rows.extend(render_tasks_status_section(obs, non_terminal=non_terminal))
    rows.extend(render_problem_records_section(obs))
    return rows
