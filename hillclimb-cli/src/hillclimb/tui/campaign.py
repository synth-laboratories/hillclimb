"""Read-only campaign view over explicitly grouped run observations."""

from __future__ import annotations

import asyncio
import sys
import unicodedata
from collections import Counter, deque
from contextlib import closing
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from statistics import median
from textwrap import wrap
from urllib.parse import urlsplit

import tomllib
from prompt_toolkit import Application
from prompt_toolkit.data_structures import Point
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import Layout, Window
from prompt_toolkit.layout.controls import FormattedTextControl
from rich.text import Text

from ..client import HillclimbError
from ..domain.run_projection import (
    SpendCertainty,
    project_effective_spend,
    project_worker_counts,
)
from ..evaluation_progress import format_evaluation_progress
from ..gateway_observation import ObservationRateLimit
from ..objective_measurements import ObjectiveMeasurement
from ..terminal_appearance import ThemeMode
from ..tui_model import (
    ConnectionState,
    QualifiedRunId,
    RunLifecycleState,
    RunObservation,
    RunOrigin,
    format_optional_duration,
)
from ..tui_project import render_research_log_lines, render_workers_summary_lines
from ..tui_sources import MultiSourceFleetManager, observe_run_source
from ..tui_synth_v1 import SynthV1Endpoint, SynthV1RunSource
from ..tui_theme import TerminalStyle, rich_lines_to_ansi
from .candidates import (
    best_public_candidate,
    public_candidates,
    render_candidates_lines,
)
from .observation_feed import validate_observer_socket
from .research import render_research_lines
from .run_header import format_run_spend, metric_sparkline, render_objective_lines
from .stream_protocol import parse_iso_timestamp_epoch_s, reconcile_run_observation


def _label(value: object, limit: int = 80) -> str:
    if not isinstance(value, str):
        return ""
    return "".join(c for c in value if unicodedata.category(c) not in {"Cc", "Cf"}).strip()[:limit]


@dataclass(frozen=True, slots=True)
class Comparison:
    label: str
    objective: str
    split: str
    unit: str
    minimize: bool

    def promotions(self, obs: RunObservation) -> list[ObjectiveMeasurement]:
        return [
            m for m in obs.objective_measurements
            if (m.objective_id, m.split, m.unit) == (self.objective, self.split, self.unit)
            and m.kind == "promotion"
        ]

    def score(self, obs: RunObservation) -> float | None:
        matched = self.promotions(obs)
        return matched[-1].value if matched else None


@dataclass(frozen=True, slots=True)
class Member:
    label: str
    arm: str
    run_id: str
    reference: QualifiedRunId | None = None
    observer_socket: Path | None = None
    endpoint: str | None = None
    origin: RunOrigin = RunOrigin.LOCAL_AR_BRIDGE


@dataclass(frozen=True, slots=True)
class Campaign:
    title: str
    members: tuple[Member, ...]
    comparison: Comparison | None

    @classmethod
    def load(cls, path: Path) -> Campaign:
        with path.open("rb") as file:
            doc = tomllib.load(file)

        raw_runs = doc.get("runs")
        if not isinstance(raw_runs, list) or not raw_runs or any(not isinstance(row, dict) for row in raw_runs):
            raise ValueError("A campaign needs at least one [[runs]] table")
        members: list[Member] = []
        identities: set[tuple[str, str]] = set()
        for row in raw_runs:
            reference = row.get("reference")
            socket = row.get("observer_socket")
            if reference is not None:
                if not isinstance(reference, str) or any(row.get(k) for k in ("observer_socket", "endpoint", "run_id", "origin")):
                    raise ValueError("Use a source:run_id reference or a private observer for each campaign run")
                ref = QualifiedRunId.parse(reference)
                member = Member(_label(row.get("label")) or ref.run_id, _label(row.get("arm")), ref.run_id, reference=ref)
                identity = ref.source_name, ref.run_id
            else:
                run_id, endpoint = row.get("run_id"), row.get("endpoint")
                if not all(isinstance(x, str) and x and x == x.strip() for x in (run_id, endpoint, socket)):
                    raise ValueError("A private observer requires run_id, endpoint, and observer_socket")
                parsed = urlsplit(endpoint)
                if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username is not None or parsed.query or parsed.fragment:
                    raise ValueError("Campaign observer endpoints must be HTTP URLs without credentials, query, or fragment")
                relay = (path.parent / socket).absolute()
                origin = RunOrigin(row.get("origin", RunOrigin.LOCAL_AR_BRIDGE))
                member = Member(_label(row.get("label")) or run_id, _label(row.get("arm")), run_id,
                                observer_socket=relay, endpoint=endpoint, origin=origin)
                identity = endpoint.rstrip("/"), run_id
            if identity in identities:
                raise ValueError(f"Duplicate campaign run {member.run_id}")
            identities.add(identity)
            members.append(member)

        comparison = None
        if (raw := doc.get("comparison")) is not None:
            if not isinstance(raw, dict):
                raise ValueError("Campaign comparison must be a TOML table")
            label, objective, split = (_label(raw.get(key)) for key in ("label", "objective", "split"))
            unit, direction = raw.get("unit", ""), raw.get("direction", "maximize")
            if not label or not objective or not split or split == "public" or not isinstance(unit, str) or direction not in ("maximize", "minimize"):
                raise ValueError("Comparison needs label, objective, a verified split, and a valid direction")
            comparison = Comparison(label, objective, split, unit, direction == "minimize")
        return cls(_label(doc.get("title")) or "Campaign", tuple(members), comparison)


@dataclass(slots=True)
class Reading:
    member: Member
    observation: RunObservation | None = None
    reachable: bool = False

    @property
    def fresh(self) -> bool:
        return (
            self.reachable and self.observation is not None
            and self.observation.connection_state is ConnectionState.CONNECTED
            and not self.observation.cached_snapshot
        )


def _observe(member: Member, sources_config: Path | None, runs_root: Path | None) -> RunObservation:
    if member.reference is not None:
        fleet = MultiSourceFleetManager.from_config(config_path=sources_config, runs_root=runs_root)
        source = fleet.open_qualified_run(member.reference)
    else:
        assert member.observer_socket is not None and member.endpoint is not None
        socket = validate_observer_socket(member.observer_socket)
        source = SynthV1RunSource(SynthV1Endpoint(member.endpoint, member.origin, timeout_seconds=2.0), member.run_id)
        source.observer_socket = socket
    with closing(source):
        obs = observe_run_source(source)
        if obs.summary.run_id != member.run_id:
            raise HillclimbError("Campaign source returned a different run")
        return obs


def _status(row: Reading) -> str:
    obs = row.observation
    if obs is None:
        return "loading" if row.reachable else "unavailable"
    return obs.summary.display_state if row.fresh else "stale"


def _score(value: float | None) -> str:
    return f"{value:.4f}" if value is not None else "—"


def _activity(obs: RunObservation) -> str:
    if obs.failure_code or obs.failure_detail:
        return _label(obs.failure_detail or obs.failure_code)
    if obs.summary.state.is_terminal:
        return _label((obs.summary.stop_reason or "Run settled").replace("_", " "))
    if obs.summary.is_draining:
        return "Draining"
    if (progress := obs.evaluation_progress) and progress.phase in {"preparing_policy", "public_eval", "sealed_verification"}:
        return f"{progress.split} · {format_evaluation_progress(progress)}"
    if obs.ar_phase is not None:
        return obs.ar_phase.name.replace("_", " ").title()
    return ""


def _elapsed_scores(comparison: Comparison, observations: list[RunObservation]) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    for obs in observations:
        start = parse_iso_timestamp_epoch_s(obs.summary.created_at)
        if start is None:
            continue
        for reading in comparison.promotions(obs):
            observed = parse_iso_timestamp_epoch_s(reading.observed_at)
            if observed is not None and observed >= start:
                points.append((observed - start, reading.value))
    best_at_time = []
    pick = min if comparison.minimize else max
    best = None
    for elapsed, score in sorted(points):
        best = score if best is None else pick(best, score)
        best_at_time.append((elapsed, best))
    return best_at_time


def _trend(points: list[tuple[float, float]], *, spend_axis: bool, width: int) -> str:
    axis = "Best by observed spend" if spend_axis else "Best by run elapsed"
    if len(points) < 2:
        return f"{axis} · awaiting history"
    left, right = min(x for x, _ in points), max(x for x, _ in points)
    if left == right:
        return f"{axis} · awaiting change"
    columns = max(2, min(24, width - 48))
    bins = {round((x - left) / (right - left) * (columns - 1)): y for x, y in points}
    value = bins[0]
    series = []
    for idx in range(columns):
        value = bins.get(idx, value)
        series.append(value)
    start = f"${left:.2f}" if spend_axis else format_optional_duration(left)
    end = f"${right:.2f}" if spend_axis else format_optional_duration(right)
    scope = " · since panel opened" if spend_axis else " since launch request"
    return f"{axis} · {start} {metric_sparkline(series)} {end}{scope}"


def render_campaign(
    campaign: Campaign, readings: list[Reading], *, width: int = 100,
    selected: int | None = None, spend_samples: list[tuple[float, float]] | None = None, spend_axis: bool = False,
) -> list[Text]:
    fresh = [r.observation for r in readings if r.fresh and r.observation is not None]
    states = Counter(o.summary.display_state for o in fresh)
    counts = [f"{n} {state}" for state, n in states.items()]
    if len(fresh) != len(readings):
        counts.append(f"{len(readings) - len(fresh)} awaiting data or stale")
    spends = [project_effective_spend(o) for o in fresh]
    known = [s.amount_usd for s in spends if s.amount_usd is not None]
    full = len(known) == len(readings)
    estimated = any(s.certainty is SpendCertainty.ESTIMATED_LIVE for s in spends)
    lower = any(s.certainty is SpendCertainty.LOWER_BOUND for s in spends)
    spend = f"${sum(known):.2f}" if known else "—"
    qualifier = "partial" if not full else "estimated" if estimated else "lower bound" if lower else ""
    if qualifier:
        spend += f" ({qualifier})"
    active = sum(project_worker_counts(o).lanes_active for o in fresh)
    configured = sum(project_worker_counts(o).lanes_configured for o in fresh)
    evaluating = sum(
        o.evaluation_progress is not None
        and o.evaluation_progress.phase in {"preparing_policy", "public_eval", "sealed_verification"}
        and not o.summary.state.is_terminal
        for o in fresh
    )
    lines = [
        Text(campaign.title, style="bold"),
        Text(" · ".join(counts), style="cyan"),
        Text(f"Lanes {active}/{configured} active · Spend {spend} · {evaluating} runs evaluating"),
    ]
    comparison = campaign.comparison
    if comparison is not None:
        scores = [(r, comparison.score(r.observation)) for r in readings if r.fresh and r.observation is not None]
        ranked = [(r, score) for r, score in scores if score is not None]
        if ranked:
            pick = min if comparison.minimize else max
            leader, value = pick(ranked, key=lambda entry: entry[1])
            lines.append(Text(f"Leader  {leader.member.label} · {_score(value)} · {comparison.label}", style="bold green"))
        arms: dict[str, list[float]] = {}
        for item, score in ranked:
            assert item.observation is not None
            if item.observation.summary.state is RunLifecycleState.COMPLETED:
                arm = item.member.arm or item.observation.summary.algorithm_id
                arms.setdefault(arm, []).append(score)
        if arms:
            summary = " · ".join(f"{arm} {_score(median(values))} (n={len(values)})" for arm, values in arms.items())
            for line in wrap(f"Completed median  {summary}", width=max(1, width), subsequent_indent="  "):
                lines.append(Text(line))
        points = (spend_samples or []) if spend_axis else _elapsed_scores(comparison, fresh)
        lines.append(Text(_trend(points, spend_axis=spend_axis, width=width), style="cyan"))

    lines.append(Text())
    label_width = min(19, max(10, width // 5))
    lines.append(Text(f"  {'RUN':<{label_width}} {'STATE':<12} {'ACTORS':>7} {'VERIFIED':>9} {'PUBLIC':>8}  ACTIVITY", style="bold"))
    for idx, row in enumerate(readings):
        obs = row.observation
        label = Text(row.member.label)
        label.truncate(label_width, overflow="ellipsis", pad=True)
        state = _status(row)
        actor_count, verified, public, activity = "—", None, None, ""
        if obs is not None:
            lanes = project_worker_counts(obs)
            if lanes.lanes_configured:
                actor_count = f"{lanes.lanes_active}/{lanes.lanes_configured}"
            if comparison is not None:
                verified = comparison.score(obs)
            else:
                primary = obs.objectives[0].id if obs.objectives else "reward"
                verified = next((
                    m.value for m in reversed(obs.objective_measurements)
                    if m.objective_id == primary and m.kind == "promotion" and m.split != "public"
                ), None)
            if candidate := best_public_candidate(obs, public_candidates(obs)):
                public = candidate.score
            activity = _activity(obs)
            if not row.fresh:
                activity = f"Stale · {activity}" if activity else "Stale snapshot"
        marker = "›" if selected == idx else " "
        lines.append(Text(f"{marker} {label.plain} {state[:12]:<12} {actor_count:>7} {_score(verified):>9} {_score(public):>8}  {activity}",
                          style="bold cyan" if selected == idx else ""))

    for line in lines:
        line.truncate(width, overflow="ellipsis")
    return lines


async def _refresh(row: Reading, sources_config: Path | None, runs_root: Path | None) -> float:
    try:
        observation = await asyncio.to_thread(_observe, row.member, sources_config, runs_root)
    except ObservationRateLimit as exc:
        row.reachable = False
        return exc.retry_after_seconds
    except (HillclimbError, OSError, ValueError):
        row.reachable = False
    else:
        if row.observation is not None:
            observation = reconcile_run_observation(row.observation, observation)
        row.reachable = observation is not None
        if observation is not None:
            row.observation = observation
    return 2.0


def open_campaign(
    path: Path, *, sources_config: Path | None = None, runs_root: Path | None = None,
    plain: bool = False, theme: ThemeMode = "auto",
) -> None:
    campaign = Campaign.load(path.absolute())
    readings = [Reading(member, reachable=True) for member in campaign.members]

    async def run() -> None:
        if plain or not sys.stdout.isatty():
            await asyncio.gather(*(_refresh(row, sources_config, runs_root) for row in readings))
            print("\n".join(line.plain for line in render_campaign(campaign, readings, width=120)))
            return

        selected, detail, offset, spend_axis = 0, None, 0, False
        cursor_row = 0
        samples: deque[tuple[float, float]] = deque(maxlen=256)
        keys = KeyBindings()
        views = {
            "experiments": render_research_log_lines,
            "research": render_research_lines,
            "objectives": partial(render_objective_lines, full=True),
            "workers": render_workers_summary_lines,
            "candidates": render_candidates_lines,
        }

        def body():
            nonlocal cursor_row, offset
            width = max(1, app.output.get_size().columns - 2)
            row = readings[selected]
            if detail and row.observation is not None:
                obs = row.observation
                duration = format_optional_duration(obs.duration_seconds)
                lines = [
                    Text(f"{row.member.label} · {detail.title()} · {obs.summary.run_reference}", style="bold"),
                    Text(f"{_status(row)} · {duration} · {format_run_spend(obs)} · Esc campaign · o/w/c/e/r switch", style="dim"),
                ]
                lines.extend(views[detail](obs, width=width))
                offset = min(offset, len(lines) - 1)
                cursor_row = offset
            else:
                lines = render_campaign(campaign, readings, width=width, selected=selected,
                                        spend_samples=list(samples), spend_axis=spend_axis)
                cursor_row = len(lines) - len(readings) + selected
                lines.append(Text("↑↓ run · Enter objectives · w workers · c candidates · e log · r research · x axis · q close", style="dim"))
            return rich_lines_to_ansi(lines, width=width, bg=None)

        @keys.add("up")
        @keys.add("down")
        def move(event):
            nonlocal selected, offset
            step = 1 if event.key_sequence[-1].key == "down" else -1
            if detail is None:
                selected = min(max(0, selected + step), len(readings) - 1)
            else:
                offset = max(0, offset + step)

        @keys.add("enter")
        @keys.add("o")
        @keys.add("w")
        @keys.add("c")
        @keys.add("e")
        @keys.add("r")
        def open_detail(event):
            nonlocal detail, offset
            if readings[selected].observation is not None:
                detail = {"w": "workers", "c": "candidates", "e": "experiments", "r": "research"}.get(
                    event.key_sequence[-1].data, "objectives",
                )
                offset = 0

        @keys.add("escape")
        def back(event):
            nonlocal detail, offset
            detail, offset = None, 0

        @keys.add("x")
        def toggle_axis(event):
            nonlocal spend_axis
            spend_axis = not spend_axis

        @keys.add("q")
        @keys.add("c-c")
        def close(event):
            event.app.exit()

        control = FormattedTextControl(body, focusable=True,
                                       get_cursor_position=lambda: Point(0, cursor_row))
        app: Application[None] = Application(
            layout=Layout(Window(control, wrap_lines=False, always_hide_cursor=True)),
            key_bindings=keys, full_screen=True, style_transformation=TerminalStyle(theme),
        )

        async def follow(row: Reading) -> None:
            while True:
                delay = await _refresh(row, sources_config, runs_root)
                app.invalidate()
                await asyncio.sleep(delay)

        async def sample() -> None:
            while True:
                comparison = campaign.comparison
                if comparison is not None:
                    fresh = [r.observation for r in readings if r.fresh and r.observation is not None]
                    scores = [s for o in fresh if (s := comparison.score(o)) is not None]
                    if scores and len(fresh) == len(readings):
                        spends = [project_effective_spend(o).amount_usd for o in fresh]
                        if all(s is not None for s in spends):
                            point = (sum(s for s in spends if s is not None),
                                     (min if comparison.minimize else max)(scores))
                            if not samples or samples[-1] != point:
                                samples.append(point)
                                app.invalidate()
                await asyncio.sleep(2)

        def begin() -> None:
            for row in readings:
                app.create_background_task(follow(row))
            app.create_background_task(sample())

        await app.run_async(pre_run=begin)

    asyncio.run(run())
