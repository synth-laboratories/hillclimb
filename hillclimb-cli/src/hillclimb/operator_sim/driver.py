"""Headless driver for the three-project operator scenario, with zero model spend.

Three projects share one injected operator store (`store.SimOperatorStore`). Each runs a
Temper-path AR run (`plan_runner.run_plan_autoresearch`) against a deterministic ladder
target that reports a fixed USD cost per step and calls no model. The operator for each
run is the production composition (`SinkOperator` over critic + reply inbox, Glyph sink,
`TemperBudget`) with the store's writers injected, so nothing touches `~/.hillclimb`.

Planted arm:
- A has a lifetime `temper:spend` cap; it approaches it, reaches it and pauses while B
  and C keep settling. The user then stops A.
- B's champion produces a project report (`TemperReportDispatch`, not live: no writer
  model); the user replies with `send_temper_steering` while B is live, and B applies it.
- C's process dies mid-run and resumes from its checkpoint with a fresh operator.

The driver records only what it did (`DriverRecord`); the verifier re-reads everything.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional
from uuid import UUID, uuid5

from ..autoresearch.plan_runner import run_plan_autoresearch
from ..autoresearch.target import AutoresearchTarget, TargetEvalResult, TargetEvalStatus
from ..autoresearch.temper_checkpoint import load_checkpoint
from ..autoresearch.temper_critic import TemperCritic
from ..autoresearch.temper_operator import (
    TEMPER_GLYPH_FILE,
    NullOperator,
    OperatorReply,
    PromotionReview,
    ReviewDecision,
)
from ..autoresearch.temper_replies import TemperReplyInbox
from ..autoresearch.temper_sinks import (
    TEMPER_METER_SPEND,
    NdjsonGlyphJournal,
    SinkOperator,
    TemperBudget,
    TemperGlyphSink,
    run_uuid,
)
from ..autoresearch.topologies.base import AgentSlot
from ..operator_report_runtime import TemperReportDispatch, send_temper_steering
from ..operator_reports import feed
from ..request import plan_run, run_request_from_mapping
from .contract import Plant, Scenario
from .store import SimOperatorStore

__all__ = [
    "COST_PER_STEP_USD",
    "PROJECT_A_CAP_USD",
    "DriverRecord",
    "SimDriverError",
    "SimProject",
    "drive",
]

COST_PER_STEP_USD = 0.30
PROJECT_A_CAP_USD = 1.0
REPLY_TEXT = "Prefer the cheaper heuristic."
_WAIT_SECONDS = 30.0

PROJECT_IDS = {
    "A": UUID("00000000-0000-4000-8000-0000000000a1"),
    "B": UUID("00000000-0000-4000-8000-0000000000b1"),
    "C": UUID("00000000-0000-4000-8000-0000000000c1"),
}


class SimDriverError(Exception):
    """The simulator itself failed (never a product verdict)."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code


class _ProcessDied(BaseException):
    """Stands in for the run's process ending mid-slot (not an ordinary lane error)."""


class LadderTarget(AutoresearchTarget):
    """Score 0.1 + 0.1*step at a fixed USD cost per step; no model is called."""

    name = "sim-ladder"

    def __init__(self, *, die_at_step: Optional[int] = None,
                 gate: Optional[tuple[int, threading.Event]] = None) -> None:
        self.die_at_step = die_at_step
        self.gate = gate
        self.gate_timed_out = False

    def initial_candidate(self) -> dict[str, str]:
        return {"policy": "seed"}

    def evaluate_seed(self, seed_map: dict[str, str], *, work_dir: Path) -> TargetEvalResult:
        raise AssertionError("the seed goes through evaluate_slot")

    def evaluate_slot(self, slot: AgentSlot, candidate_map: dict[str, str], *, work_dir: Path,
                      step: int) -> TargetEvalResult:
        del candidate_map, work_dir
        seed = slot.role == "seed"
        if not seed and self.die_at_step is not None and step == self.die_at_step:
            self.die_at_step = None
            raise _ProcessDied()
        if not seed and self.gate is not None and step == self.gate[0]:
            self.gate_timed_out = not self.gate[1].wait(_WAIT_SECONDS)
        score = 0.1 if seed else 0.1 + 0.1 * step
        cost = 0.0 if seed else COST_PER_STEP_USD
        return TargetEvalResult(
            status=TargetEvalStatus.OK, score=score, raw_score=score, passed=True, wall_seconds=0.01,
            candidate_map={"policy": f"step-{step}"}, artifact_sha256=f"s{step}",
            llm_cost_usd=cost, llm_cost_micros=int(round(cost * 1_000_000)),
        )


@dataclass(slots=True)
class _CriticAndInbox(NullOperator):
    critic: TemperCritic
    inbox: TemperReplyInbox

    def review(self, review: PromotionReview) -> ReviewDecision:
        return self.critic.review(review)

    def take_replies(self) -> Sequence[OperatorReply]:
        return self.inbox.take_replies()

    def replies_applied(self, replies: Sequence[OperatorReply], *, step: int) -> None:
        self.inbox.replies_applied(replies, step=step)


@dataclass(slots=True)
class SimProject:
    label: str
    project_id: UUID
    run_id: str
    run_dir: Path
    evaluations_max: int
    status: Optional[str] = None
    stop_reason: Optional[str] = None
    crashed_once: bool = False
    resumed: bool = False

    @property
    def run_uuid(self) -> UUID:
        return run_uuid(self.run_id)


@dataclass(slots=True)
class DriverRecord:
    scenario: Scenario
    root: Path
    store: SimOperatorStore
    projects: dict[str, SimProject]
    report_id: Optional[str] = None
    reply_operation_id: Optional[str] = None
    paused_seen: bool = False
    failures: list[str] = field(default_factory=list)


def _plan(evaluations_max: int) -> Any:
    return plan_run(run_request_from_mapping({
        "schema_version": "synth.run.request.v2",
        "execution_mode": "loopback",
        "objectives": {"primary": "reward"},
        "limits": {"cost_usd_max": "5.00", "wall_time_seconds_max": 600, "evaluations_max": evaluations_max},
        "affordances": {"target": {"kind": "workspace", "suite": "cybernetics-rs-classic"}},
        "execution_override": {"topology": "single", "workers": 1},
    }))


def _no_lease(_project: UUID) -> AbstractContextManager[bool]:
    return nullcontext(True)


def _operator(record: DriverRecord, project: SimProject, plan: Any) -> SinkOperator:
    run = project.run_uuid
    critic = TemperCritic(None, work_dir=project.run_dir / "critic", minimize=False)
    base = _CriticAndInbox(critic=critic, inbox=TemperReplyInbox(project.run_dir))
    glyph = TemperGlyphSink(NdjsonGlyphJournal(project.run_dir / TEMPER_GLYPH_FILE, run=run), run=run)
    budget = TemperBudget.bind(
        project_id=project.project_id, run_id=run, algorithm=str(getattr(plan, "algorithm", "")),
        operator_dir=record.root, run_directory=project.run_dir, bind_run=record.store.bind_run,
        ledger_factory=record.store.ledger, record_breach=record.store.record_breach,
    )
    return SinkOperator(base=base, glyph=glyph, budget=budget)


def _dispatch(record: DriverRecord, project: SimProject) -> TemperReportDispatch:
    return TemperReportDispatch(
        project_id=project.project_id, run_id=project.run_uuid, run_directory=project.run_dir,
        live=False, append_record=record.store.append_record, read_fold=record.store.fold,
        lease=_no_lease,
    )


def _write_project(root: Path, project: SimProject, *, capped: bool) -> None:
    directory = root / "projects" / str(project.project_id)
    directory.mkdir(parents=True, exist_ok=True)
    cap = (f'[[budgets]]\nmeter = "{TEMPER_METER_SPEND}"\nunit = "usd"\nlimit = {PROJECT_A_CAP_USD}\n'
           if capped else "")
    (directory / "project.toml").write_text(
        f'schema = "hillclimb.project.v1"\nname = "sim-{project.label}"\n{cap}', encoding="utf-8")


def _run(record: DriverRecord, project: SimProject, target: LadderTarget, *,
         stop: Optional[threading.Event] = None, on_event: Any = None, resume: Any = None) -> None:
    plan = _plan(project.evaluations_max)
    receipt, _ = run_plan_autoresearch(
        plan, target=target, seed_map={"policy": "seed"}, output_dir=project.run_dir,
        run_id=project.run_id, operator=_operator(record, project, plan), stop_event=stop,
        on_event=on_event, resume=resume,
    )
    project.status = receipt.status
    project.stop_reason = getattr(receipt, "stop_reason", None)


def _await(event: threading.Event, code: str, what: str) -> None:
    if not event.wait(_WAIT_SECONDS):
        raise SimDriverError(code, f"timed out waiting for {what}")


def _report_for(record: DriverRecord, project: SimProject) -> Mapping[str, Any]:
    _dispatch(record, project).tick()
    reports = [r for r in feed(record.store.fold()) if r["project_id"] == str(project.project_id)]
    if not reports:
        raise SimDriverError("sim_report_missing", f"no report for project {project.label}")
    return reports[0]


def drive(scenario: Scenario, root: Path, *, suppress: frozenset[Plant] = frozenset()) -> DriverRecord:
    """Run the scenario under `root`. `suppress` drops plants the scenario still claims
    (the missing-plant path). Raises `SimDriverError` when the simulator itself fails."""
    try:
        root.mkdir(parents=True, exist_ok=True)
        store = SimOperatorStore(root / "glyph.sqlite")
    except OSError as error:
        raise SimDriverError("sim_store_unavailable", str(error)) from error
    planted = scenario.plants - suppress
    projects = {
        label: SimProject(label, PROJECT_IDS[label], f"sim-{label.lower()}-run-1",
                          root / "runs" / f"sim-{label.lower()}-run-1", evaluations)
        for label, evaluations in (("A", 8), ("B", 6), ("C", 6))
    }
    record = DriverRecord(scenario, root, store, projects)
    for project in projects.values():
        store.create_project(project.project_id, f"sim-{project.label}")
        _write_project(root, project, capped=Plant.BUDGET_CAP in planted and project.label == "A")

    a, b, c = projects["A"], projects["B"], projects["C"]
    a_stop, a_paused = threading.Event(), threading.Event()
    b_champion, b_gate = threading.Event(), threading.Event()
    errors: list[BaseException] = []

    def a_event(event: Mapping[str, object]) -> None:
        if event.get("kind") == "operator_paused":
            a_paused.set()

    def b_event(event: Mapping[str, object]) -> None:
        if event.get("kind") == "champion_promoted":
            b_champion.set()

    def guarded(project: SimProject, target: LadderTarget, **options: Any) -> threading.Thread:
        def body() -> None:
            try:
                _run(record, project, target, **options)
            except BaseException as error:  # surfaced after join as a driver failure
                errors.append(error)
        thread = threading.Thread(target=body, name=f"sim-run-{project.label}", daemon=True)
        thread.start()
        return thread

    threads: list[threading.Thread] = []
    b_target = LadderTarget(gate=(3, b_gate) if Plant.REPLY in planted else None)
    try:
        threads.append(guarded(a, LadderTarget(), stop=a_stop, on_event=a_event))
        if Plant.BUDGET_CAP in planted:
            _await(a_paused, "sim_pause_not_observed", "project A's budget pause")
            record.paused_seen = True
        threads.append(guarded(b, b_target, on_event=b_event))
        if Plant.REPLY in planted:
            _await(b_champion, "sim_champion_not_observed", "project B's first champion")
            report = _report_for(record, b)
            record.report_id = report["report_id"]
            operation = uuid5(b.run_uuid, "sim-user-reply")
            record.reply_operation_id = str(operation)
            send_temper_steering(b.run_dir, REPLY_TEXT, operation, report_id=UUID(report["report_id"]))
            b_gate.set()
        # C: the process dies at step 3, then resumes from its checkpoint with a fresh operator.
        if Plant.RESTART in planted:
            try:
                _run(record, c, LadderTarget(die_at_step=3))
            except _ProcessDied:
                c.crashed_once = True
            checkpoint = load_checkpoint(c.run_dir, run_id=c.run_id, plan=_plan(c.evaluations_max))
            if checkpoint is None:
                raise SimDriverError("sim_checkpoint_missing", "project C left no checkpoint")
            _run(record, c, LadderTarget(), resume=checkpoint)
            c.resumed = True
        else:
            _run(record, c, LadderTarget())
        threads[1].join(_WAIT_SECONDS)
        if b_target.gate_timed_out:
            raise SimDriverError("sim_gate_timeout", "project B's reply gate never opened")
        _dispatch(record, b).tick()  # the final report tick after B's receipt
        if Plant.BUDGET_CAP in planted:
            a_stop.set()  # the user stops the paused project
    finally:
        a_stop.set()
        b_gate.set()
        for thread in threads:
            thread.join(_WAIT_SECONDS)
    alive = [t.name for t in threads if t.is_alive()]
    if alive:
        raise SimDriverError("sim_run_hung", ", ".join(alive))
    if errors:
        raise SimDriverError("sim_run_failed", f"{type(errors[0]).__name__}: {errors[0]}")
    return record
