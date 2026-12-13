"""Deterministic replay suite covering all 8 required AR-SINGLE controller scenarios (Gap 5)."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any

from . import runtime as _runtime_mod
from .proposers import policy_sha
from .request import OptimizationRequest
from .target import TargetEvalResult, TargetEvalStatus, TargetProgramSpec
from .topologies import AgentSlot, TopologyState
from .verification_schedule import (
    ScheduleDecisionKind,
    VerificationScheduleContext,
    VerificationScheduleDecision,
    VerificationScheduler,
)

__all__ = [
    "REPLAY_FIXTURE_SCHEMA",
    "REQUIRED_REPLAY_SCENARIOS",
    "FrozenClock",
    "ReplayEvalOutcome",
    "ReplayFixture",
    "ReplayRunReport",
    "ReplayStepScript",
    "ReplaySuiteReport",
    "ReplayVerdict",
    "build_default_replay_fixtures",
    "run_replay_fixture",
    "run_replay_suite",
]

REPLAY_FIXTURE_SCHEMA = "ar_single_replay_fixture.v1"
REQUIRED_REPLAY_SCENARIOS: tuple[str, ...] = (
    "tied_scores",
    "slow_verification",
    "invalid_candidates",
    "failed_baseline",
    "late_scores",
    "timeout",
    "cancel",
    "restart",
)
_CLOCK_PATCH_LOCK = threading.Lock()


class ReplayVerdict(StrEnum):
    """Typed verdict for one deterministic replay fixture."""

    PASSED = "passed"
    INVARIANT_FAILED = "invariant_failed"
    INAPPLICABLE_TRACE = "inapplicable_trace"


class FrozenClock:
    """Deterministic virtual monotonic clock for zero-flakiness controller replay."""

    def __init__(self, start_seconds: float = 10_000.0) -> None:
        self._now = float(start_seconds)
        self._lock = threading.Lock()

    def monotonic(self) -> float:
        with self._lock:
            return self._now

    def advance(self, delta_seconds: float) -> float:
        with self._lock:
            self._now += max(0.0, float(delta_seconds))
            return self._now


class _InapplicableTraceSignal(RuntimeError):  # noqa: N818 (internal control flow signal)
    """Internal control signal raised immediately when a novel decision has no fixture response."""

    def __init__(self, *, decision_key: str, reason: str) -> None:
        self.decision_key = decision_key
        self.reason = reason
        super().__init__(reason)


@dataclass(frozen=True, slots=True)
class ReplayEvalOutcome:
    """Frozen evaluator response for one baseline or candidate evaluation."""

    status: str
    score: float | None
    eval_wall_seconds: float = 1.0
    verification_seconds: float = 0.0
    llm_cost_usd: float | None = 0.0
    compute_cost_usd: float | None = 0.0
    input_tokens: int | None = 100
    output_tokens: int | None = 50
    is_late: bool = False
    generation: int = 1
    diagnostics: tuple[str, ...] = ()
    # Recorded usage and metadata (proposal/evaluation split) so a replayed
    # attempt is priced exactly like the original (SYN-6787).
    cached_tokens: int | None = None
    llm_cost_micros: int | None = None
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    @classmethod
    def from_eval_result(
        cls, result: TargetEvalResult, *, is_late: bool = False, generation: int = 1
    ) -> ReplayEvalOutcome:
        """Freeze a recorded result, keeping its usage split for replay pricing."""
        meta = dict(result.metadata)
        verification = meta.pop("verification_seconds", 0.0)
        for key in ("is_late", "generation"):
            meta.pop(key, None)
        verification_seconds = float(verification) if isinstance(verification, (int, float)) else 0.0
        return cls(
            status=result.status.value,
            score=result.score,
            eval_wall_seconds=result.wall_seconds - verification_seconds,
            verification_seconds=verification_seconds,
            llm_cost_usd=result.llm_cost_usd,
            compute_cost_usd=result.compute_cost_usd,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            is_late=is_late,
            generation=generation,
            diagnostics=result.diagnostics,
            cached_tokens=result.cached_tokens,
            llm_cost_micros=result.llm_cost_micros,
            metadata=MappingProxyType(meta),
        )

    def to_eval_result(self, candidate: Mapping[str, str]) -> TargetEvalResult:
        status_enum = TargetEvalStatus(self.status)
        cand_map = {str(k): str(v) for k, v in candidate.items()}
        meta: dict[str, Any] = {
            **self.metadata,
            "verification_seconds": self.verification_seconds,
            "is_late": self.is_late,
            "generation": self.generation,
        }
        return TargetEvalResult(
            status=status_enum,
            score=self.score,
            raw_score=(self.score * 100.0 if self.score is not None and self.score <= 1.0 else self.score),
            passed=(status_enum is TargetEvalStatus.OK and self.score is not None and self.score > 0.0),
            wall_seconds=self.eval_wall_seconds + self.verification_seconds,
            candidate_map=MappingProxyType(cand_map),
            input_tokens=self.input_tokens,
            cached_tokens=self.cached_tokens,
            output_tokens=self.output_tokens,
            llm_cost_micros=self.llm_cost_micros,
            llm_cost_usd=self.llm_cost_usd,
            compute_cost_usd=self.compute_cost_usd,
            artifact_code=next(iter(cand_map.values()), None),
            artifact_sha256=policy_sha(cand_map),
            diagnostics=self.diagnostics,
            metadata=MappingProxyType(meta),
        )


@dataclass(frozen=True, slots=True)
class ReplayStepScript:
    """Frozen proposer output and evaluator response for one replay step."""

    step: int
    model_output: Mapping[str, str]
    eval_response: ReplayEvalOutcome
    cancel_before_step: bool = False
    cancel_during_eval: bool = False
    restart_after_step: bool = False
    advance_before_step_seconds: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "model_output", MappingProxyType(dict(self.model_output)))


@dataclass(frozen=True, slots=True)
class ReplayRunReport:
    """Inspectable replay result and trace for one fixture."""

    scenario_id: str
    verdict: ReplayVerdict
    reason: str
    final_status: str | None
    stop_reason: str | None
    seed_score: float | None
    best_score: float | None
    champion_policy_id: str | None
    seed_eval_calls: int
    step_eval_calls: int
    executed_steps: tuple[int, ...]
    decisions: tuple[dict[str, object], ...]
    novel_decisions_matched: tuple[str, ...]
    novel_decision_key: str | None
    remaining_wall_at_end: float
    restart_count: int
    scheduler_policy_name: str
    verification_schedule_sha256: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "verdict": self.verdict.value,
            "reason": self.reason,
            "final_status": self.final_status,
            "stop_reason": self.stop_reason,
            "seed_score": self.seed_score,
            "best_score": self.best_score,
            "champion_policy_id": self.champion_policy_id,
            "seed_eval_calls": self.seed_eval_calls,
            "step_eval_calls": self.step_eval_calls,
            "executed_steps": list(self.executed_steps),
            "decisions": list(self.decisions),
            "novel_decisions_matched": list(self.novel_decisions_matched),
            "novel_decision_key": self.novel_decision_key,
            "remaining_wall_at_end": round(self.remaining_wall_at_end, 4),
            "restart_count": self.restart_count,
            "scheduler_policy_name": self.scheduler_policy_name,
            "verification_schedule_sha256": self.verification_schedule_sha256,
        }


@dataclass(frozen=True, slots=True)
class ReplayFixture:
    """Deterministic replay fixture with frozen clock, model outputs, and evaluator responses."""

    scenario_id: str
    description: str
    max_wall_seconds: float
    max_cost_usd: float
    steps_bound: int
    seed_map: Mapping[str, str]
    baseline_response: ReplayEvalOutcome
    steps: tuple[ReplayStepScript, ...]
    base_reserve_seconds: int = 120
    min_actor_seconds: int = 30
    promotion_epsilon: float = 1e-9
    enforce_verification_reserve: bool = True
    fail_on_invalid_baseline: bool = True
    novel_decision_responses: Mapping[str, ReplayEvalOutcome] = field(
        default_factory=lambda: MappingProxyType({})
    )
    novel_model_outputs: Mapping[str, Mapping[str, str]] = field(
        default_factory=lambda: MappingProxyType({})
    )
    supported_dispatch_actions: Mapping[int, tuple[str, ...]] = field(
        default_factory=lambda: MappingProxyType({})
    )
    invariant_checker: Callable[[ReplayRunReport], tuple[bool, str]] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "seed_map", MappingProxyType(dict(self.seed_map)))
        object.__setattr__(self, "novel_decision_responses", MappingProxyType(dict(self.novel_decision_responses)))
        object.__setattr__(
            self,
            "novel_model_outputs",
            MappingProxyType({k: MappingProxyType(dict(v)) for k, v in self.novel_model_outputs.items()}),
        )
        object.__setattr__(self, "supported_dispatch_actions", MappingProxyType(dict(self.supported_dispatch_actions)))


@dataclass(frozen=True, slots=True)
class ReplaySuiteReport:
    """Aggregate report across all replay fixtures."""

    passed: bool
    scenarios_run: int
    scenarios_passed: int
    inapplicable_scenarios: tuple[str, ...]
    failed_scenarios: tuple[str, ...]
    results: tuple[ReplayRunReport, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "scenarios_run": self.scenarios_run,
            "scenarios_passed": self.scenarios_passed,
            "inapplicable_scenarios": list(self.inapplicable_scenarios),
            "failed_scenarios": list(self.failed_scenarios),
            "results": [r.to_dict() for r in self.results],
        }


class _ObservingSchedulerProxy:
    """Intercepts scheduler decisions to enforce trace applicability without silent fallback."""

    def __init__(
        self,
        inner: VerificationScheduler,
        *,
        fixture: ReplayFixture,
        step_by_num: Mapping[int, ReplayStepScript],
        stop_event: threading.Event,
    ) -> None:
        self._inner = inner
        self._fixture = fixture
        self._step_by_num = step_by_num
        self._stop_event = stop_event
        self.policy_name = getattr(inner, "policy_name", type(inner).__name__)
        self.api_version = getattr(inner, "api_version", "unknown")
        self.novel_decisions_matched: list[str] = []
        self.active_novel_step_outcomes: dict[int, ReplayEvalOutcome] = {}
        self.active_novel_step_models: dict[int, Mapping[str, str]] = {}

    def on_baseline_result(self, **kwargs: Any) -> VerificationScheduleDecision:
        dec = self._inner.on_baseline_result(**kwargs)
        if not isinstance(dec, VerificationScheduleDecision):
            raise _InapplicableTraceSignal(
                decision_key="baseline:invalid_type",
                reason=f"novel baseline decision object {type(dec).__name__}",
            )
        return dec

    def compute_verification_reserve(self, **kwargs: Any) -> int:
        return int(self._inner.compute_verification_reserve(**kwargs))

    def should_dispatch_next(self, ctx: VerificationScheduleContext) -> VerificationScheduleDecision:
        script = self._step_by_num.get(ctx.step)
        if script is not None and script.cancel_before_step:
            self._stop_event.set()
            ctx = replace(ctx, cancel_requested=True)
        dec = self._inner.should_dispatch_next(ctx)
        if not isinstance(dec, VerificationScheduleDecision):
            raise _InapplicableTraceSignal(
                decision_key=f"dispatch:step={ctx.step}:invalid_type",
                reason=f"novel dispatch decision object {type(dec).__name__}",
            )

        action_key = f"dispatch:step={ctx.step}:action={dec.kind.value}"
        if dec.kind is ScheduleDecisionKind.CONTINUE_DISPATCH:
            supported = self._fixture.supported_dispatch_actions.get(ctx.step)
            if script is None:
                explicit_outcome = self._fixture.novel_decision_responses.get(
                    dec.decision_key
                ) or self._fixture.novel_decision_responses.get(action_key)
                if explicit_outcome is None:
                    raise _InapplicableTraceSignal(
                        decision_key=dec.decision_key,
                        reason=(
                            f"novel controller dispatch at step {ctx.step} ({dec.decision_key}) "
                            "has no explicit fixture response"
                        ),
                    )
                self.novel_decisions_matched.append(dec.decision_key)
                self.active_novel_step_outcomes[ctx.step] = explicit_outcome
                if dec.decision_key in self._fixture.novel_model_outputs:
                    self.active_novel_step_models[ctx.step] = self._fixture.novel_model_outputs[dec.decision_key]
                elif action_key in self._fixture.novel_model_outputs:
                    self.active_novel_step_models[ctx.step] = self._fixture.novel_model_outputs[action_key]
            elif supported is not None and dec.kind.value not in supported:
                explicit_outcome = self._fixture.novel_decision_responses.get(
                    dec.decision_key
                ) or self._fixture.novel_decision_responses.get(action_key)
                if explicit_outcome is None:
                    raise _InapplicableTraceSignal(
                        decision_key=dec.decision_key,
                        reason=(
                            f"novel controller action {dec.kind.value!r} at step {ctx.step} "
                            f"outside supported={list(supported)!r} without explicit fixture response"
                        ),
                    )
                self.novel_decisions_matched.append(dec.decision_key)
                self.active_novel_step_outcomes[ctx.step] = explicit_outcome
        else:
            supported = self._fixture.supported_dispatch_actions.get(ctx.step)
            if supported is not None and dec.kind.value not in supported:
                if (
                    dec.decision_key not in self._fixture.novel_decision_responses
                    and action_key not in self._fixture.novel_decision_responses
                ):
                    raise _InapplicableTraceSignal(
                        decision_key=dec.decision_key,
                        reason=(
                            f"novel stop/reserve action {dec.kind.value!r} at step {ctx.step} "
                            "has no explicit fixture response"
                        ),
                    )
                self.novel_decisions_matched.append(dec.decision_key)
        return dec

    def decide_candidate(self, **kwargs: Any) -> VerificationScheduleDecision:
        dec = self._inner.decide_candidate(**kwargs)
        if not isinstance(dec, VerificationScheduleDecision):
            raise _InapplicableTraceSignal(
                decision_key="candidate:invalid_type",
                reason=f"novel candidate decision object {type(dec).__name__}",
            )
        return dec


class _ReplayTargetAdapter:
    """Deterministic $0 target adapter driven by frozen clock and scripted evaluator outcomes."""

    def __init__(
        self,
        *,
        fixture: ReplayFixture,
        clock: FrozenClock,
        proxy: _ObservingSchedulerProxy,
        stop_event: threading.Event,
    ) -> None:
        self.name = f"replay:{fixture.scenario_id}"
        self._fixture = fixture
        self._clock = clock
        self._proxy = proxy
        self._stop_event = stop_event
        self._step_by_num = {s.step: s for s in fixture.steps}
        self.seed_eval_calls = 0
        self.step_eval_calls = 0
        self.executed_steps: list[int] = []

    def describe_program(self) -> TargetProgramSpec:
        return TargetProgramSpec(
            task=self._fixture.scenario_id,
            levers=tuple(self._fixture.seed_map.keys()),
            sensors=("reward",),
            objective_sensor="reward",
            objective_direction="maximize",
        )

    def initial_candidate(self) -> dict[str, str]:
        return dict(self._fixture.seed_map)

    def evaluate_slot(
        self,
        slot: AgentSlot,
        candidate: Mapping[str, str],
        *,
        work_dir: Path,
        step: int,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> TargetEvalResult:
        del slot, work_dir, on_progress
        if step == 0:
            self.seed_eval_calls += 1
            out = self._fixture.baseline_response
            self._clock.advance(out.eval_wall_seconds + out.verification_seconds)
            return out.to_eval_result(candidate)

        self.step_eval_calls += 1
        self.executed_steps.append(step)
        script = self._step_by_num.get(step)
        out = self._proxy.active_novel_step_outcomes.get(step)
        if out is None:
            if script is None:
                raise _InapplicableTraceSignal(
                    decision_key=f"eval:step={step}",
                    reason=f"no scripted evaluator response for step {step}",
                )
            out = script.eval_response
        self._clock.advance(out.eval_wall_seconds + out.verification_seconds)
        if script is not None and script.cancel_during_eval:
            self._stop_event.set()
        return out.to_eval_result(candidate)


@contextmanager
def _frozen_runtime_clock(clock: FrozenClock):
    with _CLOCK_PATCH_LOCK:
        orig_time = _runtime_mod.time
        _runtime_mod.time = SimpleNamespace(
            monotonic=clock.monotonic,
            time=clock.monotonic,
            sleep=clock.advance,
        )  # type: ignore[assignment]
        try:
            yield
        finally:
            _runtime_mod.time = orig_time


def run_replay_fixture(
    fixture: ReplayFixture,
    *,
    output_dir: Path,
    scheduler: VerificationScheduler | None = None,
) -> ReplayRunReport:
    """Execute one deterministic replay fixture against ``scheduler`` with frozen clock/outputs."""
    clock = FrozenClock(10_000.0)
    t0 = clock.monotonic()
    step_by_num = {s.step: s for s in fixture.steps}
    active_sched = scheduler if scheduler is not None else VerificationScheduler()
    stop_event = threading.Event()
    proxy = _ObservingSchedulerProxy(
        active_sched,
        fixture=fixture,
        step_by_num=step_by_num,
        stop_event=stop_event,
    )
    target = _ReplayTargetAdapter(fixture=fixture, clock=clock, proxy=proxy, stop_event=stop_event)

    def _proposer(slot: AgentSlot, base: Mapping[str, str], state: TopologyState, step: int) -> Mapping[str, str]:
        del slot, state
        if step in proxy.active_novel_step_models:
            return dict(proxy.active_novel_step_models[step])
        script = step_by_num.get(step)
        if script is None:
            raise _InapplicableTraceSignal(
                decision_key=f"proposer:step={step}",
                reason=f"no frozen model output for novel step {step}",
            )
        if script.advance_before_step_seconds > 0.0:
            clock.advance(script.advance_before_step_seconds)
        return dict(script.model_output) or dict(base)

    req = OptimizationRequest(
        target_kind="callback",
        suite=f"replay:{fixture.scenario_id}",
        topology="single",
        workers=1,
        steps=fixture.steps_bound,
        models=("morph/morph-dsv41flash",),
        max_wall_seconds=fixture.max_wall_seconds,
        max_cost_usd=fixture.max_cost_usd,
        auto_scale=False,
        plateau_seconds=0.0,
        loopback=True,
    )

    restart_points = [s.step for s in fixture.steps if s.restart_after_step]
    saved_checkpoint: list[dict[str, Any]] = []
    restart_count = 0
    last_summary: dict[str, Any] = {}
    last_result: Any = None
    all_decisions: list[dict[str, object]] = []

    def _on_ckpt(snap: dict[str, Any]) -> None:
        saved_checkpoint.append(snap)
        done_step = snap["next_step"] - 1
        if done_step in restart_points:
            stop_event.set()

    try:
        with _frozen_runtime_clock(clock):
            phase_dir = output_dir / fixture.scenario_id / "phase-1"
            last_result = _runtime_mod.run_autoresearch(
                req,
                target=target,
                proposer=_proposer,
                output_dir=phase_dir,
                stop_event=stop_event,
                enable_daemon_bridge=False,
                scheduler=proxy,  # type: ignore[arg-type]
                enforce_verification_reserve=fixture.enforce_verification_reserve,
                base_reserve_seconds=fixture.base_reserve_seconds,
                min_actor_seconds=fixture.min_actor_seconds,
                promotion_epsilon=fixture.promotion_epsilon,
                fail_on_invalid_baseline=fixture.fail_on_invalid_baseline,
                on_checkpoint=_on_ckpt if restart_points else None,
            )
            last_summary = json.loads((phase_dir / "summary.json").read_text(encoding="utf-8"))
            all_decisions.extend(last_summary["controller_provenance"]["decisions"])

            if restart_points and saved_checkpoint:
                restart_count = 1
                clock.advance(5.0)
                stop_event = threading.Event()
                proxy._stop_event = stop_event
                target._stop_event = stop_event
                remaining_wall = max(1.0, fixture.max_wall_seconds - (clock.monotonic() - t0))
                req_resume = replace(req, max_wall_seconds=remaining_wall)
                phase2_dir = output_dir / fixture.scenario_id / "phase-2"
                last_result = _runtime_mod.run_autoresearch(
                    req_resume,
                    target=target,
                    proposer=_proposer,
                    output_dir=phase2_dir,
                    stop_event=stop_event,
                    enable_daemon_bridge=False,
                    scheduler=proxy,  # type: ignore[arg-type]
                    enforce_verification_reserve=fixture.enforce_verification_reserve,
                    base_reserve_seconds=fixture.base_reserve_seconds,
                    min_actor_seconds=fixture.min_actor_seconds,
                    promotion_epsilon=fixture.promotion_epsilon,
                    fail_on_invalid_baseline=fixture.fail_on_invalid_baseline,
                    checkpoint_state=saved_checkpoint[-1],
                )
                last_summary = json.loads((phase2_dir / "summary.json").read_text(encoding="utf-8"))
                all_decisions.extend(last_summary["controller_provenance"]["decisions"])
    except _InapplicableTraceSignal as exc:
        return ReplayRunReport(
            scenario_id=fixture.scenario_id,
            verdict=ReplayVerdict.INAPPLICABLE_TRACE,
            reason=exc.reason,
            final_status=None,
            stop_reason=None,
            seed_score=None,
            best_score=None,
            champion_policy_id=None,
            seed_eval_calls=target.seed_eval_calls,
            step_eval_calls=target.step_eval_calls,
            executed_steps=tuple(target.executed_steps),
            decisions=tuple(all_decisions),
            novel_decisions_matched=tuple(proxy.novel_decisions_matched),
            novel_decision_key=exc.decision_key,
            remaining_wall_at_end=fixture.max_wall_seconds - (clock.monotonic() - t0),
            restart_count=restart_count,
            scheduler_policy_name=proxy.policy_name,
            verification_schedule_sha256=last_summary.get("controller_provenance", {}).get(
                "verification_schedule_sha256"
            ),
        )

    prov = last_summary.get("controller_provenance", {})
    report = ReplayRunReport(
        scenario_id=fixture.scenario_id,
        verdict=ReplayVerdict.PASSED,
        reason="ok",
        final_status=last_result.status,
        stop_reason=last_result.stop_reason,
        seed_score=last_result.seed_score,
        best_score=(None if last_result.seed_score is None and last_result.status == "failed" else last_result.best_score),
        champion_policy_id=last_result.champion_policy_id,
        seed_eval_calls=target.seed_eval_calls,
        step_eval_calls=target.step_eval_calls,
        executed_steps=tuple(target.executed_steps),
        decisions=tuple(all_decisions),
        novel_decisions_matched=tuple(proxy.novel_decisions_matched),
        novel_decision_key=None,
        remaining_wall_at_end=fixture.max_wall_seconds - (clock.monotonic() - t0),
        restart_count=restart_count,
        scheduler_policy_name=str(prov.get("scheduler_policy_name", proxy.policy_name)),
        verification_schedule_sha256=prov.get("verification_schedule_sha256"),
    )
    if fixture.invariant_checker is not None:
        ok, detail = fixture.invariant_checker(report)
        if not ok:
            return replace(report, verdict=ReplayVerdict.INVARIANT_FAILED, reason=detail)
    return report


def build_default_replay_fixtures() -> dict[str, ReplayFixture]:
    """Construct all 8 required deterministic replay fixtures covering controller invariants."""
    from .replay_defaults import build_default_replay_fixtures as _build

    return _build()


def run_replay_suite(
    *,
    output_dir: Path,
    scheduler: VerificationScheduler | None = None,
    fixtures: Mapping[str, ReplayFixture] | None = None,
) -> ReplaySuiteReport:
    """Run all required deterministic replay fixtures and return an inspectable suite report."""
    active_fixtures = dict(fixtures) if fixtures is not None else build_default_replay_fixtures()
    results: list[ReplayRunReport] = []
    inapplicable: list[str] = []
    failed: list[str] = []
    for scenario_id, fixture in active_fixtures.items():
        rep = run_replay_fixture(fixture, output_dir=output_dir, scheduler=scheduler)
        results.append(rep)
        if rep.verdict is ReplayVerdict.INAPPLICABLE_TRACE:
            inapplicable.append(scenario_id)
        elif rep.verdict is ReplayVerdict.INVARIANT_FAILED:
            failed.append(scenario_id)
    passed_count = sum(1 for r in results if r.verdict is ReplayVerdict.PASSED)
    return ReplaySuiteReport(
        passed=(not failed and not inapplicable and passed_count == len(results)),
        scenarios_run=len(results),
        scenarios_passed=passed_count,
        inapplicable_scenarios=tuple(inapplicable),
        failed_scenarios=tuple(failed),
        results=tuple(results),
    )
