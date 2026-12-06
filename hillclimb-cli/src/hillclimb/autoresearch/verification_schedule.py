"""Editable verification scheduling surface for the Python Classic AR-SINGLE controller.

This module defines the narrow, frozen optimization surface targeted by outer
AR-SINGLE controller patches (Gap 1). Keep all decisions pure and deterministic;
budgets, scorers, case schedules, and held-out evaluations live strictly outside
this module.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

__all__ = [
    "VERIFICATION_SCHEDULE_API_VERSION",
    "ScheduleDecisionKind",
    "VerificationScheduleContext",
    "VerificationScheduleDecision",
    "VerificationScheduler",
]

VERIFICATION_SCHEDULE_API_VERSION = "1.0.0"


class ScheduleDecisionKind(StrEnum):
    """Typed scheduling and promotion decisions emitted by the controller."""

    ACCEPT_BASELINE = "accept_baseline"
    FAIL_BASELINE = "fail_baseline"
    CONTINUE_DISPATCH = "continue_dispatch"
    RESERVE_STOP = "reserve_stop"
    TIMEOUT_STOP = "timeout_stop"
    CANCEL_STOP = "cancel_stop"
    PROMOTE = "promote"
    KEEP_INCUMBENT = "keep_incumbent"
    REJECT_INVALID = "reject_invalid"
    IGNORE_LATE_SCORE = "ignore_late_score"


@dataclass(frozen=True, slots=True)
class VerificationScheduleContext:
    """Read-only inputs available to the controller for a scheduling decision."""

    step: int
    remaining_wall_seconds: float
    observed_verification_seconds: float
    base_reserve_seconds: int = 120
    min_actor_seconds: int = 30
    cancel_requested: bool = False


@dataclass(frozen=True, slots=True)
class VerificationScheduleDecision:
    """Inspectable decision returned by ``VerificationScheduler``."""

    kind: ScheduleDecisionKind
    reserve_seconds: int
    reason: str
    decision_key: str

    def __post_init__(self) -> None:
        if not isinstance(self.kind, ScheduleDecisionKind):
            raise ValueError(f"invalid decision kind: {self.kind!r}")
        if type(self.reserve_seconds) is not int or self.reserve_seconds < 0:
            raise ValueError(f"reserve_seconds must be a non-negative int, got {self.reserve_seconds!r}")
        if not self.reason.strip():
            raise ValueError("decision reason must be non-empty")
        if not self.decision_key.strip():
            raise ValueError("decision_key must be non-empty")

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind.value,
            "reserve_seconds": self.reserve_seconds,
            "reason": self.reason,
            "decision_key": self.decision_key,
        }


class VerificationScheduler:
    """Baseline verification scheduling policy for Python Classic AR-SINGLE."""

    policy_name: str = "baseline_conservative_v1"
    api_version: str = VERIFICATION_SCHEDULE_API_VERSION

    def on_baseline_result(
        self,
        *,
        status: str,
        score: float | None,
        observed_verification_seconds: float,
    ) -> VerificationScheduleDecision:
        """Accept baseline only when evaluation succeeded with a finite numeric score."""
        reserve = self.compute_verification_reserve(
            observed_verification_seconds=observed_verification_seconds,
        )
        if status != "ok" or score is None or not math.isfinite(score):
            return VerificationScheduleDecision(
                kind=ScheduleDecisionKind.FAIL_BASELINE,
                reserve_seconds=reserve,
                reason=f"baseline_invalid:status={status}",
                decision_key=f"baseline:status={status}:action=fail_baseline",
            )
        return VerificationScheduleDecision(
            kind=ScheduleDecisionKind.ACCEPT_BASELINE,
            reserve_seconds=reserve,
            reason="baseline_verified",
            decision_key="baseline:status=ok:action=accept_baseline",
        )

    def compute_verification_reserve(
        self,
        *,
        observed_verification_seconds: float,
        base_reserve_seconds: int = 120,
        min_actor_seconds: int = 30,
    ) -> int:
        """Reserve enough wall time to drain the actor and complete clean verification."""
        del min_actor_seconds
        obs = max(0.0, float(observed_verification_seconds))
        if not math.isfinite(obs):
            raise ValueError("observed_verification_seconds must be finite")
        base = max(0, int(base_reserve_seconds))
        return min(345, max(base, math.ceil(2.0 * obs + 45.0)))

    def should_dispatch_next(self, ctx: VerificationScheduleContext) -> VerificationScheduleDecision:
        """Decide whether to dispatch another candidate step or stop for verification/limits."""
        reserve = self.compute_verification_reserve(
            observed_verification_seconds=ctx.observed_verification_seconds,
            base_reserve_seconds=ctx.base_reserve_seconds,
            min_actor_seconds=ctx.min_actor_seconds,
        )
        if ctx.cancel_requested:
            return VerificationScheduleDecision(
                kind=ScheduleDecisionKind.CANCEL_STOP,
                reserve_seconds=reserve,
                reason="cancelled",
                decision_key=f"dispatch:step={ctx.step}:reserve={reserve}:action=cancel_stop",
            )
        if ctx.remaining_wall_seconds <= 0.0:
            return VerificationScheduleDecision(
                kind=ScheduleDecisionKind.TIMEOUT_STOP,
                reserve_seconds=reserve,
                reason="wall_time_seconds_max",
                decision_key=f"dispatch:step={ctx.step}:reserve={reserve}:action=timeout_stop",
            )
        required = float(reserve + max(0, int(ctx.min_actor_seconds)))
        if ctx.remaining_wall_seconds < required:
            return VerificationScheduleDecision(
                kind=ScheduleDecisionKind.RESERVE_STOP,
                reserve_seconds=reserve,
                reason="verification_time_reserved",
                decision_key=f"dispatch:step={ctx.step}:reserve={reserve}:action=reserve_stop",
            )
        return VerificationScheduleDecision(
            kind=ScheduleDecisionKind.CONTINUE_DISPATCH,
            reserve_seconds=reserve,
            reason="within_wall_and_reserve",
            decision_key=f"dispatch:step={ctx.step}:reserve={reserve}:action=continue_dispatch",
        )

    def decide_candidate(
        self,
        *,
        step: int,
        attempt_id: int,
        generation: int,
        expected_generation: int,
        candidate_status: str,
        candidate_score: float | None,
        champion_score: float | None,
        minimize: bool,
        promotion_epsilon: float = 1e-9,
        is_late: bool = False,
        terminal_latched: bool = False,
        cancel_requested: bool = False,
        observed_verification_seconds: float = 0.0,
    ) -> VerificationScheduleDecision:
        """Decide whether a candidate evaluation promotes, stays incumbent, or is rejected/ignored."""
        reserve = self.compute_verification_reserve(
            observed_verification_seconds=observed_verification_seconds,
        )
        if cancel_requested or terminal_latched or is_late or generation != expected_generation:
            return VerificationScheduleDecision(
                kind=ScheduleDecisionKind.IGNORE_LATE_SCORE,
                reserve_seconds=reserve,
                reason="late_or_fenced_result",
                decision_key=(
                    f"candidate:step={step}:attempt={attempt_id}:gen={generation}:action=ignore_late_score"
                ),
            )
        if (
            candidate_status != "ok"
            or candidate_score is None
            or isinstance(candidate_score, bool)
            or not math.isfinite(float(candidate_score))
        ):
            return VerificationScheduleDecision(
                kind=ScheduleDecisionKind.REJECT_INVALID,
                reserve_seconds=reserve,
                reason=f"invalid_candidate:status={candidate_status}",
                decision_key=(
                    f"candidate:step={step}:attempt={attempt_id}:status={candidate_status}:action=reject_invalid"
                ),
            )
        if champion_score is None:
            return VerificationScheduleDecision(
                kind=ScheduleDecisionKind.FAIL_BASELINE,
                reserve_seconds=reserve,
                reason="missing_baseline_score",
                decision_key=f"candidate:step={step}:attempt={attempt_id}:action=fail_baseline",
            )
        eps = max(0.0, float(promotion_epsilon))
        improved = (
            float(candidate_score) < float(champion_score) - eps
            if minimize
            else float(candidate_score) > float(champion_score) + eps
        )
        if improved:
            return VerificationScheduleDecision(
                kind=ScheduleDecisionKind.PROMOTE,
                reserve_seconds=reserve,
                reason="strict_improvement",
                decision_key=f"candidate:step={step}:attempt={attempt_id}:action=promote",
            )
        return VerificationScheduleDecision(
            kind=ScheduleDecisionKind.KEEP_INCUMBENT,
            reserve_seconds=reserve,
            reason="tie_or_non_improving",
            decision_key=f"candidate:step={step}:attempt={attempt_id}:action=keep_incumbent",
        )
