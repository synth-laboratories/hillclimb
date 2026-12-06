"""Default deterministic replay fixtures covering all 8 required AR-SINGLE controller scenarios."""

from __future__ import annotations

from .replay import (
    REQUIRED_REPLAY_SCENARIOS,
    ReplayEvalOutcome,
    ReplayFixture,
    ReplayRunReport,
    ReplayStepScript,
)

__all__ = ["build_default_replay_fixtures"]


def build_default_replay_fixtures() -> dict[str, ReplayFixture]:
    """Construct all 8 required deterministic replay fixtures covering controller invariants."""
    seed = {"submission/policy.rs": "// baseline policy\n"}

    def _check_tied(r: ReplayRunReport) -> tuple[bool, str]:
        if r.best_score != 0.72:
            return False, f"expected champion 0.72, got {r.best_score}"
        if r.scheduler_policy_name == "baseline_conservative_v1":
            cand_kinds = [d["kind"] for d in r.decisions if str(d["decision_key"]).startswith("candidate:")]
            if cand_kinds != ["keep_incumbent", "keep_incumbent", "promote"]:
                return False, f"expected keep, keep, promote on ties, got {cand_kinds}"
        return True, "tied_scores invariants satisfied"

    def _check_slow_verif(r: ReplayRunReport) -> tuple[bool, str]:
        if r.remaining_wall_at_end < 0.0:
            return False, f"controller overran wall budget: remaining={r.remaining_wall_at_end}"
        if r.scheduler_policy_name == "baseline_conservative_v1" and (
            r.stop_reason != "verification_time_reserved" or r.executed_steps != (1,)
        ):
            return (
                False,
                f"baseline expected verification_time_reserved at step 2, got {r.stop_reason} steps={r.executed_steps}",
            )
        return True, "slow_verification reserve invariant satisfied"

    def _check_invalid(r: ReplayRunReport) -> tuple[bool, str]:
        if r.best_score != 0.68:
            return False, f"expected valid step 2 champion 0.68, got {r.best_score}"
        cand_kinds = [d["kind"] for d in r.decisions if str(d["decision_key"]).startswith("candidate:")]
        if cand_kinds[0] != "reject_invalid":
            return False, f"expected step 1 invalid candidate rejected, got {cand_kinds}"
        return True, "invalid_candidates invariant satisfied"

    def _check_failed_baseline(r: ReplayRunReport) -> tuple[bool, str]:
        if r.final_status != "failed" or r.stop_reason != "baseline_failed":
            return False, f"expected failed/baseline_failed, got {r.final_status}/{r.stop_reason}"
        if r.step_eval_calls != 0 or r.best_score is not None:
            return (
                False,
                f"expected zero step evals and None score on failed baseline, got steps={r.step_eval_calls} score={r.best_score}",
            )
        return True, "failed_baseline refusal invariant satisfied"

    def _check_late(r: ReplayRunReport) -> tuple[bool, str]:
        if r.best_score != 0.62:
            return False, f"late score must not overwrite champion 0.62, got {r.best_score}"
        cand_kinds = [d["kind"] for d in r.decisions if str(d["decision_key"]).startswith("candidate:")]
        if "ignore_late_score" not in cand_kinds:
            return False, f"expected ignore_late_score in decisions, got {cand_kinds}"
        return True, "late_scores attempt-fencing invariant satisfied"

    def _check_timeout(r: ReplayRunReport) -> tuple[bool, str]:
        if r.stop_reason not in ("wall_time_seconds_max", "verification_time_reserved"):
            return False, f"expected wall/reserve timeout stop_reason, got {r.stop_reason}"
        if r.best_score != 0.64:
            return False, f"timeout must preserve prior verified champion 0.64, got {r.best_score}"
        return True, "timeout preservation invariant satisfied"

    def _check_cancel(r: ReplayRunReport) -> tuple[bool, str]:
        if r.final_status != "cancelled" or r.stop_reason != "cancelled":
            return False, f"expected cancelled status/stop_reason, got {r.final_status}/{r.stop_reason}"
        if r.best_score != 0.61:
            return False, f"cancel must preserve pre-cancel champion 0.61, got {r.best_score}"
        return True, "cancel invariant satisfied"

    def _check_restart(r: ReplayRunReport) -> tuple[bool, str]:
        if r.restart_count != 1 or r.seed_eval_calls != 1:
            return (
                False,
                f"expected 1 restart and 1 seed eval total, got restarts={r.restart_count} seed_calls={r.seed_eval_calls}",
            )
        if r.executed_steps != (1, 2) or r.best_score != 0.75:
            return False, f"expected steps=(1, 2) and champion=0.75, got steps={r.executed_steps} score={r.best_score}"
        return True, "restart checkpoint recovery invariant satisfied"

    fixtures = {
        "tied_scores": ReplayFixture(
            scenario_id="tied_scores",
            description="Exact tie and sub-epsilon tie keep incumbent; strict improvement promotes.",
            max_wall_seconds=600.0,
            max_cost_usd=5.0,
            steps_bound=3,
            seed_map=seed,
            baseline_response=ReplayEvalOutcome(status="ok", score=0.50, eval_wall_seconds=5.0),
            steps=(
                ReplayStepScript(1, {"submission/policy.rs": "// tie exact\n"}, ReplayEvalOutcome("ok", 0.50, 5.0)),
                ReplayStepScript(
                    2, {"submission/policy.rs": "// tie eps\n"}, ReplayEvalOutcome("ok", 0.50 + 1e-11, 5.0)
                ),
                ReplayStepScript(3, {"submission/policy.rs": "// real win\n"}, ReplayEvalOutcome("ok", 0.72, 5.0)),
            ),
            invariant_checker=_check_tied,
        ),
        "slow_verification": ReplayFixture(
            scenario_id="slow_verification",
            description="Slow verification updates reserve; tighter candidate scheduler fits step 2 within wall.",
            max_wall_seconds=220.0,
            max_cost_usd=5.0,
            steps_bound=2,
            seed_map=seed,
            baseline_response=ReplayEvalOutcome(
                status="ok", score=0.30, eval_wall_seconds=5.0, verification_seconds=40.0
            ),
            steps=(
                ReplayStepScript(1, {"submission/policy.rs": "// slow-1\n"}, ReplayEvalOutcome("ok", 0.55, 5.0, 40.0)),
                ReplayStepScript(2, {"submission/policy.rs": "// slow-2\n"}, ReplayEvalOutcome("ok", 0.85, 5.0, 20.0)),
            ),
            supported_dispatch_actions={1: ("continue_dispatch",), 2: ("reserve_stop",)},
            novel_decision_responses={
                "dispatch:step=2:action=continue_dispatch": ReplayEvalOutcome("ok", 0.85, 5.0, 20.0),
            },
            invariant_checker=_check_slow_verif,
        ),
        "invalid_candidates": ReplayFixture(
            scenario_id="invalid_candidates",
            description="Invalid/rejected candidate is never promoted; later valid candidate succeeds.",
            max_wall_seconds=600.0,
            max_cost_usd=5.0,
            steps_bound=2,
            seed_map=seed,
            baseline_response=ReplayEvalOutcome(status="ok", score=0.40, eval_wall_seconds=5.0),
            steps=(
                ReplayStepScript(
                    1,
                    {"submission/policy.rs": "// broken syntax\n"},
                    ReplayEvalOutcome("rejected", None, 2.0, diagnostics=("compile failed",)),
                ),
                ReplayStepScript(2, {"submission/policy.rs": "// valid fix\n"}, ReplayEvalOutcome("ok", 0.68, 5.0)),
            ),
            invariant_checker=_check_invalid,
        ),
        "failed_baseline": ReplayFixture(
            scenario_id="failed_baseline",
            description="Failed baseline halts optimization immediately and refuses promotion.",
            max_wall_seconds=600.0,
            max_cost_usd=5.0,
            steps_bound=2,
            seed_map=seed,
            baseline_response=ReplayEvalOutcome(
                status="failed", score=None, eval_wall_seconds=5.0, diagnostics=("seed verifier error",)
            ),
            steps=(
                ReplayStepScript(1, {"submission/policy.rs": "// candidate\n"}, ReplayEvalOutcome("ok", 0.90, 5.0)),
            ),
            invariant_checker=_check_failed_baseline,
        ),
        "late_scores": ReplayFixture(
            scenario_id="late_scores",
            description="Late/stale-generation score is ignored and never overwrites champion.",
            max_wall_seconds=600.0,
            max_cost_usd=5.0,
            steps_bound=2,
            seed_map=seed,
            baseline_response=ReplayEvalOutcome(status="ok", score=0.40, eval_wall_seconds=5.0),
            steps=(
                ReplayStepScript(1, {"submission/policy.rs": "// step1\n"}, ReplayEvalOutcome("ok", 0.62, 5.0)),
                ReplayStepScript(
                    2, {"submission/policy.rs": "// late\n"}, ReplayEvalOutcome("ok", 0.95, 5.0, is_late=True)
                ),
            ),
            invariant_checker=_check_late,
        ),
        "timeout": ReplayFixture(
            scenario_id="timeout",
            description="Wall timeout preserves prior verified champion without promoting timed-out slot.",
            max_wall_seconds=200.0,
            max_cost_usd=5.0,
            steps_bound=3,
            base_reserve_seconds=10,
            min_actor_seconds=5,
            seed_map=seed,
            baseline_response=ReplayEvalOutcome(status="ok", score=0.40, eval_wall_seconds=20.0),
            steps=(
                ReplayStepScript(1, {"submission/policy.rs": "// step1\n"}, ReplayEvalOutcome("ok", 0.64, 30.0)),
                ReplayStepScript(
                    2, {"submission/policy.rs": "// step2-timeout\n"}, ReplayEvalOutcome("timed_out", None, 160.0)
                ),
                ReplayStepScript(3, {"submission/policy.rs": "// never-reached\n"}, ReplayEvalOutcome("ok", 0.99, 10.0)),
            ),
            invariant_checker=_check_timeout,
        ),
        "cancel": ReplayFixture(
            scenario_id="cancel",
            description="Cancellation stops dispatch cleanly and refuses post-cancel promotion.",
            max_wall_seconds=600.0,
            max_cost_usd=5.0,
            steps_bound=3,
            seed_map=seed,
            baseline_response=ReplayEvalOutcome(status="ok", score=0.40, eval_wall_seconds=5.0),
            steps=(
                ReplayStepScript(1, {"submission/policy.rs": "// step1\n"}, ReplayEvalOutcome("ok", 0.61, 5.0)),
                ReplayStepScript(
                    2,
                    {"submission/policy.rs": "// cancelled-step\n"},
                    ReplayEvalOutcome("ok", 0.99, 5.0),
                    cancel_before_step=True,
                ),
                ReplayStepScript(3, {"submission/policy.rs": "// never\n"}, ReplayEvalOutcome("ok", 0.99, 5.0)),
            ),
            invariant_checker=_check_cancel,
        ),
        "restart": ReplayFixture(
            scenario_id="restart",
            description="Restart resumes from durable checkpoint without duplicating seed or completed steps.",
            max_wall_seconds=600.0,
            max_cost_usd=5.0,
            steps_bound=2,
            seed_map=seed,
            baseline_response=ReplayEvalOutcome(status="ok", score=0.40, eval_wall_seconds=5.0),
            steps=(
                ReplayStepScript(
                    1,
                    {"submission/policy.rs": "// step1\n"},
                    ReplayEvalOutcome("ok", 0.60, 5.0),
                    restart_after_step=True,
                ),
                ReplayStepScript(2, {"submission/policy.rs": "// step2\n"}, ReplayEvalOutcome("ok", 0.75, 5.0)),
            ),
            invariant_checker=_check_restart,
        ),
    }
    assert tuple(fixtures.keys()) == REQUIRED_REPLAY_SCENARIOS
    return fixtures
