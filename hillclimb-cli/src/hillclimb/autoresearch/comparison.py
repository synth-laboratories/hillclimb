"""Paired baseline-vs-candidate evaluation and retained comparison records (Gaps 10 & 12)."""

from __future__ import annotations

import json
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any

from .controller_target import sha256_bytes
from .manifests import (
    ObjectiveDirection,
    SetupCostAccountingRule,
    SourceManifestV1,
    WorkloadManifestV1,
)

__all__ = [
    "COMPARISON_RECORD_SCHEMA",
    "ArmExecutionReceipt",
    "ComparisonRecordV1",
    "ComparisonTerminalState",
    "ComparisonUncertainty",
    "PairedCaseResult",
    "PilotCalibrationReport",
    "apply_setup_cost_rule",
    "calibrate_baseline_pilot",
    "evaluate_paired_comparison",
    "paired_bootstrap_ci",
]

COMPARISON_RECORD_SCHEMA = "ar_single_comparison_record.v1"


class ComparisonTerminalState(StrEnum):
    """Distinct terminal verdicts distinguishing failure modes, cancellation, and unmeasured spend."""

    IMPROVED = "improved"
    NO_IMPROVEMENT = "no_improvement"
    FAILED = "failed"
    TIMED_OUT = "timed_out"
    CANCELED = "canceled"
    UNKNOWN_CHARGE = "unknown_charge"


@dataclass(frozen=True, slots=True)
class PilotCalibrationReport:
    """Empirical baseline repeatability calibration sizing sample count and noise margin."""

    sample_count: int
    mean_score: float
    std_dev: float
    standard_error: float
    recommended_min_samples: int
    calibrated_margin: float
    target_power_se: float
    z_margin: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_count": self.sample_count,
            "mean_score": self.mean_score,
            "std_dev": self.std_dev,
            "standard_error": self.standard_error,
            "recommended_min_samples": self.recommended_min_samples,
            "calibrated_margin": self.calibrated_margin,
            "target_power_se": self.target_power_se,
            "z_margin": self.z_margin,
        }


def calibrate_baseline_pilot(
    repeat_scores: Sequence[float],
    *,
    target_power_se: float = 0.02,
    z_margin: float = 1.96,
) -> PilotCalibrationReport:
    """Calibrate sample count and minimum detectable improvement margin from baseline repeats."""
    if not repeat_scores:
        raise ValueError("repeat_scores must contain at least 1 measurement")
    if target_power_se <= 0.0 or not math.isfinite(target_power_se):
        raise ValueError(f"target_power_se must be positive and finite, got {target_power_se!r}")
    if z_margin < 0.0 or not math.isfinite(z_margin):
        raise ValueError(f"z_margin must be non-negative and finite, got {z_margin!r}")

    scores = [float(s) for s in repeat_scores]
    if any(not math.isfinite(s) for s in scores):
        raise ValueError("repeat_scores must all be finite numbers")

    n = len(scores)
    mean_score = sum(scores) / n
    if n >= 2:
        variance = sum((s - mean_score) ** 2 for s in scores) / (n - 1)
        std_dev = math.sqrt(max(0.0, variance))
    else:
        std_dev = 0.0
    se = std_dev / math.sqrt(n)
    recommended = n if std_dev == 0.0 else max(n, math.ceil((std_dev / target_power_se) ** 2))
    margin = z_margin * se
    return PilotCalibrationReport(
        sample_count=n,
        mean_score=round(mean_score, 8),
        std_dev=round(std_dev, 8),
        standard_error=round(se, 8),
        recommended_min_samples=recommended,
        calibrated_margin=round(margin, 8),
        target_power_se=target_power_se,
        z_margin=z_margin,
    )


@dataclass(frozen=True, slots=True)
class PairedCaseResult:
    """One paired `(case_id, seed)` baseline vs candidate outcome."""

    case_id: str
    seed: int
    split: str
    baseline_score: float | None
    candidate_score: float | None
    delta: float | None
    baseline_passed: bool
    candidate_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "seed": self.seed,
            "split": self.split,
            "baseline_score": self.baseline_score,
            "candidate_score": self.candidate_score,
            "delta": self.delta,
            "baseline_passed": self.baseline_passed,
            "candidate_passed": self.candidate_passed,
        }


@dataclass(frozen=True, slots=True)
class ComparisonUncertainty:
    """Deterministic paired bootstrap confidence interval over matched cases."""

    method: str
    bootstrap_draws: int
    bootstrap_seed: int
    mean_paired_delta: float
    ci95_lower: float
    ci95_upper: float
    win_count: int
    tie_count: int
    loss_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "bootstrap_draws": self.bootstrap_draws,
            "bootstrap_seed": self.bootstrap_seed,
            "mean_paired_delta": self.mean_paired_delta,
            "ci95_lower": self.ci95_lower,
            "ci95_upper": self.ci95_upper,
            "win_count": self.win_count,
            "tie_count": self.tie_count,
            "loss_count": self.loss_count,
        }


def paired_bootstrap_ci(
    deltas: Sequence[float],
    *,
    draws: int = 1000,
    seed: int = 17,
    tie_epsilon: float = 1e-9,
) -> ComparisonUncertainty:
    """Compute deterministic paired bootstrap 95% CI from oriented per-case deltas."""
    if not deltas:
        raise ValueError("deltas must be non-empty for paired bootstrap")
    if draws < 100:
        raise ValueError(f"bootstrap draws must be >= 100, got {draws}")
    vals = [float(d) for d in deltas]
    if not all(math.isfinite(value) for value in vals):
        raise ValueError("paired_bootstrap_requires_finite_deltas")
    n = len(vals)
    mean_delta = sum(vals) / n
    wins = sum(1 for d in vals if d > tie_epsilon)
    losses = sum(1 for d in vals if d < -tie_epsilon)
    ties = n - wins - losses

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(draws):
        sample_sum = sum(vals[rng.randrange(n)] for _ in range(n))
        boot_means.append(sample_sum / n)
    boot_means.sort()
    lo_idx = max(0, min(draws - 1, int(0.025 * draws)))
    hi_idx = max(0, min(draws - 1, int(0.975 * draws)))
    return ComparisonUncertainty(
        method="paired_bootstrap_percentile",
        bootstrap_draws=draws,
        bootstrap_seed=seed,
        mean_paired_delta=round(mean_delta, 8),
        ci95_lower=round(boot_means[lo_idx], 8),
        ci95_upper=round(boot_means[hi_idx], 8),
        win_count=wins,
        tie_count=ties,
        loss_count=losses,
    )


def apply_setup_cost_rule(
    *,
    eval_cost_usd: float | None,
    setup_cost_usd: float | None,
    rule: SetupCostAccountingRule,
    amortization_runs: int = 1,
) -> tuple[float | None, bool]:
    """Apply the manifest's declared setup-cost rule; missing measurements stay ``None``."""
    if eval_cost_usd is None or not math.isfinite(float(eval_cost_usd)):
        return None, False
    eval_val = float(eval_cost_usd)
    if rule is SetupCostAccountingRule.EXCLUDE_SHARED_WITH_RECEIPT:
        return round(eval_val, 6), True
    if setup_cost_usd is None or not math.isfinite(float(setup_cost_usd)):
        return None, False
    setup_val = float(setup_cost_usd)
    if rule is SetupCostAccountingRule.INCLUDE_IN_COMPARISON:
        return round(eval_val + setup_val, 6), True
    divisor = max(1, int(amortization_runs))
    return round(eval_val + (setup_val / divisor), 6), True


@dataclass(frozen=True, slots=True)
class ArmExecutionReceipt:
    """Immutable execution, provenance, and scoring receipt for one controller arm."""

    arm_role: str
    patch_sha256: str
    base_tree_sha256: str
    resulting_tree_sha256: str | None
    build_status: str
    loaded_runtime_sha256: str | None
    loaded_schedule_sha256: str | None
    scheduler_policy_name: str | None
    execution_verified: bool
    terminal_status: str
    stop_reason: str
    champion_policy_id: str | None
    baseline_seed_public_score: float | None
    baseline_seed_heldout_score: float | None
    public_screening_score: float | None
    sealed_heldout_score: float | None
    selection_case_scores: Mapping[str, float | None]
    heldout_case_scores: Mapping[str, float | None]
    case_coverage: float
    time_to_first_promotion_seconds: float | None
    cost_to_first_promotion_usd: float | None
    eval_cost_usd: float | None
    setup_cost_usd: float | None
    total_cost_usd: float | None
    cost_measured: bool
    total_wall_seconds: float
    evaluations_used: int
    tokens_used: int
    replay_passed: bool | None = None
    error_detail: str | None = None
    replay_report_path: str | None = None
    iteration_history_path: str | None = None
    summary_path: str | None = None

    def __post_init__(self) -> None:
        if self.arm_role not in ("baseline", "candidate"):
            raise ValueError(f"arm_role must be 'baseline' or 'candidate', got {self.arm_role!r}")
        if self.build_status not in ("built", "patch_rejected", "build_failed"):
            raise ValueError(f"unexpected build_status {self.build_status!r}")
        scores = (
            self.baseline_seed_public_score, self.baseline_seed_heldout_score,
            self.public_screening_score, self.sealed_heldout_score,
            *self.selection_case_scores.values(), *self.heldout_case_scores.values(),
        )
        if any(score is not None and not math.isfinite(score) for score in scores):
            raise ValueError("arm_scores_must_be_finite_or_null")
        if not 0 <= self.case_coverage <= 1:
            raise ValueError("arm_case_coverage_out_of_range")
        object.__setattr__(
            self,
            "selection_case_scores",
            MappingProxyType(dict(self.selection_case_scores)),
        )
        object.__setattr__(
            self,
            "heldout_case_scores",
            MappingProxyType(dict(self.heldout_case_scores)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm_role": self.arm_role,
            "patch_sha256": self.patch_sha256,
            "base_tree_sha256": self.base_tree_sha256,
            "resulting_tree_sha256": self.resulting_tree_sha256,
            "build_status": self.build_status,
            "loaded_runtime_sha256": self.loaded_runtime_sha256,
            "loaded_schedule_sha256": self.loaded_schedule_sha256,
            "scheduler_policy_name": self.scheduler_policy_name,
            "execution_verified": self.execution_verified,
            "terminal_status": self.terminal_status,
            "stop_reason": self.stop_reason,
            "champion_policy_id": self.champion_policy_id,
            "baseline_seed_public_score": self.baseline_seed_public_score,
            "baseline_seed_heldout_score": self.baseline_seed_heldout_score,
            "public_screening_score": self.public_screening_score,
            "sealed_heldout_score": self.sealed_heldout_score,
            "selection_case_scores": dict(self.selection_case_scores),
            "heldout_case_scores": dict(self.heldout_case_scores),
            "case_coverage": self.case_coverage,
            "time_to_first_promotion_seconds": self.time_to_first_promotion_seconds,
            "cost_to_first_promotion_usd": self.cost_to_first_promotion_usd,
            "eval_cost_usd": self.eval_cost_usd,
            "setup_cost_usd": self.setup_cost_usd,
            "total_cost_usd": self.total_cost_usd,
            "cost_measured": self.cost_measured,
            "total_wall_seconds": round(self.total_wall_seconds, 6),
            "evaluations_used": self.evaluations_used,
            "tokens_used": self.tokens_used,
            "replay_passed": self.replay_passed,
            "error_detail": self.error_detail,
            "replay_report_path": self.replay_report_path,
            "iteration_history_path": self.iteration_history_path,
            "summary_path": self.summary_path,
        }


@dataclass(frozen=True, slots=True)
class ComparisonRecordV1:
    """Full and compact paired comparison record exposed to the outer swarm (Gaps 10 & 12)."""

    comparison_id: str
    schema_version: str
    terminal_state: ComparisonTerminalState
    winner: str | None
    refusal_reason: str | None
    best_verified_improvement_within_budget: float | None
    public_screening_delta: float | None
    baseline_public_score: float | None
    candidate_public_score: float | None
    baseline_heldout_score: float | None
    candidate_heldout_score: float | None
    time_to_first_promotion_seconds: float | None
    cost_to_first_promotion_usd: float | None
    baseline_time_to_first_promotion_seconds: float | None
    baseline_cost_to_first_promotion_usd: float | None
    case_coverage: float
    baseline_case_coverage: float
    candidate_case_coverage: float
    setup_cost_accounting: SetupCostAccountingRule
    baseline_comparable_cost_usd: float | None
    candidate_comparable_cost_usd: float | None
    total_comparison_cost_usd: float | None
    per_pair_results: tuple[PairedCaseResult, ...]
    uncertainty: ComparisonUncertainty | None
    pilot_calibration: PilotCalibrationReport | None
    significance_threshold: float
    retained_digests: Mapping[str, str | None]
    evidence_links: Mapping[str, str]
    baseline_arm: ArmExecutionReceipt
    candidate_arm: ArmExecutionReceipt
    transfer_claim_eligible: bool = False
    workloads_passed_count: int = 0

    def to_outer_swarm_summary(self) -> dict[str, Any]:
        """Return compact comparison payload consumed directly by outer-swarm proposers."""
        return {
            "schema_version": self.schema_version,
            "comparison_id": self.comparison_id,
            "terminal_state": self.terminal_state.value,
            "winner": self.winner,
            "refusal_reason": self.refusal_reason,
            "best_verified_improvement_within_budget": self.best_verified_improvement_within_budget,
            "public_screening_delta": self.public_screening_delta,
            "baseline_heldout_score": self.baseline_heldout_score,
            "candidate_heldout_score": self.candidate_heldout_score,
            "time_to_first_promotion_seconds": self.time_to_first_promotion_seconds,
            "cost_to_first_promotion_usd": self.cost_to_first_promotion_usd,
            "case_coverage": self.case_coverage,
            "per_pair_results": [p.to_dict() for p in self.per_pair_results],
            "uncertainty": self.uncertainty.to_dict() if self.uncertainty is not None else None,
            "significance_threshold": self.significance_threshold,
            "retained_digests": dict(self.retained_digests),
            "evidence_links": dict(self.evidence_links),
            "transfer_claim_eligible": self.transfer_claim_eligible,
            "workloads_passed_count": self.workloads_passed_count,
        }

    def to_dict(self) -> dict[str, Any]:
        doc = self.to_outer_swarm_summary()
        doc.update(
            {
                "baseline_public_score": self.baseline_public_score,
                "candidate_public_score": self.candidate_public_score,
                "baseline_time_to_first_promotion_seconds": self.baseline_time_to_first_promotion_seconds,
                "baseline_cost_to_first_promotion_usd": self.baseline_cost_to_first_promotion_usd,
                "baseline_case_coverage": self.baseline_case_coverage,
                "candidate_case_coverage": self.candidate_case_coverage,
                "setup_cost_accounting": self.setup_cost_accounting.value,
                "baseline_comparable_cost_usd": self.baseline_comparable_cost_usd,
                "candidate_comparable_cost_usd": self.candidate_comparable_cost_usd,
                "total_comparison_cost_usd": self.total_comparison_cost_usd,
                "pilot_calibration": (
                    self.pilot_calibration.to_dict() if self.pilot_calibration is not None else None
                ),
                "baseline_arm": self.baseline_arm.to_dict(),
                "candidate_arm": self.candidate_arm.to_dict(),
            }
        )
        return doc

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return path


def _oriented_delta(
    baseline_val: float | None,
    candidate_val: float | None,
    direction: ObjectiveDirection,
) -> float | None:
    if baseline_val is None or candidate_val is None:
        return None
    raw = float(candidate_val) - float(baseline_val)
    return round(-raw if direction is ObjectiveDirection.MINIMIZE else raw, 8)


def _baseline_invalid_reason(
    baseline: ArmExecutionReceipt,
    *,
    min_case_coverage: float,
) -> str | None:
    if baseline.build_status != "built":
        return f"missing_or_invalid_baseline:build_status={baseline.build_status}"
    if not baseline.execution_verified:
        return "missing_or_invalid_baseline:execution_unverified"
    if baseline.terminal_status != "completed":
        return f"missing_or_invalid_baseline:terminal_status={baseline.terminal_status}"
    if baseline.baseline_seed_public_score is None or baseline.sealed_heldout_score is None:
        return "missing_or_invalid_baseline:missing_baseline_scores"
    if baseline.case_coverage < min_case_coverage:
        return (
            f"missing_or_invalid_baseline:case_coverage={baseline.case_coverage:.4f}"
            f"<{min_case_coverage:.4f}"
        )
    return None


def _exceeded_budget_reason(
    baseline: ArmExecutionReceipt,
    candidate: ArmExecutionReceipt,
    *,
    baseline_cost: float | None,
    candidate_cost: float | None,
    workload: WorkloadManifestV1,
) -> str | None:
    limits = workload.spend_limits
    for role, arm, cost in (
        ("baseline", baseline, baseline_cost),
        ("candidate", candidate, candidate_cost),
    ):
        if cost is not None and cost > limits.max_cost_usd + 1e-9:
            return f"{role}_budget_exceeded:cost={cost}>{limits.max_cost_usd}"
        if limits.max_tokens is not None and arm.tokens_used > limits.max_tokens:
            return f"{role}_budget_exceeded:tokens={arm.tokens_used}>{limits.max_tokens}"
        if limits.max_evaluations is not None and arm.evaluations_used > limits.max_evaluations:
            return f"{role}_budget_exceeded:evals={arm.evaluations_used}>{limits.max_evaluations}"
    return None


def evaluate_paired_comparison(
    *,
    comparison_id: str,
    source_manifest: SourceManifestV1,
    workload_manifest: WorkloadManifestV1,
    baseline_arm: ArmExecutionReceipt,
    candidate_arm: ArmExecutionReceipt,
    pilot_calibration: PilotCalibrationReport | None = None,
    evidence_links: Mapping[str, str] | None = None,
    shared_setup_amortization_runs: int = 1,
) -> ComparisonRecordV1:
    """Compare verified baseline and candidate receipts on identical splits, rules, and budget."""
    rules = workload_manifest.comparison_rules
    spend_rule = workload_manifest.spend_limits.setup_cost_accounting
    direction = workload_manifest.scorer.objective_direction

    base_cost, base_cost_ok = (
        apply_setup_cost_rule(
            eval_cost_usd=baseline_arm.eval_cost_usd,
            setup_cost_usd=baseline_arm.setup_cost_usd,
            rule=spend_rule,
            amortization_runs=shared_setup_amortization_runs,
        )
        if baseline_arm.cost_measured
        else (None, False)
    )
    cand_cost, cand_cost_ok = (
        apply_setup_cost_rule(
            eval_cost_usd=candidate_arm.eval_cost_usd,
            setup_cost_usd=candidate_arm.setup_cost_usd,
            rule=spend_rule,
            amortization_runs=shared_setup_amortization_runs,
        )
        if candidate_arm.cost_measured
        else (None, False)
    )
    total_cost: float | None = (
        round(base_cost + cand_cost, 6) if (base_cost is not None and cand_cost is not None) else None
    )

    threshold = max(
        rules.promotion_epsilon,
        pilot_calibration.calibrated_margin if pilot_calibration is not None else rules.significance_margin,
    )
    retained_digests: dict[str, str | None] = {
        "source_manifest_sha256": source_manifest.manifest_sha256,
        "source_commit": source_manifest.source_revision.commit_sha,
        "source_tree_sha256": source_manifest.source_revision.tree_sha256,
        "workload_manifest_sha256": workload_manifest.manifest_sha256,
        "scorer_sha256": workload_manifest.scorer.sha256,
        "grader_sha256": workload_manifest.scorer.grader_sha256,
        "baseline_policy_sha256": workload_manifest.baseline_policy.sha256,
        "baseline_tree_sha256": baseline_arm.resulting_tree_sha256,
        "baseline_loaded_runtime_sha256": baseline_arm.loaded_runtime_sha256,
        "baseline_loaded_schedule_sha256": baseline_arm.loaded_schedule_sha256,
        "candidate_patch_sha256": candidate_arm.patch_sha256,
        "candidate_tree_sha256": candidate_arm.resulting_tree_sha256,
        "candidate_loaded_runtime_sha256": candidate_arm.loaded_runtime_sha256,
        "candidate_loaded_schedule_sha256": candidate_arm.loaded_schedule_sha256,
    }
    if candidate_arm.replay_report_path and not evidence_links:
        evidence_links = {"candidate_replay_report": candidate_arm.replay_report_path}

    heldout_spec = workload_manifest.case_groups.heldout
    paired_results: list[PairedCaseResult] = []
    valid_deltas: list[float] = []
    for cid, seed in zip(heldout_spec.case_ids, heldout_spec.seeds, strict=True):
        b_score = baseline_arm.heldout_case_scores.get(cid)
        c_score = candidate_arm.heldout_case_scores.get(cid)
        delta = _oriented_delta(b_score, c_score, direction)
        if delta is not None:
            valid_deltas.append(delta)
        paired_results.append(
            PairedCaseResult(
                case_id=cid,
                seed=seed,
                split="heldout",
                baseline_score=b_score,
                candidate_score=c_score,
                delta=delta,
                baseline_passed=(b_score is not None and math.isfinite(b_score)),
                candidate_passed=(c_score is not None and math.isfinite(c_score)),
            )
        )

    paired_coverage = len(valid_deltas) / len(paired_results) if paired_results else 0.0
    joint_coverage = min(baseline_arm.case_coverage, candidate_arm.case_coverage, paired_coverage)
    public_delta = _oriented_delta(
        baseline_arm.public_screening_score,
        candidate_arm.public_screening_score,
        direction,
    )

    # Determine fail-closed refusal reasons before computing verified improvement.
    refusal_reason: str | None = _baseline_invalid_reason(
        baseline_arm, min_case_coverage=rules.min_case_coverage
    )
    state: ComparisonTerminalState | None = (
        ComparisonTerminalState.FAILED if refusal_reason is not None else None
    )

    if state is None:
        if candidate_arm.build_status == "patch_rejected":
            state = ComparisonTerminalState.FAILED
            refusal_reason = f"candidate_patch_rejected:{candidate_arm.error_detail or 'out_of_scope'}"
        elif candidate_arm.build_status == "build_failed":
            state = ComparisonTerminalState.FAILED
            refusal_reason = f"candidate_build_failed:{candidate_arm.error_detail or 'compile_error'}"
        elif not candidate_arm.execution_verified:
            state = ComparisonTerminalState.FAILED
            refusal_reason = "candidate_execution_unverified"
        elif baseline_arm.terminal_status in ("cancelled", "canceled") or candidate_arm.terminal_status in (
            "cancelled",
            "canceled",
        ):
            state = ComparisonTerminalState.CANCELED
            refusal_reason = "arm_canceled"
        elif baseline_arm.terminal_status == "timed_out" or candidate_arm.terminal_status == "timed_out":
            state = ComparisonTerminalState.TIMED_OUT
            refusal_reason = "arm_timed_out"
        elif not (base_cost_ok and cand_cost_ok):
            state = ComparisonTerminalState.UNKNOWN_CHARGE
            refusal_reason = "unknown_charge:missing_monitored_spend"
        else:
            budget_err = _exceeded_budget_reason(
                baseline_arm,
                candidate_arm,
                baseline_cost=base_cost,
                candidate_cost=cand_cost,
                workload=workload_manifest,
            )
            if budget_err is not None:
                state = ComparisonTerminalState.FAILED
                refusal_reason = budget_err
            elif candidate_arm.terminal_status != "completed":
                state = ComparisonTerminalState.FAILED
                refusal_reason = f"candidate_terminal_status:{candidate_arm.terminal_status}"
            elif candidate_arm.sealed_heldout_score is None:
                state = ComparisonTerminalState.FAILED
                refusal_reason = "candidate_missing_heldout_score"
            elif joint_coverage < rules.min_case_coverage or not valid_deltas:
                state = ComparisonTerminalState.FAILED
                refusal_reason = (
                    f"insufficient_case_coverage:{joint_coverage:.4f}"
                    f"<{rules.min_case_coverage:.4f}"
                )

    best_improvement: float | None = None
    uncertainty: ComparisonUncertainty | None = None
    winner: str | None = None
    workloads_passed = 0

    if state is None:
        heldout_delta = _oriented_delta(
            baseline_arm.sealed_heldout_score,
            candidate_arm.sealed_heldout_score,
            direction,
        )
        assert heldout_delta is not None
        best_improvement = heldout_delta
        uncertainty = paired_bootstrap_ci(
            valid_deltas,
            draws=rules.bootstrap_draws,
            seed=rules.bootstrap_seed,
            tie_epsilon=rules.promotion_epsilon,
        )
        if best_improvement > threshold and uncertainty.ci95_lower > 0:
            state = ComparisonTerminalState.IMPROVED
            winner = "candidate"
            workloads_passed = 1
        else:
            state = ComparisonTerminalState.NO_IMPROVEMENT
            winner = "baseline" if best_improvement < -rules.promotion_epsilon and uncertainty.ci95_upper < 0 else "tie"

    resolved_id = comparison_id.strip() or sha256_bytes(
        json.dumps(retained_digests, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    return ComparisonRecordV1(
        comparison_id=resolved_id,
        schema_version=COMPARISON_RECORD_SCHEMA,
        terminal_state=state,
        winner=winner,
        refusal_reason=refusal_reason,
        best_verified_improvement_within_budget=best_improvement,
        public_screening_delta=public_delta,
        baseline_public_score=baseline_arm.public_screening_score,
        candidate_public_score=candidate_arm.public_screening_score,
        baseline_heldout_score=baseline_arm.sealed_heldout_score,
        candidate_heldout_score=candidate_arm.sealed_heldout_score,
        time_to_first_promotion_seconds=candidate_arm.time_to_first_promotion_seconds,
        cost_to_first_promotion_usd=candidate_arm.cost_to_first_promotion_usd,
        baseline_time_to_first_promotion_seconds=baseline_arm.time_to_first_promotion_seconds,
        baseline_cost_to_first_promotion_usd=baseline_arm.cost_to_first_promotion_usd,
        case_coverage=joint_coverage,
        baseline_case_coverage=baseline_arm.case_coverage,
        candidate_case_coverage=candidate_arm.case_coverage,
        setup_cost_accounting=spend_rule,
        baseline_comparable_cost_usd=base_cost,
        candidate_comparable_cost_usd=cand_cost,
        total_comparison_cost_usd=total_cost,
        per_pair_results=tuple(paired_results),
        uncertainty=uncertainty,
        pilot_calibration=pilot_calibration,
        significance_threshold=round(threshold, 8),
        retained_digests=MappingProxyType(retained_digests),
        evidence_links=MappingProxyType(dict(evidence_links or {})),
        baseline_arm=baseline_arm,
        candidate_arm=candidate_arm,
        transfer_claim_eligible=False,
        workloads_passed_count=workloads_passed,
    )
