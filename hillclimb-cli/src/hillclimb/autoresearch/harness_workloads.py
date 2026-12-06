"""Verifier-owned policy scorers and default workload builders for AR-SINGLE benchmarks."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .controller_target import sha256_bytes, sha256_file
from .manifests import (
    BaselinePolicyPin,
    CaseGroupSpec,
    CaseGroupsPin,
    ComparisonRulesPin,
    DeadlinePin,
    EditableInputPin,
    ModelSettingsPin,
    ObjectiveDirection,
    PinnedFileInput,
    RetryPolicyPin,
    ScorerPin,
    SetupCostAccountingRule,
    SpendLimitsPin,
    WorkloadManifestV1,
)
from .proposers import policy_sha

__all__ = [
    "BASELINE_CRAFTAX_SEED_POLICY",
    "CaseEvalTelemetry",
    "DeterministicCraftaxHarnessScorer",
    "PolicyCaseScorer",
    "aggregate_case_scores",
    "build_default_ar_single_workload",
    "score_case_group",
]

BASELINE_CRAFTAX_SEED_POLICY = (
    "// craftax-classic baseline forage v0\n"
    "collect_wood();\n"
    "craft_pickaxe();\n"
)


@dataclass(frozen=True, slots=True)
class CaseEvalTelemetry:
    """Verifier-owned timing, spend, and token metering for one evaluation."""

    status: str = "ok"
    eval_wall_seconds: float = 5.0
    verification_seconds: float = 40.0
    llm_cost_usd: float | None = 0.015
    compute_cost_usd: float | None = 0.005
    input_tokens: int = 400
    output_tokens: int = 120
    diagnostics: tuple[str, ...] = ()


class PolicyCaseScorer(Protocol):
    """Protocol implemented strictly in verifier memory (never exposed to candidate arms)."""

    def score_case(
        self,
        candidate_map: Mapping[str, str],
        *,
        case_id: str,
        seed: int,
        split: str,
    ) -> float | None: ...

    def step_telemetry(
        self,
        *,
        step: int,
        slot_tag: str,
        candidate_map: Mapping[str, str],
    ) -> CaseEvalTelemetry: ...

    def proposal_for_step(
        self,
        *,
        step: int,
        slot_tag: str,
        base_candidate: Mapping[str, str],
        model_settings: ModelSettingsPin,
    ) -> dict[str, str]: ...


class DeterministicCraftaxHarnessScorer:
    """Deterministic Craftax-style scorer held strictly inside the verifier process."""

    def __init__(
        self,
        *,
        fail_baseline: bool = False,
        unmeasured_cost: bool = False,
        eval_wall_seconds: float = 5.0,
        verification_seconds: float = 40.0,
    ) -> None:
        self._fail_baseline = fail_baseline
        self._unmeasured_cost = unmeasured_cost
        self._eval_wall_seconds = float(eval_wall_seconds)
        self._verification_seconds = float(verification_seconds)

    def score_case(
        self,
        candidate_map: Mapping[str, str],
        *,
        case_id: str,
        seed: int,
        split: str,
    ) -> float | None:
        del case_id, split
        if self._fail_baseline and not any("strategy:" in v for v in candidate_map.values()):
            return None
        code = "\n".join(candidate_map.values())
        score = 0.40
        if "strategy:foraging_step1" in code or "forage_food()" in code:
            score += 0.16
        if "strategy:shelter_stone_step2" in code or "build_shelter()" in code:
            score += 0.26
        if "strategy:smelter_step3" in code or "craft_iron_furnace()" in code:
            score += 0.03
        seed_jitter = ((int(seed) % 9) - 4) * 0.004
        return round(min(1.0, max(0.0, score + seed_jitter)), 6)

    def step_telemetry(
        self,
        *,
        step: int,
        slot_tag: str,
        candidate_map: Mapping[str, str],
    ) -> CaseEvalTelemetry:
        del slot_tag, candidate_map
        if self._fail_baseline and step == 0:
            return CaseEvalTelemetry(
                status="failed",
                eval_wall_seconds=self._eval_wall_seconds,
                verification_seconds=self._verification_seconds,
                llm_cost_usd=None if self._unmeasured_cost else 0.005,
                compute_cost_usd=None if self._unmeasured_cost else 0.005,
                diagnostics=("injected_baseline_failure",),
            )
        return CaseEvalTelemetry(
            status="ok",
            eval_wall_seconds=self._eval_wall_seconds,
            verification_seconds=self._verification_seconds,
            llm_cost_usd=None if self._unmeasured_cost else 0.015,
            compute_cost_usd=None if self._unmeasured_cost else 0.005,
            input_tokens=400,
            output_tokens=120,
        )

    def proposal_for_step(
        self,
        *,
        step: int,
        slot_tag: str,
        base_candidate: Mapping[str, str],
        model_settings: ModelSettingsPin,
    ) -> dict[str, str]:
        del slot_tag, model_settings
        updated = dict(base_candidate)
        key = next(iter(updated), "submission/policy.rs")
        if step == 1:
            updated[key] = (
                f"{BASELINE_CRAFTAX_SEED_POLICY}forage_food();\ncheck_hunger(); // strategy:foraging_step1\n"
            )
        elif step == 2:
            updated[key] = (
                f"{updated[key].rstrip()}\nbuild_shelter();\ncraft_stone_pickaxe();\n"
                "guard_night(); // strategy:shelter_stone_step2\n"
            )
        elif step == 3:
            updated[key] = (
                f"{updated[key].rstrip()}\ncraft_iron_furnace(); // strategy:smelter_step3\n"
            )
        else:
            updated[key] = f"{updated[key].rstrip()}\n// noop_step_{step}\n"
        return updated


def aggregate_case_scores(scores: Sequence[float | None], aggregation: str) -> tuple[float | None, float]:
    """Aggregate finite case scores while preserving exact coverage fraction."""
    if not scores:
        return None, 0.0
    valid = sorted(float(s) for s in scores if s is not None and math.isfinite(float(s)))
    coverage = round(len(valid) / len(scores), 6)
    if not valid:
        return None, coverage
    if aggregation == "median":
        mid = len(valid) // 2
        val = valid[mid] if len(valid) % 2 == 1 else (valid[mid - 1] + valid[mid]) / 2.0
        return round(val, 6), coverage
    if aggregation == "min":
        return round(valid[0], 6), coverage
    return round(sum(valid) / len(valid), 6), coverage


def score_case_group(
    scorer: PolicyCaseScorer,
    candidate_map: Mapping[str, str],
    group: CaseGroupSpec,
    aggregation: str,
) -> tuple[float | None, float, dict[str, float | None]]:
    """Score every `(case_id, seed)` in `group` strictly inside the verifier."""
    case_scores: dict[str, float | None] = {}
    ordered: list[float | None] = []
    for cid, seed in zip(group.case_ids, group.seeds, strict=True):
        val = scorer.score_case(candidate_map, case_id=cid, seed=seed, split=group.split)
        case_scores[cid] = val
        ordered.append(val)
    agg, cov = aggregate_case_scores(ordered, aggregation)
    return agg, cov, case_scores


def _group_digest(case_ids: Sequence[str], seeds: Sequence[int]) -> str:
    payload = json.dumps({"case_ids": list(case_ids), "seeds": list(seeds)}, sort_keys=True)
    return sha256_bytes(payload.encode("utf-8"))


def build_default_ar_single_workload(
    *,
    scorer_path: Path | None = None,
    grader_path: Path | None = None,
    wall_time_seconds_max: float = 220.0,
    max_cost_usd: float = 2.0,
    max_evaluations: int = 10,
    setup_cost_accounting: SetupCostAccountingRule = SetupCostAccountingRule.INCLUDE_IN_COMPARISON,
    verification_reserve_seconds: int = 120,
    model: str = "openai/gpt-5.4-nano",
    effort: str = "medium",
) -> WorkloadManifestV1:
    """Build a disjoint, digest-pinned `ar_single_workload_manifest.v1` for Craftax local proofs."""
    here = Path(__file__).resolve()
    resolved_scorer = (scorer_path or here).resolve()
    resolved_grader = (grader_path or here).resolve()
    dev_ids = ("dev-craftax-01", "dev-craftax-02", "dev-craftax-03", "dev-craftax-04")
    dev_seeds = (101, 102, 103, 104)
    sel_ids = ("sel-craftax-01", "sel-craftax-02", "sel-craftax-03", "sel-craftax-04")
    sel_seeds = (201, 202, 203, 204)
    hold_ids = (
        "hold-craftax-01",
        "hold-craftax-02",
        "hold-craftax-03",
        "hold-craftax-04",
        "hold-craftax-05",
        "hold-craftax-06",
    )
    hold_seeds = (301, 302, 303, 304, 305, 306)
    seed_bytes = BASELINE_CRAFTAX_SEED_POLICY.encode("utf-8")
    return WorkloadManifestV1(
        workload_id="ar-single-craftax-classic-v1",
        suite="autoresearch",
        task_id="craftax-classic-rust-policy-v1",
        baseline_policy=BaselinePolicyPin(
            policy_id=policy_sha({"submission/policy.rs": BASELINE_CRAFTAX_SEED_POLICY}),
            relative_path="submission/policy.rs",
            sha256=sha256_bytes(seed_bytes),
        ),
        editable_inputs=(
            EditableInputPin(
                lever_id="policy_rs",
                relative_path="submission/policy.rs",
                max_bytes=65_536,
                required_markers=(),
            ),
        ),
        runtime_inputs=(
            PinnedFileInput(
                relative_path="benchmarks/autoresearch/presets/ar-single-classic.toml",
                sha256=sha256_bytes(b"preset=ar-single-classic"),
                size_bytes=24,
            ),
        ),
        scorer=ScorerPin(
            scorer_id="craftax-classic-verifier-v1",
            entrypoint="hillclimb.autoresearch.harness_workloads:DeterministicCraftaxHarnessScorer",
            sha256=sha256_file(resolved_scorer),
            grader_id="ar-single-harness-grader-v1",
            grader_sha256=sha256_file(resolved_grader),
            metric_name="craftax_survival_and_tech_score",
            objective_direction=ObjectiveDirection.MAXIMIZE,
            aggregation="mean",
            score_min=0.0,
            score_max=1.0,
        ),
        case_groups=CaseGroupsPin(
            development=CaseGroupSpec(
                group_id="craftax-dev-4",
                split="development",
                case_ids=dev_ids,
                seeds=dev_seeds,
                digest_sha256=_group_digest(dev_ids, dev_seeds),
                sealed=False,
            ),
            selection=CaseGroupSpec(
                group_id="craftax-sel-4",
                split="selection",
                case_ids=sel_ids,
                seeds=sel_seeds,
                digest_sha256=_group_digest(sel_ids, sel_seeds),
                sealed=False,
            ),
            heldout=CaseGroupSpec(
                group_id="craftax-hold-6",
                split="heldout",
                case_ids=hold_ids,
                seeds=hold_seeds,
                digest_sha256=_group_digest(hold_ids, hold_seeds),
                sealed=True,
            ),
        ),
        model_settings=ModelSettingsPin(
            model=model,
            route="gateway-eval-parity-v1",
            effort=effort,
            temperature=0.0,
            top_p=1.0,
            max_output_tokens=2048,
            seed=42,
            retry_policy=RetryPolicyPin(
                max_attempts=3,
                base_delay_seconds=1.0,
                max_delay_seconds=8.0,
                retryable_statuses=(429, 502, 503, 504),
            ),
        ),
        deadlines=DeadlinePin(
            wall_time_seconds_max=wall_time_seconds_max,
            agent_timeout_seconds=120,
            verifier_timeout_seconds=60,
            verification_reserve_seconds=verification_reserve_seconds,
            plateau_seconds_max=0.0,
        ),
        spend_limits=SpendLimitsPin(
            max_cost_usd=max_cost_usd,
            setup_cost_accounting=setup_cost_accounting,
            max_tokens=100_000,
            max_evaluations=max_evaluations,
        ),
        comparison_rules=ComparisonRulesPin(
            primary_metric="best_verified_improvement_within_budget",
            min_case_coverage=1.0,
            promotion_epsilon=1e-6,
            require_valid_baseline=True,
            pilot_repeat_count=3,
            significance_margin=0.01,
            bootstrap_draws=1000,
            bootstrap_seed=17,
        ),
    )
