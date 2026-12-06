"""Declarative `[mapo]` and `[gelo]` algorithm option tables for ``optimizer.toml``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Optional

from ._common import (
    OptimizerConfigError,
    _reject_unknown_keys,
    _require_bool,
    _require_float,
    _require_int,
    _require_nonempty_str,
    _require_str_tuple,
)

_MAPO_STAGE_RANK = {"harness": 1, "prompt": 2, "weights": 3}
_MAPO_AGGREGATORS = frozenset(
    {"constrained_argmax", "weighted_sum", "lexicographic", "score_with_timeout_guard"}
)
_MAPO_WEIGHT_KINDS = frozenset({"rlvr", "sft"})
_GELO_INTERVENTIONS = frozenset(
    {
        "prompt_patch",
        "harness_patch",
        "source_edit",
        "environment_patch",
        "model_route_patch",
        "sft",
        "fbc",
        "opsd",
        "rlvr",
    }
)


@dataclass(frozen=True, slots=True)
class MapoSectionConfig:
    """Declarative `[mapo]` table matching Rust `MapoOptions`."""

    stages: tuple[str, ...] = ("harness", "prompt")
    proposals_per_stage: int = 2
    aggregator: str = "constrained_argmax"
    max_timeout_rate: float = 0.50
    max_cost_usd: Optional[float] = None
    min_pass_rate: float = 0.0
    cost_penalty_weight: float = 0.05
    timeout_penalty_weight: float = 0.25
    pass_rate_weight: float = 0.20
    min_val_margin: float = 1e-6
    weights_training_kind: str = "rlvr"
    allowed_harness_fields: Optional[tuple[str, ...]] = None
    allowed_prompt_fields: Optional[tuple[str, ...]] = None
    eval_candidate_on_val_always: bool = True

    def to_search_options(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "stages": list(self.stages),
            "proposals_per_stage": self.proposals_per_stage,
            "aggregator": self.aggregator,
            "max_timeout_rate": self.max_timeout_rate,
            "max_cost_usd": self.max_cost_usd,
            "min_pass_rate": self.min_pass_rate,
            "cost_penalty_weight": self.cost_penalty_weight,
            "timeout_penalty_weight": self.timeout_penalty_weight,
            "pass_rate_weight": self.pass_rate_weight,
            "min_val_margin": self.min_val_margin,
            "weights_training_kind": self.weights_training_kind,
            "allowed_harness_fields": (
                list(self.allowed_harness_fields)
                if self.allowed_harness_fields is not None
                else None
            ),
            "allowed_prompt_fields": (
                list(self.allowed_prompt_fields)
                if self.allowed_prompt_fields is not None
                else None
            ),
            "eval_candidate_on_val_always": self.eval_candidate_on_val_always,
        }
        return payload


@dataclass(frozen=True, slots=True)
class GeloSectionConfig:
    """Declarative `[gelo]` table matching Rust `GeloOptions`."""

    acceptance_panel_size: int = 0
    measure_champion: bool = False
    measure_both_rulers: bool = False
    proposal_step_budget: int = 4
    no_progress_step_limit: int = 2
    min_branch_budget: int = 1
    enabled_interventions: tuple[str, ...] = ("prompt_patch",)
    protected_achievements: tuple[str, ...] = ()
    max_rollouts: int = 4096
    full_rollout_budget_per_step: int = 1
    theme_aux_budget_per_step: int = 16
    theme_partial_policy_calls: int = 8
    consolidation_reserve: int = 18
    consolidation_proposal_steps: Optional[int] = None
    consolidation_search_seeds: int = 1
    interleave_consolidation: bool = False
    parallel_theme_panels: bool = False
    async_theme_lookahead: bool = False
    async_panel_refill: bool = False
    stream_fork_verifiers: bool = False
    adaptive_discovery: bool = False
    frontier_refresh: int = 1
    theme_finalize_min_checkpoints: int = 2
    theme_start_score_band: tuple[float, float] = (0.0, 0.30)
    theme_saturation_min_rollouts: int = 2
    theme_saturation_threshold: float = 0.80
    consolidation_max_themes: int = 4
    promotion_min_seeds: int = 8
    promotion_margin: float = 0.05

    def to_search_options(self) -> dict[str, object]:
        return {
            "acceptance_panel_size": self.acceptance_panel_size,
            "measure_champion": self.measure_champion,
            "measure_both_rulers": self.measure_both_rulers,
            "proposal_step_budget": self.proposal_step_budget,
            "no_progress_step_limit": self.no_progress_step_limit,
            "min_branch_budget": self.min_branch_budget,
            "enabled_interventions": list(self.enabled_interventions),
            "protected_achievements": list(self.protected_achievements),
            "max_rollouts": self.max_rollouts,
            "full_rollout_budget_per_step": self.full_rollout_budget_per_step,
            "theme_aux_budget_per_step": self.theme_aux_budget_per_step,
            "theme_partial_policy_calls": self.theme_partial_policy_calls,
            "consolidation_reserve": self.consolidation_reserve,
            "consolidation_proposal_steps": self.consolidation_proposal_steps,
            "consolidation_search_seeds": self.consolidation_search_seeds,
            "interleave_consolidation": self.interleave_consolidation,
            "parallel_theme_panels": self.parallel_theme_panels,
            "async_theme_lookahead": self.async_theme_lookahead,
            "async_panel_refill": self.async_panel_refill,
            "stream_fork_verifiers": self.stream_fork_verifiers,
            "adaptive_discovery": self.adaptive_discovery,
            "frontier_refresh": self.frontier_refresh,
            "theme_finalize_min_checkpoints": self.theme_finalize_min_checkpoints,
            "theme_start_score_band": list(self.theme_start_score_band),
            "theme_saturation_min_rollouts": self.theme_saturation_min_rollouts,
            "theme_saturation_threshold": self.theme_saturation_threshold,
            "consolidation_max_themes": self.consolidation_max_themes,
            "promotion_min_seeds": self.promotion_min_seeds,
            "promotion_margin": self.promotion_margin,
        }


def _parse_mapo_section(raw: Mapping[str, object]) -> MapoSectionConfig:
    _reject_unknown_keys(
        raw,
        frozenset(
            {
                "stages",
                "proposals_per_stage",
                "aggregator",
                "max_timeout_rate",
                "max_cost_usd",
                "min_pass_rate",
                "cost_penalty_weight",
                "timeout_penalty_weight",
                "pass_rate_weight",
                "min_val_margin",
                "weights_training_kind",
                "allowed_harness_fields",
                "allowed_prompt_fields",
                "eval_candidate_on_val_always",
            }
        ),
        "mapo",
    )
    stages = _require_str_tuple(raw.get("stages", ("harness", "prompt")), "mapo.stages")
    if not stages or len(stages) > 3:
        raise OptimizerConfigError("mapo.stages requires 1 to 3 strictly increasing stages")
    for stage in stages:
        if stage not in _MAPO_STAGE_RANK:
            raise OptimizerConfigError(
                f"mapo.stages contains unsupported stage {stage!r}; expected one of {sorted(_MAPO_STAGE_RANK)}"
            )
    for left, right in zip(stages, stages[1:]):
        if _MAPO_STAGE_RANK[left] >= _MAPO_STAGE_RANK[right]:
            raise OptimizerConfigError(
                f"mapo.stages must be strictly monotonic (harness -> prompt -> weights), got {list(stages)!r}"
            )
    aggregator = _require_nonempty_str(
        raw.get("aggregator", "constrained_argmax"), "mapo.aggregator"
    )
    if aggregator not in _MAPO_AGGREGATORS:
        raise OptimizerConfigError(
            f"mapo.aggregator must be one of {sorted(_MAPO_AGGREGATORS)}, got {aggregator!r}"
        )
    weights_kind = _require_nonempty_str(
        raw.get("weights_training_kind", "rlvr"), "mapo.weights_training_kind"
    )
    if weights_kind not in _MAPO_WEIGHT_KINDS:
        raise OptimizerConfigError(
            f"mapo.weights_training_kind must be one of {sorted(_MAPO_WEIGHT_KINDS)}, got {weights_kind!r}"
        )
    max_timeout_rate = _require_float(
        raw.get("max_timeout_rate", 0.50), "mapo.max_timeout_rate", minimum=0.0
    )
    min_pass_rate = _require_float(
        raw.get("min_pass_rate", 0.0), "mapo.min_pass_rate", minimum=0.0
    )
    if max_timeout_rate > 1.0 or min_pass_rate > 1.0:
        raise OptimizerConfigError("mapo.max_timeout_rate and mapo.min_pass_rate must be <= 1.0")
    return MapoSectionConfig(
        stages=stages,
        proposals_per_stage=_require_int(
            raw.get("proposals_per_stage", 2), "mapo.proposals_per_stage", minimum=1, maximum=64
        ),
        aggregator=aggregator,
        max_timeout_rate=max_timeout_rate,
        max_cost_usd=(
            _require_float(raw["max_cost_usd"], "mapo.max_cost_usd", minimum=0.0)
            if "max_cost_usd" in raw
            else None
        ),
        min_pass_rate=min_pass_rate,
        cost_penalty_weight=_require_float(
            raw.get("cost_penalty_weight", 0.05), "mapo.cost_penalty_weight", minimum=0.0
        ),
        timeout_penalty_weight=_require_float(
            raw.get("timeout_penalty_weight", 0.25), "mapo.timeout_penalty_weight", minimum=0.0
        ),
        pass_rate_weight=_require_float(
            raw.get("pass_rate_weight", 0.20), "mapo.pass_rate_weight", minimum=0.0
        ),
        min_val_margin=_require_float(
            raw.get("min_val_margin", 1e-6), "mapo.min_val_margin", minimum=0.0
        ),
        weights_training_kind=weights_kind,
        allowed_harness_fields=(
            _require_str_tuple(raw["allowed_harness_fields"], "mapo.allowed_harness_fields")
            if "allowed_harness_fields" in raw
            else None
        ),
        allowed_prompt_fields=(
            _require_str_tuple(raw["allowed_prompt_fields"], "mapo.allowed_prompt_fields")
            if "allowed_prompt_fields" in raw
            else None
        ),
        eval_candidate_on_val_always=_require_bool(
            raw.get("eval_candidate_on_val_always", True), "mapo.eval_candidate_on_val_always"
        ),
    )


def _parse_gelo_section(raw: Mapping[str, object]) -> GeloSectionConfig:
    _reject_unknown_keys(
        raw,
        frozenset(
            {
                "acceptance_panel_size",
                "measure_champion",
                "measure_both_rulers",
                "proposal_step_budget",
                "no_progress_step_limit",
                "min_branch_budget",
                "enabled_interventions",
                "protected_achievements",
                "max_rollouts",
                "full_rollout_budget_per_step",
                "theme_aux_budget_per_step",
                "theme_partial_policy_calls",
                "consolidation_reserve",
                "consolidation_proposal_steps",
                "consolidation_search_seeds",
                "interleave_consolidation",
                "parallel_theme_panels",
                "async_theme_lookahead",
                "async_panel_refill",
                "stream_fork_verifiers",
                "adaptive_discovery",
                "frontier_refresh",
                "theme_finalize_min_checkpoints",
                "theme_start_score_band",
                "theme_saturation_min_rollouts",
                "theme_saturation_threshold",
                "consolidation_max_themes",
                "promotion_min_seeds",
                "promotion_margin",
            }
        ),
        "gelo",
    )
    interventions = _require_str_tuple(
        raw.get("enabled_interventions", ("prompt_patch",)), "gelo.enabled_interventions"
    )
    if not interventions or any(item not in _GELO_INTERVENTIONS for item in interventions):
        raise OptimizerConfigError(
            f"gelo.enabled_interventions must be non-empty subset of {sorted(_GELO_INTERVENTIONS)}"
        )
    raw_band = raw.get("theme_start_score_band", (0.0, 0.30))
    if not isinstance(raw_band, Sequence) or isinstance(raw_band, (str, bytes)) or len(raw_band) != 2:
        raise OptimizerConfigError("gelo.theme_start_score_band must be a 2-element [lo, hi] array")
    band_lo = _require_float(raw_band[0], "gelo.theme_start_score_band[0]", minimum=0.0)
    band_hi = _require_float(raw_band[1], "gelo.theme_start_score_band[1]", minimum=0.0)
    if band_lo > band_hi or band_hi > 1.0:
        raise OptimizerConfigError("gelo.theme_start_score_band requires 0.0 <= lo <= hi <= 1.0")
    sat_threshold = _require_float(
        raw.get("theme_saturation_threshold", 0.80), "gelo.theme_saturation_threshold", minimum=0.0
    )
    if sat_threshold > 1.0:
        raise OptimizerConfigError("gelo.theme_saturation_threshold must be <= 1.0")
    return GeloSectionConfig(
        acceptance_panel_size=_require_int(
            raw.get("acceptance_panel_size", 0), "gelo.acceptance_panel_size", minimum=0, maximum=4096
        ),
        measure_champion=_require_bool(raw.get("measure_champion", False), "gelo.measure_champion"),
        measure_both_rulers=_require_bool(
            raw.get("measure_both_rulers", False), "gelo.measure_both_rulers"
        ),
        proposal_step_budget=_require_int(
            raw.get("proposal_step_budget", 4), "gelo.proposal_step_budget", minimum=1, maximum=64
        ),
        no_progress_step_limit=_require_int(
            raw.get("no_progress_step_limit", 2), "gelo.no_progress_step_limit", minimum=1, maximum=64
        ),
        min_branch_budget=_require_int(
            raw.get("min_branch_budget", 1), "gelo.min_branch_budget", minimum=1, maximum=4096
        ),
        enabled_interventions=interventions,
        protected_achievements=_require_str_tuple(
            raw.get("protected_achievements", ()), "gelo.protected_achievements"
        ),
        max_rollouts=_require_int(
            raw.get("max_rollouts", 4096), "gelo.max_rollouts", minimum=1, maximum=65_536
        ),
        full_rollout_budget_per_step=_require_int(
            raw.get("full_rollout_budget_per_step", 1),
            "gelo.full_rollout_budget_per_step",
            minimum=1,
            maximum=65_536,
        ),
        theme_aux_budget_per_step=_require_int(
            raw.get("theme_aux_budget_per_step", 16),
            "gelo.theme_aux_budget_per_step",
            minimum=0,
            maximum=4096,
        ),
        theme_partial_policy_calls=_require_int(
            raw.get("theme_partial_policy_calls", 8),
            "gelo.theme_partial_policy_calls",
            minimum=1,
            maximum=4096,
        ),
        consolidation_reserve=_require_int(
            raw.get("consolidation_reserve", 18),
            "gelo.consolidation_reserve",
            minimum=0,
            maximum=4096,
        ),
        consolidation_proposal_steps=(
            _require_int(
                raw["consolidation_proposal_steps"],
                "gelo.consolidation_proposal_steps",
                minimum=2,
                maximum=64,
            )
            if "consolidation_proposal_steps" in raw
            else None
        ),
        consolidation_search_seeds=_require_int(
            raw.get("consolidation_search_seeds", 1),
            "gelo.consolidation_search_seeds",
            minimum=1,
            maximum=32,
        ),
        interleave_consolidation=_require_bool(
            raw.get("interleave_consolidation", False), "gelo.interleave_consolidation"
        ),
        parallel_theme_panels=_require_bool(
            raw.get("parallel_theme_panels", False), "gelo.parallel_theme_panels"
        ),
        async_theme_lookahead=_require_bool(
            raw.get("async_theme_lookahead", False), "gelo.async_theme_lookahead"
        ),
        async_panel_refill=_require_bool(
            raw.get("async_panel_refill", False), "gelo.async_panel_refill"
        ),
        stream_fork_verifiers=_require_bool(
            raw.get("stream_fork_verifiers", False), "gelo.stream_fork_verifiers"
        ),
        adaptive_discovery=_require_bool(
            raw.get("adaptive_discovery", False), "gelo.adaptive_discovery"
        ),
        frontier_refresh=_require_int(
            raw.get("frontier_refresh", 1), "gelo.frontier_refresh", minimum=0, maximum=4096
        ),
        theme_finalize_min_checkpoints=_require_int(
            raw.get("theme_finalize_min_checkpoints", 2),
            "gelo.theme_finalize_min_checkpoints",
            minimum=1,
            maximum=4096,
        ),
        theme_start_score_band=(band_lo, band_hi),
        theme_saturation_min_rollouts=_require_int(
            raw.get("theme_saturation_min_rollouts", 2),
            "gelo.theme_saturation_min_rollouts",
            minimum=1,
            maximum=4096,
        ),
        theme_saturation_threshold=sat_threshold,
        consolidation_max_themes=_require_int(
            raw.get("consolidation_max_themes", 4),
            "gelo.consolidation_max_themes",
            minimum=2,
            maximum=64,
        ),
        promotion_min_seeds=_require_int(
            raw.get("promotion_min_seeds", 8),
            "gelo.promotion_min_seeds",
            minimum=1,
            maximum=2047,
        ),
        promotion_margin=_require_float(
            raw.get("promotion_margin", 0.05), "gelo.promotion_margin", minimum=0.0
        ),
    )
