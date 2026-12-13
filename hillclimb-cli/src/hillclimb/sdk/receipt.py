"""Immutable ``RunReceipt`` separating semantic settlement + ``MeasuredU64`` accounting from events."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Optional

from ..launcher import ALGORITHM_CHOICES, OptimizerType, optimizer_type_for
from ..program import MeasuredU64
from ..request.errors import Money, known_u64, unavailable_u64
from ..request.plan_types import ResolvedRunPlan
from .heldout import HeldoutStatus

if TYPE_CHECKING:
    from .campaign import OptimizationResult

__all__ = ["RUN_RECEIPT_SCHEMA_V2", "RunReceipt"]

RUN_RECEIPT_SCHEMA_V2 = "synth.run.receipt.v2"


def _plain(value: object) -> object:
    """Deep-copy read-only mappings and sequences back to JSON-serializable structures."""
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _freeze_value(value: object) -> object:
    if isinstance(value, Mapping):
        return _freeze_mapping(value)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_value(item) for item in value)
    return value


def _freeze_mapping(value: Mapping[str, object]) -> MappingProxyType[str, object]:
    """Recursively wrap a mapping in read-only proxies for immutable receipts."""
    return MappingProxyType({str(key): _freeze_value(item) for key, item in value.items()})


@dataclass(frozen=True, slots=True)
class RunReceipt:
    """Settled optimization receipt with fail-closed ``MeasuredU64`` spend/tokens and plan provenance."""

    run_id: str
    status: str
    algorithm: str
    topology: Optional[str]
    topology_spec_id: Optional[str]
    best_candidate: dict[str, str] | str
    best_candidate_map: Mapping[str, str]
    champion_policy_id: str
    seed_score: Optional[float]
    best_score: Optional[float]
    val_scores: Mapping[str, float]
    heldout_score: Optional[float]
    seed_heldout_score: Optional[float]
    spent_usd_micros: MeasuredU64
    tokens_used: MeasuredU64
    steps: int
    metric_calls: int
    stop_reason: str
    pareto_frontier: tuple[str, ...]
    objective_metrics: Mapping[str, Mapping[str, float]]
    fell_back_to_seed: bool = False
    disqualified_candidates: int = 0
    write_mask_refusals: int = 0
    run_directory: Optional[Path] = None
    plan: Optional[ResolvedRunPlan] = None
    optimizer_type: Optional[OptimizerType] = None
    skills_pinned: tuple[str, ...] = ()
    skills_read: tuple[str, ...] = ()
    candidate_maps: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    champion_policy: Optional[Mapping[str, object]] = None
    # Run-local Index spend line from Core receipts (SYN-6222); None when the run had no Index grant.
    index_spend: Optional[Mapping[str, object]] = None
    # Harbor / Synth Containers image + evaluator digests (and pins) resolved at launch (SYN-6484);
    # None for targets without a container identity.
    target_identity: Optional[Mapping[str, object]] = None
    # Explicit post-search held-out verification outcome when a held-out split was evaluated.
    heldout_status: Optional[HeldoutStatus] = None
    heldout_error: Optional[Mapping[str, object]] = None
    # Explicit AR semantics version stamp (`ar-v1`, `ar-v2-lane-anchored`) on autoresearch runs.
    ar_semantics_version: Optional[str] = None
    # Typed per-request GEPA proposer guidance (verbatim) and canonical SHA-256 digest.
    proposer_guidance: Optional[Mapping[str, object]] = None
    proposer_guidance_sha256: Optional[str] = None

    def __post_init__(self) -> None:
        if self.optimizer_type is None:
            if self.plan is not None:
                resolved_opt = self.plan.optimizer_type
            elif self.algorithm.strip().lower() in ALGORITHM_CHOICES:
                resolved_opt = optimizer_type_for(self.algorithm)
            else:
                resolved_opt = (
                    OptimizerType.AUTORESEARCH if self.topology is not None else OptimizerType.SPECIALTY
                )
            object.__setattr__(self, "optimizer_type", resolved_opt)
        elif isinstance(self.optimizer_type, str) and not isinstance(self.optimizer_type, OptimizerType):
            object.__setattr__(self, "optimizer_type", OptimizerType(self.optimizer_type.strip().lower()))
        elif not isinstance(self.optimizer_type, OptimizerType):
            raise ValueError(
                f"RunReceipt.optimizer_type must be OptimizerType, got {type(self.optimizer_type).__name__}"
            )
        if self.ar_semantics_version is None and self.plan is not None and self.plan.ar_semantics_version is not None:
            object.__setattr__(self, "ar_semantics_version", self.plan.ar_semantics_version)
        if self.proposer_guidance is None and self.plan is not None and self.plan.proposer_guidance is not None:
            from ..proposer_guidance import normalize_proposer_guidance

            plan_pg = normalize_proposer_guidance(self.plan.proposer_guidance)
            if plan_pg is not None:
                object.__setattr__(self, "proposer_guidance", _freeze_mapping(plan_pg.to_dict()))
                if self.proposer_guidance_sha256 is None:
                    object.__setattr__(
                        self,
                        "proposer_guidance_sha256",
                        self.plan.proposer_guidance_sha256 or plan_pg.sha256(),
                    )
        elif self.proposer_guidance is not None:
            from ..proposer_guidance import normalize_proposer_guidance

            norm_pg = normalize_proposer_guidance(self.proposer_guidance)
            assert norm_pg is not None
            object.__setattr__(self, "proposer_guidance", _freeze_mapping(norm_pg.to_dict()))
            if self.proposer_guidance_sha256 is None:
                object.__setattr__(self, "proposer_guidance_sha256", norm_pg.sha256())
        if self.ar_semantics_version is not None:
            from ..autoresearch.topologies.lane_diversity import VALID_AR_SEMANTICS_VERSIONS

            if (
                not isinstance(self.ar_semantics_version, str)
                or self.ar_semantics_version not in VALID_AR_SEMANTICS_VERSIONS
            ):
                raise ValueError(
                    f"RunReceipt.ar_semantics_version must be one of "
                    f"{sorted(VALID_AR_SEMANTICS_VERSIONS)}, got {self.ar_semantics_version!r}"
                )
        object.__setattr__(self, "best_candidate_map", MappingProxyType(dict(self.best_candidate_map)))
        object.__setattr__(self, "val_scores", MappingProxyType(dict(self.val_scores)))
        if self.champion_policy is not None:
            object.__setattr__(self, "champion_policy", MappingProxyType(dict(self.champion_policy)))
        if self.index_spend is not None:
            object.__setattr__(self, "index_spend", MappingProxyType(dict(self.index_spend)))
        if self.target_identity is not None:
            object.__setattr__(self, "target_identity", MappingProxyType(dict(self.target_identity)))
        if isinstance(self.heldout_status, str) and not isinstance(self.heldout_status, HeldoutStatus):
            object.__setattr__(self, "heldout_status", HeldoutStatus(self.heldout_status.strip().lower()))
        elif self.heldout_status is not None and not isinstance(self.heldout_status, HeldoutStatus):
            raise ValueError(
                f"RunReceipt.heldout_status must be HeldoutStatus, got {type(self.heldout_status).__name__}"
            )
        if self.heldout_error is not None:
            if self.heldout_status is not HeldoutStatus.UNAVAILABLE:
                raise ValueError("RunReceipt.heldout_error requires heldout_status='unavailable'")
            object.__setattr__(self, "heldout_error", _freeze_mapping(self.heldout_error))
        if isinstance(self.heldout_score, bool):
            raise ValueError("RunReceipt.heldout_score must be numeric, got bool")
        if isinstance(self.seed_heldout_score, bool):
            raise ValueError("RunReceipt.seed_heldout_score must be numeric, got bool")
        if self.heldout_status is not None:
            if self.heldout_score is not None and not math.isfinite(self.heldout_score):
                raise ValueError("RunReceipt.heldout_score must be finite when heldout_status is set")
            if self.seed_heldout_score is not None and not math.isfinite(self.seed_heldout_score):
                raise ValueError("RunReceipt.seed_heldout_score must be finite when heldout_status is set")
            if self.heldout_status is HeldoutStatus.MEASURED and self.heldout_score is None:
                raise ValueError("RunReceipt.heldout_status='measured' requires a finite heldout_score")
        object.__setattr__(
            self,
            "objective_metrics",
            MappingProxyType({k: MappingProxyType(dict(v)) for k, v in self.objective_metrics.items()}),
        )
        object.__setattr__(
            self,
            "candidate_maps",
            MappingProxyType({k: MappingProxyType(dict(v)) for k, v in self.candidate_maps.items()}),
        )

    @property
    def spent_usd(self) -> Optional[float]:
        if self.spent_usd_micros.state == "measured" and self.spent_usd_micros.value is not None:
            return round(self.spent_usd_micros.value / 1_000_000.0, 6)
        return None

    @property
    def spent_money_usd(self) -> Optional[str]:
        if self.spent_usd_micros.state == "measured" and self.spent_usd_micros.value is not None:
            return Money.from_usd_micros(self.spent_usd_micros.value).amount
        return None

    @property
    def total_tokens(self) -> Optional[int]:
        if self.tokens_used.state == "measured" and self.tokens_used.value is not None:
            return self.tokens_used.value
        return None

    @classmethod
    def from_optimization_result(
        cls,
        result: OptimizationResult,
        *,
        plan: Optional[ResolvedRunPlan] = None,
        disqualified_candidates: int = 0,
        skills_read: Sequence[str] = (),
        unmeasured_spend_reason: str = "spend_unreported",
        unmeasured_tokens_reason: str = "tokens_unreported",
    ) -> RunReceipt:
        if result.spent_usd is not None:
            spent_m = known_u64(max(0, int(round(result.spent_usd * 1_000_000))))
        else:
            spent_m = unavailable_u64(unmeasured_spend_reason)

        if result.total_tokens is not None:
            tok_m = known_u64(max(0, int(result.total_tokens)))
        else:
            tok_m = unavailable_u64(unmeasured_tokens_reason)

        pinned = tuple(f"{s.skill_id}@{s.digest_sha256}" for s in plan.skills) if plan else ()
        return cls(
            run_id=result.run_id,
            status=result.status,
            algorithm=result.algorithm,
            topology=plan.topology if plan else None,
            topology_spec_id=plan.topology_spec_id if plan else None,
            best_candidate=result.best_candidate,
            best_candidate_map=result.best_candidate_map,
            champion_policy_id=result.champion_policy_id,
            seed_score=result.seed_score,
            best_score=result.best_score,
            val_scores=result.val_scores,
            heldout_score=result.heldout_score,
            seed_heldout_score=result.seed_heldout_score,
            spent_usd_micros=spent_m,
            tokens_used=tok_m,
            steps=result.steps,
            metric_calls=result.metric_calls,
            stop_reason=result.stop_reason,
            pareto_frontier=result.pareto_frontier,
            objective_metrics=result.objective_metrics,
            fell_back_to_seed=result.fell_back_to_seed,
            disqualified_candidates=disqualified_candidates,
            write_mask_refusals=result.write_mask_refusals,
            run_directory=result.run_directory,
            plan=plan,
            optimizer_type=(
                plan.optimizer_type
                if plan is not None
                else (
                    optimizer_type_for(result.algorithm)
                    if result.algorithm.strip().lower() in ALGORITHM_CHOICES
                    else OptimizerType.SPECIALTY
                )
            ),
            skills_pinned=pinned,
            skills_read=tuple(skills_read),
            candidate_maps=result.candidate_maps,
            target_identity=result.target_identity,
            heldout_status=result.heldout_status,
            heldout_error=result.heldout_error,
            ar_semantics_version=plan.ar_semantics_version if plan is not None else None,
            proposer_guidance=(
                result.proposer_guidance
                if result.proposer_guidance is not None
                else (
                    plan.proposer_guidance.to_dict()
                    if plan is not None
                    and plan.proposer_guidance is not None
                    and hasattr(plan.proposer_guidance, "to_dict")
                    else None
                )
            ),
            proposer_guidance_sha256=(
                result.proposer_guidance_sha256
                if result.proposer_guidance_sha256 is not None
                else (plan.proposer_guidance_sha256 if plan is not None else None)
            ),
        )

    def to_dict(self) -> dict[str, object]:
        spent_wire: dict[str, object] = (
            {"state": "measured", "value": self.spent_usd_micros.value}
            if self.spent_usd_micros.state == "measured"
            else {"state": "unavailable", "reason_code": self.spent_usd_micros.reason_code}
        )
        tokens_wire: dict[str, object] = (
            {"state": "measured", "value": self.tokens_used.value}
            if self.tokens_used.state == "measured"
            else {"state": "unavailable", "reason_code": self.tokens_used.reason_code}
        )
        return {
            "schema_version": RUN_RECEIPT_SCHEMA_V2,
            "run_id": self.run_id,
            "status": self.status,
            "optimizer_type": self.optimizer_type.value if self.optimizer_type is not None else None,
            "algorithm": self.algorithm,
            "topology": self.topology,
            "topology_spec_id": self.topology_spec_id,
            **(
                {"ar_semantics_version": self.ar_semantics_version}
                if self.ar_semantics_version is not None
                else {}
            ),
            "champion_policy_id": self.champion_policy_id,
            **({"champion_policy": dict(self.champion_policy)} if self.champion_policy is not None else {}),
            "best_candidate": self.best_candidate,
            "best_candidate_map": dict(self.best_candidate_map),
            "seed_score": self.seed_score,
            "best_score": self.best_score,
            "heldout_score": self.heldout_score,
            "seed_heldout_score": self.seed_heldout_score,
            **(
                {"heldout_status": self.heldout_status.value}
                if self.heldout_status is not None
                else {}
            ),
            **(
                {"heldout_error": _plain(self.heldout_error)}
                if self.heldout_error is not None
                else {}
            ),
            "spent_usd": self.spent_usd_usd_str_or_none(),
            "spent_usd_micros": spent_wire,
            "tokens_used": tokens_wire,
            "steps": self.steps,
            "metric_calls": self.metric_calls,
            "stop_reason": self.stop_reason,
            "pareto_frontier": list(self.pareto_frontier),
            "fell_back_to_seed": self.fell_back_to_seed,
            "disqualified_candidates": self.disqualified_candidates,
            "write_mask_refusals": self.write_mask_refusals,
            "run_directory": str(self.run_directory) if self.run_directory is not None else None,
            "plan_digest_sha256": self.plan.plan_digest_sha256 if self.plan else None,
            # AR proposer/executor/verifier routes, so two receipts can say which one changed.
            # Specialty (GEPA) proposers are not the AR roster, so those receipts carry None.
            "model_routes": (
                self.plan.model_routes_dict()
                if self.plan is not None and self.plan.optimizer_type is OptimizerType.AUTORESEARCH
                else None
            ),
            "skills_pinned": list(self.skills_pinned),
            "skills_read": list(self.skills_read),
            **({"index_spend": dict(self.index_spend)} if self.index_spend is not None else {}),
            **(
                {"target_identity": _plain(self.target_identity)}
                if self.target_identity is not None
                else {}
            ),
            **(
                {"proposer_guidance": _plain(self.proposer_guidance)}
                if self.proposer_guidance is not None
                else {}
            ),
            **(
                {"proposer_guidance_sha256": self.proposer_guidance_sha256}
                if self.proposer_guidance_sha256 is not None
                else {}
            ),
        }

    def spent_usd_usd_str_or_none(self) -> Optional[str]:
        return self.spent_money_usd
