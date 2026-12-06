"""Pareto state and evaluation batch models for the ported `gepa-ai` optimizer.

Faithful, zero-dependency partial port of `gepa-ai/gepa` (MIT License) designed
to run as a first-class Hillclimb specialty optimizer analogue alongside Synth's
native Rust GEPA implementation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Optional

__all__ = [
    "EvaluationBatch",
    "GepaAiCandidate",
    "GepaAiState",
]


@dataclass(frozen=True, slots=True)
class EvaluationBatch:
    """Outputs, scalar scores, and optional traces for one evaluated batch."""

    outputs: tuple[Any, ...]
    scores: tuple[float, ...]
    trajectories: Optional[tuple[Any, ...]] = None
    cost_micros: int = 0
    tokens: int = 0

    def __post_init__(self) -> None:
        if len(self.outputs) != len(self.scores):
            raise ValueError(
                f"EvaluationBatch outputs ({len(self.outputs)}) and scores ({len(self.scores)}) must match"
            )
        if self.trajectories is not None and len(self.trajectories) != len(self.scores):
            raise ValueError(
                f"EvaluationBatch trajectories ({len(self.trajectories)}) and scores ({len(self.scores)}) must match"
            )


@dataclass(frozen=True, slots=True)
class GepaAiCandidate:
    """One candidate in the `gepa-ai` Pareto archive."""

    candidate_id: int
    program: Mapping[str, str]
    parent_ids: tuple[int, ...]
    val_scores: tuple[float, ...]
    val_aggregate: float
    generation: int
    mutated_component: Optional[str] = None
    summary: str = ""


@dataclass(slots=True)
class GepaAiState:
    """Mutable archive tracking all accepted candidates and per-instance Pareto leaders."""

    candidates: list[GepaAiCandidate] = field(default_factory=list)
    val_ids: tuple[str, ...] = ()
    total_metric_calls: int = 0
    total_proposals: int = 0
    accepted_proposals: int = 0
    total_cost_micros: int = 0
    total_tokens: int = 0

    def add_candidate(
        self,
        program: Mapping[str, str],
        *,
        parent_ids: Sequence[int],
        val_scores: Sequence[float],
        generation: int,
        mutated_component: Optional[str] = None,
        summary: str = "",
    ) -> GepaAiCandidate:
        scores_tuple = tuple(float(s) for s in val_scores)
        agg = (sum(scores_tuple) / len(scores_tuple)) if scores_tuple else 0.0
        entry = GepaAiCandidate(
            candidate_id=len(self.candidates),
            program=dict(program),
            parent_ids=tuple(int(p) for p in parent_ids),
            val_scores=scores_tuple,
            val_aggregate=agg,
            generation=generation,
            mutated_component=mutated_component,
            summary=summary,
        )
        self.candidates.append(entry)
        return entry

    @property
    def best_candidate(self) -> GepaAiCandidate:
        if not self.candidates:
            raise ValueError("GepaAiState has no candidates")
        return max(self.candidates, key=lambda c: (c.val_aggregate, -c.candidate_id))

    @property
    def seed_candidate(self) -> GepaAiCandidate:
        if not self.candidates:
            raise ValueError("GepaAiState has no candidates")
        return self.candidates[0]

    def per_instance_leaders(self) -> list[set[int]]:
        """For each validation instance i, return the set of candidate_ids achieving max score."""
        if not self.candidates:
            return []
        n_val = len(self.candidates[0].val_scores)
        leaders_per_instance: list[set[int]] = []
        for i in range(n_val):
            best_i = max(
                (c.val_scores[i] for c in self.candidates if i < len(c.val_scores)),
                default=0.0,
            )
            leaders = {
                c.candidate_id
                for c in self.candidates
                if i < len(c.val_scores) and c.val_scores[i] >= best_i - 1e-12
            }
            leaders_per_instance.append(leaders)
        return leaders_per_instance

    def pareto_frontier_ids(self) -> set[int]:
        """Union of per-instance validation leaders (upstream `gepa-ai` Pareto cover)."""
        frontier: set[int] = set()
        for leaders in self.per_instance_leaders():
            frontier.update(leaders)
        return frontier

    def pareto_frequency_weights(self) -> dict[int, int]:
        """Count how many validation instances each frontier candidate leads on."""
        counts: dict[int, int] = {}
        for leaders in self.per_instance_leaders():
            for cid in leaders:
                counts[cid] = counts.get(cid, 0) + 1
        return counts
