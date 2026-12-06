"""Shared `gepa-ai` reflection and Pareto helper utilities.

The execution engine itself has been retired in favor of native Rust
`hillclimb-daemon` (`hillclimb-gepa` configured with the `gepa-ai` preset).
"""

from __future__ import annotations

from .proposer import (
    MergeProposal,
    MergeProposer,
    ProposalOutcome,
    ReflectiveMutationProposer,
    build_reflection_prompt,
    extract_proposed_text,
    make_reflective_dataset,
)
from .selection import EpochShuffledBatchSampler, ParetoCandidateSelector
from .state import EvaluationBatch, GepaAiCandidate, GepaAiState

__all__ = [
    "EpochShuffledBatchSampler",
    "EvaluationBatch",
    "GepaAiCandidate",
    "GepaAiState",
    "MergeProposal",
    "MergeProposer",
    "ParetoCandidateSelector",
    "ProposalOutcome",
    "ReflectiveMutationProposer",
    "build_reflection_prompt",
    "extract_proposed_text",
    "make_reflective_dataset",
]
