"""Pareto parent selection and epoch-shuffled minibatch sampling (`gepa-ai` port)."""

from __future__ import annotations

import random

from .state import GepaAiState

__all__ = [
    "EpochShuffledBatchSampler",
    "ParetoCandidateSelector",
]


class ParetoCandidateSelector:
    """Frequency-weighted sampler over per-instance validation Pareto leaders."""

    def __init__(self, rng: random.Random) -> None:
        self._rng = rng

    def select_candidate_id(self, state: GepaAiState) -> int:
        if not state.candidates:
            raise ValueError("Cannot select parent from empty GepaAiState")
        freq = state.pareto_frequency_weights()
        if not freq:
            return state.best_candidate.candidate_id
        ids = sorted(freq)
        weights = [freq[cid] for cid in ids]
        return self._rng.choices(ids, weights=weights, k=1)[0]


class EpochShuffledBatchSampler:
    """Deterministic epoch-shuffled minibatch sampler matching upstream `gepa-ai`."""

    def __init__(self, dataset_size: int, minibatch_size: int, rng: random.Random) -> None:
        if dataset_size <= 0:
            raise ValueError("dataset_size must be positive")
        if minibatch_size <= 0:
            raise ValueError("minibatch_size must be positive")
        self._dataset_size = dataset_size
        self._minibatch_size = min(minibatch_size, dataset_size)
        self._rng = rng
        self._epoch_order: list[int] = []
        self._cursor = 0

    def _start_new_epoch(self) -> None:
        self._epoch_order = list(range(self._dataset_size))
        self._rng.shuffle(self._epoch_order)
        self._cursor = 0

    def next_minibatch_indices(self) -> list[int]:
        if not self._epoch_order or self._cursor >= len(self._epoch_order):
            self._start_new_epoch()
        end = self._cursor + self._minibatch_size
        batch = self._epoch_order[self._cursor : end]
        self._cursor = end
        if len(batch) < self._minibatch_size:
            needed = self._minibatch_size - len(batch)
            self._start_new_epoch()
            batch.extend(self._epoch_order[:needed])
            self._cursor = needed
        return batch
