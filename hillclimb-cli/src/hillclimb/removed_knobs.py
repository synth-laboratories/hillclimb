"""Removed iteration-count knobs: runs stop on interpretable limits, never a round count.

Every user/API boundary (request parse, launch body, CLI argparse, SDK kwargs, TOML) calls
`reject_rounds` so a stale `rounds`/`max_rounds`/`rounds_max` fails loudly instead of being
silently ignored. Internal loose step bounds are derived from wall time via `derived_step_bound`.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Iterable, Mapping
from typing import Optional

_LOGGER = logging.getLogger(__name__)

ROUNDS_REMOVED_MESSAGE = (
    "rounds was removed: runs stop on cost, tokens, wall time, or plateau "
    "(evaluation budgets such as max_metric_calls also still apply)"
)
ROUND_KEYS: frozenset[str] = frozenset({"rounds", "max_rounds", "rounds_max", "trials", "iterations"})
# One internal step per minute of wall time is the loose upper bound shared with the v2 planner.
MIN_STEP_SECONDS = 60
DEFAULT_WALL_SECONDS = 1200.0


PLATEAU_ROUNDS_REMOVED_MESSAGE = (
    "plateau/patience round counts were removed: set plateau_seconds_max "
    "(seconds without a champion gain) instead"
)
PLATEAU_ROUND_KEYS: frozenset[str] = frozenset({"plateau_rounds", "patience_rounds"})
DEFAULT_PLATEAU_SECONDS = 300.0  # same default as the v2 planner's limits.plateau_seconds_max
WALL_STOP_REASON = "wall_time_seconds_max"
# Last-resort iteration guard for fast in-process loops; reported as this, never as a step count.
SAFETY_CAP_REASON = "safety_cap"
SAFETY_ITERATIONS_PER_SECOND = 1.0
_PUBLIC_STOP_REASONS = {
    "max_wall_seconds": WALL_STOP_REASON,
    "step_limit": SAFETY_CAP_REASON,
    "proposal_limit": SAFETY_CAP_REASON,
    "rollout_limit": "max_metric_calls",
    "round_limit": SAFETY_CAP_REASON,  # pre-rebuild daemon: old engine name for step_limit
    "patience_rounds": "plateau_seconds_max",
    "plateau": "plateau_seconds_max",
}


class RemovedKnobError(ValueError):
    """A removed iteration-count knob was passed at a user/API boundary."""


def rounds_removed(where: str) -> RemovedKnobError:
    return RemovedKnobError(f"{where}: {ROUNDS_REMOVED_MESSAGE}")


def reject_rounds(table: object, where: str, keys: Iterable[str] = ROUND_KEYS) -> None:
    """Raise `RemovedKnobError` when `table` carries any removed round-count key."""

    if not isinstance(table, Mapping):
        return
    for key in keys:
        if key in table:
            raise rounds_removed(f"{where}.{key}" if where else key)


def reject_plateau_rounds(table: object, where: str) -> None:
    """Raise `RemovedKnobError` when `table` carries a round-count plateau/patience key."""

    if not isinstance(table, Mapping):
        return
    for key in sorted(PLATEAU_ROUND_KEYS):
        if key in table:
            raise RemovedKnobError(f"{where}.{key}: {PLATEAU_ROUNDS_REMOVED_MESSAGE}" if where else f"{key}: {PLATEAU_ROUNDS_REMOVED_MESSAGE}")


def effective_wall_seconds(wall_seconds: Optional[float]) -> float:
    """The enforced wall-time limit: the explicit value, else the shared 1200s default."""

    return float(wall_seconds) if wall_seconds is not None and wall_seconds > 0 else DEFAULT_WALL_SECONDS


def safety_iteration_cap(wall_seconds: Optional[float]) -> int:
    """Last-resort guard for in-process loops: one iteration per second of the enforced wall limit."""

    return max(1, int(effective_wall_seconds(wall_seconds) * SAFETY_ITERATIONS_PER_SECOND))


def public_stop_reason(reason: object) -> str:
    """Normalize engine/daemon stop reasons to the public limit names (cost, tokens, wall, plateau, evaluations)."""

    text = str(reason or "completed")
    mapped = _PUBLIC_STOP_REASONS.get(text, text)
    if mapped == SAFETY_CAP_REASON and text != SAFETY_CAP_REASON:
        _LOGGER.warning("internal iteration safety cap (%s) ended the run before its time/spend limits", text)
    return mapped


def strip_stored_rounds(body: object) -> object:
    """Drop `execution_override.rounds_max` from a run body stored before rounds were removed (resume only)."""

    if isinstance(body, Mapping) and isinstance(body.get("execution_override"), Mapping):
        override = {k: v for k, v in body["execution_override"].items() if k != "rounds_max"}
        return {**body, "execution_override": override}
    return body


def derived_step_bound(wall_seconds: Optional[float], max_metric_calls: Optional[int] = None) -> int:
    """Loose internal step bound (never a user knob): one step per minute of wall time.

    With an evaluation budget the bound is at least `max_metric_calls`, so the step bound never
    stops a run before its evaluation budget does (every step spends at least one evaluation).
    """

    wall = float(wall_seconds) if wall_seconds and wall_seconds > 0 else DEFAULT_WALL_SECONDS
    bound = max(1, int(wall // MIN_STEP_SECONDS))
    if max_metric_calls is not None and max_metric_calls > 0:
        bound = max(bound, int(max_metric_calls))
    return bound


def add_removed_rounds_flags(parser: argparse.ArgumentParser, *flags: str) -> None:
    """Register hidden `flags` that fail argparse with the rounds-removed message."""

    class _Removed(argparse.Action):
        def __call__(self, parser, namespace, values, option_string=None):  # type: ignore[override]
            parser.error(f"{option_string}: {ROUNDS_REMOVED_MESSAGE}")

    parser.add_argument(*flags, action=_Removed, nargs="?", dest="_removed_rounds", help=argparse.SUPPRESS)
