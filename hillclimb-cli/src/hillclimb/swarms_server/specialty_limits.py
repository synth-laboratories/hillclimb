"""Limit helpers for executor runs: token-cap enforcement for supervised specialty daemon runs.

The specialty daemon has no token budget of its own. When the run's target evaluations are
served in-process (loopback callback target) every evaluation and proposal token is counted
here, so the supervisor cancels the campaign once `tokens_max` is reached and reports
`stop_reason="tokens_max"`. When the target runs elsewhere (container/harbor/synthetic), tokens
are not measured on this path: the cap is reported as unmeasured, never as a false "ok".
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional

from ..removed_knobs import WALL_STOP_REASON

TOKENS_STOP_REASON = "tokens_max"
PLATEAU_STOP_REASON = "plateau_seconds_max"
EVALUATIONS_STOP_REASON = "max_metric_calls"


def positive_limit(raw: Any) -> float:
    """Return `raw` as a positive float limit, or 0.0 (off) when absent/invalid."""
    if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
        return 0.0
    try:
        val = float(raw)
    except ValueError:
        return 0.0
    return val if val > 0 else 0.0


@dataclass
class SpecialtyLimitGuard:
    """Trips the supervised daemon run on `tokens_max` (when measured), wall time, plateau time or
    the evaluation budget.

    For limits the daemon does not enforce, the supervisor cancels the campaign and the run
    reports `stop_reason` = `tokens_max` / `wall_time_seconds_max` / `plateau_seconds_max` /
    `max_metric_calls` instead of timing out. `plateau_seconds` / `evaluations_max` of 0 or None = off.
    """

    tokens_max: Optional[int]
    callback_target: Any = None
    proposer_srv: Any = None
    wall_seconds: Optional[float] = None
    plateau_seconds: Optional[float] = None
    evaluations_max: Optional[int] = None
    clock: Callable[[], float] = time.monotonic
    reason: Optional[str] = None

    def __post_init__(self) -> None:
        self._started = self.clock()
        self._last_gain_at = self._started
        self._best: Optional[float] = None

    def note_score(self, score: Optional[float]) -> None:
        """Record a settled score; a new best restarts the plateau clock."""

        if score is not None and (self._best is None or score > self._best):
            self._best = score
            self._last_gain_at = self.clock()

    @property
    def tripped(self) -> bool:
        return self.reason is not None

    @property
    def measured(self) -> bool:
        # Proposer-only counts are a lower bound (target tokens unseen), so they do not count as measured.
        return self.callback_target is not None

    def used(self) -> Optional[int]:
        if not self.measured:
            return None
        prop = self.proposer_srv
        prop_tokens = int(prop.prompt_tokens + prop.completion_tokens) if prop is not None else 0
        return int(self.callback_target.total_tokens) + prop_tokens

    def should_stop(self, metric_calls: Optional[int] = None) -> bool:
        """True once (and from then on) a token, wall, plateau or evaluation limit is reached."""

        if self.reason is None:
            used, now = self.used(), self.clock()
            if self.tokens_max is not None and used is not None and used >= self.tokens_max:
                self.reason = TOKENS_STOP_REASON
            elif self.wall_seconds is not None and now - self._started >= self.wall_seconds:
                self.reason = WALL_STOP_REASON
            elif self.evaluations_max and metric_calls is not None and metric_calls >= self.evaluations_max:
                self.reason = EVALUATIONS_STOP_REASON
            elif self.plateau_seconds and now - self._last_gain_at >= self.plateau_seconds:
                self.reason = PLATEAU_STOP_REASON
        return self.tripped

    def store_updates(self, current_metadata: Mapping[str, Any] | None) -> dict[str, Any]:
        """Run-record fields the live limits doc reads: tokens used, or an unmeasured marker."""

        if self.measured:
            return {"total_tokens": int(self.used() or 0)}
        if self.tokens_max is None or (current_metadata or {}).get("tokens_measured") is False:
            return {}
        return {"metadata": {**dict(current_metadata or {}), "tokens_measured": False}}
