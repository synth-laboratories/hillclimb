"""Supervisor-side enforcement of run limits that a stuck or revised worker cannot enforce itself.

Wall time counts paused time (the run view already reports it that way), so a run past
`wall_time_seconds` stops even while paused or inside sandbox setup. A run paused longer
than `pause_retention_seconds` stops too, and live spend (`budget_usd` / `maximum_charge`)
or token (`maximum_tokens`) caps revised mid-run stop the run as soon as measured usage
meets or exceeds the effective cap.
"""

from __future__ import annotations

import json
import logging
import math
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Any

__all__ = [
    "WATCHDOG_INTERVAL_SECONDS",
    "LimitWatchdog",
    "LimitStopEvidenceError",
    "LimitStopReceipt",
    "enforce_run_limits",
    "limit_breach",
    "stop_run_for_limit",
    "wall_cutoff",
]

WATCHDOG_INTERVAL_SECONDS = 1.0
_LOGGER = logging.getLogger(__name__)
_LIMIT_DIMENSIONS: dict[str, str] = {
    "wall_time_seconds_max": "wall_time_seconds",
    "pause_retention_seconds_max": "pause_retention_seconds",
    "cost_usd_max": "spend_micros",
    "tokens_max": "maximum_tokens",
}


class LimitStopEvidenceError(ValueError):
    """A retained limit stop cannot authorize recovery."""


@dataclass(frozen=True, slots=True)
class LimitStopReceipt:
    reason: str
    observed_at_ms: int
    wall_cutoff: dict[str, int] | None

    @classmethod
    def from_json(cls, raw: str | None) -> LimitStopReceipt:
        try:
            payload = json.loads(raw) if raw is not None else None
        except (ValueError, RecursionError) as error:
            raise LimitStopEvidenceError("Unreadable limit stop receipt") from error
        return cls.from_payload(payload)

    @classmethod
    def from_payload(cls, payload: object) -> LimitStopReceipt:
        if not isinstance(payload, Mapping):
            raise LimitStopEvidenceError("Limit stop receipt must be an object")
        reason, observed = payload.get("stop_reason"), payload.get("at_ms")
        if not isinstance(reason, str) or reason not in _LIMIT_DIMENSIONS:
            raise LimitStopEvidenceError("Limit stop receipt has an unknown reason")
        if type(observed) is not int or not 0 <= observed <= (1 << 63) - 1:
            raise LimitStopEvidenceError("Limit stop receipt has an invalid observation time")
        if "dimension" in payload and payload["dimension"] != _LIMIT_DIMENSIONS[reason]:
            raise LimitStopEvidenceError("Limit stop receipt disagrees with its dimension")
        cutoff = payload.get("wall_cutoff")
        if cutoff is None:
            return cls(reason, observed, None)
        if reason != "wall_time_seconds_max" or not isinstance(cutoff, Mapping):
            raise LimitStopEvidenceError("Invalid wall cutoff in limit stop receipt")
        fields = ("deadline_ms", "elapsed_ms", "cap_seconds")
        if any(type(cutoff.get(field)) is not int or not 0 <= cutoff[field] <= (1 << 63) - 1 for field in fields):
            raise LimitStopEvidenceError("Wall cutoff requires deadline, elapsed time, and cap")
        capped_ms = cutoff["cap_seconds"] * 1000
        effective_at_ms = cutoff["deadline_ms"] - capped_ms + cutoff["elapsed_ms"]
        if capped_ms == 0 or not cutoff["deadline_ms"] <= effective_at_ms <= observed:
            raise LimitStopEvidenceError("Wall cutoff disagrees with the observed limit stop")
        return cls(reason, observed, {field: cutoff[field] for field in fields})


def _started_ms(record: Mapping[str, Any]) -> int | None:
    raw = record.get("started_at")
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        dt = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return int((dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)).timestamp() * 1000)


def _positive_int(raw: Any) -> int | None:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    val = float(raw)
    if not math.isfinite(val) or val <= 0:
        return None
    result = int(raw)
    return result if result > 0 else None


def _non_negative_int(raw: Any) -> int | None:
    if raw is None or isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    val = float(raw)
    if not math.isfinite(val) or val < 0:
        return None
    return int(raw)


def _parse_usd_micros(raw: Any, *, allow_zero: bool) -> int | None:
    """Parse a finite USD amount into integer micro-USD without coercing missing values."""
    if raw is None or isinstance(raw, bool):
        return None
    dec: Decimal
    if isinstance(raw, Decimal):
        if not raw.is_finite():
            return None
        dec = raw
    elif isinstance(raw, int):
        dec = Decimal(raw)
    elif isinstance(raw, float):
        if not math.isfinite(raw):
            return None
        dec = Decimal(str(raw))
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        try:
            dec = Decimal(text)
        except InvalidOperation:
            return None
        if not dec.is_finite():
            return None
    else:
        return None
    if allow_zero:
        if dec < 0:
            return None
        return int(round(dec * 1_000_000))
    if dec <= 0:
        return None
    micros = int(round(dec * 1_000_000))
    return micros if micros > 0 else None


def _budget_cap_micros(record: Mapping[str, Any]) -> int | None:
    if record.get("budget_usd") is not None:
        return _parse_usd_micros(record.get("budget_usd"), allow_zero=False)
    max_charge = record.get("maximum_charge")
    if isinstance(max_charge, Mapping):
        currency = max_charge.get("currency")
        if currency is None or str(currency).strip().upper() == "USD":
            return _parse_usd_micros(max_charge.get("amount"), allow_zero=False)
    return None


def _measured_tokens(record: Mapping[str, Any]) -> int | None:
    meta = record.get("metadata")
    if isinstance(meta, Mapping) and meta.get("tokens_measured") is False:
        return None
    return _non_negative_int(record.get("total_tokens"))


def wall_cutoff(record: Mapping[str, Any], observed_at_ms: int) -> dict[str, int] | None:
    """Reconstruct the effective cutoff from the wall cap and when it took effect."""
    started = _started_ms(record)
    cap = _positive_int(record.get("wall_time_seconds"))
    if started is None or cap is None:
        return None
    deadline = started + cap * 1000
    effective_at = deadline
    for revision in reversed(record.get("limits_history") or ()):
        changes = revision.get("changes") if isinstance(revision, Mapping) else None
        if isinstance(changes, Mapping) and "wall_time_seconds" in changes:
            # An already-expired revision can take effect only once it is committed.
            committed_at = _positive_int(revision.get("at_ms"))
            if committed_at is None:
                return None
            effective_at = max(deadline, committed_at)
            break
    if effective_at > observed_at_ms:
        return None
    return {"deadline_ms": deadline, "elapsed_ms": effective_at - started, "cap_seconds": cap}


def limit_breach(record: Mapping[str, Any], *, now_ms: int, enforce_wall: bool = True) -> str | None:
    """Return the public stop reason for a tripped limit on an open run, else None."""
    if record.get("execution_closed"):
        return None
    if enforce_wall:
        wall = _positive_int(record.get("wall_time_seconds"))
        started = _started_ms(record)
        if wall is not None and started is not None and now_ms - started >= wall * 1000:
            return "wall_time_seconds_max"
    pause = record.get("pause")
    retention = _positive_int(record.get("pause_retention_seconds"))
    if record.get("state") == "paused" and retention is not None and isinstance(pause, Mapping):
        paused_at = _positive_int(pause.get("requested_at_ms"))
        if paused_at is not None and now_ms - paused_at >= retention * 1000:
            return "pause_retention_seconds_max"
    budget_micros = _budget_cap_micros(record)
    spent_micros = _parse_usd_micros(record.get("spent_usd"), allow_zero=True)
    if budget_micros is not None and spent_micros is not None and spent_micros >= budget_micros:
        return "cost_usd_max"
    token_cap = _positive_int(record.get("maximum_tokens"))
    used_tokens = _measured_tokens(record)
    if token_cap is not None and used_tokens is not None and used_tokens >= token_cap:
        return "tokens_max"
    return None


def stop_run_for_limit(
    live: Any, record: Mapping[str, Any], reason: str, *,
    commit_stop: Callable[[str, Mapping[str, Any]], Mapping[str, Any] | None], now_ms: int,
) -> Mapping[str, Any] | None:
    """Fence dispatch while committing the stop receipt, then signal the worker."""
    payload: dict[str, Any] = {"stop_reason": reason, "at_ms": now_ms, "dimension": _LIMIT_DIMENSIONS[reason]}
    if reason == "wall_time_seconds_max" and (cutoff := wall_cutoff(record, now_ms)) is not None:
        payload["wall_cutoff"] = cutoff
    elif reason == "cost_usd_max":
        if (cap_micros := _budget_cap_micros(record)) is not None:
            payload["cap_micros"] = cap_micros
        if (used_micros := _parse_usd_micros(record.get("spent_usd"), allow_zero=True)) is not None:
            payload["used_micros"] = used_micros
    elif reason == "tokens_max":
        if (cap_tokens := _positive_int(record.get("maximum_tokens"))) is not None:
            payload["cap_tokens"] = cap_tokens
        if (used_tokens := _measured_tokens(record)) is not None:
            payload["used_tokens"] = used_tokens
    with live.dispatch_lock:
        if live.stop_event.is_set():
            return None
        event = commit_stop(live.run_id, payload)
        if event is None:
            return None
        live.limit_stop_reason = event["payload"]["stop_reason"]
        live.pause_event.clear()
        live.stop_event.set()
        return event


def enforce_run_limits(
    *,
    live_runs: Mapping[str, Any],
    get_run: Callable[[str], Mapping[str, Any] | None],
    commit_stop: Callable[[str, Mapping[str, Any]], Mapping[str, Any] | None],
    observe_stop: Callable[[Mapping[str, Any]], None],
    now_ms: int,
) -> list[str]:
    """Stop every live run whose limit tripped; returns the run ids it stopped."""
    stopped: list[str] = []
    for run_id, live in live_runs.items():
        if live.stop_event.is_set():
            continue
        record = get_run(run_id)
        reason = (
            limit_breach(
                record,
                now_ms=now_ms,
                enforce_wall=not getattr(live, "native_wall_policy", False),
            )
            if record is not None
            else None
        )
        if reason is None:
            continue
        event = stop_run_for_limit(live, record, reason, commit_stop=commit_stop, now_ms=now_ms)
        if event is not None:
            observe_stop(event)
            stopped.append(run_id)
    return stopped


class LimitWatchdog:
    """Daemon thread that calls `tick` every `interval` seconds until stopped."""

    def __init__(self, tick: Callable[[], None], *, interval: float | None = None) -> None:
        self._tick = tick
        self._interval = WATCHDOG_INTERVAL_SECONDS if interval is None else interval
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="hillclimb-limit-watchdog", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(timeout=self._interval + 1.0)

    def _loop(self) -> None:
        while not self._stop.wait(self._interval):
            try:
                self._tick()
            except Exception:  # noqa: BLE001 - a store hiccup must not kill enforcement
                _LOGGER.warning("swarms_server limit watchdog: tick failed; retrying next interval", exc_info=True)
