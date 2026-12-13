"""Bounded HTTP rate-limit backoff for gateway polling."""

from __future__ import annotations

import logging
import threading
import time
from email.utils import parsedate_to_datetime
from weakref import WeakKeyDictionary

import httpx

from .client import HillclimbError
from .diagnostics_log import format_diagnostic_fields

__all__ = ["EndpointRateLimitBackoff", "ObservationRateLimit"]


_LOGGER = logging.getLogger("hillclimb.gateway_observation")


def _response_origin_and_path(
    response: httpx.Response | None,
) -> tuple[str | None, str | None]:
    if response is None:
        return None, None
    try:
        req = response.request
    except RuntimeError:
        return None, None
    url = req.url
    origin = str(url.copy_with(path="", query=None, fragment=None)).rstrip("/")
    return origin or None, url.path or None


_RATE_LIMIT_BACKOFF_SCHEDULE_SECONDS: tuple[float, ...] = (5.0, 15.0, 30.0)


_CLIENT_RATE_LIMIT_BACKOFFS: WeakKeyDictionary[
    httpx.Client, EndpointRateLimitBackoff
] = WeakKeyDictionary()


_CLIENT_ROUTES_LOCK = threading.Lock()


class ObservationRateLimit(HillclimbError):
    def __init__(
        self,
        response: httpx.Response | None = None,
        *,
        default_seconds: float = 15.0,
        retry_after_seconds: float | None = None,
    ) -> None:
        if retry_after_seconds is not None:
            seconds = float(retry_after_seconds)
        else:
            delay = (
                response.headers.get("Retry-After", "") if response is not None else ""
            )
            if delay.isascii() and delay.isdecimal():
                seconds = float(min(int(delay[:10]), 3600))
            else:
                try:
                    seconds = parsedate_to_datetime(delay).timestamp() - time.time()
                except (ValueError, OverflowError, OSError):
                    seconds = float(default_seconds)
        self.retry_after_seconds = max(1.0, min(seconds, 3600.0))
        super().__init__(
            f"Gateway observation rate limited (HTTP 429). Retry after {self.retry_after_seconds:.0f}s."
        )


class EndpointRateLimitBackoff:
    """Thread-safe per-endpoint HTTP 429 backoff honoring `Retry-After` or bounded 5s->15s->30s."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._retry_at_mono: float = 0.0
        self._consecutive_429s: int = 0

    def remaining_seconds(self, *, now_mono: float | None = None) -> float:
        now = now_mono if now_mono is not None else time.monotonic()
        with self._lock:
            return max(0.0, self._retry_at_mono - now)

    def record_rate_limit(
        self,
        response: httpx.Response,
        *,
        now_mono: float | None = None,
        endpoint: str | None = None,
        run_id: str | None = None,
        path: str | None = None,
    ) -> ObservationRateLimit:
        now = now_mono if now_mono is not None else time.monotonic()
        with self._lock:
            idx = min(
                self._consecutive_429s, len(_RATE_LIMIT_BACKOFF_SCHEDULE_SECONDS) - 1
            )
            default_delay = _RATE_LIMIT_BACKOFF_SCHEDULE_SECONDS[idx]
            err = ObservationRateLimit(response, default_seconds=default_delay)
            self._consecutive_429s += 1
            consecutive = self._consecutive_429s
            self._retry_at_mono = max(
                self._retry_at_mono, now + err.retry_after_seconds
            )
        if _LOGGER.isEnabledFor(logging.WARNING):
            resp_origin, resp_path = _response_origin_and_path(response)
            _LOGGER.warning(
                format_diagnostic_fields(
                    "http.rate_limit_backoff",
                    run_id=run_id,
                    endpoint=endpoint or resp_origin,
                    path=path or resp_path,
                    source="gateway_observation",
                    code="http_429",
                    retry_after_seconds=err.retry_after_seconds,
                    retry_after_header=response.headers.get("Retry-After") or None,
                    consecutive_429s=consecutive,
                    reason=(
                        f"shared HTTP 429 Retry-After backoff activated for "
                        f"{err.retry_after_seconds:.1f}s (consecutive_429s={consecutive})"
                    ),
                )
            )
        return err

    def record_delay(
        self,
        seconds: float,
        *,
        now_mono: float | None = None,
        endpoint: str | None = None,
        run_id: str | None = None,
    ) -> float:
        now = now_mono if now_mono is not None else time.monotonic()
        delay = max(1.0, float(seconds))
        with self._lock:
            self._consecutive_429s += 1
            consecutive = self._consecutive_429s
            self._retry_at_mono = max(self._retry_at_mono, now + delay)
        if _LOGGER.isEnabledFor(logging.WARNING):
            _LOGGER.warning(
                format_diagnostic_fields(
                    "http.rate_limit_backoff",
                    run_id=run_id,
                    endpoint=endpoint,
                    source="gateway_observation",
                    code="http_429",
                    retry_after_seconds=delay,
                    consecutive_429s=consecutive,
                    reason=(
                        f"shared HTTP 429 backoff delay recorded for "
                        f"{delay:.1f}s (consecutive_429s={consecutive})"
                    ),
                )
            )
        return delay

    def record_success(self) -> None:
        with self._lock:
            self._consecutive_429s = 0
            self._retry_at_mono = 0.0


def _resolve_rate_limit_backoff(
    http: httpx.Client,
    rate_limit_backoff: EndpointRateLimitBackoff | None,
) -> EndpointRateLimitBackoff:
    if rate_limit_backoff is not None:
        return rate_limit_backoff
    with _CLIENT_ROUTES_LOCK:
        cached = _CLIENT_RATE_LIMIT_BACKOFFS.get(http)
        if cached is None:
            cached = EndpointRateLimitBackoff()
            _CLIENT_RATE_LIMIT_BACKOFFS[http] = cached
        return cached
