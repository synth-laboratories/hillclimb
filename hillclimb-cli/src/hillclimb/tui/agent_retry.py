"""Retry, backoff, error parsing, and status telemetry helpers for PiAgentSession.

Follows SynthStyle:
- `informative_errors` (#2): structured HTTP/JSON/trace-header error formatting.
- Pure, side-effect-isolated helpers with explicit cancellation support.
- Zero bare `except:` or `except ...: pass`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import http
import json
import math
import random
import threading
import time
from typing import Any, Optional

import httpx

from ..client import HillclimbError
from .providers import ProviderRoute

__all__ = [
    "AgentUsageSummary",
    "CONTEXT_ERROR_CODES",
    "ContextBudgetExceeded",
    "DEFAULT_MAX_RETRIES",
    "DEFAULT_TIMEOUT_SECONDS",
    "MAX_RETRY_AFTER_SECONDS",
    "RETRY_BACKOFF_SECONDS",
    "RestoredUsage",
    "RetryNotice",
    "TRACE_HEADER_NAMES",
    "TRANSIENT_HTTP_STATUSES",
    "TRANSIENT_SSE_ERROR_CODES",
    "TRANSIENT_TRANSPORT_ERRORS",
    "emit_status",
    "extract_json_error_detail",
    "extract_trace_headers",
    "extract_usage_tokens",
    "http_reason_phrase",
    "is_transient_http_status",
    "optional_trimmed_str",
    "parse_restored_usage",
    "parse_retry_after_seconds",
    "provider_error",
    "retry_delay_seconds",
    "sleep_with_cancel",
    "sse_failure_retry_status",
    "transient_error_reason",
]

DEFAULT_TIMEOUT_SECONDS = 90.0
CONTEXT_ERROR_CODES = frozenset({
    "context_budget_exceeded",
    "context_length_exceeded",
    "context_window_exceeded",
})
TRANSIENT_HTTP_STATUSES = frozenset({429, 500, 502, 503, 504, 520, 521, 522, 523, 524})
TRANSIENT_TRANSPORT_ERRORS = (
    httpx.RemoteProtocolError,
    httpx.ReadTimeout,
    httpx.ConnectError,
    httpx.ConnectTimeout,
)
TRANSIENT_SSE_ERROR_CODES = frozenset({
    "server_error",
    "internal_error",
    "internal_server_error",
    "service_unavailable",
    "overloaded",
    "rate_limit_exceeded",
    "too_many_requests",
    "bad_gateway",
    "gateway_timeout",
})
DEFAULT_MAX_RETRIES = 2
RETRY_BACKOFF_SECONDS: tuple[float, ...] = (0.5, 1.5)
MAX_RETRY_AFTER_SECONDS = 4.0
TRACE_HEADER_NAMES: tuple[str, ...] = (
    "x-request-id",
    "openai-request-id",
    "request-id",
    "cf-ray",
)


class ContextBudgetExceeded(HillclimbError):
    """The provider rejected an input before processing it."""


@dataclass(frozen=True, slots=True)
class RetryNotice:
    """Structured telemetry payload emitted before sleeping for a retry attempt."""

    attempt: int
    max_attempts: int
    status: Optional[int]
    delay_s: float
    reason: str

    def to_payload(self) -> dict[str, Any]:
        return {
            "attempt": self.attempt,
            "max_attempts": self.max_attempts,
            "status": self.status,
            "delay_s": self.delay_s,
            "reason": self.reason,
        }


def is_transient_http_status(status: int) -> bool:
    """Return True if an HTTP status code is transient and eligible for retry."""
    return status in TRANSIENT_HTTP_STATUSES


def sleep_with_cancel(
    delay_s: float,
    cancel_event: Optional[threading.Event] = None,
    *,
    sleep_fn: Optional[Callable[[float], None]] = None,
) -> bool:
    """Sleep up to `delay_s` seconds, waking early if `cancel_event` is set.

    Returns True if cancelled before or during the sleep, False otherwise.
    """
    if cancel_event is not None:
        return bool(cancel_event.wait(max(0.0, float(delay_s))))
    if delay_s > 0.0:
        (sleep_fn or time.sleep)(delay_s)
    return False


def emit_status(
    on_status: Optional[Callable[[str, dict[str, Any]], None]],
    phase: str,
    payload: dict[str, Any],
) -> None:
    """Invoke optional telemetry callback without letting UI errors abort a turn."""
    if on_status is None:
        return
    try:
        on_status(phase, payload)
    except Exception:
        return


def http_reason_phrase(status: int, reason_phrase: str = "") -> str:
    """Return a cleaned HTTP reason phrase, falling back to stdlib HTTPStatus."""
    cleaned = " ".join(reason_phrase.split()).strip()
    if cleaned:
        return cleaned
    try:
        return http.HTTPStatus(status).phrase
    except ValueError:
        return ""


def extract_trace_headers(headers: Optional[Mapping[str, str]]) -> list[str]:
    """Extract allowlisted non-secret upstream trace IDs for error diagnostics."""
    if not headers:
        return []
    lowered = {str(k).lower(): str(v) for k, v in headers.items()}
    parts: list[str] = []
    seen_values: set[str] = set()
    for name in TRACE_HEADER_NAMES:
        raw = lowered.get(name)
        if not raw:
            continue
        cleaned = " ".join(raw.split()).strip()[:64]
        if cleaned and cleaned not in seen_values:
            seen_values.add(cleaned)
            parts.append(f"{name}={cleaned}")
    return parts


def extract_json_error_detail(doc: Any) -> tuple[Optional[str], Optional[str]]:
    """Extract `(human_detail, error_code)` from a parsed JSON error payload."""
    if not isinstance(doc, Mapping):
        return None, None
    error = doc.get("error")
    code: Optional[str] = None
    detail: Optional[str] = None
    if isinstance(error, Mapping):
        raw_code = error.get("code")
        if isinstance(raw_code, str) and raw_code.strip():
            code = raw_code.strip()
        if code is None:
            raw_type = error.get("type")
            if isinstance(raw_type, str) and raw_type.strip():
                code = raw_type.strip()
        for key in ("message", "detail"):
            val = error.get(key)
            if isinstance(val, str) and val.strip():
                detail = " ".join(val.split()).strip()
                break
    elif isinstance(error, str) and error.strip():
        detail = " ".join(error.split()).strip()

    if code is None:
        raw_code = doc.get("code")
        if isinstance(raw_code, str) and raw_code.strip():
            code = raw_code.strip()
    if code is None:
        raw_type = doc.get("type")
        if (
            isinstance(raw_type, str)
            and raw_type.strip()
            and raw_type.strip().lower() not in {"error", "response.failed"}
        ):
            code = raw_type.strip()

    if detail is None:
        raw_detail = doc.get("detail")
        if isinstance(raw_detail, str) and raw_detail.strip():
            detail = " ".join(raw_detail.split()).strip()
        elif isinstance(raw_detail, Mapping):
            val = raw_detail.get("message")
            if isinstance(val, str) and val.strip():
                detail = " ".join(val.split()).strip()
        if detail is None:
            raw_msg = doc.get("message")
            if isinstance(raw_msg, str) and raw_msg.strip():
                detail = " ".join(raw_msg.split()).strip()
    return detail, code


def parse_retry_after_seconds(headers: Optional[Mapping[str, str]]) -> Optional[float]:
    """Parse an HTTP `Retry-After` header (seconds or HTTP-date), capped safely."""
    if not headers:
        return None
    raw: Optional[str] = None
    for k, v in headers.items():
        if str(k).lower() == "retry-after":
            raw = str(v).strip()
            break
    if not raw:
        return None
    secs: Optional[float] = None
    try:
        secs = float(raw)
    except ValueError:
        secs = None
    if secs is not None:
        if math.isfinite(secs) and secs >= 0.0:
            return min(secs, MAX_RETRY_AFTER_SECONDS)
        return None
    try:
        dt = parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        if math.isfinite(delta):
            return max(0.0, min(delta, MAX_RETRY_AFTER_SECONDS))
    except (TypeError, ValueError, OverflowError):
        return None
    return None


def retry_delay_seconds(
    retry_index: int,
    headers: Optional[Mapping[str, str]] = None,
    *,
    jitter_ratio: float = 0.0,
    rng: Optional[Callable[[], float]] = None,
) -> float:
    """Return backoff delay in seconds, honoring Retry-After and optional bounded jitter."""
    retry_after = parse_retry_after_seconds(headers)
    if retry_after is not None:
        return retry_after
    idx = max(0, min(retry_index, len(RETRY_BACKOFF_SECONDS) - 1))
    base = RETRY_BACKOFF_SECONDS[idx]
    if jitter_ratio > 0.0:
        sample = rng() if rng is not None else random.random()
        clamped = max(0.0, min(1.0, float(sample)))
        factor = max(0.0, 1.0 + (2.0 * clamped - 1.0) * jitter_ratio)
        return min(MAX_RETRY_AFTER_SECONDS, base * factor)
    return base


def transient_error_reason(status: int, text: str, *, reason_phrase: str = "") -> str:
    """Return a concise single-line reason string for retry telemetry."""
    raw_text = text.strip() if isinstance(text, str) else ""
    if raw_text:
        try:
            parsed = json.loads(raw_text)
        except ValueError:
            parsed = None
        if parsed is not None:
            detail, code = extract_json_error_detail(parsed)
            if detail:
                return detail[:120]
            if code:
                return code[:120]
    phrase = http_reason_phrase(status, reason_phrase)
    return phrase or f"HTTP {status}"


def sse_failure_retry_status(failure: Any) -> Optional[int]:
    """Return an HTTP-like status code if an SSE failure event is transient and retryable."""
    if not isinstance(failure, Mapping):
        return None
    raw_status = failure.get("status")
    if (
        isinstance(raw_status, int)
        and not isinstance(raw_status, bool)
        and raw_status in TRANSIENT_HTTP_STATUSES
    ):
        return raw_status
    _, code = extract_json_error_detail(failure)
    candidates: list[str] = []
    if isinstance(code, str) and code.strip():
        candidates.append(code.strip().lower())
    error = failure.get("error")
    if isinstance(error, Mapping):
        raw_type = error.get("type")
        if isinstance(raw_type, str) and raw_type.strip():
            candidates.append(raw_type.strip().lower())
    for token in candidates:
        if token in TRANSIENT_SSE_ERROR_CODES:
            if "rate_limit" in token or "too_many" in token:
                return 429
            if token in {"service_unavailable", "overloaded"}:
                return 503
            if token == "bad_gateway":
                return 502
            if token == "gateway_timeout":
                return 504
            return 500
    return None


def provider_error(
    route: ProviderRoute,
    status: int,
    text: str,
    *,
    headers: Optional[Mapping[str, str]] = None,
    reason_phrase: str = "",
) -> HillclimbError:
    """Format a structured upstream HTTP error, classifying context-budget overflows."""
    raw_text = text.strip() if isinstance(text, str) else ""
    parsed_doc: Any = None
    json_detail: Optional[str] = None
    error_code: Optional[str] = None
    if raw_text:
        try:
            parsed_doc = json.loads(raw_text)
        except ValueError:
            parsed_doc = None
        if parsed_doc is not None:
            json_detail, error_code = extract_json_error_detail(parsed_doc)

    trace_parts = extract_trace_headers(headers)
    if json_detail:
        detail = json_detail[:240]
        if trace_parts:
            detail = f"{detail} ({', '.join(trace_parts)})"
    elif raw_text:
        collapsed = " ".join(raw_text.split())[:240]
        detail = f"{collapsed} ({', '.join(trace_parts)})" if trace_parts else collapsed
    else:
        phrase = http_reason_phrase(status, reason_phrase)
        if phrase and trace_parts:
            detail = f"{phrase} ({', '.join(trace_parts)})"
        elif phrase:
            detail = f"{phrase} (empty upstream response)"
        elif trace_parts:
            detail = f"empty upstream response ({', '.join(trace_parts)})"
        else:
            detail = "empty upstream response"

    message = f"Agent {route.display_label} HTTP {status}: {detail}"
    if status in {400, 413, 422} and isinstance(error_code, str) and error_code in CONTEXT_ERROR_CODES:
        return ContextBudgetExceeded(message)
    return HillclimbError(message)


@dataclass(frozen=True, slots=True)
class AgentUsageSummary:
    """Cumulative, honest usage & decode-speed telemetry for the embedded Pi agent."""

    calls: int = 0
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    partial: bool = False
    last_tps: Optional[float] = None
    median_tps: Optional[float] = None
    cost_usd: Optional[float] = None


@dataclass(frozen=True, slots=True)
class RestoredUsage:
    """Validated usage counters restored from a persisted session snapshot."""

    calls: int = 0
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    partial: bool = False
    tps_samples: tuple[float, ...] = ()
    cost_usd: Optional[float] = None


def optional_trimmed_str(state: Mapping[str, Any], key: str) -> Optional[str]:
    """Validate an optional string field in a persisted state mapping."""
    raw = state.get(key)
    if raw is not None and not isinstance(raw, str):
        raise TypeError(f"state[{key!r}] must be a string or None")
    return raw.strip() or None if isinstance(raw, str) else None


def _is_positive_finite(val: Any) -> bool:
    return (
        not isinstance(val, bool)
        and isinstance(val, (int, float))
        and math.isfinite(float(val))
        and float(val) > 0.0
    )


def _first_non_neg_int(mapping: Mapping[str, Any], keys: tuple[str, ...]) -> Optional[int]:
    for key in keys:
        val = mapping.get(key)
        if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
            return val
    return None


def extract_usage_tokens(body: Mapping[str, Any]) -> tuple[Optional[int], Optional[int], int]:
    """Extract `(input_tokens, output_tokens, cached_tokens)` from a provider response body."""
    raw_usage = body.get("usage")
    if not isinstance(raw_usage, Mapping):
        return None, None, 0
    in_tok = _first_non_neg_int(raw_usage, ("input_tokens", "prompt_tokens"))
    out_tok = _first_non_neg_int(raw_usage, ("output_tokens", "completion_tokens"))
    cache_tok = 0
    for details_key in ("input_tokens_details", "prompt_tokens_details"):
        details = raw_usage.get(details_key)
        if isinstance(details, Mapping):
            cval = _first_non_neg_int(details, ("cached_tokens",))
            if cval is not None:
                cache_tok = cval
                break
    return in_tok, out_tok, cache_tok


def parse_restored_usage(raw_usage: Any) -> RestoredUsage:
    """Validate and normalize the optional `usage` mapping from persisted session state."""
    if raw_usage is None:
        return RestoredUsage()
    if not isinstance(raw_usage, Mapping):
        raise TypeError("state['usage'] must be a mapping or None")

    def _non_neg_int(key: str) -> int:
        val = raw_usage.get(key, 0)
        if val is None:
            return 0
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise ValueError(f"usage[{key!r}] must be a non-negative integer; got {val!r}")
        return val

    tps_samples: list[float] = []
    raw_samples = raw_usage.get("tps_samples")
    if isinstance(raw_samples, (list, tuple)):
        tps_samples = [float(s) for s in raw_samples if _is_positive_finite(s)][-64:]
    else:
        for fallback_key in ("last_tps", "median_tps"):
            val = raw_usage.get(fallback_key)
            if _is_positive_finite(val):
                tps_samples = [float(val)]
                break

    cost_usd: Optional[float] = None
    raw_cost = raw_usage.get("cost_usd")
    if raw_cost is not None:
        if (
            isinstance(raw_cost, bool)
            or not isinstance(raw_cost, (int, float))
            or not math.isfinite(float(raw_cost))
            or float(raw_cost) < 0.0
        ):
            raise ValueError(f"usage['cost_usd'] must be a non-negative finite number; got {raw_cost!r}")
        cost_usd = float(raw_cost)

    return RestoredUsage(
        calls=_non_neg_int("calls"),
        input_tokens=_non_neg_int("input_tokens"),
        cached_tokens=_non_neg_int("cached_tokens"),
        output_tokens=_non_neg_int("output_tokens"),
        partial=bool(raw_usage.get("partial", False)),
        tps_samples=tuple(tps_samples),
        cost_usd=cost_usd,
    )
