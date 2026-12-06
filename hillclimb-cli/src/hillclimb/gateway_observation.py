"""Read a gateway observation when the server exposes separate polling routes."""

from __future__ import annotations

from collections.abc import Mapping
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
import logging
import threading
import time
from typing import Any
from urllib.parse import quote, urlencode
from weakref import WeakKeyDictionary

import httpx

from .client import HillclimbError
from .diagnostics_log import format_diagnostic_fields
from .tui_model import MAX_EVENT_ENTRIES, parse_lifecycle_state

_LOGGER = logging.getLogger(__name__)


def _client_base_url(http: httpx.Client) -> str | None:
    raw = str(getattr(http, "base_url", "") or "").rstrip("/")
    return raw or None


def _response_origin_and_path(response: httpx.Response | None) -> tuple[str | None, str | None]:
    if response is None:
        return None, None
    try:
        req = response.request
    except RuntimeError:
        return None, None
    url = req.url
    origin = str(url.copy_with(path="", query=None, fragment=None)).rstrip("/")
    return origin or None, url.path or None


def _extract_http_error_detail(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        body = None
    if isinstance(body, Mapping):
        code = str(body.get("code") or body.get("error_code") or body.get("type") or "").strip()
        detail = str(body.get("detail") or body.get("message") or body.get("error") or "").strip()
        if code and detail and code not in detail:
            return f"{code}: {detail}"
        if detail or code:
            return detail or code
    text = response.text.strip()
    if text:
        return text
    return f"HTTP {response.status_code}"

_CACHEABLE_OPTIONAL_SUBROUTES: frozenset[str] = frozenset(
    {
        "temper_boxes",
        "logs",
        "research_log",
        "notebook_research_log",
        "visuals",
        "snapshot",
        "report",
        "events_sse",
    }
)
_MAX_EVENTS_PAGES_PER_POLL = 5
_EVENTS_PAGE_LIMIT = 100
_RATE_LIMIT_BACKOFF_SCHEDULE_SECONDS: tuple[float, ...] = (5.0, 15.0, 30.0)
_ENDPOINT_UNSUPPORTED_ROUTES: dict[str, set[str]] = {}
_CLIENT_UNSUPPORTED_ROUTES: WeakKeyDictionary[httpx.Client, set[str]] = WeakKeyDictionary()
_CLIENT_RATE_LIMIT_BACKOFFS: WeakKeyDictionary[httpx.Client, EndpointRateLimitBackoff] = WeakKeyDictionary()
_CLIENT_ROUTES_LOCK = threading.Lock()


def normalize_endpoint_key(endpoint_or_url: str | httpx.Client | None) -> str:
    """Return canonical endpoint URL key (stripped of trailing slash) for route caching."""
    if isinstance(endpoint_or_url, str):
        return endpoint_or_url.strip().rstrip("/")
    if endpoint_or_url is not None and hasattr(endpoint_or_url, "base_url"):
        return (_client_base_url(endpoint_or_url) or "").strip()
    return ""


def get_endpoint_unsupported_routes(
    endpoint_url: str,
    *,
    registry: dict[str, set[str]] | None = None,
) -> set[str]:
    """Return the shared per-endpoint unsupported-routes set under the registry lock."""
    key = normalize_endpoint_key(endpoint_url)
    target = _ENDPOINT_UNSUPPORTED_ROUTES if registry is None else registry
    with _CLIENT_ROUTES_LOCK:
        routes = target.get(key)
        if routes is None:
            routes = set()
            target[key] = routes
        return routes


def is_route_unsupported(
    endpoint_url: str,
    route: str,
    *,
    registry: dict[str, set[str]] | None = None,
) -> bool:
    """Thread-safe check whether `route` is cached as unsupported for `endpoint_url`."""
    key = normalize_endpoint_key(endpoint_url)
    if not key:
        return False
    target = _ENDPOINT_UNSUPPORTED_ROUTES if registry is None else registry
    with _CLIENT_ROUTES_LOCK:
        routes = target.get(key)
        return route in routes if routes is not None else False


def mark_route_unsupported(
    endpoint_url: str,
    route: str,
    *,
    registry: dict[str, set[str]] | None = None,
) -> bool:
    """Thread-safe record that `route` returned 404 route_not_found for `endpoint_url`."""
    if route not in _CACHEABLE_OPTIONAL_SUBROUTES:
        return False
    key = normalize_endpoint_key(endpoint_url)
    if not key:
        return False
    target = _ENDPOINT_UNSUPPORTED_ROUTES if registry is None else registry
    with _CLIENT_ROUTES_LOCK:
        routes = target.get(key)
        if routes is None:
            routes = set()
            target[key] = routes
        if route in routes:
            return False
        routes.add(route)
        return True


def clear_endpoint_unsupported_routes(
    endpoint_url: str | None = None,
    *,
    registry: dict[str, set[str]] | None = None,
) -> None:
    """Clear cached unsupported routes for one endpoint URL or the entire registry."""
    target = _ENDPOINT_UNSUPPORTED_ROUTES if registry is None else registry
    with _CLIENT_ROUTES_LOCK:
        if endpoint_url is None:
            target.clear()
        else:
            target.pop(normalize_endpoint_key(endpoint_url), None)


def retain_newer_polled_metrics(
    current_run: Mapping[str, Any], previous_run: Mapping[str, Any],
) -> tuple[Mapping[str, Any], list[str]]:
    """Keep the newest sampled metric when an unfenced poll serves an older reading."""
    prior, current = previous_run.get("objectives"), current_run.get("objectives")
    if not isinstance(prior, list) or not isinstance(current, list):
        return current_run, []
    prior_by_id = {
        item["id"]: item for item in prior if isinstance(item, dict) and isinstance(item.get("id"), str)
    }
    cached = []
    rows = list(current)
    for idx, item in enumerate(rows):
        if not isinstance(item, dict) or not isinstance(objective_id := item.get("id"), str):
            continue
        previous = prior_by_id.get(objective_id, {})
        if not isinstance(item.get("metric"), dict) or item["metric"] != previous.get("metric"):
            continue
        before, after = previous.get("metric_state"), item.get("metric_state")
        previous_samples = before.get("samples") if isinstance(before, dict) else None
        current_samples = after.get("samples") if isinstance(after, dict) else None
        if (type(previous_samples) is int and previous_samples > 0
                and (type(current_samples) is not int or current_samples < previous_samples)):
            rows[idx] = {**item, "metric_state": before}
            cached.append(objective_id)
    return ({**current_run, "objectives": rows} if cached else current_run), cached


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
            delay = response.headers.get("Retry-After", "") if response is not None else ""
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
            idx = min(self._consecutive_429s, len(_RATE_LIMIT_BACKOFF_SCHEDULE_SECONDS) - 1)
            default_delay = _RATE_LIMIT_BACKOFF_SCHEDULE_SECONDS[idx]
            err = ObservationRateLimit(response, default_seconds=default_delay)
            self._consecutive_429s += 1
            consecutive = self._consecutive_429s
            self._retry_at_mono = max(self._retry_at_mono, now + err.retry_after_seconds)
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


def _read_closed_result(
    http: httpx.Client,
    base: str,
    run_id: str,
    *,
    rate_limit_backoff: EndpointRateLimitBackoff | None = None,
) -> dict[str, Any] | None:
    try:
        response = http.get(base + "/result")
        if response.status_code == 429:
            if rate_limit_backoff is not None:
                raise rate_limit_backoff.record_rate_limit(
                    response, endpoint=_client_base_url(http), run_id=run_id, path=base + "/result"
                )
            raise ObservationRateLimit(response)
        if response.status_code != 200:
            return None
        result = response.json()
        run = result.get("run") if isinstance(result, dict) else None
        if (
            not isinstance(run, dict)
            or result.get("run_id") != run_id
            or run.get("run_id") != run_id
            or run.get("execution_closed") is not True
            or not parse_lifecycle_state(run.get("state")).is_terminal
        ):
            return None
        extras: dict[str, Any] = {}
        for key in (
            "sandboxes",
            "services",
            "private_services",
            "scorer_readiness",
            "scorer_deployment",
            "trial_comparisons",
            "comparisons",
        ):
            if key in result and result[key] is not None:
                extras[key] = result[key]
        return {"run": run, **extras}
    except (httpx.HTTPError, ValueError) as exc:
        if _LOGGER.isEnabledFor(logging.WARNING):
            _LOGGER.warning(
                format_diagnostic_fields(
                    "gateway.closed_result_failed",
                    run_id=run_id,
                    endpoint=_client_base_url(http),
                    path=base + "/result",
                    source="poll",
                    code=type(exc).__name__,
                    reason=str(exc),
                )
            )
        return None


def recover_terminal_observation(
    http: httpx.Client,
    run_id: str,
    *,
    rate_limit_backoff: EndpointRateLimitBackoff | None = None,
) -> dict[str, Any] | None:
    """Recover terminal state during a snapshot outage without claiming journal coverage."""
    closed = _read_closed_result(
        http,
        f"/v1/runs/{run_id}",
        run_id,
        rate_limit_backoff=rate_limit_backoff,
    )
    if closed is None:
        return None
    resources: dict[str, str] = {"run": "closed_result"}
    if "sandboxes" in closed:
        resources["sandboxes"] = "available"
    if "private_services" in closed or "services" in closed:
        resources["private_services"] = "available"
    if "scorer_readiness" in closed or "scorer_deployment" in closed:
        resources["scorer_readiness"] = "available"
    if "trial_comparisons" in closed or "comparisons" in closed:
        resources["trial_comparisons"] = "available"
    return {
        **closed,
        "snapshot_seq": None,
        "observation": {"mode": "polling", "resources": resources},
    }


@dataclass
class PolledEventHistory:
    """Bounded event tail and opaque continuation for one run's JSON feed."""

    items: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=100))
    cursor: str | None = None
    run_id: str | None = None


def _is_typed_refusal_body(err: object) -> bool:
    if not isinstance(err, dict):
        return False
    if err.get("status") == "refused" or err.get("refusal") or err.get("refusal_code"):
        return True
    return (
        err.get("schema_version") == "synth.port-refusal.v1"
        and bool(err.get("error_code") or err.get("kind"))
    )


def parse_polled_resource_response(response: httpx.Response) -> tuple[dict[str, Any] | None, str]:
    """Classify one polled resource HTTP response without dropping typed refusals."""
    if response.status_code == 404:
        return None, "unavailable"
    if response.status_code in (401, 403):
        try:
            err = response.json()
        except ValueError:
            err = None
        if _is_typed_refusal_body(err):
            return err, "refused"
        return None, "access_denied"
    if response.status_code == 422:
        try:
            err = response.json()
        except ValueError:
            err = None
        if _is_typed_refusal_body(err):
            return err, "refused"
    if response.status_code != 200:
        return None, "temporarily_unavailable"
    try:
        data = response.json()
    except ValueError:
        return None, "invalid_response"
    if not isinstance(data, dict):
        return None, "invalid_response"
    return data, "available"


def _is_missing_route_404(response: httpx.Response) -> bool:
    """Return True when a 404 indicates an unsupported sub-route rather than a missing run."""
    if response.status_code != 404:
        return False
    try:
        body = response.json()
    except ValueError:
        return True
    if not isinstance(body, Mapping):
        return True
    code = (
        str(body.get("code") or body.get("error_code") or body.get("type") or "")
        .rsplit(":", 1)[-1]
        .strip()
        .lower()
    )
    detail = str(body.get("detail") or body.get("message") or "").strip()
    if code in {"run_not_found", "notebook_not_found"} or "run not found" in detail.lower() or "notebook not found" in detail.lower():
        return False
    if code == "route_not_found":
        return True
    if code in {"", "not_found"} and detail in {"", "Not Found"}:
        return True
    return code == ""


def _resolve_unsupported_routes_set(
    http: httpx.Client,
    unsupported_routes: set[str] | None,
) -> set[str]:
    if unsupported_routes is not None:
        return unsupported_routes
    with _CLIENT_ROUTES_LOCK:
        cached = _CLIENT_UNSUPPORTED_ROUTES.get(http)
        if cached is None:
            cached = set()
            _CLIENT_UNSUPPORTED_ROUTES[http] = cached
        return cached


def _read_events_tailed(
    http: httpx.Client,
    base: str,
    *,
    run_id: str | None = None,
    events_cursor: str | None = None,
    event_history: PolledEventHistory | None = None,
    max_pages: int = _MAX_EVENTS_PAGES_PER_POLL,
    rate_limit_backoff: EndpointRateLimitBackoff | None = None,
    rate_limited_event: threading.Event | None = None,
    on_rate_limit: Any = None,
) -> tuple[dict[str, Any] | None, str]:
    """Read `/events` following `next_cursor` up to `max_pages` so polling advances past 100 events."""
    bounded_pages = max(1, min(max_pages, _MAX_EVENTS_PAGES_PER_POLL))
    if event_history is not None and event_history.run_id != run_id:
        event_history.items.clear()
        event_history.cursor = None
        event_history.run_id = run_id
    seed_cursor = events_cursor if events_cursor is not None else (event_history.cursor if event_history is not None else None)
    cursor = seed_cursor.strip() if isinstance(seed_cursor, str) and seed_cursor.strip() else None
    seen_cursors: set[str] = set()
    if cursor is not None:
        seen_cursors.add(cursor)
    collected_items: list[Any] = []
    last_doc: dict[str, Any] | None = None
    last_status = "unavailable"
    tail_cursor: str | None = cursor
    reset_attempted = False

    pages_read = 0
    while pages_read < bounded_pages:
        if (
            (rate_limited_event is not None and rate_limited_event.is_set())
            or (rate_limit_backoff is not None and rate_limit_backoff.remaining_seconds() > 0)
        ):
            if collected_items and last_doc is not None:
                break
            return None, "rate_limited"
        path = f"{base}/events?limit={_EVENTS_PAGE_LIMIT}"
        if cursor is not None:
            path += f"&cursor={quote(cursor, safe='')}"
        try:
            response = http.get(path)
        except httpx.HTTPError as exc:
            if _LOGGER.isEnabledFor(logging.WARNING):
                _LOGGER.warning(
                    format_diagnostic_fields(
                        "gateway.child_poll_degraded",
                        run_id=run_id,
                        endpoint=_client_base_url(http),
                        source="poll",
                        route="events",
                        path=path,
                        code=type(exc).__name__,
                        reason=str(exc),
                    )
                )
            if collected_items and last_doc is not None:
                break
            return None, "temporarily_unavailable"
        if response.status_code == 429:
            err = (
                rate_limit_backoff.record_rate_limit(
                    response, endpoint=_client_base_url(http), run_id=run_id, path=path
                )
                if rate_limit_backoff is not None
                else ObservationRateLimit(response)
            )
            if rate_limited_event is not None:
                rate_limited_event.set()
            if callable(on_rate_limit):
                on_rate_limit(err)
            return None, "rate_limited"
        if response.status_code == 422 and cursor is not None and not reset_attempted:
            # Recover once if a persisted cursor is rejected by the server.
            if _LOGGER.isEnabledFor(logging.WARNING):
                _LOGGER.warning(
                    format_diagnostic_fields(
                        "gateway.events_cursor_reset",
                        run_id=run_id,
                        endpoint=_client_base_url(http),
                        source="poll",
                        route="events",
                        path=path,
                        code="http_422",
                        reason=_extract_http_error_detail(response),
                    )
                )
            reset_attempted = True
            cursor = None
            tail_cursor = None
            seen_cursors.clear()
            continue
        data, status = parse_polled_resource_response(response)
        pages_read += 1
        if status != "available" or data is None:
            if status in {"temporarily_unavailable", "invalid_response", "access_denied"} and _LOGGER.isEnabledFor(
                logging.WARNING
            ):
                _LOGGER.warning(
                    format_diagnostic_fields(
                        "gateway.child_poll_degraded",
                        run_id=run_id,
                        endpoint=_client_base_url(http),
                        source="poll",
                        route="events",
                        path=path,
                        code=f"http_{response.status_code}",
                        status=status,
                        reason=_extract_http_error_detail(response),
                    )
                )
            if collected_items and last_doc is not None:
                break
            return data, status
        last_doc = data
        last_status = status
        raw_items = data.get("items")
        if isinstance(raw_items, list):
            collected_items.extend(raw_items)
        raw_next = data.get("next_cursor")
        raw_resume = data.get("resume_cursor")
        next_cursor = raw_next.strip() if isinstance(raw_next, str) and raw_next.strip() else None
        resume_cursor = raw_resume.strip() if isinstance(raw_resume, str) and raw_resume.strip() else None
        if next_cursor is not None:
            tail_cursor = next_cursor
        elif resume_cursor is not None:
            tail_cursor = resume_cursor
        has_more = data.get("has_more") is True
        if event_history is not None:
            if next_cursor is None or next_cursor == cursor:
                tail = deque(event_history.items, maxlen=event_history.items.maxlen)
                if isinstance(raw_items, list):
                    tail.extend(item for item in raw_items if isinstance(item, dict))
                res_doc: dict[str, Any] = {**data, "items": list(tail)}
                if tail_cursor is not None:
                    res_doc["tail_cursor"] = tail_cursor
                return res_doc, ("partial" if has_more else status)
            if isinstance(raw_items, list):
                event_history.items.extend(item for item in raw_items if isinstance(item, dict))
            event_history.cursor = next_cursor
            if not has_more:
                res_doc = {**data, "items": list(event_history.items)}
                if tail_cursor is not None:
                    res_doc["tail_cursor"] = tail_cursor
                return res_doc, status
        if not has_more or next_cursor is None or next_cursor in seen_cursors:
            break
        seen_cursors.add(next_cursor)
        cursor = next_cursor

    if last_doc is None:
        return None, last_status
    if event_history is not None:
        result = {"items": list(event_history.items), "has_more": True}
        if tail_cursor is not None:
            result["tail_cursor"] = tail_cursor
        return result, "partial"
    result: dict[str, Any] = {
        **last_doc,
        "items": collected_items[-MAX_EVENT_ENTRIES:],
    }
    if tail_cursor is not None:
        result["tail_cursor"] = tail_cursor
    return result, last_status


def _extract_authoritative_notebook_id(run: Mapping[str, Any]) -> str | None:
    """Return authoritative `notebook_id` from a run payload when present."""
    raw: Any = run.get("notebook_id")
    if not isinstance(raw, str) or not raw.strip():
        nb = run.get("notebook")
        raw = (nb.get("notebook_id") or nb.get("id")) if isinstance(nb, Mapping) else None
    if not isinstance(raw, str) or not raw.strip():
        meta = run.get("metadata")
        raw = meta.get("notebook_id") if isinstance(meta, Mapping) else None
    if isinstance(raw, str):
        clean = raw.strip()
        if clean and "/" not in clean and ".." not in clean:
            return clean
    return None


def fetch_polled_run_observation(
    http: httpx.Client,
    run_id: str,
    *,
    unsupported_routes: set[str] | None = None,
    events_cursor: str | None = None,
    event_history: PolledEventHistory | None = None,
    max_event_pages: int = _MAX_EVENTS_PAGES_PER_POLL,
    rate_limit_backoff: EndpointRateLimitBackoff | None = None,
) -> dict[str, Any]:
    """Read legacy resources without claiming a sequence-fenced snapshot."""
    base = f"/v1/runs/{run_id}"
    cached_unsupported = _resolve_unsupported_routes_set(http, unsupported_routes)
    backoff = _resolve_rate_limit_backoff(http, rate_limit_backoff)
    if (remaining := backoff.remaining_seconds()) > 0:
        raise ObservationRateLimit(retry_after_seconds=remaining)

    rate_limited_event = threading.Event()
    rate_limit_errors: list[ObservationRateLimit] = []
    rate_limit_errors_lock = threading.Lock()

    def _record_child_rate_limit(err: ObservationRateLimit) -> None:
        with rate_limit_errors_lock:
            rate_limit_errors.append(err)
        rate_limited_event.set()

    def read(
        key: str,
        path: str,
        *,
        cacheable: bool = True,
        cache_key: str | None = None,
    ) -> tuple[dict[str, Any] | None, str]:
        route_key = cache_key or key
        if cacheable and route_key in _CACHEABLE_OPTIONAL_SUBROUTES:
            with _CLIENT_ROUTES_LOCK:
                if route_key in cached_unsupported:
                    return None, "unavailable"
        if rate_limited_event.is_set() or backoff.remaining_seconds() > 0:
            return None, "rate_limited"
        try:
            response = http.get(path)
        except httpx.HTTPError as exc:
            if _LOGGER.isEnabledFor(logging.WARNING):
                _LOGGER.warning(
                    format_diagnostic_fields(
                        "gateway.child_poll_degraded",
                        run_id=run_id,
                        endpoint=_client_base_url(http),
                        source="poll",
                        route=route_key,
                        path=path,
                        code=type(exc).__name__,
                        reason=str(exc),
                    )
                )
            return None, "temporarily_unavailable"
        if response.status_code == 429:
            _record_child_rate_limit(
                backoff.record_rate_limit(
                    response, endpoint=_client_base_url(http), run_id=run_id, path=path
                )
            )
            return None, "rate_limited"
        if cacheable and route_key in _CACHEABLE_OPTIONAL_SUBROUTES and _is_missing_route_404(response):
            first_cache = False
            with _CLIENT_ROUTES_LOCK:
                if route_key not in cached_unsupported:
                    cached_unsupported.add(route_key)
                    first_cache = True
            if first_cache and _LOGGER.isEnabledFor(logging.WARNING):
                _LOGGER.warning(
                    format_diagnostic_fields(
                        "gateway.unsupported_subroute_cached",
                        run_id=run_id,
                        endpoint=_client_base_url(http),
                        source="poll",
                        route=route_key,
                        path=path,
                        code="route_not_found",
                        reason=(
                            f"cached unsupported optional sub-route {route_key!r} after HTTP 404 "
                            f"({_extract_http_error_detail(response)}); suppressing repeat requests for this endpoint"
                        ),
                    )
                )
        data, status = parse_polled_resource_response(response)
        if status in {"temporarily_unavailable", "invalid_response", "access_denied"} and _LOGGER.isEnabledFor(
            logging.WARNING
        ):
            _LOGGER.warning(
                format_diagnostic_fields(
                    "gateway.child_poll_degraded",
                    run_id=run_id,
                    endpoint=_client_base_url(http),
                    source="poll",
                    route=key,
                    path=path,
                    code=f"http_{response.status_code}",
                    status=status,
                    reason=_extract_http_error_detail(response),
                )
            )
        return data, status

    read_error = None
    run_status = "available"
    closed_extras: dict[str, Any] = {}
    try:
        response = http.get(base)
    except httpx.HTTPError as exc:
        read_error = f"GET {base}: {exc}"
        if _LOGGER.isEnabledFor(logging.WARNING):
            _LOGGER.warning(
                format_diagnostic_fields(
                    "gateway.poll_degraded",
                    run_id=run_id,
                    endpoint=_client_base_url(http),
                    source="poll",
                    path=base,
                    code=type(exc).__name__,
                    reason=read_error,
                )
            )
    else:
        if response.status_code == 429:
            raise backoff.record_rate_limit(
                response, endpoint=_client_base_url(http), run_id=run_id, path=base
            )
        if response.status_code == 408 or response.status_code >= 500:
            read_error = f"GET {base} failed with HTTP {response.status_code}: {_extract_http_error_detail(response)}"
            if _LOGGER.isEnabledFor(logging.WARNING):
                _LOGGER.warning(
                    format_diagnostic_fields(
                        "gateway.poll_degraded",
                        run_id=run_id,
                        endpoint=_client_base_url(http),
                        source="poll",
                        path=base,
                        code=f"http_{response.status_code}",
                        reason=read_error,
                    )
                )
        elif response.status_code != 200:
            detail = _extract_http_error_detail(response)
            if _LOGGER.isEnabledFor(logging.ERROR):
                _LOGGER.error(
                    format_diagnostic_fields(
                        "gateway.poll_failed",
                        run_id=run_id,
                        endpoint=_client_base_url(http),
                        source="poll",
                        path=base,
                        code=f"http_{response.status_code}",
                        reason=detail,
                    )
                )
            raise HillclimbError(f"GET {base} failed with HTTP {response.status_code}")
    if read_error is not None:
        closed = _read_closed_result(http, base, run_id, rate_limit_backoff=backoff)
        if closed is None:
            if _LOGGER.isEnabledFor(logging.ERROR):
                _LOGGER.error(
                    format_diagnostic_fields(
                        "gateway.poll_failed",
                        run_id=run_id,
                        endpoint=_client_base_url(http),
                        source="poll",
                        path=base,
                        code="poll_unavailable",
                        reason=read_error,
                    )
                )
            raise HillclimbError(read_error)
        run = closed["run"]
        closed_extras = {k: v for k, v in closed.items() if k != "run"}
        run_status = "closed_result"
    else:
        try:
            run = response.json()
        except ValueError as exc:
            raise HillclimbError(f"GET {base} returned invalid JSON") from exc
        if not isinstance(run, dict):
            raise HillclimbError(f"GET {base} returned non-object payload")
    notebook_id = _extract_authoritative_notebook_id(run)
    research_log_path = (
        f"/v1/notebooks/{quote(notebook_id, safe='')}/research-log"
        if notebook_id is not None
        else f"{base}/research-log"
    )
    research_log_cache_key = "notebook_research_log" if notebook_id is not None else "research_log"
    paths: dict[str, tuple[str, bool, str | None]] = {
        "limits": (f"{base}/limits", False, None),
        "allocation": (f"{base}/allocation", False, None),
        "tasks": (f"{base}/tasks", False, None),
        "sandboxes": (f"{base}/sandboxes", False, None),
        "research_log": (research_log_path, True, research_log_cache_key),
        "outputs": (f"{base}/outputs", False, None),
        "messages": (f"{base}/messages", False, None),
        "visuals": (f"{base}/visuals", True, None),
        "report": (f"{base}/report", True, None),
        "temper_boxes": ("/v1/temper-boxes?" + urlencode({"run_id": run_id}), True, None),
    }
    profile = run.get("profile")
    if isinstance(profile, Mapping) and profile.get("program_id"):
        if run.get("result_available") is True and run.get("execution_closed") is True:
            paths["result"] = (f"{base}/result", False, None)
    with ThreadPoolExecutor(max_workers=4) as pool:
        resources = {
            key: pool.submit(read, key, path, cacheable=cacheable, cache_key=cache_key)
            for key, (path, cacheable, cache_key) in paths.items()
        }
        resources["events"] = pool.submit(
            _read_events_tailed,
            http,
            base,
            run_id=run_id,
            events_cursor=events_cursor,
            event_history=event_history,
            max_pages=max_event_pages,
            rate_limit_backoff=backoff,
            rate_limited_event=rate_limited_event,
            on_rate_limit=_record_child_rate_limit,
        )
        parts = {key: future.result() for key, future in resources.items()}

    if rate_limit_errors:
        raise max(rate_limit_errors, key=lambda err: err.retry_after_seconds)
    backoff.record_success()

    merged_parts = {key: data for key, (data, _) in parts.items()}
    resource_statuses = {
        "run": run_status,
        **{key: status for key, (_, status) in parts.items()},
    }
    _extra_status_keys = {
        "services": "private_services",
        "scorer_deployment": "scorer_readiness",
        "comparisons": "trial_comparisons",
    }
    for extra_k, extra_v in closed_extras.items():
        if merged_parts.get(extra_k) is None:
            merged_parts[extra_k] = extra_v
            norm_k = _extra_status_keys.get(extra_k, extra_k)
            if resource_statuses.get(norm_k) in (None, "unavailable", "temporarily_unavailable"):
                resource_statuses[norm_k] = "available"
    return {
        "run": run,
        "snapshot_seq": None,
        **merged_parts,
        "observation": {
            "mode": "polling",
            "resources": resource_statuses,
        },
    }
