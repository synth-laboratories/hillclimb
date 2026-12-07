"""Pure HTTP + SSE synth-v1 client for the OpenCode-style Hillclimb + Prod Swarms TUI.

Zero local filesystem or SQLite reads in this module. One client speaks identically
to a local `hillclimb serve` / `hillclimb-daemon` server and to remote Prod Swarms.
"""

from __future__ import annotations

import logging
import os
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

import httpx

from .client import HillclimbError
from .diagnostics_log import format_diagnostic_fields
from .gateway_observation import (
    _CLIENT_ROUTES_LOCK,
    _ENDPOINT_UNSUPPORTED_ROUTES,
    EndpointRateLimitBackoff,
    ObservationRateLimit,
    _extract_http_error_detail,
    _is_missing_route_404,
    fetch_polled_run_observation,
    get_endpoint_unsupported_routes,
    is_route_unsupported,
    mark_route_unsupported,
    parse_polled_resource_response,
    recover_terminal_observation,
)
from .synth_v1_extractors import (
    _extract_duration_seconds,
    _extract_limits_budget,
    _extract_pause_reason,
    _extract_research_log_from_synth_v1,
    _extract_research_log_from_visuals,
    _extract_run_problems_from_synth_v1,
    _extract_sandboxes_from_synth_v1,
    _extract_workers_from_synth_v1,
    _parse_iso_ts,
    _parse_money_amount,
    _parse_snapshot_summary,
)
from .synth_v1_projection import build_synth_v1_observation
from .synth_v1_streams import (
    _extract_outputs_from_synth_v1,
    _extract_temper_boxes,
    _parse_event_item,
)
from .tui_model import (
    MAX_EVENT_ENTRIES,
    MAX_OUTPUT_PREVIEW_BYTES,
    CommandReceipt,
    EventEntry,
    OutputArtifact,
    RunObservation,
    RunOrigin,
)
from .tui_sources import require_source_capability, source_run_reference
from .tui_synth_v1_cache import (
    _ENDPOINT_LOG_API_SUPPORT,
    _ENDPOINT_SERVER_VERSIONS,
    get_log_api_supported,
    record_endpoint_server_version,
    set_log_api_supported,
)
from .tui_synth_v1_fleet import (
    _TUI_RUN_LIMITS,
    SynthV1Endpoint,
    SynthV1FleetDirectory,
    parse_launch_command,
)
from .tui_synth_v1_http import (
    get_run_logs_request,
    read_run_output_http,
    reconcile_resource_page_observation,
    send_run_command_request,
    stream_run_events_sse,
)

__all__ = [
    "SynthV1Endpoint",
    "SynthV1FleetDirectory",
    "SynthV1RunSource",
    "_TUI_RUN_LIMITS",
    "_extract_duration_seconds",
    "_extract_limits_budget",
    "_extract_outputs_from_synth_v1",
    "_extract_pause_reason",
    "_extract_research_log_from_synth_v1",
    "_extract_research_log_from_visuals",
    "_extract_run_problems_from_synth_v1",
    "_extract_sandboxes_from_synth_v1",
    "_extract_temper_boxes",
    "_extract_workers_from_synth_v1",
    "_parse_event_item",
    "_parse_iso_ts",
    "_parse_money_amount",
    "_parse_snapshot_summary",
    "is_loopback_url",
    "parse_launch_command",
    "resolve_auth_token",
]

_LOGGER = logging.getLogger(__name__)


def is_loopback_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").strip().lower()
    return host in {"127.0.0.1", "localhost", "::1"}


def resolve_auth_token(
    url: str,
    *,
    auth_token_env: str = "SYNTH_API_KEY",
    explicit_token: Optional[str] = None,
) -> Optional[str]:
    """Resolve Bearer token; fails closed for non-loopback endpoints if missing."""
    if explicit_token is not None and explicit_token.strip():
        return explicit_token.strip()
    env_val = os.environ.get(auth_token_env, "").strip()
    if env_val:
        return env_val
    if auth_token_env in ("SYNTH_API_KEY", "SHOAL_API_KEY"):
        try:
            from . import provider_auth

            cred = provider_auth.resolve_key(auth_token_env)
        except ValueError:
            cred = None
        if cred is not None and cred.key:
            return cred.key
    if not is_loopback_url(url):
        raise HillclimbError(
            f"Missing auth token for remote synth-v1 endpoint {url!r}; "
            f"set {auth_token_env} or run `hillclimb login`"
        )
    return None


class _HeaderCapturingHttp:
    """Thin GET wrapper so pooled/polled responses still record `Synth-Server-Version` headers."""

    def __init__(self, inner: httpx.Client, on_response: Callable[[Any], Any]) -> None:
        self._inner = inner
        self._on_response = on_response

    def get(self, *args: Any, **kwargs: Any) -> Any:
        resp = self._inner.get(*args, **kwargs)
        self._on_response(resp)
        return resp

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class SynthV1RunSource:
    """Pure HTTP + SSE RunSource talking to local `hillclimb serve` or Prod Swarms."""

    def __init__(
        self,
        endpoint: SynthV1Endpoint,
        run_id: str,
        *,
        http_client: Optional[httpx.Client] = None,
        snapshot_support_cache: Optional[dict[str, bool]] = None,
        unsupported_routes_cache: Optional[dict[str, set[str]]] = None,
        rate_limit_backoff_cache: Optional[dict[str, EndpointRateLimitBackoff]] = None,
        log_api_support_cache: Optional[dict[tuple[str, Optional[str]], bool]] = None,
        endpoint_server_versions: Optional[dict[str, Optional[str]]] = None,
    ) -> None:
        self._endpoint = endpoint
        self._run_id = run_id
        self.observer_socket: Path | None = None
        self._owns_client = http_client is None
        self._output_pins: dict[str, tuple[str, str]] = {}
        self._observation_retry_at = 0.0
        self._snapshot_support_cache = (
            snapshot_support_cache if snapshot_support_cache is not None else {}
        )
        self._unsupported_routes_cache = (
            unsupported_routes_cache
            if unsupported_routes_cache is not None
            else (_ENDPOINT_UNSUPPORTED_ROUTES if http_client is None else {})
        )
        self._rate_limit_backoff_cache = (
            rate_limit_backoff_cache if rate_limit_backoff_cache is not None else {}
        )
        self._log_api_support_cache = (
            log_api_support_cache
            if log_api_support_cache is not None
            else (_ENDPOINT_LOG_API_SUPPORT if http_client is None else {})
        )
        self._endpoint_server_versions = (
            endpoint_server_versions
            if endpoint_server_versions is not None
            else (_ENDPOINT_SERVER_VERSIONS if http_client is None else {})
        )
        self._events_cursor: Optional[str] = None
        self._polled_events_tail: list[dict[str, Any]] = []
        self._endpoint_key = endpoint.url.rstrip("/")
        self._http = (
            http_client
            if http_client is not None
            else httpx.Client(
                base_url=endpoint.url.rstrip("/"),
                headers=endpoint.headers(),
                timeout=endpoint.timeout_seconds,
            )
        )

    @property
    def _snapshot_supported(self) -> Optional[bool]:
        if self.is_route_unsupported("snapshot"):
            return False
        return self._snapshot_support_cache.get(self._endpoint_key)

    @_snapshot_supported.setter
    def _snapshot_supported(self, value: Optional[bool]) -> None:
        if value is None:
            self._snapshot_support_cache.pop(self._endpoint_key, None)
            with _CLIENT_ROUTES_LOCK:
                routes = self._unsupported_routes_cache.get(self._endpoint_key)
                if routes is not None:
                    routes.discard("snapshot")
        else:
            self._snapshot_support_cache[self._endpoint_key] = value
            if value is False:
                self.mark_route_unsupported("snapshot")
            else:
                with _CLIENT_ROUTES_LOCK:
                    routes = self._unsupported_routes_cache.get(self._endpoint_key)
                    if routes is not None:
                        routes.discard("snapshot")

    def _unsupported_routes_for_endpoint(self) -> set[str]:
        return get_endpoint_unsupported_routes(
            self._endpoint_key, registry=self._unsupported_routes_cache
        )

    def is_route_unsupported(self, route: str) -> bool:
        return is_route_unsupported(
            self._endpoint_key, route, registry=self._unsupported_routes_cache
        )

    def mark_route_unsupported(self, route: str) -> bool:
        return mark_route_unsupported(
            self._endpoint_key, route, registry=self._unsupported_routes_cache
        )

    def _rate_limit_backoff_for_endpoint(self) -> EndpointRateLimitBackoff:
        backoff = self._rate_limit_backoff_cache.get(self._endpoint_key)
        if backoff is None:
            backoff = EndpointRateLimitBackoff()
            self._rate_limit_backoff_cache[self._endpoint_key] = backoff
        return backoff

    @property
    def endpoint(self) -> SynthV1Endpoint:
        return self._endpoint

    @property
    def sparse_event_sequences(self) -> bool:
        return self.origin is RunOrigin.CLOUD_SWARMS

    @property
    def run_id(self) -> str:
        return self._run_id

    @property
    def origin(self) -> RunOrigin:
        return self._endpoint.origin

    @property
    def observer_dir(self) -> Path:
        home = Path(os.environ.get("HILLCLIMB_HOME", Path.home() / ".hillclimb"))
        profile = getattr(self, "source_profile", None)
        root = home / "remote"
        if profile is not None:
            root = home / "sources" / profile.name / "remote"
        return root / self._run_id / "observer"

    def _record_server_version_from_response(self, response: Any) -> bool:
        return record_endpoint_server_version(
            self._endpoint_key,
            response,
            server_versions=self._endpoint_server_versions,
            log_api_support_cache=self._log_api_support_cache,
            unsupported_routes_cache=self._unsupported_routes_cache,
        )

    def _is_log_route_unsupported(self, _route: str) -> bool:
        return (
            get_log_api_supported(
                self._endpoint_key,
                server_versions=self._endpoint_server_versions,
                log_api_support_cache=self._log_api_support_cache,
                unsupported_routes_cache=self._unsupported_routes_cache,
            )
            is False
        )

    def _mark_log_route_unsupported(self, _route: str) -> None:
        set_log_api_supported(
            self._endpoint_key,
            False,
            server_versions=self._endpoint_server_versions,
            log_api_support_cache=self._log_api_support_cache,
            unsupported_routes_cache=self._unsupported_routes_cache,
        )

    def _mark_log_route_supported(self, _route: str) -> None:
        set_log_api_supported(
            self._endpoint_key,
            True,
            server_versions=self._endpoint_server_versions,
            log_api_support_cache=self._log_api_support_cache,
            unsupported_routes_cache=self._unsupported_routes_cache,
        )

    def get_run_logs(self, params: Mapping[str, Any], *, streams_only: bool = False) -> dict[str, Any]:
        """GET `/v1/runs/{id}/logs` (or `/logs/streams`) and return the `hillclimb.run-log.v1` doc."""
        return get_run_logs_request(
            self._http,
            self._run_id,
            params,
            origin=self.origin,
            streams_only=streams_only,
            is_route_unsupported=self._is_log_route_unsupported,
            mark_route_unsupported=self._mark_log_route_unsupported,
            mark_route_supported=self._mark_log_route_supported,
            on_response=self._record_server_version_from_response,
        )

    def fetch_resource_page(
        self,
        resource_kind: str,
        *,
        resource_after: Optional[str] = None,
    ) -> tuple[Optional[dict[str, Any]], str]:
        """Paginate one directory resource with `resource_after` without advancing run event cursors."""
        route_map = {
            "sandboxes": f"/v1/runs/{self._run_id}/sandboxes",
            "direct_sandboxes": f"/v1/runs/{self._run_id}/sandboxes",
            "private_services": f"/v1/runs/{self._run_id}/services",
            "services": f"/v1/runs/{self._run_id}/services",
            "scorer_readiness": f"/v1/runs/{self._run_id}/scorer-deployments",
            "trial_comparisons": f"/v1/runs/{self._run_id}/trial-comparisons",
        }
        path = route_map.get(resource_kind)
        if path is None:
            raise ValueError(f"unsupported resource_kind {resource_kind!r}")
        backoff = self._rate_limit_backoff_for_endpoint()
        if (remaining := backoff.remaining_seconds()) > 0:
            raise ObservationRateLimit(retry_after_seconds=remaining)
        params = {"resource_after": resource_after} if resource_after else None
        try:
            resp = self._http.get(path, params=params)
        except httpx.HTTPError as exc:
            if _LOGGER.isEnabledFor(logging.WARNING):
                _LOGGER.warning(
                    format_diagnostic_fields(
                        "gateway.resource_page_degraded",
                        run_id=self._run_id,
                        endpoint=self._endpoint_key,
                        origin=self.origin.value,
                        source="resource_page",
                        resource_kind=resource_kind,
                        path=path,
                        code=type(exc).__name__,
                        reason=str(exc),
                    )
                )
            return None, "temporarily_unavailable"
        self._record_server_version_from_response(resp)
        if resp.status_code == 429:
            raise backoff.record_rate_limit(
                resp, endpoint=self._endpoint_key, run_id=self._run_id, path=path
            )
        return parse_polled_resource_response(resp)

    def observe_resource_page(
        self,
        current: RunObservation,
        resource_kind: str,
        *,
        resource_after: Optional[str] = None,
    ) -> RunObservation:
        """Read a resource page with `resource_after` and update `current` without changing `event_seq`."""
        data, status = self.fetch_resource_page(resource_kind, resource_after=resource_after)
        return reconcile_resource_page_observation(current, resource_kind, data, status)

    def _get_optional_json(self, path: str) -> Optional[dict[str, Any]]:
        try:
            resp = self._http.get(path)
        except httpx.HTTPError:
            return None
        self._record_server_version_from_response(resp)
        if resp.status_code != 200:
            return None
        try:
            data = resp.json()
        except ValueError:
            return None
        return data if isinstance(data, dict) else None

    def fetch_observation_bundle(self) -> dict[str, Any]:
        """Read the gateway snapshot, including the legacy route fallback."""
        backoff = self._rate_limit_backoff_for_endpoint()
        retry_after = max(self._observation_retry_at - time.monotonic(), backoff.remaining_seconds())
        if retry_after > 0:
            raise ObservationRateLimit(retry_after_seconds=retry_after)
        try:
            return self._read_observation_bundle()
        except ObservationRateLimit as exc:
            self._observation_retry_at = max(
                self._observation_retry_at, time.monotonic() + exc.retry_after_seconds
            )
            raise

    def _poll_observation_bundle(self) -> dict[str, Any]:
        used_cursor = self._events_cursor
        bundle = fetch_polled_run_observation(
            _HeaderCapturingHttp(self._http, self._record_server_version_from_response),  # type: ignore[arg-type]
            self._run_id,
            unsupported_routes=self._unsupported_routes_for_endpoint(),
            events_cursor=used_cursor,
            rate_limit_backoff=self._rate_limit_backoff_for_endpoint(),
        )
        events_doc = bundle.get("events")
        if isinstance(events_doc, dict):
            next_tail = events_doc.get("tail_cursor")
            if isinstance(next_tail, str) and next_tail.strip():
                self._events_cursor = next_tail.strip()
            raw_items = events_doc.get("items")
            if isinstance(raw_items, list):
                incoming_items = [item for item in raw_items if isinstance(item, dict)]
                if used_cursor is not None and self._polled_events_tail:
                    merged: list[dict[str, Any]] = []
                    seen: set[tuple[Any, Any]] = set()
                    for item in (*self._polled_events_tail, *incoming_items):
                        key = (item.get("sequence"), item.get("event_id"))
                        if key != (None, None) and key in seen:
                            continue
                        if key != (None, None):
                            seen.add(key)
                        merged.append(item)
                    self._polled_events_tail = merged[-MAX_EVENT_ENTRIES:]
                    events_doc["items"] = list(self._polled_events_tail)
                elif incoming_items:
                    self._polled_events_tail = incoming_items[-MAX_EVENT_ENTRIES:]
        return bundle

    def _read_observation_bundle(self) -> dict[str, Any]:
        bundle: Optional[dict[str, Any]] = None
        backoff = self._rate_limit_backoff_for_endpoint()
        if self._snapshot_supported is not False:
            snap_path = f"/v1/runs/{self._run_id}/snapshot"
            try:
                snap_resp = self._http.get(snap_path)
            except httpx.HTTPError as exc:
                if _LOGGER.isEnabledFor(logging.WARNING):
                    _LOGGER.warning(
                        format_diagnostic_fields(
                            "snapshot.degraded",
                            run_id=self._run_id,
                            endpoint=self._endpoint_key,
                            origin=self.origin.value,
                            source="snapshot",
                            path=snap_path,
                            code=type(exc).__name__,
                            reason=str(exc),
                        )
                    )
                raise HillclimbError(f"GET {snap_path}: {exc}") from exc
            self._record_server_version_from_response(snap_resp)
            if snap_resp.status_code == 200:
                parsed_bundle = snap_resp.json()
                if not isinstance(parsed_bundle, dict) or not isinstance(
                    parsed_bundle.get("run"), Mapping
                ):
                    raise HillclimbError("GET /v1/runs/{run_id}/snapshot returned invalid payload")
                backoff.record_success()
                self._snapshot_supported = True
                bundle = parsed_bundle
            elif snap_resp.status_code == 404:
                is_missing_route = bool(snap_resp.content and _is_missing_route_404(snap_resp))
                if _LOGGER.isEnabledFor(logging.WARNING):
                    _LOGGER.warning(
                        format_diagnostic_fields(
                            "snapshot.fallback_to_polling",
                            run_id=self._run_id,
                            endpoint=self._endpoint_key,
                            origin=self.origin.value,
                            source="snapshot",
                            path=snap_path,
                            code="route_not_found" if is_missing_route else "http_404",
                            reason=(
                                f"snapshot route returned HTTP 404 ({_extract_http_error_detail(snap_resp)}); "
                                "falling back to split-read polling"
                            ),
                        )
                    )
                if is_missing_route:
                    self._snapshot_supported = False
                bundle = self._poll_observation_bundle()
                self._snapshot_supported = False
            elif snap_resp.status_code == 429:
                raise backoff.record_rate_limit(
                    snap_resp, endpoint=self._endpoint_key, run_id=self._run_id, path=snap_path
                )
            else:
                detail = _extract_http_error_detail(snap_resp)
                if _LOGGER.isEnabledFor(logging.WARNING):
                    _LOGGER.warning(
                        format_diagnostic_fields(
                            "snapshot.degraded",
                            run_id=self._run_id,
                            endpoint=self._endpoint_key,
                            origin=self.origin.value,
                            source="snapshot",
                            path=snap_path,
                            code=f"http_{snap_resp.status_code}",
                            reason=detail,
                        )
                    )
                if snap_resp.status_code == 408 or 500 <= snap_resp.status_code < 600:
                    bundle = recover_terminal_observation(
                        self._http, self._run_id, rate_limit_backoff=backoff
                    )
                    if bundle is not None and _LOGGER.isEnabledFor(logging.WARNING):
                        _LOGGER.warning(
                            format_diagnostic_fields(
                                "snapshot.recovered_terminal_result",
                                run_id=self._run_id,
                                endpoint=self._endpoint_key,
                                origin=self.origin.value,
                                source="snapshot",
                                code=f"http_{snap_resp.status_code}",
                                reason="recovered terminal result via /result after degraded /snapshot response",
                            )
                        )
                if bundle is None:
                    if _LOGGER.isEnabledFor(logging.ERROR):
                        _LOGGER.error(
                            format_diagnostic_fields(
                                "snapshot.unavailable",
                                run_id=self._run_id,
                                endpoint=self._endpoint_key,
                                origin=self.origin.value,
                                source="snapshot",
                                path=snap_path,
                                code=f"http_{snap_resp.status_code}",
                                reason=detail,
                            )
                        )
                    raise HillclimbError(
                        f"GET {snap_path} failed with HTTP {snap_resp.status_code}"
                    )
        else:
            bundle = self._poll_observation_bundle()
        return bundle

    def observe(self, *, timeout_seconds: float = 5.0, force: bool = False) -> RunObservation:
        observer_socket = self.observer_socket
        if observer_socket is not None:
            from .tui.observation_feed import read_shared_snapshot

            bundle = read_shared_snapshot(
                observer_socket,
                timeout=max(timeout_seconds, self._endpoint.timeout_seconds * 3 + 1),
                reference=source_run_reference(self),
                endpoint=self._endpoint.url,
                force=force,
            )
        else:
            bundle = self.fetch_observation_bundle()
        return self.project_observation(bundle)

    def project_observation(self, bundle: Mapping[str, Any]) -> RunObservation:
        return build_synth_v1_observation(
            bundle,
            origin=self._endpoint.origin,
            observer_socket=self.observer_socket,
            sparse_event_sequences=self.sparse_event_sequences,
            output_pins=self._output_pins,
            now_epoch_s=time.time(),
        )

    def _current_limits_revision(self) -> int:
        limits_doc = self._get_optional_json(f"/v1/runs/{self._run_id}/limits")
        if isinstance(limits_doc, Mapping):
            rev = limits_doc.get("revision")
            if type(rev) is int and rev >= 0:
                return rev
        snap_doc = self._get_optional_json(f"/v1/runs/{self._run_id}")
        if isinstance(snap_doc, Mapping):
            rev = snap_doc.get("limits_revision")
            if type(rev) is int and rev >= 0:
                return rev
        raise HillclimbError(
            f"Cannot update budget cap for {self._run_id}: unable to read current limits revision"
        )

    @staticmethod
    def _mutation_headers() -> dict[str, str]:
        return {"Idempotency-Key": str(uuid.uuid4())}

    def control_run(self, action: str) -> dict[str, Any]:
        """POST `/v1/runs/{id}/{pause|resume|cancel}` and return the parsed receipt dict."""
        require_source_capability(self, "controls")
        verb = action.strip().lower()
        if verb not in {"pause", "resume", "cancel"}:
            raise ValueError(f"unsupported lifecycle action: {action!r}")
        try:
            resp = self._http.post(
                f"/v1/runs/{self._run_id}/{verb}",
                headers=self._mutation_headers(),
            )
        except httpx.TimeoutException:
            return {
                "state": "in_doubt",
                "reason": "The gateway reply timed out. Check the run before retrying.",
            }
        except httpx.HTTPError as exc:
            raise HillclimbError(f"POST /{verb}: {exc}") from exc
        self._record_server_version_from_response(resp)
        if resp.status_code >= 400:
            try:
                problem = resp.json()
            except ValueError:
                problem = None
            if isinstance(problem, Mapping) and isinstance(problem.get("detail"), str):
                code = str(problem.get("code") or problem.get("type") or "")
                if code.rsplit(":", 1)[-1] == "run_owner_unavailable":
                    raise HillclimbError(
                        f"{verb.capitalize()} was refused by the gateway for {self._run_id}. "
                        f"{problem['detail']}. Worker shutdown is unconfirmed."
                    )
            raise HillclimbError(f"/{verb} failed with HTTP {resp.status_code}: {resp.text[:200]}")
        body = resp.json() if resp.content else {}
        return dict(body) if isinstance(body, Mapping) else {}

    def read_control_state(self) -> Optional[dict[str, Any]]:
        """Read current state directly from the same source as the mutation."""
        return self._get_optional_json(f"/v1/runs/{self._run_id}")

    def send_message(self, text: str, *, recipient: str = "run") -> dict[str, Any]:
        """POST `/v1/runs/{id}/messages` with a live steering directive and return the receipt dict."""
        require_source_capability(self, "controls")
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("guidance message must be non-empty")
        try:
            resp = self._http.post(
                f"/v1/runs/{self._run_id}/messages",
                json={
                    "kind": "directive",
                    "text": cleaned,
                    **({"recipient": recipient} if recipient != "run" else {}),
                },
                headers=self._mutation_headers(),
            )
        except httpx.HTTPError as exc:
            raise HillclimbError(f"POST /messages: {exc}") from exc
        self._record_server_version_from_response(resp)
        if resp.status_code >= 400:
            raise HillclimbError(f"/steer failed with HTTP {resp.status_code}: {resp.text[:200]}")
        body = resp.json() if resp.content else {}
        return dict(body) if isinstance(body, Mapping) else {}

    def send_command(self, line: str, *, timeout_seconds: float = 5.0) -> CommandReceipt:
        require_source_capability(self, "controls")
        del timeout_seconds
        return send_run_command_request(
            self._http,
            self._run_id,
            line,
            mutation_headers=self._mutation_headers(),
            get_limits_revision=self._current_limits_revision,
            on_response=self._record_server_version_from_response,
        )

    def stream_events_sse(
        self,
        *,
        last_event_id: Optional[str] = None,
        max_events: Optional[int] = None,
        timeout_seconds: float = 10.0,
    ) -> Iterator[EventEntry]:
        """Stream live synth-v1 SSE `event` and `milestone` frames over `/v1/runs/{id}/events`."""
        return stream_run_events_sse(
            self._http,
            self._endpoint,
            self._run_id,
            last_event_id=last_event_id,
            max_events=max_events,
            timeout_seconds=timeout_seconds,
            on_response=self._record_server_version_from_response,
        )

    def read_output(
        self, artifact: OutputArtifact, *, max_bytes: int = MAX_OUTPUT_PREVIEW_BYTES
    ) -> str:
        require_source_capability(self, "artifacts")
        if self.observer_socket is not None:
            from .tui.observation_feed import (
                read_shared_output,
                validate_observer_socket,
            )

            return read_shared_output(
                validate_observer_socket(self.observer_socket),
                artifact.path_or_id,
                timeout=self._endpoint.timeout_seconds * 2 + 1,
                reference=source_run_reference(self),
                endpoint=self._endpoint.url,
                max_bytes=max_bytes,
            )
        return read_run_output_http(
            self._http,
            self._run_id,
            self._output_pins,
            self._get_optional_json,
            artifact,
            max_bytes=max_bytes,
            on_response=self._record_server_version_from_response,
        )

    def close(self) -> None:
        if self._owns_client:
            self._http.close()
