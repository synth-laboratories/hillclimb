"""Fleet discovery, Cloud preflight, and launch command parser for synth-v1."""

from __future__ import annotations

import math
import re
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Optional

import httpx

from .client import HillclimbError
from .gateway_observation import (
    _ENDPOINT_UNSUPPORTED_ROUTES,
    EndpointRateLimitBackoff,
)
from .harbor_context import validate_harbor_context
from .launcher import (
    ALGORITHM_CHOICES,
    OptimizerType,
    canonical_algorithm,
    optimizer_type_for,
)
from .synth_v1_extractors import _parse_iso_ts, _parse_snapshot_summary
from .tui_model import (
    MAX_RUN_LIST_ITEMS,
    CloudAuthState,
    ConnectionState,
    FleetSnapshot,
    RunOrigin,
    RunSummary,
)
from .tui_synth_v1_cache import (
    clear_endpoint_capability_caches,
    record_endpoint_server_version,
)
from .tui_synth_v1_launch import parse_launch_command

__all__ = [
    "_TUI_RUN_LIMITS",
    "SynthV1Endpoint",
    "SynthV1FleetDirectory",
    "parse_launch_command",
]

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SynthV1Endpoint:
    url: str
    origin: RunOrigin
    auth_token: str | None = None
    timeout_seconds: float = 5.0

    def __post_init__(self) -> None:
        if not self.url.strip():
            raise ValueError("SynthV1Endpoint.url must be non-empty")
        if self.timeout_seconds <= 0:
            raise ValueError("SynthV1Endpoint.timeout_seconds must be > 0")

    def headers(self) -> dict[str, str]:
        hdrs = {"Accept": "application/json"}
        if self.auth_token:
            hdrs["Authorization"] = f"Bearer {self.auth_token}"
        return hdrs


# Local TUI runs end on spend, wall time or plateau (never a wave count); both launch paths send these.
_TUI_RUN_LIMITS: dict[str, int] = {"wall_time_seconds_max": 2400, "plateau_seconds_max": 900}


class SynthV1FleetDirectory:
    """Unified thin client fleet directory querying local and/or Cloud synth-v1 servers."""

    def __init__(
        self,
        *,
        local_endpoint: SynthV1Endpoint | None = None,
        cloud_endpoint: SynthV1Endpoint | None = None,
        cloud_auth_env: str | None = None,
        local_http_client: httpx.Client | None = None,
        cloud_http_client: httpx.Client | None = None,
    ) -> None:
        self._local = local_endpoint
        self._cloud = cloud_endpoint
        self._cloud_auth_env = cloud_auth_env
        self._local_http = local_http_client
        self._cloud_http = cloud_http_client
        self._snapshot_support_cache: dict[str, bool] = {}
        self._log_api_support_cache: dict[tuple[str, Optional[str]], bool] = {}
        self._endpoint_server_versions: dict[str, Optional[str]] = {}
        use_shared_routes = local_http_client is None and cloud_http_client is None
        self._unsupported_routes_cache: dict[str, set[str]] = (
            _ENDPOINT_UNSUPPORTED_ROUTES if use_shared_routes else {}
        )
        self._rate_limit_backoff_cache: dict[str, EndpointRateLimitBackoff] = {}

    def _record_server_version(self, endpoint_url: str, response: httpx.Response) -> None:
        record_endpoint_server_version(
            endpoint_url,
            response,
            server_versions=self._endpoint_server_versions,
            log_api_support_cache=self._log_api_support_cache,
            unsupported_routes_cache=self._unsupported_routes_cache,
        )

    def _clear_endpoint_caches(self, endpoint_url: Optional[str]) -> None:
        if endpoint_url:
            clear_endpoint_capability_caches(
                endpoint_url,
                snapshot_support_cache=self._snapshot_support_cache,
                log_api_support_cache=self._log_api_support_cache,
                server_versions=self._endpoint_server_versions,
                unsupported_routes_cache=self._unsupported_routes_cache,
                rate_limit_backoff_cache=self._rate_limit_backoff_cache,
            )

    def set_cloud_endpoint(
        self,
        endpoint: SynthV1Endpoint | None,
        *,
        auth_env: str | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        """Replace the active Synth Cloud endpoint (used by dev-mode backend switching)."""
        if endpoint is not None and endpoint.origin is not RunOrigin.CLOUD_SWARMS:
            raise ValueError(
                f"Cloud endpoint must have origin CLOUD_SWARMS, got {endpoint.origin.value!r}"
            )
        old_url = self._cloud.url.rstrip("/") if self._cloud is not None else None
        self._cloud = endpoint
        if auth_env is not None:
            self._cloud_auth_env = auth_env
        elif endpoint is None:
            self._cloud_auth_env = None
        self._cloud_http = http_client
        self._clear_endpoint_caches(old_url)
        if endpoint is not None:
            self._clear_endpoint_caches(endpoint.url.rstrip("/"))

    def _fetch_endpoint_runs(
        self,
        endpoint: SynthV1Endpoint,
        injected_client: httpx.Client | None,
        *,
        live_only: bool = False,
    ) -> tuple[list[RunSummary], ConnectionState, CloudAuthState, str | None]:
        if endpoint.origin is RunOrigin.CLOUD_SWARMS and not endpoint.auth_token and injected_client is None:
            env_name = self._cloud_auth_env or "SYNTH_API_KEY"
            return [], ConnectionState.DEGRADED, CloudAuthState.MISSING_KEY, f"{env_name} unset"
        owns = injected_client is None
        client = (
            injected_client
            if injected_client is not None
            else httpx.Client(
                base_url=endpoint.url.rstrip("/"),
                headers=endpoint.headers(),
                timeout=endpoint.timeout_seconds,
            )
        )
        runs: list[RunSummary] = []
        backoff = self._rate_limit_backoff_cache.setdefault(
            endpoint.url.rstrip("/"), EndpointRateLimitBackoff()
        )
        if (remaining := backoff.remaining_seconds()) > 0:
            return (
                runs,
                ConnectionState.DEGRADED,
                CloudAuthState.UNREACHABLE,
                f"HTTP 429 (retry in {math.ceil(remaining)}s)",
            )
        params: dict[str, int | str] = {"limit": min(MAX_RUN_LIST_ITEMS, 100)}
        cursors: set[str] = set()
        try:
            while True:
                resp = client.get("/v1/runs", params=params)
                self._record_server_version(endpoint.url, resp)
                if resp.status_code == 429:
                    err = backoff.record_rate_limit(resp)
                    return (
                        runs,
                        ConnectionState.DEGRADED,
                        CloudAuthState.UNREACHABLE,
                        f"HTTP 429 (retry in {math.ceil(err.retry_after_seconds)}s)",
                    )
                if resp.status_code in {401, 403}:
                    code = ""
                    try:
                        body = resp.json()
                        if isinstance(body, Mapping) and body.get("code"):
                            code = f" ({body['code']})"
                    except ValueError:
                        pass
                    return runs, ConnectionState.DEGRADED, CloudAuthState.INVALID_KEY, f"HTTP {resp.status_code}{code}"
                if resp.status_code != 200:
                    return runs, ConnectionState.DEGRADED, CloudAuthState.UNREACHABLE, f"HTTP {resp.status_code}"
                doc = resp.json()
                items = doc.get("items") if isinstance(doc, Mapping) else None
                if not isinstance(items, list):
                    return runs, ConnectionState.DEGRADED, CloudAuthState.UNREACHABLE, "invalid /v1/runs payload"
                for snap in items[:MAX_RUN_LIST_ITEMS]:
                    if isinstance(snap, Mapping):
                        try:
                            summary = _parse_snapshot_summary(snap, origin=endpoint.origin)
                        except ValueError:
                            continue
                        if not live_only or not summary.state.is_terminal:
                            runs.append(summary)
                if not live_only or not doc.get("has_more"):
                    return runs, ConnectionState.CONNECTED, CloudAuthState.VALID, None
                cursor = doc.get("next_cursor")
                if not isinstance(cursor, str) or not cursor or cursor in cursors:
                    return runs, ConnectionState.DEGRADED, CloudAuthState.UNREACHABLE, "invalid /v1/runs page cursor"
                cursors.add(cursor)
                params["cursor"] = cursor
        except (ValueError, httpx.HTTPError) as exc:
            return runs, ConnectionState.DEGRADED, CloudAuthState.UNREACHABLE, str(exc)
        finally:
            if owns:
                client.close()

    def list_fleet(
        self,
        *,
        optimizer_type: OptimizerType | None = None,
        live_only: bool = False,
    ) -> FleetSnapshot:
        all_runs: list[RunSummary] = []
        local_state = ConnectionState.OFFLINE
        local_detail: str | None = None
        cloud_state = ConnectionState.OFFLINE
        cloud_auth = CloudAuthState.UNCONFIGURED
        cloud_detail: str | None = None

        if self._local is not None:
            runs, local_state, _, local_detail = self._fetch_endpoint_runs(
                self._local, self._local_http, live_only=live_only
            )
            all_runs.extend(runs)

        if self._cloud is not None:
            runs, cloud_state, cloud_auth, cloud_detail = self._fetch_endpoint_runs(
                self._cloud, self._cloud_http, live_only=live_only
            )
            all_runs.extend(runs)

        filtered = [
            r
            for r in all_runs
            if (optimizer_type is None or r.optimizer_type is optimizer_type)
            and (not live_only or not r.state.is_terminal)
        ]

        def _sort_ts(r: RunSummary) -> tuple[float, str]:
            dt = _parse_iso_ts(r.completed_at) or _parse_iso_ts(r.created_at)
            return (dt.timestamp() if dt is not None else 0.0, r.run_id)

        active_runs = sorted(
            (r for r in filtered if not r.state.is_terminal),
            key=_sort_ts,
            reverse=True,
        )
        terminal_runs = sorted(
            (r for r in filtered if r.state.is_terminal),
            key=_sort_ts,
            reverse=True,
        )
        return FleetSnapshot(
            runs=tuple(active_runs + terminal_runs),
            local_status=local_state,
            local_detail=local_detail,
            cloud_status=cloud_state,
            cloud_auth=cloud_auth,
            cloud_auth_env=self._cloud_auth_env,
            cloud_detail=cloud_detail,
        )

    def open_source(self, summary: RunSummary) -> Any:
        return self.open_run(summary.run_id, origin=summary.origin)

    def open_run(self, run_id: str, *, origin: RunOrigin) -> Any:
        from .tui_synth_v1 import SynthV1RunSource

        if origin is RunOrigin.CLOUD_SWARMS:
            if self._cloud is None:
                raise HillclimbError("No cloud synth-v1 endpoint configured")
            return SynthV1RunSource(
                self._cloud,
                run_id,
                http_client=self._cloud_http,
                snapshot_support_cache=self._snapshot_support_cache,
                unsupported_routes_cache=self._unsupported_routes_cache,
                rate_limit_backoff_cache=self._rate_limit_backoff_cache,
                log_api_support_cache=self._log_api_support_cache,
                endpoint_server_versions=self._endpoint_server_versions,
            )
        if self._local is None:
            raise HillclimbError("No local synth-v1 endpoint configured")
        return SynthV1RunSource(
            self._local,
            run_id,
            http_client=self._local_http,
            snapshot_support_cache=self._snapshot_support_cache,
            unsupported_routes_cache=self._unsupported_routes_cache,
            rate_limit_backoff_cache=self._rate_limit_backoff_cache,
            log_api_support_cache=self._log_api_support_cache,
            endpoint_server_versions=self._endpoint_server_versions,
        )

    def launch_run(
        self,
        *,
        profile: str,
        message: str,
        workers: int | None = None,
        cap_usd: float = 5.0,
        model: str | None = None,
        inference_profile: str | None = None,
        target: str = "local",
        workspace: str | None = None,
        suite: str | None = None,
        reasoning_effort: str | None = None,
        sandbox_backend: str = "docker",
        wall_time_seconds: int | None = None,
        input_files: list[dict[str, str]] | None = None,
        harbor_context: Mapping[str, Any] | None = None,
        research_task: str | None = None,
        objective_metric: Mapping[str, str] | None = None,
        idempotency_key: str | None = None,
    ) -> RunSummary:
        """POST /v1/runs on the local (default) or cloud synth-v1 endpoint."""
        use_cloud = target.strip().lower() == "cloud"
        endpoint = self._cloud if use_cloud else self._local
        http_client = self._cloud_http if use_cloud else self._local_http
        if endpoint is None:
            raise HillclimbError(f"No {target} synth-v1 endpoint configured")
        if use_cloud and not endpoint.auth_token:
            raise HillclimbError(f"Cloud API key missing ({self._cloud_auth_env})")
        if not use_cloud and (
            input_files is not None
            or harbor_context is not None
            or research_task is not None
            or objective_metric is not None
            or inference_profile is not None
        ):
            raise ValueError(
                "Cloud file references, harbor_context, research tasks, objective metrics, "
                "and inference_profile require target='cloud'"
            )
        if not use_cloud and wall_time_seconds is not None:
            if type(wall_time_seconds) is not int or wall_time_seconds < 1:
                raise ValueError("wall_time_seconds must be a positive integer")
            if not workspace:
                raise ValueError("Local wall_time_seconds requires a workspace")
        cap_amount = f"{cap_usd:.2f}"
        if not use_cloud and (not math.isfinite(cap_usd) or float(cap_amount) <= 0):
            raise ValueError("cap_usd must represent a positive USD amount")
        if use_cloud:
            if workspace is not None:
                raise ValueError("Cloud launches require finalized file references in place of a local workspace path")
            payload = self._cloud_launch_payload(
                profile, message, workers=workers, cap_usd=cap_usd, model=model,
                wall_time_seconds=wall_time_seconds, input_files=input_files,
                harbor_context=harbor_context, research_task=research_task,
                objective_metric=objective_metric,
            )
            if inference_profile is not None and inference_profile.strip():
                self._apply_cloud_inference_profile(
                    payload,
                    inference_profile=inference_profile.strip(),
                    cap_usd=cap_usd,
                    workers=workers,
                )
        elif workspace:
            norm_prof = profile.strip().lower()
            algorithm_name = norm_prof.removeprefix("specialty-")
            is_specialty = (
                algorithm_name in ALGORITHM_CHOICES
                and optimizer_type_for(algorithm_name) is OptimizerType.SPECIALTY
            )
            is_single = norm_prof in {"ar-single", "autoresearch"}
            if is_specialty:
                algorithm = canonical_algorithm(algorithm_name)
            else:
                algorithm = "ar-single" if is_single else "ar-swarm"
            eff_workers = 1 if is_single else max(1, int(workers or (1 if is_specialty else 5)))
            exec_override: dict[str, Any] = {
                "algorithm": algorithm,
                "workers": eff_workers,
                "agent_timeout_seconds": min(900, wall_time_seconds or 2400),
            }
            if not is_single and not is_specialty:
                exec_override["topology"] = "agy-inspired"
            if model:
                exec_override["model_pool"] = [model]
            if reasoning_effort and reasoning_effort.strip():
                exec_override["reasoning_effort"] = reasoning_effort.strip().lower()
            resolved_suite = (suite or "").strip() or (
                "cybernetics-rs-classic" if "craftax" in workspace.lower() else Path(workspace).name
            )
            payload = {
                "schema_version": "synth.run.request.v2",
                "execution_mode": "live",
                "objectives": {"primary": "reward"},
                "limits": {"cost_usd_max": cap_amount, **_TUI_RUN_LIMITS, **({"wall_time_seconds_max": wall_time_seconds} if wall_time_seconds else {})},
                "affordances": {
                    "target": {
                        "kind": "harbor",
                        "suite": resolved_suite,
                        "workspace": str(workspace),
                        "provider": sandbox_backend,
                    },
                    "compute": {
                        "sandbox_backends": [sandbox_backend],
                    },
                },
                "execution_override": exec_override,
            }
            if message.strip():
                payload["preferences"] = {
                    "guidance": [{"id": "g1", "text": message.strip()}]
                }
        else:
            limits: dict[str, Any] = {
                "maximum_charge": {"currency": "USD", "amount": cap_amount},
                **_TUI_RUN_LIMITS,
            }
            if workers is not None and workers >= 1:
                limits["parallel_workers"] = workers
            if wall_time_seconds is not None:
                limits["wall_time_seconds"] = wall_time_seconds
            payload = {
                "message": message.strip() or f"Run {profile}",
                "profile": profile,
                "limits": limits,
            }
            if model:
                payload["model"] = model
        doc = self._post_launch_request(
            endpoint,
            http_client,
            "/v1/runs",
            payload,
            idempotency_key=idempotency_key,
            on_response=lambda resp: self._record_server_version(endpoint.url, resp),
        )
        return _parse_snapshot_summary(doc, origin=endpoint.origin)

    @staticmethod
    def _cloud_launch_payload(
        profile: str, message: str, *, workers: int | None, cap_usd: float,
        model: str | None, wall_time_seconds: int | None,
        input_files: list[dict[str, str]] | None, research_task: str | None,
        objective_metric: Mapping[str, str] | None = None,
        harbor_context: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        cap_amount = f"{cap_usd:.2f}"
        if not math.isfinite(cap_usd) or float(cap_amount) <= 0:
            raise ValueError("cap_usd must represent a positive USD amount")
        limits: dict[str, Any] = {"maximum_charge": {"currency": "USD", "amount": cap_amount}}
        if workers is not None and workers >= 1:
            limits["parallel_workers"] = workers
        if wall_time_seconds is not None:
            if type(wall_time_seconds) is not int or wall_time_seconds < 1:
                raise ValueError("wall_time_seconds must be a positive integer")
            limits["wall_time_seconds"] = wall_time_seconds
        payload: dict[str, Any] = {"profile": profile, "message": message.strip() or f"Run {profile}", "limits": limits}
        if model:
            payload["model"] = model
        inputs: dict[str, Any] = {}
        if input_files is not None:
            if not isinstance(input_files, list) or len(input_files) > 10000:
                raise ValueError("Cloud inputs must be a list of at most 10000 file references")
            files = []
            required = {"file_id", "revision_id", "digest_sha256"}
            for ref in input_files:
                if (
                    not isinstance(ref, Mapping) or set(ref) != required
                    or any(not isinstance(value, str) or not value.strip() for value in ref.values())
                    or not re.fullmatch(r"[0-9a-f]{64}", ref["digest_sha256"])
                ):
                    raise ValueError("Cloud file references require file_id, revision_id, and a lowercase SHA-256 digest")
                files.append(dict(ref))
            inputs["files"] = files
        if harbor_context is not None:
            inputs["harbor_context"] = validate_harbor_context(harbor_context)
        if inputs:
            payload["inputs"] = inputs
        if research_task is not None:
            if not isinstance(research_task, str) or not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,127}", research_task):
                raise ValueError("research_task must be a published Cloud task identifier")
            payload["research_task"] = research_task
        if objective_metric is not None:
            if not isinstance(objective_metric, Mapping) or set(objective_metric) != {"name", "direction", "target"}:
                raise ValueError("Cloud objective metric requires name, direction, and target")
            name = objective_metric["name"]
            direction = objective_metric["direction"]
            target = objective_metric["target"]
            if not isinstance(name, str) or not name.strip() or "\x00" in name or len(name.encode("utf-8")) > 128:
                raise ValueError("Cloud objective metric name must contain 1 to 128 UTF-8 bytes")
            if direction not in ("minimize", "maximize"):
                raise ValueError("Cloud objective metric direction must be minimize or maximize")
            if not isinstance(target, str) or not re.fullmatch(r"-?[0-9]{1,18}(?:\.[0-9]{1,18})?", target):
                raise ValueError("Cloud objective metric target must be a plain decimal string")
            payload["guidance"] = [{
                "id": "primary-rollout-score", "kind": "outcome", "priority": "must",
                "text": f"Reach the target for {name} using recorded rollout scores.",
                "metric": {"name": name, "direction": direction, "target": target, "source": "rollout_score"},
            }]
        return payload

    def get_cloud_launch_choices(
        self,
        *,
        cap_usd: float | None = 5.0,
        workers: int | None = None,
    ) -> dict[str, Any]:
        """GET /v1/launch-choices on the active Synth Cloud backend."""
        if self._cloud is None:
            raise HillclimbError("No cloud synth-v1 endpoint configured")
        if not self._cloud.auth_token:
            raise HillclimbError(f"Cloud API key missing ({self._cloud_auth_env})")
        params: dict[str, Any] = {}
        if cap_usd is not None:
            params["maximum_charge"] = f"{cap_usd:.2f}"
        if workers is not None and workers >= 1:
            params["parallel_workers"] = int(workers)
        owns = self._cloud_http is None
        client = (
            self._cloud_http
            if self._cloud_http is not None
            else httpx.Client(
                base_url=self._cloud.url.rstrip("/"),
                headers=self._cloud.headers(),
                timeout=self._cloud.timeout_seconds,
            )
        )
        try:
            resp = client.get("/v1/launch-choices", params=params)
            self._record_server_version(self._cloud.url, resp)
            if resp.status_code != 200:
                raise HillclimbError(f"GET /v1/launch-choices failed ({resp.status_code}): {resp.text[:240]}")
            doc = resp.json()
            if not isinstance(doc, Mapping) or not isinstance(doc.get("menu_revision"), str):
                raise HillclimbError("GET /v1/launch-choices returned an invalid menu document")
            return dict(doc)
        except httpx.HTTPError as exc:
            raise HillclimbError(f"GET /v1/launch-choices failed: {exc}") from exc
        finally:
            if owns:
                client.close()

    def summarize_cloud_launch_choices(self) -> dict[str, Any]:
        """Return concise inference-profile availability from GET /v1/launch-choices, or {} if unsupported."""
        try:
            choices = self.get_cloud_launch_choices(cap_usd=5.0, workers=1)
        except (HillclimbError, ValueError, OSError):
            return {}
        admitted = [
            str(item["profile_id"])
            for item in choices.get("inference_profiles", [])
            if isinstance(item, Mapping) and item.get("profile_id")
        ]
        default_profile: str | None = None
        for role in choices.get("roles", []):
            if isinstance(role, Mapping) and role.get("default_inference_profile"):
                default_profile = str(role["default_inference_profile"])
                break
        return {
            "admitted_inference_profiles": admitted,
            "default_inference_profile": default_profile,
            "default_inference_admitted": (default_profile in admitted) if default_profile else None,
        }

    def _apply_cloud_inference_profile(
        self,
        payload: dict[str, Any],
        *,
        inference_profile: str,
        cap_usd: float,
        workers: int | None,
    ) -> None:
        choices = self.get_cloud_launch_choices(cap_usd=cap_usd, workers=workers)
        admitted = [
            str(item.get("profile_id"))
            for item in choices.get("inference_profiles", [])
            if isinstance(item, Mapping) and item.get("profile_id")
        ]
        if inference_profile not in admitted:
            admitted_str = ", ".join(admitted) if admitted else "none"
            raise HillclimbError(
                f"Inference profile {inference_profile!r} is not executable on the active Cloud backend "
                f"(admitted: {admitted_str})"
            )
        roles = [
            str(item.get("actor_id"))
            for item in choices.get("roles", [])
            if isinstance(item, Mapping) and item.get("actor_id")
        ]
        if not roles:
            raise HillclimbError("GET /v1/launch-choices returned no declared roles")
        payload["launch_menu_revision"] = choices["menu_revision"]
        payload["role_assignments"] = {
            actor_id: {"inference_profile": inference_profile}
            for actor_id in roles
        }

    def preflight_cloud_run(
        self, *, profile: str, message: str, workers: int | None = None,
        cap_usd: float = 5.0, model: str | None = None, inference_profile: str | None = None,
        wall_time_seconds: int | None = None,
        input_files: list[dict[str, str]] | None = None,
        harbor_context: Mapping[str, Any] | None = None,
        research_task: str | None = None,
        objective_metric: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        """Dry-run the exact Cloud launch payload and return the admission report."""
        if self._cloud is None:
            raise HillclimbError("No cloud synth-v1 endpoint configured")
        if not self._cloud.auth_token:
            raise HillclimbError(f"Cloud API key missing ({self._cloud_auth_env})")
        payload = self._cloud_launch_payload(
            profile, message, workers=workers, cap_usd=cap_usd, model=model,
            wall_time_seconds=wall_time_seconds, input_files=input_files,
            harbor_context=harbor_context, research_task=research_task,
            objective_metric=objective_metric,
        )
        if inference_profile is not None and inference_profile.strip():
            self._apply_cloud_inference_profile(
                payload,
                inference_profile=inference_profile.strip(),
                cap_usd=cap_usd,
                workers=workers,
            )
        report = self._post_launch_request(
            self._cloud,
            self._cloud_http,
            "/v1/runs/preflight",
            payload,
            on_response=lambda resp: self._record_server_version(self._cloud.url, resp),
        )
        if (
            report.get("schema_version") != "synth.run-preflight.v1"
            or type(report.get("admissible")) is not bool
            or not isinstance(report.get("refusals"), list)
        ):
            raise HillclimbError("Cloud preflight returned an invalid admission report")
        return report

    @staticmethod
    def _post_launch_request(
        endpoint: SynthV1Endpoint,
        http_client: httpx.Client | None,
        path: str,
        payload: dict[str, Any],
        *,
        idempotency_key: Optional[str] = None,
        on_response: Optional[Callable[[httpx.Response], Any]] = None,
    ) -> dict[str, Any]:
        owns = http_client is None
        client = (
            http_client
            if http_client is not None
            else httpx.Client(
                base_url=endpoint.url.rstrip("/"),
                headers=endpoint.headers(),
                timeout=endpoint.timeout_seconds,
            )
        )
        idem = (
            idempotency_key.strip()
            if isinstance(idempotency_key, str) and idempotency_key.strip()
            else str(uuid.uuid4())
        )
        try:
            resp = client.post(
                path,
                json=payload,
                headers={"Idempotency-Key": idem} if path == "/v1/runs" else None,
            )
            if on_response is not None:
                on_response(resp)
            if resp.status_code not in {200, 201, 202}:
                detail = resp.text[:240]
                try:
                    err = resp.json()
                    if isinstance(err, Mapping):
                        parts = [
                            str(err[k]).strip()
                            for k in ("code", "cause", "detail")
                            if err.get(k)
                        ]
                        for label in ("stage", "outcome"):
                            if isinstance(value := err.get(label), str) and value.strip():
                                parts.append(f"{label}={value.strip()[:80]}")
                        if err.get("retryable") is False:
                            parts.append("retryable=false")
                        if parts:
                            detail = " · ".join(dict.fromkeys(parts))
                except ValueError:
                    pass
                raise HillclimbError(f"POST {path} failed ({resp.status_code}): {detail}")
            doc = resp.json()
            if not isinstance(doc, dict):
                raise HillclimbError(f"POST {path} returned non-object payload")
            return doc
        except httpx.HTTPError as exc:
            raise HillclimbError(f"POST {path} failed: {exc}") from exc
        finally:
            if owns:
                client.close()
