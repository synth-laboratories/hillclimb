"""HTTP/SSE request and response helpers for `SynthV1RunSource`."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Mapping
from dataclasses import replace
from typing import Any, Optional

import httpx

from .client import HillclimbError
from .direct_sandboxes import DirectSandboxDirectory
from .gateway_observation import _is_missing_route_404
from .private_services import PrivateServiceDirectory
from .scorer_readiness import ScorerReadinessDirectory
from .synth_v1_streams import (
    _parse_event_item,
    extract_private_services_from_bundle,
)
from .trial_comparisons import TrialComparisonDirectory
from .tui_model import (
    MAX_OUTPUT_PREVIEW_BYTES,
    CommandReceipt,
    EventEntry,
    OutputArtifact,
    RunObservation,
    RunOrigin,
    optional_finite_float,
)
from .tui_synth_v1_fleet import SynthV1Endpoint

__all__ = [
    "get_run_logs_request",
    "read_run_output_http",
    "reconcile_resource_page_observation",
    "send_run_command_request",
    "stream_run_events_sse",
]


def get_run_logs_request(
    http: httpx.Client,
    run_id: str,
    params: Mapping[str, Any],
    *,
    origin: RunOrigin,
    streams_only: bool = False,
    is_route_unsupported: Optional[Callable[[str], bool]] = None,
    mark_route_unsupported: Optional[Callable[[str], Any]] = None,
    mark_route_supported: Optional[Callable[[str], Any]] = None,
    on_response: Optional[Callable[[httpx.Response], Any]] = None,
) -> dict[str, Any]:
    """GET `/v1/runs/{id}/logs` (or `/logs/streams`) and return the `hillclimb.run-log.v1` doc."""
    fallback_tools = ["inspect_run", "list_outputs"]
    route_reason = "This gateway does not expose the run log API."
    if origin is RunOrigin.CLOUD_SWARMS:
        route_reason += " Use Cloud run problems, events, tasks, and outputs for diagnostics."
    else:
        fallback_tools.insert(1, "read_research_log")
    route_unavailable = {
        "available": False,
        "run_id": run_id,
        "code": "run_log_api_unavailable",
        "reason": route_reason,
        "fallback_tools": fallback_tools,
    }
    if is_route_unsupported is not None and is_route_unsupported("logs"):
        return route_unavailable
    path = f"/v1/runs/{run_id}/logs" + ("/streams" if streams_only else "")
    query = {k: v for k, v in params.items() if v is not None}
    try:
        resp = http.get(path, params=query)
    except httpx.HTTPError as exc:
        raise HillclimbError(f"GET {path}: {exc}") from exc
    if on_response is not None:
        on_response(resp)
    data: Any = None
    if resp.status_code in {200, 404}:
        try:
            data = resp.json()
        except ValueError:
            data = None
    if resp.status_code == 404:
        raw_code = ""
        detail = ""
        if isinstance(data, Mapping):
            err_obj = data.get("error") if isinstance(data.get("error"), Mapping) else {}
            raw_type = str(
                data.get("code")
                or data.get("error_code")
                or err_obj.get("code")
                or err_obj.get("error_code")
                or data.get("type")
                or ""
            )
            raw_code = raw_type.rsplit(":", 1)[-1].rsplit("/", 1)[-1].strip().lower().replace("-", "_")
            detail = str(
                data.get("detail")
                or data.get("message")
                or err_obj.get("detail")
                or err_obj.get("message")
                or ""
            ).strip()
            if raw_code == "run_logs_unavailable":
                return {
                    "available": False,
                    "run_id": run_id,
                    "code": raw_code,
                    "reason": "This run has no retained searchable logs.",
                    "fallback_tools": fallback_tools,
                }
        if _is_missing_route_404(resp):
            if raw_code == "route_not_found" and mark_route_unsupported is not None:
                mark_route_unsupported("logs")
            return route_unavailable
        if isinstance(data, Mapping):
            raise HillclimbError(
                f"GET {path} returned 404 ({raw_code or 'unknown'}): {detail or 'Run logs not found'}"
            )
        raise HillclimbError(f"GET {path} returned a non-object HTTP 404 payload")
    if resp.status_code != 200:
        detail = resp.text[:300]
        try:
            err_body = resp.json()
        except ValueError:
            err_body = None
        if isinstance(err_body, Mapping):
            err_code = str(err_body.get("code") or err_body.get("error_code") or "").strip()
            err_detail = str(err_body.get("detail") or err_body.get("message") or "").strip()
            if err_code and err_detail:
                detail = f"{err_code}: {err_detail}"
            elif err_detail or err_code:
                detail = err_detail or err_code
        raise HillclimbError(f"GET {path} failed with HTTP {resp.status_code}: {detail}")
    if not isinstance(data, dict):
        raise HillclimbError(f"GET {path} returned a non-object payload")
    if mark_route_supported is not None:
        mark_route_supported("logs")
    return data


def reconcile_resource_page_observation(
    current: RunObservation,
    resource_kind: str,
    data: Optional[dict[str, Any]],
    status: str,
) -> RunObservation:
    """Reconcile one paginated resource response into `current` without changing `event_seq`."""
    from .tui.resource_stream_reducer import reconcile_one_directory

    norm = {
        "sandboxes": "sandboxes",
        "direct_sandboxes": "sandboxes",
        "services": "private_services",
        "private_services": "private_services",
        "scorer_readiness": "scorer_readiness",
        "trial_comparisons": "trial_comparisons",
    }[resource_kind]
    statuses = {norm: status}
    if norm == "sandboxes":
        parsed_sandboxes = DirectSandboxDirectory.from_sandboxes(
            data,
            read_status=status,
        )
        parsed_services = extract_private_services_from_bundle(
            {"sandboxes": data} if data is not None else {},
            statuses=statuses,
        )
        return replace(
            current,
            direct_sandboxes=reconcile_one_directory(
                current.direct_sandboxes,
                parsed_sandboxes,
                terminal_only=False,
                unfenced_poll=True,
            ),
            private_services=reconcile_one_directory(
                current.private_services,
                parsed_services,
                terminal_only=False,
                unfenced_poll=True,
            ),
        )
    if norm == "private_services":
        parsed = PrivateServiceDirectory.from_bundle(data, read_status=status)
        return replace(
            current,
            private_services=reconcile_one_directory(
                current.private_services,
                parsed,
                terminal_only=False,
                unfenced_poll=True,
            ),
        )
    if norm == "scorer_readiness":
        parsed_scorer = ScorerReadinessDirectory.from_bundle(data, read_status=status)
        return replace(
            current,
            scorer_readiness=reconcile_one_directory(
                current.scorer_readiness,
                parsed_scorer,
                terminal_only=False,
                unfenced_poll=True,
            ),
        )
    parsed_trials = TrialComparisonDirectory.from_bundle(data, read_status=status)
    return replace(
        current,
        trial_comparisons=reconcile_one_directory(
            current.trial_comparisons,
            parsed_trials,
            terminal_only=False,
            unfenced_poll=True,
        ),
    )


def send_run_command_request(
    http: httpx.Client,
    run_id: str,
    line: str,
    *,
    mutation_headers: Mapping[str, str],
    get_limits_revision: Callable[[], int],
    on_response: Optional[Callable[[httpx.Response], Any]] = None,
) -> CommandReceipt:
    """POST one operator slash command or guidance message to a synth-v1 run."""
    cleaned = line.strip()
    if not cleaned:
        raise ValueError("empty command")
    idem = dict(mutation_headers)
    if cleaned.startswith("/"):
        name, _, arg_text = cleaned[1:].partition(" ")
        cmd = name.strip().lower()
        try:
            if cmd in {"pause", "resume", "cancel"}:
                resp = http.post(f"/v1/runs/{run_id}/{cmd}", headers=idem)
            elif cmd == "cap":
                amount = optional_finite_float(arg_text.strip(), field_name="cap")
                if amount is None or amount <= 0:
                    raise ValueError("usage: /cap <usd>")
                expected_rev = get_limits_revision()
                resp = http.post(
                    f"/v1/runs/{run_id}/limits",
                    headers=idem,
                    json={
                        "expected_revision": expected_rev,
                        "limits": {
                            "maximum_charge": {"amount": f"{amount:.2f}", "currency": "USD"}
                        },
                    },
                )
            elif cmd == "steer":
                text = arg_text.strip()
                if not text:
                    raise ValueError("usage: /steer <instruction>")
                resp = http.post(
                    f"/v1/runs/{run_id}/messages",
                    headers=idem,
                    json={"kind": "directive", "text": text},
                )
            else:
                raise ValueError(f"unsupported synth-v1 command: /{cmd}")
        except httpx.TimeoutException:
            return CommandReceipt(
                op_id="",
                command=cmd,
                status="in_doubt",
                reason=f"upstream_timeout:synth_v1:{cmd}",
                in_doubt=True,
            )
        except httpx.HTTPError as exc:
            raise HillclimbError(f"POST /{cmd}: {exc}") from exc
    else:
        cmd = "message"
        try:
            resp = http.post(
                f"/v1/runs/{run_id}/messages",
                headers=idem,
                json={"kind": "guidance", "text": cleaned},
            )
        except httpx.TimeoutException:
            return CommandReceipt(
                op_id="",
                command="message",
                status="in_doubt",
                reason="upstream_timeout:synth_v1:message",
                in_doubt=True,
            )
        except httpx.HTTPError as exc:
            raise HillclimbError(f"POST /messages: {exc}") from exc

    if on_response is not None:
        on_response(resp)
    if resp.status_code >= 400:
        raise HillclimbError(f"{cmd} failed with HTTP {resp.status_code}: {resp.text[:200]}")
    body = resp.json() if resp.content else {}
    op_id = ""
    status = "applied"
    reason: Optional[str] = None
    if isinstance(body, Mapping):
        op_id = str(body.get("operation_id") or body.get("message_id") or "")
        raw_state = body.get("state")
        if isinstance(body.get("status"), str) and body["status"].strip():
            status = body["status"].strip()
        elif isinstance(raw_state, str) and raw_state.strip():
            status = raw_state.strip()
        elif isinstance(raw_state, Mapping):
            status = str(raw_state.get("kind") or raw_state.get("status") or "applied")
        if isinstance(body.get("reason"), str) and body["reason"].strip():
            reason = body["reason"].strip()
    return CommandReceipt(op_id=op_id, command=cmd, status=status, reason=reason, in_doubt=False)


def stream_run_events_sse(
    http: httpx.Client,
    endpoint: SynthV1Endpoint,
    run_id: str,
    *,
    last_event_id: Optional[str] = None,
    max_events: Optional[int] = None,
    timeout_seconds: float = 10.0,
    on_response: Optional[Callable[[httpx.Response], Any]] = None,
) -> Iterator[EventEntry]:
    """Stream live synth-v1 SSE `event` and `milestone` frames over `/v1/runs/{id}/events`."""
    headers = dict(endpoint.headers())
    headers["Accept"] = "text/event-stream"
    if last_event_id is not None and last_event_id.strip():
        headers["Last-Event-ID"] = last_event_id.strip()
    yielded = 0
    event_type = "event"
    data_lines: list[str] = []
    with http.stream(
        "GET",
        f"/v1/runs/{run_id}/events",
        headers=headers,
        timeout=timeout_seconds,
    ) as resp:
        if on_response is not None:
            on_response(resp)
        if resp.status_code != 200:
            raise HillclimbError(
                f"GET /v1/runs/{run_id}/events SSE failed with HTTP {resp.status_code}"
            )
        content_type = resp.headers.get("content-type", "")
        media_type = content_type.split(";", 1)[0].strip().lower()
        if media_type != "text/event-stream":
            raise HillclimbError(
                f"GET /v1/runs/{run_id}/events SSE returned non-event-stream Content-Type: {content_type!r}"
            )
        for raw_line in resp.iter_lines():
            line = raw_line.rstrip("\r")
            if not line:
                if data_lines:
                    raw_data = "\n".join(data_lines)
                    data_lines.clear()
                    if event_type.lower() == "state":
                        event_type = "event"
                        continue
                    try:
                        parsed = json.loads(raw_data)
                    except ValueError:
                        event_type = "event"
                        continue
                    if isinstance(parsed, Mapping):
                        yielded += 1
                        yield _parse_event_item(parsed, fallback_seq=yielded)
                        if max_events is not None and yielded >= max_events:
                            return
                        if event_type == "milestone" and parsed.get("final") is True:
                            return
                event_type = "event"
                continue
            if line.startswith(":"):
                continue
            if line.startswith("event:"):
                event_type = line[6:].strip() or "event"
            elif line.startswith("data:"):
                data_lines.append(line[5:].lstrip())


def read_run_output_http(
    http: httpx.Client,
    run_id: str,
    output_pins: dict[str, tuple[str, str]],
    get_optional_json: Callable[[str], Optional[dict[str, Any]]],
    artifact: OutputArtifact,
    *,
    max_bytes: int = MAX_OUTPUT_PREVIEW_BYTES,
    on_response: Optional[Callable[[httpx.Response], Any]] = None,
) -> str:
    """Download an output artifact preview over HTTP with revision/digest pinning."""
    pins = output_pins.get(artifact.path_or_id)
    if pins is None and artifact.path_or_id:
        meta = get_optional_json(f"/v1/runs/{run_id}/outputs/{artifact.path_or_id}")
        if isinstance(meta, Mapping) and isinstance(meta.get("reference"), Mapping):
            ref = meta["reference"]
            rev = str(ref.get("revision_id") or "")
            digest = str(ref.get("digest_sha256") or "")
            if rev and digest:
                pins = (rev, digest)
                output_pins[artifact.path_or_id] = pins
    params = {"revision_id": pins[0], "digest_sha256": pins[1]} if pins is not None else None
    try:
        with http.stream(
            "GET",
            f"/v1/runs/{run_id}/outputs/{artifact.path_or_id}/content",
            params=params,
        ) as resp:
            if on_response is not None:
                on_response(resp)
            if resp.status_code != 200:
                raise HillclimbError(
                    f"GET output {artifact.name} failed with HTTP {resp.status_code}"
                )
            content = bytearray()
            for chunk in resp.iter_bytes(chunk_size=16384):
                content.extend(chunk[: max_bytes - len(content)])
                if len(content) >= max_bytes:
                    break
    except httpx.HTTPError as exc:
        raise HillclimbError(f"GET output {artifact.name}: {exc}") from exc
    return content.decode("utf-8", errors="replace")
