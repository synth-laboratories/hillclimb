"""Read the Swarms gateway's authoritative run documents over operator MCP."""

from __future__ import annotations

from collections.abc import Mapping
import math
import re
import time
from urllib.parse import urlsplit

import httpx

from ..client import HillclimbError
from ..request import RUN_REQUEST_SCHEMA_V2
from ..typed_errors import ErrorCode
from ..run_results import ATTEMPTS_AFTER_ERROR, RESULTS_SCHEMA, is_attempt_cursor
from ..gateway_observation import (
    EndpointRateLimitBackoff,
    ObservationRateLimit,
    fetch_polled_run_observation,
    recover_terminal_observation,
)
from .capabilities import McpToolName
from .evidence import EvidenceRefusal, EvidenceRefusalCode
from .wire_ids import decode_wire_run_id, encode_wire_run_id

SNAPSHOT_TOOL = "run_snapshot"
OUTPUTS_TOOL = "run_outputs"
OUTPUT_TOOL = "run_output"
_MAX_OUTPUT_BYTES = 262144
_READ_ROUTES = {
    McpToolName.GET.value: "",
    McpToolName.EVENTS.value: "/events",
    McpToolName.RESULT.value: "/result",
    SNAPSHOT_TOOL: "/snapshot",
    OUTPUTS_TOOL: "/outputs",
    OUTPUT_TOOL: "/outputs",
}


LAUNCH_IN_DOUBT_NEXT_ACTION = "Retry the same request with the same idempotency key; the gateway replays the run if it was created."


def launch_in_doubt(
    idempotency_key: str | None, cause: str, *, problem: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """The typed error for a launch whose outcome is unknown: retrying with the same key is safe."""
    error: dict[str, object] = {
        "code": ErrorCode.IN_DOUBT.value,
        "message": "Gateway launch outcome is unknown; the run may exist.",
        "cause": cause,
        "next_action": LAUNCH_IN_DOUBT_NEXT_ACTION,
        "idempotency_key": idempotency_key,
    }
    if problem:
        error["problem"] = dict(problem)
    return {"error": error}


class GatewayReader:
    def __init__(
        self, url: str, headers: Mapping[str, str], *, transport: httpx.BaseTransport | None = None,
        allow_launch: bool = False,
    ) -> None:
        self._allow_launch = allow_launch
        self._url = url
        self._transport = transport
        self._headers = dict(headers)
        self._polls_observations = False
        self._observation_retry_at = 0.0
        self._unsupported_routes: set[str] = set()
        self._rate_limit_backoff = EndpointRateLimitBackoff()

    def _client(self) -> httpx.Client:
        # The transport is passed only when injected, so the default stays httpx's own.
        extra = {"transport": self._transport} if self._transport is not None else {}
        return httpx.Client(base_url=self._url, headers=self._headers, timeout=10.0, trust_env=False, **extra)

    def definitions(self, operator_tools: list[dict[str, object]]) -> list[dict[str, object]]:
        names = {*_READ_ROUTES, McpToolName.LIST.value} - {SNAPSHOT_TOOL, OUTPUTS_TOOL, OUTPUT_TOOL}
        tools = []
        for tool in operator_tools:
            if tool["name"] not in names:
                continue
            schema = tool["inputSchema"]
            assert isinstance(schema, dict)
            properties = {key: value for key, value in schema["properties"].items()
                          if key not in {"directory", "include_champion_while_running"}}
            schema = {**schema, "properties": properties}
            if "run_id" in properties:
                schema["required"] = ["run_id"]
            if tool["name"] == McpToolName.EVENTS.value:
                properties["limit"] = {**properties["limit"], "maximum": 200}
            tools.append({**tool, "inputSchema": schema})
        tools.append({
            "name": SNAPSHOT_TOOL,
            "description": "Read a sequence-fenced gateway snapshot when available. Older gateways return a polled observation with explicit resource availability and no snapshot cursor.",
            "inputSchema": {
                "type": "object",
                "properties": {"run_id": {"type": "string"}},
                "required": ["run_id"],
                "additionalProperties": False,
            },
        })
        for name, description, properties, required in (
            (OUTPUTS_TOOL, "List downloadable run outputs, including archived public checkpoints.",
             {"limit": {"type": "integer", "minimum": 1, "maximum": 100}, "cursor": {"type": "string"}}, ["run_id"]),
            (OUTPUT_TOOL, "Read a bounded text or JSON artifact using its stored revision and digest.",
             {"output_id": {"type": "string"}, "max_bytes": {"type": "integer", "minimum": 1, "maximum": _MAX_OUTPUT_BYTES}},
             ["run_id", "output_id"]),
        ):
            tools.append({
                "name": name, "description": description,
                "inputSchema": {
                    "type": "object", "properties": {"run_id": {"type": "string"}, **properties},
                    "required": required, "additionalProperties": False,
                },
            })
        if self._allow_launch:
            tools.append({
                "name": McpToolName.LAUNCH.value,
                "description": "Submit a RunRequest v2 to this gateway with a durable idempotency key.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "request": {"type": "object"},
                        "idempotency_key": {"type": "string", "minLength": 1, "maxLength": 128},
                        "dry_run": {"type": "boolean"},
                    },
                    "required": ["request", "idempotency_key"],
                    "additionalProperties": False,
                },
            })
        return tools

    def launch(
        self, request: Mapping[str, object], idempotency_key: str | None, *, dry_run: bool = False,
    ) -> dict[str, object]:
        """Submit a launch; an uncertain outcome returns a typed ``in_doubt`` error naming the key."""
        if not self._allow_launch:
            raise ValueError("Gateway launch requires explicit operator write access")
        endpoint = urlsplit(self._url)
        if endpoint.scheme != "https" and endpoint.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("Remote gateway launch requires HTTPS")
        if request.get("schema_version") != RUN_REQUEST_SCHEMA_V2:
            raise ValueError(f"Gateway launch requires a {RUN_REQUEST_SCHEMA_V2} request")
        if idempotency_key is None and not dry_run:
            raise ValueError("Gateway launch requires an idempotency_key")
        if idempotency_key is not None and not re.fullmatch(r"[!-~]{1,128}", idempotency_key):
            raise ValueError("idempotency_key must contain 1 to 128 visible ASCII characters")
        path = "/v1/runs/preflight" if dry_run else "/v1/runs"
        headers = {} if idempotency_key is None else {"Idempotency-Key": idempotency_key}
        try:
            with self._client() as client:
                response = client.post(path, json=dict(request), headers=headers)
        except httpx.RequestError as error:
            return launch_in_doubt(idempotency_key, f"no response from {path}: {error}")
        try:
            payload = response.json()
        except ValueError:
            return launch_in_doubt(idempotency_key, f"HTTP {response.status_code} body is not JSON")
        if response.status_code != (200 if dry_run else 201):
            problem = payload if isinstance(payload, dict) else {}
            uncertain = response.status_code >= 500 or problem.get("outcome") == "in_doubt"
            if uncertain:
                return launch_in_doubt(idempotency_key, f"HTTP {response.status_code}", problem=problem)
            if isinstance(problem.get("code"), str):
                return {"error": problem}
            raise HillclimbError(f"Gateway launch returned HTTP {response.status_code} without a typed problem")
        if not isinstance(payload, dict):
            return launch_in_doubt(idempotency_key, "response is not a JSON object")
        if not dry_run:
            run_id = payload.get("run_id")
            try:
                valid = isinstance(run_id, str) and encode_wire_run_id(decode_wire_run_id(run_id)) == run_id
            except ValueError:
                valid = False
            if not valid:
                return launch_in_doubt(idempotency_key, "response names no public run ID")
        return payload

    def call(self, name: str, arguments: Mapping[str, object]) -> dict[str, object]:
        if name == McpToolName.LAUNCH.value:
            if set(arguments) - {"request", "idempotency_key", "dry_run"}:
                raise ValueError("Unsupported gateway launch argument")
            request = arguments.get("request")
            key = arguments.get("idempotency_key")
            dry_run = arguments.get("dry_run", False)
            if (not isinstance(request, Mapping) or not (isinstance(key, str) or (key is None and dry_run is True))
                    or type(dry_run) is not bool):
                raise ValueError("Gateway launch requires request, idempotency_key, and optional boolean dry_run")
            return self.launch(request, key, dry_run=dry_run)
        params: dict[str, str | int] = {}
        if name == McpToolName.LIST.value:
            path = "/v1/runs"
            allowed = {"limit", "state"}
            state = arguments.get("state")
            if state is not None:
                if not isinstance(state, str):
                    raise ValueError("state must be a string")
                params["state"] = state
        elif name in _READ_ROUTES:
            allowed = {"run_id"}
            raw_id = arguments.get("run_id")
            if not isinstance(raw_id, str):
                raise ValueError("run_id is required for gateway reads")
            run_id = encode_wire_run_id(decode_wire_run_id(raw_id))
            path = f"/v1/runs/{run_id}{_READ_ROUTES[name]}"
            if name == McpToolName.RESULT.value and "projection" in arguments:
                allowed.add("projection")
                if arguments["projection"] != RESULTS_SCHEMA:
                    raise ValueError("Unknown run_result projection")
                params["projection"] = RESULTS_SCHEMA
                if "attempts_after" in arguments:
                    allowed.add("attempts_after")
                    after = arguments["attempts_after"]
                    if not is_attempt_cursor(after):
                        raise ValueError(ATTEMPTS_AFTER_ERROR)
                    params["attempts_after"] = after
            if name == OUTPUT_TOOL:
                return self._read_output(path, arguments, run_id=run_id)
            if name == McpToolName.EVENTS.value:
                allowed.update(("after_seq", "cursor", "limit"))
                cursor = arguments.get("cursor")
                if cursor is None:
                    after_seq = arguments.get("after_seq", 0)
                    if type(after_seq) is not int or after_seq < 0:
                        raise ValueError("after_seq must be a non-negative integer")
                    cursor = str(after_seq) if after_seq else None
                if cursor is not None:
                    if not isinstance(cursor, str) or not cursor:
                        raise ValueError("cursor must be a non-empty string")
                    params["cursor"] = cursor
            elif name == OUTPUTS_TOOL:
                allowed.update(("cursor", "limit"))
                cursor = arguments.get("cursor")
                if cursor is not None:
                    if not isinstance(cursor, str) or not cursor:
                        raise ValueError("cursor must be a non-empty string")
                    params["cursor"] = cursor
        else:
            raise ValueError(f"Unknown gateway observation tool: {name}")

        unknown = set(arguments) - allowed
        if unknown:
            raise ValueError(f"Unsupported arguments for {name}: {', '.join(sorted(unknown))}")
        if "limit" in allowed:
            limit = arguments.get("limit", 20)
            maximum = 200 if name == McpToolName.EVENTS.value else 100
            if type(limit) is not int or not 1 <= limit <= maximum:
                raise ValueError(f"limit must be an integer between 1 and {maximum}")
            params["limit"] = limit
        if name == SNAPSHOT_TOOL:
            retry_after = max(
                self._observation_retry_at - time.monotonic(),
                self._rate_limit_backoff.remaining_seconds(),
            )
            if retry_after > 0:
                raise HillclimbError(f"Gateway observation rate limited. Retry after {math.ceil(retry_after)}s.")
        try:
            with self._client() as client:
                if name == SNAPSHOT_TOOL and self._polls_observations:
                    return fetch_polled_run_observation(
                        client,
                        run_id,
                        unsupported_routes=self._unsupported_routes,
                        rate_limit_backoff=self._rate_limit_backoff,
                    )
                response = client.get(path, params=params)
                if name == SNAPSHOT_TOOL and response.status_code == 429:
                    raise self._rate_limit_backoff.record_rate_limit(response)
                if name == SNAPSHOT_TOOL and response.status_code == 404:
                    bundle = fetch_polled_run_observation(
                        client,
                        run_id,
                        unsupported_routes=self._unsupported_routes,
                        rate_limit_backoff=self._rate_limit_backoff,
                    )
                    self._polls_observations = True
                    return bundle
                if name == SNAPSHOT_TOOL and (response.status_code == 408 or 500 <= response.status_code < 600):
                    if recovered := recover_terminal_observation(
                        client,
                        run_id,
                        rate_limit_backoff=self._rate_limit_backoff,
                    ):
                        return recovered
                if name == SNAPSHOT_TOOL and response.status_code == 200:
                    self._rate_limit_backoff.record_success()
        except ObservationRateLimit as exc:
            self._observation_retry_at = max(
                self._observation_retry_at,
                time.monotonic() + exc.retry_after_seconds,
            )
            raise
        except httpx.HTTPError as exc:
            raise HillclimbError(f"Gateway read failed for {path}: {exc}") from exc
        if params.get("projection") == RESULTS_SCHEMA and response.status_code in (200, 503):
            body = response.json()
            native_id = response.headers.get("Hillclimb-Producer-Run-Id")
            public_id = response.headers.get("Hillclimb-Run-Id")
            # Older gateways encoded the producer UUID in the wire ID.
            if native_id is None and public_id is None:
                native_id = str(decode_wire_run_id(run_id))
                public_id = run_id
            if (isinstance(body, dict) and body.get("schema_version") == RESULTS_SCHEMA
                    and public_id == run_id and native_id is not None and body.get("run_id") == native_id
                    and ("summary" if response.status_code == 200 else "error") in body):
                return body
            return {"schema_version": RESULTS_SCHEMA, "run_id": native_id or str(decode_wire_run_id(run_id)),
                    "error": {"code": "projection_unavailable",
                              "next_action": "Use a gateway that supports the native Hillclimb results projection."}}
        if response.status_code == 404 and name == McpToolName.GET.value:
            return {"error": {"code": ErrorCode.RUN_NOT_FOUND.value, "run_id": run_id,
                              "message": f"The gateway has no run {run_id}.",
                              "next_action": "Check the run ID with run_list on this gateway."}}
        if response.is_error:
            raise HillclimbError(f"Gateway returned HTTP {response.status_code} for {path}: {response.text[:500]}")
        payload = response.json()
        if not isinstance(payload, dict):
            raise HillclimbError(f"Gateway returned a non-object response for {path}")
        return payload

    def _read_output(self, path: str, arguments: Mapping[str, object], *, run_id: str) -> dict[str, object]:
        output_id = arguments.get("output_id")
        max_bytes = arguments.get("max_bytes", 65536)
        if set(arguments) - {"run_id", "output_id", "max_bytes"}:
            raise ValueError("Unsupported arguments for run_output")
        if not isinstance(output_id, str) or not re.fullmatch(r"out_[A-Za-z0-9_-]{22}", output_id):
            raise ValueError("A valid output_id is required")
        if type(max_bytes) is not int or not 1 <= max_bytes <= _MAX_OUTPUT_BYTES:
            raise ValueError(f"max_bytes must be an integer between 1 and {_MAX_OUTPUT_BYTES}")
        path = f"{path}/{output_id}"
        run_uuid = str(decode_wire_run_id(run_id))
        content = bytearray()
        try:
            with self._client() as client:
                response = client.get(path)
                if response.status_code == 404:
                    raise EvidenceRefusal(
                        EvidenceRefusalCode.OUTPUT_NOT_FOUND,
                        f"output {output_id} was not found for run {run_id}",
                        "List outputs for this run with run_outputs to inspect available IDs.",
                        run_id,
                    )
                response.raise_for_status()
                metadata = response.json()
                listed_run = metadata.get("run_id") if isinstance(metadata, dict) else None
                if isinstance(listed_run, str) and listed_run not in (run_id, run_uuid):
                    raise EvidenceRefusal(
                        EvidenceRefusalCode.CROSS_RUN_OUTPUT_REFUSED,
                        f"output {output_id} belongs to run {listed_run}, not {run_id}",
                        "Pass the run_id that owns this output_id.",
                        run_id,
                    )
                ref = metadata.get("reference") if isinstance(metadata, dict) else None
                if not isinstance(ref, dict) or any(
                    not isinstance(ref.get(key), str) or not ref[key] for key in ("revision_id", "digest_sha256")
                ):
                    raise EvidenceRefusal(
                        EvidenceRefusalCode.OUTPUT_UNAVAILABLE,
                        f"output {output_id} for run {run_id} has no revision and digest",
                        "Retry after the gateway finishes recording the output.",
                        run_id,
                    )
                media_type = str(ref.get("media_type") or "").split(";", 1)[0]
                if not media_type.startswith("text/") and media_type not in {"application/json", "application/x-ndjson"}:
                    raise EvidenceRefusal(
                        EvidenceRefusalCode.OUTPUT_UNAVAILABLE,
                        f"output {output_id} media type {media_type!r} is not supported for text preview",
                        "Download binary outputs outside text preview.",
                        run_id,
                    )
                params = {key: ref[key] for key in ("revision_id", "digest_sha256")}
                with client.stream("GET", f"{path}/content", params=params) as response:
                    if response.status_code == 404:
                        raise EvidenceRefusal(
                            EvidenceRefusalCode.OUTPUT_NOT_FOUND,
                            f"output {output_id} content was not found for run {run_id}",
                            "Re-list run outputs to fetch the current pinned revision.",
                            run_id,
                        )
                    response.raise_for_status()
                    for chunk in response.iter_bytes(chunk_size=16384):
                        content.extend(chunk[:max_bytes + 1 - len(content)])
                        if len(content) > max_bytes:
                            break
        except EvidenceRefusal:
            raise
        except (httpx.HTTPError, ValueError) as exc:
            raise EvidenceRefusal(
                EvidenceRefusalCode.OUTPUT_UNAVAILABLE,
                f"gateway read failed for {path}: {exc}",
                "Retry once the gateway recovers.",
                run_id,
            ) from exc
        return {
            "output": metadata,
            "content": content[:max_bytes].decode("utf-8", errors="replace"),
            "truncated": len(content) > max_bytes,
        }
