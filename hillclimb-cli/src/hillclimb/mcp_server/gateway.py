"""Read the Swarms gateway's authoritative run documents over operator MCP."""

from __future__ import annotations

from collections.abc import Mapping
import math
import re
import time

import httpx

from ..client import HillclimbError
from ..run_results import RESULTS_SCHEMA
from ..gateway_observation import (
    EndpointRateLimitBackoff,
    ObservationRateLimit,
    fetch_polled_run_observation,
    recover_terminal_observation,
)
from .capabilities import McpToolName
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


class GatewayReader:
    def __init__(
        self, url: str, headers: Mapping[str, str], *, transport: httpx.BaseTransport | None = None
    ) -> None:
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
        return tools

    def call(self, name: str, arguments: Mapping[str, object]) -> dict[str, object]:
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
            if name == OUTPUT_TOOL:
                return self._read_output(path, arguments)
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
            if (isinstance(body, dict) and body.get("schema_version") == RESULTS_SCHEMA
                    and body.get("run_id") == str(decode_wire_run_id(run_id))
                    and ("summary" if response.status_code == 200 else "error") in body):
                return body
            return {"schema_version": RESULTS_SCHEMA, "run_id": str(decode_wire_run_id(run_id)),
                    "error": {"code": "projection_unavailable",
                              "next_action": "Use a gateway that supports the native Hillclimb results projection."}}
        if response.is_error:
            raise HillclimbError(f"Gateway returned HTTP {response.status_code} for {path}: {response.text[:500]}")
        payload = response.json()
        if not isinstance(payload, dict):
            raise HillclimbError(f"Gateway returned a non-object response for {path}")
        return payload

    def _read_output(self, path: str, arguments: Mapping[str, object]) -> dict[str, object]:
        output_id = arguments.get("output_id")
        max_bytes = arguments.get("max_bytes", 65536)
        if set(arguments) - {"run_id", "output_id", "max_bytes"}:
            raise ValueError("Unsupported arguments for run_output")
        if not isinstance(output_id, str) or not re.fullmatch(r"out_[A-Za-z0-9_-]{22}", output_id):
            raise ValueError("A valid output_id is required")
        if type(max_bytes) is not int or not 1 <= max_bytes <= _MAX_OUTPUT_BYTES:
            raise ValueError(f"max_bytes must be an integer between 1 and {_MAX_OUTPUT_BYTES}")
        path = f"{path}/{output_id}"
        content = bytearray()
        try:
            with self._client() as client:
                response = client.get(path)
                response.raise_for_status()
                metadata = response.json()
                ref = metadata.get("reference") if isinstance(metadata, dict) else None
                if not isinstance(ref, dict) or any(
                    not isinstance(ref.get(key), str) or not ref[key] for key in ("revision_id", "digest_sha256")
                ):
                    raise HillclimbError("Gateway returned an output without its revision and digest")
                media_type = str(ref.get("media_type") or "").split(";", 1)[0]
                if not media_type.startswith("text/") and media_type not in {"application/json", "application/x-ndjson"}:
                    raise HillclimbError("Only text and JSON output previews are supported")
                params = {key: ref[key] for key in ("revision_id", "digest_sha256")}
                with client.stream("GET", f"{path}/content", params=params) as response:
                    response.raise_for_status()
                    for chunk in response.iter_bytes(chunk_size=16384):
                        content.extend(chunk[:max_bytes + 1 - len(content)])
                        if len(content) > max_bytes:
                            break
        except (httpx.HTTPError, ValueError) as exc:
            raise HillclimbError(f"Gateway read failed for {path}: {exc}") from exc
        return {
            "output": metadata,
            "content": content[:max_bytes].decode("utf-8", errors="replace"),
            "truncated": len(content) > max_bytes,
        }
