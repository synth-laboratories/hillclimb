"""`read_research_log` and `compare_runs` for gateway-backed MCP (`hillclimb mcp --gateway-url`).

Both tools reuse `evidence`: the research log is downloaded through the gateway's
revision-pinned output route and paged by `read_research_log_document`, so entry refs
and the evidence revision match the local tool exactly; runs are observed through the
TUI's `SynthV1RunSource` and compared by `compare_runs_document`. Results carry
`source: "gateway"`.

Typed refusals: `invalid_cursor` (before any network read), `cross_run_output_refused`
(the gateway listed a `research_log.jsonl` output recorded for another run), and
`output_unavailable` (an unpinned or oversized log). Gateway MCP has no bound run, so
`run_out_of_scope` has no trigger here; a gateway 404 stays a gateway read failure.
"""

from __future__ import annotations

import tempfile
from collections.abc import Mapping
from pathlib import Path
from uuid import UUID

import httpx

from ..client import HillclimbError
from .evidence import (
    DEFAULT_RESEARCH_LOG_PAGE_LINES,
    GATEWAY_SOURCE,
    RESEARCH_LOG_FILENAME,
    EvidenceRefusal,
    EvidenceRefusalCode,
    EvidenceToolName,
    compare_runs_document,
    evidence_tool_definitions,
    parse_offset_cursor,
    read_research_log_document,
)
from .wire_ids import decode_wire_run_id, encode_wire_run_id

__all__ = ["GATEWAY_EVIDENCE_TOOLS", "GatewayEvidence"]

GATEWAY_EVIDENCE_TOOLS = frozenset(item.value for item in EvidenceToolName)
_MAX_LOG_BYTES = 32 * 1024 * 1024
_MAX_OUTPUT_PAGES = 20
_MIN_COMPARE_RUNS = 2
_MAX_COMPARE_RUNS = 6
_READ_LOG_ARGUMENTS = frozenset({"run_id", "cursor", "limit", "include_failures"})


class GatewayEvidence:
    """Bounded evidence reads against a Swarms gateway."""

    def __init__(
        self, url: str, headers: Mapping[str, str], *, transport: httpx.BaseTransport | None = None
    ) -> None:
        self._url = url
        self._headers = dict(headers)
        self._transport = transport

    def _client(self) -> httpx.Client:
        extra = {"transport": self._transport} if self._transport is not None else {}
        return httpx.Client(base_url=self._url, headers=self._headers, timeout=10.0, trust_env=False, **extra)

    @staticmethod
    def definitions() -> list[dict[str, object]]:
        tools = []
        for tool in evidence_tool_definitions():
            schema = dict(tool["inputSchema"])  # type: ignore[arg-type]
            properties = {key: value for key, value in schema["properties"].items() if key != "directory"}
            schema["properties"] = properties
            if tool["name"] == EvidenceToolName.READ_RESEARCH_LOG.value:
                schema["required"] = ["run_id"]
            if tool["name"] == EvidenceToolName.COMPARE_RUNS.value:
                tool = {**tool, "description": str(tool["description"]).replace("local runs", "gateway runs")}
            tools.append({**tool, "inputSchema": schema})
        return tools

    def call(self, name: str, arguments: Mapping[str, object]) -> dict[str, object]:
        if name == EvidenceToolName.READ_RESEARCH_LOG.value:
            return self._read_research_log(arguments)
        if name == EvidenceToolName.COMPARE_RUNS.value:
            return self._compare_runs(arguments)
        raise ValueError(f"Unknown gateway evidence tool: {name}")

    def _read_research_log(self, arguments: Mapping[str, object]) -> dict[str, object]:
        unknown = set(arguments) - _READ_LOG_ARGUMENTS
        if unknown:
            raise ValueError(f"Unsupported arguments for read_research_log: {', '.join(sorted(unknown))}")
        raw_id = arguments.get("run_id")
        if not isinstance(raw_id, str):
            raise ValueError("run_id is required for gateway reads")
        run_uuid = decode_wire_run_id(raw_id)
        include_failures = arguments.get("include_failures", True)
        if type(include_failures) is not bool:
            raise ValueError("include_failures must be a boolean")
        limit = arguments.get("limit", DEFAULT_RESEARCH_LOG_PAGE_LINES)
        cursor = arguments.get("cursor")
        parse_offset_cursor(cursor, run_uuid=run_uuid)  # refuse a bad cursor before any read
        with tempfile.TemporaryDirectory(prefix="hillclimb-gateway-log-") as directory:
            run_dir = Path(directory)
            revision_id = self._download_research_log(run_uuid, run_dir / RESEARCH_LOG_FILENAME)
            document = read_research_log_document(
                run_uuid, run_dir, cursor=cursor, limit=limit if type(limit) is int else -1,
                include_failures=include_failures, source=GATEWAY_SOURCE,
            )
        revision = document.get("evidence_revision")
        if isinstance(revision, dict) and revision_id is not None:
            document["evidence_revision"] = {**revision, "revision_id": revision_id}
        return document

    def _download_research_log(self, run_uuid: UUID, target: Path) -> str | None:
        """Write the run's pinned `research_log.jsonl` to `target`; `None` when the run has none."""
        wire = encode_wire_run_id(run_uuid)
        base = f"/v1/runs/{wire}/outputs"
        try:
            with self._client() as client:
                item = self._find_log_output(client, base)
                if item is None:
                    return None
                listed_run = item.get("run_id")
                if isinstance(listed_run, str) and listed_run not in (wire, str(run_uuid)):
                    raise EvidenceRefusal(
                        EvidenceRefusalCode.CROSS_RUN_OUTPUT_REFUSED,
                        f"the gateway listed {RESEARCH_LOG_FILENAME} for run {listed_run} under run {wire}",
                        "Read the research log through the run_id that owns it.",
                        wire,
                    )
                ref = item.get("reference")
                if not isinstance(ref, Mapping) or any(
                    not isinstance(ref.get(key), str) or not ref[key] for key in ("revision_id", "digest_sha256")
                ):
                    raise EvidenceRefusal(
                        EvidenceRefusalCode.OUTPUT_UNAVAILABLE,
                        f"{RESEARCH_LOG_FILENAME} for run {wire} has no revision and digest",
                        "Retry after the gateway finishes recording the output.",
                        wire,
                    )
                params = {key: str(ref[key]) for key in ("revision_id", "digest_sha256")}
                written = 0
                with client.stream("GET", f"{base}/{item['output_id']}/content", params=params) as response:
                    response.raise_for_status()
                    with target.open("wb") as handle:
                        for chunk in response.iter_bytes(chunk_size=65536):
                            written += len(chunk)
                            if written > _MAX_LOG_BYTES:
                                raise EvidenceRefusal(
                                    EvidenceRefusalCode.OUTPUT_UNAVAILABLE,
                                    f"{RESEARCH_LOG_FILENAME} for run {wire} exceeds {_MAX_LOG_BYTES} bytes",
                                    "Read the log from the run's local directory instead.",
                                    wire,
                                )
                            handle.write(chunk)
                return params["revision_id"]
        except httpx.HTTPError as error:
            raise HillclimbError(f"Gateway read failed for {base}: {error}") from error

    @staticmethod
    def _find_log_output(client: httpx.Client, base: str) -> dict[str, object] | None:
        cursor: str | None = None
        for _ in range(_MAX_OUTPUT_PAGES):
            response = client.get(base, params={"limit": 100, **({"cursor": cursor} if cursor else {})})
            if response.is_error:
                raise HillclimbError(f"Gateway returned HTTP {response.status_code} for {base}: {response.text[:500]}")
            page = response.json()
            items = page.get("items") if isinstance(page, dict) else None
            if not isinstance(items, list):
                raise HillclimbError(f"Gateway returned a malformed output page for {base}")
            for item in items:
                if isinstance(item, dict) and item.get("filename") == RESEARCH_LOG_FILENAME:
                    return item
            next_cursor = page.get("next_cursor")
            if not page.get("has_more") or not isinstance(next_cursor, str) or not next_cursor:
                return None
            cursor = next_cursor
        raise HillclimbError(f"Gateway output listing for {base} exceeded {_MAX_OUTPUT_PAGES} pages")

    def _compare_runs(self, arguments: Mapping[str, object]) -> dict[str, object]:
        from ..tui_model_parse import RunOrigin
        from ..tui_synth_v1 import SynthV1Endpoint, SynthV1RunSource

        if set(arguments) - {"run_ids"}:
            raise ValueError("compare_runs takes only run_ids")
        raw_ids = arguments.get("run_ids")
        if (
            not isinstance(raw_ids, list)
            or not _MIN_COMPARE_RUNS <= len(raw_ids) <= _MAX_COMPARE_RUNS
            or not all(isinstance(item, str) and item.strip() for item in raw_ids)
        ):
            raise ValueError(
                f"run_ids must be an array of {_MIN_COMPARE_RUNS} to {_MAX_COMPARE_RUNS} non-empty run ID strings"
            )
        run_uuids = [decode_wire_run_id(raw) for raw in raw_ids]
        if len(set(run_uuids)) != len(run_uuids):
            raise ValueError("run_ids repeats a run")
        endpoint = SynthV1Endpoint(url=self._url, origin=RunOrigin.CLOUD_SWARMS)
        observed = []
        with self._client() as client:
            for run_uuid in run_uuids:
                wire = encode_wire_run_id(run_uuid)
                try:
                    observation = SynthV1RunSource(endpoint, wire, http_client=client).observe()
                except HillclimbError as error:
                    raise EvidenceRefusal(
                        EvidenceRefusalCode.RUN_EVIDENCE_UNAVAILABLE,
                        f"the gateway has no readable observation for run {wire}: {error}",
                        "Check the run_id with run_list, or retry once the gateway recovers.",
                        wire,
                    ) from error
                observed.append((run_uuid, observation))
        return compare_runs_document(observed, source=GATEWAY_SOURCE)
