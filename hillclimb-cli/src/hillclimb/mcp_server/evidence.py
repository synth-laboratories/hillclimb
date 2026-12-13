"""Bounded run evidence for the public operator MCP: research-log pages, run comparison, and scope refusals.

Reuses the TUI interpretation layer (`tui_sources.LocalSnapshotRunSource`,
`tui_sources.read_research_log_page`, `tui.mcp_tools_extended.compare_run_observations`)
instead of a parallel store. Every returned run carries a source-qualified reference
(`run_id` wire ID, UUID, `source`), every log entry an exact `ref` a client can cite,
and every page the evidence revision it was read at. Missing measurements stay `null`
and are listed as unknown; they are never reported as zero.

The TUI modules are imported inside functions so a plain `hillclimb mcp` start does
not load the TUI package.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import UUID

from .wire_ids import encode_wire_run_id

if TYPE_CHECKING:
    from ..tui_model import RunObservation

__all__ = [
    "DEFAULT_RESEARCH_LOG_PAGE_LINES",
    "EVIDENCE_MCP_TOOL_NAMES",
    "MAX_RESEARCH_LOG_PAGE_LINES",
    "EvidenceRefusal",
    "EvidenceRefusalCode",
    "EvidenceToolName",
    "GATEWAY_SOURCE",
    "compare_runs_document",
    "evidence_tool_definitions",
    "file_revision",
    "observe_local_run",
    "parse_offset_cursor",
    "read_research_log_document",
    "refuse_directory_of_other_run",
    "run_reference",
]

DEFAULT_RESEARCH_LOG_PAGE_LINES = 50
MAX_RESEARCH_LOG_PAGE_LINES = 200
RESEARCH_LOG_FILENAME = "research_log.jsonl"
LOCAL_SOURCE = "local"
GATEWAY_SOURCE = "gateway"
# Comparison fields that must agree for score-based leaders to be meaningful.
_SCORE_CONTEXT_FIELDS: tuple[str, ...] = ("metric_name", "direction")
_UNKNOWN_CANDIDATE_FIELDS: tuple[str, ...] = (
    "seed_score",
    "best_score",
    "gain",
    "confidence_vs_noise",
    "spent_usd",
    "tokens_total",
    "cache_hit_pct",
    "median_tps",
    "duration_seconds",
    "gain_per_usd",
    "gain_per_minute",
)


class EvidenceToolName(StrEnum):
    """Public operator MCP tools that read bounded run evidence."""

    COMPARE_RUNS = "compare_runs"
    READ_RESEARCH_LOG = "read_research_log"


EVIDENCE_MCP_TOOL_NAMES: tuple[str, ...] = tuple(item.value for item in EvidenceToolName)


class EvidenceRefusalCode(StrEnum):
    """Stable codes for refused or unavailable evidence reads."""

    RUN_OUT_OF_SCOPE = "run_out_of_scope"
    RUN_DIRECTORY_MISMATCH = "run_directory_mismatch"
    CROSS_RUN_OUTPUT_REFUSED = "cross_run_output_refused"
    OUTPUT_NOT_FOUND = "output_not_found"
    OUTPUT_UNAVAILABLE = "output_unavailable"
    RUN_EVIDENCE_UNAVAILABLE = "run_evidence_unavailable"
    INVALID_CURSOR = "invalid_cursor"


class EvidenceRefusal(Exception):
    """Typed refusal returned to MCP callers as `structuredContent` with `isError`."""

    def __init__(
        self,
        code: EvidenceRefusalCode,
        detail: str,
        next_action: str,
        run_id: str | None = None,
    ) -> None:
        super().__init__(f"{code.value}: {detail}")
        self.code = code
        self.detail = detail
        self.next_action = next_action
        self.run_id = run_id

    def to_dict(self) -> dict[str, object]:
        return {
            "code": self.code.value,
            "error": self.detail,
            "next_action": self.next_action,
            "run_id": self.run_id,
        }


def run_reference(run_uuid: UUID, source: str = LOCAL_SOURCE) -> dict[str, object]:
    """Source-qualified run identity a client can cite and pass back as `run_id`."""
    return {"run_id": encode_wire_run_id(run_uuid), "uuid": str(run_uuid), "source": source}


def file_revision(path: Path) -> dict[str, object] | None:
    """Size and SHA-256 of a file at read time, or `None` when it is absent."""
    if not path.is_file() or path.is_symlink():
        return None
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
            size += len(chunk)
    return {"bytes": size, "sha256": digest.hexdigest()}


def parse_offset_cursor(raw: object, *, run_uuid: UUID) -> int:
    """Parse a non-negative integer cursor string (`None` means the start)."""
    if raw is None:
        return 0
    if isinstance(raw, str) and raw.strip().isdigit():
        return int(raw.strip())
    raise EvidenceRefusal(
        EvidenceRefusalCode.INVALID_CURSOR,
        f"cursor must be a non-negative integer string returned as next_cursor, got {raw!r}",
        "Omit cursor to start from the beginning, or pass the previous page's next_cursor.",
        encode_wire_run_id(run_uuid),
    )


def _status_run_id(directory: Path) -> str | None:
    from ..tui_sources import read_local_snapshot_document

    try:
        doc, _ = read_local_snapshot_document(directory)
    except (OSError, ValueError):
        return None
    raw = doc.get("run_id") if isinstance(doc, Mapping) else None
    return str(raw).strip() if raw else None


def refuse_directory_of_other_run(run_uuid: UUID, directory: Path) -> None:
    """Refuse a directory whose status or terminal receipt names a different run."""
    owner = _status_run_id(directory)
    if owner is None:
        return
    try:
        owner_uuid = UUID(owner)
    except ValueError:
        return
    if owner_uuid != run_uuid:
        raise EvidenceRefusal(
            EvidenceRefusalCode.RUN_DIRECTORY_MISMATCH,
            f"directory belongs to run {encode_wire_run_id(owner_uuid)}, not {encode_wire_run_id(run_uuid)}",
            "Pass the run_id recorded in the directory's status or receipt, or omit directory.",
            encode_wire_run_id(run_uuid),
        )


def observe_local_run(run_uuid: UUID, run_dir: Path | None) -> RunObservation:
    """Observe a run from its persisted directory through the TUI's local snapshot source."""
    from ..tui_sources import LocalSnapshotRunSource

    wire = encode_wire_run_id(run_uuid)
    if run_dir is None or not run_dir.is_dir():
        raise EvidenceRefusal(
            EvidenceRefusalCode.RUN_EVIDENCE_UNAVAILABLE,
            f"no local run directory is known for run {wire}",
            "Pass the run's directory, or start `hillclimb mcp --directory` for that run.",
            wire,
        )
    refuse_directory_of_other_run(run_uuid, run_dir)
    try:
        observation = LocalSnapshotRunSource(run_dir, expected_run_id=run_uuid).observe()
    except OSError as error:
        raise EvidenceRefusal(
            EvidenceRefusalCode.RUN_EVIDENCE_UNAVAILABLE,
            f"run {wire} has no readable status or terminal receipt: {error}",
            "Wait for the run to publish evidence, or check the directory.",
            wire,
        ) from error
    except ValueError as error:
        raise EvidenceRefusal(
            EvidenceRefusalCode.RUN_EVIDENCE_UNAVAILABLE,
            f"run {wire} snapshot could not be parsed: {error}",
            "Inspect status.json or receipt.json in the run directory.",
            wire,
        ) from error
    return observation


def read_research_log_document(
    run_uuid: UUID,
    run_dir: Path | None,
    *,
    cursor: object = None,
    limit: int = DEFAULT_RESEARCH_LOG_PAGE_LINES,
    include_failures: bool = True,
    source: str = LOCAL_SOURCE,
) -> dict[str, object]:
    """One cursor page of a run's research log with exact entry references and its revision."""
    from ..tui.mcp_tools_extended import is_failure_node
    from ..tui_sources import read_research_log_page

    wire = encode_wire_run_id(run_uuid)
    if type(limit) is not int or not 1 <= limit <= MAX_RESEARCH_LOG_PAGE_LINES:
        raise ValueError(f"limit must be an integer between 1 and {MAX_RESEARCH_LOG_PAGE_LINES}")
    start = parse_offset_cursor(cursor, run_uuid=run_uuid)
    if run_dir is None or not run_dir.is_dir():
        raise EvidenceRefusal(
            EvidenceRefusalCode.RUN_EVIDENCE_UNAVAILABLE,
            f"no local run directory is known for run {wire}",
            "Pass the run's directory, or start `hillclimb mcp --directory` for that run.",
            wire,
        )
    refuse_directory_of_other_run(run_uuid, run_dir)
    log_path = run_dir / RESEARCH_LOG_FILENAME
    revision = file_revision(log_path)
    page = read_research_log_page(run_dir, start_line=start, max_lines=limit)

    entries: list[dict[str, object]] = []
    failure_count = 0
    for node, line in zip(page.nodes, page.lines, strict=True):
        failed = is_failure_node(node)
        failure_count += int(failed)
        if failed and not include_failures:
            continue
        entries.append(
            {
                "entry_id": node.entry_id,
                "line": line,
                "ref": f"{wire}/{RESEARCH_LOG_FILENAME}#L{line}",
                "parent_id": node.parent_id,
                "kind": node.kind,
                "title": node.title,
                "status": node.status or None,
                "score": node.score,
                "score_state": "measured" if node.score is not None else "unknown",
                "delta": node.delta,
                "worker_id": node.worker_id,
                "is_failure": failed,
                **({"rejection_reason": node.rejection_reason} if node.rejection_reason is not None else {}),
            }
        )
    has_more = page.next_line is not None
    return {
        "run": run_reference(run_uuid, source),
        "source": RESEARCH_LOG_FILENAME,
        "availability": page.availability.value,
        "evidence_revision": revision,
        "cursor": str(start),
        "limit": limit,
        "entries": entries,
        "include_failures": include_failures,
        "page_failure_count": failure_count,
        "next_cursor": str(page.next_line) if has_more else None,
        "has_more": has_more,
    }


def compare_runs_document(
    runs: Sequence[tuple[UUID, RunObservation]], *, source: str = LOCAL_SOURCE
) -> dict[str, object]:
    """Compare 2-6 runs, listing unknown measurements and any differing comparison contexts."""
    from ..tui.mcp_tools_extended import compare_run_observations, primary_metric_meta

    table = compare_run_observations([obs for _, obs in runs])
    refs = {obs.summary.run_id: run_uuid for run_uuid, obs in runs}

    contexts: list[dict[str, object]] = []
    for run_uuid, obs in runs:
        metric_name, minimize = primary_metric_meta(obs)
        contexts.append(
            {
                "run": run_reference(run_uuid, source),
                "algorithm": obs.summary.algorithm_id,
                "metric_name": metric_name,
                "direction": "minimize" if minimize else "maximize",
                "research_log_availability": obs.research_log_availability.value,
            }
        )
    differing = [
        field for field in ("algorithm", "metric_name", "direction")
        if len({str(ctx[field]) for ctx in contexts}) > 1
    ]
    score_comparable = not any(field in differing for field in _SCORE_CONTEXT_FIELDS)

    rows: list[dict[str, object]] = []
    for raw in table["runs"]:
        row = dict(raw)
        run_uuid = refs[str(row.pop("run_id"))]
        unknown = [name for name in _UNKNOWN_CANDIDATE_FIELDS if row.get(name) is None]
        rows.append({"run": run_reference(run_uuid, source), **row, "unknown_fields": unknown})

    def _leader(key: str) -> dict[str, object] | None:
        raw_id = table["leaders"].get(key)
        return run_reference(refs[str(raw_id)], source) if raw_id is not None else None

    leaders: dict[str, object] = {
        "best_score": _leader("best_score_run_id") if score_comparable else None,
        "highest_gain": _leader("highest_gain_run_id") if score_comparable else None,
        "best_efficiency": _leader("best_efficiency_run_id") if score_comparable else None,
        "lowest_cost": _leader("lowest_cost_run_id"),
    }
    return {
        "count": table["count"],
        "runs": rows,
        "contexts": contexts,
        "context_differences": differing,
        "score_comparable": score_comparable,
        "leaders": leaders,
    }


def evidence_tool_definitions() -> list[dict[str, object]]:
    """MCP tool definitions for `read_research_log` and `compare_runs`."""
    return [
        {
            "name": EvidenceToolName.READ_RESEARCH_LOG.value,
            "description": (
                "Read one cursor page of a run's research log: experiment lineage, scores "
                "(null = unknown), failed and invalid evaluations, exact line references, and the "
                "log revision. Callback rejections may include a public rejection_reason. "
                "Pass next_cursor to continue."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "run_id": {"type": "string"},
                    "directory": {"type": "string"},
                    "cursor": {"type": "string"},
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_RESEARCH_LOG_PAGE_LINES,
                        "default": DEFAULT_RESEARCH_LOG_PAGE_LINES,
                    },
                    "include_failures": {"type": "boolean", "default": True},
                },
                "additionalProperties": False,
            },
        },
        {
            "name": EvidenceToolName.COMPARE_RUNS.value,
            "description": (
                "Compare 2 to 6 local runs on score, gain, noise confidence, cost, tokens, and time. "
                "Unknown measurements stay null and are listed; differing metrics or directions are "
                "reported and suppress score leaders."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "run_ids": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 6},
                },
                "required": ["run_ids"],
                "additionalProperties": False,
            },
        },
    ]
