"""TUI agent MCP tools for searching a run's logs (`hillclimb.run-log.v1`) live or after settle.

Server-backed runs (`SynthV1RunSource`) are searched over HTTP; on-disk local runs are searched
directly. Both paths return the same bounded document from `autoresearch.run_logs`.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Optional

from ..autoresearch.run_logs import (
    SEARCH_LIMIT_DEFAULT,
    SEARCH_LIMIT_MAX,
    SNIPPET_CHARS_DEFAULT,
    SNIPPET_CHARS_MAX,
    LogKind,
    list_run_log_streams,
    search_run_logs,
)

__all__ = ["RUN_LOG_TOOL_NAMES", "RUN_LOG_TOOL_SPECS", "call_run_log_tool", "reports_root", "write_run_report"]

_KIND_VALUES = [k.value for k in LogKind]

RUN_LOG_TOOL_SPECS: tuple[dict[str, Any], ...] = (
    {
        "name": "search_run_logs",
        "description": (
            "Search a run's logs while it runs or after it finishes: runner events, each worker's live agent "
            "transcript (commands + output, messages, reasoning, MCP tool calls, errors, token usage) and "
            "verifier output. Use tail=true for the latest activity; pass next_cursor back to read only new records."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "run_id": {"type": "string"},
                "query": {"type": "string", "description": "Case-insensitive substring; regex with regex=true."},
                "regex": {"type": "boolean"},
                "streams": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Stream ids/prefixes (runner/events, agent/<slot>, verifier/<slot>) or sources (runner|agent|verifier|emit).",
                },
                "slot": {"type": "string"},
                "kinds": {"type": "array", "items": {"type": "string", "enum": _KIND_VALUES}},
                "limit": {"type": "integer", "minimum": 1, "maximum": SEARCH_LIMIT_MAX},
                "snippet_chars": {"type": "integer", "minimum": 80, "maximum": SNIPPET_CHARS_MAX},
                "cursor": {"type": "object", "additionalProperties": {"type": "integer", "minimum": 0}},
                "tail": {"type": "boolean"},
            },
            "required": [],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_run_log_streams",
        "description": "List a run's searchable log streams (runner events, per-worker agent transcripts, verifier output) with sizes.",
        "inputSchema": {
            "type": "object",
            "properties": {"run_id": {"type": "string"}},
            "required": [],
            "additionalProperties": False,
        },
    },
)

REPORT_BYTES_MAX = 512 * 1024
_REPORT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")

RUN_LOG_TOOL_SPECS = (
    *RUN_LOG_TOOL_SPECS,
    {
        "name": "write_report",
        "description": (
            "Write a Markdown report (analysis, review, findings) to disk for the active or given run and "
            "return its absolute path. Files land in $HILLCLIMB_HOME/reports/<run_id>/<name>.md."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "run_id": {"type": "string"},
                "name": {"type": "string", "description": "File stem: letters, digits, '.', '_' or '-'."},
                "markdown": {"type": "string"},
                "overwrite": {"type": "boolean"},
            },
            "required": ["name", "markdown"],
            "additionalProperties": False,
        },
    },
)

RUN_LOG_TOOL_NAMES = frozenset(spec["name"] for spec in RUN_LOG_TOOL_SPECS)


def reports_root() -> Path:
    """Directory holding agent-written run reports."""
    home = Path(os.environ.get("HILLCLIMB_HOME", Path.home() / ".hillclimb")).expanduser()
    return home / "reports"


def write_run_report(run_id: str, name: str, markdown: str, *, overwrite: bool = False) -> dict[str, Any]:
    """Atomically write `markdown` to `reports/<run_id>/<name>.md` and return its path."""
    stem = name.strip().removesuffix(".md")
    if not _REPORT_NAME_RE.fullmatch(stem):
        raise ValueError(f"report name {name!r} must match {_REPORT_NAME_RE.pattern} (no paths)")
    safe_run = run_id.strip() or "no-run"
    if not _REPORT_NAME_RE.fullmatch(safe_run):
        raise ValueError(f"run_id {run_id!r} is not a safe directory name")
    data = markdown.encode("utf-8")
    if not data.strip():
        raise ValueError("markdown must be non-empty")
    if len(data) > REPORT_BYTES_MAX:
        raise ValueError(f"report is {len(data)} bytes; limit is {REPORT_BYTES_MAX}")
    out_dir = reports_root() / safe_run
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{stem}.md"
    if path.exists() and not overwrite:
        raise ValueError(f"report already exists at {path}; pass overwrite=true to replace it")
    tmp = out_dir / f".{stem}.md.tmp"
    tmp.write_bytes(data)
    tmp.replace(path)
    return {"written": True, "path": str(path.resolve()), "bytes": len(data), "run_id": safe_run}


def _local_run_dir(source: Any) -> Optional[Path]:
    observer = getattr(source, "observer_dir", None)
    if isinstance(observer, Path) and observer.name == "observer" and observer.parent.is_dir():
        return observer.parent
    return None


def _str_list(raw: Any, field: str) -> Optional[list[str]]:
    if raw is None:
        return None
    if not isinstance(raw, list) or not all(isinstance(x, str) for x in raw):
        raise ValueError(f"{field} must be an array of strings")
    return raw


def call_run_log_tool(name: str, args: Mapping[str, Any], source: Any) -> dict[str, Any]:
    """Execute one run log tool against `source` and return its JSON-able result."""
    if name not in RUN_LOG_TOOL_NAMES:
        raise ValueError(f"unknown run log tool: {name!r}")
    run_id = str(getattr(source, "run_id", "") or "")
    if name == "write_report":
        return write_run_report(
            run_id,
            str(args.get("name") or ""),
            str(args.get("markdown") or ""),
            overwrite=bool(args.get("overwrite")),
        )
    streams_only = name == "list_run_log_streams"
    if hasattr(source, "get_run_logs"):
        if streams_only:
            doc = source.get_run_logs({}, streams_only=True)
        else:
            streams = _str_list(args.get("streams"), "streams")
            kinds = _str_list(args.get("kinds"), "kinds")
            cursor = args.get("cursor")
            params = {
                "q": args.get("query") or None,
                "regex": "true" if args.get("regex") else None,
                "streams": ",".join(streams) if streams else None,
                "slot": args.get("slot") or None,
                "kinds": ",".join(kinds) if kinds else None,
                "limit": int(args.get("limit") or SEARCH_LIMIT_DEFAULT),
                "snippet_chars": int(args.get("snippet_chars") or SNIPPET_CHARS_DEFAULT),
                "cursor": json.dumps(cursor) if isinstance(cursor, Mapping) and cursor else None,
                "tail": "true" if args.get("tail") else None,
            }
            doc = source.get_run_logs(params)
        return {"run_id": run_id, "transport": "http", **doc}

    run_dir = _local_run_dir(source)
    if run_dir is None:
        raise ValueError(
            f"run {run_id or '<active>'} exposes no run log transport: it is neither served by a "
            "hillclimb server with /v1/runs/{id}/logs nor backed by a local run directory"
        )
    if streams_only:
        return {
            "run_id": run_id,
            "transport": "local",
            "streams": [s.to_dict() for s in list_run_log_streams(run_dir)],
        }
    cursor_raw = args.get("cursor")
    cursor = {str(k): int(v) for k, v in cursor_raw.items()} if isinstance(cursor_raw, Mapping) else None
    doc = search_run_logs(
        run_dir,
        query=args.get("query") or None,
        regex=bool(args.get("regex")),
        streams=_str_list(args.get("streams"), "streams"),
        slot=args.get("slot") or None,
        kinds=_str_list(args.get("kinds"), "kinds"),
        limit=int(args.get("limit") or SEARCH_LIMIT_DEFAULT),
        snippet_chars=int(args.get("snippet_chars") or SNIPPET_CHARS_DEFAULT),
        cursor=cursor,
        tail=bool(args.get("tail")),
    )
    return {"run_id": run_id, "transport": "local", **doc}
