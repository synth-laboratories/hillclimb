"""Bounded, redacted transcript rows for native Codex tool activity."""

from __future__ import annotations

import json
import textwrap
from collections.abc import Mapping
from typing import Any

from .evidence import sanitize_citation_text
from .session_store import sanitize_session_payload

__all__ = ["CodexToolCall", "collapse_tool_details"]

_OUTPUT_PREFIX = "    ↳ "
_DETAIL_PREFIX = "    │ "
_MAX_LINES = 20
_ROW_WIDTH = 110
_MAX_SOURCE_LINE_CHARS = 4 * _ROW_WIDTH


class CodexToolCall:
    """Project one app-server ThreadItem onto the operator transcript."""

    types = frozenset(
        {"commandExecution", "mcpToolCall", "fileChange", "dynamicToolCall"}
    )

    def __init__(self, item: Mapping[str, Any]) -> None:
        kind = item["type"]
        self.name = item.get("tool", kind)
        self.ok = item.get("status") == "completed" and not item.get("error")
        self.status = item.get("status", "unknown")
        self.output = ""
        self.input_details = ""
        if kind == "commandExecution":
            self.label = sanitize_citation_text(item["command"], max_chars=110)
            self.input_details = item["command"] if self.label.endswith("…") else ""
            self.output = item.get("aggregatedOutput") or ""
            if (exit_code := item.get("exitCode")) not in (None, 0):
                self.status = f"exit {exit_code}"
                self.ok = self.ok and exit_code == 0
            self.verb = "Ran"
        elif kind == "fileChange":
            paths = [change["path"] for change in item["changes"]]
            self.label = (
                sanitize_citation_text(", ".join(paths), max_chars=110) or "files"
            )
            self.output = "\n".join(paths) if len(paths) > 1 else ""
            self.verb = "Edited"
        else:
            namespace = item.get("server") or item.get("namespace")
            tool = f"{namespace}.{self.name}" if namespace else self.name
            self.label = sanitize_citation_text(tool, max_chars=110)
            arguments = sanitize_session_payload(item.get("arguments"))
            if arguments:
                self.input_details = "Arguments " + json.dumps(
                    arguments, ensure_ascii=False
                )
            result = item.get("result")
            if isinstance(result, dict):
                self.ok = self.ok and not result.get("isError")
                content = result.get("content", [])
            else:
                content = item.get("contentItems") or []
            self.ok = self.ok and item.get("success") is not False
            self.output = "\n".join(
                block["text"] for block in content if isinstance(block.get("text"), str)
            )
            if not self.output and isinstance(item.get("error"), dict):
                self.output = item["error"].get("message", "")
            self.verb = "Called"

    def transcript_text(self) -> str:
        mark = "✓" if self.ok else f"✗ {sanitize_citation_text(self.status)}"
        lines = [f"{self.verb} {self.label} {mark}"]
        output_lines = self.output.strip().splitlines()
        source_lines = output_lines[:_MAX_LINES]
        if self.input_details:
            source_lines.append(self.input_details)
        display_rows = [
            row
            for line in source_lines
            for row in textwrap.wrap(
                sanitize_citation_text(line, max_chars=_MAX_SOURCE_LINE_CHARS),
                width=_ROW_WIDTH,
                break_on_hyphens=False,
            )
        ]
        for index, row in enumerate(display_rows[:_MAX_LINES]):
            prefix = _OUTPUT_PREFIX if index == 0 else _DETAIL_PREFIX
            lines.append(prefix + row)
        if len(output_lines) > _MAX_LINES or len(display_rows) > _MAX_LINES:
            lines.append(f"{_DETAIL_PREFIX}… remaining output omitted")
        return "\n".join(lines)


def collapse_tool_details(entry: str) -> str:
    """Keep one preview row per tool while preserving ordinary chat verbatim."""
    if not entry.startswith(("  ● ", "MCP  ")) or "\n" + _DETAIL_PREFIX not in entry:
        return entry
    visible: list[str] = []
    hidden = 0
    for line in entry.split("\n"):
        if line.startswith(_DETAIL_PREFIX):
            hidden += 1
            continue
        if hidden:
            visible.append(f"{_OUTPUT_PREFIX}+ {hidden} more · Ctrl+T")
            hidden = 0
        visible.append(line)
    if hidden:
        visible.append(f"{_OUTPUT_PREFIX}+ {hidden} more · Ctrl+T")
    return "\n".join(visible)
