"""Local AR operator tools for a server-configured Glyph source."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

__all__ = ["OPERATOR_VIEW_TOOLS", "call_operator_view", "operator_view_definitions"]

_UUID = {"type": "string", "format": "uuid"}
_PAGE = {"type": "string", "maxLength": 64}
_WIKI = {"project_id": _UUID, "page": _PAGE}
_READ_TOOLS = {
    "wiki_show": ("Read a project wiki page.", _WIKI, ("project_id", "page")),
    "wiki_search": (
        "Search a project's wiki.",
        {"project_id": _UUID, "query": {"type": "string"}},
        ("project_id",),
    ),
    "dashboard": ("Read AR projects, activity, results, and spend from Glyph.", {}, ()),
    "feed": (
        "Read evidence-backed AR reports and decision requests from Glyph.",
        {"decisions_only": {"type": "boolean", "default": False}},
        (),
    ),
    "project_list": ("List AR projects from Glyph.", {}, ()),
    "project_show": ("Read one AR project.", {"project_id": _UUID}, ("project_id",)),
}
_WRITE_TOOLS = {
    "wiki_put": (
        "Write a Markdown page with project citations.",
        {
            **_WIKI,
            "markdown": {"type": "string", "maxLength": 65536},
            "category": {
                "type": "string",
                "enum": ["finding", "dead_end", "environment", "preference"],
            },
            "citations": {"type": "array", "items": {"type": "string"}, "minItems": 1},
            "claims": {"type": "array", "items": {"type": "object"}},
        },
        ("project_id", "page", "markdown", "citations"),
    ),
    "wiki_import": (
        "Copy a read-only wiki page from another project.",
        {**_WIKI, "source_project": _UUID, "source_page": _PAGE},
        ("project_id", "page", "source_project", "source_page"),
    ),
    "wiki_maintain": (
        "Check project wiki citations and merge duplicates.",
        {"project_id": _UUID},
        ("project_id",),
    ),
    "project_new": (
        "Create an AR project in the local journal.",
        {
            "name": {"type": "string"},
            "project_id": _UUID,
            "config_toml": {"type": "string", "maxLength": 65536},
        },
        ("name",),
    ),
    "project_archive": (
        "Archive an AR project.",
        {"project_id": _UUID},
        ("project_id",),
    ),
    "feed_reply": (
        "Record and apply an owner reply to an AR report.",
        {
            "report_id": _UUID,
            "text": {"type": "string", "maxLength": 4096},
            "operation_id": _UUID,
        },
        ("report_id", "text"),
    ),
    "feed_dispatch": (
        "Dispatch reports and due decisions for AR projects.",
        {"project_id": _UUID},
        (),
    ),
}
OPERATOR_VIEW_TOOLS = frozenset(
    f"hillclimb_{name}" for name in _READ_TOOLS | _WRITE_TOOLS
)


def operator_view_definitions(*, allow_writes: bool = False) -> list[dict[str, object]]:
    tools = {**_READ_TOOLS, **_WRITE_TOOLS} if allow_writes else _READ_TOOLS
    return [
        {
            "name": f"hillclimb_{operation}",
            "description": description,
            "inputSchema": {
                "type": "object",
                "additionalProperties": False,
                "properties": properties,
                "required": list(required),
            },
            "annotations": {"readOnlyHint": operation in _READ_TOOLS},
        }
        for operation, (description, properties, required) in tools.items()
    ]


def call_operator_view(
    name: str,
    arguments: Mapping[str, object],
    *,
    stream: Path | None,
    allow_writes: bool = False,
) -> dict[str, Any]:
    from ..operator_transport import perform_operator_operation

    return perform_operator_operation(
        name.removeprefix("hillclimb_"),
        arguments,
        stream=stream,
        owner_access=allow_writes,
    )
