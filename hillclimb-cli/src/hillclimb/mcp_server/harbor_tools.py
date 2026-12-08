"""Read-only Harbor discovery tool for the local operator MCP server (SYN-6484)."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum

from ..harbor_catalog import HarborDiscoveryError
from ..sdk.harbor import harbor_catalog

__all__ = [
    "HARBOR_MCP_TOOL_NAMES",
    "HarborToolName",
    "harbor_list_document",
    "harbor_refusal_document",
    "harbor_tool_definitions",
]


class HarborToolName(StrEnum):
    """Public operator MCP tools that read Harbor task catalogs."""

    LIST = "harbor_list"


HARBOR_MCP_TOOL_NAMES: tuple[str, ...] = tuple(item.value for item in HarborToolName)


def harbor_tool_definitions() -> list[dict[str, object]]:
    """MCP tool definition for `harbor_list`."""
    return [
        {
            "name": HarborToolName.LIST.value,
            "description": (
                "List Harbor tasks and datasets under a local path (a task, a dataset, or a "
                "directory of datasets) with task, environment, and evaluator digests usable as "
                "target pins. Read-only."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {"root": {"type": "string", "minLength": 1}},
                "required": ["root"],
                "additionalProperties": False,
            },
            "annotations": {"readOnlyHint": True, "idempotentHint": True},
        }
    ]


def harbor_list_document(arguments: Mapping[str, object]) -> dict[str, object]:
    """`harbor_list` payload: the `hillclimb.harbor-catalog.v1` document for ``arguments["root"]``."""
    unknown = set(arguments) - {"root"}
    if unknown:
        raise ValueError(f"harbor_list got unsupported arguments: {', '.join(sorted(unknown))}")
    root = arguments.get("root")
    if not isinstance(root, str) or not root.strip():
        raise ValueError("harbor_list requires a non-empty string root")
    return harbor_catalog(root).to_dict()


def harbor_refusal_document(error: HarborDiscoveryError) -> dict[str, object]:
    """Typed refusal body: the discovery code is surfaced unchanged."""
    return {"code": error.discovery_code.value, "error": error.message}
