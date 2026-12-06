"""Dual-profile zero-dependency stdio JSON-RPC 2.0 MCP server (`operator` 12 `run_*` + `--agent-slot`)."""

from __future__ import annotations

from .agent_slot import AgentSlotMcpServer, build_slot_manifest, serve_agent_slot_stdio
from .agent_slot_http import AgentSlotHttpBridge
from .capabilities import (
    MCP_PROTOCOL_VERSION,
    MCP_TOOL_NAMES,
    McpToolName,
    _SUPPORTED_PROTOCOL_VERSIONS,
    _probe_daemon_binary,
    collect_capabilities,
)
from .failures import (
    _MAX_PREVIEW_CHARS,
    _MAX_TRACE_BYTES,
    _SEARCH_SPLITS,
    _inspect_ledger_failures,
    _inspect_visual_failures,
    _mapping_to_toml,
    _preview_json_or_text,
    _read_cas_bytes,
    _toml_scalar,
)
from .protocol import McpServer, serve_stdio
from .schemas import (
    SESSION_MCP_TOOL_NAMES,
    SessionToolName,
    _MAX_FAILURES_LIMIT,
    _MAX_TAIL_LIMIT,
    _tool_definitions,
    session_tool_definitions,
)
from .session import (
    _MAX_BUFFER_EVENTS,
    _MESSAGE_EVENT_KINDS,
    _PROGRESS_MILESTONE_KINDS,
    _RESOURCE_URI_RE,
    _TERMINAL_STATUSES,
    _JsonRpcError,
    _RunSession,
    _new_run_id,
    _parse_resource_uri,
    _parse_uuid,
)
from .slot_board import (
    SlotBoardStore,
    SlotTokenClaims,
    decode_slot_token,
    encode_slot_token,
    write_slot_bundle_manifest,
)
from .wire_ids import decode_wire_run_id, encode_wire_run_id

__all__ = [
    "AgentSlotHttpBridge",
    "AgentSlotMcpServer",
    "MCP_PROTOCOL_VERSION",
    "MCP_TOOL_NAMES",
    "McpServer",
    "McpToolName",
    "SESSION_MCP_TOOL_NAMES",
    "SessionToolName",
    "SlotBoardStore",
    "SlotTokenClaims",
    "build_slot_manifest",
    "collect_capabilities",
    "decode_slot_token",
    "decode_wire_run_id",
    "encode_slot_token",
    "encode_wire_run_id",
    "serve_agent_slot_stdio",
    "serve_stdio",
    "session_tool_definitions",
    "write_slot_bundle_manifest",
]
