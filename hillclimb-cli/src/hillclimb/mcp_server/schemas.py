"""Strict JSON Schema definitions for the 12 canonical `run_*` operator MCP tools and opt-in session attach tools."""

from __future__ import annotations

from enum import StrEnum

from .. import launcher
from ..run_results import ATTEMPTS_AFTER_MAX
from .capabilities import McpToolName
from .wire_ids import MAX_INLINE_OUTPUT_BYTES

__all__ = [
    "SESSION_MCP_TOOL_NAMES",
    "SessionToolName",
    "_MAX_FAILURES_LIMIT",
    "_MAX_TAIL_LIMIT",
    "_tool_definitions",
    "session_tool_definitions",
]

_MAX_TAIL_LIMIT = 200
_MAX_FAILURES_LIMIT = 50


class SessionToolName(StrEnum):
    """Canonical names of the opt-in live TUI session-attach MCP tools."""

    LIST = "session_list"
    READ_TRANSCRIPT = "session_read_transcript"
    SUBMIT_PROMPT = "session_submit_prompt"


SESSION_MCP_TOOL_NAMES: tuple[str, ...] = tuple(item.value for item in SessionToolName)


def session_tool_definitions() -> list[dict[str, object]]:
    """Return strict JSON Schema definitions for the opt-in live session attach tools."""
    return [
        {
            "name": SessionToolName.LIST.value,
            "description": (
                "Discover live opt-in attachable Hillclimb TUI sessions, including model, active run, "
                "turn state, queue depth, and capabilities."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20},
                },
                "additionalProperties": False,
            },
        },
        {
            "name": SessionToolName.READ_TRANSCRIPT.value,
            "description": (
                "Read cursor-paginated transcript entries from a live opt-in TUI session "
                "starting after `after_cursor`."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                    "after_cursor": {"type": ["integer", "string"], "default": 0},
                    "limit": {"type": "integer", "minimum": 1, "maximum": _MAX_TAIL_LIMIT, "default": 50},
                },
                "required": ["session_id"],
                "additionalProperties": False,
            },
        },
        {
            "name": SessionToolName.SUBMIT_PROMPT.value,
            "description": (
                "Submit an attributed prompt into a live opt-in TUI session's shared prompt queue. "
                "Tool calls remain gated by the session's existing approval policy."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                    "prompt": {"type": "string"},
                    "author": {"type": "string"},
                    "client_id": {"type": "string"},
                    "operation_id": {"type": "string"},
                },
                "required": ["session_id", "prompt", "author"],
                "additionalProperties": False,
            },
        },
    ]


def _tool_definitions(*, include_session_tools: bool = False) -> list[dict[str, object]]:
    tools: list[dict[str, object]] = [
        {
            "name": McpToolName.CAPABILITIES.value,
            "description": "Report supported engines, topologies, targets, schemas, and live daemon capabilities.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
        {
            "name": McpToolName.LAUNCH.value,
            "description": (
                "Validate (`hc.plan`) and launch a live declarative RunRequest v2 (or attach to an active daemon URL)."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "request": {"type": "object"},
                    "request_path": {"type": "string"},
                    "config": {"type": "object"},
                    "config_path": {"type": "string"},
                    "proposer_guidance": {"type": "object"},
                    "dry_run": {"type": "boolean"},
                    "algorithm": {"type": "string", "enum": list(launcher.ALGORITHM_CHOICES)},
                    "experimental": {"type": "boolean"},
                    "random_seed": {"type": "integer", "minimum": 0},
                    "run_id": {"type": "string"},
                    "directory": {"type": "string"},
                    "tick_millis": {"type": "integer", "minimum": 1, "maximum": 60000},
                    "url": {"type": "string"},
                    "progress_token": {"type": ["string", "integer"]},
                },
                "additionalProperties": False,
            },
        },
        {
            "name": McpToolName.GET.value,
            "description": "Read bounded RunSnapshot status, objectives, guidance coverage, and measured spend.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "run_id": {"type": "string"},
                    "directory": {"type": "string"},
                },
                "additionalProperties": False,
            },
        },
        {
            "name": McpToolName.LIST.value,
            "description": "List tracked runs filtered by optional lifecycle state.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "state": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20},
                },
                "additionalProperties": False,
            },
        },
        {
            "name": McpToolName.WAIT.value,
            "description": "Wait up to timeout_seconds for a run to reach a terminal or paused state.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "run_id": {"type": "string"},
                    "timeout_seconds": {"type": "number", "minimum": 0.05, "maximum": 50.0, "default": 30.0},
                    "directory": {"type": "string"},
                },
                "additionalProperties": False,
            },
        },
        {
            "name": McpToolName.CONTROL.value,
            "description": (
                "Submit an idempotent lifecycle or live-mutable update command "
                "(pause, resume, cancel, update_limits, update_labels, steer_proposer, inject_candidate, algo_command)."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "run_id": {"type": "string"},
                    "action": {
                        "type": "string",
                        "enum": [
                            "pause",
                            "resume",
                            "cancel",
                            "update_limits",
                            "update_labels",
                            "steer_proposer",
                            "inject_candidate",
                            "algo_command",
                        ],
                    },
                    "operation_id": {"type": "string"},
                    "expected_epoch": {"type": "integer", "minimum": 0},
                    "expected_revision": {"type": "integer", "minimum": 0},
                    "limits": {"type": "object"},
                    "labels": {"type": "object"},
                    "note": {"type": "string"},
                    "next_proposals": {"type": "integer", "minimum": 1},
                    "parent_id": {"type": "string"},
                    "intervention": {"type": "object"},
                    "algo_command": {"type": "string"},
                    "payload": {"type": "object"},
                    "directory": {"type": "string"},
                },
                "required": ["action"],
                "additionalProperties": False,
            },
        },
        {
            "name": McpToolName.FORK.value,
            "description": "Fork a checkpoint slice at the current barrier or specified sequence cursor.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "run_id": {"type": "string"},
                    "at_seq": {"type": "integer", "minimum": 0},
                    "intervention": {"type": ["object", "string", "null"]},
                    "destination": {"type": "string"},
                    "proposal": {"type": "boolean"},
                    "directory": {"type": "string"},
                },
                "additionalProperties": False,
            },
        },
        {
            "name": McpToolName.MESSAGES.value,
            "description": "Read run messages/questions or send a steering guidance/directive/reply message.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "run_id": {"type": "string"},
                    "kind": {"type": "string", "enum": ["guidance", "directive", "reply"]},
                    "text": {"type": "string"},
                    "reply_to_message_id": {"type": "string"},
                    "operation_id": {"type": "string"},
                    "cursor": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20},
                    "directory": {"type": "string"},
                },
                "additionalProperties": False,
            },
        },
        {
            "name": McpToolName.EVENTS.value,
            "description": "Read bounded durable run events after an event sequence cursor.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "run_id": {"type": "string"},
                    "after_seq": {"type": "integer", "minimum": 0, "default": 0},
                    "cursor": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": _MAX_TAIL_LIMIT, "default": 20},
                    "directory": {"type": "string"},
                },
                "additionalProperties": False,
            },
        },
        {
            "name": McpToolName.FAILURES.value,
            "description": "Inspect bounded train/validation failures and trace previews (final_test remains sealed).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "run_id": {"type": "string"},
                    "policy_id": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": _MAX_FAILURES_LIMIT, "default": 10},
                    "directory": {"type": "string"},
                },
                "additionalProperties": False,
            },
        },
        {
            "name": McpToolName.RESULT.value,
            "description": "Return settled RunReceipt / champion summary, validation score, and sealed held-out score once completed.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "run_id": {"type": "string"},
                    "projection": {"type": "string", "enum": ["hillclimb.cli.results.v1"]},
                    "attempts_after": {
                        "type": "integer", "minimum": 0, "maximum": ATTEMPTS_AFTER_MAX,
                        "description": "With the hillclimb.cli.results.v1 projection, read Temper attempts after this slot index; pass the previous page's attempts_next_after.",
                    },
                    "include_champion_while_running": {"type": "boolean", "default": False},
                    "directory": {"type": "string"},
                },
                "additionalProperties": False,
            },
        },
        {
            "name": McpToolName.OUTPUT_READ.value,
            "description": (
                "List run output artifacts (cursor/limit pages) or read one byte-offset page of an output "
                "pinned to its size and SHA-256 revision; pass next_cursor or next_offset to continue."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "run_id": {"type": "string"},
                    "output_id": {"type": "string"},
                    "name": {"type": "string"},
                    "directory": {"type": "string"},
                    "cursor": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 50},
                    "offset": {"type": "integer", "minimum": 0, "default": 0},
                    "limit_bytes": {"type": "integer", "minimum": 1, "maximum": MAX_INLINE_OUTPUT_BYTES},
                },
                "additionalProperties": False,
            },
        },
    ]
    if include_session_tools:
        tools.extend(session_tool_definitions())
    return tools
