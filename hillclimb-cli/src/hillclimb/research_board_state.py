"""Storage schema and projections for run-scoped research boards."""

from __future__ import annotations

import json
from typing import Any

__all__ = ["SCHEMA", "ResearchBoardStateError", "decode_board_state", "new_board_state", "snapshot_view"]

SCHEMA = "hillclimb.research.v1"


def new_board_state() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA, "revision": 0, "closed": False, "roles": {},
        "objectives": {}, "tasks": {}, "attempts": {}, "messages": {},
        "findings": [], "measurements": [], "evaluations": {}, "milestones": {}, "candidates": {},
        "experiments": {}, "trials": {}, "handoffs": {},
    }


class ResearchBoardStateError(ValueError):
    """The retained research board cannot be interpreted safely."""


def decode_board_state(raw: str) -> dict[str, Any]:
    try:
        state = json.loads(raw)
    except (RecursionError, ValueError) as error:
        raise ResearchBoardStateError("Research board contains unreadable JSON") from error
    if not isinstance(state, dict):
        raise ResearchBoardStateError("Research board must be an object")
    optional = {"candidates", "experiments", "trials", "handoffs"}
    for name, default in new_board_state().items():
        if name not in state and name in optional:
            continue
        if type(state.get(name)) is not type(default):
            raise ResearchBoardStateError(f"Research board field {name} must be {type(default).__name__}")
    if state["schema_version"] != SCHEMA or state["revision"] < 0:
        raise ResearchBoardStateError("Research board has an invalid schema version or revision")
    for message in state["messages"].values():
        if not isinstance(message, dict):
            raise ResearchBoardStateError("Research board messages must be objects")
        if any(not isinstance(message.get(key), str) for key in ("id", "text", "sender", "recipient")):
            raise ResearchBoardStateError("Research board message identity and body must be text")
        if not isinstance(message.get("read"), list) or not isinstance(message.get("acted"), dict):
            raise ResearchBoardStateError("Research board message has invalid read or action receipts")
    return state


def snapshot_view(state: dict[str, Any], *, operator_view: bool = False) -> dict[str, Any]:
    """Project run activity, with recent message content reserved for the operator."""
    return {
        **{key: state[key] for key in (
            "schema_version", "revision", "closed", "objectives", "tasks", "measurements", "evaluations", "milestones",
        )},
        "findings": state["findings"][-32:],
        "attempts": list(state["attempts"].values())[-32:],
        "candidates": list(state.get("candidates", {}).values())[-32:],
        "experiments": state.get("experiments", {}),
        "trials": state.get("trials", {}),
        "handoffs": list(state.get("handoffs", {}).values()),
        **({"coordination": [
            {"id": m["id"], "sender": m["sender"], "recipient": m["recipient"], "text": m["text"]}
            for m in state["messages"].values()
        ][-8:]} if operator_view else {}),
        "message_counts": {
            "stored": len(state["messages"]),
            "read": sum(len(m["read"]) for m in state["messages"].values()),
            "acted": sum(len(m["acted"]) for m in state["messages"].values()),
        },
    }
