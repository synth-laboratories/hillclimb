"""Typed ``invalid_run_id`` error shared by the CLI and the MCP server.

A malformed run id is reported by shape (length and character classes), never
by value: a careless caller may paste a credential where a run id belongs.
"""

from __future__ import annotations

from uuid import UUID

INVALID_RUN_ID = "invalid_run_id"
CLI_EXPECTED_FORM = "a run UUID such as 0190c3e2-7b1a-7c00-8000-000000000000"
MCP_EXPECTED_FORM = CLI_EXPECTED_FORM + ", or the run_<token> wire id returned by MCP tools"
CLI_NEXT_ACTION = "Pass the run UUID printed by `hillclimb run --detach --json` (field run_id)."
MCP_NEXT_ACTION = (
    "Pass the run UUID printed by `hillclimb run --detach --json`, "
    "or the run_<token> id returned by run_start/run_snapshot."
)
# argparse renders a type error as "argument <dest>: <message>"; the parser keys on this text.
CLI_TYPE_MESSAGE = "run_id must be a UUID (the run_id printed by `hillclimb run --detach --json`)"


def describe_shape(value: object) -> dict[str, object]:
    """Describe a rejected run id without echoing any of its characters."""
    if not isinstance(value, str):
        return {"type": type(value).__name__}
    classes = []
    if any(ch.isalpha() and ch.isascii() for ch in value):
        classes.append("letters")
    if any(ch.isdigit() for ch in value):
        classes.append("digits")
    if "-" in value:
        classes.append("hyphen")
    if "_" in value:
        classes.append("underscore")
    if any(ch.isspace() for ch in value):
        classes.append("whitespace")
    if any(not (ch.isalnum() and ch.isascii()) and ch not in "-_" and not ch.isspace() for ch in value):
        classes.append("other")
    return {"type": "str", "length": len(value), "character_classes": classes}


class InvalidRunIdError(ValueError):
    """A run id that is neither a UUID nor (for MCP) a run_<token> wire id."""

    def __init__(self, value: object, *, expected: str, next_action: str) -> None:
        self.expected = expected
        self.next_action = next_action
        self.received_shape = describe_shape(value)
        super().__init__(f"run_id must be {expected}")

    def to_error(self) -> dict[str, object]:
        return {
            "code": INVALID_RUN_ID,
            "message": str(self),
            "expected": self.expected,
            "received_shape": self.received_shape,
            "next_action": self.next_action,
        }


_last_rejected_cli_shape: dict[str, object] = {}


def last_rejected_cli_shape() -> dict[str, object]:
    """Shape of the run id argparse rejected most recently in this process."""
    return dict(_last_rejected_cli_shape)


def parse_cli_run_id(value: str) -> UUID:
    """argparse ``type=`` for run ids; the message never contains the value."""
    import argparse

    try:
        return UUID(value.strip())
    except (ValueError, AttributeError):
        _last_rejected_cli_shape.clear()
        _last_rejected_cli_shape.update(describe_shape(value))
        raise argparse.ArgumentTypeError(CLI_TYPE_MESSAGE) from None


parse_cli_run_id.__name__ = "run_id"
