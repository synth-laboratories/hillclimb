"""Validate a retained publication before it can close a gateway run."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from .wire import validate_wire_id

__all__ = ["CLOSEOUT_SCHEMA", "CloseoutEvidenceError", "GatewayCloseout"]

CLOSEOUT_SCHEMA = "hillclimb.gateway-closeout.v1"
_END_STATES = frozenset({"completed", "partial", "cancelled", "failed"})
_FLAGS = frozenset({"execution_closed", "accounting_final", "cleanup_complete", "result_available"})
_COUNTERS = frozenset({"input_tokens", "cached_tokens", "output_tokens", "total_tokens", "metric_calls"})
_NUMBERS = frozenset({"spent_usd", "best_score", "seed_score"})
_OBJECTS = frozenset({"failure", "result_summary", "metadata", "control"})
_FIELDS = _FLAGS | _COUNTERS | _NUMBERS | _OBJECTS | {"state", "pause", "closed_at", "answer_text"}
_SQLITE_INTEGER_MAX = (1 << 63) - 1


class CloseoutEvidenceError(ValueError):
    """The retained closeout does not authorize publication."""


@dataclass(frozen=True, slots=True)
class CloseoutArtifact:
    output_id: str
    filename: str
    digest: str
    size_bytes: int
    media_type: str

    @classmethod
    def from_payload(cls, value: object) -> CloseoutArtifact:
        if not isinstance(value, list) or len(value) != 5:
            raise CloseoutEvidenceError("Invalid closeout output reference")
        output_id, filename, digest, size_bytes, media_type = value
        if not all(isinstance(text, str) and text for text in (output_id, filename, digest, media_type)):
            raise CloseoutEvidenceError("Closeout output reference requires an ID, filename, digest, and media type")
        if (
            not re.fullmatch(r"[0-9a-f]{64}", digest)
            or type(size_bytes) is not int or not 0 <= size_bytes <= _SQLITE_INTEGER_MAX
        ):
            raise CloseoutEvidenceError(f"Invalid closeout digest or size for {filename}")
        validate_wire_id(output_id, "out")
        return cls(output_id, filename, digest, size_bytes, media_type)


@dataclass(frozen=True, slots=True)
class GatewayCloseout:
    fields: dict[str, Any]
    sandbox_id: str
    outputs: tuple[CloseoutArtifact, ...]
    event_id: str
    event_extra: dict[str, Any]

    @classmethod
    def from_json(cls, raw: str) -> GatewayCloseout:
        try:
            document = json.loads(raw)
        except (RecursionError, ValueError) as error:
            raise CloseoutEvidenceError("Unreadable closeout document") from error
        if not isinstance(document, dict) or document.get("schema_version") != CLOSEOUT_SCHEMA:
            raise CloseoutEvidenceError("Unsupported closeout schema")
        fields = _validated_fields(document.get("fields"))
        event_id, sandbox_id = document.get("event_id"), document.get("sandbox_id")
        if not isinstance(event_id, str) or not isinstance(sandbox_id, str):
            raise CloseoutEvidenceError("Closeout requires event and sandbox identities")
        validate_wire_id(event_id, "evt")
        validate_wire_id(sandbox_id, "sbx")
        references, event_extra = document.get("outputs"), document.get("event_extra")
        if not isinstance(references, list) or not isinstance(event_extra, dict):
            raise CloseoutEvidenceError("Closeout requires an output list and an event payload object")
        outputs = tuple(CloseoutArtifact.from_payload(value) for value in references)
        if len({output.output_id for output in outputs}) != len(outputs):
            raise CloseoutEvidenceError("Duplicate output identity in closeout")
        if bool(outputs) != fields["result_available"]:
            raise CloseoutEvidenceError("Closeout result flag disagrees with its outputs")
        return cls(fields, sandbox_id, outputs, event_id, event_extra)


def _validated_fields(value: object) -> dict[str, Any]:
    if not isinstance(value, dict) or not value.keys() <= _FIELDS:
        raise CloseoutEvidenceError("Closeout fields must contain supported run attributes")
    state = value.get("state")
    if not isinstance(state, str) or state not in _END_STATES:
        raise CloseoutEvidenceError("Closeout requires a terminal run state")
    if any(type(value.get(flag)) is not bool for flag in _FLAGS) or not value["execution_closed"]:
        raise CloseoutEvidenceError("Invalid closeout completion flags")
    if value.get("pause") is not None:
        raise CloseoutEvidenceError("A closed execution cannot be paused")
    closed_at = value.get("closed_at")
    if not isinstance(closed_at, str) or datetime.fromisoformat(closed_at).utcoffset() is None:
        raise CloseoutEvidenceError("Closeout requires a timestamp with a time zone")
    for name, field in value.items():
        if field is None:
            continue
        if name in _COUNTERS and (type(field) is not int or not 0 <= field <= _SQLITE_INTEGER_MAX):
            raise CloseoutEvidenceError(f"Invalid closeout counter {name}")
        if name in _NUMBERS:
            valid_integer = type(field) is int and -_SQLITE_INTEGER_MAX <= field <= _SQLITE_INTEGER_MAX
            valid_float = type(field) is float and math.isfinite(field)
            if not (valid_integer or valid_float):
                raise CloseoutEvidenceError(f"Invalid closeout number {name}")
        if name in _OBJECTS and not isinstance(field, dict):
            raise CloseoutEvidenceError(f"Closeout field {name} must be an object")
        if name == "answer_text" and not isinstance(field, str):
            raise CloseoutEvidenceError("Closeout answer must be text")
    return value
