"""Versioned visual-panel stream event validation (SYN-6230)."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable
from collections.abc import Set as AbstractSet
from enum import StrEnum
from hashlib import sha256
from typing import Any

__all__ = [
    "EVENT_BYTES_MAX",
    "SCHEMA_VERSION",
    "EventKind",
    "MeasurementAvailability",
    "StreamError",
    "event_catalog",
    "validate_publication",
    "validate_stored_event",
    "validate_stream_id",
]

SCHEMA_VERSION = "hillclimb.stream-event.v1"
EVENT_BYTES_MAX = 65_536
_JSON_DEPTH_MAX = 12
_JSON_NODES_MAX = 2_048
_TEXT_BYTES_MAX = 16_384
_IDENTIFIER_LENGTH_MAX = 256
_JSON_INTEGER_MAX = (1 << 53) - 1
_STREAM_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*:[A-Za-z0-9][A-Za-z0-9._:/@+-]*")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_PUBLICATION_FIELDS = frozenset({"stream_id", "event_id", "kind", "payload"})
_STORAGE_FIELDS = frozenset({"cursor", "producer_id", "observed_at", "schema_version"})


class EventKind(StrEnum):
    PROGRESS = "progress"
    MEASUREMENT = "measurement"
    CANDIDATE = "candidate"
    ARTIFACT = "artifact"
    PHASE = "phase"
    DERIVED = "derived"
    EXTENSION = "extension"


class MeasurementAvailability(StrEnum):
    OBSERVED = "observed"
    PROVISIONAL = "provisional"
    STALE = "stale"
    UNAVAILABLE = "unavailable"


class StreamError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def validate_stream_id(raw: object) -> str:
    """Require a source-qualified stream identity."""
    if not isinstance(raw, str) or len(raw) > _IDENTIFIER_LENGTH_MAX:
        raise StreamError("invalid_event", "stream_id must be a bounded source-qualified string")
    if _STREAM_ID.fullmatch(raw) is None:
        raise StreamError("invalid_event", "stream_id must have the form source:local_id")
    return raw


def validate_publication(raw: object) -> dict[str, Any]:
    """Validate the producer envelope and return a JSON copy independent of its caller."""
    return _validate_event(raw, stored=False)


def validate_stored_event(raw: object) -> dict[str, Any]:
    """Validate a journal event, including the server-owned observation metadata."""
    return _validate_event(raw, stored=True)


def event_catalog() -> dict[str, Any]:
    """Advertise the same payload fields enforced by the publication validator."""
    field_types = {
        _identifier: "identifier",
        _text: "text",
        _nonnegative_number: "nonnegative_number",
        _measurement_value: "measurement_value",
        _availability: "availability",
        _sha256: "sha256",
        _positive_integer: "positive_integer",
        _source_stream_id: "stream_id",
        _json_value: "bounded_json",
    }
    catalog = {
        "schema_version": SCHEMA_VERSION,
        "limits": {
            "event_bytes": EVENT_BYTES_MAX,
            "text_bytes": _TEXT_BYTES_MAX,
            "depth": _JSON_DEPTH_MAX,
            "nodes": _JSON_NODES_MAX,
            "identifier_length": _IDENTIFIER_LENGTH_MAX,
        },
        "measurement_availability": list(MeasurementAvailability),
        "kinds": {
            kind.value: {
                "required": {key: field_types[validator] for key, validator in required.items()},
                "optional": {key: field_types[validator] for key, validator in optional.items()},
            }
            for kind, (required, optional) in _PAYLOAD_FIELDS.items()
        },
    }
    encoded = json.dumps(catalog, sort_keys=True, separators=(",", ":")).encode()
    return {**catalog, "digest": sha256(encoded).hexdigest()}


def _validate_event(raw: object, *, stored: bool) -> dict[str, Any]:
    bytes_max = EVENT_BYTES_MAX + 2_048 if stored else EVENT_BYTES_MAX
    nodes_max = _JSON_NODES_MAX + 2 * len(_STORAGE_FIELDS) if stored else _JSON_NODES_MAX
    _validate_json(raw, bytes_max=bytes_max, nodes_max=nodes_max)
    if not isinstance(raw, dict):
        raise StreamError("invalid_event", "event must be an object")
    required = _PUBLICATION_FIELDS | _STORAGE_FIELDS if stored else _PUBLICATION_FIELDS
    _validate_fields(raw, required=required, optional=frozenset(), path="event")
    validate_stream_id(raw["stream_id"])
    _identifier(raw["event_id"], "event_id")
    try:
        kind = EventKind(raw["kind"])
    except ValueError as exc:
        raise StreamError(
            "unsupported_event_kind", "kind must name a supported event kind"
        ) from exc

    payload = raw["payload"]
    if not isinstance(payload, dict):
        raise StreamError("invalid_event", "payload must be an object")
    required_payload, optional_payload = _PAYLOAD_FIELDS[kind]
    _validate_fields(
        payload, required=required_payload.keys(), optional=optional_payload.keys(), path="payload"
    )
    for name, validate in (required_payload | optional_payload).items():
        if name in payload:
            validate(payload[name], f"payload.{name}")

    if (
        kind == EventKind.PROGRESS
        and "total" in payload
        and payload["completed"] > payload["total"]
    ):
        raise StreamError("invalid_event", "payload.completed cannot exceed payload.total")
    if kind == EventKind.MEASUREMENT:
        unavailable = payload.get("availability") == MeasurementAvailability.UNAVAILABLE
        if (payload["value"] is None) != unavailable:
            raise StreamError(
                "invalid_event",
                "payload.value must be null exactly when availability is unavailable",
            )
    if stored:
        _positive_integer(raw["cursor"], "cursor")
        _identifier(raw["producer_id"], "producer_id")
        _nonnegative_number(raw["observed_at"], "observed_at")
        if raw["schema_version"] != SCHEMA_VERSION:
            raise StreamError(
                "unsupported_schema_version", "schema_version must match the journal contract"
            )

    encoded = json.dumps(raw, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    if len(encoded.encode("utf-8")) > bytes_max:
        raise StreamError("event_too_large", f"event exceeds {bytes_max} JSON bytes")
    return json.loads(encoded)


def _validate_fields(
    value: dict[str, Any], *, required: AbstractSet[str], optional: AbstractSet[str], path: str
) -> None:
    missing = required - value.keys()
    if missing:
        raise StreamError(
            "invalid_event", f"{path} is missing fields: {', '.join(sorted(missing))}"
        )
    if value.keys() - required - optional:
        raise StreamError("invalid_event", f"{path} has unexpected fields")


def _validate_json(raw: object, *, bytes_max: int, nodes_max: int) -> None:
    # Count values, keys and pending branches before serialization to bound temporary memory.
    pending = [(raw, 0)]
    nodes = 1
    utf8_bytes = 0
    while pending:
        value, depth = pending.pop()
        if depth > _JSON_DEPTH_MAX:
            raise StreamError("event_too_large", f"event exceeds JSON depth {_JSON_DEPTH_MAX}")
        if type(value) is dict:
            nodes += 2 * len(value)
            if nodes > nodes_max:
                raise StreamError("event_too_large", f"event exceeds {nodes_max} JSON nodes")
            for key, child in value.items():
                if type(key) is not str:
                    raise StreamError("invalid_event", "JSON object keys must be strings")
                pending.append((key, depth + 1))
                pending.append((child, depth + 1))
        elif type(value) is list:
            nodes += len(value)
            if nodes > nodes_max:
                raise StreamError("event_too_large", f"event exceeds {nodes_max} JSON nodes")
            pending.extend((child, depth + 1) for child in value)
        elif type(value) is str:
            utf8_bytes += _text_bytes(value)
            if utf8_bytes > bytes_max:
                raise StreamError("event_too_large", f"event exceeds {bytes_max} JSON bytes")
        elif value is not None and type(value) is not bool:
            _number(value, "JSON value")


def _text_bytes(value: str) -> int:
    if len(value) > _TEXT_BYTES_MAX:
        raise StreamError("event_too_large", f"JSON string exceeds {_TEXT_BYTES_MAX} UTF-8 bytes")
    try:
        size = len(value.encode("utf-8"))
    except UnicodeEncodeError as exc:
        raise StreamError("invalid_event", "JSON strings must be valid UTF-8") from exc
    if size > _TEXT_BYTES_MAX:
        raise StreamError("event_too_large", f"JSON string exceeds {_TEXT_BYTES_MAX} UTF-8 bytes")
    return size


def _text(value: Any, path: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise StreamError("invalid_event", f"{path} must be a nonempty string")


def _identifier(value: Any, path: str) -> None:
    _text(value, path)
    if len(value) > _IDENTIFIER_LENGTH_MAX or any(
        character.isspace() or not character.isprintable() for character in value
    ):
        raise StreamError("invalid_event", f"{path} must be a bounded identifier")


def _number(value: Any, path: str) -> None:
    if type(value) is int and abs(value) <= _JSON_INTEGER_MAX:
        return
    if type(value) is float and math.isfinite(value):
        return
    raise StreamError(
        "invalid_event", f"{path} must be a finite JSON number with a safe integer range"
    )


def _measurement_value(value: Any, path: str) -> None:
    if value is not None:
        _number(value, path)


def _availability(value: Any, path: str) -> None:
    try:
        MeasurementAvailability(value)
    except ValueError as exc:
        raise StreamError("invalid_event", f"{path} must name a supported availability") from exc


def _nonnegative_number(value: Any, path: str) -> None:
    _number(value, path)
    if value < 0:
        raise StreamError("invalid_event", f"{path} must be nonnegative")


def _positive_integer(value: Any, path: str) -> None:
    if type(value) is not int or not 1 <= value <= _JSON_INTEGER_MAX:
        raise StreamError("invalid_event", f"{path} must be a positive safe JSON integer")


def _source_stream_id(value: Any, path: str) -> None:
    try:
        validate_stream_id(value)
    except StreamError as exc:
        raise StreamError(exc.code, f"{path}: {exc.message}") from exc


def _sha256(value: Any, path: str) -> None:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise StreamError("invalid_event", f"{path} must be a lowercase SHA-256 digest")


def _json_value(value: Any, path: str) -> None:
    """The envelope JSON check already validates fields with no narrower type."""


_FieldValidators = dict[str, Callable[[Any, str], None]]
_PAYLOAD_FIELDS: dict[EventKind, tuple[_FieldValidators, _FieldValidators]] = {
    EventKind.PROGRESS: (
        {"completed": _nonnegative_number, "unit": _text},
        {"total": _nonnegative_number, "label": _text},
    ),
    EventKind.MEASUREMENT: (
        {
            "objective_id": _identifier,
            "value": _measurement_value,
            "unit": _text,
            "split": _identifier,
            "measurement_kind": _identifier,
            "evidence_id": _identifier,
        },
        {
            "candidate_id": _identifier,
            "seed_id": _identifier,
            "cohort": _identifier,
            "availability": _availability,
        },
    ),
    EventKind.CANDIDATE: (
        {
            "candidate_id": _identifier,
            "parent_revision": _identifier,
            "candidate_revision": _identifier,
            "phase": _identifier,
        },
        {
            "hypothesis": _text,
            "lane": _identifier,
            "decision": _identifier,
            "artifact_id": _identifier,
            "diff_artifact_id": _identifier,
        },
    ),
    EventKind.ARTIFACT: (
        {"artifact_id": _identifier, "title": _text},
        {"media_type": _text, "content": _json_value, "sha256": _sha256},
    ),
    EventKind.PHASE: (
        {"state": _identifier},
        {"label": _text},
    ),
    EventKind.DERIVED: (
        {
            "box_id": _identifier,
            "box_revision": _positive_integer,
            "value": _json_value,
            "source_stream_id": _source_stream_id,
            "source_cursor": _positive_integer,
        },
        {},
    ),
    EventKind.EXTENSION: (
        {"schema_id": _identifier, "data": _json_value},
        {},
    ),
}
