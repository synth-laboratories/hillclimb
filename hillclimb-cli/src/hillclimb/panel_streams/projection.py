"""Read-side projection shared by panel viewers (SYN-6234)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .contracts import EventKind, StreamError, validate_stream_id
from .store import validate_identifier
from .views import DEFAULT_PANEL_VIEWS, PanelView, parse_panel_views

__all__ = [
    "PanelDefinition",
    "PanelProjection",
    "PanelRow",
    "TemperPanelReading",
    "source_health",
    "temper_context",
    "temper_key",
    "temper_order",
]

_TEMPER_STATUS_SCHEMA = "hillclimb.temper-status.v1"
_SOURCE_METADATA_SCHEMAS = frozenset(
    {"hillclimb.gateway-source-binding.v1", "hillclimb.source-health.v1"}
)
_TEMPER_STATUS_FIELDS = frozenset(
    {"box_id", "box_revision", "state", "source_stream_id", "source_cursor"}
)
_TEMPER_STATES = frozenset(
    {"pending", "armed", "triggered", "exhausted", "completed", "error"}
)


@dataclass(frozen=True, slots=True)
class PanelDefinition:
    panel_id: str
    revision: int
    title: str
    stream_ids: tuple[str, ...]
    columns: tuple[str, ...]
    views: tuple[PanelView, ...] = DEFAULT_PANEL_VIEWS

    @classmethod
    def from_payload(cls, panel: Mapping[str, Any]) -> PanelDefinition:
        definition = panel.get("definition")
        revision = panel.get("revision")
        if (
            not isinstance(definition, Mapping)
            or type(revision) is not int
            or revision < 1
        ):
            raise StreamError(
                "invalid_panel", "Panel response requires a definition and revision"
            )
        panel_id = validate_identifier(panel.get("panel_id"), "panel_id")
        title = definition.get("title")
        if not isinstance(title, str) or not title.strip():
            raise StreamError("invalid_panel", "Panel title must be a nonempty string")
        stream_ids = definition.get("stream_ids")
        if not isinstance(stream_ids, list) or not stream_ids:
            raise StreamError(
                "invalid_panel", "Panel stream_ids must be a nonempty array"
            )
        columns = definition.get("columns", [])
        if not isinstance(columns, list) or any(
            not isinstance(column, str) or not column.strip() for column in columns
        ):
            raise StreamError(
                "invalid_panel", "Panel columns must be an array of field names"
            )
        return cls(
            panel_id,
            revision,
            title,
            tuple(map(validate_stream_id, stream_ids)),
            tuple(columns),
            parse_panel_views(definition),
        )


@dataclass(frozen=True, slots=True)
class PanelRow:
    stream_id: str
    row_id: str
    kind: EventKind
    fields: Mapping[str, Any]
    cursor: int

    @property
    def key(self) -> tuple[str, EventKind, str]:
        return self.stream_id, self.kind, self.row_id


@dataclass(frozen=True, slots=True)
class TemperPanelReading:
    current: Mapping[str, Any]
    sample: Mapping[str, Any] | None


@dataclass(frozen=True, slots=True)
class PanelProjection:
    definition: PanelDefinition
    cursor: int
    events: tuple[Mapping[str, Any], ...]
    rows: tuple[PanelRow, ...]
    temper: tuple[Mapping[str, Any], ...]
    truncated: bool
    has_more: bool
    temper_status: tuple[Mapping[str, Any], ...] = ()

    @property
    def temper_readings(self) -> tuple[TemperPanelReading, ...]:
        """Join one current lifecycle receipt and matching sample per Temper feeder."""
        samples = {temper_key(event): event for event in self.temper}
        current = dict(samples)
        for event in self.temper_status:
            _keep_current(current, event)
        readings = []
        for key, event in current.items():
            sample = samples.get(key)
            if (
                sample is not None
                and temper_order(sample)[:2] != temper_order(event)[:2]
            ):
                sample = None
            readings.append(TemperPanelReading(event, sample))
        return tuple(readings)

    @classmethod
    def from_payloads(
        cls,
        panel: Mapping[str, Any],
        snapshot: Mapping[str, Any],
    ) -> PanelProjection:
        """Project an ordered history window and retain the original event envelopes."""
        definition = PanelDefinition.from_payload(panel)
        cursor = snapshot.get("cursor")
        events = snapshot.get("events")
        if type(cursor) is not int or cursor < 0 or not isinstance(events, list):
            raise StreamError(
                "invalid_snapshot", "Panel snapshot requires a cursor and events"
            )
        scope = frozenset(definition.stream_ids)
        previous_cursor = 0
        candidates: dict[tuple[str, str], PanelRow] = {}
        artifacts: dict[tuple[str, str], Mapping[str, Any]] = {}
        measurements: dict[
            tuple[str, str],
            dict[tuple[str, str, str, str | None, str | None], Mapping[str, Any]],
        ] = {}
        temper: dict[tuple[str, str, str], Mapping[str, Any]] = {}
        temper_status: dict[tuple[str, str, str], Mapping[str, Any]] = {}
        other_rows: list[PanelRow] = []
        for event in events:
            event_cursor = event["cursor"]
            stream_id = event["stream_id"]
            if not previous_cursor < event_cursor <= cursor or stream_id not in scope:
                raise StreamError(
                    "invalid_snapshot", "Panel event cursor or stream is out of scope"
                )
            previous_cursor = event_cursor
            kind = EventKind(event["kind"])
            payload = event["payload"]
            if kind == EventKind.CANDIDATE:
                key = stream_id, payload["candidate_id"]
                previous = candidates.get(key)
                fields = dict(payload)
                if previous is not None:
                    if (
                        previous.fields["candidate_revision"]
                        == payload["candidate_revision"]
                    ):
                        fields = dict(previous.fields) | fields
                    else:
                        measurements.pop(key, None)
                candidates[key] = PanelRow(
                    stream_id, key[1], kind, fields, event_cursor
                )
            elif kind == EventKind.ARTIFACT:
                artifacts[stream_id, payload["artifact_id"]] = payload
            elif kind == EventKind.MEASUREMENT and "candidate_id" in payload:
                key = stream_id, payload["candidate_id"]
                dimension = (
                    payload["objective_id"],
                    payload["split"],
                    payload["measurement_kind"],
                    payload.get("seed_id"),
                    payload.get("cohort"),
                )
                measurements.setdefault(key, {})[dimension] = payload
            elif kind == EventKind.DERIVED:
                _keep_current(temper, event)
            elif kind == EventKind.EXTENSION and _is_temper_status(payload):
                _keep_current(temper_status, event)
            other_rows.append(
                PanelRow(stream_id, event["event_id"], kind, payload, event_cursor)
            )

        rows = []
        for key, row in candidates.items():
            fields = dict(row.fields)
            artifact = artifacts.get((row.stream_id, fields.get("artifact_id")))
            if artifact is not None:
                fields["artifact"] = artifact
            diff = artifacts.get((row.stream_id, fields.get("diff_artifact_id")))
            if diff is not None:
                fields["diff_artifact"] = diff
            candidate_measurements = measurements.get(key)
            if candidate_measurements:
                fields["measurements"] = list(candidate_measurements.values())
            rows.append(
                PanelRow(row.stream_id, row.row_id, row.kind, fields, row.cursor)
            )
        candidate_streams = {row.stream_id for row in rows}
        rows.extend(
            row
            for row in other_rows
            if row.stream_id not in candidate_streams
            and row.kind != EventKind.DERIVED
            and not (
                row.kind == EventKind.EXTENSION
                and (
                    row.fields.get("schema_id") == _TEMPER_STATUS_SCHEMA
                    or row.fields.get("schema_id") in _SOURCE_METADATA_SCHEMAS
                )
            )
        )

        return cls(
            definition=definition,
            cursor=cursor,
            events=tuple(events),
            rows=tuple(rows),
            temper=tuple(temper.values()),
            truncated=snapshot.get("truncated", False) is True,
            has_more=snapshot.get("has_more", False) is True,
            temper_status=tuple(temper_status.values()),
        )


def source_health(event: Mapping[str, Any]) -> Mapping[str, Any] | None:
    if event["kind"] != EventKind.EXTENSION:
        return None
    payload = event["payload"]
    if payload.get("schema_id") != "hillclimb.source-health.v1":
        return None
    data = payload.get("data")
    if not isinstance(data, Mapping) or data.get("state") not in (
        "unavailable", "available"
    ):
        return None
    return data


def temper_context(event: Mapping[str, Any]) -> Mapping[str, Any]:
    payload = event["payload"]
    return payload["data"] if event["kind"] == EventKind.EXTENSION else payload


def temper_key(event: Mapping[str, Any]) -> tuple[str, str, str]:
    context = temper_context(event)
    return event["stream_id"], context["source_stream_id"], context["box_id"]


def temper_order(event: Mapping[str, Any]) -> tuple[int, int, int]:
    context = temper_context(event)
    return context["box_revision"], context["source_cursor"], event["cursor"]


def _keep_current(
    by_feeder: dict[tuple[str, str, str], Mapping[str, Any]], event: Mapping[str, Any]
) -> None:
    key = temper_key(event)
    previous = by_feeder.get(key)
    if previous is None or temper_order(previous) < temper_order(event):
        by_feeder[key] = event


def _is_temper_status(payload: Mapping[str, Any]) -> bool:
    if payload.get("schema_id") != _TEMPER_STATUS_SCHEMA:
        return False
    data = payload.get("data")
    if not isinstance(data, Mapping):
        return False
    fields = data.keys()
    if not _TEMPER_STATUS_FIELDS <= fields <= (_TEMPER_STATUS_FIELDS | {"error"}):
        return False
    state = data["state"]
    if not isinstance(state, str) or state not in _TEMPER_STATES:
        return False
    if type(data["box_revision"]) is not int or data["box_revision"] < 1:
        return False
    if type(data["source_cursor"]) is not int or data["source_cursor"] < 0:
        return False
    if "error" in data and (
        not isinstance(data["error"], str) or not data["error"].strip()
    ):
        return False
    try:
        validate_identifier(data["box_id"], "box_id")
        validate_stream_id(data["source_stream_id"])
    except StreamError:
        return False
    return True
