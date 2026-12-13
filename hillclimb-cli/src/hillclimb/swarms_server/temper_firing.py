"""Durable Temper Box firing identity and outbox projections."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional

from ..temper_boxes import BoxPhase, OwnerKind, parse_owner_kind
from .store_schema import dumps_json

__all__ = [
    "ROUTE_OPERATOR_EVENT_STREAM",
    "ROUTE_RUN_INBOX",
    "FiringProjectionError",
    "PendingTemperFiringRecord",
    "TemperBoxFiring",
    "compute_firing_id",
    "decode_firing_row",
    "migrate_firing_outbox",
    "resolve_wake_route",
]

ROUTE_RUN_INBOX = "run_inbox"
ROUTE_OPERATOR_EVENT_STREAM = "operator_event_stream"


def compute_firing_id(box_id: str, trigger_event_id: str) -> str:
    """Return the durable firing identity for one box and trigger."""
    digest = hashlib.sha256(f"{box_id}:{trigger_event_id}".encode("utf-8")).hexdigest()[:22]
    return f"fir_{digest}"


def resolve_wake_route(recipient_kind: OwnerKind) -> str:
    if recipient_kind is OwnerKind.AR_WORKER:
        return ROUTE_RUN_INBOX
    return ROUTE_OPERATOR_EVENT_STREAM


@dataclass(frozen=True, slots=True)
class TemperBoxFiring:
    """Durable, idempotent record of one server-evaluated Temper Box firing and wake route."""

    firing_id: str
    box_id: str
    run_id: Optional[str]
    trigger_event_id: str
    receipt_id: Optional[str]
    recipient_kind: OwnerKind
    recipient_id: str
    route: str
    payload: Mapping[str, Any]
    fired_at_epoch_s: float
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "firing_id": self.firing_id,
            "box_id": self.box_id,
            "run_id": self.run_id,
            "trigger_event_id": self.trigger_event_id,
            "receipt_id": self.receipt_id,
            "recipient_kind": self.recipient_kind.value,
            "recipient_id": self.recipient_id,
            "route": self.route,
            "payload": dict(self.payload),
            "fired_at_epoch_s": self.fired_at_epoch_s,
            "created_at": self.created_at,
        }


class FiringProjectionError(ValueError):
    """A retained firing cannot authorize an event or wake delivery."""


@dataclass(frozen=True, slots=True)
class PendingTemperFiringRecord:
    firing_id: str
    run_id: str | None
    firing_json: str
    box_json: str

    def decode(self) -> PendingTemperFiring:
        try:
            fields = json.loads(self.firing_json)
            box = json.loads(self.box_json)
            if not isinstance(fields, dict) or not isinstance(box, dict):
                raise TypeError("Firing and box snapshots must be objects")
            fields["recipient_kind"] = OwnerKind(fields["recipient_kind"])
            firing = TemperBoxFiring(**fields)
            BoxPhase(box.get("phase"))
            if (
                not isinstance(firing.created_at, str) or not firing.created_at.isascii()
                or datetime.fromisoformat(firing.created_at).tzinfo is None
            ):
                raise ValueError("Expected a firing observation time with a time zone")
            if not isinstance(firing.box_id, str) or not isinstance(firing.trigger_event_id, str):
                raise TypeError("Box and trigger identities must be strings")
            expected_id = compute_firing_id(firing.box_id, firing.trigger_event_id)
            # Reject values that cannot be written to the gateway's strict JSON journal.
            dumps_json((fields, box))
        except (KeyError, TypeError, ValueError, RecursionError) as error:
            raise FiringProjectionError("Unreadable Temper Box firing snapshot") from error

        if (
            not self.run_id or firing.run_id != self.run_id or box.get("run_id") != self.run_id
            or firing.firing_id != self.firing_id or self.firing_id != expected_id
            or box.get("box_id") != firing.box_id
        ):
            raise FiringProjectionError("Temper Box firing disagrees with its retained identity")
        if (
            firing.route != resolve_wake_route(firing.recipient_kind)
            or box.get("owner_kind") != firing.recipient_kind.value
            or not isinstance(firing.recipient_id, str) or box.get("owner_id") != firing.recipient_id
        ):
            raise FiringProjectionError("Temper Box firing disagrees with its retained recipient")
        payload = firing.payload
        if (
            not isinstance(payload, dict) or not isinstance(payload.get("summary"), str)
            or not isinstance(payload.get("intents"), list) or not isinstance(payload.get("output"), dict)
            or (payload.get("wake_prompt") is not None and not isinstance(payload["wake_prompt"], str))
            or not isinstance(box.get("template"), str) or not isinstance(box.get("title"), str)
            or type(box.get("revision")) is not int or box["revision"] < 1
            or type(box.get("fire_count")) is not int or box["fire_count"] < 1
            or (firing.receipt_id is not None and not isinstance(firing.receipt_id, str))
            or type(firing.fired_at_epoch_s) not in (float, int)
            or not 0 <= firing.fired_at_epoch_s < float("inf")
        ):
            raise FiringProjectionError("Incomplete Temper Box firing evidence")
        return PendingTemperFiring(firing, box)


@dataclass(frozen=True, slots=True)
class PendingTemperFiring:
    firing: TemperBoxFiring
    box: Mapping[str, Any]

    def event_payload(self) -> dict[str, Any]:
        firing = self.firing
        return {
            "firing_id": firing.firing_id, "trigger_event_id": firing.trigger_event_id,
            "receipt_id": firing.receipt_id, "box_id": firing.box_id,
            "template": self.box["template"], "title": self.box["title"],
            "revision": self.box["revision"], "phase": self.box["phase"],
            "fire_count": self.box["fire_count"], "recipient_kind": firing.recipient_kind.value,
            "recipient_id": firing.recipient_id, "route": firing.route,
            "summary": firing.payload["summary"], "intents": firing.payload["intents"],
            "output": firing.payload["output"], "fired_at": firing.fired_at_epoch_s,
            "box": dict(self.box),
        }


def decode_firing_row(row: sqlite3.Row) -> TemperBoxFiring:
    return TemperBoxFiring(
        firing_id=str(row["firing_id"]),
        box_id=str(row["box_id"]),
        run_id=str(row["run_id"]) if row["run_id"] is not None else None,
        trigger_event_id=str(row["trigger_event_id"]),
        receipt_id=str(row["receipt_id"]) if row["receipt_id"] is not None else None,
        recipient_kind=parse_owner_kind(str(row["recipient_kind"])),
        recipient_id=str(row["recipient_id"]),
        route=str(row["route"]),
        payload=json.loads(str(row["payload_json"])),
        fired_at_epoch_s=float(row["fired_at"]),
        created_at=str(row["created_at"]),
    )


def migrate_firing_outbox(conn: sqlite3.Connection) -> None:
    columns = conn.execute("PRAGMA table_info(temper_firing_outbox)").fetchall()
    if any(column["name"] == "run_id" for column in columns):
        return
    conn.execute("ALTER TABLE temper_firing_outbox ADD COLUMN run_id TEXT")
    # Use the original firing first. Deleting a box can cascade its old receipt
    # away, so those older rows need agreeing run and box identities in both snapshots.
    conn.execute("""
        UPDATE temper_firing_outbox AS pending
        SET run_id = COALESCE(
            (SELECT firing.run_id FROM temper_box_firings AS firing WHERE firing.firing_id = pending.firing_id),
            CASE WHEN json_valid(firing_json) AND json_valid(box_json) THEN
                CASE WHEN json_type(firing_json, '$.run_id') = 'text'
                     AND json_extract(firing_json, '$.run_id') = json_extract(box_json, '$.run_id')
                     AND json_extract(firing_json, '$.box_id') = json_extract(box_json, '$.box_id')
                     AND json_extract(firing_json, '$.firing_id') = firing_id
                THEN json_extract(firing_json, '$.run_id') END
            END
        )
    """)
