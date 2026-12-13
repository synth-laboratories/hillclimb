"""Append-only Glyph journal and stable identities for Temper events."""

from __future__ import annotations

import hashlib
import json
import struct
import threading
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from uuid import NAMESPACE_URL, UUID, uuid4

from ..operator_glyph import OperatorError

__all__ = [
    "GLYPH_SCHEMA",
    "GlyphJournal",
    "GlyphRecord",
    "NdjsonGlyphJournal",
    "TEMPER_PRODUCER",
    "declared_id",
    "run_uuid",
]


GLYPH_SCHEMA = "synth.trace-stream-event.v2"


TEMPER_PRODUCER = "hillclimb-temper"


def _uuid5(namespace: UUID, name: bytes) -> UUID:
    digest = bytearray(hashlib.sha1(namespace.bytes + name).digest()[:16])
    digest[6] = (digest[6] & 0x0F) | 0x50
    digest[8] = (digest[8] & 0x3F) | 0x80
    return UUID(bytes=bytes(digest))


def declared_id(kind: str, fields: Iterable[str]) -> UUID:
    """Length-prefixed SHA-256 of the fields, then UUIDv5 within the kind namespace."""
    namespace = _uuid5(NAMESPACE_URL, kind.encode("utf-8"))
    digest = hashlib.sha256()
    for item in fields:
        encoded = item.encode("utf-8")
        digest.update(struct.pack(">Q", len(encoded)))
        digest.update(encoded)
    return _uuid5(namespace, digest.digest())


def run_uuid(run_id: str) -> UUID:
    """Temper run IDs need not be UUIDs; derive a stable one when they are not."""
    try:
        return UUID(run_id)
    except ValueError:
        return declared_id("hillclimb-temper-run", [run_id])


@dataclass(frozen=True, slots=True)
class GlyphRecord:
    key: str
    subject_kind: str
    subject_key: str
    kind: str
    body: Mapping[str, object]


class GlyphJournal(Protocol):
    def append(self, record: GlyphRecord) -> bool:
        """Commit one record; False when its key was already committed."""
        ...


class NdjsonGlyphJournal:
    """A run-local Glyph recording with core's event identities; duplicates by key are dropped.

    The epoch names one recording file: reopening an existing file resumes its epoch and
    sequence, while a missing or empty file (a recreated recording) mints a new epoch so
    readers holding a cursor reset instead of dropping the new frames as late. Event IDs
    stay keyed by record, so dedupe on replay is unchanged.
    """

    def __init__(
        self, path: Path, *, run: UUID, producer: str = TEMPER_PRODUCER
    ) -> None:
        self.path = path
        self.run = run
        self.producer_id = declared_id("hillclimb-producer", [str(run), producer])
        self._lock = threading.Lock()
        self._seen: set[str] = set()
        self._seq = 0
        epochs: set[str] = set()
        if path.is_file():
            for number, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), 1
            ):
                if not line.strip():
                    continue
                try:
                    frame = json.loads(line)
                    event_id, frame_epoch = frame["event_id"], frame["epoch"]
                    if frame["producer_id"] != str(self.producer_id):
                        raise ValueError("foreign producer")
                    UUID(frame_epoch)
                except (KeyError, TypeError, ValueError) as error:
                    raise OperatorError(
                        "glyph_recording_invalid",
                        f"{path}:{number} is not a frame of this run's Temper producer",
                    ) from error
                self._seen.add(event_id)
                epochs.add(frame_epoch)
                self._seq += 1
        if len(epochs) > 1:
            raise OperatorError(
                "glyph_epoch_conflict",
                f"{path} holds {len(epochs)} epochs for one producer; it was appended across recreations",
            )
        self.epoch = UUID(epochs.pop()) if epochs else uuid4()

    def append(self, record: GlyphRecord) -> bool:
        event_id = str(
            declared_id("hillclimb-event", [str(self.producer_id), record.key])
        )
        with self._lock:
            if event_id in self._seen:
                return False
            line = json.dumps(
                {
                    "schema": GLYPH_SCHEMA,
                    "event_id": event_id,
                    "run_id": str(self.run),
                    "producer_id": str(self.producer_id),
                    "epoch": str(self.epoch),
                    "seq": self._seq,
                    "cause": None,
                    "delivery": "authoritative",
                    "subject": str(
                        declared_id(
                            record.subject_kind, [str(self.run), record.subject_key]
                        )
                    ),
                    "kind": record.kind,
                    "body": dict(record.body),
                },
                allow_nan=False,
                separators=(",", ":"),
            )
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")
            self._seen.add(event_id)
            self._seq += 1
            return True
