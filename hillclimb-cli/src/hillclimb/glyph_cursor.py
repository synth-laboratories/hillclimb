"""Tail a Glyph recording by (producer, epoch, seq) cursor.

A reader that follows a Glyph NDJSON recording keeps one position per (run, producer):
the producer's current epoch, the last applied seq and the epochs it has retired.

- Resume: a persisted cursor (`GlyphCursor.to_json` / `from_json`) restarts a tail; frames
  at or below it are dropped as late, so a reread from byte 0 applies nothing twice.
- Late frames: same epoch and seq at or below the cursor, or any frame of a retired epoch.
- New epoch: a producer whose journal was recreated starts a new epoch at seq 0; the
  cursor retires the old epoch and resets to the new one.
- Gap: a seq that skips ahead, a new epoch not starting at 0, or an unseen producer not
  starting at 0 means frames were missed. The tail never skips silently: it refreshes
  from the full recording and rebuilds the cursor from every frame.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any
from uuid import UUID

from .operator_glyph import OperatorError

__all__ = [
    "CURSOR_SCHEMA",
    "FrameDisposition",
    "GlyphCursor",
    "GlyphTail",
    "ProducerPosition",
    "TailBatch",
]

CURSOR_SCHEMA = "hillclimb.glyph-cursor.v1"

ProducerKey = tuple[UUID, UUID]  # (run_id, producer_id)


class FrameDisposition(Enum):
    APPLIED = "applied"
    LATE = "late"
    RESET = "reset"
    REFRESH_REQUIRED = "refresh_required"


@dataclass(frozen=True, slots=True)
class ProducerPosition:
    epoch: UUID
    seq: int
    retired: frozenset[UUID] = frozenset()


def _frame_invalid(message: str) -> OperatorError:
    return OperatorError("glyph_frame_invalid", message)


def _uuid_field(frame: Mapping[str, Any], name: str) -> UUID:
    value = frame.get(name)
    if not isinstance(value, str):
        raise _frame_invalid(f"Glyph frame field {name} is missing")
    try:
        return UUID(value)
    except ValueError as error:
        raise _frame_invalid(f"Glyph frame field {name} is not a UUID") from error


def _frame_position(frame: Mapping[str, Any]) -> tuple[ProducerKey, UUID, int]:
    seq = frame.get("seq")
    if type(seq) is not int or seq < 0:
        raise _frame_invalid("Glyph frame seq must be a nonnegative integer")
    key = (_uuid_field(frame, "run_id"), _uuid_field(frame, "producer_id"))
    return key, _uuid_field(frame, "epoch"), seq


@dataclass(slots=True)
class GlyphCursor:
    positions: dict[ProducerKey, ProducerPosition] = field(default_factory=dict)

    def classify(self, frame: Mapping[str, Any]) -> FrameDisposition:
        """What `observe` would do with `frame`, without moving the cursor."""
        key, epoch, seq = _frame_position(frame)
        position = self.positions.get(key)
        if position is None:
            return FrameDisposition.APPLIED if seq == 0 else FrameDisposition.REFRESH_REQUIRED
        if epoch == position.epoch:
            if seq <= position.seq:
                return FrameDisposition.LATE
            return (
                FrameDisposition.APPLIED
                if seq == position.seq + 1
                else FrameDisposition.REFRESH_REQUIRED
            )
        if epoch in position.retired:
            return FrameDisposition.LATE
        return FrameDisposition.RESET if seq == 0 else FrameDisposition.REFRESH_REQUIRED

    def observe(self, frame: Mapping[str, Any]) -> FrameDisposition:
        """Advance on an applied or reset frame; a gap leaves the cursor untouched."""
        disposition = self.classify(frame)
        key, epoch, seq = _frame_position(frame)
        if disposition is FrameDisposition.APPLIED:
            previous = self.positions.get(key)
            self.positions[key] = ProducerPosition(
                epoch, seq, previous.retired if previous else frozenset()
            )
        elif disposition is FrameDisposition.RESET:
            previous = self.positions[key]
            self.positions[key] = ProducerPosition(
                epoch, 0, previous.retired | {previous.epoch}
            )
        return disposition

    @classmethod
    def rebuild(cls, frames: Iterable[Mapping[str, Any]]) -> GlyphCursor:
        """The cursor after a full recording; the last epoch seen per producer is current."""
        epochs: dict[ProducerKey, list[UUID]] = {}
        highest: dict[tuple[ProducerKey, UUID], int] = {}
        for frame in frames:
            key, epoch, seq = _frame_position(frame)
            order = epochs.setdefault(key, [])
            if epoch in order:
                order.remove(epoch)
            order.append(epoch)
            highest[(key, epoch)] = max(seq, highest.get((key, epoch), seq))
        return cls(
            {
                key: ProducerPosition(
                    order[-1], highest[(key, order[-1])], frozenset(order[:-1])
                )
                for key, order in epochs.items()
            }
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": CURSOR_SCHEMA,
            "producers": [
                {
                    "run_id": str(run),
                    "producer_id": str(producer),
                    "epoch": str(position.epoch),
                    "seq": position.seq,
                    "retired": sorted(str(epoch) for epoch in position.retired),
                }
                for (run, producer), position in sorted(
                    self.positions.items(), key=lambda item: (str(item[0][0]), str(item[0][1]))
                )
            ],
        }

    @classmethod
    def from_json(cls, encoded: Mapping[str, Any]) -> GlyphCursor:
        try:
            if encoded["schema"] != CURSOR_SCHEMA:
                raise ValueError(f"expected {CURSOR_SCHEMA}")
            positions: dict[ProducerKey, ProducerPosition] = {}
            for row in encoded["producers"]:
                seq = row["seq"]
                if type(seq) is not int or seq < 0:
                    raise ValueError("seq must be a nonnegative integer")
                key = (UUID(row["run_id"]), UUID(row["producer_id"]))
                if key in positions:
                    raise ValueError("duplicate producer")
                epoch = UUID(row["epoch"])
                retired = frozenset(UUID(value) for value in row["retired"])
                if epoch in retired:
                    raise ValueError("current epoch is retired")
                positions[key] = ProducerPosition(epoch, seq, retired)
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            raise OperatorError(
                "glyph_cursor_invalid", f"Persisted Glyph cursor is invalid: {error}"
            ) from error
        return cls(positions)


@dataclass(frozen=True, slots=True)
class TailBatch:
    """New frames since the last poll; when `refreshed`, `frames` is the whole recording."""

    frames: tuple[Mapping[str, Any], ...]
    refreshed: bool
    late: int
    resets: int


class GlyphTail:
    """Follow one NDJSON Glyph recording with a byte offset and a (producer, epoch, seq) cursor."""

    def __init__(
        self,
        path: Path,
        cursor: GlyphCursor | None = None,
        *,
        on_refresh: Callable[[tuple[Mapping[str, Any], ...]], None] | None = None,
    ) -> None:
        self.path = Path(path)
        self.cursor = cursor or GlyphCursor()
        self._offset = 0
        self._on_refresh = on_refresh

    def _read(self, start: int) -> tuple[list[Mapping[str, Any]], int]:
        try:
            with self.path.open("rb") as handle:
                handle.seek(start)
                chunk = handle.read()
        except FileNotFoundError:
            return [], start
        except OSError as error:
            raise OperatorError(
                "glyph_io_failure", f"Could not read {self.path}: {error}", exit_code=75
            ) from error
        end = chunk.rfind(b"\n") + 1  # a partial final line waits for the next poll
        frames: list[Mapping[str, Any]] = []
        for line in chunk[:end].splitlines():
            if not line.strip():
                continue
            try:
                frame = json.loads(line)
            except ValueError as error:
                raise _frame_invalid(f"{self.path} has a malformed Glyph line") from error
            if not isinstance(frame, dict):
                raise _frame_invalid(f"{self.path} has a non-object Glyph line")
            frames.append(frame)
        return frames, start + end

    def _size(self) -> int:
        try:
            return self.path.stat().st_size
        except FileNotFoundError:
            return 0

    def refresh(self) -> TailBatch:
        """Reread the full recording and rebuild the cursor from every frame."""
        frames, self._offset = self._read(0)
        self.cursor = GlyphCursor.rebuild(frames)
        snapshot = tuple(frames)
        if self._on_refresh is not None:
            self._on_refresh(snapshot)
        return TailBatch(snapshot, refreshed=True, late=0, resets=0)

    def poll(self) -> TailBatch:
        if self._size() < self._offset:
            # The recording was truncated or recreated under us.
            return self.refresh()
        try:
            frames, offset = self._read(self._offset)
        except OperatorError as error:
            if error.code != "glyph_frame_invalid" or self._offset == 0:
                raise
            # A recreated recording that outgrew the old offset puts it mid-line;
            # a full reread either recovers or raises for a truly malformed file.
            return self.refresh()
        applied: list[Mapping[str, Any]] = []
        late = resets = 0
        for frame in frames:
            disposition = self.cursor.observe(frame)
            if disposition is FrameDisposition.REFRESH_REQUIRED:
                return self.refresh()
            if disposition is FrameDisposition.LATE:
                late += 1
                continue
            resets += disposition is FrameDisposition.RESET
            applied.append(frame)
        self._offset = offset
        return TailBatch(tuple(applied), refreshed=False, late=late, resets=resets)
