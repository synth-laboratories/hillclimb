"""Low-level SSE frame parser, sequence-gap cursor, and timestamp helpers (`SYN-6163`)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import math
import re
import time
from typing import TYPE_CHECKING, Any, Literal, Optional

from ..diagnostics_log import format_diagnostic_fields
from ..tui_model import (
    MAX_EVENT_ENTRIES,
    QualifiedCursor,
    QualifiedRunId,
    optional_non_negative_int,
    validate_source_name,
)

if TYPE_CHECKING:
    from ..tui_model import RunObservation

__all__ = [
    "CursorDisposition",
    "MAX_SSE_FRAME_BYTES",
    "ResyncRequired",
    "SseFrame",
    "SseFrameParseError",
    "SseFrameParser",
    "SseFrameTooLargeError",
    "SseProtocolError",
    "StreamCursor",
    "parse_canonical_sse_id",
    "parse_iso_timestamp_epoch_s",
]

MAX_SSE_FRAME_BYTES = 1_048_576 + 512
CursorDisposition = Literal["apply", "duplicate", "gap"]
_CANONICAL_SSE_ID_RE = re.compile(r"^([0-9]+)(?:\.([1-9]))?(?:\+([0-9]+))?$")
_LOGGER = logging.getLogger(__name__)


def parse_canonical_sse_id(raw_id: str | None) -> tuple[int, Optional[int], Optional[int]] | None:
    """Parse Core's canonical SSE ID grammar `<seq>[.<ms>][+<core_seq>]` into `(seq, milestone, core_seq)`."""
    if not isinstance(raw_id, str):
        return None
    match = _CANONICAL_SSE_ID_RE.fullmatch(raw_id.strip())
    if match is None:
        return None
    seq = int(match.group(1))
    milestone = int(match.group(2)) if match.group(2) is not None else None
    core_seq = int(match.group(3)) if match.group(3) is not None else None
    return seq, milestone, core_seq


class SseProtocolError(ValueError):
    """Base error raised when an SSE stream frame violates protocol invariants."""


class SseFrameTooLargeError(SseProtocolError):
    """Raised when an SSE frame exceeds `MAX_SSE_FRAME_BYTES` (1 MiB + 512 B)."""


class SseFrameParseError(SseProtocolError):
    """Raised when an SSE frame payload is invalid JSON or not a JSON object."""


@dataclass(frozen=True, slots=True)
class SseFrame:
    """Immutable parsed Server-Sent Event frame."""

    id_seq: Optional[int]
    event: str
    data: dict[str, Any]
    received_at_epoch_s: float
    event_id: Optional[str] = None

    @property
    def journal_id(self) -> str | None:
        value = self.data.get("event_id")
        return value.strip() or None if isinstance(value, str) else None

    @property
    def sequence(self) -> int | None:
        if self.id_seq is not None:
            return self.id_seq
        return optional_non_negative_int(self.data.get("sequence"), field_name="frame.sequence")

    def milestone_disposition(self, cursor: int) -> CursorDisposition:
        if self.event != "milestone" or self.event_id is None:
            return "apply"
        parsed = parse_canonical_sse_id(self.event_id)
        if parsed is None:
            return "apply"
        anchor_seq, milestone_sub, _ = parsed
        if milestone_sub is None:
            return "apply"
        if anchor_seq == cursor:
            return "apply"
        return "gap" if anchor_seq > cursor else "duplicate"

    def __post_init__(self) -> None:
        if self.id_seq is not None and (
            isinstance(self.id_seq, bool) or not isinstance(self.id_seq, int) or self.id_seq < 0
        ):
            raise ValueError(f"SseFrame.id_seq must be int >= 0 or None, got {self.id_seq!r}")
        if not isinstance(self.event, str) or not self.event.strip():
            raise ValueError("SseFrame.event must be non-empty")
        if not isinstance(self.data, dict):
            raise ValueError("SseFrame.data must be a dict")
        if not math.isfinite(self.received_at_epoch_s):
            raise ValueError(
                f"SseFrame.received_at_epoch_s must be finite, got {self.received_at_epoch_s!r}"
            )
        if self.event_id is not None and (not isinstance(self.event_id, str) or not self.event_id.strip()):
            raise ValueError(f"SseFrame.event_id must be non-empty string or None, got {self.event_id!r}")


@dataclass(frozen=True, slots=True)
class ResyncRequired:
    """Signal emitted when `StreamCursor` observes a sequence gap requiring a snapshot resync."""

    run_id: str
    expected_seq: int
    received_seq: int
    source_name: Optional[str] = None

    @property
    def qualified_run_id(self) -> Optional[QualifiedRunId]:
        if self.source_name is None:
            return None
        return QualifiedRunId(source_name=self.source_name, run_id=self.run_id)


class SseFrameParser:
    """Line-by-line incremental SSE frame parser enforcing a `MAX_SSE_FRAME_BYTES` frame cap."""

    def __init__(self, *, max_frame_bytes: int = MAX_SSE_FRAME_BYTES) -> None:
        if max_frame_bytes <= 0:
            raise ValueError(f"max_frame_bytes must be > 0, got {max_frame_bytes}")
        self._max_frame_bytes = int(max_frame_bytes)
        self._id_seq: Optional[int] = None
        self._event_id: Optional[str] = None
        self._event_name: str = "message"
        self._data_lines: list[str] = []
        self._frame_bytes: int = 0
        self._oversized: bool = False

    def reset(self) -> None:
        """Discard any partially buffered frame state."""
        self._id_seq = None
        self._event_id = None
        self._event_name = "message"
        self._data_lines.clear()
        self._frame_bytes = 0
        self._oversized = False

    def feed_line(
        self, raw_line: str, *, now_epoch_s: Optional[float] = None
    ) -> Optional[SseFrame]:
        """Consume one SSE text line and emit `SseFrame` when a blank delimiter completes it."""
        line = raw_line.rstrip("\r\n")
        if not line:
            if self._oversized or not self._data_lines:
                self.reset()
                return None
            raw_data = "\n".join(self._data_lines)
            id_seq = self._id_seq
            event_id = self._event_id
            event_name = self._event_name
            self.reset()
            try:
                parsed = json.loads(raw_data)
            except json.JSONDecodeError as exc:
                if _LOGGER.isEnabledFor(logging.WARNING):
                    _LOGGER.warning(
                        format_diagnostic_fields(
                            "sse.frame_parse_error",
                            source="sse",
                            code="invalid_json",
                            event_name=event_name,
                            event_id=event_id,
                            seq=id_seq,
                            reason=f"Malformed SSE JSON payload: {exc}",
                        )
                    )
                raise SseFrameParseError(f"Malformed SSE JSON payload: {exc}") from exc
            if not isinstance(parsed, dict):
                if _LOGGER.isEnabledFor(logging.WARNING):
                    _LOGGER.warning(
                        format_diagnostic_fields(
                            "sse.frame_parse_error",
                            source="sse",
                            code="non_object_payload",
                            event_name=event_name,
                            event_id=event_id,
                            seq=id_seq,
                            reason=f"SSE frame data must be a JSON object, got {type(parsed).__name__}",
                        )
                    )
                raise SseFrameParseError(
                    f"SSE frame data must be a JSON object, got {type(parsed).__name__}"
                )
            if id_seq is None and event_id is None:
                id_seq = optional_non_negative_int(parsed.get("sequence"), field_name="frame.sequence")
            ts = time.time() if now_epoch_s is None else float(now_epoch_s)
            frame = SseFrame(
                id_seq=id_seq,
                event=event_name,
                data=parsed,
                received_at_epoch_s=ts,
                event_id=event_id,
            )
            if event_name.strip().lower() == "error" and _LOGGER.isEnabledFor(logging.WARNING):
                err_code = str(parsed.get("code") or "stream_error").strip()
                err_detail = str(
                    parsed.get("detail") or parsed.get("message") or parsed.get("error") or err_code
                ).strip()
                _LOGGER.warning(
                    format_diagnostic_fields(
                        "sse.error_frame",
                        run_id=parsed.get("run_id"),
                        source="sse",
                        code=err_code,
                        reason=err_detail,
                        retryable=parsed.get("retryable"),
                        event_id=event_id,
                        seq=id_seq,
                    )
                )
            return frame

        if line.startswith(":"):
            return None
        if self._oversized:
            return None

        line_bytes = len(line.encode("utf-8")) + (1 if self._frame_bytes > 0 else 0)
        if self._frame_bytes + line_bytes > self._max_frame_bytes:
            total = self._frame_bytes + line_bytes
            self.reset()
            self._oversized = True
            if _LOGGER.isEnabledFor(logging.WARNING):
                _LOGGER.warning(
                    format_diagnostic_fields(
                        "sse.frame_too_large",
                        source="sse",
                        code="frame_too_large",
                        reason=f"SSE frame exceeded {self._max_frame_bytes} byte limit ({total} bytes)",
                        frame_bytes=total,
                        limit_bytes=self._max_frame_bytes,
                    )
                )
            raise SseFrameTooLargeError(
                f"SSE frame exceeded {self._max_frame_bytes} byte limit ({total} bytes)"
            )
        self._frame_bytes += line_bytes

        if line.startswith("id:"):
            raw_id = line[3:].strip()
            if raw_id and raw_id.isascii() and raw_id.isdigit():
                self._id_seq = int(raw_id)
                self._event_id = None
            else:
                self._id_seq = None
                self._event_id = raw_id or None
        elif line.startswith("event:"):
            self._event_name = line[6:].strip() or "message"
        elif line.startswith("data:"):
            value = line[5:]
            self._data_lines.append(value[1:] if value.startswith(" ") else value)
        return None

    def feed_lines(
        self, lines: Iterable[str], *, now_epoch_s: Optional[float] = None
    ) -> list[SseFrame]:
        """Consume an iterable of SSE lines and return all completed `SseFrame` objects."""
        frames: list[SseFrame] = []
        for raw_line in lines:
            frame = self.feed_line(raw_line, now_epoch_s=now_epoch_s)
            if frame is not None:
                frames.append(frame)
        return frames


class StreamCursor:
    """Tracks monotonic `last_seq` and opaque `event_id` independently per `(source_name, run_id)`."""

    def __init__(self) -> None:
        self._seq_by_key: dict[str, int] = {}
        self._event_id_by_key: dict[str, str] = {}
        self._journal_ids_by_key: dict[str, set[str]] = {}

    @staticmethod
    def _resolve_key(
        run_id: str | QualifiedRunId, *, source_name: Optional[str] = None
    ) -> tuple[str, Optional[str], str]:
        """Return `(internal_key, source_name, bare_run_id)` isolating source-qualified keys."""
        if isinstance(run_id, QualifiedRunId):
            if source_name is not None:
                validated_src = validate_source_name(source_name)
                if validated_src != run_id.source_name:
                    raise ValueError(
                        f"Conflicting source_name {validated_src!r} for QualifiedRunId {run_id.canonical!r}"
                    )
            return f"q:{run_id.canonical}", run_id.source_name, run_id.run_id
        cleaned = run_id.strip() if isinstance(run_id, str) else ""
        if not cleaned:
            raise ValueError("StreamCursor run_id must be non-empty")
        if source_name is not None:
            qid = QualifiedRunId(source_name=source_name, run_id=cleaned)
            return f"q:{qid.canonical}", qid.source_name, qid.run_id
        return f"r:{cleaned}", None, cleaned

    @staticmethod
    def _validate_seq(seq: int) -> int:
        if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0:
            raise ValueError(f"StreamCursor seq must be int >= 0, got {seq!r}")
        return seq

    def last_seq(
        self, run_id: str | QualifiedRunId, *, source_name: Optional[str] = None
    ) -> int:
        key, _, _ = self._resolve_key(run_id, source_name=source_name)
        return self._seq_by_key.get(key, 0)

    def last_event_id(
        self, run_id: str | QualifiedRunId, *, source_name: Optional[str] = None
    ) -> str:
        key, _, _ = self._resolve_key(run_id, source_name=source_name)
        opaque = self._event_id_by_key.get(key)
        if opaque is not None:
            return opaque
        return str(self._seq_by_key.get(key, 0))

    def qualified_cursor(self, source_name: str, run_id: str) -> QualifiedCursor:
        """Return an immutable `QualifiedCursor` snapshot for `(source_name, run_id)`."""
        qid = QualifiedRunId(source_name=source_name, run_id=run_id)
        key = f"q:{qid.canonical}"
        return QualifiedCursor(
            source_name=qid.source_name,
            run_id=qid.run_id,
            seq=self._seq_by_key.get(key, 0),
            event_id=self._event_id_by_key.get(key),
        )

    def seed(
        self,
        run_id: str | QualifiedRunId,
        seq: int,
        *,
        source_name: Optional[str] = None,
        event_id: Optional[str] = None,
    ) -> int:
        """Monotonically advance cursor from a snapshot `snapshot_seq`."""
        key, _, _ = self._resolve_key(run_id, source_name=source_name)
        validated = self._validate_seq(seq)
        prev = self._seq_by_key.get(key, 0)
        updated = max(prev, validated)
        self._seq_by_key[key] = updated
        if validated > prev:
            self._journal_ids_by_key.pop(key, None)
        if event_id is not None and event_id.strip() and validated >= prev:
            self._event_id_by_key[key] = event_id.strip()
        elif validated > prev:
            self._event_id_by_key.pop(key, None)
        return updated

    def seed_observation(self, observation: RunObservation, *, reference: str | None = None) -> None:
        reference = reference or observation.summary.run_reference
        seq = observation.event_seq
        if self.seed(reference, seq) != seq or not observation.sparse_event_sequences:
            return
        key, _, _ = self._resolve_key(reference)
        journal_ids = {entry.journal_id for entry in observation.events if entry.seq == seq and entry.journal_id}
        if journal_ids:
            seen = self._journal_ids_by_key.setdefault(key, set())
            seen.update(sorted(journal_ids - seen)[:MAX_EVENT_ENTRIES - len(seen)])

    def reset(
        self,
        run_id: str | QualifiedRunId,
        seq: int = 0,
        *,
        source_name: Optional[str] = None,
        event_id: Optional[str] = None,
    ) -> None:
        """Reset cursor for `(source_name, run_id)` (e.g. explicit reconnect or run switch)."""
        key, _, _ = self._resolve_key(run_id, source_name=source_name)
        validated = self._validate_seq(seq)
        self._journal_ids_by_key.pop(key, None)
        if validated == 0:
            self._seq_by_key.pop(key, None)
            self._event_id_by_key.pop(key, None)
        else:
            self._seq_by_key[key] = validated
            if event_id is not None and event_id.strip():
                self._event_id_by_key[key] = event_id.strip()
            else:
                self._event_id_by_key.pop(key, None)

    @staticmethod
    def _canonical_rank(event_id: Optional[str], fallback_seq: int) -> Optional[tuple[int, int, int]]:
        if event_id is not None and event_id.strip():
            parsed = parse_canonical_sse_id(event_id.strip())
            if parsed is not None:
                anchor_seq, milestone_sub, core_seq = parsed
                return (
                    anchor_seq,
                    milestone_sub if milestone_sub is not None else 0,
                    core_seq if core_seq is not None else -1,
                )
        if fallback_seq > 0:
            return (fallback_seq, 0, -1)
        return None

    def advance(
        self,
        run_id: str | QualifiedRunId,
        seq: Optional[int],
        *,
        source_name: Optional[str] = None,
        event_id: Optional[str] = None,
        allow_sparse: bool = False,
        journal_id: str | None = None,
    ) -> CursorDisposition:
        """Classify `seq` as `'apply'`, `'duplicate'`, or `'gap'`, advancing on `'apply'`."""
        key, resolved_source, bare_run_id = self._resolve_key(run_id, source_name=source_name)
        current = self._seq_by_key.get(key, 0)
        current_event_id = self._event_id_by_key.get(key)
        current_rank = self._canonical_rank(current_event_id, current)
        cleaned_event_id = event_id.strip() if event_id is not None and event_id.strip() else None
        incoming_rank = (
            self._canonical_rank(cleaned_event_id, seq if seq is not None else 0)
            if cleaned_event_id is not None
            else None
        )
        if seq is None:
            if cleaned_event_id is not None:
                if incoming_rank is not None:
                    if current_rank is not None and incoming_rank <= current_rank:
                        if _LOGGER.isEnabledFor(logging.WARNING):
                            _LOGGER.warning(
                                format_diagnostic_fields(
                                    "sse.cursor_rejected",
                                    run_id=bare_run_id,
                                    source=resolved_source or "sse",
                                    code="duplicate_or_out_of_order_cursor",
                                    reason=(
                                        f"rejected out-of-order or duplicate supplemental cursor "
                                        f"incoming_event_id={cleaned_event_id} <= current_event_id={current_event_id or current}"
                                    ),
                                    incoming_event_id=cleaned_event_id,
                                    current_event_id=current_event_id,
                                    current_seq=current,
                                )
                            )
                        return "duplicate"
                    if incoming_rank[0] > current:
                        self._seq_by_key[key] = incoming_rank[0]
                        self._journal_ids_by_key.pop(key, None)
                self._event_id_by_key[key] = cleaned_event_id
            return "apply"
        validated = self._validate_seq(seq)
        if validated < current:
            if _LOGGER.isEnabledFor(logging.WARNING):
                _LOGGER.warning(
                    format_diagnostic_fields(
                        "sse.cursor_rejected",
                        run_id=bare_run_id,
                        source=resolved_source or "sse",
                        code="out_of_order_sequence",
                        reason=f"rejected out-of-order SSE sequence {validated} < current {current}",
                        incoming_seq=validated,
                        current_seq=current,
                        incoming_event_id=cleaned_event_id,
                        current_event_id=current_event_id,
                    )
                )
            return "duplicate"
        if validated == current:
            advancing_canonical = (
                incoming_rank is not None
                and current_rank is not None
                and incoming_rank > current_rank
            )
            if advancing_canonical:
                if allow_sparse and journal_id:
                    seen = self._journal_ids_by_key.setdefault(key, set())
                    if len(seen) < MAX_EVENT_ENTRIES:
                        seen.add(journal_id)
            else:
                seen = self._journal_ids_by_key.get(key)
                if (
                    not allow_sparse
                    or not journal_id
                    or not seen
                    or journal_id in seen
                    or len(seen) >= MAX_EVENT_ENTRIES
                ):
                    if _LOGGER.isEnabledFor(logging.WARNING):
                        _LOGGER.warning(
                            format_diagnostic_fields(
                                "sse.cursor_rejected",
                                run_id=bare_run_id,
                                source=resolved_source or "sse",
                                code="duplicate_cursor",
                                reason=(
                                    f"rejected duplicate SSE cursor seq={validated} "
                                    f"incoming_event_id={cleaned_event_id} current_event_id={current_event_id}"
                                ),
                                incoming_seq=validated,
                                current_seq=current,
                                incoming_event_id=cleaned_event_id,
                                current_event_id=current_event_id,
                                journal_id=journal_id,
                            )
                        )
                    return "duplicate"
                seen.add(journal_id)
        else:
            if not allow_sparse and validated > current + 1:
                if _LOGGER.isEnabledFor(logging.WARNING):
                    _LOGGER.warning(
                        format_diagnostic_fields(
                            "sse.cursor_gap",
                            run_id=bare_run_id,
                            source=resolved_source or "sse",
                            code="sequence_gap",
                            reason=f"SSE sequence gap detected: expected {current + 1}, received {validated}",
                            expected_seq=current + 1,
                            received_seq=validated,
                            incoming_event_id=cleaned_event_id,
                        )
                    )
                return "gap"
            self._seq_by_key[key] = validated
            self._journal_ids_by_key.pop(key, None)
            if allow_sparse and journal_id:
                self._journal_ids_by_key[key] = {journal_id}
        if cleaned_event_id is not None:
            if incoming_rank is None or current_rank is None or incoming_rank >= current_rank:
                self._event_id_by_key[key] = cleaned_event_id
        else:
            self._event_id_by_key.pop(key, None)
        return "apply"

    def observe(
        self,
        run_id: str | QualifiedRunId,
        frame: SseFrame,
        *,
        source_name: Optional[str] = None,
        allow_sparse: bool = False,
    ) -> CursorDisposition:
        """Classify and advance cursor for a parsed `SseFrame`."""
        if frame.event == "milestone":
            current_seq = self.last_seq(run_id, source_name=source_name)
            milestone = frame.milestone_disposition(current_seq)
            if milestone != "apply":
                if _LOGGER.isEnabledFor(logging.WARNING):
                    _, resolved_source, bare_run_id = self._resolve_key(run_id, source_name=source_name)
                    _LOGGER.warning(
                        format_diagnostic_fields(
                            "sse.milestone_cursor_rejected",
                            run_id=bare_run_id,
                            source=resolved_source or "sse",
                            code=f"milestone_{milestone}",
                            reason=(
                                f"rejected milestone frame event_id={frame.event_id} "
                                f"against current_seq={current_seq} ({milestone})"
                            ),
                            event_id=frame.event_id,
                            current_seq=current_seq,
                        )
                    )
                return milestone
        return self.advance(
            run_id,
            frame.sequence,
            source_name=source_name,
            event_id=frame.event_id,
            allow_sparse=allow_sparse,
            journal_id=frame.journal_id,
        )

    def check_resync(
        self,
        run_id: str | QualifiedRunId,
        seq: Optional[int],
        *,
        source_name: Optional[str] = None,
        event_id: Optional[str] = None,
        allow_sparse: bool = False,
    ) -> tuple[CursorDisposition, Optional[ResyncRequired]]:
        """Classify `seq` and emit a `ResyncRequired` descriptor when a gap occurs."""
        key, resolved_source, bare_run_id = self._resolve_key(run_id, source_name=source_name)
        prev = self._seq_by_key.get(key, 0)
        disposition = self.advance(
            run_id, seq, source_name=source_name, event_id=event_id, allow_sparse=allow_sparse,
        )
        if disposition == "gap" and seq is not None:
            return disposition, ResyncRequired(
                run_id=bare_run_id, expected_seq=prev + 1, received_seq=seq, source_name=resolved_source,
            )
        return disposition, None

    def observe_and_check_resync(
        self,
        run_id: str | QualifiedRunId,
        frame: SseFrame,
        *,
        source_name: Optional[str] = None,
        allow_sparse: bool = False,
    ) -> tuple[CursorDisposition, Optional[ResyncRequired]]:
        """Classify a parsed `SseFrame` and emit `ResyncRequired` scoped to `(source_name, run_id)` on gap."""
        key, resolved_source, bare_run_id = self._resolve_key(run_id, source_name=source_name)
        prev = self._seq_by_key.get(key, 0)
        disposition = self.observe(run_id, frame, source_name=source_name, allow_sparse=allow_sparse)
        if disposition == "gap" and (seq := frame.sequence) is not None:
            return disposition, ResyncRequired(bare_run_id, prev + 1, seq, resolved_source)
        return disposition, None


def parse_iso_timestamp_epoch_s(raw: object) -> Optional[float]:
    """Parse an RFC3339/ISO-8601 timestamp into UTC epoch seconds, or `None` if absent."""
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()
