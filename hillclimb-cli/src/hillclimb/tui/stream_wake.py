"""Wire parsers and Temper Box wake consumer for synth-v1 SSE streams.

Split from `stream_parsers.py` to satisfy the SynthStyle <= 800 LOC module ceiling.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Mapping
from typing import Any, Literal

from ..temper_boxes import (
    MAX_TEMPER_DELIVERY_RECEIPTS,
    NotifyUserIntent,
    OwnerKind,
    TemperBoxValidationError,
    WakeAgentIntent,
    parse_owner_kind,
)
from ..tui_model import (
    LiveSlotProgress,
    RunObservation,
    TemperBoxSnapshot,
    optional_finite_float,
    optional_non_negative_int,
)
from .models import TemperSummary
from .sse_transport import SseFrame

__all__ = [
    "ServerTemperBoxWakeConsumer",
    "parse_live_slot_list",
    "parse_live_slot_progress",
    "parse_temper_box_snapshot",
    "parse_temper_summary",
]


def _pick_opt_str(raw: Mapping[str, Any], key: str, fallback: str | None) -> str | None:
    if key not in raw:
        return fallback
    val = raw.get(key)
    return val.strip() if isinstance(val, str) and val.strip() else None


def _pick_non_empty_str(raw: Mapping[str, Any], key: str, fallback: str) -> str:
    val = raw.get(key)
    return val.strip() if isinstance(val, str) and val.strip() else fallback


def _pick_opt_int(raw: Mapping[str, Any], key: str, prefix: str, fb: Any) -> int | None:
    fb_val = getattr(fb, key) if fb is not None else None
    return optional_non_negative_int(raw.get(key), field_name=f"{prefix}.{key}") if key in raw else fb_val


def _pick_req_int(raw: Mapping[str, Any], key: str, prefix: str, default: int) -> int:
    parsed = optional_non_negative_int(raw.get(key), field_name=f"{prefix}.{key}")
    return parsed if parsed is not None else default


def _pick_opt_float(raw: Mapping[str, Any], key: str, prefix: str, fb: Any) -> float | None:
    fb_val = getattr(fb, key) if fb is not None else None
    return optional_finite_float(raw.get(key), field_name=f"{prefix}.{key}") if key in raw else fb_val


def parse_live_slot_progress(
    raw: Mapping[str, Any], *, fallback: LiveSlotProgress | None = None
) -> LiveSlotProgress:
    """Parse a wire `live_slots` item into a frozen `LiveSlotProgress`."""
    slot_tag = str(raw.get("slot_tag") or (fallback.slot_tag if fallback else "")).strip()
    if not slot_tag:
        raise ValueError("live_slot missing required slot_tag")
    model = _pick_non_empty_str(raw, "model", fallback.model if fallback else "")
    return LiveSlotProgress(
        slot_tag=slot_tag,
        model=model,
        role=_pick_non_empty_str(
            raw,
            "role",
            fallback.role if fallback else ("seed" if slot_tag == "seed" else "agent"),
        ),
        step=_pick_opt_int(raw, "step", "live_slot", fallback),
        elapsed_seconds=_pick_opt_float(raw, "elapsed_seconds", "live_slot", fallback),
        turns=_pick_req_int(raw, "turns", "live_slot", fallback.turns if fallback else 0),
        input_tokens=_pick_opt_int(raw, "input_tokens", "live_slot", fallback),
        cached_tokens=_pick_opt_int(raw, "cached_tokens", "live_slot", fallback),
        output_tokens=_pick_opt_int(raw, "output_tokens", "live_slot", fallback),
        total_tokens=_pick_opt_int(raw, "total_tokens", "live_slot", fallback),
        cost_usd=_pick_opt_float(raw, "cost_usd", "live_slot", fallback),
        last_action=_pick_opt_str(raw, "last_action", fallback.last_action if fallback else None),
        public_score=_pick_opt_float(raw, "public_score", "live_slot", fallback),
        public_episodes=_pick_opt_int(raw, "public_episodes", "live_slot", fallback),
        public_attempt=_pick_opt_str(raw, "public_attempt", fallback.public_attempt if fallback else None),
        sandbox_id=_pick_opt_str(raw, "sandbox_id", fallback.sandbox_id if fallback else None),
        sandbox_backend=_pick_opt_str(raw, "sandbox_backend", fallback.sandbox_backend if fallback else None),
        sandbox_phase=_pick_opt_str(raw, "sandbox_phase", fallback.sandbox_phase if fallback else None),
    )


def parse_live_slot_list(raw: object) -> tuple[LiveSlotProgress, ...]:
    """Parse a wire list of `live_slots` dicts into a bounded tuple."""
    if not isinstance(raw, list):
        return ()
    return tuple(
        parse_live_slot_progress(entry)
        for entry in raw[:32]
        if isinstance(entry, Mapping) and str(entry.get("slot_tag") or "").strip()
    )


def parse_temper_box_snapshot(
    raw: Mapping[str, Any], *, fallback: TemperBoxSnapshot | None = None
) -> TemperBoxSnapshot:
    """Parse a wire Temper Box payload into a frozen `TemperBoxSnapshot`."""
    box_id = str(raw.get("box_id") or raw.get("id") or (fallback.box_id if fallback else "")).strip()
    if not box_id:
        raise ValueError("temper_box missing required box_id")
    template = str(raw.get("template") or (fallback.template if fallback else "")).strip()
    if not template:
        raise ValueError(f"temper_box {box_id!r} missing required template")
    name = str(
        raw.get("name") or raw.get("title") or (fallback.name if fallback else template)
    ).strip() or template

    owner_kind = _pick_non_empty_str(raw, "owner_kind", fallback.owner_kind if fallback else "system")
    owner_id = _pick_non_empty_str(raw, "owner_id", fallback.owner_id if fallback else owner_kind)
    raw_actions = raw.get("actions")
    if "actions" not in raw:
        actions: tuple[Any, ...] = fallback.actions if fallback is not None else ()
    elif isinstance(raw_actions, (list, tuple)):
        actions = tuple(raw_actions)
    elif isinstance(raw_actions, str) and raw_actions.strip():
        actions = (raw_actions.strip(),)
    else:
        actions = ()

    raw_params = raw.get("params")
    params: Mapping[str, Any] = (
        (dict(raw_params) if isinstance(raw_params, Mapping) else {})
        if "params" in raw
        else (dict(fallback.params) if fallback is not None else {})
    )
    lo_raw = raw.get("last_output")
    if "last_output" not in raw:
        last_output: str | Mapping[str, Any] | None = fallback.last_output if fallback else None
    elif isinstance(lo_raw, Mapping):
        last_output = dict(lo_raw)
    elif isinstance(lo_raw, str):
        last_output = lo_raw
    else:
        last_output = None

    raw_cursor = raw.get("state_cursor")
    if "state_cursor" not in raw:
        state_cursor: Mapping[str, Any] = dict(fallback.state_cursor) if fallback is not None else {}
    elif isinstance(raw_cursor, Mapping):
        state_cursor = dict(raw_cursor)
    else:
        state_cursor = {}

    raw_storage = raw.get("storage")
    if isinstance(raw_storage, str) and raw_storage in {"gateway", "local_tui"}:
        storage: Literal["gateway", "local_tui"] = raw_storage  # type: ignore[assignment]
    elif fallback is not None:
        storage = fallback.storage
    else:
        storage = "gateway"

    return TemperBoxSnapshot(
        box_id=box_id,
        name=name,
        template=template,
        run_id=_pick_opt_str(raw, "run_id", fallback.run_id if fallback else None),
        owner_kind=owner_kind,
        owner_id=owner_id,
        updated_by=_pick_opt_str(raw, "updated_by", fallback.updated_by if fallback else None),
        revision=_pick_req_int(raw, "revision", "temper_box", fallback.revision if fallback else 1),
        phase=_pick_non_empty_str(raw, "phase", fallback.phase if fallback else "armed"),
        fire_count=_pick_req_int(raw, "fire_count", "temper_box", fallback.fire_count if fallback else 0),
        max_fires=_pick_opt_int(raw, "max_fires", "temper_box", fallback),
        cooldown_seconds=_pick_opt_float(raw, "cooldown_seconds", "temper_box", fallback),
        actions=actions,
        params=params,
        last_fired_at=_pick_opt_str(raw, "last_fired_at", fallback.last_fired_at if fallback else None),
        last_evaluated_at=_pick_opt_str(raw, "last_evaluated_at", fallback.last_evaluated_at if fallback else None),
        last_output=last_output,
        last_sample=_pick_opt_str(raw, "last_sample", fallback.last_sample if fallback else None),
        last_sample_at_epoch_s=_pick_opt_float(raw, "last_sample_at_epoch_s", "temper_box", fallback),
        storage=storage,
        state_cursor=state_cursor,
    )


def parse_temper_summary(
    raw: Mapping[str, Any], *, fallback: TemperSummary | None = None
) -> TemperSummary | None:
    """Parse a Temper state payload into a frozen `TemperSummary`, or `None` if absent."""
    phase = _pick_non_empty_str(raw, "phase", fallback.phase if fallback else "")
    if not phase:
        return None
    raw_seq = raw.get("seq") if raw.get("seq") is not None else raw.get("temper_seq")
    seq_opt = optional_non_negative_int(raw_seq, field_name="temper.seq")
    return TemperSummary(
        phase=phase,
        seq=seq_opt if seq_opt is not None else (fallback.seq if fallback else 0),
        active_lanes=_pick_req_int(raw, "active_lanes", "temper", fallback.active_lanes if fallback else 0),
        settled=_pick_req_int(raw, "settled", "temper", fallback.settled if fallback else 0),
        dispatched=_pick_req_int(raw, "dispatched", "temper", fallback.dispatched if fallback else 0),
        stop_reason=_pick_opt_str(raw, "stop_reason", fallback.stop_reason if fallback else None),
        warm_forks=_pick_opt_int(raw, "warm_forks", "temper", fallback),
        machine_family=_pick_opt_str(raw, "machine_family", fallback.machine_family if fallback else None),
    )


class ServerTemperBoxWakeConsumer:
    """Consumes server-emitted `temper_box.fired` frames with `firing_id` deduplication."""

    def __init__(self, receipts: tuple[str, ...] = ()) -> None:
        self._seen: dict[str, None] = dict.fromkeys(receipts[-MAX_TEMPER_DELIVERY_RECEIPTS:])

    def receipts(self) -> tuple[str, ...]:
        """Return retained firing receipt keys in insertion order."""
        return tuple(self._seen)

    @staticmethod
    def _firing_id(data: Mapping[str, Any]) -> str:
        payload = data.get("payload")
        body = payload if isinstance(payload, Mapping) else data
        return str(body.get("firing_id") or body.get("receipt_id") or data.get("event_id") or "").strip()

    @staticmethod
    def snapshot_frames(
        observation: RunObservation, after_sequence: int, *, previous: RunObservation | None = None,
    ) -> tuple[SseFrame, ...]:
        """Recover firing events from a refreshed snapshot, including new events at a Cloud tie."""
        seen_at_boundary: set[str] | None = None
        if (
            observation.sparse_event_sequences and previous is not None and previous.event_seq == after_sequence
            and previous.summary.qualified_run_id == observation.summary.qualified_run_id
        ):
            seen_at_boundary = {
                ServerTemperBoxWakeConsumer._firing_id(row)
                for row in previous.temper_firing_events if row.get("sequence") == after_sequence
            }
        frames = []
        for row in observation.temper_firing_events:
            seq = row.get("sequence")
            if type(seq) is not int or seq > observation.event_seq or seq < after_sequence:
                continue
            if seq == after_sequence:
                firing_id = ServerTemperBoxWakeConsumer._firing_id(row)
                if seen_at_boundary is None or not firing_id or firing_id in seen_at_boundary:
                    continue
            frames.append(SseFrame(id_seq=seq, event="event", data=dict(row), received_at_epoch_s=time.time()))
        return tuple(frames)

    def consume_frame(
        self, frame: SseFrame, *, source_reference: str | None = None
    ) -> tuple[list[tuple[str, NotifyUserIntent]], list[tuple[str, WakeAgentIntent]]]:
        """Extract deduplicated operator notifications and wakes from a `temper_box.fired` frame."""
        if frame.event == "milestone":
            return [], []
        raw_kind = str(frame.data.get("kind") or frame.data.get("original_kind") or "").strip()
        if raw_kind != "temper_box.fired":
            return [], []
        payload = frame.data.get("payload")
        body: Mapping[str, Any] = payload if isinstance(payload, Mapping) else frame.data
        dedup_key = self._firing_id(frame.data)
        if not dedup_key:
            return [], []
        receipt = hashlib.sha256(json.dumps([source_reference, dedup_key]).encode()).hexdigest()
        if receipt in self._seen:
            return [], []

        box_id = str(body.get("box_id") or "").strip()
        run_id_raw = frame.data.get("run_id") or body.get("run_id")
        run_id = str(run_id_raw).strip() if isinstance(run_id_raw, str) and run_id_raw.strip() else None
        template = str(body.get("template") or "").strip()
        title = str(body.get("title") or template or box_id or "TemperBox").strip()
        route = str(body.get("route") or "").strip()
        output = body.get("output") if isinstance(body.get("output"), Mapping) else {}
        summary = str(body.get("summary") or "").strip()

        notifications: list[tuple[str, NotifyUserIntent]] = []
        wakes: list[tuple[str, WakeAgentIntent]] = []
        raw_intents = body.get("intents")
        if not isinstance(raw_intents, list):
            return notifications, wakes

        for entry in raw_intents:
            if not isinstance(entry, Mapping):
                continue
            ikind = str(entry.get("kind") or "").strip()
            if ikind == "notify_user":
                notifications.append((
                    title,
                    NotifyUserIntent(
                        box_id=str(entry.get("box_id") or box_id),
                        run_id=run_id,
                        template=str(entry.get("template") or template),
                        title=str(entry.get("title") or title),
                        message=str(entry.get("message") or summary),
                        severity=str(entry.get("severity") or "info"),
                        payload=dict(output),
                    ),
                ))
            elif ikind == "wake_agent" and route != "run_inbox":
                raw_owner = entry.get("target_owner_kind") or body.get("recipient_kind") or OwnerKind.PI_AGENT
                try:
                    owner_kind = parse_owner_kind(raw_owner)
                except TemperBoxValidationError:
                    owner_kind = OwnerKind.PI_AGENT
                try:
                    fire_count = int(entry.get("fire_count") or body.get("fire_count") or 1)
                    max_fires = int(entry.get("max_fires") or max(1, fire_count))
                except (TypeError, ValueError, OverflowError):
                    continue
                prompt = str(entry.get("prompt") or f"[TemperBox:{template}] {title}: {summary}").strip()
                wakes.append((
                    title,
                    WakeAgentIntent(
                        box_id=str(entry.get("box_id") or box_id),
                        run_id=run_id,
                        template=str(entry.get("template") or template),
                        title=str(entry.get("title") or title),
                        target_owner_kind=owner_kind,
                        target_owner_id=str(entry.get("target_owner_id") or body.get("recipient_id") or "pi"),
                        prompt=prompt,
                        fire_count=fire_count,
                        max_fires=max_fires,
                        payload=dict(output),
                    ),
                ))
        if notifications or wakes:
            self._seen[receipt] = None
            while len(self._seen) > MAX_TEMPER_DELIVERY_RECEIPTS:
                self._seen.pop(next(iter(self._seen)))
        return notifications, wakes
