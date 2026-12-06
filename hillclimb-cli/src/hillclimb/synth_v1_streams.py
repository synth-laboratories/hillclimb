"""Event, output, message, Temper Box, and unified resource extractors for synth-v1."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Optional

from .ar_phase import ARPhase
from .private_services import PrivateServiceDirectory
from .scorer_readiness import ScorerReadinessDirectory
from .trial_comparisons import TrialComparisonDirectory
from .tui_model import (
    CommandReceipt,
    EventEntry,
    MAX_EVENT_ENTRIES,
    MAX_RUN_LIST_ITEMS,
    OutputArtifact,
    TemperBoxSnapshot,
    optional_finite_float,
    optional_non_negative_int,
)

__all__ = [
    "_PROGRESS_EVENT_KINDS",
    "_extract_events_from_synth_v1",
    "_extract_messages_as_inbox",
    "_extract_outputs_from_synth_v1",
    "_extract_temper_boxes",
    "_extract_temper_boxes_with_reported",
    "_parse_event_item",
    "extract_private_services_from_bundle",
    "extract_scorer_readiness_from_bundle",
    "extract_trial_comparisons_from_bundle",
]

_PROGRESS_EVENT_KINDS: frozenset[str] = frozenset(
    {
        "run.slot_progress",
        "slot_progress",
        "run.settled",
        "settled",
        "run.champion_promoted",
        "champion_promoted",
        "run.temper_transition",
        "temper_transition",
        "step.progress",
        "experiment.completed",
        "private_service.published",
        "private_service.ready",
        "private_service.invocation",
        "private_service.invocation_settled",
        "private_service.revoked",
        "private_service.teardown",
        "scorer.ready",
        "scorer.building",
        "ar_single.trial.completed",
        "trial.comparison",
    }
)


def _parse_event_item(item: Mapping[str, Any], *, fallback_seq: int) -> EventEntry:
    from .tui.stream_protocol import parse_live_slot_progress

    seq = item.get("sequence")
    seq_int = seq if isinstance(seq, int) and seq >= 0 else fallback_seq
    raw_kind = str(item.get("type") or item.get("kind") or item.get("milestone") or "event").strip()
    orig_kind = item.get("original_kind")
    orig_kind_clean = orig_kind.strip() if isinstance(orig_kind, str) and orig_kind.strip() else None
    if raw_kind.lower() == "unknown" and orig_kind_clean and orig_kind_clean.lower() != "unknown":
        kind = orig_kind_clean
    else:
        kind = raw_kind or "event"
    data = item.get("payload") if isinstance(item.get("payload"), Mapping) else {}

    def _pick(key: str) -> Any:
        val = data.get(key)
        return val if val is not None else item.get(key)

    parts: list[str] = []
    if (phase := ARPhase.parse(data)) is not None:
        parts.append(phase.name.lower().replace("_", " "))
    slot_tag = _pick("slot_tag")
    if isinstance(slot_tag, str) and slot_tag.strip():
        parts.append(slot_tag.strip())
    step = _pick("step")
    total_steps = _pick("total_steps")
    if isinstance(step, int) and not isinstance(step, bool):
        if isinstance(total_steps, int) and not isinstance(total_steps, bool) and total_steps > 0:
            parts.append(f"step {step}/{total_steps}")
        else:
            parts.append(f"step {step}")
    val_score = _pick("val_score")
    if isinstance(val_score, (int, float)) and not isinstance(val_score, bool):
        parts.append(f"score={float(val_score):.3f}")
    decision = _pick("decision")
    eval_status = _pick("eval_status")
    if isinstance(decision, str) and decision.strip():
        parts.append(decision.strip())
    elif isinstance(eval_status, str) and eval_status.strip():
        parts.append(eval_status.strip())
    slots = _pick("slots")
    if isinstance(slots, int) and not isinstance(slots, bool):
        parts.append(f"{slots} slots")
    rollouts = _pick("rollouts_completed")
    if isinstance(rollouts, int) and not isinstance(rollouts, bool):
        parts.append(f"rollouts={rollouts}")
    usage = item.get("usage") if isinstance(item.get("usage"), Mapping) else None
    tok = (
        usage.get("total_tokens")
        if usage is not None and isinstance(usage.get("total_tokens"), int)
        else _pick("total_tokens")
    )
    if isinstance(tok, int) and not isinstance(tok, bool):
        parts.append(f"tok={tok:,}")
    sb_id = _pick("sandbox_id")
    if isinstance(sb_id, str) and sb_id.strip():
        parts.append(f"sbx={sb_id.strip()}")
    revision = _pick("revision")
    if isinstance(revision, int) and not isinstance(revision, bool):
        parts.append(f"rev={revision}")
    reason = _pick("reason") or _pick("message") or _pick("summary")
    if isinstance(reason, str) and reason.strip():
        parts.append(reason.strip())

    if parts:
        summary = "  ".join(parts)[:200]
    else:
        state_or_status = item.get("state") or item.get("status")
        if isinstance(state_or_status, str) and state_or_status.strip():
            summary = state_or_status.strip()[:200]
        elif orig_kind_clean is not None and orig_kind_clean != kind:
            summary = orig_kind_clean[:200]
        else:
            raw_eid = str(item.get("event_id") or "").strip()
            summary = "" if (not raw_eid or raw_eid.startswith("evt_")) else raw_eid[:200]
    severity = "error" if any(tok_s in kind.lower() for tok_s in ("error", "fail", "timeout")) else "info"
    return EventEntry(
        seq=seq_int,
        kind=kind,
        timestamp=str(item.get("observed_at") or item.get("created_at") or ""),
        summary=summary,
        severity=severity,
        journal_id=str(item["event_id"]).strip() or None if isinstance(item.get("event_id"), str) else None,
        slot_tag=str(_pick("slot_tag") or "").strip() or None,
        public_score=(
            optional_finite_float(_pick("public_score"), field_name="event.public_score")
            if kind in {"run.slot_progress", "slot_progress"} else None
        ),
        public_episodes=optional_non_negative_int(_pick("public_episodes"), field_name="event.public_episodes"),
        public_attempt=str(_pick("public_attempt") or "").strip() or None,
        attempt_status=str(_pick("eval_status") or "").strip() or None if kind == "run.settled" else None,
        attempt_score=optional_finite_float(_pick("val_score"), field_name="event.val_score") if kind == "run.settled" else None,
        slot_progress=parse_live_slot_progress({**item, **data}) if kind in {"run.slot_progress", "slot_progress"} and str(_pick("slot_tag") or "").strip() else None,
    )


def _extract_events_from_synth_v1(payload: Optional[Mapping[str, Any]]) -> tuple[EventEntry, ...]:
    if not isinstance(payload, Mapping) or not isinstance(payload.get("items"), list):
        return ()
    entries: list[EventEntry] = []
    for idx, item in enumerate(payload["items"][-MAX_EVENT_ENTRIES:]):
        if not isinstance(item, Mapping):
            continue
        entries.append(_parse_event_item(item, fallback_seq=idx + 1))
    return tuple(entries)


def _extract_outputs_from_synth_v1(
    payload: Optional[Mapping[str, Any]],
) -> tuple[OutputArtifact, ...]:
    if not isinstance(payload, Mapping) or not isinstance(payload.get("items"), list):
        return ()
    out: list[OutputArtifact] = []
    for item in payload["items"][:MAX_RUN_LIST_ITEMS]:
        if not isinstance(item, Mapping):
            continue
        ref = item.get("reference") if isinstance(item.get("reference"), Mapping) else {}
        raw_size = ref.get("byte_size")
        size: Optional[int] = None
        if isinstance(raw_size, int):
            size = raw_size
        elif isinstance(raw_size, str) and raw_size.isdigit():
            size = int(raw_size)
        out.append(
            OutputArtifact(
                name=str(item.get("filename") or item.get("output_id") or "output"),
                media_type=str(ref.get("media_type") or "application/octet-stream"),
                size_bytes=size,
                path_or_id=str(item.get("output_id") or ""),
                publication=item.get("state") if isinstance(item.get("state"), str) else None,
                revision_id=ref.get("revision_id") if isinstance(ref.get("revision_id"), str) else None,
                digest_sha256=ref.get("digest_sha256") if isinstance(ref.get("digest_sha256"), str) else None,
            )
        )
    return tuple(out)


def _extract_messages_as_inbox(
    payload: Optional[Mapping[str, Any]],
) -> tuple[CommandReceipt, ...]:
    if not isinstance(payload, Mapping) or not isinstance(payload.get("items"), list):
        return ()
    receipts: list[CommandReceipt] = []
    for item in payload["items"][-MAX_EVENT_ENTRIES:]:
        if not isinstance(item, Mapping):
            continue
        body = item.get("body") if isinstance(item.get("body"), Mapping) else {}
        state_obj = item.get("state") if isinstance(item.get("state"), Mapping) else {}
        text = str(body.get("text") or body.get("instruction") or item.get("kind") or "message")[:120]
        receipts.append(
            CommandReceipt(
                op_id=str(item.get("message_id") or ""),
                command=f"{item.get('author', 'operator')}: {text}",
                status=str(state_obj.get("kind") or state_obj.get("status") or "recorded"),
                reason=None,
                in_doubt=False,
            )
        )
    return tuple(receipts)


def _extract_temper_boxes_with_reported(raw_boxes: object) -> tuple[tuple[TemperBoxSnapshot, ...], bool]:
    from .tui.stream_protocol import parse_temper_box_snapshot

    if isinstance(raw_boxes, Mapping):
        items = raw_boxes.get("items") if raw_boxes.get("items") is not None else raw_boxes.get("boxes")
    elif isinstance(raw_boxes, list):
        items = raw_boxes
    else:
        return (), False
    if not isinstance(items, list):
        return (), False
    boxes: list[TemperBoxSnapshot] = []
    for item in items[:64]:
        if not isinstance(item, Mapping):
            continue
        box_id = str(item.get("box_id") or item.get("id") or "").strip()
        template = str(item.get("template") or "").strip()
        if not box_id or not template:
            continue
        boxes.append(parse_temper_box_snapshot(item))
    return tuple(boxes), not items or bool(boxes)


def _extract_temper_boxes(raw_boxes: object) -> tuple[TemperBoxSnapshot, ...]:
    boxes, _ = _extract_temper_boxes_with_reported(raw_boxes)
    return boxes


def _pick_first_present(sources: tuple[Any, ...]) -> Any:
    for candidate in sources:
        if candidate is not None:
            return candidate
    return None


def extract_private_services_from_bundle(
    bundle: Mapping[str, Any],
    *,
    statuses: Mapping[str, Any] | None = None,
) -> PrivateServiceDirectory | None:
    sandboxes = bundle.get("sandboxes") if isinstance(bundle.get("sandboxes"), Mapping) else {}
    read_status = None
    if isinstance(statuses, Mapping):
        for key in ("private_services", "services", "sandbox_services"):
            if key in statuses:
                read_status = statuses.get(key)
                break
    raw_payload = _pick_first_present(
        (
            bundle.get("private_services"),
            bundle.get("services"),
            sandboxes.get("private_services"),
            sandboxes.get("services"),
        )
    )
    if raw_payload is None and read_status is None:
        return None
    return PrivateServiceDirectory.from_bundle(raw_payload, read_status=read_status)


def extract_scorer_readiness_from_bundle(
    bundle: Mapping[str, Any],
    *,
    statuses: Mapping[str, Any] | None = None,
) -> ScorerReadinessDirectory | None:
    snap = bundle.get("run") if isinstance(bundle.get("run"), Mapping) else {}
    meta = snap.get("metadata") if isinstance(snap.get("metadata"), Mapping) else {}
    visuals = bundle.get("visuals") if isinstance(bundle.get("visuals"), Mapping) else {}
    vis_core = visuals.get("core") if isinstance(visuals.get("core"), Mapping) else {}
    read_status = None
    if isinstance(statuses, Mapping):
        for key in ("scorer_readiness", "scorer_deployment", "scorer", "deployments"):
            if key in statuses:
                read_status = statuses.get(key)
                break
    raw_payload = _pick_first_present(
        (
            bundle.get("scorer_readiness"),
            bundle.get("scorer_deployment"),
            bundle.get("deployments"),
            snap.get("scorer_readiness"),
            meta.get("scorer_readiness"),
            meta.get("scorer_deployment"),
            vis_core.get("scorer_readiness"),
            vis_core.get("scorer_deployment"),
        )
    )
    if raw_payload is None and read_status is None:
        return None
    return ScorerReadinessDirectory.from_bundle(raw_payload, read_status=read_status)


def extract_trial_comparisons_from_bundle(
    bundle: Mapping[str, Any],
    *,
    statuses: Mapping[str, Any] | None = None,
) -> TrialComparisonDirectory | None:
    snap = bundle.get("run") if isinstance(bundle.get("run"), Mapping) else {}
    meta = snap.get("metadata") if isinstance(snap.get("metadata"), Mapping) else {}
    visuals = bundle.get("visuals") if isinstance(bundle.get("visuals"), Mapping) else {}
    vis_core = visuals.get("core") if isinstance(visuals.get("core"), Mapping) else {}
    read_status = None
    if isinstance(statuses, Mapping):
        for key in ("trial_comparisons", "trials", "comparisons"):
            if key in statuses:
                read_status = statuses.get(key)
                break
    raw_payload = _pick_first_present(
        (
            bundle.get("trial_comparisons"),
            bundle.get("comparisons"),
            snap.get("trial_comparisons"),
            meta.get("trial_comparisons"),
            meta.get("ar_single_comparisons"),
            meta.get("comparison_record"),
            visuals.get("trial_comparisons"),
            vis_core.get("trial_comparisons"),
        )
    )
    if raw_payload is None and read_status is None:
        return None
    return TrialComparisonDirectory.from_bundle(raw_payload, read_status=read_status)
