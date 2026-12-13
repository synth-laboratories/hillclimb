"""Project live slots and evaluation progress for Temper runs."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future
from typing import Any, Optional

from ..evaluation_progress import EvaluationProgress, merge_evaluation_progress
from .pricing import estimate_agent_cost_usd
from .proposers import Proposal
from .sandboxes.live_progress import _redact_secrets
from .sandboxes.research_mailbox import ResearchHooks
from .slot_wait import AbandonedSlot
from .topologies import AgentSlot

__all__ = ["PlanProgress"]


class PlanProgress:
    """Hold the coherent live view and suppress redundant slot updates."""

    def __init__(
        self,
        emit: Callable[[str, Mapping[str, object]], None],
        research: ResearchHooks | None,
    ) -> None:
        self._emit = emit
        self.research = research
        self.eval_progress_lock = threading.Lock()
        self.latest_evaluation: EvaluationProgress | None = None
        self.live_slots: dict[str, dict[str, Any]] = {}
        self._pending_proposals: dict[str, Proposal] = {}
        self.live_slots_lock = threading.Lock()
        self.slot_progress_emit_ts: dict[str, float] = {}
        self.slot_progress_emit_sig: dict[str, tuple[Any, ...]] = {}

    def snapshot(self) -> list[dict[str, Any]]:
        with self.live_slots_lock:
            return [dict(v) for v in self.live_slots.values()]

    def pop(self, tag: str) -> Optional[dict[str, Any]]:
        with self.live_slots_lock:
            self._pending_proposals.pop(tag, None)
            self.slot_progress_emit_ts.pop(tag, None)
            self.slot_progress_emit_sig.pop(tag, None)
            return self.live_slots.pop(tag, None)

    def start(
        self,
        slot: AgentSlot,
        *,
        step: int,
        last_action: str,
        sandbox_phase: str = "starting",
        on_before_insert: Optional[Callable[[], None]] = None,
        proposal: Proposal | None = None,
    ) -> None:
        entry: dict[str, Any] = {
            "slot_tag": slot.tag,
            "model": slot.model,
            "role": slot.role,
            "step": step,
            "sandbox_phase": sandbox_phase,
            "sandbox_id": None,
            "elapsed_seconds": 0.0,
            "turns": 0,
            "input_tokens": None,
            "cached_tokens": None,
            "output_tokens": None,
            "total_tokens": None,
            "cost_usd": None,
            "last_action": last_action,
            "public_score": None,
            "public_episodes": None,
            "public_attempt": None,
        }
        with self.live_slots_lock:
            if on_before_insert is not None:
                on_before_insert()
            self.live_slots[slot.tag] = entry
            if proposal is not None:
                self._pending_proposals[slot.tag] = proposal
            self.slot_progress_emit_ts[slot.tag] = time.monotonic()
            self.slot_progress_emit_sig[slot.tag] = (
                sandbox_phase,
                None,
                last_action,
                0,
                None,
                None,
                None,
                None,
            )
            snap = [dict(v) for v in self.live_slots.values()]
        self._emit("slot_progress", {**entry, "live_slots": snap})

    def observe(
        self,
        slot: AgentSlot,
        *,
        step: int,
        payload: Mapping[str, Any],
    ) -> None:
        enriched = dict(payload)
        enriched["slot_tag"] = slot.tag
        enriched["role"] = slot.role
        enriched["step"] = step
        enriched.setdefault("model", slot.model)
        in_t = enriched.get("input_tokens")
        out_t = enriched.get("output_tokens")
        c_t = enriched.get("cached_tokens")
        has_in = isinstance(in_t, int) and not isinstance(in_t, bool)
        has_out = isinstance(out_t, int) and not isinstance(out_t, bool)
        if has_in or has_out:
            est_usd, _, _, _ = estimate_agent_cost_usd(
                {
                    "n_input_tokens": int(in_t or 0) if has_in else 0,
                    "n_cache_tokens": int(c_t or 0)
                    if isinstance(c_t, int) and not isinstance(c_t, bool)
                    else 0,
                    "n_output_tokens": int(out_t or 0) if has_out else 0,
                },
                str(enriched.get("model") or slot.model),
            )
            if est_usd is not None:
                enriched["cost_usd"] = est_usd
            if enriched.get("total_tokens") is None:
                enriched["total_tokens"] = (int(in_t) if has_in else 0) + (
                    int(out_t) if has_out else 0
                )

        raw_action = enriched.get("last_action")
        if isinstance(raw_action, str):
            compact_action = _redact_secrets(" ".join(raw_action.split()).strip())
            enriched["last_action"] = (
                compact_action[:119].rstrip() + "…"
                if len(compact_action) > 120
                else compact_action
            )

        now = time.monotonic()
        with self.live_slots_lock:
            prev = self.live_slots.get(slot.tag, {})
            merged = dict(prev)
            for key, value in enriched.items():
                if value is not None or key not in merged:
                    merged[key] = value
            # Enforce monotonic high-water marks so transient partial reads never jump backward.
            prev_turns = prev.get("turns")
            cur_turns = merged.get("turns")
            if (
                isinstance(prev_turns, int)
                and not isinstance(prev_turns, bool)
                and (
                    not isinstance(cur_turns, int)
                    or isinstance(cur_turns, bool)
                    or cur_turns < prev_turns
                )
            ):
                merged["turns"] = prev_turns
            prev_total = prev.get("total_tokens")
            cur_total = merged.get("total_tokens")
            if (
                isinstance(prev_total, int)
                and not isinstance(prev_total, bool)
                and (
                    not isinstance(cur_total, int)
                    or isinstance(cur_total, bool)
                    or cur_total < prev_total
                )
            ):
                merged["total_tokens"] = prev_total
                merged["input_tokens"] = prev.get("input_tokens")
                merged["output_tokens"] = prev.get("output_tokens")
            prev_cached = prev.get("cached_tokens")
            cur_cached = merged.get("cached_tokens")
            if (
                isinstance(prev_cached, int)
                and not isinstance(prev_cached, bool)
                and (
                    not isinstance(cur_cached, int)
                    or isinstance(cur_cached, bool)
                    or cur_cached < prev_cached
                )
            ):
                merged["cached_tokens"] = prev_cached
            prev_cost = prev.get("cost_usd")
            cur_cost = merged.get("cost_usd")
            if (
                isinstance(prev_cost, (int, float))
                and not isinstance(prev_cost, bool)
                and math.isfinite(float(prev_cost))
                and (
                    not isinstance(cur_cost, (int, float))
                    or isinstance(cur_cost, bool)
                    or not math.isfinite(float(cur_cost))
                    or float(cur_cost) < float(prev_cost)
                )
            ):
                merged["cost_usd"] = float(prev_cost)
            self.live_slots[slot.tag] = merged
            sig = (
                merged.get("sandbox_phase"),
                merged.get("sandbox_id"),
                merged.get("last_action"),
                merged.get("turns"),
                merged.get("total_tokens"),
                merged.get("cost_usd"),
                merged.get("public_score"),
                merged.get("public_attempt"),
            )
            last_sig = self.slot_progress_emit_sig.get(slot.tag)
            last_ts = self.slot_progress_emit_ts.get(slot.tag, 0.0)
            if sig == last_sig and (now - last_ts) < 5.0:
                return
            self.slot_progress_emit_sig[slot.tag] = sig
            self.slot_progress_emit_ts[slot.tag] = now
            snap = [dict(v) for v in self.live_slots.values()]
        self._emit("slot_progress", {**merged, "live_slots": snap})

    def observe_evaluation(self, raw_ep: object) -> bool:
        parsed = EvaluationProgress.parse(raw_ep)
        if parsed is None:
            return False
        if self.research is not None:
            self.research.board.evaluation_progress(parsed.to_payload())
            self.research.changed()
        with self.eval_progress_lock:
            merged = merge_evaluation_progress(self.latest_evaluation, parsed)
            self.latest_evaluation = merged
        self._emit("evaluation_progress", merged.to_payload())
        return True

    def take_abandoned(
        self,
        abandoned: Sequence[tuple[AgentSlot, int, Future[Any]]],
    ) -> list[AbandonedSlot]:
        with self.live_slots_lock:
            snaps = []
            for slot, _, future in abandoned:
                self.slot_progress_emit_ts.pop(slot.tag, None)
                self.slot_progress_emit_sig.pop(slot.tag, None)
                snaps.append(AbandonedSlot(
                    future, slot.model, self.live_slots.pop(slot.tag, None),
                    self._pending_proposals.pop(slot.tag, None),
                ))
            return snaps
