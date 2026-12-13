"""Pure Temper state machine (`hillclimb.ar-swarm-runtime.v1`) for the AR-SWARM core runtime.

Follows the `mloky` `MachineProgram` pattern:
- Pure, deterministic `(State, Input) -> MachineDecision(next_state, intents, receipt)` with zero I/O.
- The host (`plan_runner.py`) persists every `TransitionReceipt` to `temper_transitions.jsonl`
  and executes emitted `Intent`s outside the transition.
- Fail-closed invariants enforced on every transition:
  1. Conservation of slots: `settled + len(active_lanes) == dispatched <= max_slots`.
  2. Unique lanes: at most one active experiment per `lane_id`, and `len(active_lanes) <= max_workers`.
  3. Terminal closure: terminal phases (`completed`, `cancelled`, `failed`) have zero active lanes
     and refuse further mutations.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum
import hashlib
from typing import Any, Optional

__all__ = [
    "ActiveLane",
    "DefinitionRef",
    "DispatchLaneIntent",
    "FinalizeRunIntent",
    "InvalidTransitionError",
    "MachineDecision",
    "RunSeedIntent",
    "SwarmInput",
    "SwarmInputKind",
    "SwarmIntent",
    "SwarmMachineState",
    "SwarmPhase",
    "SwarmRuntimeMachine",
    "TransitionReceipt",
]

DEFINITION_FAMILY = "hillclimb.ar-swarm-runtime.v1"
DEFINITION_DIGEST = (
    "sha256:"
    + hashlib.sha256(
        b"hillclimb.ar-swarm-runtime.v1:init,seeding,running,paused,draining,completed,cancelled,failed"
    ).hexdigest()
)


class InvalidTransitionError(ValueError):
    """Raised fail-closed when an input violates state-machine guards or invariants."""


class SwarmPhase(StrEnum):
    INIT = "init"
    SEEDING = "seeding"
    RUNNING = "running"
    PAUSED = "paused"
    DRAINING = "draining"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"

    @property
    def is_terminal(self) -> bool:
        return self in {SwarmPhase.COMPLETED, SwarmPhase.CANCELLED, SwarmPhase.FAILED}


class SwarmInputKind(StrEnum):
    BEGIN_SEED = "begin_seed"
    SEED_SETTLED = "seed_settled"
    SLOT_SETTLED = "slot_settled"
    REQUEST_PAUSE = "request_pause"
    REQUEST_RESUME = "request_resume"
    REQUEST_STOP = "request_stop"
    RUNTIME_FAILED = "runtime_failed"


@dataclass(frozen=True, slots=True)
class DefinitionRef:
    family: str = DEFINITION_FAMILY
    digest: str = DEFINITION_DIGEST


@dataclass(frozen=True, slots=True)
class ActiveLane:
    lane_id: int
    slot_index: int
    step_num: int


@dataclass(frozen=True, slots=True)
class RunSeedIntent:
    kind: str = "run_seed"


@dataclass(frozen=True, slots=True)
class DispatchLaneIntent:
    lane_id: int
    slot_index: int
    step_num: int
    kind: str = "dispatch_lane"


@dataclass(frozen=True, slots=True)
class FinalizeRunIntent:
    final_phase: SwarmPhase
    stop_reason: str
    kind: str = "finalize_run"


SwarmIntent = RunSeedIntent | DispatchLaneIntent | FinalizeRunIntent


@dataclass(frozen=True, slots=True)
class SwarmInput:
    kind: SwarmInputKind
    lane_id: Optional[int] = None
    score: Optional[float] = None
    tag: Optional[str] = None
    promoted: bool = False
    reason: Optional[str] = None


@dataclass(frozen=True, slots=True)
class SwarmMachineState:
    max_workers: int
    max_slots: int
    version: int = 0
    control_epoch: int = 0
    phase: SwarmPhase = SwarmPhase.INIT
    dispatched: int = 0
    settled: int = 0
    active_lanes: tuple[ActiveLane, ...] = ()
    champion_score: Optional[float] = None
    champion_tag: Optional[str] = None
    stop_reason: Optional[str] = None

    def __post_init__(self) -> None:
        if self.max_workers < 1:
            raise InvalidTransitionError(f"max_workers must be >= 1, got {self.max_workers}")
        if self.max_slots < 0:
            raise InvalidTransitionError(f"max_slots must be >= 0, got {self.max_slots}")
        _assert_invariants(self)


@dataclass(frozen=True, slots=True)
class TransitionReceipt:
    seq: int
    definition_family: str
    definition_digest: str
    before_version: int
    after_version: int
    before_phase: str
    after_phase: str
    input_kind: str
    intents: tuple[dict[str, Any], ...]
    active_lane_count: int
    dispatched: int
    settled: int
    stop_reason: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "definition": {
                "family": self.definition_family,
                "digest": self.definition_digest,
            },
            "before_version": self.before_version,
            "after_version": self.after_version,
            "before_phase": self.before_phase,
            "after_phase": self.after_phase,
            "input_kind": self.input_kind,
            "intents": list(self.intents),
            "active_lane_count": self.active_lane_count,
            "dispatched": self.dispatched,
            "settled": self.settled,
            "stop_reason": self.stop_reason,
        }


@dataclass(frozen=True, slots=True)
class MachineDecision:
    state: SwarmMachineState
    intents: tuple[SwarmIntent, ...]
    receipt: TransitionReceipt


def _assert_invariants(state: SwarmMachineState) -> None:
    lane_ids = [lane.lane_id for lane in state.active_lanes]
    if len(lane_ids) != len(set(lane_ids)):
        raise InvalidTransitionError(f"duplicate active lane_id in {lane_ids}")
    if len(state.active_lanes) > state.max_workers:
        raise InvalidTransitionError(
            f"active_lanes ({len(state.active_lanes)}) exceeds max_workers ({state.max_workers})"
        )
    if state.dispatched > state.max_slots:
        raise InvalidTransitionError(
            f"dispatched ({state.dispatched}) exceeds max_slots ({state.max_slots})"
        )
    if state.settled + len(state.active_lanes) != state.dispatched:
        raise InvalidTransitionError(
            f"slot conservation violated: settled={state.settled} + active={len(state.active_lanes)} != dispatched={state.dispatched}"
        )
    if state.phase.is_terminal and state.active_lanes:
        raise InvalidTransitionError(
            f"terminal phase {state.phase.value} cannot hold active lanes: {lane_ids}"
        )


def _intent_to_dict(intent: SwarmIntent) -> dict[str, Any]:
    if isinstance(intent, RunSeedIntent):
        return {"kind": intent.kind}
    if isinstance(intent, DispatchLaneIntent):
        return {
            "kind": intent.kind,
            "lane_id": intent.lane_id,
            "slot_index": intent.slot_index,
            "step_num": intent.step_num,
        }
    return {
        "kind": intent.kind,
        "final_phase": intent.final_phase.value,
        "stop_reason": intent.stop_reason,
    }


class SwarmRuntimeMachine:
    """Pure AGY-style Temper state machine driving continuous AR-SWARM execution."""

    def definition(self) -> DefinitionRef:
        return DefinitionRef()

    def initial_state(self, *, max_workers: int, max_slots: int) -> SwarmMachineState:
        return SwarmMachineState(max_workers=max_workers, max_slots=max_slots)

    def _refill_free_lanes(
        self, state: SwarmMachineState
    ) -> tuple[SwarmMachineState, list[SwarmIntent]]:
        busy = {lane.lane_id for lane in state.active_lanes}
        lanes = list(state.active_lanes)
        dispatched = state.dispatched
        intents: list[SwarmIntent] = []
        for lane_id in range(1, state.max_workers + 1):
            if lane_id in busy or dispatched >= state.max_slots:
                continue
            step_num = (dispatched // state.max_workers) + 1
            lanes.append(ActiveLane(lane_id=lane_id, slot_index=dispatched, step_num=step_num))
            intents.append(
                DispatchLaneIntent(lane_id=lane_id, slot_index=dispatched, step_num=step_num)
            )
            dispatched += 1
        next_state = replace(state, active_lanes=tuple(lanes), dispatched=dispatched)
        return next_state, intents

    def transition(
        self, state: SwarmMachineState, inp: SwarmInput
    ) -> MachineDecision:
        if state.phase.is_terminal:
            raise InvalidTransitionError(
                f"cannot apply {inp.kind.value} to terminal phase {state.phase.value}"
            )

        intents: list[SwarmIntent] = []
        next_state: SwarmMachineState

        if inp.kind is SwarmInputKind.BEGIN_SEED:
            if state.phase is not SwarmPhase.INIT:
                raise InvalidTransitionError(
                    f"begin_seed requires phase=init, got {state.phase.value}"
                )
            next_state = replace(state, version=state.version + 1, phase=SwarmPhase.SEEDING)
            intents.append(RunSeedIntent())

        elif inp.kind is SwarmInputKind.SEED_SETTLED:
            if state.phase is not SwarmPhase.SEEDING:
                raise InvalidTransitionError(
                    f"seed_settled requires phase=seeding, got {state.phase.value}"
                )
            seeded = replace(
                state,
                version=state.version + 1,
                champion_score=inp.score,
                champion_tag=inp.tag or "seed",
            )
            if seeded.max_slots == 0:
                next_state = replace(seeded, phase=SwarmPhase.COMPLETED, stop_reason="completed")
                intents.append(FinalizeRunIntent(SwarmPhase.COMPLETED, "completed"))
            else:
                running = replace(seeded, phase=SwarmPhase.RUNNING)
                next_state, dispatch_intents = self._refill_free_lanes(running)
                intents.extend(dispatch_intents)

        elif inp.kind is SwarmInputKind.SLOT_SETTLED:
            if state.phase not in {SwarmPhase.RUNNING, SwarmPhase.PAUSED, SwarmPhase.DRAINING}:
                raise InvalidTransitionError(
                    f"slot_settled invalid in phase={state.phase.value}"
                )
            if inp.lane_id is None:
                raise InvalidTransitionError("slot_settled requires lane_id")
            matching = [lane for lane in state.active_lanes if lane.lane_id == inp.lane_id]
            if not matching:
                raise InvalidTransitionError(
                    f"slot_settled for inactive lane_id={inp.lane_id}; active={[l.lane_id for l in state.active_lanes]}"
                )
            remaining = tuple(lane for lane in state.active_lanes if lane.lane_id != inp.lane_id)
            champ_score = inp.score if (inp.promoted and inp.score is not None) else state.champion_score
            champ_tag = inp.tag if (inp.promoted and inp.tag) else state.champion_tag
            updated = replace(
                state,
                version=state.version + 1,
                active_lanes=remaining,
                settled=state.settled + 1,
                champion_score=champ_score,
                champion_tag=champ_tag,
            )
            if updated.phase is SwarmPhase.RUNNING and updated.dispatched < updated.max_slots:
                next_state, dispatch_intents = self._refill_free_lanes(updated)
                intents.extend(dispatch_intents)
            elif not updated.active_lanes and (
                updated.phase is SwarmPhase.DRAINING or updated.dispatched >= updated.max_slots
            ):
                reason = updated.stop_reason or "completed"
                final_phase = SwarmPhase.CANCELLED if reason == "cancelled" else SwarmPhase.COMPLETED
                next_state = replace(updated, phase=final_phase, stop_reason=reason)
                intents.append(FinalizeRunIntent(final_phase, reason))
            else:
                next_state = updated

        elif inp.kind is SwarmInputKind.REQUEST_PAUSE:
            if state.phase is SwarmPhase.RUNNING:
                next_state = replace(
                    state,
                    version=state.version + 1,
                    control_epoch=state.control_epoch + 1,
                    phase=SwarmPhase.PAUSED,
                )
            elif state.phase is SwarmPhase.PAUSED:
                next_state = replace(state, version=state.version + 1)
            else:
                raise InvalidTransitionError(f"cannot pause from phase={state.phase.value}")

        elif inp.kind is SwarmInputKind.REQUEST_RESUME:
            if state.phase is SwarmPhase.PAUSED:
                resumed = replace(
                    state,
                    version=state.version + 1,
                    control_epoch=state.control_epoch + 1,
                    phase=SwarmPhase.RUNNING,
                )
                next_state, dispatch_intents = self._refill_free_lanes(resumed)
                intents.extend(dispatch_intents)
            elif state.phase is SwarmPhase.RUNNING:
                next_state = replace(state, version=state.version + 1)
            else:
                raise InvalidTransitionError(f"cannot resume from phase={state.phase.value}")

        elif inp.kind is SwarmInputKind.REQUEST_STOP:
            incoming = (inp.reason or "cancelled").strip() or "cancelled"
            reason = state.stop_reason if state.phase is SwarmPhase.DRAINING and state.stop_reason else incoming
            if state.active_lanes:
                next_state = replace(
                    state,
                    version=state.version + 1,
                    control_epoch=state.control_epoch + 1,
                    phase=SwarmPhase.DRAINING,
                    stop_reason=reason,
                )
            else:
                final_phase = SwarmPhase.CANCELLED if reason == "cancelled" else SwarmPhase.COMPLETED
                next_state = replace(
                    state,
                    version=state.version + 1,
                    control_epoch=state.control_epoch + 1,
                    phase=final_phase,
                    stop_reason=reason,
                )
                intents.append(FinalizeRunIntent(final_phase, reason))

        elif inp.kind is SwarmInputKind.RUNTIME_FAILED:
            reason = (inp.reason or "runtime_failed").strip()
            next_state = replace(
                state,
                version=state.version + 1,
                control_epoch=state.control_epoch + 1,
                phase=SwarmPhase.FAILED,
                active_lanes=(),
                settled=state.dispatched,
                stop_reason=reason,
            )
            intents.append(FinalizeRunIntent(SwarmPhase.FAILED, reason))

        else:
            raise InvalidTransitionError(f"unsupported input kind: {inp.kind!r}")

        _assert_invariants(next_state)
        defn = self.definition()
        receipt = TransitionReceipt(
            seq=next_state.version,
            definition_family=defn.family,
            definition_digest=defn.digest,
            before_version=state.version,
            after_version=next_state.version,
            before_phase=state.phase.value,
            after_phase=next_state.phase.value,
            input_kind=inp.kind.value,
            intents=tuple(_intent_to_dict(i) for i in intents),
            active_lane_count=len(next_state.active_lanes),
            dispatched=next_state.dispatched,
            settled=next_state.settled,
            stop_reason=next_state.stop_reason,
        )
        return MachineDecision(state=next_state, intents=tuple(intents), receipt=receipt)
