"""Durable resume point for an AR run on the Temper machine (SYN-6478, SYN-6479).

A Temper-path run executes inside the gateway process, so a gateway restart ends it.
`plan_runner` writes one `TemperCheckpoint` after the seed and after every settled
slot. A restarted gateway resumes the run from it: the machine state, the incumbent,
every candidate and score, the spend and token meters, critic decisions and applied
replies come back exactly, as do per-model usage (so `inference:<provider>` budget meters
keep their pre-crash spend) and each swarm lane's turn counter (so a resumed slot never
reuses an earlier slot's tag or work directory). Lanes that were in flight at the crash
settle as abandoned; the runner raises the machine's `max_slots` by the number of
abandoned lanes, so every planned slot still runs.

The checkpoint binds the run ID and the plan digest. A checkpoint from another run or
another plan refuses with `temper_checkpoint_mismatch`; an unreadable or unknown
checkpoint refuses with `temper_checkpoint_invalid`. The checkpoint also carries the
run's pre-registration digest; the runner refuses a resume whose freshly computed
pre-registration differs (`temper_checkpoint_mismatch`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Optional

from .temper_machine import ActiveLane, SwarmMachineState, SwarmPhase
from .topologies.base import AgentOutcome

__all__ = [
    "CHECKPOINT_FILE",
    "CHECKPOINT_SCHEMA",
    "TemperCheckpoint",
    "TemperCheckpointError",
    "lane_turns_seen",
    "last_event_seq",
    "load_checkpoint",
    "plan_digest",
    "unsettled_slot_tags",
    "write_checkpoint",
]

CHECKPOINT_SCHEMA = "hillclimb.temper-checkpoint.v1"
CHECKPOINT_FILE = "temper_checkpoint.json"


class TemperCheckpointError(ValueError):
    def __init__(self, code: str, detail: str) -> None:
        self.code = code
        super().__init__(detail)


def plan_digest(plan: object) -> str:
    """Stable identity of the resolved plan the checkpoint belongs to."""
    to_dict = getattr(plan, "to_dict", None)
    body = to_dict() if callable(to_dict) else repr(plan)
    encoded = json.dumps(body, sort_keys=True, default=str, separators=(",", ":")).encode()
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class TemperCheckpoint:
    run_id: str
    plan_digest: str
    machine: SwarmMachineState
    seed_policy_id: str
    seed_score: Optional[float]
    champion_id: str
    champion_score: Optional[float]
    candidates: Mapping[str, Mapping[str, str]]
    metrics: Mapping[str, Mapping[str, float]]
    val_scores: Mapping[str, float]
    feasible_ids: tuple[str, ...]
    critic_accepted: tuple[str, ...]
    critic_withheld: tuple[str, ...]
    operator_guidance: tuple[Mapping[str, object], ...]
    outcomes: tuple[AgentOutcome, ...]
    counters: Mapping[str, int]
    flags: Mapping[str, bool] = field(default_factory=dict)
    event_seq: int = 0
    # Digest of the run's frozen pre-registration (`temper_prereg`); a resume refuses on mismatch.
    preregistration_digest: str = ""
    # Per-model usage rows (`provider/model` -> public row), cumulative across restarts.
    model_usage: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    # Swarm lane -> last turn number issued (`r{turn}-w{lane}` tags); empty for old checkpoints.
    lane_turns: Mapping[int, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        machine = asdict(self.machine)
        machine["phase"] = self.machine.phase.value
        return {
            "schema": CHECKPOINT_SCHEMA,
            "run_id": self.run_id,
            "plan_digest": self.plan_digest,
            "machine": machine,
            "seed_policy_id": self.seed_policy_id,
            "seed_score": self.seed_score,
            "champion_id": self.champion_id,
            "champion_score": self.champion_score,
            "candidates": {key: dict(value) for key, value in self.candidates.items()},
            "metrics": {key: dict(value) for key, value in self.metrics.items()},
            "val_scores": dict(self.val_scores),
            "feasible_ids": list(self.feasible_ids),
            "critic_accepted": list(self.critic_accepted),
            "critic_withheld": list(self.critic_withheld),
            "operator_guidance": [dict(entry) for entry in self.operator_guidance],
            "outcomes": [asdict(outcome) for outcome in self.outcomes],
            "counters": dict(self.counters),
            "flags": dict(self.flags),
            "event_seq": self.event_seq,
            "preregistration_digest": self.preregistration_digest,
            "model_usage": {key: dict(row) for key, row in self.model_usage.items()},
            "lane_turns": {str(lane): int(turn) for lane, turn in self.lane_turns.items()},
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> TemperCheckpoint:
        if raw.get("schema") != CHECKPOINT_SCHEMA:
            raise TemperCheckpointError(
                "temper_checkpoint_invalid", f"Unknown checkpoint schema {raw.get('schema')!r}"
            )
        try:
            machine_raw = dict(raw["machine"])
            machine_raw["phase"] = SwarmPhase(machine_raw["phase"])
            machine_raw["active_lanes"] = tuple(
                ActiveLane(**lane) for lane in machine_raw.get("active_lanes", ())
            )
            outcomes = tuple(
                AgentOutcome(**{**outcome, "sub_objective_ids": tuple(outcome.get("sub_objective_ids", ()))})
                for outcome in raw["outcomes"]
            )
            return cls(
                run_id=str(raw["run_id"]),
                plan_digest=str(raw["plan_digest"]),
                machine=SwarmMachineState(**machine_raw),
                seed_policy_id=str(raw["seed_policy_id"]),
                seed_score=raw["seed_score"],
                champion_id=str(raw["champion_id"]),
                champion_score=raw["champion_score"],
                candidates={key: dict(value) for key, value in raw["candidates"].items()},
                metrics={key: dict(value) for key, value in raw["metrics"].items()},
                val_scores=dict(raw["val_scores"]),
                feasible_ids=tuple(raw["feasible_ids"]),
                critic_accepted=tuple(raw["critic_accepted"]),
                critic_withheld=tuple(raw["critic_withheld"]),
                operator_guidance=tuple(dict(entry) for entry in raw["operator_guidance"]),
                outcomes=outcomes,
                counters={key: int(value) for key, value in raw["counters"].items()},
                flags={key: bool(value) for key, value in raw.get("flags", {}).items()},
                event_seq=int(raw.get("event_seq", 0)),
                preregistration_digest=str(raw.get("preregistration_digest", "")),
                model_usage={str(key): dict(row) for key, row in raw.get("model_usage", {}).items()},
                lane_turns={int(lane): int(turn) for lane, turn in raw.get("lane_turns", {}).items()},
            )
        except (KeyError, TypeError, ValueError) as error:
            raise TemperCheckpointError(
                "temper_checkpoint_invalid", f"Malformed Temper checkpoint: {error}"
            ) from error


def write_checkpoint(run_dir: Path, checkpoint: TemperCheckpoint) -> Path:
    """Atomically replace the run's checkpoint (write, fsync, rename, fsync directory)."""
    target = run_dir / CHECKPOINT_FILE
    staging = run_dir / f".{CHECKPOINT_FILE}.tmp"
    data = json.dumps(checkpoint.to_dict(), sort_keys=True, separators=(",", ":")).encode()
    with staging.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(staging, target)
    directory = os.open(run_dir, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    return target


def last_event_seq(events_jsonl: Path) -> int:
    """Highest `seq` in a run's events log (0 when absent); torn trailing lines are skipped."""
    if not events_jsonl.is_file():
        return 0
    highest = 0
    with events_jsonl.open("rb") as handle:
        for line in handle:
            try:
                seq = json.loads(line).get("seq")
            except ValueError:
                continue
            if type(seq) is int and seq > highest:
                highest = seq
    return highest


def unsettled_slot_tags(events_jsonl: Path, *, step: int) -> tuple[str, ...]:
    """Slot tags started at `step` that never settled (lanes cut off by a restart)."""
    if not events_jsonl.is_file():
        return ()
    started: dict[str, None] = {}
    settled: set[str] = set()
    with events_jsonl.open("rb") as handle:
        for line in handle:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict) or event.get("step") != step:
                continue
            # `lane_failed` names its slot `tag`; it already closed that attempt as an error.
            tag = event.get("tag") if event.get("kind") == "lane_failed" else event.get("slot_tag")
            if not isinstance(tag, str) or not tag:
                continue
            if event.get("kind") == "slot_progress":
                started[tag] = None
            elif event.get("kind") in ("settled", "lane_failed"):
                settled.add(tag)
    return tuple(tag for tag in started if tag not in settled)


_SWARM_TAG = re.compile(r"r([0-9]+)-w([0-9]+)")


def lane_turns_seen(events_jsonl: Path) -> dict[int, int]:
    """Highest turn per swarm lane among the slot tags in a run's events log."""
    if not events_jsonl.is_file():
        return {}
    seen: dict[int, int] = {}
    with events_jsonl.open("rb") as handle:
        for line in handle:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            for key in ("slot_tag", "tag"):
                tag = event.get(key)
                match = _SWARM_TAG.fullmatch(tag) if isinstance(tag, str) else None
                if match is not None:
                    turn, lane = int(match.group(1)), int(match.group(2))
                    seen[lane] = max(seen.get(lane, 0), turn)
    return seen


def load_checkpoint(run_dir: Path, *, run_id: str, plan: object) -> Optional[TemperCheckpoint]:
    """The run's checkpoint, or None when the run never reached its first one."""
    path = run_dir / CHECKPOINT_FILE
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise TemperCheckpointError(
            "temper_checkpoint_invalid", f"Unreadable Temper checkpoint {path}: {error}"
        ) from error
    checkpoint = TemperCheckpoint.from_dict(raw)
    if checkpoint.run_id != run_id:
        raise TemperCheckpointError(
            "temper_checkpoint_mismatch",
            f"Checkpoint belongs to run {checkpoint.run_id}, not {run_id}",
        )
    expected = plan_digest(plan)
    if checkpoint.plan_digest != expected:
        raise TemperCheckpointError(
            "temper_checkpoint_mismatch", "Checkpoint was written for a different plan"
        )
    return checkpoint
