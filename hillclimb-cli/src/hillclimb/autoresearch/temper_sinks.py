"""Glyph evidence, project binding and budget control for Temper-path AR runs.

SYN-6303, SYN-6330, SYN-6479. The native daemon writes these from hillclimb-core
(`store/glyph.rs`) and its engine spend policy. A Temper-path run reaches them through
the `TemperOperator` seams:

- `TemperGlyphSink.observe` maps run events to the Glyph record families the native
  path writes (`request`/`attempt` at slot start, `finish`/`judgment` at settle,
  `policy_version`/`hillclimb:update` at promotion) plus operator records (critic
  verdict, lane failure, reply applied, pause/resume). `GLYPH_RECORD_BUILDERS` is the
  single event-to-record mapping; every record has a stable key, so a replayed or
  duplicated event writes nothing.
- `TemperBudget` binds the run to its project, compiles the project spend policy and
  meters settled events (USD, tokens, wall clock). Each settled slot journals the run's
  spend increments as `hillclimb:meter` lifetime receipts in the operator store, so
  project rules total across native and Temper-path runs (SYN-6481). `control` returns
  a typed `spend_budget_reached` decision when a project-lifetime total reaches a rule.

Temper meter IDs, matched against rules on (meter, unit, source) like the native
`spend::breaches`: `temper:spend` (usd), `temper:tokens` (tokens), `temper:wall`
(wall_seconds). All are lifetime receipts; native rules on `inference:<provider>` bind too.
"""

from __future__ import annotations

import hashlib
import json
import struct
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Protocol
from uuid import NAMESPACE_URL, UUID, uuid4

from ..operator_glyph import OperatorError
from ..operator_spend import SpendObservation
from .temper_operator import (
    ControlAction,
    ControlDecision,
    NullOperator,
    OperatorReply,
    PromotionReview,
    ReviewDecision,
    TemperOperator,
)

__all__ = [
    "GLYPH_RECORD_BUILDERS",
    "BudgetRule",
    "GlyphJournal",
    "GlyphRecord",
    "NdjsonGlyphJournal",
    "SinkFailure",
    "SinkOperator",
    "SpendLedger",
    "TEMPER_METER_SPEND",
    "TEMPER_METER_TOKENS",
    "TEMPER_METER_WALL",
    "TemperBudget",
    "TemperGlyphSink",
    "declared_id",
    "glyph_records",
    "run_uuid",
    "spend_measurement_id",
]

GLYPH_SCHEMA = "synth.trace-stream-event.v2"
TEMPER_PRODUCER = "hillclimb-temper"
TEMPER_METER_SPEND = "temper:spend"
TEMPER_METER_TOKENS = "temper:tokens"
TEMPER_METER_WALL = "temper:wall"
SPEND_BUDGET_REACHED = "spend_budget_reached"


# --- Glyph identity (port of synth_glyph_contract::declared_id_iter) ---------------------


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


# --- Event -> record mapping (single source of truth) ------------------------------------


@dataclass(frozen=True, slots=True)
class GlyphRecord:
    key: str
    subject_kind: str
    subject_key: str
    kind: str
    body: Mapping[str, object]


def _trial_id(event: Mapping[str, object]) -> Optional[str]:
    tag, step = event.get("slot_tag"), event.get("step")
    if not isinstance(tag, str) or not tag or type(step) is not int:
        return None
    return f"{step}:{tag}"


def _ref(run: UUID, subject_kind: str, key: str) -> str:
    """A subject reference as native bodies carry it (`journal.subject(kind, key)`)."""
    return str(declared_id(subject_kind, [str(run), key]))


def _claim(event: Mapping[str, object], trial: str, run: UUID) -> list[GlyphRecord]:
    # Native requests also carry policy/split/task/seed; a Temper slot start knows none of them.
    request = GlyphRecord(
        f"request:{trial}", "trial-request", trial, "request",
        {"operation": "expand", "slot_tag": event["slot_tag"], "step": event["step"]},
    )
    attempt = GlyphRecord(
        f"attempt:{trial}", "trial-attempt", trial, "attempt",
        {"request": _ref(run, "trial-request", trial), "effect_id": trial},
    )
    return [request, attempt]


def _slot_progress(event: Mapping[str, object], run: UUID) -> list[GlyphRecord]:
    trial = _trial_id(event)
    return _claim(event, trial, run) if trial is not None else []


_MEASURED = frozenset({"ok"})
_CLOSED_WITHOUT_JUDGMENT = frozenset({"cancelled"})


def _settled(event: Mapping[str, object], run: UUID) -> list[GlyphRecord]:
    trial = _trial_id(event)
    if trial is None:
        return []
    # A trial settled before its slot-start event still receives a complete history.
    records = _claim(event, trial, run)
    status = str(event.get("eval_status") or "unknown")
    if status in _CLOSED_WITHOUT_JUDGMENT:
        records.append(GlyphRecord(
            f"finish:{trial}", "trial-attempt", trial, "finish", {"termination": status},
        ))
        return records
    score = event.get("val_score")
    measured = status in _MEASURED and isinstance(score, (int, float)) and not isinstance(score, bool)
    records.append(GlyphRecord(
        f"finish:{trial}", "trial-attempt", trial, "finish",
        {"termination": "completed" if measured else "error"},
    ))
    value: dict[str, object] = (
        {"kind": "measured", "value": float(score), "unit": "reward"}  # type: ignore[arg-type]
        if measured
        else {"kind": "unavailable", "reason": f"trial_{status}", "blame": "hillclimb"}
    )
    records.append(GlyphRecord(
        f"judgment:{trial}", "trial-judgment", trial, "judgment",
        {"attempt": _ref(run, "trial-attempt", trial), "value": value},
    ))
    return records


def _champion_promoted(event: Mapping[str, object], run: UUID) -> list[GlyphRecord]:
    policy_id = event.get("policy_id")
    if not isinstance(policy_id, str) or not policy_id:
        return []
    parent = event.get("parent_policy_id")
    parent = parent if isinstance(parent, str) and parent else None
    policy = _ref(run, "policy-version", policy_id)
    parent_ref = _ref(run, "policy-version", parent) if parent is not None else None
    records = [GlyphRecord(
        f"policy:{policy_id}", "policy-version", policy_id, "policy_version",
        {"policy_id": policy_id, "parent": parent_ref},
    )]
    if parent_ref is not None:
        records.append(GlyphRecord(
            f"update:{policy_id}", "policy-version", policy_id, "hillclimb:update",
            {"policy": policy, "parent": parent_ref, "schema_version": 1},
        ))
    return records


def _promotion_reviewed(event: Mapping[str, object], run: UUID) -> list[GlyphRecord]:
    policy_id, trial = event.get("policy_id"), _trial_id(event)
    if not isinstance(policy_id, str) or trial is None:
        return []
    review_round = event.get("review_round")
    review_round = review_round if type(review_round) is int and review_round > 0 else 0
    # The first review keeps its historical key; a rerun's review is its own record.
    key = f"critic:{trial}:{policy_id}" + (f":round-{review_round}" if review_round else "")
    return [GlyphRecord(key, "critic-verdict", key, "hillclimb:critic_verdict", {
        "schema_version": 1, "policy": _ref(run, "policy-version", policy_id),
        "policy_id": policy_id, "slot_tag": event["slot_tag"],
        "step": event["step"], "verdict": event.get("verdict"), "reason": event.get("reason"),
        # Typed `reason` only: free-text detail (exception text, local paths) stays in the
        # run's events.jsonl, as native records keep raw detail out of Glyph.
        "reviewer": event.get("reviewer"),
        "val_score": event.get("val_score"), "review_round": review_round,
        "scores": event.get("scores"), "preregistration": event.get("preregistration_digest"),
    })]


def _preregistered(event: Mapping[str, object], run: UUID) -> list[GlyphRecord]:
    digest = event.get("digest")
    if not isinstance(digest, str) or not digest:
        return []
    key = f"preregistration:{digest}"
    body = {k: v for k, v in event.items() if k not in _ENVELOPE}
    return [GlyphRecord(key, "preregistration", str(run), "hillclimb:preregistration", {
        "schema_version": 1, **body,
    })]


def _critic_consulted(event: Mapping[str, object], run: UUID) -> list[GlyphRecord]:
    call_id, policy_id = event.get("call_id"), event.get("policy_id")
    if not isinstance(call_id, str) or not call_id:
        return []
    # Native field names: `Route {call_id, role, provider, model}`, `ReporterDraft {charge_micros}`.
    return [GlyphRecord(f"consult:{call_id}", "consult-call", call_id, "hillclimb:consult", {
        "schema_version": 1, "call_id": call_id, "role": event.get("role"),
        "provider": event.get("provider"), "model": event.get("model"),
        "route": event.get("route"), "routes_attempted": event.get("routes_attempted"),
        "outcome": event.get("outcome"), "input_tokens": event.get("input_tokens"),
        "cached_input_tokens": event.get("cached_input_tokens"),
        "output_tokens": event.get("output_tokens"), "charge_micros": event.get("charge_micros"),
        "verdict": event.get("verdict"), "reason": event.get("reason"),
        "policy": _ref(run, "policy-version", policy_id) if isinstance(policy_id, str) else None,
        "policy_id": policy_id, "slot_tag": event.get("slot_tag"), "step": event.get("step"),
        "review_round": event.get("review_round"),
    })]


def _candidate_rerun(event: Mapping[str, object], run: UUID) -> list[GlyphRecord]:
    policy_id, trial = event.get("policy_id"), _trial_id(event)
    if not isinstance(policy_id, str) or trial is None:
        return []
    key = f"rerun:{trial}:{policy_id}"
    return [GlyphRecord(key, "critic-rerun", key, "hillclimb:critic_rerun", {
        "schema_version": 1, "policy": _ref(run, "policy-version", policy_id),
        "policy_id": policy_id, "slot_tag": event["slot_tag"], "step": event["step"],
        "status": event.get("status"), "scores": event.get("scores"),
        "val_score": event.get("val_score"),
    })]


# Run-event envelope fields; a pre-registration record carries only its own body.
_ENVELOPE = frozenset({"seq", "kind", "run_id", "algorithm_id", "topology", "timestamp_utc"})


def _seq_key(event: Mapping[str, object], prefix: str) -> Optional[str]:
    seq = event.get("seq")
    return f"{prefix}:{seq}" if type(seq) is int else None


def _seed_settled(event: Mapping[str, object], run: UUID) -> list[GlyphRecord]:
    """The `started` event settles the seed trial its `slot_progress` opened (step 0, tag `seed`)."""
    score = event.get("seed_score")
    measured = isinstance(score, (int, float)) and not isinstance(score, bool)
    return _settled({
        "slot_tag": "seed", "step": 0, "val_score": score,
        "eval_status": "ok" if measured else "failed",
    }, run)


def _lane_abandoned(event: Mapping[str, object], run: UUID) -> list[GlyphRecord]:
    """A lane cut off by a restart closes its attempt `cancelled`, without a judgment."""
    step, tags = event.get("step"), event.get("slot_tags")
    if type(step) is not int or not isinstance(tags, list):
        return []
    records: list[GlyphRecord] = []
    for tag in tags:
        if isinstance(tag, str) and tag:
            records.extend(_settled({"slot_tag": tag, "step": step, "eval_status": "cancelled"}, run))
    return records


def _lane_failed(event: Mapping[str, object], run: UUID) -> list[GlyphRecord]:
    records: list[GlyphRecord] = []
    tag, step = event.get("tag"), event.get("step")
    if isinstance(tag, str) and tag and type(step) is int:
        # The crashed lane's attempt ends in error with no score, so no trial stays open.
        records.extend(_settled({
            "slot_tag": tag, "step": step, "val_score": None, "eval_status": "lane_failed",
        }, run))
    key = _seq_key(event, "campaign-error")
    if key is None:
        return records
    return records + [GlyphRecord(key, "campaign-error", key, "hillclimb:error", {
        "schema_version": 1, "code": "lane_failed", "source_event_seq": event["seq"],
        "lane_id": event.get("lane_id"), "slot_tag": event.get("tag"), "step": event.get("step"),
        "error_type": event.get("error_type"),
        "consecutive": event.get("consecutive"),
    })]


def _reply_applied(event: Mapping[str, object], run: UUID) -> list[GlyphRecord]:
    operation = event.get("operation_id")
    if not isinstance(operation, str) or not operation:
        return []
    key = f"reply-applied:{operation}"
    return [GlyphRecord(key, "operator-reply", operation, "hillclimb:reply_applied", {
        "schema_version": 1, "operation_id": operation, "report_id": event.get("report_id"),
        "step": event.get("step"),
    })]


RecordBuilder = Callable[[Mapping[str, object], UUID], list[GlyphRecord]]


def _operator_control(state: str) -> RecordBuilder:
    def build(event: Mapping[str, object], run: UUID) -> list[GlyphRecord]:
        key = _seq_key(event, f"operator-{state}")
        if key is None:
            return []
        return [GlyphRecord(key, "operator-control", key, "hillclimb:operator_control", {
            "schema_version": 1, "state": state, "reason": event.get("reason"),
            "detail": event.get("detail"), "source_event_seq": event["seq"],
        })]

    return build


GLYPH_RECORD_BUILDERS: Mapping[str, RecordBuilder] = {
    "slot_progress": _slot_progress,
    "started": _seed_settled,
    "settled": _settled,
    "champion_promoted": _champion_promoted,
    "promotion_reviewed": _promotion_reviewed,
    "preregistered": _preregistered,
    "critic_consulted": _critic_consulted,
    "candidate_rerun": _candidate_rerun,
    "lane_failed": _lane_failed,
    "lane_abandoned_on_restart": _lane_abandoned,
    "reply_applied": _reply_applied,
    "operator_paused": _operator_control("paused"),
    "operator_resumed": _operator_control("resumed"),
}


def glyph_records(event: Mapping[str, object], run: UUID) -> list[GlyphRecord]:
    builder = GLYPH_RECORD_BUILDERS.get(str(event.get("kind")))
    return builder(event, run) if builder is not None else []


# --- Journal ------------------------------------------------------------------------------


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

    def __init__(self, path: Path, *, run: UUID, producer: str = TEMPER_PRODUCER) -> None:
        self.path = path
        self.run = run
        self.producer_id = declared_id("hillclimb-producer", [str(run), producer])
        self._lock = threading.Lock()
        self._seen: set[str] = set()
        self._seq = 0
        epochs: set[str] = set()
        if path.is_file():
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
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
        event_id = str(declared_id("hillclimb-event", [str(self.producer_id), record.key]))
        with self._lock:
            if event_id in self._seen:
                return False
            line = json.dumps({
                "schema": GLYPH_SCHEMA,
                "event_id": event_id,
                "run_id": str(self.run),
                "producer_id": str(self.producer_id),
                "epoch": str(self.epoch),
                "seq": self._seq,
                "cause": None,
                "delivery": "authoritative",
                "subject": str(declared_id(record.subject_kind, [str(self.run), record.subject_key])),
                "kind": record.kind,
                "body": dict(record.body),
            }, allow_nan=False, separators=(",", ":"))
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")
            self._seen.add(event_id)
            self._seq += 1
            return True


@dataclass(frozen=True, slots=True)
class SinkFailure:
    code: str
    key: str
    detail: str


class TemperGlyphSink:
    """Observe Temper run events and commit their Glyph records exactly once."""

    def __init__(self, journal: GlyphJournal, *, run: UUID) -> None:
        self._journal = journal
        self.run = run
        self._lock = threading.Lock()
        self._last_champion: Optional[str] = None
        self._champions: set[str] = set()
        self.failures: list[SinkFailure] = []

    def observe(self, event: Mapping[str, object]) -> None:
        if event.get("kind") == "champion_promoted":
            # Lineage: the previous incumbent is the parent of the new one.
            with self._lock:
                policy = event.get("policy_id")
                if isinstance(policy, str) and policy not in self._champions:
                    event = {**event, "parent_policy_id": self._last_champion}
                    self._champions.add(policy)
                    self._last_champion = policy
        for record in glyph_records(event, self.run):
            try:
                self._journal.append(record)
            except (OSError, ValueError, TypeError) as error:
                # observe runs inside the run loop: evidence failure is recorded, never fatal.
                with self._lock:
                    self.failures.append(SinkFailure("glyph_write_failed", record.key, str(error)))


# --- Budget -------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BudgetRule:
    meter: str
    unit: str
    limit: float
    source: str = "receipt"
    period: Optional[str] = None
    project_id: Optional[str] = None
    # Native breaches always pause; Temper-path rules may ask to stop instead.
    action: ControlAction = ControlAction.PAUSE

    @classmethod
    def from_compiled(cls, rule: Mapping[str, object]) -> BudgetRule:
        project = rule.get("project_id")
        period = rule.get("period")
        return cls(
            meter=str(rule["meter"]), unit=str(rule["unit"]), limit=float(rule["limit"]),  # type: ignore[arg-type]
            source=str(rule.get("source", "receipt")),
            period=str(period) if period is not None else None,
            project_id=str(project) if project is not None else None,
            action=ControlAction(str(rule.get("action", ControlAction.PAUSE.value))),
        )


class SpendLedger(Protocol):
    """The operator store's spend observations (`operator_spend.OperatorSpendLedger`)."""

    def lifetime_receipts(self) -> Sequence[SpendObservation]:
        """Every lifetime receipt, one value per measurement, across all projects and runs."""
        ...

    def record(self, observation: SpendObservation) -> None:
        """Commit one observation; a retried identical measurement is a no-op."""
        ...


Meter = tuple[str, str]
BindRun = Callable[..., None]
CompilePolicy = Callable[[Path, UUID], Mapping[str, object]]
RecordBreach = Callable[[Mapping[str, object], UUID], None]
LedgerFactory = Callable[[Path], SpendLedger]


# `declared_id` mints name-based IDs; a spend-authority settlement carries its reservation's
# time-ordered (v7) ID, so the version tells this budget's own journal rows apart.
_JOURNAL_ID_VERSION = 5


def spend_measurement_id(run_id: UUID, slot: str, meter: str, unit: str) -> UUID:
    """The journal identity of one settled slot's spend increment on one meter."""
    return declared_id("hillclimb-temper-spend", [str(run_id), slot, meter, unit])


def _settle_key(event: Mapping[str, object]) -> Optional[str]:
    trial = _trial_id(event)
    if trial is not None:
        return trial
    seq = event.get("seq")
    return f"seq:{seq}" if type(seq) is int else None


class TemperBudget:
    """Project-bound spend metering for one Temper-path run.

    Without a ledger the run meters only itself. With one, every settled slot journals
    the run's new spend on each meter as a `hillclimb:meter` lifetime receipt in the
    operator store (the authority native runs use), and `control` compares the
    project-lifetime totals (every run in the store, this one included) with the rules.
    The increment is the run's cumulative meter minus what the store already holds for
    this run, and its measurement ID is fixed by (run, slot, meter, unit), so a resumed
    or replayed run never counts a slot twice.
    """

    def __init__(
        self,
        *,
        project_id: UUID,
        run_id: UUID,
        rules: Sequence[BudgetRule],
        record_breach: Optional[RecordBreach] = None,
        ledger: Optional[SpendLedger] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.project_id = project_id
        self.run_id = run_id
        # A project rule binds only its own project; global rules (no project) bind all.
        self.rules = tuple(r for r in rules if r.project_id in (None, str(project_id)))
        self._record_breach = record_breach
        self._ledger = ledger
        self._clock = clock
        self._started = clock()
        self._lock = threading.Lock()
        self._usd = 0.0
        self._tokens = 0.0
        self._provider_usd: dict[str, float] = {}
        self._recorded: set[tuple[str, str, str]] = set()
        # Store state, refreshed at bind and after each settled slot (never in `control`).
        self._store: dict[tuple[UUID, str, str], float] = {}
        self._journaled: dict[Meter, float] = {}
        self._journaled_ids: set[UUID] = set()
        self._wall_base = 0.0
        self.failures: list[SinkFailure] = []
        if ledger is not None:
            self._refresh()
            # A resumed run's wall clock continues from what it already journaled.
            self._wall_base = self._journaled.get((TEMPER_METER_WALL, "wall_seconds"), 0.0)

    @classmethod
    def bind(
        cls,
        *,
        project_id: UUID,
        run_id: UUID,
        algorithm: str,
        operator_dir: Path,
        run_directory: Optional[Path] = None,
        bind_run: Optional[BindRun] = None,
        compile_policy: Optional[CompilePolicy] = None,
        ledger_factory: Optional[LedgerFactory] = None,
        extra_rules: Sequence[BudgetRule] = (),
        record_breach: Optional[RecordBreach] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> TemperBudget:
        """Bind the run to its project (Glyph `project_run`), compile its spend policy and
        open the project's spend ledger in the same operator store."""
        if bind_run is None:
            from ..operator_projects import bind_run as bind_run
        if compile_policy is None:
            from ..operator_spend import compile_budget_policy as compile_policy
        if ledger_factory is None:
            from ..operator_spend import OperatorSpendLedger as ledger_factory
        # Membership first: the store refuses a meter from a run outside the project.
        bind_run(project_id, run_id=run_id, algorithm=algorithm, directory=run_directory)
        policy = compile_policy(operator_dir, project_id)
        raw_rules = policy.get("rules", [])
        rules = [BudgetRule.from_compiled(r) for r in raw_rules]  # type: ignore[union-attr]
        rules.extend(extra_rules)
        return cls(project_id=project_id, run_id=run_id, rules=rules,
                   record_breach=record_breach if record_breach is not None else _append_breach,
                   ledger=ledger_factory(Path(str(policy["database"]))), clock=clock)

    def observe(self, event: Mapping[str, object]) -> None:
        if event.get("kind") != "settled":
            return
        # Both fields are cumulative run totals and may be absent: keep the maximum.
        micros, tokens = event.get("spent_micros"), event.get("total_tokens")
        with self._lock:
            if type(micros) is int and micros >= 0:
                self._usd = max(self._usd, micros / 1_000_000)
            if type(tokens) is int and tokens >= 0:
                self._tokens = max(self._tokens, float(tokens))
            # Per-provider USD under the native meter names (`inference:<provider>`), so a
            # project rule written for native runs binds Temper-path runs too.
            usage = event.get("model_usage")
            if isinstance(usage, list):
                by_provider: dict[str, float] = {}
                for row in usage:
                    if not isinstance(row, Mapping):
                        continue
                    model, cost = row.get("model"), row.get("cost_usd")
                    if cost is None:
                        # A model with an unpriced call has no complete cost; its priced
                        # part is still known spend (a lower bound), never dropped.
                        cost = row.get("priced_cost_usd")
                    # Planner routes are `provider/model`; a bare model ID names no provider,
                    # so its cost counts only toward `temper:spend`.
                    if isinstance(model, str) and "/" in model and type(cost) in (int, float) and cost >= 0:
                        provider = model.split("/", 1)[0]
                        by_provider[provider] = by_provider.get(provider, 0.0) + float(cost)
                for provider, cost in by_provider.items():
                    self._provider_usd[provider] = max(self._provider_usd.get(provider, 0.0), cost)
        if self._ledger is not None:
            slot = _settle_key(event)
            if slot is not None:
                self._journal(slot)
            self._refresh()

    def meters(self) -> dict[Meter, float]:
        """This run's own lifetime meters (a resumed run's wall clock included)."""
        with self._lock:
            return {
                (TEMPER_METER_SPEND, "usd"): self._usd,
                (TEMPER_METER_TOKENS, "tokens"): self._tokens,
                (TEMPER_METER_WALL, "wall_seconds"): self._wall_base + max(0.0, self._clock() - self._started),
                **{
                    (f"inference:{provider}", "usd"): cost
                    for provider, cost in self._provider_usd.items()
                },
            }

    def project_totals(self, rule: BudgetRule) -> Optional[float]:
        """Lifetime receipts in the rule's scope: the store plus this run's unjournaled spend."""
        meter: Meter = (rule.meter, rule.unit)
        own = self.meters().get(meter)
        if self._ledger is None:
            return own
        with self._lock:
            stored = [
                value for (project, name, unit), value in self._store.items()
                if (name, unit) == meter and (rule.project_id is None or str(project) == rule.project_id)
            ]
            pending = max(0.0, own - self._journaled.get(meter, 0.0)) if own is not None else 0.0
        if not stored and own is None:
            return None
        return sum(stored) + pending

    def _journal(self, slot: str) -> None:
        for meter, cumulative in self.meters().items():
            with self._lock:
                increment = cumulative - self._journaled.get(meter, 0.0)
                measurement = spend_measurement_id(self.run_id, slot, *meter)
                # Already journaled (a replayed slot): the remainder rolls into the next slot.
                if increment <= 0.0 or measurement in self._journaled_ids:
                    continue
            observation = SpendObservation(
                measurement_id=measurement, project_id=self.project_id, meter=meter[0],
                unit=meter[1], value=increment, run_id=self.run_id,
            )
            try:
                self._ledger.record(observation)  # type: ignore[union-attr]
            except (OperatorError, OSError, ValueError) as error:
                # Unjournaled spend still counts toward this run's control decisions.
                code = error.code if isinstance(error, OperatorError) else "spend_ledger_write_failed"
                with self._lock:
                    self.failures.append(SinkFailure(str(code), f"spend:{slot}:{meter[0]}:{meter[1]}", str(error)))
                continue
            with self._lock:
                self._journaled[meter] = self._journaled.get(meter, 0.0) + increment
                self._journaled_ids.add(measurement)
                key = (self.project_id, *meter)
                self._store[key] = self._store.get(key, 0.0) + increment

    def _refresh(self) -> None:
        try:
            observations = self._ledger.lifetime_receipts()  # type: ignore[union-attr]
        except (OperatorError, OSError) as error:
            code = error.code if isinstance(error, OperatorError) else "spend_ledger_unavailable"
            with self._lock:
                self.failures.append(SinkFailure(str(code), "spend:refresh", str(error)))
            return
        store: dict[tuple[UUID, str, str], float] = {}
        journaled: dict[Meter, float] = {}
        ids: set[UUID] = set()
        for row in observations:
            key = (row.project_id, row.meter, row.unit)
            store[key] = store.get(key, 0.0) + row.value
            if row.run_id == self.run_id:
                ids.add(row.measurement_id)
                # Only this budget's own increments (declared, name-based IDs) are what it has
                # journaled. The run's spend-authority settlements (a critic call reserved and
                # settled under `inference:<provider>`, time-ordered reservation IDs) are
                # other spend: they count in `_store`, never against this run's own meters.
                if row.measurement_id.version == _JOURNAL_ID_VERSION:
                    journaled[(row.meter, row.unit)] = journaled.get((row.meter, row.unit), 0.0) + row.value
        with self._lock:
            self._store, self._journaled, self._journaled_ids = store, journaled, ids

    def control(self) -> Optional[ControlDecision]:
        decision: Optional[ControlDecision] = None
        for rule in self.rules:
            if rule.source != "receipt" or rule.period not in (None, "lifetime"):
                continue
            observed = self.project_totals(rule)
            if observed is None or observed < rule.limit:
                continue
            detail = {
                "scope": "project" if rule.project_id is not None else "global",
                "meter": rule.meter, "unit": rule.unit, "limit": rule.limit,
                "observed": observed, "period": "lifetime", "action": rule.action.value,
                "project_id": str(self.project_id),
            }
            self._note_breach(rule, detail)
            if decision is None or (rule.action is ControlAction.STOP and decision.action is ControlAction.PAUSE):
                decision = ControlDecision(rule.action, SPEND_BUDGET_REACHED, detail)
        return decision

    def _note_breach(self, rule: BudgetRule, detail: Mapping[str, object]) -> None:
        key = (rule.meter, rule.unit, "lifetime")
        with self._lock:
            if key in self._recorded or self._record_breach is None:
                return
            self._recorded.add(key)
        record = {
            "kind": "breach", "project_id": str(self.project_id), "scope": detail["scope"],
            "meter": rule.meter, "unit": rule.unit, "period": "lifetime",
            "limit": rule.limit, "observed": detail["observed"], "action": rule.action.value,
        }
        try:
            self._record_breach(record, self.run_id)
        except (OperatorError, OSError, ValueError) as error:
            # The breach still pauses the run; the evidence failure stays typed and inspectable.
            code = error.code if isinstance(error, OperatorError) else "glyph_write_failed"
            with self._lock:
                self.failures.append(SinkFailure(str(code), f"breach:{rule.meter}:{rule.unit}", str(error)))


def _append_breach(record: Mapping[str, object], run_id: UUID) -> None:
    from ..operator_glyph import append_record

    operation = declared_id("hillclimb-temper-breach", [str(run_id), str(record["meter"]), str(record["unit"])])
    append_record(record, operation_id=operation, run_id=run_id)


# --- Composition --------------------------------------------------------------------------


class ReportTick(Protocol):
    def tick(self) -> object: ...


class TemperReporter:
    """Ticks a project's `TemperReportDispatch` in the background for one Temper-path run.

    It stops by itself once the run's receipt exists, and on `close`; both end with one
    last tick so the final champion and errors are reported. A failed tick is kept in
    `failures` with its typed code and never stops the run.
    """

    def __init__(self, dispatch: ReportTick, *, receipt: Path, interval_seconds: float = 2.0) -> None:
        self._dispatch = dispatch
        self._receipt = receipt
        self._interval = interval_seconds
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._finished = False
        self._ticks = 0
        self.failures: list[SinkFailure] = []
        self._thread = threading.Thread(target=self._watch, name="hc-temper-reporter", daemon=True)
        self._thread.start()

    def _tick(self) -> None:
        with self._lock:
            self._ticks += 1
            try:
                self._dispatch.tick()
            except Exception as error:  # reports never stop the run
                code = getattr(error, "code", None)
                self.failures.append(SinkFailure(
                    code if isinstance(code, str) else "report_dispatch_failed",
                    f"tick-{self._ticks}",
                    f"{type(error).__name__}: {error}"[:500],
                ))

    def _finish(self) -> None:
        with self._lock:
            if self._finished:
                return
            self._finished = True
        self._tick()

    def _watch(self) -> None:
        while not self._stop.wait(self._interval):
            if self._receipt.exists():
                break
            self._tick()
        self._finish()

    def close(self, *, timeout_seconds: float = 30.0) -> None:
        self._stop.set()
        self._thread.join(timeout_seconds)
        self._finish()


@dataclass
class SinkOperator:
    """Wrap a critic/reply operator with Glyph and budget sinks, and a project's reporter."""

    base: TemperOperator = field(default_factory=NullOperator)
    glyph: Optional[TemperGlyphSink] = None
    budget: Optional[TemperBudget] = None
    reporter: Optional[TemperReporter] = None

    def close(self) -> None:
        if self.reporter is not None:
            self.reporter.close()

    def review(self, review: PromotionReview) -> ReviewDecision:
        return self.base.review(review)

    def observe(self, event: Mapping[str, object]) -> None:
        if self.glyph is not None:
            self.glyph.observe(event)
        if self.budget is not None:
            self.budget.observe(event)
        self.base.observe(event)

    def control(self) -> Optional[ControlDecision]:
        own = self.budget.control() if self.budget is not None else None
        base = self.base.control()
        if own is not None and (base is None or own.action is ControlAction.STOP):
            return own
        return base

    def take_replies(self) -> Sequence[OperatorReply]:
        return self.base.take_replies()

    def replies_applied(self, replies: Sequence[OperatorReply], *, step: int) -> None:
        self.base.replies_applied(replies, step=step)
