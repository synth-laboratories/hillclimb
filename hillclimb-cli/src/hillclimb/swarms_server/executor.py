"""Background autoresearch and specialty worker, planning helpers, and closeout orchestration."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from functools import partial
from pathlib import Path
from typing import Any
from uuid import UUID

from .. import launcher as _launcher
from .. import request as _req
from ..autoresearch import slot_wait as _slot_wait
from ..autoresearch.plan_runner import build_plan_target_adapter, run_plan_autoresearch
from ..autoresearch.pricing import DEFAULT_AUTORESEARCH_MODEL, validate_allowed_model
from ..autoresearch.request import OptimizationRequest
from ..autoresearch.role_roster import RoleModelRoster
from ..autoresearch.runtime import run_autoresearch
from ..autoresearch.sandboxes.base import SandboxCleanupError
from ..autoresearch.specialty_log import specialty_run_log_for
from ..autoresearch.target import HarborTargetAdapter, build_target_adapter
from ..autoresearch.temper_checkpoint import (
    AttemptState,
    TemperCheckpointError,
    attempt_states,
    load_checkpoint,
)
from ..evaluation_progress import EvaluationProgress
from ..objective_measurements import OBJECTIVE_MEASURED, ObjectiveMeasurement
from ..removed_knobs import (
    RemovedKnobError,
    derived_step_bound,
    reject_plateau_rounds,
    reject_rounds,
    strip_stored_rounds,
)
from ..sdk.campaign import Campaign
from ..sdk.receipt import RunReceipt
from .ar_event_projector import (
    _SLOT_PROGRESS_FIELDS,
    _is_num,
    _is_seed_slot_row,
    _make_ar_event_handler,
    _sandbox_state_from_phase,
    _sleep_interruptible,
)
from .limit_watchdog import _started_ms, limit_breach
from .specialty_daemon_runner import (
    _GELO_DECISION_SCHEMA,
    _GEPA_DECISION_SCHEMA,
    _MAPO_DECISION_SCHEMA,
    _MIPRO_DECISION_SCHEMA,
    _NATIVE_DECISION_SCHEMAS,
    _OHCO_DECISION_SCHEMA,
    _cancelled_specialty_receipt,
    _daemon_supports_gateway_wall_policy,
    _gelo_paired_evidence,
    _gepa_decision_evidence,
    _gepa_validation_measurements,
    _is_daemon_executable,
    _mapo_decision_evidence,
    _mapo_validation_measurements,
    _mipro_decision_evidence,
    _mipro_full_validation,
    _NativeDaemonUnconfirmed,
    _ohco_decision_evidence,
    _ohco_validation_measurements,
    _run_daemon_specialty_loop,
    _SpecialtyDaemonFailure,
    _stop_daemon_pid,
    _sync_daemon_trials,
    _write_specialty_artifacts,
)
from .specialty_gepa_runner import (
    _execute_specialty_plan,
    _legacy_specialty_plan,
)
from .specialty_limits import positive_limit
from .store import SwarmsStore
from .wire import SwarmsHttpError, utc_now_ms, utc_now_rfc3339

_LOGGER = logging.getLogger(__name__)
__all__ = [
    "LiveRun",
    "SwarmsServerConfig",
    "execute_run_worker",
    "EventStreamCursor",
    "parse_optimizer_type",
    "parse_positive_usd",
    "resolve_plan",
    "validate_launch_body",
    # Re-exported helpers preserved for backward compatibility with callers and tests.
    "_GELO_DECISION_SCHEMA",
    "_GEPA_DECISION_SCHEMA",
    "_MAPO_DECISION_SCHEMA",
    "_MIPRO_DECISION_SCHEMA",
    "_NATIVE_DECISION_SCHEMAS",
    "_OHCO_DECISION_SCHEMA",
    "_SLOT_PROGRESS_FIELDS",
    "_NativeDaemonUnconfirmed",
    "_SpecialtyDaemonFailure",
    "_cancelled_specialty_receipt",
    "_daemon_supports_gateway_wall_policy",
    "_execute_specialty_plan",
    "_finalize_failure",
    "_finalize_success",
    "_gelo_paired_evidence",
    "_gepa_decision_evidence",
    "_gepa_validation_measurements",
    "_is_daemon_executable",
    "_is_num",
    "_is_seed_slot_row",
    "_legacy_specialty_plan",
    "_make_ar_event_handler",
    "_mapo_decision_evidence",
    "_mapo_validation_measurements",
    "_mipro_decision_evidence",
    "_mipro_full_validation",
    "_ohco_decision_evidence",
    "_ohco_validation_measurements",
    "_run_daemon_specialty_loop",
    "_sandbox_state_from_phase",
    "_sleep_interruptible",
    "_stop_daemon_pid",
    "_sync_daemon_trials",
    "_write_specialty_artifacts",
]
_ALLOWED_TOPOLOGIES = frozenset(
    {"single", "parallel-relay", "agy-inspired", "islands", "specialist-roles", "tournament-synth"}
)
_VALID_OPT_TYPES = frozenset({_launcher.OptimizerType.SPECIALTY.value, _launcher.OptimizerType.AUTORESEARCH.value})


def default_state_dir() -> Path:
    """Return ``$HILLCLIMB_HOME/swarms-server`` (default ``~/.hillclimb/swarms-server``)."""
    configured = os.environ.get("HILLCLIMB_HOME", "").strip()
    home = Path(configured).expanduser() if configured else Path.home() / ".hillclimb"
    return home / "swarms-server"


@dataclass(frozen=True, slots=True)
class SwarmsServerConfig:
    """Configuration for the local Swarms endpoint-swap HTTP server."""

    host: str = "127.0.0.1"
    port: int = 8787
    state_dir: Path = field(default_factory=default_state_dir)
    api_token: str | None = None
    no_auth: bool = False
    loopback: bool = False
    tick_delay_seconds: float = 0.0
    daemon_url: str | None = None


@dataclass
class LiveRun:
    """In-memory handle for a currently executing local run."""

    run_id: str
    stop_event: threading.Event = field(default_factory=threading.Event)
    pause_event: threading.Event = field(default_factory=threading.Event)
    steering_messages: list[str] = field(default_factory=list)
    thread: threading.Thread | None = None
    native_campaign: Campaign | None = None
    native_wall_policy: bool = False
    # Set when a restarted gateway adopts a Temper-path run: resume from its checkpoint.
    resume_checkpoint: bool = False
    limit_stop_reason: str | None = None  # set by the limit watchdog before it sets stop_event

    dispatch_lock: threading.Lock = field(default_factory=threading.Lock)
    dispatch_guarded: bool = False
    active_dispatches: int = 0

    @contextmanager
    def admit_dispatch(self, should_stop: Callable[[], bool], *, limit_reached: Callable[[], bool]) -> Iterator[bool]:
        while True:
            with self.dispatch_lock:
                stopped = self.stop_event.is_set() or should_stop()
                if stopped or not self.pause_event.is_set():
                    stopped = stopped or limit_reached() or self.stop_event.is_set()
                    if not stopped:
                        self.active_dispatches += 1
                    break
            self.stop_event.wait(0.05)
        try:
            yield not stopped
        finally:
            if not stopped:
                with self.dispatch_lock:
                    self.active_dispatches -= 1


def _http_422(code: str, title: str, detail: str) -> SwarmsHttpError:
    return SwarmsHttpError(422, code=code, title=title, detail=detail)


def parse_positive_usd(raw: Any, *, field_name: str) -> float:
    """Parse and validate a positive finite USD decimal amount."""
    if not isinstance(raw, (str, int, float, Decimal)) or isinstance(raw, bool):
        raise _http_422("invalid_launch_request", "Invalid budget", f"{field_name} must be a positive decimal amount")
    try:
        dec = Decimal(str(raw))
    except InvalidOperation as exc:
        raise _http_422("invalid_launch_request", "Invalid budget", f"{field_name} is not a valid decimal") from exc
    if not dec.is_finite() or dec <= 0:
        raise _http_422("invalid_launch_request", "Invalid budget", f"{field_name} must be positive and finite")
    return float(dec)


@dataclass(frozen=True, slots=True)
class EventStreamCursor:
    """Position in a run's event stream and its closeout milestones."""

    sequence: int = 0
    milestone: int = 0

    @classmethod
    def parse(cls, raw: str | None) -> EventStreamCursor:
        if raw is None or not raw.strip():
            return cls()
        # The optional +N is a client receipt count, independent of the wire milestone.
        match = re.fullmatch(r"([0-9]{1,19})(?:\.([0-9]{1,9}))?(?:\+[0-9]{1,9})?", raw.strip())
        if match is None:
            raise ValueError("Last-Event-ID must identify a run event or milestone")
        sequence = int(match[1])
        if sequence > 2**63 - 1:
            raise ValueError("Last-Event-ID exceeds the event sequence range")
        milestone = int(match[2]) if match[2] is not None else 0
        if milestone > 3 or (sequence == 0 and milestone):
            raise ValueError("Last-Event-ID exceeds the closeout milestone range")
        return cls(sequence, milestone)

def parse_optimizer_type(raw: Any, *, field_name: str = "optimizer_type") -> str | None:
    """Validate an optional `optimizer_type` (`specialty` | `autoresearch`)."""
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise _http_422("invalid_optimizer_type", "Invalid optimizer_type", f"{field_name} must be 'specialty' or 'autoresearch'")
    if (cleaned := raw.strip().lower()) not in _VALID_OPT_TYPES:
        raise _http_422("invalid_optimizer_type", "Invalid optimizer_type", f"{field_name} must be 'specialty' or 'autoresearch', got {raw!r}")
    return cleaned


def validate_launch_body(
    body: Mapping[str, Any], *, server_loopback: bool
) -> tuple[str, Mapping[str, Any], float, dict[str, str], bool]:
    """Validate core `LaunchRequest` fields and return `(message, limits, budget_usd, labels, is_loopback)`."""
    message = body.get("message")
    if not isinstance(message, str) or not message.strip() or "\0" in message:
        raise _http_422("invalid_launch_request", "Invalid launch message", "LaunchRequest.message must be a non-blank string without NUL bytes")
    limits = body.get("limits")
    if not isinstance(limits, Mapping):
        raise _http_422("invalid_launch_request", "Missing limits", "limits is required")
    max_charge = limits.get("maximum_charge")
    if not isinstance(max_charge, Mapping) or max_charge.get("currency") != "USD":
        raise _http_422("invalid_launch_request", "Invalid maximum_charge", "limits.maximum_charge must specify USD currency and positive amount")
    budget_usd = parse_positive_usd(max_charge.get("amount"), field_name="limits.maximum_charge.amount")
    raw_labels = body.get("labels") or {}
    if not isinstance(raw_labels, Mapping) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in raw_labels.items()):
        raise _http_422("invalid_launch_request", "Invalid labels", "labels must be a string-to-string mapping")
    labels = dict(raw_labels)
    for k in labels:
        if k.strip().lower().startswith("hillclimb."):
            raise _http_422(
                "reserved_label_namespace", "Reserved label namespace",
                f"Label key {k!r} uses reserved 'hillclimb.*' control namespace; use typed request fields instead",
            )
    top_opt = parse_optimizer_type(body.get("optimizer_type"), field_name="optimizer_type")
    raw_opt = body.get("optimizer")
    try:
        for tbl, where in ((body, "LaunchRequest"), (limits, "limits"), (raw_opt.get("params") if isinstance(raw_opt, Mapping) else None, "optimizer.params")):
            reject_rounds(tbl, where)
            reject_plateau_rounds(tbl, where)
    except RemovedKnobError as exc:
        raise _http_422("removed_field", "Removed launch field", str(exc)) from exc
    nested_opt = parse_optimizer_type(raw_opt.get("optimizer_type"), field_name="optimizer.optimizer_type") if isinstance(raw_opt, Mapping) else None
    if len({t for t in (top_opt, nested_opt) if t is not None}) > 1:
        raise _http_422("optimizer_type_mismatch", "Conflicting optimizer_type", "Conflicting optimizer_type values provided across request body and optimizer")
    if not server_loopback:
        raise _http_422("live_target_required", "Live target required", "Use a synth.run.request.v2 body declaring affordances.target for local live execution.")
    return message, limits, budget_usd, labels, True


def resolve_plan(
    *,
    profile: str,
    labels: Mapping[str, str],
    limits: Mapping[str, Any],
    optimizer: Any,
    requested_optimizer_type: Any = None,
    requested_model: Any = None,
    wall_time_seconds: int = 1200,
) -> tuple[str, str, int, int, str]:
    """Map synth-v1 launch fields to `(algorithm, topology, workers, steps, model)`."""
    raw_workers = limits.get("parallel_workers")
    exp_w = int(raw_workers) if isinstance(raw_workers, int) and raw_workers >= 1 else None
    label_topo = str(labels.get("hillclimb.topology") or "").strip().lower()
    label_algo = str(labels.get("hillclimb.algorithm") or "").strip().lower()
    steps = derived_step_bound(wall_time_seconds)

    prof_low = profile.strip().lower()
    if prof_low == "ar-single" or label_algo in {"ar-single", "autoresearch"}:
        algorithm, topology, workers = "ar-single", "single", 1
    elif prof_low == "ar-swarm" or label_algo in {"ar-swarm", "autoresearch-swarms"}:
        topology = label_topo if label_topo in _ALLOWED_TOPOLOGIES and label_topo != "single" else "parallel-relay"
        algorithm, workers = "ar-swarm", max(2, exp_w or 2)
    elif prof_low.startswith("specialty-") or (
        prof_low in _launcher.ALGORITHM_CHOICES and _launcher.optimizer_type_for(prof_low) is _launcher.OptimizerType.SPECIALTY
    ):
        algorithm, topology, workers = prof_low.removeprefix("specialty-"), "single", 1
    elif label_algo in _launcher.ALGORITHM_CHOICES and _launcher.optimizer_type_for(label_algo) is _launcher.OptimizerType.SPECIALTY:
        algorithm, topology, workers = label_algo, "single", 1
    elif label_topo == "single":
        algorithm, topology, workers = "ar-single", "single", 1
    elif label_topo in _ALLOWED_TOPOLOGIES:
        topology, workers = label_topo, 1 if label_topo == "single" else max(2, exp_w or 2)
        algorithm = "ar-single" if label_topo == "single" else "ar-swarm"
    elif exp_w is not None and exp_w > 1:
        algorithm, topology, workers = "ar-swarm", "parallel-relay", exp_w
    else:
        algorithm, topology, workers = "ar-single", "single", 1

    resolved_opt = _launcher.optimizer_type_for(algorithm).value if algorithm in _launcher.ALGORITHM_CHOICES else _launcher.OptimizerType.AUTORESEARCH.value
    explicit_opt = (
        parse_optimizer_type(requested_optimizer_type, field_name="optimizer_type")
        or parse_optimizer_type(labels.get("hillclimb.optimizer_type"), field_name="labels['hillclimb.optimizer_type']")
        or (parse_optimizer_type(optimizer.get("optimizer_type"), field_name="optimizer.optimizer_type") if isinstance(optimizer, Mapping) else None)
    )
    if explicit_opt is not None and explicit_opt != resolved_opt:
        raise _http_422(
            "optimizer_type_mismatch", "Optimizer type mismatch",
            f"Requested optimizer_type {explicit_opt!r} does not match resolved algorithm {algorithm!r} ({resolved_opt!r})",
        )
    if requested_model is not None and (not isinstance(requested_model, str) or not requested_model.strip()):
        raise _http_422("invalid_launch_request", "Invalid model", "LaunchRequest.model must be a non-empty string when provided")
    raw_model = labels.get("hillclimb.model") or (requested_model.strip() if isinstance(requested_model, str) else "")
    model = str(raw_model or DEFAULT_AUTORESEARCH_MODEL).strip()
    try:
        validate_allowed_model(model)
    except ValueError as exc:
        raise _http_422("provider_policy_invalid", "Disallowed model", str(exc)) from exc
    _require_approved_model_provider(model)
    return algorithm, topology, workers, steps, model


def _require_approved_model_provider(model: str) -> None:
    """Refuse a launch model whose provider a release build cannot route to, at admission.

    The planner applies the same allowlist to `execution_override.model_pool`; checking here
    keeps the refusal a typed 422 before a run exists, never a run that fails afterwards.
    """
    from ..request.model_routes import model_route_from_id
    from ..request.planner_preflight import _unapproved_provider_violations

    route = model_route_from_id(model)
    if not route.provider:
        return
    violations = _unapproved_provider_violations([route.provider.lower()], "model")
    if violations:
        raise SwarmsHttpError(
            422, code="provider_not_approved", title="Provider not approved",
            detail=violations[0].message, retryable=False,
            extra={"next_action": "Launch with a model on an approved provider, e.g. chatgpt/gpt-6-luna."},
        )


def _finalize_success(
    *,
    store: SwarmsStore,
    run_id: str,
    owner_id: str,
    sandbox_id: str,
    run_dir: Path,
    result: Any,
    cancelled: bool,
    cleanup_confirmed: bool = True,
    limit_stop_reason: str | None = None,
) -> dict[str, Any] | None:
    now = utc_now_rfc3339()
    final_state = "completed" if limit_stop_reason else ("cancelled" if (cancelled or result.status == "cancelled") else "completed")
    summary_bytes = (
        (run_dir / "summary.json").read_bytes()
        if (run_dir / "summary.json").is_file()
        else json.dumps({"run_id": run_id, "status": final_state}, indent=2).encode()
    )
    cleanup_confirmed = cleanup_confirmed and json.loads(summary_bytes).get("cleanup_confirmed") is not False
    if limit_stop_reason:
        summary_bytes = json.dumps({**json.loads(summary_bytes), "status": final_state, "stop_reason": limit_stop_reason}, indent=2).encode()
    log_bytes = (
        (run_dir / "RESEARCH_LOG.md").read_bytes()
        if (run_dir / "RESEARCH_LOG.md").is_file()
        else f"# Research Log\n\nRun `{run_id}` finished with status `{final_state}`.\n".encode()
    )
    champion_policy = getattr(result, "champion_policy", None)
    winning_bytes = (json.dumps({
        "run_id": run_id, "champion_policy_id": result.champion_policy_id,
        "best_score": result.best_score, "seed_score": result.seed_score,
        "best_candidate": dict(result.best_candidate_map),
        **({"policy": dict(champion_policy)} if champion_policy is not None else {}),
    }, indent=2, sort_keys=True) + "\n").encode()
    answer_md = (
        f"# Hillclimb Run Result ({result.algorithm})\n\n"
        f"- **Run ID:** `{run_id}`\n- **Status:** `{final_state}`\n"
        f"- **Seed Score:** `{result.seed_score}`\n- **Best Score:** `{result.best_score}`\n"
        f"- **Champion Policy:** `{result.champion_policy_id}`\n- **Steps:** `{result.steps}`\n"
    )
    outputs = [
        ("result.md", answer_md.encode(), "text/markdown"),
        ("summary.json", summary_bytes, "application/json"),
        ("RESEARCH_LOG.md", log_bytes, "text/markdown"),
        ("winning_policy.json", winning_bytes, "application/json"),
    ]
    for extra, mime in (("receipt.json", "application/json"), ("research_log.jsonl", "application/x-ndjson")):
        if (ep := run_dir / extra).is_file():
            outputs.append((extra, ep.read_bytes(), mime))

    final_summary = json.loads(summary_bytes)
    model_usage_rows = final_summary.get("model_usage")
    mu_cost: float | None = None
    mu_in = mu_cached = mu_out = 0
    saw_mu_tokens = False
    if isinstance(model_usage_rows, list):
        for row in model_usage_rows:
            if not isinstance(row, Mapping):
                continue
            rcost = row.get("cost_usd")
            if isinstance(rcost, (int, float)) and not isinstance(rcost, bool) and math.isfinite(float(rcost)) and float(rcost) >= 0.0:
                mu_cost = round((mu_cost or 0.0) + float(rcost), 6)
            for key in ("input_tokens", "cached_tokens", "output_tokens"):
                val = row.get(key)
                if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
                    saw_mu_tokens = True
            mu_in += int(row.get("input_tokens") or 0) if isinstance(row.get("input_tokens"), int) else 0
            mu_cached += int(row.get("cached_tokens") or 0) if isinstance(row.get("cached_tokens"), int) else 0
            mu_out += int(row.get("output_tokens") or 0) if isinstance(row.get("output_tokens"), int) else 0

    spent_usd = getattr(result, "spent_usd", None)
    if spent_usd is None:
        spent_usd = final_summary.get("combined_spend_usd")
    if (spent_usd is None or float(spent_usd) == 0.0) and mu_cost is not None and mu_cost > 0.0:
        spent_usd = mu_cost
    raw_tokens = getattr(result, "total_tokens", None)
    raw_tokens = final_summary.get("total_tokens") if raw_tokens is None else raw_tokens
    raw_in = final_summary.get("input_tokens")
    raw_cached = final_summary.get("cached_tokens")
    raw_out = final_summary.get("output_tokens")
    if raw_in is None and saw_mu_tokens:
        raw_in = mu_in
    if raw_cached is None and saw_mu_tokens:
        raw_cached = mu_cached
    if raw_out is None and saw_mu_tokens:
        raw_out = mu_out
    current = store.get_run(run_id) or {}
    accounting_final = (
        final_summary.get("spend_state") != "unavailable"
        and final_summary.get("spend_reason_code") != _slot_wait.ABANDONED_SPEND_REASON
    )
    if not accounting_final and spent_usd is None:
        spent_usd = final_summary.get("priced_spend_lower_bound_usd")
    if not accounting_final and current.get("spent_usd") is not None:
        last_known_spend = float(current["spent_usd"])
        spent_usd = last_known_spend if spent_usd is None else max(last_known_spend, float(spent_usd))
    cur_meta = dict(current.get("metadata") or {})
    control = current.get("control")
    if final_state == "cancelled" and isinstance(control, Mapping) and control.get("command") == "cancel":
        control = {**control, "state": "completed"}
    if "live_slots" in cur_meta:
        cur_meta["live_slots"] = []
    if isinstance(final_summary.get("evaluation_progress"), Mapping):
        if ep := EvaluationProgress.parse(final_summary["evaluation_progress"]):
            cur_meta["evaluation_progress"] = ep.to_payload()
    fields = dict(
        state=final_state, pause=None, failure=None, spent_usd=spent_usd,
        input_tokens=int(raw_in) if isinstance(raw_in, int) and not isinstance(raw_in, bool) else None,
        cached_tokens=int(raw_cached) if isinstance(raw_cached, int) and not isinstance(raw_cached, bool) else None,
        output_tokens=int(raw_out) if isinstance(raw_out, int) and not isinstance(raw_out, bool) else None,
        total_tokens=int(raw_tokens) if raw_tokens is not None else None,
        metric_calls=int(result.metric_calls),
        best_score=float(result.best_score) if result.best_score is not None else None,
        seed_score=float(result.seed_score) if result.seed_score is not None else None,
        answer_text=answer_md, result_summary=json.loads(summary_bytes.decode("utf-8")),
        metadata=cur_meta, control=control, execution_closed=True, accounting_final=accounting_final,
        cleanup_complete=cleanup_confirmed, result_available=True, closed_at=now,
    )
    store.stage_closeout(
        run_id, owner_id=owner_id, fields=fields, sandbox_id=sandbox_id, outputs=outputs,
        event_extra={"status": final_state, "steps": int(result.steps)},
    )
    return store.publish_closeout(run_id, owner_id=owner_id)


def _finalize_failure(
    *,
    store: SwarmsStore,
    run_id: str,
    owner_id: str,
    sandbox_id: str,
    detail: str,
    cleanup_confirmed: bool = True,
    daemon_status: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    now = utc_now_rfc3339()
    fields: dict[str, Any] = {
        "state": "failed", "pause": None, "failure": {"code": "local_execution_failed", "detail": detail},
        "execution_closed": True, "accounting_final": True, "cleanup_complete": cleanup_confirmed,
        "result_available": False, "closed_at": now,
    }
    if daemon_status is not None:
        fields["accounting_final"] = daemon_status.get("status") != "in_doubt" and not any(
            type(amount) is int and amount > 0
            for amount in (daemon_status.get(key) for key in ("in_doubt_micros", "unknown_cost_ops", "reserved_micros"))
        )
        spent_micros = daemon_status.get("spent_micros")
        if type(spent_micros) is int and spent_micros >= 0:
            fields["spent_usd"] = spent_micros / 1_000_000
    store.stage_closeout(
        run_id, owner_id=owner_id, sandbox_id=sandbox_id, outputs=[], event_extra={"detail": detail},
        fields=fields,
    )
    return store.publish_closeout(run_id, owner_id=owner_id)


def execute_run_worker(
    *,
    config: SwarmsServerConfig,
    store: SwarmsStore,
    emit_event: Callable[..., dict[str, Any]],
    notify: Callable[[str], None],
    on_done: Callable[[str], None],
    run_id: str,
    owner_id: str,
    sandbox_id: str,
    live: LiveRun,
    is_loopback: bool,
    step_delay: float,
    resolved_plan: Any = None,
    record_worker_wall_expiry: Callable[[str], None] | None = None,
    on_closeout: Callable[[Mapping[str, Any]], None] | None = None,
) -> None:
    """Execute one run in a background worker thread and persist all events & outputs."""
    cleanup_ok = True
    closeout = None
    run_log = None
    run_dir = config.state_dir / "runs" / run_id
    active_plan: _req.ResolvedRunPlan | None = None
    try:
        with live.dispatch_lock:
            if (
                (rec := store.get_run(run_id)) is None or rec["execution_closed"]
                or store.execution_owner(run_id) != owner_id
            ):
                return
            startup_elapsed = 0.0
            started_monotonic = time.monotonic()
            started_ms = _started_ms(rec)
            if rec["started_at"] is not None and started_ms is None:
                raise TemperCheckpointError("temper_clock_invalid", "Run has an invalid persisted start time")
            if started_ms is not None:
                startup_elapsed = max(0.0, (utc_now_ms() - started_ms) / 1000)
            if live.native_campaign is None:
                started_at = rec["started_at"] or utc_now_rfc3339()
                state = rec["state"] if live.pause_event.is_set() or live.stop_event.is_set() else "running"
                store.update_run(run_id, only_open=True, state=state, started_at=started_at)
        run_dir.mkdir(parents=True, exist_ok=True)
        run_log = specialty_run_log_for(
            run_dir, optimizer_type=(rec.get("metadata") or {}).get("optimizer_type"), algorithm=rec.get("algorithm")
        )
        if live.native_campaign is None and not live.resume_checkpoint:
            store.upsert_task(run_id, "seed", "running")
        notify(run_id)
        cfg = rec["config"]

        if live.resume_checkpoint:
            store.repair_ar_step_projection(run_id)
        event_handler_lock = threading.Lock()

        def _ordered_event_handler(
            handler: Callable[[Mapping[str, object]], None],
        ) -> Callable[[Mapping[str, object]], None]:
            def _handle(ev: Mapping[str, object]) -> None:
                with event_handler_lock:
                    source_seq = ev.get("temper_source_seq")
                    if type(source_seq) is int and store.has_temper_event(run_id, source_seq):
                        return
                    handler(ev)
            return _handle

        v2_body = strip_stored_rounds(cfg.get("run_request_v2"))
        active_plan = (
            resolved_plan if resolved_plan is not None else (
                _req.plan_run(_req.run_request_from_mapping(v2_body)) if isinstance(v2_body, Mapping) else (
                    _legacy_specialty_plan(rec, cfg, config.state_dir, is_loopback)
                    if str(cfg.get("optimizer_type") or "").strip().lower() == _launcher.OptimizerType.SPECIALTY.value else None
                )
            )
        )
        if active_plan is not None:
            if active_plan.engine_family == "specialty":
                if run_log is None:
                    run_log = specialty_run_log_for(run_dir, optimizer_type="specialty", algorithm=active_plan.algorithm)
                spec_emit = run_log.tee_emit(emit_event) if run_log is not None else emit_event
                published: set[tuple[str, str, str, str, str]] = set()
                if live.native_campaign is not None:
                    for event in store.events_of_kind(run_id, OBJECTIVE_MEASURED):
                        try:
                            published.add(ObjectiveMeasurement.from_event(event).identity)
                        except ValueError:
                            continue

                def publish_specialty_objective(point: ObjectiveMeasurement) -> None:
                    if point.identity not in published:
                        emit_event(run_id, kind=OBJECTIVE_MEASURED, payload=point.to_payload())
                        published.add(point.identity)

                result: Any = _execute_specialty_plan(
                    active_plan, store=store, emit_event=spec_emit, run_id=run_id,
                    hillclimb_run_id=str(rec["hillclimb_run_id"]), run_dir=run_dir, live=live,
                    publish_objective=publish_specialty_objective, build_adapter=build_plan_target_adapter,
                )
                if isinstance(result, RunReceipt):
                    objective_id = active_plan.objectives.primary or "reward"
                    metrics = result.objective_metrics.get(objective_id, {})
                    for kind, score, evidence in (
                        ("baseline", metrics.get("seed_validation"), "seed"),
                        ("promotion", metrics.get("champion_validation") if not result.fell_back_to_seed else None, result.champion_policy_id),
                        ("evaluation", result.heldout_score, result.champion_policy_id),
                    ):
                        if score is not None and math.isfinite(score) and evidence:
                            split = "heldout" if kind == "evaluation" else "validation"
                            publish_specialty_objective(ObjectiveMeasurement(0, objective_id, score, split, kind, evidence))
                if run_log is not None:
                    run_log.phase(
                        "stopped", f"run {getattr(result, 'status', 'completed')}: best={getattr(result, 'best_score', None)}",
                        status=str(getattr(result, "status", "completed")), champion_score=getattr(result, "best_score", None),
                    )
            else:
                on_v2_ev = _ordered_event_handler(_make_ar_event_handler(
                    store=store, emit_event=emit_event, run_id=run_id, live=live, step_delay=step_delay, run_dir=run_dir,
                ))
                with live.dispatch_lock:
                    live.dispatch_guarded = True
                adapter = build_plan_target_adapter(active_plan)
                if isinstance(adapter, HarborTargetAdapter):
                    adapter.bind_run_id(
                        run_id, record_docker_lease=partial(store.record_docker_lease, run_id, owner_id=owner_id),
                    )

                def _wall_reached() -> bool:
                    current = store.get_run(run_id)
                    return current is None or limit_breach(current, now_ms=utc_now_ms()) is not None

                def _remaining_wall_seconds() -> float:
                    current = store.get_run(run_id)
                    if current is None or current["execution_closed"]:
                        return 0.0
                    elapsed = startup_elapsed + time.monotonic() - started_monotonic
                    current_started = _started_ms(current)
                    if current_started is not None:
                        elapsed = max(elapsed, (utc_now_ms() - current_started) / 1000)
                    return float(current["wall_time_seconds"] or active_plan.wall_time_seconds_max) - elapsed

                try:
                    resume = (
                        load_checkpoint(run_dir, run_id=str(rec["hillclimb_run_id"]), plan=active_plan)
                        if live.resume_checkpoint else None
                    )
                    result, _ = run_plan_autoresearch(
                        active_plan, target=adapter, output_dir=run_dir,
                        run_id=str(rec["hillclimb_run_id"]), on_event=on_v2_ev, stop_event=live.stop_event,
                        pause_event=live.pause_event, run_log=run_log, limit_stop=lambda: live.limit_stop_reason,
                        admit_dispatch=lambda should_stop: live.admit_dispatch(should_stop, limit_reached=_wall_reached),
                        remaining_wall_seconds=_remaining_wall_seconds, resume=resume,
                        project_id=UUID(cfg["project_id"]) if cfg.get("project_id") else None,
                        operator_roster=(
                            RoleModelRoster.from_mapping(cfg["operator_roster"])
                            if cfg.get("operator_roster") is not None else None
                        ),
                        operator_roster_pinned="operator_roster" in cfg,
                    )
                except BaseException:
                    if isinstance(adapter, HarborTargetAdapter):
                        try:
                            cleanup_ok = _slot_wait.bounded_close(
                                adapter.close, timeout_seconds=_slot_wait.ADAPTER_CLOSE_TIMEOUT_SECONDS, label=run_id[:12]
                            )
                        except SandboxCleanupError:
                            cleanup_ok = False
                    raise
        else:
            req = OptimizationRequest(
                target_kind="workspace" if is_loopback else ("container" if rec["labels"].get("hillclimb.target_url") else "harbor"),
                suite=f"swarms-{rec['profile']}", variant=None, target_url=rec["labels"].get("hillclimb.target_url"),
                target_workspace=Path(rec["labels"]["hillclimb.target_workspace"]) if rec["labels"].get("hillclimb.target_workspace") else None,
                topology=str(rec["topology"]), workers=int(rec["parallel_workers"]), steps=derived_step_bound(rec.get("wall_time_seconds")),
                models=(str(rec["model"]),), max_wall_seconds=float(rec.get("wall_time_seconds") or 1200),
                max_cost_usd=float(rec["budget_usd"]), max_tokens=int(rec["maximum_tokens"]) if rec.get("maximum_tokens") else None,
                sandbox_provider="local" if is_loopback else "docker", auto_scale=False, loopback=is_loopback, output_dir=run_dir,
                plateau_seconds=positive_limit((cfg.get("limits") or {}).get("plateau_seconds_max")),
            )
            adapter = build_target_adapter(request=req, seed_map={"policy": f"goal: {rec['goal_message'][:240]}"})
            if isinstance(adapter, HarborTargetAdapter):
                adapter.bind_run_id(
                    run_id, record_docker_lease=partial(store.record_docker_lease, run_id, owner_id=owner_id),
                )
            try:
                spec = adapter.describe_program()
                store.update_run(run_id, config={**dict(cfg), "levers": list(spec.levers), "sensors": list(spec.sensors)})
                on_ar_event = _ordered_event_handler(_make_ar_event_handler(
                    store=store, emit_event=emit_event, run_id=run_id, live=live, step_delay=step_delay, track_steps=True,
                ))
                result = run_autoresearch(
                    req, target=adapter, output_dir=run_dir, run_id=str(rec["hillclimb_run_id"]),
                    on_event=on_ar_event, stop_event=live.stop_event, pause_event=live.pause_event, run_log=run_log,
                )
            finally:
                close_fn = getattr(adapter, "close", None)
                if callable(close_fn):
                    try:
                        cleanup_ok = _slot_wait.bounded_close(
                            close_fn,
                            timeout_seconds=_slot_wait.ADAPTER_CLOSE_TIMEOUT_SECONDS,
                            label=run_id[:12],
                        )
                    except Exception as close_exc:  # noqa: BLE001 - preserve primary outcome; cleanup is unconfirmed
                        _LOGGER.warning("Legacy adapter close failed for %s: %s", run_id, close_exc)
                        cleanup_ok = False
        if record_worker_wall_expiry is not None and "wall_time_seconds_max" in (
            live.limit_stop_reason, getattr(result, "stop_reason", None),
        ):
            record_worker_wall_expiry(run_id)
        closeout = _finalize_success(
            store=store, run_id=run_id, owner_id=owner_id, sandbox_id=sandbox_id, run_dir=run_dir, result=result,
            cancelled=live.stop_event.is_set(), cleanup_confirmed=cleanup_ok, limit_stop_reason=live.limit_stop_reason,
        )
    except (_NativeDaemonUnconfirmed, TemperCheckpointError) as exc:
        if run_log is not None:
            run_log.failure(exc, stage="recovery")
        if store.mark_execution_in_doubt(run_id, str(exc), owner_id=owner_id):
            notify(run_id)
    except Exception as exc:  # noqa: BLE001
        if run_log is not None:
            run_log.failure(exc, stage="run")
        if not is_loopback and active_plan is not None and active_plan.engine_family == "autoresearch":
            try:
                unresolved = AttemptState.ISSUED in attempt_states(run_dir).values()
            except (OSError, ValueError, sqlite3.Error):
                unresolved = True
            if unresolved:
                if store.mark_execution_in_doubt(
                    run_id, f"Unsettled Temper attempt after {type(exc).__name__}: {exc}", owner_id=owner_id,
                ):
                    notify(run_id)
                return
        daemon_status = exc.status if isinstance(exc, _SpecialtyDaemonFailure) else None
        if daemon_status is not None and daemon_status.get("remote_wall_unconfirmed") is True:
            spend = daemon_status.get("spent_micros")
            if type(spend) is int and spend >= 0:
                store.update_run(run_id, only_open=True, spent_usd=spend / 1_000_000)
            if record_worker_wall_expiry is not None:
                record_worker_wall_expiry(run_id)
            if store.mark_execution_in_doubt(run_id, str(exc), owner_id=owner_id):
                notify(run_id)
        else:
            closeout = _finalize_failure(
                store=store, run_id=run_id, owner_id=owner_id, sandbox_id=sandbox_id,
                detail=f"{'HillclimbError' if isinstance(exc, _SpecialtyDaemonFailure) else type(exc).__name__}: {exc}",
                cleanup_confirmed=cleanup_ok and not isinstance(exc, SandboxCleanupError),
                daemon_status=daemon_status,
            )
    finally:
        try:
            if closeout is not None and on_closeout is not None:
                on_closeout(closeout)
        finally:
            on_done(run_id)
