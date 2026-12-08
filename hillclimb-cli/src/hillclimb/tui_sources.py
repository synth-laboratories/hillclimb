"""Local UDS, local snapshot, and fleet discovery RunSources for the Hillclimb TUI.

Supports all local Hillclimb algorithms:
- Specialty optimizers (gepa, mipro, go-ex/gelo, mapo, ohco) via hillclimb-daemon.
- Autoresearch optimizers (ar-single, ar-swarm) via AutoresearchDaemonBridge or hillclimb-daemon.
- Completed local runs on disk via LocalSnapshotRunSource.

Cloud Swarms (SynthV1RunSource) plugs into the same RunSource Protocol and FleetSnapshot.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
import json
import os
import re
from pathlib import Path
import time
import tomllib
from typing import TYPE_CHECKING, Any, Literal, Optional, Protocol, runtime_checkable
from urllib.parse import urlparse
from uuid import UUID

from .client import Client, Command, HillclimbError, Run
from .launcher import OptimizerType
from .tui_model import (
    BudgetSnapshot,
    CloudAuthState,
    CommandReceipt,
    ConnectionState,
    EventEntry,
    FieldAvailability,
    FleetSnapshot,
    MAX_EVENT_ENTRIES,
    MAX_OUTPUT_PREVIEW_BYTES,
    MAX_RESEARCH_LOG_NODES,
    MAX_RUN_LIST_ITEMS,
    OutputArtifact,
    QualifiedCursor,
    QualifiedRunId,
    ResearchLogNode,
    RunLifecycleState,
    RunObservation,
    RunOrigin,
    RunSource,
    RunSummary,
    SourceCapabilities,
    SourceHealthSnapshot,
    SourceKind,
    SourceProfile,
    WorkerSnapshot,
    optional_finite_float,
    optional_non_negative_int,
    parse_lifecycle_state,
    parse_optimizer_type_strict,
    parse_source_kind,
)

if TYPE_CHECKING:
    from .tui.stream_protocol import CursorDisposition, ResyncRequired, SseFrame, StreamCursor


__all__ = [
    "FleetSourceProvider",
    "LocalFleetDirectory",
    "LocalSnapshotRunSource",
    "LocalUdsRunSource",
    "MultiSourceFleetManager",
    "ResearchLogPage",
    "SourceCredentialResolver",
    "default_source_profiles",
    "default_sources_config_path",
    "load_source_profiles",
    "merge_source_profiles",
    "parse_local_observation",
    "read_research_log_page",
    "resolve_profile_auth_token",
]

_OUTPUT_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("result.md", "text/markdown"),
    ("RESEARCH_LOG.md", "text/markdown"),
    ("summary.json", "application/json"),
    ("heldout.json", "application/json"),
    ("pareto_report.json", "application/json"),
    ("status.json", "application/json"),
)


def _micros_to_usd(raw: object) -> Optional[float]:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw / 1_000_000.0
    return optional_finite_float(raw, field_name="micros")


def _extract_budget(status: Mapping[str, Any], core: Mapping[str, Any]) -> BudgetSnapshot:
    summary = core.get("summary_metrics")
    metrics = summary if isinstance(summary, Mapping) else {}
    spent = optional_finite_float(metrics.get("spent_usd"), field_name="spent_usd")
    if spent is None and status.get("spent_micros") is not None:
        spent = _micros_to_usd(status.get("spent_micros"))
    reserved = optional_finite_float(metrics.get("reserved_usd"), field_name="reserved_usd")
    if reserved is None and status.get("reserved_micros") is not None:
        reserved = _micros_to_usd(status.get("reserved_micros"))
    in_doubt = optional_finite_float(metrics.get("in_doubt_usd"), field_name="in_doubt_usd")
    if in_doubt is None and status.get("in_doubt_micros") is not None:
        in_doubt = _micros_to_usd(status.get("in_doubt_micros"))
    cap = optional_finite_float(metrics.get("cap_usd"), field_name="cap_usd")
    if cap is None and status.get("cap_micros") is not None:
        cap = _micros_to_usd(status.get("cap_micros"))
    tokens = optional_non_negative_int(metrics.get("total_tokens"), field_name="total_tokens")
    return BudgetSnapshot(
        spent_usd=spent,
        reserved_usd=reserved,
        in_doubt_usd=in_doubt,
        cap_usd=cap,
        tokens_total=tokens,
    )


def _extract_workers(
    core: Mapping[str, Any], algo: Mapping[str, Any]
) -> tuple[tuple[WorkerSnapshot, ...], FieldAvailability]:
    raw_workers = algo.get("active_workers")
    if isinstance(raw_workers, list):
        workers = tuple(
            WorkerSnapshot(
                worker_id=str(item.get("worker_id") or f"worker-{idx + 1}"),
                role=str(item.get("role") or "worker"),
                family=str(item.get("family") or "—"),
                experiment_id=str(item.get("experiment_id") or "—"),
                state="aborted" if item.get("aborted") else str(item.get("state") or "running"),
                sandbox_id=str(item["sandbox_id"]) if item.get("sandbox_id") else None,
            )
            for idx, item in enumerate(raw_workers[:MAX_RUN_LIST_ITEMS])
            if isinstance(item, Mapping)
        )
        return workers, FieldAvailability.AVAILABLE

    raw_agents = core.get("active_agents")
    if isinstance(raw_agents, list):
        workers = tuple(
            WorkerSnapshot(
                worker_id=str(item.get("role") or f"role-{idx + 1}"),
                role=str(item.get("role") or "agent"),
                family=f"x{item.get('count', 1)}",
                experiment_id="—",
                state="active",
            )
            for idx, item in enumerate(raw_agents[:MAX_RUN_LIST_ITEMS])
            if isinstance(item, Mapping)
        )
        return workers, FieldAvailability.AVAILABLE

    return (), FieldAvailability.UNAVAILABLE


def _extract_inbox(edits: Mapping[str, Any]) -> tuple[CommandReceipt, ...]:
    inbox = edits.get("inbox")
    if not isinstance(inbox, list):
        return ()
    receipts: list[CommandReceipt] = []
    for item in inbox[:MAX_EVENT_ENTRIES]:
        if not isinstance(item, Mapping):
            continue
        cmd = item.get("command")
        if isinstance(cmd, Mapping):
            inner = cmd.get("algo", cmd)
            label = next(iter(inner), "command") if isinstance(inner, Mapping) else str(inner)
        else:
            label = str(cmd or "command")
        state = str(item.get("status") or "admitted")
        receipts.append(
            CommandReceipt(
                op_id=str(item.get("op_id") or ""),
                command=label,
                status=state,
                reason=str(item["reason"]) if item.get("reason") else None,
                in_doubt=state == "in_doubt",
            )
        )
    return tuple(receipts)


@dataclass(frozen=True)
class ResearchLogPage:
    """One line-cursor page of `research_log.jsonl` parsed into `ResearchLogNode`s.

    `lines[i]` is the 1-based file line of `nodes[i]`; `next_line` is the 0-based line
    index to resume from, or `None` once the end of the file was reached.
    """

    nodes: tuple[ResearchLogNode, ...]
    lines: tuple[int, ...]
    availability: FieldAvailability
    next_line: Optional[int]


def read_research_log_page(
    run_directory: Optional[Path],
    *,
    start_line: int = 0,
    max_lines: int = MAX_RESEARCH_LOG_NODES,
) -> ResearchLogPage:
    """Parse at most `max_lines` raw lines of a run's research log starting at `start_line`."""
    if start_line < 0 or max_lines < 1:
        raise ValueError(f"start_line must be >= 0 and max_lines >= 1, got {start_line}, {max_lines}")
    if run_directory is None:
        return ResearchLogPage((), (), FieldAvailability.UNAVAILABLE, None)
    log_path = run_directory / "research_log.jsonl"
    if not log_path.is_file():
        return ResearchLogPage((), (), FieldAvailability.UNAVAILABLE, None)
    nodes: list[ResearchLogNode] = []
    node_lines: list[int] = []
    next_line: Optional[int] = None
    stop_at = start_line + max_lines
    try:
        with log_path.open("r", encoding="utf-8", errors="replace") as handle:
            for idx, raw_line in enumerate(handle):
                if idx < start_line:
                    continue
                if idx >= stop_at:
                    next_line = idx
                    break
                text = raw_line.strip()
                if not text:
                    continue
                try:
                    entry = json.loads(text)
                except json.JSONDecodeError:
                    continue
                if not isinstance(entry, Mapping):
                    continue
                score = optional_finite_float(
                    entry.get("score") if entry.get("score") is not None else entry.get("reward"),
                    field_name="research_log.score",
                )
                delta = optional_finite_float(entry.get("delta"), field_name="research_log.delta")
                nodes.append(
                    ResearchLogNode(
                        entry_id=str(entry.get("entry_id") or entry.get("id") or f"e-{idx + 1}"),
                        parent_id=str(entry["parent_id"]) if entry.get("parent_id") else None,
                        kind=str(entry.get("kind") or entry.get("entry_type") or "note"),
                        title=str(
                            entry.get("title")
                            or entry.get("hypothesis")
                            or entry.get("summary")
                            or entry.get("message")
                            or ""
                        )[:160],
                        score=score,
                        delta=delta,
                        status=str(entry.get("outcome") or entry.get("status") or ""),
                        worker_id=str(entry["worker_id"]) if entry.get("worker_id") else None,
                    )
                )
                node_lines.append(idx + 1)
    except OSError:
        return ResearchLogPage((), (), FieldAvailability.STALE, None)
    return ResearchLogPage(tuple(nodes), tuple(node_lines), FieldAvailability.AVAILABLE, next_line)


def _read_research_log(
    run_directory: Optional[Path],
) -> tuple[tuple[ResearchLogNode, ...], FieldAvailability]:
    page = read_research_log_page(run_directory)
    return page.nodes, page.availability


def _read_events_tail(run_directory: Optional[Path]) -> tuple[EventEntry, ...]:
    if run_directory is None:
        return ()
    events_path = run_directory / "events.jsonl"
    if not events_path.is_file():
        return ()
    entries: list[EventEntry] = []
    try:
        lines = events_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ()
    for idx, raw_line in enumerate(lines[-MAX_EVENT_ENTRIES:]):
        text = raw_line.strip()
        if not text:
            continue
        try:
            row = json.loads(text)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, Mapping):
            continue
        seq = row.get("seq")
        seq_int = seq if isinstance(seq, int) and seq >= 0 else idx + 1
        kind = str(row.get("event") or row.get("kind") or row.get("type") or "event")
        payload = row.get("payload") if isinstance(row.get("payload"), Mapping) else row
        summary_text = str(
            payload.get("summary")
            or payload.get("message")
            or payload.get("reason")
            or payload.get("status")
            or json.dumps(payload, separators=(",", ":"))
        )[:200]
        severity = "error" if any(tok in kind.lower() for tok in ("error", "fail", "timeout")) else "info"
        entries.append(
            EventEntry(
                seq=seq_int,
                kind=kind,
                timestamp=str(row.get("timestamp") or row.get("ts") or ""),
                summary=summary_text,
                severity=severity,
            )
        )
    return tuple(entries)


def _discover_outputs(run_directory: Optional[Path]) -> tuple[OutputArtifact, ...]:
    if run_directory is None or not run_directory.is_dir():
        return ()
    found: list[OutputArtifact] = []
    for filename, media_type in _OUTPUT_CANDIDATES:
        candidate = run_directory / filename
        if candidate.is_file():
            try:
                size = candidate.stat().st_size
            except OSError:
                size = None
            found.append(
                OutputArtifact(
                    name=filename,
                    media_type=media_type,
                    size_bytes=size,
                    path_or_id=str(candidate),
                )
            )
    return tuple(found)


def parse_local_observation(
    status: Mapping[str, Any],
    visuals: Mapping[str, Any],
    *,
    socket_path: Optional[Path] = None,
    connection_state: ConnectionState = ConnectionState.CONNECTED,
    connection_detail: Optional[str] = None,
) -> RunObservation:
    """Parse raw local daemon / AR-bridge status + visuals into a frozen RunObservation."""
    algorithm_id = str(status.get("algorithm_id") or "")
    if not algorithm_id.strip():
        raise ValueError("status payload missing required algorithm_id")
    run_id = str(status.get("run_id") or "")
    if not run_id.strip():
        raise ValueError("status payload missing required run_id")
    opt_type = parse_optimizer_type_strict(status.get("optimizer_type"), algorithm_id=algorithm_id)
    origin = (
        RunOrigin.LOCAL_AR_BRIDGE
        if opt_type is OptimizerType.AUTORESEARCH
        else RunOrigin.LOCAL_DAEMON
    )
    core = visuals.get("core") if isinstance(visuals.get("core"), Mapping) else {}
    algo = visuals.get("algo") if isinstance(visuals.get("algo"), Mapping) else {}
    edits = visuals.get("edits") if isinstance(visuals.get("edits"), Mapping) else {}

    state_rail = core.get("state_rail") if isinstance(core.get("state_rail"), Mapping) else {}
    raw_state = state_rail.get("current") or status.get("status")
    state = parse_lifecycle_state(raw_state)

    budget = _extract_budget(status, core)
    summary_metrics = core.get("summary_metrics")
    metrics = summary_metrics if isinstance(summary_metrics, Mapping) else {}

    dev_score = optional_finite_float(metrics.get("dev"), field_name="dev")
    if dev_score is None:
        dev_score = optional_finite_float(algo.get("incumbent_reward"), field_name="incumbent_reward")
    heldout_score = optional_finite_float(metrics.get("heldout"), field_name="heldout")

    raw_dir = status.get("directory")
    run_directory = Path(str(raw_dir)) if isinstance(raw_dir, str) and raw_dir.strip() else None

    summary = RunSummary(
        run_id=run_id,
        origin=origin,
        algorithm_id=algorithm_id,
        optimizer_type=opt_type,
        state=state,
        spent_usd=budget.spent_usd,
        cap_usd=budget.cap_usd,
        best_score=dev_score,
        directory=run_directory,
        socket_path=socket_path,
        algorithm_version=status.get("algorithm_version") if isinstance(status.get("algorithm_version"), str) else None,
    )

    workers, workers_avail = _extract_workers(core, algo)
    research_log, rl_avail = _read_research_log(run_directory)
    events = _read_events_tail(run_directory)
    outputs = _discover_outputs(run_directory)
    inbox = _extract_inbox(edits)

    raw_seq = core.get("event_seq") if core.get("event_seq") is not None else status.get("event_seq", 0)
    event_seq = raw_seq if isinstance(raw_seq, int) and raw_seq >= 0 else 0
    raw_epoch = status.get("epoch", 0)
    epoch = raw_epoch if isinstance(raw_epoch, int) and raw_epoch >= 0 else 0

    return RunObservation(
        summary=summary,
        event_seq=event_seq,
        epoch=epoch,
        budget=budget,
        dev_score=dev_score,
        heldout_score=heldout_score,
        rollouts_completed=optional_non_negative_int(
            metrics.get("rollouts_completed"), field_name="rollouts_completed"
        ),
        rollouts_per_second=optional_finite_float(
            metrics.get("rollouts_per_second"), field_name="rollouts_per_second"
        ),
        active_rollouts=optional_non_negative_int(
            metrics.get("active_rollouts"), field_name="active_rollouts"
        ),
        cache_hits=optional_non_negative_int(metrics.get("cache_hits"), field_name="cache_hits"),
        workers=workers,
        workers_availability=workers_avail,
        research_log=research_log,
        research_log_availability=rl_avail,
        events=events,
        outputs=outputs,
        inbox=inbox,
        raw_visuals=dict(visuals),
        raw_status=dict(status),
        observed_at_epoch_s=time.time(),
        connection_state=connection_state,
        connection_detail=connection_detail,
    )


class LocalUdsRunSource:
    """Live local RunSource communicating with hillclimb-daemon or AutoresearchDaemonBridge over UDS."""

    def __init__(self, run: Run, *, client: Optional[Client] = None) -> None:
        self._run = run
        self._owns_client = client is None
        self._client = client if client is not None else Client(run)
        self._origin = RunOrigin.LOCAL_DAEMON
        self._observer_dir: Optional[Path] = None

    @property
    def run(self) -> Run:
        return self._run

    @property
    def client(self) -> Client:
        return self._client

    @property
    def run_id(self) -> str:
        return str(self._run.run_id)

    @property
    def origin(self) -> RunOrigin:
        return self._origin

    @property
    def observer_dir(self) -> Path:
        if self._observer_dir is not None:
            return self._observer_dir
        if self._run.directory is not None:
            return self._run.directory / "observer"
        home = Path(os.environ.get("HILLCLIMB_HOME", Path.home() / ".hillclimb"))
        return home / "observer" / self.run_id

    def observe(self, *, timeout_seconds: float = 5.0) -> RunObservation:
        del timeout_seconds
        status = self._client.status()
        visuals = self._client.visuals()
        obs = parse_local_observation(status, visuals, socket_path=self._run.socket)
        self._origin = obs.summary.origin
        if obs.summary.directory is not None:
            self._observer_dir = obs.summary.directory / "observer"
        return obs

    def send_command(self, line: str, *, timeout_seconds: float = 5.0) -> CommandReceipt:
        require_source_capability(self, "controls")
        del timeout_seconds
        cleaned = line.strip()
        if not cleaned.startswith("/"):
            raise ValueError("LocalUdsRunSource.send_command expects a slash command")
        name, _, arg_text = cleaned[1:].partition(" ")
        cmd_name = name.strip().lower()
        try:
            if cmd_name == "pause":
                receipt = self._client.command(Command.PAUSE, enqueue=True)
            elif cmd_name == "resume":
                receipt = self._client.command(Command.RESUME, enqueue=True)
            elif cmd_name in {"cancel", "stop"}:
                receipt = self._client.command(Command.CANCEL, enqueue=True)
            elif cmd_name == "cap":
                amount = optional_finite_float(arg_text.strip(), field_name="cap")
                if amount is None or amount < 0:
                    raise ValueError("usage: /cap <usd>")
                receipt = self._client.command(
                    Command.SET_CAP, value=int(round(amount * 1_000_000)), enqueue=True
                )
            elif cmd_name == "steer":
                text = arg_text.strip()
                if not text:
                    raise ValueError("usage: /steer <instruction>")
                receipt = self._client.command(
                    Command.ALGO, value={"steer": {"instruction": text}}, enqueue=True
                )
            else:
                payload = json.loads(arg_text) if arg_text.strip() else {}
                receipt = self._client.command(
                    Command.ALGO, value={cmd_name: payload}, enqueue=True
                )
        except TimeoutError:
            return CommandReceipt(
                op_id="",
                command=cmd_name,
                status="in_doubt",
                reason=f"upstream_timeout:local_daemon:{cmd_name}",
                in_doubt=True,
            )
        return CommandReceipt(
            op_id=str(receipt.get("op_id") or ""),
            command=cmd_name,
            status=str(receipt.get("status") or "admitted"),
            reason=str(receipt["reason"]) if receipt.get("reason") else None,
            in_doubt=str(receipt.get("status") or "") == "in_doubt",
        )

    def read_output(
        self, artifact: OutputArtifact, *, max_bytes: int = MAX_OUTPUT_PREVIEW_BYTES
    ) -> str:
        require_source_capability(self, "artifacts")
        path = Path(artifact.path_or_id)
        if not path.is_file():
            raise FileNotFoundError(f"Output artifact not found: {artifact.name}")
        raw = path.read_bytes()[:max_bytes]
        return raw.decode("utf-8", errors="replace")

    def close(self) -> None:
        if self._owns_client:
            self._client.close()


class LocalSnapshotRunSource:
    """Read-only RunSource for completed or detached local runs persisted on disk."""

    def __init__(self, run_directory: Path) -> None:
        self._directory = run_directory
        self._status_path = run_directory / "status.json"
        if not self._status_path.is_file():
            raise FileNotFoundError(f"Missing status.json in {run_directory}")
        initial = json.loads(self._status_path.read_text(encoding="utf-8"))
        self._run_id = str(initial.get("run_id") or run_directory.name)
        alg = str(initial.get("algorithm_id") or "")
        opt_type = parse_optimizer_type_strict(initial.get("optimizer_type"), algorithm_id=alg)
        self._origin = (
            RunOrigin.LOCAL_AR_BRIDGE
            if opt_type is OptimizerType.AUTORESEARCH
            else RunOrigin.LOCAL_DAEMON
        )

    @property
    def run_id(self) -> str:
        return self._run_id

    @property
    def origin(self) -> RunOrigin:
        return self._origin

    @property
    def observer_dir(self) -> Path:
        return self._directory / "observer"

    def observe(self, *, timeout_seconds: float = 5.0) -> RunObservation:
        del timeout_seconds
        status = json.loads(self._status_path.read_text(encoding="utf-8"))
        status.setdefault("directory", str(self._directory))
        visuals: dict[str, Any] = {}
        visuals_dir = self._directory / "visuals"
        for name in ("core", "candidates", "algo", "edits"):
            doc_path = visuals_dir / f"{name}.json"
            if doc_path.is_file():
                try:
                    visuals[name] = json.loads(doc_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    visuals[name] = {}
            else:
                visuals[name] = {}
        return parse_local_observation(
            status,
            visuals,
            connection_state=ConnectionState.OFFLINE,
            connection_detail="snapshot",
        )

    def send_command(self, line: str, *, timeout_seconds: float = 5.0) -> CommandReceipt:
        del line, timeout_seconds
        raise HillclimbError("Cannot send commands to a read-only local snapshot run")

    def read_output(
        self, artifact: OutputArtifact, *, max_bytes: int = MAX_OUTPUT_PREVIEW_BYTES
    ) -> str:
        require_source_capability(self, "artifacts")
        path = Path(artifact.path_or_id)
        if not path.is_file():
            raise FileNotFoundError(f"Output artifact not found: {artifact.name}")
        return path.read_bytes()[:max_bytes].decode("utf-8", errors="replace")

    def close(self) -> None:
        return None


def _discover_live_sockets() -> list[Run]:
    home = Path(os.environ.get("HILLCLIMB_HOME", Path.home() / ".hillclimb"))
    sockets_dir = home / "sockets"
    if not sockets_dir.is_dir():
        return []
    found: list[Run] = []
    for entry in sorted(sockets_dir.iterdir()):
        if entry.suffix != ".sock":
            continue
        try:
            uid = UUID(entry.stem)
        except ValueError:
            continue
        found.append(Run.locate(uid))
        if len(found) >= MAX_RUN_LIST_ITEMS:
            break
    return found


class LocalFleetDirectory:
    """Discovers live UDS runs and recent on-disk local runs (specialty + autoresearch)."""

    def __init__(self, *, runs_root: Optional[Path] = None) -> None:
        self._runs_root = runs_root

    def _default_runs_root(self) -> Path:
        if self._runs_root is not None:
            return self._runs_root
        return Path.cwd() / ".hillclimb" / "runs"

    def list_fleet(
        self,
        *,
        optimizer_type: Optional[OptimizerType] = None,
        live_only: bool = False,
    ) -> FleetSnapshot:
        by_id: dict[str, RunSummary] = {}
        errors: list[str] = []

        # 1. Live UDS sockets registered under HILLCLIMB_HOME/sockets
        try:
            live_runs = _discover_live_sockets()
        except OSError as exc:
            live_runs = []
            errors.append(f"socket_discovery: {exc}")

        for run in live_runs[:MAX_RUN_LIST_ITEMS]:
            try:
                with Client(run, timeout=1.0) as client:
                    status = client.status()
                alg = str(status.get("algorithm_id") or "")
                opt = parse_optimizer_type_strict(status.get("optimizer_type"), algorithm_id=alg)
                state = parse_lifecycle_state(status.get("status"))
                origin = (
                    RunOrigin.LOCAL_AR_BRIDGE
                    if opt is OptimizerType.AUTORESEARCH
                    else RunOrigin.LOCAL_DAEMON
                )
                run_dir_raw = status.get("directory")
                by_id[str(run.run_id)] = RunSummary(
                    run_id=str(run.run_id),
                    origin=origin,
                    algorithm_id=alg,
                    optimizer_type=opt,
                    state=state,
                    spent_usd=_micros_to_usd(status.get("spent_micros")),
                    cap_usd=_micros_to_usd(status.get("cap_micros")),
                    directory=Path(str(run_dir_raw)) if run_dir_raw else run.directory,
                    socket_path=run.socket,
                    algorithm_version=status.get("algorithm_version") if isinstance(status.get("algorithm_version"), str) else None,
                )
            except (HillclimbError, ValueError, OSError):
                continue

        # 2. Recent on-disk local runs (.hillclimb/runs/*/status.json)
        if not live_only:
            root = self._default_runs_root()
            if root.is_dir():
                try:
                    candidates = sorted(
                        root.iterdir(),
                        key=lambda p: p.stat().st_mtime if p.exists() else 0.0,
                        reverse=True,
                    )
                except OSError as exc:
                    candidates = []
                    errors.append(f"runs_dir: {exc}")
                for entry in candidates:
                    if len(by_id) >= MAX_RUN_LIST_ITEMS:
                        break
                    if not entry.is_dir():
                        continue
                    status_file = entry / "status.json"
                    if not status_file.is_file():
                        continue
                    try:
                        status = json.loads(status_file.read_text(encoding="utf-8"))
                        if not isinstance(status, Mapping):
                            continue
                        run_id = str(status.get("run_id") or entry.name)
                        if run_id in by_id:
                            continue
                        alg = str(status.get("algorithm_id") or "")
                        if not alg:
                            continue
                        opt = parse_optimizer_type_strict(
                            status.get("optimizer_type"), algorithm_id=alg
                        )
                        state = parse_lifecycle_state(status.get("status"))
                        origin = (
                            RunOrigin.LOCAL_AR_BRIDGE
                            if opt is OptimizerType.AUTORESEARCH
                            else RunOrigin.LOCAL_DAEMON
                        )
                        sock = entry / "run.sock"
                        by_id[run_id] = RunSummary(
                            run_id=run_id,
                            origin=origin,
                            algorithm_id=alg,
                            optimizer_type=opt,
                            state=state,
                            spent_usd=_micros_to_usd(status.get("spent_micros")),
                            cap_usd=_micros_to_usd(status.get("cap_micros")),
                            directory=entry,
                            socket_path=sock if sock.exists() else None,
                            algorithm_version=status.get("algorithm_version") if isinstance(status.get("algorithm_version"), str) else None,
                        )
                    except (OSError, json.JSONDecodeError, ValueError):
                        continue

        runs = tuple(
            item
            for item in by_id.values()
            if optimizer_type is None or item.optimizer_type is optimizer_type
        )
        # Sort live runs first, then terminal
        ordered = tuple(sorted(runs, key=lambda r: (r.state.is_terminal, r.run_id)))
        return FleetSnapshot(
            runs=ordered,
            local_status=ConnectionState.DEGRADED if errors else ConnectionState.CONNECTED,
            local_detail="; ".join(errors) if errors else None,
            cloud_status=ConnectionState.OFFLINE,
            cloud_detail=None,
        )

    def open_source(self, summary: RunSummary) -> LocalUdsRunSource | LocalSnapshotRunSource:
        if summary.socket_path is not None and summary.socket_path.exists():
            try:
                uid = UUID(summary.run_id)
            except ValueError:
                uid = UUID(int=0)
            run = Run(run_id=uid, socket=summary.socket_path, directory=summary.directory)
            return LocalUdsRunSource(run)
        if summary.directory is not None:
            return LocalSnapshotRunSource(summary.directory)
        raise HillclimbError(f"Run {summary.run_id} has neither a live socket nor a local directory")


_FORBIDDEN_SECRET_KEYS: frozenset[str] = frozenset(
    {"auth_token", "api_key", "token", "secret", "password", "bearer_token", "access_token"}
)


def _is_loopback_endpoint(url: Optional[str]) -> bool:
    if not url:
        return True
    host = (urlparse(url).hostname or "").strip().lower()
    return host in {"127.0.0.1", "localhost", "::1"}


def default_sources_config_path() -> Path:
    """Return the default path to `sources.toml` under `HILLCLIMB_HOME` (or `~/.hillclimb`)."""
    home = Path(os.environ.get("HILLCLIMB_HOME", Path.home() / ".hillclimb"))
    return home / "sources.toml"


def default_source_profiles(
    *,
    local_endpoint: Optional[str] = None,
    cloud_endpoint: Optional[str] = None,
    cloud_auth_token_env: str = "SYNTH_API_KEY",
    include_cloud: bool = False,
) -> tuple[SourceProfile, ...]:
    """Build built-in default local (and optional cloud) `SourceProfile` entries."""
    profiles: list[SourceProfile] = [
        SourceProfile(
            name="local",
            kind=SourceKind.LOCAL,
            endpoint=local_endpoint,
            capabilities=SourceCapabilities(streaming=True, artifacts=True, controls=True),
        )
    ]
    if include_cloud or cloud_endpoint is not None:
        profiles.append(
            SourceProfile(
                name="cloud",
                kind=SourceKind.CLOUD,
                endpoint=cloud_endpoint or "https://api.usesynth.ai",
                auth_token_env=cloud_auth_token_env,
                capabilities=SourceCapabilities(streaming=True, artifacts=True, controls=True),
            )
        )
    return tuple(profiles)


def _parse_capabilities_table(raw: object, *, profile_name: str) -> SourceCapabilities:
    if raw is None:
        return SourceCapabilities()
    if not isinstance(raw, Mapping):
        raise ValueError(
            f"Source profile {profile_name!r} capabilities must be a table, got {type(raw).__name__}"
        )
    unknown = set(raw.keys()) - {"streaming", "artifacts", "controls"}
    if unknown:
        raise ValueError(
            f"Source profile {profile_name!r} has unknown capabilities keys: {sorted(unknown)}"
        )
    return SourceCapabilities(
        streaming=raw.get("streaming", True),
        artifacts=raw.get("artifacts", True),
        controls=raw.get("controls", True),
    )


def load_source_profiles(
    path: Optional[Path] = None,
    *,
    required: bool = False,
) -> tuple[SourceProfile, ...]:
    """Load named `SourceProfile` definitions from `sources.toml` without ever accepting raw secrets."""
    target = path if path is not None else default_sources_config_path()
    if not target.is_file():
        if required:
            raise FileNotFoundError(f"Missing sources config: {target}")
        return ()
    doc = tomllib.loads(target.read_text(encoding="utf-8"))
    if not isinstance(doc, Mapping):
        raise ValueError(f"Invalid sources config in {target}: expected TOML table")
    raw_sources = doc.get("sources")
    if raw_sources is None:
        raw_sources = doc.get("profiles")
    if raw_sources is None:
        return ()
    if not isinstance(raw_sources, Mapping):
        raise ValueError(f"Invalid [sources] section in {target}: expected table of named profiles")

    loaded: list[SourceProfile] = []
    for name, entry in raw_sources.items():
        if not isinstance(entry, Mapping):
            raise ValueError(
                f"Source profile {name!r} in {target} must be a table, got {type(entry).__name__}"
            )
        forbidden = _FORBIDDEN_SECRET_KEYS.intersection(entry.keys())
        if forbidden:
            raise ValueError(
                f"Source profile {name!r} in {target} contains raw secret key(s) "
                f"{sorted(forbidden)}; use auth_token_env instead"
            )
        kind = parse_source_kind(entry.get("kind"))
        endpoint_raw = entry.get("endpoint")
        if endpoint_raw is not None and not isinstance(endpoint_raw, str):
            raise ValueError(f"Source profile {name!r} endpoint must be a string")
        auth_env_raw = entry.get("auth_token_env")
        if auth_env_raw is not None and not isinstance(auth_env_raw, str):
            raise ValueError(f"Source profile {name!r} auth_token_env must be a string")
        account_raw = entry.get("account_scope")
        if account_raw is not None and not isinstance(account_raw, str):
            raise ValueError(f"Source profile {name!r} account_scope must be a string")
        caps = _parse_capabilities_table(entry.get("capabilities"), profile_name=str(name))
        loaded.append(
            SourceProfile(
                name=str(name),
                kind=kind,
                endpoint=endpoint_raw,
                auth_token_env=auth_env_raw,
                capabilities=caps,
                account_scope=account_raw,
                timeout_seconds=entry.get("timeout_seconds", 5.0),
                enabled=entry.get("enabled", True),
            )
        )
    return tuple(loaded)


def merge_source_profiles(*groups: Iterable[SourceProfile]) -> tuple[SourceProfile, ...]:
    """Merge profile groups in precedence order; later profiles override earlier ones by name."""
    merged: dict[str, SourceProfile] = {}
    for group in groups:
        for profile in group:
            if not isinstance(profile, SourceProfile):
                raise ValueError(
                    f"Expected SourceProfile, got {type(profile).__name__}"
                )
            merged[profile.name] = profile
    return tuple(merged.values())


SourceCredentialResolver = Callable[[SourceProfile], Optional[str]]


def resolve_profile_auth_token(
    profile: SourceProfile,
    *,
    environ: Optional[Mapping[str, str]] = None,
) -> Optional[str]:
    """Resolve bearer token for `profile` on demand; never stores or prints raw secrets."""
    env = environ if environ is not None else os.environ
    env_name = profile.auth_token_env
    if env_name is None and profile.kind is SourceKind.CLOUD:
        env_name = "SYNTH_API_KEY"

    if env_name is not None:
        raw_val = env.get(env_name, "")
        if isinstance(raw_val, str) and raw_val.strip():
            return raw_val.strip()
        if environ is None and env_name in {"SYNTH_API_KEY", "SHOAL_API_KEY"}:
            try:
                from . import provider_auth

                cred = provider_auth.resolve_key(env_name)
                if cred is not None and cred.key:
                    return cred.key
            except ValueError:
                pass

    if (
        profile.kind in {SourceKind.CLOUD, SourceKind.SELF_HOSTED}
        and not _is_loopback_endpoint(profile.endpoint)
    ):
        hint = env_name or "auth_token_env"
        raise HillclimbError(
            f"Missing credential for source profile {profile.name!r} "
            f"({profile.kind.value}); set {hint}"
        )
    return None


def find_fleet_run(runs: Iterable[RunSummary], reference: str, *, allow_suffix: bool = True) -> RunSummary | None:
    """Resolve a qualified reference or an unambiguous short run ID."""
    items = tuple(runs)
    if ":" in reference:
        qualified = QualifiedRunId.parse(reference)
        return next((run for run in items if run.qualified_run_id == qualified), None)
    matches = [run for run in items if run.run_id == reference]
    if not matches and allow_suffix:
        matches = [run for run in items if run.run_id.endswith(reference)]
    if len(matches) > 1:
        choices = ", ".join(run.qualified_run_id.canonical for run in matches)
        raise ValueError(f"Ambiguous run {reference!r}. Specify one of {choices}")
    return matches[0] if matches else None


def source_run_reference(source: RunSource) -> str:
    profile = getattr(source, "source_profile", None)
    return QualifiedRunId(profile.name, source.run_id).canonical if profile is not None else source.run_id


def require_source_capability(source: RunSource, capability: Literal["controls", "artifacts"]) -> None:
    profile = getattr(source, "source_profile", None)
    if isinstance(profile, SourceProfile) and not getattr(profile.capabilities, capability):
        detail = "is read-only" if capability == "controls" else "has artifact access disabled"
        raise HillclimbError(f"Source profile {profile.name!r} {detail}.")


def observe_run_source(
    source: RunSource,
    *,
    timeout_seconds: float | None = None,
    force: bool = False,
) -> RunObservation:
    if force:
        from .tui_synth_v1 import SynthV1RunSource

        if isinstance(source, SynthV1RunSource):
            obs = (
                source.observe(force=True)
                if timeout_seconds is None
                else source.observe(timeout_seconds=timeout_seconds, force=True)
            )
        else:
            obs = source.observe() if timeout_seconds is None else source.observe(timeout_seconds=timeout_seconds)
    else:
        obs = source.observe() if timeout_seconds is None else source.observe(timeout_seconds=timeout_seconds)
    profile = getattr(source, "source_profile", None)
    if profile is not None:
        if obs.summary.run_id != source.run_id or obs.summary.source_name not in (None, profile.name):
            raise HillclimbError("The source returned an observation for a different run")
        controls = profile.capabilities.controls if isinstance(profile, SourceProfile) else True
        obs = replace(obs, summary=replace(obs.summary, source_name=profile.name, controls_enabled=controls))
    return obs


@runtime_checkable
class FleetSourceProvider(Protocol):
    """Discovery and run-opening interface implemented by each monitoring source."""

    def list_fleet(
        self,
        *,
        optimizer_type: Optional[OptimizerType] = None,
        live_only: bool = False,
    ) -> FleetSnapshot: ...

    def open_source(self, summary: RunSummary) -> RunSource: ...


class MultiSourceFleetManager:
    """Aggregates fleet discovery, observations, and stream cursors across named source profiles.

    Guarantees:
    - Run identities, observations, and SSE cursors are strictly keyed by `QualifiedRunId`
      (`<source_name>:<run_id>`), so identical `run_id` values on two sources never collide.
    - Per-source health and outage isolation: a failing or timing-out source is recorded as
      `ConnectionState.DEGRADED` while healthy sources continue updating normally.
    """

    def __init__(
        self,
        profiles: Iterable[SourceProfile] = (),
        *,
        providers: Optional[Mapping[str, FleetSourceProvider]] = None,
        credential_resolver: Optional[SourceCredentialResolver] = None,
        runs_root: Optional[Path] = None,
        config_path: Optional[Path] = None,
    ) -> None:
        self.config_path = config_path
        self._profiles: dict[str, SourceProfile] = {}
        self._providers: dict[str, FleetSourceProvider] = {}
        self._credential_resolver: SourceCredentialResolver = (
            credential_resolver if credential_resolver is not None else resolve_profile_auth_token
        )
        self._runs_root = runs_root
        self._health: dict[str, SourceHealthSnapshot] = {}
        self._observations: dict[QualifiedRunId, RunObservation] = {}
        from .tui.stream_protocol import StreamCursor

        self._cursors = StreamCursor()

        provided = dict(providers) if providers is not None else {}
        for profile in profiles:
            self.register(profile, provider=provided.get(profile.name))

    @classmethod
    def from_config(
        cls,
        *,
        config_path: Optional[Path] = None,
        explicit_profiles: Iterable[SourceProfile] = (),
        providers: Optional[Mapping[str, FleetSourceProvider]] = None,
        include_default_local: bool = True,
        include_default_cloud: bool = False,
        local_endpoint: Optional[str] = None,
        cloud_endpoint: Optional[str] = None,
        credential_resolver: Optional[SourceCredentialResolver] = None,
        runs_root: Optional[Path] = None,
    ) -> MultiSourceFleetManager:
        """Create a manager by merging default profiles, `sources.toml`, and explicit overrides."""
        groups: list[Iterable[SourceProfile]] = []
        if include_default_local or include_default_cloud or cloud_endpoint is not None:
            defaults = default_source_profiles(
                local_endpoint=local_endpoint,
                cloud_endpoint=cloud_endpoint,
                include_cloud=include_default_cloud,
            )
            if not include_default_local:
                defaults = tuple(p for p in defaults if p.name != "local")
            groups.append(defaults)
        groups.append(load_source_profiles(config_path, required=config_path is not None))
        groups.append(explicit_profiles)
        merged = merge_source_profiles(*groups)
        return cls(
            merged,
            providers=providers,
            credential_resolver=credential_resolver,
            runs_root=runs_root,
            config_path=(config_path or default_sources_config_path()).resolve(),
        )

    def register(
        self,
        profile: SourceProfile,
        provider: Optional[FleetSourceProvider] = None,
    ) -> None:
        """Register or replace a named `SourceProfile` and optional provider adapter."""
        self._profiles[profile.name] = profile
        if provider is not None:
            self._providers[profile.name] = provider
        else:
            self._providers.pop(profile.name, None)

    @property
    def cursors(self) -> StreamCursor:
        return self._cursors

    def profiles(self) -> tuple[SourceProfile, ...]:
        return tuple(self._profiles.values())

    def profile_for(self, source_name: str) -> Optional[SourceProfile]:
        return self._profiles.get(source_name)

    def health_by_source(self) -> dict[str, SourceHealthSnapshot]:
        return dict(self._health)

    def cached_observation(self, qualified_id: QualifiedRunId | str) -> Optional[RunObservation]:
        qid = (
            qualified_id
            if isinstance(qualified_id, QualifiedRunId)
            else QualifiedRunId.parse(qualified_id)
        )
        return self._observations.get(qid)

    def _build_default_provider(self, profile: SourceProfile) -> FleetSourceProvider:
        if profile.kind is SourceKind.LOCAL and profile.endpoint is None:
            return LocalFleetDirectory(runs_root=self._runs_root)
        if profile.endpoint is None:
            raise HillclimbError(
                f"Source profile {profile.name!r} requires an endpoint"
            )
        from .tui_synth_v1 import SynthV1Endpoint, SynthV1FleetDirectory

        token = self._credential_resolver(profile)
        ep = SynthV1Endpoint(
            url=profile.endpoint,
            origin=profile.default_origin,
            auth_token=token,
            timeout_seconds=profile.timeout_seconds,
        )
        if profile.kind is SourceKind.CLOUD:
            return SynthV1FleetDirectory(
                cloud_endpoint=ep,
                cloud_auth_env=profile.auth_token_env or "SYNTH_API_KEY",
            )
        return SynthV1FleetDirectory(local_endpoint=ep)

    def _resolve_provider(self, profile: SourceProfile) -> FleetSourceProvider:
        existing = self._providers.get(profile.name)
        if existing is not None:
            return existing
        built = self._build_default_provider(profile)
        self._providers[profile.name] = built
        return built

    @staticmethod
    def _stamp_summary(summary: RunSummary, profile: SourceProfile) -> RunSummary:
        origin = RunOrigin.SELF_HOSTED if profile.kind is SourceKind.SELF_HOSTED else summary.origin
        return replace(
            summary, source_name=profile.name, origin=origin, controls_enabled=profile.capabilities.controls,
        )

    @staticmethod
    def _extract_provider_status(
        profile: SourceProfile, snapshot: FleetSnapshot
    ) -> tuple[ConnectionState, CloudAuthState, Optional[str]]:
        if profile.kind is SourceKind.CLOUD:
            return snapshot.cloud_status, snapshot.cloud_auth, snapshot.cloud_detail
        return snapshot.local_status, CloudAuthState.VALID, snapshot.local_detail

    def list_fleet(
        self,
        *,
        optimizer_type: Optional[OptimizerType] = None,
        live_only: bool = False,
        include_history: bool = False,
    ) -> FleetSnapshot:
        """Aggregate runs across all enabled sources with strict per-source outage isolation."""
        from .tui_synth_v1 import SynthV1FleetDirectory

        by_qid: dict[QualifiedRunId, RunSummary] = {}
        history_truncated = False
        health_entries: list[SourceHealthSnapshot] = []
        now_s = time.time()

        for profile in self._profiles.values():
            if not profile.enabled:
                health = SourceHealthSnapshot(
                    source_name=profile.name,
                    kind=profile.kind,
                    status=ConnectionState.OFFLINE,
                    detail="disabled",
                    auth_token_env=profile.auth_token_env,
                    capabilities=profile.capabilities,
                    run_count=0,
                    last_checked_epoch_s=now_s,
                )
                self._health[profile.name] = health
                health_entries.append(health)
                continue

            try:
                provider = self._resolve_provider(profile)
                if include_history and isinstance(provider, SynthV1FleetDirectory):
                    snap = provider.list_fleet(
                        optimizer_type=optimizer_type, live_only=live_only, include_history=True,
                    )
                else:
                    snap = provider.list_fleet(optimizer_type=optimizer_type, live_only=live_only)
            except Exception as exc:
                history_truncated |= include_history
                auth_state = (
                    CloudAuthState.MISSING_KEY
                    if isinstance(exc, HillclimbError) and "Missing credential" in str(exc)
                    else CloudAuthState.UNREACHABLE
                )
                health = SourceHealthSnapshot(
                    source_name=profile.name,
                    kind=profile.kind,
                    status=ConnectionState.DEGRADED,
                    detail=f"{type(exc).__name__}: {exc}",
                    auth_state=auth_state,
                    auth_token_env=profile.auth_token_env,
                    capabilities=profile.capabilities,
                    run_count=0,
                    last_checked_epoch_s=now_s,
                )
                self._health[profile.name] = health
                health_entries.append(health)
                continue
            history_truncated |= snap.history_truncated

            status, auth_state, detail = self._extract_provider_status(profile, snap)
            source_run_count = 0
            for raw_run in snap.runs:
                if optimizer_type is not None and raw_run.optimizer_type is not optimizer_type:
                    continue
                if live_only and raw_run.state.is_terminal:
                    continue
                stamped = self._stamp_summary(raw_run, profile)
                by_qid[stamped.qualified_run_id] = stamped
                source_run_count += 1

            health = SourceHealthSnapshot(
                source_name=profile.name,
                kind=profile.kind,
                status=status,
                detail=detail,
                auth_state=auth_state,
                auth_token_env=profile.auth_token_env,
                capabilities=profile.capabilities,
                run_count=source_run_count,
                last_checked_epoch_s=now_s,
            )
            self._health[profile.name] = health
            health_entries.append(health)

        ordered = tuple(
            sorted(
                by_qid.values(),
                key=lambda r: (r.state.is_terminal, r.qualified_run_id.source_name, r.run_id),
            )
        )

        local_health = [h for h in health_entries if h.kind is SourceKind.LOCAL]
        cloud_health = [h for h in health_entries if h.kind is SourceKind.CLOUD]

        if not local_health:
            local_status = ConnectionState.OFFLINE
            local_detail: Optional[str] = None
        elif any(h.status is ConnectionState.CONNECTED for h in local_health):
            local_status = ConnectionState.CONNECTED
            degraded = [f"{h.source_name}: {h.detail}" for h in local_health if h.detail]
            local_detail = "; ".join(degraded) if degraded else None
        else:
            local_status = local_health[0].status
            local_detail = "; ".join(f"{h.source_name}: {h.detail}" for h in local_health if h.detail) or None

        if not cloud_health:
            cloud_status = ConnectionState.OFFLINE
            cloud_auth = CloudAuthState.UNCONFIGURED
            cloud_auth_env: Optional[str] = None
            cloud_detail: Optional[str] = None
        else:
            primary_cloud = cloud_health[0]
            cloud_status = (
                ConnectionState.CONNECTED
                if any(h.status is ConnectionState.CONNECTED for h in cloud_health)
                else primary_cloud.status
            )
            cloud_auth = primary_cloud.auth_state
            cloud_auth_env = primary_cloud.auth_token_env
            cloud_detail = "; ".join(f"{h.source_name}: {h.detail}" for h in cloud_health if h.detail) or None

        return FleetSnapshot(
            runs=ordered,
            local_status=local_status,
            local_detail=local_detail,
            cloud_status=cloud_status,
            cloud_auth=cloud_auth,
            cloud_auth_env=cloud_auth_env,
            cloud_detail=cloud_detail,
            source_health=tuple(health_entries),
            history_truncated=history_truncated,
        )

    def open_source(self, summary: RunSummary) -> RunSource:
        """Open a `RunSource` for `summary` routed strictly through its owning source profile."""
        source_name = summary.source_name
        if source_name is None:
            matches = [
                p for p in self._profiles.values()
                if p.enabled and p.default_origin is summary.origin
            ]
            if len(matches) != 1:
                raise HillclimbError(
                    f"Cannot route run {summary.run_id!r}: missing source_name"
                )
            profile = matches[0]
        else:
            profile = self._profiles.get(source_name)
            if profile is None:
                raise HillclimbError(f"Unknown source profile {source_name!r}")
            if not profile.enabled:
                raise HillclimbError(f"Source profile {source_name!r} is disabled")
        provider = self._resolve_provider(profile)
        return self._tag_open_source(provider.open_source(summary), profile)

    def _tag_open_source(self, source: RunSource, profile: SourceProfile) -> RunSource:
        from .tui_synth_v1 import SynthV1RunSource

        if isinstance(source, (LocalUdsRunSource, LocalSnapshotRunSource, SynthV1RunSource)):
            source.source_profile = profile
            source.source_config_path = self.config_path
        return source

    def open_qualified_run(self, reference: QualifiedRunId) -> RunSource:
        profile = self._profiles.get(reference.source_name)
        if profile is None or not profile.enabled:
            raise HillclimbError(f"Source profile {reference.source_name!r} is unavailable")
        provider = self._resolve_provider(profile)
        from .tui_synth_v1 import SynthV1FleetDirectory

        if isinstance(provider, SynthV1FleetDirectory):
            if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", reference.run_id) is None:
                raise ValueError("Run ID contains characters invalid in a gateway run ID")
            source = provider.open_run(reference.run_id, origin=profile.default_origin)
            return self._tag_open_source(source, profile)
        summary = find_fleet_run(provider.list_fleet().runs, reference.run_id, allow_suffix=False)
        if summary is None:
            raise HillclimbError(f"Run {reference.canonical!r} was not found")
        return self.open_source(self._stamp_summary(summary, profile))

    def observe_run(
        self,
        summary: RunSummary,
        *,
        timeout_seconds: float = 5.0,
    ) -> RunObservation:
        """Fetch and cache a `RunObservation` under its `QualifiedRunId` and seed its cursor."""
        source = self.open_source(summary)
        try:
            obs = source.observe(timeout_seconds=timeout_seconds)
        finally:
            source.close()
        profile = self._profiles.get(summary.source_name) if summary.source_name else None
        if profile is not None:
            obs = replace(obs, summary=self._stamp_summary(obs.summary, profile))
        qid = obs.summary.qualified_run_id
        self._observations[qid] = obs
        self._cursors.seed(qid, obs.event_seq)
        return obs

    def apply_stream_frame(
        self,
        qualified_id: QualifiedRunId | str,
        frame: SseFrame,
    ) -> tuple[Optional[RunObservation], CursorDisposition, Optional[ResyncRequired]]:
        """Advance the source-qualified cursor for `qualified_id` and reduce its cached observation.

        A sequence gap on one `(source_name, run_id)` returns `('gap', ResyncRequired(...))`
        scoped strictly to that source and run without mutating any other source's cursor or cache.
        """
        qid = (
            qualified_id
            if isinstance(qualified_id, QualifiedRunId)
            else QualifiedRunId.parse(qualified_id)
        )
        cached = self._observations.get(qid)
        for field, expected in (("run_id", qid.run_id), ("source_name", qid.source_name)):
            actual = frame.data.get(field)
            if isinstance(actual, str) and actual.strip() and actual.strip() != expected:
                raise ValueError(f"Event {field} does not match the subscribed run {qid.canonical!r}")
        disposition, resync = self._cursors.observe_and_check_resync(
            qid, frame, allow_sparse=cached is not None and cached.sparse_event_sequences,
        )
        if disposition != "apply":
            return cached, disposition, resync
        if cached is None:
            return None, "apply", None
        from .tui.stream_protocol import reduce_observation

        next_obs, _ = reduce_observation(cached, frame)
        self._observations[qid] = next_obs
        return next_obs, "apply", None
