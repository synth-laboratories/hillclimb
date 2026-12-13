"""Managed campaign lifecycle handle (`Campaign`, `hc.start`) and optimization result container."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field, replace
from decimal import Decimal
import hashlib
import json
import os
import logging
from pathlib import Path
import sqlite3
import stat
import subprocess
import tempfile
import threading
import time
from typing import TYPE_CHECKING, Optional
from uuid import UUID

from ..client import Client, Command, DaemonNotRunning, Event, HillclimbError, LaunchRefusal, Run, launch
from ..typed_errors import ErrorCode, live_execution_required
from ..config_toml import (
    OptimizerConfig,
    compile_plan_to_daemon_campaign,
    materialize_problem_context,
)
from ..config_toml.compile import require_live_campaign
from ..target_admission import require_container_target_capabilities
from ..launcher import default_daemon, require_shipped_algorithm
from ..request import (
    CallbackTarget,
    ExecutionMode,
    ResolvedRunPlan,
    RunRequest,
    TargetKind,
    from_legacy_optimizer_config,
    load_run_request,
    plan_run,
)
from ._common import _TERMINAL_STATUSES, _allocate_socket, _new_run_id
from .heldout import HeldoutStatus
from .receipt import RunReceipt

if TYPE_CHECKING:
    from ..tui_model import RunObservation

__all__ = ["Campaign", "OptimizationResult", "start"]

_LOGGER = logging.getLogger(__name__)


def _wait_timeout(run_id: UUID, timeout: float, last_status: Mapping[str, object]) -> HillclimbError:
    detail = f"campaign {run_id} did not terminate within {timeout}s"
    if isinstance(state := last_status.get("status"), str) and state:
        detail += f"; last observed state: {state}"
        if type(seq := last_status.get("event_seq")) is int and seq >= 0:
            detail += f" at event {seq}"
    return HillclimbError(detail)


@dataclass(frozen=True, slots=True)
class OptimizationResult:
    run_id: str
    status: str
    algorithm: str
    best_candidate: dict[str, str] | str
    best_candidate_map: dict[str, str]
    champion_policy_id: str
    seed_score: Optional[float]
    best_score: Optional[float]
    val_scores: dict[str, float]
    heldout_score: Optional[float]
    seed_heldout_score: Optional[float]
    spent_usd: Optional[float]
    total_tokens: Optional[int]
    steps: int
    metric_calls: int
    stop_reason: str
    pareto_frontier: tuple[str, ...]
    objective_metrics: dict[str, dict[str, float]]
    fell_back_to_seed: bool = False
    write_mask_refusals: int = 0
    run_directory: Optional[Path] = None
    events: tuple[dict[str, object], ...] = ()
    candidate_maps: dict[str, dict[str, str]] = field(default_factory=dict)
    plan: Optional[ResolvedRunPlan] = None
    receipt: Optional[RunReceipt] = None
    # Harbor / Synth Containers image + evaluator digests (and pins) resolved at launch (SYN-6484).
    target_identity: Optional[dict[str, object]] = None
    # Explicit post-search held-out verification outcome when a held-out split was evaluated.
    heldout_status: Optional[HeldoutStatus] = None
    heldout_error: Optional[dict[str, object]] = None
    # Typed per-request GEPA proposer guidance (verbatim) and canonical SHA-256 digest.
    proposer_guidance: Optional[dict[str, object]] = None
    proposer_guidance_sha256: Optional[str] = None


class Campaign:
    """Managed lifecycle handle for a running or completed ``hillclimb-daemon`` or swarm campaign."""

    def __init__(
        self,
        run: Run,
        *,
        daemon: Optional[str] = None,
        plan: Optional[ResolvedRunPlan] = None,
    ) -> None:
        self.run = run
        self._daemon = daemon or default_daemon()
        self.plan = plan
        self._managed_lock = threading.Lock()
        self._managed_thread: Optional[threading.Thread] = None
        self._managed_stop = threading.Event()
        self._managed_pause = threading.Event()
        self._managed_status: Optional[dict[str, object]] = None
        self._managed_receipt: Optional[RunReceipt] = None
        self._managed_events: list[dict[str, object]] = []
        # Pid of the daemon this handle launched (None for attached or managed campaigns).
        self.daemon_pid: Optional[int] = None

    @classmethod
    def attach(
        cls,
        run_id: UUID | str,
        *,
        directory: Optional[Path | str] = None,
        socket_path: Optional[Path | str] = None,
        daemon: Optional[str] = None,
    ) -> Campaign:
        """Attach to a live daemon or read a settled local autoresearch run."""
        uid = UUID(str(run_id)) if not isinstance(run_id, UUID) else run_id
        dir_path = Path(directory).expanduser().resolve() if directory is not None else None
        located = Run.locate(uid, dir_path)
        if socket_path is None and located.socket.is_socket():
            sock = located.socket
        else:
            sock = _allocate_socket(uid, Path(socket_path) if socket_path is not None else None, attach=True)
        return cls(Run(uid, located.directory, sock), daemon=daemon)

    @classmethod
    def _start_managed_plan(
        cls,
        plan: ResolvedRunPlan,
        *,
        run: Run,
        daemon: Optional[str] = None,
    ) -> Campaign:
        from ..autoresearch.plan_runner import run_plan_autoresearch

        handle = cls(run, daemon=daemon, plan=plan)
        handle._managed_status = {
            "run_id": str(run.run_id),
            "status": "running",
            "algorithm_id": plan.algorithm,
            "topology": plan.topology,
            "event_seq": 0,
        }

        def _on_ev(ev: Mapping[str, object]) -> None:
            with handle._managed_lock:
                handle._managed_events.append(dict(ev))
                if handle._managed_status is not None:
                    handle._managed_status["event_seq"] = len(handle._managed_events)

        def _worker() -> None:
            try:
                receipt, _ = run_plan_autoresearch(
                    plan,
                    output_dir=run.directory,
                    run_id=str(run.run_id),
                    on_event=_on_ev,
                    stop_event=handle._managed_stop,
                    pause_event=handle._managed_pause,
                )
                with handle._managed_lock:
                    handle._managed_receipt = receipt
                    handle._managed_status = {
                        "run_id": str(run.run_id),
                        "status": receipt.status,
                        "reason": receipt.stop_reason,
                        "frozen_policy": receipt.champion_policy_id,
                        "spent_micros": receipt.spent_usd_micros.value,
                        "event_seq": len(handle._managed_events),
                    }
            except (HillclimbError, ValueError, TypeError, RuntimeError, OSError) as exc:
                with handle._managed_lock:
                    handle._managed_status = {
                        "run_id": str(run.run_id),
                        "status": "failed",
                        "reason": str(exc),
                        "daemon_error": str(exc),
                        "event_seq": len(handle._managed_events),
                    }

        worker = threading.Thread(target=_worker, name=f"hc-campaign-{run.run_id}", daemon=True)
        handle._managed_thread = worker
        worker.start()
        return handle

    @classmethod
    def start(
        cls,
        config: RunRequest | ResolvedRunPlan | Mapping[str, object] | OptimizerConfig | Path | str,
        *,
        daemon: Optional[str] = None,
        directory: Optional[Path | str] = None,
        run_id: Optional[UUID] = None,
        socket_path: Optional[Path | str] = None,
        mode: str = "run",
        tick_millis: int = 5,
        optimizer_config: Optional[OptimizerConfig] = None,
        forbidden_context_paths: Sequence[Path | str] = (),
        experimental: bool = False,
    ) -> Campaign:
        uid = run_id if run_id is not None else _new_run_id()
        if uid.version != 7:
            raise HillclimbError("Campaign run_id must be a UUIDv7")

        resolved_dir = (
            Path(directory).expanduser().resolve()
            if directory is not None
            else Run.locate(uid).directory
        )
        resolved_socket = _allocate_socket(
            uid, Path(socket_path) if socket_path is not None else None
        )
        run = Run(uid, resolved_dir, resolved_socket)

        resolved_plan: Optional[ResolvedRunPlan] = None
        request: Optional[RunRequest] = None
        if isinstance(config, ResolvedRunPlan):
            resolved_plan = config
        elif isinstance(config, RunRequest):
            request = config
        elif isinstance(config, (Path, str)):
            request = load_run_request(config, allow_legacy=True)
        elif isinstance(config, OptimizerConfig):
            request = from_legacy_optimizer_config(config)
        if experimental and resolved_plan is not None and not resolved_plan.request.experimental:
            # The opt-in is part of the request the plan was resolved from; re-plan with it.
            request = resolved_plan.request
            resolved_plan = None
        if request is not None:
            if request.execution_mode is not ExecutionMode.LIVE:
                raise live_execution_required("Only live execution is supported for new SDK runs.", HillclimbError)
            if experimental and not request.experimental:
                request = replace(request, experimental=True)
            resolved_plan = plan_run(request)

        if resolved_plan is not None:
            require_shipped_algorithm(
                resolved_plan.algorithm, experimental=resolved_plan.request.experimental
            )
            if resolved_plan.execution_mode is not ExecutionMode.LIVE:
                raise live_execution_required("Only live execution is supported for new SDK runs.", HillclimbError)
            if (
                resolved_plan.target is not None
                and resolved_plan.target.kind is TargetKind.CALLBACK
                and not (
                    isinstance(resolved_plan.target_obj, CallbackTarget)
                    and callable(resolved_plan.target_obj.evaluate)
                )
            ):
                raise HillclimbError(
                    "Campaign.start with target.kind='callback' requires a Python evaluate callable; "
                    "pass CallbackTarget(evaluate=...) or use WorkspaceTarget/HarborTarget/ContainerTarget"
                )
            if resolved_plan.engine_family == "autoresearch":
                return cls._start_managed_plan(resolved_plan, run=run, daemon=daemon)
            payload = compile_plan_to_daemon_campaign(resolved_plan, run_id=uid)
        elif isinstance(config, Mapping):
            from ..proposer_guidance import normalize_campaign_proposer_guidance

            payload = dict(config)
            require_live_campaign(payload)
            normalize_campaign_proposer_guidance(payload)
            payload["run_id"] = str(uid)
            if experimental:
                payload["experimental"] = True
        else:
            raise HillclimbError("Campaign.start expects a RunRequest, ResolvedRunPlan, path, or mapping")

        if optimizer_config is not None and optimizer_config.proposer.context.files:
            ctx_dest = run.directory / "native-role-context" / "problem_context"
            materialize_problem_context(
                optimizer_config,
                ctx_dest,
                forbidden_paths=forbidden_context_paths,
            )

        return cls._start_daemon(
            payload,
            run=run,
            daemon=daemon,
            mode=mode,
            tick_millis=tick_millis,
            resolved_plan=resolved_plan,
        )

    @classmethod
    def _start_daemon(
        cls,
        payload: Mapping[str, object],
        *,
        run: Run,
        daemon: Optional[str],
        mode: str = "run",
        tick_millis: int = 5,
        resolved_plan: Optional[ResolvedRunPlan] = None,
    ) -> Campaign:
        """Launch a daemon payload validated by the SDK or its gateway caller."""
        require_container_target_capabilities(payload)
        run.directory.parent.mkdir(parents=True, exist_ok=True)
        resolved_daemon = daemon or default_daemon()
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", dir=run.directory.parent, encoding="utf-8"
        ) as temp:
            json.dump(payload, temp, ensure_ascii=False)
            temp.flush()
            launched = launch(
                run,
                daemon=resolved_daemon,
                mode=mode,
                config=Path(temp.name),
                tick_millis=tick_millis,
                env=cls._daemon_environment(payload),
            )
        campaign = cls(run, daemon=resolved_daemon, plan=resolved_plan)
        pid = launched.get("pid") if isinstance(launched, Mapping) else None
        campaign.daemon_pid = pid if type(pid) is int and pid > 0 else None
        return campaign

    @staticmethod
    def _daemon_environment(payload: Mapping[str, object]) -> dict[str, str]:
        from ..provider_auth import resolve_inference_key

        child_env = dict(os.environ)
        runtime = payload.get("runtime")
        if isinstance(runtime, Mapping):
            for profile in runtime.values():
                role = profile.get("role") if isinstance(profile, Mapping) else None
                proxy = role.get("proxy") if isinstance(role, Mapping) else None
                variable = proxy.get("upstream_authorization_env") if isinstance(proxy, Mapping) else None
                if isinstance(variable, str) and not child_env.get(variable):
                    credential = resolve_inference_key(variable)
                    if credential is None:
                        raise HillclimbError(f"Missing proposer credential {variable}")
                    child_env[variable] = credential.key
        return child_env

    def _read_durable_status(self) -> dict[str, object]:
        """Read the native checkpoint without starting the runtime."""
        try:
            result = subprocess.run(
                [self._daemon, "status", "--directory", str(self.run.directory), "--run-id", str(self.run.run_id)],
                capture_output=True, timeout=3, check=True,
            )
            status = json.loads(result.stdout)
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            raise HillclimbError("Could not verify native checkpoint status") from exc
        if not isinstance(status, dict) or status.get("run_id") != str(self.run.run_id):
            raise HillclimbError("Native checkpoint belongs to a different campaign")
        return status

    def _reopen_native_daemon(self, payload: Mapping[str, object]) -> dict[str, object]:
        return dict(launch(
            self.run, daemon=self._daemon, mode="resume", tick_millis=2,
            env=self._daemon_environment(payload),
        ))

    def _client(self, *, timeout: float = 10.0) -> Client:
        return Client(self.run, timeout=timeout)

    def _settled_snapshot(self) -> RunObservation | None:
        from ..tui_sources import LocalSnapshotRunSource, SnapshotRunMismatch

        try:
            observation = LocalSnapshotRunSource(
                self.run.directory, expected_run_id=self.run.run_id,
            ).observe()
        except SnapshotRunMismatch as error:
            raise LaunchRefusal(ErrorCode.INVALID_REQUEST, str(error), 2) from error
        except (OSError, ValueError):
            return None
        summary = observation.summary
        if not summary.state.is_terminal:
            return None
        return observation

    def _snapshot_status(self, observation: RunObservation) -> dict[str, object]:
        from ..proposer_guidance import (
            attach_proposer_guidance_fields,
            read_run_dir_proposer_guidance,
        )

        status: dict[str, object] = {
            **observation.raw_status,
            "status": observation.summary.state.value,
            "event_seq": max(observation.event_seq, max((event.seq for event in observation.events), default=0)),
            "best_score": observation.summary.best_score,
            "seed_score": observation.seed_score,
            "source": "local_snapshot",
        }
        plan_doc = self.plan.to_dict() if self.plan is not None else None
        return attach_proposer_guidance_fields(
            status,
            sources=[plan_doc, read_run_dir_proposer_guidance(self.run.directory)],
        )

    def _snapshot_events(self, after_seq: int) -> Iterator[Event]:
        try:
            path = self.run.directory / "events.jsonl"
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
            stream = os.fdopen(os.open(path, flags), "r", encoding="utf-8")
        except OSError as error:
            raise LaunchRefusal(
                ErrorCode.OPERATION_UNAVAILABLE, "This settled run has no durable event log.", 2,
            ) from error
        with stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise LaunchRefusal(ErrorCode.OPERATION_UNAVAILABLE, "Event log must be a regular file.", 2)
            for line in stream:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError as error:
                    raise LaunchRefusal(ErrorCode.INVALID_REQUEST, "Durable event log could not be parsed.", 2) from error
                if not isinstance(row, dict) or row.get("run_id") != str(self.run.run_id):
                    raise LaunchRefusal(ErrorCode.INVALID_REQUEST, "Event belongs to a different campaign.", 2)
                seq = row.get("seq")
                if type(seq) is int and seq > after_seq:
                    yield Event(seq, row)

    def receipt(self) -> Optional[RunReceipt]:
        with self._managed_lock:
            return self._managed_receipt

    def status(self) -> dict[str, object]:
        with self._managed_lock:
            if self._managed_status is not None:
                return dict(self._managed_status)
        try:
            with self._client() as client:
                return dict(client.status())
        except DaemonNotRunning:
            snapshot = self._settled_snapshot()
            if snapshot is None:
                raise
            return self._snapshot_status(snapshot)

    def visuals(self) -> dict[str, object]:
        with self._managed_lock:
            if self._managed_status is not None:
                return {"algo": {"generation": self._managed_receipt.steps if self._managed_receipt else 0}}
        try:
            with self._client() as client:
                return dict(client.visuals())
        except DaemonNotRunning:
            snapshot = self._settled_snapshot()
            if snapshot is None:
                raise
            return dict(snapshot.raw_visuals)

    def events(self, *, after_seq: int = 0) -> Iterator[Event]:
        with self._managed_lock:
            if self._managed_status is not None:
                snap = [
                    Event(int(ev.get("seq", idx + 1)), dict(ev))
                    for idx, ev in enumerate(self._managed_events)
                    if int(ev.get("seq", idx + 1)) > after_seq
                ]
                yield from snap
                return
        try:
            with self._client(timeout=30.0) as client:
                yield from client.events(after_seq=after_seq)
        except DaemonNotRunning:
            if self._settled_snapshot() is None:
                raise
            yield from self._snapshot_events(after_seq)

    def pause(
        self,
        *,
        op_id: Optional[UUID] = None,
        expected_epoch: Optional[int] = None,
        enqueue: bool = True,
    ) -> dict[str, object]:
        with self._managed_lock:
            if self._managed_status is not None:
                self._managed_pause.set()
                self._managed_status["status"] = "paused"
                return dict(self._managed_status)
        with self._client() as client:
            return dict(
                client.command(
                    Command.PAUSE, op_id=op_id, expected_epoch=expected_epoch, enqueue=enqueue
                )
            )

    def resume(
        self,
        *,
        op_id: Optional[UUID] = None,
        expected_epoch: Optional[int] = None,
        enqueue: bool = True,
    ) -> dict[str, object]:
        with self._managed_lock:
            if self._managed_status is not None:
                self._managed_pause.clear()
                if self._managed_status.get("status") == "paused":
                    self._managed_status["status"] = "running"
                return dict(self._managed_status)
        with self._client() as client:
            return dict(
                client.command(
                    Command.RESUME, op_id=op_id, expected_epoch=expected_epoch, enqueue=enqueue
                )
            )

    def cancel(
        self,
        *,
        op_id: Optional[UUID] = None,
        expected_epoch: Optional[int] = None,
        enqueue: bool = True,
    ) -> dict[str, object]:
        with self._managed_lock:
            if self._managed_status is not None:
                self._managed_stop.set()
                self._managed_pause.clear()
                return dict(self._managed_status)
        with self._client() as client:
            return dict(
                client.command(
                    Command.CANCEL, op_id=op_id, expected_epoch=expected_epoch, enqueue=enqueue
                )
            )

    def steer(
        self,
        note: str,
        *,
        op_id: Optional[UUID] = None,
        expected_epoch: Optional[int] = None,
        enqueue: bool = True,
    ) -> dict[str, object]:
        with self._client() as client:
            return dict(
                client.command(
                    Command.STEER,
                    value=note,
                    op_id=op_id,
                    expected_epoch=expected_epoch,
                    enqueue=enqueue,
                )
            )

    def steer_proposer(
        self,
        note: str,
        *,
        next_proposals: Optional[int] = None,
        op_id: Optional[UUID] = None,
        expected_epoch: Optional[int] = None,
        enqueue: bool = True,
    ) -> dict[str, object]:
        with self._client() as client:
            return dict(
                client.command(
                    Command.STEER_PROPOSER,
                    value={"note": note, "next_proposals": next_proposals},
                    op_id=op_id,
                    expected_epoch=expected_epoch,
                    enqueue=enqueue,
                )
            )

    def inject_candidate(
        self,
        parent_id: str,
        intervention: Mapping[str, object],
        *,
        op_id: Optional[UUID] = None,
        expected_epoch: Optional[int] = None,
        enqueue: bool = True,
    ) -> dict[str, object]:
        with self._client() as client:
            return dict(
                client.command(
                    Command.INJECT_CANDIDATE,
                    value={"parent_id": parent_id, "intervention": dict(intervention)},
                    op_id=op_id,
                    expected_epoch=expected_epoch,
                    enqueue=enqueue,
                )
            )

    def slice(
        self,
        destination: Path | str,
        *,
        proposal: bool = False,
        intervention: Optional[Mapping[str, object]] = None,
        socket_path: Optional[Path | str] = None,
    ) -> Campaign:
        dest = Path(destination).expanduser().resolve()
        with self._client() as client:
            child_status = client.slice(dest, proposal=proposal, intervention=intervention)
        child_id = UUID(str(child_status["run_id"]))
        child_socket = _allocate_socket(
            child_id, Path(socket_path) if socket_path is not None else None
        )
        return Campaign(Run(child_id, dest, child_socket), daemon=self._daemon)

    def resume_daemon(self, *, tick_millis: int = 5) -> dict[str, object]:
        with self._client() as client:
            try:
                client.status()
            except DaemonNotRunning as error:
                if self._settled_snapshot() is not None:
                    raise LaunchRefusal(
                        ErrorCode.RUN_ALREADY_FINISHED, "Settled autoresearch can only be read.", 2,
                    ) from error
            except HillclimbError:
                pass
        launch(self.run, daemon=self._daemon, mode="resume", tick_millis=tick_millis)
        status = self.status()
        if status.get("status") == "paused":
            self.resume()
        return self.status()

    def wait(
        self,
        *,
        timeout: float = 120.0,
        poll_interval: float = 0.02,
        on_event: Optional[Callable[[Event], None]] = None,
        stop_check: Optional[Callable[[dict[str, object]], Optional[str]]] = None,
    ) -> dict[str, object]:
        deadline = time.monotonic() + timeout
        after_seq = 0
        triggered_reason: Optional[str] = None
        cancel_sent = False
        last_status: dict[str, object] = {}

        if self._managed_thread is not None:
            while time.monotonic() < deadline:
                for ev in self.events(after_seq=after_seq):
                    if on_event is not None:
                        on_event(ev)
                    after_seq = ev.seq
                st = self.status()
                last_status = st
                if "daemon_error" in st:
                    raise HillclimbError(str(st["daemon_error"]))
                if st.get("status") in _TERMINAL_STATUSES:
                    if triggered_reason is not None:
                        st["_sdk_stop_reason"] = triggered_reason
                    return st
                if stop_check is not None and not cancel_sent:
                    reason = stop_check(st)
                    if reason is not None:
                        triggered_reason = reason
                        cancel_sent = True
                        self.cancel()
                time.sleep(poll_interval)
            raise _wait_timeout(self.run.run_id, timeout, last_status)

        with self._client(timeout=10.0) as client:
            while time.monotonic() < deadline:
                try:
                    status = dict(client.status())
                except DaemonNotRunning:
                    snapshot = self._settled_snapshot()
                    if snapshot is None:
                        raise
                    if on_event is not None:
                        for event in self._snapshot_events(after_seq):
                            on_event(event)
                    return self._snapshot_status(snapshot)
                last_status = status
                if on_event is not None and int(status.get("event_seq", 0)) > after_seq:
                    for row in self.ledger_rows(
                        "SELECT seq, envelope_json FROM event_log WHERE seq > ? ORDER BY seq",
                        (after_seq,),
                    ):
                        seq = int(row["seq"])
                        envelope = json.loads(str(row["envelope_json"]))
                        envelope.setdefault("seq", seq)
                        on_event(Event(seq, envelope))
                        after_seq = seq
                if "daemon_error" in status:
                    raise HillclimbError(str(status["daemon_error"]))
                if status.get("status") in _TERMINAL_STATUSES:
                    if triggered_reason is not None:
                        status["_sdk_stop_reason"] = triggered_reason
                    return status
                if stop_check is not None and not cancel_sent:
                    reason = stop_check(status)
                    if reason is not None:
                        triggered_reason = reason
                        cancel_sent = True
                        try:
                            client.command(Command.CANCEL, enqueue=True)
                        except HillclimbError as error:
                            _LOGGER.debug(
                                "cancel command after stop trigger %s failed for %s: %s",
                                reason,
                                self.run.run_id,
                                error,
                            )
                time.sleep(poll_interval)
        raise _wait_timeout(self.run.run_id, timeout, last_status)

    def read_policy(self, policy_id: str) -> dict[str, object]:
        digest = policy_id.removeprefix("sha256:")
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise HillclimbError(f"invalid policy_id digest: {policy_id!r}")
        blob = self.run.directory / "cas" / "sha256" / digest[:2] / f"{digest}.zst"
        if not blob.is_file():
            raise HillclimbError(f"policy artifact missing from CAS: {blob}")
        import zstandard

        try:
            with blob.open("rb") as raw, zstandard.ZstdDecompressor().stream_reader(raw) as reader:
                data = reader.read(1024 * 1024)
        except zstandard.ZstdError as error:
            raise HillclimbError(f"failed to decompress CAS policy {policy_id}: {error}") from error
        if hashlib.sha256(data).hexdigest() != digest:
            raise HillclimbError(f"CAS policy digest mismatch for {policy_id}")
        decoded = json.loads(data.decode("utf-8"))
        if not isinstance(decoded, dict):
            raise HillclimbError(f"CAS policy {policy_id} is not a JSON object")
        return decoded

    def champion(self) -> Optional[dict[str, object]]:
        with self._managed_lock:
            if self._managed_receipt is not None:
                return {
                    "policy_id": self._managed_receipt.champion_policy_id,
                    "prompts": dict(self._managed_receipt.best_candidate_map),
                }
        status = self.status()
        policy_id = status.get("frozen_policy")
        if not isinstance(policy_id, str) or not policy_id:
            visuals = self.visuals()
            rows = visuals.get("candidates", {}).get("rows", [])  # type: ignore[union-attr]
            scored_rows = [
                item
                for item in rows
                if isinstance(item, Mapping)
                and isinstance(item.get("score"), (int, float))
                and not isinstance(item.get("score"), bool)
            ]
            if scored_rows:
                best = max(scored_rows, key=lambda item: float(item["score"]))
                policy_id = str(best.get("candidate_id", ""))
        if not policy_id:
            return None
        content = self.read_policy(policy_id)
        return {"policy_id": policy_id, **content}

    def ledger_rows(self, sql: str, params: tuple[object, ...] = ()) -> list[dict[str, object]]:
        db_path = self.run.directory / "ledger.sqlite"
        if not db_path.is_file():
            return []
        with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            return [dict(row) for row in db.execute(sql, params).fetchall()]


def start(
    request: RunRequest | ResolvedRunPlan | Path | str | Mapping[str, object],
    *,
    daemon: Optional[str] = None,
    directory: Optional[Path | str] = None,
    run_id: Optional[UUID] = None,
    experimental: bool = False,
) -> Campaign:
    """Launch a ``RunRequest`` asynchronously and return a managed ``Campaign`` handle.

    ``experimental=True`` is the explicit opt-in a release build requires for an
    experimental algorithm (AR-SINGLE / AR-SWARM in 0.3.0).
    """
    return Campaign.start(
        request, daemon=daemon, directory=directory, run_id=run_id, experimental=experimental
    )
