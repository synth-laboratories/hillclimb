from __future__ import annotations

import fcntl
import hashlib
import json
import os
import signal
import stat
import subprocess
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from types import TracebackType
from typing import Optional, TypeAlias
from uuid import UUID, uuid4

import httpx

from .removed_knobs import ROUNDS_REMOVED_MESSAGE
from .typed_errors import ErrorCode

__all__ = [
    "Client",
    "Command",
    "CommandOutcomeUnknown",
    "DaemonExited",
    "DaemonNotRunning",
    "RunNotFound",
    "Event",
    "HillclimbError",
    "Run",
    "launch",
    "post_command",
]

Json: TypeAlias = Mapping[str, object]
READ_TIMEOUT_SECONDS = 10.0
# Transport attempts for one operation id. Every attempt re-sends the same op id, so a
# commit the daemon made before a timeout is replayed (its original outcome), never doubled.
COMMAND_TRANSPORT_ATTEMPTS = 3
# Daemon replies meaning "accepted, outcome unknown" (writer deadline / writer disconnect).
_OUTCOME_IN_DOUBT_STATUSES = frozenset({503, 504})
START_TIMEOUT_SECONDS = 15.0
START_PROBE_SECONDS = 0.5


class HillclimbError(RuntimeError):
    """The daemon rejected a request or could not be reached."""


class LaunchRefusal(HillclimbError):
    def __init__(self, code: str, next_action: str, exit_code: int) -> None:
        super().__init__(f"{code}: {next_action}")
        self.code = code
        self.next_action = next_action
        self.exit_code = exit_code


class DaemonNotRunning(LaunchRefusal):
    """No daemon accepts connections on the run's socket: a state fault, not transient."""

    def __init__(self, run_id: UUID) -> None:
        self.run_id = run_id
        super().__init__(
            ErrorCode.DAEMON_NOT_RUNNING,
            f"The daemon for run {run_id} is not running. Restart it with "
            f"`hillclimb resume {run_id}`, or read the run without it with "
            f"`hillclimb status {run_id} --offline` / `hillclimb results {run_id}`.",
            2,
        )


class RunNotFound(LaunchRefusal):
    """No run directory exists for the requested run ID."""

    def __init__(self, run_id: UUID, directory: Path) -> None:
        self.run_id = run_id
        super().__init__(
            ErrorCode.RUN_NOT_FOUND,
            f"No run {run_id} at {directory}. Check the run ID (runs live under "
            "$HILLCLIMB_HOME/runs, default ~/.hillclimb/runs) and pass --directory for a run "
            "kept elsewhere.",
            2,
        )


_PROPOSER_GUIDANCE_REFUSAL_CODES = frozenset(
    {
        "proposer_guidance_empty",
        "proposer_guidance_blank_program",
        "proposer_guidance_invalid_char",
        "proposer_guidance_reserved_placeholder",
        "proposer_guidance_program_too_long",
        "proposer_guidance_blank_lever_name",
        "proposer_guidance_blank_lever_value",
        "proposer_guidance_lever_too_long",
        "proposer_guidance_total_too_long",
        "proposer_guidance_unknown_lever",
        "proposer_guidance_invalid_format",
        "proposer_guidance_conflict",
        "proposer_guidance_unsupported_algorithm",
    }
)

# Typed refusal codes the daemon embeds in its own `Error: "{...}"` line; each is a
# deterministic configuration refusal (exit 2), the same as the CLI's release refusals.
DAEMON_TYPED_REFUSAL_CODES = frozenset(
    {
        "experimental_opt_in_required",
        "algorithm_not_shipped",
        "topology_not_temper_backed",
        "temper_backend_mismatch",
        "temper_backend_required",
        *_PROPOSER_GUIDANCE_REFUSAL_CODES,
    }
)


def _proposer_guidance_refusal_from_payload(
    payload: Mapping[str, object],
    *,
    fallback_message: str,
) -> Optional[HillclimbError]:
    code = payload.get("code")
    if not isinstance(code, str) or not code.startswith("proposer_guidance_"):
        return None
    from .proposer_guidance import ProposerGuidanceValidationError

    message = payload.get("message") or payload.get("detail") or fallback_message
    raw_field = payload.get("field")
    field = raw_field if isinstance(raw_field, str) and raw_field.strip() else "proposer_guidance"
    return ProposerGuidanceValidationError(str(message), code=code, field=field)


def _proposer_guidance_refusal_from_daemon_cause(
    cause: str,
) -> Optional[HillclimbError]:
    """Map a structured (or prefixed) daemon `proposer_guidance_*` refusal to a typed Python error."""
    code, payload = _daemon_refusal(cause)
    if payload is not None and code.startswith("proposer_guidance_"):
        return _proposer_guidance_refusal_from_payload(payload, fallback_message=cause)
    if cause.startswith('Error: "'):
        try:
            text = json.loads(cause.removeprefix("Error: "))
        except json.JSONDecodeError:
            text = None
        if isinstance(text, str):
            prefix, sep, rest = text.partition(":")
            if sep and prefix.strip() in _PROPOSER_GUIDANCE_REFUSAL_CODES:
                from .proposer_guidance import ProposerGuidanceValidationError

                clean_code = prefix.strip()
                field = (
                    "proposer_guidance.levers"
                    if clean_code == "proposer_guidance_unknown_lever"
                    else "proposer_guidance"
                )
                return ProposerGuidanceValidationError(
                    rest.strip() or text, code=clean_code, field=field
                )
    return None


def _proposer_guidance_refusal_from_http(
    response: httpx.Response,
) -> Optional[HillclimbError]:
    try:
        body = response.json()
    except ValueError:
        return None
    if isinstance(body, Mapping):
        return _proposer_guidance_refusal_from_payload(
            body, fallback_message=f"HTTP {response.status_code}: {response.text}"
        )
    return None


def _daemon_refusal(cause: str) -> tuple[str, Optional[dict[str, object]]]:
    """Classify the daemon's last error line: a typed refusal, a config refusal, or an exit."""
    if cause.startswith("Error: Error("):
        # serde failed to read the campaign file.
        return "campaign_config_invalid", None
    if not cause.startswith('Error: "'):
        return "daemon_exited", None
    # Every engine error (validation, SQLite, I/O, held lock, revision gate) is a `String`
    # printed as `Error: "<Debug-escaped string>"`, so a plain string is not evidence of a
    # config fault: it stays a retryable `daemon_exited`. Only a typed JSON payload refuses.
    try:
        text = json.loads(cause.removeprefix("Error: "))
    except json.JSONDecodeError:
        return "daemon_exited", None
    if isinstance(text, str):
        start = text.find("{")
        if start >= 0:
            try:
                payload = json.loads(text[start:])
            except json.JSONDecodeError:
                payload = None
            if isinstance(payload, dict) and isinstance(payload.get("code"), str):
                code = payload["code"]
                return (code if code in DAEMON_TYPED_REFUSAL_CODES else "campaign_config_invalid"), payload
    return "daemon_exited", None


class DaemonExited(HillclimbError):
    """The daemon exited before it served its first status; ``cause`` is its own error line."""

    def __init__(self, exit_status: int, cause: str, log_path: Path) -> None:
        # A daemon that refuses its campaign (serde parse error, `validate()` string, or a typed
        # release refusal) is a deterministic configuration error; anything else is a runtime exit.
        # Both carry the daemon's own cause rather than a bare exit status.
        self.code, self.refusal = _daemon_refusal(cause)
        self.exit_status = exit_status
        self.cause = cause
        self.log_path = log_path
        self.exit_code = 75 if self.code == "daemon_exited" else 2
        super().__init__(f"daemon exited with status {exit_status}: {cause}; see {log_path}")


_DAEMON_CAUSE_BYTES = 4096


def _daemon_exit_cause(log_path: Path, offset: int) -> str:
    """Return the last non-empty line the daemon wrote to its log after ``offset``."""
    try:
        with log_path.open("rb") as log:
            size = log.seek(0, os.SEEK_END)
            log.seek(max(offset, size - _DAEMON_CAUSE_BYTES))
            tail = log.read().decode("utf-8", errors="replace")
    except OSError as error:
        return f"daemon log unreadable: {error}"
    lines = [line.strip() for line in tail.splitlines() if line.strip()]
    return lines[-1] if lines else "daemon wrote no error"


class CommandOutcomeUnknown(HillclimbError):
    """No response for an operation the daemon may already have committed."""

    def __init__(self, op_id: UUID, cause: object, scope: str = "") -> None:
        self.op_id = op_id
        super().__init__(
            f"operation {op_id}{scope}: outcome unknown ({cause}); "
            f"the daemon may have applied it. Re-run the same command with --op-id {op_id} "
            "to read its committed outcome (a replayed op id returns the original result)."
        )


def post_command(
    http: httpx.Client,
    route: str,
    body: Json,
    op_id: UUID,
    expected_epoch: Optional[int] = None,
) -> Json:
    """POST one operation, retrying transport failures with the same op id."""
    scope = f" at epoch {expected_epoch}" if expected_epoch is not None else ""
    failure: Optional[Exception] = None
    for _ in range(COMMAND_TRANSPORT_ATTEMPTS):
        try:
            response = http.request("POST", route, json=body)
        except httpx.RequestError as error:
            failure = error
            continue
        if response.status_code in _OUTCOME_IN_DOUBT_STATUSES:
            # The daemon's writer deadline passed or it disconnected: the mutation may
            # still commit. Not retried here; the caller re-sends the op id to read it.
            raise CommandOutcomeUnknown(
                op_id, f"HTTP {response.status_code}: {response.text}", scope
            )
        if response.is_error:
            raise HillclimbError(
                f"operation {op_id}{scope}: HTTP {response.status_code}: {response.text}"
            )
        return response.json()
    assert failure is not None, "post_command made no attempt"
    raise CommandOutcomeUnknown(
        op_id, f"{COMMAND_TRANSPORT_ATTEMPTS} attempts failed: {failure}", scope
    ) from failure


class Command(StrEnum):
    PAUSE = "pause"
    RESUME = "resume"
    CANCEL = "cancel"
    CAP = "cap"
    ALGO = "algo"
    STEER = "steer"
    STEER_PROPOSER = "steer_proposer"
    PIN_OR_BAN_LEVER = "pin_or_ban_lever"
    INJECT_CANDIDATE = "inject_candidate"
    EDIT_RUNTIME = "edit_runtime"
    REVERT_RUNTIME = "revert_runtime"
    RECONCILE = "reconcile"
    CONFIRM_PRICE = "confirm_price"


def unix_socket_address(path: Path) -> Path:
    """Keep the same socket inode addressable under the BSD sockaddr_un limit."""
    absolute = path.expanduser().resolve()
    if len(os.fsencode(absolute)) > 103:
        relative = Path(os.path.relpath(absolute))
        if len(os.fsencode(relative)) <= 103:
            return relative
    return absolute


@dataclass(frozen=True, slots=True)
class Run:
    run_id: UUID
    directory: Path
    socket: Path

    @classmethod
    def locate(cls, run_id: UUID, directory: Optional[Path] = None) -> Run:
        home = Path(os.environ.get("HILLCLIMB_HOME", Path.home() / ".hillclimb"))
        run_directory = (
            directory if directory is not None else home / "runs" / str(run_id)
        )
        default_socket = (home / "sockets" / f"{run_id}.sock").resolve()
        local_socket = (run_directory / "run.sock").resolve()
        socket_path = (
            local_socket
            if (not default_socket.exists() and local_socket.exists())
            else default_socket
        )
        return cls(
            run_id,
            run_directory.resolve(),
            unix_socket_address(socket_path),
        )


@dataclass(frozen=True, slots=True)
class Event:
    seq: int
    envelope: Json


class Client:
    """An HTTP/1.1 connection to an existing local Hillclimb run."""

    def __init__(self, run: Run, *, timeout: float = READ_TIMEOUT_SECONDS) -> None:
        self._run_id = run.run_id
        self._run_directory = run.directory
        self._http = httpx.Client(
            base_url="http://localhost",
            transport=httpx.HTTPTransport(uds=str(run.socket)),
            timeout=timeout,
            trust_env=False,
        )

    def _unreachable(self) -> LaunchRefusal:
        """The typed refusal for a socket nothing accepts on: missing run or stopped daemon."""
        if not self._run_directory.is_dir():
            return RunNotFound(self._run_id, self._run_directory)
        return DaemonNotRunning(self._run_id)

    def __enter__(self) -> Client:
        return self

    def __exit__(
        self,
        exception_type: Optional[type[BaseException]],
        exception: Optional[BaseException],
        traceback: Optional[TracebackType],
    ) -> None:
        self._http.close()

    def status(self) -> Json:
        return self._json("GET", "/v1/status")

    def stop_daemon(self, run_id: UUID) -> Json:
        """Ask the local daemon to finish its writer and release its socket."""
        return self._json("POST", "/v1/daemon/stop", {"run_id": str(run_id)})

    def visuals(self) -> Json:
        return self._json("GET", "/v1/visuals")

    def command(
        self,
        command: Command,
        *,
        value: Optional[str | int | Json] = None,
        op_id: Optional[UUID] = None,
        expected_epoch: Optional[int] = None,
        enqueue: bool = False,
    ) -> Json:
        """Omit the epoch to resolve the request at the writer's next barrier."""
        commands_with_value = {
            Command.ALGO,
            Command.CAP,
            Command.STEER,
            Command.STEER_PROPOSER,
            Command.INJECT_CANDIDATE,
            Command.PIN_OR_BAN_LEVER,
            Command.EDIT_RUNTIME,
            Command.REVERT_RUNTIME,
            Command.RECONCILE,
            Command.CONFIRM_PRICE,
        }
        if command in commands_with_value and value is None:
            raise HillclimbError(f"{command} requires a value")
        if command not in commands_with_value and value is not None:
            raise HillclimbError(f"{command} does not take a value")
        identifier = op_id if op_id is not None else uuid4()
        try:
            return self._post_command(command, value, identifier, expected_epoch, enqueue)
        except CommandOutcomeUnknown as error:
            # Every attempt failed to connect, so the daemon never received the op.
            if isinstance(error.__cause__, httpx.ConnectError):
                raise self._unreachable() from error
            raise

    def _post_command(
        self,
        command: Command,
        value: Optional[str | int | Json],
        identifier: UUID,
        expected_epoch: Optional[int],
        enqueue: bool,
    ) -> Json:
        return post_command(
            self._http,
            "/v1/commands?enqueue=true" if enqueue else "/v1/commands",
            {
                "schema": "hillclimb.command.v1",
                "op_id": str(identifier),
                "actor": "human",
                "expected_epoch": expected_epoch,
                "command": command.value if value is None else {command.value: value},
            },
            identifier,
            expected_epoch,
        )

    def slice(
        self,
        directory: Path,
        *,
        proposal: bool = False,
        intervention: Optional[Json] = None,
        at_seq: Optional[int] = None,
    ) -> Json:
        payload: dict[str, object] = {
            "directory": str(directory.resolve()),
            "proposal": proposal,
        }
        if intervention is not None:
            payload["intervention"] = intervention
        if at_seq is not None:
            payload["at_seq"] = at_seq
        return self._json("POST", "/v1/slice", payload)

    def events(self, *, after_seq: int = 0) -> Iterator[Event]:
        for event in self.event_frames(after_seq=after_seq):
            if event is not None:
                yield event

    def event_frames(self, *, after_seq: int = 0) -> Iterator[Optional[Event]]:
        """Yield durable events and heartbeat frames, suitable for a terminal UI."""
        try:
            with self._http.stream(
                "GET", "/v1/events", headers={"Last-Event-ID": str(after_seq)}
            ) as response:
                if response.is_error:
                    response.read()
                    self._ensure_success(response)
                yield from _event_frames(response.iter_lines(), after_seq)
        except httpx.ConnectError as error:
            raise self._unreachable() from error
        except httpx.RequestError as error:
            raise HillclimbError(f"event stream disconnected: {error}") from error

    def _json(self, method: str, route: str, body: Optional[Json] = None) -> Json:
        try:
            response = self._http.request(method, route, json=body)
        except httpx.ConnectError as error:
            raise self._unreachable() from error
        except httpx.RequestError as error:
            raise HillclimbError(f"{method} {route}: {error}") from error
        self._ensure_success(response)
        return response.json()

    @staticmethod
    def _ensure_success(response: httpx.Response) -> None:
        if response.is_error:
            pg_error = _proposer_guidance_refusal_from_http(response)
            if pg_error is not None:
                raise pg_error
            raise HillclimbError(f"HTTP {response.status_code}: {response.text}")


def _event_frames(lines: Iterator[str], after_seq: int) -> Iterator[Optional[Event]]:
    cursor = after_seq
    identifier = None
    data: list[str] = []
    for line in lines:
        if not line:
            if data and identifier is not None:
                if identifier <= cursor:
                    raise HillclimbError(
                        f"SSE sequence regressed from {cursor} to {identifier}"
                    )
                envelope = json.loads("\n".join(data))
                if envelope["seq"] != identifier:
                    raise HillclimbError(
                        f"SSE id {identifier} differs from event envelope"
                    )
                yield Event(identifier, envelope)
                cursor = identifier
            identifier = None
            data.clear()
        elif line.startswith(":"):
            yield None
        else:
            field, _, value = line.partition(":")
            value = value.removeprefix(" ")
            if field == "id":
                identifier = int(value)
            elif field == "data":
                data.append(value)


def launch(
    run: Run,
    *,
    daemon: str,
    mode: str,
    algorithm: Optional[str] = None,
    trials: Optional[int] = None,
    seed: Optional[int] = None,
    config: Optional[Path] = None,
    tick_millis: Optional[int] = None,
    env: Optional[Mapping[str, str]] = None,
    experimental: bool = False,
) -> Json:
    """Launch a detached Rust daemon and check server readiness before returning."""
    run.socket.parent.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    run.socket.parent.mkdir(mode=0o700, exist_ok=True)
    arguments = [
        daemon,
        mode,
        "--run-id",
        str(run.run_id),
        "--directory",
        str(run.directory),
        "--socket",
        str(run.socket),
    ]
    if algorithm is not None:
        arguments.extend(("--algorithm", algorithm))
    if trials is not None:
        raise HillclimbError(f"launch(trials=...): {ROUNDS_REMOVED_MESSAGE}")
    if seed is not None:
        arguments.extend(("--seed", str(seed)))
    if config is not None:
        arguments.extend(("--config", str(config.resolve())))
    if tick_millis is not None:
        arguments.extend(("--tick-millis", str(tick_millis)))
    if experimental and mode == "run":
        # The caller's explicit opt-in into an experimental release algorithm.
        arguments.append("--experimental")
    if mode == "resume":
        return _spawn(run, arguments, env)
    # The private, per-run claim serializes launch requests across CLI invocations.
    # It contains only a digest and survives a client crash or daemon shutdown.
    request = {"mode": mode, "directory": str(run.directory), "daemon": daemon,
               "algorithm": algorithm, "seed": seed, "tick_millis": tick_millis, "config": None,
               **({"experimental": True} if experimental else {})}
    if config is not None:
        with config.open("rb") as stream:
            request["config"] = hashlib.file_digest(stream, "sha256").hexdigest()
    fingerprint = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest().encode()
    claim_flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK
    descriptor = os.open(run.socket.with_suffix(".launch"), claim_flags, 0o600)
    with os.fdopen(descriptor, "r+b") as claim:
        if not stat.S_ISREG(os.fstat(claim.fileno()).st_mode):
            raise HillclimbError("launch claim must be a private regular file")
        try:
            fcntl.flock(claim.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise LaunchRefusal("launch_in_progress", "Retry with the same run ID.", 75) from error
        previous = claim.read(65)
        if previous and previous != fingerprint:
            raise LaunchRefusal("launch_request_conflict", "Use the original request or supply a new run ID.", 2)
        if previous and run.socket.exists():
            with Client(run) as client:
                status = client.status()
            if status.get("run_id") != str(run.run_id) or status.get("directory") != str(run.directory):
                raise HillclimbError("active daemon identity differs from the launch claim")
            return {**status, "glyph_path": None}
        if previous and (run.directory / "ledger.sqlite").exists():
            raw = subprocess.check_output(
                [daemon, "status", "--directory", str(run.directory), "--run-id", str(run.run_id)],
                stderr=subprocess.PIPE, timeout=READ_TIMEOUT_SECONDS,
            )
            status = json.loads(raw)
            if status.get("run_id") != str(run.run_id):
                raise HillclimbError("committed run identity differs from the launch claim")
            if status.get("status") not in {"completed", "cancelled", "failed", "cap_reached", "in_doubt"}:
                raise LaunchRefusal("daemon_stopped", "Resume the existing run to continue it.", 75)
            return {**status, "directory": str(run.directory), "glyph_path": None}
        if not previous:
            if run.socket.exists() or (run.directory / "ledger.sqlite").exists():
                raise LaunchRefusal("launch_identity_unknown", "Inspect the existing run with status.", 75)
            claim.write(fingerprint)
            claim.flush()
            os.fsync(claim.fileno())
        return {**_spawn(run, arguments, env), "glyph_path": None}


def _spawn(run: Run, arguments: list[str], env: Optional[Mapping[str, str]]) -> Json:
    log_path = run.socket.with_suffix(".log")
    try:
        descriptor = os.open(
            log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600
        )
        with os.fdopen(descriptor, "ab") as log:
            log_offset = os.fstat(log.fileno()).st_size
            process = subprocess.Popen(
                arguments,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                start_new_session=True,
                close_fds=True,
                env=env,
            )
    except OSError as error:
        raise HillclimbError(f"could not execute {arguments[0]}: {error}") from error

    try:
        return _await_spawned_daemon(run, process, log_path, log_offset)
    except BaseException:
        # Nobody owns a daemon whose readiness was never confirmed: stop it rather than orphan it.
        # The daemon leads its own session, so its pgid is its pid: kill the whole group so
        # agent or container helpers it already forked do not survive the leader (P5).
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        if process.poll() is None:
            process.kill()
            try:
                process.wait(timeout=START_PROBE_SECONDS)
            except subprocess.TimeoutExpired:
                pass
        raise


def _await_spawned_daemon(
    run: Run, process: subprocess.Popen[bytes], log_path: Path, log_offset: int
) -> Json:
    deadline = time.monotonic() + START_TIMEOUT_SECONDS
    with Client(run, timeout=START_PROBE_SECONDS) as client:
        while time.monotonic() < deadline:
            if process.poll() is not None:
                cause = _daemon_exit_cause(log_path, log_offset)
                pg_error = _proposer_guidance_refusal_from_daemon_cause(cause)
                if pg_error is not None:
                    raise pg_error
                raise DaemonExited(process.returncode, cause, log_path)
            try:
                status = client.status()
            except HillclimbError as error:
                if not isinstance(
                    error.__cause__, (httpx.ConnectError, httpx.TimeoutException)
                ):
                    raise
                time.sleep(0.05)
                continue
            if status["pid"] == process.pid:
                return status
            raise HillclimbError(
                f"run already has an active daemon (pid {status['pid']})"
            )
    raise HillclimbError(
        f"daemon pid {process.pid} readiness unconfirmed; see {log_path}"
    )
