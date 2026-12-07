"""Command execution through the local Codex coding harness."""

from __future__ import annotations

import json
import os
import selectors
import shutil
import subprocess
import time
from pathlib import Path
from threading import Event
from typing import Any, BinaryIO

from ..client import HillclimbError

__all__ = ["HARNESS_COMMAND_SPEC", "run_harness_command"]

HARNESS_COMMAND_SPEC = (
    "harness_exec",
    (
        "Run a command in the local Codex coding harness. Use argv with no shell wrapper "
        "for builds, tests, and local evaluators. Network access is opt-in. "
        "The current workspace is writable. Approved external working directories are read-only. "
        "Use configured credential mechanisms. Do not put secrets in argv or command output."
    ),
    {
        "argv": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
            "maxItems": 128,
        },
        "cwd": {
            "type": "string",
            "description": "Working directory. Defaults to the current workspace.",
        },
        "network": {
            "type": "boolean",
            "description": "Allow network access for this command.",
        },
        "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 900},
    },
    ("argv",),
)

_PROTOCOL_LIMIT = 128 * 1024
_OUTPUT_LIMIT = 4_096
_HOST_ENV = ("HOME", "PATH", "USER", "LOGNAME", "LANG", "LC_ALL", "TERM", "TMPDIR")
_COMMAND_ENV = ("PATH", "LANG", "LC_ALL", "TERM")


def _send(stream: BinaryIO, frame: dict[str, Any]) -> None:
    stream.write(json.dumps(frame).encode() + b"\n")
    stream.flush()


class _Replies:
    def __init__(self, stream: BinaryIO) -> None:
        self.stream = stream
        self.buffer = bytearray()

    def receive(
        self, request_id: int, timeout: float, cancel: Event | None = None
    ) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        with selectors.DefaultSelector() as selector:
            selector.register(self.stream, selectors.EVENT_READ)
            while True:
                if cancel is not None and cancel.is_set():
                    raise InterruptedError("Coding harness command interrupted")
                while b"\n" in self.buffer:
                    line, _, rest = self.buffer.partition(b"\n")
                    self.buffer = rest
                    try:
                        frame = json.loads(line)
                    except (UnicodeDecodeError, ValueError) as error:
                        raise HillclimbError(
                            "Coding harness emitted an invalid protocol frame"
                        ) from error
                    if not isinstance(frame, dict) or frame.get("id") != request_id:
                        continue
                    error = frame.get("error")
                    if isinstance(error, dict):
                        raise HillclimbError(
                            f"Coding harness refused the command: {str(error.get('message'))[:600]}"
                        )
                    result = frame.get("result")
                    if not isinstance(result, dict):
                        raise HillclimbError(
                            "Coding harness returned an invalid result"
                        )
                    return result
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Coding harness response timed out")
                if not selector.select(
                    min(remaining, 0.25) if cancel is not None else remaining
                ):
                    continue
                chunk = os.read(self.stream.fileno(), 8192)
                if not chunk:
                    raise ValueError("Coding harness exited before returning a result")
                self.buffer.extend(chunk)
                if len(self.buffer) > _PROTOCOL_LIMIT:
                    raise ValueError("Coding harness protocol response is too large")


def parse_harness_exec_args(args: Any) -> tuple[list[str], int, bool]:
    """Validate `harness_exec` arguments; return (argv, timeout_seconds, network)."""
    argv = args.get("argv")
    if (
        not isinstance(argv, list) or not 1 <= len(argv) <= 128
        or not all(isinstance(arg, str) and "\x00" not in arg for arg in argv)
        or not argv[0].strip() or sum(len(arg) for arg in argv) > 8192
    ):
        raise ValueError("argv must be a non-empty command vector of up to 8192 characters")
    timeout = args.get("timeout_seconds", 60)
    if type(timeout) is not int or not 1 <= timeout <= 900:
        raise ValueError("timeout_seconds must be an integer from 1 to 900")
    network = args.get("network", False)
    if type(network) is not bool:
        raise ValueError("network must be a boolean")
    return argv, timeout, network


def run_harness_command(
    argv: list[str],
    *,
    cwd: Path,
    workspace: Path,
    network: bool,
    timeout_seconds: int,
    cancel: Event | None = None,
) -> dict[str, Any]:
    if cancel is not None and cancel.is_set():
        raise InterruptedError("Coding harness command interrupted")
    executable = shutil.which("codex")
    if executable is None:
        raise ValueError("The Codex coding harness executable was not found on PATH")
    environment = {key: os.environ[key] for key in _HOST_ENV if key in os.environ}
    policy: dict[str, Any] = {"type": "readOnly", "networkAccess": network}
    if cwd.is_relative_to(workspace):
        policy.update(
            type="workspaceWrite",
            writableRoots=[str(workspace)],
            excludeTmpdirEnvVar=True,
            excludeSlashTmp=True,
        )
    process = subprocess.Popen(
        [executable, "app-server", "-c", 'shell_environment_policy.inherit="none"'],
        cwd=workspace,
        env=environment,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    assert process.stdin is not None and process.stdout is not None
    replies = _Replies(process.stdout)
    try:
        _send(
            process.stdin,
            {
                "id": 1,
                "method": "initialize",
                "params": {"clientInfo": {"name": "hillclimb", "version": "0.1.0"}},
            },
        )
        replies.receive(1, 10, cancel)
        _send(process.stdin, {"method": "initialized"})
        _send(
            process.stdin,
            {
                "id": 2,
                "method": "command/exec",
                "params": {
                    "command": argv,
                    "cwd": str(cwd),
                    "sandboxPolicy": policy,
                    "timeoutMs": timeout_seconds * 1000,
                    "outputBytesCap": _OUTPUT_LIMIT,
                    "processId": "hillclimb-command",
                    "env": {
                        key: environment[key]
                        for key in _COMMAND_ENV
                        if key in environment
                    },
                },
            },
        )
        try:
            result = replies.receive(2, timeout_seconds + 5, cancel)
        except InterruptedError:
            _send(
                process.stdin,
                {
                    "id": 3,
                    "method": "command/exec/terminate",
                    "params": {"processId": "hillclimb-command"},
                },
            )
            replies.receive(2, 5)
            raise
    finally:
        process.stdin.close()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        finally:
            process.stdout.close()

    if type(result.get("exitCode")) is not int or any(
        not isinstance(result.get(stream), str) for stream in ("stdout", "stderr")
    ):
        raise ValueError("Coding harness returned an invalid command receipt")
    return {
        "exit_code": result["exitCode"],
        "stdout": result["stdout"],
        "stderr": result["stderr"],
        "cwd": str(cwd),
    }
