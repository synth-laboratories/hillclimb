"""Bounded stdio JSON-RPC transport to an owned Codex App Server process."""

from __future__ import annotations

import json
import os
import selectors
import shutil
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..client import HillclimbError
from .operator_mcp import OperatorMcpServer

__all__ = ["CodexTransport"]

_Frame = dict[str, Any]
_MAX_FRAME_BYTES = 16 * 1024 * 1024
_TOKEN_VAR = "HILLCLIMB_OPERATOR_MCP_TOKEN"
_PROCESS_ENVIRONMENT = (
    "HOME",
    "CODEX_HOME",
    "PATH",
    "SHELL",
    "USER",
    "LOGNAME",
    "LANG",
    "LC_ALL",
    "TERM",
    "TMPDIR",
    "SSH_AUTH_SOCK",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
)


class CodexTransport:
    def __init__(self, workspace: Path, mcp: OperatorMcpServer) -> None:
        executable = shutil.which("codex")
        if not executable:
            raise HillclimbError("Codex App Server executable is unavailable on PATH")
        argv = [
            executable,
            "app-server",
            "-c",
            f"mcp_servers.hillclimb.url={json.dumps(mcp.url)}",
            "-c",
            f"mcp_servers.hillclimb.bearer_token_env_var={json.dumps(_TOKEN_VAR)}",
            "-c",
            "mcp_servers.hillclimb.required=true",
            "-c",
            'mcp_servers.hillclimb.default_tools_approval_mode="approve"',
            "-c",
            f'shell_environment_policy.exclude=["{_TOKEN_VAR}","HILLCLIMB_SLOT8_QUALIFICATION_KEY","SYNTH_API_KEY"]',
        ]
        self._process = subprocess.Popen(
            argv,
            cwd=workspace,
            env={
                **{
                    key: os.environ[key]
                    for key in _PROCESS_ENVIRONMENT
                    if key in os.environ
                },
                _TOKEN_VAR: mcp.token,
            },
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        assert self._process.stdin is not None and self._process.stdout is not None
        self._input = self._process.stdin
        self._output = self._process.stdout
        self._buffer = bytearray()
        self._next_id = 0
        self._selector = selectors.DefaultSelector()
        self._selector.register(self._output, selectors.EVENT_READ)
        try:
            self.request(
                "initialize",
                {
                    "clientInfo": {"name": "hillclimb", "version": "0.1.0"},
                    "capabilities": {"experimentalApi": True},
                },
            )
            self.send({"method": "initialized"})
        except (HillclimbError, OSError, TimeoutError):
            self.close()
            raise

    def send(self, frame: _Frame) -> None:
        self._input.write(json.dumps(frame).encode() + b"\n")
        self._input.flush()

    def begin(self, method: str, params: _Frame) -> int:
        self._next_id += 1
        self.send({"id": self._next_id, "method": method, "params": params})
        return self._next_id

    def next_frame(self, timeout: float) -> _Frame | None:
        deadline = time.monotonic() + timeout
        while b"\n" not in self._buffer:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not self._selector.select(remaining):
                return None
            chunk = os.read(self._output.fileno(), 65536)
            if not chunk:
                raise HillclimbError("Codex App Server disconnected")
            self._buffer.extend(chunk)
            if len(self._buffer) > _MAX_FRAME_BYTES:
                raise HillclimbError(
                    "Codex App Server response exceeded the frame limit"
                )
        line, _, self._buffer = self._buffer.partition(b"\n")
        try:
            frame = json.loads(line)
        except (ValueError, UnicodeDecodeError) as error:
            raise HillclimbError("Codex App Server sent malformed JSON") from error
        if not isinstance(frame, dict):
            raise HillclimbError("Codex App Server sent an invalid JSON-RPC frame")
        return frame

    @staticmethod
    def result(frame: _Frame) -> _Frame:
        if "error" in frame:
            error = frame["error"]
            raise HillclimbError(
                f"Codex App Server: {error.get('message') if isinstance(error, dict) else error}"
            )
        result = frame.get("result")
        if not isinstance(result, dict):
            raise HillclimbError("Codex App Server returned an invalid result")
        return result

    def request(
        self,
        method: str,
        params: _Frame,
        *,
        timeout: float = 20,
        on_frame: Callable[[_Frame], None] | None = None,
    ) -> _Frame:
        request_id = self.begin(method, params)
        deadline = time.monotonic() + timeout
        while (remaining := deadline - time.monotonic()) > 0:
            frame = self.next_frame(remaining)
            if frame is None:
                break
            if frame.get("id") == request_id and "method" not in frame:
                return self.result(frame)
            if on_frame is not None:
                on_frame(frame)
            elif "method" in frame and "id" in frame:
                self.send(
                    {
                        "id": frame["id"],
                        "error": {"code": -32601, "message": "Unsupported request"},
                    }
                )
        raise TimeoutError(f"Codex App Server timed out during {method}")

    def close(self) -> None:
        self._selector.close()
        self._input.close()
        try:
            self._process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait(timeout=3)
        finally:
            self._output.close()
