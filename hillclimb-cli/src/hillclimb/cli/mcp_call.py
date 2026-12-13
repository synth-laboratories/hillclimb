"""Send one tool call through the normal Hillclimb MCP stdio process."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from enum import StrEnum

from ..logs import ExitCode, PreflightError
from ..mcp_server.capabilities import MCP_PROTOCOL_VERSION
from ..mcp_server.gateway import McpToolName, launch_in_doubt
from .results import IN_DOUBT_EXIT, launch_exit_code

__all__ = ["call_stdio_tool"]

_ARGUMENT_BYTES_MAX = 4 * 1024 * 1024
_RESPONSE_BYTES_MAX = 16 * 1024 * 1024
_TIMEOUT_SECONDS = 120
_SHUTDOWN_TIMEOUT_SECONDS = 2


class _ClientErrorCode(StrEnum):
    PROTOCOL = "mcp_stdio_protocol_error"


class _ProtocolError(ValueError):
    pass


async def _call(command: list[str], tool: str, arguments: dict[str, object]) -> dict[str, object]:
    child = await asyncio.create_subprocess_exec(
        *command,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        limit=_RESPONSE_BYTES_MAX,
    )
    assert child.stdin is not None and child.stdout is not None

    async def send(method: str, params: dict[str, object], request_id: int | None = None) -> None:
        request = {"jsonrpc": "2.0", "method": method, "params": params}
        if request_id is not None:
            request["id"] = request_id
        child.stdin.write(json.dumps(request, allow_nan=False).encode() + b"\n")
        await child.stdin.drain()

    async def receive(request_id: int) -> dict[str, object]:
        while line := await child.stdout.readline():
            reply = json.loads(line)
            if not isinstance(reply, dict) or reply.get("jsonrpc") != "2.0":
                raise _ProtocolError("Expected a JSON-RPC 2.0 reply from Hillclimb MCP")
            if "id" not in reply and isinstance(reply.get("method"), str):
                continue
            if reply.get("id") != request_id:
                raise _ProtocolError("Unexpected reply ID from Hillclimb MCP")
            return reply
        raise _ProtocolError("Hillclimb MCP closed before replying")

    try:
        async with asyncio.timeout(_TIMEOUT_SECONDS):
            await send("initialize", {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "hillclimb-cli", "version": "1"},
            }, 1)
            hello = (await receive(1)).get("result")
            if (
                not isinstance(hello, dict)
                or hello.get("protocolVersion") != MCP_PROTOCOL_VERSION
                or not isinstance(hello.get("serverInfo"), dict)
            ):
                raise _ProtocolError("Hillclimb MCP initialization failed")
            await send("notifications/initialized", {})
            await send("tools/call", {"name": tool, "arguments": arguments}, 2)
            reply = await receive(2)
            result = reply.get("result")
            if "error" not in reply and (
                not isinstance(result, dict) or not isinstance(result.get("structuredContent"), dict)
            ):
                raise _ProtocolError("Hillclimb MCP returned no structured tool receipt")
            return {
                "protocol_version": hello["protocolVersion"],
                "server_info": hello["serverInfo"],
                "reply": reply,
            }
    finally:
        child.stdin.close()
        try:
            await asyncio.wait_for(child.communicate(), timeout=_SHUTDOWN_TIMEOUT_SECONDS)
        except TimeoutError:
            if child.returncode is None:
                child.kill()
            await child.communicate()


def _reject_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON constant {value}")


def call_stdio_tool(options: argparse.Namespace) -> int:
    """Run a single initialized tool call, emitting the original reply and server identity."""
    if options.mcp_arguments is None:
        raise PreflightError("--call requires --arguments FILE or --arguments -")
    path = options.mcp_arguments
    try:
        if path == "-":
            raw = sys.stdin.buffer.read(_ARGUMENT_BYTES_MAX + 1)
        else:
            with open(path, "rb") as stream:
                raw = stream.read(_ARGUMENT_BYTES_MAX + 1)
        if len(raw) > _ARGUMENT_BYTES_MAX:
            raise ValueError(f"Tool arguments exceed {_ARGUMENT_BYTES_MAX} bytes")
        arguments = json.loads(raw.decode("utf-8"), parse_constant=_reject_constant)
        if not isinstance(arguments, dict):
            raise TypeError("MCP tool arguments must be a JSON object")
    except (OSError, TypeError, ValueError, RecursionError) as error:
        raise PreflightError(f"Cannot read MCP tool arguments: {error}") from error

    command = [sys.executable, "-c", "from hillclimb.cli import main; main()", "mcp"]
    for flag, value in (
        ("--gateway-url", options.gateway_url),
        ("--auth-token-env", options.auth_token_env),
    ):
        if value is not None:
            command.extend((flag, value))
    if options.operator_write:
        command.append("--operator-write")

    launch = options.mcp_call == McpToolName.LAUNCH and options.operator_write
    try:
        receipt = asyncio.run(_call(command, options.mcp_call, arguments))
    except (KeyboardInterrupt, TimeoutError, OSError, ValueError) as error:
        reason = "MCP call interrupted" if isinstance(error, KeyboardInterrupt) else str(error)
        if launch:
            raw_key = arguments.get("idempotency_key")
            key = raw_key if isinstance(raw_key, str) else None
            result = launch_in_doubt(key, reason or "MCP call timed out")
            print(json.dumps(result))
            return IN_DOUBT_EXIT
        if isinstance(error, KeyboardInterrupt):
            raise
        print(json.dumps({"error": {
            "code": _ClientErrorCode.PROTOCOL, "message": reason or "MCP call timed out",
        }}))
        return int(ExitCode.INFRA_UNAVAILABLE)

    print(json.dumps(receipt, ensure_ascii=False))
    reply = receipt["reply"]
    assert isinstance(reply, dict)
    if "error" in reply:
        return int(ExitCode.STOPPED)
    result = reply["result"]
    if result.get("isError") is True:
        if launch and launch_exit_code(result["structuredContent"]) == IN_DOUBT_EXIT:
            return IN_DOUBT_EXIT
        return int(ExitCode.STOPPED)
    return int(ExitCode.COMPLETED)
