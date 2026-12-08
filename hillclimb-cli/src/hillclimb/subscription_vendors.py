"""Bounded Claude and Gemini text turns through vendor-owned sign-in.

Gemini runs only through the signed-in Antigravity CLI (`agy`) subscription.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil  # noqa: F401  (tests/test_provider_fleet.py patches subscription_vendors.shutil)
import signal
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from .agy_usage import AgyState, AgyStatus, SignIn, agy_path, read_agy_status
from .subscription_options import SubscriptionOptions

__all__ = ["AgyStatus", "agy_status", "claude_status", "gemini_status", "respond"]

_MAX_OUTPUT_BYTES = 2 * 1024 * 1024
_CLAUDE_PLANS = frozenset({"pro", "max", "ultra", "team", "enterprise"})
_CLAUDE_ENV_BLOCK = {
    "ANTHROPIC_AUTH_TOKEN",
    "CLAUDE_CODE_OAUTH_TOKEN",
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_USE_FOUNDRY",
    "CLAUDE_CODE_USE_GATEWAY",
}
_GEMINI_ENV_BLOCK = {
    "GOOGLE_API_KEY",
    "GOOGLE_CLOUD_PROJECT",
    "GOOGLE_CLOUD_PROJECT_ID",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "GOOGLE_GEMINI_BASE_URL",
    "GOOGLE_GENAI_USE_VERTEXAI",
    "GEMINI_API_KEY",
    "GEMINI_CLI_USE_CLOUD_AI",
    "GEMINI_CLI_SYSTEM_SETTINGS_PATH",
    "GEMINI_CLI_SYSTEM_DEFAULTS_PATH",
}


def _subscription_environment() -> dict[str, str]:
    from .inference import _chatgpt_environment

    return {
        name: value
        for name, value in _chatgpt_environment().items()
        if name not in _CLAUDE_ENV_BLOCK | _GEMINI_ENV_BLOCK
        and not name.startswith(("ANTHROPIC_", "CLAUDE_CODE_API_"))
    }


def claude_status(
    options: SubscriptionOptions,
) -> tuple[str, bool | None, bool | None, str | None]:
    if not options.claude_commercial_terms_accepted:
        return "delegated_subscription_restricted", None, False, None
    try:
        result = subprocess.run(
            ["claude", "auth", "status"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=5,
            env=_subscription_environment(),
            check=False,
        )
    except FileNotFoundError:
        return "not_installed", False, False, None
    except (OSError, subprocess.SubprocessError):
        return "unavailable", None, None, None
    try:
        payload = json.loads(result.stdout)
        if not isinstance(payload, dict):
            return "unavailable", None, None, None
    except (UnicodeError, ValueError):
        return "unavailable", None, None, None
    signed_in = payload.get("loggedIn")
    method = payload.get("authMethod")
    if result.returncode == 1 and signed_in is False:
        return "subscription_not_signed_in", False, False, None
    if result.returncode != 0 or signed_in is not True:
        return "unavailable", None, None, None
    if method != "claude.ai":
        return "subscription_not_signed_in", False, False, None
    plan = payload.get("subscriptionType")
    if not isinstance(plan, str) or plan.casefold() not in _CLAUDE_PLANS:
        return "subscription_plan_ineligible", True, False, None
    return "signed_in_unprobed", True, None, plan.casefold()


def _agy_path(env: dict[str, str]) -> str | None:
    return agy_path(env)


def agy_status(env: dict[str, str] | None = None) -> AgyStatus:
    """`read_agy_status` in the subscription-scrubbed environment by default."""
    return read_agy_status(_subscription_environment() if env is None else env)


def gemini_status(
    options: SubscriptionOptions | None = None,
) -> tuple[str, bool | None, bool | None, str | None]:
    """Status of the `gemini-subscription` route: the signed-in `agy` subscription."""
    status = agy_status()
    signed_in = status.sign_in is SignIn.SIGNED_IN
    return status.state.value, status.sign_in.to_wire(), status.readiness.to_wire(), "agy" if signed_in else None


async def _run(
    command: list[str],
    *,
    data: bytes,
    work_dir: Path,
    env: dict[str, str],
    timeout: float,
) -> tuple[int, bytes]:
    from .subscription import SubscriptionError

    try:
        process = await asyncio.create_subprocess_exec(
            *command,
            cwd=work_dir,
            env=env,
            start_new_session=True,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
    except FileNotFoundError as error:
        raise SubscriptionError("not_installed") from error
    except OSError as error:
        raise SubscriptionError("subscription_cli_start_failed") from error

    async def send_input() -> None:
        assert process.stdin is not None
        process.stdin.write(data)
        try:
            await process.stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            # Preserve the structured refusal emitted by a CLI that closes stdin early.
            return
        finally:
            process.stdin.close()

    send = asyncio.create_task(send_input())
    try:
        async with asyncio.timeout(timeout):
            assert process.stdout is not None
            output = bytearray()
            while chunk := await process.stdout.read(65_536):
                output.extend(chunk)
                if len(output) > _MAX_OUTPUT_BYTES:
                    raise SubscriptionError("subscription_output_too_large")
            await send
            code = await process.wait()
            return code, bytes(output)
    except TimeoutError as error:
        raise SubscriptionError("subscription_deadline_exceeded") from error
    finally:
        if process.returncode is None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                # The vendor process exited between the return-code check and signal.
                pass
            await process.wait()
        if not send.done():
            send.cancel()
            await asyncio.gather(send, return_exceptions=True)


def _token_count(usage: dict[str, Any], key: str) -> int | None:
    value = usage.get(key)
    return value if type(value) is int and value >= 0 else None


def _json_object(output: bytes) -> dict[str, Any]:
    from .subscription import SubscriptionError

    try:
        payload = json.loads(output)
    except (UnicodeError, ValueError):
        raise SubscriptionError("invalid_subscription_event") from None
    if not isinstance(payload, dict):
        raise SubscriptionError("invalid_subscription_event")
    return payload


def _agy_result(output: bytes) -> dict[str, Any] | None:
    """The `result` payload of the final `{"event":"result"}` NDJSON line, if any."""
    from .subscription import SubscriptionError

    result = None
    for line in output.splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except (UnicodeError, ValueError):
            raise SubscriptionError("invalid_subscription_event") from None
        if isinstance(event, dict) and event.get("event") == "result":
            if not isinstance(event.get("result"), dict):
                raise SubscriptionError("invalid_subscription_event")
            result = event["result"]
    return result


# Unobserved live (Dec 7): the `agy usage` 0% gate is the verified quota check.
_AGY_QUOTA_MARKERS = ("resource_exhausted", "quota exhausted", "quota exceeded")
# Leave agy room to emit its own result event before the outer deadline kills it.
_AGY_DEADLINE_MARGIN_SECONDS = 5


async def _claude_turn(
    *, model: str, data: bytes, deadline: float, work_dir: Path, options: SubscriptionOptions
) -> tuple[str | None, dict[str, int | None]]:
    from .subscription import SubscriptionError

    loop = asyncio.get_running_loop()
    try:
        async with asyncio.timeout(deadline - loop.time()):
            state, signed_in, _, _ = await asyncio.to_thread(claude_status, options)
    except TimeoutError as error:
        raise SubscriptionError("subscription_deadline_exceeded") from error
    if not signed_in or state != "signed_in_unprobed":
        raise SubscriptionError(state)
    command = [
        "claude",
        "-p",
        "--safe-mode",
        "--tools",
        "",
        "--strict-mcp-config",
        "--mcp-config",
        '{"mcpServers":{}}',
        "--disallowedTools",
        "mcp__*",
        "--no-chrome",
        "--no-session-persistence",
        "--model",
        model,
        "--output-format",
        "json",
    ]
    with TemporaryDirectory(dir=work_dir, prefix="hillclimb-role-") as scratch:
        code, output = await _run(
            command,
            data=data,
            work_dir=Path(scratch),
            env=_subscription_environment(),
            timeout=deadline - loop.time(),
        )
    payload = _json_object(output)
    text = payload.get("result")
    if code or payload.get("is_error") is not False:
        if isinstance(text, str) and text.casefold().startswith("you've hit your limit"):
            raise SubscriptionError("provider_quota_exhausted")
        raise SubscriptionError("subscription_turn_failed")
    usage = payload.get("usage")
    usage = usage if isinstance(usage, dict) else {}
    return text, {
        "input_tokens": _token_count(usage, "input_tokens"),
        "output_tokens": _token_count(usage, "output_tokens"),
        "cached_input_tokens": _token_count(usage, "cache_read_input_tokens"),
    }


_AGY_LEAD = "Respond directly to the request below.\n\n"


async def _agy_turn(
    *, model: str, data: bytes, deadline: float, work_dir: Path
) -> tuple[str | None, dict[str, int | None]]:
    from .subscription import SubscriptionError

    if not model.startswith("gemini-"):
        # Owner ruling (Dec 7): only Gemini models ride the agy subscription.
        raise SubscriptionError("provider_model_not_allowed")
    env = _subscription_environment()
    loop = asyncio.get_running_loop()
    try:
        async with asyncio.timeout(deadline - loop.time()):
            status = await asyncio.to_thread(agy_status, env)
    except TimeoutError as error:
        raise SubscriptionError("subscription_deadline_exceeded") from error
    if status.state is not AgyState.SIGNED_IN:
        raise SubscriptionError(status.state.value, resets_at=status.quota_resets_at, detail=status.detail)
    binary = _agy_path(env)
    if binary is None:
        raise SubscriptionError("not_installed")
    try:
        prompt = data.decode()
    except UnicodeError:
        raise SubscriptionError("invalid_subscription_request") from None
    print_timeout = int(deadline - loop.time() - _AGY_DEADLINE_MARGIN_SECONDS)
    if print_timeout < 1:
        raise SubscriptionError("subscription_deadline_exceeded")
    command = [
        binary,
        "--input-format",
        "stream-json",
        "--output-format",
        "stream-json",
        "--sandbox",
        "--mode",
        "plan",
        # Not `--disable-slash-commands`: agy 1.5.25 ignores `--mode plan` when it is set,
        # and plan mode (no edits or commands) is the stronger guard for a text turn.
        "--model",
        model,
        "--print-timeout",
        f"{print_timeout}s",
        # An empty value: a bare `--print` would consume the next argument.
        "--print=",
    ]
    # A fixed lead line: agy expands a message that starts with `/` as a slash command,
    # and slash expansion stays on so plan mode applies (see the flags above).
    message = {"event": "user", "message": {"role": "user", "content": _AGY_LEAD + prompt}}
    with TemporaryDirectory(dir=work_dir, prefix="hillclimb-role-") as scratch:
        code, output = await _run(
            command,
            data=json.dumps(message).encode() + b"\n",
            work_dir=Path(scratch),
            env=env,
            timeout=deadline - loop.time(),
        )
    result = _agy_result(output)
    if result is None:
        raise SubscriptionError("subscription_turn_failed" if code else "subscription_turn_incomplete")
    if code or result.get("status") != "SUCCESS":
        error = result.get("error")
        if isinstance(error, str) and any(
            marker in error.casefold() for marker in _AGY_QUOTA_MARKERS
        ):
            raise SubscriptionError("provider_quota_exhausted")
        raise SubscriptionError("subscription_turn_failed")
    usage = result.get("usage")
    usage = usage if isinstance(usage, dict) else {}
    # agy's `output_tokens` already includes `thinking_tokens` (observed Dec 7:
    # total_tokens == input_tokens + output_tokens), so thinking is not added again.
    return result.get("response"), {
        "input_tokens": _token_count(usage, "input_tokens"),
        "output_tokens": _token_count(usage, "output_tokens"),
        "cached_input_tokens": _token_count(usage, "cache_read_tokens"),
    }


async def respond(
    provider: str,
    *,
    model: str,
    data: bytes,
    timeout: float,
    work_dir: Path,
    options: SubscriptionOptions,
) -> dict[str, Any]:
    from .subscription import SubscriptionError

    deadline = asyncio.get_running_loop().time() + timeout
    if provider == "claude-subscription":
        text, usage = await _claude_turn(
            model=model, data=data, deadline=deadline, work_dir=work_dir, options=options
        )
    elif provider == "gemini-subscription":
        text, usage = await _agy_turn(
            model=model, data=data, deadline=deadline, work_dir=work_dir
        )
    else:
        raise SubscriptionError("invalid_subscription_provider")
    if not isinstance(text, str) or not text:
        raise SubscriptionError("subscription_turn_incomplete")
    return {
        "schema_version": "hillclimb.subscription-turn.v1",
        "provider": provider,
        "model": model,
        "text": text,
        # Subscription quota, not dollars: spend is recorded against the plan's windows.
        "charge_micros": None,
        "usage": usage,
    }
