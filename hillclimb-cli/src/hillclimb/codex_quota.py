"""Project subscription quota through the documented Codex CLI app-server."""

from __future__ import annotations

import asyncio
import json
import os
import signal
from dataclasses import dataclass
from pathlib import Path

from .subscription import SubscriptionError

__all__ = ["CodexQuota", "CodexQuotaWindow", "read_codex_quota"]


@dataclass(frozen=True, slots=True)
class CodexQuotaWindow:
    name: str
    used_percent: int | float
    resets_at: int | None
    period_minutes: int | None


@dataclass(frozen=True, slots=True)
class CodexQuota:
    plan: str | None
    windows: tuple[CodexQuotaWindow, ...]


def _positive(value: object) -> int | None:
    return value if type(value) is int and value > 0 else None


def _parse_quota(result: dict) -> CodexQuota:
    limit = result.get("rateLimits")
    if not isinstance(limit, dict):
        raise SubscriptionError("invalid_codex_quota_receipt")
    plan = limit.get("planType")
    windows = []
    for name in ("primary", "secondary"):
        entry = limit.get(name)
        if not isinstance(entry, dict):
            continue
        used = entry.get("usedPercent")
        if type(used) not in (int, float) or not 0 <= used <= 100:
            continue
        windows.append(
            CodexQuotaWindow(
                name,
                used,
                _positive(entry.get("resetsAt")),
                _positive(entry.get("windowDurationMins")),
            )
        )
    return CodexQuota(
        plan
        if isinstance(plan, str)
        and plan.isascii()
        and plan.isalnum()
        and len(plan) <= 32
        else None,
        tuple(windows),
    )


async def read_codex_quota(*, project: Path, timeout_seconds: float = 10) -> CodexQuota:
    """Use the local Codex sign-in to fetch usage without starting a model turn."""
    from .inference import _chatgpt_environment

    env = _chatgpt_environment()
    env.pop("OPENAI_BASE_URL", None)
    try:
        process = await asyncio.create_subprocess_exec(
            "codex",
            "-c",
            'forced_login_method="chatgpt"',
            "app-server",
            "--listen",
            "stdio://",
            cwd=project,
            env=env,
            start_new_session=True,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            limit=128 * 1024,
        )
    except OSError as error:
        raise SubscriptionError("codex_quota_unavailable") from error

    async def send(message: dict) -> None:
        assert process.stdin is not None
        process.stdin.write(json.dumps(message).encode() + b"\n")
        await process.stdin.drain()

    async def reply(request_id: int) -> dict:
        assert process.stdout is not None
        while line := await process.stdout.readline():
            message = json.loads(line)
            if not isinstance(message, dict):
                raise SubscriptionError("invalid_codex_quota_receipt")
            if message.get("id") == request_id:
                result = message.get("result")
                if not isinstance(result, dict):
                    raise SubscriptionError("codex_quota_unavailable")
                return result
        raise SubscriptionError("codex_quota_unavailable")

    try:
        async with asyncio.timeout(timeout_seconds):
            await send(
                {
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "clientInfo": {
                            "name": "hillclimb",
                            "title": "Hillclimb",
                            "version": "0.3.0",
                        },
                    },
                }
            )
            await reply(1)
            await send({"method": "initialized"})
            await send({"id": 2, "method": "account/rateLimits/read"})
            return _parse_quota(await reply(2))
    except (BrokenPipeError, ConnectionResetError, TimeoutError):
        raise SubscriptionError("codex_quota_unavailable") from None
    except (UnicodeError, ValueError):
        raise SubscriptionError("invalid_codex_quota_receipt") from None
    finally:
        if process.returncode is None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                # The CLI exited before shutdown.
                pass
        await process.wait()
