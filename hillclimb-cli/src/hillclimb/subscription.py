"""One bounded, text-only role turn through the signed-in Codex executable."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import signal
from tempfile import TemporaryDirectory

from .client import HillclimbError

_MAX_INPUT = 256 * 1024
_MAX_OUTPUT = 2 * 1024 * 1024


class SubscriptionError(HillclimbError):
    def __init__(self, code: str, *, resets_at: int | None = None) -> None:
        self.code = code
        self.resets_at = resets_at
        super().__init__(code)


def _usage(event: dict) -> dict:
    raw = event.get("usage")
    fields = ("input_tokens", "cached_input_tokens", "output_tokens")
    counts = {}
    for field in fields:
        value = raw.get(field) if isinstance(raw, dict) else None
        counts[field] = value if type(value) is int and value >= 0 else None
    return counts


async def respond(prompt: str, *, model: str, timeout_seconds: float, work_dir: Path) -> dict:
    from .inference import _chatgpt_environment, _codex_subscription_status

    data = prompt.encode()
    if not data or len(data) > _MAX_INPUT or not model.strip() or not 0 < timeout_seconds <= 3600:
        raise SubscriptionError("invalid_subscription_request")
    state, signed_in, _ = await asyncio.to_thread(_codex_subscription_status)
    if not signed_in:
        raise SubscriptionError(state)
    env = _chatgpt_environment()
    for key in ("OPENAI_BASE_URL", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID"):
        env.pop(key, None)
    with TemporaryDirectory(dir=work_dir, prefix="hillclimb-role-") as scratch:
        command = [
            "codex", "exec", "--ignore-user-config", "--ephemeral", "--skip-git-repo-check",
            "--disable", "shell_tool", "--disable", "unified_exec", "--sandbox", "read-only",
            "-c", 'forced_login_method="chatgpt"', "-c", 'web_search="disabled"',
            "--model", model, "--json", "-",
        ]
        process = await asyncio.create_subprocess_exec(
            *command, cwd=scratch, env=env, stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
            limit=_MAX_OUTPUT, start_new_session=True,
        )
        try:
            async with asyncio.timeout(timeout_seconds):
                assert process.stdin is not None and process.stdout is not None
                process.stdin.write(data)
                await process.stdin.drain()
                process.stdin.close()
                text, usage = None, None
                size = 0
                async for line in process.stdout:
                    size += len(line)
                    if size > _MAX_OUTPUT:
                        raise SubscriptionError("subscription_output_too_large")
                    event = json.loads(line)
                    if not isinstance(event, dict):
                        raise SubscriptionError("invalid_subscription_event")
                    kind = event.get("type")
                    if kind == "item.completed":
                        item = event.get("item")
                        if isinstance(item, dict) and item.get("type") == "agent_message":
                            text = item.get("text")
                    elif kind == "turn.completed":
                        usage = _usage(event)
                    elif kind == "turn.failed":
                        error = event.get("error")
                        code = error.get("code") if isinstance(error, dict) else None
                        message = str(error.get("message", "")).casefold() if isinstance(error, dict) else ""
                        if code in {"unauthorized", "invalid_grant", "token_expired"} or "401 unauthorized" in message:
                            raise SubscriptionError("subscription_not_signed_in")
                        if code == "usage_limit_reached":
                            reset = error.get("resets_at")
                            raise SubscriptionError(
                                "provider_quota_exhausted",
                                resets_at=reset if type(reset) is int and reset >= 0 else None,
                            )
                        raise SubscriptionError("subscription_turn_failed")
                if await process.wait() or not isinstance(text, str) or usage is None:
                    raise SubscriptionError("subscription_turn_incomplete")
                return {
                    "schema_version": "hillclimb.subscription-turn.v1", "provider": "chatgpt-subscription",
                    "model": model, "text": text, "charge_micros": 0, "usage": usage,
                }
        except TimeoutError as error:
            raise SubscriptionError("subscription_deadline_exceeded") from error
        except (ValueError, UnicodeError) as error:
            raise SubscriptionError("invalid_subscription_event") from error
        finally:
            if process.returncode is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except PermissionError:
                    try:
                        process.kill()
                    except ProcessLookupError:
                        pass
                except ProcessLookupError:
                    pass
                await process.communicate()
