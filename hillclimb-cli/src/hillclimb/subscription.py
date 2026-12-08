"""One bounded, text-only role turn through the signed-in Codex executable."""

from __future__ import annotations

import tomllib

import asyncio
import json
import os
import signal
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory

from .client import HillclimbError

MAX_OUTPUT_SCHEMA_BYTES = 64 * 1024
_MAX_INPUT = 256 * 1024
_MAX_OUTPUT = 2 * 1024 * 1024


class SubscriptionError(HillclimbError):
    """A typed subscription-turn failure; `provider` names the route that raised it."""

    def __init__(
        self, code: str, *, resets_at: int | None = None, provider: str | None = None,
        detail: str | None = None,
    ) -> None:
        self.code = code
        self.resets_at = resets_at
        self.provider = provider
        self.detail = detail
        super().__init__(code)

    @property
    def message(self) -> str:
        return self.code if self.detail is None else f"{self.code}: {self.detail}"

    @property
    def exit_code(self) -> int:
        from .subscription_errors import subscription_exit_code

        return subscription_exit_code(self.code)

    @property
    def next_action(self) -> str:
        from .subscription_errors import subscription_next_action

        return subscription_next_action(self.code, self.provider)


def _usage(event: dict) -> dict:
    raw = event.get("usage")
    fields = ("input_tokens", "cached_input_tokens", "output_tokens")
    counts = {}
    for field in fields:
        value = raw.get(field) if isinstance(raw, dict) else None
        counts[field] = value if type(value) is int and value >= 0 else None
    return counts


def encode_output_schema(schema: Mapping[str, object]) -> bytes:
    """Encode the object schema passed to Codex's structured output option."""
    if not isinstance(schema, Mapping) or schema.get("type") != "object":
        raise SubscriptionError("invalid_subscription_output_schema")
    try:
        encoded = json.dumps(dict(schema), allow_nan=False).encode()
    except (TypeError, ValueError, RecursionError) as error:
        raise SubscriptionError("invalid_subscription_output_schema") from error
    if len(encoded) > MAX_OUTPUT_SCHEMA_BYTES:
        raise SubscriptionError("subscription_output_schema_too_large")
    return encoded


async def respond(
    prompt: str, *, model: str, timeout_seconds: float, work_dir: Path,
    provider: str = "chatgpt-subscription",
    output_schema: Mapping[str, object] | None = None,
) -> dict:
    """Run one subscription turn; every `SubscriptionError` leaves tagged with its provider."""
    try:
        return await _respond(prompt, model=model, timeout_seconds=timeout_seconds,
                              work_dir=work_dir, provider=provider, output_schema=output_schema)
    except SubscriptionError as error:
        if error.provider is None:
            error.provider = provider
        raise


async def _respond(
    prompt: str, *, model: str, timeout_seconds: float, work_dir: Path,
    provider: str, output_schema: Mapping[str, object] | None,
) -> dict:
    from .inference import _chatgpt_environment, _codex_subscription_status

    data = prompt.encode()
    if not data or len(data) > _MAX_INPUT or not model.strip() or not 0 < timeout_seconds <= 3600:
        raise SubscriptionError("invalid_subscription_request")
    if output_schema is not None and provider != "chatgpt-subscription":
        raise SubscriptionError("subscription_output_schema_unsupported")
    schema_bytes = encode_output_schema(output_schema) if output_schema is not None else None
    if provider in ("claude-subscription", "gemini-subscription"):
        from . import subscription_vendors
        from .subscription_options import read_subscription_options

        try:
            options = read_subscription_options(work_dir)
        except (ValueError, tomllib.TOMLDecodeError) as error:
            # A malformed or retired `.hillclimb/providers.toml` key is a typed config refusal.
            raise SubscriptionError(
                "provider_config_invalid", detail=f"{work_dir / '.hillclimb' / 'providers.toml'} is invalid: {error}"
            ) from error
        return await subscription_vendors.respond(
            provider, model=model, data=data, timeout=timeout_seconds, work_dir=work_dir,
            options=options,
        )
    if provider != "chatgpt-subscription":
        raise SubscriptionError("invalid_subscription_provider")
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
            "--model", model, "--json",
        ]
        if schema_bytes is not None:
            schema_path = Path(scratch) / "output-schema.json"
            try:
                schema_path.write_bytes(schema_bytes)
            except OSError as error:
                raise SubscriptionError("subscription_output_schema_unavailable") from error
            command.extend(("--output-schema", str(schema_path)))
        command.append("-")
        try:
            process = await asyncio.create_subprocess_exec(
                *command, cwd=scratch, env=env, stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
                limit=_MAX_OUTPUT, start_new_session=True,
            )
        except FileNotFoundError as error:
            raise SubscriptionError("not_installed") from error
        except OSError as error:
            raise SubscriptionError("subscription_cli_start_failed") from error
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
                        # Codex CLIs before 0.174 send only the message ("You've hit your usage limit ...").
                        if code == "usage_limit_reached" or "usage limit" in message:
                            reset = error.get("resets_at")
                            raise SubscriptionError(
                                "provider_quota_exhausted",
                                resets_at=reset if type(reset) is int and reset >= 0 else None,
                            )
                        raise SubscriptionError("subscription_turn_failed")
                if await process.wait() or not isinstance(text, str) or usage is None:
                    raise SubscriptionError("subscription_turn_incomplete")
                if schema_bytes is not None:
                    try:
                        decoded = json.loads(text)
                    except ValueError as error:
                        raise SubscriptionError("invalid_subscription_structured_output") from error
                    if not isinstance(decoded, dict):
                        raise SubscriptionError("invalid_subscription_structured_output")
                return {
                    "schema_version": "hillclimb.subscription-turn.v1", "provider": "chatgpt-subscription",
                    "model": model, "text": text, "charge_micros": 0, "usage": usage,
                }
        except TimeoutError as error:
            raise SubscriptionError("subscription_deadline_exceeded") from error
        except (ValueError, UnicodeError):
            raise SubscriptionError("invalid_subscription_event") from None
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
