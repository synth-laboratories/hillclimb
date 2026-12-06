"""Inference settings for isolated Harbor agent turns."""

from __future__ import annotations

import json
import os
import shlex
from collections.abc import Mapping
from typing import Any

from ... import provider_auth

__all__ = [
    "codex_auth_bytes",
    "codex_catalog_rejected",
    "is_chatgpt_model",
    "morph_codex_config",
    "pi_message_usage",
    "reflection_models_json",
    "reflection_script",
]

_REFLECTION_MODEL = "Beam-1.0-501B-A23B"


def is_chatgpt_model(model: str) -> bool:
    name = model.lower()
    return name.startswith(("codex/", "chatgpt/")) or (
        "/" not in name and name.startswith(("gpt-", "o3", "o4"))
    )


def codex_auth_bytes(model: str) -> bytes:
    path = provider_auth.codex_auth_path()
    if provider_auth.resolve_codex_oauth(path) is None:
        raise RuntimeError(f"ChatGPT OAuth login is required for model {model!r}")
    # The provider validator rejects non-private auth files and API-key-only logins.
    return path.read_bytes()


def codex_catalog_rejected(log_text: str) -> bool:
    """Recognize the permanent model-catalog rejection emitted by Codex JSON mode."""
    for line in log_text.splitlines():
        if "model_not_in_accessible_catalog" not in line:
            continue
        try:
            event = json.loads(line)
            if not isinstance(event, dict) or event.get("type") != "error":
                continue
            response = event
            if not isinstance(event.get("error"), dict):
                response = json.loads(event.get("message", ""))
        except (TypeError, ValueError):
            continue
        error = response.get("error") if isinstance(response, dict) else None
        if (
            isinstance(error, dict)
            and error.get("code") == "model_not_found"
            and error.get("subreason") == "model_not_in_accessible_catalog"
        ):
            return True
    return False


def morph_codex_config(text: str) -> str:
    from ..pricing import MORPH_BASE_URL
    from ..shoal import _strip_conflicting_top_level_keys

    base_url = os.environ.get("MORPH_BASE_URL", "").strip() or MORPH_BASE_URL
    if "[model_providers.morph]" not in text:
        text += (
            "\n[model_providers.morph]\n"
            'name = "Morph"\n'
            f"base_url = {json.dumps(base_url)}\n"
            'env_key = "MORPH_API_KEY"\n'
            'wire_api = "responses"\n'
        )
    return (
        'model_provider = "morph"\n\n' + _strip_conflicting_top_level_keys(text) + "\n"
    )


def reflection_models_json(model: str) -> tuple[str, bytes]:
    wire_model = model.split("/", 1)[1]
    if wire_model.lower() in {"beam", "beam1.0", "beam-1.0", "beam-501b-a23b"}:
        wire_model = _REFLECTION_MODEL
    base_url = os.environ.get("REFLECTION_BASE_URL", "").strip()
    provider: dict[str, Any] = {
        "baseUrl": base_url or provider_auth.PROVIDERS["reflection"].default_base_url,
        "api": "openai-completions",
        "apiKey": "$REFLECTION_API_KEY",
        "headers": {"Reflection-Missing-Reasoning-Strategy": "auto"},
        "models": [
            {
                "id": wire_model,
                "reasoning": True,
                "contextWindow": 1048576,
                "maxTokens": 131072,
                "thinkingLevelMap": {
                    "off": None,
                    "minimal": None,
                    "xhigh": "xhigh",
                    "max": "max",
                },
            }
        ],
    }
    configuration = {"providers": {"reflection": provider}}
    return wire_model, json.dumps(configuration).encode("utf-8")


def reflection_script(
    *,
    model: str,
    effort: str,
    timeout: int,
    instruction: str,
    home: str,
    logs: str,
    process_wait: str = "",
) -> str:
    model_arg = shlex.quote(f"reflection/{model}")
    effort_arg = shlex.quote("low" if effort in {"none", "minimal"} else effort)
    background = " &" if process_wait else ""
    return (
        f"export PI_CODING_AGENT_DIR={shlex.quote(home)}\n"
        f"if command -v pi >/dev/null; then\n"
        f"  timeout --signal=TERM --kill-after=15 {timeout} "
        f"pi --mode json --no-session --model {model_arg} --thinking {effort_arg} "
        f'"$(cat {shlex.quote(instruction)})" < /dev/null > {shlex.quote(logs)}/codex.txt 2>&1{background}\n'
        + process_wait
        + "  AGENT_RC=$?\n"
        "else\n"
        f"  echo 'Reflection requires the Pi coding agent in the sandbox image' > {shlex.quote(logs)}/codex.txt\n"
        "  AGENT_RC=127\n"
        "fi\n"
        f'echo "$AGENT_RC" > {shlex.quote(logs)}/exit_code.txt\n'
    )


def pi_message_usage(event: Mapping[str, Any]) -> tuple[int, int, int] | None:
    """Read measured input, cached input, and output for one Pi assistant message."""
    if event.get("type") != "message_end":
        return None
    message = event.get("message")
    if not isinstance(message, Mapping) or message.get("role") != "assistant":
        return None
    usage = message.get("usage")
    if not isinstance(usage, Mapping):
        return None
    fields = ("input", "cacheRead", "cacheWrite", "output")
    if not all(type(usage.get(field)) is int and usage[field] >= 0 for field in fields):
        return None
    return (
        usage["input"] + usage["cacheRead"] + usage["cacheWrite"],
        usage["cacheRead"],
        usage["output"],
    )
