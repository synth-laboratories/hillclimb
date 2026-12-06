"""Model routing, allowlist validation, and fail-closed spend estimation for Autoresearch & Swarms.

Supports multi-provider inference (Morph, ChatGPT Codex OAuth, OpenRouter, Anthropic, Gemini,
Groq, Fireworks, Together, xAI, local OpenAI-compatible). Never uses `OPENAI_API_KEY`,
`gpt-6.1-sol`, or `gpt-6.2-sol`, and never fabricates fallback prices for unpriced models or
unknown sandbox providers.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Mapping, Optional

from .shoal import (
    SHOAL_BASE_URL,
    SHOAL_MODELS,
    apply_shoal_dispatch_env,
    build_shoal_model_catalog,
    build_shoal_model_catalog_json,
    inject_shoal_codex_config,
    is_shoal_model,
    normalize_shoal_model,
    resolve_shoal_api_key,
    resolve_shoal_base_url,
    resolve_shoal_session_id,
    shoal_allowed_host,
    strip_shoal_provider,
)

__all__ = [
    "DEFAULT_AUTORESEARCH_MODEL",
    "DEFAULT_MODEL_POOL",
    "DEFAULT_REASONING_EFFORT",
    "FORBIDDEN_MODELS",
    "MORPH_BASE_URL",
    "RATE_CARD_VERSION",
    "SHOAL_BASE_URL",
    "SHOAL_MODELS",
    "apply_shoal_dispatch_env",
    "build_shoal_model_catalog",
    "build_shoal_model_catalog_json",
    "estimate_agent_cost_usd",
    "estimate_harbor_agent_cost_usd",
    "estimate_harbor_sandbox_cost_usd",
    "estimate_sandbox_cost_usd",
    "inject_shoal_codex_config",
    "is_morph_model",
    "is_shoal_model",
    "normalize_shoal_model",
    "resolve_sandbox_provider_env",
    "resolve_shoal_api_key",
    "resolve_shoal_base_url",
    "resolve_shoal_session_id",
    "shoal_allowed_host",
    "strip_morph_provider",
    "strip_shoal_provider",
    "validate_allowed_model",
]

RATE_CARD_VERSION = "2026-12-01.v1"

DEFAULT_AUTORESEARCH_MODEL = "morph/morph-dsv41flash"
DEFAULT_MODEL_POOL: tuple[str, ...] = (
    "morph/morph-dsv41flash",
    "morph/morph-kimik31",
    "morph/morph-glm53-744b",
)
DEFAULT_REASONING_EFFORT = "medium"
MORPH_BASE_URL = "https://api.morphllm.com/v1"
FORBIDDEN_MODELS: tuple[str, ...] = ("gpt-6.1-sol", "gpt-6.2-sol")

# Authoritative per-1M-token USD pricing table matching `hillclimb-proxy/src/rates.rs`:
# (input_usd, cache_read_usd, cache_write_usd, output_usd), ordered most-specific prefix first.
_MODEL_PRICING_PER_1M: tuple[tuple[str, tuple[float, float, float, float]], ...] = (
    # Synth Shoal v2 models (`https://shoal.usesynth.ai/v1/models` tariffs)
    ("inkling-2-mini-dedicated", (0.15, 0.015, 0.15, 0.60)),
    ("inkling-2-mini", (0.10, 0.01, 0.10, 0.40)),
    # Morph OSS subscription models
    # Reflection API beta models have an explicit zero-dollar rate.
    ("beam-1.0-501b-a23b", (0.0, 0.0, 0.0, 0.0)),
    ("beam-501b-a23b", (0.0, 0.0, 0.0, 0.0)),
    ("beam-1.0", (0.0, 0.0, 0.0, 0.0)),
    ("morph-dsv41flash", (0.12, 0.008, 0.12, 0.80)),
    ("morph-dsv4flash", (0.12, 0.008, 0.12, 0.80)),
    ("dsv41flash", (0.12, 0.008, 0.12, 0.80)),
    ("dsv4flash", (0.12, 0.008, 0.12, 0.80)),
    ("morph-kimik31", (0.60, 0.15, 0.60, 2.50)),
    ("morph-kimik3", (0.60, 0.15, 0.60, 2.50)),
    ("kimik31", (0.60, 0.15, 0.60, 2.50)),
    ("kimik3", (0.60, 0.15, 0.60, 2.50)),
    ("morph-glm53-744b", (0.50, 0.125, 0.50, 2.00)),
    ("morph-glm53", (0.50, 0.125, 0.50, 2.00)),
    ("morph-glm52", (0.50, 0.125, 0.50, 2.00)),
    ("glm53-744b", (0.50, 0.125, 0.50, 2.00)),
    ("glm53", (0.50, 0.125, 0.50, 2.00)),
    ("glm52", (0.50, 0.125, 0.50, 2.00)),
    # Anthropic Claude
    ("claude-opus-4", (15.00, 1.50, 18.75, 75.00)),
    ("claude-sonnet-4", (3.00, 0.30, 3.75, 15.00)),
    ("claude-3-7-sonnet", (3.00, 0.30, 3.75, 15.00)),
    ("claude-3-5-sonnet", (3.00, 0.30, 3.75, 15.00)),
    ("claude-haiku-4", (0.80, 0.08, 1.00, 4.00)),
    ("claude-3-5-haiku", (0.80, 0.08, 1.00, 4.00)),
    ("claude-3-haiku", (0.25, 0.025, 0.30, 1.25)),
    # Google Gemini
    ("gemini-2.5-pro", (1.25, 0.3125, 1.25, 10.00)),
    ("gemini-2.5-flash-lite", (0.10, 0.025, 0.10, 0.40)),
    ("gemini-2.5-flash", (0.30, 0.075, 0.30, 2.50)),
    ("gemini-2.0-flash-lite", (0.075, 0.019, 0.075, 0.30)),
    ("gemini-2.0-flash", (0.10, 0.025, 0.10, 0.40)),
    # OpenAI (excluding forbidden Sol models)
    ("gpt-6.1-terra", (1.25, 0.3125, 1.25, 5.00)),
    # OpenAI list price; see hillclimb-proxy/src/rates.rs.
    ("gpt-6-luna", (0.10, 0.01, 0.125, 0.50)),
    ("gpt-5-nano", (0.05, 0.005, 0.05, 0.40)),
    ("gpt-5-mini", (0.25, 0.025, 0.25, 2.00)),
    ("gpt-5", (1.25, 0.125, 1.25, 10.00)),
    ("gpt-4.1-nano", (0.10, 0.025, 0.10, 0.40)),
    ("gpt-4.1-mini", (0.40, 0.10, 0.40, 1.60)),
    ("gpt-4.1", (2.00, 0.50, 2.00, 8.00)),
    ("gpt-4o-mini", (0.15, 0.075, 0.15, 0.60)),
    ("gpt-4o", (2.50, 1.25, 2.50, 10.00)),
    ("o4-mini", (1.10, 0.275, 1.10, 4.40)),
    ("o3-mini", (1.10, 0.275, 1.10, 4.40)),
    ("o3", (2.00, 0.50, 2.00, 8.00)),
    # Groq
    ("llama-3.3-70b-versatile", (0.59, 0.59, 0.59, 0.79)),
    ("llama-3.1-8b-instant", (0.05, 0.05, 0.05, 0.08)),
    ("qwen3-32b", (0.29, 0.29, 0.29, 0.59)),
    ("qwen-qwq-32b", (0.29, 0.29, 0.29, 0.59)),
    # Fireworks / Together / DeepSeek / OpenRouter OSS
    ("deepseek-r1", (0.55, 0.14, 0.55, 2.19)),
    ("deepseek-reasoner", (0.55, 0.14, 0.55, 2.19)),
    ("deepseek-v3", (0.27, 0.07, 0.27, 1.10)),
    ("deepseek-chat", (0.27, 0.07, 0.27, 1.10)),
    ("llama-v3p3-70b-instruct", (0.90, 0.90, 0.90, 0.90)),
    ("meta-llama-3.3-70b-instruct", (0.90, 0.90, 0.90, 0.90)),
    ("qwen3-235b", (0.90, 0.90, 0.90, 0.90)),
    ("qwen2.5-72b", (0.90, 0.90, 0.90, 0.90)),
    # xAI Grok
    ("grok-4", (3.00, 0.75, 3.00, 15.00)),
    ("grok-3-mini", (0.30, 0.075, 0.30, 0.50)),
    ("grok-3", (3.00, 0.75, 3.00, 15.00)),
)

_PROVIDER_PREFIXES: tuple[str, ...] = (
    "accounts/fireworks/models/",
    "openrouter/",
    "anthropic/",
    "fireworks/",
    "together/",
    "deepseek/",
    "meta-llama/",
    "models/",
    "gemini/",
    "google/",
    "openai/",
    "morph/",
    "codex/",
    "chatgpt/",
    "reflection/",
    "synth/",
    "shoal/",
    "groq/",
    "qwen/",
    "xai/",
    "x-ai/",
)

# Approximate per-second rates: (usd_per_vcpu_sec, usd_per_gib_sec).
_SANDBOX_RATES_PER_SEC: Mapping[str, tuple[float, float]] = {
    "modal": (0.0000131, 0.00000222),
    "daytona": (0.0000140, 0.00000250),
    "e2b": (0.0000140, 0.00000450),
    "boat": (0.0000025, 0.00000000),
    "docker": (0.0, 0.0),
}


def is_morph_model(model: str) -> bool:
    """Return True only when `model` explicitly routes through the Morph OSS router."""
    low = (model or "").strip().lower()
    return low.startswith(("morph/", "morph-"))


def strip_morph_provider(model: str) -> str:
    """Strip any leading `morph/` provider prefix for Morph HTTP requests."""
    text = (model or "").strip()
    if text.lower().startswith("morph/"):
        return text[6:]
    return text


def validate_allowed_model(model: str) -> str:
    """Fail closed if a forbidden model (`gpt-6.1-sol`, `gpt-6.2-sol`) is requested."""
    clean = (model or "").strip()
    if not clean:
        raise ValueError("model name must be non-empty")
    low = clean.lower()
    for banned in FORBIDDEN_MODELS:
        if banned in low:
            raise ValueError(
                f"Model {clean!r} is disabled (forbidden: {', '.join(FORBIDDEN_MODELS)}). "
                "Use Morph OSS models (morph/morph-dsv41flash, morph/morph-kimik31, "
                "morph/morph-glm53-744b) or ChatGPT Codex subscription models."
            )
    return clean


def _normalize_model_name(model: str) -> str:
    name = (model or "").strip().lower()
    while True:
        stripped = False
        for prefix in _PROVIDER_PREFIXES:
            if name.startswith(prefix):
                name = name[len(prefix):]
                stripped = True
                break
        if not stripped:
            break
    if ":" in name:
        name = name.split(":", 1)[0]
    return name


def _lookup_model_pricing(model: str) -> Optional[tuple[float, float, float, float]]:
    normalized = _normalize_model_name(model)
    if not normalized or any(banned in normalized for banned in FORBIDDEN_MODELS):
        return None
    for prefix, rates in _MODEL_PRICING_PER_1M:
        if normalized.startswith(prefix):
            return rates
    return None


def provider_completion_allowance(
    model: str, max_input_tokens: int, max_output_tokens: int, remaining_micros: int | None,
) -> int | None:
    """Bound the requested completion using conservative input and output pricing."""
    rates = _lookup_model_pricing(model)
    if rates is None:
        return None
    input_rate, cache_read_rate, cache_write_rate, output_rate = rates
    if remaining_micros is None:
        return max_output_tokens
    input_ceiling = math.ceil(max_input_tokens * max(input_rate, cache_read_rate, cache_write_rate))
    if input_ceiling > remaining_micros:
        return 0
    if output_rate == 0:
        return max_output_tokens
    return min(max_output_tokens, math.floor((remaining_micros - input_ceiling) / output_rate))


def _parse_nonneg_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float):
        if math.isfinite(value) and value >= 0.0 and value.is_integer():
            return int(value)
        return None
    return None


def estimate_agent_cost_usd(
    agent_result: Mapping[str, Any],
    model: str,
) -> tuple[Optional[float], Optional[int], Optional[int], Optional[int]]:
    """Return `(cost_usd, input_tokens, cached_tokens, output_tokens)` from agent usage.

    Returns `cost_usd=None` whenever the model is unpriced or required token counts are missing
    (fail-closed: missing measurements are never silently coerced to zero or fallback prices).
    """
    in_tok = _parse_nonneg_int(
        agent_result.get(
            "n_input_tokens",
            agent_result.get("input_tokens", agent_result.get("prompt_tokens")),
        )
    )
    cache_tok = _parse_nonneg_int(
        agent_result.get(
            "n_cache_tokens",
            agent_result.get(
                "cached_tokens",
                agent_result.get(
                    "cached_input_tokens",
                    agent_result.get("cache_read_input_tokens"),
                ),
            ),
        )
    )
    cache_write_tok = _parse_nonneg_int(
        agent_result.get("n_cache_write_tokens", agent_result.get("cache_creation_input_tokens"))
    )
    out_tok = _parse_nonneg_int(
        agent_result.get(
            "n_output_tokens",
            agent_result.get("output_tokens", agent_result.get("completion_tokens")),
        )
    )

    reported = agent_result.get("cost_usd")
    if (
        isinstance(reported, (int, float))
        and not isinstance(reported, bool)
        and math.isfinite(float(reported))
        and float(reported) > 0.0
    ):
        return round(float(reported), 6), in_tok, cache_tok, out_tok

    if in_tok is None or out_tok is None:
        return None, in_tok, cache_tok, out_tok

    rates = _lookup_model_pricing(model)
    if rates is None:
        return None, in_tok, cache_tok, out_tok

    in_rate, cache_read_rate, cache_write_rate, out_rate = rates
    cached = cache_tok or 0
    cache_write = cache_write_tok or 0
    if cached + cache_write > in_tok:
        return None, in_tok, cache_tok, out_tok
    uncached_in = in_tok - cached - cache_write
    est = (
        (uncached_in / 1_000_000.0) * in_rate
        + (cached / 1_000_000.0) * cache_read_rate
        + (cache_write / 1_000_000.0) * cache_write_rate
        + (out_tok / 1_000_000.0) * out_rate
    )
    return round(est, 6), in_tok, cache_tok, out_tok


def estimate_sandbox_cost_usd(
    *,
    provider: Optional[str],
    wall_seconds: Optional[float],
    cpus: float = 4.0,
    memory_gib: float = 8.0,
) -> Optional[float]:
    """Estimate ephemeral sandbox compute spend in USD for a known provider and wall time.

    Returns `None` for unknown/missing sandbox providers or missing/invalid durations.
    """
    if not isinstance(provider, str):
        return None
    key = provider.strip().lower()
    rates = _SANDBOX_RATES_PER_SEC.get(key)
    if rates is None:
        return None
    if wall_seconds is None or isinstance(wall_seconds, bool):
        return None
    sec = float(wall_seconds)
    if not math.isfinite(sec) or sec < 0.0:
        return None
    cpu_rate, mem_rate = rates
    cost = sec * (max(0.0, float(cpus)) * cpu_rate + max(0.0, float(memory_gib)) * mem_rate)
    return round(cost, 6)


def resolve_sandbox_provider_env(
    harbor_env: str,
    *,
    work_dir: Optional[Path] = None,
) -> dict[str, str]:
    """Return provider-specific env vars from process env (never reading `OPENAI_API_KEY`)."""
    del work_dir
    key = (harbor_env or "").strip().lower()
    resolved: dict[str, str] = {}
    env_keys_by_provider: Mapping[str, tuple[str, ...]] = {
        "modal": ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"),
        "daytona": ("DAYTONA_API_KEY", "DAYTONA_API_URL", "DAYTONA_TARGET"),
        "e2b": ("E2B_API_KEY",),
        "boat": ("BOAT_SIZE",),
        "docker": (),
    }
    for env_name in env_keys_by_provider.get(key, ()):
        val = os.environ.get(env_name, "").strip()
        if val:
            resolved[env_name] = val
    return resolved


def estimate_harbor_sandbox_cost_usd(
    trial: Mapping[str, Any],
    *,
    sandbox_seconds: Optional[float],
    default_cpus: float = 4.0,
    default_memory_mb: float = 8192.0,
) -> tuple[Optional[float], Optional[str], float, float]:
    """Return `(cost_usd, provider, cpus, memory_gib)` from a Harbor trial result dict."""
    cfg = trial.get("config") if isinstance(trial.get("config"), Mapping) else {}
    env_cfg = cfg.get("environment") if isinstance(cfg.get("environment"), Mapping) else {}
    raw_provider = env_cfg.get("type") or env_cfg.get("provider")
    provider = str(raw_provider).strip().lower() if raw_provider else None
    cpus = float(env_cfg.get("override_cpus") or env_cfg.get("cpus") or default_cpus)
    mem_mb = float(env_cfg.get("override_memory_mb") or env_cfg.get("memory_mb") or default_memory_mb)
    mem_gib = mem_mb / 1024.0
    cost = estimate_sandbox_cost_usd(
        provider=provider,
        wall_seconds=sandbox_seconds,
        cpus=cpus,
        memory_gib=mem_gib,
    )
    return cost, provider, cpus, mem_gib


estimate_harbor_agent_cost_usd = estimate_agent_cost_usd
