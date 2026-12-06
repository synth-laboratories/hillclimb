"""Modular, extensible LLM provider registry and routing for Hillclimb TUI.

Honors `~/.hillclimb/synth.toml` overrides (`default_provider`, per-provider
`default_model`, `default_effort`, and `base_url`) while keeping `PROVIDERS`
pure and fail-closed on missing credentials.
"""

from __future__ import annotations

import os
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import wait as wait_futures
from dataclasses import replace
from typing import Any

import httpx

from ...client import HillclimbError
from .base import (
    VALID_REASONING_EFFORTS,
    VALID_WIRE_APIS,
    ProviderAdapter,
    ProviderAuthStatus,
    ProviderLimitStatus,
    ProviderRoute,
    validate_timeout_seconds,
)
from .codex import CodexProvider
from .discovery import (
    DiscoveredCredential,
    discover_local_provider_credential,
    redact_secret_preview,
)
from .config import (
    ProviderConfigEntry,
    SynthTuiConfig,
    ensure_synth_config,
    get_synth_config_path,
    load_synth_config,
    save_synth_config,
)
from .morph import MorphProvider
from .reflection import ReflectionProvider
from .synth import SynthProvider

__all__ = [
    "PROVIDERS",
    "VALID_REASONING_EFFORTS",
    "VALID_WIRE_APIS",
    "CodexProvider",
    "DiscoveredCredential",
    "MorphProvider",
    "ProviderAdapter",
    "ProviderAuthStatus",
    "ProviderConfigEntry",
    "ProviderLimitStatus",
    "ProviderRoute",
    "ReflectionProvider",
    "SynthProvider",
    "SynthTuiConfig",
    "discover_local_provider_credential",
    "ensure_synth_config",
    "get_provider",
    "get_synth_config_path",
    "list_available_models",
    "list_picker_models",
    "list_provider_statuses",
    "load_synth_config",
    "redact_secret_preview",
    "resolve_provider_route",
    "save_synth_config",
]

PROVIDERS: tuple[ProviderAdapter, ...] = (
    SynthProvider(),
    MorphProvider(),
    ReflectionProvider(),
    CodexProvider(),
)


def _apply_config(adapter: ProviderAdapter, cfg: SynthTuiConfig) -> ProviderAdapter:
    entry = cfg.providers.get(adapter.name)
    if entry is None:
        return adapter
    with_config = getattr(adapter, "with_config", None)
    if callable(with_config):
        return with_config(
            default_model=entry.default_model,
            default_effort=entry.default_effort,
            base_url=entry.base_url,
        )
    return adapter


def _configured_providers(cfg: SynthTuiConfig) -> tuple[ProviderAdapter, ...]:
    return tuple(_apply_config(adapter, cfg) for adapter in PROVIDERS)


def _normalize_provider_name(
    name: str, adapters: tuple[ProviderAdapter, ...]
) -> str | None:
    norm = (name or "").strip().lower()
    if not norm:
        return None
    for adapter in adapters:
        if norm == adapter.name or norm in adapter.aliases:
            return adapter.name
    return None


def get_provider(name: str) -> ProviderAdapter:
    """Look up a provider adapter by canonical name or alias, honoring `synth.toml`."""
    cfg = load_synth_config()
    adapters = _configured_providers(cfg)
    canonical = _normalize_provider_name(name, adapters)
    if canonical is not None:
        for adapter in adapters:
            if adapter.name == canonical:
                return adapter
    supported = " | ".join(adapter.name for adapter in adapters)
    raise HillclimbError(f"Unknown provider {name!r} ({supported})")


def _resolve_explicit(
    model_spec: str,
    adapters: tuple[ProviderAdapter, ...],
) -> ProviderRoute:
    cleaned = model_spec.strip()
    for adapter in adapters:
        if adapter.matches_model(cleaned):
            return adapter.resolve_route(cleaned)
    prefixes = ", ".join(f"{adapter.name}/" for adapter in adapters)
    raise HillclimbError(
        f"Unsupported agent model/provider {cleaned!r}; prefix with {prefixes}"
    )


def resolve_provider_route(model_spec: str | None = None) -> ProviderRoute:
    """Resolve an authenticated provider route (fail-closed on explicit requests).

    Precedence when `model_spec` is provided: explicit `model_spec`.
    Otherwise: `HILLCLIMB_AGENT_MODEL` env var, then `synth.toml` `default_provider`
    followed by the remaining registered providers in discovery order.
    """
    cfg = load_synth_config()
    adapters = _configured_providers(cfg)

    def configure_context(route: ProviderRoute) -> ProviderRoute:
        entry = cfg.providers[route.provider]
        window = route.context_window
        if entry.context_window is not None:
            window = entry.context_window if window is None else min(window, entry.context_window)
        return replace(route, context_window=window, compact_at_percent=entry.compact_at_percent)

    if model_spec is not None and model_spec.strip():
        return configure_context(_resolve_explicit(model_spec, adapters))

    env_override = os.environ.get("HILLCLIMB_AGENT_MODEL", "").strip()
    if env_override:
        return configure_context(_resolve_explicit(env_override, adapters))

    ordered = sorted(
        adapters,
        key=lambda adapter: 0 if adapter.name == cfg.default_provider else 1,
    )
    for adapter in ordered:
        try:
            return configure_context(adapter.resolve_route(None))
        except HillclimbError:
            continue

    raise HillclimbError(
        "No agent provider credentials found "
        "(run /login for Synth, or set MORPH_API_KEY / REFLECTION_API_KEY / OPENAI_API_KEY)"
    )


def _probe_adapter_limits(
    adapter: ProviderAdapter,
    timeout_seconds: float,
) -> ProviderLimitStatus:
    check_limits = getattr(adapter, "check_limits", None)
    if not callable(check_limits):
        return ProviderLimitStatus(
            provider=adapter.name,
            available=False,
            summary="—",
            detail="Provider adapter does not support limit probes",
        )
    try:
        result = check_limits(timeout_seconds=timeout_seconds)
    except (
        HillclimbError,
        httpx.HTTPError,
        OSError,
        ValueError,
        TypeError,
        LookupError,
        TimeoutError,
        RuntimeError,
    ) as exc:
        return ProviderLimitStatus(
            provider=adapter.name,
            available=False,
            summary="—",
            detail=f"probe failed ({type(exc).__name__})",
        )
    if not isinstance(result, ProviderLimitStatus):
        return ProviderLimitStatus(
            provider=adapter.name,
            available=False,
            summary="—",
            detail="invalid limit probe response",
        )
    return result


def list_provider_statuses(
    active_provider: str | None = None,
    *,
    include_limits: bool = False,
    timeout_seconds: float = 2.5,
) -> list[dict[str, Any]]:
    """Return non-secret connection/auth status and `synth.toml` defaults for each provider."""
    validated_timeout = validate_timeout_seconds(timeout_seconds)
    cfg = load_synth_config()
    adapters = _configured_providers(cfg)
    norm_active = _normalize_provider_name(active_provider or "", adapters)
    adapter_auths: list[tuple[ProviderAdapter, ProviderAuthStatus]] = [
        (adapter, adapter.check_auth()) for adapter in adapters
    ]

    limit_by_provider: dict[str, ProviderLimitStatus] = {}
    if include_limits:
        connected_adapters: list[ProviderAdapter] = []
        for adapter, auth in adapter_auths:
            if auth.connected:
                connected_adapters.append(adapter)
            else:
                limit_by_provider[adapter.name] = ProviderLimitStatus(
                    provider=adapter.name,
                    available=False,
                    summary="—",
                    detail=auth.detail,
                )
        if connected_adapters:
            executor = ThreadPoolExecutor(
                max_workers=4,
                thread_name_prefix="hc-provider-limits",
            )
            future_by_name: dict[str, Future[ProviderLimitStatus]] = {}
            not_done: set[Future[ProviderLimitStatus]] = set()
            try:
                for adapter in connected_adapters:
                    future_by_name[adapter.name] = executor.submit(
                        _probe_adapter_limits,
                        adapter,
                        validated_timeout,
                    )
                _, not_done = wait_futures(
                    future_by_name.values(),
                    timeout=validated_timeout,
                )
                for name, future in future_by_name.items():
                    if future in not_done:
                        future.cancel()
                        limit_by_provider[name] = ProviderLimitStatus(
                            provider=name,
                            available=False,
                            summary="—",
                            detail="timed out",
                        )
                    else:
                        limit_by_provider[name] = future.result()
            finally:
                executor.shutdown(wait=not bool(not_done), cancel_futures=True)

    statuses: list[dict[str, Any]] = []
    for adapter, auth in adapter_auths:
        row: dict[str, Any] = {
            "provider": adapter.name,
            "aliases": adapter.aliases,
            "connected": auth.connected,
            "status": auth.status,
            "auth_method": auth.auth_method,
            "auth_hint": auth.auth_hint,
            "detail": auth.detail,
            "default_model": adapter.default_model,
            "default_effort": adapter.default_effort,
            "available_models": adapter.available_models,
            "active": adapter.name == norm_active,
            "is_default": adapter.name == cfg.default_provider,
        }
        if include_limits:
            row["limits"] = limit_by_provider[adapter.name].to_dict()
        statuses.append(row)
    return statuses


def list_available_models() -> list[str]:
    """Return canonical models across all currently authenticated providers."""
    cfg = load_synth_config()
    adapters = _configured_providers(cfg)
    models: list[str] = []
    seen: set[str] = set()
    for adapter in adapters:
        if not adapter.check_auth().connected:
            continue
        candidates = (adapter.default_model, *adapter.available_models)
        for model in candidates:
            if model not in seen:
                seen.add(model)
                models.append(model)
    return models


def list_picker_models(
    *,
    active_provider: str | None = None,
    current_model: str | None = None,
) -> list[tuple[str, bool]]:
    """Return `(model_id, connected)` entries across all available providers for the TUI model picker.

    Includes all models from currently authenticated providers (active provider first, then
    remaining connected providers in registry order), plus `current_model` when active.
    Falls back to all registered providers (marked disconnected) when no provider is authenticated.
    """
    cfg = load_synth_config()
    adapters = _configured_providers(cfg)
    norm_active = _normalize_provider_name(active_provider or "", adapters) or cfg.default_provider
    ordered = sorted(adapters, key=lambda adapter: 0 if adapter.name == norm_active else 1)
    auth_by_name = {adapter.name: adapter.check_auth().connected for adapter in ordered}

    entries: list[tuple[str, bool]] = []
    seen: set[str] = set()

    def _add(model: str, connected: bool) -> None:
        cleaned = model.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            entries.append((cleaned, connected))

    for adapter in ordered:
        if not auth_by_name[adapter.name]:
            continue
        candidates: tuple[str, ...] = (adapter.default_model, *adapter.available_models)
        if adapter.name == norm_active and current_model:
            candidates = (current_model, *candidates)
        for model in candidates:
            _add(model, True)

    if current_model and current_model.strip() not in seen:
        _add(current_model, True)

    if not entries:
        for adapter in ordered:
            for model in (adapter.default_model, *adapter.available_models):
                _add(model, False)

    return entries
