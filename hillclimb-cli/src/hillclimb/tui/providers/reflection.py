"""Reflection / OpenRouter provider adapter (`reflection/beam-1.0`)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from ...autoresearch.pricing import validate_allowed_model
from ...client import HillclimbError
from ...model_context import REFLECTION_BEAM_CONTEXT_WINDOW
from ...provider_auth import PROVIDERS as AUTH_PROVIDERS
from .base import (
    ProviderAuthStatus,
    ProviderLimitStatus,
    ProviderRoute,
    check_store_auth,
    extract_rate_limit_detail,
    format_usd_quota_summary,
    optional_finite_float,
    persist_provider_key,
    probe_http_get,
    require_store_key,
    resolve_base_url,
    resolve_env_or_store,
    split_model_spec,
    validate_base_url,
    validate_effort,
    validate_timeout_seconds,
)

__all__ = ["REFLECTION_DEFAULT_BASE_URL", "ReflectionProvider"]

REFLECTION_DEFAULT_BASE_URL = "https://api.reflection.ai/openai/v1"
_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
_BEAM_ALIASES = frozenset({"beam", "beam1.0", "beam-1.0"})
_BEAM_WIRE_MODEL = "Beam-1.0-501B-A23B"
_AUTH_VARIABLES: tuple[str, ...] = ("REFLECTION_API_KEY", "OPENROUTER_API_KEY")
_AUTH_METHOD = "api_key"
_AUTH_HINT = "REFLECTION_API_KEY / OPENROUTER_API_KEY"


@dataclass(frozen=True, slots=True)
class ReflectionProvider:
    """Adapter for Reflection (`Beam-1.0-501B-A23B`) and OpenRouter models."""

    name: str = "reflection"
    aliases: tuple[str, ...] = ("openrouter",)
    default_model: str = "reflection/beam-1.0"
    default_effort: str = "max"
    available_models: tuple[str, ...] = ("reflection/beam-1.0",)
    wire_api: str = "chat_completions"
    base_url_override: str | None = None

    def __post_init__(self) -> None:
        validate_effort(self.default_effort)

    def with_config(
        self,
        *,
        default_model: str,
        default_effort: str,
        base_url: str | None = None,
    ) -> ReflectionProvider:
        """Return a configured copy honoring `synth.toml` overrides."""
        return replace(
            self,
            default_model=default_model,
            default_effort=validate_effort(default_effort),
            base_url_override=base_url,
        )

    def matches_model(self, model_spec: str) -> bool:
        """Return True for `reflection/*`, `openrouter/*`, or bare provider aliases."""
        cleaned = (model_spec or "").strip()
        if not cleaned:
            return False
        low = cleaned.lower()
        return (
            low == self.name
            or low in self.aliases
            or low.startswith(("reflection/", "openrouter/"))
        )

    def check_auth(self) -> ProviderAuthStatus:
        """Check `REFLECTION_API_KEY` or `OPENROUTER_API_KEY` availability."""
        return check_store_auth(
            self.name,
            _AUTH_VARIABLES,
            auth_method=_AUTH_METHOD,
            auth_hint=_AUTH_HINT,
        )

    def check_limits(self, timeout_seconds: float = 2.5) -> ProviderLimitStatus:
        """Probe OpenRouter `/auth/key` balance/usage or Reflection `/models` reachability."""
        timeout = validate_timeout_seconds(timeout_seconds)
        auth = self.check_auth()
        if not auth.connected:
            return ProviderLimitStatus(
                provider=self.name,
                available=False,
                summary="—",
                detail=auth.detail,
            )

        default_is_openrouter = self.default_model.strip().lower().startswith("openrouter/")
        refl_base = resolve_base_url(
            ("REFLECTION_BASE_URL",),
            REFLECTION_DEFAULT_BASE_URL,
            config_override=self.base_url_override,
        )
        or_base = resolve_base_url(("OPENROUTER_BASE_URL",), _OPENROUTER_BASE_URL)
        refl_base_is_openrouter = "openrouter.ai" in refl_base.lower()

        try:
            refl_cred = resolve_env_or_store(("REFLECTION_API_KEY",))
            or_cred = resolve_env_or_store(("OPENROUTER_API_KEY",))
            active_cred = resolve_env_or_store(_AUTH_VARIABLES)
        except ValueError as exc:
            return ProviderLimitStatus(
                provider=self.name,
                available=False,
                summary="—",
                detail=str(exc),
            )

        if default_is_openrouter:
            is_openrouter = True
            cred = or_cred
            raw_base = refl_base if refl_base_is_openrouter else or_base
            if cred is None or not cred.key.strip():
                return ProviderLimitStatus(
                    provider=self.name,
                    available=False,
                    summary="—",
                    detail="Missing OPENROUTER_API_KEY",
                )
        elif refl_base_is_openrouter:
            is_openrouter = True
            cred = or_cred or refl_cred
            raw_base = refl_base
        elif or_cred is not None and (
            refl_cred is None
            or (
                active_cred is not None
                and active_cred.key == or_cred.key
                and active_cred.source == or_cred.source
            )
        ):
            is_openrouter = True
            cred = or_cred
            raw_base = or_base
        elif refl_cred is not None:
            is_openrouter = False
            cred = refl_cred
            raw_base = refl_base
        else:
            return ProviderLimitStatus(
                provider=self.name,
                available=False,
                summary="—",
                detail=auth.detail,
            )

        if cred is None or not cred.key.strip():
            return ProviderLimitStatus(
                provider=self.name,
                available=False,
                summary="—",
                detail=auth.detail,
            )

        try:
            base_url = validate_base_url(raw_base, field_name="base_url")
        except ValueError as exc:
            return ProviderLimitStatus(
                provider=self.name,
                available=False,
                summary="—",
                detail=str(exc),
            )

        headers = {
            "Authorization": f"Bearer {cred.key.strip()}",
            "Accept": "application/json",
        }
        if is_openrouter:
            return self._check_openrouter_limits(
                base_url=base_url,
                headers=headers,
                timeout_seconds=timeout,
            )

        res = probe_http_get(
            f"{base_url}/models",
            headers=headers,
            timeout_seconds=timeout,
        )
        if res.ok:
            rate_detail = extract_rate_limit_detail(res.headers)
            return ProviderLimitStatus(
                provider=self.name,
                available=False,
                summary="direct (no quota API)",
                detail=rate_detail or "Reflection /models reachable (no quota API)",
            )
        return ProviderLimitStatus(
            provider=self.name,
            available=False,
            summary="—",
            detail=res.error or "unreachable",
        )

    def _check_openrouter_limits(
        self,
        *,
        base_url: str,
        headers: Mapping[str, str],
        timeout_seconds: float,
    ) -> ProviderLimitStatus:
        if base_url.endswith("/api"):
            auth_key_url = f"{base_url}/v1/auth/key"
        elif base_url.endswith("/auth/key"):
            auth_key_url = base_url
        else:
            auth_key_url = f"{base_url}/auth/key"

        res = probe_http_get(
            auth_key_url,
            headers=headers,
            timeout_seconds=timeout_seconds,
        )
        if not res.ok or not isinstance(res.payload, Mapping):
            return ProviderLimitStatus(
                provider=self.name,
                available=False,
                summary="—",
                detail=res.error or "OpenRouter quota unavailable",
            )
        data = res.payload.get("data")
        if not isinstance(data, Mapping):
            return ProviderLimitStatus(
                provider=self.name,
                available=False,
                summary="—",
                detail="OpenRouter quota payload missing data",
            )

        limit_usd = optional_finite_float(data.get("limit"))
        used_usd = optional_finite_float(data.get("usage"))
        remaining_usd = optional_finite_float(data.get("limit_remaining"))
        if remaining_usd is None and limit_usd is not None and used_usd is not None:
            remaining_usd = limit_usd - used_usd

        is_free = data.get("is_free_tier")
        plan: str | None = (
            "free tier" if is_free is True else ("paid" if is_free is False else None)
        )
        summary = format_usd_quota_summary(used_usd, limit_usd, remaining_usd)
        if summary is None:
            return ProviderLimitStatus(
                provider=self.name,
                available=False,
                summary="—",
                plan=plan,
                detail="OpenRouter returned no quota metrics",
            )

        detail = "OpenRouter /auth/key"
        rate_limit = data.get("rate_limit")
        if isinstance(rate_limit, Mapping):
            reqs = optional_finite_float(rate_limit.get("requests"))
            interval = rate_limit.get("interval")
            if (
                reqs is not None
                and isinstance(interval, str)
                and interval.strip()
                and len(interval.strip()) <= 16
            ):
                detail = f"OpenRouter {int(reqs)} req / {interval.strip()}"

        return ProviderLimitStatus(
            provider=self.name,
            available=True,
            summary=summary,
            remaining_usd=remaining_usd,
            used_usd=used_usd,
            limit_usd=limit_usd,
            plan=plan,
            detail=detail,
        )

    def resolve_route(self, model_spec: str | None = None) -> ProviderRoute:
        """Resolve a Reflection/OpenRouter route, mapping `beam*` aliases to Beam-1.0 wire ID."""
        if (
            model_spec is not None
            and model_spec.strip()
            and not self.matches_model(model_spec)
        ):
            raise HillclimbError(
                f"Model {model_spec!r} does not belong to provider {self.name!r}"
            )

        canonical_model, raw_wire = split_model_spec(
            model_spec,
            provider_name=self.name,
            aliases=self.aliases,
            default_model=self.default_model,
        )
        try:
            validate_allowed_model(canonical_model)
        except ValueError as exc:
            raise HillclimbError(str(exc)) from exc

        normalized_wire = raw_wire.strip().lower().replace(" ", "")
        wire_model = _BEAM_WIRE_MODEL if normalized_wire in _BEAM_ALIASES else raw_wire
        use_openrouter = (model_spec or "").strip().lower().partition("/")[0] == "openrouter"
        provider = "openrouter" if use_openrouter else self.name
        variable = AUTH_PROVIDERS[provider].variable
        api_key = require_store_key(
            provider, (variable,), model_label=canonical_model, missing_hint=variable,
        )
        base_url = resolve_base_url(
            ("OPENROUTER_BASE_URL",) if use_openrouter else ("REFLECTION_BASE_URL",),
            _OPENROUTER_BASE_URL if use_openrouter else REFLECTION_DEFAULT_BASE_URL,
            config_override=None if use_openrouter else self.base_url_override,
        )
        return ProviderRoute(
            provider=self.name,
            model=canonical_model,
            wire_model=wire_model,
            base_url=base_url,
            api_key=api_key,
            wire_api=self.wire_api,
            default_effort=self.default_effort,
            context_window=(
                REFLECTION_BEAM_CONTEXT_WINDOW
                if base_url == REFLECTION_DEFAULT_BASE_URL and wire_model.lower() == _BEAM_WIRE_MODEL.lower()
                else None
            ),
        )

    def reasoning_payload(self, effort: str) -> dict[str, Any]:
        """Build the Reflection Chat Completions reasoning setting."""
        return {"reasoning_effort": validate_effort(effort)}

    def save_credential(self, api_key: str) -> ProviderAuthStatus:
        """Persist `REFLECTION_API_KEY` via `hillclimb.provider_auth` without echoing the secret."""
        return persist_provider_key(
            self.name,
            "REFLECTION_API_KEY",
            api_key,
            auth_method=_AUTH_METHOD,
            auth_hint=_AUTH_HINT,
        )
