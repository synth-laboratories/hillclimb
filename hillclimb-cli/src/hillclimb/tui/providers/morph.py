"""Morph provider adapter (`morph/morph-dsv41flash`, Chat Completions API)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from ...autoresearch.pricing import (
    MORPH_BASE_URL,
    is_morph_model,
    validate_allowed_model,
)
from ...client import HillclimbError
from ...model_context import MORPH_FLASH_CONTEXT_WINDOW
from .base import (
    ProviderAuthStatus,
    ProviderLimitStatus,
    ProviderRoute,
    check_store_auth,
    extract_rate_limit_detail,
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

__all__ = ["MorphProvider"]

_AUTH_VARIABLES: tuple[str, ...] = ("MORPH_API_KEY",)
_AUTH_METHOD = "api_key"
_AUTH_HINT = "MORPH_API_KEY"


@dataclass(frozen=True, slots=True)
class MorphProvider:
    """Adapter for Morph OSS inference models."""

    name: str = "morph"
    aliases: tuple[str, ...] = ()
    default_model: str = "morph/morph-dsv41flash"
    default_effort: str = "high"
    available_models: tuple[str, ...] = (
        "morph/morph-dsv41flash",
        "morph/morph-kimik31",
        "morph/morph-glm53-744b",
    )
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
    ) -> MorphProvider:
        """Return a configured copy honoring `synth.toml` overrides."""
        return replace(
            self,
            default_model=default_model,
            default_effort=validate_effort(default_effort),
            base_url_override=base_url,
        )

    def matches_model(self, model_spec: str) -> bool:
        """Return True for `morph/*`, `morph-*`, or bare `morph`."""
        cleaned = (model_spec or "").strip()
        if not cleaned:
            return False
        return cleaned.lower() == self.name or is_morph_model(cleaned)

    def check_auth(self) -> ProviderAuthStatus:
        """Check `MORPH_API_KEY` across environment, saved stores, and Morph CLI config."""
        return check_store_auth(
            self.name,
            _AUTH_VARIABLES,
            auth_method=_AUTH_METHOD,
            auth_hint=_AUTH_HINT,
        )

    def check_limits(self, timeout_seconds: float = 2.5) -> ProviderLimitStatus:
        """Probe Morph `/models` headers fail-softly without inventing missing quota figures."""
        timeout = validate_timeout_seconds(timeout_seconds)
        auth = self.check_auth()
        if not auth.connected:
            return ProviderLimitStatus(
                provider=self.name,
                available=False,
                summary="—",
                detail=auth.detail,
            )
        try:
            cred = resolve_env_or_store(_AUTH_VARIABLES)
        except ValueError as exc:
            return ProviderLimitStatus(
                provider=self.name,
                available=False,
                summary="—",
                detail=str(exc),
            )
        if cred is None or not cred.key.strip():
            return ProviderLimitStatus(
                provider=self.name,
                available=False,
                summary="—",
                detail=auth.detail,
            )

        try:
            base_url = validate_base_url(
                resolve_base_url(
                    ("MORPH_BASE_URL",),
                    MORPH_BASE_URL,
                    config_override=self.base_url_override,
                ),
                field_name="MORPH_BASE_URL",
            )
        except ValueError as exc:
            return ProviderLimitStatus(
                provider=self.name,
                available=False,
                summary="—",
                detail=str(exc),
            )

        res = probe_http_get(
            f"{base_url}/models",
            headers={
                "Authorization": f"Bearer {cred.key.strip()}",
                "Accept": "application/json",
            },
            timeout_seconds=timeout,
        )
        if res.ok:
            rate_detail = extract_rate_limit_detail(res.headers)
            if rate_detail:
                return ProviderLimitStatus(
                    provider=self.name,
                    available=True,
                    summary=rate_detail,
                    detail="Morph rate-limit headers",
                )
            return ProviderLimitStatus(
                provider=self.name,
                available=False,
                summary="subscription / metered",
                detail="Morph /models reachable (no quota API)",
            )
        return ProviderLimitStatus(
            provider=self.name,
            available=False,
            summary="—",
            detail=res.error or "unreachable",
        )

    def resolve_route(self, model_spec: str | None = None) -> ProviderRoute:
        """Resolve a Morph Chat Completions route, failing closed on missing credentials."""
        if (
            model_spec is not None
            and model_spec.strip()
            and not self.matches_model(model_spec)
        ):
            raise HillclimbError(
                f"Model {model_spec!r} does not belong to provider {self.name!r}"
            )

        canonical_model, wire_model = split_model_spec(
            model_spec,
            provider_name=self.name,
            aliases=self.aliases,
            default_model=self.default_model,
        )
        try:
            validate_allowed_model(canonical_model)
        except ValueError as exc:
            raise HillclimbError(str(exc)) from exc

        api_key = require_store_key(
            self.name,
            _AUTH_VARIABLES,
            model_label=canonical_model,
            missing_hint=_AUTH_HINT,
        )
        base_url = resolve_base_url(
            ("MORPH_BASE_URL",),
            MORPH_BASE_URL,
            config_override=self.base_url_override,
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
                MORPH_FLASH_CONTEXT_WINDOW
                if base_url == MORPH_BASE_URL and wire_model.lower() == "morph-dsv41flash"
                else None
            ),
        )

    def reasoning_payload(self, effort: str) -> dict[str, Any]:
        """Build Morph Chat Completions reasoning effort payload."""
        return {"reasoning_effort": validate_effort(effort)}

    def save_credential(self, api_key: str) -> ProviderAuthStatus:
        """Persist `MORPH_API_KEY` via `hillclimb.provider_auth` without echoing the secret."""
        return persist_provider_key(
            self.name,
            "MORPH_API_KEY",
            api_key,
            auth_method=_AUTH_METHOD,
            auth_hint=_AUTH_HINT,
        )
