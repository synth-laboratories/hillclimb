"""Synth / Shoal v2 provider adapter (`synth/inkling-2-mini`, Responses API)."""

from __future__ import annotations

import os
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from ...autoresearch.pricing import validate_allowed_model
from ...autoresearch.shoal import (
    SHOAL_BASE_URL_ENV,
    SHOAL_BASE_URL_FALLBACK_ENV,
    SHOAL_PROD_BASE_URL,
    SHOAL_STAGING_BASE_URL,
    is_shoal_model,
    resolve_shoal_api_key,
    resolve_shoal_base_url,
    strip_shoal_provider,
)
from ...client import HillclimbError
from ...model_context import SHOAL_MODEL_CONTEXT_WINDOW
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
    resolve_base_url,
    resolve_env_or_store,
    split_model_spec,
    validate_base_url,
    validate_effort,
    validate_timeout_seconds,
)

__all__ = ["SynthProvider"]

_AUTH_VARIABLES: tuple[str, ...] = ("SYNTH_API_KEY", "SHOAL_API_KEY")
_AUTH_METHOD = "oauth_or_api_key"
_AUTH_HINT = "SYNTH_API_KEY / /login"
_SYNTH_API_DEFAULT_URL = "https://api.usesynth.ai"
_REMAINING_USD_KEYS: tuple[tuple[str, float], ...] = (
    ("remaining_usd", 1.0),
    ("balance_usd", 1.0),
    ("available_usd", 1.0),
    ("credits_usd", 1.0),
    ("credit_balance_usd", 1.0),
    ("available_balance_usd", 1.0),
    ("balance_usd_major", 1.0),
    ("remaining_cents", 0.01),
    ("balance_cents", 0.01),
    ("available_cents", 0.01),
    ("remaining_micros", 1e-6),
    ("balance_micros", 1e-6),
    ("balance", 1.0),
    ("credits", 1.0),
)
_USED_USD_KEYS: tuple[tuple[str, float], ...] = (
    ("used_usd", 1.0),
    ("spent_usd", 1.0),
    ("usage_usd", 1.0),
    ("used_cents", 0.01),
    ("spent_cents", 0.01),
    ("used_micros", 1e-6),
    ("spent_micros", 1e-6),
)
_LIMIT_USD_KEYS: tuple[tuple[str, float], ...] = (
    ("limit_usd", 1.0),
    ("total_credits_usd", 1.0),
    ("credit_limit_usd", 1.0),
    ("quota_usd", 1.0),
    ("limit_cents", 0.01),
    ("limit_micros", 1e-6),
    ("limit", 1.0),
)


def _extract_scaled_usd(
    doc: Mapping[str, Any],
    specs: tuple[tuple[str, float], ...],
) -> float | None:
    for key, scale in specs:
        if key in doc:
            val = optional_finite_float(doc.get(key))
            if val is not None:
                return val * scale
    return None


def _safe_short_text(value: object, *, max_len: int = 32) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned or len(cleaned) > max_len or "\n" in cleaned or "\r" in cleaned:
        return None
    return cleaned


@dataclass(frozen=True, slots=True)
class SynthProvider:
    """Adapter for Synth / Shoal v2 Inkling models over `/v1/responses`."""

    name: str = "synth"
    aliases: tuple[str, ...] = ("shoal",)
    default_model: str = "synth/inkling-2-mini"
    default_effort: str = "xhigh"
    available_models: tuple[str, ...] = (
        "synth/inkling-2-mini",
        "synth/inkling-2-mini-dedicated",
    )
    wire_api: str = "responses"
    base_url_override: str | None = None

    def __post_init__(self) -> None:
        validate_effort(self.default_effort)

    def with_config(
        self,
        *,
        default_model: str,
        default_effort: str,
        base_url: str | None = None,
    ) -> SynthProvider:
        """Return a configured copy honoring `synth.toml` overrides."""
        return replace(
            self,
            default_model=default_model,
            default_effort=validate_effort(default_effort),
            base_url_override=base_url,
        )

    def matches_model(self, model_spec: str) -> bool:
        """Return True for `synth/*`, `shoal/*`, `inkling-*`, or bare provider aliases."""
        cleaned = (model_spec or "").strip()
        if not cleaned:
            return False
        low = cleaned.lower()
        return (
            low == self.name
            or low in self.aliases
            or is_shoal_model(cleaned)
            or low.startswith(("synth/", "shoal/"))
        )

    def _resolve_endpoint(self) -> str:
        env_url = (
            os.environ.get(SHOAL_BASE_URL_ENV, "").strip()
            or os.environ.get(SHOAL_BASE_URL_FALLBACK_ENV, "").strip()
        )
        if env_url:
            return resolve_shoal_base_url().rstrip("/")
        if self.base_url_override:
            return resolve_shoal_base_url(self.base_url_override).rstrip("/")
        return resolve_shoal_base_url().rstrip("/")

    def check_auth(self) -> ProviderAuthStatus:
        """Check Synth OAuth (`/login`), `SYNTH_API_KEY`, `SHOAL_API_KEY`, and Shoal stores."""
        status = check_store_auth(
            self.name,
            _AUTH_VARIABLES,
            auth_method=_AUTH_METHOD,
            auth_hint=_AUTH_HINT,
            missing_detail="Run /login or set SYNTH_API_KEY",
        )
        if status.connected or status.status == "unavailable":
            return status
        if resolve_shoal_api_key():
            return ProviderAuthStatus(
                provider=self.name,
                connected=True,
                status="connected",
                auth_method=_AUTH_METHOD,
                auth_hint=_AUTH_HINT,
                detail="Configured via Shoal credential lookup",
            )
        return status

    def _resolve_optional_api_key(self) -> str | None:
        cred = resolve_env_or_store(_AUTH_VARIABLES)
        if cred is not None and cred.key.strip():
            return cred.key.strip()
        shoal_key = resolve_shoal_api_key()
        if shoal_key and shoal_key.strip():
            return shoal_key.strip()
        return None

    def check_limits(self, timeout_seconds: float = 2.5) -> ProviderLimitStatus:
        """Probe Synth Cloud billing balance, falling back fail-softly to Shoal `/models`."""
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
            api_key = self._resolve_optional_api_key()
        except ValueError as exc:
            return ProviderLimitStatus(
                provider=self.name,
                available=False,
                summary="—",
                detail=str(exc),
            )
        if not api_key:
            return ProviderLimitStatus(
                provider=self.name,
                available=False,
                summary="—",
                detail=auth.detail,
            )

        try:
            api_base = validate_base_url(
                resolve_base_url(("SYNTH_API_BASE_URL",), _SYNTH_API_DEFAULT_URL),
                field_name="SYNTH_API_BASE_URL",
            )
            shoal_base = validate_base_url(
                self._resolve_endpoint(),
                field_name="SHOAL_BASE_URL",
            )
        except ValueError as exc:
            return ProviderLimitStatus(
                provider=self.name,
                available=False,
                summary="—",
                detail=str(exc),
            )

        deadline = time.monotonic() + timeout
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
        }
        billing_res = probe_http_get(
            f"{api_base}/v1/billing/balance",
            headers=headers,
            timeout_seconds=timeout,
        )
        if billing_res.ok and isinstance(billing_res.payload, Mapping):
            raw_data = billing_res.payload.get("data")
            doc = raw_data if isinstance(raw_data, Mapping) else billing_res.payload
            remaining_usd = _extract_scaled_usd(doc, _REMAINING_USD_KEYS)
            used_usd = _extract_scaled_usd(doc, _USED_USD_KEYS)
            limit_usd = _extract_scaled_usd(doc, _LIMIT_USD_KEYS)
            if remaining_usd is None and limit_usd is not None and used_usd is not None:
                remaining_usd = limit_usd - used_usd
            plan = _safe_short_text(
                doc.get("plan")
                or doc.get("tier")
                or doc.get("access_tier")
                or doc.get("billing_tier")
            )
            reset_at = _safe_short_text(
                doc.get("reset_at") or doc.get("resets_at") or doc.get("period_end"),
                max_len=64,
            )
            core_summary = format_usd_quota_summary(used_usd, limit_usd, remaining_usd)
            if core_summary is not None:
                summary = f"{plan} · {core_summary}" if plan else core_summary
                return ProviderLimitStatus(
                    provider=self.name,
                    available=True,
                    summary=summary,
                    remaining_usd=remaining_usd,
                    used_usd=used_usd,
                    limit_usd=limit_usd,
                    reset_at=reset_at,
                    plan=plan,
                    detail="Synth billing balance",
                )

        remaining_budget = deadline - time.monotonic()
        if billing_res.error == "timed out" or remaining_budget <= 0.05:
            return ProviderLimitStatus(
                provider=self.name,
                available=False,
                summary="—",
                detail=billing_res.error or "timed out",
            )

        shoal_res = probe_http_get(
            f"{shoal_base}/models",
            headers=headers,
            timeout_seconds=remaining_budget,
        )
        if shoal_res.ok:
            rate_detail = extract_rate_limit_detail(shoal_res.headers)
            return ProviderLimitStatus(
                provider=self.name,
                available=False,
                summary="metered (Shoal)",
                detail=rate_detail or "Shoal /models reachable (no quota API)",
            )
        return ProviderLimitStatus(
            provider=self.name,
            available=False,
            summary="—",
            detail=shoal_res.error or billing_res.error or "unreachable",
        )

    def resolve_route(self, model_spec: str | None = None) -> ProviderRoute:
        """Resolve a Shoal v2 `/responses` route, failing closed on missing credentials."""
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

        wire_model = (
            strip_shoal_provider(canonical_model)
            if "/" in canonical_model
            else raw_wire
        )
        try:
            cred = resolve_env_or_store(_AUTH_VARIABLES)
        except ValueError as exc:
            raise HillclimbError(
                f"Invalid {self.name} credential store for {canonical_model!r}: {exc}"
            ) from exc

        if cred is not None and cred.key.strip():
            api_key = cred.key.strip()
        else:
            shoal_key = resolve_shoal_api_key()
            if not shoal_key or not shoal_key.strip():
                raise HillclimbError(
                    f"Missing Synth API key for {canonical_model!r}; run /login or set SYNTH_API_KEY"
                )
            api_key = shoal_key.strip()

        base_url = self._resolve_endpoint()
        return ProviderRoute(
            provider=self.name,
            model=canonical_model,
            wire_model=wire_model,
            base_url=base_url,
            api_key=api_key,
            wire_api=self.wire_api,
            default_effort=self.default_effort,
            context_window=(
                SHOAL_MODEL_CONTEXT_WINDOW
                if base_url in {SHOAL_PROD_BASE_URL, SHOAL_STAGING_BASE_URL}
                and wire_model.lower() in {"inkling-2-mini", "inkling-2-mini-dedicated"}
                else None
            ),
        )

    def reasoning_payload(self, effort: str) -> dict[str, Any]:
        """Build Responses API reasoning effort payload."""
        return {"reasoning": {"effort": validate_effort(effort)}}

    def save_credential(self, api_key: str) -> ProviderAuthStatus:
        """Persist `SYNTH_API_KEY` via `hillclimb.provider_auth` without echoing the secret."""
        return persist_provider_key(
            self.name,
            "SYNTH_API_KEY",
            api_key,
            auth_method=_AUTH_METHOD,
            auth_hint=_AUTH_HINT,
        )
