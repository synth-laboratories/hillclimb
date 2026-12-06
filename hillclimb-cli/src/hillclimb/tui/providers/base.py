"""Shared contracts, validation, and credential helpers for TUI LLM providers.

Follows SynthStyle:
- `no_fallbacks` (#1) & `informative_errors` (#2): fail closed on missing or invalid credentials.
- `one_authoritative_source` (#22): single definition of valid reasoning efforts and wire APIs.
- Zero secret leakage: `ProviderRoute.api_key` is excluded from `repr`, and no key ever
  appears in `ProviderAuthStatus` or raised error messages.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable
from urllib.parse import urlparse

import httpx

from ... import provider_auth
from ...client import HillclimbError

__all__ = [
    "VALID_REASONING_EFFORTS",
    "VALID_WIRE_APIS",
    "HttpProbeResult",
    "ProviderAdapter",
    "ProviderAuthStatus",
    "ProviderLimitStatus",
    "ProviderRoute",
    "check_store_auth",
    "extract_rate_limit_detail",
    "format_usd_quota_summary",
    "hillclimb_home",
    "optional_finite_float",
    "persist_provider_key",
    "probe_http_get",
    "require_store_key",
    "resolve_base_url",
    "resolve_env_or_store",
    "split_model_spec",
    "validate_base_url",
    "validate_effort",
    "validate_timeout_seconds",
]

VALID_REASONING_EFFORTS: tuple[str, ...] = ("low", "medium", "high", "xhigh", "max")
VALID_WIRE_APIS: tuple[str, ...] = ("chat_completions", "responses")


@dataclass(frozen=True, slots=True)
class ProviderAuthStatus:
    """Non-secret authentication and readiness status for a TUI LLM provider."""

    provider: str
    connected: bool
    status: str
    auth_method: str
    auth_hint: str
    detail: str | None = None

    def __post_init__(self) -> None:
        for attr in ("provider", "status", "auth_method", "auth_hint"):
            if not getattr(self, attr).strip():
                raise ValueError(f"ProviderAuthStatus.{attr} must be non-empty")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe status dictionary containing zero secret material."""
        return {
            "provider": self.provider,
            "connected": self.connected,
            "status": self.status,
            "auth_method": self.auth_method,
            "auth_hint": self.auth_hint,
            "detail": self.detail,
        }


@dataclass(frozen=True, slots=True)
class ProviderLimitStatus:
    """Non-secret quota, balance, or rate-limit status for a TUI LLM provider.

    Follows SynthStyle `missing_measurement_is_never_zero` (#20): unmeasured
    numeric amounts stay `None` rather than coalescing to `0` or `$0.00`.
    """

    provider: str
    available: bool
    summary: str
    remaining_usd: float | None = None
    used_usd: float | None = None
    limit_usd: float | None = None
    reset_at: str | None = None
    plan: str | None = None
    detail: str | None = None

    def __post_init__(self) -> None:
        for attr in ("provider", "summary"):
            value = getattr(self, attr)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"ProviderLimitStatus.{attr} must be non-empty")
        if not isinstance(self.available, bool):
            raise TypeError("ProviderLimitStatus.available must be a bool")
        for attr in ("remaining_usd", "used_usd", "limit_usd"):
            amount = getattr(self, attr)
            if amount is not None:
                parsed = optional_finite_float(amount)
                if parsed is None:
                    raise ValueError(
                        f"ProviderLimitStatus.{attr} must be a finite number or None"
                    )
                object.__setattr__(self, attr, parsed)
        for attr in ("reset_at", "plan", "detail"):
            text = getattr(self, attr)
            if text is not None:
                if not isinstance(text, str):
                    raise TypeError(f"ProviderLimitStatus.{attr} must be a str or None")
                object.__setattr__(self, attr, text.strip() or None)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe limit/usage dictionary containing zero secret material."""
        return {
            "provider": self.provider,
            "available": self.available,
            "summary": self.summary,
            "remaining_usd": self.remaining_usd,
            "used_usd": self.used_usd,
            "limit_usd": self.limit_usd,
            "reset_at": self.reset_at,
            "plan": self.plan,
            "detail": self.detail,
        }


@dataclass(frozen=True, slots=True)
class HttpProbeResult:
    """Sanitized non-secret outcome of a bounded read-only HTTP GET probe."""

    ok: bool
    status_code: int | None = None
    payload: Any = None
    headers: Mapping[str, str] = field(default_factory=dict)
    error: str | None = None


@dataclass(frozen=True, slots=True)
class ProviderRoute:
    """Resolved endpoint, wire model, and redacted credential for a TUI agent turn."""

    provider: str
    model: str
    wire_model: str
    base_url: str
    api_key: str = field(repr=False)
    wire_api: str = "chat_completions"
    default_effort: str = "medium"
    context_window: int | None = None
    compact_at_percent: int = 80
    extra_headers: Mapping[str, str] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        for attr in ("provider", "model", "wire_model", "base_url", "wire_api"):
            if not getattr(self, attr).strip():
                raise ValueError(f"ProviderRoute.{attr} must be non-empty")
        if not self.api_key.strip():
            raise ValueError("ProviderRoute.api_key must be non-empty")
        if self.wire_api not in VALID_WIRE_APIS:
            raise ValueError(
                f"ProviderRoute.wire_api must be one of {VALID_WIRE_APIS}; got {self.wire_api!r}"
            )
        validate_effort(self.default_effort)
        if self.context_window is not None and self.context_window <= 0:
            raise ValueError("ProviderRoute.context_window must be positive")

    @property
    def display_label(self) -> str:
        """Human-readable label shown in the TUI status bar."""
        return f"{self.model} ({self.provider})"


@runtime_checkable
class ProviderAdapter(Protocol):
    """Unified adapter contract implemented by every TUI LLM provider."""

    name: str
    aliases: tuple[str, ...]
    default_model: str
    default_effort: str
    available_models: tuple[str, ...]

    def matches_model(self, model_spec: str) -> bool:
        """Return True when `model_spec` targets this provider."""
        ...

    def check_auth(self) -> ProviderAuthStatus:
        """Inspect credential availability without leaking secrets."""
        ...

    def check_limits(self, timeout_seconds: float = 2.5) -> ProviderLimitStatus:
        """Probe provider quota, balance, or rate-limit metadata without leaking secrets."""
        ...

    def resolve_route(self, model_spec: str | None = None) -> ProviderRoute:
        """Resolve an authenticated `ProviderRoute` or raise `HillclimbError`."""
        ...

    def reasoning_payload(self, effort: str) -> dict[str, Any]:
        """Return the wire-format reasoning effort fields for this provider."""
        ...

    def save_credential(self, api_key: str) -> ProviderAuthStatus:
        """Persist a credential cleanly or return clear auth instructions without echoing keys."""
        ...


def hillclimb_home() -> Path:
    """Return the active Hillclimb provider store directory."""
    return provider_auth.hillclimb_home()


def validate_effort(effort: str) -> str:
    """Normalize and validate a reasoning effort level, failing closed on unknowns."""
    if not isinstance(effort, str):
        raise TypeError(
            f"Reasoning effort must be a string; got {type(effort).__name__}"
        )
    norm = effort.strip().lower()
    if norm not in VALID_REASONING_EFFORTS:
        raise ValueError(
            f"effort must be one of {', '.join(VALID_REASONING_EFFORTS)}; got {effort!r}"
        )
    return norm


def validate_base_url(url: str, *, field_name: str = "base_url") -> str:
    """Validate and normalize an HTTP(S) provider base URL."""
    if not isinstance(url, str):
        raise TypeError(f"{field_name} must be a string")
    cleaned = url.strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid {field_name}: {url!r}")
    return cleaned


def resolve_base_url(
    env_vars: tuple[str, ...],
    default_url: str,
    *,
    config_override: str | None = None,
) -> str:
    """Resolve base URL with precedence: env var > `synth.toml` override > provider default."""
    for env_name in env_vars:
        raw = os.environ.get(env_name, "").strip()
        if raw:
            return raw.rstrip("/")
    if config_override is not None and config_override.strip():
        return config_override.strip().rstrip("/")
    return default_url.rstrip("/")


def split_model_spec(
    model_spec: str | None,
    *,
    provider_name: str,
    aliases: tuple[str, ...],
    default_model: str,
) -> tuple[str, str]:
    """Return `(canonical_model, raw_wire_model)` for a provider model specification."""
    if model_spec is None or not model_spec.strip():
        cleaned = default_model.strip()
    else:
        cleaned = model_spec.strip()
    low = cleaned.lower()
    if low == provider_name or low in aliases:
        cleaned = default_model.strip()
    if "/" in cleaned:
        prefix, wire = cleaned.split("/", 1)
        if not wire.strip():
            raise HillclimbError(
                f"Model name after {prefix}/ cannot be empty for provider {provider_name!r}"
            )
        return cleaned, wire.strip()
    return f"{provider_name}/{cleaned}", cleaned


def resolve_env_or_store(
    variables: tuple[str, ...],
    *,
    store_dir: Path | None = None,
) -> provider_auth.Credential | None:
    """Resolve the first configured credential from env, `~/.hillclimb`, cwd, or CLI stores."""
    target_dir = store_dir if store_dir is not None else hillclimb_home()
    cwd = Path.cwd()
    store_local_sources = {
        "environment",
        str(target_dir / provider_auth.SAVED_ENV),
        str(target_dir / ".env"),
    }
    cwd_local_sources = {
        "environment",
        str(cwd / provider_auth.SAVED_ENV),
        str(cwd / ".env"),
    }
    deferred: provider_auth.Credential | None = None
    for variable in variables:
        cred_store = provider_auth.resolve_key(variable, project=target_dir)
        if cred_store is not None:
            if cred_store.source in store_local_sources:
                return cred_store
            if deferred is None:
                deferred = cred_store
        if target_dir != cwd:
            cred_cwd = provider_auth.resolve_key(variable)
            if cred_cwd is not None:
                if cred_cwd.source in cwd_local_sources:
                    return cred_cwd
                if deferred is None:
                    deferred = cred_cwd
    return deferred


def persist_provider_key(
    provider_name: str,
    variable: str,
    api_key: str,
    *,
    auth_method: str,
    auth_hint: str,
    store_dir: Path | None = None,
) -> ProviderAuthStatus:
    """Persist an API key via `hillclimb.provider_auth` without ever echoing the secret."""
    if not isinstance(api_key, str):
        raise TypeError(f"Invalid {provider_name} API key: expected a string")
    cleaned = api_key.strip()
    if not cleaned:
        raise ValueError(f"Invalid {provider_name} API key: key must be non-empty")
    target_dir = store_dir if store_dir is not None else hillclimb_home()
    target_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        saved_path = provider_auth.save_key(target_dir, variable, cleaned)
    except ValueError as exc:
        raise ValueError(
            f"Invalid {provider_name} API key format; credential was not saved"
        ) from exc

    verified = provider_auth.resolve_key(variable, project=target_dir)
    if verified is None:
        raise HillclimbError(
            f"Saved {provider_name} credential to {saved_path}, but failed read-back check"
        )
    if verified.source == str(saved_path) and verified.key != cleaned:
        raise HillclimbError(
            f"Saved {provider_name} credential at {saved_path} mismatched on read-back"
        )
    detail = f"Saved {variable} to {saved_path}"
    if verified.source == "environment":
        detail = (
            f"Saved {variable} to {saved_path} "
            f"(current environment {variable} takes precedence)"
        )
    return ProviderAuthStatus(
        provider=provider_name,
        connected=True,
        status="connected",
        auth_method=auth_method,
        auth_hint=auth_hint,
        detail=detail,
    )


def check_store_auth(
    provider_name: str,
    variables: tuple[str, ...],
    *,
    auth_method: str,
    auth_hint: str,
    missing_detail: str | None = None,
    store_dir: Path | None = None,
) -> ProviderAuthStatus:
    """Inspect credential availability for a provider without exposing any secret."""
    try:
        cred = resolve_env_or_store(variables, store_dir=store_dir)
    except ValueError as exc:
        return ProviderAuthStatus(
            provider=provider_name,
            connected=False,
            status="unavailable",
            auth_method=auth_method,
            auth_hint=auth_hint,
            detail=str(exc),
        )
    if cred is None:
        return ProviderAuthStatus(
            provider=provider_name,
            connected=False,
            status="disconnected",
            auth_method=auth_method,
            auth_hint=auth_hint,
            detail=missing_detail or f"Set {auth_hint}",
        )
    return ProviderAuthStatus(
        provider=provider_name,
        connected=True,
        status="connected",
        auth_method=auth_method,
        auth_hint=auth_hint,
        detail=f"Configured via {cred.source}",
    )


def require_store_key(
    provider_name: str,
    variables: tuple[str, ...],
    *,
    model_label: str,
    missing_hint: str,
    store_dir: Path | None = None,
) -> str:
    """Resolve a provider API key or fail closed with an informative `HillclimbError`."""
    try:
        cred = resolve_env_or_store(variables, store_dir=store_dir)
    except ValueError as exc:
        raise HillclimbError(
            f"Invalid {provider_name} credential store for {model_label!r}: {exc}"
        ) from exc
    if cred is None or not cred.key.strip():
        raise HillclimbError(f"Missing {missing_hint} for {model_label!r}")
    return cred.key.strip()


def validate_timeout_seconds(timeout_seconds: float) -> float:
    """Validate that `timeout_seconds` is a finite positive number."""
    if (
        not isinstance(timeout_seconds, (int, float))
        or isinstance(timeout_seconds, bool)
        or not math.isfinite(float(timeout_seconds))
        or float(timeout_seconds) <= 0.0
    ):
        raise ValueError(
            f"timeout_seconds must be a positive finite number; got {timeout_seconds!r}"
        )
    return float(timeout_seconds)


def optional_finite_float(value: object) -> float | None:
    """Return `float(value)` if `value` is a finite int/float (excluding bool), else `None`."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    converted = float(value)
    return converted if math.isfinite(converted) else None


def format_usd_quota_summary(
    used_usd: float | None,
    limit_usd: float | None,
    remaining_usd: float | None,
) -> str | None:
    """Format measured USD quota/balance figures, returning `None` if nothing was measured."""
    if used_usd is not None and limit_usd is not None and remaining_usd is not None:
        return f"${used_usd:.2f} / ${limit_usd:.2f} (${remaining_usd:.2f} left)"
    if limit_usd is not None and remaining_usd is not None:
        return f"${remaining_usd:.2f} / ${limit_usd:.2f} left"
    if remaining_usd is not None:
        return f"${remaining_usd:.2f} left"
    if used_usd is not None:
        return f"${used_usd:.2f} used (no limit)"
    return None


_SAFE_PROBE_HEADER_PREFIXES: tuple[str, ...] = (
    "x-ratelimit-",
    "ratelimit-",
    "openai-",
    "anthropic-",
)
_SAFE_PROBE_HEADERS: frozenset[str] = frozenset({"retry-after", "content-type"})


def extract_rate_limit_detail(headers: Mapping[str, str]) -> str | None:
    """Extract concise non-secret rate-limit remaining/limit telemetry from HTTP headers."""
    parts: list[str] = []
    for unit, rem_keys, lim_keys in (
        (
            "req",
            ("x-ratelimit-remaining-requests", "ratelimit-remaining"),
            ("x-ratelimit-limit-requests", "ratelimit-limit"),
        ),
        (
            "tok",
            ("x-ratelimit-remaining-tokens",),
            ("x-ratelimit-limit-tokens",),
        ),
    ):
        rem = next((headers[k].strip() for k in rem_keys if headers.get(k, "").strip()), None)
        lim = next((headers[k].strip() for k in lim_keys if headers.get(k, "").strip()), None)
        if rem is not None and lim is not None:
            parts.append(f"{rem}/{lim} {unit}")
        elif rem is not None:
            parts.append(f"{rem} {unit} left")
    return " · ".join(parts) if parts else None


def probe_http_get(
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    timeout_seconds: float = 2.5,
) -> HttpProbeResult:
    """Perform a bounded, fail-soft HTTP GET probe without exposing secrets or raw error text."""
    timeout = validate_timeout_seconds(timeout_seconds)
    clean_url = validate_base_url(url, field_name="probe_url")
    try:
        with httpx.Client(
            timeout=timeout,
            trust_env=False,
            follow_redirects=False,
        ) as client:
            response = client.get(clean_url, headers=dict(headers or {}))
    except httpx.TimeoutException:
        return HttpProbeResult(ok=False, error="timed out")
    except httpx.RequestError:
        return HttpProbeResult(ok=False, error="unreachable")

    safe_headers = {
        k.lower(): v
        for k, v in response.headers.items()
        if k.lower().startswith(_SAFE_PROBE_HEADER_PREFIXES)
        or k.lower() in _SAFE_PROBE_HEADERS
    }
    parsed_json: Any = None
    if response.content:
        try:
            parsed_json = response.json()
        except ValueError:
            parsed_json = None
    if not response.is_success:
        return HttpProbeResult(
            ok=False,
            status_code=response.status_code,
            payload=parsed_json,
            headers=safe_headers,
            error=f"HTTP {response.status_code}",
        )
    return HttpProbeResult(
        ok=True,
        status_code=response.status_code,
        payload=parsed_json,
        headers=safe_headers,
    )
