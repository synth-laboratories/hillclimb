"""Resolve a text turn across an ordered, configured provider fleet."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from . import provider_auth, subscription
from .provider_policy import FLEET_ROUTE_KEYS, is_subscription, require_approved

__all__ = [
    "ProviderRoute",
    "QuotaWindow",
    "RouteDecision",
    "respond",
]

SUBSCRIPTION_ROUTES = (
    "chatgpt-subscription",
    "claude-subscription",
    "gemini-subscription",
)
_FALLBACK_CODES = frozenset(
    {
        "not_installed",
        "provider_not_configured",
        "provider_quota_exhausted",
        "subscription_not_signed_in",
        # agy's status could not be read (typed cause in detail): try the next subscription
        # route; a metered route still needs `metered_fallback`.
        "subscription_status_unavailable",
        "subscription_plan_ineligible",
        "subscription_terms_unverified",
        "delegated_subscription_restricted",
    }
)
# Exact direct-provider host allowlist shared with
# `hillclimb-proxy/src/meter.rs::DIRECT_PROVIDER_HOSTS`.
# Only these direct upstream providers refuse HTTP 429 before any completion runs.
# Gateways (`openrouter`, `openai_compat`, `synth`, `shoal`) and unverified hosts
# (`fireworks`, `together`) are intentionally excluded and stay fail-closed in doubt.
_DIRECT_PROVIDER_HOSTS = frozenset(
    {
        "api.openai.com",
        "api.anthropic.com",
        "api.morphllm.com",
        "api.reflection.ai",
        "generativelanguage.googleapis.com",
        "api.groq.com",
        "api.x.ai",
        "api.deepseek.com",
        "api.cerebras.ai",
        "chatgpt.com",
    }
)
_DIRECT_API_PROVIDERS = frozenset(
    name
    for name, auth in provider_auth.PROVIDERS.items()
    if (urlsplit(auth.default_base_url).hostname or "").lower() in _DIRECT_PROVIDER_HOSTS
)
_USAGE_FIELDS = (
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "input_tokens",
    "output_tokens",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
    "cost",
    "cost_micros",
)


class _ZeroChargeSubscriptionError(subscription.SubscriptionError):
    """Pre-completion refusal proven to carry zero provider charge (releases reservation)."""


def _response_reports_usage_or_cost(response: httpx.Response) -> bool:
    """Return True if an HTTP error response reports any token usage or explicit charge."""
    if not response.content or not response.content.strip():
        return False
    try:
        payload = response.json()
    except ValueError:
        return False
    if not isinstance(payload, dict):
        return False
    if payload.get("cost") is not None or payload.get("cost_micros") is not None:
        return True
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return False
    return any(usage.get(field) is not None for field in _USAGE_FIELDS)


@dataclass(frozen=True, slots=True)
class ProviderRoute:
    provider: str
    model: str

    @property
    def route_key(self) -> str:
        """Availability identity: a provider that is unavailable is skipped for the turn."""
        return self.provider

    def __post_init__(self) -> None:
        require_approved(self.provider, site="provider fleet route")
        if self.provider not in FLEET_ROUTE_KEYS or (
            self.provider not in {*provider_auth.PROVIDERS, *SUBSCRIPTION_ROUTES}
        ):
            raise ValueError(f"Unknown inference provider {self.provider!r}")
        if not self.model.strip() or self.model != self.model.strip():
            raise ValueError(
                "Route model must be nonempty and have no surrounding whitespace"
            )


@dataclass(frozen=True, slots=True)
class QuotaWindow:
    """An observed percent used in one active account window."""

    used_percent: float
    resets_at: int

    def __post_init__(self) -> None:
        if not 0 <= self.used_percent <= 100 or self.resets_at <= 0:
            raise ValueError(
                "Quota requires a percentage in [0, 100] and positive reset time"
            )


@dataclass(frozen=True, slots=True)
class RouteDecision:
    route: ProviderRoute
    state: str
    resets_at: int | None = None


async def respond(
    routes: Sequence[ProviderRoute],
    prompt: str,
    *,
    timeout_seconds: float,
    work_dir: Path,
    quota: Mapping[str, Sequence[QuotaWindow]] | None = None,
    quota_used_percent_limit: float = 100,
    on_route: Callable[[RouteDecision], None] | None = None,
    on_receipt: Callable[[dict[str, Any]], None] | None = None,
    reserve_spend: Callable[[str], str | None] | None = None,
    settle_spend: Callable[[str | None, str, dict[str, Any] | None], None]
    | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    metered_fallback: bool = False,
) -> dict[str, Any]:
    """Run one text turn, falling back only after definitive unavailability.

    The caller supplies provider quota observations from its meter authority and can
    persist each routing decision through `on_route`. Unobserved quota remains unknown.
    Once a subscription route is unavailable, a later metered route is never started
    unless `metered_fallback` is set; the subscription's typed failure is raised instead.
    """
    if (
        not routes
        or not 0 < timeout_seconds <= 3600
        or not 0 <= quota_used_percent_limit <= 100
    ):
        raise subscription.SubscriptionError("invalid_fleet_request")
    if not prompt or len(prompt.encode()) > 256 * 1024:
        raise subscription.SubscriptionError("invalid_fleet_request")

    clock = asyncio.get_running_loop().time
    deadline = clock() + timeout_seconds
    latest_failure: subscription.SubscriptionError | None = None
    unavailable: dict[str, subscription.SubscriptionError] = {}
    subscription_failure: subscription.SubscriptionError | None = None
    for route in routes:
        if (
            subscription_failure is not None
            and not metered_fallback
            and not is_subscription(route.provider)
        ):
            raise subscription_failure
        remaining = deadline - clock()
        if remaining <= 0:
            raise subscription.SubscriptionError("provider_deadline_exceeded")
        if failure := unavailable.get(route.route_key):
            if on_route is not None:
                on_route(RouteDecision(route, failure.code, failure.resets_at))
            latest_failure = failure
            if is_subscription(route.provider):
                subscription_failure = failure
            continue
        windows = quota.get(route.provider, ()) if quota is not None else ()
        now = datetime.now(timezone.utc).timestamp()
        resets_at = max(
            (
                window.resets_at
                for window in windows
                if window.resets_at > now
                and window.used_percent >= quota_used_percent_limit
            ),
            default=None,
        )
        if resets_at is not None:
            latest_failure = subscription.SubscriptionError(
                "provider_quota_exhausted",
                resets_at=resets_at,
            )
            if on_route is not None:
                on_route(RouteDecision(route, latest_failure.code, resets_at))
            if is_subscription(route.provider):
                subscription_failure = latest_failure
            continue
        if on_route is not None:
            on_route(RouteDecision(route, "attempted"))
        claim = reserve_spend(route.provider) if reserve_spend is not None else None
        # Settle the reservation exactly once, whatever ends the call (cancellation and
        # unexpected errors included): an open lease would count as exposure forever.
        settled = False
        try:
            try:
                async with asyncio.timeout(remaining):
                    if route.provider in SUBSCRIPTION_ROUTES:
                        result = await subscription.respond(
                            prompt,
                            provider=route.provider,
                            model=route.model,
                            timeout_seconds=remaining,
                            work_dir=work_dir,
                        )
                    else:
                        result = await _api_turn(
                            route, prompt, work_dir, remaining, transport
                        )
            except TimeoutError as error:
                settled = True
                if settle_spend is not None:
                    settle_spend(claim, route.provider, None)
                failure = subscription.SubscriptionError("provider_deadline_exceeded")
                if on_route is not None:
                    on_route(RouteDecision(route, failure.code))
                raise failure from error
            except subscription.SubscriptionError as error:
                settled = True
                if settle_spend is not None:
                    zero_receipt = (
                        {"charge_micros": 0}
                        if claim is not None and isinstance(error, _ZeroChargeSubscriptionError)
                        else None
                    )
                    settle_spend(claim, route.provider, zero_receipt)
                if on_route is not None:
                    on_route(RouteDecision(route, error.code, error.resets_at))
                if error.code not in _FALLBACK_CODES:
                    raise
                unavailable[route.route_key] = error
                latest_failure = error
                if is_subscription(route.provider):
                    subscription_failure = error
                continue
            settled = True
            if settle_spend is not None:
                settle_spend(claim, route.provider, result)
            elif on_receipt is not None:
                on_receipt(result)
            if on_route is not None:
                on_route(RouteDecision(route, "completed"))
            return result
        finally:
            if not settled and settle_spend is not None:
                settle_spend(claim, route.provider, None)

    assert latest_failure is not None
    raise latest_failure


def _retry_at(response: httpx.Response) -> int | None:
    header = response.headers.get("Retry-After")
    if header is None:
        return None
    if header.isascii() and header.isdecimal() and len(header) <= 9:
        return math.ceil(datetime.now(timezone.utc).timestamp()) + int(header)
    try:
        value = parsedate_to_datetime(header)
    except (ValueError, TypeError, OverflowError):
        return None
    return int(value.timestamp()) if value.tzinfo is not None else None


def _receipt_micros(usage: dict) -> int | None:
    value = usage.get("cost")
    if not isinstance(value, (str, int, float)) or type(value) is bool:
        return None
    try:
        dollars = Decimal(str(value))
    except InvalidOperation:
        return None
    if not dollars.is_finite() or not 0 <= dollars <= Decimal(2**63 - 1) / 1_000_000:
        return None
    return round(dollars * 1_000_000)


def _explicit_micros(usage: dict) -> int | None:
    value = usage.get("cost_micros")
    return value if type(value) is int and 0 <= value <= 2**63 - 1 else None


async def _api_turn(
    route: ProviderRoute,
    prompt: str,
    work_dir: Path,
    timeout: float,
    transport: httpx.AsyncBaseTransport | None,
) -> dict[str, Any]:
    provider = provider_auth.PROVIDERS[route.provider]
    credential = provider_auth.resolve_project_key(provider, project=work_dir)
    if credential is None:
        raise _ZeroChargeSubscriptionError("provider_not_configured")
    if route.provider == "anthropic":
        url = f"{provider.default_base_url}/messages"
        headers = provider_auth.auth_headers(provider, credential)
        body = {
            "model": route.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 4096,
        }
    else:
        url = f"{provider.default_base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {credential.key}"}
        body = {"model": route.model, "messages": [{"role": "user", "content": prompt}]}
    try:
        async with httpx.AsyncClient(
            timeout=timeout,
            trust_env=False,
            follow_redirects=False,
            transport=transport,
        ) as client:
            response = await client.post(url, headers=headers, json=body)
    except httpx.TimeoutException:
        raise subscription.SubscriptionError("provider_deadline_exceeded") from None
    except httpx.RequestError:
        raise subscription.SubscriptionError("provider_request_in_doubt") from None
    if response.status_code == 429:
        resets_at = _retry_at(response)
        if route.provider in _DIRECT_API_PROVIDERS and not _response_reports_usage_or_cost(response):
            raise _ZeroChargeSubscriptionError(
                "provider_quota_exhausted", resets_at=resets_at
            )
        raise subscription.SubscriptionError(
            "provider_quota_exhausted", resets_at=resets_at
        )
    if response.status_code in (401, 403):
        raise subscription.SubscriptionError("provider_auth_failed")
    if not response.is_success:
        raise subscription.SubscriptionError("provider_request_failed")
    try:
        payload = response.json()
        if route.provider == "anthropic":
            text = "\n".join(
                block["text"] for block in payload["content"] if block["type"] == "text"
            )
        else:
            text = payload["choices"][0]["message"]["content"]
        if not isinstance(text, str) or not text:
            raise ValueError("Missing response text")
        usage = payload.get("usage")
        if not isinstance(usage, dict):
            usage = {}
    except (KeyError, IndexError, AttributeError, TypeError, ValueError):
        raise subscription.SubscriptionError("invalid_provider_response") from None
    fields = (
        {
            "input_tokens": "input_tokens",
            "output_tokens": "output_tokens",
            "cached_input_tokens": "cache_read_input_tokens",
        }
        if route.provider == "anthropic"
        else {"input_tokens": "prompt_tokens", "output_tokens": "completion_tokens"}
    )
    token_usage = {
        name: usage[field]
        if type(usage.get(field)) is int and usage[field] >= 0
        else None
        for name, field in fields.items()
    }
    return {
        "schema_version": "hillclimb.provider-turn.v1",
        "provider": route.provider,
        "model": route.model,
        "text": text,
        "charge_micros": _receipt_micros(usage)
        if route.provider == "openrouter"
        else _explicit_micros(usage),
        "usage": token_usage,
    }
