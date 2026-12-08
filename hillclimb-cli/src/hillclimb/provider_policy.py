"""The approved inference provider fleet: the one source of truth for routable keys.

Owner policy (Dec 7, SYN-6327/SYN-6470/SYN-6471): Hillclimb routes model turns to
exactly five provider families, with no indirect fallback to anything else.

    family                 route keys              surface
    chatgpt-subscription   chatgpt-subscription    fleet/roster (official Codex CLI)
                           chatgpt, codex          optimizer.toml proposer (Codex OAuth)
    synth                  synth, shoal            Synth inference via Shoal
    gemini                 gemini-subscription     fleet/roster (Antigravity CLI `agy`, signed
                                                   in; owner ruling Dec 7: subscription only)
    morph                  morph                   Morph first-party API
    reflection             reflection              Reflection Beam

Credential routes the owner chose (Dec 7): subscriptions for ChatGPT/Codex, Gemini and
Synth (the signed-in Synth account, `~/.config/synth/credentials.json`); API keys for
Morph and Reflection.

Gemini has no API-key, Vertex AI or batch route (owner ruling Dec 7: "we dont use
gemini api. use gemini agy sub."): only `gemini-*` model ids run, through `agy`.

Every other key (openrouter, anthropic, groq, fireworks, together, xai, openai,
openai_compat, claude-subscription, gemini, google) may keep credentials or
batch adapters elsewhere but is refused with `provider_not_approved` wherever a
route is constructed. `chatgpt-subscription` (with its `chatgpt`/`codex` keys) and
`gemini-subscription` are subscription routes; all others are metered, so a subscription
route that is unavailable never starts one of them unless the route list sets
`metered_fallback`. The `agy` sign-in and quota windows gate the Gemini route.

This module has no package imports so any route-construction site can use it.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

__all__ = [
    "APPROVED_PROVIDERS",
    "FLEET_ROUTE_KEYS",
    "SUBSCRIPTION_PROVIDERS",
    "ProviderNotApproved",
    "is_subscription",
    "require_approved",
]

APPROVED_PROVIDERS: Mapping[str, str] = MappingProxyType(
    {
        "chatgpt-subscription": "chatgpt-subscription",
        "chatgpt": "chatgpt-subscription",
        "codex": "chatgpt-subscription",
        "synth": "synth",
        "shoal": "synth",
        "gemini-subscription": "gemini",
        "morph": "morph",
        "reflection": "reflection",
    }
)
# Keys a provider fleet route (`ProviderRoute`, role roster, `inference respond`) uses.
FLEET_ROUTE_KEYS = frozenset(
    {"chatgpt-subscription", "gemini-subscription", "synth", "shoal", "morph", "reflection"}
)
# One canonical key per approved family, for fix-it messages.
APPROVED_FAMILY_KEYS = ("chatgpt-subscription", "gemini-subscription", "synth", "morph", "reflection")
# Named explicitly: the family alone cannot say which keys are subscriptions.
SUBSCRIPTION_PROVIDERS = frozenset({"chatgpt-subscription", "chatgpt", "codex", "gemini-subscription"})


class ProviderNotApproved(ValueError):
    """A route names a provider outside the approved fleet."""

    code = "provider_not_approved"

    def __init__(self, provider: str, *, site: str) -> None:
        self.provider = provider
        self.site = site
        self.allowed = tuple(APPROVED_PROVIDERS)
        super().__init__(
            f"provider_not_approved: {provider!r} is not an approved provider for {site}; "
            f"allowed: {', '.join(self.allowed)}"
        )

    @property
    def next_action(self) -> str:
        return (
            f"Use an approved provider instead of {self.provider!r}: "
            f"{', '.join(APPROVED_FAMILY_KEYS)}; see hillclimb providers --json"
        )


def require_approved(provider: str, *, site: str) -> str:
    """Return the provider's approved family or raise `ProviderNotApproved`."""
    family = APPROVED_PROVIDERS.get(provider)
    if family is None:
        raise ProviderNotApproved(provider, site=site)
    return family


def is_subscription(provider: str) -> bool:
    return provider in SUBSCRIPTION_PROVIDERS
