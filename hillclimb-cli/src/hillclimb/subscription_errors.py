"""Exit codes and fix-it next actions for typed `SubscriptionError` codes.

A config fault (bad `.hillclimb/providers.toml`, a vendor CLI that is not installed) is
exit 2 with a fix-it action; only transient faults keep the retryable exit 75. Each
action names the vendor CLI the route actually runs, never a generic "retry".
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

from .typed_errors import ErrorCode

__all__ = ["SUBSCRIPTION_EXIT_CODES", "subscription_exit_code", "subscription_next_action"]

SUBSCRIPTION_EXIT_CODES: Mapping[str, int] = MappingProxyType({
    "invalid_subscription_request": 2,
    ErrorCode.PROVIDER_CONFIG_INVALID: 2,
    ErrorCode.NOT_INSTALLED: 2,
    ErrorCode.SUBSCRIPTION_NOT_SIGNED_IN: 3,
    "subscription_quota_exhausted": 4,
    "subscription_turn_failed": 5,
})

# provider -> (CLI name, install action, sign-in action)
_VENDOR_CLI: Mapping[str, tuple[str, str, str]] = MappingProxyType({
    "chatgpt-subscription": (
        "codex",
        "Install the Codex CLI and run `codex login` with your ChatGPT subscription; then retry",
        "Run `codex login` and sign in with your ChatGPT subscription; then retry",
    ),
    "claude-subscription": (
        "claude",
        "Install the Claude Code CLI and run `claude auth login`; then retry",
        "Run `claude auth login` and sign in with your Claude subscription; then retry",
    ),
    "gemini-subscription": (
        "agy",
        "Install the agy (Antigravity) CLI and sign in with your Google subscription; then retry",
        "Run `agy` and sign in with your Google subscription when prompted; then retry",
    ),
})

_PROVIDERS_TOML_ACTION = (
    "Fix .hillclimb/providers.toml: it must hold only a [subscriptions] table whose one allowed "
    "key is claude_commercial_terms_accepted (bool); delete retired keys such as "
    "gemini_code_assist_project; then retry"
)

_CODE_ACTIONS: Mapping[str, str] = MappingProxyType({
    ErrorCode.PROVIDER_CONFIG_INVALID: _PROVIDERS_TOML_ACTION,
    "invalid_subscription_request": (
        "Send a non-empty prompt (at most 256 KiB), a model id and a timeout of 1-3600 seconds"
    ),
    "subscription_status_unavailable": (
        "agy usage could not report the Gemini subscription status (see cause); a provider "
        "fleet falls back to its next subscription route. Run `agy usage` to diagnose, then retry"
    ),
    "provider_model_not_allowed": "Use a gemini-* model id for the gemini-subscription route",
    "subscription_quota_exhausted": "Wait for the subscription quota to reset (see resets_at), then retry",
    "provider_quota_exhausted": "Wait for the provider quota to reset (see resets_at), then retry",
    "subscription_deadline_exceeded": "Raise --timeout-seconds or retry when the vendor CLI is responsive",
    "provider_deadline_exceeded": "Raise --timeout-seconds or retry when the provider is responsive",
    "subscription_output_schema_unsupported": "Drop the output schema; only chatgpt-subscription supports it",
    "delegated_subscription_restricted": (
        "Accept the Claude commercial terms in .hillclimb/providers.toml before routing to claude-subscription"
    ),
    "invalid_subscription_provider": (
        "Use chatgpt-subscription or gemini-subscription (see hillclimb providers --json)"
    ),
})


def subscription_exit_code(code: str) -> int:
    return SUBSCRIPTION_EXIT_CODES.get(code, 75)


def subscription_next_action(code: str, provider: str | None) -> str:
    vendor = _VENDOR_CLI.get(provider or "")
    if vendor is not None and code == ErrorCode.NOT_INSTALLED:
        return vendor[1]
    if vendor is not None and code == ErrorCode.SUBSCRIPTION_NOT_SIGNED_IN:
        return vendor[2]
    if code in _CODE_ACTIONS:
        return _CODE_ACTIONS[code]
    if code in (ErrorCode.NOT_INSTALLED, ErrorCode.SUBSCRIPTION_NOT_SIGNED_IN):
        return "Run hillclimb providers --json and follow login_command for the route's provider; then retry"
    return "Check hillclimb providers --json for the route's provider state, then retry"
