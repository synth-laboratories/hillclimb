"""Typed refusals for an `optimize` call whose proposer cannot run (J1)."""

from __future__ import annotations

from ..client import LaunchRefusal
from ..config_toml.compile import PROVIDER_DEFAULTS
from ..provider_auth import codex_auth_path, resolve_codex_oauth
from ..typed_errors import ErrorCode

__all__ = ["proposer_required", "require_codex_sign_in"]

_CHATGPT_ORIGIN = PROVIDER_DEFAULTS["chatgpt"][0]


def proposer_required() -> LaunchRefusal:
    return LaunchRefusal(
        ErrorCode.PROPOSER_REQUIRED,
        "Set a [proposer] model in optimizer.toml, e.g. model = \"chatgpt/gpt-6-luna\" (the "
        "ChatGPT subscription via `codex login`), or pass proposer_url= or a proposer= callable "
        "to optimize()",
        2,
    )


def require_codex_sign_in(upstream_origin: str) -> None:
    """Refuse a ChatGPT-subscription proposer before launch when Codex is not signed in."""
    if upstream_origin.rstrip("/") != _CHATGPT_ORIGIN:
        return
    if resolve_codex_oauth(codex_auth_path()) is None:
        raise LaunchRefusal(
            ErrorCode.SUBSCRIPTION_NOT_SIGNED_IN,
            "Run `codex login` and sign in with your ChatGPT subscription, then retry; or set "
            "[proposer] provider in optimizer.toml to another approved provider",
            3,
        )
