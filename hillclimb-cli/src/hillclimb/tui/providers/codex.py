"""ChatGPT Codex subscription OAuth provider adapter (`codex/gpt-6.1-terra`).

Requires ChatGPT Codex CLI subscription authentication (`~/.codex/auth.json` via
`codex login`). Never accepts or reads `OPENAI_API_KEY` / API-key credentials.
"""

from __future__ import annotations

import base64
import json
import os
import stat
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any

from ...autoresearch.pricing import validate_allowed_model
from ...client import HillclimbError
from ...model_context import CODEX_TERRA_CONTEXT_WINDOW
from ...provider_auth import codex_auth_path, resolve_codex_oauth
from .base import (
    ProviderAuthStatus,
    ProviderLimitStatus,
    ProviderRoute,
    optional_finite_float,
    probe_http_get,
    split_model_spec,
    validate_effort,
    validate_timeout_seconds,
)

__all__ = ["CHATGPT_CODEX_ORIGIN", "CodexProvider"]

CHATGPT_CODEX_ORIGIN = "https://chatgpt.com/backend-api/codex"
_CHATGPT_WHAM_USAGE_URL = "https://chatgpt.com/backend-api/wham/usage"
_AUTH_METHOD = "chatgpt_oauth"
_AUTH_HINT = "codex login (~/.codex/auth.json)"
_KNOWN_PLANS: Mapping[str, str] = {
    "plus": "Plus",
    "pro": "Pro",
    "team": "Team",
    "enterprise": "Enterprise",
    "free": "Free",
    "edu": "Edu",
    "business": "Business",
    "go": "Go",
}


def _format_plan_name(raw: object) -> str | None:
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned or len(cleaned) > 32 or "\n" in cleaned or "\r" in cleaned:
        return None
    low = cleaned.lower()
    for prefix in ("chatgpt_", "chatgpt-"):
        if low.startswith(prefix):
            cleaned = cleaned[len(prefix) :].strip()
            low = cleaned.lower()
            break
    if not cleaned:
        return None
    return _KNOWN_PLANS.get(low, cleaned.title() if cleaned.islower() else cleaned)


def _plan_from_jwt(token: object) -> str | None:
    if not isinstance(token, str):
        return None
    parts = token.strip().split(".")
    if len(parts) != 3 or not parts[1]:
        return None
    payload_b64 = parts[1] + ("=" * (-len(parts[1]) % 4))
    try:
        decoded = base64.urlsafe_b64decode(payload_b64.encode("ascii"))
        claims = json.loads(decoded.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None
    if not isinstance(claims, Mapping):
        return None
    auth_claim = claims.get("https://api.openai.com/auth")
    if isinstance(auth_claim, Mapping):
        plan = _format_plan_name(
            auth_claim.get("chatgpt_plan_type") or auth_claim.get("plan_type")
        )
        if plan:
            return plan
    return _format_plan_name(
        claims.get("chatgpt_plan_type") or claims.get("plan_type") or claims.get("plan")
    )


def _read_codex_auth_metadata() -> tuple[str | None, str | None]:
    """Extract non-secret plan name and optional `account_id` header from `auth.json`."""
    path = codex_auth_path().expanduser()
    try:
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        with os.fdopen(os.open(path, flags), encoding="utf-8") as stream:
            info = os.fstat(stream.fileno())
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_uid != os.getuid()
                or info.st_mode & 0o077
                or info.st_size > 65_536
            ):
                return None, None
            doc = json.loads(stream.read())
    except (OSError, ValueError):
        return None, None
    if not isinstance(doc, Mapping):
        return None, None

    tokens = doc.get("tokens") if isinstance(doc.get("tokens"), Mapping) else {}
    oauth = doc.get("oauth") if isinstance(doc.get("oauth"), Mapping) else {}

    account_id: str | None = None
    for candidate in (
        tokens.get("account_id"),
        doc.get("account_id"),
        oauth.get("account_id"),
    ):
        if isinstance(candidate, str) and candidate.strip() and "\n" not in candidate:
            account_id = candidate.strip()
            break

    plan: str | None = None
    for candidate in (
        doc.get("chatgpt_plan_type"),
        doc.get("plan_type"),
        doc.get("plan"),
        tokens.get("chatgpt_plan_type"),
        tokens.get("plan_type"),
        oauth.get("plan_type"),
    ):
        plan = _format_plan_name(candidate)
        if plan:
            break
    if plan is None:
        for jwt_candidate in (
            tokens.get("id_token"),
            doc.get("id_token"),
            tokens.get("access_token"),
            doc.get("access_token"),
            oauth.get("access_token"),
        ):
            plan = _plan_from_jwt(jwt_candidate)
            if plan:
                break
    return plan, account_id


def _format_window_part(
    window: object,
    *,
    default_label: str,
) -> tuple[str | None, str | None]:
    if not isinstance(window, Mapping):
        return None, None
    rem_pct = optional_finite_float(window.get("remaining_percent"))
    if rem_pct is None:
        used_pct = optional_finite_float(window.get("used_percent"))
        if used_pct is not None:
            rem_pct = 100.0 - used_pct
    if rem_pct is None:
        return None, None
    rem_pct = max(0.0, min(100.0, rem_pct))

    sec = optional_finite_float(window.get("limit_window_seconds"))
    label = default_label
    if sec is not None and sec > 0:
        sec_int = round(sec)
        if sec_int == 604800:
            label = "wk"
        elif sec_int % 86400 == 0:
            label = f"{sec_int // 86400}d"
        elif sec_int % 3600 == 0:
            label = f"{sec_int // 3600}h"

    pct_text = (
        f"{round(rem_pct):.0f}%"
        if abs(rem_pct - round(rem_pct)) < 0.05
        else f"{rem_pct:.1f}%"
    )
    raw_reset = window.get("reset_at")
    reset_ts = optional_finite_float(raw_reset)
    reset_iso: str | None = None
    if reset_ts is not None and reset_ts > 0:
        reset_iso = datetime.fromtimestamp(reset_ts, tz=UTC).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
    elif isinstance(raw_reset, str) and raw_reset.strip():
        reset_iso = raw_reset.strip()
    return f"{pct_text} {label}", reset_iso


@dataclass(frozen=True, slots=True)
class CodexProvider:
    """Adapter for ChatGPT Codex subscription models over the Codex Responses endpoint."""

    name: str = "codex"
    aliases: tuple[str, ...] = ("chatgpt",)
    default_model: str = "codex/gpt-6.1-terra"
    default_effort: str = "low"
    available_models: tuple[str, ...] = (
        "codex/gpt-6.1-terra",
        "codex/gpt-5-mini",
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
    ) -> CodexProvider:
        """Return a configured copy honoring `synth.toml` overrides (subscription origin only)."""
        if base_url is not None and base_url.strip().rstrip("/") != CHATGPT_CODEX_ORIGIN:
            raise HillclimbError(
                "ChatGPT Codex OAuth requires the ChatGPT subscription endpoint "
                f"({CHATGPT_CODEX_ORIGIN}), never an API endpoint."
            )
        return replace(
            self,
            default_model=default_model,
            default_effort=validate_effort(default_effort),
            base_url_override=CHATGPT_CODEX_ORIGIN if base_url else None,
        )

    def matches_model(self, model_spec: str) -> bool:
        """Return True for `codex/*`, `chatgpt/*`, `gpt-*`, `o3*`, `o4*`, or aliases."""
        cleaned = (model_spec or "").strip()
        if not cleaned:
            return False
        low = cleaned.lower()
        return (
            low == self.name
            or low in self.aliases
            or low.startswith(("codex/", "chatgpt/", "gpt-", "o3", "o4"))
        )

    def check_auth(self) -> ProviderAuthStatus:
        """Check ChatGPT Codex OAuth subscription login (`~/.codex/auth.json`), never API keys."""
        try:
            cred = resolve_codex_oauth()
        except ValueError as exc:
            return ProviderAuthStatus(
                provider=self.name,
                connected=False,
                status="disconnected",
                auth_method=_AUTH_METHOD,
                auth_hint=_AUTH_HINT,
                detail=str(exc),
            )
        if cred is not None:
            return ProviderAuthStatus(
                provider=self.name,
                connected=True,
                status="connected",
                auth_method=_AUTH_METHOD,
                auth_hint=_AUTH_HINT,
                detail=cred.source,
            )
        return ProviderAuthStatus(
            provider=self.name,
            connected=False,
            status="disconnected",
            auth_method=_AUTH_METHOD,
            auth_hint=_AUTH_HINT,
            detail=f"Not logged in ({codex_auth_path()} missing or empty); run `codex login`",
        )

    def check_limits(self, timeout_seconds: float = 2.5) -> ProviderLimitStatus:
        """Read ChatGPT Codex subscription plan and probe `/backend-api/wham/usage` fail-softly."""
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
            cred = resolve_codex_oauth()
        except ValueError as exc:
            return ProviderLimitStatus(
                provider=self.name,
                available=False,
                summary="—",
                detail=str(exc),
            )
        if cred is None:
            return ProviderLimitStatus(
                provider=self.name,
                available=False,
                summary="—",
                detail=auth.detail,
            )

        plan_from_auth, account_id = _read_codex_auth_metadata()
        headers = {
            "Authorization": f"Bearer {cred.key}",
            "Accept": "application/json",
        }
        if account_id:
            headers["ChatGPT-Account-Id"] = account_id

        res = probe_http_get(
            _CHATGPT_WHAM_USAGE_URL,
            headers=headers,
            timeout_seconds=timeout,
        )
        fallback_summary = (
            f"{plan_from_auth} · ChatGPT subscription"
            if plan_from_auth
            else "ChatGPT subscription"
        )
        if not res.ok or not isinstance(res.payload, Mapping):
            return ProviderLimitStatus(
                provider=self.name,
                available=False,
                summary=fallback_summary,
                plan=plan_from_auth,
                detail=res.error or "ChatGPT usage endpoint unavailable",
            )

        plan_label = (
            _format_plan_name(
                res.payload.get("plan_type")
                or res.payload.get("chatgpt_plan_type")
                or res.payload.get("plan")
            )
            or plan_from_auth
        )
        rate_limit = res.payload.get("rate_limit")
        window_parts: list[str] = []
        reset_at: str | None = None
        if isinstance(rate_limit, Mapping):
            for key, default_label in (
                ("primary_window", "5h"),
                ("secondary_window", "wk"),
            ):
                part, win_reset = _format_window_part(
                    rate_limit.get(key),
                    default_label=default_label,
                )
                if part is not None:
                    window_parts.append(part)
                if reset_at is None and win_reset is not None:
                    reset_at = win_reset

        if window_parts:
            summary = " · ".join([plan_label or "ChatGPT", *window_parts])
            return ProviderLimitStatus(
                provider=self.name,
                available=True,
                summary=summary,
                reset_at=reset_at,
                plan=plan_label,
                detail="ChatGPT Codex usage",
            )

        no_window_summary = (
            f"{plan_label} · ChatGPT subscription"
            if plan_label
            else "ChatGPT subscription"
        )
        return ProviderLimitStatus(
            provider=self.name,
            available=False,
            summary=no_window_summary,
            plan=plan_label,
            detail="ChatGPT usage returned no rate-limit windows",
        )

    def resolve_route(self, model_spec: str | None = None) -> ProviderRoute:
        """Resolve a ChatGPT Codex subscription route, rejecting API keys and forbidden Sol models."""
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

        try:
            cred = resolve_codex_oauth()
        except ValueError as exc:
            raise HillclimbError(str(exc)) from exc
        if cred is None:
            raise HillclimbError(
                f"ChatGPT Codex subscription login required for {canonical_model!r}; "
                f"run `codex login` ({_AUTH_HINT}). API keys are not accepted."
            )

        _, account_id = _read_codex_auth_metadata()
        headers = {"Originator": "hillclimb"}
        if account_id:
            headers["ChatGPT-Account-Id"] = account_id
        return ProviderRoute(
            provider=self.name,
            model=canonical_model,
            wire_model=wire_model,
            base_url=CHATGPT_CODEX_ORIGIN,
            api_key=cred.key,
            wire_api=self.wire_api,
            default_effort=self.default_effort,
            context_window=CODEX_TERRA_CONTEXT_WINDOW if wire_model.lower() == "gpt-6.1-terra" else None,
            extra_headers=headers,
        )

    def reasoning_payload(self, effort: str) -> dict[str, Any]:
        """Build Codex Responses API reasoning effort payload."""
        return {"reasoning": {"effort": validate_effort(effort)}}

    def save_credential(self, api_key: str) -> ProviderAuthStatus:
        """Reject API keys fail-closed; ChatGPT Codex requires subscription OAuth (`codex login`)."""
        del api_key
        raise HillclimbError(
            "ChatGPT / Codex does not accept API keys — authenticate via ChatGPT subscription "
            f"OAuth (`codex login` -> {codex_auth_path()})."
        )
