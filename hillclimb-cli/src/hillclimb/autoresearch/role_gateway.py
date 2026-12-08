"""Adapter from native autoresearch role requests to the configured provider fleet."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from ..provider_policy import ProviderNotApproved
from .role_roster import OperatorRole, RoleModelRoster, RoleRosterError

if TYPE_CHECKING:
    from fastapi import FastAPI

    from ..operator_spend import SpendReceiptSink
    from ..provider_fleet import QuotaWindow, RouteDecision

__all__ = [
    "bind_native_campaign",
    "native_role_gateway_app",
    "native_role_prompt",
    "respond_to_native_role",
]


_QUOTA_REFRESH_SECONDS = 60


def native_role_prompt(body: Mapping[str, object]) -> tuple[OperatorRole, str]:
    """Select the role from the trusted native envelope and preserve both prompt messages."""
    messages = body.get("messages")
    if not isinstance(messages, list) or len(messages) != 2:
        raise RoleRosterError(
            "native role request requires one system and one user message"
        )
    contents: list[str] = []
    for message, expected_role in zip(messages, ("system", "user"), strict=True):
        if not isinstance(message, Mapping) or message.get("role") != expected_role:
            raise RoleRosterError(
                f"native role request is missing the {expected_role} message"
            )
        content = message.get("content")
        if not isinstance(content, str) or not content:
            raise RoleRosterError(
                f"native role request has empty {expected_role} content"
            )
        contents.append(content)
    try:
        specification = json.loads(contents[1])
    except ValueError as error:
        raise RoleRosterError("invalid native role specification") from error
    if not isinstance(specification, dict) or not isinstance(
        specification.get("input"), dict
    ):
        raise RoleRosterError("missing native role input")
    role_input = specification["input"]
    if role_input.get("optimizer") not in ("autoresearch", "autoresearch-swarms"):
        raise RoleRosterError("native role roster requires an autoresearch controller")
    try:
        role = OperatorRole(role_input.get("operator_role", OperatorRole.WORKER))
    except ValueError as error:
        raise RoleRosterError("unknown native autoresearch operator role") from error
    return role, f"{contents[0]}\n\n{contents[1]}"


async def respond_to_native_role(
    roster: RoleModelRoster,
    body: Mapping[str, object],
    *,
    work_dir: Path,
    timeout_seconds: float,
    quota: Mapping[str, Sequence[QuotaWindow]] | None = None,
    on_route: Callable[[RouteDecision], None] | None = None,
    on_role_route: Callable[[OperatorRole, RouteDecision], None] | None = None,
    spend: SpendReceiptSink | None = None,
    on_quota_fallback: Callable[[OperatorRole, str, str], None] | None = None,
) -> dict[str, object]:
    """Execute a worker or critic turn and return a direct-reflector completion."""
    from ..provider_fleet import ProviderRoute, respond

    role, prompt = native_role_prompt(body)
    if role not in (
        OperatorRole.WORKER,
        OperatorRole.CRITIC,
        OperatorRole.CONSULT,
        OperatorRole.GRINDER,
    ):
        raise RoleRosterError(f"unsupported native role {role}")
    if role is OperatorRole.CRITIC and not roster.critic_enabled:
        raise RoleRosterError(
            "native critic request conflicts with disabled critic reviews"
        )
    routes = tuple(
        ProviderRoute(route.provider, route.model)
        for route in roster.routes_for(role)
    )

    exhausted_provider = None
    completed_route = None

    def emit_route(decision: RouteDecision) -> None:
        nonlocal exhausted_provider, completed_route
        if decision.state == "completed":
            completed_route = decision.route
        if decision.state == "provider_quota_exhausted":
            exhausted_provider = decision.route.provider
        if (
            decision.state == "completed"
            and exhausted_provider is not None
            and exhausted_provider != decision.route.provider
            and on_quota_fallback is not None
        ):
            on_quota_fallback(role, exhausted_provider, decision.route.provider)
        if on_route is not None:
            on_route(decision)
        if on_role_route is not None:
            on_role_route(role, decision)

    outcome = await respond(
        routes,
        prompt,
        timeout_seconds=timeout_seconds,
        work_dir=work_dir,
        quota=quota,
        quota_used_percent_limit=roster.quota_used_percent_limit,
        on_route=emit_route,
        reserve_spend=spend.reserve_provider if spend is not None else None,
        settle_spend=spend.finish_provider if spend is not None else None,
        metered_fallback=roster.metered_fallback,
    )
    assert completed_route is not None
    provider_usage = outcome["usage"]
    usage = {
        wire_key: provider_usage[receipt_key]
        for wire_key, receipt_key in (
            ("prompt_tokens", "input_tokens"),
            ("completion_tokens", "output_tokens"),
        )
        if provider_usage.get(receipt_key) is not None
    }
    if "prompt_tokens" in usage and "completion_tokens" in usage:
        usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
    if outcome["charge_micros"] is not None:
        usage["cost_micros"] = outcome["charge_micros"]
    return {
        "object": "chat.completion",
        "model": outcome["model"],
        "provider": completed_route.provider,
        "route_id": f"{completed_route.route_key}:{completed_route.model}",
        "choices": [{"message": {"role": "assistant", "content": outcome["text"]}}],
        "usage": usage,
    }


def bind_native_campaign(
    manifest: Mapping[str, object],
    roster: RoleModelRoster,
    *,
    gateway_origin: str,
    authorization_env: str,
) -> dict[str, object]:
    """Bind a native Craftax manifest to the authenticated roster gateway."""
    from copy import deepcopy
    from urllib.parse import urlsplit

    try:
        origin = urlsplit(gateway_origin)
        port = origin.port
    except ValueError as error:
        raise RoleRosterError("invalid native role gateway origin") from error
    if (
        origin.scheme != "http"
        or origin.hostname not in {"127.0.0.1", "::1"}
        or not port
        or origin.username is not None
        or origin.path not in {"", "/"}
        or origin.fragment
        or origin.query
        or not authorization_env.isidentifier()
    ):
        raise RoleRosterError(
            "native role gateway requires a loopback origin and authorization environment name"
        )

    campaign = deepcopy(dict(manifest))
    algorithm = campaign.get("algorithm_id")
    if algorithm not in ("autoresearch", "autoresearch-swarms"):
        raise RoleRosterError("native role roster requires an autoresearch campaign")
    try:
        craftax = campaign["runtime"]["craftax"]
        role_profile = craftax["role"]
        agent = role_profile["agent"]
        proxy = role_profile["proxy"]
        options = campaign["search"]["options"]
    except (KeyError, TypeError) as error:
        raise RoleRosterError(
            "native role roster requires a complete Craftax manifest"
        ) from error
    if (
        agent.get("kind") != "direct_reflector"
        or craftax.get("replay_edit") is not None
    ):
        raise RoleRosterError("native role roster requires a live direct reflector")
    options.update(roster.search_options(swarm=algorithm == "autoresearch-swarms"))
    gateway = gateway_origin.rstrip("/")
    agent["endpoint"] = f"{gateway}/v1/chat/completions"
    proxy["upstream_origin"] = gateway
    proxy["upstream_authorization_env"] = authorization_env
    roster_identity = json.dumps(
        roster.to_dict(), sort_keys=True, separators=(",", ":")
    )
    role_profile["runtime_revision"] = hashlib.sha256(
        roster_identity.encode()
    ).hexdigest()
    return campaign


def native_role_gateway_app(
    roster: RoleModelRoster,
    *,
    token: str,
    work_dir: Path,
    timeout_seconds: float,
    quota: Callable[[], Mapping[str, Sequence[QuotaWindow]]] | None = None,
    refresh_quota: Callable[[], Awaitable[None]] | None = None,
    on_route: Callable[[RouteDecision], None] | None = None,
    on_role_route: Callable[[OperatorRole, RouteDecision], None] | None = None,
    on_quota_fallback: Callable[[OperatorRole, str, str], None] | None = None,
    reserve_consult: Callable[[str], Awaitable[bool]] | None = None,
    spend: SpendReceiptSink | None = None,
) -> FastAPI:
    """Create the private HTTP endpoint for the native effect proxy."""
    from fastapi import FastAPI
    from starlette.requests import Request
    from starlette.responses import JSONResponse

    from ..operator_glyph import OperatorError
    from ..subscription import SubscriptionError

    if len(token) < 32 or not token.isascii() or any(char.isspace() for char in token):
        raise RoleRosterError("native role gateway requires a private bearer token")
    if not 0 < timeout_seconds <= 3600:
        raise RoleRosterError(
            "native role gateway timeout must be in (0, 3600] seconds"
        )

    quota_refresh_error: OperatorError | None = None

    async def watch_quota() -> None:
        nonlocal quota_refresh_error
        assert refresh_quota is not None
        while True:
            await asyncio.sleep(_QUOTA_REFRESH_SECONDS)
            try:
                await refresh_quota()
            except OperatorError as error:
                quota_refresh_error = error
                return

    @asynccontextmanager
    async def lifespan(_app):
        task = asyncio.create_task(watch_quota()) if refresh_quota is not None else None
        try:
            yield
        finally:
            if task is not None:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    if not task.cancelled():
                        raise

    app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None, lifespan=lifespan)
    authorization = f"Bearer {token}".encode()

    async def completions(request: Request) -> JSONResponse:
        received = request.headers.get("authorization", "").encode()
        if not hmac.compare_digest(authorization, received):
            return JSONResponse(
                {"error": {"code": "role_gateway_unauthorized"}}, status_code=401
            )
        if quota_refresh_error is not None:
            return JSONResponse(
                {"error": {"code": quota_refresh_error.code}}, status_code=409
            )
        payload = bytearray()
        async for block in request.stream():
            payload.extend(block)
            if len(payload) > 512 * 1024:
                return JSONResponse(
                    {"error": {"code": "native_role_body_too_large"}}, status_code=413
                )
        try:
            wire = json.loads(payload)
            if not isinstance(wire, dict):
                raise RoleRosterError("native role request body must be a JSON object")
            role, _ = native_role_prompt(wire)
            if role is OperatorRole.CONSULT:
                effect_id = request.headers.get("x-hillclimb-effect-id", "")
                if reserve_consult is None or not effect_id or len(effect_id) > 256:
                    raise RoleRosterError(
                        "consult requires project reservation and native effect identity"
                    )
                if not await reserve_consult(effect_id):
                    return JSONResponse(
                        {"error": {"code": "consult_dispatch_in_doubt"}},
                        status_code=409,
                    )
            result = await respond_to_native_role(
                roster,
                wire,
                work_dir=work_dir,
                timeout_seconds=timeout_seconds,
                quota=quota() if quota is not None else None,
                on_route=on_route,
                on_role_route=on_role_route,
                spend=spend,
                on_quota_fallback=on_quota_fallback,
            )
        except ProviderNotApproved as error:
            return JSONResponse(
                {"error": {"code": error.code, "provider": error.provider}},
                status_code=422,
            )
        except ValueError:
            return JSONResponse(
                {"error": {"code": "invalid_native_role_request"}}, status_code=422
            )
        except OperatorError as error:
            if error.code == "consult_budget_exhausted":
                return JSONResponse(
                    {
                        "object": "chat.completion",
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": '{"unavailable":"project_budget_exhausted"}',
                                }
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 0,
                            "completion_tokens": 0,
                            "total_tokens": 0,
                            "cost_micros": 0,
                        },
                    }
                )
            return JSONResponse({"error": {"code": error.code}}, status_code=409)
        except SubscriptionError as error:
            return JSONResponse(
                {"error": {"code": error.code, "resets_at": error.resets_at}},
                status_code=409,
            )
        return JSONResponse(result)

    # Register the Starlette handler directly so Request is provided by the ASGI router.
    app.add_route("/v1/chat/completions", completions, methods=["POST"])
    return app
