"""FastAPI application factory, bearer auth middleware, health/version endpoints, and uvicorn launcher."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
import hmac
import os
import signal
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from starlette.exceptions import HTTPException as StarletteHTTPException

from .daemon_proxy import build_daemon_proxy_router, normalize_daemon_url
from .experiments import build_experiments_router
from .manager import RunManager, SwarmsServerConfig
from .routes_resources import build_resources_router
from .routes_logs import build_logs_router
from .routes_operator import build_operator_router
from .routes_runs import build_runs_router
from .routes_temper_boxes import create_temper_boxes_router
from .wire import API_VERSION, SwarmsHttpError, build_version_info, new_wire_id, problem_response

__all__ = ["create_app", "create_swarms_app", "serve_uvicorn"]

_PUBLIC_PATHS = frozenset({"/readyz", "/health", "/healthz", "/v1/version", "/.well-known/synth-api"})


def _resolve_expected_token(config: SwarmsServerConfig) -> str | None:
    if config.api_token is not None and config.api_token.strip():
        return config.api_token.strip()
    env_token = os.environ.get("HILLCLIMB_API_TOKEN", "").strip()
    return env_token or None


def create_app(
    config: SwarmsServerConfig | None = None,
    *,
    daemon_transport: Any | None = None,
) -> FastAPI:
    """Build the FastAPI ASGI app implementing Bucket 1 `synth-v1` routes."""
    cfg = config or SwarmsServerConfig()
    manager = RunManager(cfg)
    box_store = manager.box_store
    os.environ.setdefault("HILLCLIMB_TEMPER_BOXES_DB", str(box_store.db_path))
    expected_token = _resolve_expected_token(cfg)
    daemon_url = normalize_daemon_url(cfg.daemon_url)
    proxy_router, close_proxy = build_daemon_proxy_router(daemon_url, transport=daemon_transport)

    def _emit_box_event(
        run_id: str,
        *,
        kind: str,
        original_kind: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> None:
        if not run_id or manager.store.get_run(run_id) is None:
            return
        manager.store.append_event(
            run_id=run_id,
            event_id=new_wire_id("evt"),
            kind=kind,
            original_kind=original_kind or kind,
            payload=payload,
        )
        manager._notify(run_id)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await close_proxy()
            manager.shutdown()

    app = FastAPI(
        title="Hillclimb Local Swarms Gateway",
        version=API_VERSION,
        lifespan=_lifespan,
    )
    app.state.swarms_config = cfg
    app.state.run_manager = manager
    app.state.temper_box_store = box_store

    @app.middleware("http")
    async def _auth_and_request_id(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        req_id = request.headers.get("X-Request-Id") or str(uuid4())
        if request.url.path not in _PUBLIC_PATHS and not cfg.no_auth:
            auth = request.headers.get("Authorization", "")
            prefix = "Bearer "
            token = auth[len(prefix) :].strip() if auth.startswith(prefix) else ""
            if not token:
                resp = problem_response(
                    401,
                    type_uri="urn:synth:error:unauthenticated",
                    title="Authentication required",
                    detail="Provide a valid Authorization: Bearer <token> header",
                    code="unauthenticated",
                    instance=request.url.path,
                    headers={"X-Request-Id": req_id},
                )
                return resp
            if expected_token is not None and not hmac.compare_digest(token.encode(), expected_token.encode()):
                resp = problem_response(
                    401,
                    type_uri="urn:synth:error:unauthenticated",
                    title="Invalid bearer token",
                    detail="Bearer token does not match configured server token",
                    code="unauthenticated",
                    instance=request.url.path,
                    headers={"X-Request-Id": req_id},
                )
                return resp
            request.state.gateway_owner_authenticated = expected_token is not None
        response = await call_next(request)
        if "x-request-id" not in response.headers:
            response.headers["X-Request-Id"] = req_id
        return response

    @app.exception_handler(SwarmsHttpError)
    async def _handle_swarms_error(request: Request, exc: SwarmsHttpError) -> JSONResponse:
        req_id = request.headers.get("X-Request-Id") or str(uuid4())
        return problem_response(
            exc.status,
            type_uri=exc.type_uri,
            title=exc.title,
            detail=exc.detail,
            code=exc.code,
            instance=request.url.path,
            stage=exc.stage,
            outcome=exc.outcome,
            retryable=exc.retryable,
            extra=exc.extra,
            headers={"X-Request-Id": req_id},
        )

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        req_id = request.headers.get("X-Request-Id") or str(uuid4())
        return problem_response(
            422,
            type_uri="urn:synth:error:validation_error",
            title="Validation failed",
            detail=str(exc.errors()[:3]),
            code="validation_error",
            instance=request.url.path,
            headers={"X-Request-Id": req_id},
        )

    @app.exception_handler(StarletteHTTPException)
    async def _handle_http_exception(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        req_id = request.headers.get("X-Request-Id") or str(uuid4())
        code = "not_found" if exc.status_code == 404 else f"http_{exc.status_code}"
        return problem_response(
            exc.status_code,
            type_uri=f"urn:synth:error:{code}",
            title=str(exc.detail or code),
            detail=str(exc.detail or code),
            code=code,
            instance=request.url.path,
            headers={"X-Request-Id": req_id},
        )

    def _liveness_response() -> JSONResponse:
        return JSONResponse(
            status_code=200,
            content={
                "status": "ok",
                "service": "hillclimb-swarms-server",
                "api_version": API_VERSION,
            },
        )

    @app.get("/health")
    async def health() -> JSONResponse:
        return _liveness_response()

    @app.get("/healthz")
    async def healthz() -> JSONResponse:
        return _liveness_response()

    @app.get("/readyz")
    async def readyz() -> JSONResponse:
        return JSONResponse(
            status_code=200,
            content={
                "status": "ready",
                "service": "hillclimb-swarms-server",
                "api_version": API_VERSION,
                "loopback": cfg.loopback,
                "daemon_proxy": daemon_url is not None,
                "daemon_url": daemon_url,
                "runs_count": manager.store.count_runs(),
                "server_temper_box_evaluator": True,
            },
        )

    @app.get("/v1/version")
    @app.get("/.well-known/synth-api")
    async def version_info() -> JSONResponse:
        doc = build_version_info()
        return JSONResponse(
            status_code=200,
            content=doc,
            headers={
                "Cache-Control": "no-store",
                "Synth-API-Version": API_VERSION,
                "Synth-Server-Version": str(doc["server"]["version"]),
            },
        )

    app.include_router(proxy_router)
    app.include_router(build_logs_router(manager))
    app.include_router(build_runs_router(manager, box_store=box_store, owner_token_configured=expected_token is not None))
    app.include_router(
        build_operator_router(no_auth=cfg.no_auth, owner_token_configured=expected_token is not None)
    )
    app.include_router(build_experiments_router(manager))
    app.include_router(build_resources_router(manager))
    app.include_router(create_temper_boxes_router(box_store, emit_event=_emit_box_event))
    return app


create_swarms_app = create_app


def serve_uvicorn(config: SwarmsServerConfig) -> None:
    """Run the Swarms gateway synchronously under uvicorn."""
    app = create_app(config)
    run_uvicorn_stopping_daemons(app, host=config.host, port=config.port)


def _exit_on_sigterm(signum: int, _frame: object) -> None:
    raise SystemExit(128 + signum)


def run_uvicorn_stopping_daemons(app: Any, *, host: str, port: int) -> None:
    """Serve under uvicorn so a SIGTERM still stops the specialty daemons this gateway launched.

    After a graceful shutdown uvicorn restores the previous SIGTERM handler and re-raises the
    signal. With the default handler that kills the interpreter before `atexit` runs, which
    orphans every live specialty daemon (SYN-6559). Turning SIGTERM into SystemExit lets the
    `specialty_daemon_control` atexit hook stop them.
    """
    import uvicorn

    from . import specialty_daemon_control  # registers the atexit hook that stops tracked daemons

    del specialty_daemon_control
    previous = signal.signal(signal.SIGTERM, _exit_on_sigterm)
    try:
        uvicorn.run(app, host=host, port=port, log_level="info")
    finally:
        signal.signal(signal.SIGTERM, previous)
