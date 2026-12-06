"""Optional `/api/synth-v1/*` reverse-proxy router forwarding to an upstream Rust `hillclimb-daemon`."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import Response, StreamingResponse
import httpx

from .wire import problem_response

__all__ = ["build_daemon_proxy_router", "normalize_daemon_url"]

_HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
    }
)
_PROXY_METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"]


def normalize_daemon_url(daemon_url: str | None) -> str | None:
    """Return a stripped base URL without trailing slash, or `None` when unset."""
    if daemon_url is None:
        return None
    cleaned = daemon_url.strip().rstrip("/")
    return cleaned or None


def _filter_headers(headers: Any) -> dict[str, str]:
    filtered: dict[str, str] = {}
    for key, value in headers.items():
        if key.lower() not in _HOP_BY_HOP_HEADERS:
            filtered[key] = value
    return filtered


def build_daemon_proxy_router(
    daemon_url: str | None,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[APIRouter, Callable[[], Awaitable[None]]]:
    """Build the `/api/synth-v1/*` proxy router and its async shutdown hook."""
    router = APIRouter()
    base_url = normalize_daemon_url(daemon_url)
    client: httpx.AsyncClient | None = (
        httpx.AsyncClient(
            base_url=base_url,
            transport=transport,
            timeout=httpx.Timeout(30.0, read=None),
        )
        if base_url is not None
        else None
    )

    async def _close() -> None:
        if client is not None:
            await client.aclose()

    async def _forward(request: Request, subpath: str = "") -> Response:
        if client is None or base_url is None:
            return problem_response(
                503,
                type_uri="urn:synth:error:daemon_proxy_not_configured",
                title="Daemon proxy not configured",
                detail=(
                    "Upstream hillclimb-daemon proxy is not enabled. "
                    "Start `hillclimb serve --daemon-url <url>` to forward /api/synth-v1/* requests."
                ),
                code="daemon_proxy_not_configured",
                instance=request.url.path,
                stage="daemon_proxy",
                retryable=False,
            )

        target_path = f"/{subpath.lstrip('/')}"
        if request.url.query:
            target_path = f"{target_path}?{request.url.query}"
        fwd_headers = _filter_headers(request.headers)
        body = await request.body()
        wants_sse = "text/event-stream" in request.headers.get("accept", "").lower()

        try:
            upstream_req = client.build_request(
                method=request.method,
                url=target_path,
                headers=fwd_headers,
                content=body if body else None,
            )
            if wants_sse:
                upstream_resp = await client.send(upstream_req, stream=True)
                resp_headers = _filter_headers(upstream_resp.headers)
                media_type = upstream_resp.headers.get("content-type", "text/event-stream")

                async def _stream_body() -> AsyncIterator[bytes]:
                    try:
                        async for chunk in upstream_resp.aiter_bytes():
                            yield chunk
                    finally:
                        await upstream_resp.aclose()

                return StreamingResponse(
                    _stream_body(),
                    status_code=upstream_resp.status_code,
                    headers=resp_headers,
                    media_type=media_type,
                )

            upstream_resp = await client.send(upstream_req)
        except httpx.HTTPError as exc:
            return problem_response(
                502,
                type_uri="urn:synth:error:daemon_proxy_error",
                title="Upstream daemon unavailable",
                detail=f"Failed to forward {request.method} {target_path} to {base_url}: {exc}",
                code="daemon_proxy_error",
                instance=request.url.path,
                stage="daemon_proxy",
                retryable=True,
            )

        resp_headers = _filter_headers(upstream_resp.headers)
        return Response(
            content=upstream_resp.content,
            status_code=upstream_resp.status_code,
            headers=resp_headers,
            media_type=upstream_resp.headers.get("content-type"),
        )

    @router.api_route("/api/synth-v1", methods=_PROXY_METHODS)
    async def proxy_root(request: Request) -> Response:
        return await _forward(request, "")

    @router.api_route("/api/synth-v1/{subpath:path}", methods=_PROXY_METHODS)
    async def proxy_subpath(request: Request, subpath: str) -> Response:
        return await _forward(request, subpath)

    return router, _close
