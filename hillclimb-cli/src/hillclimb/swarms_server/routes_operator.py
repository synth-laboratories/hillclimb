"""Owner-scoped HTTP routes for the local AR operator journal."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from fastapi import APIRouter, Request
from starlette.concurrency import run_in_threadpool

from ..operator_glyph import OperatorError
from ..operator_transport import operator_error_document, perform_operator_operation
from .routes_runs import _read_json_object
from .wire import SwarmsHttpError, gateway_owner_authorized

__all__ = ["build_operator_router"]

_BODY_BYTES_MAX = 128 * 1024
_NOT_FOUND = {"project_not_found", "report_not_found", "wiki_page_not_found", "wiki_source_not_found"}
_CONFLICT = {
    "project_conflict",
    "project_inactive",
    "glyph_stream_read_only",
    "report_lease_busy",
    "report_reply_conflict",
    "report_decision_resolved",
    "report_run_unavailable",
    "report_steering_refused",
}


def build_operator_router(*, no_auth: bool, owner_token_configured: bool) -> APIRouter:
    router = APIRouter(prefix="/v1/operator")

    def require_owner(request: Request) -> None:
        if not gateway_owner_authorized(
            request, no_auth=no_auth, owner_token_configured=owner_token_configured
        ):
            raise SwarmsHttpError(
                403,
                code="operator_owner_required",
                title="Gateway owner access required",
                detail="Use an authenticated gateway or the owner's private Unix socket",
            )

    async def execute(
        request: Request,
        operation: str,
        arguments: Mapping[str, object],
    ) -> dict[str, Any]:
        require_owner(request)
        try:
            return await run_in_threadpool(
                perform_operator_operation, operation, arguments, owner_access=True
            )
        except OperatorError as error:
            if error.code in _NOT_FOUND:
                status = 404
            elif error.code in _CONFLICT:
                status = 409
            elif error.exit_code == 75:
                status = 503
            else:
                status = 422
            raise SwarmsHttpError(
                status,
                code=error.code,
                title="AR operator operation failed",
                detail=str(error),
                outcome="in_doubt"
                if error.code.endswith("_in_doubt")
                else "not_accepted",
                retryable=error.exit_code == 75,
                extra={
                    "exit_code": error.exit_code,
                    "operator_error": operator_error_document(operation, error),
                },
            ) from error

    async def body(request: Request) -> dict[str, Any]:
        require_owner(request)
        return await _read_json_object(
            request,
            max_bytes=_BODY_BYTES_MAX,
            too_large_code="operator_request_too_large",
        )

    @router.get("/projects")
    async def projects(request: Request) -> dict[str, Any]:
        return await execute(request, "project_list", {})

    @router.get("/projects/{project_id}")
    async def project(request: Request, project_id: str) -> dict[str, Any]:
        return await execute(request, "project_show", {"project_id": project_id})

    @router.post("/projects", status_code=201)
    async def create_project(request: Request) -> dict[str, Any]:
        return await execute(request, "project_new", await body(request))

    @router.post("/projects/{project_id}/archive")
    async def archive_project(request: Request, project_id: str) -> dict[str, Any]:
        return await execute(request, "project_archive", {"project_id": project_id})

    @router.get("/feed")
    async def feed(request: Request, decisions_only: bool = False) -> dict[str, Any]:
        return await execute(request, "feed", {"decisions_only": decisions_only})

    @router.post("/feed/{report_id}/reply")
    async def reply(request: Request, report_id: str) -> dict[str, Any]:
        payload = await body(request)
        if "report_id" in payload:
            raise SwarmsHttpError(
                422,
                code="invalid_arguments",
                title="The URL identifies the target report",
            )
        return await execute(request, "feed_reply", {**payload, "report_id": report_id})

    @router.post("/feed/dispatch")
    async def dispatch(request: Request) -> dict[str, Any]:
        return await execute(request, "feed_dispatch", await body(request))

    @router.post("/wiki/{action}")
    async def wiki(request: Request, action: str) -> dict[str, Any]:
        return await execute(request, f"wiki_{action}", await body(request))

    @router.get("/dashboard")
    async def dashboard(request: Request) -> dict[str, Any]:
        return await execute(request, "dashboard", {})

    return router
