"""FastAPI router for `/v1/temper-boxes` registry CRUD, template catalog, and SSE event emission."""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable, Mapping
from typing import Any, Optional

from fastapi import APIRouter, Query, Request
from fastapi.responses import JSONResponse

from ..temper_boxes import OwnerKind, list_temper_box_templates, parse_owner_kind
from .temper_boxes_store import (
    BoxOwnershipError,
    BoxValidationError,
    TemperBoxError,
    TemperBoxStore,
)
from .wire import problem_response

__all__ = ["create_temper_boxes_router"]

_CREATE_KEYS = frozenset(
    {
        "box_id",
        "template",
        "run_id",
        "title",
        "params",
        "actions",
        "cooldown_seconds",
        "max_fires",
        "owner_kind",
        "owner_id",
        "actor_kind",
        "actor_id",
        "actor_run_id",
    }
)
_PATCH_KEYS = frozenset(
    {
        "expected_revision",
        "actor_kind",
        "actor_id",
        "actor_run_id",
        "title",
        "params",
        "actions",
        "cooldown_seconds",
        "max_fires",
        "phase",
        "reset",
    }
)
_DELETE_KEYS = frozenset({"expected_revision", "actor_kind", "actor_id", "actor_run_id"})


def _error_response(request: Request, exc: TemperBoxError) -> JSONResponse:
    return problem_response(
        exc.status,
        type_uri=f"urn:synth:error:{exc.code}",
        title=exc.title,
        detail=exc.detail,
        code=exc.code,
        instance=request.url.path,
        stage="local_gateway",
        extra=exc.extra or None,
    )


async def _read_json_object(request: Request, *, allow_empty: bool = False) -> dict[str, Any]:
    raw = await request.body()
    if not raw or not raw.strip():
        if allow_empty:
            return {}
        raise BoxValidationError("Request body must be a JSON object", code="invalid_request_body")
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TemperBoxError(
            400,
            code="invalid_json",
            title="Invalid JSON body",
            detail="Request body must be valid UTF-8 JSON",
        ) from exc
    if not isinstance(parsed, dict):
        raise BoxValidationError("Request body must be a JSON object", code="invalid_request_body")
    return parsed


def _resolve_actor(
    request: Request,
    *,
    body: Mapping[str, Any] | None = None,
    query_kind: str | None = None,
    query_id: str | None = None,
    query_run_id: str | None = None,
    default_kind: str = "user",
    default_id: str = "user",
) -> tuple[str, str, Optional[str]]:
    b = body or {}
    hdr_kind = request.headers.get("X-Hillclimb-Actor-Kind")
    hdr_id = request.headers.get("X-Hillclimb-Actor-Id")
    hdr_run = request.headers.get("X-Hillclimb-Actor-Run-Id")

    raw_kind = b.get("actor_kind")
    if raw_kind is None:
        raw_kind = query_kind if query_kind is not None else hdr_kind
    if raw_kind is None:
        raw_kind = default_kind

    raw_id = b.get("actor_id")
    if raw_id is None:
        raw_id = query_id if query_id is not None else hdr_id
    if raw_id is None:
        raw_id = default_id

    raw_run = b.get("actor_run_id")
    if raw_run is None:
        raw_run = query_run_id if query_run_id is not None else hdr_run

    if not isinstance(raw_kind, str) or not raw_kind.strip():
        raise BoxValidationError("actor_kind must be a non-empty string", code="invalid_actor_kind")
    if not isinstance(raw_id, str) or not raw_id.strip():
        raise BoxValidationError("actor_id must be a non-empty string", code="invalid_actor_id")
    if raw_run is not None and (not isinstance(raw_run, str) or not raw_run.strip()):
        raise BoxValidationError(
            "actor_run_id must be a non-empty string when provided", code="invalid_actor_run_id"
        )
    return raw_kind.strip(), raw_id.strip(), raw_run.strip() if raw_run is not None else None


async def _emit(
    emit_event: Optional[Callable[..., Any]],
    run_id: Optional[str],
    *,
    kind: str,
    payload: Mapping[str, Any],
) -> None:
    if emit_event is None or not run_id:
        return
    res = emit_event(run_id, kind=kind, original_kind=kind, payload=dict(payload))
    if inspect.isawaitable(res):
        await res


def create_temper_boxes_router(
    box_store: TemperBoxStore,
    *,
    emit_event: Optional[Callable[..., Any]] = None,
) -> APIRouter:
    """Create the FastAPI router for `/v1/temper-boxes` templates, CRUD, CAS, and ownership checks."""
    router = APIRouter()

    @router.get("/v1/temper-boxes/templates")
    async def list_templates() -> JSONResponse:
        templates = list_temper_box_templates()
        return JSONResponse(status_code=200, content={"templates": templates, "count": len(templates)})

    @router.get("/v1/temper-boxes")
    async def list_boxes(run_id: str | None = Query(default=None)) -> JSONResponse:
        boxes = box_store.list_boxes(run_id=run_id)
        return JSONResponse(
            status_code=200,
            content={"items": [b.to_dict() for b in boxes], "count": len(boxes)},
        )

    @router.get("/v1/temper-boxes/{box_id}")
    async def get_box(request: Request, box_id: str) -> JSONResponse:
        box = box_store.get_box(box_id)
        if box is None:
            return problem_response(
                404,
                type_uri="urn:synth:error:temper_box_not_found",
                title="Temper Box not found",
                detail=f"Temper Box {box_id!r} does not exist",
                code="temper_box_not_found",
                instance=request.url.path,
                stage="local_gateway",
            )
        return JSONResponse(status_code=200, content=box.to_dict())

    @router.get("/v1/temper-boxes/{box_id}/receipts")
    async def list_box_receipts(
        request: Request,
        box_id: str,
        limit: int = Query(default=100, ge=1, le=500),
    ) -> JSONResponse:
        box = box_store.get_box(box_id)
        if box is None:
            return problem_response(
                404,
                type_uri="urn:synth:error:temper_box_not_found",
                title="Temper Box not found",
                detail=f"Temper Box {box_id!r} does not exist",
                code="temper_box_not_found",
                instance=request.url.path,
                stage="local_gateway",
            )
        receipts = box_store.list_receipts(box_id, limit=limit)
        return JSONResponse(
            status_code=200,
            content={"box_id": box_id, "items": [r.to_dict() for r in receipts]},
        )

    @router.get("/v1/temper-boxes/{box_id}/firings")
    async def list_box_firings(
        request: Request,
        box_id: str,
        limit: int = Query(default=100, ge=1, le=500),
    ) -> JSONResponse:
        box = box_store.get_box(box_id)
        if box is None:
            return problem_response(
                404,
                type_uri="urn:synth:error:temper_box_not_found",
                title="Temper Box not found",
                detail=f"Temper Box {box_id!r} does not exist",
                code="temper_box_not_found",
                instance=request.url.path,
                stage="local_gateway",
            )
        firings = box_store.list_firings(box_id=box_id, limit=limit)
        return JSONResponse(
            status_code=200,
            content={"box_id": box_id, "items": [f.to_dict() for f in firings]},
        )

    @router.post("/v1/temper-boxes")
    async def create_box(request: Request) -> JSONResponse:
        try:
            body = await _read_json_object(request)
            unknown = sorted(set(body.keys()) - _CREATE_KEYS)
            if unknown:
                raise BoxValidationError(
                    f"Unexpected fields in CreateTemperBoxRequest: {', '.join(unknown)}"
                )
            template = body.get("template")
            if not isinstance(template, str) or not template.strip():
                raise BoxValidationError("template is required")

            raw_owner_kind = body.get("owner_kind")
            raw_owner_id = body.get("owner_id")
            actor_kind, actor_id, actor_run_id = _resolve_actor(
                request,
                body=body,
                default_kind=str(raw_owner_kind) if isinstance(raw_owner_kind, str) else "user",
                default_id=str(raw_owner_id) if isinstance(raw_owner_id, str) else "user",
            )
            eff_owner_kind = raw_owner_kind if raw_owner_kind is not None else actor_kind
            eff_owner_id = raw_owner_id if raw_owner_id is not None else actor_id

            try:
                parsed_actor = parse_owner_kind(actor_kind)
                parsed_owner = parse_owner_kind(eff_owner_kind)
            except ValueError as exc:
                raise BoxValidationError(str(exc), code="invalid_owner_kind") from exc

            if parsed_actor is OwnerKind.AR_WORKER:
                if parsed_owner is not OwnerKind.AR_WORKER:
                    raise BoxOwnershipError(
                        "ar_worker cannot create a Temper Box owned by another role"
                    )
                if not actor_run_id or body.get("run_id") != actor_run_id:
                    raise BoxOwnershipError(
                        "ar_worker cannot create a Temper Box outside its own run_id"
                    )

            create_kwargs: dict[str, Any] = {
                "owner_kind": eff_owner_kind,
                "owner_id": eff_owner_id,
                "run_id": body.get("run_id"),
                "title": body.get("title"),
                "params": body.get("params"),
                "actions": body.get("actions"),
                "cooldown_seconds": body.get("cooldown_seconds"),
                "actor_run_id": actor_run_id,
                "box_id": body.get("box_id"),
            }
            if "max_fires" in body:
                create_kwargs["max_fires"] = body["max_fires"]
            created = box_store.create_box(template, **create_kwargs)
        except TemperBoxError as exc:
            return _error_response(request, exc)

        await _emit(
            emit_event,
            created.run_id,
            kind="temper_box.created",
            payload={
                "box_id": created.box_id,
                "template": created.template,
                "revision": created.revision,
                "owner_kind": created.owner_kind.value,
                "owner_id": created.owner_id,
                "box": created.to_dict(),
            },
        )
        return JSONResponse(status_code=201, content=created.to_dict())

    @router.patch("/v1/temper-boxes/{box_id}")
    async def update_box(request: Request, box_id: str) -> JSONResponse:
        try:
            body = await _read_json_object(request)
            unknown = sorted(set(body.keys()) - _PATCH_KEYS)
            if unknown:
                raise BoxValidationError(
                    f"Unexpected fields in UpdateTemperBoxRequest: {', '.join(unknown)}"
                )
            expected_revision = body.get("expected_revision")
            if type(expected_revision) is not int or expected_revision < 1:
                raise BoxValidationError(
                    "expected_revision must be an integer >= 1",
                    code="invalid_expected_revision",
                )
            actor_kind, actor_id, actor_run_id = _resolve_actor(request, body=body)
            reset = False
            if "reset" in body:
                raw_reset = body["reset"]
                if not isinstance(raw_reset, bool):
                    raise BoxValidationError("reset must be a boolean", code="invalid_reset")
                reset = raw_reset
            update_kwargs: dict[str, Any] = {
                "expected_revision": expected_revision,
                "actor_kind": actor_kind,
                "actor_id": actor_id,
                "actor_run_id": actor_run_id,
                "title": body.get("title"),
                "params": body.get("params"),
                "actions": body.get("actions"),
                "cooldown_seconds": body.get("cooldown_seconds"),
                "phase": body.get("phase"),
                "reset": reset,
            }
            if "max_fires" in body:
                update_kwargs["max_fires"] = body["max_fires"]
            updated = box_store.update_box(box_id, **update_kwargs)
        except TemperBoxError as exc:
            return _error_response(request, exc)

        await _emit(
            emit_event,
            updated.run_id,
            kind="temper_box.updated",
            payload={
                "box_id": updated.box_id,
                "template": updated.template,
                "revision": updated.revision,
                "phase": updated.phase.value,
                "updated_by": updated.updated_by,
                "box": updated.to_dict(),
            },
        )
        return JSONResponse(status_code=200, content=updated.to_dict())

    @router.delete("/v1/temper-boxes/{box_id}")
    async def delete_box(
        request: Request,
        box_id: str,
        actor_kind: str | None = Query(default=None),
        actor_id: str | None = Query(default=None),
        actor_run_id: str | None = Query(default=None),
        expected_revision: int | None = Query(default=None),
    ) -> JSONResponse:
        try:
            body = await _read_json_object(request, allow_empty=True)
            unknown = sorted(set(body.keys()) - _DELETE_KEYS)
            if unknown:
                raise BoxValidationError(
                    f"Unexpected fields in DeleteTemperBoxRequest: {', '.join(unknown)}"
                )
            if (
                actor_kind is not None
                and body.get("actor_kind") is not None
                and actor_kind != body.get("actor_kind")
            ):
                raise BoxValidationError("Conflicting actor_kind in query and body")
            body_rev = body.get("expected_revision")
            if "expected_revision" in body and body_rev is not None:
                if type(body_rev) is not int or body_rev < 1:
                    raise BoxValidationError(
                        "expected_revision must be an integer >= 1",
                        code="invalid_expected_revision",
                    )
            if expected_revision is not None and (type(expected_revision) is not int or expected_revision < 1):
                raise BoxValidationError(
                    "expected_revision must be an integer >= 1",
                    code="invalid_expected_revision",
                )
            if expected_revision is not None and body_rev is not None and expected_revision != body_rev:
                raise BoxValidationError(
                    "Conflicting expected_revision in query and body",
                    code="invalid_expected_revision",
                )
            eff_expected_revision = body_rev if body_rev is not None else expected_revision
            eff_kind, eff_id, eff_run_id = _resolve_actor(
                request,
                body=body,
                query_kind=actor_kind,
                query_id=actor_id,
                query_run_id=actor_run_id,
            )
            deleted = box_store.delete_box(
                box_id,
                actor_kind=eff_kind,
                actor_id=eff_id,
                actor_run_id=eff_run_id,
                expected_revision=eff_expected_revision,
            )
        except TemperBoxError as exc:
            return _error_response(request, exc)

        await _emit(
            emit_event,
            deleted.run_id,
            kind="temper_box.deleted",
            payload={
                "box_id": deleted.box_id,
                "template": deleted.template,
                "revision": deleted.revision,
            },
        )
        return JSONResponse(
            status_code=200,
            content={"deleted": True, "box_id": deleted.box_id, "box": deleted.to_dict()},
        )

    return router
