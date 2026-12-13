"""FastAPI routes for Bucket 1 run lifecycle, SSE streaming, controls, labels, limits & messages."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Query, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from ..research_work import (
    BOARD_NAME,
    RESEARCH_EVENT,
    ResearchBoard,
    finding_reference,
    snapshot_view,
)
from .checkpoint_artifacts import project_research_evidence
from .executor import EventStreamCursor
from .manager import RunManager
from .research_handoff import MAX_PORTABLE_BYTES, adopt_finding, export_finding
from .store import SwarmsStore
from .temper_boxes_store import TemperBoxStore
from .wire import (
    SwarmsHttpError,
    build_event_page,
    build_run_event,
    build_run_limits,
    build_run_message,
    build_run_message_page,
    build_run_page,
    build_run_snapshot,
    gateway_owner_authorized,
    validate_wire_id,
)
from .wire_views import build_run_snapshot_bundle

__all__ = ["build_runs_router"]


async def _read_json_object(
    request: Request, *, max_bytes: int | None = None,
    too_large_code: str = "research_handoff_too_large",
) -> dict[str, Any]:
    if max_bytes is None:
        raw = await request.body()
    else:
        raw = bytearray()
        async for chunk in request.stream():
            if len(raw) + len(chunk) > max_bytes:
                raise SwarmsHttpError(413, code=too_large_code, title="Request body is too large")
            raw.extend(chunk)
    if not raw or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SwarmsHttpError(
            400,
            code="invalid_json",
            title="Invalid JSON body",
            detail="Request body must be valid UTF-8 JSON",
        ) from exc
    if not isinstance(parsed, dict):
        raise SwarmsHttpError(
            422,
            code="invalid_request_body",
            title="Invalid JSON object",
            detail="Request body must be a JSON object",
        )
    return parsed


async def _require_empty_body(request: Request) -> None:
    raw = await request.body()
    if raw and raw.strip():
        raise SwarmsHttpError(
            422,
            code="control_body_must_be_empty",
            title="Control body must be empty",
            detail="Run control endpoints require an empty request body",
        )


def _json_response(status: int, payload: dict[str, Any], *, replayed: bool = False) -> JSONResponse:
    headers = {"Idempotent-Replayed": "true"} if replayed else None
    return JSONResponse(status_code=status, content=payload, headers=headers)


def _load_research_log_bundle(
    store: SwarmsStore, run_id: str, outputs: list[Mapping[str, Any]]
) -> dict[str, Any]:
    log_row = next((o for o in outputs if o.get("filename") == "RESEARCH_LOG.md"), None)
    markdown = ""
    if log_row is not None:
        raw_bytes = store.get_cas_bytes(str(log_row["digest_sha256"]))
        if raw_bytes is not None:
            markdown = raw_bytes.decode("utf-8", errors="replace")
    entries: list[dict[str, object]] = []
    jsonl_row = next((o for o in outputs if o.get("filename") == "research_log.jsonl"), None)
    if jsonl_row is not None:
        raw_jsonl = store.get_cas_bytes(str(jsonl_row["digest_sha256"]))
        if raw_jsonl is not None:
            for raw_line in raw_jsonl.decode("utf-8", errors="replace").splitlines()[:250]:
                text = raw_line.strip()
                if not text:
                    continue
                try:
                    parsed = json.loads(text)
                except json.JSONDecodeError:
                    continue
                if isinstance(parsed, dict):
                    entries.append(parsed)
    return {"run_id": run_id, "markdown": markdown, "entries": entries}


def _load_visuals_bundle(
    manager: RunManager, run_id: str, record: Mapping[str, Any]
) -> dict[str, object] | None:
    candidate_roots: list[Path] = []
    run_dir_raw = record.get("work_dir") or record.get("output_dir")
    if isinstance(run_dir_raw, str) and run_dir_raw.strip():
        candidate_roots.append(Path(run_dir_raw))
    candidate_roots.append(manager.config.state_dir / "runs" / run_id)

    visuals_dir: Path | None = None
    for root in candidate_roots:
        for rel in ("visuals", "observer/visuals"):
            cand = root / rel
            if cand.is_dir():
                visuals_dir = cand
                break
        if visuals_dir is not None:
            break

    if visuals_dir is None:
        algorithm = str(record.get("algorithm") or "").strip().lower()
        profile = str(record.get("profile") or "").strip().lower()
        if (
            algorithm in {"autoresearch-swarms", "autoresearch", "ar-swarm", "ar-single", "autoresearch_swarms"}
            or profile in {"ar-swarm", "ar-single"}
        ):
            from ..visuals import build_initial_visuals_bundle

            return build_initial_visuals_bundle(record)
        return None
    bundle: dict[str, object] = {}
    for name in ("core", "candidates", "algo", "edits"):
        doc_path = visuals_dir / f"{name}.json"
        if doc_path.is_file():
            try:
                bundle[name] = json.loads(doc_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                bundle[name] = {}
        else:
            bundle[name] = {}
    return bundle


def build_runs_router(
    manager: RunManager,
    box_store: TemperBoxStore | None = None,
    *,
    owner_token_configured: bool = False,
) -> APIRouter:
    """Create the `/v1/runs` router covering lifecycle, control, limits, labels, and messages."""
    router = APIRouter()

    def require_research_owner(request: Request) -> None:
        if not gateway_owner_authorized(
            request, no_auth=manager.config.no_auth,
            owner_token_configured=owner_token_configured,
        ):
            raise SwarmsHttpError(
                403, code="research_owner_required", title="Gateway owner access required",
                detail="Use an authenticated gateway or the owner's private Unix socket",
            )

    @router.post("/v1/runs/preflight")
    async def preflight_run(request: Request) -> JSONResponse:
        body = await _read_json_object(request)
        if "project_id" in body:
            require_research_owner(request)
        report = await asyncio.to_thread(manager.preflight_run, body)
        return _json_response(200, report)

    @router.post("/v1/runs")
    async def create_run(request: Request) -> JSONResponse:
        body = await _read_json_object(request)
        idem_key = request.headers.get("Idempotency-Key")
        if "project_id" in body:
            require_research_owner(request)
        status, payload, replayed = await asyncio.to_thread(
            manager.launch_run, body, idempotency_key=idem_key,
        )
        return _json_response(status, payload, replayed=replayed)

    @router.get("/v1/runs")
    async def list_runs(
        limit: int = Query(default=20, ge=1, le=100),
        cursor: str | None = Query(default=None),
        state: str | None = Query(default=None),
        created_after: str | None = Query(default=None),
    ) -> JSONResponse:
        try:
            items, has_more, next_cursor = manager.store.list_runs(
                limit=limit, cursor=cursor, state=state, created_after=created_after
            )
        except ValueError as exc:
            raise SwarmsHttpError(
                422, code="invalid_cursor", title="Invalid cursor", detail=str(exc)
            ) from exc
        payload = build_run_page(
            [build_run_snapshot(rec) for rec in items],
            has_more=has_more,
            next_cursor=next_cursor,
        )
        return JSONResponse(status_code=200, content=payload)

    @router.get("/v1/runs/{run_id}")
    async def get_run(run_id: str) -> JSONResponse:
        record = manager._require_run(run_id)
        return JSONResponse(status_code=200, content=build_run_snapshot(record))

    @router.get("/v1/runs/{run_id}/snapshot")
    async def get_run_snapshot(
        run_id: str,
        events_limit: int = Query(default=200, ge=1, le=200),
    ) -> JSONResponse:
        try:
            validate_wire_id(run_id, "run")
        except ValueError as exc:
            raise SwarmsHttpError(
                404,
                code="run_not_found",
                title="Run not found",
                detail=f"Unknown run_id {run_id!r}",
            ) from exc
        bundle = manager.store.get_run_snapshot_data(run_id, events_limit=events_limit)
        if bundle is None:
            raise SwarmsHttpError(
                404,
                code="run_not_found",
                title="Run not found",
                detail=f"Run {run_id} does not exist",
            )
        record = bundle["run"]
        rlog_outputs = bundle.get("research_log_outputs") or bundle["outputs"]
        research_log = _load_research_log_bundle(manager.store, run_id, rlog_outputs)
        visuals = _load_visuals_bundle(manager, run_id, record)
        if box_store is not None:
            bundle["temper_boxes"] = [b.to_dict() for b in box_store.list_boxes(run_id=run_id)]
        payload = build_run_snapshot_bundle(
            bundle,
            research_log=research_log,
            visuals=visuals,
        )
        return JSONResponse(status_code=200, content=payload)

    @router.get("/v1/runs/{run_id}/research")
    async def get_run_research(run_id: str) -> JSONResponse:
        manager._require_run(run_id)
        snapshot = manager.store.get_run_snapshot_data(run_id, events_limit=1, tasks_limit=1, outputs_limit=1, messages_limit=1)
        assert snapshot is not None
        research = (snapshot["run"].get("metadata") or {}).get("research")
        return JSONResponse(status_code=200, content={"run_id": run_id, "sequence": snapshot["snapshot_seq"], "research": research})

    @router.get("/v1/runs/{run_id}/research/findings/{finding_id}")
    async def get_research_finding(
        request: Request, run_id: str, finding_id: str, include_artifacts: bool = False,
    ) -> JSONResponse:
        require_research_owner(request)
        manager._require_run(run_id)
        try:
            reference = finding_reference({"run_id": run_id, "finding_id": finding_id})
            board = ResearchBoard(manager.config.state_dir / "runs" / run_id)
            package = export_finding(board, reference, include_artifacts=include_artifacts)
        except LookupError as exc:
            raise SwarmsHttpError(404, code="research_finding_not_found", title="Finding not found") from exc
        except (ValueError, OSError) as exc:
            raise SwarmsHttpError(409, code="research_finding_unavailable", title="Finding unavailable", detail=str(exc)) from exc
        return JSONResponse(status_code=200, content={"handoff": package})

    @router.post("/v1/runs/{run_id}/research/handoffs")
    async def adopt_research_finding(request: Request, run_id: str) -> JSONResponse:
        require_research_owner(request)
        run = manager._require_run(run_id)
        target = manager.config.state_dir / "runs" / run_id
        if run["execution_closed"]:
            raise SwarmsHttpError(409, code="research_target_closed", title="Target run has closed")
        if not (target / BOARD_NAME).is_file() and run.get("algorithm") not in {
            "autoresearch", "autoresearch-swarms",
        } and run.get("profile") not in {"ar-single", "ar-swarm", "autoresearch"}:
            raise SwarmsHttpError(409, code="research_target_unavailable", title="Target run has no research board")
        body = await _read_json_object(request, max_bytes=MAX_PORTABLE_BYTES)
        try:
            if set(body) == {"source"}:
                reference = finding_reference(body["source"])
                manager._require_run(reference["run_id"])
                source = ResearchBoard(manager.config.state_dir / "runs" / reference["run_id"])
                package = export_finding(source, reference, include_artifacts=True)
            elif set(body) == {"handoff"} and isinstance(body["handoff"], dict):
                package = body["handoff"]
            else:
                raise ValueError("Supply a source reference or a signed portable finding")
            target.mkdir(parents=True, exist_ok=True)
            board = ResearchBoard(target)
            handoff = adopt_finding(manager.store, run_id, board, package)
        except LookupError as exc:
            raise SwarmsHttpError(404, code="research_finding_not_found", title="Finding not found") from exc
        except (ValueError, OSError, TypeError) as exc:
            raise SwarmsHttpError(409, code="research_finding_unavailable", title="Finding unavailable", detail=str(exc)) from exc
        revision = manager.store.research_revision(run_id)
        research = snapshot_view(board.state(), operator_view=True)
        if research["revision"] > revision:
            research["changes"] = board.changes(revision, research["revision"])
            project_research_evidence(manager.store, run_id, target, research)
            manager._emit_event(run_id, kind=RESEARCH_EVENT, payload=research)
        return JSONResponse(status_code=201, content={"handoff": handoff})

    @router.get("/v1/runs/{run_id}/wait")
    async def wait_run(
        run_id: str,
        timeout_seconds: int = Query(default=30, ge=1, le=300),
    ) -> JSONResponse:
        payload = await manager.wait_for_run(run_id, timeout_seconds=timeout_seconds)
        return JSONResponse(status_code=200, content=payload)

    @router.get("/v1/runs/{run_id}/events")
    async def list_or_stream_run_events(
        request: Request,
        run_id: str,
        limit: int = Query(default=20, ge=1, le=200),
        cursor: str | None = Query(default=None),
    ) -> Response:
        accept = request.headers.get("accept", "")
        if "text/event-stream" in accept.lower():
            manager._require_run(run_id)
            last_event_id = request.headers.get("last-event-id")
            try:
                resume = EventStreamCursor.parse(last_event_id)
                if resume.sequence:
                    _, _, _, latest = manager.store.list_events(run_id, limit=1, after_sequence=resume.sequence)
                    if latest is None or resume.sequence > int(latest):
                        raise ValueError("Last-Event-ID is ahead of the run journal")
            except ValueError as error:
                raise SwarmsHttpError(
                    422, code="invalid_cursor", title="Invalid event stream cursor", detail=str(error),
                ) from error
            return StreamingResponse(
                manager.subscribe_sse(run_id, last_event_id=last_event_id),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Content-Encoding": "identity",
                    "X-Accel-Buffering": "no",
                },
            )
        manager._require_run(run_id)
        try:
            rows, has_more, next_cursor, resume_cursor = manager.store.list_events(
                run_id, limit=limit, cursor=cursor
            )
        except ValueError as exc:
            raise SwarmsHttpError(
                422, code="invalid_cursor", title="Invalid cursor", detail=str(exc)
            ) from exc
        payload = build_event_page(
            [build_run_event(r) for r in rows],
            has_more=has_more,
            next_cursor=next_cursor,
            resume_cursor=resume_cursor,
        )
        return JSONResponse(status_code=200, content=payload)

    @router.post("/v1/runs/{run_id}/pause")
    async def pause_run(request: Request, run_id: str) -> JSONResponse:
        await _require_empty_body(request)
        idem_key = request.headers.get("Idempotency-Key")
        status, payload, replayed = await asyncio.to_thread(
            manager.pause_run, run_id, idempotency_key=idem_key,
        )
        return _json_response(status, payload, replayed=replayed)

    @router.post("/v1/runs/{run_id}/resume")
    async def resume_run(request: Request, run_id: str) -> JSONResponse:
        await _require_empty_body(request)
        idem_key = request.headers.get("Idempotency-Key")
        status, payload, replayed = await asyncio.to_thread(
            manager.resume_run, run_id, idempotency_key=idem_key,
        )
        return _json_response(status, payload, replayed=replayed)

    @router.post("/v1/runs/{run_id}/cancel")
    async def cancel_run(request: Request, run_id: str) -> JSONResponse:
        await _require_empty_body(request)
        idem_key = request.headers.get("Idempotency-Key")
        status, payload, replayed = await asyncio.to_thread(
            manager.cancel_run, run_id, idempotency_key=idem_key
        )
        return _json_response(status, payload, replayed=replayed)

    @router.patch("/v1/runs/{run_id}/labels")
    async def update_run_labels(request: Request, run_id: str) -> JSONResponse:
        body = await _read_json_object(request)
        labels = body.get("labels")
        expected_revision = body.get("expected_revision")
        if not isinstance(labels, dict) or any(
            not isinstance(k, str) or not isinstance(v, str) for k, v in labels.items()
        ):
            raise SwarmsHttpError(
                422,
                code="invalid_labels",
                title="Invalid labels",
                detail="labels must be a string-to-string object",
            )
        if type(expected_revision) is not int or expected_revision < 1:
            raise SwarmsHttpError(
                422,
                code="invalid_labels",
                title="Invalid expected_revision",
                detail="expected_revision must be an integer >= 1",
            )
        payload = manager.update_labels(run_id, labels, expected_revision=expected_revision)
        return JSONResponse(status_code=200, content=payload)

    @router.get("/v1/runs/{run_id}/limits")
    async def get_run_limits(run_id: str) -> JSONResponse:
        record = manager._require_run(run_id)
        tasks, _, _ = manager.store.list_tasks(run_id, limit=100)
        sandboxes = manager.store.list_sandboxes(run_id)
        return JSONResponse(
            status_code=200,
            content=build_run_limits(record, tasks=tasks, sandboxes=sandboxes),
        )

    @router.post("/v1/runs/{run_id}/limits")
    async def update_run_limits(request: Request, run_id: str) -> JSONResponse:
        body = await _read_json_object(request)
        idem_key = request.headers.get("Idempotency-Key")
        status, payload, replayed = await asyncio.to_thread(
            manager.update_limits, run_id, body, idempotency_key=idem_key,
        )
        return _json_response(status, payload, replayed=replayed)

    @router.post("/v1/runs/{run_id}/messages")
    async def send_run_message(request: Request, run_id: str) -> JSONResponse:
        body = await _read_json_object(request)
        idem_key = request.headers.get("Idempotency-Key")
        status, payload, replayed = await asyncio.to_thread(
            manager.send_message, run_id,
            kind=str(body.get("kind") or ""),
            text=str(body.get("text") or ""),
            recipient=body.get("recipient", "run"),
            idempotency_key=idem_key,
        )
        return _json_response(status, payload, replayed=replayed)

    @router.get("/v1/runs/{run_id}/messages")
    async def list_run_messages(
        run_id: str,
        limit: int = Query(default=20, ge=1, le=100),
        cursor: str | None = Query(default=None),
    ) -> JSONResponse:
        manager._require_run(run_id)
        try:
            rows, has_more, next_cursor = manager.store.list_messages(run_id, limit=limit, cursor=cursor)
        except ValueError as exc:
            raise SwarmsHttpError(
                422, code="invalid_cursor", title="Invalid cursor", detail=str(exc)
            ) from exc
        payload = build_run_message_page(
            [build_run_message(r) for r in rows],
            has_more=has_more,
            next_cursor=next_cursor,
        )
        return JSONResponse(status_code=200, content=payload)

    @router.get("/v1/runs/{run_id}/messages/{message_id}")
    async def get_run_message(run_id: str, message_id: str) -> JSONResponse:
        manager._require_run(run_id)
        row = manager.store.get_message(run_id, message_id)
        if row is None:
            raise SwarmsHttpError(
                404,
                code="message_not_found",
                title="Message not found",
                detail=f"Message {message_id} was not found for run {run_id}",
            )
        return JSONResponse(status_code=200, content=build_run_message(row))

    return router
