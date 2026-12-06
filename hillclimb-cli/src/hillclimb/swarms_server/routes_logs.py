"""FastAPI routes for searching a run's normalized logs (`hillclimb.run-log.v1`).

`GET /v1/runs/{run_id}/logs` searches runner events, the live-mirrored agent transcript, and
verifier output for a local run. `GET /v1/runs/{run_id}/logs/streams` lists what exists.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Query
from fastapi.responses import JSONResponse

from ..autoresearch.run_logs import (
    RUN_LOG_SCHEMA,
    SEARCH_LIMIT_DEFAULT,
    SEARCH_LIMIT_MAX,
    SNIPPET_CHARS_DEFAULT,
    SNIPPET_CHARS_MAX,
    list_run_log_streams,
    search_run_logs,
)
from .manager import RunManager
from .wire import SwarmsHttpError

__all__ = ["build_logs_router", "resolve_run_log_dir"]


def resolve_run_log_dir(manager: RunManager, run_id: str) -> Path:
    """Return the on-disk run directory for `run_id`, refusing unknown runs."""
    manager._require_run(run_id)
    run_dir = manager.config.state_dir / "runs" / run_id
    if not run_dir.is_dir():
        raise SwarmsHttpError(
            404,
            code="run_logs_unavailable",
            title="Run logs unavailable",
            detail=f"Run {run_id} has no local run directory at {run_dir}",
        )
    return run_dir


def _split_csv(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    return parts or None


def _parse_cursor(raw: str | None) -> dict[str, int] | None:
    if raw is None or not raw.strip():
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SwarmsHttpError(
            422, code="invalid_cursor", title="Invalid cursor", detail=f"cursor must be JSON: {exc}"
        ) from exc
    if not isinstance(parsed, dict) or not all(
        isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool) and v >= 0
        for k, v in parsed.items()
    ):
        raise SwarmsHttpError(
            422,
            code="invalid_cursor",
            title="Invalid cursor",
            detail="cursor must be a JSON object of {stream: non-negative line}",
        )
    return parsed


def build_logs_router(manager: RunManager) -> APIRouter:
    """Create the `/v1/runs/{run_id}/logs` search router.

    Handlers are sync so multi-MB transcript scans run in the threadpool, not on the event loop.
    """
    router = APIRouter()

    @router.get("/v1/runs/{run_id}/logs/streams")
    def get_run_log_streams(run_id: str) -> JSONResponse:
        run_dir = resolve_run_log_dir(manager, run_id)
        streams = [s.to_dict() for s in list_run_log_streams(run_dir)]
        return JSONResponse(
            status_code=200,
            content={"schema": RUN_LOG_SCHEMA, "run_id": run_id, "streams": streams},
        )

    @router.get("/v1/runs/{run_id}/logs")
    def get_run_logs(
        run_id: str,
        q: str | None = Query(default=None, max_length=400),
        regex: bool = False,
        streams: str | None = Query(default=None, max_length=1000),
        slot: str | None = Query(default=None, max_length=128),
        kinds: str | None = Query(default=None, max_length=200),
        limit: int = Query(default=SEARCH_LIMIT_DEFAULT, ge=1, le=SEARCH_LIMIT_MAX),
        snippet_chars: int = Query(default=SNIPPET_CHARS_DEFAULT, ge=80, le=SNIPPET_CHARS_MAX),
        cursor: str | None = Query(default=None, max_length=8000),
        tail: bool = False,
    ) -> JSONResponse:
        run_dir = resolve_run_log_dir(manager, run_id)
        try:
            result: dict[str, Any] = search_run_logs(
                run_dir,
                query=q,
                regex=regex,
                streams=_split_csv(streams),
                slot=slot,
                kinds=_split_csv(kinds),
                limit=limit,
                snippet_chars=snippet_chars,
                cursor=_parse_cursor(cursor),
                tail=tail,
            )
        except ValueError as exc:
            raise SwarmsHttpError(
                422, code="invalid_log_query", title="Invalid log query", detail=str(exc)
            ) from exc
        result["run_id"] = run_id
        return JSONResponse(status_code=200, content=result)

    return router
