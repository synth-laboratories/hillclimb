"""FastAPI routes for catalog, outputs, inspection projections, and 501 cloud-only refusals."""

from __future__ import annotations

import asyncio
from hashlib import sha256
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Query, Request
from fastapi.responses import JSONResponse, Response

from ..launcher import default_daemon
from ..run_results import ATTEMPTS_AFTER_MAX, result_receipt
from .catalog import (
    build_families_payload,
    build_launch_choices_payload,
    build_profiles_payload,
)
from .manager import RunManager
from .wire import (
    SwarmsHttpError,
    build_output_page,
    build_run_allocation,
    build_run_configuration,
    build_run_output,
    build_run_program,
    build_run_report,
    build_run_result,
    build_run_sandboxes,
    build_run_task_page,
    problem_response,
)

__all__ = ["build_resources_router"]


def _unsupported_local_response(request: Request) -> JSONResponse:
    return problem_response(
        501,
        type_uri="urn:synth:error:unsupported_in_local_mode",
        title="Unsupported in local mode",
        detail=f"Route {request.method} {request.url.path} is only available on hosted Cloud Swarms.",
        code="unsupported_in_local_mode",
        instance=request.url.path,
        stage="local_gateway",
    )


def build_resources_router(manager: RunManager) -> APIRouter:
    """Create routes for catalog, run resources/projections, and 501 cloud-only endpoints."""
    router = APIRouter()

    # -- Catalog & Launch Menu -----------------------------------------------

    @router.get("/v1/families")
    async def list_families() -> JSONResponse:
        return JSONResponse(status_code=200, content=build_families_payload())

    @router.get("/v1/profiles")
    async def list_profiles(research_task: str | None = Query(default=None)) -> JSONResponse:
        return JSONResponse(
            status_code=200,
            content=build_profiles_payload(research_task=research_task),
        )

    @router.get("/v1/launch-choices")
    async def get_launch_choices(
        profile: str | None = Query(default=None),
        domicile_requirement: str | None = Query(default=None),
        parallel_workers: int | None = Query(default=None),
        wall_time_seconds: int | None = Query(default=None),
        maximum_charge: str | None = Query(default=None),
    ) -> JSONResponse:
        payload = build_launch_choices_payload(
            profile=profile,
            domicile_requirement=domicile_requirement,
            parallel_workers=parallel_workers,
            wall_time_seconds=wall_time_seconds,
            maximum_charge=maximum_charge,
        )
        return JSONResponse(status_code=200, content=payload)

    # -- Run Result, Report, Configuration, Program --------------------------

    @router.get("/v1/runs/{run_id}/result")
    async def get_run_result(
        run_id: str, projection: Literal["hillclimb.cli.results.v1"] | None = None,
        attempts_after: int | None = Query(default=None, ge=0, le=ATTEMPTS_AFTER_MAX),
    ) -> JSONResponse:
        record = manager._require_run(run_id)
        if projection is not None:
            runs = manager.config.state_dir.expanduser().resolve() / "runs"
            directory = runs / run_id
            # Only a registered gateway-owned directory can select the local reader.
            if runs.is_symlink() or directory.is_symlink():
                raise SwarmsHttpError(409, code="run_directory_mismatch", title="Run directory mismatch",
                                      detail="Verify the registered native run directory.")
            receipt, code = await asyncio.to_thread(
                result_receipt, directory, UUID(str(record["hillclimb_run_id"])), daemon=default_daemon(),
                attempts_after=attempts_after,
            )
            return JSONResponse(
                content=receipt, status_code=200 if code == 0 else 503,
                headers={"Hillclimb-Run-Id": run_id, "Hillclimb-Producer-Run-Id": str(record["hillclimb_run_id"])},
            )
        if not record["execution_closed"]:
            raise SwarmsHttpError(
                409,
                code="result_unavailable",
                title="Result unavailable",
                detail=f"Run {run_id} has not reached a terminal state yet",
            )
        result = manager.store.named_outputs(run_id, ("result.md",)).get("result.md")
        outputs = [result] if result is not None else manager.store.list_outputs(run_id, limit=1)[0]
        answer_out = outputs[0] if outputs and record["result_available"] else None
        return JSONResponse(
            status_code=200,
            content=build_run_result(record, outputs=outputs, answer_output=answer_out),
        )

    @router.get("/v1/runs/{run_id}/report")
    async def get_run_report(run_id: str) -> JSONResponse:
        record = manager._require_run(run_id)
        sandboxes = manager.store.list_sandboxes(run_id)
        return JSONResponse(status_code=200, content=build_run_report(record, sandboxes=sandboxes))

    @router.get("/v1/runs/{run_id}/configuration")
    async def get_run_configuration(run_id: str) -> JSONResponse:
        record = manager._require_run(run_id)
        return JSONResponse(status_code=200, content=build_run_configuration(record))

    @router.get("/v1/runs/{run_id}/program")
    async def get_run_program(run_id: str) -> JSONResponse:
        record = manager._require_run(run_id)
        return JSONResponse(status_code=200, content=build_run_program(record))

    # -- Run Outputs (CAS-backed) --------------------------------------------

    @router.get("/v1/runs/{run_id}/outputs")
    async def list_run_outputs(
        run_id: str,
        limit: int = Query(default=20, ge=1, le=100),
        cursor: str | None = Query(default=None),
    ) -> JSONResponse:
        manager._require_run(run_id)
        try:
            rows, has_more, next_cursor = manager.store.list_outputs(run_id, limit=limit, cursor=cursor)
        except ValueError as exc:
            raise SwarmsHttpError(
                422, code="invalid_cursor", title="Invalid cursor", detail=str(exc)
            ) from exc
        payload = build_output_page(
            [build_run_output(r) for r in rows],
            has_more=has_more,
            next_cursor=next_cursor,
        )
        return JSONResponse(status_code=200, content=payload)

    @router.get("/v1/runs/{run_id}/outputs/{output_id}")
    async def get_run_output(run_id: str, output_id: str) -> JSONResponse:
        manager._require_run(run_id)
        row = manager.store.get_output(run_id, output_id)
        if row is None:
            raise SwarmsHttpError(
                404,
                code="output_not_found",
                title="Output not found",
                detail=f"Output {output_id} was not found for run {run_id}",
            )
        return JSONResponse(status_code=200, content=build_run_output(row))

    @router.get("/v1/runs/{run_id}/outputs/{output_id}/content")
    async def get_run_output_content(
        run_id: str,
        output_id: str,
        revision_id: str = Query(...),
        digest_sha256: str = Query(...),
    ) -> Response:
        manager._require_run(run_id)
        row = manager.store.get_output(run_id, output_id)
        if row is None:
            raise SwarmsHttpError(
                404,
                code="output_not_found",
                title="Output not found",
                detail=f"Output {output_id} was not found for run {run_id}",
            )
        if row["revision_id"] != revision_id or row["digest_sha256"] != digest_sha256:
            raise SwarmsHttpError(
                409,
                code="output_pin_mismatch",
                title="Output revision/digest mismatch",
                detail="Requested revision_id or digest_sha256 does not match the stored output",
            )
        content = manager.store.get_cas_bytes(digest_sha256)
        if content is None:
            raise SwarmsHttpError(
                404,
                code="output_bytes_missing",
                title="Output bytes missing",
                detail=f"CAS content for digest {digest_sha256} is missing",
            )
        if len(content) != int(row["byte_size"]) or sha256(content).hexdigest() != digest_sha256:
            raise SwarmsHttpError(
                500, code="output_integrity_failed", title="Output integrity check failed",
                detail=f"Stored bytes do not match the receipt for output {output_id}",
            )
        return Response(
            content=content,
            status_code=200,
            media_type=str(row["media_type"]),
            headers={
                "X-Synth-Output-Revision": str(row["revision_id"]),
                "X-Synth-Content-SHA256": str(row["digest_sha256"]),
                "Content-Length": str(len(content)),
            },
        )

    # -- Run Tasks, Allocation, Sandboxes ------------------------------------

    @router.get("/v1/runs/{run_id}/tasks")
    async def list_run_tasks(
        run_id: str,
        limit: int = Query(default=20, ge=1, le=100),
        cursor: str | None = Query(default=None),
    ) -> JSONResponse:
        record = manager._require_run(run_id)
        try:
            rows, has_more, next_cursor = manager.store.list_tasks(run_id, limit=limit, cursor=cursor)
        except ValueError as exc:
            raise SwarmsHttpError(
                422, code="invalid_cursor", title="Invalid cursor", detail=str(exc)
            ) from exc
        run_state = str(record.get("state") or "").strip().lower()
        if run_state in {"completed", "failed", "cancelled"}:
            terminal_task_state = "completed" if run_state == "completed" else "aborted"
            rows = [
                {**row, "state": terminal_task_state}
                if str(row.get("state") or "").strip().lower() in {"running", "queued", "pending", "active"}
                else row
                for row in rows
            ]
        return JSONResponse(
            status_code=200,
            content=build_run_task_page(rows, has_more=has_more, next_cursor=next_cursor),
        )

    @router.get("/v1/runs/{run_id}/allocation")
    async def get_run_allocation(run_id: str) -> JSONResponse:
        record = manager._require_run(run_id)
        return JSONResponse(status_code=200, content=build_run_allocation(record))

    @router.get("/v1/runs/{run_id}/sandboxes")
    async def get_run_sandboxes(run_id: str) -> JSONResponse:
        record = manager._require_run(run_id)
        sandboxes = manager.store.list_sandboxes(run_id)
        return JSONResponse(status_code=200, content=build_run_sandboxes(record, sandboxes))

    @router.get("/v1/runs/{run_id}/research-log")
    async def get_run_research_log(run_id: str) -> JSONResponse:
        import json as _json

        manager._require_run(run_id)
        outputs = manager.store.named_outputs(run_id, ("RESEARCH_LOG.md", "research_log.jsonl"))
        log_row = outputs.get("RESEARCH_LOG.md")
        markdown = ""
        if log_row is not None:
            raw_bytes = manager.store.get_cas_bytes(str(log_row["digest_sha256"]))
            if raw_bytes is not None:
                markdown = raw_bytes.decode("utf-8", errors="replace")
        entries: list[dict[str, object]] = []
        jsonl_row = outputs.get("research_log.jsonl")
        if jsonl_row is not None:
            raw_jsonl = manager.store.get_cas_bytes(str(jsonl_row["digest_sha256"]))
            if raw_jsonl is not None:
                for raw_line in raw_jsonl.decode("utf-8", errors="replace").splitlines()[:250]:
                    text = raw_line.strip()
                    if not text:
                        continue
                    try:
                        parsed = _json.loads(text)
                    except _json.JSONDecodeError:
                        continue
                    if isinstance(parsed, dict):
                        entries.append(parsed)
        return JSONResponse(
            status_code=200,
            content={"run_id": run_id, "markdown": markdown, "entries": entries},
        )

    @router.get("/v1/runs/{run_id}/visuals")
    async def get_run_visuals(run_id: str) -> JSONResponse:
        import json as _json
        from pathlib import Path as _Path

        record = manager._require_run(run_id)
        candidate_roots: list[_Path] = []
        run_dir_raw = record.get("work_dir") or record.get("output_dir")
        if isinstance(run_dir_raw, str) and run_dir_raw.strip():
            candidate_roots.append(_Path(run_dir_raw))
        candidate_roots.append(manager.config.state_dir / "runs" / run_id)

        visuals_dir: _Path | None = None
        for root in candidate_roots:
            for rel in ("visuals", "observer/visuals"):
                cand = root / rel
                if cand.is_dir():
                    visuals_dir = cand
                    break
            if visuals_dir is not None:
                break

        if visuals_dir is not None:
            bundle: dict[str, object] = {}
            for name in ("core", "candidates", "algo", "edits"):
                doc_path = visuals_dir / f"{name}.json"
                if doc_path.is_file():
                    try:
                        bundle[name] = _json.loads(doc_path.read_text(encoding="utf-8"))
                    except (OSError, _json.JSONDecodeError):
                        bundle[name] = {}
                else:
                    bundle[name] = {}
            return JSONResponse(status_code=200, content=bundle)

        algorithm = str(record.get("algorithm") or "").strip().lower()
        profile = str(record.get("profile") or "").strip().lower()
        if (
            algorithm in {"autoresearch-swarms", "autoresearch", "ar-swarm", "ar-single", "autoresearch_swarms"}
            or profile in {"ar-swarm", "ar-single"}
        ):
            from ..visuals import build_initial_visuals_bundle

            return JSONResponse(status_code=200, content=build_initial_visuals_bundle(record))

        raise SwarmsHttpError(
            404,
            code="visuals_unavailable",
            title="Visuals Unavailable",
            detail=f"No Canvas visuals bundle published for run {run_id}",
        )

    @router.post("/v1/skills")
    async def upload_skill_bundle(request: Request) -> JSONResponse:
        import json as _json

        from ..request import RequestRefusalError, SkillBundle, SkillNamespace

        raw = await request.body()
        try:
            body = _json.loads(raw.decode("utf-8")) if raw else {}
        except (UnicodeDecodeError, _json.JSONDecodeError) as exc:
            raise SwarmsHttpError(
                400, code="invalid_json", title="Invalid JSON", detail="Skill body must be UTF-8 JSON"
            ) from exc
        if not isinstance(body, dict):
            raise SwarmsHttpError(
                422, code="invalid_skill_bundle", title="Invalid skill bundle", detail="Body must be a JSON object"
            )
        try:
            bundle = SkillBundle.from_wire(body, expected_namespace=SkillNamespace.CALLER)
        except RequestRefusalError as refusal:
            raise SwarmsHttpError(
                422, code=refusal.code, title="Invalid skill bundle", detail=str(refusal)
            ) from refusal
        serialized = _json.dumps(bundle.to_dict(include_content=True), sort_keys=True, separators=(",", ":")).encode("utf-8")
        cas_digest, _ = manager.store.put_cas_bytes(serialized)
        return JSONResponse(
            status_code=201,
            content={
                "skill_id": bundle.skill_id,
                "name": bundle.name,
                "namespace": bundle.namespace.value,
                "digest_sha256": bundle.digest_sha256,
                "cas_sha256": cas_digest,
                "total_bytes": bundle.total_bytes,
                "has_scripts": bundle.has_scripts,
            },
        )

    # -- Cloud-Only Routes -> Clean 501 application/problem+json -------------

    @router.api_route(
        "/v1/notebooks/{notebook_id}/research-log",
        methods=["GET", "POST", "PUT", "DELETE", "PATCH"],
    )
    @router.api_route(
        "/v1/notebooks/{notebook_id}/research-log/{path:path}",
        methods=["GET", "POST", "PUT", "DELETE", "PATCH"],
    )
    @router.api_route(
        "/v1/notebooks/{notebook_id}/artifacts",
        methods=["GET", "POST", "PUT", "DELETE", "PATCH"],
    )
    @router.api_route(
        "/v1/notebooks/{notebook_id}/artifacts/{path:path}",
        methods=["GET", "POST", "PUT", "DELETE", "PATCH"],
    )
    @router.api_route("/v1/artifacts", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
    @router.api_route("/v1/artifacts/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
    @router.api_route("/v1/files", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
    @router.api_route("/v1/files/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
    @router.api_route("/v1/uploads", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
    @router.api_route("/v1/uploads/{upload_id}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
    @router.api_route(
        "/v1/uploads/{upload_id}/finalize", methods=["GET", "POST", "PUT", "DELETE", "PATCH"]
    )
    @router.api_route("/v1/account", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
    @router.api_route("/v1/account/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
    @router.api_route("/v1/billing", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
    @router.api_route("/v1/billing/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
    @router.api_route("/v1/promo", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
    @router.api_route("/v1/promo/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
    @router.api_route("/v1/promotions", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
    @router.api_route(
        "/v1/promotions/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"]
    )
    async def unsupported_cloud_route(request: Request) -> JSONResponse:
        return _unsupported_local_response(request)

    return router
