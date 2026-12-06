"""Phase 2 `experiments` SQLite WAL + CAS store, validation, trial linkage, and FastAPI router."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
from typing import Any
from uuid import UUID

from .store import SwarmsStore
from .store_schema import decode_experiment, dumps_json
from .wire import SwarmsHttpError, encode_wire_id, format_opt_charge, new_wire_id, request_body_hash, utc_now_rfc3339

__all__ = [
    "build_experiments_router", "build_trial_records",
    "create_experiment", "get_experiment", "list_experiments", "revise_experiment",
]

_CREATE_KEYS = frozenset(
    {"notebook_id", "run_id", "title", "specification", "hypothesis", "arms", "pinned_inputs", "stopping_criteria"}
)
_REVISE_KEYS = frozenset({"title", "specification", "hypothesis", "arms", "stopping_criteria"})
_MAX_ID_LEN, _MAX_IDEM_LEN = 256, 128


def _bad(detail: str, *, status: int = 422, code: str = "invalid_experiment_request", title: str = "Invalid experiment request") -> SwarmsHttpError:
    return SwarmsHttpError(status, code=code, title=title, detail=detail)


def _req_str(value: Any, name: str, *, max_len: int | None = None) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise _bad(f"{name} must be a non-empty string without NUL bytes", title=f"Invalid {name}")
    if max_len is not None and len(value) > max_len:
        raise _bad(f"{name} exceeds maximum length of {max_len}", title=f"Invalid {name}")
    return value


def _opt_str(value: Any, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or "\x00" in value:
        raise _bad(f"{name} must be a string without NUL bytes or null", title=f"Invalid {name}")
    return value


def _validate_arms(value: Any) -> list[str]:
    if not isinstance(value, list) or not value or any(not isinstance(x, str) or not x.strip() or "\x00" in x for x in value):
        raise _bad("arms must be a non-empty array of non-empty strings without NUL bytes", title="Invalid arms")
    return list(value)


def _validate_pinned_inputs(value: Any) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or any(not isinstance(x, str) or "\x00" in x for x in value):
        raise _bad("pinned_inputs must be an array of strings without NUL bytes", title="Invalid pinned_inputs")
    return list(value)


def _require_idempotency_key(raw_key: str | None) -> str:
    if not isinstance(raw_key, str) or not raw_key.strip() or "\x00" in raw_key:
        raise _bad("Idempotency-Key header is required for experiment mutations", status=400, code="missing_idempotency_key", title="Missing Idempotency-Key")
    cleaned = raw_key.strip()
    if len(cleaned) > _MAX_IDEM_LEN:
        raise _bad(f"Idempotency-Key exceeds maximum length of {_MAX_IDEM_LEN}", code="invalid_idempotency_key", title="Invalid Idempotency-Key")
    return cleaned


def _check_idempotency(store: SwarmsStore, scope: str, idem_key: str, req_hash: str) -> tuple[int, dict[str, Any]] | None:
    status, cached = store.lookup_idempotency(scope, idem_key, req_hash)
    if status == "conflict":
        raise _bad("Idempotency-Key was already used with a different request payload", status=409, code="idempotency_conflict", title="Idempotency key conflict")
    return cached if (status == "replay" and cached is not None) else None


def _build_provenance(
    store: SwarmsStore,
    *,
    experiment_id: str,
    notebook_id: str,
    run_id: str,
    revision: int,
    title: str,
    specification: str,
    hypothesis: str | None,
    arms: Sequence[str],
    pinned_inputs: Sequence[str],
    stopping_criteria: str | None,
) -> dict[str, str]:
    canonical = {
        "experiment_id": experiment_id,
        "notebook_id": notebook_id,
        "run_id": run_id,
        "revision": int(revision),
        "title": title,
        "specification": specification,
        "hypothesis": hypothesis,
        "arms": list(arms),
        "pinned_inputs": list(pinned_inputs),
        "stopping_criteria": stopping_criteria,
    }
    digest_sha256, _ = store.put_cas_bytes(dumps_json(canonical).encode("utf-8"))
    return {
        "source": "research",
        "kind": "experiment",
        "record_id": experiment_id,
        "revision": f"v{int(revision)}",
        "digest_sha256": digest_sha256,
    }


def _deterministic_trial_id(experiment_id: str, run_id: str, task_id: str) -> str:
    raw = hashlib.sha256(f"trial:{experiment_id}:{run_id}:{task_id}".encode("utf-8")).digest()[:16]
    return encode_wire_id("trl", UUID(bytes=raw))


def build_trial_records(
    *,
    experiment_id: str,
    run_id: str,
    arms: Sequence[str],
    tasks: Sequence[Mapping[str, Any]],
    seed_score: float | None = None,
    best_score: float | None = None,
    spent_usd: float | None = None,
    accounting_final: bool = False,
    artifact_ids: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Project local run tasks/steps into strict `ResearchTrialRecord` wire dicts."""
    if not tasks or not arms:
        return []
    trials: list[dict[str, Any]] = []
    prev_trial_id: str | None = None
    last_idx = len(tasks) - 1
    for idx, task in enumerate(tasks):
        task_id = str(task.get("task_id") or f"task-{idx + 1}")
        state = str(task.get("state") or "completed")
        trial_id = _deterministic_trial_id(experiment_id, run_id, task_id)
        is_last = idx == last_idx

        score_val: float | None = None
        if task_id == "seed" and seed_score is not None:
            score_val = float(seed_score)
        elif is_last and best_score is not None:
            score_val = float(best_score)

        scores: list[dict[str, Any]] = []
        if score_val is not None:
            score_digest = hashlib.sha256(
                dumps_json({"trial_id": trial_id, "task_id": task_id, "reward": score_val}).encode("utf-8")
            ).hexdigest()
            scores.append(
                {
                    "record": {
                        "source": "run",
                        "kind": "trial_score",
                        "record_id": trial_id,
                        "revision": "v1",
                        "digest_sha256": score_digest,
                    },
                    "outcome": "scored" if state == "completed" else state,
                    "verification": "local_evaluator",
                    "scorer_receipt": None,
                    "measurements": [{"name": "reward", "value": score_val, "unit": "score", "uncertainty": None}],
                    "missing_evidence": [],
                }
            )

        charge = format_opt_charge(spent_usd, final=accounting_final) if is_last else None
        uplift: float | None = None
        if is_last and best_score is not None and seed_score is not None and spent_usd is not None and float(spent_usd) > 0.0:
            uplift = float((float(best_score) - float(seed_score)) / float(spent_usd))

        trials.append(
            {
                "trial_id": trial_id,
                "experiment_id": experiment_id,
                "arm": str(arms[idx % len(arms)]),
                "parent_trial_id": prev_trial_id,
                "depth": int(idx),
                "state": state,
                "charge": charge,
                "uplift_per_dollar": uplift,
                "scores": scores,
                "deviations": [],
                "artifact_ids": list(artifact_ids) if is_last else [],
                "note_ids": [],
            }
        )
        prev_trial_id = trial_id
    return trials


def _project_run_trials(store: SwarmsStore, row: Mapping[str, Any]) -> list[dict[str, Any]]:
    run_id = str(row["run_id"])
    run = store.get_run(run_id)
    if run is None:
        return []
    tasks, _, _ = store.list_tasks(run_id, limit=100)
    if not tasks:
        return []
    outputs, _, _ = store.list_outputs(run_id, limit=100)
    return build_trial_records(
        experiment_id=str(row["experiment_id"]),
        run_id=run_id,
        arms=row["arms"],
        tasks=tasks,
        seed_score=run.get("seed_score"),
        best_score=run.get("best_score"),
        spent_usd=run.get("spent_usd"),
        accounting_final=bool(run.get("accounting_final", False)),
        artifact_ids=[str(item["output_id"]) for item in outputs],
    )


def _format_record(store: SwarmsStore, row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "experiment_id": str(row["experiment_id"]),
        "notebook_id": str(row["notebook_id"]),
        "run_id": str(row["run_id"]),
        "revision": int(row["revision"]),
        "title": str(row["title"]),
        "specification": str(row["specification"]),
        "hypothesis": row["hypothesis"],
        "arms": list(row["arms"]),
        "pinned_inputs": list(row["pinned_inputs"]),
        "stopping_criteria": row["stopping_criteria"],
        "provenance": dict(row["provenance"]),
        "trials": _project_run_trials(store, row),
    }


def _fetch_row(store: SwarmsStore, experiment_id: str) -> dict[str, Any] | None:
    conn = store._open_read_connection()
    try:
        row = conn.execute("SELECT * FROM experiments WHERE experiment_id = ?", (experiment_id,)).fetchone()
    finally:
        conn.close()
    return decode_experiment(row) if row is not None else None


def create_experiment(
    store: SwarmsStore, notebook_id: str, body: Mapping[str, Any], *, idempotency_key: str | None
) -> tuple[int, dict[str, Any], bool]:
    """Validate and persist a new experiment record with exact idempotency semantics."""
    clean_nb = _req_str(notebook_id, "notebook_id", max_len=_MAX_ID_LEN)
    idem_key = _require_idempotency_key(idempotency_key)
    scope, req_hash = f"POST:/v1/notebooks/{clean_nb}/experiments", request_body_hash(body)
    replayed = _check_idempotency(store, scope, idem_key, req_hash)
    if replayed is not None:
        return replayed[0], replayed[1], True

    unknown = sorted(set(body.keys()) - _CREATE_KEYS)
    if unknown:
        raise _bad(f"Unexpected fields in CreateResearchExperimentRequest: {', '.join(unknown)}")
    if body.get("notebook_id") is not None and body.get("notebook_id") != clean_nb:
        raise _bad("body.notebook_id must match path notebook_id when provided")

    run_id = _req_str(body.get("run_id"), "run_id", max_len=_MAX_ID_LEN)
    title = _req_str(body.get("title"), "title")
    specification = _req_str(body.get("specification"), "specification")
    hypothesis = _opt_str(body.get("hypothesis"), "hypothesis")
    arms = _validate_arms(body.get("arms"))
    pinned_inputs = _validate_pinned_inputs(body.get("pinned_inputs"))
    stopping_criteria = _opt_str(body.get("stopping_criteria"), "stopping_criteria")

    experiment_id, revision, now = new_wire_id("exp"), 1, utc_now_rfc3339()
    provenance = _build_provenance(
        store,
        experiment_id=experiment_id,
        notebook_id=clean_nb,
        run_id=run_id,
        revision=revision,
        title=title,
        specification=specification,
        hypothesis=hypothesis,
        arms=arms,
        pinned_inputs=pinned_inputs,
        stopping_criteria=stopping_criteria,
    )
    with store._lock:
        store._write_conn.execute(
            "INSERT INTO experiments ("
            "experiment_id, notebook_id, run_id, revision, title, specification, hypothesis, "
            "arms_json, pinned_inputs_json, stopping_criteria, provenance_json, created_at, updated_at"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                experiment_id, clean_nb, run_id, revision, title, specification, hypothesis,
                dumps_json(arms), dumps_json(pinned_inputs), stopping_criteria, dumps_json(provenance), now, now,
            ),
        )
        store._write_conn.commit()
    created = _fetch_row(store, experiment_id)
    assert created is not None
    record = _format_record(store, created)
    store.save_idempotency(scope, idem_key, req_hash, 201, record)
    return 201, record, False


def list_experiments(store: SwarmsStore, notebook_id: str, *, run_id: str | None = None) -> dict[str, Any]:
    """List persisted experiments in a notebook, optionally filtered by `run_id`."""
    clean_nb = _req_str(notebook_id, "notebook_id", max_len=_MAX_ID_LEN)
    clean_run = run_id.strip() if isinstance(run_id, str) and run_id.strip() else None
    conn = store._open_read_connection()
    try:
        if clean_run is not None:
            rows = conn.execute(
                "SELECT * FROM experiments WHERE notebook_id = ? AND run_id = ? ORDER BY seq_id ASC",
                (clean_nb, clean_run),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM experiments WHERE notebook_id = ? ORDER BY seq_id ASC", (clean_nb,)
            ).fetchall()
    finally:
        conn.close()
    return {
        "items": [_format_record(store, decode_experiment(row)) for row in rows],
        "next_cursor": None,
        "has_more": False,
    }


def get_experiment(store: SwarmsStore, experiment_id: str) -> dict[str, Any]:
    """Fetch a single persisted experiment record or raise 404."""
    clean_id = _req_str(experiment_id, "experiment_id", max_len=_MAX_ID_LEN)
    row = _fetch_row(store, clean_id)
    if row is None:
        raise _bad(f"Experiment {clean_id} does not exist", status=404, code="experiment_not_found", title="Experiment not found")
    return _format_record(store, row)


def revise_experiment(
    store: SwarmsStore, experiment_id: str, body: Mapping[str, Any], *, idempotency_key: str | None
) -> tuple[int, dict[str, Any], bool]:
    """Increment experiment revision, recompute CAS provenance digest, and enforce idempotency."""
    clean_id = _req_str(experiment_id, "experiment_id", max_len=_MAX_ID_LEN)
    idem_key = _require_idempotency_key(idempotency_key)
    scope, req_hash = f"POST:/v1/experiments/{clean_id}/revisions", request_body_hash(body)
    replayed = _check_idempotency(store, scope, idem_key, req_hash)
    if replayed is not None:
        return replayed[0], replayed[1], True

    unknown = sorted(set(body.keys()) - _REVISE_KEYS)
    if unknown:
        raise _bad(f"Unexpected fields in ReviseResearchExperimentRequest: {', '.join(unknown)}")
    existing = _fetch_row(store, clean_id)
    if existing is None:
        raise _bad(f"Experiment {clean_id} does not exist", status=404, code="experiment_not_found", title="Experiment not found")

    title = _req_str(body["title"], "title") if body.get("title") is not None else str(existing["title"])
    specification = _req_str(body["specification"], "specification") if body.get("specification") is not None else str(existing["specification"])
    hypothesis = _opt_str(body["hypothesis"], "hypothesis") if body.get("hypothesis") is not None else existing["hypothesis"]
    arms = _validate_arms(body["arms"]) if body.get("arms") is not None else list(existing["arms"])
    stopping_criteria = _opt_str(body["stopping_criteria"], "stopping_criteria") if body.get("stopping_criteria") is not None else existing["stopping_criteria"]

    next_rev, now = int(existing["revision"]) + 1, utc_now_rfc3339()
    provenance = _build_provenance(
        store,
        experiment_id=clean_id,
        notebook_id=str(existing["notebook_id"]),
        run_id=str(existing["run_id"]),
        revision=next_rev,
        title=title,
        specification=specification,
        hypothesis=hypothesis,
        arms=arms,
        pinned_inputs=existing["pinned_inputs"],
        stopping_criteria=stopping_criteria,
    )
    with store._lock:
        store._write_conn.execute(
            "UPDATE experiments SET revision = ?, title = ?, specification = ?, hypothesis = ?, "
            "arms_json = ?, stopping_criteria = ?, provenance_json = ?, updated_at = ? WHERE experiment_id = ?",
            (next_rev, title, specification, hypothesis, dumps_json(arms), stopping_criteria, dumps_json(provenance), now, clean_id),
        )
        store._write_conn.commit()
    updated = _fetch_row(store, clean_id)
    assert updated is not None
    record = _format_record(store, updated)
    store.save_idempotency(scope, idem_key, req_hash, 200, record)
    return 200, record, False


def build_experiments_router(manager: Any) -> Any:
    """Create the FastAPI router serving the 4 `synth-v1` experiment routes."""
    from fastapi import APIRouter, Query, Request
    from fastapi.responses import JSONResponse

    router = APIRouter()

    async def _read_json_object(request: Any) -> dict[str, Any]:
        raw = await request.body()
        if not raw or not raw.strip():
            return {}
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise _bad("Request body must be valid UTF-8 JSON", status=400, code="invalid_json", title="Invalid JSON body") from exc
        if not isinstance(parsed, dict):
            raise _bad("Request body must be a JSON object", code="invalid_request_body", title="Invalid JSON object")
        return parsed

    async def create_route(notebook_id: str, request: Any) -> Any:
        status, payload, replayed = create_experiment(
            manager.store, notebook_id, await _read_json_object(request), idempotency_key=request.headers.get("Idempotency-Key")
        )
        return JSONResponse(status_code=status, content=payload, headers={"Idempotent-Replayed": "true"} if replayed else None)

    async def list_route(notebook_id: str, run_id: str | None = Query(default=None)) -> Any:
        return JSONResponse(status_code=200, content=list_experiments(manager.store, notebook_id, run_id=run_id))

    async def get_route(experiment_id: str) -> Any:
        return JSONResponse(status_code=200, content=get_experiment(manager.store, experiment_id))

    async def revise_route(experiment_id: str, request: Any) -> Any:
        status, payload, replayed = revise_experiment(
            manager.store, experiment_id, await _read_json_object(request), idempotency_key=request.headers.get("Idempotency-Key")
        )
        return JSONResponse(status_code=status, content=payload, headers={"Idempotent-Replayed": "true"} if replayed else None)

    create_route.__annotations__ = {"notebook_id": str, "request": Request, "return": JSONResponse}
    list_route.__annotations__ = {"notebook_id": str, "run_id": str | None, "return": JSONResponse}
    get_route.__annotations__ = {"experiment_id": str, "return": JSONResponse}
    revise_route.__annotations__ = {"experiment_id": str, "request": Request, "return": JSONResponse}

    router.add_api_route("/v1/notebooks/{notebook_id}/experiments", create_route, methods=["POST"])
    router.add_api_route("/v1/notebooks/{notebook_id}/experiments", list_route, methods=["GET"])
    router.add_api_route("/v1/experiments/{experiment_id}", get_route, methods=["GET"])
    router.add_api_route("/v1/experiments/{experiment_id}/revisions", revise_route, methods=["POST"])
    return router
