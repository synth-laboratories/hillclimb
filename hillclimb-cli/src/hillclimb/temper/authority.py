"""Single authoritative storage, routing, and CAS boundary for Temper Boxes.

SynthStyle compliance:
- `one_authoritative_source` (#22): unified path resolver, snapshot merge, and target router.
- `no_fallbacks` (#1) & `upstream_http_timeout_is_in_doubt_not_db_unavailable` (#6):
  HTTP timeouts raise `TemperBoxInDoubtError` (`HillclimbError`) and HTTP 4xx/5xx errors
  propagate cleanly; local SQLite is used only for Cloud Swarms runs without server-side
  `/v1/temper-boxes`, unconfigured gateways, or explicit HTTP 404/501 unsupported responses.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence, Set as AbstractSet
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from enum import StrEnum
import math
import os
from pathlib import Path
from typing import Any, Literal, Optional, Protocol, runtime_checkable

import httpx

from ..client import HillclimbError
from ..swarms_server.temper_boxes_store import BoxNotFoundError, RevisionConflictError, TemperBoxStore
from ..temper_boxes import BoxPhase, BoxReceipt, OwnerKind, TemperBoxState, list_temper_box_templates
from ..tui_model import (
    QualifiedRunId, RunObservation, RunOrigin, RunSummary, SourceKind, SourceProfile, TemperBoxSnapshot,
)
from ..tui_sources import MultiSourceFleetManager, find_fleet_run, require_source_capability, source_run_reference
from ..tui_synth_v1 import SynthV1FleetDirectory, SynthV1RunSource

__all__ = [
    "CommitCommitted", "CommitConflict", "CommitNotFound", "CommitStepResult",
    "HttpTemperBoxRepository", "SqliteTemperBoxRepository", "TemperBoxAuthority",
    "TemperBoxEvaluator", "TemperBoxHttpError", "TemperBoxInDoubtError",
    "TemperBoxRepository", "TemperBoxStorage", "TemperBoxTarget", "TemperBoxUnsupportedError",
    "canonical_run_id", "canonical_run_id_set", "classify_box_evaluator",
    "list_local_sqlite_boxes_for_run", "merge_temper_box_snapshots",
    "resolve_temper_box_target", "resolve_temper_boxes_db_path", "state_to_snapshot",
]

_UNSET: Any = object()
_CLOUD_PREFIXES: frozenset[str] = frozenset({"cloud", "cloud_swarms"})
_SELF_HOSTED_PREFIXES: frozenset[str] = frozenset({"self_hosted", "self-hosted"})
_LOCAL_PREFIXES: frozenset[str] = frozenset({"local", "local_ar", "local_daemon"})


class TemperBoxStorage(StrEnum):
    GATEWAY = "gateway"
    LOCAL_TUI = "local_tui"


class TemperBoxEvaluator(StrEnum):
    GATEWAY = "gateway"
    LOCAL_TUI = "local_tui"
    UNATTACHED = "unattached"


class TemperBoxInDoubtError(HillclimbError):
    """The upstream gateway may have mutated state without a verifiable receipt."""

    def __init__(self, *, operation: str, url: str, box_id: Optional[str] = None, run_id: Optional[str] = None, detail: Optional[str] = None) -> None:
        self.operation, self.url, self.box_id, self.run_id, self.in_doubt = operation, url, box_id, run_id, True
        scope = ", ".join(p for p in (f"box_id={box_id}" if box_id else "", f"run_id={run_id}" if run_id else "") if p)
        super().__init__(
            f"temper_box_in_doubt: {operation} at {url}{f' ({scope})' if scope else ''}"
            f"; outcome is in_doubt{f': {detail}' if detail else ''}"
        )


class TemperBoxUnsupportedError(HillclimbError):
    """Raised when a gateway explicitly reports `/v1/temper-boxes` is unsupported (404/501)."""

    def __init__(self, message: str, *, status_code: int, url: str) -> None:
        self.status_code, self.url = status_code, url
        super().__init__(message)


class TemperBoxHttpError(HillclimbError):
    """Raised on HTTP 4xx/5xx or transport failure from a Temper Box gateway."""

    def __init__(self, message: str, *, operation: str, url: str, status_code: Optional[int] = None, code: str = "http_error") -> None:
        self.operation, self.url, self.status_code, self.code = operation, url, status_code, code
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class CommitCommitted:
    snapshot: TemperBoxSnapshot
    status: Literal["committed"] = "committed"


@dataclass(frozen=True, slots=True)
class CommitConflict:
    box_id: str
    expected_revision: int
    current_revision: Optional[int] = None
    status: Literal["conflict"] = "conflict"


@dataclass(frozen=True, slots=True)
class CommitNotFound:
    box_id: str
    status: Literal["not_found"] = "not_found"


CommitStepResult = CommitCommitted | CommitConflict | CommitNotFound


@dataclass(frozen=True, slots=True)
class TemperBoxTarget:
    run_id: Optional[str]
    run_reference: Optional[str]
    origin: Optional[RunOrigin]
    storage: TemperBoxStorage
    evaluated_by: TemperBoxEvaluator
    controls_enabled: bool = True
    source_name: Optional[str] = None
    http_source: Optional[Any] = None
    owns_http_source: bool = False
    gateway_url: Optional[str] = None
    gateway_headers: Mapping[str, str] = field(default_factory=dict)
    gateway_client: Optional[httpx.Client] = None
    gateway_timeout_seconds: float = 5.0
    db_path: Path = field(default_factory=lambda: resolve_temper_boxes_db_path())

    @property
    def is_cloud(self) -> bool:
        return self.origin is RunOrigin.CLOUD_SWARMS

    @property
    def is_self_hosted(self) -> bool:
        return self.origin is RunOrigin.SELF_HOSTED

    def close(self) -> None:
        if self.owns_http_source and self.http_source is not None and hasattr(self.http_source, "close"):
            self.http_source.close()


def resolve_temper_boxes_db_path(*, home: Optional[Path] = None) -> Path:
    """Return `$HILLCLIMB_HOME/temper_boxes.db` (falling back to `~/.hillclimb/temper_boxes.db`)."""
    if home is not None:
        return Path(home).expanduser() / "temper_boxes.db"
    configured = os.environ.get("HILLCLIMB_HOME", "").strip()
    return (Path(configured).expanduser() if configured else (Path.home() / ".hillclimb")) / "temper_boxes.db"


def canonical_run_id(raw: Optional[str]) -> Optional[str]:
    """Strip any `<source>:` prefix (`cloud:`, `local:`, `lab:`) to obtain a bare run_id."""
    if raw is None or not str(raw).strip():
        return None
    clean = str(raw).strip()
    prefix, sep, bare = clean.partition(":")
    return bare.strip() if (sep and prefix.strip() and bare.strip()) else clean


def _origin_from_prefix(prefix: str) -> Optional[RunOrigin]:
    low = prefix.strip().lower()
    if low in _CLOUD_PREFIXES:
        return RunOrigin.CLOUD_SWARMS
    if low in _SELF_HOSTED_PREFIXES:
        return RunOrigin.SELF_HOSTED
    return RunOrigin.LOCAL_AR_BRIDGE if low in _LOCAL_PREFIXES else None


def canonical_run_id_set(obs_or_run_id: RunObservation | RunSummary | QualifiedRunId | str | None) -> frozenset[str]:
    """Return canonical run identifier forms (`run_id`, `run_reference`, `local:id`, `cloud:id`)."""
    if obs_or_run_id is None:
        return frozenset()

    def _by_origin(bare: str, orig: Optional[RunOrigin]) -> set[str]:
        if orig is RunOrigin.CLOUD_SWARMS:
            return {f"cloud:{bare}", f"cloud_swarms:{bare}"}
        if orig is RunOrigin.SELF_HOSTED:
            return {f"self_hosted:{bare}"}
        return {f"local:{bare}", f"local_ar:{bare}", f"local_daemon:{bare}"} if orig is not None else set()

    if isinstance(obs_or_run_id, (RunObservation, RunSummary)):
        s = obs_or_run_id.summary if isinstance(obs_or_run_id, RunObservation) else obs_or_run_id
        return frozenset({s.run_id, s.run_reference, s.qualified_run_id.canonical, *_by_origin(s.run_id, s.origin)})
    clean = obs_or_run_id.canonical if isinstance(obs_or_run_id, QualifiedRunId) else str(obs_or_run_id).strip()
    bare = obs_or_run_id.run_id if isinstance(obs_or_run_id, QualifiedRunId) else canonical_run_id(clean)
    if not clean or bare is None:
        return frozenset()
    if ":" not in clean:
        return frozenset({bare, f"local:{bare}", f"cloud:{bare}"})
    return frozenset({bare, clean, *_by_origin(bare, _origin_from_prefix(clean.partition(":")[0]))})


def _matches_canonical_run_ids(box_run_id: Optional[str], canonical_run_ids: AbstractSet[str]) -> bool:
    if not canonical_run_ids:
        return True
    if box_run_id is None or not box_run_id.strip():
        return False
    clean = box_run_id.strip()
    if clean in canonical_run_ids:
        return True
    bare = canonical_run_id(clean)
    return bool(bare and bare in canonical_run_ids and (":" not in clean or (f"local:{bare}" in canonical_run_ids and f"cloud:{bare}" in canonical_run_ids)))


def state_to_snapshot(state: TemperBoxState, *, storage: Literal["gateway", "local_tui"] = "local_tui") -> TemperBoxSnapshot:
    """Convert `TemperBoxState` into a frozen `TemperBoxSnapshot` preserving `state_cursor`."""
    fired = datetime.fromtimestamp(state.last_fired_at, tz=timezone.utc).isoformat().replace("+00:00", "Z") if state.last_fired_at is not None and math.isfinite(state.last_fired_at) else None
    return TemperBoxSnapshot(
        box_id=state.box_id, name=state.title, template=state.template, run_id=state.run_id,
        owner_kind=state.owner_kind.value, owner_id=state.owner_id, updated_by=state.updated_by,
        revision=state.revision, phase=state.phase.value, fire_count=state.fire_count,
        max_fires=state.max_fires, cooldown_seconds=float(state.cooldown_seconds),
        actions=state.actions, params=dict(state.params), last_fired_at=fired,
        last_output=dict(state.last_output) if isinstance(state.last_output, Mapping) else None,
        storage=storage, state_cursor=dict(state.state_cursor) if state.state_cursor else {},
    )


def classify_box_evaluator(*, storage: TemperBoxStorage | str, run_origin: Optional[RunOrigin], gateway_owns_run: bool = True) -> TemperBoxEvaluator:
    storage_val = storage.value if isinstance(storage, TemperBoxStorage) else str(storage)
    if storage_val == TemperBoxStorage.LOCAL_TUI.value:
        return TemperBoxEvaluator.LOCAL_TUI
    return TemperBoxEvaluator.UNATTACHED if (run_origin is RunOrigin.CLOUD_SWARMS and not gateway_owns_run) else TemperBoxEvaluator.GATEWAY


@runtime_checkable
class TemperBoxRepository(Protocol):
    @property
    def storage(self) -> TemperBoxStorage: ...
    def list_boxes(self, *, run_id: Optional[str] = None) -> tuple[TemperBoxSnapshot, ...]: ...
    def create_box(self, template: str, **kwargs: Any) -> dict[str, Any]: ...
    def update_box(self, box_id: str, *, expected_revision: int, **kwargs: Any) -> dict[str, Any]: ...
    def delete_box(self, box_id: str, *, expected_revision: Optional[int] = None, **kwargs: Any) -> dict[str, Any]: ...
    def commit_step(self, next_box: TemperBoxState, receipt: Optional[BoxReceipt] = None) -> CommitStepResult: ...


class HttpTemperBoxRepository:
    """HTTP gateway client for `/v1/temper-boxes` with strict timeout->in_doubt and atomic CAS."""

    def __init__(self, base_url: str, *, client: Optional[httpx.Client] = None, headers: Optional[Mapping[str, str]] = None, timeout_seconds: float = 5.0) -> None:
        self._base_url, self._headers = base_url.rstrip("/"), (dict(headers) if headers else {})
        self._timeout_seconds, self._client, self._owns_client = float(timeout_seconds), client, client is None

    @property
    def storage(self) -> TemperBoxStorage:
        return TemperBoxStorage.GATEWAY

    def close(self) -> None:
        if self._owns_client and self._client is not None:
            self._client.close()
            self._client = None

    def __enter__(self) -> HttpTemperBoxRepository:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _raise_for_response(self, resp: httpx.Response, *, operation: str, url: str, box_id: Optional[str] = None) -> None:
        if resp.status_code < 400:
            return
        try:
            err_doc = resp.json()
        except ValueError:
            err_doc = None
        code, detail = "", resp.text[:240]
        if isinstance(err_doc, Mapping):
            code = str(err_doc.get("code") or "").strip()
            if parts := [str(err_doc[k]).strip() for k in ("cause", "detail", "title") if err_doc.get(k)]:
                detail = " · ".join(dict.fromkeys(parts))
        if resp.status_code == 404:
            if isinstance(err_doc, Mapping) and code == "temper_box_not_found":
                raise BoxNotFoundError(str(err_doc.get("box_id") or box_id or ""))
            raise TemperBoxUnsupportedError(f"Gateway at {url} does not support /v1/temper-boxes (HTTP 404)", status_code=404, url=url)
        if resp.status_code == 501:
            raise TemperBoxUnsupportedError(f"Gateway at {url} does not implement /v1/temper-boxes (HTTP 501)", status_code=501, url=url)
        if resp.status_code == 409 and isinstance(err_doc, Mapping) and code == "revision_conflict":
            raise RevisionConflictError(box_id=str(err_doc.get("box_id") or box_id or ""), expected_revision=int(err_doc.get("expected_revision") or 0), current_revision=int(err_doc.get("current_revision") or 0))
        raise TemperBoxHttpError(f"{code}: {detail}" if code else f"{operation} failed ({resp.status_code}): {detail}", operation=operation, url=url, status_code=resp.status_code, code=code or f"http_{resp.status_code}")

    def _request(self, method: str, path: str, *, operation: str, params: Optional[Mapping[str, Any]] = None, json_body: Optional[Mapping[str, Any]] = None, box_id: Optional[str] = None, run_id: Optional[str] = None) -> dict[str, Any]:
        if self._client is None:
            self._client, self._owns_client = httpx.Client(base_url=self._base_url, headers=self._headers, timeout=self._timeout_seconds), True
        full_url = f"{self._base_url}{path}"
        kwargs: dict[str, Any] = {k: dict(v) for k, v in (("params", params), ("json", json_body)) if v is not None}
        try:
            resp: httpx.Response = self._client.request(method.upper(), path, **kwargs) if hasattr(self._client, "request") else getattr(self._client, method.lower())(path, **kwargs)
        except httpx.TimeoutException as exc:
            raise TemperBoxInDoubtError(operation=operation, url=full_url, box_id=box_id, run_id=run_id, detail=str(exc)) from exc
        except httpx.HTTPStatusError as exc:
            self._raise_for_response(exc.response, operation=operation, url=full_url, box_id=box_id)
            raise TemperBoxHttpError(str(exc), operation=operation, url=full_url, status_code=exc.response.status_code) from exc
        except httpx.HTTPError as exc:
            raise TemperBoxHttpError(f"{operation} failed at {full_url}: {exc}", operation=operation, url=full_url, code="http_transport_error") from exc
        self._raise_for_response(resp, operation=operation, url=full_url, box_id=box_id)
        try:
            parsed = resp.json()
        except ValueError as exc:
            raise TemperBoxHttpError(f"{operation} at {full_url} returned invalid JSON: {exc}", operation=operation, url=full_url, status_code=resp.status_code, code="invalid_json") from exc
        return dict(parsed) if isinstance(parsed, Mapping) else {}

    def list_templates(self) -> list[dict[str, Any]]:
        raw = self._request("GET", "/v1/temper-boxes/templates", operation="GET /v1/temper-boxes/templates").get("templates")
        return list(raw) if isinstance(raw, list) else []

    def list_box_dicts(self, *, run_id: Optional[str] = None) -> tuple[dict[str, Any], ...]:
        clean_rid = canonical_run_id(run_id)
        items = self._request("GET", "/v1/temper-boxes", operation="GET /v1/temper-boxes", params={"run_id": clean_rid} if clean_rid else None, run_id=clean_rid).get("items")
        return tuple(dict(item) for item in items if isinstance(item, Mapping)) if isinstance(items, list) else ()

    def list_boxes(self, *, run_id: Optional[str] = None) -> tuple[TemperBoxSnapshot, ...]:
        from ..tui.stream_protocol import parse_temper_box_snapshot

        return tuple(parse_temper_box_snapshot({**item, "storage": TemperBoxStorage.GATEWAY.value}) for item in self.list_box_dicts(run_id=run_id))

    @staticmethod
    def _mutable(title: Optional[str], params: Optional[Mapping[str, Any]], actions: Optional[Sequence[str]], cooldown_seconds: Optional[int], max_fires: Any) -> dict[str, Any]:
        return {
            **({"title": title} if title is not None else {}), **({"cooldown_seconds": cooldown_seconds} if cooldown_seconds is not None else {}),
            **({"params": dict(params)} if params is not None else {}), **({"actions": list(actions)} if actions is not None else {}),
            **({"max_fires": max_fires} if max_fires is not _UNSET else {}),
        }

    def create_box(self, template: str, *, owner_kind: OwnerKind | str = OwnerKind.PI_AGENT, owner_id: str = "pi", actor_kind: OwnerKind | str | None = None, actor_id: str | None = None, run_id: Optional[str] = None, title: Optional[str] = None, params: Optional[Mapping[str, Any]] = None, actions: Optional[Sequence[str]] = None, cooldown_seconds: Optional[int] = None, max_fires: Any = _UNSET) -> dict[str, Any]:
        ok = owner_kind.value if isinstance(owner_kind, StrEnum) else str(owner_kind)
        ak = actor_kind.value if isinstance(actor_kind, StrEnum) else (str(actor_kind) if actor_kind is not None else ok)
        body = {"template": template, "owner_kind": ok, "owner_id": owner_id, "actor_kind": ak, "actor_id": actor_id or owner_id, **({"run_id": run_id} if run_id is not None else {}), **self._mutable(title, params, actions, cooldown_seconds, max_fires)}
        path = "/v1/temper-boxes"
        operation = f"POST {path}"
        try:
            receipt = self._request("POST", path, operation=operation, json_body=body, run_id=run_id)
        except TemperBoxHttpError as error:
            if error.code != "invalid_json":
                raise
            raise TemperBoxInDoubtError(
                operation=operation, url=f"{self._base_url}{path}", run_id=run_id,
                detail="Gateway returned an unreadable creation receipt",
            ) from error
        box_id = receipt.get("box_id")
        revision = receipt.get("revision")
        if (
            not isinstance(box_id, str) or not box_id.strip()
            or type(revision) is not int or revision < 1 or receipt.get("run_id") != run_id
        ):
            raise TemperBoxInDoubtError(
                operation=operation, url=f"{self._base_url}{path}", run_id=run_id,
                detail="Gateway returned an invalid creation receipt",
            )
        return receipt

    def update_box(self, box_id: str, *, expected_revision: int, actor_kind: OwnerKind | str = OwnerKind.PI_AGENT, actor_id: str = "pi", title: Optional[str] = None, params: Optional[Mapping[str, Any]] = None, actions: Optional[Sequence[str]] = None, cooldown_seconds: Optional[int] = None, max_fires: Any = _UNSET, phase: Optional[BoxPhase | str] = None, reset: bool = False) -> dict[str, Any]:
        ak = actor_kind.value if isinstance(actor_kind, StrEnum) else str(actor_kind)
        body = {"expected_revision": expected_revision, "actor_kind": ak, "actor_id": actor_id, **self._mutable(title, params, actions, cooldown_seconds, max_fires), **({"phase": phase.value if isinstance(phase, StrEnum) else str(phase)} if phase is not None else {}), **({"reset": True} if reset else {})}
        return self._request("PATCH", f"/v1/temper-boxes/{box_id}", operation=f"PATCH /v1/temper-boxes/{box_id}", json_body=body, box_id=box_id)

    def delete_box(self, box_id: str, *, expected_revision: Optional[int] = None, actor_kind: OwnerKind | str = OwnerKind.PI_AGENT, actor_id: str = "pi") -> dict[str, Any]:
        ak = actor_kind.value if isinstance(actor_kind, StrEnum) else str(actor_kind)
        params: dict[str, Any] = {"actor_kind": ak, "actor_id": actor_id, **({"expected_revision": expected_revision} if expected_revision is not None else {})}
        return self._request("DELETE", f"/v1/temper-boxes/{box_id}", operation=f"DELETE /v1/temper-boxes/{box_id}", params=params, box_id=box_id)

    def commit_step(self, next_box: TemperBoxState, receipt: Optional[BoxReceipt] = None) -> CommitStepResult:
        del next_box, receipt
        raise TemperBoxUnsupportedError("Gateway-stored Temper Boxes are stepped server-side", status_code=501, url=f"{self._base_url}/v1/temper-boxes")


class SqliteTemperBoxRepository:
    """Short-lived SQLite repository wrapping `TemperBoxStore` for local TUI storage."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else resolve_temper_boxes_db_path()

    @property
    def storage(self) -> TemperBoxStorage:
        return TemperBoxStorage.LOCAL_TUI

    def _read_states(self, obs_or_run_id: RunObservation | RunSummary | QualifiedRunId | str | None = None, *, include_global: bool = False) -> list[TemperBoxState]:
        if not self.db_path.is_file():
            return []
        states = TemperBoxStore.read_persisted_boxes(self.db_path)
        if obs_or_run_id is None:
            return [b for b in states if include_global or b.run_id is not None]
        canonical_ids = canonical_run_id_set(obs_or_run_id)
        return [b for b in states if (include_global and b.run_id is None) or _matches_canonical_run_ids(b.run_id, canonical_ids)]

    def get_box(self, box_id: str) -> Optional[TemperBoxSnapshot]:
        clean = box_id.strip() if isinstance(box_id, str) else ""
        return next((state_to_snapshot(s, storage="local_tui") for s in self._read_states(include_global=True) if clean and s.box_id == clean), None)

    def list_box_dicts(self, *, run_id: Optional[str] = None, include_global: bool = False) -> tuple[dict[str, Any], ...]:
        return tuple(b.to_dict() for b in self._read_states(run_id, include_global=include_global or run_id is None))

    def list_boxes(self, *, run_id: RunObservation | RunSummary | QualifiedRunId | str | None = None, include_global: bool = False) -> tuple[TemperBoxSnapshot, ...]:
        return tuple(state_to_snapshot(b, storage="local_tui") for b in self._read_states(run_id, include_global=include_global or run_id is None))

    def create_box(self, template: str, *, owner_kind: OwnerKind | str = OwnerKind.PI_AGENT, owner_id: str = "pi", actor_kind: OwnerKind | str | None = None, actor_id: str | None = None, run_id: Optional[str] = None, title: Optional[str] = None, params: Optional[Mapping[str, Any]] = None, actions: Optional[Sequence[str]] = None, cooldown_seconds: Optional[int] = None, max_fires: Any = _UNSET) -> dict[str, Any]:
        del actor_kind, actor_id
        with TemperBoxStore(self.db_path) as store:
            return store.create_box(template, owner_kind=owner_kind, owner_id=owner_id, run_id=canonical_run_id(run_id), title=title, params=params, actions=actions, cooldown_seconds=cooldown_seconds, **({"max_fires": max_fires} if max_fires is not _UNSET else {})).to_dict()

    def update_box(self, box_id: str, *, expected_revision: int, actor_kind: OwnerKind | str = OwnerKind.PI_AGENT, actor_id: str = "pi", title: Optional[str] = None, params: Optional[Mapping[str, Any]] = None, actions: Optional[Sequence[str]] = None, cooldown_seconds: Optional[int] = None, max_fires: Any = _UNSET, phase: Optional[BoxPhase | str] = None, reset: bool = False) -> dict[str, Any]:
        if not self.db_path.is_file():
            raise BoxNotFoundError(box_id)
        with TemperBoxStore(self.db_path) as store:
            return store.update_box(box_id, expected_revision=expected_revision, actor_kind=actor_kind, actor_id=actor_id, title=title, params=params, actions=actions, cooldown_seconds=cooldown_seconds, phase=phase, reset=reset, **({"max_fires": max_fires} if max_fires is not _UNSET else {})).to_dict()

    def delete_box(self, box_id: str, *, expected_revision: Optional[int] = None, actor_kind: OwnerKind | str = OwnerKind.PI_AGENT, actor_id: str = "pi") -> dict[str, Any]:
        if not self.db_path.is_file():
            raise BoxNotFoundError(box_id)
        with TemperBoxStore(self.db_path) as store:
            deleted = store.delete_box(box_id, actor_kind=actor_kind, actor_id=actor_id, expected_revision=expected_revision)
        return {"deleted": True, "box_id": deleted.box_id, "box": deleted.to_dict()}

    def commit_step(self, next_box: TemperBoxState, receipt: Optional[BoxReceipt] = None) -> CommitStepResult:
        if not self.db_path.is_file():
            return CommitNotFound(box_id=next_box.box_id)
        try:
            with TemperBoxStore(self.db_path) as store:
                updated = store.commit_step(next_box.box_id, expected_revision=next_box.revision, next_box=next_box, receipt=receipt)
            return CommitCommitted(snapshot=state_to_snapshot(updated, storage="local_tui"))
        except RevisionConflictError as exc:
            return CommitConflict(box_id=next_box.box_id, expected_revision=next_box.revision, current_revision=exc.current_revision)
        except BoxNotFoundError:
            return CommitNotFound(box_id=next_box.box_id)


def list_local_sqlite_boxes_for_run(obs_or_run_id: RunObservation | RunSummary | QualifiedRunId | str | None, *, db_path: Optional[Path] = None, include_global: bool = True) -> tuple[TemperBoxSnapshot, ...]:
    """Read local SQLite Temper Boxes in read-only mode matching canonical run ID forms."""
    return tuple(state_to_snapshot(b, storage="local_tui") for b in SqliteTemperBoxRepository(db_path)._read_states(obs_or_run_id, include_global=include_global))


def merge_temper_box_snapshots(primary: Sequence[TemperBoxSnapshot], local_sqlite: Sequence[TemperBoxSnapshot], *, canonical_run_ids: AbstractSet[str]) -> tuple[TemperBoxSnapshot, ...]:
    """Merge gateway and local SQLite snapshots preserving `storage` and `state_cursor`."""
    filtered_local = tuple(replace(s, storage="local_tui") for s in local_sqlite if s.run_id is None or _matches_canonical_run_ids(s.run_id, canonical_run_ids))
    local_by_id, merged, seen = {s.box_id: s for s in filtered_local}, [], set()
    for raw in primary:
        if raw.box_id in seen:
            continue
        local = local_by_id.get(raw.box_id)
        if raw.storage == TemperBoxStorage.LOCAL_TUI.value:
            if local is None:
                continue
            local_newer = local.revision > raw.revision or (local.revision == raw.revision and (local.fire_count > raw.fire_count or local.phase != raw.phase or (local.last_fired_at is not None and raw.last_fired_at is None) or (bool(local.state_cursor) and not raw.state_cursor)))
            chosen = local if local_newer else raw
            if chosen is local and chosen.last_sample is None and raw.last_sample is not None and (raw.revision, raw.template, raw.params) == (chosen.revision, chosen.template, chosen.params):
                chosen = replace(chosen, last_sample=raw.last_sample, last_sample_at_epoch_s=raw.last_sample_at_epoch_s)
            merged.append(chosen)
        else:
            merged.append(replace(raw, storage="gateway"))
        seen.add(raw.box_id)
    merged.extend(s for s in filtered_local if s.box_id not in seen)
    return tuple(merged)


def _check_controls(*, controls_enabled: bool, label: str, require_controls: bool, source: Any = None) -> None:
    if require_controls:
        if source is not None:
            require_source_capability(source, "controls")
        if not controls_enabled:
            raise HillclimbError(f"Source profile {label!r} is read-only.")


def _accept_opened(opened: Any, *, controls_enabled: bool, label: str, require_controls: bool) -> tuple[Optional[SynthV1RunSource], bool]:
    prof = getattr(opened, "source_profile", None)
    eff_controls = prof.capabilities.controls if isinstance(prof, SourceProfile) else controls_enabled
    try:
        _check_controls(controls_enabled=eff_controls, label=prof.name if isinstance(prof, SourceProfile) else label, require_controls=require_controls, source=opened)
    except BaseException:
        if hasattr(opened, "close"):
            opened.close()
        raise
    if isinstance(opened, SynthV1RunSource):
        return opened, True
    if hasattr(opened, "close"):
        opened.close()
    return None, False


def _extract_gateway_info(
    source: Optional[SynthV1RunSource], fleet_dir: Any, *, origin: Optional[RunOrigin], source_name: Optional[str],
) -> tuple[Optional[str], Mapping[str, str], Optional[httpx.Client], float, bool]:
    if isinstance(source, SynthV1RunSource):
        ep = getattr(source, "_endpoint", None)
        url = ep.url.rstrip("/") if ep is not None else str(getattr(source._http, "base_url", "")).rstrip("/")
        return url, (ep.headers() if ep is not None else {}), source._http, (float(ep.timeout_seconds) if ep is not None else 5.0), (origin is not RunOrigin.CLOUD_SWARMS or source.origin is RunOrigin.CLOUD_SWARMS)
    if origin is RunOrigin.CLOUD_SWARMS:
        return None, {}, None, 5.0, False
    if isinstance(fleet_dir, SynthV1FleetDirectory) and fleet_dir._local is not None:
        ep = fleet_dir._local
        return ep.url.rstrip("/"), ep.headers(), fleet_dir._local_http, float(ep.timeout_seconds), True
    if isinstance(fleet_dir, MultiSourceFleetManager):
        profile = fleet_dir.profile_for(source_name) if source_name else next((p for p in fleet_dir.profiles() if p.enabled and p.endpoint and p.kind in {SourceKind.LOCAL, SourceKind.SELF_HOSTED}), None)
        if profile is not None and profile.endpoint and profile.kind is not SourceKind.CLOUD:
            provider = fleet_dir._resolve_provider(profile)
            if isinstance(provider, SynthV1FleetDirectory) and provider._local is not None:
                ep = provider._local
                return ep.url.rstrip("/"), ep.headers(), provider._local_http, float(ep.timeout_seconds), True
            return profile.endpoint.rstrip("/"), {}, None, float(profile.timeout_seconds), True
    return None, {}, None, 5.0, False


def resolve_temper_box_target(
    fleet_dir: Any, *, run_id: Optional[str] = None, obs: Optional[RunObservation] = None,
    active_obs: Optional[RunObservation] = None, active_source: Any = None,
    fleet_runs: Sequence[RunSummary] = (), db_path: Optional[Path] = None, require_controls: bool = False,
) -> TemperBoxTarget:
    """Resolve storage, gateway client, capability checks, and evaluator authority for a run."""
    eff_db = Path(db_path) if db_path is not None else resolve_temper_boxes_db_path()
    eff_obs = obs if obs is not None else (active_obs if run_id is None else None)
    clean = str(run_id).strip() if run_id is not None else ""
    if not clean:
        clean = eff_obs.summary.run_reference if eff_obs is not None else (source_run_reference(active_source) if active_source is not None else "")
    clean_opt, bare = clean or None, canonical_run_id(clean or None)
    http_source: Optional[SynthV1RunSource] = None
    owns_source, origin, source_name, controls_enabled = False, None, None, True

    if clean_opt is not None and ":" in clean_opt:
        prefix, _, bare_part = clean_opt.partition(":")
        source_name, bare, pref_origin = prefix.strip(), bare_part.strip() or bare, _origin_from_prefix(prefix)
        ao, ab = getattr(active_source, "origin", None), canonical_run_id(getattr(active_source, "run_id", None))
        active_ok = active_source is not None and (source_run_reference(active_source) == clean_opt or (pref_origin is not None and ab == bare and (ao is pref_origin or (pref_origin is RunOrigin.LOCAL_AR_BRIDGE and ao is RunOrigin.LOCAL_DAEMON))))
        if active_ok and active_source is not None:
            prof = getattr(active_source, "source_profile", None)
            controls_enabled = prof.capabilities.controls if isinstance(prof, SourceProfile) else True
            _check_controls(controls_enabled=controls_enabled, label=prof.name if isinstance(prof, SourceProfile) else source_name, require_controls=require_controls, source=active_source)
            origin, http_source = ao, active_source if isinstance(active_source, SynthV1RunSource) else None
        elif isinstance(fleet_dir, MultiSourceFleetManager):
            if (prof := fleet_dir.profile_for(source_name)) is not None:
                origin = RunOrigin.CLOUD_SWARMS if prof.kind is SourceKind.CLOUD else (RunOrigin.SELF_HOSTED if prof.kind is SourceKind.SELF_HOSTED else RunOrigin.LOCAL_AR_BRIDGE)
                controls_enabled = prof.capabilities.controls
                _check_controls(controls_enabled=controls_enabled, label=prof.name, require_controls=require_controls)
            opened = fleet_dir.open_qualified_run(QualifiedRunId.parse(clean_opt))
            origin = getattr(opened, "origin", origin)
            http_source, owns_source = _accept_opened(opened, controls_enabled=controls_enabled, label=source_name, require_controls=require_controls)
        elif isinstance(fleet_dir, SynthV1FleetDirectory):
            origin = pref_origin
            if pref_origin is RunOrigin.CLOUD_SWARMS and fleet_dir._cloud is not None and bare:
                http_source, owns_source = fleet_dir.open_run(bare, origin=RunOrigin.CLOUD_SWARMS), True
            elif pref_origin is RunOrigin.SELF_HOSTED and fleet_dir._local is not None and fleet_dir._local.origin is RunOrigin.SELF_HOSTED and bare:
                http_source, owns_source = fleet_dir.open_run(bare, origin=RunOrigin.SELF_HOSTED), True
            elif pref_origin is RunOrigin.LOCAL_AR_BRIDGE and fleet_dir._local is not None and bare:
                origin, http_source, owns_source = fleet_dir._local.origin, fleet_dir.open_run(bare, origin=fleet_dir._local.origin), True
        else:
            origin = pref_origin
            if obs is not None and obs.summary.run_reference == clean_opt:
                origin, controls_enabled = obs.summary.origin, obs.summary.controls_enabled
                _check_controls(controls_enabled=controls_enabled, label=source_name, require_controls=require_controls)
    else:
        matched = obs.summary if (obs is not None and (bare is None or canonical_run_id(obs.summary.run_id) == bare)) else (active_obs.summary if (active_obs is not None and (bare is None or canonical_run_id(active_obs.summary.run_id) == bare)) else None)
        if active_source is not None and (bare is None or canonical_run_id(getattr(active_source, "run_id", None)) == bare):
            prof = getattr(active_source, "source_profile", None)
            controls_enabled = prof.capabilities.controls if isinstance(prof, SourceProfile) else (matched.controls_enabled if matched else True)
            source_name = prof.name if isinstance(prof, SourceProfile) else (matched.source_name if matched else None)
            _check_controls(controls_enabled=controls_enabled, label=source_name or str(bare or "active"), require_controls=require_controls, source=active_source)
            origin = getattr(active_source, "origin", matched.origin if matched else None)
            if isinstance(active_source, SynthV1RunSource):
                http_source = active_source
            elif origin is RunOrigin.CLOUD_SWARMS and isinstance(fleet_dir, SynthV1FleetDirectory) and fleet_dir._cloud is not None and bare:
                http_source, owns_source = fleet_dir.open_run(bare, origin=RunOrigin.CLOUD_SWARMS), True
        elif matched is not None:
            origin, source_name, controls_enabled = matched.origin, matched.source_name, matched.controls_enabled
            _check_controls(controls_enabled=controls_enabled, label=source_name or matched.run_id, require_controls=require_controls)
            if origin is RunOrigin.CLOUD_SWARMS and isinstance(fleet_dir, SynthV1FleetDirectory) and fleet_dir._cloud is not None and bare:
                http_source, owns_source = fleet_dir.open_run(bare, origin=RunOrigin.CLOUD_SWARMS), True
            elif isinstance(fleet_dir, MultiSourceFleetManager) and source_name and bare:
                http_source, owns_source = _accept_opened(fleet_dir.open_qualified_run(QualifiedRunId(source_name, bare)), controls_enabled=controls_enabled, label=source_name, require_controls=require_controls)
        elif bare is not None and fleet_dir is not None:
            runs = tuple(fleet_runs)
            if not runs and hasattr(fleet_dir, "list_fleet"):
                try:
                    runs = tuple(fleet_dir.list_fleet().runs)
                except (HillclimbError, ValueError, OSError, httpx.HTTPError):
                    runs = ()
            if (item := find_fleet_run(runs, bare)) is not None:
                origin, source_name, controls_enabled = item.origin, item.source_name, item.controls_enabled
                _check_controls(controls_enabled=controls_enabled, label=source_name or item.run_id, require_controls=require_controls)
                if active_source is not None and source_run_reference(active_source) == item.run_reference:
                    _check_controls(controls_enabled=controls_enabled, label=source_name or item.run_id, require_controls=require_controls, source=active_source)
                    http_source = active_source if isinstance(active_source, SynthV1RunSource) else None
                elif hasattr(fleet_dir, "open_source"):
                    http_source, owns_source = _accept_opened(fleet_dir.open_source(item), controls_enabled=controls_enabled, label=source_name or item.run_id, require_controls=require_controls)

    gw_url, gw_headers, gw_client, gw_timeout, gw_owns = _extract_gateway_info(http_source, fleet_dir, origin=origin, source_name=source_name)
    storage = TemperBoxStorage.LOCAL_TUI if (origin is RunOrigin.CLOUD_SWARMS or not gw_url) else TemperBoxStorage.GATEWAY
    return TemperBoxTarget(
        run_id=bare, run_reference=clean_opt, origin=origin, storage=storage,
        evaluated_by=classify_box_evaluator(storage=storage, run_origin=origin, gateway_owns_run=gw_owns),
        controls_enabled=controls_enabled, source_name=source_name, http_source=http_source,
        owns_http_source=owns_source, gateway_url=gw_url, gateway_headers=gw_headers,
        gateway_client=gw_client, gateway_timeout_seconds=gw_timeout, db_path=eff_db,
    )


class TemperBoxAuthority:
    """Authoritative orchestrator enforcing HTTP timeout->in_doubt and explicit SQLite routing."""

    def __init__(self, *, db_path: Optional[Path] = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else resolve_temper_boxes_db_path()

    def _http_repo(self, target: TemperBoxTarget) -> Optional[HttpTemperBoxRepository]:
        # Cloud runs still try the Cloud gateway first; an explicit 404/501 falls back to local SQLite.
        if not target.gateway_url:
            return None
        return HttpTemperBoxRepository(
            target.gateway_url,
            client=target.gateway_client,
            headers=target.gateway_headers,
            timeout_seconds=target.gateway_timeout_seconds,
        )

    def _dispatch(self, target: TemperBoxTarget, http_fn: Callable[[HttpTemperBoxRepository], dict[str, Any]], sqlite_fn: Callable[[SqliteTemperBoxRepository], dict[str, Any]], *, prefer_local: bool = False) -> tuple[dict[str, Any], TemperBoxStorage, TemperBoxEvaluator]:
        if not prefer_local and (http_repo := self._http_repo(target)) is not None:
            try:
                return http_fn(http_repo), TemperBoxStorage.GATEWAY, TemperBoxEvaluator.GATEWAY
            except TemperBoxUnsupportedError:
                http_repo.close()
                http_repo = None
            finally:
                if http_repo is not None:
                    http_repo.close()
        return sqlite_fn(SqliteTemperBoxRepository(target.db_path)), TemperBoxStorage.LOCAL_TUI, TemperBoxEvaluator.LOCAL_TUI

    def list_templates(self, target: TemperBoxTarget) -> list[dict[str, Any]]:
        if (http_repo := self._http_repo(target)) is not None:
            try:
                if templates := http_repo.list_templates():
                    return templates
            except TemperBoxUnsupportedError:
                return list_temper_box_templates()
            finally:
                http_repo.close()
        return list_temper_box_templates()

    def create_box(self, target: TemperBoxTarget, template: str, **kwargs: Any) -> tuple[dict[str, Any], TemperBoxStorage, TemperBoxEvaluator]:
        return self._dispatch(target, lambda r: r.create_box(template, run_id=target.run_id, **kwargs), lambda r: r.create_box(template, run_id=target.run_id, **kwargs))

    def update_box(self, target: TemperBoxTarget, box_id: str, *, expected_revision: int, prefer_local: bool = False, **kwargs: Any) -> tuple[dict[str, Any], TemperBoxStorage, TemperBoxEvaluator]:
        return self._dispatch(target, lambda r: r.update_box(box_id, expected_revision=expected_revision, **kwargs), lambda r: r.update_box(box_id, expected_revision=expected_revision, **kwargs), prefer_local=prefer_local)

    def delete_box(self, target: TemperBoxTarget, box_id: str, *, expected_revision: Optional[int] = None, actor_kind: OwnerKind | str = OwnerKind.PI_AGENT, actor_id: str = "pi", prefer_local: bool = False) -> tuple[dict[str, Any], TemperBoxStorage, TemperBoxEvaluator]:
        return self._dispatch(target, lambda r: r.delete_box(box_id, expected_revision=expected_revision, actor_kind=actor_kind, actor_id=actor_id), lambda r: r.delete_box(box_id, expected_revision=expected_revision, actor_kind=actor_kind, actor_id=actor_id), prefer_local=prefer_local)

    def list_box_dicts(self, target: TemperBoxTarget, *, run_id: Optional[str] = None, cloud_run_ids: AbstractSet[str] = frozenset()) -> tuple[list[tuple[dict[str, Any], TemperBoxStorage, TemperBoxEvaluator]], bool]:
        items: list[tuple[dict[str, Any], TemperBoxStorage, TemperBoxEvaluator]] = []
        seen_ids: set[str] = set()

        def _append(rows: Sequence[dict[str, Any]], storage: TemperBoxStorage, default_eval: TemperBoxEvaluator) -> None:
            for item in rows:
                bid = str(item.get("box_id") or "")
                if bid and bid in seen_ids:
                    continue
                if bid:
                    seen_ids.add(bid)
                ev = default_eval
                if storage is TemperBoxStorage.GATEWAY and target.origin is not RunOrigin.CLOUD_SWARMS:
                    rid = canonical_run_id(str(item["run_id"]) if item.get("run_id") is not None else None)
                    if rid is not None and rid in cloud_run_ids:
                        ev = TemperBoxEvaluator.UNATTACHED
                items.append((item, storage, ev))

        if (http_repo := self._http_repo(target)) is not None:
            try:
                gw_items = http_repo.list_box_dicts(run_id=run_id)
            except TemperBoxUnsupportedError:
                gw_items = ()
            finally:
                http_repo.close()
            _append(gw_items, TemperBoxStorage.GATEWAY, TemperBoxEvaluator.GATEWAY)
        local_items = SqliteTemperBoxRepository(target.db_path).list_box_dicts(run_id=run_id, include_global=False)
        _append(local_items, TemperBoxStorage.LOCAL_TUI, TemperBoxEvaluator.LOCAL_TUI)
        return items, bool(local_items)

    def commit_step(self, next_box: TemperBoxState, receipt: Optional[BoxReceipt] = None, *, db_path: Optional[Path] = None) -> CommitStepResult:
        return SqliteTemperBoxRepository(db_path if db_path is not None else self.db_path).commit_step(next_box, receipt=receipt)
