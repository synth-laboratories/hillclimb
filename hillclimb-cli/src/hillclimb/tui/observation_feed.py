"""Share gateway snapshots and a single upstream SSE stream with local run views."""

from __future__ import annotations

from collections.abc import Mapping
from collections import deque
from hashlib import sha256
from http.server import BaseHTTPRequestHandler
import json
import logging
import math
import os
from pathlib import Path
import re
import socketserver
import stat
from tempfile import TemporaryDirectory
import threading
import time
from typing import Any

import httpx

from ..client import HillclimbError
from ..diagnostics_log import format_diagnostic_fields
from ..gateway_observation import (
    ObservationRateLimit,
    _is_missing_route_404,
    retain_newer_polled_metrics,
)
from ..spend_authority import (
    MAX_MERGE_TRACE_ENTRIES,
    MergeDecisionRecord,
    MergeDecisionTrace,
    extract_spend_authority,
    reconcile_spend_authority,
)
from ..tui_model import (
    OutputArtifact,
    RunLifecycleState,
    SandboxLifecycleState,
    parse_lifecycle_state,
    parse_sandbox_lifecycle_state,
)
from ..tui_synth_v1 import SynthV1RunSource
from .stream_protocol import (
    SseFrame,
    SseFrameParser,
    SseProtocolError,
    StreamCursor,
    parse_canonical_sse_id,
    parse_iso_timestamp_epoch_s,
)
from .stream_reconcile import (
    _sandbox_state_rank,
    is_wire_billing_supersession as _is_wire_billing_supersession,
    is_wire_charge_final as _is_wire_charge_final,
    parse_wire_money_amount as _parse_wire_money_amount,
)

_SNAPSHOT_TTL_SECONDS = 1.0
_CLOUD_POLL_TTL_SECONDS = 4.0
_UNSUPPORTED_SSE_BACKOFF_SECONDS = 30.0
_MAX_REPLAY_FRAMES = 256
_MAX_RELAY_OUTPUT_BYTES = 262145
_SSE_BACKOFF_INITIAL_SECONDS = 1.0
_SSE_BACKOFF_MAX_SECONDS = 15.0
SSE_STREAM_TIMEOUT = httpx.Timeout(connect=10.0, read=60.0, write=10.0, pool=10.0)
_OUTPUT_PATH = re.compile(r"/outputs/(out_[A-Za-z0-9_-]{22})")
_LOGGER = logging.getLogger(__name__)


def validate_observer_socket(path: Path) -> Path:
    path = path.absolute()
    parent = path.parent.lstat()
    socket = path.lstat()
    if (
        not stat.S_ISDIR(parent.st_mode) or not stat.S_ISSOCK(socket.st_mode)
        or parent.st_uid != os.getuid() or socket.st_uid != os.getuid()
        or parent.st_mode & 0o077 or socket.st_mode & 0o077
    ):
        raise ValueError("Shared observation requires a private, user-owned Unix socket")
    return path


def _endpoint_id(url: str) -> str:
    return sha256(url.rstrip("/").encode()).hexdigest()


def read_shared_snapshot(
    path: Path, *, timeout: float, reference: str, endpoint: str, force: bool = False
) -> dict[str, Any]:
    try:
        with httpx.Client(
            transport=httpx.HTTPTransport(uds=str(path)), base_url="http://localhost",
            timeout=timeout, trust_env=False,
        ) as client:
            response = client.get("/snapshot?force=1" if force else "/snapshot")
            response.raise_for_status()
            if (
                response.headers.get("X-Hillclimb-Run") != reference
                or response.headers.get("X-Hillclimb-Endpoint") != _endpoint_id(endpoint)
            ):
                raise HillclimbError("Shared observer does not belong to the selected source and run")
            bundle = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise HillclimbError(f"Shared run observation unavailable: {exc}") from exc
    if not isinstance(bundle, dict) or not isinstance(bundle.get("run"), dict):
        raise HillclimbError("Shared observer returned an invalid run snapshot")
    return bundle


def read_shared_output(
    path: Path, output_id: str, *, timeout: float, reference: str, endpoint: str, max_bytes: int,
) -> str:
    route = f"/outputs/{output_id}"
    if _OUTPUT_PATH.fullmatch(route) is None:
        raise HillclimbError("Invalid shared output ID")
    try:
        with httpx.Client(
            transport=httpx.HTTPTransport(uds=str(path)), base_url="http://localhost",
            timeout=timeout, trust_env=False,
        ) as client:
            response = client.get(route)
            response.raise_for_status()
            if (
                response.headers.get("X-Hillclimb-Run") != reference
                or response.headers.get("X-Hillclimb-Endpoint") != _endpoint_id(endpoint)
            ):
                raise HillclimbError("Shared observer does not belong to the selected source and run")
            return response.content[:max_bytes].decode("utf-8", errors="replace")
    except httpx.HTTPError as exc:
        raise HillclimbError(f"Shared run output unavailable: {exc}") from exc


def event_reader_options(source: SynthV1RunSource) -> tuple[dict[str, Any], str]:
    socket = getattr(source, "observer_socket", None)
    if socket is not None:
        return {
            "base_url": "http://localhost",
            "transport": httpx.AsyncHTTPTransport(uds=str(socket)),
            "trust_env": False,
        }, "/events"
    return {
        "base_url": source.endpoint.url.rstrip("/"),
        "headers": source.endpoint.headers(),
    }, f"/v1/runs/{source.run_id}/events"


def _is_polled_observation(bundle: dict[str, Any]) -> bool:
    observation = bundle.get("observation")
    return isinstance(observation, dict) and observation.get("mode") == "polling"


def _run_update_time(run: dict[str, Any]) -> float | None:
    metadata = run.get("metadata")
    nested_updated = metadata.get("updated_at") if isinstance(metadata, dict) else None
    return parse_iso_timestamp_epoch_s(run.get("updated_at") or nested_updated)


def _finite_non_negative(raw: object) -> float | None:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    val = float(raw)
    return val if math.isfinite(val) and val >= 0.0 else None


def _non_negative_int(raw: object) -> int | None:
    return raw if type(raw) is int and raw >= 0 else None


def _run_limits_revision(run: Mapping[str, Any]) -> int:
    rev = run.get("limits_revision")
    return rev if type(rev) is int and rev >= 0 else 0


def _retain_newer_charge_field(
    current_doc: Mapping[str, Any],
    previous_doc: Mapping[str, Any],
    *,
    authoritative_billing: bool,
    prev_charge_final: bool,
    curr_charge_final: bool,
) -> dict[str, Any]:
    merged = dict(current_doc)
    if prev_charge_final and not curr_charge_final:
        if "charge" in previous_doc:
            merged["charge"] = previous_doc["charge"]
        if previous_doc.get("accounting_final") is True:
            merged["accounting_final"] = True
        return merged
    if not authoritative_billing and "charge" in previous_doc:
        prev_amount = _parse_wire_money_amount(previous_doc.get("charge"))
        curr_amount = _parse_wire_money_amount(current_doc.get("charge"))
        if prev_amount is not None and (curr_amount is None or curr_amount < prev_amount):
            merged["charge"] = previous_doc["charge"]
    return merged


def _merge_limit_dimension_list(
    current_items: object,
    previous_items: object,
    *,
    authoritative_billing: bool,
    prev_charge_final: bool,
    curr_charge_final: bool,
    allow_wall_clamp: bool,
) -> object:
    if not isinstance(previous_items, list):
        return current_items
    if not isinstance(current_items, list):
        return list(previous_items)
    prev_by_key: dict[tuple[str, str], Mapping[str, Any]] = {}
    for item in previous_items:
        if isinstance(item, Mapping):
            dim = str(item.get("dimension") or "").strip()
            scope = str(item.get("scope") or "").strip()
            if dim:
                prev_by_key[(dim, scope)] = item
    merged: list[Any] = []
    seen: set[tuple[str, str]] = set()
    for item in current_items:
        if not isinstance(item, Mapping):
            merged.append(item)
            continue
        dim = str(item.get("dimension") or "").strip()
        scope = str(item.get("scope") or "").strip()
        key = (dim, scope)
        prev = prev_by_key.get(key)
        seen.add(key)
        if prev is None:
            merged.append(dict(item))
            continue
        prev_used = _finite_non_negative(prev.get("used"))
        curr_used = _finite_non_negative(item.get("used"))
        is_spend = dim in {"spend_micros", "maximum_charge"}
        is_wall = dim in {"execution_ms", "wall_time_seconds"}
        if is_spend and prev_charge_final and not curr_charge_final:
            merged.append(dict(prev))
            continue
        if is_spend and authoritative_billing:
            merged.append(dict(item))
            continue
        if is_wall and allow_wall_clamp:
            merged.append(dict(item))
            continue
        if (
            not authoritative_billing
            and prev_used is not None
            and (curr_used is None or curr_used < prev_used)
        ):
            chosen = dict(item)
            chosen["used"] = prev["used"]
            for carry_key in ("reserved", "unknown_reserved", "remaining", "overshoot"):
                if carry_key in prev:
                    chosen[carry_key] = prev[carry_key]
            if prev.get("state") == "reached" or item.get("state") == "unavailable":
                chosen["state"] = prev.get("state")
            merged.append(chosen)
            continue
        merged.append(dict(item))
    for key, prev in prev_by_key.items():
        if key not in seen:
            merged.append(dict(prev))
    return merged


def _retain_newer_polled_limits(
    current_limits: object,
    previous_limits: object,
    *,
    authoritative_billing: bool,
    prev_charge_final: bool,
    curr_charge_final: bool,
    allow_wall_clamp: bool,
) -> object:
    if not isinstance(previous_limits, Mapping):
        return current_limits
    if not isinstance(current_limits, Mapping):
        return dict(previous_limits)
    prev_as_of = _non_negative_int(previous_limits.get("as_of_ms"))
    curr_as_of = _non_negative_int(current_limits.get("as_of_ms"))
    if (
        prev_as_of is not None
        and curr_as_of is not None
        and curr_as_of < prev_as_of
        and not authoritative_billing
        and not allow_wall_clamp
    ):
        return dict(previous_limits)
    merged = _retain_newer_charge_field(
        current_limits,
        previous_limits,
        authoritative_billing=authoritative_billing,
        prev_charge_final=prev_charge_final,
        curr_charge_final=curr_charge_final,
    )
    if prev_as_of is not None and (curr_as_of is None or curr_as_of < prev_as_of) and not authoritative_billing:
        merged["as_of_ms"] = prev_as_of
    for bucket in ("primary", "secondary"):
        if bucket in current_limits or bucket in previous_limits:
            merged[bucket] = _merge_limit_dimension_list(
                current_limits.get(bucket),
                previous_limits.get(bucket),
                authoritative_billing=authoritative_billing,
                prev_charge_final=prev_charge_final,
                curr_charge_final=curr_charge_final,
                allow_wall_clamp=allow_wall_clamp,
            )
    prev_actors = previous_limits.get("actors")
    curr_actors = current_limits.get("actors")
    if isinstance(prev_actors, list) and isinstance(curr_actors, list):
        prev_by_actor: dict[str, Mapping[str, Any]] = {}
        for actor in prev_actors:
            if isinstance(actor, Mapping):
                aid = str(actor.get("actor_id") or actor.get("assignment") or "").strip()
                if aid:
                    prev_by_actor[aid] = actor
        merged_actors: list[Any] = []
        seen_actors: set[str] = set()
        for actor in curr_actors:
            if not isinstance(actor, Mapping):
                merged_actors.append(actor)
                continue
            aid = str(actor.get("actor_id") or actor.get("assignment") or "").strip()
            seen_actors.add(aid)
            prev_actor = prev_by_actor.get(aid)
            if prev_actor is None:
                merged_actors.append(dict(actor))
                continue
            actor_copy = dict(actor)
            actor_copy["limits"] = _merge_limit_dimension_list(
                actor.get("limits"),
                prev_actor.get("limits"),
                authoritative_billing=authoritative_billing,
                prev_charge_final=prev_charge_final,
                curr_charge_final=curr_charge_final,
                allow_wall_clamp=allow_wall_clamp,
            )
            merged_actors.append(actor_copy)
        for aid, prev_actor in prev_by_actor.items():
            if aid not in seen_actors:
                merged_actors.append(dict(prev_actor))
        merged["actors"] = merged_actors
    return merged


def _retain_newer_polled_allocation(
    current_alloc: object,
    previous_alloc: object,
    *,
    authoritative_billing: bool,
    prev_charge_final: bool,
    curr_charge_final: bool,
) -> object:
    if not isinstance(previous_alloc, Mapping):
        return current_alloc
    if not isinstance(current_alloc, Mapping):
        return dict(previous_alloc)
    if authoritative_billing:
        return dict(current_alloc)
    prev_actors = previous_alloc.get("actors")
    curr_actors = current_alloc.get("actors")
    if not isinstance(prev_actors, list):
        return dict(current_alloc)
    if not isinstance(curr_actors, list):
        return dict(previous_alloc)
    prev_by_id: dict[str, Mapping[str, Any]] = {}
    for actor in prev_actors:
        if isinstance(actor, Mapping):
            aid = str(actor.get("actor_id") or "").strip()
            if aid:
                prev_by_id[aid] = actor

    monotonic_int_fields = (
        "calls",
        "failed_calls",
        "input_tokens",
        "cached_input_tokens",
        "output_tokens",
        "reasoning_tokens",
        "total_tokens",
        "model_time_ms",
    )
    merged_actors: list[Any] = []
    seen: set[str] = set()
    for actor in curr_actors:
        if not isinstance(actor, Mapping):
            merged_actors.append(actor)
            continue
        aid = str(actor.get("actor_id") or "").strip()
        seen.add(aid)
        prev = prev_by_id.get(aid)
        if prev is None:
            merged_actors.append(dict(actor))
            continue
        prev_usage = prev.get("usage")
        curr_usage = actor.get("usage")
        if not isinstance(prev_usage, Mapping):
            merged_actors.append(dict(actor))
            continue
        if prev_charge_final and not curr_charge_final:
            merged_actors.append({**actor, "usage": dict(prev_usage)})
            continue
        if not isinstance(curr_usage, Mapping):
            merged_actors.append({**actor, "usage": dict(prev_usage)})
            continue
        usage_copy = dict(curr_usage)
        prev_charge = _parse_wire_money_amount(prev_usage.get("charge"))
        curr_charge = _parse_wire_money_amount(curr_usage.get("charge"))
        regressed = False
        advanced = False
        if prev_charge is not None and (curr_charge is None or curr_charge < prev_charge):
            regressed = True
            usage_copy["charge"] = prev_usage["charge"]
        elif curr_charge is not None and (prev_charge is None or curr_charge > prev_charge):
            advanced = True
        for field in monotonic_int_fields:
            p_val = _non_negative_int(prev_usage.get(field))
            c_val = _non_negative_int(curr_usage.get(field))
            if p_val is not None and (c_val is None or c_val < p_val):
                regressed = True
                usage_copy[field] = p_val
            elif c_val is not None and (p_val is None or c_val > p_val):
                advanced = True
        if regressed and not advanced:
            usage_copy = dict(prev_usage)
        merged_actors.append({**actor, "usage": usage_copy})
    for aid, prev in prev_by_id.items():
        if aid not in seen:
            merged_actors.append(dict(prev))
    return {**current_alloc, "actors": merged_actors}


def _parse_wire_sandbox_state(item: Mapping[str, Any]) -> SandboxLifecycleState | None:
    raw = item.get("state") or item.get("status")
    if raw is None or not str(raw).strip():
        return None
    try:
        return parse_sandbox_lifecycle_state(raw)
    except ValueError:
        return None


def _retain_newer_polled_sandboxes(
    current_sandboxes: object,
    previous_sandboxes: object,
    *,
    owner_unavailable: bool,
) -> object:
    if owner_unavailable:
        return current_sandboxes
    if not isinstance(previous_sandboxes, Mapping):
        return current_sandboxes
    if not isinstance(current_sandboxes, Mapping):
        return dict(previous_sandboxes)
    items_key = "items" if isinstance(current_sandboxes.get("items"), list) else (
        "sandboxes" if isinstance(current_sandboxes.get("sandboxes"), list) else "items"
    )
    prev_items = previous_sandboxes.get("items") or previous_sandboxes.get("sandboxes")
    curr_items = current_sandboxes.get("items") or current_sandboxes.get("sandboxes")
    if not isinstance(prev_items, list):
        return dict(current_sandboxes)
    if not isinstance(curr_items, list):
        return dict(previous_sandboxes)

    curr_by_id: dict[str, Mapping[str, Any]] = {}
    for item in curr_items:
        if isinstance(item, Mapping):
            sb_id = str(item.get("sandbox_id") or item.get("id") or "").strip()
            if sb_id:
                curr_by_id[sb_id] = item

    merged_items: list[Any] = []
    seen: set[str] = set()
    for prev in prev_items:
        if not isinstance(prev, Mapping):
            merged_items.append(prev)
            continue
        sb_id = str(prev.get("sandbox_id") or prev.get("id") or "").strip()
        if not sb_id or sb_id in seen:
            continue
        seen.add(sb_id)
        curr = curr_by_id.get(sb_id)
        if curr is None:
            merged_items.append(dict(prev))
            continue
        prev_state = _parse_wire_sandbox_state(prev)
        curr_state = _parse_wire_sandbox_state(curr)
        if prev_state is not None and curr_state is not None:
            prev_rank = _sandbox_state_rank(prev_state)
            curr_rank = _sandbox_state_rank(curr_state)
            if (prev_state.is_terminal and not curr_state.is_terminal) or curr_rank < prev_rank:
                merged_items.append(dict(prev))
                continue
            if curr_rank == prev_rank:
                prev_obs = parse_iso_timestamp_epoch_s(prev.get("observed_at"))
                curr_obs = parse_iso_timestamp_epoch_s(curr.get("observed_at"))
                if prev_obs is not None and curr_obs is not None and curr_obs < prev_obs:
                    merged_items.append(dict(prev))
                    continue
        merged_items.append(dict(curr))
    for item in curr_items:
        if not isinstance(item, Mapping):
            continue
        sb_id = str(item.get("sandbox_id") or item.get("id") or "").strip()
        if sb_id and sb_id not in seen:
            merged_items.append(dict(item))
            seen.add(sb_id)

    merged = dict(current_sandboxes)
    merged[items_key] = merged_items
    prev_teardown = str(previous_sandboxes.get("teardown") or "").strip().lower()
    curr_teardown = str(current_sandboxes.get("teardown") or "").strip().lower()
    if prev_teardown in {"complete", "completed", "done"} and curr_teardown not in {"complete", "completed", "done"}:
        merged["teardown"] = previous_sandboxes.get("teardown")
    return merged


def _reconcile_bundle_authorities(
    bundle: dict[str, Any],
    previous_bundle: Mapping[str, Any],
    *,
    current_run: Mapping[str, Any],
    previous_run: Mapping[str, Any],
    projected_state: RunLifecycleState,
) -> tuple[dict[str, Any], list[str]]:
    """Fence run charge, limits, allocation, sandboxes, and metrics independently."""
    authoritative_billing = _is_wire_billing_supersession(
        previous_run,
        current_run,
        current_epoch=_run_limits_revision(previous_run),
        incoming_epoch=_run_limits_revision(current_run),
    )
    prev_charge_final = _is_wire_charge_final(previous_run)
    curr_charge_final = _is_wire_charge_final(current_run)
    try:
        prev_lifecycle = parse_lifecycle_state(previous_run.get("state"))
    except ValueError:
        prev_lifecycle = None
    allow_wall_clamp = (
        prev_lifecycle is not None
        and projected_state != prev_lifecycle
        and (
            projected_state in {RunLifecycleState.PAUSED, RunLifecycleState.IN_DOUBT}
            or projected_state.is_terminal
        )
    )
    failure = current_run.get("failure")
    owner_unavailable = (
        projected_state is RunLifecycleState.IN_DOUBT
        and isinstance(failure, Mapping)
        and failure.get("code") == "run_owner_unavailable"
    )

    fenced_run = _retain_newer_charge_field(
        current_run,
        previous_run,
        authoritative_billing=authoritative_billing,
        prev_charge_final=prev_charge_final,
        curr_charge_final=curr_charge_final,
    )
    fenced_run_map, cached_metrics = retain_newer_polled_metrics(fenced_run, previous_run)

    reconciled = {**bundle, "run": dict(fenced_run_map)}
    if "limits" in reconciled or "limits" in previous_bundle:
        reconciled["limits"] = _retain_newer_polled_limits(
            reconciled.get("limits"),
            previous_bundle.get("limits"),
            authoritative_billing=authoritative_billing,
            prev_charge_final=prev_charge_final,
            curr_charge_final=curr_charge_final,
            allow_wall_clamp=allow_wall_clamp,
        )
    if "allocation" in reconciled or "allocation" in previous_bundle:
        reconciled["allocation"] = _retain_newer_polled_allocation(
            reconciled.get("allocation"),
            previous_bundle.get("allocation"),
            authoritative_billing=authoritative_billing,
            prev_charge_final=prev_charge_final,
            curr_charge_final=curr_charge_final,
        )
    if "sandboxes" in reconciled or "sandboxes" in previous_bundle:
        reconciled["sandboxes"] = _retain_newer_polled_sandboxes(
            reconciled.get("sandboxes"),
            previous_bundle.get("sandboxes"),
            owner_unavailable=owner_unavailable,
        )
    return reconciled, cached_metrics


class _LocalObserverServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


class SharedRunObserver:
    """An operator-owned, read-only relay for one gateway and run."""

    def __init__(self, upstream: SynthV1RunSource, *, reference: str) -> None:
        self._upstream = upstream
        self._reference = reference
        self._root = TemporaryDirectory(prefix="hc-observe-")
        self.path = Path(self._root.name) / "run.sock"
        self._condition = threading.Condition()
        self._snapshot_lock = threading.Lock()
        self._stopping = threading.Event()
        self._cursor = StreamCursor()
        self._wire_cursor = upstream.run_id
        self._snapshot: dict[str, Any] | None = None
        self._snapshot_sequence = 0
        self._snapshot_at = 0.0
        self._snapshot_retry_at = 0.0
        self._snapshot_confirmed_at = 0.0
        self._snapshot_stale = False
        self._frames: deque[tuple[int, SseFrame]] = deque(maxlen=_MAX_REPLAY_FRAMES)
        self._ordinal = 0
        self._subscribers = 0
        self._stream_unavailable = False
        self._stream_complete = False
        self._worker: threading.Thread | None = None
        self._merge_trace = MergeDecisionTrace(maxlen=MAX_MERGE_TRACE_ENTRIES)
        self._server = self._make_server()
        self._http_thread = threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
        self._http_thread.start()

    def merge_trace(self) -> tuple[MergeDecisionRecord, ...]:
        """Return the untruncated observer merge-decision ring buffer for diagnostics."""
        return self._merge_trace.snapshot()

    def _fence_bundle_authorities(
        self,
        previous: dict[str, Any],
        incoming: dict[str, Any],
        *,
        source: str,
        incoming_seq: int,
        kept_seq: int,
    ) -> dict[str, Any]:
        prev_run = previous.get("run") if isinstance(previous.get("run"), dict) else {}
        inc_run = incoming.get("run") if isinstance(incoming.get("run"), dict) else {}
        prev_limits = previous.get("limits") if isinstance(previous.get("limits"), dict) else None
        inc_limits = incoming.get("limits") if isinstance(incoming.get("limits"), dict) else None
        prev_alloc = previous.get("allocation") if isinstance(previous.get("allocation"), dict) else None
        inc_alloc = incoming.get("allocation") if isinstance(incoming.get("allocation"), dict) else None

        cur_auth = extract_spend_authority(prev_run, prev_limits, prev_alloc)
        inc_auth = extract_spend_authority(inc_run, inc_limits, inc_alloc)
        merged_auth, keep_charge, keep_guard, keep_alloc = reconcile_spend_authority(cur_auth, inc_auth)
        assert merged_auth is not None

        fenced = dict(incoming)
        fenced_run = dict(inc_run)
        rejected: list[str] = []
        if keep_charge and "charge" in prev_run:
            fenced_run["charge"] = prev_run["charge"]
            if prev_run.get("accounting_final") is True:
                fenced_run["accounting_final"] = True
            if (
                inc_auth.provisional_charge_usd is not None
                and cur_auth.provisional_charge_usd is not None
                and inc_auth.provisional_charge_usd < cur_auth.provisional_charge_usd
            ):
                rejected.append("charge")
        if keep_guard and prev_limits is not None:
            fenced["limits"] = prev_limits
            if (
                inc_auth.guard_used_usd is not None
                and cur_auth.guard_used_usd is not None
                and inc_auth.guard_used_usd < cur_auth.guard_used_usd
            ):
                rejected.append("guard")
        if keep_alloc and prev_alloc is not None:
            fenced["allocation"] = prev_alloc
            if (
                inc_auth.allocation_sequence is not None
                and cur_auth.allocation_sequence is not None
                and inc_auth.allocation_sequence < cur_auth.allocation_sequence
            ):
                rejected.append("allocation")
        fenced["run"] = fenced_run

        downward = (
            not keep_charge
            and inc_auth.provisional_charge_usd is not None
            and cur_auth.provisional_charge_usd is not None
            and inc_auth.provisional_charge_usd < cur_auth.provisional_charge_usd
        )
        if rejected:
            decision = "rejected_stale_usage"
            authority_label = "/".join(rejected)
            reason = f"observer_retained_fresher_{'_'.join(rejected)}"
        elif downward:
            decision = "superseded_downward"
            authority_label = "charge"
            reason = (
                "observer_charge_final_supersedes_provisional"
                if inc_auth.charge_final and not cur_auth.charge_final
                else "observer_charge_revision_supersedes_prior"
            )
        else:
            decision = "accepted" if incoming_seq >= kept_seq else "merged"
            authority_label = "charge+guard+allocation"
            reason = "observer_fresher_or_equal_authorities"

        self._merge_trace.record(
            run_id=self._upstream.run_id,
            source=source,
            incoming_seq=incoming_seq,
            kept_seq=max(kept_seq, incoming_seq),
            incoming_spend=inc_auth.provisional_charge_usd,
            kept_spend=merged_auth.provisional_charge_usd,
            authority=authority_label,
            decision=decision,
            reason=reason,
        )
        return fenced

    def _snapshot_response(self) -> dict[str, Any]:
        assert self._snapshot is not None
        return {
            **self._snapshot,
            "shared_observation": {
                "confirmed_at_epoch_s": self._snapshot_confirmed_at,
                "stale": self._snapshot_stale,
            },
        }

    def _snapshot_document(self, *, force: bool = False) -> dict[str, Any]:
        with self._snapshot_lock:
            with self._condition:
                current_sequence = self._cursor.last_seq(self._wire_cursor)
            ttl = (
                _CLOUD_POLL_TTL_SECONDS
                if self._snapshot and _is_polled_observation(self._snapshot)
                else _SNAPSHOT_TTL_SECONDS
            )
            now_mono = time.monotonic()
            if (
                not force and self._snapshot is not None
                and (
                    now_mono < self._snapshot_retry_at
                    or (
                        now_mono - self._snapshot_at < ttl
                        and (self._snapshot_stale or _is_polled_observation(self._snapshot) or self._snapshot_sequence >= current_sequence)
                    )
                )
            ):
                return self._snapshot_response()
            try:
                bundle = self._upstream.fetch_observation_bundle()
                projected = self._upstream.project_observation(bundle)
                if projected.summary.run_id != self._upstream.run_id:
                    raise HillclimbError("Gateway returned a snapshot for a different run")
            except ObservationRateLimit as exc:
                self._snapshot_retry_at = max(
                    self._snapshot_retry_at, time.monotonic() + exc.retry_after_seconds
                )
                if self._snapshot is None or force:
                    raise
                if _LOGGER.isEnabledFor(logging.WARNING):
                    _LOGGER.warning(
                        format_diagnostic_fields(
                            "snapshot.degraded_cached",
                            run_id=self._upstream.run_id,
                            endpoint=self._upstream.endpoint.url.rstrip("/"),
                            source="shared_observer",
                            code="http_429",
                            retry_after_seconds=exc.retry_after_seconds,
                            reason=str(exc),
                        )
                    )
                self._snapshot_at = time.monotonic()
                self._snapshot_stale = True
                return self._snapshot_response()
            except (HillclimbError, OSError, ValueError) as exc:
                if self._snapshot is None or force:
                    raise
                if _LOGGER.isEnabledFor(logging.WARNING):
                    _LOGGER.warning(
                        format_diagnostic_fields(
                            "snapshot.degraded_cached",
                            run_id=self._upstream.run_id,
                            endpoint=self._upstream.endpoint.url.rstrip("/"),
                            source="shared_observer",
                            code=type(exc).__name__,
                            reason=str(exc),
                        )
                    )
                self._snapshot_at = time.monotonic()
                self._snapshot_stale = True
                return self._snapshot_response()
            self._snapshot_at = time.monotonic()
            self._snapshot_retry_at = 0.0
            with self._condition:
                if _is_polled_observation(bundle) and self._snapshot is not None:
                    if not projected.terminal_result_only and not _is_polled_observation(self._snapshot):
                        self._snapshot_stale = True
                        return self._snapshot_response()
                    previous_run = self._snapshot["run"]
                    current_run = bundle["run"]
                    before = _run_update_time(previous_run)
                    after = _run_update_time(current_run)
                    previous_state = previous_run.get("state")
                    terminal = {state.value for state in RunLifecycleState if state.is_terminal}
                    older_updated = before is not None and after is not None and after < before
                    terminal_reverted = previous_state in terminal and not projected.summary.state.is_terminal
                    closure_regressed = any(
                        previous_run.get(flag) is True and current_run.get(flag) is not True
                        for flag in ("execution_closed", "accounting_final", "cleanup_complete")
                    )
                    if older_updated or terminal_reverted or closure_regressed:
                        if _LOGGER.isEnabledFor(logging.WARNING):
                            reasons = []
                            if older_updated:
                                reasons.append("older_updated_at")
                            if terminal_reverted:
                                reasons.append(f"terminal_revert({previous_state}->{projected.summary.state.value})")
                            if closure_regressed:
                                reasons.append("closure_flag_regression")
                            _LOGGER.warning(
                                format_diagnostic_fields(
                                    "snapshot.regressive_poll_rejected",
                                    run_id=self._upstream.run_id,
                                    endpoint=self._upstream.endpoint.url.rstrip("/"),
                                    source="shared_observer",
                                    code="regressive_poll_rejected",
                                    reason=", ".join(reasons),
                                )
                            )
                        self._snapshot_stale = True
                        return self._snapshot_response()
                    if projected.terminal_result_only:
                        # Only the result was refreshed. Retain the last journal and resources
                        # without presenting them as part of the terminal result.
                        extra_keys = (
                            "sandboxes",
                            "services",
                            "private_services",
                            "scorer_readiness",
                            "scorer_deployment",
                            "trial_comparisons",
                            "comparisons",
                        )
                        fresh_extras = {
                            k: bundle[k] for k in extra_keys if bundle.get(k) is not None
                        }
                        fresh_resources = dict(bundle.get("observation", {}).get("resources") or {})
                        resources = {"run": "closed_result", "events": "cached"}
                        for rk in (
                            "sandboxes",
                            "private_services",
                            "scorer_readiness",
                            "trial_comparisons",
                        ):
                            if fresh_resources.get(rk) == "available":
                                resources[rk] = "available"
                        bundle = {
                            **self._snapshot,
                            **fresh_extras,
                            "snapshot_seq": None,
                            "observation": {
                                **bundle["observation"],
                                "terminal_result_only": True,
                                "cached_event_seq": self._snapshot_sequence,
                                "resources": resources,
                            },
                        }
                        current_run = {**previous_run, **current_run}
                    elif projected.event_seq < self._snapshot_sequence:
                        # The event service can lag the separate status resource.
                        obs_meta = dict(bundle.get("observation") or {})
                        obs_resources = dict(obs_meta.get("resources") or {})
                        obs_resources["events"] = "cached"
                        obs_meta["resources"] = obs_resources
                        bundle = {
                            **bundle,
                            "events": self._snapshot.get("events"),
                            "observation": obs_meta,
                        }
                    bundle, cached_metrics = _reconcile_bundle_authorities(
                        bundle,
                        self._snapshot,
                        current_run=current_run,
                        previous_run=previous_run,
                        projected_state=projected.summary.state,
                    )
                    if cached_metrics:
                        obs_meta = dict(bundle.get("observation") or {})
                        obs_meta["cached_objective_metrics"] = cached_metrics
                        bundle = {**bundle, "observation": obs_meta}
                    bundle = self._fence_bundle_authorities(
                        self._snapshot,
                        bundle,
                        source="poll",
                        incoming_seq=projected.event_seq,
                        kept_seq=self._snapshot_sequence,
                    )
                    self._snapshot = bundle
                    self._snapshot_sequence = max(self._snapshot_sequence, projected.event_seq)
                elif self._snapshot is None or projected.event_seq >= self._snapshot_sequence:
                    if self._snapshot is not None:
                        previous_run = self._snapshot["run"]
                        current_run = bundle["run"]
                        previous_state = previous_run.get("state")
                        terminal = {state.value for state in RunLifecycleState if state.is_terminal}
                        if (previous_state in terminal and not projected.summary.state.is_terminal) or any(
                            previous_run.get(flag) is True and current_run.get(flag) is not True
                            for flag in ("execution_closed", "accounting_final", "cleanup_complete")
                        ):
                            self._snapshot_stale = True
                            return self._snapshot_response()
                        bundle, _ = _reconcile_bundle_authorities(
                            bundle,
                            self._snapshot,
                            current_run=current_run,
                            previous_run=previous_run,
                            projected_state=projected.summary.state,
                        )
                        bundle = self._fence_bundle_authorities(
                            self._snapshot,
                            bundle,
                            source="snapshot",
                            incoming_seq=projected.event_seq,
                            kept_seq=self._snapshot_sequence,
                        )
                    self._snapshot, self._snapshot_sequence = bundle, projected.event_seq
                else:
                    self._snapshot_stale = True
                    return self._snapshot_response()
                self._snapshot_stale = False
                self._snapshot_confirmed_at = time.time()
                # Advance the upstream resume point only when starting or repairing the stream.
                if force or self._worker is None:
                    self._cursor.seed(self._wire_cursor, self._snapshot_sequence)
                    self._cursor.seed_observation(projected, reference=self._wire_cursor)
                return self._snapshot_response()

    def _is_snapshot_terminal(self) -> bool:
        if self._snapshot is None:
            return False
        raw_run = self._snapshot.get("run")
        if not isinstance(raw_run, dict):
            return False
        raw_state = str(raw_run.get("state") or raw_run.get("status") or "").strip().lower()
        return raw_state in {state.value for state in RunLifecycleState if state.is_terminal}

    def _follow_upstream(self) -> None:
        source = self._upstream
        backoff_seconds = _SSE_BACKOFF_INITIAL_SECONDS
        with httpx.Client(
            base_url=source.endpoint.url, headers=source.endpoint.headers(), timeout=SSE_STREAM_TIMEOUT,
        ) as client:
            while not self._stopping.is_set():
                with self._condition:
                    self._condition.wait_for(lambda: self._subscribers or self._stopping.is_set())
                    if self._stopping.is_set():
                        break
                    if self._stream_complete:
                        return
                    resume = self._cursor.last_event_id(self._wire_cursor)
                parser = SseFrameParser()
                gap = False
                clean_eof = False
                received_valid_frame = False
                error_frame_received = False
                retry_after: float | None = None
                backoff_remaining = source._rate_limit_backoff_for_endpoint().remaining_seconds()
                if backoff_remaining > 0:
                    if _LOGGER.isEnabledFor(logging.WARNING):
                        _LOGGER.warning(
                            format_diagnostic_fields(
                                "sse.rate_limit_wait",
                                run_id=source.run_id,
                                endpoint=source.endpoint.url.rstrip("/"),
                                source="sse",
                                code="rate_limit_backoff",
                                wait_seconds=backoff_remaining,
                                reason=f"waiting {backoff_remaining:.2f}s for shared endpoint HTTP 429 backoff before reconnecting SSE",
                            )
                        )
                    self._stopping.wait(backoff_remaining)
                    continue
                endpoint_url = source.endpoint.url.rstrip("/")
                events_path = f"/v1/runs/{source.run_id}/events"
                if source.is_route_unsupported("events_sse"):
                    with self._condition:
                        self._stream_unavailable = True
                        self._condition.notify_all()
                    return
                try:
                    with client.stream(
                        "GET", events_path,
                        headers={"Accept": "text/event-stream", "Last-Event-ID": resume},
                    ) as response:
                        if response.status_code == 429:
                            raise source._rate_limit_backoff_for_endpoint().record_rate_limit(
                                response, endpoint=endpoint_url, run_id=source.run_id, path=events_path
                            )
                        if response.status_code in {401, 403, 404}:
                            err_code = ""
                            err_retryable: object = None
                            err_detail = ""
                            try:
                                response.read()
                                err_doc = response.json()
                                if isinstance(err_doc, dict):
                                    err_code = (
                                        str(
                                            err_doc.get("code")
                                            or err_doc.get("error_code")
                                            or err_doc.get("type")
                                            or ""
                                        )
                                        .rsplit(":", 1)[-1]
                                        .strip()
                                        .lower()
                                    )
                                    err_retryable = err_doc.get("retryable")
                                    err_detail = str(err_doc.get("detail") or err_doc.get("message") or "").strip()
                            except (ValueError, httpx.HTTPError):
                                err_detail = response.text.strip()
                            is_missing_route = response.status_code == 404 and (
                                err_code == "route_not_found" or _is_missing_route_404(response)
                            )
                            if (
                                err_retryable is False
                                or err_code in {"credential_revoked", "run_not_found", "route_not_found"}
                                or is_missing_route
                            ):
                                if is_missing_route:
                                    source.mark_route_unsupported("events_sse")
                                if _LOGGER.isEnabledFor(logging.WARNING):
                                    _LOGGER.warning(
                                        format_diagnostic_fields(
                                            "sse.fallback_to_polling",
                                            run_id=source.run_id,
                                            endpoint=endpoint_url,
                                            source="sse",
                                            code=err_code or ("route_not_found" if is_missing_route else f"http_{response.status_code}"),
                                            http_status=response.status_code,
                                            reason=(
                                                f"SSE stream permanently unavailable ({err_detail or err_code or response.status_code}); "
                                                "falling back to polling"
                                            ),
                                        )
                                    )
                                with self._condition:
                                    self._stream_unavailable = True
                                    self._condition.notify_all()
                                return
                        response.raise_for_status()
                        content_type = response.headers.get("content-type", "").strip().lower()
                        if content_type and "text/event-stream" not in content_type:
                            retry_after = _UNSUPPORTED_SSE_BACKOFF_SECONDS
                            raise SseProtocolError(
                                f"Gateway event stream returned non-SSE content-type {content_type!r}"
                            )
                        with self._condition:
                            self._stream_unavailable = False
                            self._condition.notify_all()
                        for line in response.iter_lines():
                            if self._stopping.is_set():
                                break
                            frame = parser.feed_line(line)
                            if frame is None:
                                with self._condition:
                                    if not self._subscribers:
                                        break
                                continue
                            raw_run = frame.data.get("run_id")
                            if raw_run is not None and raw_run != source.run_id:
                                raise ValueError("Gateway returned an event for a different run")
                            is_error_frame = frame.event.strip().lower() == "error"
                            if is_error_frame:
                                non_retryable = frame.data.get("retryable") is False
                                err_code = str(frame.data.get("code") or "stream_error").strip()
                                err_detail = str(
                                    frame.data.get("detail")
                                    or frame.data.get("message")
                                    or frame.data.get("error")
                                    or err_code
                                ).strip()
                                if _LOGGER.isEnabledFor(logging.WARNING):
                                    _LOGGER.warning(
                                        format_diagnostic_fields(
                                            "sse.stream_error_frame",
                                            run_id=source.run_id,
                                            endpoint=endpoint_url,
                                            source="sse",
                                            code=err_code,
                                            retryable=not non_retryable,
                                            event_id=frame.event_id,
                                            reason=err_detail,
                                        )
                                    )
                                with self._condition:
                                    self._ordinal += 1
                                    self._frames.append((self._ordinal, frame))
                                    if non_retryable:
                                        self._stream_unavailable = True
                                    self._condition.notify_all()
                                if non_retryable:
                                    if _LOGGER.isEnabledFor(logging.WARNING):
                                        _LOGGER.warning(
                                            format_diagnostic_fields(
                                                "sse.fallback_to_polling",
                                                run_id=source.run_id,
                                                endpoint=endpoint_url,
                                                source="sse",
                                                code=err_code,
                                                reason=(
                                                    f"non-retryable SSE error frame ({err_detail}); "
                                                    "falling back to polling"
                                                ),
                                            )
                                        )
                                    return
                                error_frame_received = True
                                break
                            with self._condition:
                                disposition = self._cursor.observe(
                                    self._wire_cursor, frame, allow_sparse=source.sparse_event_sequences,
                                )
                                duplicate_replay = frame.event_id is not None and any(
                                    previous.event_id == frame.event_id and previous.journal_id == frame.journal_id
                                    for _, previous in self._frames
                                )
                                if disposition == "duplicate" or duplicate_replay:
                                    if duplicate_replay and disposition != "duplicate" and _LOGGER.isEnabledFor(
                                        logging.WARNING
                                    ):
                                        _LOGGER.warning(
                                            format_diagnostic_fields(
                                                "sse.cursor_rejected",
                                                run_id=source.run_id,
                                                endpoint=endpoint_url,
                                                source="sse",
                                                code="duplicate_replay_event_id",
                                                event_id=frame.event_id,
                                                journal_id=frame.journal_id,
                                                reason=f"dropped duplicate replayed SSE frame event_id={frame.event_id}",
                                            )
                                        )
                                    continue
                                self._ordinal += 1
                                self._frames.append((self._ordinal, frame))
                                gap = disposition == "gap"
                                if not gap:
                                    received_valid_frame = True
                                self._stream_complete = (
                                    not gap and frame.event == "milestone" and frame.data.get("final") is True
                                )
                                self._condition.notify_all()
                            if self._stream_complete:
                                return
                            if gap:
                                if _LOGGER.isEnabledFor(logging.WARNING):
                                    _LOGGER.warning(
                                        format_diagnostic_fields(
                                            "sse.sequence_gap_resync",
                                            run_id=source.run_id,
                                            endpoint=endpoint_url,
                                            source="sse",
                                            code="sequence_gap",
                                            reason="SSE sequence gap detected; forcing snapshot resync",
                                        )
                                    )
                                self._snapshot_document(force=True)
                                break
                        else:
                            clean_eof = True
                except (httpx.HTTPError, SseProtocolError, ValueError, HillclimbError, OSError) as exc:
                    if isinstance(exc, ObservationRateLimit):
                        retry_after = exc.retry_after_seconds
                    elif isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in {404, 405, 406, 501}:
                        retry_after = _UNSUPPORTED_SSE_BACKOFF_SECONDS
                    if _LOGGER.isEnabledFor(logging.WARNING):
                        _LOGGER.warning(
                            format_diagnostic_fields(
                                "sse.disconnected",
                                run_id=source.run_id,
                                endpoint=endpoint_url,
                                source="sse",
                                code=type(exc).__name__,
                                retry_after_seconds=retry_after,
                                reason=str(exc),
                            )
                        )
                    with self._condition:
                        self._stream_unavailable = True
                        self._condition.notify_all()
                if clean_eof and not gap and not self._stopping.is_set() and self._is_snapshot_terminal():
                    with self._condition:
                        self._stream_complete = True
                        self._condition.notify_all()
                    return
                healthy_session = received_valid_frame and not gap and not error_frame_received
                if healthy_session:
                    backoff_seconds = _SSE_BACKOFF_INITIAL_SECONDS
                elif error_frame_received:
                    backoff_seconds = min(_SSE_BACKOFF_MAX_SECONDS, max(backoff_seconds * 2.0, 5.0))
                wait_seconds = retry_after if retry_after is not None else backoff_seconds
                if not healthy_session and _LOGGER.isEnabledFor(logging.WARNING):
                    _LOGGER.warning(
                        format_diagnostic_fields(
                            "sse.reconnect_backoff",
                            run_id=source.run_id,
                            endpoint=endpoint_url,
                            source="sse",
                            code="sse_backoff",
                            wait_seconds=wait_seconds,
                            error_frame=error_frame_received,
                            gap=gap,
                            reason=f"SSE reconnect backoff active for {wait_seconds:.2f}s",
                        )
                    )
                if not healthy_session and not error_frame_received:
                    backoff_seconds = min(_SSE_BACKOFF_MAX_SECONDS, backoff_seconds * 2.0)
                self._stopping.wait(wait_seconds)

    def _event_replay_start(self, last_id: str) -> int | None:
        """Find the last local ordinal represented by the client's upstream cursor."""
        for ordinal, frame in reversed(self._frames):
            if frame.event_id == last_id:
                return ordinal
        parsed_last = parse_canonical_sse_id(last_id)
        if parsed_last is None:
            return None
        seq, _, last_core_seq = parsed_last
        for ordinal, frame in self._frames:
            frame_seq = frame.sequence
            frame_core_seq: int | None = None
            if frame.event_id is not None:
                parsed_frame = parse_canonical_sse_id(frame.event_id)
                if parsed_frame is not None:
                    if frame_seq is None:
                        frame_seq = parsed_frame[0]
                    frame_core_seq = parsed_frame[2]
            if (
                frame_seq == seq
                and last_core_seq is not None
                and frame_core_seq is not None
            ):
                if frame_core_seq > last_core_seq:
                    return ordinal - 1
                continue
            if self._upstream.sparse_event_sequences and frame_seq == seq and frame.journal_id is not None:
                return ordinal - 1
            if frame_seq is None or frame_seq > seq:
                if frame_seq is not None and frame_seq > seq + 1:
                    if not self._upstream.sparse_event_sequences:
                        return None
                    # A cloud sequence jump is valid, but an evicted relay prefix is lost.
                    if ordinal > 1 and ordinal == self._frames[0][0]:
                        return None
                return ordinal - 1
        return self._ordinal

    def _make_server(self) -> _LocalObserverServer:
        observer = self

        class Handler(BaseHTTPRequestHandler):
            timeout = 5
            protocol_version = "HTTP/1.0"

            def log_message(self, format: str, *args: object) -> None:
                pass

            def do_GET(self) -> None:
                if self.path in {"/snapshot", "/snapshot?force=1"}:
                    force_refresh = self.path == "/snapshot?force=1"
                    try:
                        body = json.dumps(
                            observer._snapshot_document(force=force_refresh), allow_nan=False
                        ).encode()
                    except (HillclimbError, OSError, ValueError) as exc:
                        if _LOGGER.isEnabledFor(logging.WARNING):
                            _LOGGER.warning(
                                format_diagnostic_fields(
                                    "snapshot.shared_unavailable",
                                    run_id=observer._upstream.run_id,
                                    endpoint=observer._upstream.endpoint.url.rstrip("/"),
                                    source="shared_observer",
                                    code=type(exc).__name__,
                                    force=force_refresh,
                                    reason=str(exc),
                                )
                            )
                        self.send_error(503, "Gateway snapshot unavailable")
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("X-Hillclimb-Run", observer._reference)
                    self.send_header("X-Hillclimb-Endpoint", _endpoint_id(observer._upstream.endpoint.url))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if match := _OUTPUT_PATH.fullmatch(self.path):
                    self._write_output(match[1])
                    return
                if self.path != "/events":
                    self.send_error(404)
                    return
                self._write_events()

            def _write_output(self, output_id: str) -> None:
                try:
                    body = observer._upstream.read_output(
                        OutputArtifact(output_id, "text/plain", path_or_id=output_id),
                        max_bytes=_MAX_RELAY_OUTPUT_BYTES,
                    ).encode()[:_MAX_RELAY_OUTPUT_BYTES]
                except (HillclimbError, OSError, ValueError):
                    self.send_error(404, "Run output unavailable")
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("X-Hillclimb-Run", observer._reference)
                self.send_header("X-Hillclimb-Endpoint", _endpoint_id(observer._upstream.endpoint.url))
                self.end_headers()
                self.wfile.write(body)

            def _write_events(self) -> None:
                resume_id = self.headers.get("Last-Event-ID", "0")
                parsed_resume = parse_canonical_sse_id(resume_id)
                resume_seq = parsed_resume[0] if parsed_resume is not None else None
                resume_core_seq = parsed_resume[2] if parsed_resume is not None else None
                with observer._condition:
                    ordinal = observer._event_replay_start(resume_id)
                    observer._subscribers += 1
                    if observer._worker is None:
                        observer._worker = threading.Thread(target=observer._follow_upstream, daemon=True)
                        observer._worker.start()
                    observer._condition.notify_all()

                try:
                    with observer._condition:
                        observer._condition.wait_for(
                            lambda: not observer._stream_unavailable or observer._stopping.is_set(),
                            timeout=2.0,
                        )
                        unavailable = observer._stream_unavailable
                    if ordinal is None:
                        if _LOGGER.isEnabledFor(logging.WARNING):
                            _LOGGER.warning(
                                format_diagnostic_fields(
                                    "sse.replay_cursor_conflict",
                                    run_id=observer._upstream.run_id,
                                    endpoint=observer._upstream.endpoint.url.rstrip("/"),
                                    source="shared_observer",
                                    code="http_409",
                                    last_event_id=resume_id,
                                    reason="shared observer could not locate client resume cursor; requesting snapshot refresh",
                                )
                            )
                        self.send_error(409, "Refresh the run snapshot before replay")
                        return
                    if unavailable:
                        if _LOGGER.isEnabledFor(logging.WARNING):
                            _LOGGER.warning(
                                format_diagnostic_fields(
                                    "sse.fallback_to_polling",
                                    run_id=observer._upstream.run_id,
                                    endpoint=observer._upstream.endpoint.url.rstrip("/"),
                                    source="shared_observer",
                                    code="http_503",
                                    reason="shared observer event stream unavailable; returning HTTP 503 for polling fallback",
                                )
                            )
                        self.send_error(503, "Gateway event stream unavailable")
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    while not observer._stopping.is_set():
                        with observer._condition:
                            observer._condition.wait_for(
                                lambda: observer._ordinal > ordinal or observer._stream_complete
                                or observer._stream_unavailable or observer._stopping.is_set(),
                                timeout=1.0,
                            )
                            backlog = [(n, f) for n, f in observer._frames if n > ordinal]
                            ended = observer._stream_complete or observer._stream_unavailable
                        if backlog and backlog[0][0] != ordinal + 1:
                            return
                        for ordinal, frame in backlog:
                            # An empty relay can begin filling from before this viewer's cursor.
                            frame_seq = frame.sequence
                            frame_core_seq: int | None = None
                            if frame.event_id is not None:
                                parsed_frame = parse_canonical_sse_id(frame.event_id)
                                if parsed_frame is not None:
                                    if frame_seq is None:
                                        frame_seq = parsed_frame[0]
                                    frame_core_seq = parsed_frame[2]
                            if resume_seq is not None and frame_seq is not None:
                                if (
                                    frame_seq == resume_seq
                                    and resume_core_seq is not None
                                    and frame_core_seq is not None
                                ):
                                    if frame_core_seq <= resume_core_seq:
                                        continue
                                else:
                                    include_tie = observer._upstream.sparse_event_sequences and frame.journal_id is not None
                                    if frame_seq < resume_seq or (frame_seq == resume_seq and not include_tie):
                                        continue
                            wire_id = frame.event_id or (str(frame.id_seq) if frame.id_seq is not None else None)
                            event_id = f"id: {wire_id}\n" if wire_id is not None else ""
                            self.wfile.write(f"{event_id}event: {frame.event}\ndata: {json.dumps(frame.data)}\n\n".encode())
                        if ended:
                            return
                        if not backlog:
                            self.wfile.write(b": keepalive\n\n")
                except OSError:
                    pass
                finally:
                    with observer._condition:
                        observer._subscribers -= 1
                        observer._condition.notify_all()

        try:
            server = _LocalObserverServer(str(self.path), Handler)
        except OSError:
            self._root.cleanup()
            raise
        self.path.chmod(0o600)
        return server

    def close(self) -> None:
        self._stopping.set()
        with self._condition:
            self._condition.notify_all()
        self._server.shutdown()
        self._server.server_close()
        self._root.cleanup()
        self._upstream.close()
