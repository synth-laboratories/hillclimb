"""Extended M4 MCP tool helpers for algorithm discovery and deep run interpretation.

Pure, well-typed implementations designed for mounting onto `TuiMcpBridge`:
- `list_algorithms_catalog()`: inspects `hillclimb.launcher` and `swarms_server.catalog`
  across local autoresearch, local specialty algorithms, and Cloud Synth Swarms.
- `list_run_outputs(obs)`: lists run output artifacts cleanly.
- `read_run_output_paginated(source, obs, ...)`: bounded character-offset paging.
- `read_run_research_log(obs, ...)`: structured lineage, deltas, hypotheses, and failures.
- `compare_run_observations(observations)`: 2-6 run side-by-side comparison table.

Follows SynthStyle:
- `missing_measurement_is_never_zero` (#20): unmeasured scores/spend/tokens/TPS stay `None`.
- `one_authoritative_source` (#22): reads directly from `launcher.ALGORITHMS` & `swarms_server.catalog`.
- `no_error_swallow` (#3) & `informative_errors` (#2): fail-closed validation on bad bounds/inputs.
"""

from __future__ import annotations

import math
import statistics
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from types import MappingProxyType
from typing import Any, Optional

from ..autoresearch.pricing import DEFAULT_AUTORESEARCH_MODEL
from ..domain.run_projection import project_run
from ..launcher import ALGORITHMS, OptimizerType
from ..swarms_server.catalog import (
    DEFAULT_LOCAL_PROFILE,
    LOCAL_PROFILES,
    build_families_payload,
    build_launch_choices_payload,
)
from ..tui_model import (
    FieldAvailability,
    MAX_RESEARCH_LOG_NODES,
    OutputArtifact,
    RunObservation,
    WorkerLifecycleState,
)
from .pi_mode import compute_marginal_confidence
from .sections import compute_cache_hit_pct

__all__ = [
    "AlgorithmCatalogEntry",
    "DEFAULT_OUTPUT_PAGE_CHARS",
    "DEFAULT_RESEARCH_LOG_LIMIT",
    "MAX_COMPARE_RUNS",
    "MAX_OUTPUT_PAGE_CHARS",
    "MAX_OUTPUT_READ_BYTES",
    "MIN_COMPARE_RUNS",
    "RunComparisonRow",
    "compare_run_observations",
    "format_algorithms_table",
    "is_failure_node",
    "list_algorithms_catalog",
    "list_run_outputs",
    "primary_metric_meta",
    "read_run_output_paginated",
    "read_run_research_log",
]

DEFAULT_OUTPUT_PAGE_CHARS = 8_000
MAX_OUTPUT_PAGE_CHARS = 32_000
MAX_OUTPUT_READ_BYTES = 2 * 1024 * 1024
DEFAULT_RESEARCH_LOG_LIMIT = 30
MIN_COMPARE_RUNS = 2
MAX_COMPARE_RUNS = 6

_FAILURE_STATUS_TOKENS: tuple[str, ...] = (
    "fail", "error", "crash", "timeout", "disqualif", "reject", "checks_failed", "dead_end",
)
_NON_FAILURE_STATUSES: frozenset[str] = frozenset(
    {"kept", "keep", "promoted", "accepted", "baseline", "base"}
)
_HYPOTHESIS_KINDS: frozenset[str] = frozenset(
    {"hypothesis", "experiment", "dead_end", "fork", "takeaway", "synthesis"}
)
_SPECIALTY_PROFILE_OVERRIDE: Mapping[str, str] = {"go-ex": "specialty-gelo"}


def _fetch_cloud_profiles_entries(
    cloud_endpoint: Any,
    *,
    timeout_seconds: float = 3.0,
) -> tuple[list[AlgorithmCatalogEntry], str, Optional[str]]:
    """Query the live Cloud backend `GET /v1/profiles` for authoritative hosted algorithms."""
    import httpx

    base_url = str(getattr(cloud_endpoint, "url", "") or "").rstrip("/")
    if not base_url:
        return [], "unavailable", "cloud endpoint URL missing"
    headers_fn = getattr(cloud_endpoint, "headers", None)
    headers = dict(headers_fn()) if callable(headers_fn) else {}
    try:
        with httpx.Client(base_url=base_url, headers=headers, timeout=timeout_seconds) as client:
            resp = client.get("/v1/profiles")
            resp.raise_for_status()
            payload = resp.json()
    except (httpx.HTTPError, OSError, ValueError) as exc:
        return [], "error", str(exc)[:200]

    raw_profiles = payload.get("profiles") if isinstance(payload, Mapping) else None
    if not isinstance(raw_profiles, list):
        return [], "error", "invalid /v1/profiles payload"

    entries: list[AlgorithmCatalogEntry] = []
    for prof in raw_profiles:
        if not isinstance(prof, Mapping) or not prof.get("id"):
            continue
        if prof.get("available") is False:
            continue
        prof_id = str(prof["id"])
        topo_id = prof_id.replace("-", "_")
        name = str(prof.get("name") or prof_id)
        desc = str(prof.get("description") or name)
        routing = prof.get("routing") if isinstance(prof.get("routing"), Mapping) else {}
        models = routing.get("models") if isinstance(routing.get("models"), list) else []
        defaults: dict[str, Any] = {
            "target": "cloud",
            "profile": prof_id,
            "topology": topo_id,
            "cap_usd": 5.0,
        }
        if models and isinstance(models[0], str):
            defaults["model"] = models[0]
        entries.append(
            AlgorithmCatalogEntry(
                id=prof_id,
                canonical_id=topo_id,
                name=f"Cloud {name}",
                family="cloud_swarms",
                optimizer_type=OptimizerType.AUTORESEARCH.value,
                target="cloud",
                launch_profile=prof_id,
                topology=topo_id,
                supported_topologies=(topo_id,),
                aliases=(topo_id,) if topo_id != prof_id else (),
                description=desc,
                required_fields=("target", "profile", "message"),
                optional_fields=("workers", "cap_usd", "model", "topology"),
                defaults=MappingProxyType(defaults),
                requires_auth=True,
                auth_env="SYNTH_API_KEY",
                developer="Synth",
            )
        )
    return entries, "live_api", None


def _dataclass_to_dict(obj: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for f in fields(obj):
        val = getattr(obj, f.name)
        if isinstance(val, tuple):
            out[f.name] = list(val)
        elif isinstance(val, Mapping):
            out[f.name] = dict(val)
        else:
            out[f.name] = val
    return out


@dataclass(frozen=True, slots=True)
class AlgorithmCatalogEntry:
    """Structured metadata for one launchable Hillclimb or Cloud Swarms algorithm/topology."""

    id: str
    canonical_id: str
    name: str
    family: str
    optimizer_type: str
    target: str
    launch_profile: str
    topology: Optional[str]
    supported_topologies: tuple[str, ...]
    aliases: tuple[str, ...]
    description: str
    required_fields: tuple[str, ...]
    optional_fields: tuple[str, ...]
    defaults: Mapping[str, Any]
    requires_auth: bool = False
    auth_env: Optional[str] = None
    developer: str = "Synth"
    version: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return _dataclass_to_dict(self)


@dataclass(frozen=True, slots=True)
class RunComparisonRow:
    """Honest side-by-side comparison row preserving `None` for unmeasured metrics."""

    run_id: str
    origin: str
    algorithm: str
    optimizer_type: str
    state: str
    models: tuple[str, ...]
    seed_score: Optional[float]
    best_score: Optional[float]
    gain: Optional[float]
    confidence_vs_noise: Optional[float]
    spent_usd: Optional[float]
    tokens_total: Optional[int]
    cache_hit_pct: Optional[float]
    median_tps: Optional[float]
    duration_seconds: Optional[float]
    gain_per_usd: Optional[float]
    gain_per_minute: Optional[float]

    def to_dict(self) -> dict[str, Any]:
        return _dataclass_to_dict(self)


def _primary_metric_meta(obs: RunObservation) -> tuple[str, bool]:
    if obs.objectives:
        obj = obs.objectives[0]
        name = obj.metric.name if obj.metric is not None else obj.id
        return name or "score", obj.direction == "minimize"
    return "reward", False


def is_failure_node(node: Any) -> bool:
    """True when a research-log node records a failed, invalid, or dead-end evaluation."""
    kind_low = str(node.kind or "").strip().lower()
    status_low = str(node.status or "").strip().lower()
    title_low = str(node.title or "").strip().lower()
    if status_low in _NON_FAILURE_STATUSES:
        return False
    if kind_low in {"failure", "dead_end"}:
        return True
    if any(tok in kind_low or tok in status_low for tok in _FAILURE_STATUS_TOKENS):
        return True
    return not status_low and any(
        tok in title_low for tok in ("disqualified", "checks_failed", "crashed", "timed_out")
    )


_is_failure_node = is_failure_node
primary_metric_meta = _primary_metric_meta


def _build_local_entry(
    algo: Mapping[str, Any],
    *,
    families_by_id: Mapping[str, Mapping[str, Any]],
    profiles_by_id: Mapping[str, Mapping[str, Any]],
    ar_swarm_topologies: tuple[str, ...],
) -> Optional[AlgorithmCatalogEntry]:
    canonical_id = str(algo["id"])
    opt_type = str(algo["optimizer_type"])
    developer = str(algo.get("developer") or "Synth")
    aliases = tuple(str(a) for a in algo.get("aliases", ()))

    if opt_type == OptimizerType.AUTORESEARCH.value:
        is_single = canonical_id == "autoresearch"
        public_id = "ar-single" if is_single else "ar-swarm"
        prof = profiles_by_id.get(public_id, {})
        fam = families_by_id.get(public_id, {})
        desc = str(fam.get("summary") or prof.get("description") or algo["name"])
        topo = "single" if is_single else "agy-inspired"
        topos = ("single",) if is_single else ar_swarm_topologies
        opt_fields = (
            "workspace", "suite", "model", "reasoning_effort", "cap_usd", "sandbox_backend",
        ) if is_single else (
            "workspace", "suite", "workers", "cap_usd", "model",
            "reasoning_effort", "sandbox_backend", "topology",
        )
        return AlgorithmCatalogEntry(
            id=public_id,
            canonical_id=canonical_id,
            name=str(algo["name"]),
            family="local_autoresearch",
            optimizer_type=opt_type,
            target="local",
            launch_profile=public_id,
            topology=topo,
            supported_topologies=topos,
            aliases=(canonical_id, *aliases),
            description=desc,
            required_fields=("target", "profile", "message"),
            optional_fields=opt_fields,
            defaults=MappingProxyType(
                {
                    "target": "local",
                    "profile": public_id,
                    "topology": topo,
                    "workers": 1 if is_single else 5,
                    "cap_usd": 5.0,
                    "model": DEFAULT_AUTORESEARCH_MODEL,
                    "sandbox_backend": "docker",
                }
            ),
            developer=developer,
            version=str(algo["version"]),
        )

    if opt_type == OptimizerType.SPECIALTY.value:
        launch_profile = _SPECIALTY_PROFILE_OVERRIDE.get(canonical_id, f"specialty-{canonical_id}")
        fam_lookup = aliases[0] if (canonical_id == "go-ex" and aliases) else canonical_id
        prof = profiles_by_id.get(launch_profile, {})
        fam = families_by_id.get(fam_lookup, {})
        desc = str(
            fam.get("summary") or prof.get("description") or f"Local {algo['name']} specialty optimizer."
        )
        return AlgorithmCatalogEntry(
            id=canonical_id,
            canonical_id=canonical_id,
            name=str(algo["name"]),
            family="local_specialty",
            optimizer_type=opt_type,
            target="local",
            launch_profile=launch_profile,
            topology="single",
            supported_topologies=("single",),
            aliases=aliases,
            description=desc,
            required_fields=("target", "profile", "message"),
            optional_fields=("workspace", "config", "cap_usd", "model", "workers"),
            defaults=MappingProxyType(
                {
                    "target": "local",
                    "profile": launch_profile,
                    "topology": "single",
                    "workers": 1,
                    "cap_usd": 5.0,
                    "sandbox_backend": "local",
                }
            ),
            developer=developer,
            version=str(algo["version"]),
        )
    return None


def format_algorithms_table(
    catalog_payload: Mapping[str, Any],
    *,
    filter_text: str = "",
) -> str:
    """Render first-class algorithms as a concise table (Name, Type, Developer, Profile)."""
    raw_items = catalog_payload.get("algorithms") or ()
    needle = filter_text.strip().lower()
    rows: list[tuple[str, str, str, str]] = []
    for item in raw_items:
        if not isinstance(item, Mapping):
            continue
        name = str(item.get("name") or item.get("id") or "")
        opt_type = str(item.get("optimizer_type") or "autoresearch")
        developer = str(item.get("developer") or "Synth")
        profile = str(item.get("launch_profile") or item.get("id") or "")
        target = str(item.get("target") or "local")
        haystack = " ".join((name, opt_type, developer, profile, target, str(item.get("id") or ""))).lower()
        if needle and needle not in haystack:
            continue
        target_tag = f"{profile} (cloud)" if target == "cloud" else profile
        rows.append((name, opt_type, developer, target_tag))
    if not rows:
        return f"No algorithms matching {filter_text!r}." if needle else "No algorithms available."
    w_name = max(len("ALGORITHM"), *(len(r[0]) for r in rows))
    w_type = max(len("TYPE"), *(len(r[1]) for r in rows))
    w_dev = max(len("DEVELOPER"), *(len(r[2]) for r in rows))
    lines = [
        f"{'ALGORITHM':<{w_name}}  {'TYPE':<{w_type}}  {'DEVELOPER':<{w_dev}}  PROFILE",
        f"{'─' * w_name}  {'─' * w_type}  {'─' * w_dev}  {'─' * 20}",
    ]
    for name, opt_type, developer, profile in rows:
        lines.append(f"{name:<{w_name}}  {opt_type:<{w_type}}  {developer:<{w_dev}}  {profile}")
    return "\n".join(lines)


def list_algorithms_catalog(*, cloud_endpoint: Any = None) -> dict[str, Any]:
    """Return structured metadata across local AR, local specialty algos, and Cloud Swarms.

    When `cloud_endpoint` is provided, queries `GET /v1/profiles` on the live backend
    as the authoritative source for hosted Cloud Swarms profiles (no hardcoded cloud list).
    """
    families_payload = build_families_payload()
    launch_choices = build_launch_choices_payload()
    families_by_id: dict[str, Mapping[str, Any]] = {
        str(item["id"]): item
        for item in families_payload.get("families", ())
        if isinstance(item, Mapping) and item.get("id")
    }
    profiles_by_id: dict[str, Mapping[str, Any]] = {
        str(item["id"]): item
        for item in LOCAL_PROFILES
        if isinstance(item, Mapping) and item.get("id")
    }
    ar_swarm_topologies = tuple(
        fam_id
        for fam_id in ("parallel-relay", "agy-inspired", "islands", "specialist-roles", "tournament-synth")
        if fam_id in families_by_id
    ) or ("parallel-relay", "agy-inspired")
    sandbox_backends = tuple(
        str(sb["profile_id"])
        for sb in launch_choices.get("sandbox_profiles", ())
        if isinstance(sb, Mapping) and sb.get("profile_id")
    )

    entries: list[AlgorithmCatalogEntry] = []
    for algo in ALGORITHMS:
        built = _build_local_entry(
            algo,
            families_by_id=families_by_id,
            profiles_by_id=profiles_by_id,
            ar_swarm_topologies=ar_swarm_topologies,
        )
        if built is not None:
            entries.append(built)

    cloud_source = "local_fallback"
    cloud_error: Optional[str] = None
    if cloud_endpoint is not None:
        cloud_entries, cloud_source, cloud_error = _fetch_cloud_profiles_entries(cloud_endpoint)
        entries.extend(cloud_entries)
    else:
        for topo in families_payload.get("topologies", ()):
            if not isinstance(topo, Mapping) or not topo.get("topology"):
                continue
            topo_id = str(topo["topology"])
            entry_id = "swarms-v2" if topo_id == "swarms_v2" else topo_id
            launch_profile = topo_id.replace("_", "-")
            label = str(topo.get("label") or "").strip()
            disp_name = f"Cloud {launch_profile}" + (f" ({label})" if label else "")
            entries.append(
                AlgorithmCatalogEntry(
                    id=entry_id,
                    canonical_id=topo_id,
                    name=disp_name,
                    family="cloud_swarms",
                    optimizer_type=OptimizerType.AUTORESEARCH.value,
                    target="cloud",
                    launch_profile=launch_profile,
                    topology=topo_id,
                    supported_topologies=(topo_id,),
                    aliases=(topo_id,) if topo_id != entry_id else (),
                    description=f"Hosted Cloud Synth Swarms topology ({topo_id}).",
                    required_fields=("target", "profile", "message"),
                    optional_fields=("workers", "cap_usd", "model", "topology"),
                    defaults=MappingProxyType(
                        {
                            "target": "cloud",
                            "profile": launch_profile,
                            "topology": topo_id,
                            "cap_usd": 5.0,
                        }
                    ),
                    requires_auth=True,
                    auth_env="SYNTH_API_KEY",
                    developer="Synth",
                )
            )

    serialized = [entry.to_dict() for entry in entries]
    out: dict[str, Any] = {
        "count": len(serialized),
        "cloud_source": cloud_source,
        "algorithms": serialized,
        "groups": {
            "local_autoresearch": [e for e in serialized if e["family"] == "local_autoresearch"],
            "local_specialty": [e for e in serialized if e["family"] == "local_specialty"],
            "cloud_swarms": [e for e in serialized if e["family"] == "cloud_swarms"],
        },
        "default_local_profile": DEFAULT_LOCAL_PROFILE,
        "default_cloud_profile": "swarms-v2",
        "sandbox_backends": list(sandbox_backends),
        "cloud_topologies": families_payload.get("topologies", []),
        "families": families_payload.get("families", []),
        "routing": families_payload.get("routing", {}),
    }
    if cloud_error is not None:
        out["cloud_error"] = cloud_error
    return out


def list_run_outputs(obs: RunObservation) -> dict[str, Any]:
    """Return structured artifact metadata for `obs.outputs` without coalescing missing sizes."""
    items = [
        {
            "name": art.name,
            "path_or_id": art.path_or_id,
            "media_type": art.media_type,
            "size_bytes": art.size_bytes,
        }
        for art in obs.outputs
    ]
    return {
        "run_id": obs.summary.run_reference,
        "origin": obs.summary.origin.value,
        "availability": obs.outputs_availability.value,
        "count": len(items) if obs.outputs_availability is not FieldAvailability.UNAVAILABLE else None,
        "outputs": items,
    }


def _find_output_artifact(obs: RunObservation, output_name: str) -> OutputArtifact:
    clean = output_name.strip()
    if not clean:
        raise ValueError("output_name must be a non-empty string")
    for art in obs.outputs:
        if art.name == clean:
            return art
    for art in obs.outputs:
        if art.path_or_id and art.path_or_id == clean:
            return art
    available = [art.name for art in obs.outputs]
    raise ValueError(f"output {clean!r} not found for run {obs.summary.run_id}; available={available}")


def read_run_output_paginated(
    source: Any,
    obs: RunObservation,
    *,
    output_name: str,
    offset: int = 0,
    limit_chars: int = DEFAULT_OUTPUT_PAGE_CHARS,
) -> dict[str, Any]:
    """Read a bounded character-offset slice of a run output artifact."""
    if source is None:
        raise ValueError("run source is required to read output content")
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ValueError(f"offset must be an integer >= 0, got {offset!r}")
    if isinstance(limit_chars, bool) or not isinstance(limit_chars, int) or limit_chars < 1:
        raise ValueError(f"limit_chars must be an integer >= 1, got {limit_chars!r}")

    effective_limit = min(limit_chars, MAX_OUTPUT_PAGE_CHARS)
    artifact = _find_output_artifact(obs, output_name)
    needed_bytes = min(MAX_OUTPUT_READ_BYTES, max(65_536, (offset + effective_limit) * 4 + 4_096))
    read_bytes = (
        MAX_OUTPUT_READ_BYTES
        if artifact.size_bytes is None
        else min(MAX_OUTPUT_READ_BYTES, max(needed_bytes, artifact.size_bytes))
    )
    raw_text = source.read_output(artifact, max_bytes=read_bytes)
    if not isinstance(raw_text, str):
        raise TypeError(f"RunSource.read_output returned {type(raw_text).__name__}, expected str")

    total_chars = len(raw_text)
    if offset >= total_chars:
        content, truncated, next_offset = "", False, None
    else:
        end = min(total_chars, offset + effective_limit)
        content = raw_text[offset:end]
        truncated = end < total_chars
        next_offset = end if truncated else None

    return {
        "run_id": obs.summary.run_reference,
        "output_name": artifact.name,
        "path_or_id": artifact.path_or_id,
        "media_type": artifact.media_type,
        "size_bytes": artifact.size_bytes,
        "content": content,
        "offset": offset,
        "limit_chars": effective_limit,
        "total_chars": total_chars,
        "truncated": truncated,
        "next_offset": next_offset,
    }


def _collect_failure_diagnostics(
    obs: RunObservation, failure_nodes: Sequence[Any], *, limit: int
) -> list[dict[str, Any]]:
    failures: list[dict[str, Any]] = [
        {
            "source": "research_log",
            "entry_id": node.entry_id,
            "parent_id": node.parent_id,
            "kind": node.kind,
            "status": node.status,
            "title": node.title,
            "detail": node.summary or node.title,
            "worker_id": node.worker_id,
            "score": node.score,
            "wall_seconds": node.wall_seconds,
            "cost_usd": node.cost_usd,
        }
        for node in failure_nodes[-limit:]
    ]
    for worker in obs.workers:
        if worker.state in {
            WorkerLifecycleState.FAILED,
            WorkerLifecycleState.DISQUALIFIED,
            WorkerLifecycleState.REJECTED,
            WorkerLifecycleState.ERROR,
        }:
            failures.append(
                {
                    "source": "worker",
                    "worker_id": worker.worker_id,
                    "role": worker.role,
                    "status": worker.state.value,
                    "experiment_id": worker.experiment_id,
                    "detail": f"worker {worker.worker_id} {worker.state.value}",
                }
            )
    for ev in obs.events:
        if ev.severity == "error" or any(tok in ev.kind.strip().lower() for tok in _FAILURE_STATUS_TOKENS):
            failures.append(
                {
                    "source": "event",
                    "seq": ev.seq,
                    "kind": ev.kind,
                    "timestamp": ev.timestamp,
                    "detail": ev.summary,
                    "severity": ev.severity,
                }
            )
    if obs.failure_code or obs.failure_detail:
        failures.append({"source": "run", "code": obs.failure_code, "detail": obs.failure_detail})
    if obs.problem_records:
        for rec in obs.problem_records:
            failures.append(
                {
                    "source": rec.source or "problem",
                    "problem_id": rec.problem_id,
                    "task_id": rec.task_id,
                    "actor_id": rec.actor_id,
                    "stage": rec.stage,
                    "code": rec.code,
                    "error_code": rec.upstream_code or rec.code,
                    "upstream_code": rec.upstream_code,
                    "tool": rec.effect_kind,
                    "effect_kind": rec.effect_kind,
                    "cause": rec.cause,
                    "detail": rec.cause,
                    "upstream_detail": dict(rec.upstream_detail) if rec.upstream_detail else {},
                    "severity": rec.severity,
                    "in_doubt": rec.in_doubt,
                    "effect_certainty": rec.effect_certainty,
                    "state": rec.state,
                    "recovered": rec.state == "recovered",
                    "active": not rec.resolved,
                    "resolved": rec.resolved,
                    "evidence_ref": rec.evidence_ref,
                }
            )
    else:
        for prob in obs.problems:
            failures.append({"source": "problem", "detail": prob})
    for custody in obs.artifact_custody_failures:
        failures.append(
            {
                "source": "artifact_custody",
                "operation": custody.operation,
                "disposition": custody.disposition,
                "code": custody.code,
                "detail": custody.detail,
                "effect_certainty": custody.effect_certainty,
                "task_id": custody.task_id,
                "operation_id": custody.operation_id,
                "in_doubt": custody.in_doubt,
            }
        )
    return failures


def read_run_research_log(
    obs: RunObservation,
    *,
    limit: int = DEFAULT_RESEARCH_LOG_LIMIT,
    include_failures: bool = True,
) -> dict[str, Any]:
    """Return structured parent->child lineage, scores, deltas, hypotheses, and failure diagnostics."""
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError(f"limit must be an integer >= 1, got {limit!r}")
    bounded_limit = min(limit, MAX_RESEARCH_LOG_NODES)
    metric_name, minimize = _primary_metric_meta(obs)

    nodes = list(obs.research_log)
    by_id = {node.entry_id: node for node in nodes}
    children_map: dict[str, list[str]] = defaultdict(list)
    for node in nodes:
        if node.parent_id and node.parent_id in by_id:
            children_map[node.parent_id].append(node.entry_id)

    def _node_score_key(node: Any) -> float:
        assert node.score is not None
        return float(node.score)

    non_failure_scored = [n for n in nodes if n.score is not None and not _is_failure_node(n)]
    all_scored = non_failure_scored or [n for n in nodes if n.score is not None]
    champion_node = (
        min(all_scored, key=_node_score_key)
        if (all_scored and minimize)
        else (max(all_scored, key=_node_score_key) if all_scored else None)
    )
    champion_id = champion_node.entry_id if champion_node is not None else None

    def _lineage_path(entry_id: str) -> list[str]:
        path: list[str] = []
        seen: set[str] = set()
        cur: Optional[str] = entry_id
        while cur is not None and cur not in seen and cur in by_id:
            seen.add(cur)
            path.append(cur)
            cur = by_id[cur].parent_id
        path.reverse()
        return path

    failure_nodes = [n for n in nodes if _is_failure_node(n)]
    filtered_nodes = nodes if include_failures else [n for n in nodes if not _is_failure_node(n)]
    sliced_nodes = filtered_nodes[-bounded_limit:]

    entries: list[dict[str, Any]] = []
    lineage_edges: list[dict[str, str]] = []
    hypotheses: list[dict[str, Any]] = []

    for node in sliced_nodes:
        path = _lineage_path(node.entry_id)
        hyp_text = (
            node.summary.strip()
            if isinstance(node.summary, str) and node.summary.strip()
            else node.title.strip()
        )
        entries.append(
            {
                "entry_id": node.entry_id,
                "parent_id": node.parent_id,
                "children_ids": list(children_map.get(node.entry_id, ())),
                "depth": max(0, len(path) - 1),
                "lineage_path": path,
                "kind": node.kind,
                "title": node.title,
                "hypothesis": hyp_text,
                "summary": node.summary,
                "score": node.score,
                "delta": node.delta,
                "status": node.status,
                "worker_id": node.worker_id,
                "wall_seconds": node.wall_seconds,
                "cost_usd": node.cost_usd,
                "is_champion": champion_id is not None and node.entry_id == champion_id,
                "is_failure": _is_failure_node(node),
            }
        )
        if node.parent_id is not None:
            lineage_edges.append(
                {"parent_id": node.parent_id, "child_id": node.entry_id, "kind": node.kind}
            )
        if not _is_failure_node(node) and (
            node.kind.strip().lower() in _HYPOTHESIS_KINDS
            or (isinstance(node.summary, str) and bool(node.summary.strip()))
        ):
            hypotheses.append(
                {
                    "entry_id": node.entry_id,
                    "parent_id": node.parent_id,
                    "kind": node.kind,
                    "hypothesis": hyp_text,
                    "status": node.status,
                    "score": node.score,
                    "delta": node.delta,
                }
            )

    failures = _collect_failure_diagnostics(obs, failure_nodes, limit=bounded_limit) if include_failures else []
    score_series = [n.score for n in nodes if n.score is not None]
    seed_score = obs.seed_score if obs.seed_score is not None else (score_series[0] if score_series else None)
    best_score = (
        obs.dev_score
        if obs.dev_score is not None
        else (champion_node.score if champion_node is not None else None)
    )

    return {
        "run_id": obs.summary.run_id,
        "origin": obs.summary.origin.value,
        "algorithm": obs.summary.algorithm_id,
        "metric_name": metric_name,
        "direction": "minimize" if minimize else "maximize",
        "availability": obs.research_log_availability.value,
        "total_entries": len(nodes),
        "returned_entries": len(entries),
        "truncated": len(filtered_nodes) > len(sliced_nodes),
        "include_failures": include_failures,
        "filtered_failures_count": 0 if include_failures else len(failure_nodes),
        "champion_entry_id": champion_id,
        "seed_score": seed_score,
        "best_score": best_score,
        "entries": entries,
        "lineage_edges": lineage_edges,
        "hypotheses": hypotheses,
        "failures": failures,
        "failure_count": len(failures),
    }


def _aggregate_cache_hit_pct(obs: RunObservation) -> Optional[float]:
    usages = obs.budget.uncached_tokens_by_model
    if not usages:
        return None
    if len(usages) == 1:
        return compute_cache_hit_pct(usages[0])
    total_cached = 0
    total_denom = 0
    has_measured = False
    for u in usages:
        if u.cached_tokens is None:
            continue
        if u.uncached_tokens is not None:
            denom = u.cached_tokens + u.uncached_tokens
            if denom > 0:
                total_cached += u.cached_tokens
                total_denom += denom
                has_measured = True
        elif u.total_tokens is not None and u.total_tokens > 0:
            total_cached += u.cached_tokens
            total_denom += u.total_tokens
            has_measured = True
    return round((total_cached / total_denom) * 100.0, 1) if (has_measured and total_denom > 0) else None


def _aggregate_median_tps(obs: RunObservation) -> Optional[float]:
    vals = [
        float(u.median_tps)
        for u in obs.budget.uncached_tokens_by_model
        if u.median_tps is not None and math.isfinite(float(u.median_tps))
    ]
    if not vals:
        return None
    return round(vals[0], 1) if len(vals) == 1 else round(statistics.median(vals), 1)


def _resolve_tokens_total(obs: RunObservation) -> Optional[int]:
    if obs.budget.tokens_total is not None:
        return obs.budget.tokens_total
    model_totals = [u.total_tokens for u in obs.budget.uncached_tokens_by_model if u.total_tokens is not None]
    return sum(model_totals) if model_totals else None


def _build_comparison_row(obs: RunObservation) -> RunComparisonRow:
    proj = project_run(obs, now_epoch_s=time.time())
    primary = proj.primary_objective
    minimize = primary.minimize
    score_series = list(primary.accepted_values) if primary.accepted_values else list(primary.settled_values)
    seed_score = primary.baseline
    best_score = primary.best

    gain = (
        round((seed_score - best_score) if minimize else (best_score - seed_score), 6)
        if (best_score is not None and seed_score is not None)
        else None
    )
    spent_usd = proj.spend.amount_usd
    duration_seconds = proj.clock.wall_seconds
    gain_per_usd = (
        round(gain / spent_usd, 4)
        if gain is not None and spent_usd is not None and spent_usd > 0.0
        else None
    )
    gain_per_minute = (
        round(gain / (duration_seconds / 60.0), 4)
        if gain is not None and duration_seconds is not None and duration_seconds > 0.0
        else None
    )
    models_list = [u.model.strip() for u in obs.budget.uncached_tokens_by_model if u.model.strip()]
    if not models_list and obs.summary.label.strip():
        models_list = [obs.summary.label.strip()]

    return RunComparisonRow(
        run_id=obs.summary.run_id,
        origin=obs.summary.origin.value,
        algorithm=obs.summary.algorithm_id,
        optimizer_type=obs.summary.optimizer_type.value,
        state=obs.summary.state.value,
        models=tuple(dict.fromkeys(models_list)),
        seed_score=seed_score,
        best_score=best_score,
        gain=gain,
        confidence_vs_noise=compute_marginal_confidence(score_series, minimize=minimize),
        spent_usd=spent_usd,
        tokens_total=proj.tokens_total,
        cache_hit_pct=_aggregate_cache_hit_pct(obs),
        median_tps=_aggregate_median_tps(obs),
        duration_seconds=duration_seconds,
        gain_per_usd=gain_per_usd,
        gain_per_minute=gain_per_minute,
    )


def compare_run_observations(observations: Sequence[RunObservation]) -> dict[str, Any]:
    """Build a structured comparison table across 2-6 local/specialty/Cloud Swarms runs."""
    count = len(observations)
    if count < MIN_COMPARE_RUNS or count > MAX_COMPARE_RUNS:
        raise ValueError(
            f"compare_run_observations requires {MIN_COMPARE_RUNS} to {MAX_COMPARE_RUNS} runs, got {count}"
        )

    rows = [_build_comparison_row(obs) for obs in observations]
    scored_rows = [r for r in rows if r.best_score is not None]
    gained_rows = [r for r in rows if r.gain is not None]
    eff_rows = [r for r in rows if r.gain_per_usd is not None]
    cost_rows = [r for r in rows if r.spent_usd is not None]

    def _req_float(val: Optional[float]) -> float:
        assert val is not None
        return val

    directions = {_primary_metric_meta(obs)[1] for obs in observations}
    if len(directions) == 1 and scored_rows:
        only_min = next(iter(directions))
        best_score_run_id = (
            min(scored_rows, key=lambda r: _req_float(r.best_score)).run_id
            if only_min
            else max(scored_rows, key=lambda r: _req_float(r.best_score)).run_id
        )
    else:
        best_score_run_id = None

    return {
        "count": len(rows),
        "runs": [r.to_dict() for r in rows],
        "origins_present": sorted({r.origin for r in rows}),
        "algorithms_present": sorted({r.algorithm for r in rows}),
        "leaders": {
            "best_score_run_id": best_score_run_id,
            "highest_gain_run_id": (
                max(gained_rows, key=lambda r: _req_float(r.gain)).run_id if gained_rows else None
            ),
            "best_efficiency_run_id": (
                max(eff_rows, key=lambda r: _req_float(r.gain_per_usd)).run_id if eff_rows else None
            ),
            "lowest_cost_run_id": (
                min(cost_rows, key=lambda r: _req_float(r.spent_usd)).run_id if cost_rows else None
            ),
        },
    }
