"""Unified Stack A + Stack B visual projection directly over `RunObservation`.

Computes 4-tier (`core`, `algo`, `target`, `joint`) Canvas v1 bundles, `SeriesPlot` /
`Scatter` charts (frontier/request/score/cost/latency), and resolved
`synth.visual-profile.v1` manifests directly from `RunObservation` with zero disk I/O.

Shared identically across all 5 Hillclimb observation surfaces:
1. Live local UDS `hillclimb-daemon` runs (`tui/app.py`)
2. Completed/detached snapshots (`tui/app.py`)
3. `swarms_server` runs (`tui/app.py`)
4. Cloud Swarms runs (`tui/app.py` / `tui_synth_v1.py`)
5. Standalone native Rex split panes (`tui/panels.py`)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

from rich.text import Text

from .canvas_renderer import render_canvas_bundle
from .canvas_spec import plot as _plot, table as _table
from .domain.run_projection import RunProjection, project_run
from .lenses import project as project_lenses
from .lenses.panels import lens_panels as build_lens_panels
from .tui_model import FieldAvailability, RunLifecycleState, RunObservation
from .visual_profile import (
    ContainerCapabilities,
    ContainerHarborSelector,
    DeckTier,
    FieldAvailabilityInfo,
    ScopePatch,
    ScopeSelector,
    VisualProfileManifest,
    normalize_algorithm_id,
    normalize_dataset_id,
    resolve_visual_profile_manifest,
)
from .visuals import _algorithm_panel, _optimizer_tables

__all__ = [
    "ObservationVisualBundle",
    "availability_map_from_observation",
    "project_observation_visuals",
    "render_observation_canvas_lines",
    "render_observation_lenses_panel",
    "resolve_observation_visual_profile",
    "selector_from_observation",
]

_SEALED_KEYS = ("heldout", "heldout_scores", "heldout_metrics", "final_scores")
_COMPUTE_PROVIDERS = frozenset({"local", "docker", "modal", "boat", "daytona", "rhodes"})
_CONTAINER_SUBTYPES = frozenset({"harbor", "container", "direct_sandbox", "native"})


@dataclass(frozen=True, slots=True)
class ObservationVisualBundle:
    """In-memory Canvas v1 spec + 4-tier documents + `synth.visual-profile.v1` manifest."""

    manifest: VisualProfileManifest
    projection: RunProjection
    documents: Mapping[str, Mapping[str, Any]]
    spec: Mapping[str, Any]
    active_tiers: tuple[DeckTier, ...]


def _finite(val: object) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _canonical_lens_algorithm(algorithm_id: str) -> str:
    norm = normalize_algorithm_id(algorithm_id)
    if norm == "gelo":
        return "go-ex"
    if norm == "ar-swarm":
        return "autoresearch-swarms"
    if norm == "ar-single":
        return "autoresearch"
    return norm or algorithm_id.strip().lower()


def _infer_dataset(obs: RunObservation, explicit: str | None) -> str | None:
    if explicit:
        return normalize_dataset_id(explicit)
    raw_target = obs.raw_visuals.get("target")
    if isinstance(raw_target, Mapping) and raw_target.get("target_id"):
        return normalize_dataset_id(str(raw_target["target_id"]))
    labels = dict(obs.task_labels)
    for key in ("dataset", "target", "target_id", "benchmark", "environment"):
        if labels.get(key):
            return normalize_dataset_id(labels[key])
    for key in ("dataset", "target_id", "environment"):
        val = obs.raw_status.get(key)
        if isinstance(val, str) and val.strip():
            return normalize_dataset_id(val)
    meta = obs.raw_status.get("metadata")
    if isinstance(meta, Mapping):
        for key in ("dataset", "target_id", "environment"):
            val = meta.get(key)
            if isinstance(val, str) and val.strip():
                return normalize_dataset_id(val)
    return None


def _infer_container_harbor(
    obs: RunObservation,
    explicit: ContainerHarborSelector | Mapping[str, Any] | None,
) -> ContainerHarborSelector | None:
    if isinstance(explicit, ContainerHarborSelector):
        return explicit
    if isinstance(explicit, Mapping) and explicit:
        return ContainerHarborSelector.from_mapping(explicit)
    raw_ch = obs.raw_status.get("container_harbor")
    if isinstance(raw_ch, Mapping) and raw_ch:
        return ContainerHarborSelector.from_mapping(raw_ch)

    labels = dict(obs.task_labels)
    subtype = str(labels.get("container_subtype") or obs.raw_status.get("container_subtype") or "").strip().lower()
    if not subtype and (
        "harbor" in str(obs.raw_status.get("harness") or "").lower()
        or "harbor" in str(labels.get("harness") or "").lower()
        or any(
            "harbor" in str(sb.provider).lower() or "harbor" in str(sb.image or "").lower()
            for sb in obs.sandboxes
        )
    ):
        subtype = "harbor"
    elif not subtype and obs.direct_sandboxes is not None:
        subtype = "direct_sandbox"

    provider_raw = str(
        obs.raw_status.get("compute_provider")
        or obs.raw_status.get("sandbox_backend")
        or (obs.sandboxes[0].provider if obs.sandboxes else "")
    ).strip().lower()
    provider = provider_raw if provider_raw in _COMPUTE_PROVIDERS else None
    harness = str(labels.get("harness") or obs.raw_status.get("harness") or "").strip() or None
    target_id = _infer_dataset(obs, None)
    if subtype not in _CONTAINER_SUBTYPES:
        subtype = ""
    if not subtype and not provider and not harness:
        return None
    has_frames = any(ev.kind == "target.visual" for ev in obs.events) or isinstance(
        obs.raw_visuals.get("target"), Mapping
    )
    return ContainerHarborSelector(
        container_subtype=subtype or None,
        compute_provider=provider,
        capabilities=ContainerCapabilities(
            live_frames=has_frames,
            checkpoints=bool(obs.best_public_checkpoint is not None),
            sealed_verifier=True,
            progress_families=True,
        ),
        target_id=target_id,
        harness=harness,
    )


def selector_from_observation(
    obs: RunObservation,
    *,
    dataset: str | None = None,
    container_harbor: ContainerHarborSelector | Mapping[str, Any] | None = None,
    session_id: str | None = None,
) -> ScopeSelector:
    """Derive a canonical `ScopeSelector` from a `RunObservation`."""
    return ScopeSelector(
        algorithm=normalize_algorithm_id(obs.summary.algorithm_id),
        dataset=_infer_dataset(obs, dataset),
        container_harbor=_infer_container_harbor(obs, container_harbor),
        run_id=obs.summary.run_id or None,
        session_id=session_id,
    )


def availability_map_from_observation(obs: RunObservation) -> dict[str, FieldAvailabilityInfo]:
    """Compute truthful `AvailabilityState` per `FieldRef` without turning missing values into 0."""
    proj = project_run(obs)
    out: dict[str, FieldAvailabilityInfo] = {
        "core.state": FieldAvailabilityInfo("known"),
    }
    if proj.primary_objective.best is not None:
        out["objectives.reward.best"] = FieldAvailabilityInfo("known")
    else:
        out["objectives.reward.best"] = FieldAvailabilityInfo("unavailable", "no_measurements")

    if obs.workers_availability is FieldAvailability.AVAILABLE:
        out["workers.active_count"] = FieldAvailabilityInfo("known")
    elif obs.workers_availability is FieldAvailability.STALE:
        out["workers.active_count"] = FieldAvailabilityInfo("stale", "relay_cached")
    else:
        out["workers.active_count"] = FieldAvailabilityInfo("unavailable", "workers_unreported")

    if proj.spend.amount_usd is not None:
        out["governance.limits.spend_usd"] = FieldAvailabilityInfo("known", unit="usd")
        out["core.charge.settled_micros"] = FieldAvailabilityInfo("known", unit="micro_usd")
    else:
        out["governance.limits.spend_usd"] = FieldAvailabilityInfo("unavailable", "spend_unreported", unit="usd")
        out["core.charge.settled_micros"] = FieldAvailabilityInfo("unavailable", "spend_unreported", unit="micro_usd")

    if proj.clock.wall_seconds is not None:
        out["governance.limits.wall_time_seconds"] = FieldAvailabilityInfo("known", unit="seconds")
    else:
        out["governance.limits.wall_time_seconds"] = FieldAvailabilityInfo("unavailable", "clock_unreported", unit="seconds")

    if obs.cached_snapshot:
        for key in ("objectives.reward.best", "workers.active_count"):
            if out[key].availability == "known":
                out[key] = FieldAvailabilityInfo("stale", "relay_cached", unit=out[key].unit)
    return out


def resolve_observation_visual_profile(
    obs: RunObservation,
    *,
    patches: Sequence[ScopePatch] = (),
    dataset: str | None = None,
    container_harbor: ContainerHarborSelector | Mapping[str, Any] | None = None,
    session_id: str | None = None,
    revision: int = 1,
) -> VisualProfileManifest:
    """Resolve the canonical `synth.visual-profile.v1` manifest for `obs`."""
    selector = selector_from_observation(
        obs,
        dataset=dataset,
        container_harbor=container_harbor,
        session_id=session_id,
    )
    avail = availability_map_from_observation(obs)
    return resolve_visual_profile_manifest(
        selector,
        patches=patches,
        availability_map=avail,
        revision=revision,
    )


def _scrub_algo_doc(algo_raw: Mapping[str, Any], state: RunLifecycleState) -> dict[str, Any]:
    algo = dict(algo_raw)
    if state is not RunLifecycleState.COMPLETED:
        for key in _SEALED_KEYS:
            algo.pop(key, None)
    return algo


def _extract_series_and_scatter(
    obs: RunObservation,
    proj: RunProjection,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Build frontier/request, score, cost, and tradeoff series purely from `RunObservation`."""
    minimize = proj.primary_objective.minimize
    score_series: list[dict[str, Any]] = []
    frontier_series: list[dict[str, Any]] = []

    raw_values = list(proj.primary_objective.settled_values or proj.primary_objective.accepted_values)
    best_so_far: float | None = None
    for idx, val in enumerate(raw_values, start=1):
        if best_so_far is None:
            best_so_far = val
        else:
            best_so_far = min(best_so_far, val) if minimize else max(best_so_far, val)
        score_series.append({"request": idx, "score": round(val, 6)})
        frontier_series.append({"request": idx, "frontier": round(best_so_far, 6), "score": round(val, 6)})

    core_raw = obs.raw_visuals.get("core") if isinstance(obs.raw_visuals.get("core"), Mapping) else {}
    raw_cost_series = core_raw.get("cost_series") if isinstance(core_raw, Mapping) else None
    cost_series: list[dict[str, Any]] = []
    if isinstance(raw_cost_series, list) and raw_cost_series:
        for idx, pt in enumerate(raw_cost_series, start=1):
            if isinstance(pt, Mapping) and _finite(pt.get("spent_usd")) is not None:
                cost_series.append({"step": pt.get("step", idx), "spent_usd": float(pt["spent_usd"])})
    elif proj.spend.amount_usd is not None:
        if score_series:
            n = len(score_series)
            for idx in range(1, n + 1):
                cost_series.append({"step": idx, "spent_usd": round(proj.spend.amount_usd * (idx / n), 6)})
        else:
            cost_series.append({"step": max(1, obs.event_seq), "spent_usd": round(proj.spend.amount_usd, 6)})

    tradeoff_points: list[dict[str, Any]] = []
    for idx, pt in enumerate(score_series):
        if idx < len(cost_series):
            tradeoff_points.append({
                "cost_usd": cost_series[idx]["spent_usd"],
                "score": pt["score"],
                "label": f"r{pt['request']}",
            })

    return frontier_series, score_series, cost_series, tradeoff_points


def _build_enriched_algo(
    obs: RunObservation,
    algo_name: str,
    raw_algo: Mapping[str, Any],
) -> dict[str, Any]:
    algo = _scrub_algo_doc(raw_algo, obs.summary.state)
    if algo_name in ("autoresearch", "autoresearch-swarms"):
        algo.setdefault("phase", obs.ar_phase.name.lower() if obs.ar_phase else obs.summary.display_state)
        algo.setdefault("step", obs.event_seq)
        algo.setdefault("incumbent_reward", obs.dev_score)
        algo.setdefault("experiments_completed", len(obs.research_log))
        if algo_name == "autoresearch-swarms" and not algo.get("active_workers") and obs.workers:
            algo["active_workers"] = [
                {
                    "worker_id": w.worker_id,
                    "role": w.role,
                    "family": w.family,
                    "experiment_id": w.experiment_id or "—",
                    "aborted": w.state.value in {"failed", "cancelled"},
                }
                for w in obs.workers
            ]
    return algo


def _build_candidates_doc(obs: RunObservation) -> dict[str, Any]:
    raw_cand = obs.raw_visuals.get("candidates")
    if isinstance(raw_cand, Mapping) and isinstance(raw_cand.get("rows"), list) and raw_cand["rows"]:
        return dict(raw_cand)
    rows = [
        {"candidate_id": node.entry_id, "score": node.score, "status": node.status}
        for node in obs.research_log
        if node.score is not None
    ]
    return {"rows": rows}


def _build_edits_doc(obs: RunObservation) -> dict[str, Any]:
    raw_edits = obs.raw_visuals.get("edits")
    if isinstance(raw_edits, Mapping) and isinstance(raw_edits.get("queue"), list):
        return dict(raw_edits)
    queue = [
        {"op_id": rec.op_id, "label": rec.command, "status": rec.status}
        for rec in obs.inbox
    ]
    return {"queue": queue}


def project_observation_visuals(
    obs: RunObservation,
    *,
    now_epoch_s: float | None = None,
    dataset: str | None = None,
    container_harbor: ContainerHarborSelector | Mapping[str, Any] | None = None,
    patches: Sequence[ScopePatch] = (),
    session_id: str | None = None,
    tiers: Sequence[DeckTier] = ("core", "algo", "target", "joint"),
    include_core_metrics: bool = True,
) -> ObservationVisualBundle:
    """Project `obs` into a validated Canvas v1 spec + 4-tier docs + `VisualProfileManifest`."""
    proj = project_run(obs, now_epoch_s=now_epoch_s)
    manifest = resolve_observation_visual_profile(
        obs,
        patches=patches,
        dataset=dataset,
        container_harbor=container_harbor,
        session_id=session_id,
    )
    algo_name = _canonical_lens_algorithm(obs.summary.algorithm_id)
    frontier_series, score_series, cost_series, tradeoff_points = _extract_series_and_scatter(obs, proj)

    raw_algo = obs.raw_visuals.get("algo") if isinstance(obs.raw_visuals.get("algo"), Mapping) else {}
    algo_doc = _build_enriched_algo(obs, algo_name, raw_algo)
    candidates_doc = _build_candidates_doc(obs)
    edits_doc = _build_edits_doc(obs)

    heldout_val = obs.heldout_score if obs.summary.state is RunLifecycleState.COMPLETED else None
    core_doc: dict[str, Any] = {
        "algorithm": algo_name,
        "run_id": obs.summary.run_id,
        "state": obs.summary.display_state,
        "visual_profile": manifest.to_dict(),
        "summary_metrics": {
            "dev": proj.primary_objective.best,
            "heldout": heldout_val,
            "spent_usd": proj.spend.amount_usd,
            "reserved_usd": obs.budget.reserved_usd,
            "in_doubt_usd": obs.budget.in_doubt_usd,
            "cap_usd": proj.spend.cap_usd,
            "rollouts_completed": obs.rollouts_completed,
            "rollouts_per_second": obs.rollouts_per_second,
            "active_rollouts": obs.active_rollouts,
            "cache_hits": obs.cache_hits,
        },
        "frontier_series": frontier_series,
        "score_series": score_series,
        "cost_series": cost_series,
        "tradeoff_points": tradeoff_points,
        "candidates": candidates_doc,
        "edits": edits_doc,
    }

    lens_input: dict[str, Any] = {"core": core_doc, "algo": algo_doc}
    raw_target = obs.raw_visuals.get("target")
    if isinstance(raw_target, Mapping):
        lens_input["target"] = dict(raw_target)
    decks = project_lenses(lens_input, algo_name)
    lens_panel_specs = build_lens_panels(decks) if decks else []

    documents: dict[str, dict[str, Any]] = {
        "core": core_doc,
        "algo": algo_doc,
        "candidates": candidates_doc,
        "edits": edits_doc,
    }
    for deck_name, deck_doc in decks.items():
        documents[deck_name] = deck_doc

    allowed_tiers = set(tiers)
    hidden_decks = set(manifest.full.hidden_decks)
    superseded_decks: set[str] = set()
    for deck_spec in manifest.full.decks:
        if deck_spec.tier == "joint" and "joint" in decks and decks["joint"].get("summary"):
            superseded_decks.update(deck_spec.supersedes_decks)

    panels: list[dict[str, Any]] = []
    active_tiers: list[DeckTier] = []

    if "core" in allowed_tiers and "core_deck" not in hidden_decks:
        active_tiers.append("core")
        reward_label = manifest.full.labels.get("objectives.reward.best", "Dev / Best")
        if include_core_metrics:
            panels.append({
                "kind": "metrics",
                "title": "Campaign",
                "from": {
                    "source": {"input": "core", "path": "summary_metrics"},
                    "items": [
                        {"label": reward_label, "value": "dev"},
                        {"label": "Held out", "value": "heldout"},
                        {"label": "Spent USD", "value": "spent_usd"},
                        {"label": "Cap USD", "value": "cap_usd"},
                        {"label": "Rollouts", "value": "rollouts_completed"},
                    ],
                },
            })
        if frontier_series:
            panels.append({
                "kind": "series",
                "title": f"{reward_label} frontier",
                "from": {"source": {"input": "core", "path": "frontier_series"}, "x": "request", "y": "frontier"},
            })
        if cost_series:
            panels.append({
                "kind": "series",
                "title": "Cost",
                "from": {"source": {"input": "core", "path": "cost_series"}, "x": "step", "y": "spent_usd"},
            })
        if len(tradeoff_points) >= 2:
            panels.append(
                _plot(
                    "scatter",
                    "Reward vs cost",
                    "core",
                    "tradeoff_points",
                    x="cost_usd",
                    y="score",
                    label="label",
                )
            )

    if "algo" in allowed_tiers and algo_doc:
        primary_panel = _algorithm_panel(algo_name)
        algo_doc.setdefault(primary_panel["from"]["source"]["path"], [])
        opt_panels = _optimizer_tables(algo_name, algo_doc)
        has_primary_rows = bool(algo_doc.get(primary_panel["from"]["source"]["path"]))
        if has_primary_rows or opt_panels:
            active_tiers.append("algo")
            if has_primary_rows:
                panels.append(dict(primary_panel))
            panels.extend(opt_panels)

    if "target" in allowed_tiers and "target" in decks:
        target_id = str(decks["target"].get("target_id") or "")
        target_deck_id = f"target_{target_id}"
        if target_deck_id not in hidden_decks and target_deck_id not in superseded_decks:
            active_tiers.append("target")
            panels.append(
                _table(
                    f"Target · {target_id}",
                    "target",
                    "summary",
                    [("Policy", "policy"), ("Metric", "metric"), ("Value", "value")],
                )
            )
            panels.extend(p for p in lens_panel_specs if p["from"]["source"]["input"] == "target")

    if "joint" in allowed_tiers and "joint" in decks:
        lens_id = str(decks["joint"].get("lens") or "")
        active_tiers.append("joint")
        panels.append(
            _table(
                f"Joint · {lens_id}",
                "joint",
                "summary",
                [("Policy", "policy"), ("Metric", "metric"), ("Value", "value")],
            )
        )
        panels.extend(p for p in lens_panel_specs if p["from"]["source"]["input"] == "joint")

    used_inputs = {p["from"]["source"]["input"] for p in panels} or {"core"}
    spec: dict[str, Any] = {
        "version": 1,
        "title": manifest.full.title,
        "layout": {"columns": 2, "minColumnWidth": 36},
        "inputs": {name: {"path": f"{name}.json"} for name in sorted(used_inputs)},
        "panels": panels,
        "visual_profile": manifest.to_dict(),
    }
    return ObservationVisualBundle(
        manifest=manifest,
        projection=proj,
        documents=documents,
        spec=spec,
        active_tiers=tuple(active_tiers),
    )


def render_observation_canvas_lines(
    obs: RunObservation,
    *,
    width: int = 100,
    tiers: Sequence[DeckTier] = ("core", "algo", "target", "joint"),
    include_core_metrics: bool = True,
    dataset: str | None = None,
    container_harbor: ContainerHarborSelector | Mapping[str, Any] | None = None,
    patches: Sequence[ScopePatch] = (),
    session_id: str | None = None,
    now_epoch_s: float | None = None,
) -> list[Text]:
    """Render `Canvas` charts + 4-tier lenses directly from `obs` with zero I/O."""
    bundle = project_observation_visuals(
        obs,
        now_epoch_s=now_epoch_s,
        dataset=dataset,
        container_harbor=container_harbor,
        patches=patches,
        session_id=session_id,
        tiers=tiers,
        include_core_metrics=include_core_metrics,
    )
    if not bundle.spec.get("panels"):
        return []
    return render_canvas_bundle(bundle.spec, bundle.documents, width=width)


def render_observation_lenses_panel(
    obs: RunObservation,
    *,
    width: int = 100,
    dataset: str | None = None,
    container_harbor: ContainerHarborSelector | Mapping[str, Any] | None = None,
    patches: Sequence[ScopePatch] = (),
    session_id: str | None = None,
    now_epoch_s: float | None = None,
) -> list[Text]:
    """Standalone Rex & embedded TUI panel rendering 4-tier lenses + Canvas charts from `obs`."""
    bundle = project_observation_visuals(
        obs,
        now_epoch_s=now_epoch_s,
        dataset=dataset,
        container_harbor=container_harbor,
        patches=patches,
        session_id=session_id,
    )
    header = Text("Visual Profile  ", style="bold cyan")
    header.append(bundle.manifest.profile_id, style="bold white")
    header.append(f"  [{bundle.manifest.scope}]", style="dim")
    header.append(f"  tiers={','.join(bundle.active_tiers) or 'core'}", style="dim")
    lines = [header]
    if bundle.spec.get("panels"):
        lines.append(Text(""))
        lines.extend(render_canvas_bundle(bundle.spec, bundle.documents, width=width))
    else:
        lines.append(Text("  No chart or lens telemetry reported yet.", style="dim"))
    return lines
