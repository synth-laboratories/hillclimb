"""Controller provenance, research-log helpers, and summary doc serialization."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .controller_target import sha256_file
from .ledger import sandbox_usage_count, sandbox_usage_unmeasured
from .research_log import ArtifactRef, Measurement, ResearchLogTree
from .topologies.lane_diversity import AR_SEMANTICS_V1

__all__ = [
    "append_actor_research_entries",
    "build_autoresearch_summary_doc",
    "build_checkpoint_snapshot",
    "build_controller_provenance",
    "record_slot_model_usage",
    "resolve_run_accounting",
    "restore_checkpoint_state",
    "sandbox_provider_uses_sandbox",
]

_NON_METERED_SANDBOX_PROVIDERS = frozenset({"", "local", "loopback", "none", "docker"})
_NON_SANDBOX_TARGET_KINDS = frozenset({"callback", "workspace", "container"})


def _normalize_sandbox_provider_name(provider: object) -> str:
    if not isinstance(provider, str):
        return ""
    head = provider.strip().lower()
    for sep in ("(", ":"):
        if sep in head:
            head = head.split(sep, 1)[0].strip()
    return head.split(None, 1)[0] if head else ""


def sandbox_provider_uses_sandbox(
    provider: object,
    *,
    loopback: bool = False,
    target_kind: str | None = None,
) -> bool:
    """Return True when execution runs inside a metered external sandbox backend.

    Local/loopback targets and zero-rate local Docker (`docker`) are not metered
    remote sandboxes; paid cloud sandboxes (`modal`, `daytona`, `e2b`, `boat`) and
    any unrecognized remote sandbox provider return True (fail-closed).
    """
    if loopback:
        return False
    if target_kind is not None and str(target_kind).strip().lower() in _NON_SANDBOX_TARGET_KINDS:
        return False
    return _normalize_sandbox_provider_name(provider) not in _NON_METERED_SANDBOX_PROVIDERS


def resolve_run_accounting(
    *,
    stop_reason: str,
    in_doubt_count: int,
    champion_score: float | None,
    llm_spend_total: float | None,
    compute_spend_total: float | None,
    uses_sandbox: bool = False,
    spend_unknown: bool = False,
) -> tuple[str, float | None]:
    """Resolve terminal run status and optional combined spend without coercing ``None`` to zero."""
    if spend_unknown or llm_spend_total is None or (uses_sandbox and compute_spend_total is None):
        combined_spend: float | None = None
    else:
        combined_spend = round(llm_spend_total + (compute_spend_total or 0.0), 6)
    if stop_reason == "baseline_failed":
        final_status = "failed"
    elif stop_reason == "cancelled":
        final_status = "cancelled"
    elif in_doubt_count > 0 and champion_score is None:
        final_status = "in_doubt"
    else:
        final_status = "completed"
    return final_status, combined_spend


def build_controller_provenance(
    *,
    scheduler: Any,
    decision_trace: tuple[dict[str, object], ...] | list[dict[str, object]],
    runtime_file: Path,
    schedule_file: Path,
    ar_semantics_version: str | None = None,
) -> dict[str, Any]:
    """Build runtime attestation linking executed controller modules to SHA-256 digests."""
    doc: dict[str, Any] = {
        "scheduler_policy_name": getattr(scheduler, "policy_name", type(scheduler).__name__),
        "scheduler_api_version": getattr(scheduler, "api_version", "unknown"),
        "runtime_sha256": sha256_file(runtime_file) if runtime_file.is_file() else None,
        "verification_schedule_sha256": sha256_file(schedule_file) if schedule_file.is_file() else None,
        "decision_count": len(decision_trace),
        "decisions": list(decision_trace),
    }
    if ar_semantics_version is not None:
        doc["ar_semantics_version"] = ar_semantics_version
    return doc


def build_checkpoint_snapshot(
    *,
    next_step: int,
    seed_score: float | None,
    champion_map: Mapping[str, str],
    champion_id: str,
    champion_score: float | None,
    val_scores: Mapping[str, float],
    llm_spend_total: float | None,
    compute_spend_total: float | None,
    total_tokens: int,
    metric_calls: int,
    actors_done: int,
    attempt_counter: int,
    observed_verification_seconds: float,
    baseline_invalid: bool,
    spend_unknown: bool = False,
    sandbox_spend_unknown: bool = False,
) -> dict[str, Any]:
    """Build deterministic durable checkpoint state for restart recovery."""
    sb_unknown = bool(sandbox_spend_unknown)
    any_unknown = bool(spend_unknown) or sb_unknown
    return {
        "next_step": int(next_step),
        "seed_score": seed_score,
        "champion_map": dict(champion_map),
        "champion_id": champion_id,
        "champion_score": champion_score,
        "val_scores": dict(val_scores),
        "llm_spend_total": llm_spend_total,
        "compute_spend_total": None if sb_unknown else compute_spend_total,
        "spend_unknown": any_unknown,
        "sandbox_spend_unknown": sb_unknown,
        "total_tokens": int(total_tokens),
        "metric_calls": int(metric_calls),
        "actors_done": int(actors_done),
        "attempt_counter": int(attempt_counter),
        "observed_verification_seconds": float(observed_verification_seconds),
        "baseline_invalid": bool(baseline_invalid),
    }


def record_slot_model_usage(
    model_usage: dict[str, dict[str, Any]],
    *,
    model: str,
    input_tokens: int,
    cached_tokens: int,
    output_tokens: int,
    llm_cost_usd: float | None,
    wall_seconds: float,
) -> None:
    """Accumulate per-model token, cost, and wall-time counters."""
    mu = model_usage.setdefault(
        model,
        {
            "model": model,
            "calls": 0,
            "input_tokens": 0,
            "cached_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "cost_usd": None,
            "wall_seconds": 0.0,
        },
    )
    mu["calls"] += 1
    mu["input_tokens"] += input_tokens
    mu["cached_tokens"] += cached_tokens
    mu["output_tokens"] += output_tokens
    mu["total_tokens"] += input_tokens + output_tokens
    if llm_cost_usd is not None:
        mu["cost_usd"] = round((mu["cost_usd"] or 0.0) + float(llm_cost_usd), 6)
    mu["wall_seconds"] += wall_seconds


def restore_checkpoint_state(
    checkpoint_state: Mapping[str, Any],
    *,
    seed_map: Mapping[str, str],
    seed_policy_id: str,
) -> tuple[Any, ...]:
    """Restore runtime counters and champion state from a durable checkpoint snapshot."""
    sandbox_spend_unknown = bool(checkpoint_state.get("sandbox_spend_unknown", False))
    spend_unknown = bool(checkpoint_state.get("spend_unknown", False)) or sandbox_spend_unknown
    compute_spend_total = None if sandbox_spend_unknown else checkpoint_state.get("compute_spend_total")
    return (
        checkpoint_state.get("seed_score"),
        float(checkpoint_state.get("observed_verification_seconds", 0.0)),
        int(checkpoint_state.get("attempt_counter", 0)),
        bool(checkpoint_state.get("baseline_invalid", False)),
        {str(k): str(v) for k, v in (checkpoint_state.get("champion_map") or seed_map).items()},
        str(checkpoint_state.get("champion_id") or seed_policy_id),
        checkpoint_state.get("champion_score"),
        {str(k): float(v) for k, v in (checkpoint_state.get("val_scores") or {}).items()},
        checkpoint_state.get("llm_spend_total"),
        compute_spend_total,
        int(checkpoint_state.get("total_tokens", 0)),
        int(checkpoint_state.get("actors_done", 0)),
        int(checkpoint_state.get("metric_calls", 1)),
        max(1, int(checkpoint_state.get("next_step", 1))),
        spend_unknown,
        sandbox_spend_unknown,
    )


def append_actor_research_entries(
    *,
    rlog: ResearchLogTree,
    step_log_entry_id: str,
    step: int,
    slot: Any,
    cand_id: str,
    res: Any,
    promoted: bool,
    prior_champ_score: float | None,
    fork_parent_entry: str | None,
    step_session_best: dict[str, tuple[float, str]],
) -> None:
    """Append actor evaluation and optional promotion entries to the research log tree."""
    verdict_str = "KEEP" if promoted else ("FAIL" if res.status.value != "ok" else "DISCARD")
    delta_val = (
        (res.score - prior_champ_score)
        if (res.score is not None and prior_champ_score is not None)
        else None
    )
    actor_cat = (
        "fork"
        if slot.fork_session_id
        else ("failure" if res.status.value != "ok" else "actor")
    )
    actor_log_entry = rlog.append(
        actor_cat,
        f"role={slot.role}" + (" (warm-resumed)" if slot.fork_session_id else ""),
        parent_id=step_log_entry_id,
        text="; ".join(res.diagnostics[:2]) if res.diagnostics else "",
        author=slot.tag,
        authority="harness_sealed",
        role=slot.role,
        model=slot.model,
        step=step,
        score=res.score,
        delta=delta_val,
        verdict=verdict_str,
        forked_from_entry=fork_parent_entry,
        measurement=Measurement(
            metric_name="score",
            normalized_0_100=res.score,
            split="sealed",
            delta_vs_incumbent=delta_val,
        ),
        artifact_ref=ArtifactRef(sha256=cand_id),
        meta={"split": "sealed", "status": res.status.value, "wall_seconds": round(res.wall_seconds, 2)},
    )
    raw_sid = res.metadata.get("codex_session_id")
    if isinstance(raw_sid, str) and raw_sid.strip():
        sid_clean = raw_sid.strip()
        sc_val = float(res.score) if res.score is not None else float("-inf")
        prev_best = step_session_best.get(sid_clean)
        if prev_best is None or sc_val > prev_best[0]:
            step_session_best[sid_clean] = (sc_val, actor_log_entry.entry_id)
    if promoted:
        rlog.append(
            "promotion",
            f"New global champion ({slot.tag})",
            parent_id=actor_log_entry.entry_id,
            author=slot.tag,
            authority="harness_sealed",
            role=slot.role,
            model=slot.model,
            step=step,
            score=res.score,
            delta=delta_val,
            artifact=cand_id[:19],
            artifact_ref=ArtifactRef(sha256=cand_id),
            meta={"split": "sealed"},
        )


def build_autoresearch_summary_doc(
    *,
    schema: str,
    run_id: str,
    final_status: str,
    stop_reason: str,
    request: Any,
    topology_name: str,
    topo_prov: Any,
    task_id: str,
    seed_score: float | None,
    champion_score: float | None,
    champion_id: str,
    heldout_score: float | None,
    seed_heldout_score: float | None,
    llm_spend_total: float | None,
    compute_spend_total: float | None,
    combined_spend: float | None,
    total_wall: float,
    steps_completed: int,
    planned_agents: int,
    actors_done: int,
    total_tokens: int,
    metric_calls: int,
    in_doubt_count: int,
    timed_out_count: int,
    model_usage: list[dict[str, Any]],
    rlog: Any,
    rlog_verify: Any,
    rlog_tree_compact: str,
    resolved_out: Path,
    log_path: Path,
    events_jsonl: Path,
    controller_provenance: Mapping[str, Any],
    uses_sandbox: bool | None = None,
    spend_state: str | None = None,
    sandbox_usage: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Assemble persisted ``summary.json`` document with controller revision provenance."""
    sandbox_rows = [dict(row) for row in (sandbox_usage or ())]
    sandbox_counts = [sandbox_usage_count(row) for row in sandbox_rows]
    effective_uses_sandbox = (
        uses_sandbox
        if uses_sandbox is not None
        else (
            any(count is not None and count > 0 for count in sandbox_counts)
            or sandbox_provider_uses_sandbox(
                getattr(request, "sandbox_provider", None),
                loopback=bool(getattr(request, "loopback", False)),
                target_kind=getattr(request, "target_kind", None),
            )
        )
    )
    sandbox_row_unmeasured = any(
        sandbox_usage_unmeasured(row, count)
        for row, count in zip(sandbox_rows, sandbox_counts, strict=True)
    )
    sandbox_cost_unknown = sandbox_row_unmeasured or (
        effective_uses_sandbox and compute_spend_total is None
    )
    explicit_unknown = spend_state in ("unavailable", "unknown")
    spend_is_unknown = (
        explicit_unknown
        or sandbox_cost_unknown
        or llm_spend_total is None
        or combined_spend is None
    )
    effective_combined_spend = None if spend_is_unknown else combined_spend
    if spend_is_unknown:
        effective_spend_state = (
            spend_state if spend_state in ("unavailable", "unknown") else "unavailable"
        )
    else:
        effective_spend_state = spend_state if spend_state is not None else "final"
    return {
        "schema": schema,
        "run_id": run_id,
        "status": final_status,
        "stop_reason": stop_reason,
        "optimizer_type": request.optimizer_type,
        "algorithm": request.algorithm,
        "algorithm_id": request.canonical_algorithm_id,
        "mode": request.mode,
        "topology": topology_name,
        "topology_spec": topo_prov.spec_id,
        "ar_semantics_version": getattr(topo_prov, "ar_semantics_version", AR_SEMANTICS_V1),
        "topology_provenance": topo_prov.to_dict(),
        "suite": request.suite,
        "variant": request.variant or request.suite,
        "task_id": task_id,
        "sandbox_provider": "loopback" if request.loopback else request.sandbox_provider,
        "seed_score": seed_score,
        "baseline_score": seed_score,
        "champion_score": champion_score,
        "champion_policy_id": champion_id,
        "heldout_score": heldout_score,
        "seed_heldout_score": seed_heldout_score,
        "llm_spend_usd": llm_spend_total,
        "sandbox_spend_usd": None if sandbox_cost_unknown else compute_spend_total,
        "combined_spend_usd": effective_combined_spend,
        "spend_state": effective_spend_state,
        "wall_seconds": round(total_wall, 3),
        "steps": steps_completed,
        "actors_planned": planned_agents,
        "actors_total": actors_done,
        "total_tokens": total_tokens,
        "metric_calls": metric_calls,
        "in_doubt_count": in_doubt_count,
        "timed_out_count": timed_out_count,
        "model_usage": model_usage,
        "sandbox_usage": sandbox_rows,
        "research_log_entries": len(rlog.entries()),
        "research_log_verified": rlog_verify.ok,
        "research_log_verification": rlog_verify.to_dict(),
        "research_log_tree": rlog_tree_compact,
        "controller_provenance": dict(controller_provenance),
        "artifacts": {
            "request_json": str(resolved_out / "request.json"),
            "research_log_jsonl": str(rlog.path),
            "research_log_md": str(log_path),
            "events_jsonl": str(events_jsonl),
            "status_json": str(resolved_out / "status.json"),
            "visuals_dir": str(resolved_out / "visuals"),
        },
    }
