"""Native `hillclimb-daemon` specialty runner, evidence projectors, and artifact writers."""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
import subprocess
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import UUID

from .. import launcher as _launcher
from .. import request as _req
from ..autoresearch.research_log import ResearchLogTree
from ..client import Client, Command, HillclimbError, Run
from ..objective_measurements import ObjectiveMeasurement
from ..removed_knobs import public_stop_reason
from ..request.errors import known_u64, unavailable_u64
from ..sdk import _common as _sdk_common
from ..sdk import loopback as _sdk_loopback
from ..sdk.campaign import Campaign
from ..sdk.heldout import HeldoutStatus, copy_heldout_error
from ..sdk.receipt import RunReceipt
from .ar_event_projector import _is_num
from .daemon_event_stream import DaemonEventStream
from .specialty_daemon_control import (  # noqa: F401 - re-exported for callers and tests
    _LAUNCHED_DAEMON_PIDS, _LIVE_DAEMON_LOCK, _LIVE_DAEMON_PIDS, _RESUME_ACK_SECONDS,
    _launched_daemon_pids, _live_daemon_pids, _NativePauseControl, _reap_if_child,
    _stop_abandoned_daemons, _stop_daemon_pid, _track_daemon_pid,
)
from .specialty_limits import SpecialtyLimitGuard, positive_limit
from .store import SwarmsStore

if TYPE_CHECKING:
    from .executor import LiveRun

__all__ = [
    "_GELO_DECISION_SCHEMA", "_GEPA_DECISION_SCHEMA", "_MAPO_DECISION_SCHEMA",
    "_MIPRO_DECISION_SCHEMA", "_NATIVE_DECISION_SCHEMAS", "_OHCO_DECISION_SCHEMA",
    "_NativeDaemonUnconfirmed", "_NativePauseControl", "_SpecialtyDaemonFailure", "_cancelled_specialty_receipt",
    "_daemon_spend_unknown", "_daemon_supports_gateway_wall_policy", "_gelo_paired_evidence", "_gepa_decision_evidence",
    "_gepa_validation_measurements", "_is_daemon_executable", "_mapo_decision_evidence",
    "_mapo_validation_measurements", "_mipro_decision_evidence", "_mipro_full_validation",
    "_ohco_decision_evidence", "_ohco_validation_measurements", "_run_daemon_specialty_loop",
    "_stop_daemon_pid", "_sync_daemon_trials", "_write_specialty_artifacts",
]

_LOGGER = logging.getLogger(__name__)
_GEPA_DECISION_SCHEMA = "hillclimb.gepa.decision.v1"
_GELO_DECISION_SCHEMA = "hillclimb.gelo.paired-decision.v1"
_MAPO_DECISION_SCHEMA = "hillclimb.mapo.decision.v1"
_MIPRO_DECISION_SCHEMA = "hillclimb.mipro.decision.v1"
_OHCO_DECISION_SCHEMA = "hillclimb.ohco.decision.v1"
_NATIVE_DECISION_SCHEMAS = frozenset({
    _GEPA_DECISION_SCHEMA, _GELO_DECISION_SCHEMA, _MAPO_DECISION_SCHEMA,
    _MIPRO_DECISION_SCHEMA, _OHCO_DECISION_SCHEMA,
})
class _NativeDaemonUnconfirmed(HillclimbError):
    """The gateway can no longer verify the daemon it adopted."""


class _SpecialtyDaemonFailure(HillclimbError):
    def __init__(self, detail: str, status: Mapping[str, Any]) -> None:
        super().__init__(detail); self.status = status

def _is_daemon_executable(resolved_daemon: str) -> bool:
    p = Path(resolved_daemon)
    return (p.is_file() and os.access(p, os.X_OK)) or (shutil.which(resolved_daemon) is not None)


def _daemon_spend_unknown(status: Mapping[str, Any]) -> bool:
    return status.get("status") == "in_doubt" or any(
        type(status.get(k)) is int and int(status[k]) > 0 for k in ("unknown_cost_ops", "in_doubt_micros", "reserved_micros")
    )


def _write_specialty_artifacts(
    *, run_dir: Path, hillclimb_run_id: str, plan: _req.ResolvedRunPlan, canon_algo: str, status: str,
    champion_id: str, best_map: Mapping[str, str], seed_policy_id: str, seed_score: float | None,
    best_score: float | None, val_scores: Mapping[str, float], heldout_score: float | None,
    spent_usd: float | None, total_tokens: int | None, steps: int, metric_calls: int,
    stop_reason: str, wall_seconds: float, revisions: Sequence[Mapping[str, Any]] = (), refusals: int = 0,
    validation_scores: tuple[float | None, float | None] | None = None,
    champion_policy: Mapping[str, object] | None = None,
    seed_heldout_score: float | None = None, heldout_status: HeldoutStatus | None = None, heldout_error: Mapping[str, object] | None = None,
    spend_unknown: bool = False, priced_spend_lower_bound_usd: float | None = None,
) -> RunReceipt:
    """Persist `ResearchLogTree`, `summary.json`, and `receipt.json` for a specialty run."""
    run_dir.mkdir(parents=True, exist_ok=True)
    if (log_jsonl := run_dir / "research_log.jsonl").exists():
        log_jsonl.unlink()
    rlog = ResearchLogTree(log_jsonl)
    root = rlog.append(
        "run_start", f"{canon_algo} (specialty)",
        text=f"run_id={hillclimb_run_id} optimizer_type=specialty algo={canon_algo}",
        score=seed_score, meta={"run_id": hillclimb_run_id, "optimizer_type": "specialty", "algorithm": canon_algo},
    )
    rlog.append(
        "observation", f"seed ({seed_policy_id[:15]})",
        parent_id=root.entry_id, score=seed_score, text=f"seed_policy_id={seed_policy_id}",
    )
    for idx, rev in enumerate(revisions, start=1):
        pid = str(rev.get("policy_id") or "")
        if pid and pid != seed_policy_id:
            rlog.append(
                "experiment", f"cand-{idx} ({pid[:15]})", parent_id=root.entry_id, role="proposer",
                step=idx, score=val_scores.get(pid), text=f"policy_id={pid} parent={rev.get('parent_policy_id')}",
            )
    rlog.append(
        "summary", f"champion ({champion_id[:15]})", parent_id=root.entry_id, score=best_score,
        text=f"stop_reason={stop_reason} steps={steps} heldout={heldout_score}",
    )
    rlog.write_markdown(run_dir / "RESEARCH_LOG.md", header=f"Research Log — {canon_algo} (specialty)")

    if validation_scores is None:
        validation_scores = (val_scores.get(seed_policy_id), val_scores.get(champion_id))
    validation_metrics = {
        key: value for key, value in zip(("seed_validation", "champion_validation"), validation_scores)
        if value is not None and math.isfinite(value)
    }
    objective_id = plan.objectives.primary or "reward"
    receipt = RunReceipt(
        run_id=hillclimb_run_id, status=status, algorithm=canon_algo, topology=plan.topology,
        topology_spec_id=plan.topology_spec_id, best_candidate=dict(best_map), best_candidate_map=dict(best_map),
        champion_policy_id=champion_id, seed_score=seed_score, best_score=best_score, val_scores=dict(val_scores),
        heldout_score=heldout_score, seed_heldout_score=seed_heldout_score, heldout_status=heldout_status, heldout_error=heldout_error,
        spent_usd_micros=unavailable_u64("spend_unknown") if spend_unknown else (known_u64(max(0, round(spent_usd * 1_000_000))) if spent_usd is not None else unavailable_u64("spend_unreported")),
        tokens_used=known_u64(max(0, int(total_tokens))) if total_tokens is not None else unavailable_u64("tokens_unreported"),
        steps=steps, metric_calls=metric_calls, stop_reason=stop_reason,
        pareto_frontier=tuple(val_scores) if val_scores else (champion_id,),
        objective_metrics={objective_id: validation_metrics} if validation_metrics else {},
        fell_back_to_seed=(champion_id == seed_policy_id), write_mask_refusals=refusals, run_directory=run_dir,
        plan=plan, optimizer_type=_launcher.OptimizerType.SPECIALTY,
        skills_pinned=tuple(f"{s.skill_id}@{s.digest_sha256}" for s in plan.skills),
        candidate_maps={champion_id: dict(best_map)}, champion_policy=champion_policy,
    )
    summary_doc = {
        "run_id": hillclimb_run_id, "status": status, "optimizer_type": "specialty", "algorithm": canon_algo,
        "seed_score": seed_score, "best_score": best_score, "heldout_score": heldout_score, "seed_heldout_score": seed_heldout_score,
        **({"heldout_status": receipt.heldout_status.value} if receipt.heldout_status is not None else {}),
        **({"heldout_error": copy_heldout_error(heldout_error)} if heldout_error is not None else {}),
        "steps": steps, "metric_calls": metric_calls, "total_tokens": receipt.total_tokens, "combined_spend_usd": receipt.spent_usd,
        **({"spend_state": "unavailable", "spend_reason_code": "spend_unknown", **({"priced_spend_lower_bound_usd": priced_spend_lower_bound_usd} if priced_spend_lower_bound_usd is not None else {})} if spend_unknown else {}),
        "champion_policy_id": champion_id, "wall_seconds": round(wall_seconds, 3),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary_doc, indent=2) + "\n", encoding="utf-8")
    (run_dir / "receipt.json").write_text(json.dumps(receipt.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


def _sync_daemon_trials(
    camp: Campaign, *, run_id: str, store: SwarmsStore, last_rowid: int,
    val_by_policy: dict[str, list[float]], all_by_policy: dict[str, list[float]], total_seen: list[int],
) -> tuple[int, dict[str, Any] | None, float | None]:
    rows = camp.ledger_rows(
        "SELECT t.rowid AS rid, t.effect_id, t.policy_id, t.split, t.task_id, a.primary_score "
        "FROM trials t LEFT JOIN assessments a ON a.effect_id = t.effect_id AND a.split = t.split "
        "WHERE t.status = 'settled' AND t.rowid > ? ORDER BY t.rowid ASC",
        (last_rowid,),
    )
    last_extra: dict[str, Any] | None = None
    best_val: float | None = None
    for row in rows:
        last_rowid = int(row["rid"])
        total_seen[0] += 1
        task_label = str(row.get("task_id") or str(row["effect_id"]).rsplit("/", 1)[-1])
        store.upsert_task(run_id, task_label, "completed")
        pid, split, score = str(row.get("policy_id") or ""), str(row.get("split") or ""), row.get("primary_score")
        if _is_num(score) and pid:
            fscore = float(score)  # type: ignore[arg-type]
            all_by_policy.setdefault(pid, []).append(fscore)
            if split in {"val_pareto", "val", "validation"}:
                bucket = val_by_policy.setdefault(pid, [])
                bucket.append(fscore)
                mean_v = sum(bucket) / len(bucket)
                if best_val is None or mean_v > best_val:
                    best_val = mean_v
            last_extra = {"policy_id": pid, "task_id": task_label, "split": split, "val_score": fscore}
    return last_rowid, last_extra, best_val


def _cancelled_specialty_receipt(
    *, run_dir: Path, hillclimb_run_id: str, plan: _req.ResolvedRunPlan, canon_algo: str,
    seed_pid: str, seed_map: Mapping[str, str],
) -> RunReceipt:
    return _write_specialty_artifacts(
        run_dir=run_dir, hillclimb_run_id=hillclimb_run_id, plan=plan, canon_algo=canon_algo,
        status="cancelled", champion_id=seed_pid, best_map=seed_map, seed_policy_id=seed_pid,
        seed_score=None, best_score=None, val_scores={}, heldout_score=None, spent_usd=None,
        total_tokens=None, steps=0, metric_calls=0, stop_reason="cancelled", wall_seconds=0.0,
    )


def _gepa_validation_measurements(algo: object, objective_id: str) -> Iterator[ObjectiveMeasurement]:
    """Project completed controller decisions on the shared GEPA validation panel."""
    if not isinstance(algo, Mapping) or algo.get("algorithm") != "gepa":
        return
    baseline = algo.get("seed_validation_score")
    if not _is_num(baseline):
        seed_policy = algo.get("seed_policy")
        frontier = algo.get("frontier")
        if not isinstance(seed_policy, str) or not isinstance(frontier, list):
            return
        for row in frontier:
            if isinstance(row, Mapping) and row.get("policy") == seed_policy:
                scores = row.get("scores")
                if isinstance(scores, list) and scores and all(_is_num(s) and math.isfinite(s) for s in scores):
                    baseline = sum(scores) / len(scores)
                break
    if not _is_num(baseline) or not math.isfinite(baseline):
        return
    yield ObjectiveMeasurement(0, objective_id, baseline, "validation", "baseline", "seed")
    best = baseline
    decisions = algo.get("decisions")
    if not isinstance(decisions, list):
        return
    for row in decisions:
        if not isinstance(row, Mapping) or row.get("decision") != "frontier_accepted":
            continue
        child, evidence = row.get("child"), row.get("validation")
        if not isinstance(child, str) or not child or not isinstance(evidence, Mapping):
            continue
        examples, score = evidence.get("examples"), evidence.get("child_mean")
        if type(examples) is int and examples > 0 and _is_num(score) and math.isfinite(score) and score > best:
            best = score
            yield ObjectiveMeasurement(0, objective_id, best, "validation", "promotion", child)


def _mipro_full_validation(algo: object) -> dict[str, float]:
    """Return MIPRO's seed and fully comparable validation programs in producer order."""
    programs = algo.get("programs") if isinstance(algo, Mapping) else None
    if not isinstance(programs, list) or not programs or not isinstance(programs[0], Mapping):
        return {}
    seed = programs[0]
    examples, seed_policy = seed.get("examples"), seed.get("policy_id")
    if (
        type(examples) is not int or examples <= 0 or not isinstance(seed_policy, str)
        or not seed_policy or seed.get("full") is not True
        or not _is_num(seed.get("full_mean")) or not math.isfinite(seed["full_mean"])
    ):
        return {}
    return {
        row["policy_id"]: float(row["full_mean"])
        for row in programs if isinstance(row, Mapping)
        and row.get("full") is True and type(row.get("examples")) is int and row["examples"] == examples
        and isinstance(row.get("policy_id"), str) and row["policy_id"]
        and _is_num(row.get("full_mean")) and math.isfinite(row["full_mean"])
    }


def _mapo_validation_measurements(algo: object, objective_id: str) -> Iterator[ObjectiveMeasurement]:
    if not isinstance(algo, Mapping):
        return
    seed = algo.get("seed_val_metrics")
    if not isinstance(seed, Mapping):
        return
    count, baseline = seed.get("rollout_count"), seed.get("verified_score")
    if type(count) is not int or count <= 0 or not _is_num(baseline) or not math.isfinite(baseline):
        return
    yield ObjectiveMeasurement(0, objective_id, baseline, "validation", "baseline", "seed")
    candidates = algo.get("candidates")
    if not isinstance(candidates, list):
        return
    for row in candidates:
        if not isinstance(row, Mapping) or row.get("promoted") is not True:
            continue
        policy_id, metrics = row.get("policy_id"), row.get("val_metrics")
        if not isinstance(policy_id, str) or not policy_id or not isinstance(metrics, Mapping):
            continue
        score, rollout_count = metrics.get("verified_score"), metrics.get("rollout_count")
        if type(rollout_count) is int and rollout_count == count and _is_num(score) and math.isfinite(score):
            yield ObjectiveMeasurement(0, objective_id, score, "validation", "promotion", policy_id)


def _ohco_validation_measurements(
    algo: object, objective_id: str, seed_policy: str,
) -> Iterator[ObjectiveMeasurement]:
    if not isinstance(algo, Mapping):
        return
    front = algo.get("pareto_front")
    if not isinstance(front, list):
        return
    seed = next((row for row in front if isinstance(row, Mapping) and row.get("policy_id") == seed_policy), None)
    score = seed.get("mean_reward") if seed else None
    if not _is_num(score) or not math.isfinite(score):
        return
    yield ObjectiveMeasurement(0, objective_id, float(score), "validation", "baseline", "seed")
    decisions = algo.get("d2_log")
    if not isinstance(decisions, list):
        return
    for row in decisions:
        if not isinstance(row, Mapping) or row.get("admitted") is not True:
            continue
        policy, reward = row.get("candidate"), row.get("mean_reward")
        if isinstance(policy, str) and policy and _is_num(reward) and math.isfinite(reward):
            yield ObjectiveMeasurement(0, objective_id, float(reward), "validation", "promotion", policy)


def _mapo_decision_evidence(algo: object) -> Iterator[dict[str, Any]]:
    if not isinstance(algo, Mapping) or algo.get("evidence_schema") != "hillclimb.mapo-evidence.v1":
        return
    for index, row in enumerate(algo.get("candidates") or (), start=1):
        if not isinstance(row, Mapping) or type(row.get("promoted")) is not bool:
            continue
        validated = isinstance(row.get("val_metrics"), Mapping)
        verdict = "promoted" if row["promoted"] else "validation_rejected" if validated else "screened"
        yield {
            **row, "schema_version": _MAPO_DECISION_SCHEMA, "evidence_id": f"candidate-{index}",
            "decision": verdict, "comparison_split": "validation" if validated else "train_reflect",
            "selection_rule": algo.get("aggregator") if validated else "training_screen",
        }
    for index, row in enumerate(algo.get("rejected_proposals") or (), start=1):
        if isinstance(row, Mapping):
            yield {
                **row, "schema_version": _MAPO_DECISION_SCHEMA,
                "evidence_id": f"rejected-proposal-{index}", "decision": "proposal_rejected",
            }


def _mipro_decision_evidence(algo: object) -> Iterator[dict[str, Any]]:
    if not isinstance(algo, Mapping) or algo.get("evidence_schema") != "hillclimb.mipro-evidence.v1":
        return
    winner, selected = algo.get("winner_evidence_id"), None
    for row in algo.get("programs") or ():
        if not isinstance(row, Mapping) or row.get("full") is not True or not row.get("evidence_id"):
            continue
        evidence = {
            **row, "schema_version": _MIPRO_DECISION_SCHEMA, "comparison_split": "validation",
            "decision": "program_validated",
        }
        yield evidence
        if winner and row["evidence_id"] == winner:
            selected = evidence
    if selected is not None:
        yield {
            **selected, "evidence_id": "selection", "decision": "winner_selected",
            "validation_evidence_id": selected["evidence_id"],
            "selection_rule": "highest_full_validation_mean_then_earliest_program",
        }


def _ohco_decision_evidence(algo: object) -> Iterator[dict[str, Any]]:
    if not isinstance(algo, Mapping) or algo.get("evidence_schema") != "hillclimb.ohco-evidence.v1":
        return
    for index, row in enumerate(algo.get("d2_log") or (), start=1):
        if not isinstance(row, Mapping):
            continue
        evidence = {**row, "schema_version": _OHCO_DECISION_SCHEMA, "evidence_id": f"d2-{index}"}
        if type(row.get("admitted")) is bool:
            evidence["decision"] = "pareto_admitted" if row["admitted"] else "pareto_rejected"
            evidence["comparison_split"] = "validation"
        elif isinstance(row.get("event"), str):
            evidence["decision"] = row["event"]
        else:
            continue
        yield evidence


def _gepa_decision_evidence(algo: object) -> Iterator[dict[str, Any]]:
    if not isinstance(algo, Mapping) or algo.get("evidence_schema") != "hillclimb.gepa-evidence.v1":
        return
    decisions = algo.get("decisions")
    if not isinstance(decisions, list):
        return
    for index, row in enumerate(decisions, start=1):
        if not isinstance(row, Mapping) or not isinstance(row.get("decision"), str):
            continue
        evidence: dict[str, Any] = {
            "schema_version": _GEPA_DECISION_SCHEMA,
            "evidence_id": row.get("evidence_id") or f"generation-{index}",
            **{key: row[key] for key in ("parent", "child", "merge_partner", "decision", "rejection_reason") if key in row},
        }
        if isinstance(row.get("validation"), Mapping):
            evidence["validation"] = row["validation"]
            evidence["comparison_split"] = "validation"
        yield evidence


def _gelo_paired_evidence(algo: object) -> Iterator[dict[str, Any]]:
    promotions = algo.get("promotions") if isinstance(algo, Mapping) else None
    if not isinstance(promotions, list):
        return
    for index, row in enumerate(promotions):
        if not isinstance(row, Mapping):
            continue
        base, candidate = row.get("base"), row.get("candidate")
        count, delta = row.get("paired_seeds"), row.get("mean_delta")
        if (
            not isinstance(base, str) or not base or not isinstance(candidate, str) or not candidate
            or type(count) is not int or count <= 0 or not _is_num(delta) or not math.isfinite(delta)
            or type(row.get("promoted")) is not bool
        ):
            continue
        yield {
            "schema_version": _GELO_DECISION_SCHEMA, "evidence_id": f"paired-{index + 1}",
            "comparison_split": "train_reflect", "base": base, "candidate": candidate,
            "paired_seeds": count, "mean_delta": delta, "promoted": row["promoted"],
            "superseded": row.get("superseded") is True,
            **{key: row[key] for key in ("base_mean", "candidate_mean") if _is_num(row.get(key)) and math.isfinite(row[key])},
        }


def _daemon_supports_gateway_wall_policy(daemon: str) -> bool:
    try:
        result = subprocess.run([daemon, "capabilities"], capture_output=True, check=True, timeout=2)
        document = json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        return False
    return isinstance(document, Mapping) and document.get("gateway_wall_policy") is True


def _run_daemon_specialty_loop(
    *, payload: dict[str, object], plan: _req.ResolvedRunPlan, canon_algo: str, seed_map: Mapping[str, str],
    daemon_bin: str, camp_uuid: UUID, run_dir: Path, store: SwarmsStore,
    emit_event: Callable[..., dict[str, Any]], run_id: str, live: LiveRun,
    callback_target: _sdk_loopback._LoopbackCallbackTarget | None = None,
    proposer_srv: _sdk_loopback._LoopbackProposerServer | None = None,
    publish_objective: Callable[[ObjectiveMeasurement], None] | None = None,
) -> RunReceipt:
    """Supervise `hillclimb-daemon`, stream settled events/scores, and materialize outputs."""
    recovered = live.native_campaign is not None
    if recovered:
        camp = live.native_campaign
        assert camp is not None
        sock = camp.run.socket
    else:
        sock = _sdk_common._allocate_socket(camp_uuid)
    is_tmp_sock = sock.parent != run_dir and sock.name.startswith("hc-")
    seed_pid = _sdk_common._policy_digest({
        "prompts": dict(sorted(seed_map.items())), "harness": {}, "environment": {},
        "model_route": plan.role_models.author_balanced, "sampler_weights": None,
    })
    if live.stop_event.is_set() and not recovered:
        return _cancelled_specialty_receipt(
            run_dir=run_dir, hillclimb_run_id=str(camp_uuid), plan=plan,
            canon_algo=canon_algo, seed_pid=seed_pid, seed_map=seed_map,
        )
    rec = store.get_run(run_id) or {}
    native_target = (
        plan.execution_mode is _req.ExecutionMode.LIVE and plan.target is not None
        and plan.target.kind is _req.TargetKind.CONTAINER
        and isinstance(rec.get("config", {}).get("run_request_v2"), Mapping)
    )
    if not recovered and native_target and _daemon_supports_gateway_wall_policy(daemon_bin):
        payload = {**payload, "gateway_wall_policy": {"database": str(store.db_path), "run_key": run_id}}
        live.native_wall_policy = True
    if not recovered:
        if payload.get("runtime") == "synthetic" and plan.execution_mode is not _req.ExecutionMode.LIVE:
            camp = Campaign._start_daemon(payload, run=Run(camp_uuid, run_dir, sock), daemon=daemon_bin, tick_millis=2)
        else:
            camp = Campaign.start(payload, daemon=daemon_bin, directory=run_dir, run_id=camp_uuid, socket_path=sock, tick_millis=2)
    daemon_pid: int | None = None if recovered else camp.daemon_pid
    _track_daemon_pid(daemon_pid)
    # Until the poll loop below owns it, any failure must still stop the daemon just launched.
    try:
        if (seed_rows := camp.ledger_rows("SELECT seed_policy_id FROM runs LIMIT 1")) and isinstance(seed_rows[0].get("seed_policy_id"), str):
            seed_pid = seed_rows[0]["seed_policy_id"]
        t0, after_seq, last_rid, total_seen = time.monotonic(), 0, 0, [0]
        if recovered:
            started_at = rec.get("started_at")
            if isinstance(started_at, str):
                t0 -= max(0.0, time.time() - datetime.fromisoformat(started_at).timestamp())
            after_seq = store.native_daemon_sequence(run_id)
        deadline = t0 + max(30.0, float(plan.wall_time_seconds_max) + 15.0)
        val_by_policy: dict[str, list[float]] = {}
        all_by_policy: dict[str, list[float]] = {}
        cancel_sent, track_spend = False, payload.get("runtime") != "synthetic"
        pause_control = _NativePauseControl()
        limit_guard = SpecialtyLimitGuard(
            plan.tokens_max, callback_target=callback_target, proposer_srv=proposer_srv,
            wall_seconds=None if live.native_wall_policy else float(plan.wall_time_seconds_max),
            plateau_seconds=positive_limit(plan.plateau_seconds_max) or None, evaluations_max=plan.evaluations_max,
        )
        status: dict[str, Any] = {}
        visuals: dict[str, Any] = {}
        champion_doc: dict[str, Any] | None = None
        revisions: list[dict[str, object]] = []
        streams_validation = canon_algo in {"gepa", "gepa-ai", "mipro", "mapo", "ohco"}
        decision_producer = {
            "gepa": _gepa_decision_evidence, "gepa-ai": _gepa_decision_evidence, "go-ex": _gelo_paired_evidence,
            "mapo": _mapo_decision_evidence, "mipro": _mipro_decision_evidence, "ohco": _ohco_decision_evidence,
        }.get(canon_algo)
        evidence_sequence, last_validation_score, next_evidence_read = -1, None, t0
        published_decisions: set[tuple[str, str]] = set()
        published_validation: set[tuple[str, str, str, str, str]] = set()
        persisted_best = rec.get("best_score") if recovered else None

        def _note_validation_improvement(score: float) -> None:
            nonlocal persisted_best
            if persisted_best is None or score > persisted_best:
                persisted_best = score
                limit_guard.note_score(score)
                store.update_run(run_id, best_score=score)

        def _publish_validation(algo: object) -> None:
            nonlocal last_validation_score
            objective_id = plan.objectives.primary or "reward"
            if canon_algo in {"gepa", "gepa-ai"}:
                points = _gepa_validation_measurements(algo, objective_id)
            elif canon_algo in {"mapo", "ohco"}:
                points = (
                    _mapo_validation_measurements(algo, objective_id) if canon_algo == "mapo"
                    else _ohco_validation_measurements(algo, objective_id, seed_pid)
                )
                for point in points:
                    if point.identity in published_validation:
                        continue
                    published_validation.add(point.identity)
                    if last_validation_score is None or point.value > last_validation_score:
                        last_validation_score = point.value
                        _note_validation_improvement(point.value)
                    if publish_objective is not None:
                        publish_objective(point)
                return
            else:
                full = _mipro_full_validation(algo)
                if not full:
                    return
                seed, baseline = next(iter(full.items()))
                incumbent, best = max(full.items(), key=lambda item: item[1])
                mipro_points = [ObjectiveMeasurement(0, objective_id, baseline, "validation", "baseline", "seed")]
                if incumbent != seed and best > baseline:
                    mipro_points.append(ObjectiveMeasurement(0, objective_id, best, "validation", "promotion", incumbent))
                points = iter(mipro_points)
            for point in points:
                if last_validation_score is None or point.value > last_validation_score:
                    last_validation_score = point.value
                    _note_validation_improvement(point.value)
                    if publish_objective is not None:
                        publish_objective(point)

        def _publish_decisions(algo: object) -> None:
            if decision_producer is None:
                return
            for decision in decision_producer(algo):
                identity = (decision["schema_version"], decision["evidence_id"])
                if identity not in published_decisions:
                    emit_event(
                        run_id, kind="run.algorithm_evidence", payload=decision,
                        original_kind={"go-ex": "paired_decision", "gepa": "generation_decision", "gepa-ai": "generation_decision"}.get(canon_algo, "optimizer_decision"),
                    )
                    published_decisions.add(identity)

        if recovered:
            for event in store.events_of_kind(run_id, "run.algorithm_evidence"):
                evidence = event.get("payload")
                if isinstance(evidence, Mapping) and evidence.get("schema_version") in _NATIVE_DECISION_SCHEMAS:
                    published_decisions.add((evidence["schema_version"], str(evidence["evidence_id"])))

        recovery_lease = store.native_daemon(run_id) if recovered else None
        unconfirmed = False

        def _read_native_status(client: Client) -> dict[str, Any]:
            try:
                response = dict(client.status())
            except HillclimbError as exc:
                if recovered:
                    raise _NativeDaemonUnconfirmed("Could not read the recovered native daemon") from exc
                raise
            if recovered and (
                recovery_lease is None or response.get("run_id") != str(camp_uuid)
                or response.get("pid") != recovery_lease[1]
            ):
                raise _NativeDaemonUnconfirmed("Recovered native daemon identity changed")
            return response

        def _process_daemon_envelope(seq: int, env: Mapping[str, Any]) -> None:
            nonlocal after_seq, last_rid
            if seq <= after_seq:
                return
            after_seq = seq
            ek = str(env.get("kind") or "update")
            if ek == "created":
                store.upsert_task(run_id, "seed", "completed")
                emit_event(
                    run_id, kind="run.started", original_kind="created",
                    extra={"algorithm": canon_algo, "step": env.get("step"), "native_sequence": after_seq},
                )
            elif ek != "completed" and not (ek == "in_doubt" and status.get("remote_wall_unconfirmed") is True):
                extra = {k: v for k, v in env.items() if k not in {"kind", "run_id", "seq"} and isinstance(v, (str, int, float, bool, type(None)))}
                extra["native_sequence"] = after_seq
                if ek == "settled":
                    last_rid, s_extra, best_val = _sync_daemon_trials(
                        camp, run_id=run_id, store=store, last_rowid=last_rid,
                        val_by_policy=val_by_policy, all_by_policy=all_by_policy, total_seen=total_seen,
                    )
                    if s_extra:
                        extra.update(s_extra)
                    if not streams_validation:
                        limit_guard.note_score(best_val)
                    updates: dict[str, Any] = {}
                    if isinstance(status.get("rollouts_completed"), int):
                        updates["metric_calls"] = int(status["rollouts_completed"])
                    if track_spend and _is_num(status.get("spent_micros")):
                        updates["spent_usd"] = int(status["spent_micros"]) / 1_000_000.0
                    if not streams_validation and best_val is not None and (cur := store.get_run(run_id)) is not None and (cur["best_score"] is None or best_val > float(cur["best_score"])):
                        updates["best_score"] = best_val
                    updates.update(limit_guard.store_updates((store.get_run(run_id) or {}).get("metadata")))
                    if updates and not live.pause_event.is_set():
                        store.update_run(run_id, **updates)
                emit_event(run_id, kind=f"run.{ek}", original_kind=ek, extra=extra)
    except BaseException:
        if not recovered:
            _stop_daemon_pid(daemon_pid, fast=True)
        raise

    event_stream: DaemonEventStream | None = None
    try:
        with Client(camp.run, timeout=10.0) as client:
            def _cmd(cmd: Command, value: Any = None) -> None:
                try:
                    client.command(cmd, value=value, enqueue=True)
                except HillclimbError as err:
                    _LOGGER.debug("%s failed for %s: %s", cmd.value, run_id, err)

            status = _read_native_status(client)
            if type(status.get("pid")) is int:
                daemon_pid = status["pid"]
            if not recovered and daemon_pid is not None and native_target:
                store.record_native_daemon(run_id, str(sock), daemon_pid)
            if recovered:
                pause_control = _NativePauseControl(paused=status.get("status") == "paused")
                last_rid, _, _ = _sync_daemon_trials(
                    camp, run_id=run_id, store=store, last_rowid=0,
                    val_by_policy=val_by_policy, all_by_policy=all_by_policy, total_seen=total_seen,
                )
            event_stream = DaemonEventStream(camp.run, after_seq=after_seq).start()
            while live.native_wall_policy or time.monotonic() < deadline:
                sse_events, sse_eof = event_stream.next_batch(timeout=0.25)
                status = _read_native_status(client)
                pause_control.observe(status.get("status"))
                pause_requested = live.pause_event.is_set()
                if _is_num(status.get("pid")) and int(status["pid"]) > 0:
                    daemon_pid = int(status["pid"])
                if live.stop_event.is_set():
                    cancel_sent = True
                    _cmd(Command.CANCEL)
                    break
                if not cancel_sent and limit_guard.should_stop(
                    status.get("rollouts_completed") if isinstance(status.get("rollouts_completed"), int) else total_seen[0]
                ):
                    cancel_sent = True
                    _cmd(Command.CANCEL)
                if not cancel_sent and (pause_command := pause_control.command_for(pause_requested)) is not None:
                    _cmd(pause_command)
                while live.steering_messages:
                    _cmd(Command.STEER, live.steering_messages.pop(0))

                daemon_sequence = int(status.get("event_seq") or 0)
                ending = status.get("daemon_error") is not None or status.get("status") in _sdk_common._TERMINAL_STATUSES
                if (
                    (streams_validation or decision_producer is not None) and daemon_sequence > evidence_sequence
                    and (ending or time.monotonic() >= next_evidence_read)
                ):
                    next_evidence_read = time.monotonic() + 1.0
                    try:
                        evidence = client.visuals()
                    except HillclimbError as err:
                        _LOGGER.debug("Could not read live validation evidence for %s: %s", run_id, err)
                    else:
                        if streams_validation:
                            _publish_validation(evidence.get("algo"))
                        _publish_decisions(evidence.get("algo"))
                        evidence_sequence = daemon_sequence

                if not cancel_sent:
                    for sse_ev in sse_events:
                        _process_daemon_envelope(int(sse_ev.seq), sse_ev.envelope)
                    # Bounded fallback read ONLY when SSE disconnected or ending with unread tail.
                    if (sse_eof or ending) and daemon_sequence > after_seq:
                        for row in camp.ledger_rows("SELECT seq, envelope_json FROM event_log WHERE seq > ? ORDER BY seq", (after_seq,)):
                            _process_daemon_envelope(int(row["seq"]), json.loads(str(row["envelope_json"])))

                if status.get("daemon_error") is not None:
                    raise _SpecialtyDaemonFailure(str(status["daemon_error"]), status)
                if status.get("status") in _sdk_common._TERMINAL_STATUSES:
                    break
                if not cancel_sent and pause_control.is_self_pause(status.get("status"), pause_requested=pause_requested):
                    cancel_sent = True
                    _cmd(Command.CANCEL)
            else:
                if not live.stop_event.is_set():
                    raise HillclimbError(f"specialty daemon run {camp_uuid} did not terminate within timeout")

            if status.get("remote_wall_unconfirmed") is True or (
                status.get("status") in {"failed", "in_doubt"} and not live.stop_event.is_set()
            ):
                raise _SpecialtyDaemonFailure(
                    f"campaign {camp_uuid} ended with status {status.get('status')}: {status.get('reason')}",
                    status,
                )
            if not live.stop_event.is_set():
                last_rid, _, _ = _sync_daemon_trials(
                    camp, run_id=run_id, store=store, last_rowid=last_rid,
                    val_by_policy=val_by_policy, all_by_policy=all_by_policy, total_seen=total_seen,
                )
                visuals = dict(client.visuals())
                algo = visuals.get("algo")
                incumbent = algo.get("incumbent_policy") if canon_algo == "mapo" and isinstance(algo, Mapping) else None
                if canon_algo == "ohco" and isinstance(algo, Mapping):
                    incumbent = algo.get("frozen_policy") or algo.get("best_base")
                champion_doc = {**camp.read_policy(incumbent), "policy_id": incumbent} if isinstance(incumbent, str) and incumbent else camp.champion()
                if streams_validation:
                    _publish_validation(algo)
                _publish_decisions(algo)
                if (r_rows := camp.ledger_rows("SELECT seed_policy_id FROM runs LIMIT 1")) and isinstance(r_rows[0].get("seed_policy_id"), str):
                    seed_pid = str(r_rows[0]["seed_policy_id"])
                revisions = camp.ledger_rows("SELECT policy_id, parent_policy_id FROM policy_revisions")
    except _NativeDaemonUnconfirmed:
        unconfirmed = True
        raise
    finally:
        if event_stream is not None:
            event_stream.close()
        if not unconfirmed:
            _stop_daemon_pid(daemon_pid, fast=live.stop_event.is_set())
        if not unconfirmed and is_tmp_sock and sock.exists():
            try:
                sock.unlink()
            except OSError as err:
                _LOGGER.debug("socket cleanup failed for %s: %s", sock, err)

    native_wall_expired = status.get("reason") == "wall_time_seconds_max"
    cancelled = (
        bool(live.stop_event.is_set() or status.get("status") == "cancelled")
        and not limit_guard.tripped and not native_wall_expired
    )
    champion_id = str((champion_doc or {}).get("policy_id") or status.get("frozen_policy") or seed_pid)
    raw_prompts = champion_doc.get("prompts") if isinstance(champion_doc, Mapping) else None
    best_map = {str(k): str(v) for k, v in raw_prompts.items()} if isinstance(raw_prompts, Mapping) and raw_prompts else dict(seed_map)
    core_sum = (visuals.get("core") or {}).get("summary_metrics") or {} if isinstance(visuals, Mapping) else {}
    val_scores = {
        str(r["candidate_id"]): float(r["score"])
        for r in ((visuals.get("candidates") or {}).get("rows") or ())
        if isinstance(r, Mapping) and isinstance(r.get("candidate_id"), str) and _is_num(r.get("score"))
    }
    validation_scores = None
    if canon_algo in {"gepa", "gepa-ai"}:
        seed_validation = next(_gepa_validation_measurements(visuals.get("algo"), plan.objectives.primary or "reward"), None)
        validation_scores = (seed_validation.value if seed_validation else None, val_scores.get(champion_id))
    elif canon_algo == "mipro":
        val_scores = _mipro_full_validation(visuals.get("algo"))
        if val_scores:
            seed_pid = next(iter(val_scores))
        validation_scores = (val_scores.get(seed_pid), val_scores.get(champion_id))
    elif canon_algo in {"mapo", "ohco"}:
        objective_id = plan.objectives.primary or "reward"
        points = list(
            _mapo_validation_measurements(visuals.get("algo"), objective_id) if canon_algo == "mapo"
            else _ohco_validation_measurements(visuals.get("algo"), objective_id, seed_pid)
        )
        val_scores = {}
        if points:
            val_scores = {seed_pid: points[0].value}
            val_scores.update((point.evidence_id, point.value) for point in points[1:])
            validation_scores = (val_scores[seed_pid], val_scores.get(champion_id))
    if canon_algo not in {"mipro", "mapo", "ohco"} or (canon_algo == "mapo" and validation_scores is None):
        for pid, scores in val_by_policy.items():
            if pid not in val_scores and scores:
                val_scores[pid] = sum(scores) / len(scores)
    heldout = float(core_sum["heldout"]) if isinstance(core_sum, Mapping) and _is_num(core_sum.get("heldout")) else None
    algo_vis = visuals.get("algo") if isinstance(visuals, Mapping) else {}
    baseline = algo_vis.get("baseline") if isinstance(algo_vis, Mapping) and isinstance(algo_vis.get("baseline"), Mapping) else {}
    seed_score = val_scores.get(seed_pid)
    if seed_score is None and _is_num(baseline.get("score")):
        seed_score = float(baseline["score"])
    champ_all = all_by_policy.get(champion_id)
    best_score = (
        val_scores[champion_id] if champion_id in val_scores
        else (float(core_sum["dev"]) if isinstance(core_sum, Mapping) and _is_num(core_sum.get("dev"))
              else (heldout if heldout is not None else (sum(champ_all) / len(champ_all) if champ_all else None)))
    )
    if canon_algo in {"mipro", "mapo", "ohco"}:
        best_score = val_scores.get(champion_id)
    steps = (
        int(algo_vis["generation"]) if isinstance(algo_vis, Mapping) and _is_num(algo_vis.get("generation"))
        else (int(status["step"]) if _is_num(status.get("step")) else max(0, len(revisions) - 1))
    )
    calls = int(status["rollouts_completed"]) if isinstance(status.get("rollouts_completed"), int) else total_seen[0]
    spend_unknown = track_spend and _daemon_spend_unknown(status)
    raw_spent_usd = int(status["spent_micros"]) / 1_000_000.0 if (track_spend and _is_num(status.get("spent_micros"))) else None
    return _write_specialty_artifacts(
        run_dir=run_dir, hillclimb_run_id=str(camp_uuid), plan=plan, canon_algo=canon_algo,
        status="cancelled" if cancelled else "completed", champion_id=champion_id, best_map=best_map,
        seed_policy_id=seed_pid, seed_score=seed_score, best_score=best_score, val_scores=val_scores,
        heldout_score=heldout, spent_usd=None if spend_unknown else raw_spent_usd, total_tokens=limit_guard.used(), steps=steps, metric_calls=calls,
        stop_reason="wall_time_seconds_max" if native_wall_expired else limit_guard.reason if limit_guard.reason else (
            "cancelled" if cancelled else public_stop_reason((algo_vis.get("search_stop_reason") if isinstance(algo_vis, Mapping) else None) or status.get("reason") or status.get("status"))
        ),
        wall_seconds=time.monotonic() - t0, revisions=revisions, validation_scores=validation_scores,
        champion_policy={k: v for k, v in champion_doc.items() if k != "policy_id"} if champion_doc else None,
        refusals=(callback_target.write_mask_refusals if callback_target else 0) + (proposer_srv.write_mask_refusals if proposer_srv else 0),
        spend_unknown=spend_unknown, priced_spend_lower_bound_usd=raw_spent_usd if spend_unknown else None,
    )
