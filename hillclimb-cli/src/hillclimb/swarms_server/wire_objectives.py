"""Run objective projections for Swarms wire responses."""

from __future__ import annotations

import math
from typing import Any, Mapping

__all__ = []


_VALID_OBJECTIVE_STATES = frozenset(
    {"open", "claimed", "verified", "rejected", "partial", "not_applicable"}
)


def _strict_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _strict_opt_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return None


def _project_metric_state(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping):
        return None
    required = {
        "current",
        "best",
        "best_rollout_id",
        "best_policy_sha256",
        "best_receipt",
        "samples",
        "met",
        "percent",
    }
    if not (required <= set(raw)):
        return None
    samples = _strict_int(raw.get("samples"))
    percent = _strict_int(raw.get("percent"))
    if (
        samples is None
        or samples < 0
        or percent is None
        or not isinstance(raw.get("met"), bool)
    ):
        return None
    rollout_id = raw.get("best_rollout_id")
    policy_sha = raw.get("best_policy_sha256")
    return {
        "current": _strict_opt_float(raw.get("current")),
        "best": _strict_opt_float(raw.get("best")),
        "best_rollout_id": rollout_id if isinstance(rollout_id, str) else None,
        "best_policy_sha256": policy_sha if isinstance(policy_sha, str) else None,
        "best_receipt": dict(raw["best_receipt"])
        if isinstance(raw.get("best_receipt"), Mapping)
        else None,
        "samples": samples,
        "met": raw["met"],
        "percent": percent,
    }


def _project_claims(raw_claims: Any) -> list[dict[str, Any]]:
    claims: list[dict[str, Any]] = []
    if not isinstance(raw_claims, list):
        return claims
    required_claim_keys = {
        "id",
        "kind",
        "percent_complete",
        "summary",
        "by",
        "observed_at",
    }
    for item in raw_claims:
        if not isinstance(item, Mapping) or not (required_claim_keys <= set(item)):
            continue
        pct = _strict_int(item.get("percent_complete"))
        if pct is None:
            continue
        obs = item.get("observed_at")
        claims.append(
            {
                "id": str(item["id"]),
                "kind": str(item["kind"]),
                "percent_complete": pct,
                "summary": str(item["summary"]),
                "by": str(item["by"]),
                "observed_at": obs if isinstance(obs, str) else None,
            }
        )
    return claims


def _project_verdict(raw_verdict: Any) -> dict[str, Any] | None:
    if not isinstance(raw_verdict, Mapping) or not (
        {"decision", "by", "reason"} <= set(raw_verdict)
    ):
        return None
    verdict: dict[str, Any] = {
        "decision": str(raw_verdict["decision"]),
        "by": str(raw_verdict["by"]),
        "reason": str(raw_verdict["reason"]),
        "score": _strict_int(raw_verdict.get("score")),
    }
    if isinstance(raw_verdict.get("id"), str):
        verdict["id"] = raw_verdict["id"]
    def_rev = _strict_int(raw_verdict.get("definition_revision"))
    if def_rev is not None and def_rev >= 1:
        verdict["definition_revision"] = def_rev
    if isinstance(raw_verdict.get("claim_ids"), list):
        verdict["claim_ids"] = [str(cid) for cid in raw_verdict["claim_ids"]]
    return verdict


def _project_run_objective(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Project a stored objective dict into a strict v1.47.0 `RunObjective` wire payload."""
    obj_id = str(raw.get("id") or raw.get("sensor_id") or "reward").strip() or "reward"
    kind = str(raw.get("kind") or "deo").strip() or "deo"
    title = str(raw.get("title") or obj_id).strip() or obj_id
    statement = (
        str(raw.get("statement") or raw.get("description") or title).strip() or title
    )
    required = raw["required"] if isinstance(raw.get("required"), bool) else True

    raw_criteria = raw.get("criteria")
    criteria = (
        [
            str(item).strip()
            for item in raw_criteria
            if isinstance(item, str) and item.strip()
        ]
        if isinstance(raw_criteria, (list, tuple))
        else []
    )

    metric: dict[str, Any] | None = None
    raw_metric = raw.get("metric")
    if isinstance(raw_metric, Mapping):
        raw_target = raw_metric.get("target")
        if (
            isinstance(raw_target, (int, float))
            and not isinstance(raw_target, bool)
            and math.isfinite(float(raw_target))
        ):
            metric = {
                "name": str(raw_metric.get("name") or obj_id).strip() or obj_id,
                "direction": str(
                    raw_metric.get("direction") or raw.get("direction") or "maximize"
                ).strip()
                or "maximize",
                "target": float(raw_target),
                "source": str(
                    raw_metric.get("source") or raw.get("sensor_id") or "rollout_score"
                ).strip()
                or "rollout_score",
            }

    metric_state = _project_metric_state(raw.get("metric_state"))
    claims = _project_claims(raw.get("claims"))
    verdict = _project_verdict(raw.get("verdict"))

    raw_state = raw.get("state")
    if isinstance(raw_state, str) and raw_state in _VALID_OBJECTIVE_STATES:
        state = raw_state
    elif verdict is not None and verdict["decision"] in {
        "verified",
        "rejected",
        "partial",
    }:
        state = verdict["decision"]
    elif claims:
        state = "claimed"
    else:
        state = "open"

    projected: dict[str, Any] = {
        "id": obj_id,
        "kind": kind,
        "title": title,
        "statement": statement,
        "required": required,
        "criteria": criteria,
        "state": state,
        "metric": metric,
        "metric_state": metric_state,
        "claims": claims,
        "verdict": verdict,
    }
    sensor_id = raw.get("sensor_id") or (
        metric["source"] if metric is not None else obj_id
    )
    if isinstance(sensor_id, str) and sensor_id.strip():
        projected["sensor_id"] = sensor_id.strip()
    direction = raw.get("direction") or (
        metric["direction"] if metric is not None else None
    )
    if isinstance(direction, str) and direction.strip():
        projected["direction"] = direction.strip()
    if isinstance(raw.get("weight"), (int, float)) and not isinstance(
        raw.get("weight"), bool
    ):
        projected["weight"] = float(raw["weight"])
    return projected
