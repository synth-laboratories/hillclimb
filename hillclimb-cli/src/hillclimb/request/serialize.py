"""Canonical JSON-compatible serializer for ``RunRequest`` (`synth.run.request.v2`)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Optional

from .pillars import AllowOnly, Exclude, RunRequest, normalize_target_spec

__all__ = ["run_request_to_dict"]


def _prune_none(obj: Mapping[str, object]) -> dict[str, object]:
    out: dict[str, object] = {}
    for k, v in obj.items():
        if v is None:
            continue
        if isinstance(v, Mapping):
            nested = _prune_none(v)
            if nested:
                out[k] = nested
        else:
            out[k] = v
    return out


def _serialize_filter(rule: AllowOnly | Exclude | None) -> Optional[dict[str, list[str]]]:
    if rule is None:
        return None
    if isinstance(rule, AllowOnly):
        return {"only": list(rule.items)}
    return {"exclude": list(rule.items)}


def run_request_to_dict(request: RunRequest) -> dict[str, object]:
    """Serialize ``RunRequest`` to canonical JSON-compatible dict (omitting unset ``None`` fields)."""
    doc: dict[str, object] = {
        "schema_version": request.schema_version,
        "execution_mode": request.execution_mode.value,
    }
    if request.operation_id is not None:
        doc["operation_id"] = request.operation_id
    if request.random_seed is not None:
        doc["random_seed"] = request.random_seed
    if request.labels is not None:
        doc["labels"] = dict(request.labels)
    if request.experimental:
        doc["experimental"] = True

    if request.objectives is not None:
        obj = request.objectives
        obj_doc = _prune_none(
            {
                "goal": obj.goal,
                "aggregation": obj.aggregation.value if obj.aggregation else None,
                "primary": obj.primary,
                "python_callable": obj.python_callable,
                "metrics": [
                    {
                        "sensor_id": m.sensor_id,
                        "direction": m.direction.value,
                        "weight": m.weight,
                        "source": m.source.value,
                    }
                    for m in obj.metrics
                ]
                if obj.metrics is not None
                else None,
                "scoring": _prune_none(
                    {
                        "mode": obj.scoring.mode.value if obj.scoring.mode else None,
                        "verifier_weight": obj.scoring.verifier_weight,
                        "rubric_weight": obj.scoring.rubric_weight,
                        "rubric_file": obj.scoring.rubric_file,
                    }
                )
                if obj.scoring is not None
                else None,
            }
        )
        if obj_doc:
            doc["objectives"] = obj_doc

    if request.constraints is not None:
        con = request.constraints
        con_doc = _prune_none(
            {
                "domicile": con.domicile.value if con.domicile else None,
                "routing": _prune_none(
                    {
                        "providers": _serialize_filter(con.routing.providers),
                        "models": _serialize_filter(con.routing.models),
                    }
                )
                if con.routing is not None
                else None,
                "write_mask": _prune_none(
                    {
                        "mutable_levers": list(con.write_mask.mutable_levers)
                        if con.write_mask.mutable_levers is not None
                        else None,
                        "locked_levers": list(con.write_mask.locked_levers)
                        if con.write_mask.locked_levers is not None
                        else None,
                        "harness_fields": list(con.write_mask.harness_fields)
                        if con.write_mask.harness_fields is not None
                        else None,
                        "allow_harness": con.write_mask.allow_harness,
                        "allow_environment": con.write_mask.allow_environment,
                        "allow_model_route": con.write_mask.allow_model_route,
                        "allow_weights": con.write_mask.allow_weights,
                    }
                )
                if con.write_mask is not None
                else None,
                "sandbox": _prune_none(
                    {
                        "isolation": con.sandbox.isolation.value if con.sandbox.isolation else None,
                        "verifier_phase_gate": con.sandbox.verifier_phase_gate,
                        "network": con.sandbox.network.value if con.sandbox.network else None,
                        "egress_allowlist": list(con.sandbox.egress_allowlist)
                        if con.sandbox.egress_allowlist is not None
                        else None,
                    }
                )
                if con.sandbox is not None
                else None,
                "candidate": _prune_none(
                    {
                        "sensors": [
                            {
                                "constraint_id": s.constraint_id,
                                "sensor_id": s.sensor_id,
                                "comparator": s.comparator.value,
                                "threshold": s.threshold,
                                "missing_policy": s.missing_policy.value,
                            }
                            for s in con.candidate.sensors
                        ]
                        if con.candidate.sensors is not None
                        else None,
                        "format": _prune_none(
                            {
                                "characters_max": con.candidate.format.characters_max,
                                "required_placeholders": list(
                                    con.candidate.format.required_placeholders
                                )
                                if con.candidate.format.required_placeholders is not None
                                else None,
                                "parse_fail_rate_max": con.candidate.format.parse_fail_rate_max,
                            }
                        )
                        if con.candidate.format is not None
                        else None,
                    }
                )
                if con.candidate is not None
                else None,
            }
        )
        if con_doc:
            doc["constraints"] = con_doc

    if request.limits is not None:
        lim = request.limits
        lim_doc = _prune_none(
            {
                "cost_usd_max": lim.cost_usd_max,
                "llm_cost_usd_max": lim.llm_cost_usd_max,
                "sandbox_cost_usd_max": lim.sandbox_cost_usd_max,
                "wall_time_seconds_max": lim.wall_time_seconds_max,
                "pause_retention_seconds_max": lim.pause_retention_seconds_max,
                "tokens_max": lim.tokens_max,
                "evaluations_max": lim.evaluations_max,
                "target_score": lim.target_score,
                "plateau_seconds_max": lim.plateau_seconds_max,
                "stop_on_root_verified": lim.stop_on_root_verified,
                "requests_per_minute_max": lim.requests_per_minute_max,
                "tokens_per_minute_max": lim.tokens_per_minute_max,
                "evaluations_concurrent_max": lim.evaluations_concurrent_max,
                "retries_429_max": lim.retries_429_max,
                "per_resource": {
                    rk: _prune_none(
                        {
                            "cost_usd_max": rv.cost_usd_max,
                            "evaluations_max": rv.evaluations_max,
                            "sandbox_seconds_max": rv.sandbox_seconds_max,
                        }
                    )
                    for rk, rv in lim.per_resource.items()
                }
                if lim.per_resource is not None
                else None,
            }
        )
        if lim_doc:
            doc["limits"] = lim_doc

    if request.preferences is not None:
        pref = request.preferences
        pref_doc = _prune_none(
            {
                "posture": pref.posture.value if pref.posture else None,
                "explore_bias": pref.explore_bias.value if pref.explore_bias else None,
                "marginal_usd_per_point_max": pref.marginal_usd_per_point_max,
                "tradeoffs": {
                    "reward": pref.tradeoffs.reward,
                    "cost": pref.tradeoffs.cost,
                    "time": pref.tradeoffs.time,
                }
                if pref.tradeoffs is not None
                else None,
                "risk_tolerance": _prune_none(
                    {
                        "risk_aversion_lambda": pref.risk_tolerance.risk_aversion_lambda,
                        "commit_confidence": pref.risk_tolerance.commit_confidence,
                        "commit_delta_min": pref.risk_tolerance.commit_delta_min,
                    }
                )
                if pref.risk_tolerance is not None
                else None,
                "guidance": [
                    {"id": g.id, "priority": g.priority.value, "text": g.text}
                    for g in pref.guidance
                ]
                if pref.guidance is not None
                else None,
            }
        )
        if pref_doc:
            doc["preferences"] = pref_doc

    if request.affordances is not None:
        aff = request.affordances
        tspec = normalize_target_spec(aff.target) if aff.target is not None else None
        aff_doc = _prune_none(
            {
                "target": _prune_none(
                    {
                        "kind": tspec.kind.value,
                        "workspace": tspec.workspace,
                        "base_url": tspec.base_url,
                        "namespace": tspec.namespace,
                        "harness": tspec.harness,
                        "provider": tspec.provider,
                        "timeout_seconds": tspec.timeout_seconds,
                        "suite": tspec.suite,
                        "tasks": {k: dict(v) for k, v in tspec.tasks.items()}
                        if tspec.tasks
                        else None,
                        "seed_policy": dict(tspec.seed_policy) if tspec.seed_policy else None,
                        "seed_harness": dict(tspec.seed_harness) if tspec.seed_harness else None,
                        "pins": _prune_none(tspec.pins.to_dict()) if tspec.pins else None,
                    }
                )
                if tspec is not None
                else None,
                "compute": _prune_none(
                    {
                        "sandbox_backends": list(aff.compute.sandbox_backends)
                        if aff.compute.sandbox_backends is not None
                        else None,
                        "allow_gpu": aff.compute.allow_gpu,
                        "resources": [
                            {
                                "plugin": r.plugin,
                                "selection": dict(r.selection),
                                "evaluation_templates": list(r.evaluation_templates),
                            }
                            for r in aff.compute.resources
                        ]
                        if aff.compute.resources is not None
                        else None,
                    }
                )
                if aff.compute is not None
                else None,
                "context": _prune_none(
                    {
                        "files": list(aff.context.files)
                        if aff.context.files is not None
                        else None,
                        "bytes_max": aff.context.bytes_max,
                        "allow_search": aff.context.allow_search,
                    }
                )
                if aff.context is not None
                else None,
                "skills": _prune_none(
                    {
                        "paths": list(aff.skills.paths)
                        if aff.skills.paths is not None
                        else None,
                        "bundles": [b.to_dict(include_content=True) for b in aff.skills.bundles]
                        if aff.skills.bundles is not None
                        else None,
                        "bytes_max": aff.skills.bytes_max,
                        "allow_scripts": aff.skills.allow_scripts,
                    }
                )
                if aff.skills is not None
                else None,
                "tools": _prune_none(
                    {
                        "allow_web_search": aff.tools.allow_web_search,
                        "allow_shell_in_sandbox": aff.tools.allow_shell_in_sandbox,
                        "allow_index_search": aff.tools.allow_index_search,
                        "index_deep_max_charge_usd": aff.tools.index_deep_max_charge_usd,
                        "mcp_servers": list(aff.tools.mcp_servers)
                        if aff.tools.mcp_servers is not None
                        else None,
                    }
                )
                if aff.tools is not None
                else None,
                "lineage": _prune_none(
                    {
                        "continue_from": aff.lineage.continue_from,
                        "allow_checkpoint_fork": aff.lineage.allow_checkpoint_fork,
                    }
                )
                if aff.lineage is not None
                else None,
            }
        )
        if aff_doc:
            doc["affordances"] = aff_doc

    if request.communication is not None:
        com = request.communication
        com_doc = _prune_none(
            {
                "question_mode": com.question_mode.value if com.question_mode else None,
                "questions_max": com.questions_max,
                "question_timeout_seconds": com.question_timeout_seconds,
                "on_question_timeout": com.on_question_timeout.value
                if com.on_question_timeout
                else None,
                "allow_steering": com.allow_steering,
                "steering_delivery": com.steering_delivery.value if com.steering_delivery else None,
                "require_approval_for": [g.value for g in com.require_approval_for]
                if com.require_approval_for is not None
                else None,
                "reporting_level": com.reporting_level.value if com.reporting_level else None,
                "include_research_log": com.include_research_log,
            }
        )
        if com_doc:
            doc["communication"] = com_doc

    if request.proposer_guidance is not None:
        from ..proposer_guidance import normalize_proposer_guidance

        pg_spec = normalize_proposer_guidance(request.proposer_guidance)
        if pg_spec is not None:
            doc["proposer_guidance"] = pg_spec.to_dict()

    if request.execution_override is not None:
        ov = request.execution_override
        ov_doc = _prune_none(
            {
                "optimizer_type": ov.optimizer_type.value if ov.optimizer_type is not None else None,
                "engine_family": ov.engine_family,
                "algorithm": ov.algorithm,
                "topology": ov.topology,
                "workers": ov.workers,
                "agent_timeout_seconds": ov.agent_timeout_seconds,
                "model_pool": list(ov.model_pool) if ov.model_pool is not None else None,
                "reasoning_effort": ov.reasoning_effort,
                "sandbox_placement": _prune_none(
                    {
                        "topology": ov.sandbox_placement.topology,
                        "lease_scope": ov.sandbox_placement.lease_scope,
                        "batch_size": ov.sandbox_placement.batch_size,
                        "cpus": ov.sandbox_placement.cpus,
                        "memory_mb": ov.sandbox_placement.memory_mb,
                    }
                )
                if ov.sandbox_placement is not None
                else None,
                "allow_topology_skill_override": True if ov.allow_topology_skill_override else None,
                "controller_options": dict(ov.controller_options)
                if ov.controller_options is not None
                else None,
                "executor_route": {"provider": ov.executor_route.provider, "model": ov.executor_route.model}
                if ov.executor_route is not None
                else None,
                "verifier_route": {"provider": ov.verifier_route.provider, "model": ov.verifier_route.model}
                if ov.verifier_route is not None
                else None,
                "require_separate_verifier": ov.require_separate_verifier,
            }
        )
        if ov_doc:
            doc["execution_override"] = ov_doc

    return doc
