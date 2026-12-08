"""Isolated edge migration adapters from legacy v1 configs and ``synth-v1`` v1.43 ``LaunchRequest``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Optional

from ..autoresearch.request import OptimizationRequest
from ..config_toml.schema import OptimizerConfig
from .errors import Money, RequestRefusalError
from .pillars import (
    Affordances,
    AggregationMode,
    AllowOnly,
    CandidateConstraints,
    Comparator,
    ComputeAffordances,
    Constraints,
    ContextAffordances,
    Domicile,
    Exclude,
    ExecutionMode,
    ExecutionOverride,
    FormatConstraints,
    Guidance,
    GuidancePriority,
    Limits,
    LineageAffordances,
    MetricDirection,
    ObjectiveMetric,
    Objectives,
    Preferences,
    ResourceGrant,
    RoutingConstraints,
    RunRequest,
    SandboxPlacementOverride,
    Scoring,
    ScoringMode,
    SensorConstraint,
    TargetKind,
    TargetSpec,
    ToolAffordances,
    WriteMask,
)

__all__ = [
    "from_legacy_document",
    "from_legacy_launch_request",
    "from_legacy_optimization_request",
    "from_legacy_optimizer_config",
]


def _float_to_exact_money(value: float, *, field: str) -> str:
    return Money.parse(Decimal(str(round(float(value), 6))), field=field, allow_zero=True).amount


def from_legacy_optimizer_config(cfg: OptimizerConfig) -> RunRequest:
    """Convert a v1 ``OptimizerConfig`` into a ``RunRequest`` without dropping pillars."""
    kind_map = {
        "python_callback": TargetKind.CALLBACK,
        "callback": TargetKind.CALLBACK,
        "container": TargetKind.CONTAINER,
        "http": TargetKind.CONTAINER,
        "harbor": TargetKind.HARBOR,
        "workspace": TargetKind.WORKSPACE,
    }
    tkind = kind_map.get(cfg.target.kind.strip().lower(), TargetKind.WORKSPACE)
    tspec = TargetSpec(
        kind=tkind,
        workspace=cfg.target.workspace,
        base_url=cfg.target.base_url,
        namespace=cfg.target.namespace,
        harness=cfg.target.harness,
        provider=cfg.target.provider,
        timeout_seconds=cfg.target.timeout_seconds,
        suite=cfg.target.suite or ("callback" if tkind is TargetKind.CALLBACK else cfg.target.workspace or "classic"),
    )

    sensor_constraints: list[SensorConstraint] = []
    metrics: list[ObjectiveMetric] = []
    for spec in cfg.objectives.objectives:
        metrics.append(
            ObjectiveMetric(
                sensor_id=spec.name,
                direction=MetricDirection(spec.direction.value),
                weight=spec.weight,
            )
        )
        if spec.min_value is not None:
            sensor_constraints.append(
                SensorConstraint(
                    constraint_id=f"{spec.name}-min",
                    sensor_id=spec.name,
                    comparator=Comparator.GE,
                    threshold=spec.min_value,
                )
            )
        if spec.max_value is not None:
            sensor_constraints.append(
                SensorConstraint(
                    constraint_id=f"{spec.name}-max",
                    sensor_id=spec.name,
                    comparator=Comparator.LE,
                    threshold=spec.max_value,
                )
            )

    wm = cfg.policy.write_mask
    guidelines = cfg.proposer.guidelines
    fmt = FormatConstraints(
        characters_max=guidelines.max_chars,
        required_placeholders=guidelines.required_placeholders or None,
        parse_fail_rate_max=cfg.scoring.rubric.max_parse_fail_rate if cfg.scoring.mode.value != "verifier" else None,
    )
    guidance_items = tuple(
        Guidance(id=f"rule-{idx + 1}", text=rule, priority=GuidancePriority.SHOULD)
        for idx, rule in enumerate(guidelines.rules)
    ) or None

    ar = cfg.autoresearch
    sw = cfg.swarm
    if cfg.target.kind == "synthetic":
        exec_mode = ExecutionMode.SYNTHETIC
    else:
        exec_mode = ExecutionMode.LOOPBACK if (ar and ar.loopback) else ExecutionMode.LIVE
    model_pool: Optional[tuple[str, ...]] = None
    if ar and ar.models:
        model_pool = ar.models
    elif cfg.proposer.model:
        model_pool = (cfg.proposer.model,)

    override = ExecutionOverride(
        engine_family=cfg.optimizer_type.value,
        algorithm=cfg.algorithm,
        topology=(sw.topology if sw and sw.topology else (ar.topology if ar else None)),
        workers=(sw.workers if sw and sw.workers is not None else (ar.workers if ar else None)),
        agent_timeout_seconds=ar.agent_timeout_sec if ar else None,
        model_pool=model_pool,
        reasoning_effort=(ar.effort if ar and ar.effort else cfg.proposer.effort),
        controller_options=dict(sw.options) if sw and sw.options else None,
    )

    return RunRequest(
        execution_mode=exec_mode,
        random_seed=cfg.seed,
        objectives=Objectives(
            aggregation=AggregationMode(cfg.objectives.aggregation.value),
            primary=cfg.objectives.primary,
            metrics=tuple(metrics),
            scoring=Scoring(
                mode=ScoringMode(cfg.scoring.mode.value),
                verifier_weight=cfg.scoring.verifier.weight,
                rubric_weight=cfg.scoring.rubric.weight,
            ),
            python_callable=cfg.objectives.callable_ref,
        ),
        constraints=Constraints(
            routing=RoutingConstraints(
                providers=AllowOnly(cfg.proposer.provider) if cfg.proposer.provider else None,
            )
            if cfg.proposer.provider
            else None,
            write_mask=WriteMask(
                mutable_levers=wm.mutable_levers or None,
                locked_levers=wm.locked_levers or None,
                harness_fields=wm.harness_fields or None,
                allow_harness=wm.allow_harness,
                allow_environment=wm.allow_environment,
                allow_model_route=wm.allow_model_route,
                allow_weights=wm.allow_weights,
            ),
            candidate=CandidateConstraints(
                sensors=tuple(sensor_constraints) or None,
                format=fmt,
            ),
        ),
        limits=Limits(
            cost_usd_max=_float_to_exact_money(cfg.stop.cap_usd, field="limits.cost_usd_max"),
            wall_time_seconds_max=int(cfg.stop.max_wall_seconds) if cfg.stop.max_wall_seconds else None,
            evaluations_max=cfg.stop.max_metric_calls,
            target_score=cfg.stop.target_score,
            stop_on_root_verified=ar.stop_on_root_verified if ar else None,
            requests_per_minute_max=cfg.limits.max_rpm,
            tokens_per_minute_max=cfg.limits.max_tpm,
            evaluations_concurrent_max=cfg.limits.rollout_parallelism,
            retries_429_max=cfg.limits.max_retries_429,
        ),
        preferences=Preferences(guidance=guidance_items) if guidance_items else None,
        affordances=Affordances(
            target=tspec,
            compute=ComputeAffordances(sandbox_backends=(ar.sandbox,) if ar and ar.sandbox else None),
            context=ContextAffordances(
                files=cfg.proposer.context.files or None,
                bytes_max=cfg.proposer.context.max_total_bytes,
                allow_search=cfg.proposer.context.allow_search,
            )
            if cfg.proposer.context.files
            else None,
            tools=ToolAffordances(allow_shell_in_sandbox=cfg.optimizer_type.value == "autoresearch"),
        ),
        execution_override=override,
        source_path=cfg.source_path,
    )


def from_legacy_optimization_request(req: OptimizationRequest) -> RunRequest:
    """Convert a v1 ``OptimizationRequest`` into a ``RunRequest``."""
    kind_map = {
        "suite": TargetKind.WORKSPACE,
        "workspace": TargetKind.WORKSPACE,
        "harbor": TargetKind.HARBOR,
        "container": TargetKind.CONTAINER,
        "callback": TargetKind.CALLBACK,
    }
    tkind = kind_map.get(req.target_kind, TargetKind.WORKSPACE)
    tspec = TargetSpec(
        kind=tkind,
        workspace=str(req.target_workspace) if req.target_workspace else None,
        base_url=req.target_url,
        suite=req.suite,
        tasks=dict(req.target_tasks) or None,
        seed_policy=dict(req.seed_policy) or None,
    )
    return RunRequest(
        execution_mode=ExecutionMode.LOOPBACK if req.loopback else ExecutionMode.LIVE,
        experimental=req.experimental,
        limits=Limits(
            cost_usd_max=_float_to_exact_money(req.max_cost_usd, field="limits.cost_usd_max"),
            wall_time_seconds_max=max(1, int(req.max_wall_seconds)),
            tokens_max=req.max_tokens,
            stop_on_root_verified=req.stop_on_root_verified,
        ),
        affordances=Affordances(
            target=tspec,
            compute=ComputeAffordances(sandbox_backends=(req.sandbox_provider,)),
            tools=ToolAffordances(allow_shell_in_sandbox=True),
        ),
        execution_override=ExecutionOverride(
            engine_family="autoresearch",
            algorithm=req.canonical_algorithm_id,
            topology=req.topology,
            workers=req.workers,
            agent_timeout_seconds=req.agent_timeout_sec,
            model_pool=req.models,
            reasoning_effort=req.effort,
            sandbox_placement=SandboxPlacementOverride(
                topology=req.sandbox_topology,
                lease_scope=req.sandbox_lease_scope,
                batch_size=req.sandbox_batch_size,
            ),
            controller_options=dict(req.topology_options) or None,
        ),
        source_path=req.source_path,
    )


def from_legacy_document(
    doc: Mapping[str, object],
    *,
    source_path: Optional[Path] = None,
    base_dir: Optional[Path] = None,
) -> RunRequest:
    """Dispatch legacy TOML/JSON document to the matching v1 edge adapter."""
    if doc.get("schema_version") == "hillclimb.optimizer.v1" or (
        "algorithm" in doc and "request" not in doc and doc.get("schema") != "hillclimb.autoresearch_request.v1"
    ):
        cfg = OptimizerConfig.from_mapping(doc, base_dir=base_dir, source_path=source_path)
        return from_legacy_optimizer_config(cfg)
    legacy_req = OptimizationRequest.from_mapping(doc, source_path=source_path)
    return from_legacy_optimization_request(legacy_req)


def from_legacy_launch_request(body: Mapping[str, object]) -> RunRequest:
    """Losslessly adapt a ``synth-v1`` v1.43 ``LaunchRequest`` HTTP payload into ``RunRequest``."""
    raw_labels = body.get("labels")
    labels: Optional[dict[str, str]] = None
    if isinstance(raw_labels, Mapping):
        labels = {}
        for k, v in raw_labels.items():
            key_s = str(k)
            if key_s.strip().lower().startswith("hillclimb."):
                raise RequestRefusalError(
                    f"Label {key_s!r} uses reserved 'hillclimb.*' namespace; control smuggling is forbidden",
                    code="reserved_label_namespace",
                    field=f"labels.{key_s}",
                )
            labels[key_s] = str(v)

    synthetic = bool(body.get("synthetic", False))
    exec_mode = ExecutionMode.SYNTHETIC if synthetic else ExecutionMode.LIVE

    max_charge = body.get("maximum_charge")
    cost_str: Optional[str] = None
    if isinstance(max_charge, Mapping) and max_charge.get("amount") is not None:
        cost_str = Money.parse(max_charge["amount"], field="maximum_charge.amount").amount
    elif isinstance(max_charge, str):
        cost_str = Money.parse(max_charge, field="maximum_charge").amount
    elif synthetic:
        cost_str = "0"

    wall_raw = body.get("wall_time_seconds")
    wall_sec = int(wall_raw) if type(wall_raw) is int and wall_raw >= 1 else None

    domicile_map = {
        "us": Domicile.US_ONLY,
        "us_only": Domicile.US_ONLY,
        "us_or_eu": Domicile.US_OR_EUROPE,
        "us_or_europe": Domicile.US_OR_EUROPE,
        "unrestricted": Domicile.UNRESTRICTED,
    }
    raw_dom = str(body.get("domicile_requirement") or "").strip().lower()
    domicile = domicile_map.get(raw_dom) if raw_dom else None

    routing: Optional[RoutingConstraints] = None
    raw_routing = body.get("routing")
    if isinstance(raw_routing, Mapping):
        prov_filter = None
        if isinstance(raw_routing.get("allowed_providers"), Sequence) and raw_routing["allowed_providers"]:
            prov_filter = AllowOnly([str(p) for p in raw_routing["allowed_providers"]])  # type: ignore[arg-type]
        elif isinstance(raw_routing.get("excluded_providers"), Sequence) and raw_routing["excluded_providers"]:
            prov_filter = Exclude([str(p) for p in raw_routing["excluded_providers"]])  # type: ignore[arg-type]
        mod_filter = None
        if isinstance(raw_routing.get("allowed_models"), Sequence) and raw_routing["allowed_models"]:
            mod_filter = AllowOnly([str(m) for m in raw_routing["allowed_models"]])  # type: ignore[arg-type]
        elif isinstance(raw_routing.get("excluded_models"), Sequence) and raw_routing["excluded_models"]:
            mod_filter = Exclude([str(m) for m in raw_routing["excluded_models"]])  # type: ignore[arg-type]
        if prov_filter or mod_filter:
            routing = RoutingConstraints(providers=prov_filter, models=mod_filter)

    guidance_items: list[Guidance] = []
    raw_guidance = body.get("guidance")
    if isinstance(raw_guidance, Sequence) and not isinstance(raw_guidance, (str, bytes)):
        for idx, item in enumerate(raw_guidance):
            if isinstance(item, Mapping) and item.get("text"):
                gid = str(item.get("id") or f"guidance-{idx + 1}")
                prio_s = str(item.get("priority") or "should").lower()
                prio = GuidancePriority.NICE if prio_s == "nice" else GuidancePriority.SHOULD
                guidance_items.append(Guidance(id=gid, text=str(item["text"]), priority=prio))
    elif isinstance(raw_guidance, str) and raw_guidance.strip():
        guidance_items.append(Guidance(id="caller-guidance", text=raw_guidance.strip()))

    resources: list[ResourceGrant] = []
    raw_resources = body.get("resources")
    if isinstance(raw_resources, Sequence) and not isinstance(raw_resources, (str, bytes)):
        for r in raw_resources:
            if isinstance(r, Mapping) and r.get("plugin"):
                resources.append(
                    ResourceGrant(
                        plugin=str(r["plugin"]),
                        selection=dict(r["selection"]) if isinstance(r.get("selection"), Mapping) else {},
                        evaluation_templates=tuple(str(t) for t in r.get("evaluation_templates", ()) if t),
                    )
                )

    raw_target = body.get("target")
    tspec: Optional[TargetSpec] = None
    if isinstance(raw_target, Mapping):
        tkind_s = str(raw_target.get("kind") or ("container" if raw_target.get("base_url") else "workspace")).lower()
        tspec = TargetSpec(
            kind=TargetKind(tkind_s) if tkind_s in {k.value for k in TargetKind} else TargetKind.WORKSPACE,
            workspace=str(raw_target["workspace"]) if raw_target.get("workspace") else None,
            base_url=str(raw_target["base_url"]) if raw_target.get("base_url") else None,
            suite=str(raw_target.get("suite") or "classic"),
        )
    elif not body.get("continue_from"):
        suite_name = str(body.get("suite") or "cybernetics-rs-classic")
        tspec = TargetSpec(kind=TargetKind.WORKSPACE, suite=suite_name)

    continue_from = str(body["continue_from"]) if body.get("continue_from") else None
    return RunRequest(
        execution_mode=exec_mode,
        experimental=body.get("experimental") is True,
        operation_id=str(body["operation_id"]) if body.get("operation_id") else None,
        labels=labels,
        constraints=Constraints(domicile=domicile, routing=routing) if (domicile or routing) else None,
        limits=Limits(cost_usd_max=cost_str, wall_time_seconds_max=wall_sec),
        preferences=Preferences(guidance=tuple(guidance_items)) if guidance_items else None,
        affordances=Affordances(
            target=tspec,
            compute=ComputeAffordances(resources=tuple(resources)) if resources else None,
            tools=ToolAffordances(allow_shell_in_sandbox=True),
            lineage=LineageAffordances(continue_from=continue_from) if continue_from else None,
        ),
    )
