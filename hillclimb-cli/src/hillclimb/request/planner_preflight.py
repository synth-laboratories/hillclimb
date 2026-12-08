"""5-layer precedence resolution and aggregated Org Policy Gate preflight checks."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Optional

from ..autoresearch.pricing import FORBIDDEN_MODELS
from ..autoresearch.topologies import get_topology
from ..config_toml.write_mask import WriteMaskConfig
from ..program import LeverOperation, Program
from .errors import Money, RefusalItem, RequestRefusalError
from .model_routes import model_route_from_id
from .pillars import (
    Affordances,
    AggregationMode,
    AllowOnly,
    Constraints,
    Domicile,
    Exclude,
    ExecutionMode,
    ExploreBias,
    IsolationFloor,
    Limits,
    MetricDirection,
    NetworkPolicy,
    ObjectiveMetric,
    Objectives,
    Posture,
    Preferences,
    ResolutionSource,
    RunRequest,
    TargetKind,
    TargetSpec,
    Tradeoffs,
    WriteMask,
    normalize_target_spec,
)
from .plan_types import DEFAULT_MODEL_CATALOG, DEFAULT_SANDBOX_BACKENDS, ModelCandidate
from .skills import DEFAULT_SKILL_BYTES_MAX, SkillBundle, resolve_skill_catalog

__all__ = ["PreflightResolvedInputs", "run_admission_preflight"]


@dataclass(frozen=True, slots=True)
class PreflightResolvedInputs:
    target_spec: Optional[TargetSpec]
    continue_from: Optional[str]
    cost_money: Money
    wall_seconds: int
    pause_retention: int
    rpm_max: int
    tpm_max: int
    evals_concurrent: int
    retries_429: int
    plateau_sec: int
    stop_root: bool
    resolved_primary: str
    resolved_objectives: Objectives
    resolved_wm: WriteMaskConfig
    isolation: IsolationFloor
    network: NetworkPolicy
    verifier_gate: bool
    posture: Posture
    explore_bias: ExploreBias
    tradeoffs: Tradeoffs
    allow_shell: bool
    allow_web: bool
    allow_index: bool
    index_deep_max_charge_usd_micros: int
    allow_skill_scripts: bool
    resolved_skills: tuple[SkillBundle, ...]
    surviving_models: tuple[ModelCandidate, ...]
    sandbox_backend: str
    sources: dict[str, ResolutionSource]


# Core's Index Deep admission bounds (index-tariff-2026-12-02): the admitted maximum
# charge is at least $0.25 and at most $5.00. Refusing here keeps an unadmittable cap
# from reaching Core after the run has reserved funds.
INDEX_DEEP_MIN_CHARGE_USD_MICROS = 250_000
INDEX_DEEP_MAX_CHARGE_USD_MICROS = 5_000_000
_INDEX_DEEP_FIELD = "affordances.tools.index_deep_max_charge_usd"


def _resolve_index_deep_cap(
    raw: Optional[str],
    *,
    allow_index: bool,
    cost_money: Money,
    violations: list[RefusalItem],
) -> int:
    """Resolve the Index Deep opt-in cap in USD micros; 0 means Deep is not granted."""
    if raw is None:
        return 0
    try:
        cap = Money.parse(raw, field=_INDEX_DEEP_FIELD, allow_zero=False)
    except RequestRefusalError as exc:
        violations.extend(exc.violations)
        return 0
    if not allow_index:
        violations.append(
            RefusalItem(
                code="index_deep_requires_index_search",
                field=_INDEX_DEEP_FIELD,
                message="Index Deep needs affordances.tools.allow_index_search = true",
            )
        )
    elif cap.usd_micros < INDEX_DEEP_MIN_CHARGE_USD_MICROS:
        violations.append(
            RefusalItem(
                code="index_deep_max_charge_below_minimum",
                field=_INDEX_DEEP_FIELD,
                message=f"{cap.amount} USD is below the Index Deep minimum of 0.25 USD",
            )
        )
    elif cap.usd_micros > INDEX_DEEP_MAX_CHARGE_USD_MICROS:
        violations.append(
            RefusalItem(
                code="index_deep_max_charge_above_ceiling",
                field=_INDEX_DEEP_FIELD,
                message=f"{cap.amount} USD is above the Index Deep ceiling of 5.00 USD",
            )
        )
    elif cost_money.usd_micros > 0 and cap.usd_micros > cost_money.usd_micros:
        violations.append(
            RefusalItem(
                code="index_deep_charge_exceeds_bound",
                field=_INDEX_DEEP_FIELD,
                message=f"{cap.amount} USD exceeds limits.cost_usd_max ({cost_money.amount})",
            )
        )
    else:
        return cap.usd_micros
    return 0


def _domicile_satisfied(required: Domicile, candidate_domicile: Domicile) -> bool:
    if required is Domicile.UNRESTRICTED:
        return True
    if required is Domicile.US_OR_EUROPE:
        return candidate_domicile in (Domicile.US_ONLY, Domicile.US_OR_EUROPE)
    return candidate_domicile is Domicile.US_ONLY


def _filter_matches(
    value: str, rule: AllowOnly | Exclude | None, *, substring_match: bool = False
) -> bool:
    if rule is None:
        return True
    low = value.lower()
    if isinstance(rule, AllowOnly):
        return any(
            (item.lower() in low if substring_match else low == item.lower()) for item in rule.items
        )
    return not any(
        (item.lower() in low if substring_match else low == item.lower()) for item in rule.items
    )


def _contains_forbidden_model(model_id: str) -> bool:
    low = model_id.lower()
    return any(banned in low for banned in FORBIDDEN_MODELS)


def run_admission_preflight(
    eff_req: RunRequest,
    *,
    program: Optional[Program],
    available_models: Optional[Sequence[ModelCandidate]],
    available_sandboxes: Optional[Sequence[str]],
    topology_skills: Sequence[SkillBundle],
    base_dir: Optional[Path],
    org_cost_tranche_usd_max: str | Decimal | Money | None,
) -> PreflightResolvedInputs:
    """Resolve defaults/program derivations and raise aggregated ``RequestRefusalError`` on violations."""
    sources: dict[str, ResolutionSource] = {}
    violations: list[RefusalItem] = []

    aff = eff_req.affordances or Affordances()
    lim = eff_req.limits or Limits()
    con = eff_req.constraints or Constraints()
    pref = eff_req.preferences or Preferences()
    ov = eff_req.execution_override

    continue_from = aff.lineage.continue_from if aff.lineage is not None else None
    target_spec: Optional[TargetSpec] = None
    if aff.target is not None:
        target_spec = normalize_target_spec(aff.target)
        sources["affordances.target"] = ResolutionSource.CALLER_EXPLICIT
    elif continue_from is None:
        violations.append(
            RefusalItem(
                code="missing_target",
                field="affordances.target",
                message="RunRequest requires affordances.target (or affordances.lineage.continue_from)",
            )
        )

    if lim.cost_usd_max is not None:
        cost_money = Money.parse(lim.cost_usd_max, field="limits.cost_usd_max")
        sources["limits.cost_usd_max"] = ResolutionSource.CALLER_EXPLICIT
        if eff_req.execution_mode is ExecutionMode.LIVE and cost_money.usd_micros <= 0:
            violations.append(
                RefusalItem(
                    code="missing_live_cost_limit",
                    field="limits.cost_usd_max",
                    message="limits.cost_usd_max must be > 0 when execution_mode='live'",
                )
            )
    elif eff_req.execution_mode is ExecutionMode.LIVE:
        cost_money = Money.from_usd_micros(0)
        violations.append(
            RefusalItem(
                code="missing_live_cost_limit",
                field="limits.cost_usd_max",
                message="limits.cost_usd_max is required when execution_mode='live'",
            )
        )
    else:
        cost_money = Money.from_usd_micros(0)
        sources["limits.cost_usd_max"] = ResolutionSource.SCHEMA_DEFAULT

    if org_cost_tranche_usd_max is not None and eff_req.execution_mode is ExecutionMode.LIVE:
        tranche = Money.parse(org_cost_tranche_usd_max, field="org_cost_tranche_usd_max")
        if cost_money.usd_micros > tranche.usd_micros:
            violations.append(
                RefusalItem(
                    code="exceeds_org_cost_tranche",
                    field="limits.cost_usd_max",
                    message=f"limits.cost_usd_max ({cost_money.amount}) exceeds authorized tranche ({tranche.amount})",
                )
            )

    def _dflt_int(val: Optional[int], default: int, key: str) -> int:
        sources[key] = (
            ResolutionSource.CALLER_EXPLICIT if val is not None else ResolutionSource.SCHEMA_DEFAULT
        )
        return val if val is not None else default

    wall_seconds = _dflt_int(lim.wall_time_seconds_max, 1800, "limits.wall_time_seconds_max")
    pause_retention = _dflt_int(
        lim.pause_retention_seconds_max, 3600, "limits.pause_retention_seconds_max"
    )
    rpm_max = _dflt_int(lim.requests_per_minute_max, 600, "limits.requests_per_minute_max")
    tpm_max = _dflt_int(lim.tokens_per_minute_max, 4_000_000, "limits.tokens_per_minute_max")
    evals_concurrent = _dflt_int(
        lim.evaluations_concurrent_max, 16, "limits.evaluations_concurrent_max"
    )
    retries_429 = _dflt_int(lim.retries_429_max, 3, "limits.retries_429_max")
    plateau_sec = _dflt_int(lim.plateau_seconds_max, 300, "limits.plateau_seconds_max")
    stop_root = lim.stop_on_root_verified if lim.stop_on_root_verified is not None else True
    sources["limits.stop_on_root_verified"] = (
        ResolutionSource.CALLER_EXPLICIT
        if lim.stop_on_root_verified is not None
        else ResolutionSource.SCHEMA_DEFAULT
    )

    raw_obj = eff_req.objectives
    if raw_obj is not None and raw_obj.metrics is not None:
        resolved_metrics = raw_obj.metrics
        sources["objectives.metrics"] = ResolutionSource.CALLER_EXPLICIT
    elif program is not None:
        prog_dir = MetricDirection(program.objective.direction.value)
        resolved_metrics = (
            ObjectiveMetric(sensor_id=program.objective.sensor, direction=prog_dir, weight=1.0),
        )
        sources["objectives.metrics"] = ResolutionSource.PROGRAM_DERIVED
    else:
        primary_hint = raw_obj.primary if raw_obj and raw_obj.primary else "reward"
        resolved_metrics = (
            ObjectiveMetric(sensor_id=primary_hint, direction=MetricDirection.MAXIMIZE, weight=1.0),
        )
        sources["objectives.metrics"] = (
            ResolutionSource.CALLER_EXPLICIT
            if (raw_obj and raw_obj.primary)
            else ResolutionSource.SCHEMA_DEFAULT
        )

    if program is not None:
        known_sensors = {s.id for s in program.sensors}
        for m in resolved_metrics:
            if m.sensor_id not in known_sensors:
                violations.append(
                    RefusalItem(
                        code="undefined_objective_sensor",
                        field="objectives.metrics",
                        message=f"Objective sensor {m.sensor_id!r} is not declared in target /program",
                    )
                )
        if con.candidate and con.candidate.sensors:
            for sc in con.candidate.sensors:
                if sc.sensor_id not in known_sensors:
                    violations.append(
                        RefusalItem(
                            code="undefined_constraint_sensor",
                            field="constraints.candidate.sensors",
                            message=f"Constraint sensor {sc.sensor_id!r} is not declared in target /program",
                        )
                    )

    resolved_agg = (
        raw_obj.aggregation
        if (raw_obj and raw_obj.aggregation is not None)
        else AggregationMode.CONSTRAINED_ARGMAX
    )
    sources["objectives.aggregation"] = (
        ResolutionSource.CALLER_EXPLICIT
        if (raw_obj and raw_obj.aggregation is not None)
        else ResolutionSource.SCHEMA_DEFAULT
    )
    resolved_primary = (
        raw_obj.primary
        if (raw_obj and raw_obj.primary is not None)
        else resolved_metrics[0].sensor_id
    )
    sources["objectives.primary"] = (
        ResolutionSource.CALLER_EXPLICIT
        if (raw_obj and raw_obj.primary is not None)
        else sources["objectives.metrics"]
    )
    resolved_objectives = Objectives(
        goal=raw_obj.goal if raw_obj else None,
        aggregation=resolved_agg,
        primary=resolved_primary,
        metrics=resolved_metrics,
        scoring=raw_obj.scoring if raw_obj else None,
        python_callable=raw_obj.python_callable if raw_obj else None,
    )

    caller_wm = con.write_mask
    if caller_wm is not None:
        resolved_wm = caller_wm.to_write_mask_config()
        sources["constraints.write_mask"] = ResolutionSource.CALLER_EXPLICIT
    elif program is not None:
        prompt_levers = tuple(
            lv.id
            for lv in program.levers
            if lv.operation is LeverOperation.REPLACE_TEXT and lv.write_mask_axis != "readonly"
        )
        source_levers = tuple(
            lv.binding
            for lv in program.levers
            if lv.operation
            in (LeverOperation.REPLACE_SOURCE_FILE, LeverOperation.APPLY_SOURCE_DIFF)
        )
        resolved_wm = WriteMask(
            mutable_levers=prompt_levers or None,
            harness_fields=source_levers or None,
            allow_harness=bool(source_levers),
        ).to_write_mask_config()
        sources["constraints.write_mask"] = ResolutionSource.PROGRAM_DERIVED
    else:
        is_code_target = target_spec is not None and target_spec.kind in (
            TargetKind.HARBOR,
            TargetKind.WORKSPACE,
        )
        resolved_wm = WriteMaskConfig(
            mutable_levers=(), restrict_to_mutable=False, allow_harness=is_code_target
        )
        sources["constraints.write_mask"] = ResolutionSource.SCHEMA_DEFAULT

    sb_con = con.sandbox
    isolation = (
        sb_con.isolation if (sb_con and sb_con.isolation is not None) else IsolationFloor.ISOLATED
    )
    sources["constraints.sandbox.isolation"] = (
        ResolutionSource.CALLER_EXPLICIT
        if (sb_con and sb_con.isolation is not None)
        else ResolutionSource.SCHEMA_DEFAULT
    )
    network = (
        sb_con.network if (sb_con and sb_con.network is not None) else NetworkPolicy.PROXY_ONLY
    )
    sources["constraints.sandbox.network"] = (
        ResolutionSource.CALLER_EXPLICIT
        if (sb_con and sb_con.network is not None)
        else ResolutionSource.SCHEMA_DEFAULT
    )
    verifier_gate = (
        sb_con.verifier_phase_gate
        if (sb_con and sb_con.verifier_phase_gate is not None)
        else True
    )
    sources["constraints.sandbox.verifier_phase_gate"] = (
        ResolutionSource.CALLER_EXPLICIT
        if (sb_con and sb_con.verifier_phase_gate is not None)
        else ResolutionSource.SCHEMA_DEFAULT
    )

    posture = pref.posture if pref.posture is not None else Posture.BALANCED
    sources["preferences.posture"] = (
        ResolutionSource.CALLER_EXPLICIT
        if pref.posture is not None
        else ResolutionSource.SCHEMA_DEFAULT
    )
    if pref.tradeoffs is not None:
        tradeoffs = pref.tradeoffs.normalized()
        sources["preferences.tradeoffs"] = ResolutionSource.CALLER_EXPLICIT
    else:
        tradeoffs = Tradeoffs.for_posture(posture)
        sources["preferences.tradeoffs"] = sources["preferences.posture"]
    explore_bias = pref.explore_bias if pref.explore_bias is not None else ExploreBias.BALANCED
    sources["preferences.explore_bias"] = (
        ResolutionSource.CALLER_EXPLICIT
        if pref.explore_bias is not None
        else ResolutionSource.SCHEMA_DEFAULT
    )

    tools = aff.tools
    default_shell = target_spec is not None and target_spec.kind in (
        TargetKind.HARBOR,
        TargetKind.WORKSPACE,
    )
    allow_shell = (
        tools.allow_shell_in_sandbox
        if (tools and tools.allow_shell_in_sandbox is not None)
        else default_shell
    )
    sources["affordances.tools.allow_shell_in_sandbox"] = (
        ResolutionSource.CALLER_EXPLICIT
        if (tools and tools.allow_shell_in_sandbox is not None)
        else ResolutionSource.SCHEMA_DEFAULT
    )
    allow_web = (
        bool(tools.allow_web_search) if (tools and tools.allow_web_search is not None) else False
    )
    allow_index = (
        bool(tools.allow_index_search)
        if (tools and tools.allow_index_search is not None)
        else False
    )
    index_deep_micros = _resolve_index_deep_cap(
        tools.index_deep_max_charge_usd if tools else None,
        allow_index=allow_index,
        cost_money=cost_money,
        violations=violations,
    )

    sk_aff = aff.skills
    allow_skill_scripts = (
        bool(sk_aff.allow_scripts) if (sk_aff and sk_aff.allow_scripts is not None) else False
    )
    root_dir = base_dir or (
        eff_req.source_path.parent if eff_req.source_path is not None else Path.cwd()
    )
    resolved_skills, skill_violations = resolve_skill_catalog(
        paths=sk_aff.paths or () if sk_aff else (),
        bundles=sk_aff.bundles or () if sk_aff else (),
        bytes_max=sk_aff.bytes_max
        if (sk_aff and sk_aff.bytes_max is not None)
        else DEFAULT_SKILL_BYTES_MAX,
        allow_scripts=allow_skill_scripts,
        allow_shell_in_sandbox=allow_shell,
        topology_skills=topology_skills,
        allow_topology_override=bool(ov and ov.allow_topology_skill_override),
        base_dir=root_dir,
    )
    violations.extend(skill_violations)

    domicile = con.domicile if con.domicile is not None else Domicile.UNRESTRICTED
    routing = con.routing
    if routing and isinstance(routing.providers, AllowOnly):
        violations.extend(
            _unapproved_provider_violations(routing.providers.items, "constraints.routing.providers")
        )
    if routing and isinstance(routing.models, AllowOnly):
        for m in routing.models.items:
            if _contains_forbidden_model(m):
                violations.append(
                    RefusalItem(
                        code="forbidden_model",
                        field="constraints.routing.models",
                        message=f"Model {m!r} is disabled by org policy ({', '.join(FORBIDDEN_MODELS)})",
                    )
                )
    if ov and ov.model_pool:
        for m in ov.model_pool:
            if _contains_forbidden_model(m):
                violations.append(
                    RefusalItem(
                        code="forbidden_model",
                        field="execution_override.model_pool",
                        message=f"Model {m!r} is disabled by org policy ({', '.join(FORBIDDEN_MODELS)})",
                    )
                )

    catalog = tuple(available_models) if available_models is not None else DEFAULT_MODEL_CATALOG
    if ov and ov.model_pool:
        # Derive each pinned entry's provider exactly as the planner routes it
        # (`model_route_from_id`): `chatgpt/` and `codex/` are the ChatGPT subscription; a
        # bare id takes its catalog provider, or names none.
        catalog_providers = {c.model_id: c.provider for c in catalog}
        pool_providers = [
            route.provider.lower()
            for route in (
                model_route_from_id(m, catalog_provider=catalog_providers.get(m)) for m in ov.model_pool
            )
            if route.provider
        ]
        violations.extend(
            _unapproved_provider_violations(pool_providers, "execution_override.model_pool")
        )
    domicile_filtered = [
        c
        for c in catalog
        if not _contains_forbidden_model(c.model_id) and _domicile_satisfied(domicile, c.domicile)
    ]
    if not domicile_filtered:
        violations.append(
            RefusalItem(
                code="unsatisfiable_domicile",
                field="constraints.domicile",
                message=f"No available models satisfy domicile={domicile.value!r}",
            )
        )
    surviving_models = [
        c
        for c in domicile_filtered
        if _filter_matches(c.provider, routing.providers if routing else None)
        and _filter_matches(c.model_id, routing.models if routing else None, substring_match=True)
    ]
    if domicile_filtered and not surviving_models:
        violations.append(
            RefusalItem(
                code="unsatisfiable_routing_constraints",
                field="constraints.routing",
                message="No available models satisfy constraints.routing providers/models filters",
            )
        )

    avail_sb = tuple(
        s.lower()
        for s in (
            available_sandboxes if available_sandboxes is not None else DEFAULT_SANDBOX_BACKENDS
        )
    )
    req_sb = (
        aff.compute.sandbox_backends
        if (aff.compute and aff.compute.sandbox_backends is not None)
        else None
    )
    if req_sb is not None:
        matching_sb = [s for s in req_sb if s in avail_sb]
        if not matching_sb:
            violations.append(
                RefusalItem(
                    code="unsatisfiable_sandbox_affordance",
                    field="affordances.compute.sandbox_backends",
                    message=f"None of requested sandbox_backends {list(req_sb)} are available in {list(avail_sb)}",
                )
            )
            sandbox_backend = req_sb[0]
        else:
            sandbox_backend = matching_sb[0]
        sources["sandbox.backend"] = ResolutionSource.CALLER_EXPLICIT
    else:
        sandbox_backend = (
            "docker"
            if eff_req.execution_mode in (ExecutionMode.LOOPBACK, ExecutionMode.SYNTHETIC)
            and "docker" in avail_sb
            else (avail_sb[0] if avail_sb else "modal")
        )
        sources["sandbox.backend"] = ResolutionSource.PLANNER_SELECTED

    if ov is not None:
        if ov.model_pool:
            surviving_ids = {c.model_id.lower() for c in surviving_models}
            for pinned_m in ov.model_pool:
                if _contains_forbidden_model(pinned_m):
                    continue
                prov_prefix = pinned_m.split("/", 1)[0].lower() if "/" in pinned_m else ""
                prov_ok = (
                    _filter_matches(prov_prefix, routing.providers if routing else None)
                    if prov_prefix
                    else True
                )
                mod_ok = _filter_matches(
                    pinned_m, routing.models if routing else None, substring_match=True
                )
                dom_ok = (
                    any(c.model_id.lower() == pinned_m.lower() for c in domicile_filtered)
                    or domicile is Domicile.UNRESTRICTED
                )
                if not (prov_ok and mod_ok and dom_ok) or (not surviving_ids and routing is not None):
                    violations.append(
                        RefusalItem(
                            code="override_violates_constraints",
                            field="execution_override.model_pool",
                            message=f"Pinned model {pinned_m!r} violates constraints.routing or constraints.domicile",
                        )
                    )
        if ov.sandbox_placement is not None:
            sp = ov.sandbox_placement
            if isolation is IsolationFloor.ISOLATED and (
                (sp.topology and sp.topology.lower() in ("batch", "shared"))
                or (sp.batch_size is not None and sp.batch_size > 1)
            ):
                violations.append(
                    RefusalItem(
                        code="override_violates_constraints",
                        field="execution_override.sandbox_placement",
                        message="Pinned batch/shared sandbox_placement violates constraints.sandbox.isolation='isolated'",
                    )
                )
        if ov.topology is not None:
            try:
                get_topology(ov.topology)
            except ValueError as err:
                violations.append(
                    RefusalItem(
                        code="unknown_topology",
                        field="execution_override.topology",
                        message=str(err),
                    )
                )
        if (
            ov.workers is not None
            and lim.evaluations_concurrent_max is not None
            and ov.workers > lim.evaluations_concurrent_max
        ):
            violations.append(
                RefusalItem(
                    code="override_exceeds_limits",
                    field="execution_override.workers",
                    message=(
                        f"execution_override.workers ({ov.workers}) exceeds "
                        f"limits.evaluations_concurrent_max ({lim.evaluations_concurrent_max})"
                    ),
                )
            )
        if ov.agent_timeout_seconds is not None and ov.agent_timeout_seconds > wall_seconds:
            violations.append(
                RefusalItem(
                    code="override_exceeds_limits",
                    field="execution_override.agent_timeout_seconds",
                    message=(
                        f"execution_override.agent_timeout_seconds ({ov.agent_timeout_seconds}s) exceeds "
                        f"limits.wall_time_seconds_max ({wall_seconds}s)"
                    ),
                )
            )

    if violations:
        raise RequestRefusalError.from_violations(violations)

    return PreflightResolvedInputs(
        target_spec=target_spec,
        continue_from=continue_from,
        cost_money=cost_money,
        wall_seconds=wall_seconds,
        pause_retention=pause_retention,
        rpm_max=rpm_max,
        tpm_max=tpm_max,
        evals_concurrent=evals_concurrent,
        retries_429=retries_429,
        plateau_sec=plateau_sec,
        stop_root=stop_root,
        resolved_primary=resolved_primary,
        resolved_objectives=resolved_objectives,
        resolved_wm=resolved_wm,
        isolation=isolation,
        network=network,
        verifier_gate=verifier_gate,
        posture=posture,
        explore_bias=explore_bias,
        tradeoffs=tradeoffs,
        allow_shell=allow_shell,
        allow_web=allow_web,
        allow_index=allow_index,
        index_deep_max_charge_usd_micros=index_deep_micros,
        allow_skill_scripts=allow_skill_scripts,
        resolved_skills=resolved_skills,
        surviving_models=tuple(surviving_models),
        sandbox_backend=sandbox_backend,
        sources=sources,
    )


def _unapproved_provider_violations(providers: Iterable[str], field: str) -> list[RefusalItem]:
    """`provider_not_approved` items for each provider a release build cannot route to."""
    from .. import launcher
    from ..provider_policy import APPROVED_PROVIDERS, ProviderNotApproved, require_approved

    if not launcher.RELEASE_BUILD:
        return []
    items: list[RefusalItem] = []
    for provider in dict.fromkeys(providers):
        try:
            require_approved(provider, site=field)
        except ProviderNotApproved:
            items.append(
                RefusalItem(
                    code="provider_not_approved",
                    field=field,
                    message=(
                        f"Provider {provider!r} is not approved in Hillclimb "
                        f"{launcher.RELEASE_VERSION}; allowed: {', '.join(APPROVED_PROVIDERS)}"
                        + (" (pool entries are provider/model, e.g. chatgpt/gpt-6-luna)"
                           if field == "execution_override.model_pool" else "")
                    ),
                )
            )
    return items
