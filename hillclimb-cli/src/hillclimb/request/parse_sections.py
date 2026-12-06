"""Section parsers for ``Objectives``, ``Constraints``, ``Limits``, and ``Preferences``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Optional, TypeVar

from ..removed_knobs import PLATEAU_ROUND_KEYS, PLATEAU_ROUNDS_REMOVED_MESSAGE, ROUND_KEYS, ROUNDS_REMOVED_MESSAGE
from .errors import Money, RefusalItem, RequestRefusalError
from .pillars import (
    AggregationMode,
    AllowOnly,
    CandidateConstraints,
    Comparator,
    Constraints,
    Domicile,
    Exclude,
    ExploreBias,
    FormatConstraints,
    Guidance,
    IsolationFloor,
    Limits,
    MetricDirection,
    MetricSource,
    MissingPolicy,
    NetworkPolicy,
    ObjectiveMetric,
    Objectives,
    Posture,
    Preferences,
    ResourceLimits,
    RiskTolerance,
    RoutingConstraints,
    SandboxConstraints,
    Scoring,
    ScoringMode,
    SensorConstraint,
    Tradeoffs,
    WriteMask,
)

__all__ = [
    "_opt_bool",
    "_opt_enum",
    "_opt_float",
    "_opt_int",
    "_opt_str",
    "_opt_str_seq",
    "_parse_constraints",
    "_parse_limits",
    "_parse_objectives",
    "_parse_preferences",
    "_reject_unknown",
    "_require_table",
]

_EnumT = TypeVar("_EnumT")


def _require_table(raw: object, section: str) -> Mapping[str, object]:
    if not isinstance(raw, Mapping) or any(not isinstance(k, str) for k in raw):
        raise RequestRefusalError(
            f"{section} must be an object/table", code="invalid_type", field=section
        )
    return raw


def _reject_unknown(table: Mapping[str, object], allowed: frozenset[str], section: str) -> None:
    for key in sorted(set(table) & ROUND_KEYS - allowed):
        field = f"{section}.{key}" if section != "request" else key
        raise RequestRefusalError(f"{field}: {ROUNDS_REMOVED_MESSAGE}", code="removed_field", field=field)
    for key in sorted(set(table) & PLATEAU_ROUND_KEYS - allowed):
        field = f"{section}.{key}" if section != "request" else key
        raise RequestRefusalError(f"{field}: {PLATEAU_ROUNDS_REMOVED_MESSAGE}", code="removed_field", field=field)
    unknown = sorted(set(table) - allowed)
    if unknown:
        violations = [
            RefusalItem(
                code="unknown_field",
                field=f"{section}.{key}" if section != "request" else key,
                message=f"Unknown key {key!r} in [{section}]; allowed: {sorted(allowed)}",
            )
            for key in unknown
        ]
        raise RequestRefusalError.from_violations(violations, code="unknown_field")


def _opt_str(table: Mapping[str, object], key: str, section: str) -> Optional[str]:
    if key not in table or table[key] is None:
        return None
    val = table[key]
    if not isinstance(val, str) or not val.strip() or "\x00" in val:
        raise RequestRefusalError(
            f"{section}.{key} must be a non-empty string",
            code="invalid_type",
            field=f"{section}.{key}",
        )
    return val.strip()


def _opt_bool(table: Mapping[str, object], key: str, section: str) -> Optional[bool]:
    if key not in table or table[key] is None:
        return None
    val = table[key]
    if type(val) is not bool:
        raise RequestRefusalError(
            f"{section}.{key} must be a boolean", code="invalid_type", field=f"{section}.{key}"
        )
    return val


def _opt_int(table: Mapping[str, object], key: str, section: str) -> Optional[int]:
    if key not in table or table[key] is None:
        return None
    val = table[key]
    if type(val) is not int:
        raise RequestRefusalError(
            f"{section}.{key} must be an integer", code="invalid_type", field=f"{section}.{key}"
        )
    return val


def _opt_float(table: Mapping[str, object], key: str, section: str) -> Optional[float]:
    if key not in table or table[key] is None:
        return None
    val = table[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise RequestRefusalError(
            f"{section}.{key} must be a finite number",
            code="invalid_type",
            field=f"{section}.{key}",
        )
    return float(val)


def _opt_str_seq(
    table: Mapping[str, object], key: str, section: str
) -> Optional[tuple[str, ...]]:
    if key not in table or table[key] is None:
        return None
    val = table[key]
    if isinstance(val, (str, bytes)) or not isinstance(val, Sequence):
        raise RequestRefusalError(
            f"{section}.{key} must be an array of strings",
            code="invalid_type",
            field=f"{section}.{key}",
        )
    out: list[str] = []
    for item in val:
        if not isinstance(item, str) or not item.strip() or "\x00" in item:
            raise RequestRefusalError(
                f"{section}.{key} items must be non-empty strings",
                code="invalid_type",
                field=f"{section}.{key}",
            )
        out.append(item.strip())
    return tuple(out)


def _opt_enum(
    table: Mapping[str, object], key: str, enum_cls: type[_EnumT], section: str
) -> Optional[_EnumT]:
    raw = _opt_str(table, key, section)
    if raw is None:
        return None
    try:
        return enum_cls(raw.lower())  # type: ignore[call-arg]
    except ValueError as error:
        raise RequestRefusalError(
            f"{section}.{key} has unsupported value {raw!r}",
            code="invalid_enum_value",
            field=f"{section}.{key}",
        ) from error


def _parse_routing_filter(raw: object, section: str) -> AllowOnly | Exclude:
    tbl = _require_table(raw, section)
    _reject_unknown(tbl, frozenset({"only", "exclude"}), section)
    has_only = "only" in tbl and tbl["only"] is not None
    has_excl = "exclude" in tbl and tbl["exclude"] is not None
    if has_only == has_excl:
        raise RequestRefusalError(
            f"{section} must specify exactly one of 'only' or 'exclude'",
            code="conflicting_routing_filter",
            field=section,
        )
    if has_only:
        return AllowOnly(_opt_str_seq(tbl, "only", section) or ())
    return Exclude(_opt_str_seq(tbl, "exclude", section) or ())


def _parse_objectives(raw: object) -> Objectives:
    tbl = _require_table(raw, "objectives")
    _reject_unknown(
        tbl,
        frozenset({"goal", "aggregation", "primary", "metrics", "scoring", "python_callable"}),
        "objectives",
    )
    metrics: Optional[tuple[ObjectiveMetric, ...]] = None
    if "metrics" in tbl and tbl["metrics"] is not None:
        raw_metrics = tbl["metrics"]
        if isinstance(raw_metrics, (str, bytes)) or not isinstance(raw_metrics, Sequence):
            raise RequestRefusalError(
                "objectives.metrics must be an array of tables", field="objectives.metrics"
            )
        parsed_metrics: list[ObjectiveMetric] = []
        for idx, item in enumerate(raw_metrics):
            sec = f"objectives.metrics[{idx}]"
            mt = _require_table(item, sec)
            _reject_unknown(mt, frozenset({"sensor_id", "direction", "weight", "source"}), sec)
            sid = _opt_str(mt, "sensor_id", sec)
            if sid is None:
                raise RequestRefusalError(f"{sec}.sensor_id is required", field=f"{sec}.sensor_id")
            parsed_metrics.append(
                ObjectiveMetric(
                    sensor_id=sid,
                    direction=_opt_enum(mt, "direction", MetricDirection, sec)
                    or MetricDirection.MAXIMIZE,
                    weight=_opt_float(mt, "weight", sec) if "weight" in mt else 1.0,  # type: ignore[arg-type]
                    source=_opt_enum(mt, "source", MetricSource, sec) or MetricSource.VERIFIER,
                )
            )
        metrics = tuple(parsed_metrics)

    scoring: Optional[Scoring] = None
    if "scoring" in tbl and tbl["scoring"] is not None:
        st = _require_table(tbl["scoring"], "objectives.scoring")
        _reject_unknown(
            st,
            frozenset({"mode", "verifier_weight", "rubric_weight", "rubric_file"}),
            "objectives.scoring",
        )
        scoring = Scoring(
            mode=_opt_enum(st, "mode", ScoringMode, "objectives.scoring"),
            verifier_weight=_opt_float(st, "verifier_weight", "objectives.scoring"),
            rubric_weight=_opt_float(st, "rubric_weight", "objectives.scoring"),
            rubric_file=_opt_str(st, "rubric_file", "objectives.scoring"),
        )

    return Objectives(
        goal=_opt_str(tbl, "goal", "objectives"),
        aggregation=_opt_enum(tbl, "aggregation", AggregationMode, "objectives"),
        primary=_opt_str(tbl, "primary", "objectives"),
        metrics=metrics,
        scoring=scoring,
        python_callable=_opt_str(tbl, "python_callable", "objectives"),
    )


def _parse_constraints(raw: object) -> Constraints:
    tbl = _require_table(raw, "constraints")
    _reject_unknown(
        tbl, frozenset({"domicile", "routing", "write_mask", "sandbox", "candidate"}), "constraints"
    )
    routing: Optional[RoutingConstraints] = None
    if "routing" in tbl and tbl["routing"] is not None:
        rt = _require_table(tbl["routing"], "constraints.routing")
        _reject_unknown(rt, frozenset({"providers", "models"}), "constraints.routing")
        routing = RoutingConstraints(
            providers=_parse_routing_filter(rt["providers"], "constraints.routing.providers")
            if rt.get("providers") is not None
            else None,
            models=_parse_routing_filter(rt["models"], "constraints.routing.models")
            if rt.get("models") is not None
            else None,
        )

    write_mask: Optional[WriteMask] = None
    if "write_mask" in tbl and tbl["write_mask"] is not None:
        wt = _require_table(tbl["write_mask"], "constraints.write_mask")
        _reject_unknown(
            wt,
            frozenset(
                {
                    "mutable_levers",
                    "locked_levers",
                    "harness_fields",
                    "allow_harness",
                    "allow_environment",
                    "allow_model_route",
                    "allow_weights",
                }
            ),
            "constraints.write_mask",
        )
        write_mask = WriteMask(
            mutable_levers=_opt_str_seq(wt, "mutable_levers", "constraints.write_mask"),
            locked_levers=_opt_str_seq(wt, "locked_levers", "constraints.write_mask"),
            harness_fields=_opt_str_seq(wt, "harness_fields", "constraints.write_mask"),
            allow_harness=_opt_bool(wt, "allow_harness", "constraints.write_mask"),
            allow_environment=_opt_bool(wt, "allow_environment", "constraints.write_mask"),
            allow_model_route=_opt_bool(wt, "allow_model_route", "constraints.write_mask"),
            allow_weights=_opt_bool(wt, "allow_weights", "constraints.write_mask"),
        )

    sandbox: Optional[SandboxConstraints] = None
    if "sandbox" in tbl and tbl["sandbox"] is not None:
        st = _require_table(tbl["sandbox"], "constraints.sandbox")
        _reject_unknown(
            st,
            frozenset({"isolation", "verifier_phase_gate", "network", "egress_allowlist"}),
            "constraints.sandbox",
        )
        sandbox = SandboxConstraints(
            isolation=_opt_enum(st, "isolation", IsolationFloor, "constraints.sandbox"),
            verifier_phase_gate=_opt_bool(st, "verifier_phase_gate", "constraints.sandbox"),
            network=_opt_enum(st, "network", NetworkPolicy, "constraints.sandbox"),
            egress_allowlist=_opt_str_seq(st, "egress_allowlist", "constraints.sandbox"),
        )

    candidate: Optional[CandidateConstraints] = None
    if "candidate" in tbl and tbl["candidate"] is not None:
        ct = _require_table(tbl["candidate"], "constraints.candidate")
        _reject_unknown(ct, frozenset({"sensors", "format"}), "constraints.candidate")
        sensors: Optional[tuple[SensorConstraint, ...]] = None
        if "sensors" in ct and ct["sensors"] is not None:
            raw_s = ct["sensors"]
            if isinstance(raw_s, (str, bytes)) or not isinstance(raw_s, Sequence):
                raise RequestRefusalError(
                    "constraints.candidate.sensors must be an array",
                    field="constraints.candidate.sensors",
                )
            parsed_s: list[SensorConstraint] = []
            for idx, item in enumerate(raw_s):
                sec = f"constraints.candidate.sensors[{idx}]"
                item_t = _require_table(item, sec)
                _reject_unknown(
                    item_t,
                    frozenset(
                        {"constraint_id", "sensor_id", "comparator", "threshold", "missing_policy"}
                    ),
                    sec,
                )
                cid = _opt_str(item_t, "constraint_id", sec)
                sid = _opt_str(item_t, "sensor_id", sec)
                comp = _opt_enum(item_t, "comparator", Comparator, sec)
                thresh = _opt_float(item_t, "threshold", sec)
                if cid is None or sid is None or comp is None or thresh is None:
                    raise RequestRefusalError(
                        f"{sec} requires constraint_id, sensor_id, comparator, and threshold",
                        field=sec,
                    )
                parsed_s.append(
                    SensorConstraint(
                        constraint_id=cid,
                        sensor_id=sid,
                        comparator=comp,
                        threshold=thresh,
                        missing_policy=_opt_enum(item_t, "missing_policy", MissingPolicy, sec)
                        or MissingPolicy.FAIL_CLOSED,
                    )
                )
            sensors = tuple(parsed_s)

        fmt: Optional[FormatConstraints] = None
        if "format" in ct and ct["format"] is not None:
            ft = _require_table(ct["format"], "constraints.candidate.format")
            _reject_unknown(
                ft,
                frozenset({"characters_max", "required_placeholders", "parse_fail_rate_max"}),
                "constraints.candidate.format",
            )
            fmt = FormatConstraints(
                characters_max=_opt_int(ft, "characters_max", "constraints.candidate.format"),
                required_placeholders=_opt_str_seq(
                    ft, "required_placeholders", "constraints.candidate.format"
                ),
                parse_fail_rate_max=_opt_float(
                    ft, "parse_fail_rate_max", "constraints.candidate.format"
                ),
            )
        candidate = CandidateConstraints(sensors=sensors, format=fmt)

    return Constraints(
        domicile=_opt_enum(tbl, "domicile", Domicile, "constraints"),
        routing=routing,
        write_mask=write_mask,
        sandbox=sandbox,
        candidate=candidate,
    )


def _parse_limits(raw: object) -> Limits:
    tbl = _require_table(raw, "limits")
    _reject_unknown(
        tbl,
        frozenset(
            {
                "cost_usd_max",
                "llm_cost_usd_max",
                "sandbox_cost_usd_max",
                "wall_time_seconds_max",
                "pause_retention_seconds_max",
                "tokens_max",
                "evaluations_max",
                "target_score",
                "plateau_seconds_max",
                "stop_on_root_verified",
                "requests_per_minute_max",
                "tokens_per_minute_max",
                "evaluations_concurrent_max",
                "retries_429_max",
                "per_resource",
            }
        ),
        "limits",
    )
    per_res: Optional[dict[str, ResourceLimits]] = None
    if "per_resource" in tbl and tbl["per_resource"] is not None:
        prt = _require_table(tbl["per_resource"], "limits.per_resource")
        per_res = {}
        for res_id, res_raw in prt.items():
            sec = f"limits.per_resource.{res_id}"
            rt = _require_table(res_raw, sec)
            _reject_unknown(
                rt, frozenset({"cost_usd_max", "evaluations_max", "sandbox_seconds_max"}), sec
            )
            per_res[res_id] = ResourceLimits(
                cost_usd_max=Money.parse(rt["cost_usd_max"], field=f"{sec}.cost_usd_max").amount
                if rt.get("cost_usd_max") is not None
                else None,
                evaluations_max=_opt_int(rt, "evaluations_max", sec),
                sandbox_seconds_max=_opt_int(rt, "sandbox_seconds_max", sec),
            )

    return Limits(
        cost_usd_max=Money.parse(tbl["cost_usd_max"], field="limits.cost_usd_max").amount
        if tbl.get("cost_usd_max") is not None
        else None,
        llm_cost_usd_max=Money.parse(tbl["llm_cost_usd_max"], field="limits.llm_cost_usd_max").amount
        if tbl.get("llm_cost_usd_max") is not None
        else None,
        sandbox_cost_usd_max=Money.parse(
            tbl["sandbox_cost_usd_max"], field="limits.sandbox_cost_usd_max"
        ).amount
        if tbl.get("sandbox_cost_usd_max") is not None
        else None,
        wall_time_seconds_max=_opt_int(tbl, "wall_time_seconds_max", "limits"),
        pause_retention_seconds_max=_opt_int(tbl, "pause_retention_seconds_max", "limits"),
        tokens_max=_opt_int(tbl, "tokens_max", "limits"),
        evaluations_max=_opt_int(tbl, "evaluations_max", "limits"),
        target_score=_opt_float(tbl, "target_score", "limits"),
        plateau_seconds_max=_opt_int(tbl, "plateau_seconds_max", "limits"),
        stop_on_root_verified=_opt_bool(tbl, "stop_on_root_verified", "limits"),
        requests_per_minute_max=_opt_int(tbl, "requests_per_minute_max", "limits"),
        tokens_per_minute_max=_opt_int(tbl, "tokens_per_minute_max", "limits"),
        evaluations_concurrent_max=_opt_int(tbl, "evaluations_concurrent_max", "limits"),
        retries_429_max=_opt_int(tbl, "retries_429_max", "limits"),
        per_resource=per_res,
    )


def _parse_preferences(raw: object) -> Preferences:
    tbl = _require_table(raw, "preferences")
    _reject_unknown(
        tbl,
        frozenset(
            {
                "posture",
                "explore_bias",
                "marginal_usd_per_point_max",
                "tradeoffs",
                "risk_tolerance",
                "guidance",
            }
        ),
        "preferences",
    )
    tradeoffs: Optional[Tradeoffs] = None
    if "tradeoffs" in tbl and tbl["tradeoffs"] is not None:
        tt = _require_table(tbl["tradeoffs"], "preferences.tradeoffs")
        _reject_unknown(tt, frozenset({"reward", "cost", "time"}), "preferences.tradeoffs")
        rw = _opt_float(tt, "reward", "preferences.tradeoffs")
        cs = _opt_float(tt, "cost", "preferences.tradeoffs")
        tm = _opt_float(tt, "time", "preferences.tradeoffs")
        if rw is None or cs is None or tm is None:
            raise RequestRefusalError(
                "preferences.tradeoffs requires reward, cost, and time",
                field="preferences.tradeoffs",
            )
        tradeoffs = Tradeoffs(reward=rw, cost=cs, time=tm)

    risk: Optional[RiskTolerance] = None
    if "risk_tolerance" in tbl and tbl["risk_tolerance"] is not None:
        rt = _require_table(tbl["risk_tolerance"], "preferences.risk_tolerance")
        _reject_unknown(
            rt,
            frozenset({"risk_aversion_lambda", "commit_confidence", "commit_delta_min"}),
            "preferences.risk_tolerance",
        )
        risk = RiskTolerance(
            risk_aversion_lambda=_opt_float(
                rt, "risk_aversion_lambda", "preferences.risk_tolerance"
            ),
            commit_confidence=_opt_float(rt, "commit_confidence", "preferences.risk_tolerance"),
            commit_delta_min=_opt_float(rt, "commit_delta_min", "preferences.risk_tolerance"),
        )

    guidance: Optional[tuple[Guidance, ...]] = None
    if "guidance" in tbl and tbl["guidance"] is not None:
        raw_g = tbl["guidance"]
        if isinstance(raw_g, (str, bytes)) or not isinstance(raw_g, Sequence):
            raise RequestRefusalError(
                "preferences.guidance must be an array of tables", field="preferences.guidance"
            )
        items: list[Guidance] = []
        for idx, entry in enumerate(raw_g):
            sec = f"preferences.guidance[{idx}]"
            gt = _require_table(entry, sec)
            _reject_unknown(gt, frozenset({"id", "priority", "text"}), sec)
            gid = _opt_str(gt, "id", sec)
            txt = _opt_str(gt, "text", sec)
            raw_prio = _opt_str(gt, "priority", sec) or "should"
            if gid is None or txt is None:
                raise RequestRefusalError(f"{sec} requires id and text", field=sec)
            items.append(Guidance(id=gid, text=txt, priority=raw_prio))  # type: ignore[arg-type]
        guidance = tuple(items)

    return Preferences(
        posture=_opt_enum(tbl, "posture", Posture, "preferences"),
        explore_bias=_opt_enum(tbl, "explore_bias", ExploreBias, "preferences"),
        marginal_usd_per_point_max=(
            Money.parse(
                tbl["marginal_usd_per_point_max"],
                field="preferences.marginal_usd_per_point_max",
                allow_zero=False,
            ).amount
            if tbl.get("marginal_usd_per_point_max") is not None
            else None
        ),
        tradeoffs=tradeoffs,
        risk_tolerance=risk,
        guidance=guidance,
    )
