"""Multi-objective configuration, Pareto frontier computation, and champion selection."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Optional

from ._common import (
    OptimizerConfigError,
    _reject_unknown_keys,
    _require_float,
    _require_mapping,
    _require_nonempty_str,
)


class ObjectiveDirection(StrEnum):
    MAXIMIZE = "maximize"
    MINIMIZE = "minimize"


class AggregationMode(StrEnum):
    WEIGHTED_SUM = "weighted_sum"
    CONSTRAINED_ARGMAX = "constrained_argmax"
    LEXICOGRAPHIC = "lexicographic"
    PARETO = "pareto"
    PYTHON_CALLABLE = "python_callable"


@dataclass(frozen=True, slots=True)
class ObjectiveSpec:
    name: str
    direction: ObjectiveDirection = ObjectiveDirection.MAXIMIZE
    weight: float = 1.0
    min_value: Optional[float] = None
    max_value: Optional[float] = None


@dataclass(frozen=True, slots=True)
class ObjectiveCandidate:
    candidate_id: str
    metrics: Mapping[str, float]
    is_seed: bool = False
    payload: object = None


@dataclass(frozen=True, slots=True)
class ObjectivesConfig:
    aggregation: AggregationMode = AggregationMode.WEIGHTED_SUM
    primary: str = "reward"
    objectives: tuple[ObjectiveSpec, ...] = field(
        default_factory=lambda: (ObjectiveSpec(name="reward"),)
    )
    callable_ref: Optional[str] = None
    callable_fn: Optional[Callable[[Mapping[str, float]], float]] = None


@dataclass(frozen=True, slots=True)
class ChampionSelection:
    candidate_id: str
    metrics: Mapping[str, float]
    score: float
    fell_back_to_seed: bool
    reason: str
    frontier: tuple[str, ...]


def _parse_objective_spec(raw: object) -> ObjectiveSpec:
    table = _require_mapping(raw, "objectives.metrics")
    _reject_unknown_keys(
        table,
        frozenset({"name", "direction", "weight", "min", "max", "min_value", "max_value"}),
        "objectives.metrics",
    )
    name = _require_nonempty_str(table.get("name"), "objective.name")
    raw_dir = _require_nonempty_str(table.get("direction", "maximize"), f"objective[{name}].direction")
    try:
        direction = ObjectiveDirection(raw_dir)
    except ValueError as error:
        valid = tuple(item.value for item in ObjectiveDirection)
        raise OptimizerConfigError(
            f"objective[{name}].direction must be one of {valid}, got {raw_dir!r}"
        ) from error
    weight = _require_float(table.get("weight", 1.0), f"objective[{name}].weight", minimum=0.0)
    raw_min = table.get("min", table.get("min_value"))
    raw_max = table.get("max", table.get("max_value"))
    min_value = _require_float(raw_min, f"objective[{name}].min") if raw_min is not None else None
    max_value = _require_float(raw_max, f"objective[{name}].max") if raw_max is not None else None
    if min_value is not None and max_value is not None and min_value > max_value:
        raise OptimizerConfigError(f"objective[{name}] min > max")
    return ObjectiveSpec(
        name=name,
        direction=direction,
        weight=weight,
        min_value=min_value,
        max_value=max_value,
    )


def _load_python_callable(ref: str) -> Callable[[Mapping[str, float]], float]:
    module_name, sep, attr_name = ref.partition(":")
    if not sep or not module_name.strip() or not attr_name.strip():
        raise OptimizerConfigError(
            f"objectives.python_callable must use 'module.path:callable_name', got {ref!r}"
        )
    try:
        module = importlib.import_module(module_name)
    except (ImportError, ValueError) as error:
        raise OptimizerConfigError(
            f"failed to import objectives callable module {module_name!r}: {error}"
        ) from error
    target = getattr(module, attr_name, None)
    if not callable(target):
        raise OptimizerConfigError(f"objectives callable {ref!r} is not callable")
    return target


def _parse_objectives(raw: Mapping[str, object]) -> ObjectivesConfig:
    _reject_unknown_keys(
        raw,
        frozenset(
            {
                "aggregation",
                "primary",
                "metrics",
                "items",
                "objectives",
                "directions",
                "weights",
                "constraints",
                "python_callable",
                "callable",
            }
        ),
        "objectives",
    )
    raw_agg = _require_nonempty_str(raw.get("aggregation", "weighted_sum"), "objectives.aggregation")
    try:
        aggregation = AggregationMode(raw_agg)
    except ValueError as error:
        valid = tuple(item.value for item in AggregationMode)
        raise OptimizerConfigError(
            f"objectives.aggregation must be one of {valid}, got {raw_agg!r}"
        ) from error
    callable_ref_raw = raw.get("python_callable", raw.get("callable"))
    callable_ref = (
        _require_nonempty_str(callable_ref_raw, "objectives.python_callable")
        if callable_ref_raw is not None
        else None
    )

    specs: list[ObjectiveSpec] = []
    list_key = next(
        (key for key in ("metrics", "items", "objectives") if key in raw), None
    )
    if list_key is not None:
        raw_list = raw[list_key]
        if not isinstance(raw_list, Sequence) or isinstance(raw_list, (str, bytes)):
            raise OptimizerConfigError(f"objectives.{list_key} must be an array of tables")
        specs = [_parse_objective_spec(item) for item in raw_list]
    else:
        directions = _require_mapping(raw.get("directions", {}), "objectives.directions")
        weights = _require_mapping(raw.get("weights", {}), "objectives.weights")
        constraints = _require_mapping(raw.get("constraints", {}), "objectives.constraints")
        names: list[str] = []
        primary_hint = raw.get("primary")
        if isinstance(primary_hint, str) and primary_hint.strip():
            names.append(primary_hint)
        for source in (directions, weights, constraints):
            for key in source:
                if key not in names:
                    names.append(str(key))
        if not names:
            names.append("reward")
        for name in names:
            raw_d = _require_nonempty_str(directions.get(name, "maximize"), f"directions[{name}]")
            try:
                direction = ObjectiveDirection(raw_d)
            except ValueError as error:
                valid = tuple(item.value for item in ObjectiveDirection)
                raise OptimizerConfigError(
                    f"directions[{name}] must be one of {valid}, got {raw_d!r}"
                ) from error
            weight = _require_float(weights.get(name, 1.0), f"weights[{name}]", minimum=0.0)
            bound_raw = constraints.get(name)
            min_value = None
            max_value = None
            if bound_raw is not None:
                bound_map = _require_mapping(bound_raw, f"objectives.constraints.{name}")
                _reject_unknown_keys(
                    bound_map, frozenset({"min", "max", "eq"}), f"objectives.constraints.{name}"
                )
                if "eq" in bound_map:
                    exact = _require_float(bound_map["eq"], f"constraints[{name}].eq")
                    min_value = exact
                    max_value = exact
                if "min" in bound_map:
                    min_value = _require_float(bound_map["min"], f"constraints[{name}].min")
                if "max" in bound_map:
                    max_value = _require_float(bound_map["max"], f"constraints[{name}].max")
            specs.append(
                ObjectiveSpec(
                    name=name,
                    direction=direction,
                    weight=weight,
                    min_value=min_value,
                    max_value=max_value,
                )
            )

    if not specs or len({spec.name for spec in specs}) != len(specs):
        raise OptimizerConfigError("objectives must be non-empty with unique metric names")

    primary = _require_nonempty_str(raw.get("primary", specs[0].name), "objectives.primary")
    if primary not in {spec.name for spec in specs}:
        raise OptimizerConfigError(
            f"objectives.primary={primary!r} is not listed in objectives"
        )
    if aggregation is AggregationMode.WEIGHTED_SUM and all(spec.weight == 0.0 for spec in specs):
        raise OptimizerConfigError("weighted_sum objectives require at least one positive weight")
    return ObjectivesConfig(
        aggregation=aggregation,
        primary=primary,
        objectives=tuple(specs),
        callable_ref=callable_ref,
    )


def _normalize_candidate(item: ObjectiveCandidate | Mapping[str, object]) -> ObjectiveCandidate:
    if isinstance(item, ObjectiveCandidate):
        return item
    if isinstance(item, Mapping):
        cid = _require_nonempty_str(
            item.get("candidate_id", item.get("policy_id", item.get("id"))),
            "candidate_id",
        )
        metrics = item.get("metrics")
        if not isinstance(metrics, Mapping):
            raise OptimizerConfigError(f"candidate {cid!r} requires a metrics mapping")
        return ObjectiveCandidate(
            candidate_id=cid,
            metrics={str(k): _require_float(v, f"{cid}.{k}") for k, v in metrics.items()},
            is_seed=bool(item.get("is_seed", False)),
            payload=item.get("payload"),
        )
    raise OptimizerConfigError("candidate must be ObjectiveCandidate or Mapping")


def _extract_metrics(
    candidate: ObjectiveCandidate, objectives: Sequence[ObjectiveSpec]
) -> dict[str, float]:
    out: dict[str, float] = {}
    for spec in objectives:
        if spec.name not in candidate.metrics:
            raise OptimizerConfigError(
                f"candidate {candidate.candidate_id!r} missing objective {spec.name!r}"
            )
        out[spec.name] = _require_float(
            candidate.metrics[spec.name], f"{candidate.candidate_id}.{spec.name}"
        )
    return out


def _oriented_value(value: float, direction: ObjectiveDirection) -> float:
    return value if direction is ObjectiveDirection.MAXIMIZE else -value


def _dominates(
    left: Mapping[str, float],
    right: Mapping[str, float],
    objectives: Sequence[ObjectiveSpec],
) -> bool:
    strictly_better = False
    for spec in objectives:
        lv = _oriented_value(left[spec.name], spec.direction)
        rv = _oriented_value(right[spec.name], spec.direction)
        if lv < rv:
            return False
        if lv > rv:
            strictly_better = True
    return strictly_better


def pareto_frontier(
    candidates: Sequence[ObjectiveCandidate | Mapping[str, object]],
    objectives: ObjectivesConfig | Sequence[ObjectiveSpec],
) -> tuple[ObjectiveCandidate, ...]:
    """Return non-dominated candidates preserving deterministic Pareto dominance."""
    specs = objectives.objectives if isinstance(objectives, ObjectivesConfig) else tuple(objectives)
    if not specs:
        raise OptimizerConfigError("pareto_frontier requires at least one objective")
    normalized = [_normalize_candidate(item) for item in candidates]
    if not normalized:
        return ()
    vectors = [_extract_metrics(item, specs) for item in normalized]
    frontier: list[ObjectiveCandidate] = []
    for index, candidate in enumerate(normalized):
        vec = vectors[index]
        if not any(
            i != index and _dominates(vectors[i], vec, specs)
            for i in range(len(normalized))
        ):
            frontier.append(candidate)
    return tuple(frontier)


def _satisfies_constraints(
    metrics: Mapping[str, float], objectives: Sequence[ObjectiveSpec]
) -> bool:
    for spec in objectives:
        value = metrics[spec.name]
        if spec.min_value is not None and value < spec.min_value:
            return False
        if spec.max_value is not None and value > spec.max_value:
            return False
    return True


def select_champion(
    candidates: Sequence[ObjectiveCandidate | Mapping[str, object]],
    objectives_cfg: ObjectivesConfig,
    *,
    seed_id: Optional[str] = None,
    aggregator: Optional[Callable[[Mapping[str, float]], float]] = None,
) -> ChampionSelection:
    """Deterministically select the champion from candidate objective vectors."""
    normalized = [_normalize_candidate(item) for item in candidates]
    if not normalized:
        raise OptimizerConfigError("select_champion requires at least one candidate")

    specs = objectives_cfg.objectives
    vectors = {c.candidate_id: _extract_metrics(c, specs) for c in normalized}
    frontier_ids = tuple(c.candidate_id for c in pareto_frontier(normalized, objectives_cfg))

    feasible = [
        c for c in normalized if _satisfies_constraints(vectors[c.candidate_id], specs)
    ]
    if not feasible:
        seed_candidate = None
        if seed_id is not None:
            seed_candidate = next((c for c in normalized if c.candidate_id == seed_id), None)
        if seed_candidate is None:
            seed_candidate = next((c for c in normalized if c.is_seed), None)
        if seed_candidate is None:
            raise OptimizerConfigError(
                "all candidates violated hard constraints and no seed fallback was found"
            )
        seed_metrics = vectors[seed_candidate.candidate_id]
        primary_spec = next(s for s in specs if s.name == objectives_cfg.primary)
        return ChampionSelection(
            candidate_id=seed_candidate.candidate_id,
            metrics=seed_metrics,
            score=float(seed_metrics[primary_spec.name]),
            fell_back_to_seed=True,
            reason="all candidates violated hard constraints; fell back to seed",
            frontier=frontier_ids,
        )

    mode = objectives_cfg.aggregation
    if mode is AggregationMode.PARETO:
        feasible_front = pareto_frontier(feasible, objectives_cfg)
        frontier_ids = tuple(c.candidate_id for c in feasible_front)
        primary_spec = next(s for s in specs if s.name == objectives_cfg.primary)
        ordered = [primary_spec, *(s for s in specs if s.name != primary_spec.name)]

        def pareto_key_fn(c: ObjectiveCandidate) -> tuple[object, ...]:
            vec = vectors[c.candidate_id]
            return (
                tuple(_oriented_value(vec[s.name], s.direction) for s in ordered),
                c.candidate_id,
            )

        best = max(feasible_front, key=pareto_key_fn)
        score = float(vectors[best.candidate_id][primary_spec.name])
    elif mode is AggregationMode.CONSTRAINED_ARGMAX:
        primary_spec = next(s for s in specs if s.name == objectives_cfg.primary)
        ordered = [primary_spec, *(s for s in specs if s.name != primary_spec.name)]

        def key_fn(c: ObjectiveCandidate) -> tuple[object, ...]:
            vec = vectors[c.candidate_id]
            return (
                tuple(_oriented_value(vec[s.name], s.direction) for s in ordered),
                c.candidate_id,
            )

        best = max(feasible, key=key_fn)
        score = float(vectors[best.candidate_id][primary_spec.name])
    elif mode is AggregationMode.LEXICOGRAPHIC:

        def lex_key(c: ObjectiveCandidate) -> tuple[object, ...]:
            vec = vectors[c.candidate_id]
            return (
                tuple(_oriented_value(vec[s.name], s.direction) for s in specs),
                c.candidate_id,
            )

        best = max(feasible, key=lex_key)
        score = float(vectors[best.candidate_id][objectives_cfg.primary])
    elif mode is AggregationMode.PYTHON_CALLABLE:
        fn = aggregator or objectives_cfg.callable_fn
        if fn is None and objectives_cfg.callable_ref is not None:
            fn = _load_python_callable(objectives_cfg.callable_ref)
        if fn is None:
            raise OptimizerConfigError(
                "aggregation='python_callable' requires an aggregator callable"
            )
        scored = {
            c.candidate_id: _require_float(
                fn(vectors[c.candidate_id]), f"aggregator({c.candidate_id})"
            )
            for c in feasible
        }
        best = max(feasible, key=lambda c: (scored[c.candidate_id], c.candidate_id))
        score = scored[best.candidate_id]
    else:  # AggregationMode.WEIGHTED_SUM
        bounds: dict[str, tuple[float, float]] = {}
        for spec in specs:
            vals = [vectors[c.candidate_id][spec.name] for c in feasible]
            bounds[spec.name] = (min(vals), max(vals))

        def weighted_score(c: ObjectiveCandidate) -> float:
            vec = vectors[c.candidate_id]
            total = 0.0
            for spec in specs:
                lo, hi = bounds[spec.name]
                if hi == lo:
                    norm = 1.0
                elif spec.direction is ObjectiveDirection.MAXIMIZE:
                    norm = (vec[spec.name] - lo) / (hi - lo)
                else:
                    norm = (hi - vec[spec.name]) / (hi - lo)
                total += spec.weight * norm
            return total

        scored = {c.candidate_id: weighted_score(c) for c in feasible}
        best = max(feasible, key=lambda c: (scored[c.candidate_id], c.candidate_id))
        score = scored[best.candidate_id]

    return ChampionSelection(
        candidate_id=best.candidate_id,
        metrics=vectors[best.candidate_id],
        score=score,
        fell_back_to_seed=False,
        reason=f"selected by {mode.value}",
        frontier=frontier_ids,
    )
