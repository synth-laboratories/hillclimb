"""Pure deterministic Temper Box engine for declarative watchers, wakeups, and visual panels.

Follows `temper_machine.py` (`step_temper_box(box, obs, *, now_epoch_s) -> (next_box, intents, receipt)`)
with zero I/O, zero `eval`, strict `StrEnum` vocabularies, and SynthStyle #20 missing-measurement honesty.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from enum import StrEnum
from typing import Any, TypeVar

from .temper_boxes_eval import step_temper_box, temper_box_sample
from .temper_boxes_normalize import _normalize_obs, _NormalizedObs, _progress_signature

__all__ = [
    "ALLOWED_ACTIONS",
    "ALLOWED_PREDICATE_FIELDS",
    "ALLOWED_PREDICATE_OPS",
    "DEFAULT_WAKE_MAX_FIRES",
    "FLEET_ROWS_TEMPLATE",
    "MAX_TEMPER_BOXES",
    "MIN_WAKE_COOLDOWN_SECONDS",
    "BoxIntent",
    "BoxPhase",
    "BoxReceipt",
    "NotifyUserIntent",
    "OwnerKind",
    "RenderPanelIntent",
    "TemperBoxState",
    "TemperBoxValidationError",
    "TemplateSpec",
    "ValidatedTemperBoxSpec",
    "WakeAgentIntent",
    "_NormalizedObs",
    "_normalize_obs",
    "_progress_signature",
    "list_temper_box_templates",
    "parse_box_phase",
    "parse_owner_kind",
    "step_temper_box",
    "temper_box_sample",
    "validate_temper_box_spec",
]

MAX_TEMPER_BOXES, MIN_WAKE_COOLDOWN_SECONDS, DEFAULT_WAKE_MAX_FIRES = 64, 15, 5
MAX_TEMPER_DELIVERY_RECEIPTS = 2048
MAX_TEMPER_FIRING_EVENTS = 128
ALLOWED_ACTIONS: frozenset[str] = frozenset({"notify_user", "wake_agent", "render_panel"})
FLEET_ROWS_TEMPLATE = "fleet_rows"
DEFAULT_FLEET_ROW_COLUMNS = (
    "run", "state", "elapsed", "wall_cap", "wall_progress",
    "spend", "spend_cap", "spend_progress", "score", "freshness", "models",
)
_FLEET_ROW_SELECTIONS = ("all", "active", "completed")
_FLEET_ROW_LAYOUTS = ("wrap", "compact")
_OP_ALIASES: Mapping[str, str] = {
    "gt": "gt", ">": "gt", "gte": "gte", ">=": "gte", "lt": "lt", "<": "lt", "lte": "lte", "<=": "lte",
    "eq": "eq", "==": "eq", "ne": "ne", "!=": "ne", "contains": "contains", "in": "in",
}
ALLOWED_PREDICATE_OPS: frozenset[str] = frozenset(_OP_ALIASES.keys())
_ORDERING_OPS: frozenset[str] = frozenset({"gt", "gte", "lt", "lte"})
_FIELD_ALIASES: Mapping[str, str] = {
    "summary.state": "state", "summary.run_id": "run_id", "best_score": "dev_score", "summary.best_score": "dev_score",
    "budget.spent_usd": "spent_usd", "budget.cap_usd": "cap_usd", "budget.reserved_usd": "reserved_usd",
    "budget.in_doubt_usd": "in_doubt_usd", "budget.tokens_total": "tokens_total", "budget.burn_pct": "budget_burn_pct",
}
_BASE_PREDICATE_FIELDS: frozenset[str] = frozenset({
    "state", "run_id", "dev_score", "seed_score", "heldout_score", "duration_seconds", "rollouts_completed",
    "rollouts_per_second", "active_rollouts", "cache_hits", "event_seq", "epoch", "spent_usd", "cap_usd",
    "reserved_usd", "in_doubt_usd", "tokens_total", "budget_burn_pct", "workers_active", "workers_done",
    "workers_total", "live_slots_count", "experiments_count", "temper.phase", "temper.active_lanes",
    "temper.settled", "temper.dispatched", "failure_code",
})
ALLOWED_PREDICATE_FIELDS: frozenset[str] = _BASE_PREDICATE_FIELDS | frozenset(_FIELD_ALIASES)
_DEFAULT_CARD_FIELDS: tuple[dict[str, str], ...] = (
    {"label": "State", "field": "summary.state"}, {"label": "Best", "field": "dev_score"},
    {"label": "Spent", "field": "budget.spent_usd"}, {"label": "Duration", "field": "duration_seconds"},
)


class TemperBoxValidationError(ValueError):
    """Raised fail-closed when a Temper Box specification or state invariant is invalid."""


class OwnerKind(StrEnum):
    PI_AGENT = "pi_agent"
    AR_WORKER = "ar_worker"
    USER = "user"
    SYSTEM = "system"


class BoxPhase(StrEnum):
    ARMED = "armed"
    TRIGGERED = "triggered"
    COOLDOWN = "cooldown"
    PAUSED = "paused"
    COMPLETED = "completed"
    EXHAUSTED = "exhausted"

    @property
    def is_terminal(self) -> bool:
        return self in {BoxPhase.COMPLETED, BoxPhase.EXHAUSTED}


def _to_wire_dict(obj: Any) -> dict[str, Any]:
    raw = asdict(obj)
    for k, v in raw.items():
        if isinstance(v, StrEnum):
            raw[k] = v.value
        elif isinstance(v, tuple):
            raw[k] = [dict(x) if isinstance(x, Mapping) else x for x in v]
    return raw


@dataclass(frozen=True, slots=True)
class TemplateSpec:
    """Declarative specification metadata for a curated Temper Box template."""

    name: str
    category: str
    title: str
    description: str
    default_actions: tuple[str, ...]
    default_cooldown_seconds: int
    default_max_fires: int | None
    default_params: Mapping[str, Any]
    param_schema: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return _to_wire_dict(self)


@dataclass(frozen=True, slots=True)
class NotifyUserIntent:
    """Side-effect intent requesting a user-visible notification."""

    box_id: str
    run_id: str | None
    template: str
    title: str
    message: str
    severity: str = "info"
    payload: Mapping[str, Any] = field(default_factory=dict)
    kind: str = "notify_user"


@dataclass(frozen=True, slots=True)
class WakeAgentIntent:
    """Side-effect intent requesting an agent wakeup (bounded by cooldown and max_fires)."""

    box_id: str
    run_id: str | None
    template: str
    title: str
    target_owner_kind: OwnerKind
    target_owner_id: str
    prompt: str
    fire_count: int
    max_fires: int
    payload: Mapping[str, Any] = field(default_factory=dict)
    kind: str = "wake_agent"


@dataclass(frozen=True, slots=True)
class RenderPanelIntent:
    """Side-effect intent carrying rendered text lines for a live TUI/panel surface."""

    box_id: str
    run_id: str | None
    template: str
    title: str
    lines: tuple[str, ...]
    payload: Mapping[str, Any] = field(default_factory=dict)
    kind: str = "render_panel"


BoxIntent = NotifyUserIntent | WakeAgentIntent | RenderPanelIntent


@dataclass(frozen=True, slots=True)
class BoxReceipt:
    """Immutable durable receipt emitted whenever a Temper Box fires or updates rendered state."""

    receipt_id: str
    box_id: str
    run_id: str | None
    template: str
    revision: int
    before_phase: BoxPhase
    after_phase: BoxPhase
    fire_count: int
    fired_at_epoch_s: float
    intents: tuple[dict[str, Any], ...]
    output: Mapping[str, Any]
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return _to_wire_dict(self)


@dataclass(frozen=True, slots=True)
class ValidatedTemperBoxSpec:
    """Validated, normalized creation/update spec for a Temper Box."""

    template: str
    title: str
    owner_kind: OwnerKind
    owner_id: str
    run_id: str | None
    params: dict[str, Any]
    actions: tuple[str, ...]
    cooldown_seconds: int
    max_fires: int | None


@dataclass(frozen=True, slots=True)
class TemperBoxState:
    """Immutable persisted state for a single Temper Box."""

    box_id: str
    template: str
    title: str
    owner_kind: OwnerKind
    owner_id: str
    updated_by: str
    run_id: str | None = None
    revision: int = 1
    phase: BoxPhase = BoxPhase.ARMED
    params: Mapping[str, Any] = field(default_factory=dict)
    actions: tuple[str, ...] = ("notify_user",)
    cooldown_seconds: int = 0
    max_fires: int | None = None
    fire_count: int = 0
    last_fired_at: float | None = None
    last_output: Mapping[str, Any] | None = None
    state_cursor: Mapping[str, Any] = field(default_factory=dict)
    created_at: str | None = None
    updated_at: str | None = None

    def __post_init__(self) -> None:
        _require_clean_str(self.box_id, "box_id", max_len=256)
        if self.template not in _TEMPLATES:
            raise TemperBoxValidationError(f"Unknown temper box template: {self.template!r}")
        if not isinstance(self.owner_kind, OwnerKind):
            object.__setattr__(self, "owner_kind", parse_owner_kind(self.owner_kind))
        if not isinstance(self.phase, BoxPhase):
            object.__setattr__(self, "phase", parse_box_phase(self.phase))
        _require_clean_str(self.owner_id, "owner_id", max_len=128)
        _require_clean_str(self.updated_by, "updated_by", max_len=192)
        for name, val, mn in (("revision", self.revision, 1), ("cooldown_seconds", self.cooldown_seconds, 0), ("fire_count", self.fire_count, 0)):
            _require_int(val, name, minimum=mn)
        if self.max_fires is not None:
            _require_int(self.max_fires, "max_fires", minimum=1)
        if "wake_agent" in self.actions and (self.cooldown_seconds < MIN_WAKE_COOLDOWN_SECONDS or not self.max_fires):
            raise TemperBoxValidationError(f"wake_agent requires cooldown_seconds >= {MIN_WAKE_COOLDOWN_SECONDS} and max_fires >= 1")

    def to_dict(self) -> dict[str, Any]:
        return _to_wire_dict(self)


_TEMPLATES: dict[str, TemplateSpec] = {
    row[0]: TemplateSpec(*row)
    for row in (
        ("stall_watchdog", "watcher", "Stall Watchdog", "Alert/wake when an active run makes no progress for stall_seconds.", ("notify_user", "wake_agent"), 60, DEFAULT_WAKE_MAX_FIRES, {"stall_seconds": 120.0}, {"stall_seconds": {"type": "number", "minimum": 1.0}}),
        ("champion_watch", "watcher", "Champion Watch", "Fire when best score strictly improves over prior champion.", ("notify_user", "wake_agent"), MIN_WAKE_COOLDOWN_SECONDS, DEFAULT_WAKE_MAX_FIRES, {"min_delta": 0.0, "direction": None, "baseline_score": None}, {"min_delta": {"type": "number", "minimum": 0.0}, "direction": {"enum": ["maximize", "minimize"]}, "baseline_score": {"type": "number"}}),
        ("budget_guard", "watcher", "Budget Guard", "Fire when recorded or estimated USD spend reaches the configured threshold.", ("notify_user", "wake_agent"), 60, DEFAULT_WAKE_MAX_FIRES, {"threshold_pct": 80.0, "threshold_usd": None}, {"threshold_pct": {"type": "number", "minimum": 0.0}, "threshold_usd": {"type": "number", "minimum": 0.0}}),
        ("plateau_watch", "watcher", "Plateau Watch", "Fire when trailing window of scored experiments improves by < min_improvement.", ("notify_user", "wake_agent"), 60, DEFAULT_WAKE_MAX_FIRES, {"window": 5, "min_improvement": 0.005, "direction": None}, {"window": {"type": "integer", "minimum": 2}, "min_improvement": {"type": "number", "minimum": 0.0}, "direction": {"enum": ["maximize", "minimize"]}}),
        ("experiment_review_due", "watcher", "Experiment Review Due", "Fire when an experiment closes with trials and without a finding.", ("notify_user", "wake_agent"), MIN_WAKE_COOLDOWN_SECONDS, 1, {}, {"experiment_id": {"type": "string"}}),
        ("research_milestone", "watcher", "Research Milestone", "Fire once when a research objective reaches its target.", ("notify_user", "wake_agent"), MIN_WAKE_COOLDOWN_SECONDS, 1, {}, {"objective_id": {"type": "string"}}),
        ("completion_wake", "watcher", "Completion Wake", "Fire once and enter completed when a run enters a terminal state.", ("notify_user", "wake_agent"), MIN_WAKE_COOLDOWN_SECONDS, 1, {"states": ["completed", "failed", "cancelled", "partial", "in_doubt"]}, {"states": {"type": "array", "items": {"type": "string"}}}),
        ("predicate_watch", "watcher", "Predicate Watch", "Safe declarative comparison over allowlisted RunObservation fields without eval.", ("notify_user",), MIN_WAKE_COOLDOWN_SECONDS, DEFAULT_WAKE_MAX_FIRES, {}, {"field": {"enum": sorted(ALLOWED_PREDICATE_FIELDS)}, "op": {"enum": sorted(ALLOWED_PREDICATE_OPS)}, "value": {"type": "scalar_or_array"}}),
        ("metric_sparkline", "panel", "Metric Sparkline", "Live Unicode sparkline chart of experiment scores with best/latest summary.", ("render_panel",), 0, None, {"max_points": 24, "metric": None}, {"max_points": {"type": "integer", "minimum": 2, "maximum": 120}, "metric": {"type": "string"}}),
        ("slot_telemetry", "panel", "Slot Telemetry", "Live per-slot telemetry table showing turns, tokens, cache hit %, score, and action.", ("render_panel",), 0, None, {"max_rows": 8}, {"max_rows": {"type": "integer", "minimum": 1, "maximum": 32}}),
        ("budget_burn", "panel", "Budget Burn", "Live USD budget progress bar, burn %, remaining cap, and token total.", ("render_panel",), 0, None, {"bar_width": 20}, {"bar_width": {"type": "integer", "minimum": 4, "maximum": 60}}),
        ("custom_card", "panel", "Custom Card", "Declarative key/value panel projecting allowlisted observation fields.", ("render_panel",), 0, None, {"fields": [dict(item) for item in _DEFAULT_CARD_FIELDS]}, {"fields": {"type": "array", "maxItems": 16}}),
        (
            FLEET_ROWS_TEMPLATE, "panel", "Temper Fleet",
            "A fleet-scoped row layout over qualified run observations.", ("render_panel",), 0, None,
            {
                "version": 1, "source": "fleet", "selection": "all", "layout": "wrap",
                "columns": ["run", "state", "wall_progress", "spend_progress", "score", "models", "freshness"],
            },
            {
                "version": {"type": "integer", "const": 1},
                "source": {"type": "string", "const": "fleet"},
                "selection": {"type": "string", "enum": list(_FLEET_ROW_SELECTIONS)},
                "layout": {"type": "string", "enum": list(_FLEET_ROW_LAYOUTS)},
                "columns": {
                    "type": "array", "minItems": 1, "maxItems": len(DEFAULT_FLEET_ROW_COLUMNS),
                    "uniqueItems": True,
                    "items": {"type": "string", "enum": list(DEFAULT_FLEET_ROW_COLUMNS)},
                },
            },
        ),
    )
}


def set_fleet_row_columns(columns: tuple[str, ...]) -> None:
    """Publish the local renderer's field catalog for schema discovery and validation."""
    spec = _TEMPLATES[FLEET_ROWS_TEMPLATE]
    current = spec.param_schema["columns"]
    if not set(current["items"]["enum"]).issubset(columns):
        raise ValueError("Reloaded fleet panel must retain the currently supported columns")
    _TEMPLATES[FLEET_ROWS_TEMPLATE] = replace(
        spec,
        param_schema={
            **spec.param_schema,
            "columns": {**current, "maxItems": len(columns), "items": {"type": "string", "enum": list(columns)}},
        },
    )


def list_temper_box_templates() -> list[dict[str, Any]]:
    """Return metadata schemas for the curated Temper Box templates."""
    return [spec.to_dict() for spec in _TEMPLATES.values()]


_E = TypeVar("_E", bound=StrEnum)


def _parse_str_enum(enum_cls: type[_E], raw: object, label: str) -> _E:
    if isinstance(raw, enum_cls):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        raise TemperBoxValidationError(f"{label} must be a non-empty string, got {raw!r}")
    try:
        return enum_cls(raw.strip().lower())
    except ValueError as exc:
        raise TemperBoxValidationError(f"Unknown {label} {raw!r}") from exc


def parse_owner_kind(raw: object) -> OwnerKind:
    """Parse an `OwnerKind` strictly."""
    return _parse_str_enum(OwnerKind, raw, "owner_kind")


def parse_box_phase(raw: object) -> BoxPhase:
    """Parse a `BoxPhase` strictly."""
    return _parse_str_enum(BoxPhase, raw, "phase")


def _require_clean_str(value: object, name: str, *, max_len: int) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise TemperBoxValidationError(f"{name} must be a non-empty string without NUL bytes")
    if len(value) > max_len:
        raise TemperBoxValidationError(f"{name} exceeds maximum length of {max_len}")
    return value.strip()


def _require_finite_number(value: object, name: str, *, min_val: float | None = None, exclusive_min: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise TemperBoxValidationError(f"{name} must be a finite number, got {value!r}")
    num = float(value)
    if min_val is not None and ((num <= min_val) if exclusive_min else (num < min_val)):
        raise TemperBoxValidationError(f"{name} must be {'>' if exclusive_min else '>='} {min_val}, got {num}")
    return num


def _require_int(value: object, name: str, *, minimum: int, maximum: int | None = None) -> int:
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        raise TemperBoxValidationError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def _validate_json_value(value: object, path: str) -> Any:
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise TemperBoxValidationError(f"{path} contains non-finite float {value!r}")
        return value
    if isinstance(value, str):
        if "\x00" in value:
            raise TemperBoxValidationError(f"{path} contains NUL byte")
        return value
    if isinstance(value, (list, tuple)):
        return [_validate_json_value(item, f"{path}[]") for item in value]
    if isinstance(value, Mapping):
        return {_require_clean_str(k, f"{path}.key", max_len=256): _validate_json_value(v, f"{path}.{k}") for k, v in value.items()}
    raise TemperBoxValidationError(f"{path} contains unsupported type {type(value).__name__}")


def _check_direction(val: Any) -> str | None:
    if val is not None and val not in {"maximize", "minimize"}:
        raise TemperBoxValidationError("params.direction must be 'maximize', 'minimize', or null")
    return val


def _validate_template_params(template: str, raw_params: Mapping[str, Any]) -> dict[str, Any]:
    spec = _TEMPLATES[template]
    clean = _validate_json_value(dict(raw_params), "params")
    unknown = sorted(set(clean) - (set(spec.default_params) | set(spec.param_schema)))
    if unknown:
        raise TemperBoxValidationError(f"Unknown params for {template!r}: {', '.join(unknown)}")
    merged: dict[str, Any] = {**spec.default_params, **clean}

    if template == "stall_watchdog":
        return {"stall_seconds": _require_finite_number(merged.get("stall_seconds"), "params.stall_seconds", min_val=0.0, exclusive_min=True)}
    if template == "champion_watch":
        base = merged.get("baseline_score")
        return {"min_delta": _require_finite_number(merged.get("min_delta"), "params.min_delta", min_val=0.0), "direction": _check_direction(merged.get("direction")), "baseline_score": _require_finite_number(base, "params.baseline_score") if base is not None else None}
    if template == "budget_guard":
        has_pct, has_usd = clean.get("threshold_pct") is not None, clean.get("threshold_usd") is not None
        return {
            "threshold_pct": _require_finite_number(clean["threshold_pct"], "params.threshold_pct", min_val=0.0, exclusive_min=True) if has_pct else (None if has_usd else 80.0),
            "threshold_usd": _require_finite_number(clean["threshold_usd"], "params.threshold_usd", min_val=0.0, exclusive_min=True) if has_usd else None,
        }
    if template == "plateau_watch":
        return {"window": _require_int(merged.get("window"), "params.window", minimum=2, maximum=100), "min_improvement": _require_finite_number(merged.get("min_improvement"), "params.min_improvement", min_val=0.0), "direction": _check_direction(merged.get("direction"))}
    if template == "experiment_review_due":
        key = merged.get("experiment_id")
        return {"experiment_id": _require_clean_str(key, "params.experiment_id", max_len=96)} if key is not None else {}
    if template == "research_milestone":
        return {"objective_id": _require_clean_str(merged.get("objective_id"), "params.objective_id", max_len=96)}
    if template == "completion_wake":
        states = merged.get("states")
        if not isinstance(states, list) or not states:
            raise TemperBoxValidationError("params.states must be a non-empty list")
        return {"states": [_require_clean_str(s, f"params.states[{i}]", max_len=64).lower() for i, s in enumerate(states)]}
    if template == "predicate_watch":
        if sorted(set(clean) - {"field", "op", "value"}):
            raise TemperBoxValidationError("predicate_watch supports only field, op, value")
        fname = _require_clean_str(clean.get("field"), "params.field", max_len=128)
        if fname not in ALLOWED_PREDICATE_FIELDS:
            raise TemperBoxValidationError(f"params.field {fname!r} is not allowlisted")
        op = _OP_ALIASES.get(_require_clean_str(clean.get("op"), "params.op", max_len=32))
        if op is None or "value" not in clean:
            raise TemperBoxValidationError("predicate_watch requires supported op and value")
        val = clean["value"]
        if op in _ORDERING_OPS:
            _require_finite_number(val, "params.value")
        elif (op == "in" and not isinstance(val, list)) or (op == "contains" and not isinstance(val, str)):
            raise TemperBoxValidationError(f"Invalid params.value type for operator {op!r}")
        return {"field": fname, "op": op, "value": val}
    if template == "metric_sparkline":
        metric = merged.get("metric")
        return {"max_points": _require_int(merged.get("max_points"), "params.max_points", minimum=2, maximum=120), "metric": _require_clean_str(metric, "params.metric", max_len=64) if metric is not None else None}
    if template in {"slot_telemetry", "budget_burn"}:
        key, lo, hi = ("max_rows", 1, 32) if template == "slot_telemetry" else ("bar_width", 4, 60)
        return {key: _require_int(merged.get(key), f"params.{key}", minimum=lo, maximum=hi)}

    if template == FLEET_ROWS_TEMPLATE:
        _require_int(merged["version"], "params.version", minimum=1, maximum=1)
        if merged["source"] != "fleet":
            raise TemperBoxValidationError("params.source must be 'fleet'")
        if merged["selection"] not in _FLEET_ROW_SELECTIONS:
            raise TemperBoxValidationError("params.selection must be all, active, or completed")
        if merged["layout"] not in _FLEET_ROW_LAYOUTS:
            raise TemperBoxValidationError("params.layout must be wrap or compact")
        columns = merged["columns"]
        allowed_columns = spec.param_schema["columns"]["items"]["enum"]
        if not isinstance(columns, list) or not 1 <= len(columns) <= len(allowed_columns):
            raise TemperBoxValidationError(
                f"params.columns must contain 1..{len(allowed_columns)} items"
            )
        for column in columns:
            if column not in allowed_columns:
                raise TemperBoxValidationError(f"params.columns contains unsupported field {column!r}")
        if len(set(columns)) != len(columns):
            raise TemperBoxValidationError("params.columns must not contain duplicate fields")
        return {**merged, "columns": list(columns)}

    raw_fields = merged.get("fields")
    if not isinstance(raw_fields, list) or not raw_fields or len(raw_fields) > 16:
        raise TemperBoxValidationError("params.fields must contain 1..16 items")
    out_fields: list[dict[str, Any]] = []
    for idx, entry in enumerate(raw_fields):
        if not isinstance(entry, Mapping) or sorted(set(entry) - {"label", "field", "value"}):
            raise TemperBoxValidationError(f"Invalid params.fields[{idx}] entry")
        label = _require_clean_str(entry.get("label"), f"params.fields[{idx}].label", max_len=64)
        has_field, has_value = entry.get("field") is not None, "value" in entry
        if has_field == has_value:
            raise TemperBoxValidationError(f"params.fields[{idx}] must set one of 'field' or 'value'")
        if has_field:
            fname = _require_clean_str(entry["field"], f"params.fields[{idx}].field", max_len=128)
            if fname not in ALLOWED_PREDICATE_FIELDS:
                raise TemperBoxValidationError(f"params.fields[{idx}].field {fname!r} is not allowlisted")
            out_fields.append({"label": label, "field": fname})
        else:
            if isinstance(entry["value"], (dict, list)):
                raise TemperBoxValidationError(f"params.fields[{idx}].value must be scalar")
            out_fields.append({"label": label, "value": entry["value"]})
    return {"fields": out_fields}


_UNSET_MAX_FIRES = object()


def validate_temper_box_spec(
    template: str, *, title: str | None = None, params: Mapping[str, Any] | None = None,
    actions: Sequence[str] | None = None, cooldown_seconds: int | None = None,
    max_fires: Any = _UNSET_MAX_FIRES, owner_kind: OwnerKind | str = OwnerKind.USER,
    owner_id: str = "user", run_id: str | None = None,
) -> ValidatedTemperBoxSpec:
    """Validate and normalize a Temper Box spec fail-closed against TigerStyle guardrails."""
    if not isinstance(template, str) or template not in _TEMPLATES:
        raise TemperBoxValidationError(f"Unknown temper box template {template!r}")
    spec = _TEMPLATES[template]
    parsed_owner = parse_owner_kind(owner_kind)
    clean_owner_id = _require_clean_str(owner_id, "owner_id", max_len=128)
    clean_run_id = _require_clean_str(run_id, "run_id", max_len=256) if run_id is not None else None
    clean_title = _require_clean_str(title, "title", max_len=160) if title is not None else spec.title

    if actions is None:
        resolved_actions = spec.default_actions
    else:
        if isinstance(actions, (str, bytes)) or not isinstance(actions, Sequence) or not actions:
            raise TemperBoxValidationError("actions must be a non-empty array of action strings")
        seen: list[str] = []
        for idx, item in enumerate(actions):
            act = _require_clean_str(item, f"actions[{idx}]", max_len=64)
            if act not in ALLOWED_ACTIONS:
                raise TemperBoxValidationError(f"Unsupported action {act!r}")
            if act not in seen:
                seen.append(act)
        resolved_actions = tuple(seen)

    has_wake = "wake_agent" in resolved_actions
    resolved_cooldown = (max(MIN_WAKE_COOLDOWN_SECONDS, spec.default_cooldown_seconds) if has_wake else spec.default_cooldown_seconds) if cooldown_seconds is None else _require_int(cooldown_seconds, "cooldown_seconds", minimum=0, maximum=86_400)
    if has_wake and resolved_cooldown < MIN_WAKE_COOLDOWN_SECONDS:
        raise TemperBoxValidationError(f"cooldown_seconds must be >= {MIN_WAKE_COOLDOWN_SECONDS} when 'wake_agent' is in actions")

    if max_fires is _UNSET_MAX_FIRES:
        resolved_max_fires = spec.default_max_fires if (not has_wake or spec.default_max_fires is not None) else DEFAULT_WAKE_MAX_FIRES
    elif max_fires is None:
        if has_wake:
            raise TemperBoxValidationError("max_fires must be >= 1 when 'wake_agent' is in actions")
        resolved_max_fires = None
    else:
        resolved_max_fires = _require_int(max_fires, "max_fires", minimum=1, maximum=10_000)

    if template == FLEET_ROWS_TEMPLATE:
        if clean_run_id is not None:
            raise TemperBoxValidationError("fleet_rows applies to the fleet and cannot specify run_id")
        if resolved_actions != ("render_panel",) or resolved_cooldown or resolved_max_fires is not None:
            raise TemperBoxValidationError("fleet_rows supports only render_panel without a cooldown or fire limit")

    if params is not None and not isinstance(params, Mapping):
        raise TemperBoxValidationError("params must be a JSON object")
    return ValidatedTemperBoxSpec(
        template=template, title=clean_title, owner_kind=parsed_owner, owner_id=clean_owner_id,
        run_id=clean_run_id, params=_validate_template_params(template, params or {}),
        actions=resolved_actions, cooldown_seconds=resolved_cooldown, max_fires=resolved_max_fires,
    )
