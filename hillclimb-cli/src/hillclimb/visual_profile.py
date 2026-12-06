"""Pure deterministic `synth.visual-profile.v1` 7-scope manifest resolver.

Implements the frozen Track A1 `synth.visual-profile.v1` contract across
independent `"preview"` and `"full"` surfaces with exact 7-scope cascade order:
    default -> algorithm -> dataset -> container_harbor -> algorithm_dataset -> run -> session

Zero I/O. Every emitted manifest conforms strictly to
`protocols/decision_schemas/synth.visual-profile.v1.schema.json` and matches the
Rust implementation in `hillclimb-core/src/visual_profile.rs` byte-for-byte.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import json
from typing import Any, Literal

__all__ = [
    "AVAILABILITY_STATES",
    "CASCADE_ORDER",
    "DECK_TIERS",
    "SCHEMA_VERSION",
    "AvailabilityState",
    "ContainerCapabilities",
    "ContainerHarborSelector",
    "DeckSpec",
    "DeckTier",
    "FieldAvailabilityInfo",
    "FieldBinding",
    "ProfileScope",
    "ReducerContract",
    "ScopePatch",
    "ScopeSelector",
    "SurfaceKind",
    "SurfaceSpec",
    "VisualDensity",
    "VisualProfileManifest",
    "WidgetKind",
    "WidgetSpec",
    "canonical_json",
    "normalize_algorithm_id",
    "normalize_dataset_id",
    "resolve_visual_profile_manifest",
]

SCHEMA_VERSION = "synth.visual-profile.v1"

ProfileScope = Literal[
    "default",
    "algorithm",
    "dataset",
    "container_harbor",
    "algorithm_dataset",
    "run",
    "session",
]
DeckTier = Literal["core", "algo", "target", "joint"]
AvailabilityState = Literal["known", "unavailable", "stale", "not_applicable"]
VisualDensity = Literal["compact", "standard", "detailed"]
SurfaceKind = Literal["preview", "full"]
WidgetKind = Literal[
    "metric_strip",
    "progress_4family",
    "series",
    "scatter",
    "table",
    "tree",
    "world_frame",
    "log_tail",
    "custom_card",
]

CASCADE_ORDER: tuple[ProfileScope, ...] = (
    "default",
    "algorithm",
    "dataset",
    "container_harbor",
    "algorithm_dataset",
    "run",
    "session",
)
DECK_TIERS: tuple[DeckTier, ...] = ("core", "algo", "target", "joint")
AVAILABILITY_STATES: tuple[AvailabilityState, ...] = (
    "known",
    "unavailable",
    "stale",
    "not_applicable",
)

_SCOPE_RANK: dict[str, int] = {scope: idx for idx, scope in enumerate(CASCADE_ORDER)}
_TIER_RANK: dict[str, int] = {tier: idx for idx, tier in enumerate(DECK_TIERS)}


def normalize_algorithm_id(algorithm: str | None) -> str | None:
    """Normalize algorithm aliases to canonical selector keys."""
    if not algorithm:
        return None
    raw = str(algorithm).strip().lower().replace("_", "-")
    aliases = {
        "autoresearch": "ar-single",
        "ar-single": "ar-single",
        "autoresearch-swarms": "ar-swarm",
        "ar-swarm": "ar-swarm",
        "swarms-v2": "ar-swarm",
        "go-ex": "gelo",
        "gelo": "gelo",
        "gepa": "gepa",
        "gepa-ai": "gepa-ai",
        "miprov2": "mipro",
        "mipro": "mipro",
        "mapo": "mapo",
        "ohco": "ohco",
    }
    return aliases.get(raw, raw) or None


def normalize_dataset_id(dataset: str | None) -> str | None:
    """Normalize dataset / target aliases to canonical selector keys."""
    if not dataset:
        return None
    raw = str(dataset).strip().lower().replace("_", "-")
    aliases = {
        "craftax-classic": "craftax",
        "craftax": "craftax",
        "banking-77": "banking77",
        "banking77": "banking77",
        "nethack-classic": "nethack",
        "nethack": "nethack",
        "healthbench-2": "healthbench2",
        "healthbench2": "healthbench2",
    }
    return aliases.get(raw, raw) or None


@dataclass(frozen=True, slots=True)
class ContainerCapabilities:
    live_frames: bool = False
    checkpoints: bool = False
    sealed_verifier: bool = True
    progress_families: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "live_frames": bool(self.live_frames),
            "checkpoints": bool(self.checkpoints),
            "sealed_verifier": bool(self.sealed_verifier),
            "progress_families": bool(self.progress_families),
        }

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> ContainerCapabilities:
        return cls(
            live_frames=bool(data.get("live_frames", False)),
            checkpoints=bool(data.get("checkpoints", False)),
            sealed_verifier=bool(data.get("sealed_verifier", True)),
            progress_families=bool(data.get("progress_families", True)),
        )


@dataclass(frozen=True, slots=True)
class ContainerHarborSelector:
    container_subtype: str | None = None
    compute_provider: str | None = None
    capabilities: ContainerCapabilities | None = None
    target_id: str | None = None
    harness: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.container_subtype is not None:
            out["container_subtype"] = self.container_subtype
        if self.compute_provider is not None:
            out["compute_provider"] = self.compute_provider
        if self.capabilities is not None:
            out["capabilities"] = self.capabilities.to_dict()
        if self.target_id is not None:
            out["target_id"] = self.target_id
        if self.harness is not None:
            out["harness"] = self.harness
        return out

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> ContainerHarborSelector:
        caps_raw = data.get("capabilities")
        caps = ContainerCapabilities.from_mapping(caps_raw) if isinstance(caps_raw, Mapping) else None
        return cls(
            container_subtype=str(data["container_subtype"]) if data.get("container_subtype") is not None else None,
            compute_provider=str(data["compute_provider"]) if data.get("compute_provider") is not None else None,
            capabilities=caps,
            target_id=str(data["target_id"]) if data.get("target_id") is not None else None,
            harness=str(data["harness"]) if data.get("harness") is not None else None,
        )


@dataclass(frozen=True, slots=True)
class ScopeSelector:
    algorithm: str | None = None
    dataset: str | None = None
    container_harbor: ContainerHarborSelector | None = None
    run_id: str | None = None
    session_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        ch_dict = self.container_harbor.to_dict() if self.container_harbor is not None else {}
        return {
            "algorithm": self.algorithm,
            "dataset": self.dataset,
            "container_harbor": ch_dict or None,
            "run_id": self.run_id,
            "session_id": self.session_id,
        }

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> ScopeSelector:
        ch_raw = data.get("container_harbor")
        ch = ContainerHarborSelector.from_mapping(ch_raw) if isinstance(ch_raw, Mapping) and ch_raw else None
        return cls(
            algorithm=normalize_algorithm_id(data.get("algorithm")),
            dataset=normalize_dataset_id(data.get("dataset")),
            container_harbor=ch,
            run_id=str(data["run_id"]) if data.get("run_id") else None,
            session_id=str(data["session_id"]) if data.get("session_id") else None,
        )


@dataclass(frozen=True, slots=True)
class FieldAvailabilityInfo:
    availability: AvailabilityState = "known"
    unavailable_reason_code: str | None = None
    unit: str | None = None


@dataclass(frozen=True, slots=True)
class FieldBinding:
    field: str
    availability: AvailabilityState
    source_scope: ProfileScope
    label: str | None = None
    unit: str | None = None
    unavailable_reason_code: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "field": self.field,
            "availability": self.availability,
            "source_scope": self.source_scope,
        }
        if self.label is not None:
            out["label"] = self.label
        if self.unit is not None:
            out["unit"] = self.unit
        if self.unavailable_reason_code is not None:
            out["unavailable_reason_code"] = self.unavailable_reason_code
        return out


@dataclass(frozen=True, slots=True)
class WidgetSpec:
    widget_id: str
    kind: WidgetKind
    title: str
    source_deck: DeckTier
    fields: tuple[str, ...]
    overflow: Literal["wrap", "scroll"] = "wrap"
    max_rows: int | None = None
    max_items: int | None = None
    max_width_cols: int | None = None
    max_height_rows: int | None = None
    availability: AvailabilityState | None = None
    options: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "widget_id": self.widget_id,
            "kind": self.kind,
            "title": self.title,
            "source_deck": self.source_deck,
            "fields": list(self.fields),
            "overflow": self.overflow,
        }
        if self.max_rows is not None:
            out["max_rows"] = self.max_rows
        if self.max_items is not None:
            out["max_items"] = self.max_items
        if self.max_width_cols is not None:
            out["max_width_cols"] = self.max_width_cols
        if self.max_height_rows is not None:
            out["max_height_rows"] = self.max_height_rows
        if self.availability is not None:
            out["availability"] = self.availability
        if self.options:
            out["options"] = dict(sorted(self.options.items()))
        return out

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> WidgetSpec:
        return cls(
            widget_id=str(data["widget_id"]),
            kind=data["kind"],
            title=str(data["title"]),
            source_deck=data["source_deck"],
            fields=tuple(str(f) for f in data["fields"]),
            overflow=data.get("overflow", "wrap"),
            max_rows=data.get("max_rows"),
            max_items=data.get("max_items"),
            max_width_cols=data.get("max_width_cols"),
            max_height_rows=data.get("max_height_rows"),
            availability=data.get("availability"),
            options=dict(data.get("options") or {}),
        )


@dataclass(frozen=True, slots=True)
class DeckSpec:
    deck_id: str
    tier: DeckTier
    title: str
    required: bool
    collapse_when_empty: bool
    widgets: tuple[WidgetSpec, ...]
    availability: AvailabilityState | None = None
    supersedes_decks: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "deck_id": self.deck_id,
            "tier": self.tier,
            "title": self.title,
            "required": bool(self.required),
            "collapse_when_empty": bool(self.collapse_when_empty),
            "widgets": [w.to_dict() for w in self.widgets],
        }
        if self.availability is not None:
            out["availability"] = self.availability
        if self.supersedes_decks:
            out["supersedes_decks"] = list(self.supersedes_decks)
        return out

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> DeckSpec:
        return cls(
            deck_id=str(data["deck_id"]),
            tier=data["tier"],
            title=str(data["title"]),
            required=bool(data["required"]),
            collapse_when_empty=bool(data["collapse_when_empty"]),
            widgets=tuple(WidgetSpec.from_mapping(w) for w in data["widgets"]),
            availability=data.get("availability"),
            supersedes_decks=tuple(str(d) for d in (data.get("supersedes_decks") or ())),
        )


@dataclass(frozen=True, slots=True)
class ScopePatch:
    scope: ProfileScope
    surface: SurfaceKind
    fields: tuple[str, ...] | None = None
    add_fields: tuple[str, ...] = ()
    hide_fields: tuple[str, ...] = ()
    add_decks: tuple[DeckSpec, ...] = ()
    hide_decks: tuple[str, ...] = ()
    title: str | None = None
    density: VisualDensity | None = None
    show_milestones: bool | None = None
    show_pinned_cards: bool | None = None
    max_fields: int | None = None
    labels: Mapping[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"scope": self.scope, "surface": self.surface}
        if self.fields is not None:
            out["fields"] = list(self.fields)
        if self.add_fields:
            out["add_fields"] = list(self.add_fields)
        if self.hide_fields:
            out["hide_fields"] = list(self.hide_fields)
        if self.add_decks:
            out["add_decks"] = [d.to_dict() for d in self.add_decks]
        if self.hide_decks:
            out["hide_decks"] = list(self.hide_decks)
        if self.title is not None:
            out["title"] = self.title
        if self.density is not None:
            out["density"] = self.density
        if self.show_milestones is not None:
            out["show_milestones"] = self.show_milestones
        if self.show_pinned_cards is not None:
            out["show_pinned_cards"] = self.show_pinned_cards
        if self.max_fields is not None:
            out["max_fields"] = self.max_fields
        if self.labels:
            out["labels"] = dict(sorted(self.labels.items()))
        return out

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> ScopePatch:
        scope = data["scope"]
        if scope not in _SCOPE_RANK:
            raise ValueError(f"Invalid ProfileScope: {scope!r}")
        surface = data["surface"]
        if surface not in ("preview", "full"):
            raise ValueError(f"Invalid SurfaceKind: {surface!r}")
        raw_fields = data.get("fields")
        return cls(
            scope=scope,
            surface=surface,
            fields=tuple(str(f) for f in raw_fields) if raw_fields is not None else None,
            add_fields=tuple(str(f) for f in (data.get("add_fields") or ())),
            hide_fields=tuple(str(f) for f in (data.get("hide_fields") or ())),
            add_decks=tuple(DeckSpec.from_mapping(d) for d in (data.get("add_decks") or ())),
            hide_decks=tuple(str(d) for d in (data.get("hide_decks") or ())),
            title=str(data["title"]) if data.get("title") is not None else None,
            density=data.get("density"),
            show_milestones=data.get("show_milestones"),
            show_pinned_cards=data.get("show_pinned_cards"),
            max_fields=data.get("max_fields"),
            labels={str(k): str(v) for k, v in (data.get("labels") or {}).items()},
        )


@dataclass(frozen=True, slots=True)
class ReducerContract:
    missing_value_policy: Literal["preserve_availability"] = "preserve_availability"
    default_overflow: Literal["wrap"] = "wrap"
    max_payload_bytes: int = 524288
    max_rows: int = 20000
    refresh_hz: float = 1.0
    preserve_active_edits: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "missing_value_policy": self.missing_value_policy,
            "default_overflow": self.default_overflow,
            "max_payload_bytes": self.max_payload_bytes,
            "max_rows": self.max_rows,
            "refresh_hz": self.refresh_hz,
            "preserve_active_edits": self.preserve_active_edits,
        }


@dataclass(frozen=True, slots=True)
class SurfaceSpec:
    surface: SurfaceKind
    title: str
    density: VisualDensity
    show_milestones: bool
    show_pinned_cards: bool
    max_fields: int
    fields: tuple[FieldBinding, ...]
    decks: tuple[DeckSpec, ...]
    hidden_fields: tuple[str, ...] = ()
    hidden_decks: tuple[str, ...] = ()
    labels: Mapping[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "surface": self.surface,
            "title": self.title,
            "density": self.density,
            "show_milestones": self.show_milestones,
            "show_pinned_cards": self.show_pinned_cards,
            "max_fields": self.max_fields,
            "fields": [f.to_dict() for f in self.fields],
            "decks": [d.to_dict() for d in self.decks],
        }
        if self.hidden_fields:
            out["hidden_fields"] = list(self.hidden_fields)
        if self.hidden_decks:
            out["hidden_decks"] = list(self.hidden_decks)
        if self.labels:
            out["labels"] = dict(sorted(self.labels.items()))
        return out


@dataclass(frozen=True, slots=True)
class VisualProfileManifest:
    schema_version: Literal["synth.visual-profile.v1"]
    profile_id: str
    revision: int
    scope: ProfileScope
    cascade_order: tuple[ProfileScope, ...]
    applied_scopes: tuple[ProfileScope, ...]
    selector: ScopeSelector
    preview: SurfaceSpec
    full: SurfaceSpec
    reducer: ReducerContract
    field_sources: Mapping[str, ProfileScope]
    setting_sources: Mapping[str, ProfileScope]
    scope_patches: tuple[ScopePatch, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schema_version": self.schema_version,
            "profile_id": self.profile_id,
            "revision": self.revision,
            "scope": self.scope,
            "cascade_order": list(self.cascade_order),
            "applied_scopes": list(self.applied_scopes),
            "selector": self.selector.to_dict(),
            "surfaces": {
                "preview": self.preview.to_dict(),
                "full": self.full.to_dict(),
            },
            "reducer": self.reducer.to_dict(),
            "field_sources": dict(sorted(self.field_sources.items())),
            "setting_sources": dict(sorted(self.setting_sources.items())),
        }
        if self.scope_patches:
            out["scope_patches"] = [p.to_dict() for p in self.scope_patches]
        return out


def canonical_json(value: Any) -> str:
    """Serialize any JSON-compatible value into canonical sorted-key UTF-8 JSON."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _derive_profile_id(selector: ScopeSelector) -> str:
    algo = selector.algorithm
    dataset = selector.dataset
    base = f"{algo}__{dataset}" if (algo and dataset) else (algo or dataset or "core")
    ch = selector.container_harbor
    if ch is not None and ch.container_subtype in ("harbor", "container"):
        return f"{base}.{ch.container_subtype}"
    return base


class _SurfaceAccumulator:
    def __init__(self, surface: SurfaceKind) -> None:
        self.surface = surface
        self.title = "Run preview" if surface == "preview" else "Run overview"
        self.density: VisualDensity = "compact" if surface == "preview" else "detailed"
        self.show_milestones = True
        self.show_pinned_cards = surface == "full"
        self.max_fields = 6 if surface == "preview" else 16
        self.fields: list[str] = []
        self.field_sources: dict[str, ProfileScope] = {}
        self.hidden_fields: list[str] = []
        self.decks: list[DeckSpec] = []
        self.hidden_decks: list[str] = []
        self.labels: dict[str, str] = {}
        self.setting_sources: dict[str, ProfileScope] = {}

    def apply(self, patch: ScopePatch) -> None:
        scope = patch.scope
        if patch.fields is not None:
            self.fields = list(dict.fromkeys(patch.fields))
            self.field_sources = {f: scope for f in self.fields}
            self.hidden_fields = [f for f in self.hidden_fields if f not in self.fields]
            self.setting_sources[f"{self.surface}.fields"] = scope
        for name in patch.add_fields:
            if name not in self.fields:
                self.fields.append(name)
            self.field_sources[name] = scope
            if name in self.hidden_fields:
                self.hidden_fields.remove(name)
        for name in patch.hide_fields:
            if name in self.fields:
                self.fields.remove(name)
            self.field_sources.pop(name, None)
            if name not in self.hidden_fields:
                self.hidden_fields.append(name)
        for deck in patch.add_decks:
            replaced = False
            for idx, existing in enumerate(self.decks):
                if existing.deck_id == deck.deck_id:
                    self.decks[idx] = deck
                    replaced = True
                    break
            if not replaced:
                self.decks.append(deck)
            if deck.deck_id in self.hidden_decks:
                self.hidden_decks.remove(deck.deck_id)
        for deck_id in patch.hide_decks:
            self.decks = [d for d in self.decks if d.deck_id != deck_id]
            if deck_id not in self.hidden_decks:
                self.hidden_decks.append(deck_id)
        if patch.title is not None:
            self.title = patch.title
            self.setting_sources[f"{self.surface}.title"] = scope
        if patch.density is not None:
            self.density = patch.density
            self.setting_sources[f"{self.surface}.density"] = scope
        if patch.show_milestones is not None:
            self.show_milestones = patch.show_milestones
            self.setting_sources[f"{self.surface}.show_milestones"] = scope
        if patch.show_pinned_cards is not None:
            self.show_pinned_cards = patch.show_pinned_cards
            self.setting_sources[f"{self.surface}.show_pinned_cards"] = scope
        if patch.max_fields is not None:
            if patch.max_fields < 1 or patch.max_fields > 64:
                raise ValueError(f"max_fields must be in 1..64, got {patch.max_fields}")
            self.max_fields = patch.max_fields
            self.setting_sources[f"{self.surface}.max_fields"] = scope
        if patch.labels:
            for k, v in sorted(patch.labels.items()):
                self.labels[k] = v
            self.setting_sources[f"{self.surface}.labels"] = scope

    def build(self, availability_map: Mapping[str, FieldAvailabilityInfo]) -> SurfaceSpec:
        ordered_decks = tuple(sorted(self.decks, key=lambda d: _TIER_RANK[d.tier]))
        bindings: list[FieldBinding] = []
        for field_ref in self.fields[: self.max_fields]:
            info = availability_map.get(field_ref)
            avail: AvailabilityState = info.availability if info is not None else "known"
            reason = (
                info.unavailable_reason_code
                if info is not None and avail in ("unavailable", "stale")
                else None
            )
            unit = info.unit if info is not None else None
            bindings.append(
                FieldBinding(
                    field=field_ref,
                    availability=avail,
                    source_scope=self.field_sources[field_ref],
                    label=self.labels.get(field_ref),
                    unit=unit,
                    unavailable_reason_code=reason,
                )
            )
        return SurfaceSpec(
            surface=self.surface,
            title=self.title,
            density=self.density,
            show_milestones=self.show_milestones,
            show_pinned_cards=self.show_pinned_cards,
            max_fields=self.max_fields,
            fields=tuple(bindings),
            decks=ordered_decks,
            hidden_fields=tuple(self.hidden_fields),
            hidden_decks=tuple(self.hidden_decks),
            labels=dict(sorted(self.labels.items())),
        )


def resolve_visual_profile_manifest(
    selector: ScopeSelector,
    *,
    patches: Sequence[ScopePatch] = (),
    availability_map: Mapping[str, FieldAvailabilityInfo] | None = None,
    revision: int = 1,
    reducer: ReducerContract | None = None,
    profile_id: str | None = None,
) -> VisualProfileManifest:
    """Resolve a canonical `synth.visual-profile.v1` manifest across all 7 scopes."""
    from .visual_profile_defaults import (
        algorithm_patches,
        container_harbor_patches,
        core_default_patches,
        dataset_patches,
        joint_patches,
    )

    if revision < 1:
        raise ValueError(f"revision must be >= 1, got {revision}")
    norm_selector = ScopeSelector(
        algorithm=normalize_algorithm_id(selector.algorithm),
        dataset=normalize_dataset_id(selector.dataset),
        container_harbor=selector.container_harbor,
        run_id=selector.run_id,
        session_id=selector.session_id,
    )
    avail = availability_map or {}

    builtin_by_scope: dict[ProfileScope, list[ScopePatch]] = {scope: [] for scope in CASCADE_ORDER}
    builtin_by_scope["default"].extend(core_default_patches())
    builtin_by_scope["algorithm"].extend(algorithm_patches(norm_selector.algorithm))
    builtin_by_scope["dataset"].extend(dataset_patches(norm_selector.dataset))
    builtin_by_scope["container_harbor"].extend(container_harbor_patches(norm_selector.container_harbor))
    builtin_by_scope["algorithm_dataset"].extend(joint_patches(norm_selector.algorithm, norm_selector.dataset))

    explicit_by_scope: dict[ProfileScope, list[ScopePatch]] = {scope: [] for scope in CASCADE_ORDER}
    for patch in patches:
        if patch.scope not in _SCOPE_RANK:
            raise ValueError(f"Invalid patch scope: {patch.scope!r}")
        explicit_by_scope[patch.scope].append(patch)

    preview_acc = _SurfaceAccumulator("preview")
    full_acc = _SurfaceAccumulator("full")
    applied_scopes: list[ProfileScope] = []

    for scope in CASCADE_ORDER:
        layer = [*builtin_by_scope[scope], *explicit_by_scope[scope]]
        if not layer:
            continue
        applied_scopes.append(scope)
        for patch in layer:
            if patch.surface == "preview":
                preview_acc.apply(patch)
            else:
                full_acc.apply(patch)

    preview_spec = preview_acc.build(avail)
    full_spec = full_acc.build(avail)

    merged_field_sources: dict[str, ProfileScope] = {}
    for binding in preview_spec.fields:
        merged_field_sources[binding.field] = binding.source_scope
    for binding in full_spec.fields:
        merged_field_sources[binding.field] = binding.source_scope

    merged_setting_sources: dict[str, ProfileScope] = {
        **preview_acc.setting_sources,
        **full_acc.setting_sources,
    }
    retained_patches = tuple(
        sorted(patches, key=lambda p: (_SCOPE_RANK[p.scope], 0 if p.surface == "preview" else 1))
    )[:7]

    return VisualProfileManifest(
        schema_version=SCHEMA_VERSION,
        profile_id=profile_id or _derive_profile_id(norm_selector),
        revision=revision,
        scope=applied_scopes[-1],
        cascade_order=CASCADE_ORDER,
        applied_scopes=tuple(applied_scopes),
        selector=norm_selector,
        preview=preview_spec,
        full=full_spec,
        reducer=reducer or ReducerContract(),
        field_sources=merged_field_sources,
        setting_sources=merged_setting_sources,
        scope_patches=retained_patches,
    )
