"""Shared presentation model for presets, worker-authored cards, and scoped visual profiles.

Unifies three presentation surfaces across both the embedded TUI and standalone Rex panels:
1. Named layout presets with atomic JSON persistence (`HILLCLIMB_HOME/presets.json`) and
   an immutable session preview/commit/undo stack (`apply_preview`, `commit_preview`, `undo`).
2. Pinned worker-authored cards (`PinnedCard`) rendered identically in embedded and
   standalone Rex viewers (`render_pinned_card_lines`, `render_pinned_cards_panel`).
3. Scoped visual profiles (`VisualProfile`, `resolve_visual_profile`) with independent
   defaults for `"preview"` vs `"full"` surfaces and layered override precedence:
   `default -> algorithm -> dataset -> algorithm_dataset -> run -> session`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Literal, Optional

from rich.text import Text

__all__ = [
    "MAX_CARD_ROWS",
    "MAX_UNDO_DEPTH",
    "NamedLayoutPreset",
    "PinnedCard",
    "PresentationSessionState",
    "ProfileScope",
    "SCOPE_ORDER",
    "VisualDensity",
    "VisualProfile",
    "VisualProfilePatch",
    "VisualSurface",
    "apply_preview",
    "cards_for_run",
    "commit_preview",
    "delete_named_preset",
    "discard_preview",
    "hillclimb_home",
    "load_named_presets",
    "load_pinned_cards",
    "normalize_algorithm_key",
    "normalize_dataset_key",
    "pin_card",
    "pinned_cards_store_path",
    "presets_store_path",
    "remove_pinned_card",
    "render_pinned_card_lines",
    "render_pinned_cards_panel",
    "resolve_visual_profile",
    "save_named_preset",
    "save_named_presets",
    "save_pinned_card",
    "undo",
    "unpin_card",
]

VisualSurface = Literal["preview", "full"]
VisualDensity = Literal["compact", "standard", "detailed"]
ProfileScope = Literal[
    "default",
    "algorithm",
    "dataset",
    "container_harbor",
    "algorithm_dataset",
    "run",
    "session",
]

SCOPE_ORDER: tuple[ProfileScope, ...] = (
    "default",
    "algorithm",
    "dataset",
    "container_harbor",
    "algorithm_dataset",
    "run",
    "session",
)

MAX_UNDO_DEPTH = 32
MAX_CARD_ROWS = 12
_PRESET_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_SPARK_BLOCKS = "▁▂▃▄▅▆▇█"


def hillclimb_home() -> Path:
    """Resolve `$HILLCLIMB_HOME` (defaulting to `~/.hillclimb`)."""
    raw = os.environ.get("HILLCLIMB_HOME")
    return Path(raw).expanduser() if raw else Path.home() / ".hillclimb"


def presets_store_path(path: Path | None = None) -> Path:
    """Return the path to the persistent named presets JSON file."""
    return path if path is not None else hillclimb_home() / "presets.json"


def pinned_cards_store_path(path: Path | None = None) -> Path:
    """Return the path to the persistent pinned worker-authored cards JSON file."""
    return path if path is not None else hillclimb_home() / "pinned_cards.json"


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically persist JSON to `path` via temp file + fsync + replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    with tempfile.NamedTemporaryFile(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _normalize_preset_name(name: str) -> str:
    cleaned = str(name).strip().lower()
    if not cleaned or not _PRESET_NAME_RE.match(cleaned):
        raise ValueError(
            f"Invalid layout preset name {name!r}; expected lowercase ASCII [a-z0-9_-] (1-64 chars)"
        )
    return cleaned


def _plain_text(value: object) -> str:
    """Convert any worker-supplied value to sanitized single-line plain text."""
    text = str(value).replace("\r", " ").replace("\n", " ")
    return "".join(ch for ch in text if ch >= " " or ch == "\t").strip()


# ---------------------------------------------------------------------------
# 1. Named Layout Presets & Session Preview / Commit / Undo State
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class NamedLayoutPreset:
    """A user- or agent-authored layout preset persisted in `presets.json`."""

    name: str
    spec: Mapping[str, Any]
    description: str = ""
    version: int = 1

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _normalize_preset_name(self.name))
        if not isinstance(self.spec, Mapping):
            raise ValueError("NamedLayoutPreset.spec must be a mapping")
        object.__setattr__(self, "spec", deepcopy(dict(self.spec)))
        object.__setattr__(self, "description", str(self.description))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "spec": deepcopy(dict(self.spec)),
            "description": self.description,
            "version": self.version,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> NamedLayoutPreset:
        if not isinstance(data, Mapping):
            raise ValueError("Preset entry must be a JSON object")
        raw_name = data.get("name")
        raw_spec = data.get("spec")
        if not isinstance(raw_name, str) or not isinstance(raw_spec, Mapping):
            raise ValueError("Preset entry requires string 'name' and object 'spec'")
        raw_version = data.get("version", 1)
        if isinstance(raw_version, bool) or not isinstance(raw_version, int) or raw_version < 1:
            raise ValueError(f"Invalid preset version: {raw_version!r}")
        return cls(
            name=raw_name,
            spec=raw_spec,
            description=str(data.get("description") or ""),
            version=raw_version,
        )


def load_named_presets(path: Path | None = None) -> dict[str, NamedLayoutPreset]:
    """Load saved custom presets from `HILLCLIMB_HOME/presets.json`."""
    store = presets_store_path(path)
    if not store.exists():
        return {}
    try:
        raw = json.loads(store.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in presets store {store}: {exc.msg}") from exc
    if not isinstance(raw, Mapping):
        raise ValueError(f"Presets store {store} must contain a JSON object")
    entries = raw.get("presets", {})
    if not isinstance(entries, Mapping):
        raise ValueError(f"Presets store {store} field 'presets' must be a JSON object")
    loaded: dict[str, NamedLayoutPreset] = {}
    for key, entry in entries.items():
        if isinstance(entry, Mapping):
            merged = dict(entry)
            merged.setdefault("name", str(key))
            preset = NamedLayoutPreset.from_dict(merged)
            loaded[preset.name] = preset
    return loaded


def save_named_presets(
    presets: Mapping[str, NamedLayoutPreset],
    path: Path | None = None,
) -> None:
    """Atomically write the full named-presets registry to disk."""
    store = presets_store_path(path)
    payload = {
        "version": 1,
        "presets": {
            preset.name: preset.to_dict()
            for preset in sorted(presets.values(), key=lambda item: item.name)
        },
    }
    _atomic_write_json(store, payload)


def save_named_preset(
    preset: NamedLayoutPreset,
    path: Path | None = None,
) -> dict[str, NamedLayoutPreset]:
    """Upsert a single named preset atomically and return the updated registry."""
    presets = load_named_presets(path)
    presets[preset.name] = preset
    save_named_presets(presets, path)
    return presets


def delete_named_preset(name: str, path: Path | None = None) -> bool:
    """Delete a named preset from disk; returns True if it existed."""
    normalized = _normalize_preset_name(name)
    presets = load_named_presets(path)
    if normalized not in presets:
        return False
    del presets[normalized]
    save_named_presets(presets, path)
    return True


# ---------------------------------------------------------------------------
# 2. Pinned Worker-Authored Cards
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PinnedCard:
    """A worker-authored typed card pinned to a run across embedded and Rex views."""

    card_id: str
    run_id: str
    author: str
    title: str
    template: str
    payload: Mapping[str, Any] = field(default_factory=dict)
    pinned_at: str = field(default_factory=_utc_now_iso)

    def __post_init__(self) -> None:
        if not str(self.card_id).strip():
            raise ValueError("PinnedCard.card_id must be non-empty")
        if not str(self.run_id).strip():
            raise ValueError("PinnedCard.run_id must be non-empty")
        if not isinstance(self.payload, Mapping):
            raise ValueError("PinnedCard.payload must be a mapping")
        object.__setattr__(self, "card_id", str(self.card_id).strip())
        object.__setattr__(self, "run_id", str(self.run_id).strip())
        object.__setattr__(self, "author", _plain_text(self.author) or "worker")
        object.__setattr__(self, "title", _plain_text(self.title) or self.card_id)
        object.__setattr__(self, "template", _plain_text(self.template) or "custom_card")
        object.__setattr__(self, "payload", deepcopy(dict(self.payload)))
        object.__setattr__(self, "pinned_at", str(self.pinned_at).strip() or _utc_now_iso())

    def to_dict(self) -> dict[str, Any]:
        return {
            "card_id": self.card_id,
            "run_id": self.run_id,
            "author": self.author,
            "title": self.title,
            "template": self.template,
            "payload": deepcopy(dict(self.payload)),
            "pinned_at": self.pinned_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PinnedCard:
        if not isinstance(data, Mapping):
            raise ValueError("PinnedCard entry must be a JSON object")
        return cls(
            card_id=str(data.get("card_id") or ""),
            run_id=str(data.get("run_id") or ""),
            author=str(data.get("author") or "worker"),
            title=str(data.get("title") or ""),
            template=str(data.get("template") or "custom_card"),
            payload=data.get("payload") if isinstance(data.get("payload"), Mapping) else {},
            pinned_at=str(data.get("pinned_at") or _utc_now_iso()),
        )


def load_pinned_cards(
    run_id: str | None = None,
    *,
    path: Path | None = None,
) -> tuple[PinnedCard, ...]:
    """Load persisted pinned cards, optionally filtered to a single `run_id`."""
    store = pinned_cards_store_path(path)
    if not store.exists():
        return ()
    try:
        raw = json.loads(store.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in pinned cards store {store}: {exc.msg}") from exc
    if not isinstance(raw, Mapping):
        raise ValueError(f"Pinned cards store {store} must contain a JSON object")
    raw_cards = raw.get("cards", [])
    if not isinstance(raw_cards, list):
        raise ValueError(f"Pinned cards store {store} field 'cards' must be a list")
    cards = [PinnedCard.from_dict(item) for item in raw_cards if isinstance(item, Mapping)]
    if run_id is not None:
        cards = [card for card in cards if card.run_id == run_id]
    return tuple(cards)


def save_pinned_card(
    card: PinnedCard,
    *,
    path: Path | None = None,
) -> tuple[PinnedCard, ...]:
    """Atomically pin (or update by `card_id`) a worker-authored card."""
    existing = list(load_pinned_cards(path=path))
    updated = [item for item in existing if item.card_id != card.card_id]
    updated.append(card)
    _atomic_write_json(
        pinned_cards_store_path(path),
        {"version": 1, "cards": [item.to_dict() for item in updated]},
    )
    return tuple(updated)


def remove_pinned_card(card_id: str, *, path: Path | None = None) -> bool:
    """Atomically unpin a worker-authored card by `card_id`."""
    existing = list(load_pinned_cards(path=path))
    remaining = [item for item in existing if item.card_id != card_id]
    if len(remaining) == len(existing):
        return False
    _atomic_write_json(
        pinned_cards_store_path(path),
        {"version": 1, "cards": [item.to_dict() for item in remaining]},
    )
    return True


def _format_card_value(value: object) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.4f}"
    return _plain_text(value) or "—"


def _sparkline_from_values(values: Sequence[float], max_points: int = 24) -> str:
    pts = [float(v) for v in values[-max_points:]]
    if not pts:
        return ""
    lo, hi = min(pts), max(pts)
    if hi <= lo:
        return _SPARK_BLOCKS[len(_SPARK_BLOCKS) // 2] * len(pts)
    span = hi - lo
    return "".join(
        _SPARK_BLOCKS[min(len(_SPARK_BLOCKS) - 1, int((val - lo) / span * (len(_SPARK_BLOCKS) - 1)))]
        for val in pts
    )


def render_pinned_card_lines(card: PinnedCard, *, width: int = 80) -> list[Text]:
    """Render one pinned worker-authored card identically for embedded TUI and Rex panes.

    All worker-supplied titles, labels, and values are treated strictly as plain text.
    """
    safe_width = max(16, int(width))
    header = Text()
    header.append(card.title, style="bold cyan")
    header.append(f" · {card.author}", style="dim")
    header.append(f" [{card.template}]", style="dim")
    if card.payload.get("stale"):
        header.append(" · stale", style="yellow")
    if card.payload.get("revision") is not None:
        header.append(f" · rev {card.payload['revision']}", style="dim")

    lines: list[Text] = [header]
    handled_keys = {"stale", "revision", "summary", "fields", "values", "rows", "columns"}

    summary = card.payload.get("summary")
    if isinstance(summary, str) and summary.strip():
        lines.append(Text(f"  {_plain_text(summary)}", style=""))

    raw_fields = card.payload.get("fields")
    if isinstance(raw_fields, Sequence) and not isinstance(raw_fields, (str, bytes)):
        for item in raw_fields[:MAX_CARD_ROWS]:
            if isinstance(item, Mapping):
                label = _plain_text(item.get("label") or item.get("field") or "field")
                val = _format_card_value(item.get("value"))
                row = Text("  ")
                row.append(f"{label}: ", style="dim")
                row.append(val, style="bold" if val != "—" else "dim")
                lines.append(row)
    elif isinstance(raw_fields, Mapping):
        for key, value in list(raw_fields.items())[:MAX_CARD_ROWS]:
            row = Text("  ")
            row.append(f"{_plain_text(key)}: ", style="dim")
            val = _format_card_value(value)
            row.append(val, style="bold" if val != "—" else "dim")
            lines.append(row)

    raw_values = card.payload.get("values")
    if isinstance(raw_values, Sequence) and not isinstance(raw_values, (str, bytes)):
        numeric = [
            float(v)
            for v in raw_values
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        ]
        if numeric:
            spark = _sparkline_from_values(numeric)
            row = Text("  ")
            row.append(spark, style="bright_cyan")
            row.append(
                f"  min {min(numeric):.4f} · latest {numeric[-1]:.4f} · max {max(numeric):.4f}",
                style="dim",
            )
            lines.append(row)

    raw_rows = card.payload.get("rows")
    if isinstance(raw_rows, Sequence) and not isinstance(raw_rows, (str, bytes)):
        dict_rows = [r for r in raw_rows[:MAX_CARD_ROWS] if isinstance(r, Mapping)]
        if dict_rows:
            raw_cols = card.payload.get("columns")
            if isinstance(raw_cols, Sequence) and not isinstance(raw_cols, (str, bytes)):
                columns = [_plain_text(c) for c in raw_cols if _plain_text(c)]
            else:
                columns = list(dict_rows[0].keys())
            if columns:
                lines.append(Text("  " + " | ".join(columns), style="dim"))
                for entry in dict_rows:
                    rendered_cells = " | ".join(_format_card_value(entry.get(col)) for col in columns)
                    lines.append(Text(f"  {rendered_cells}"))

    for key, value in card.payload.items():
        if key in handled_keys:
            continue
        row = Text("  ")
        row.append(f"{_plain_text(key)}: ", style="dim")
        row.append(_format_card_value(value))
        lines.append(row)

    for line in lines:
        line.truncate(safe_width, overflow="ellipsis")
    return lines


def render_pinned_cards_panel(
    cards: Sequence[PinnedCard],
    *,
    width: int = 80,
    run_id: str | None = None,
) -> list[Text]:
    """Render a full pinned-cards panel shared by the embedded TUI and standalone Rex view."""
    safe_width = max(16, int(width))
    heading = Text("Pinned Cards", style="bold cyan")
    if run_id:
        heading.append(f" · {run_id}", style="dim")
    heading.append(f" ({len(cards)})", style="dim")
    lines: list[Text] = [heading]
    if not cards:
        lines.append(Text("  No pinned worker-authored cards for this run.", style="dim"))
    else:
        for idx, card in enumerate(cards):
            if idx > 0:
                lines.append(Text(""))
            lines.extend(render_pinned_card_lines(card, width=safe_width))
    for line in lines:
        line.truncate(safe_width, overflow="ellipsis")
    return lines


# ---------------------------------------------------------------------------
# Session Presentation State (Preview / Commit / Undo + Pinned Cards)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PresentationSessionState:
    """Immutable session-level presentation state with preview/commit/undo and pinned cards."""

    active_spec: Mapping[str, Any] = field(default_factory=dict)
    preview_spec: Optional[Mapping[str, Any]] = None
    undo_stack: tuple[Mapping[str, Any], ...] = ()
    revision: int = 0
    pinned_cards: tuple[PinnedCard, ...] = ()

    @property
    def effective_spec(self) -> Mapping[str, Any]:
        """Return the preview spec when previewing, otherwise the committed active spec."""
        return self.preview_spec if self.preview_spec is not None else self.active_spec

    @property
    def has_preview(self) -> bool:
        return self.preview_spec is not None

    @property
    def can_undo(self) -> bool:
        return self.preview_spec is not None or bool(self.undo_stack)


def apply_preview(
    state: PresentationSessionState,
    spec: Mapping[str, Any],
) -> PresentationSessionState:
    """Stage `spec` as a live session preview without modifying `active_spec` or `undo_stack`."""
    if not isinstance(spec, Mapping):
        raise ValueError("Preview spec must be a mapping")
    return replace(state, preview_spec=deepcopy(dict(spec)))


def discard_preview(state: PresentationSessionState) -> PresentationSessionState:
    """Discard any staged preview and return to the last committed `active_spec`."""
    if state.preview_spec is None:
        return state
    return replace(state, preview_spec=None)


def commit_preview(state: PresentationSessionState) -> PresentationSessionState:
    """Commit the staged preview to `active_spec`, pushing the prior spec onto `undo_stack`."""
    if state.preview_spec is None:
        return state
    next_undo = (*state.undo_stack, deepcopy(dict(state.active_spec)))[-MAX_UNDO_DEPTH:]
    return replace(
        state,
        active_spec=deepcopy(dict(state.preview_spec)),
        preview_spec=None,
        undo_stack=next_undo,
        revision=state.revision + 1,
    )


def undo(state: PresentationSessionState) -> PresentationSessionState:
    """Undo the active preview if present, otherwise pop the previous committed spec."""
    if state.preview_spec is not None:
        return replace(state, preview_spec=None)
    if not state.undo_stack:
        return state
    previous = state.undo_stack[-1]
    return replace(
        state,
        active_spec=deepcopy(dict(previous)),
        undo_stack=state.undo_stack[:-1],
        revision=state.revision + 1,
    )


def pin_card(state: PresentationSessionState, card: PinnedCard) -> PresentationSessionState:
    """Pin (or update by `card_id`) a worker-authored card on session state."""
    remaining = tuple(item for item in state.pinned_cards if item.card_id != card.card_id)
    return replace(state, pinned_cards=(*remaining, card))


def unpin_card(state: PresentationSessionState, card_id: str) -> PresentationSessionState:
    """Unpin a worker-authored card by `card_id` from session state."""
    remaining = tuple(item for item in state.pinned_cards if item.card_id != card_id)
    if len(remaining) == len(state.pinned_cards):
        return state
    return replace(state, pinned_cards=remaining)


def cards_for_run(state: PresentationSessionState, run_id: str) -> tuple[PinnedCard, ...]:
    """Return all session-pinned cards belonging to `run_id`."""
    return tuple(card for card in state.pinned_cards if card.run_id == run_id)


# ---------------------------------------------------------------------------
# 3. Scoped Visual Profiles (default -> algorithm -> dataset -> run -> session)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class VisualProfilePatch:
    """A partial visual-profile override applied at one scope layer."""

    fields: Optional[tuple[str, ...]] = None
    add_fields: tuple[str, ...] = ()
    hide_fields: tuple[str, ...] = ()
    sections: Optional[tuple[str, ...]] = None
    add_sections: tuple[str, ...] = ()
    hide_sections: tuple[str, ...] = ()
    title: Optional[str] = None
    density: Optional[VisualDensity] = None
    show_milestones: Optional[bool] = None
    show_pinned_cards: Optional[bool] = None
    max_fields: Optional[int] = None
    labels: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class VisualProfile:
    """Resolved visual profile for either the `"preview"` or `"full"` surface."""

    surface: VisualSurface
    fields: tuple[str, ...]
    sections: tuple[str, ...]
    title: str
    density: VisualDensity
    show_milestones: bool
    show_pinned_cards: bool
    max_fields: int
    labels: Mapping[str, str] = field(default_factory=dict)
    hidden_fields: tuple[str, ...] = ()
    hidden_sections: tuple[str, ...] = ()
    field_sources: Mapping[str, ProfileScope] = field(default_factory=dict)
    setting_sources: Mapping[str, ProfileScope] = field(default_factory=dict)
    applied_scopes: tuple[ProfileScope, ...] = ()
    algorithm: Optional[str] = None
    dataset: Optional[str] = None
    container_harbor: Optional[Mapping[str, Any]] = None
    run_id: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "surface": self.surface,
            "fields": list(self.fields),
            "sections": list(self.sections),
            "title": self.title,
            "density": self.density,
            "show_milestones": self.show_milestones,
            "show_pinned_cards": self.show_pinned_cards,
            "max_fields": self.max_fields,
            "labels": dict(self.labels),
            "hidden_fields": list(self.hidden_fields),
            "hidden_sections": list(self.hidden_sections),
            "field_sources": dict(self.field_sources),
            "setting_sources": dict(self.setting_sources),
            "applied_scopes": list(self.applied_scopes),
            "algorithm": self.algorithm,
            "dataset": self.dataset,
            "container_harbor": dict(self.container_harbor) if self.container_harbor else None,
            "run_id": self.run_id,
        }


def normalize_algorithm_key(algorithm: str | None) -> str | None:
    if not algorithm:
        return None
    raw = str(algorithm).strip().lower().replace("_", "-")
    aliases = {
        "autoresearch": "ar-single",
        "ar-single": "ar-single",
        "autoresearch-swarms": "ar-swarm",
        "ar-swarm": "ar-swarm",
        "go-ex": "gelo",
        "gelo": "gelo",
        "gepa": "gepa",
        "miprov2": "mipro",
    }
    return aliases.get(raw, raw)


def normalize_dataset_key(dataset: str | None) -> str | None:
    if not dataset:
        return None
    raw = str(dataset).strip().lower().replace("_", "-")
    if raw in {"craftax-classic", "craftax"}:
        return "craftax"
    return raw


_SURFACE_DEFAULTS: dict[VisualSurface, VisualProfilePatch] = {
    "preview": VisualProfilePatch(
        fields=("temper_boxes", "objective", "limits", "sandbox"),
        sections=("summary",),
        title="Run preview",
        density="compact",
        show_milestones=True,
        show_pinned_cards=False,
        max_fields=4,
    ),
    "full": VisualProfilePatch(
        fields=("objective", "milestones", "limits", "candidates", "workers", "sandbox"),
        sections=("campaign", "cost", "candidates", "commands", "algorithm"),
        title="Run overview",
        density="detailed",
        show_milestones=True,
        show_pinned_cards=True,
        max_fields=12,
    ),
}

_ALGORITHM_DEFAULTS: dict[tuple[str, VisualSurface], VisualProfilePatch] = {
    ("ar-single", "preview"): VisualProfilePatch(
        fields=("question", "objective", "latest_attempt", "limits"),
        title="AR-SINGLE preview",
    ),
    ("ar-single", "full"): VisualProfilePatch(
        fields=("objective", "sub_questions", "hypotheses", "attempts", "verifier_evidence", "limits"),
        sections=("campaign", "cost", "candidates", "commands", "ar_single_state", "pinned_cards"),
        title="AR-SINGLE overview",
    ),
    ("ar-swarm", "preview"): VisualProfilePatch(
        fields=("wave", "open_questions", "blockers", "objective", "limits"),
        title="AR-SWARM preview",
    ),
    ("ar-swarm", "full"): VisualProfilePatch(
        fields=("workstreams", "objectives", "workers", "blockers", "findings", "limits"),
        sections=(
            "campaign",
            "cost",
            "candidates",
            "commands",
            "ar_swarm_state",
            "active_workers",
            "pinned_cards",
        ),
        title="AR-SWARM overview",
    ),
    ("gelo", "preview"): VisualProfilePatch(
        fields=("objective", "limits", "stage", "focus_theme", "latest_promotion", "paired_delta", "coverage"),
        title="GELO preview",
        max_fields=6,
    ),
    ("gelo", "full"): VisualProfilePatch(
        fields=("themes", "prerequisites", "checkpoints", "seed_coverage", "promotions", "limits"),
        sections=(
            "campaign",
            "cost",
            "candidates",
            "commands",
            "gelo_rulers",
            "themes",
            "theme_frontier",
            "pinned_cards",
        ),
        title="GELO overview",
    ),
    ("gepa", "preview"): VisualProfilePatch(
        fields=("objective", "limits", "latest_decision", "validation_delta", "coverage", "stage"),
        title="GEPA preview",
        max_fields=6,
    ),
    ("gepa", "full"): VisualProfilePatch(
        fields=("lineage", "frontier", "example_deltas", "decisions", "limits"),
        sections=(
            "campaign",
            "cost",
            "candidates",
            "commands",
            "gepa_generations",
            "pareto_archive",
            "matched_examples",
            "pinned_cards",
        ),
        title="GEPA overview",
    ),
    ("gepa-ai", "preview"): VisualProfilePatch(
        fields=("objective", "limits", "latest_decision", "validation_delta", "coverage"),
        title="GEPA (gepa-ai) preview", max_fields=5,
    ),
    ("gepa-ai", "full"): VisualProfilePatch(
        fields=("stage", "latest_decision", "validation_delta", "coverage", "lineage", "limits"),
        title="GEPA (gepa-ai) overview",
    ),
    ("mapo", "preview"): VisualProfilePatch(
        fields=("objective", "limits", "stage", "latest_decision", "coverage", "validation"),
        title="MAPO preview", max_fields=6,
    ),
    ("mapo", "full"): VisualProfilePatch(
        fields=("stage", "latest_decision", "coverage", "validation", "lineage", "limits"),
        title="MAPO overview",
    ),
    ("mipro", "preview"): VisualProfilePatch(
        fields=("objective", "limits", "latest_decision", "coverage", "paired_delta", "stage"),
        title="MIPRO preview", max_fields=6,
    ),
    ("mipro", "full"): VisualProfilePatch(
        fields=("stage", "latest_decision", "coverage", "paired_delta", "demo_packs", "limits"),
        title="MIPRO overview",
    ),
    ("ohco", "preview"): VisualProfilePatch(
        fields=("objective", "limits", "stage", "tradeoff", "coverage", "latest_decision"),
        title="OHCO preview", max_fields=5,
    ),
    ("ohco", "full"): VisualProfilePatch(
        fields=("stage", "tradeoff", "latest_decision", "coverage", "hypervolume", "limits"),
        title="OHCO overview",
    ),
}

_DATASET_DEFAULTS: dict[tuple[str, VisualSurface], VisualProfilePatch] = {
    ("craftax", "preview"): VisualProfilePatch(
        add_fields=("achievements",),
        labels={"reward": "Normalized episode reward"},
    ),
    ("craftax", "full"): VisualProfilePatch(
        add_fields=("achievement_prerequisites",),
        add_sections=("craftax_achievements",),
        labels={"reward": "Normalized episode reward"},
    ),
}

_ALGORITHM_DATASET_DEFAULTS: dict[tuple[str, str, VisualSurface], VisualProfilePatch] = {
    ("gepa", "craftax", "preview"): VisualProfilePatch(
        add_fields=("specialists",),
    ),
    ("gepa", "craftax", "full"): VisualProfilePatch(
        add_fields=("achievement_specialists",),
        add_sections=("craftax_specialists",),
    ),
}


def _container_harbor_default_patch(
    container_harbor: Mapping[str, Any] | None,
    surface: VisualSurface,
) -> VisualProfilePatch | None:
    if not isinstance(container_harbor, Mapping) or not container_harbor:
        return None
    subtype = str(container_harbor.get("container_subtype") or "").strip().lower()
    caps = container_harbor.get("capabilities")
    live_frames = isinstance(caps, Mapping) and bool(caps.get("live_frames"))
    if subtype == "harbor":
        if surface == "preview":
            return VisualProfilePatch(add_fields=("harbor_phase", "rollout_progress"))
        extra = ("harbor_live_frame",) if live_frames else ()
        return VisualProfilePatch(
            add_fields=("harbor_phase", "rollout_progress", *extra),
            add_sections=("harbor_container",),
        )
    if subtype == "container" and live_frames:
        if surface == "preview":
            return VisualProfilePatch(add_fields=("live_frames",))
        return VisualProfilePatch(
            add_fields=("live_frames",),
            add_sections=("container_live_frames",),
        )
    return None


def resolve_visual_profile(
    surface: VisualSurface,
    *,
    algorithm: str | None = None,
    dataset: str | None = None,
    container_harbor: Mapping[str, Any] | None = None,
    run_id: str | None = None,
    default_patch: VisualProfilePatch | None = None,
    algorithm_patch: VisualProfilePatch | None = None,
    dataset_patch: VisualProfilePatch | None = None,
    container_harbor_patch: VisualProfilePatch | None = None,
    algorithm_dataset_patch: VisualProfilePatch | None = None,
    run_patch: VisualProfilePatch | None = None,
    session_patch: VisualProfilePatch | None = None,
) -> VisualProfile:
    """Resolve a `VisualProfile` for `"preview"` or `"full"` across 7 layered scopes.

    Precedence: `default -> algorithm -> dataset -> container_harbor -> algorithm_dataset -> run -> session`.
    """
    if surface not in ("preview", "full"):
        raise ValueError(f"surface must be 'preview' or 'full', got {surface!r}")

    algo_key = normalize_algorithm_key(algorithm)
    dataset_key = normalize_dataset_key(dataset)

    fields: list[str] = []
    sections: list[str] = []
    hidden_fields: list[str] = []
    hidden_sections: list[str] = []
    field_sources: dict[str, ProfileScope] = {}
    setting_sources: dict[str, ProfileScope] = {}
    labels: dict[str, str] = {}
    applied_scopes: list[ProfileScope] = []

    title = "Run preview" if surface == "preview" else "Run overview"
    density: VisualDensity = "compact" if surface == "preview" else "detailed"
    show_milestones = True
    show_pinned_cards = surface == "full"
    max_fields = 4 if surface == "preview" else 12

    layers: list[tuple[ProfileScope, VisualProfilePatch | None]] = [
        ("default", _SURFACE_DEFAULTS[surface]),
        ("default", default_patch),
        ("algorithm", _ALGORITHM_DEFAULTS.get((algo_key, surface)) if algo_key else None),
        ("algorithm", algorithm_patch),
        ("dataset", _DATASET_DEFAULTS.get((dataset_key, surface)) if dataset_key else None),
        ("dataset", dataset_patch),
        ("container_harbor", _container_harbor_default_patch(container_harbor, surface)),
        ("container_harbor", container_harbor_patch),
        (
            "algorithm_dataset",
            _ALGORITHM_DATASET_DEFAULTS.get((algo_key, dataset_key, surface))
            if algo_key and dataset_key
            else None,
        ),
        ("algorithm_dataset", algorithm_dataset_patch),
        ("run", run_patch),
        ("session", session_patch),
    ]

    for scope, patch in layers:
        if patch is None:
            continue
        if scope not in applied_scopes:
            applied_scopes.append(scope)

        if patch.fields is not None:
            fields = list(dict.fromkeys(patch.fields))
            field_sources = {name: scope for name in fields}
            hidden_fields = [name for name in hidden_fields if name not in fields]
            setting_sources["fields"] = scope
        for name in patch.add_fields:
            if name not in fields:
                fields.append(name)
            field_sources[name] = scope
            if name in hidden_fields:
                hidden_fields.remove(name)
        for name in patch.hide_fields:
            if name in fields:
                fields.remove(name)
            field_sources.pop(name, None)
            if name not in hidden_fields:
                hidden_fields.append(name)

        if patch.sections is not None:
            sections = list(dict.fromkeys(patch.sections))
            hidden_sections = [name for name in hidden_sections if name not in sections]
            setting_sources["sections"] = scope
        for name in patch.add_sections:
            if name not in sections:
                sections.append(name)
            if name in hidden_sections:
                hidden_sections.remove(name)
        for name in patch.hide_sections:
            if name in sections:
                sections.remove(name)
            if name not in hidden_sections:
                hidden_sections.append(name)

        if patch.title is not None:
            title = patch.title
            setting_sources["title"] = scope
        if patch.density is not None:
            density = patch.density
            setting_sources["density"] = scope
        if patch.show_milestones is not None:
            show_milestones = patch.show_milestones
            setting_sources["show_milestones"] = scope
        if patch.show_pinned_cards is not None:
            show_pinned_cards = patch.show_pinned_cards
            setting_sources["show_pinned_cards"] = scope
        if patch.max_fields is not None:
            if patch.max_fields < 1:
                raise ValueError(f"VisualProfilePatch.max_fields must be >= 1, got {patch.max_fields}")
            max_fields = patch.max_fields
            setting_sources["max_fields"] = scope
        if patch.labels:
            labels.update({str(k): str(v) for k, v in patch.labels.items()})
            setting_sources["labels"] = scope

    return VisualProfile(
        surface=surface,
        fields=tuple(fields),
        sections=tuple(sections),
        title=title,
        density=density,
        show_milestones=show_milestones,
        show_pinned_cards=show_pinned_cards,
        max_fields=max_fields,
        labels=labels,
        hidden_fields=tuple(hidden_fields),
        hidden_sections=tuple(hidden_sections),
        field_sources=field_sources,
        setting_sources=setting_sources,
        applied_scopes=tuple(applied_scopes),
        algorithm=algo_key,
        dataset=dataset_key,
        container_harbor=dict(container_harbor) if isinstance(container_harbor, Mapping) and container_harbor else None,
        run_id=run_id,
    )
