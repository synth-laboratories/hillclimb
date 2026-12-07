"""Declarative Pi TUI panel tiling: regions, presets, and the `get_layout` / `set_layout` MCP tools.

The Pi layout has four regions:

- `top`: the run ledger (run header + experiment table), upper left.
- `chat`: the operator conversation, lower left. The composer always stays visible.
- `right`: the tabbed side panel (Overview, Workers, Log Tree, Events, Outputs, Boxes, Runs).
- `right_bottom`: an optional second pane under `right` that shows its own tab.

`PiLayout` is the one authoritative source for visibility and sizes; the renderer in `app.py`
reads it on every frame, keyboard toggles mutate it, and the MCP tools apply a whole spec at once.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from ..tui_model import TuiTab
from .presentation_model import (
    NamedLayoutPreset,
    PresentationSessionState,
    apply_preview,
    commit_preview,
    load_named_presets,
    save_named_preset,
    undo,
)
from .resizable import SplitDragState

__all__ = [
    "LAYOUT_PRESETS",
    "LAYOUT_TOOL_NAMES",
    "LAYOUT_TOOL_SPECS",
    "LayoutTabSetter",
    "PiLayout",
    "all_layout_presets",
    "apply_layout_spec",
    "commit_layout_preview",
    "cycle_focus_window",
    "ensure_focus_visible",
    "layout_to_dict",
    "layout_to_spec",
    "preview_layout_spec",
    "save_layout_preset",
    "side_tab_label",
    "undo_layout_change",
]

VISIBILITIES = ("shown", "minimized", "hidden")
TAB_CHOICES: dict[str, TuiTab] = {
    "overview": TuiTab.OVERVIEW,
    "algo": TuiTab.ALGO,
    "workers": TuiTab.ALGO,
    "log_tree": TuiTab.RESEARCH_LOG,
    "events": TuiTab.EVENTS,
    "outputs": TuiTab.OUTPUTS,
    "boxes": TuiTab.BOXES,
}
_TAB_NAMES: dict[TuiTab, str] = {
    TuiTab.OVERVIEW: "overview",
    TuiTab.ALGO: "workers",
    TuiTab.RESEARCH_LOG: "log_tree",
    TuiTab.EVENTS: "events",
    TuiTab.OUTPUTS: "outputs",
    TuiTab.BOXES: "boxes",
}
TOP_TAB_CHOICES = ("ledger", "active_runs")
RIGHT_SPECIAL_TABS = (*TOP_TAB_CHOICES, "fleet", "stream_panel")
RIGHT_TAB_CHOICES = (*TAB_CHOICES, "runs", *RIGHT_SPECIAL_TABS)
RIGHT_BOTTOM_TAB_CHOICES = (*TAB_CHOICES, *TOP_TAB_CHOICES)
_TAB_LABELS: dict[TuiTab, str] = {
    TuiTab.OVERVIEW: "Overview",
    TuiTab.ALGO: "Workers & Sandboxes",
    TuiTab.RESEARCH_LOG: "Log Tree",
    TuiTab.EVENTS: "Events",
    TuiTab.OUTPUTS: "Outputs",
    TuiTab.BOXES: "Boxes",
}
_SPECIAL_TAB_LABELS: dict[str, str] = {
    "ledger": "Progress Ledger",
    "active_runs": "Active Runs",
    "fleet": "Temper Fleet",
    "stream_panel": "Stream Panel",
}


def side_tab_label(tab: TuiTab | str) -> str:
    """Pane-title label for a side-panel tab."""
    if isinstance(tab, TuiTab):
        return _TAB_LABELS.get(tab, tab.value)
    return _SPECIAL_TAB_LABELS.get(tab, tab)

# Rows the ledger keeps when minimized: 1 padding row + top bar + run header + runs line.
TOP_MINIMIZED_ROWS = 4
# Heading row + footer row around the Pi body.
_CHROME_ROWS = 2
# The side panel needs this many columns before it is drawn at all.
SIDE_MIN_TERMINAL_COLS = 100

# Each preset is a full spec applied after a reset.
LAYOUT_PRESETS: dict[str, dict[str, dict[str, Any]]] = {
    "balanced": {},
    "compact": {
        "top": {"visibility": "minimized", "tab": "active_runs"},
        "right": {"visibility": "hidden"},
        "header": {"visibility": "hidden"},
    },
    "focus_chat": {"top": {"visibility": "minimized"}, "right": {"visibility": "hidden"}},
    "focus_ledger": {"chat": {"visibility": "minimized"}, "right": {"visibility": "hidden"}},
    "focus_right": {"top": {"visibility": "minimized"}, "right": {"percent": 65}},
    "chat_only": {"top": {"visibility": "hidden"}, "right": {"visibility": "hidden"}},
    "dashboard": {
        "chat": {"visibility": "minimized"},
        "right": {"percent": 50},
        "right_bottom": {"visibility": "shown", "tab": "boxes"},
    },
    "right_progress": {
        "top": {"visibility": "hidden"},
        "right": {"visibility": "shown", "tab": "ledger"},
        "right_bottom": {"visibility": "shown", "tab": "boxes"},
    },
}

LayoutTabSetter = Callable[[str], None]

# Common names an agent (or user) uses for each region.
REGION_ALIASES: dict[str, str] = {
    "ledger": "top", "top_left": "top", "run_ledger": "top",
    "bottom": "chat", "left": "chat", "bottom_left": "chat", "conversation": "chat",
    "side": "right", "side_panel": "right", "right_top": "right", "top_right": "right",
    "bottom_right": "right_bottom", "right_lower": "right_bottom", "lower_right": "right_bottom",
    "temper_boxes": "boxes_strip", "boxes_list": "boxes_strip", "top_bar": "header", "title_bar": "header",
    "status_bar": "footer", "status_line": "footer", "activity_line": "activity",
}

# Sized regions (visibility + rows/cols/tab via set_layout).
REGION_PANELS: dict[str, str] = {
    "top": "run ledger or Active Runs previews (upper left)",
    "chat": "operator conversation (lower left; the composer always stays)",
    "right": "tabbed side panel (upper right)",
    "right_bottom": "second pane under the side panel (lower right, own tab)",
}
# Fixed one-purpose strips (shown|hidden). To add a panel: register it here and wrap its
# container in app.py with `pi_layout.strip_shown(name)`; MCP tools, schemas and get_layout follow.
STRIP_PANELS: dict[str, str] = {
    "header": "status bar at the very top (run id, state, spend, connection)",
    "boxes_strip": "Temper Boxes list at the bottom of the right column",
    "activity": "agent activity line above the composer",
    "footer": "bottom status line (model, tok/s, token totals)",
}
PANEL_NAMES: tuple[str, ...] = (*REGION_PANELS, *STRIP_PANELS)
assert not set(PANEL_NAMES) & set(REGION_ALIASES), "a panel name must not be an alias"
_TOP_LEVEL_KEYS = frozenset({"preset", "reset", *PANEL_NAMES})


@dataclass(slots=True)
class PiLayout:
    """Mutable tiling state for the Pi TUI regions (read by the renderer every frame)."""

    top_split: SplitDragState = field(
        default_factory=lambda: SplitDragState(size=None, min_size=6, min_other=10)
    )
    right_split: SplitDragState = field(
        default_factory=lambda: SplitDragState(size=None, min_size=28, min_other=42)
    )
    right_bottom_rows: Optional[int] = None
    top_visibility: str = "shown"
    top_tab: str = "ledger"
    chat_visibility: str = "shown"
    right_visibility: str = "shown"
    right_special_tab: Optional[str] = None
    right_full_width_requested: bool = False
    right_bottom_visibility: str = "hidden"
    right_bottom_tab: TuiTab | str = TuiTab.BOXES
    preset: Optional[str] = "balanced"
    strips: dict[str, str] = field(default_factory=lambda: dict.fromkeys(STRIP_PANELS, "shown"))

    def reset(self) -> None:
        self.top_split.size = None
        self.right_split.size = None
        self.right_bottom_rows = None
        self.top_visibility = "shown"
        self.top_tab = "ledger"
        self.chat_visibility = "shown"
        self.right_visibility = "shown"
        self.right_special_tab = None
        self.right_full_width_requested = False
        self.right_bottom_visibility = "hidden"
        self.right_bottom_tab = TuiTab.BOXES
        self.preset = "balanced"
        self.strips = dict.fromkeys(STRIP_PANELS, "shown")

    def strip_shown(self, name: str) -> bool:
        """Whether a registered strip panel (see `STRIP_PANELS`) is drawn."""
        return self.strips.get(name, "shown") == "shown"

    @property
    def top_shown(self) -> bool:
        return self.top_visibility != "hidden"

    @property
    def chat_shown(self) -> bool:
        return self.chat_visibility == "shown"

    @property
    def right_requested(self) -> bool:
        return self.right_visibility != "hidden"

    @property
    def right_bottom_shown(self) -> bool:
        return self.right_requested and self.right_bottom_visibility == "shown"

    @property
    def is_compact(self) -> bool:
        return self.preset == "compact" or bool(self.preset and self.preset.startswith("compact+"))

    def right_effective(self, terminal_cols: int) -> bool:
        return self.right_requested and terminal_cols >= SIDE_MIN_TERMINAL_COLS

    def right_full_width(self, terminal_cols: int) -> bool:
        return self.right_requested and self.right_full_width_requested and terminal_cols < SIDE_MIN_TERMINAL_COLS

    def open_right(self) -> None:
        self.right_visibility = "shown"
        self.right_full_width_requested = True

    def on_top_dragged(self) -> None:
        """Dragging the ledger/chat divider restores both regions to `shown` at the dragged size."""
        self.top_visibility = "shown"
        self.chat_visibility = "shown"
        self.preset = None

    def on_right_dragged(self) -> None:
        if self.right_visibility == "minimized":
            self.right_visibility = "shown"
        self.preset = None

    def toggle_right(self) -> None:
        """Keyboard `ctrl+b`: show/hide the side panel without losing its size."""
        self.right_visibility = "hidden" if self.right_requested else "shown"
        self.preset = None

    def right_cols(self, terminal_cols: int) -> int:
        """Total columns the right panel occupies (matches the renderer's width rule)."""
        if self.right_full_width(terminal_cols):
            return terminal_cols
        if self.right_visibility == "minimized":
            return self.right_split.min_size
        if self.right_split.size is not None:
            return self.right_split.size
        return int(terminal_cols * 0.4)


def _clamp(value: int, lo: int, hi: int) -> int:
    return max(lo, min(int(value), max(lo, hi)))


def _size_from(
    spec: Mapping[str, Any], *, key: str, total: int, lo: int, hi: int, region: str
) -> Optional[int]:
    has_abs, has_pct = spec.get(key) is not None, spec.get("percent") is not None
    if has_abs and has_pct:
        raise ValueError(f"set_layout.{region}: pass either {key} or percent, not both")
    if has_abs:
        raw = spec[key]
        if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
            raise ValueError(f"set_layout.{region}.{key} must be a positive integer")
        return _clamp(raw, lo, hi)
    if has_pct:
        pct = spec["percent"]
        if isinstance(pct, bool) or not isinstance(pct, (int, float)) or not 5 <= pct <= 95:
            raise ValueError(f"set_layout.{region}.percent must be between 5 and 95")
        return _clamp(round(total * float(pct) / 100.0), lo, hi)
    return None


def _visibility(spec: Mapping[str, Any], region: str, allowed: tuple[str, ...]) -> Optional[str]:
    raw = spec.get("visibility")
    if raw is None:
        return None
    vis = str(raw).strip().lower()
    if vis not in allowed:
        raise ValueError(f"set_layout.{region}.visibility must be one of {list(allowed)}, got {raw!r}")
    return vis


def _region(spec: Mapping[str, Any], name: str, keys: frozenset[str]) -> Mapping[str, Any]:
    raw = spec.get(name)
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"set_layout.{name} must be an object")
    unknown = set(raw) - keys
    if unknown:
        raise ValueError(f"set_layout.{name}: unknown keys {sorted(unknown)}; allowed {sorted(keys)}")
    return raw


def layout_to_spec(layout: PiLayout) -> dict[str, Any]:
    """Serialize a `PiLayout` into a validated `set_layout` spec for preset persistence or undo."""
    top: dict[str, Any] = {"visibility": layout.top_visibility, "tab": layout.top_tab}
    if layout.top_split.size is not None and layout.top_visibility == "shown":
        top["rows"] = layout.top_split.size
    right: dict[str, Any] = {"visibility": layout.right_visibility}
    if layout.right_special_tab is not None:
        right["tab"] = layout.right_special_tab
    if layout.right_split.size is not None and layout.right_visibility == "shown":
        right["cols"] = layout.right_split.size
    rbot_tab = (
        _TAB_NAMES.get(layout.right_bottom_tab, "boxes")
        if isinstance(layout.right_bottom_tab, TuiTab)
        else str(layout.right_bottom_tab)
    )
    rbot: dict[str, Any] = {
        "visibility": layout.right_bottom_visibility,
        "tab": rbot_tab,
    }
    if layout.right_bottom_rows is not None and layout.right_bottom_visibility == "shown":
        rbot["rows"] = layout.right_bottom_rows
    spec: dict[str, Any] = {
        "top": top,
        "chat": {"visibility": layout.chat_visibility},
        "right": right,
        "right_bottom": rbot,
    }
    for name in STRIP_PANELS:
        spec[name] = {"visibility": layout.strips.get(name, "shown")}
    return spec


def all_layout_presets(
    *,
    presets_path: Path | None = None,
    custom_presets: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Merge built-in `LAYOUT_PRESETS` with user-saved presets without shadowing built-ins."""
    merged: dict[str, dict[str, Any]] = {name: dict(spec) for name, spec in LAYOUT_PRESETS.items()}
    if presets_path is not None:
        for name, preset in load_named_presets(presets_path).items():
            if name not in LAYOUT_PRESETS:
                merged[name] = dict(preset.spec)
    if custom_presets is not None:
        for name, spec in custom_presets.items():
            normalized = str(name).strip().lower()
            if normalized and normalized not in LAYOUT_PRESETS and isinstance(spec, Mapping):
                merged[normalized] = dict(spec)
    return merged


def save_layout_preset(
    name: str,
    layout: PiLayout,
    *,
    description: str = "",
    presets_path: Path | None = None,
) -> NamedLayoutPreset:
    """Persist the current `PiLayout` under a custom named preset in `presets.json`."""
    normalized = str(name).strip().lower()
    if normalized in LAYOUT_PRESETS:
        raise ValueError(f"Cannot overwrite built-in layout preset {normalized!r}")
    preset = NamedLayoutPreset(name=normalized, spec=layout_to_spec(layout), description=description)
    save_named_preset(preset, path=presets_path)
    return preset


def apply_layout_spec(
    layout: PiLayout,
    spec: Mapping[str, Any],
    *,
    terminal_cols: int,
    terminal_rows: int,
    set_right_tab: LayoutTabSetter,
    custom_presets: Mapping[str, Mapping[str, Any]] | None = None,
    presets_path: Path | None = None,
) -> list[str]:
    """Validate and apply a `set_layout` spec in place; returns human-readable notes.

    Order: `reset` → `preset` → per-region overrides. Validation happens before any mutation,
    so a bad spec leaves the layout unchanged.
    """
    notes: list[str] = []
    normalized: dict[str, Any] = {}
    for key, value in spec.items():
        canonical = REGION_ALIASES.get(str(key).strip().lower(), str(key).strip().lower())
        if canonical not in _TOP_LEVEL_KEYS:
            raise ValueError(
                f"set_layout: unknown key {key!r}; panels are {list(PANEL_NAMES)} "
                f"plus preset/reset (aliases: {sorted(REGION_ALIASES)})"
            )
        if canonical in normalized:
            raise ValueError(f"set_layout: {key!r} duplicates region {canonical!r}")
        if canonical != key:
            notes.append(f"{key!r} read as {canonical!r}")
        normalized[canonical] = value
    spec = normalized
    body_rows = max(12, terminal_rows - _CHROME_ROWS)
    top = _region(spec, "top", frozenset({"visibility", "rows", "percent", "tab"}))
    chat = _region(spec, "chat", frozenset({"visibility"}))
    right = _region(spec, "right", frozenset({"visibility", "cols", "percent", "tab"}))
    rbot = _region(spec, "right_bottom", frozenset({"visibility", "rows", "percent", "tab"}))
    strip_vis: dict[str, str] = {}
    for name in STRIP_PANELS:
        vis = _visibility(_region(spec, name, frozenset({"visibility"})), name, VISIBILITIES)
        if vis == "minimized":
            vis = "hidden"
            notes.append(f"{name} is a one-line strip; hid it instead of minimizing")
        if vis is not None:
            strip_vis[name] = vis
    available_presets = all_layout_presets(presets_path=presets_path, custom_presets=custom_presets)
    preset_raw = spec.get("preset")
    preset = str(preset_raw).strip().lower() if preset_raw is not None else None
    if preset is not None and preset not in available_presets:
        raise ValueError(f"unknown layout preset {preset_raw!r}; expected one of {sorted(available_presets)}")

    chat_vis = _visibility(chat, "chat", VISIBILITIES)
    if chat_vis == "hidden":
        chat_vis = "minimized"
        notes.append("chat cannot be fully hidden (the composer stays); minimized it instead")
    top_vis = _visibility(top, "top", VISIBILITIES)
    right_vis = _visibility(right, "right", VISIBILITIES)
    rbot_vis = _visibility(rbot, "right_bottom", ("shown", "hidden"))
    top_rows = _size_from(top, key="rows", total=body_rows, lo=6, hi=body_rows - 10, region="top")
    right_cols = _size_from(
        right, key="cols", total=terminal_cols, lo=28, hi=terminal_cols - 43, region="right"
    )
    rbot_rows = _size_from(rbot, key="rows", total=body_rows, lo=4, hi=body_rows - 8, region="right_bottom")
    top_tab = str(top["tab"]).strip().lower() if top.get("tab") is not None else None
    if top_tab is not None and top_tab not in TOP_TAB_CHOICES:
        raise ValueError(f"set_layout.top.tab must be one of {list(TOP_TAB_CHOICES)}")
    right_tab = str(right["tab"]).strip().lower() if right.get("tab") is not None else None
    if right_tab is not None and right_tab not in RIGHT_TAB_CHOICES:
        raise ValueError(f"set_layout.right.tab must be one of {list(RIGHT_TAB_CHOICES)}")
    rbot_tab = str(rbot["tab"]).strip().lower() if rbot.get("tab") is not None else None
    if rbot_tab is not None and rbot_tab not in RIGHT_BOTTOM_TAB_CHOICES:
        raise ValueError(f"set_layout.right_bottom.tab must be one of {list(RIGHT_BOTTOM_TAB_CHOICES)}")

    if spec.get("reset") or preset is not None:
        layout.reset()
    if spec.get("reset"):
        set_right_tab("overview")
    if preset is not None:
        # Presets are validated constants (or saved custom specs); apply through the same path.
        apply_layout_spec(
            layout, available_presets[preset], terminal_cols=terminal_cols,
            terminal_rows=terminal_rows, set_right_tab=set_right_tab,
            custom_presets=custom_presets, presets_path=presets_path,
        )
    region_override = bool(top or chat or right or rbot or strip_vis)
    layout.preset = preset if preset is not None else ("balanced" if spec.get("reset") else layout.preset)
    if region_override:
        layout.preset = f"{preset}+custom" if preset is not None else None

    if right_tab is not None:
        if right_tab in RIGHT_SPECIAL_TABS:
            layout.right_special_tab = right_tab
            if right_tab in {"fleet", "stream_panel"}:
                layout.right_full_width_requested = True
        else:
            layout.right_special_tab = None
            set_right_tab(right_tab)
        if right_vis is None and not layout.right_requested:
            layout.right_visibility = "shown"
    if top_tab is not None:
        layout.top_tab = top_tab
        if top_vis is None:
            layout.top_visibility = "shown"
    if top_vis is not None:
        layout.top_visibility = top_vis
    if top_rows is not None:
        layout.top_split.size = top_rows
        if top_vis is None:
            layout.top_visibility = "shown"
    if chat_vis is not None:
        layout.chat_visibility = chat_vis
    if right_vis is not None:
        layout.right_visibility = right_vis
    if right_cols is not None:
        layout.right_split.size = right_cols
        if right_vis is None:
            layout.right_visibility = "shown"
    layout.strips.update(strip_vis)
    if rbot_vis is not None:
        layout.right_bottom_visibility = rbot_vis
    if rbot_rows is not None:
        layout.right_bottom_rows = rbot_rows
    if rbot_tab is not None:
        layout.right_bottom_tab = rbot_tab if rbot_tab in TOP_TAB_CHOICES else TAB_CHOICES[rbot_tab]
    if (rbot_tab is not None or rbot_rows is not None) and rbot_vis is None:
        layout.right_bottom_visibility = "shown"
    if layout.right_bottom_visibility == "shown" and not layout.right_requested:
        notes.append("right_bottom is drawn inside the right panel, which is hidden")
    if layout.right_requested and terminal_cols < SIDE_MIN_TERMINAL_COLS and not layout.right_full_width(terminal_cols):
        notes.append(f"terminal is {terminal_cols} cols; the right panel needs >= {SIDE_MIN_TERMINAL_COLS}")
    return notes


def preview_layout_spec(
    session: PresentationSessionState,
    layout: PiLayout,
    spec: Mapping[str, Any],
    *,
    terminal_cols: int,
    terminal_rows: int,
    set_right_tab: LayoutTabSetter,
    custom_presets: Mapping[str, Mapping[str, Any]] | None = None,
    presets_path: Path | None = None,
) -> tuple[PresentationSessionState, list[str]]:
    """Apply `spec` to `layout` as a reversible session preview."""
    seeded = session if session.active_spec else PresentationSessionState(
        active_spec=layout_to_spec(layout),
        preview_spec=session.preview_spec,
        undo_stack=session.undo_stack,
        revision=session.revision,
        pinned_cards=session.pinned_cards,
    )
    notes = apply_layout_spec(
        layout,
        spec,
        terminal_cols=terminal_cols,
        terminal_rows=terminal_rows,
        set_right_tab=set_right_tab,
        custom_presets=custom_presets,
        presets_path=presets_path,
    )
    return apply_preview(seeded, layout_to_spec(layout)), notes


def commit_layout_preview(session: PresentationSessionState) -> PresentationSessionState:
    """Commit a staged layout preview onto the session undo stack."""
    return commit_preview(session)


def undo_layout_change(
    session: PresentationSessionState,
    layout: PiLayout,
    *,
    terminal_cols: int,
    terminal_rows: int,
    set_right_tab: LayoutTabSetter,
) -> tuple[PresentationSessionState, list[str]]:
    """Undo the active layout preview or last committed layout change and restore `layout`."""
    next_session = undo(session)
    if next_session is session:
        return session, []
    notes = apply_layout_spec(
        layout,
        {"reset": True, **dict(next_session.effective_spec)},
        terminal_cols=terminal_cols,
        terminal_rows=terminal_rows,
        set_right_tab=set_right_tab,
    )
    return next_session, notes


def layout_to_dict(
    layout: PiLayout,
    *,
    active_tab: TuiTab,
    show_runs: bool,
    terminal_cols: int,
    terminal_rows: int,
    expanded: bool,
    session_state: PresentationSessionState | None = None,
    custom_presets: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Resulting layout state (what `get_layout` / `set_layout` return)."""
    body_rows = max(1, terminal_rows - _CHROME_ROWS)
    full_width = layout.right_full_width(terminal_cols)
    right_on = full_width or layout.right_effective(terminal_cols)
    if layout.top_visibility == "minimized":
        top_rows: Optional[int] = TOP_MINIMIZED_ROWS
    elif layout.top_visibility == "hidden":
        top_rows = 0
    else:
        top_rows = layout.top_split.size
    preset_names = sorted({*LAYOUT_PRESETS, *(str(k) for k in (custom_presets or ()))})
    out: dict[str, Any] = {
        "preset": layout.preset,
        "compact": layout.is_compact,
        "terminal": {"cols": terminal_cols, "rows": terminal_rows},
        "top": {
            "region": "run ledger or Active Runs previews (upper left)",
            "tab": layout.top_tab,
            "visibility": layout.top_visibility,
            "rows": top_rows,
            "sizing": "fixed" if top_rows is not None else "auto",
            "expanded": expanded,
        },
        "chat": {"region": "operator chat (lower left)", "visibility": layout.chat_visibility},
        "right": {
            "region": "tabbed side panel",
            "visibility": layout.right_visibility,
            "drawn": right_on,
            "cols": (
                layout.right_cols(terminal_cols)
                if right_on and (full_width or layout.right_split.size is not None or layout.right_visibility == "minimized")
                else (None if right_on else 0)
            ),
            "sizing": "fixed" if (layout.right_split.size is not None or layout.right_visibility == "minimized") else "auto",
            "tab": (
                layout.right_special_tab
                if layout.right_special_tab is not None
                else ("runs" if show_runs else _TAB_NAMES.get(active_tab, active_tab.value))
            ),
        },
        "right_bottom": {
            "region": "second pane under the side panel",
            "visibility": layout.right_bottom_visibility,
            "drawn": right_on and layout.right_bottom_shown,
            "rows": layout.right_bottom_rows if layout.right_bottom_rows is not None else (body_rows // 2 if layout.right_bottom_shown else 0),
            "tab": (
                _TAB_NAMES.get(layout.right_bottom_tab, layout.right_bottom_tab.value)
                if isinstance(layout.right_bottom_tab, TuiTab)
                else str(layout.right_bottom_tab)
            ),
        },
        **{name: {"region": desc, "visibility": layout.strips.get(name, "shown")} for name, desc in STRIP_PANELS.items()},
        "panels": list(PANEL_NAMES),
        "presets": preset_names,
        "keys": {"ctrl+b": "toggle right", "F6": "toggle Active Runs", "x / ctrl+x": "expand/collapse ledger rows", "1-6": "right tab"},
    }
    if session_state is not None:
        out["revision"] = session_state.revision
        out["preview_active"] = session_state.has_preview
        out["can_undo"] = session_state.can_undo
        out["pinned_cards_count"] = len(session_state.pinned_cards)
    return out


_REGION_VIS = {"type": "string", "enum": list(VISIBILITIES)}
_PCT = {"type": "number", "minimum": 5, "maximum": 95}

LAYOUT_TOOL_SPECS: tuple[dict[str, Any], ...] = (
    {
        "name": "get_layout",
        "description": (
            "Read every Pi TUI panel with its visibility (and size/tab for regions): "
            + "; ".join(f"{k} = {v}" for k, v in {**REGION_PANELS, **STRIP_PANELS}.items()) + "."
        ),
        "inputSchema": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
    },
    {
        "name": "set_layout",
        "description": (
            "Change the Pi TUI panel tiling in one call and return the resulting layout. Regions: "
            "top = run ledger or Active Runs (tab=ledger|active_runs, visibility, rows or percent of height); chat = conversation "
            "(shown|minimized; the composer always stays); right = side panel (shown|minimized|hidden, "
            "cols or percent of width, tab — also accepts ledger or active_runs so algo progress slugs can move to the right column); "
            "right_bottom = second pane under right (shown|hidden, rows or percent, tab — also accepts ledger or active_runs); "
            "strips " + ", ".join(STRIP_PANELS) + " take {visibility: shown|hidden}. Presets: " + ", ".join(sorted(LAYOUT_PRESETS)) + ". `reset: true` restores the "
            "default. Applied as reset -> preset -> region overrides; omitted fields keep their value. "
            "Example: move algo progress to right panel and hide top = {\"top\": {\"visibility\": \"hidden\"}, \"right\": {\"visibility\": \"shown\", \"tab\": \"ledger\"}}."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "preset": {"type": "string"},
                "reset": {"type": "boolean"},
                "preview": {"type": "boolean", "description": "Stage the layout change as a reversible preview until committed or undone."},
                "expected_revision": {"type": "integer", "minimum": 0, "description": "Optional CAS layout revision guard to prevent concurrent overwrites."},
                "theme": {"type": "string", "enum": ["auto", "light", "dark"], "description": "Switch the TUI color palette live (auto, light, or dark)."},
                "expanded": {"type": "boolean", "description": "Expand or collapse the experiment rows in the Progress Ledger."},
                "top": {
                    "type": "object",
                    "properties": {
                        "visibility": _REGION_VIS,
                        "rows": {"type": "integer", "minimum": 1},
                        "percent": _PCT,
                        "tab": {"type": "string", "enum": list(TOP_TAB_CHOICES)},
                    },
                    "additionalProperties": False,
                },
                "chat": {
                    "type": "object",
                    "properties": {"visibility": {"type": "string", "enum": ["shown", "minimized"]}},
                    "additionalProperties": False,
                },
                "right": {
                    "type": "object",
                    "properties": {
                        "visibility": _REGION_VIS, "cols": {"type": "integer", "minimum": 1}, "percent": _PCT,
                        "tab": {"type": "string", "enum": list(RIGHT_TAB_CHOICES)},
                    },
                    "additionalProperties": False,
                },
                "right_bottom": {
                    "type": "object",
                    "properties": {
                        "visibility": {"type": "string", "enum": ["shown", "hidden"]},
                        "rows": {"type": "integer", "minimum": 1}, "percent": _PCT,
                        "tab": {"type": "string", "enum": list(RIGHT_BOTTOM_TAB_CHOICES)},
                    },
                    "additionalProperties": False,
                },
                **{
                    name: {
                        "type": "object",
                        "properties": {"visibility": {"type": "string", "enum": ["shown", "hidden"]}},
                        "additionalProperties": False,
                    }
                    for name in STRIP_PANELS
                },
            },
            "required": [],
            "additionalProperties": False,
        },
    },
)
_REGION_NAMES = sorted({*PANEL_NAMES, *REGION_ALIASES})
_PANEL_LIST = "; ".join(f"{k} = {v}" for k, v in {**REGION_PANELS, **STRIP_PANELS}.items())
LAYOUT_TOOL_SPECS = (
    *LAYOUT_TOOL_SPECS,
    {
        "name": "hide_panel",
        "description": (
            "Close (hide) any one Pi TUI panel. Panels: " + _PANEL_LIST + ". Aliases such as top_right, "
            "bottom_right, ledger, temper_boxes work. chat only minimizes (composer stays); minimize=true keeps "
            "a thin strip of top/right instead of hiding. Returns the layout."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"region": {"type": "string", "enum": _REGION_NAMES}, "minimize": {"type": "boolean"}},
            "required": ["region"],
            "additionalProperties": False,
        },
    },
    {
        "name": "show_panel",
        "description": (
            "Open (show) any one Pi TUI panel (same names as hide_panel), optionally choosing the tab of "
            "top (e.g. tab=active_runs), right or right_bottom. Returns the layout."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "region": {"type": "string", "enum": _REGION_NAMES},
                "tab": {"type": "string", "enum": list(dict.fromkeys((*TOP_TAB_CHOICES, *RIGHT_TAB_CHOICES)))},
            },
            "required": ["region"],
            "additionalProperties": False,
        },
    },
    {
        "name": "manage_layout_preset",
        "description": (
            "List, save, or delete persistent named layout presets (~/.hillclimb/presets.json), or commit/undo "
            "the current Pi TUI session layout preview/change."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "save", "delete", "commit_preview", "undo"]},
                "name": {"type": "string", "description": "Preset name (lowercase [a-z0-9_-]) for save or delete."},
                "description": {"type": "string", "description": "Optional short description for save."},
            },
            "required": ["action"],
            "additionalProperties": False,
        },
    },
    {
        "name": "manage_pinned_cards",
        "description": (
            "List, pin, or unpin worker-authored typed evidence cards shared across embedded TUI and standalone "
            "Rex --panel cards views."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "pin", "unpin"]},
                "card_id": {"type": "string"},
                "run_id": {"type": "string"},
                "author": {"type": "string"},
                "title": {"type": "string"},
                "template": {"type": "string"},
                "payload": {"type": "object"},
            },
            "required": ["action"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_panels",
        "description": (
            "List the complete panel UX state: embedded regions/tabs/strips, active theme, presentation mode "
            "(rex vs embedded), native Rex-capable views, and all currently open managed Rex panes."
        ),
        "inputSchema": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
    },
    {
        "name": "close_panel",
        "description": (
            "Close a managed native Rex pane (by block_id or panel name + optional run_id) or hide an embedded "
            "TUI region/strip (e.g. top, right, right_bottom, boxes_strip, header)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "panel": {"type": "string", "description": "Managed Rex panel view name (e.g. events, workers, evidence) or embedded region/strip name."},
                "region": {"type": "string", "enum": _REGION_NAMES, "description": "Optional embedded region/strip alias to hide."},
                "run_id": {"type": "string", "description": "Optional run ID to narrow which managed Rex pane to close."},
                "block_id": {"type": "string", "description": "Exact managed Rex block_id returned by open_panel/list_panels."},
            },
            "required": [],
            "additionalProperties": False,
        },
    },
    {
        "name": "focus_panel",
        "description": (
            "Move focus to a managed native Rex pane (by block_id or panel + optional run_id) or to an embedded "
            "TUI region (chat, top, right)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "panel": {"type": "string", "description": "Managed Rex panel view name (e.g. events, workers, evidence)."},
                "region": {"type": "string", "enum": ["chat", "top", "right"], "description": "Embedded TUI region to focus."},
                "run_id": {"type": "string", "description": "Optional run ID for a managed Rex pane."},
                "block_id": {"type": "string", "description": "Exact managed Rex block_id returned by open_panel/list_panels."},
            },
            "required": [],
            "additionalProperties": False,
        },
    },
)
LAYOUT_TOOL_NAMES = frozenset(spec["name"] for spec in LAYOUT_TOOL_SPECS)


def panel_toggle_spec(name: str, args: Mapping[str, Any]) -> dict[str, Any]:
    """Translate `show_panel` / `hide_panel` arguments into a `set_layout` spec."""
    raw = str(args.get("region") or "").strip().lower()
    region = REGION_ALIASES.get(raw, raw)
    if region in STRIP_PANELS:
        return {region: {"visibility": "hidden" if name == "hide_panel" else "shown"}}
    if region not in REGION_PANELS:
        raise ValueError(f"unknown panel {raw!r}; use one of {list(PANEL_NAMES)}")
    if name == "hide_panel":
        vis = "minimized" if (args.get("minimize") or region == "chat") else "hidden"
        if region == "right_bottom":
            vis = "hidden"
        return {region: {"visibility": vis}}
    spec: dict[str, Any] = {"visibility": "shown"}
    if args.get("tab") and region in {"top", "right", "right_bottom"}:
        spec["tab"] = str(args["tab"])
    if region == "right_bottom":
        return {region: spec, "right": {"visibility": "shown"}}
    return {region: spec}


def _window_is_focusable(window: Any) -> bool:
    content = getattr(window, "content", None)
    check = getattr(content, "is_focusable", None)
    return bool(check()) if callable(check) else True


def _live_layout_windows(layout: Any) -> set[Any] | None:
    finder = getattr(layout, "find_all_windows", None)
    if not callable(finder):
        return None
    try:
        return set(finder())
    except Exception:
        return None


def cycle_focus_window(
    layout: Any,
    candidates: list[Any],
    *,
    fallback: Any,
    reverse: bool = False,
) -> Any:
    """Safely cycle focus across currently visible, focusable windows without jumping to hidden panes."""
    live_windows = _live_layout_windows(layout)
    visible: list[Any] = []
    for win in candidates:
        if win is None or win in visible:
            continue
        if live_windows is not None and win not in live_windows:
            continue
        if not _window_is_focusable(win):
            continue
        visible.append(win)
    if not visible:
        visible = [fallback]

    current = getattr(layout, "current_window", None)
    if current in visible:
        step = -1 if reverse else 1
        target = visible[(visible.index(current) + step) % len(visible)]
    else:
        target = visible[0]
    try:
        layout.focus(target)
        return target
    except ValueError:
        if target is not fallback:
            try:
                layout.focus(fallback)
                return fallback
            except ValueError:
                return current
        return current


def ensure_focus_visible(
    layout: Any,
    visible_windows: list[Any],
    *,
    managed_windows: tuple[Any, ...],
    fallback: Any,
) -> bool:
    """Return focus to `fallback` if a managed panel currently has focus while hidden."""
    current = getattr(layout, "current_window", None)
    if current not in managed_windows:
        return False
    live_windows = _live_layout_windows(layout)
    in_visible = current in visible_windows and (live_windows is None or current in live_windows)
    if in_visible:
        return False
    try:
        layout.focus(fallback)
        return True
    except ValueError:
        return False
