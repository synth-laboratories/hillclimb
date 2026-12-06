"""User settings for the optional Rex workspace integration."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import os
from pathlib import Path
import tomllib


PANEL_FIELD_ENV = {
    "preview": "HILLCLIMB_PREVIEW_FIELDS",
    "algorithm": "HILLCLIMB_ALGORITHM_FIELDS",
}

FIELD_PANELS = frozenset({"workers", *PANEL_FIELD_ENV})


@dataclass(frozen=True, slots=True)
class RexPaneSettings:
    placement: str = "right"
    size_percent: int = 40
    focus_on_open: bool = False
    enabled: bool = True
    fields: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if self.placement not in {"right", "left", "above", "below"}:
            raise ValueError("Rex panel placement must be right, left, above, or below")
        if type(self.size_percent) is not int or not 1 <= self.size_percent <= 99:
            raise ValueError("Rex panel size_percent must be an integer from 1 to 99")
        if type(self.focus_on_open) is not bool or type(self.enabled) is not bool:
            raise ValueError("Rex panel focus_on_open and enabled must be booleans")


@dataclass(frozen=True, slots=True)
class RexSettings:
    restore: bool = False
    defaults: RexPaneSettings = field(default_factory=RexPaneSettings)
    views: Mapping[str, RexPaneSettings] = field(default_factory=dict)

    def pane(self, view: str) -> RexPaneSettings:
        return self.views.get(view, self.defaults)

    def selected_fields(self, view: str) -> tuple[str, ...] | None:
        environment = PANEL_FIELD_ENV.get(view)
        override = os.getenv(environment) if environment is not None else None
        if override is not None:
            return tuple(value for field in override.split(",") if (value := field.strip()))
        return self.pane(view).fields


def load_rex_settings(views: tuple[str, ...]) -> RexSettings:
    configured = os.environ.get("HILLCLIMB_HOME", "").strip()
    home = Path(configured).expanduser() if configured else Path.home() / ".hillclimb"
    path = home / "synth-rex.toml"
    try:
        with path.open("rb") as stream:
            document = tomllib.load(stream)
    except FileNotFoundError:
        return RexSettings()
    panels = document.get("panels", {})
    if not isinstance(panels, dict):
        raise ValueError("synth-rex.toml [panels] must be a table")
    restore = panels.get("restore", False)
    if type(restore) is not bool:
        raise ValueError("synth-rex.toml panels.restore must be a boolean")
    keys = {"placement", "size_percent", "focus_on_open", "enabled"}
    defaults = {key: panels[key] for key in keys if key in panels}
    settings = {}
    for view in views:
        if view not in panels:
            continue
        options = panels[view]
        if not isinstance(options, dict):
            raise ValueError(f"synth-rex.toml [panels.{view}] must be a table")
        fields = options.get("fields")
        if fields is not None and (
            view not in FIELD_PANELS or not isinstance(fields, list)
            or any(not isinstance(item, str) or not item.strip() or "," in item for item in fields)
        ):
            raise ValueError(f"synth-rex.toml panels.{view}.fields must be a list of field names")
        overrides = {key: options[key] for key in keys if key in options}
        settings[view] = RexPaneSettings(**{**defaults, **overrides}, fields=tuple(name.strip() for name in fields) if fields is not None else None)
    return RexSettings(restore=restore, defaults=RexPaneSettings(**defaults), views=settings)
