"""Declarative panel section order shared by the store and viewers (SYN-6234)."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum

from .contracts import StreamError

__all__ = ["DEFAULT_PANEL_VIEWS", "PanelView", "parse_panel_views"]


class PanelView(StrEnum):
    TIMELINE = "timeline"
    EVIDENCE = "evidence"
    MEASUREMENTS = "measurements"


DEFAULT_PANEL_VIEWS = tuple(PanelView)


def parse_panel_views(definition: Mapping[str, object]) -> tuple[PanelView, ...]:
    if "views" not in definition:
        return DEFAULT_PANEL_VIEWS
    raw = definition["views"]
    if not isinstance(raw, list) or not raw or len(raw) > len(DEFAULT_PANEL_VIEWS):
        raise StreamError(
            "invalid_panel", "Panel views must be a nonempty list of unique view names"
        )
    result = []
    for name in raw:
        try:
            view = PanelView(name)
        except ValueError as exc:
            raise StreamError(
                "invalid_panel",
                "Panel views must be timeline, evidence, or measurements",
            ) from exc
        if view in result:
            raise StreamError(
                "invalid_panel", f"Panel view {view} appears more than once"
            )
        result.append(view)
    return tuple(result)
