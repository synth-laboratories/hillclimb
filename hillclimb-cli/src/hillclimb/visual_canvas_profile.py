"""Apply profiles to visual panel and lens declarations."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .tui.presentation_model import VisualProfile

__all__ = ["apply_visual_profile_to_canvas"]


def _section_id_for_panel(panel: Mapping[str, object]) -> str:
    raw = str(panel.get("title") or "").strip().lower()
    cleaned = "".join(ch if ch.isalnum() else "_" for ch in raw)
    return "_".join(part for part in cleaned.split("_") if part)


def apply_visual_profile_to_canvas(
    spec: Mapping[str, object],
    profile: VisualProfile,
) -> dict[str, object]:
    """Apply a resolved `"full"` `VisualProfile` to a Canvas v1 specification."""
    updated: dict[str, object] = dict(spec)
    raw_panels = updated.get("panels")
    if isinstance(raw_panels, list):
        hidden = set(profile.hidden_sections)
        kept: list[dict[str, object]] = []
        for panel in raw_panels:
            if not isinstance(panel, Mapping):
                continue
            panel_copy: dict[str, object] = dict(panel)
            sec_id = _section_id_for_panel(panel_copy)
            if sec_id and sec_id in hidden:
                continue
            if panel_copy.get("kind") == "metrics" and profile.labels:
                source_block = panel_copy.get("from")
                if isinstance(source_block, Mapping) and isinstance(
                    source_block.get("items"), list
                ):
                    relabeled_items = []
                    for item in source_block["items"]:
                        if isinstance(item, Mapping):
                            item_copy = dict(item)
                            val_key = str(item_copy.get("value") or "").strip().lower()
                            lbl_key = str(item_copy.get("label") or "").strip().lower()
                            if val_key in profile.labels:
                                item_copy["label"] = profile.labels[val_key]
                            elif lbl_key in profile.labels:
                                item_copy["label"] = profile.labels[lbl_key]
                            relabeled_items.append(item_copy)
                        else:
                            relabeled_items.append(item)
                    panel_copy["from"] = {**source_block, "items": relabeled_items}
            kept.append(panel_copy)
        if (
            profile.setting_sources.get("sections") in {"run", "session"}
            and profile.sections
        ):
            order_index = {name: idx for idx, name in enumerate(profile.sections)}
            kept.sort(
                key=lambda p: order_index.get(
                    _section_id_for_panel(p), len(order_index)
                )
            )
        updated["panels"] = kept

    if profile.setting_sources.get("title") in {
        "dataset",
        "algorithm_dataset",
        "run",
        "session",
    }:
        updated["title"] = profile.title
    updated["visual_profile"] = profile.to_dict()
    return updated
