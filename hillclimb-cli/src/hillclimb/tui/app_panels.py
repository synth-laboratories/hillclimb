"""Embedded panel, layout state, preset, and pinned-card orchestration for the Hillclimb TUI."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..rex import RexPanelError
from ..rex.settings import RexPaneSettings
from ..tui_model import QualifiedRunId, RunSource, TuiTab
from ..tui_sources import (
    MultiSourceFleetManager,
    find_fleet_run,
    source_run_reference,
)
from .app_context import TuiSessionContext
from .app_evidence import (
    list_rex_panes,
    open_evidence as _open_evidence_impl,
    open_rex_panel,
    restore_rex_workspace,
    save_rex_workspace,
)
from .layout_state import (
    PANEL_NAMES,
    REGION_ALIASES,
    commit_layout_preview,
    layout_to_dict,
    panel_toggle_spec,
    preview_layout_spec,
    save_layout_preset,
    undo_layout_change,
)
from .panels import PANEL_RENDERERS
from .presentation_model import (
    PinnedCard,
    cards_for_run,
    delete_named_preset,
    load_named_presets,
    pin_card,
    presets_store_path,
    remove_pinned_card,
    save_pinned_card,
    unpin_card,
)

__all__ = [
    "close_panel",
    "focus_panel",
    "get_layout",
    "list_panels",
    "list_rex_panes",
    "manage_layout_preset",
    "manage_pinned_cards",
    "open_agent_panel",
    "open_agent_panel_options",
    "open_evidence",
    "open_panel_by_name",
    "open_rex_panel",
    "restore_rex_workspace",
    "save_rex_workspace",
    "set_layout",
    "set_right_tab_for_layout",
]


def open_panel_by_name(ctx: TuiSessionContext, panel: str) -> dict[str, Any]:
    """Open or switch to an embedded TUI panel or top strip view."""
    prior_top_tab = ctx.pi_layout.top_tab
    before = (
        ctx.controller.active_tab,
        ctx.controller.show_runs,
        ctx.pi_expanded,
        ctx.pi_layout.right_visibility,
        ctx.pi_layout.right_full_width_requested,
        prior_top_tab,
        ctx.pi_layout.top_visibility,
    )
    tab_map = {
        "overview": TuiTab.OVERVIEW,
        "algo": TuiTab.ALGO,
        "algorithm": TuiTab.ALGO,
        "workers": TuiTab.ALGO,
        "log_tree": TuiTab.RESEARCH_LOG,
        "objectives": TuiTab.OVERVIEW,
        "preview": TuiTab.OVERVIEW,
        "research": TuiTab.RESEARCH_LOG,
        "candidates": TuiTab.RESEARCH_LOG,
        "research": TuiTab.RESEARCH_LOG,
        "events": TuiTab.EVENTS,
        "outputs": TuiTab.OUTPUTS,
        "boxes": TuiTab.BOXES,
        "cards": TuiTab.BOXES,
    }
    if panel == "runs":
        ctx.pi_layout.right_special_tab = None
        ctx.controller.show_runs = True
        ctx.pi_layout.open_right()
    elif panel == "fleet":
        ctx.pi_layout.right_special_tab = panel
        ctx.pi_layout.open_right()
    elif panel in {"active_runs", "ledger"}:
        ctx.pi_layout.top_tab = panel
        ctx.pi_layout.top_visibility = "shown"
        ctx.pi_layout.right_full_width_requested = False
        if ctx.pi_autoresearch and prior_top_tab != panel:
            ctx.schedule_ui(ctx.reset_top_scroll)
        ctx.schedule_ui(ctx.preview_wake.set)
    elif panel == "expand":
        ctx.pi_expanded = True
    elif panel == "collapse":
        ctx.pi_expanded = False
    elif panel in tab_map:
        ctx.pi_layout.right_special_tab = None
        ctx.controller.set_tab(tab_map[panel])
        ctx.pi_layout.open_right()
        if tab_map[panel] is TuiTab.BOXES:
            ctx.schedule_ui(ctx.sync_local_boxes_now)
    ctx.schedule_ui(ctx.request_repaint)
    cols = ctx.app.output.get_size().columns if ctx.app is not None else 0
    return {
        "panel": panel,
        "changed": before
        != (
            ctx.controller.active_tab,
            ctx.controller.show_runs,
            ctx.pi_expanded,
            ctx.pi_layout.right_visibility,
            ctx.pi_layout.right_full_width_requested,
            ctx.pi_layout.top_tab,
            ctx.pi_layout.top_visibility,
        ),
        "top_tab": ctx.pi_layout.top_tab,
        "active_tab": ctx.controller.active_tab.value,
        "pi_expanded": ctx.pi_expanded,
        "side_visible": ctx.pi_layout.right_effective(cols) or ctx.pi_layout.right_full_width(cols),
    }


def open_evidence(ctx: TuiSessionContext, args: Mapping[str, Any]) -> dict[str, Any]:
    """Open a run evidence citation in a native Rex pane or embedded TUI fallback."""
    return _open_evidence_impl(ctx, args, open_panel_fn=open_panel_by_name)


def open_agent_panel_options(
    ctx: TuiSessionContext,
    args: Mapping[str, Any],
    *,
    switch_to_run_fn: Any,
) -> dict[str, Any]:
    """Open a panel with full placement, size, fields, theme, and run options."""
    panel = str(args.get("panel") or "").strip().lower()
    req_run = str(args.get("run_id") or "").strip() or None
    placement = str(args.get("placement") or "auto").strip().lower()
    if placement not in {"auto", "right", "left", "above", "below", "embedded"}:
        raise ValueError(
            f"unsupported placement {placement!r}; expected auto|right|left|above|below|embedded"
        )
    raw_size = args.get("size_percent")
    size_percent: int | None = None
    if raw_size is not None:
        if isinstance(raw_size, bool) or not isinstance(raw_size, int) or not 10 <= raw_size <= 90:
            raise ValueError(
                f"size_percent must be an integer between 10 and 90, got {raw_size!r}"
            )
        size_percent = raw_size
    raw_focus = args.get("focus")
    focus_override: bool | None = None
    if raw_focus is not None:
        if not isinstance(raw_focus, bool):
            raise ValueError(f"focus must be a boolean, got {raw_focus!r}")
        focus_override = raw_focus

    ctx.rex_panel_notice = ""
    native_view = "workers" if panel == "algo" else panel
    force_embedded = placement == "embedded"
    raw_fields = args.get("fields")
    fields_override = None
    if raw_fields is not None:
        if (
            native_view not in {"preview", "workers", "algorithm"}
            or not isinstance(raw_fields, list)
            or len(raw_fields) > 16
            or any(
                not isinstance(field, str)
                or not field.strip()
                or len(field) > 48
                or not field.replace("_", "").isalnum()
                for field in raw_fields
            )
        ):
            raise ValueError(
                "fields must be up to 16 field names for preview, workers, or algorithm"
            )
        fields_override = tuple(dict.fromkeys(raw_fields))
    theme_override = args.get("theme")
    if theme_override is not None and theme_override not in ("auto", "light", "dark"):
        raise ValueError("theme must be auto, light, or dark")

    source: RunSource | None = ctx.active_source
    should_close = False
    if req_run is not None:
        if ctx.active_source is not None and req_run in {
            source_run_reference(ctx.active_source),
            ctx.active_source.run_id,
        }:
            source = ctx.active_source
        elif isinstance(ctx.fleet_dir, MultiSourceFleetManager) and ":" in req_run:
            source = ctx.fleet_dir.open_qualified_run(QualifiedRunId.parse(req_run))
            should_close = True
        elif ctx.fleet_dir is not None:
            found = find_fleet_run(ctx.controller.fleet.runs, req_run) or find_fleet_run(
                ctx.controller.refresh_fleet().runs, req_run
            )
            if found is not None:
                if (
                    ctx.active_source is not None
                    and source_run_reference(ctx.active_source) == found.run_reference
                ):
                    source = ctx.active_source
                else:
                    source = ctx.fleet_dir.open_source(found)
                    should_close = True
            else:
                raise ValueError(f"run not found in fleet: {req_run!r}")
        else:
            raise ValueError(f"run not found in fleet: {req_run!r}")

    try:
        if (
            force_embedded
            or ctx.rex_panels is None
            or native_view not in PANEL_RENDERERS
            or source is None
            or not ctx.rex_settings.pane(native_view).enabled
        ):
            if req_run is not None and (
                ctx.active_source is None
                or req_run
                not in {source_run_reference(ctx.active_source), ctx.active_source.run_id}
            ):
                switch_to_run_fn(req_run)
            result = {**open_panel_by_name(ctx, panel), "presentation": "embedded"}
            if fields_override is not None or theme_override is not None:
                result["presentation_overrides_applied"] = False
            return result
        if should_close:
            ctx.attach_observer(source)
        base_cfg = ctx.rex_settings.pane(native_view)
        effective_cfg = RexPaneSettings(
            enabled=base_cfg.enabled,
            placement=base_cfg.placement if placement == "auto" else placement,
            size_percent=base_cfg.size_percent if size_percent is None else size_percent,
            focus_on_open=base_cfg.focus_on_open if focus_override is None else focus_override,
            fields=base_cfg.fields,
        )
        try:
            receipt = open_rex_panel(
                ctx,
                native_view,
                source,
                settings_override=effective_cfg,
                fields_override=fields_override,
                theme_override=theme_override,
            )
        except RexPanelError as error:
            notice = str(error)
            ctx.rex_panel_notice = notice

            def report_notice() -> None:
                ctx.append("Rex", notice)
                ctx.request_repaint()

            ctx.schedule_ui(report_notice)
            return {
                **open_panel_by_name(ctx, panel),
                "presentation": "embedded",
                "rex_notice": notice,
            }
        ctx.schedule_ui(lambda: save_rex_workspace(ctx))
        if fields_override is not None or theme_override is not None:
            receipt["presentation_overrides_applied"] = not receipt.get("reused", False)
        return receipt
    finally:
        if should_close and source is not None and hasattr(source, "close"):
            source.close()


def open_agent_panel(
    ctx: TuiSessionContext,
    panel: str,
    *,
    switch_to_run_fn: Any,
) -> dict[str, Any]:
    """Open a panel by name using default placement options."""
    return open_agent_panel_options(ctx, {"panel": panel}, switch_to_run_fn=switch_to_run_fn)


def get_layout(ctx: TuiSessionContext) -> dict[str, Any]:
    cols, rows = ctx.terminal_size()
    return {
        **layout_to_dict(
            ctx.pi_layout,
            active_tab=ctx.controller.active_tab,
            show_runs=ctx.controller.show_runs,
            terminal_cols=cols,
            terminal_rows=rows,
            expanded=ctx.pi_expanded,
            session_state=ctx.presentation_state,
            custom_presets=load_named_presets(),
        ),
        "theme": ctx.theme,
        "presentation_mode": "rex" if ctx.rex_panels is not None else "embedded",
        "rex_panes": list_rex_panes(ctx, prune_closed=False),
    }


def set_right_tab_for_layout(ctx: TuiSessionContext, tab: str) -> None:
    if tab == "runs":
        ctx.controller.show_runs = True
    else:
        open_panel_by_name(ctx, tab)


def set_layout(ctx: TuiSessionContext, spec: Mapping[str, Any]) -> dict[str, Any]:
    if not ctx.pi_autoresearch:
        raise ValueError("set_layout applies to the Pi TUI layout (hillclimb tui --piautoresearch)")
    if "expected_revision" in spec and spec["expected_revision"] is not None:
        expected_rev = spec["expected_revision"]
        if isinstance(expected_rev, bool) or not isinstance(expected_rev, int) or expected_rev < 0:
            raise ValueError(
                f"expected_revision must be a non-negative integer, got {expected_rev!r}"
            )
        if expected_rev != ctx.presentation_state.revision:
            raise ValueError(
                f"layout revision conflict: expected {expected_rev}, current {ctx.presentation_state.revision}"
            )
    new_theme = spec.get("theme")
    if new_theme is not None:
        cleaned_theme = str(new_theme).strip().lower()
        if cleaned_theme not in {"auto", "light", "dark"}:
            raise ValueError(
                f"set_layout.theme must be one of ['auto', 'light', 'dark'], got {new_theme!r}"
            )
        ctx.theme = cleaned_theme  # type: ignore[assignment]
        if ctx.terminal_style_ref:
            ctx.terminal_style_ref[0].set_mode(ctx.theme)
    new_expanded = spec.get("expanded")
    if new_expanded is not None:
        if not isinstance(new_expanded, bool):
            raise ValueError(f"set_layout.expanded must be a boolean, got {new_expanded!r}")
        ctx.pi_expanded = new_expanded
    preview_mode = bool(spec.get("preview", False))
    clean_spec = {
        k: v
        for k, v in spec.items()
        if k not in {"preview", "expected_revision", "theme", "expanded"}
    }
    cols, rows = ctx.terminal_size()
    previous_top_tab = ctx.pi_layout.top_tab
    notes: list[str] = []
    if clean_spec:
        next_state, notes = preview_layout_spec(
            ctx.presentation_state,
            ctx.pi_layout,
            clean_spec,
            terminal_cols=cols,
            terminal_rows=rows,
            set_right_tab=lambda tab: set_right_tab_for_layout(ctx, tab),
            presets_path=presets_store_path(),
        )
        ctx.presentation_state = next_state if preview_mode else commit_layout_preview(next_state)
    if ctx.pi_layout.top_tab != previous_top_tab:
        ctx.schedule_ui(ctx.reset_top_scroll)
    ctx.pane_memo.invalidate()
    ctx.schedule_ui(ctx.sync_pi_focus)
    ctx.schedule_ui(ctx.preview_wake.set)
    ctx.schedule_ui(ctx.request_repaint)
    return {
        "applied": not preview_mode,
        "preview": preview_mode,
        "notes": notes,
        **get_layout(ctx),
    }


def list_panels(ctx: TuiSessionContext) -> dict[str, Any]:
    return {
        "presentation_mode": "rex" if ctx.rex_panels is not None else "embedded",
        "rex_available": ctx.rex_panels is not None,
        "native_panels": [
            name
            for name in sorted(PANEL_RENDERERS)
            if ctx.rex_panels is not None and ctx.rex_settings.pane(name).enabled
        ],
        "rex_panes": list_rex_panes(ctx, prune_closed=True),
        "layout": get_layout(ctx) if ctx.pi_autoresearch else None,
        "theme": ctx.theme,
    }


def close_panel(ctx: TuiSessionContext, args: Mapping[str, Any]) -> dict[str, Any]:
    block_id = str(args.get("block_id") or "").strip() or None
    raw_region = str(args.get("region") or "").strip().lower() or None
    raw_panel = str(args.get("panel") or "").strip().lower() or None
    run_id = str(args.get("run_id") or "").strip() or None

    if block_id is None and raw_region is None and raw_panel is None and run_id is None:
        raise ValueError("close_panel requires block_id, panel, region, or run_id")

    if raw_region is not None:
        res = set_layout(ctx, panel_toggle_spec("hide_panel", {"region": raw_region}))
        return {"closed": True, "presentation": "embedded", "region": raw_region, **res}

    native_view = "workers" if raw_panel == "algo" else raw_panel
    if ctx.rex_panels is not None and (
        block_id is not None or native_view in PANEL_RENDERERS or run_id is not None
    ):
        close_fn = getattr(ctx.rex_panels, "close", None)
        if callable(close_fn):
            receipt = close_fn(block_id=block_id, view=native_view, run_id=run_id)
            if receipt.get("closed"):
                ctx.schedule_ui(lambda: save_rex_workspace(ctx))
                return {**receipt, "presentation": "rex"}
            if block_id is not None:
                return {**receipt, "presentation": "rex"}

    if raw_panel is not None and (raw_panel in PANEL_NAMES or raw_panel in REGION_ALIASES):
        res = set_layout(ctx, panel_toggle_spec("hide_panel", {"region": raw_panel}))
        return {"closed": True, "presentation": "embedded", "region": raw_panel, **res}

    if raw_panel in {
        "overview",
        "objectives",
        "algorithm",
        "preview",
        "candidates",
        "research",
        "cards",
        "algo",
        "workers",
        "log_tree",
        "events",
        "outputs",
        "boxes",
        "runs",
        "fleet",
    }:
        res = set_layout(ctx, panel_toggle_spec("hide_panel", {"region": "right"}))
        return {
            "closed": True,
            "presentation": "embedded",
            "region": "right",
            "panel": raw_panel,
            **res,
        }

    if raw_panel in {"active_runs", "ledger"}:
        res = set_layout(ctx, panel_toggle_spec("hide_panel", {"region": "top"}))
        return {
            "closed": True,
            "presentation": "embedded",
            "region": "top",
            "panel": raw_panel,
            **res,
        }

    return {"closed": False, "panel": raw_panel, "block_id": block_id, "run_id": run_id}


def focus_panel(ctx: TuiSessionContext, args: Mapping[str, Any]) -> dict[str, Any]:
    block_id = str(args.get("block_id") or "").strip() or None
    raw_region = str(args.get("region") or "").strip().lower() or None
    raw_panel = str(args.get("panel") or "").strip().lower() or None
    run_id = str(args.get("run_id") or "").strip() or None

    if block_id is None and raw_region is None and raw_panel is None and run_id is None:
        raise ValueError("focus_panel requires block_id, panel, region, or run_id")

    if raw_region is not None:
        if not ctx.pi_autoresearch:
            raise ValueError("focus_panel(region=...) applies to the Pi TUI layout")
        if raw_region not in {"chat", "top", "right"}:
            raise ValueError(f"unsupported focus region {raw_region!r}; expected chat|top|right")

        def _do_focus() -> None:
            if ctx.app is None:
                return
            if raw_region == "chat":
                ctx.app.layout.focus(ctx.entry)
            elif raw_region == "top" and ctx.pi_layout.top_shown:
                ctx.app.layout.focus(ctx.pi_ledger_pane)
            elif raw_region == "right" and (
                ctx.pi_layout.right_effective(ctx.app.output.get_size().columns)
                or ctx.pi_layout.right_full_width(ctx.app.output.get_size().columns)
            ):
                ctx.app.layout.focus(ctx.pi_side_pane)
            ctx.request_repaint()

        ctx.schedule_ui(_do_focus)
        return {"focused": True, "presentation": "embedded", "region": raw_region}

    native_view = "workers" if raw_panel == "algo" else raw_panel
    if ctx.rex_panels is not None:
        focus_fn = getattr(ctx.rex_panels, "focus", None)
        if callable(focus_fn):
            return focus_fn(block_id=block_id, view=native_view, run_id=run_id)
    raise ValueError(
        "No managed native Rex pane is available to focus; pass region='chat'|'top'|'right' for embedded focus."
    )


def manage_layout_preset(ctx: TuiSessionContext, args: Mapping[str, Any]) -> dict[str, Any]:
    if not ctx.pi_autoresearch:
        raise ValueError(
            "manage_layout_preset applies to the Pi TUI layout (hillclimb tui --piautoresearch)"
        )
    action = str(args.get("action") or "").strip().lower()
    if action == "list":
        saved = load_named_presets()
        return {
            "action": "list",
            "builtin": sorted(get_layout(ctx)["presets"]),
            "saved": [preset.to_dict() for preset in saved.values()],
            "revision": ctx.presentation_state.revision,
            "preview_active": ctx.presentation_state.has_preview,
            "can_undo": ctx.presentation_state.can_undo,
        }
    if action == "save":
        name = str(args.get("name") or "").strip()
        description = str(args.get("description") or "").strip()
        preset = save_layout_preset(name, ctx.pi_layout, description=description)
        return {
            "action": "save",
            "saved": True,
            "name": preset.name,
            "preset": preset.to_dict(),
            **get_layout(ctx),
        }
    if action == "delete":
        name = str(args.get("name") or "").strip()
        deleted = delete_named_preset(name)
        return {"action": "delete", "deleted": deleted, "name": name, **get_layout(ctx)}
    if action == "commit_preview":
        had_preview = ctx.presentation_state.has_preview
        ctx.presentation_state = commit_layout_preview(ctx.presentation_state)
        return {"action": "commit_preview", "committed": had_preview, **get_layout(ctx)}
    if action == "undo":
        cols, rows = ctx.terminal_size()
        previous_top_tab = ctx.pi_layout.top_tab
        next_state, notes = undo_layout_change(
            ctx.presentation_state,
            ctx.pi_layout,
            terminal_cols=cols,
            terminal_rows=rows,
            set_right_tab=lambda tab: set_right_tab_for_layout(ctx, tab),
        )
        undone = next_state is not ctx.presentation_state
        ctx.presentation_state = next_state
        if undone:
            if ctx.pi_layout.top_tab != previous_top_tab:
                ctx.schedule_ui(ctx.reset_top_scroll)
            ctx.pane_memo.invalidate()
            ctx.schedule_ui(ctx.sync_pi_focus)
            ctx.schedule_ui(ctx.preview_wake.set)
            ctx.schedule_ui(ctx.request_repaint)
        return {"action": "undo", "undone": undone, "notes": notes, **get_layout(ctx)}
    raise ValueError(f"unsupported manage_layout_preset action: {action!r}")


def manage_pinned_cards(ctx: TuiSessionContext, args: Mapping[str, Any]) -> dict[str, Any]:
    action = str(args.get("action") or "").strip().lower()
    active_run_id = str(args.get("run_id") or "").strip() or (
        ctx.controller.observation.summary.run_id if ctx.controller.observation is not None else ""
    )
    if action == "list":
        cards = (
            cards_for_run(ctx.presentation_state, active_run_id)
            if active_run_id
            else ctx.presentation_state.pinned_cards
        )
        return {
            "action": "list",
            "run_id": active_run_id or None,
            "count": len(cards),
            "cards": [c.to_dict() for c in cards],
        }
    if action == "pin":
        if not active_run_id:
            raise ValueError("manage_pinned_cards(pin) requires run_id or an active run")
        card = PinnedCard(
            card_id=str(args.get("card_id") or "").strip(),
            run_id=active_run_id,
            author=str(args.get("author") or "pi_agent"),
            title=str(args.get("title") or ""),
            template=str(args.get("template") or "custom_card"),
            payload=args.get("payload") if isinstance(args.get("payload"), Mapping) else {},
        )
        save_pinned_card(card)
        ctx.presentation_state = pin_card(ctx.presentation_state, card)
        ctx.controller.pinned_cards = ctx.presentation_state.pinned_cards
        ctx.pane_memo.invalidate()
        ctx.schedule_ui(ctx.request_repaint)
        return {
            "action": "pin",
            "pinned": True,
            "card": card.to_dict(),
            "count": len(ctx.presentation_state.pinned_cards),
        }
    if action == "unpin":
        card_id = str(args.get("card_id") or "").strip()
        if not card_id:
            raise ValueError("manage_pinned_cards(unpin) requires card_id")
        removed_disk = remove_pinned_card(card_id)
        next_state = unpin_card(ctx.presentation_state, card_id)
        removed = removed_disk or (next_state is not ctx.presentation_state)
        ctx.presentation_state = next_state
        ctx.controller.pinned_cards = ctx.presentation_state.pinned_cards
        ctx.pane_memo.invalidate()
        ctx.schedule_ui(ctx.request_repaint)
        return {
            "action": "unpin",
            "unpinned": removed,
            "card_id": card_id,
            "count": len(ctx.presentation_state.pinned_cards),
        }
    raise ValueError(f"unsupported manage_pinned_cards action: {action!r}")
