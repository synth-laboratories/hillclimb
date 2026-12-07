"""Temper Fleet panel and embedded stream-panel presentation for the Pi TUI layout."""

from __future__ import annotations

import time
from typing import Any, Optional

from prompt_toolkit.filters import Condition
from prompt_toolkit.formatted_text import ANSI
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout import ConditionalContainer, FormattedTextControl, Window
from rich.text import Text

from ..tui_theme import rich_lines_to_ansi
from .app_context import TuiSessionContext

__all__ = [
    "build_fleet_footer",
    "fleet_panel_visible",
    "init_fleet_panel",
    "register_stream_panel_keys",
    "render_fleet_pane",
    "side_content",
    "wake_previews_on_reveal",
]


def init_fleet_panel(ctx: TuiSessionContext) -> None:
    from . import fleet_panel_render
    from .fleet_panel import FleetPanelCache, register_fleet_renderer

    ctx.fleet_panel_cache = FleetPanelCache()
    ctx.fleet_renderer = fleet_panel_render
    if ctx.pi_autoresearch:
        register_fleet_renderer(ctx.fleet_renderer, ctx.fleet_panel_cache, now_epoch_s=time.time())


def fleet_panel_visible(ctx: TuiSessionContext) -> bool:
    if ctx.pi_layout.right_special_tab != "fleet" or ctx.app is None:
        return False
    cols = ctx.app.output.get_size().columns
    return ctx.pi_layout.right_effective(cols) or ctx.pi_layout.right_full_width(cols)


def _fleet_footer_line(ctx: TuiSessionContext, width: int) -> Optional[Text]:
    from .sections import render_temper_panel_header

    definition = ctx.fleet_panel_definition
    if ctx.fleet_panel_definition_unavailable or definition is None:
        return None
    return render_temper_panel_header(definition, width=width)


def build_fleet_footer(ctx: TuiSessionContext) -> ConditionalContainer:
    def _tokens() -> ANSI:
        width = max(1, ctx.pi_layout.right_cols(ctx.app.output.get_size().columns) - 5)
        footer = _fleet_footer_line(ctx, width)
        return rich_lines_to_ansi([footer], width=width) if footer is not None else ANSI("")

    return ConditionalContainer(
        Window(FormattedTextControl(_tokens), height=1, wrap_lines=False, style="class:footer"),
        filter=Condition(lambda: (
            ctx.pi_layout.right_special_tab == "fleet"
            and ctx.fleet_panel_definition is not None
            and not ctx.fleet_panel_definition_unavailable
        )),
    )


def side_content(ctx: TuiSessionContext) -> ANSI:
    if ctx.pi_layout.right_special_tab == "stream_panel":
        from .app_operator_streams import stream_panel_ansi

        return stream_panel_ansi(ctx)
    return ctx.fleet_panel_ansi if ctx.pi_layout.right_special_tab == "fleet" else ctx.side_ansi


def register_stream_panel_keys(ctx: TuiSessionContext, side_control: Any) -> None:
    keys = ctx.keys

    @Condition
    def _stream_panel_focused() -> bool:
        return (
            ctx.embedded_stream_panel is not None
            and ctx.pi_layout.right_special_tab == "stream_panel"
            and ctx.app is not None
            and ctx.app.layout.current_control is side_control
        )

    @keys.add("up", filter=_stream_panel_focused)
    @keys.add("down", filter=_stream_panel_focused)
    def _select_stream_row(event: Any) -> None:
        ctx.embedded_stream_panel.move_selection(-1 if event.key_sequence[0].key == Keys.Up else 1)
        ctx.request_repaint()

    @keys.add("enter", filter=_stream_panel_focused)
    def _toggle_stream_details(_event: Any) -> None:
        ctx.embedded_stream_panel.toggle_details()
        ctx.request_repaint()

    @keys.add("pageup", filter=_stream_panel_focused)
    @keys.add("pagedown", filter=_stream_panel_focused)
    def _scroll_stream_details(event: Any) -> None:
        ctx.embedded_stream_panel.scroll_detail(-4 if event.key_sequence[0].key == Keys.PageUp else 4)
        ctx.request_repaint()


def render_fleet_pane(ctx: TuiSessionContext, cols_now: int) -> bool:
    """Render the Temper Fleet into `fleet_panel_ansi`; return whether it re-rendered."""
    # Right Box has two cells of padding on each side, then one
    # scrollbar cell and the leading cell of Rich ANSI output.
    fleet_width = max(1, ctx.pi_layout.right_cols(cols_now) - 6)
    fleet_now = time.time()
    definition = ctx.fleet_panel_definition
    unavailable = ctx.fleet_panel_definition_unavailable
    definition_identity = (
        (definition.box_id, definition.revision, definition.phase) if definition else None
    )
    fleet_key = (
        definition_identity, unavailable, ctx.fleet_panel_revision,
        fleet_width, ctx.fleet_panel_cache.clock_bucket(fleet_now),
    )

    def _render_fleet() -> tuple[ANSI, str]:
        lines = ctx.fleet_renderer.render_fleet_panel(
            ctx.fleet_panel_cache, definition, width=fleet_width, now_epoch_s=fleet_now,
            definition_unavailable=unavailable,
        )
        return rich_lines_to_ansi(lines, width=fleet_width), "\n".join(line.plain for line in lines)

    ctx.fleet_panel_ansi, fleet_plain, was_fleet = ctx.pane_memo.get_or_render(
        "temper_fleet", fleet_key, _render_fleet,
    )
    footer = _fleet_footer_line(ctx, fleet_width + 1)
    ctx.last_rendered_text["right"] = "\n".join(
        part for part in (fleet_plain, footer.plain if footer is not None else "") if part
    )
    return was_fleet


def wake_previews_on_reveal(ctx: TuiSessionContext) -> Any:
    """Return a `before_render` hook that wakes preview refresh when a preview pane appears."""
    from .app_stream import active_runs_visible

    def _hook(_application: Any) -> None:
        visibility = (active_runs_visible(ctx), fleet_panel_visible(ctx))
        if any(
            visible and not previous
            for visible, previous in zip(visibility, ctx.previous_preview_visibility, strict=True)
        ):
            ctx.preview_wake.set()
        ctx.previous_preview_visibility = visibility

    return _hook
