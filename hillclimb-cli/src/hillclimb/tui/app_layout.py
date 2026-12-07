"""Prompt-toolkit widget construction and classic/Pi root layouts."""

from __future__ import annotations

import time
from typing import Any

from prompt_toolkit.completion import ConditionalCompleter, WordCompleter
from prompt_toolkit.filters import Condition
from prompt_toolkit.formatted_text import StyleAndTextTuples
from prompt_toolkit.layout import (
    ConditionalContainer,
    Dimension,
    Float,
    FloatContainer,
    HSplit,
    VSplit,
    Window,
)
from prompt_toolkit.layout.containers import WindowAlign
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.layout.margins import ScrollbarMargin
from prompt_toolkit.layout.menus import CompletionsMenu
from prompt_toolkit.mouse_events import MouseEvent, MouseEventType
from prompt_toolkit.widgets import Box, TextArea

from ..canvas_renderer import PanelBoundary, PanelSplit
from ..tui_model import TuiTab
from ..tui_theme import (
    format_footer_styled,
    format_header_styled,
    format_tab_bar_styled,
)
from .app_fleet import build_fleet_footer, register_stream_panel_keys, side_content
from ..tui_sources import MultiSourceFleetManager
from ..tui_synth_v1 import SynthV1FleetDirectory
from .app_context import TuiSessionContext
from .app_hooks import activate_selected_run
from .app_keybindings import register_core_keybindings, register_pi_keybindings
from .app_modals import build_pi_modals
from .app_panels import open_panel_by_name
from .app_status import format_compaction_status_tokens, format_working_status_tokens
from .layout_state import TOP_MINIMIZED_ROWS, side_tab_label as _side_tab_label
from .pi_mode import render_pi_boxes_stack_tokens
from .pi_theme import PI_COMMANDS, PI_COMPLETIONS, PiConversationLexer
from .resizable import ResizableHSplit, ResizableVSplit
from .viewport import ScrollablePaneWindow, TranscriptViewport

__all__ = [
    "build_root_layout",
    "init_base_widgets",
]


def init_base_widgets(ctx: TuiSessionContext) -> tuple[Any, Any]:
    """Initialize composer, runs pane, board pane, transcript viewport, and core keybindings."""
    if ctx.pi_autoresearch:
        entry = TextArea(
            height=Dimension(min=1, max=6),
            multiline=True,
            wrap_lines=True,
            dont_extend_height=True,
            focus_on_click=True,
            get_line_prefix=lambda line_no, wrap: "› " if line_no == 0 and wrap == 0 else "  ",
            completer=ConditionalCompleter(
                WordCompleter(PI_COMPLETIONS, sentence=True, meta_dict=PI_COMMANDS),
                Condition(lambda: entry.text.startswith("/")),
            ),
            complete_while_typing=True,
            style="class:composer",
        )
    else:
        entry = TextArea(height=1, multiline=False, focus_on_click=True, prompt=" > ")
    ctx.entry = entry

    class _RunsListControl(FormattedTextControl):
        def mouse_handler(self, mouse_event: MouseEvent) -> Any:
            if mouse_event.event_type is MouseEventType.MOUSE_UP:
                items = ctx.controller.visible_runs()
                row_idx = mouse_event.position.y
                if 0 <= row_idx < len(items):
                    ctx.controller.selected_run_index = row_idx
                    activate_selected_run(ctx)
                    return None
            return NotImplemented

    ctx.runs_pane = ScrollablePaneWindow(
        content=_RunsListControl(lambda: ctx.runs_ansi, focusable=True),
        right_margins=[ScrollbarMargin(display_arrows=True)],
        wrap_lines=False,
        height=Dimension(min=4, preferred=10, max=16),
    )
    ctx.board_control = FormattedTextControl(
        lambda: ctx.preview_ansi if ctx.pi_layout.top_tab == "active_runs" else ctx.board_ansi,
        focusable=True,
    )
    ctx.board_pane = ScrollablePaneWindow(
        content=ctx.board_control,
        right_margins=[ScrollbarMargin(display_arrows=True)],
        wrap_lines=False,
        width=lambda: Dimension(preferred=ctx.divider.columns, weight=2),
        content_key=lambda: (
            ctx.controller.active_tab,
            ctx.controller.observation.summary.run_reference if ctx.controller.observation else None,
        ),
    )

    def _on_transcript_mouse_up(offset: int, has_selection: bool) -> None:
        ctx.picked_reply = ctx.reply_at(offset)
        if not has_selection:
            ctx.focus_composer(ctx.app.layout)
            if ctx.app is not None:
                ctx.app.invalidate()

    ctx.log = TranscriptViewport(
        ctx.visible_transcript(),
        lexer=PiConversationLexer() if ctx.pi_autoresearch else None,
        scrollbar=not ctx.pi_autoresearch,
        on_scroll=lambda: ctx.app.invalidate() if ctx.app is not None else None,
        on_mouse_up=_on_transcript_mouse_up,
    )
    return register_core_keybindings(ctx)


def _local_optimizer_configured(fleet_dir: Any) -> bool:
    if isinstance(fleet_dir, SynthV1FleetDirectory):
        return fleet_dir._local is not None
    return isinstance(fleet_dir, MultiSourceFleetManager) and any(
        profile.kind.value == "local" and profile.endpoint for profile in fleet_dir.profiles()
    )


def build_root_layout(
    ctx: TuiSessionContext,
    *,
    pi_side_focus: Any,
    selectable_side_focus: Any,
) -> tuple[Any, Any]:
    """Assemble either the Pi autoresearch FloatContainer or the classic split HSplit."""

    def _runs_title() -> str:
        flt = ctx.controller.filter_type.value if ctx.controller.filter_type else "all"
        return f" Runs ({len(ctx.controller.visible_runs())})  [f:{flt}]"

    def _header_tokens() -> list[tuple[str, str]]:
        cloud_ep = ctx.current_cloud_endpoint()
        active_url = cloud_ep.url.rstrip("/") if cloud_ep is not None else None
        return format_header_styled(
            ctx.controller.observation,
            cloud_url=active_url,
            cloud_backend_name=ctx.active_cloud_backend_name,
            fleet=ctx.controller.fleet,
            local_optimizer_configured=_local_optimizer_configured(ctx.fleet_dir),
        )

    heading = Window(
        FormattedTextControl(_header_tokens),
        height=1,
        style="class:header",
    )
    tabs = Window(
        FormattedTextControl(
            lambda: format_tab_bar_styled(
                ctx.controller.active_tab, ctx.controller.fleet, show_runs=ctx.controller.show_runs
            )
        ),
        height=1,
        style="class:tabbar",
    )
    footer = Window(
        FormattedTextControl(lambda: format_footer_styled(fleet_enabled=True)),
        height=1,
        style="class:footer",
    )
    split = PanelSplit(
        ctx.divider,
        [
            HSplit(
                [
                    Window(FormattedTextControl(_runs_title), height=1, style="class:pane-title"),
                    ctx.runs_pane,
                    Window(
                        FormattedTextControl(lambda: f" Operator  [{ctx.pi_agent.model_label}]"),
                        height=1,
                        style="class:pane-title",
                    ),
                    ctx.log,
                    ctx.entry,
                ]
            ),
            PanelBoundary(ctx.divider),
            ctx.board_pane,
        ],
    )
    if not ctx.pi_autoresearch:
        return HSplit([heading, tabs, split, footer]), ctx.runs_pane

    return _build_pi_layout(
        ctx,
        heading=heading,
        pi_side_focus=pi_side_focus,
        selectable_side_focus=selectable_side_focus,
    )


def _build_pi_layout(
    ctx: TuiSessionContext,
    *,
    heading: Window,
    pi_side_focus: Any,
    selectable_side_focus: Any,
) -> tuple[Any, Any]:
    entry = ctx.entry
    log = ctx.log
    pi_layout = ctx.pi_layout
    pi_top_split = pi_layout.top_split
    pi_right_split = pi_layout.right_split
    pi_top_split.on_resize = lambda: (pi_layout.on_top_dragged(), ctx.request_repaint())
    pi_right_split.on_resize = lambda: (pi_layout.on_right_dragged(), ctx.request_repaint())

    modals = build_pi_modals(ctx)

    def _pi_queued_bar_tokens() -> list[tuple[str, str]]:
        if not ctx.pending_queue:
            return []
        head = " ".join(ctx.pending_queue[0].display().split())
        preview = head[:64] + ("…" if len(head) > 64 else "")
        extra = f" (+{len(ctx.pending_queue) - 1})" if len(ctx.pending_queue) > 1 else ""
        return [
            ("class:brand", f"  ↳ Queued ({len(ctx.pending_queue)}): "),
            ("class:user-text", preview),
            ("class:muted", f"{extra}  ·  Tab force  ·  ↑ edit  ·  ^C clear"),
        ]

    pi_queued_bar = ConditionalContainer(
        Window(FormattedTextControl(_pi_queued_bar_tokens), height=1, style="class:queued-bar"),
        filter=Condition(lambda: bool(ctx.pending_queue)),
    )

    pi_ledger_pane = ScrollablePaneWindow(
        content=ctx.board_control,
        right_margins=[ScrollbarMargin(display_arrows=True)],
        wrap_lines=False,
        content_key=lambda: (
            pi_layout.top_tab,
            ctx.controller.observation.summary.run_reference if ctx.controller.observation else None,
        ),
    )
    ctx.pi_ledger_pane = pi_ledger_pane

    pi_side_control = FormattedTextControl(lambda: side_content(ctx), focusable=True)
    register_stream_panel_keys(ctx, pi_side_control)
    pi_side_pane = ScrollablePaneWindow(
        content=pi_side_control,
        right_margins=[ScrollbarMargin(display_arrows=True)],
        wrap_lines=False,
        content_key=lambda: (
            pi_layout.right_special_tab,
            ctx.controller.show_runs,
            ctx.controller.active_tab,
            ctx.controller.observation.summary.run_reference if ctx.controller.observation else None,
        ),
    )
    ctx.pi_side_pane = pi_side_pane

    pi_side_bottom_pane = ScrollablePaneWindow(
        content=FormattedTextControl(lambda: ctx.side_bottom_ansi, focusable=False),
        right_margins=[ScrollbarMargin(display_arrows=True)],
        wrap_lines=False,
        content_key=lambda: (
            pi_layout.right_bottom_tab,
            ctx.controller.observation.summary.run_reference if ctx.controller.observation else None,
        ),
    )

    _spin = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

    def _pi_activity_tokens() -> StyleAndTextTuples:
        q_suffix = f"  ·  {len(ctx.pending_queue)} queued" if ctx.pending_queue else ""
        scroll_suffix = "  ·  scrolled (PgDn)" if not log.following else ""
        if ctx.compaction_started_at is not None:
            elapsed = max(0.0, time.monotonic() - ctx.compaction_started_at)
            frame = _spin[int(elapsed * 8) % len(_spin)]
            return format_compaction_status_tokens(
                frame=frame,
                elapsed_s=elapsed,
                info=ctx.compaction_info,
                queued_count=len(ctx.pending_queue),
                scrolled=not log.following,
            )
        if ctx.pi_busy_started_at is not None:
            elapsed = max(0.0, time.monotonic() - ctx.pi_busy_started_at)
            frame = _spin[int(elapsed * 8) % len(_spin)]
            return format_working_status_tokens(
                frame=frame,
                elapsed_s=elapsed,
                phase=ctx.pi_busy_phase,
                detail=ctx.pi_busy_detail,
                label=ctx.pi_busy_label,
                queued_count=len(ctx.pending_queue),
                scrolled=not log.following,
            )
        return [("class:muted", f"Ready{q_suffix}{scroll_suffix}")]

    def _pi_footer_left_tokens() -> list[tuple[str, str]]:
        usage = ctx.pi_agent.usage_summary
        tps_str = ""
        if usage.last_tps is not None:
            tps_str = f"  ·  {usage.last_tps:.1f} tok/s"
        elif (
            ctx.controller.observation is not None
            and ctx.controller.observation.budget.uncached_tokens_by_model
        ):
            med = ctx.controller.observation.budget.uncached_tokens_by_model[0].median_tps
            if med is not None:
                tps_str = f"  ·  {med:.1f} tok/s"
        dev_badge = (
            f"  ·  DEV cloud:{ctx.active_cloud_backend_name or 'none'}"
            if ctx.dev_mode_enabled
            else ""
        )
        return [
            ("class:brand", f"  ✦ Hillclimb {ctx.client_version}"),
            (
                "",
                f"{dev_badge}  ·  {ctx.approval_mode.upper() if ctx.approval_mode == 'yolo' else ctx.approval_mode.title()} "
                f" ·  {ctx.pi_agent.model_label}{tps_str}  ·  F8 copy reply  ·  F9 mouse  ·  ctrl+b panel  ·  ctrl+n/p switch  ·  F4 permissions",
            ),
        ]

    def _pi_footer_right_tokens() -> list[tuple[str, str]]:
        usage = ctx.pi_agent.usage_summary
        if usage.calls > 0 and (usage.input_tokens > 0 or usage.output_tokens > 0):
            prefix = "≥" if usage.partial else ""
            bits = [f"Σ {prefix}{usage.input_tokens:,} in · {usage.output_tokens:,} out"]
            if usage.cost_usd is not None:
                bits.append(
                    f"${usage.cost_usd:.4f}" if usage.cost_usd < 0.01 else f"${usage.cost_usd:.2f}"
                )
            return [("class:muted", " · ".join(bits) + "  ")]
        if ctx.controller.observation is not None:
            b = ctx.controller.observation.budget
            bits = []
            if b.tokens_total is not None and b.tokens_total > 0:
                bits.append(f"Run {b.tokens_total:,} tok")
            if b.spent_usd is not None:
                bits.append(f"${b.spent_usd:.2f}")
            if bits:
                return [("class:muted", " · ".join(bits) + "  ")]
        return [("class:muted", "ctrl+d quit  ")]

    def _boxes_count_suffix() -> str:
        obs = ctx.controller.observation
        boxes = obs.temper_boxes if obs is not None else ()
        if not boxes:
            return ""
        active_n = sum(
            1
            for b in boxes
            if b.phase.strip().lower() not in {"paused", "completed", "exhausted", "disabled"}
        )
        return f" ({len(boxes)})" if active_n == len(boxes) else f" ({active_n}/{len(boxes)})"

    def _pi_side_title() -> str:
        box_suffix = _boxes_count_suffix()
        tab_names = {
            TuiTab.OVERVIEW: "Overview",
            TuiTab.ALGO: "Workers & Sandboxes",
            TuiTab.RESEARCH_LOG: "Log Tree",
            TuiTab.EVENTS: "Events",
            TuiTab.OUTPUTS: "Outputs",
            TuiTab.BOXES: f"Boxes{box_suffix}",
        }
        if pi_layout.right_special_tab is not None:
            cur = _side_tab_label(pi_layout.right_special_tab)
        else:
            cur = (
                "Runs"
                if ctx.controller.show_runs
                else tab_names.get(ctx.controller.active_tab, ctx.controller.active_tab.value)
            )
        if pi_layout.right_full_width(ctx.app.output.get_size().columns):
            return f"[ctrl+b] chat · {cur} · [1-6] switch"
        if pi_layout.right_special_tab is None and ctx.controller.show_runs:
            return f"Runs  ·  [1] Overview  [2] Workers  [3] Log Tree  [4] Events  [5] Outputs  [6] Boxes{box_suffix}"
        return f"{cur}  ·  [1-6] switch · [r] runs · [ctrl+b] hide"

    def _open_boxes_on_click(event: MouseEvent) -> Any:
        if event.event_type is MouseEventType.MOUSE_UP:
            open_panel_by_name(ctx, "boxes")
            return None
        return NotImplemented

    def _pi_boxes_status_tokens() -> StyleAndTextTuples:
        obs = ctx.controller.observation
        boxes = obs.temper_boxes if obs is not None else ()
        size = ctx.app.output.get_size() if ctx.app is not None else None
        cols = size.columns if size is not None else 80
        rows = size.rows if size is not None else 24
        max_rows = max(1, (rows - 15) // 2)
        return render_pi_boxes_stack_tokens(
            boxes,
            width=max(20, cols - 4),
            max_rows=max_rows,
            now_epoch_s=time.time(),
            on_open_boxes=_open_boxes_on_click,
        )

    pi_boxes_stack = ConditionalContainer(
        Window(
            FormattedTextControl(_pi_boxes_status_tokens),
            dont_extend_height=True,
            wrap_lines=False,
            style="class:footer",
        ),
        filter=Condition(
            lambda: bool(
                pi_layout.strip_shown("boxes_strip")
                and not (pi_layout.right_special_tab is None and ctx.controller.active_tab is TuiTab.BOXES)
                and not (pi_layout.right_bottom_shown and pi_layout.right_bottom_tab is TuiTab.BOXES)
                and ctx.controller.observation
                and ctx.controller.observation.temper_boxes
            )
        ),
    )
    pi_footer = VSplit(
        [
            Window(FormattedTextControl(_pi_footer_left_tokens), height=1, style="class:footer"),
            Window(
                FormattedTextControl(_pi_footer_right_tokens),
                height=1,
                align=WindowAlign.RIGHT,
                dont_extend_width=True,
                style="class:footer",
            ),
        ],
        height=1,
        style="class:footer",
    )
    pi_top_box = Box(
        pi_ledger_pane,
        padding_top=1,
        padding_bottom=0,
        padding_left=2,
        padding_right=2,
        height=lambda: (
            Dimension.exact(TOP_MINIMIZED_ROWS)
            if pi_layout.top_visibility == "minimized"
            else Dimension(min=7, weight=10)
            if not pi_layout.chat_shown
            else Dimension.exact(pi_top_split.size)
            if pi_top_split.size is not None
            else Dimension(min=7, preferred=28 if ctx.pi_expanded else 22, weight=3)
            if pi_layout.top_tab == "active_runs"
            else Dimension(min=7, preferred=22 if ctx.pi_expanded else 15, weight=3 if ctx.pi_expanded else 2)
        ),
    )

    def _pi_images_tokens() -> StyleAndTextTuples:
        if not ctx.draft_images:
            return []
        focused = ctx.app is not None and ctx.app.layout.current_window is pi_images_window
        idx = max(0, min(ctx.selected_image_index, len(ctx.draft_images) - 1))
        tokens: StyleAndTextTuples = [("class:muted", "  Images  ")]
        for pos, image in enumerate(ctx.draft_images):
            if pos > 0:
                tokens.append(("class:muted", "  ·  "))
            if focused and pos == idx:
                tokens.append(("class:strong reverse", f" {image.name} × "))
            else:
                tokens.append(("class:muted", image.name))
        if focused:
            tokens.append(("class:muted", "   [←/→  Del  c clear  ↓]"))
        return tokens

    pi_images_window = Window(
        FormattedTextControl(_pi_images_tokens, focusable=True),
        height=1,
        style="class:muted",
    )
    register_pi_keybindings(
        ctx,
        pi_images_window=pi_images_window,
        pi_side_focus=pi_side_focus,
        selectable_side_focus=selectable_side_focus,
    )

    pi_composer = Box(
        entry, padding_top=1, padding_bottom=1, padding_left=2, padding_right=2, style="class:composer"
    )
    pi_bottom_box = HSplit(
        [
            ConditionalContainer(
                Box(log, padding_top=1, padding_bottom=0, padding_left=2, padding_right=2),
                filter=Condition(lambda: pi_layout.chat_shown),
            ),
            ConditionalContainer(
                Box(
                    Window(FormattedTextControl(_pi_activity_tokens), height=1, dont_extend_height=True),
                    padding_top=0,
                    padding_bottom=0,
                    padding_left=2,
                    padding_right=2,
                    style="class:muted",
                ),
                filter=Condition(
                    lambda: (
                        pi_layout.strip_shown("activity")
                        or ctx.pi_busy_started_at is not None
                        or ctx.compaction_started_at is not None
                    )
                ),
            ),
            pi_queued_bar,
            ConditionalContainer(pi_images_window, filter=Condition(lambda: bool(ctx.draft_images))),
            pi_composer,
        ]
    )
    pi_left_col = ResizableHSplit(
        pi_top_box, pi_bottom_box, pi_top_split, show_top=lambda: pi_layout.top_shown
    )

    pi_side_bottom = ConditionalContainer(
        HSplit(
            [
                Window(height=1, char="─", style="class:separator"),
                Window(
                    FormattedTextControl(
                        lambda: (
                            f"{_side_tab_label(pi_layout.right_bottom_tab)}"
                            f"{_boxes_count_suffix() if pi_layout.right_bottom_tab is TuiTab.BOXES else ''}"
                            "  ·  lower pane (set_layout right_bottom)"
                        )
                    ),
                    height=1,
                    style="class:pane-title",
                ),
                Window(height=1, char="─", style="class:separator"),
                pi_side_bottom_pane,
            ],
            height=lambda: (
                Dimension.exact(pi_layout.right_bottom_rows + 3)
                if pi_layout.right_bottom_rows is not None
                else Dimension(min=6, weight=1)
            ),
        ),
        filter=Condition(lambda: pi_layout.right_bottom_shown),
    )
    pi_right_box = Box(
        HSplit(
            [
                Window(FormattedTextControl(_pi_side_title), height=1, style="class:pane-title"),
                ConditionalContainer(
                    Window(
                        FormattedTextControl(lambda: ctx.rex_panel_notice),
                        style="ansiyellow",
                        wrap_lines=True,
                        dont_extend_height=True,
                    ),
                    filter=Condition(
                        lambda: bool(ctx.rex_panel_notice)
                        and pi_layout.right_full_width(ctx.app.output.get_size().columns)
                    ),
                ),
                Window(height=1, char="─", style="class:separator"),
                HSplit([pi_side_pane], height=Dimension(min=3, weight=1)),
                pi_boxes_stack,
                pi_side_bottom,
                build_fleet_footer(ctx),
            ]
        ),
        padding_top=1,
        padding_bottom=0,
        padding_left=2,
        padding_right=2,
        width=lambda: Dimension.exact(pi_layout.right_cols(ctx.app.output.get_size().columns)),
    )
    pi_split_body = ConditionalContainer(
        ResizableVSplit(pi_left_col, pi_right_box, pi_right_split),
        filter=Condition(lambda: pi_layout.right_effective(ctx.app.output.get_size().columns)),
    )
    pi_solo_body = ConditionalContainer(
        pi_left_col,
        filter=Condition(
            lambda: not (
                pi_layout.right_effective(ctx.app.output.get_size().columns)
                or pi_layout.right_full_width(ctx.app.output.get_size().columns)
            )
        ),
    )
    pi_full_width_panel = ConditionalContainer(
        HSplit([pi_right_box, pi_composer]),
        filter=Condition(lambda: pi_layout.right_full_width(ctx.app.output.get_size().columns)),
    )
    pi_body = HSplit(
        [
            ConditionalContainer(heading, filter=Condition(lambda: pi_layout.strip_shown("header"))),
            pi_split_body,
            pi_solo_body,
            pi_full_width_panel,
            ConditionalContainer(pi_footer, filter=Condition(lambda: pi_layout.strip_shown("footer"))),
        ]
    )
    root_container = FloatContainer(
        pi_body,
        floats=[
            Float(xcursor=True, ycursor=True, content=CompletionsMenu(max_height=8, scroll_offset=1)),
            modals.approval_popup.float_container,
            Float(content=modals.permissions_dialog),
            Float(content=modals.model_picker),
            Float(content=modals.run_controls),
        ],
    )
    return root_container, entry
