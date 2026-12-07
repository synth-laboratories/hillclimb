"""Core clipboard, composer, navigation, and tab keybindings for the Hillclimb TUI."""

from __future__ import annotations

from pathlib import Path
import subprocess
from typing import Any

from prompt_toolkit.clipboard import ClipboardData
from prompt_toolkit.filters import Condition, has_focus
from prompt_toolkit.keys import Keys

from ..tui_model import TAB_ORDER, TuiTab
from . import terminal_clipboard as _terminal_clipboard
from .app_commands import force_queued_message, respond, run_and_drain_queue
from .app_context import TuiSessionContext
from .app_hooks import activate_selected_run
from .app_panels import open_panel_by_name
from .app_status import ComposerMessage
from .image_attachments import MAX_IMAGES, load_image_attachment, split_image_path
from .layout_state import cycle_focus_window

__all__ = [
    "attach_image",
    "copy_text",
    "copy_to_clipboard",
    "register_core_keybindings",
    "register_pi_keybindings",
    "take_draft_images",
]


def copy_to_clipboard(
    ctx: TuiSessionContext,
    event: Any,
    clipboard: ClipboardData,
    *,
    label: str,
) -> None:
    try:
        transport = _terminal_clipboard.copy_terminal_text(clipboard.text, event.app.output)
        event.app.current_buffer.exit_selection()
        event.app.clipboard.set_data(clipboard)
        if event.app.layout.has_focus(ctx.log):
            ctx.focus_composer(event.app.layout)
        status = (
            f"Copied {label}"
            if transport == "native"
            else f"Sent {label} to terminal clipboard"
        )
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        status = f"Copy failed: {error}"
    ctx.append("Operator", status)
    ctx.request_repaint()


def copy_text(ctx: TuiSessionContext, event: Any) -> bool:
    buffer = event.app.current_buffer
    if buffer.selection_state is None:
        return False
    clipboard = buffer.document.cut_selection()[1]
    if not clipboard.text:
        return False
    copy_to_clipboard(ctx, event, clipboard, label="selection")
    return True


def attach_image(ctx: TuiSessionContext, path: Path) -> None:
    if len(ctx.draft_images) >= MAX_IMAGES:
        raise ValueError(f"A message can attach up to {MAX_IMAGES} images")
    ctx.draft_images.append(load_image_attachment(path))
    ctx.request_repaint()


def take_draft_images(ctx: TuiSessionContext, line: str) -> ComposerMessage | None:
    if not ctx.pi_autoresearch or line.startswith("/"):
        return ComposerMessage(line)
    if ctx.draft_images and (error := ctx.pi_agent.image_input_error()):
        ctx.append("Operator", error)
        ctx.request_repaint()
        return None
    message = ComposerMessage(line, tuple(ctx.draft_images))
    ctx.draft_images.clear()
    return message


def register_core_keybindings(ctx: TuiSessionContext) -> tuple[Any, Any]:
    """Register shared TUI keybindings and return `(pi_side_focus, selectable_side_focus)`."""
    keys = ctx.keys
    entry = ctx.entry
    log = ctx.log
    runs_pane = ctx.runs_pane
    board_pane = ctx.board_pane

    @keys.add("c-t")
    def toggle_tool_details(event: Any) -> None:
        ctx.show_tool_details = not ctx.show_tool_details
        log.set_entries(ctx.visible_transcript())
        event.app.invalidate()

    @keys.add("f8")
    def copy_reply(event: Any) -> None:
        if not ctx.pi_autoresearch:
            if not copy_text(ctx, event) and log.text:
                copy_to_clipboard(ctx, event, ClipboardData(log.text), label="transcript")
            return
        reply = (
            ctx.picked_reply
            if ctx.picked_reply in ctx.transcript
            else next((item for item in reversed(ctx.transcript) if ctx.is_reply(item)), None)
        )
        if reply is None:
            ctx.append("Operator", "No model reply to copy")
            ctx.request_repaint()
            return
        text = reply[4:] if reply.startswith("Pi  ") else reply[2:]
        copy_to_clipboard(ctx, event, ClipboardData(text), label="model reply")

    @keys.add("f9")
    def toggle_mouse_capture(event: Any) -> None:
        del event
        ctx.mouse_capture = not ctx.mouse_capture
        ctx.append("Operator", f"Mouse capture {'on' if ctx.mouse_capture else 'off'}")
        ctx.request_repaint()

    @keys.add(Keys.Any, filter=has_focus(log))
    def type_in_composer(event: Any) -> None:
        if event.data.isprintable():
            ctx.focus_composer(event.app.layout)
            entry.buffer.insert_text(event.data)

    @keys.add("escape", filter=has_focus(log))
    def return_to_composer(event: Any) -> None:
        ctx.focus_composer(event.app.layout)

    @keys.add("escape", "enter", filter=has_focus(entry))
    def insert_newline(event: Any) -> None:
        if ctx.pi_autoresearch:
            event.current_buffer.insert_text("\n")

    @keys.add(
        Keys.BracketedPaste,
        filter=has_focus(log) | (has_focus(entry) & Condition(lambda: ctx.pi_autoresearch)),
    )
    def paste_attachment_or_text(event: Any) -> None:
        if event.app.layout.has_focus(log):
            ctx.focus_composer(event.app.layout)
        pasted = event.data.replace("\r\n", "\n").replace("\r", "\n")
        if ctx.pi_autoresearch:
            try:
                candidate = split_image_path(pasted)
                if candidate is not None:
                    path, text = candidate
                    attach_image(ctx, path)
                    pasted = text
            except ValueError as error:
                ctx.append("Operator", str(error))
        entry.buffer.insert_text(pasted)
        ctx.request_repaint()

    @keys.add(
        "backspace",
        filter=has_focus(entry) & Condition(lambda: bool(ctx.draft_images) and not entry.text),
    )
    def remove_last_attachment(event: Any) -> None:
        del event
        ctx.draft_images.pop()
        ctx.request_repaint()

    @keys.add("c-d")
    @keys.add("q", filter=has_focus(board_pane) | has_focus(runs_pane))
    @keys.add("Q", filter=has_focus(board_pane) | has_focus(runs_pane))
    def detach(event: Any) -> None:
        event.app.exit()

    @keys.add("enter", filter=has_focus(entry))
    def submit(event: Any) -> None:
        line = entry.text.strip()
        if ctx.pi_autoresearch:
            command, _, argument = line.partition(" ")
            if command.lower() == "/attach":
                argument = argument.strip()
                try:
                    if argument == "clear":
                        ctx.draft_images.clear()
                    elif argument:
                        candidate = split_image_path(argument)
                        if candidate is not None and candidate[1]:
                            raise ValueError("Supply one image path to /attach")
                        path = (
                            candidate[0]
                            if candidate is not None
                            else Path(argument.strip("'" + '"')).expanduser()
                        )
                        attach_image(ctx, path)
                    else:
                        raise ValueError("Usage: /attach <image path> or /attach clear")
                    entry.text = ""
                except ValueError as error:
                    ctx.append("Operator", str(error))
                ctx.request_repaint()
                return
            try:
                candidate = split_image_path(line)
                if candidate is not None:
                    path, line = candidate
                    attach_image(ctx, path)
                    entry.text = line
            except ValueError as error:
                ctx.append("Operator", str(error))
                ctx.request_repaint()
                return

        if line.lower() in {"/detach", "/exit"}:
            detach(event)
        elif line == "/force" or line.startswith("/force "):
            _, _, rest = line.partition(" ")
            forced_message = take_draft_images(ctx, rest.strip())
            if forced_message is None:
                return
            entry.text = ""
            if not force_queued_message(ctx, forced_message):
                ctx.append("Operator", "no queued message to force")
                ctx.request_repaint()
        elif line or ctx.draft_images:
            message = take_draft_images(ctx, line)
            if message is None:
                return
            entry.text = ""
            log.jump_to_bottom()
            if ctx.pi_autoresearch and line.partition(" ")[0].lower() in {"/permissions", "/yolo"}:
                ctx.append("You", message.display())
                ctx.track(event.app.create_background_task(respond(ctx, line)))
            elif ctx.active_cmd_task is None or ctx.active_cmd_task.done():
                ctx.append("You", message.display())
                ctx.active_cmd_task = ctx.track(
                    event.app.create_background_task(run_and_drain_queue(ctx, message))
                )
            else:
                ctx.pending_queue.append(message)
                display = message.display()
                preview = display[:72] + ("…" if len(display) > 72 else "")
                ctx.append("Operator", f"queued ({len(ctx.pending_queue)}): {preview}")
                ctx.request_repaint()

    keys.add("enter", filter=has_focus(log))(return_to_composer)

    @keys.add("enter", filter=has_focus(runs_pane))
    def select_sidebar_run(event: Any) -> None:
        del event
        activate_selected_run(ctx)

    pi_side_focus = Condition(
        lambda: ctx.pi_autoresearch and ctx.pi_side_pane is not None and has_focus(ctx.pi_side_pane)()
    )
    panel_focus = has_focus(board_pane) | has_focus(runs_pane) | pi_side_focus
    selectable_side_focus = pi_side_focus & Condition(
        lambda: ctx.controller.show_runs or ctx.controller.active_tab is TuiTab.OUTPUTS
    )

    @keys.add("enter", filter=has_focus(board_pane) | selectable_side_focus)
    def select_item(event: Any) -> None:
        del event
        if ctx.controller.show_runs:
            activate_selected_run(ctx)
        elif ctx.controller.active_tab is TuiTab.OUTPUTS and ctx.active_source is not None:
            ctx.controller.load_selected_output(ctx.active_source)
            ctx.request_repaint()

    @keys.add("tab")
    def focus(event: Any) -> None:
        layout = event.app.layout
        if ctx.pi_autoresearch:
            cycle_focus_window(
                layout,
                ctx.pi_visible_focus_windows(event.app.output.get_size().columns),
                fallback=entry.window,
            )
            return
        cycle_focus_window(
            layout,
            [runs_pane, board_pane, entry.window],
            fallback=entry.window,
        )

    @keys.add("s-tab")
    def focus_prev(event: Any) -> None:
        layout = event.app.layout
        if ctx.pi_autoresearch:
            cycle_focus_window(
                layout,
                ctx.pi_visible_focus_windows(event.app.output.get_size().columns),
                fallback=entry.window,
                reverse=True,
            )
            return
        cycle_focus_window(
            layout,
            [runs_pane, board_pane, entry.window],
            fallback=entry.window,
            reverse=True,
        )

    for key_char, target_tab in (
        ("1", TuiTab.OVERVIEW),
        ("2", TuiTab.ALGO),
        ("3", TuiTab.RESEARCH_LOG),
        ("4", TuiTab.EVENTS),
        ("5", TuiTab.OUTPUTS),
        ("6", TuiTab.BOXES),
    ):

        def _make_tab_handler(tab: TuiTab) -> Any:
            def _handler(event: Any) -> None:
                del event
                ctx.pi_layout.right_special_tab = None
                ctx.controller.set_tab(tab)
                if tab is TuiTab.OUTPUTS and ctx.active_source is not None:
                    ctx.controller.load_selected_output(ctx.active_source)
                ctx.request_repaint()

            return _handler

        keys.add(key_char, filter=panel_focus)(_make_tab_handler(target_tab))

    @keys.add("r", filter=panel_focus)
    def focus_runs_key(event: Any) -> None:
        ctx.controller.refresh_fleet()
        if ctx.pi_autoresearch:
            ctx.pi_layout.right_special_tab = None
            ctx.controller.show_runs = True
        else:
            event.app.layout.focus(runs_pane)
        ctx.render_sidebar_now()
        ctx.request_repaint()

    @keys.add("f", filter=panel_focus)
    def cycle_filter_key(event: Any) -> None:
        del event
        ctx.controller.cycle_filter()
        ctx.render_sidebar_now()
        ctx.request_repaint()

    @keys.add("j", filter=has_focus(runs_pane))
    @keys.add("down", filter=has_focus(runs_pane))
    def sidebar_down(event: Any) -> None:
        del event
        ctx.controller.move_run_selection(1)
        activate_selected_run(ctx)

    @keys.add("k", filter=has_focus(runs_pane))
    @keys.add("up", filter=has_focus(runs_pane))
    def sidebar_up(event: Any) -> None:
        del event
        ctx.controller.move_run_selection(-1)
        activate_selected_run(ctx)

    @keys.add("[", filter=has_focus(board_pane) | has_focus(runs_pane))
    @keys.add("p", filter=has_focus(board_pane) | has_focus(runs_pane))
    def prev_run_key(event: Any) -> None:
        del event
        ctx.controller.move_run_selection(-1)
        activate_selected_run(ctx)

    @keys.add("]", filter=has_focus(board_pane) | has_focus(runs_pane))
    @keys.add("n", filter=has_focus(board_pane) | has_focus(runs_pane))
    def next_run_key(event: Any) -> None:
        del event
        ctx.controller.move_run_selection(1)
        activate_selected_run(ctx)

    @keys.add("left", filter=has_focus(board_pane) | has_focus(runs_pane))
    def prev_tab_key(event: Any) -> None:
        del event
        idx = TAB_ORDER.index(ctx.controller.active_tab)
        ctx.controller.set_tab(TAB_ORDER[(idx - 1) % len(TAB_ORDER)])
        ctx.request_repaint()

    @keys.add("right", filter=has_focus(board_pane) | has_focus(runs_pane))
    def next_tab_key(event: Any) -> None:
        del event
        idx = TAB_ORDER.index(ctx.controller.active_tab)
        ctx.controller.set_tab(TAB_ORDER[(idx + 1) % len(TAB_ORDER)])
        ctx.request_repaint()

    @keys.add("j", filter=has_focus(board_pane) | selectable_side_focus)
    @keys.add("down", filter=has_focus(board_pane) | selectable_side_focus)
    def nav_down(event: Any) -> None:
        del event
        if (
            (ctx.pi_autoresearch and ctx.controller.show_runs)
            or ctx.controller.active_tab is TuiTab.OUTPUTS
        ):
            ctx.controller.move_selection(1)
            ctx.request_repaint()
        else:
            ctx.controller.move_run_selection(1)
            activate_selected_run(ctx)

    @keys.add("k", filter=has_focus(board_pane) | selectable_side_focus)
    @keys.add("up", filter=has_focus(board_pane) | selectable_side_focus)
    def nav_up(event: Any) -> None:
        del event
        if (
            (ctx.pi_autoresearch and ctx.controller.show_runs)
            or ctx.controller.active_tab is TuiTab.OUTPUTS
        ):
            ctx.controller.move_selection(-1)
            ctx.request_repaint()
        else:
            ctx.controller.move_run_selection(-1)
            activate_selected_run(ctx)

    @keys.add("/", filter=panel_focus)
    def quick_command(event: Any) -> None:
        event.app.layout.focus(entry)
        entry.text = "/"
        entry.buffer.cursor_position = 1

    return pi_side_focus, selectable_side_focus


def register_pi_keybindings(
    ctx: TuiSessionContext,
    *,
    pi_images_window: Any,
    pi_side_focus: Any,
    selectable_side_focus: Any,
) -> None:
    """Register Pi autoresearch layout, queue, scroll, interrupt, and draft-image keybindings."""
    keys = ctx.keys
    entry = ctx.entry
    log = ctx.log
    pi_layout = ctx.pi_layout
    pi_top_split = pi_layout.top_split
    pi_ledger_pane = ctx.pi_ledger_pane
    pi_side_pane = ctx.pi_side_pane

    @keys.add("f6")
    def toggle_top_view(event: Any) -> None:
        del event
        tab = "ledger" if pi_layout.top_tab == "active_runs" else "active_runs"
        open_panel_by_name(ctx, tab)

    @keys.add("c-x")
    @keys.add("x", filter=has_focus(ctx.board_control))
    def toggle_pi_expand(event: Any) -> None:
        del event
        ctx.pi_expanded = not ctx.pi_expanded
        pi_top_split.size = None
        pi_layout.top_visibility = "shown"
        ctx.request_repaint()

    @keys.add("escape", filter=~has_focus(log))
    def pi_escape_pause(event: Any) -> None:
        if ctx.approval_controller.is_open:
            ctx.approval_controller.decide("deny")
            return
        if ctx.pi_cancel_event is not None and not ctx.pi_cancel_event.is_set():
            ctx.session_state.pi_ui.mark_cancelling("Interrupting…")
            ctx.pi_cancel_event.set()
            ctx.pi_busy_phase = ctx.session_state.pi_ui.busy_phase
            ctx.pi_busy_detail = {}
            ctx.pi_busy_label = ctx.session_state.pi_ui.busy_label
            ctx.request_repaint()
            return
        if (
            ctx.active_source is not None
            and ctx.controller.observation is not None
            and ctx.controller.observation.summary.controls_enabled
            and not ctx.controller.observation.summary.state.is_terminal
            and (ctx.active_cmd_task is None or ctx.active_cmd_task.done())
        ):
            ctx.append("You", "/pause (Esc)")
            ctx.active_cmd_task = ctx.track(event.app.create_background_task(respond(ctx, "/pause")))

    @keys.add("c-p")
    @keys.add("[", filter=has_focus(ctx.board_pane))
    def pi_prev_run(event: Any) -> None:
        del event
        ctx.controller.move_run_selection(-1)
        activate_selected_run(ctx)

    @keys.add("c-n")
    @keys.add("]", filter=has_focus(ctx.board_pane))
    def pi_next_run(event: Any) -> None:
        del event
        ctx.controller.move_run_selection(1)
        activate_selected_run(ctx)

    _can_force_tab_cond = Condition(
        lambda: (
            not ctx.approval_controller.is_open
            and not ctx.permissions_visible
            and not entry.text.startswith("/")
            and (
                bool(ctx.pending_queue)
                or (ctx.pi_cancel_event is not None and bool(entry.text.strip() or ctx.draft_images))
            )
        )
    )

    @keys.add("tab", filter=has_focus(entry) & _can_force_tab_cond, eager=True)
    def pi_force_queued_tab(event: Any) -> None:
        del event
        draft = entry.text.strip()
        if draft or ctx.draft_images:
            message = take_draft_images(ctx, draft)
            if message is not None:
                entry.text = ""
                force_queued_message(ctx, message)
        else:
            force_queued_message(ctx)

    @keys.add(
        "up",
        filter=has_focus(entry)
        & Condition(
            lambda: (
                not ctx.approval_controller.is_open
                and not ctx.permissions_visible
                and not entry.text
                and not ctx.draft_images
                and bool(ctx.pending_queue)
            )
        ),
        eager=True,
    )
    def pi_edit_queued_up(event: Any) -> None:
        del event
        if not ctx.pending_queue:
            return
        popped = ctx.pending_queue.pop()
        ctx.draft_images.extend(popped.images)
        entry.text = popped.text
        entry.buffer.cursor_position = len(popped.text)
        ctx.request_repaint()

    @keys.add("pageup")
    def pi_scroll_chat_up(event: Any) -> None:
        if event.app.layout.has_focus(pi_side_pane):
            pi_side_pane.page_up()
        elif event.app.layout.has_focus(pi_ledger_pane):
            pi_ledger_pane.page_up()
        else:
            log.page_up()
        event.app.invalidate()

    @keys.add("pagedown")
    def pi_scroll_chat_down(event: Any) -> None:
        if event.app.layout.has_focus(pi_side_pane):
            pi_side_pane.page_down()
        elif event.app.layout.has_focus(pi_ledger_pane):
            pi_ledger_pane.page_down()
        else:
            log.page_down()
        event.app.invalidate()

    @keys.add("home", filter=has_focus(log))
    def pi_scroll_chat_top(event: Any) -> None:
        log.jump_to_top()
        event.app.invalidate()

    @keys.add("end", filter=has_focus(log))
    def pi_scroll_chat_bottom(event: Any) -> None:
        log.jump_to_bottom()
        event.app.invalidate()

    @keys.add("c-c")
    def pi_interrupt_or_exit(event: Any) -> None:
        if copy_text(ctx, event):
            return
        if ctx.pi_cancel_event is not None and not ctx.pi_cancel_event.is_set():
            ctx.session_state.pi_ui.mark_cancelling("Interrupting…")
            ctx.pi_cancel_event.set()
            ctx.pi_busy_phase = ctx.session_state.pi_ui.busy_phase
            ctx.pi_busy_detail = {}
            ctx.pi_busy_label = ctx.session_state.pi_ui.busy_label
            ctx.request_repaint()
        elif ctx.pending_queue:
            ctx.pending_queue.clear()
            ctx.append("Operator", "cleared queued messages")
            ctx.request_repaint()
        else:
            event.app.exit()

    @keys.add("c-b")
    def toggle_pi_side(event: Any) -> None:
        del event
        pi_layout.toggle_right()
        if not pi_layout.right_requested:
            ctx.rex_panel_notice = ""
        ctx.sync_pi_focus()
        ctx.request_repaint()

    @keys.add(
        "up",
        filter=has_focus(entry)
        & Condition(lambda: bool(ctx.draft_images) and entry.buffer.document.cursor_position_row == 0),
        eager=True,
    )
    def _focus_draft_images(event: Any) -> None:
        ctx.selected_image_index = max(0, min(ctx.selected_image_index, len(ctx.draft_images) - 1))
        event.app.layout.focus(pi_images_window)
        ctx.request_repaint()

    @keys.add("left", filter=has_focus(pi_images_window))
    def _prev_draft_image(event: Any) -> None:
        del event
        if ctx.draft_images:
            ctx.selected_image_index = (ctx.selected_image_index - 1) % len(ctx.draft_images)
            ctx.request_repaint()

    @keys.add("right", filter=has_focus(pi_images_window))
    def _next_draft_image(event: Any) -> None:
        del event
        if ctx.draft_images:
            ctx.selected_image_index = (ctx.selected_image_index + 1) % len(ctx.draft_images)
            ctx.request_repaint()

    @keys.add("backspace", filter=has_focus(pi_images_window))
    @keys.add("delete", filter=has_focus(pi_images_window))
    @keys.add("x", filter=has_focus(pi_images_window))
    def _remove_selected_draft_image(event: Any) -> None:
        if ctx.draft_images:
            idx = max(0, min(ctx.selected_image_index, len(ctx.draft_images) - 1))
            ctx.draft_images.pop(idx)
        if not ctx.draft_images:
            ctx.selected_image_index = 0
            event.app.layout.focus(entry)
        else:
            ctx.selected_image_index = max(0, min(ctx.selected_image_index, len(ctx.draft_images) - 1))
        ctx.request_repaint()

    @keys.add("c", filter=has_focus(pi_images_window))
    def _clear_all_draft_images(event: Any) -> None:
        ctx.draft_images.clear()
        ctx.selected_image_index = 0
        event.app.layout.focus(entry)
        ctx.request_repaint()

    @keys.add("down", filter=has_focus(pi_images_window))
    @keys.add("escape", filter=has_focus(pi_images_window), eager=True)
    @keys.add("enter", filter=has_focus(pi_images_window))
    def _return_from_draft_images(event: Any) -> None:
        event.app.layout.focus(entry)
        ctx.request_repaint()

    scrollable_panel_focus = has_focus(pi_ledger_pane) | (pi_side_focus & ~selectable_side_focus)

    @keys.add("j", filter=scrollable_panel_focus)
    @keys.add("down", filter=scrollable_panel_focus)
    def pi_scroll_panel_down(event: Any) -> None:
        target = pi_side_pane if event.app.layout.has_focus(pi_side_pane) else pi_ledger_pane
        target.scroll_by(1)
        event.app.invalidate()

    @keys.add("k", filter=scrollable_panel_focus)
    @keys.add("up", filter=scrollable_panel_focus)
    def pi_scroll_panel_up(event: Any) -> None:
        target = pi_side_pane if event.app.layout.has_focus(pi_side_pane) else pi_ledger_pane
        target.scroll_by(-1)
        event.app.invalidate()
