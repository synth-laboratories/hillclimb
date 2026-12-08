"""Pi TUI modal dialogs: permissions picker, model picker, run controls, and approval popup."""

from __future__ import annotations

import asyncio
import dataclasses
from typing import Any

from prompt_toolkit.filters import Condition
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import ConditionalContainer, DynamicContainer, HSplit, Window
from prompt_toolkit.layout.layout import walk
from prompt_toolkit.widgets import Button, CheckboxList, Dialog, Label, RadioList

from ..client import HillclimbError
from ..tui_model import RunSummary
from ..tui_synth_v1 import SynthV1RunSource
from .app_context import TuiSessionContext
from .approval_modal import build_approval_popup
from .commands import CancelRunCmd, PauseRunCmd, ResumeRunCmd, execute_lifecycle_command
from . import codex_session as _codex_session
from .workspace_tools import (
    APPROVAL_MODES,
    WorkspaceGrant,
    format_workspace_grant_line,
    format_workspace_grant_summary,
)

__all__ = [
    "PiModalWidgets",
    "apply_permission_mode_change",
    "build_pi_modals",
    "format_permissions_grants_notice",
    "revoke_permission_grant",
]


@dataclasses.dataclass(frozen=True)
class PiModalWidgets:
    """Floating modal containers wired into the Pi TUI FloatContainer."""

    permissions_dialog: Any
    model_picker: Any
    run_controls: Any
    approval_popup: Any


def _format_mode_switch_notice(
    mode: str,
    *,
    left_yolo: bool,
    revoked: tuple[WorkspaceGrant, ...],
    remaining: tuple[WorkspaceGrant, ...],
    cleared_session_allows: bool,
) -> str:
    mode_label = mode.upper() if mode == "yolo" else mode.title()
    parts = [f"Permissions · {mode_label}"]
    if left_yolo and (revoked or remaining):
        if revoked:
            revoked_paths = ", ".join(str(grant.path) for grant in revoked)
            parts.append(
                f"revoked {len(revoked)} auto-grant{'s' if len(revoked) != 1 else ''}: {revoked_paths}"
            )
        else:
            parts.append("revoked 0 auto-grants")
        if remaining:
            rem_text = ", ".join(format_workspace_grant_summary(grant) for grant in remaining)
            parts.append(f"remaining grants ({len(remaining)}): {rem_text}")
        else:
            parts.append("remaining grants: none")
    else:
        if cleared_session_allows:
            parts.append("cleared session tool approvals")
        if remaining and mode != "yolo":
            rem_text = ", ".join(format_workspace_grant_summary(grant) for grant in remaining)
            parts.append(f"remaining grants ({len(remaining)}): {rem_text}")
    return " · ".join(parts)


def apply_permission_mode_change(ctx: TuiSessionContext, mode: str) -> None:
    """Apply an approval mode transition and enforce session grant/approval policies."""
    if mode not in APPROVAL_MODES:
        raise ValueError(f"Unsupported approval mode: {mode!r}")
    previous_mode = ctx.approval_mode
    ctx.permission_selection = ctx.approval_mode = mode
    if mode == "yolo":
        ctx.approval_controller.approve_tool_requests()
    left_yolo = previous_mode == "yolo" and mode != "yolo"
    revoked = (
        ctx.mcp_bridge.clear_workspace_grants(auto_only=True)
        if left_yolo and ctx.mcp_bridge is not None
        else ()
    )
    cleared_session_allows = False
    if mode == "strict":
        cleared_session_allows = bool(ctx.approval_controller.session_allowed_scopes)
        ctx.approval_controller.clear_session_allows()
    remaining = ctx.mcp_bridge.list_workspace_grants() if ctx.mcp_bridge is not None else ()
    if ctx.refresh_permissions_fn is not None and ctx.permissions_visible:
        ctx.refresh_permissions_fn()
    ctx.append(
        "Operator",
        _format_mode_switch_notice(
            mode,
            left_yolo=left_yolo,
            revoked=revoked,
            remaining=remaining,
            cleared_session_allows=cleared_session_allows,
        ),
    )
    ctx.request_repaint()


def format_permissions_grants_notice(ctx: TuiSessionContext) -> str:
    """Format active approval mode and session folder grants for `/permissions grants`."""
    mode_label = ctx.approval_mode.upper() if ctx.approval_mode == "yolo" else ctx.approval_mode.title()
    grants = ctx.mcp_bridge.list_workspace_grants() if ctx.mcp_bridge is not None else ()
    if not grants:
        return f"Permissions · {mode_label} · session folder grants: none"
    rows = "\n".join(f"  {format_workspace_grant_line(grant)}" for grant in grants)
    return (
        f"Permissions · {mode_label} · {len(grants)} session folder "
        f"grant{'s' if len(grants) != 1 else ''}:\n{rows}"
    )


def revoke_permission_grant(ctx: TuiSessionContext, raw_target: str) -> None:
    """Revoke one folder grant or all active session folder grants."""
    target = raw_target.strip()
    if len(target) >= 2 and target[0] == target[-1] and target[0] in {"'", '"'}:
        target = target[1:-1].strip()
    if not target:
        ctx.append("Operator", "usage: /permissions revoke <path|all>")
        return
    if ctx.mcp_bridge is None:
        ctx.append("Operator", "Permissions · workspace grants unavailable")
        return
    if target.lower() == "all":
        revoked = ctx.mcp_bridge.clear_workspace_grants(auto_only=False)
        if not revoked:
            ctx.append("Operator", "Permissions · no active session folder grants to revoke")
        else:
            revoked_paths = ", ".join(str(grant.path) for grant in revoked)
            ctx.append(
                "Operator",
                f"Permissions · revoked all folder grants ({len(revoked)}): {revoked_paths}",
            )
    else:
        before = {grant.path for grant in ctx.mcp_bridge.list_workspace_grants()}
        try:
            removed = ctx.mcp_bridge.revoke_workspace_grant(target)
        except ValueError as error:
            ctx.append("Operator", str(error))
            return
        if not removed:
            ctx.append("Operator", f"Permissions · no active folder grant for {target}")
        else:
            after = {grant.path for grant in ctx.mcp_bridge.list_workspace_grants()}
            removed_paths = sorted(str(path) for path in before - after)
            label = ", ".join(removed_paths) if removed_paths else target
            ctx.append("Operator", f"Permissions · revoked folder grant: {label}")
    if ctx.refresh_permissions_fn is not None and ctx.permissions_visible:
        ctx.refresh_permissions_fn()
    ctx.request_repaint()


def build_pi_modals(ctx: TuiSessionContext) -> PiModalWidgets:
    """Build Pi modal dialogs and register their keybindings and context callbacks."""
    keys = ctx.keys
    permissions_picker = RadioList(
        [("manual", "Manual"), ("strict", "Strict"), ("yolo", "YOLO")],
        default=ctx.approval_mode,
    )
    grants_checkbox_ref: list[CheckboxList[str] | None] = [None]
    permissions_dialog_ref: list[Any] = [Window(height=0)]

    def _close_permissions() -> None:
        ctx.permissions_visible = False
        if ctx.app is not None:
            ctx.app.layout.focus(ctx.entry)
        if ctx.approval_controller.is_open and ctx.approval_popup is not None:
            ctx.approval_popup.refocus()
        ctx.request_repaint()

    def _select_permission(mode: str) -> None:
        _close_permissions()
        apply_permission_mode_change(ctx, mode)

    def _revoke_selected_grants() -> None:
        picker = grants_checkbox_ref[0]
        selected = list(picker.current_values) if picker is not None else []
        if not selected:
            _rebuild_permissions_dialog(feedback="Select at least one grant to revoke")
            ctx.request_repaint()
            return
        revoked_paths: list[str] = []
        if ctx.mcp_bridge is not None:
            for item in selected:
                if ctx.mcp_bridge.revoke_workspace_grant(item):
                    revoked_paths.append(item)
        if revoked_paths:
            ctx.append(
                "Operator",
                f"Permissions · revoked {len(revoked_paths)} folder "
                f"grant{'s' if len(revoked_paths) != 1 else ''}: {', '.join(revoked_paths)}",
            )
        _rebuild_permissions_dialog()
        if ctx.app is not None:
            ctx.app.layout.focus(grants_checkbox_ref[0] or permissions_picker)
        ctx.request_repaint()

    def _revoke_all_grants() -> None:
        if ctx.mcp_bridge is not None:
            revoked = ctx.mcp_bridge.clear_workspace_grants(auto_only=False)
            if revoked:
                ctx.append(
                    "Operator",
                    f"Permissions · revoked all folder grants ({len(revoked)}): "
                    f"{', '.join(str(grant.path) for grant in revoked)}",
                )
        _rebuild_permissions_dialog()
        if ctx.app is not None:
            ctx.app.layout.focus(permissions_picker)
        ctx.request_repaint()

    def _rebuild_permissions_dialog(*, feedback: str = "") -> None:
        grants = ctx.mcp_bridge.list_workspace_grants() if ctx.mcp_bridge is not None else ()
        body_items: list[Any] = [permissions_picker, Label("")]
        if grants:
            grants_picker = CheckboxList(
                [(str(grant.path), format_workspace_grant_line(grant)) for grant in grants],
                default_values=[],
            )
            grants_checkbox_ref[0] = grants_picker
            body_items.extend([Label(f"Session folder grants ({len(grants)}):"), grants_picker])
            buttons = [
                Button("Apply", handler=lambda: _select_permission(permissions_picker.current_value)),
                Button("Revoke selected", handler=_revoke_selected_grants, width=19),
                Button("Revoke all", handler=_revoke_all_grants, width=14),
                Button("Cancel", handler=_close_permissions),
            ]
        else:
            grants_checkbox_ref[0] = None
            body_items.append(Label("Session folder grants: none"))
            buttons = [
                Button("Apply", handler=lambda: _select_permission(permissions_picker.current_value)),
                Button("Cancel", handler=_close_permissions),
            ]
        if feedback:
            body_items.append(Label(feedback))
        dialog_keys = KeyBindings()

        @dialog_keys.add("escape", eager=True)
        def _dismiss_dialog(event: Any) -> None:
            del event
            _close_permissions()

        dialog = Dialog(
            title="Tool permissions",
            body=HSplit(body_items),
            buttons=buttons,
            with_background=True,
            modal=False,
        )
        permissions_dialog_ref[0] = HSplit([dialog], key_bindings=dialog_keys, modal=True)

    def _open_permissions() -> None:
        permissions_picker.current_value = ctx.approval_mode
        for idx, (mode_key, _) in enumerate(permissions_picker.values):
            if mode_key == ctx.approval_mode:
                permissions_picker._selected_index = idx
                break
        _rebuild_permissions_dialog()
        ctx.permissions_visible = True
        if ctx.app is not None:
            ctx.app.layout.focus(permissions_picker)
        ctx.request_repaint()

    _rebuild_permissions_dialog()
    ctx.open_permissions_fn = _open_permissions
    ctx.select_permission_fn = _select_permission
    ctx.refresh_permissions_fn = _rebuild_permissions_dialog

    permissions_condition = Condition(lambda: ctx.permissions_visible)
    model_picker_visible = Condition(lambda: ctx.model_picker_dialog is not None)

    @keys.add("f4", filter=~model_picker_visible)
    def _show_permissions(event: Any) -> None:
        del event
        _open_permissions()

    @keys.add("escape", filter=permissions_condition, eager=True)
    def _dismiss_permissions(event: Any) -> None:
        del event
        _close_permissions()

    permissions_dialog = ConditionalContainer(
        DynamicContainer(lambda: permissions_dialog_ref[0]),
        filter=permissions_condition,
    )

    async def _choose_agent_model() -> str | None:
        route = ctx.pi_agent.route
        current = route.model if route is not None else None
        entries = [
            (model, True)
            for model in dict.fromkeys([*([current] if current else []), *_codex_session.codex_operator_models()])
        ]
        default_choice = (
            current
            if current is not None and any(m == current for m, _ in entries)
            else (entries[0][0] if entries else "")
        )

        def _format_label(model: str, connected: bool) -> str:
            if route is not None and model == current:
                return f"{model}  (current)"
            if not connected:
                return f"{model}  (disconnected)"
            return model

        choice: asyncio.Future[str | None] = asyncio.get_running_loop().create_future()
        picker = RadioList(
            [(model, _format_label(model, connected)) for model, connected in entries],
            default=default_choice,
            select_on_focus=True,
            show_scrollbar=len(entries) > 12,
        )

        def finish(model: str | None) -> None:
            if not choice.done():
                choice.set_result(model)

        picker_keys = picker.control.get_key_bindings()
        assert picker_keys is not None

        @picker_keys.add("enter", eager=True)
        def choose(event: Any) -> None:
            del event
            finish(picker.current_value)

        dialog_keys = KeyBindings()

        @dialog_keys.add("escape", eager=True)
        def cancel(event: Any) -> None:
            del event
            finish(None)

        dialog = Dialog(
            title="Models",
            body=picker,
            buttons=[
                Button("Select", handler=lambda: finish(picker.current_value)),
                Button("Cancel", handler=lambda: finish(None)),
            ],
            with_background=True,
            modal=False,
        )
        ctx.model_picker_dialog = HSplit([dialog], key_bindings=dialog_keys, modal=True)
        ctx.app.layout.focus(picker)
        ctx.request_repaint()
        try:
            return await choice
        finally:
            ctx.model_picker_dialog = None
            ctx.app.layout.focus(ctx.entry)
            if ctx.approval_controller.is_open and ctx.approval_popup is not None:
                ctx.approval_popup.refocus()
            ctx.request_repaint()

    ctx.choose_agent_model_fn = _choose_agent_model

    empty_model_picker = Window(height=0)
    model_picker = ConditionalContainer(
        DynamicContainer(lambda: ctx.model_picker_dialog or empty_model_picker),
        filter=model_picker_visible,
    )

    run_controls_visible = Condition(lambda: ctx.run_controls_dialog is not None)

    def close_run_controls() -> None:
        ctx.run_controls_dialog = None
        ctx.app.layout.focus(ctx.entry)
        if ctx.approval_controller.is_open and ctx.approval_popup is not None:
            ctx.approval_popup.refocus()
        ctx.request_repaint()

    def mount_run_controls(dialog: Dialog, focus: Any, buttons: tuple[Button, ...]) -> None:
        dialog_keys = KeyBindings()
        mounted = HSplit([dialog], key_bindings=dialog_keys, modal=True)
        button_ring = [button.window for button in buttons]

        def move_focus(ring: list[Window], step: int, *, wrap: bool) -> None:
            layout = ctx.app.layout
            current = layout.current_window
            if current not in ring:
                layout.focus(ring[0])
                return
            index = ring.index(current) + step
            if wrap or 0 <= index < len(ring):
                layout.focus(ring[index % len(ring)])

        # Keys queued behind F7 (typeahead, a slow host) can arrive before the dialog is painted.
        # prompt_toolkit learns parent links and visible windows only when it paints, so those keys
        # would skip this modal's bindings (the app-level Tab then moves focus out of the dialog)
        # and Dialog's own Tab and arrows would step through the previous frame's windows. Link
        # the parents at mount (below) and step through the mounted dialog's own focus ring.
        def dialog_ring() -> list[Window]:
            return [
                window for window in walk(mounted, skip_hidden=True)
                if isinstance(window, Window) and window.content.is_focusable()
            ]

        on_button = Condition(lambda: ctx.app.layout.current_window in button_ring)

        @dialog_keys.add("escape", eager=True)
        def dismiss(event: Any) -> None:
            del event
            close_run_controls()

        @dialog_keys.add("tab", eager=True)
        def focus_next_control(event: Any) -> None:
            del event
            move_focus(dialog_ring(), 1, wrap=True)

        @dialog_keys.add("s-tab", eager=True)
        def focus_previous_control(event: Any) -> None:
            del event
            move_focus(dialog_ring(), -1, wrap=True)

        @dialog_keys.add("right", filter=on_button, eager=True)
        def focus_next_button(event: Any) -> None:
            del event
            move_focus(button_ring, 1, wrap=False)

        @dialog_keys.add("left", filter=on_button, eager=True)
        def focus_previous_button(event: Any) -> None:
            del event
            move_focus(button_ring, -1, wrap=False)

        ctx.run_controls_dialog = mounted
        ctx.app.layout.update_parents_relations()
        ctx.app.layout.focus(focus)
        ctx.request_repaint()

    async def send_run_controls(action: str, runs: tuple[RunSummary, ...]) -> None:
        commands = {"pause": PauseRunCmd(), "resume": ResumeRunCmd(), "cancel": CancelRunCmd()}

        def send_one(run: RunSummary) -> str:
            source = ctx.controller.fleet_directory.open_source(run)
            try:
                if isinstance(source, SynthV1RunSource):
                    return execute_lifecycle_command(commands[action], source).detail
                receipt = source.send_command(f"/{action}")
                return f"{run.run_id} · {receipt.status}" + (
                    f" · {receipt.reason}" if receipt.reason else ""
                )
            finally:
                source.close()

        for run in runs:
            try:
                detail = await asyncio.to_thread(send_one, run)
            except (ValueError, HillclimbError, OSError, TimeoutError) as error:
                detail = f"{action.capitalize()} {run.run_id} · {error}"
            ctx.append("Server", detail)
            ctx.snapshot_dirty.set()
            ctx.preview_wake.set()
            ctx.request_repaint()

    @keys.add(
        "f7",
        filter=~model_picker_visible & ~permissions_condition & ~run_controls_visible,
    )
    def open_run_controls(event: Any) -> None:
        if ctx.approval_controller.is_open:
            return
        fleet = ctx.preview_fleet if ctx.preview_fleet is not None else ctx.controller.fleet
        obs = ctx.controller.observation
        selected_key = obs.summary.qualified_run_id if obs is not None else None
        candidates = {run.qualified_run_id: run for run in fleet.runs}
        if obs is not None and selected_key is not None:
            candidates[selected_key] = obs.summary
        for key, preview in ctx.preview_observations.items():
            if key in candidates and key != selected_key:
                candidates[key] = preview.summary
        candidates = {
            key: run
            for key, run in candidates.items()
            if run.controls_enabled and not run.state.is_terminal
        }
        if not candidates:
            ctx.append("Operator", "No active runs with controls enabled")
            ctx.request_repaint()
            return
        picker = CheckboxList(
            [
                (key, f"{run.state.value.upper():<10} {run.run_reference}  {run.label}")
                for key, run in candidates.items()
            ],
            default_values=[selected_key] if selected_key in candidates else [],
        )
        feedback = Label("")

        def submit_run_controls(action: str) -> None:
            runs = tuple(candidates[key] for key in picker.current_values)
            if not runs:
                feedback.text = "Select at least one run"
                ctx.request_repaint()
                return

            def submit_selected() -> None:
                close_run_controls()
                ctx.track(event.app.create_background_task(send_run_controls(action, runs)))

            if action != "cancel":
                submit_selected()
                return

            def back_to_runs() -> None:
                mount_run_controls(dialog, picker, control_buttons)

            confirm_buttons = (
                Button("Back", handler=back_to_runs),
                Button("Confirm cancel", handler=submit_selected),
            )
            confirm = Dialog(
                title=f"Cancel {len(runs)} run{'s' if len(runs) != 1 else ''}?",
                body=Label("\n".join(run.run_reference for run in runs)),
                buttons=list(confirm_buttons),
                with_background=True,
                modal=False,
            )
            mount_run_controls(confirm, confirm_buttons[0], confirm_buttons)

        control_buttons = (
            Button("Pause", handler=lambda: submit_run_controls("pause")),
            Button("Resume", handler=lambda: submit_run_controls("resume")),
            Button("Cancel runs", handler=lambda: submit_run_controls("cancel")),
            Button("Close", handler=close_run_controls),
        )
        dialog = Dialog(
            title="Run controls",
            body=HSplit([picker, feedback]),
            buttons=list(control_buttons),
            with_background=True,
            modal=False,
        )
        mount_run_controls(dialog, picker, control_buttons)

    run_controls = ConditionalContainer(
        DynamicContainer(lambda: ctx.run_controls_dialog or empty_model_picker),
        filter=run_controls_visible,
    )

    approval_popup = build_approval_popup(
        ctx.approval_controller,
        keys=keys,
        get_app=lambda: ctx.app,
        fallback_focus=ctx.entry,
        schedule_ui=ctx.schedule_ui,
        request_repaint=ctx.request_repaint,
        suspended=lambda: (
            ctx.permissions_visible
            or ctx.model_picker_dialog is not None
            or ctx.run_controls_dialog is not None
        ),
    )
    ctx.approval_popup = approval_popup

    return PiModalWidgets(
        permissions_dialog=permissions_dialog,
        model_picker=model_picker,
        run_controls=run_controls,
        approval_popup=approval_popup,
    )
