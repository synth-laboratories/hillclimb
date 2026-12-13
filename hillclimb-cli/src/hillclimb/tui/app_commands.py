"""Operator slash-command dispatch for the Hillclimb TUI."""

from __future__ import annotations

import asyncio
from dataclasses import replace
import time

from ..cli import _compose
from ..client import HillclimbError
from ..tui_sources import (
    LocalUdsRunSource,
    require_source_capability,
    source_run_reference,
)
from ..tui_synth_v1 import SynthV1FleetDirectory, SynthV1RunSource
from .app_operator_streams import open_preferred_stream_panel, reload_temper_panel
from . import codex_session as _codex_session
from .app_agent_turn import (
    force_queued_message as _force_queued_message_impl,
    handle_pi_agent_turn,
    make_compaction_callback,
    run_and_drain_queue as _run_and_drain_queue_impl,
)
from .app_context import TuiSessionContext
from .app_hooks import (
    list_cloud_backends_hook,
    set_cloud_backend_hook,
    switch_to_run_id,
)
from .app_modals import (
    apply_permission_mode_change,
    format_permissions_grants_notice,
    revoke_permission_grant,
)
from .app_slash_handlers import (
    handle_boxes_slash,
    handle_launch_cmd,
    handle_layout_slash,
    handle_providers_slash,
)
from .app_status import ComposerMessage
from .commands import (
    CancelRunCmd,
    CiteEvidenceCmd,
    CloudBackendCmd,
    CompactAgentCmd,
    ContextAgentCmd,
    DevModeCmd,
    ExportDashboardCmd,
    LaunchCmd,
    LoginCmd,
    OpenEvidenceCmd,
    OpenRunCmd,
    PauseRunCmd,
    ResetAgentCmd,
    ResumeRunCmd,
    ShowMcpCmd,
    SteerRunCmd,
    SwitchModelCmd,
    ToggleDashboardCmd,
    VersionCmd,
    execute_lifecycle_command,
    parse_operator_command,
)
from .evidence import parse_evidence_reference
from .image_attachments import ImageAttachment
from .mcp_tools_extended import format_algorithms_table, list_algorithms_catalog
from .pi_mode import export_live_html_dashboard
from .session_store import list_sessions, sessions_dir
from .workspace_tools import APPROVAL_MODES

__all__ = [
    "force_queued_message",
    "make_compaction_callback",
    "respond",
    "run_and_drain_queue",
]


async def respond(
    ctx: TuiSessionContext,
    line: str,
    *,
    images: tuple[ImageAttachment, ...] = (),
) -> None:
    """Parse and execute one operator slash command or conversational message."""
    try:
        parsed_cmd = parse_operator_command(line)
    except ValueError as error:
        ctx.append("Operator", str(error))
        return

    if isinstance(parsed_cmd, OpenRunCmd):
        try:
            result = await asyncio.to_thread(switch_to_run_id, ctx, parsed_cmd.run_reference)
            ctx.append("Server", f"Opened {result['run_id']} · {result['state']}")
            ctx.request_repaint()
        except (ValueError, HillclimbError, OSError) as error:
            ctx.append("Operator", str(error))
        return

    if isinstance(parsed_cmd, OpenEvidenceCmd):
        try:
            default_run = (
                source_run_reference(ctx.active_source)
                if ctx.active_source is not None
                else (
                    ctx.controller.observation.summary.run_reference
                    if ctx.controller.observation is not None
                    else None
                )
            )
            target = parse_evidence_reference(parsed_cmd.raw_args, default_run_id=default_run)
            result = await asyncio.to_thread(
                ctx.mcp_bridge.call_tool, "open_evidence", target.to_tool_args()
            )
            location = "Rex split" if result.get("presentation") == "rex" else "embedded panel"
            action = "Reused" if result.get("reused") else "Opened"
            citation = str(result.get("citation") or "")
            ctx.append("Operator", f"{action} evidence for {result['run_id']} in {location}.")
            if citation:
                ctx.append("Evidence", f"{citation}  (use /cite to draft in composer)")
            ctx.request_repaint()
        except (ValueError, HillclimbError, OSError) as error:
            ctx.append("Operator", str(error))
        return

    if isinstance(parsed_cmd, CiteEvidenceCmd):
        if not ctx.last_evidence_citation:
            ctx.append("Operator", "No evidence opened yet. Use /evidence worker=<id> cursor=<n> first.")
            return
        draft = (
            f"{ctx.last_evidence_citation} {parsed_cmd.draft}".strip()
            if parsed_cmd.draft
            else ctx.last_evidence_citation
        )
        ctx.entry.text = draft
        ctx.entry.buffer.cursor_position = len(draft)
        if ctx.app is not None:
            ctx.focus_composer(ctx.app.layout)
        ctx.request_repaint()
        return

    permission_parts = line.lower().split(maxsplit=1)
    if ctx.pi_autoresearch and permission_parts and permission_parts[0] == "/panel":
        if len(permission_parts) == 1:
            ctx.append(
                "Operator",
                "usage: /panel <preview|events|workers|objectives|overview|outputs|log_tree|runs|fleet|boxes|cards|reload>",
            )
            return
        if permission_parts[1].startswith("stream "):
            panel_id = line.split(maxsplit=2)[2].strip()
            try:
                result = await asyncio.to_thread(open_preferred_stream_panel, ctx, panel_id)
                if result["surface"] == "rex":
                    action = "Reused" if result.get("reused") else "Opened"
                    ctx.append("Operator", f"{action} {result['panel_id']} in a Rex split.")
            except (ValueError, OSError, HillclimbError) as error:
                ctx.append("Operator", str(error))
            return
        if permission_parts[1] == "reload":
            try:
                result = reload_temper_panel(ctx)
            except ValueError as error:
                ctx.append("Operator", str(error))
            else:
                ctx.append("Operator", f"Reloaded Temper Fleet ({len(result['columns'])} columns available).")
            return
        try:
            panel = permission_parts[1]
            result = await asyncio.to_thread(
                ctx.mcp_bridge.call_tool, "open_panel", {"panel": panel}
            )
            location = "Rex split" if result["presentation"] == "rex" else "embedded panel"
            action = "Reused" if result.get("reused") else "Opened"
            ctx.append("Operator", f"{action} {panel} in {location}.")
        except (ValueError, OSError) as error:
            ctx.append("Operator", str(error))
        return
    if ctx.pi_autoresearch and permission_parts and permission_parts[0] == "/layout":
        sub_tokens = permission_parts[1].split() if len(permission_parts) > 1 else []
        handle_layout_slash(ctx, sub_tokens)
        return
    raw_parts = line.strip().split(maxsplit=1)
    raw_verb = raw_parts[0].lower() if raw_parts else ""
    if ctx.pi_autoresearch and raw_verb in {"/permissions", "/yolo"}:
        raw_arg = raw_parts[1].strip() if len(raw_parts) > 1 else ""
        if raw_verb == "/yolo":
            if raw_arg:
                ctx.append("Operator", "usage: /yolo")
                return
            raw_arg = "yolo"
        if not raw_arg:
            if ctx.open_permissions_fn is not None:
                ctx.open_permissions_fn()
            return
        sub_parts = raw_arg.split(maxsplit=1)
        sub_verb = sub_parts[0].lower()
        sub_rest = sub_parts[1].strip() if len(sub_parts) > 1 else ""
        if sub_verb in APPROVAL_MODES and not sub_rest:
            if ctx.select_permission_fn is not None:
                ctx.select_permission_fn(sub_verb)
            else:
                apply_permission_mode_change(ctx, sub_verb)
        elif sub_verb in {"grants", "list"} and not sub_rest:
            ctx.append("Operator", format_permissions_grants_notice(ctx))
            ctx.request_repaint()
        elif sub_verb == "revoke":
            revoke_permission_grant(ctx, sub_rest)
        else:
            ctx.append("Operator", "usage: /permissions [manual|strict|yolo|grants|list|revoke <path|all>]")
        return

    lowered = line.strip().lower()
    if lowered.startswith(("/providers", "/provider")):
        await handle_providers_slash(ctx, line)
        return
    if lowered.startswith("/effort"):
        _, _, arg = line.strip().partition(" ")
        level = arg.strip().lower()
        if not level:
            ctx.append(
                "Operator",
                f"effort: {ctx.pi_agent.reasoning_effort}  (low | medium | high | xhigh | max)",
            )
            return
        try:
            updated = ctx.pi_agent.set_effort(level)
            ctx.append("Operator", f"reasoning effort -> {updated} ({ctx.pi_agent.model_label})")
            ctx.request_repaint()
        except ValueError as error:
            ctx.append("Operator", str(error))
        return
    if lowered.startswith(("/sessions", "/session")):
        s_dir = sessions_dir()
        items = list_sessions(limit=12)
        rows_sess = [f"folder: {s_dir}"]
        for s in items:
            mark = "★" if s.session_id == ctx.session_id else "•"
            mod = s.model or "default"
            rows_sess.append(f"{mark} {s.session_id}  {s.updated_at[:19]}  {mod:<26}  {s.title[:48]}")
        ctx.append("Sessions", "\n" + "\n".join(rows_sess))
        ctx.request_repaint()
        return
    if lowered.startswith(("/algorithms", "/algorithm", "/algos")):
        _, _, raw_arg = line.strip().partition(" ")
        cloud_ep = getattr(ctx.fleet_dir, "_cloud", None) if ctx.fleet_dir is not None else None
        catalog = await asyncio.to_thread(list_algorithms_catalog, cloud_endpoint=cloud_ep)
        ctx.append("Algorithms", "\n" + format_algorithms_table(catalog, filter_text=raw_arg.strip()))
        ctx.request_repaint()
        return
    if lowered.startswith("/skills"):
        _, _, raw_arg = line.strip().partition(" ")
        parts = raw_arg.strip().split(maxsplit=1)
        sub = parts[0].lower() if parts else ""
        rest = parts[1].strip() if len(parts) > 1 else ""
        try:
            if sub == "read" and rest:
                res = await asyncio.to_thread(
                    ctx.mcp_bridge.call_tool, "read_skill", {"skill_id": rest}
                )
                preview = "\n".join(str(res.get("content", "")).splitlines()[:35])
                ctx.append("Skills", f"{res['skill_id']} ({res['path']}):\n{preview}")
            elif sub in {"pin", "unpin"} and rest:
                res = await asyncio.to_thread(
                    ctx.mcp_bridge.call_tool, "attach_skill", {"skill_id": rest, "action": sub}
                )
                ctx.append(
                    "Skills", f"{sub}ned {res['skill_id']} (pinned={len(res['pinned_skills'])})"
                )
            else:
                res = await asyncio.to_thread(
                    ctx.mcp_bridge.call_tool,
                    "list_skills",
                    {"query": raw_arg.strip()} if raw_arg.strip() else {},
                )
                rows_s = [
                    f"{'★' if s['pinned'] else '●'} {s['skill_id']:<22} [{s['source']}]  {s['description'][:64]}"
                    for s in res.get("skills", [])
                ]
                ctx.append("Skills", "\n" + ("\n".join(rows_s) if rows_s else "none matching"))
        except (ValueError, OSError, HillclimbError) as error:
            ctx.append("Operator", str(error))
        return
    if lowered.startswith("/boxes"):
        await handle_boxes_slash(ctx, line)
        return
    if isinstance(parsed_cmd, SwitchModelCmd):
        model = parsed_cmd.model
        try:
            if model is None and ctx.pi_autoresearch and ctx.choose_agent_model_fn is not None:
                model = await ctx.choose_agent_model_fn()
                if model is None or (
                    ctx.pi_agent.route is not None and model == ctx.pi_agent.route.model
                ):
                    return
            if model is None:
                available = ", ".join(_codex_session.codex_operator_models()) or "none"
                ctx.append(
                    "Operator", f"model: {ctx.pi_agent.model_label}  |  available: {available}"
                )
                return
            new_route = ctx.pi_agent.set_model(model)
            ctx.append("Operator", f"switched model -> {new_route.display_label}")
            ctx.request_repaint()
        except HillclimbError as error:
            ctx.append("Operator", str(error))
        return
    if isinstance(parsed_cmd, ShowMcpCmd):
        names = ", ".join(t["name"] for t in ctx.mcp_bridge.mcp_tools_list())
        ctx.append("MCP", f"{len(ctx.mcp_bridge.mcp_tools_list())} tools: {names}")
        return
    if isinstance(parsed_cmd, ContextAgentCmd):
        ctx.append("Operator", ctx.pi_agent.context_report(expanded=parsed_cmd.expanded))
        return
    if isinstance(parsed_cmd, VersionCmd):
        ctx.append("Hillclimb", f"Hillclimb {ctx.client_version}")
        return
    if isinstance(parsed_cmd, CompactAgentCmd):
        ctx.last_provider_error = None
        ctx.pi_busy_started_at = time.monotonic()
        ctx.pi_busy_label = "Compacting"
        ctx.compaction_started_at = ctx.pi_busy_started_at
        ctx.compaction_info = {"reason": "manual"}
        done_event_seen = False

        def _mark_done() -> None:
            nonlocal done_event_seen
            done_event_seen = True

        ctx.sync_osc_status()
        ctx.request_repaint()
        try:
            compacted = await asyncio.to_thread(
                ctx.pi_agent.compact,
                on_compaction=make_compaction_callback(
                    ctx,
                    resume_label=None,
                    on_done_seen=_mark_done,
                ),
                reason="manual",
            )
            if not compacted:
                ctx.append("Operator", "no conversation to compact")
            elif not done_event_seen:
                ctx.append("Operator", "Context compacted")
        except (ValueError, HillclimbError, OSError, TimeoutError) as error:
            ctx.last_provider_error = str(error)
            ctx.append("Operator", f"compaction failed: {error}")
        finally:
            ctx.compaction_started_at = None
            ctx.compaction_info = {}
            ctx.pi_busy_started_at = None
            ctx.pi_busy_phase = "idle"
            ctx.pi_busy_detail = {}
            ctx.pi_stream_chars = 0
            ctx.pi_busy_label = "Ready"
            ctx.sync_osc_status()
            ctx.request_repaint()
        return
    if isinstance(parsed_cmd, ResetAgentCmd):
        ctx.pi_agent.reset()
        ctx.append("Operator", "session history cleared")
        return
    if isinstance(parsed_cmd, ToggleDashboardCmd):
        ctx.pi_expanded = not ctx.pi_expanded
        ctx.append("Operator", "dashboard expanded" if ctx.pi_expanded else "dashboard collapsed")
        ctx.request_repaint()
        return
    if isinstance(parsed_cmd, ExportDashboardCmd):
        if ctx.controller.observation is None:
            ctx.append("Operator", "no active run to export")
            return
        try:
            out_path = await asyncio.to_thread(
                export_live_html_dashboard, ctx.controller.observation
            )
            ctx.append("Server", f"exported dashboard -> {out_path}")
        except OSError as error:
            ctx.append("Operator", f"export failed: {error}")
        return
    if isinstance(parsed_cmd, LoginCmd):
        from .. import provider_auth, synth_auth

        ctx.append("Server", "starting Synth sign-in...")
        try:
            res = await asyncio.to_thread(
                synth_auth.login_synth,
                device=parsed_cmd.device,
                notify=lambda msg: ctx.append("Server", msg),
            )
            cred = provider_auth.resolve_key("SYNTH_API_KEY")
            if cred is not None and isinstance(ctx.fleet_dir, SynthV1FleetDirectory):
                if ctx.fleet_dir._cloud is not None:
                    ctx.fleet_dir._cloud = replace(ctx.fleet_dir._cloud, auth_token=cred.key)
                await asyncio.to_thread(ctx.controller.refresh_fleet)
                ctx.render_sidebar_now()
                ctx.snapshot_dirty.set()
            verified = "verified" if res.verified_shoal else "saved"
            ctx.append("Server", f"Synth sign-in complete ({verified}: {res.credential_path})")
        except (synth_auth.SynthAuthError, ValueError, OSError) as error:
            ctx.append("Operator", str(error))
        return
    if isinstance(parsed_cmd, DevModeCmd):
        if parsed_cmd.action == "on":
            ctx.dev_mode_enabled = True
            ctx.mcp_bridge.set_dev_mode(True)
            cloud_ep = ctx.current_cloud_endpoint()
            label = ctx.active_cloud_backend_name or "unconfigured"
            url_part = f" ({cloud_ep.url})" if cloud_ep is not None else ""
            ctx.append("Dev", f"dev mode enabled · cloud backend: {label}{url_part}")
            ctx.request_repaint()
        elif parsed_cmd.action == "off":
            ctx.dev_mode_enabled = False
            ctx.mcp_bridge.set_dev_mode(False)
            ctx.append("Dev", "dev mode disabled")
            ctx.request_repaint()
        else:
            cloud_ep = ctx.current_cloud_endpoint()
            state_label = "on" if ctx.dev_mode_enabled else "off"
            backend_label = ctx.active_cloud_backend_name or "unconfigured"
            url_part = f" ({cloud_ep.url})" if cloud_ep is not None else ""
            ctx.append(
                "Dev", f"dev mode: {state_label} · cloud backend: {backend_label}{url_part}"
            )
        return
    if isinstance(parsed_cmd, CloudBackendCmd):
        try:
            if parsed_cmd.target is None:
                res = await asyncio.to_thread(list_cloud_backends_hook, ctx, {})
                rows_out: list[str] = []
                for item in res.get("backends", []):
                    mark = "★" if item.get("active") else "●"
                    phase = item.get("slot_phase")
                    phase_str = f"  [{phase}]" if phase else ""
                    cred_str = "key=ok" if item.get("has_credentials") else "key=missing"
                    rows_out.append(
                        f"{mark} {item['name']:<10} {item['url']:<46} {cred_str}{phase_str}"
                    )
                if res.get("discovery_error"):
                    rows_out.append(f"slot discovery: {res['discovery_error']}")
                ctx.append("Backends", "\n" + ("\n".join(rows_out) if rows_out else "none"))
            else:
                res = await asyncio.to_thread(
                    set_cloud_backend_hook,
                    ctx,
                    {
                        "backend": parsed_cmd.target,
                        **(
                            {"auth_token_env": parsed_cmd.auth_token_env}
                            if parsed_cmd.auth_token_env
                            else {}
                        ),
                    },
                )
                auth_label = res.get("cloud_auth") or "unknown"
                status_label = res.get("cloud_status") or "unknown"
                ctx.append(
                    "Dev",
                    f"cloud backend -> {res['backend']} ({res['url']}) · {status_label} · auth={auth_label}",
                )
            ctx.request_repaint()
        except (ValueError, HillclimbError, OSError) as error:
            ctx.append("Operator", str(error))
        return
    if isinstance(parsed_cmd, LaunchCmd):
        await handle_launch_cmd(ctx, parsed_cmd)
        return
    if not line.startswith("/"):
        if ctx.pi_agent.route is not None or ctx.pi_autoresearch:
            await handle_pi_agent_turn(ctx, line, images)
            return
    if ctx.active_source is None:
        ctx.append("Operator", "no active run")
        return
    if isinstance(parsed_cmd, (PauseRunCmd, ResumeRunCmd, CancelRunCmd, SteerRunCmd)) and isinstance(
        ctx.active_source, SynthV1RunSource
    ):
        try:
            receipt = await asyncio.to_thread(
                execute_lifecycle_command, parsed_cmd, ctx.active_source
            )
            op_suffix = f"  [{receipt.operation_id}]" if receipt.operation_id else ""
            ctx.append("Server", f"{receipt.detail}{op_suffix}")
            ctx.snapshot_dirty.set()
        except (ValueError, HillclimbError, OSError, TimeoutError) as error:
            ctx.append("Operator", str(error))
        return
    try:
        require_source_capability(ctx.active_source, "controls")
        if line.startswith("/"):
            edited = ctx.board_ref.edit(line) if ctx.board_ref is not None else None
            if edited is not None:
                ctx.append("Operator", edited)
            elif isinstance(ctx.active_source, LocalUdsRunSource):
                text = await asyncio.to_thread(_compose, ctx.active_source.client, line)
                ctx.append("Operator", text)
            else:
                receipt = await asyncio.to_thread(ctx.active_source.send_command, line)
                ctx.append("Operator", f"{receipt.command}  {receipt.status}")
        elif isinstance(ctx.active_source, SynthV1RunSource):
            receipt = await asyncio.to_thread(ctx.active_source.send_command, line)
            detail = f"  {receipt.reason}" if receipt.reason else ""
            ctx.append("Server", f"{receipt.command}  {receipt.status}{detail}")
        elif ctx.operator is not None:
            text = await ctx.operator.chat(line)
            ctx.append("Operator", text)
        else:
            ctx.append("Operator", "read-only snapshot")
        ctx.snapshot_dirty.set()
    except (ValueError, HillclimbError, OSError, TimeoutError) as error:
        if ctx.operator is not None:
            await ctx.operator.close()
        ctx.append("Operator", str(error))


async def run_and_drain_queue(ctx: TuiSessionContext, first: str | ComposerMessage) -> None:
    await _run_and_drain_queue_impl(ctx, first, respond_fn=respond)


def force_queued_message(
    ctx: TuiSessionContext, immediate: str | ComposerMessage | None = None
) -> bool:
    return _force_queued_message_impl(ctx, immediate, respond_fn=respond)
