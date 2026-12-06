"""Specialized slash-command handlers (`/layout`, `/providers`, `/boxes`, `/launch`) for the TUI."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import Any

from ..client import HillclimbError
from ..tui_synth_v1 import SynthV1FleetDirectory, parse_launch_command
from .app_context import TuiSessionContext
from .app_panels import (
    get_layout,
    manage_layout_preset,
    open_panel_by_name,
    set_layout,
)
from .commands import LaunchCmd
from .providers import get_provider, get_synth_config_path, list_provider_statuses

__all__ = [
    "handle_boxes_slash",
    "handle_launch_cmd",
    "handle_layout_slash",
    "handle_providers_slash",
]


def handle_layout_slash(ctx: TuiSessionContext, sub_tokens: list[str]) -> None:
    """Handle `/layout ...` operator slash commands."""
    try:
        if not sub_tokens:
            cur = get_layout(ctx)
            ctx.append(
                "Operator",
                f"Layout preset={cur.get('preset') or 'custom'} rev={cur.get('revision', 0)} "
                f"preview={cur.get('preview_active', False)} can_undo={cur.get('can_undo', False)} "
                f"presets={', '.join(cur.get('presets', ()))}",
            )
        elif sub_tokens[0] == "undo":
            res = manage_layout_preset(ctx, {"action": "undo"})
            ctx.append(
                "Operator",
                "Undid layout change." if res.get("undone") else "Nothing to undo.",
            )
        elif sub_tokens[0] == "commit":
            res = manage_layout_preset(ctx, {"action": "commit_preview"})
            ctx.append(
                "Operator",
                f"Committed layout preview (rev={res.get('revision', 0)})."
                if res.get("committed")
                else "No active layout preview to commit.",
            )
        elif sub_tokens[0] == "reset":
            set_layout(ctx, {"reset": True})
            ctx.append("Operator", "Reset layout to balanced.")
        elif sub_tokens[0] == "save" and len(sub_tokens) >= 2:
            res = manage_layout_preset(
                ctx,
                {
                    "action": "save",
                    "name": sub_tokens[1],
                    "description": " ".join(sub_tokens[2:]),
                },
            )
            ctx.append("Operator", f"Saved layout preset {res['name']!r}.")
        elif sub_tokens[0] == "delete" and len(sub_tokens) == 2:
            res = manage_layout_preset(ctx, {"action": "delete", "name": sub_tokens[1]})
            ctx.append(
                "Operator",
                f"Deleted layout preset {sub_tokens[1]!r}."
                if res.get("deleted")
                else f"Preset {sub_tokens[1]!r} not found.",
            )
        elif sub_tokens[0] in {"apply", "preview"} and len(sub_tokens) == 2:
            set_layout(ctx, {"preset": sub_tokens[1], "preview": sub_tokens[0] == "preview"})
            verb_word = "Previewing" if sub_tokens[0] == "preview" else "Applied"
            ctx.append("Operator", f"{verb_word} layout preset {sub_tokens[1]!r}.")
        else:
            ctx.append(
                "Operator",
                "usage: /layout [apply <preset>|preview <preset>|commit|undo|save <name>|delete <name>|reset]",
            )
    except (ValueError, OSError) as error:
        ctx.append("Operator", str(error))


async def handle_providers_slash(ctx: TuiSessionContext, line: str) -> None:
    """Handle `/providers ...` inspection, switching, and API-key credential storage."""
    _, _, arg = line.strip().partition(" ")
    parts = arg.strip().split(None, 2)
    active_p = ctx.pi_agent.route.provider if ctx.pi_agent.route is not None else None
    statuses = await asyncio.to_thread(
        list_provider_statuses,
        active_provider=active_p,
        include_limits=not bool(parts),
    )
    if parts and parts[0].lower() == "auth":
        if len(parts) < 3:
            ctx.append(
                "Operator",
                "usage: /providers auth <synth|morph|reflection|codex> <api_key>  (or /login for Synth OAuth)",
            )
            return
        prov_name, raw_key = parts[1].strip().lower(), parts[2].strip()
        try:
            adapter = get_provider(prov_name)
            auth_st = adapter.save_credential(raw_key)
            ctx.append("Providers", f"● {auth_st.provider} {auth_st.status} ({auth_st.auth_method})")
            ctx.request_repaint()
        except (ValueError, HillclimbError, OSError) as error:
            ctx.append("Providers", str(error))
        return
    target_prov = parts[0].lower() if parts else ""
    if target_prov:
        match = next((s for s in statuses if s["provider"] == target_prov), None)
        if match is None:
            ctx.append(
                "Operator",
                f"unknown provider {target_prov!r} (synth | morph | reflection | codex)",
            )
            return
        try:
            new_route = ctx.pi_agent.set_model(str(match["default_model"]))
            ctx.append(
                "Operator",
                f"switched provider -> {ctx.pi_agent.model_label} ({new_route.wire_model})",
            )
            ctx.request_repaint()
        except HillclimbError as error:
            ctx.append("Operator", str(error))
        return
    rows_out: list[str] = []
    for s in statuses:
        dot = "●" if s["connected"] else "○"
        lim = s.get("limits") if isinstance(s.get("limits"), Mapping) else None
        lim_summary = str(lim.get("summary") or "").strip() if lim else ""
        lim_part = (
            f"  |  {lim_summary}"
            if (s["connected"] and lim_summary and lim_summary != "—")
            else ""
        )
        tag = (
            "  (active)"
            if s["active"]
            else ("" if s["connected"] else f"  (set {s['auth_hint']})")
        )
        rows_out.append(
            f"{dot} {s['provider']:<11} {s['status']:<12} {s['default_model']:<25} · {s['default_effort']:<6}{lim_part}{tag}"
        )
    rows_out.append(f"config: {get_synth_config_path()}")
    ctx.append("Providers", "\n" + "\n".join(rows_out))


async def handle_boxes_slash(ctx: TuiSessionContext, line: str) -> None:
    """Handle `/boxes [templates|add|clear|pause|resume|reset|delete|list]` slash commands."""
    _, _, raw_arg = line.strip().partition(" ")
    parts = raw_arg.strip().split(maxsplit=1)
    sub = parts[0].lower() if parts else ""
    target_id = parts[1].strip() if len(parts) > 1 else ""

    async def _call_box_tool(tool_name: str, tool_args: Mapping[str, Any]) -> dict[str, Any]:
        ctx.operator_slash_depth += 1
        try:
            return await asyncio.to_thread(ctx.mcp_bridge.call_tool, tool_name, tool_args)
        finally:
            ctx.operator_slash_depth -= 1

    try:
        if sub == "templates":
            res = await _call_box_tool("list_temper_box_templates", {})
            rows_t = [
                f"● {t['name']:<18} [{t['category']}]  {t['description'][:64]}"
                for t in res.get("templates", [])
            ]
            ctx.append("Boxes", "\n" + "\n".join(rows_t))
        elif sub == "add":
            add_parts = target_id.split(maxsplit=1) if target_id else []
            tpl = add_parts[0].strip() if add_parts else ""
            if not tpl:
                raise ValueError("usage: /boxes add <template> [name]")
            box_name = add_parts[1].strip() if len(add_parts) > 1 else ""
            payload: dict[str, Any] = {"template": tpl}
            if box_name:
                payload["title"] = box_name
            res = await _call_box_tool("create_temper_box", payload)
            ctx.sync_local_boxes_now()
            open_panel_by_name(ctx, "boxes")
            label = res.get("title") or res.get("name") or res.get("box_id") or tpl
            ctx.append(
                "Boxes", f"added {label} ({res.get('template', tpl)} · {res.get('box_id', '')})"
            )
            ctx.request_repaint()
        elif sub == "clear":
            list_args = {"scope": "active_run"} if ctx.controller.observation is not None else {}
            listed = await _call_box_tool("list_temper_boxes", list_args)
            targets = [
                b
                for b in listed.get("items", [])
                if b.get("owner_kind") == "pi_agent" and b.get("owner_id") == "pi"
            ]
            for item in targets:
                await _call_box_tool(
                    "manage_temper_box",
                    {
                        "box_id": str(item["box_id"]),
                        "expected_revision": int(item["revision"]),
                        "action": "delete",
                    },
                )
            ctx.sync_local_boxes_now()
            if targets:
                noun = "box" if len(targets) == 1 else "boxes"
                ctx.append("Boxes", f"cleared {len(targets)} {noun}")
            else:
                ctx.append("Boxes", "no pi boxes to clear")
            ctx.request_repaint()
        elif sub in {"pause", "resume", "reset", "delete"} and target_id:
            listed = await _call_box_tool("list_temper_boxes", {})
            match = next(
                (
                    b
                    for b in listed.get("items", [])
                    if target_id in {b.get("box_id"), b.get("title"), b.get("name")}
                ),
                None,
            )
            if match is None:
                raise ValueError(f"box not found: {target_id!r}")
            await _call_box_tool(
                "manage_temper_box",
                {
                    "box_id": str(match["box_id"]),
                    "expected_revision": int(match["revision"]),
                    "action": sub,
                },
            )
            ctx.sync_local_boxes_now()
            ctx.append("Boxes", f"{sub} {match['box_id']} -> ok")
            ctx.request_repaint()
        elif sub == "list":
            res = await _call_box_tool("list_temper_boxes", {})
            rows_b = [
                f"● {b['box_id']}  {b.get('title') or b.get('name') or b['box_id']} r{b['revision']}  "
                f"{b['owner_kind']}:{b['owner_id']}  {b['template']}  [{b['phase']}]  fires={b['fire_count']}"
                for b in res.get("items", [])
            ]
            ctx.append("Boxes", "\n" + ("\n".join(rows_b) if rows_b else "none configured"))
        else:
            open_panel_by_name(ctx, "boxes")
            ctx.sync_local_boxes_now()
            list_args = {"scope": "active_run"} if ctx.controller.observation is not None else {}
            res = await _call_box_tool("list_temper_boxes", list_args)
            count = (
                len(ctx.controller.observation.temper_boxes)
                if ctx.controller.observation is not None
                else res.get("count", 0)
            )
            ctx.append("Boxes", f"opened [6] Boxes ({count} configured)")
            ctx.request_repaint()
    except (ValueError, OSError, HillclimbError) as error:
        ctx.append("Operator", str(error))


async def handle_launch_cmd(ctx: TuiSessionContext, parsed_cmd: LaunchCmd) -> None:
    """Handle `/launch ...` including cloud preflight and transactional run-source cutover."""
    if not isinstance(ctx.fleet_dir, SynthV1FleetDirectory):
        ctx.append("Operator", "/launch requires a synth-v1 server (--url or --cloud-url)")
        return
    try:
        spec = parse_launch_command(parsed_cmd.raw_line)
        if spec.pop("preflight", False):
            spec.pop("target")
            report = await asyncio.to_thread(ctx.fleet_dir.preflight_cloud_run, **spec)
            admissible = report["admissible"]
            ctx.append(
                "Server",
                "Cloud preflight passed. Admission checks only."
                if admissible
                else "Cloud preflight refused.",
            )
            for refusal in report.get("refusals", []):
                if isinstance(refusal, Mapping):
                    detail = refusal.get("detail") or ""
                    ctx.append(
                        "Server", f"{refusal.get('code') or 'Refused'} · {detail}".rstrip(" ·")
                    )
            return
        created = await asyncio.to_thread(ctx.fleet_dir.launch_run, **spec)
        ctx.append("Server", f"launched {created.algorithm_id}  {created.run_id}")
        await asyncio.to_thread(ctx.controller.refresh_fleet)
        prev_source = ctx.active_source
        prev_obs = ctx.controller.observation
        prev_selected_idx = ctx.controller.selected_run_index
        prev_transcript = tuple(ctx.transcript)
        prev_operator = ctx.operator
        prev_history_path = ctx.history_path
        prev_board_ref = ctx.board_ref
        prev_fence = (ctx.controller._fence_run_id, ctx.controller._fence_event_seq)
        for idx, item in enumerate(ctx.controller.visible_runs()):
            if item.run_id == created.run_id:
                ctx.controller.selected_run_index = idx
                break
        next_source = ctx.fleet_dir.open_source(created)
        try:
            ctx.bind_source(next_source)
        except (ValueError, HillclimbError, OSError, TimeoutError):
            next_source.close()
            ctx.active_source = prev_source
            ctx.session_state.active_source = prev_source
            ctx.controller.observation = prev_obs
            ctx.session_state.sync_observation(prev_obs)
            ctx.controller.selected_run_index = prev_selected_idx
            ctx.controller._fence_run_id, ctx.controller._fence_event_seq = prev_fence
            ctx.operator = prev_operator
            ctx.history_path = prev_history_path
            ctx.board_ref = prev_board_ref
            ctx.transcript.clear()
            ctx.transcript.extend(prev_transcript)
            ctx.log.set_entries(ctx.transcript)
            raise
        if prev_source is not None:
            ctx.stream_supervisor.retire_source(prev_source)
        ctx.active_source = next_source
        ctx.session_state.active_source = next_source
        ctx.abort_active_stream()
        ctx.render_sidebar_now()
        ctx.request_repaint()
    except (ValueError, HillclimbError, OSError, TimeoutError) as error:
        ctx.append("Operator", str(error))
