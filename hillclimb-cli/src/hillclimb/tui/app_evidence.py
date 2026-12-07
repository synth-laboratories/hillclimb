"""Rex split pane lifecycle, workspace restore, and evidence panel opening."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from contextlib import closing
import logging
from pathlib import Path
from typing import Any

from ..client import HillclimbError
from ..rex import RexPanelError
from ..rex.panels import rex_source_digest
from ..terminal_appearance import ThemeMode
from ..tui_model import QualifiedRunId, RunObservation, RunSource
from ..tui_sources import (
    MultiSourceFleetManager,
    find_fleet_run,
    observe_run_source,
    source_run_reference,
)
from .app_operator_streams import open_rex_stream_panel
from .app_context import TuiSessionContext
from .evidence import EvidenceTarget, format_evidence_citation, infer_evidence_summary
from .panels import run_panel_command

__all__ = [
    "list_rex_panes",
    "open_evidence",
    "open_rex_panel",
    "restore_rex_workspace",
    "save_rex_workspace",
]

_LOGGER = logging.getLogger(__name__)


def open_rex_panel(
    ctx: TuiSessionContext,
    native_view: str,
    source: RunSource,
    *,
    expected_source: str | None = None,
    settings_override: Any | None = None,
    fields_override: tuple[str, ...] | None = None,
    theme_override: ThemeMode | None = None,
) -> dict[str, Any]:
    """Open or reuse a native Rex split pane for `native_view` and `source`."""
    assert ctx.rex_panels is not None
    cwd = Path.cwd()
    settings = (
        settings_override
        if settings_override is not None
        else ctx.rex_settings.pane(native_view)
    )
    launch = run_panel_command(
        native_view,
        source,
        cwd=cwd,
        runs_root=ctx.runs_root,
        auth_token_env=ctx.effective_auth_token_env(source),
        fields=(
            fields_override
            if fields_override is not None
            else ctx.rex_settings.selected_fields(native_view)
        ),
        theme=theme_override if theme_override is not None else ctx.theme,
    )
    if launch is None:
        raise RexPanelError("This source cannot open a native Rex pane.")
    command, source_key = launch
    if expected_source is not None and rex_source_digest(source_key) != expected_source:
        raise RexPanelError("The saved run source has changed.")
    return ctx.rex_panels.open(
        view=native_view,
        run_id=source_run_reference(source),
        source=source_key,
        cwd=cwd,
        command=command,
        settings=settings,
        observer_socket=getattr(source, "observer_socket", None),
        restoring=expected_source is not None,
    )


def save_rex_workspace(ctx: TuiSessionContext) -> None:
    """Persist Rex workspace panes into the saved session when restore is enabled."""
    if ctx.rex_settings.restore:
        try:
            ctx.persist_session()
        except OSError as exc:
            _LOGGER.debug("Best-effort Rex workspace persist failed: %s", exc)


def list_rex_panes(ctx: TuiSessionContext, *, prune_closed: bool = False) -> list[dict[str, Any]]:
    """List open managed native Rex panes if a Rex host is connected."""
    if ctx.rex_panels is None:
        return []
    list_fn = getattr(ctx.rex_panels, "list_open", None)
    if callable(list_fn):
        return list_fn(prune_closed=prune_closed)
    return []


def open_evidence(
    ctx: TuiSessionContext,
    args: Mapping[str, Any],
    *,
    open_panel_fn: Any,
) -> dict[str, Any]:
    """Open a run evidence citation in a native Rex pane or embedded TUI fallback."""
    ctx.rex_panel_notice = ""
    req_run = str(args.get("run_id") or "").strip() or None
    worker_id = str(args.get("worker_id") or "").strip() or None
    stream = str(args.get("stream") or "").strip() or None
    raw_cursor = args.get("cursor")
    node_id = str(args.get("node_id") or "").strip() or None
    artifact_name = str(args.get("artifact_name") or "").strip() or None
    raw_follow = args.get("follow", False)
    if type(raw_follow) is not bool:
        raise ValueError(f"follow must be a boolean, got {raw_follow!r}")
    raw_label = args.get("label")
    label = str(raw_label).strip() or None if raw_label is not None else None

    if not any((req_run, worker_id, stream, raw_cursor is not None, node_id, artifact_name)):
        raise ValueError(
            "open_evidence requires run_id or at least one coordinate "
            "(worker_id, stream, cursor, node_id, artifact_name)"
        )

    target_source: RunSource | None = None
    should_close = False
    target_obs: RunObservation | None = None

    if req_run is None:
        target_source = ctx.active_source
        target_obs = ctx.controller.observation
        if target_source is None:
            raise ValueError("no active run selected")
    else:
        if ctx.active_source is not None and req_run in {
            source_run_reference(ctx.active_source),
            ctx.active_source.run_id,
        }:
            target_source = ctx.active_source
            target_obs = ctx.controller.observation
        elif isinstance(ctx.fleet_dir, MultiSourceFleetManager) and ":" in req_run:
            target_source = ctx.fleet_dir.open_qualified_run(QualifiedRunId.parse(req_run))
            should_close = True
        elif ctx.fleet_dir is not None:
            run = find_fleet_run(ctx.controller.fleet.runs, req_run)
            if run is None:
                run = find_fleet_run(ctx.controller.refresh_fleet().runs, req_run)
            if run is not None:
                if (
                    ctx.active_source is not None
                    and source_run_reference(ctx.active_source) == run.run_reference
                ):
                    target_source = ctx.active_source
                    target_obs = ctx.controller.observation
                else:
                    target_source = ctx.fleet_dir.open_source(run)
                    should_close = True
        if target_source is None:
            raise ValueError(f"run not found in fleet: {req_run!r}")

    try:
        canonical_ref = source_run_reference(target_source)
        target = EvidenceTarget(
            run_id=canonical_ref,
            worker_id=worker_id,
            stream=stream,
            cursor=raw_cursor,
            node_id=node_id,
            artifact_name=artifact_name,
            follow=raw_follow,
            label=label,
        )
        if target_obs is None:
            try:
                target_obs = observe_run_source(target_source)
            except (HillclimbError, OSError, ValueError):
                target_obs = None
        summary_text = infer_evidence_summary(target_obs, target)
        citation = format_evidence_citation(target, summary=summary_text)
        ctx.last_evidence_citation = citation

        notice = ""
        if ctx.rex_panels is not None and ctx.rex_settings.pane("evidence").enabled:
            cwd = Path.cwd()
            if should_close:
                ctx.attach_observer(target_source)
            launch = run_panel_command(
                "evidence",
                target_source,
                cwd=cwd,
                runs_root=ctx.runs_root,
                auth_token_env=ctx.effective_auth_token_env(target_source),
                theme=ctx.theme,
                evidence_target=target,
            )
            if launch is None:
                notice = "This source cannot open a native Rex pane."
            else:
                command, source_key = launch
                try:
                    receipt = ctx.rex_panels.open(
                        view="evidence",
                        run_id=target.run_reference,
                        source=source_key,
                        cwd=cwd,
                        command=command,
                        settings=ctx.rex_settings.pane("evidence"),
                        observer_socket=getattr(target_source, "observer_socket", None),
                        evidence_key=target.evidence_key,
                    )
                except RexPanelError as error:
                    notice = str(error)
                    ctx.rex_panel_notice = notice
                else:
                    ctx.schedule_ui(lambda: save_rex_workspace(ctx))
                    return {
                        "panel": "evidence",
                        "run_id": target.run_reference,
                        "presentation": "rex",
                        "placement": receipt.get("placement", "split"),
                        "block_id": receipt.get("block_id"),
                        "reused": bool(receipt.get("reused", False)),
                        "target": target.to_dict(),
                        "citation": citation,
                    }

        embedded_panel = (
            "outputs"
            if target.artifact_name is not None
            else (
                "log_tree"
                if target.node_id is not None
                else (
                    "workers"
                    if target.worker_id is not None
                    and target.cursor is None
                    and target.stream is None
                    else "events"
                )
            )
        )
        embedded_res = open_panel_fn(ctx, embedded_panel)

        def report_embedded() -> None:
            if notice:
                ctx.append("Rex", notice)
            ctx.append("Evidence", citation)
            ctx.request_repaint()

        ctx.schedule_ui(report_embedded)
        result: dict[str, Any] = {
            "panel": "evidence",
            "embedded_panel": embedded_panel,
            "run_id": target.run_reference,
            "presentation": "embedded",
            "block_id": None,
            "reused": False,
            "target": target.to_dict(),
            "citation": citation,
            **{
                k: v
                for k, v in embedded_res.items()
                if k in {"active_tab", "side_visible", "changed"}
            },
        }
        if notice:
            result["rex_notice"] = notice
        return result
    finally:
        if should_close and target_source is not None:
            target_source.close()


async def restore_rex_workspace(ctx: TuiSessionContext) -> None:
    """Reopen saved Rex split panes on session resume."""
    assert ctx.rex_panels is not None and ctx.saved_session is not None
    for pane in ctx.saved_session.rex_panes:
        if ctx.exit_requested.is_set():
            return
        if pane.view == "evidence" or not ctx.rex_settings.pane(pane.view).enabled:
            continue
        try:

            def reopen() -> None:
                if pane.view == "stream":
                    open_rex_stream_panel(ctx, pane.run_id, expected_source=pane.source_digest)
                    return
                current = ctx.active_source
                if current is not None and source_run_reference(current) == pane.run_id:
                    open_rex_panel(ctx, pane.view, current, expected_source=pane.source_digest)
                    return
                if isinstance(ctx.fleet_dir, MultiSourceFleetManager) and ":" in pane.run_id:
                    source = ctx.fleet_dir.open_qualified_run(QualifiedRunId.parse(pane.run_id))
                else:
                    run = find_fleet_run(ctx.controller.fleet.runs, pane.run_id, allow_suffix=False)
                    if run is None or run.run_reference != pane.run_id:
                        raise RexPanelError("The saved run source is unavailable.")
                    source = ctx.fleet_dir.open_source(run)
                with closing(source):
                    ctx.attach_observer(source)
                    open_rex_panel(ctx, pane.view, source, expected_source=pane.source_digest)

            operation = asyncio.create_task(asyncio.to_thread(reopen))
            try:
                await asyncio.shield(operation)
            except asyncio.CancelledError:
                await asyncio.gather(operation, return_exceptions=True)
                raise
        except (HillclimbError, OSError, ValueError) as error:
            ctx.append("Rex", f"Could not reopen {pane.view} for {pane.run_id}. {error}")
            ctx.request_repaint()
    save_rex_workspace(ctx)
