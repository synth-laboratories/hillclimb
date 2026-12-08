"""Own the native AR project's local role gateway for an attached CLI run."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import tempfile
import time
from collections.abc import Awaitable, Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from secrets import token_urlsafe
from threading import Event, Thread
from uuid import UUID, uuid4, uuid5

from .. import launcher
from ..autoresearch.role_gateway import bind_native_campaign, native_role_gateway_app
from ..autoresearch.role_roster import OperatorRole, RoleModelRoster, RoleRosterError
from ..provider_policy import ProviderNotApproved
from ..client import Client, Command, Run
from ..logs import TERMINAL_STATUSES, ExitCode, exit_code_for_status
from ..operator_glyph import (
    OperatorError,
    append_record,
    operator_root,
    read_fold,
    reserve_consult,
)
from ..operator_projects import bind_run, show_project
from ..operator_report_runtime import NativeReportDispatch
from ..operator_spend import SpendReceiptSink, compile_spend_policy
from ..provider_fleet import QuotaWindow, RouteDecision
from .follow import _attach, _result

__all__ = ["run_native_project_campaign"]

_AUTHORIZATION_ENV = "HILLCLIMB_PROJECT_ROLE_GATEWAY_AUTH"


def run_native_project_campaign(
    arguments: argparse.Namespace,
    manifest: Mapping[str, object],
    run: Run,
    launch: Callable,
    *,
    json_mode: bool,
    plain_mode: bool,
) -> int:
    """Launch the manifest with an ephemeral proxy owned by the attached CLI."""
    project_id: UUID = arguments.project
    if arguments.detach:
        raise OperatorError(
            "role_gateway_requires_attachment", "Run with an attached role gateway."
        )
    project = show_project(read_fold(include_runs=False), project_id, local=True)
    if project["status"] != "active":
        raise OperatorError(
            "project_inactive", f"Project {project_id} is {project['status']}."
        )
    project_config = project["config"]
    autoresearch = project_config.get("autoresearch")
    if not isinstance(autoresearch, dict) or "role_models" not in autoresearch:
        raise OperatorError(
            "role_roster_missing", "Set autoresearch.role_models in project.toml."
        )
    try:
        roster = RoleModelRoster.from_mapping(autoresearch["role_models"])
    except ProviderNotApproved as error:
        raise OperatorError(error.code, str(error)) from error
    except RoleRosterError as error:
        raise OperatorError("role_roster_invalid", str(error)) from error

    token = token_urlsafe(32)
    work_dir = Path(project["config_path"]).parent
    algorithm = str(manifest["algorithm_id"])
    spend_policy = compile_spend_policy(operator_root(), project_id)
    spend = SpendReceiptSink(project_id, run.run_id)
    quota: dict[str, tuple[QuotaWindow, ...]] = {}
    uses_codex = any(
        route.provider == "chatgpt-subscription"
        for tier in (roster.frontier, roster.sub_frontier, roster.open_weight)
        for route in tier
    )
    watches_codex = uses_codex or any(
        rule["meter"] in {"subscription:codex:primary", "subscription:codex:secondary"}
        for rule in spend_policy["rules"]
    )

    async def refresh_quota() -> None:
        windows = await spend.codex_quota(work_dir)
        quota["chatgpt-subscription"] = tuple(
            QuotaWindow(window.used_percent, window.resets_at)
            for window in windows
            if window.resets_at is not None
        )

    def on_route(role: OperatorRole, decision: RouteDecision) -> None:
        if decision.state != "attempted":
            return
        call_id = uuid4()
        append_record(
            {
                "kind": "route",
                "project_id": str(project_id),
                "call_id": str(call_id),
                "role": role.value,
                "provider": decision.route.provider,
                "model": decision.route.model,
            },
            operation_id=call_id,
            run_id=run.run_id,
        )

    def on_quota_fallback(_role: OperatorRole, source: str, target: str) -> None:
        call_id = uuid4()
        append_record(
            {
                "kind": "quota_fallback",
                "project_id": str(project_id),
                "call_id": str(call_id),
                "from_provider": source,
                "to_provider": target,
            },
            operation_id=call_id,
            run_id=run.run_id,
        )

    async def claim_consult(effect_id: str) -> bool:
        return await asyncio.to_thread(
            reserve_consult,
            project_id,
            run_id=run.run_id,
            call_id=uuid5(run.run_id, f"hillclimb:consult:{effect_id}"),
            calls_max=roster.consult_calls_max,
        )

    with _serve_gateway(
        roster,
        token,
        work_dir,
        quota,
        on_route,
        claim_consult,
        on_quota_fallback,
        spend,
        refresh_quota if watches_codex else None,
    ) as origin:
        try:
            campaign = bind_native_campaign(
                manifest,
                roster,
                gateway_origin=origin,
                authorization_env=_AUTHORIZATION_ENV,
            )
        except RoleRosterError as error:
            raise OperatorError("role_gateway_manifest_invalid", str(error)) from error
        campaign["run_id"] = str(run.run_id)
        campaign["project_id"] = str(project_id)
        campaign["spend_policy"] = spend_policy
        daemon = launcher.craftax_daemon(arguments.daemon, launcher.local_source())
        ceiling = campaign["runtime"]["craftax"]["role"]["proxy"].get(
            "request_ceiling_micros"
        )
        if type(ceiling) is not int or ceiling < 0:
            raise OperatorError(
                "role_gateway_manifest_invalid",
                "Invalid native request charge ceiling.",
            )
        spend.gateway_spend = (daemon, spend_policy, ceiling)
        bind_run(
            project_id, run_id=run.run_id, algorithm=algorithm, directory=run.directory
        )
        if watches_codex:
            asyncio.run(refresh_quota())
        run.directory.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w+", dir=run.directory.parent) as config:
            json.dump(campaign, config)
            config.flush()
            status = launch(
                run,
                daemon=daemon,
                mode="run",
                config=Path(config.name),
                tick_millis=arguments.tick_millis,
                env={**os.environ, _AUTHORIZATION_ENV: token},
            )
        _result(status)
        final_status = None
        try:
            with _observe_reports(run, project_id) as reporter:
                final_status = _attach(
                    run,
                    0,
                    arguments.headless,
                    json_mode=json_mode,
                    plain_mode=plain_mode,
                )
            if final_status is not None:
                with Client(run, timeout=5) as client:
                    reporter.tick(final_status, client)
        finally:
            if (
                final_status is None
                or final_status.get("status") not in TERMINAL_STATUSES
            ):
                _pause_if_active(run)
    return (
        int(ExitCode.COMPLETED)
        if final_status is None
        else exit_code_for_status(final_status)
    )


@contextmanager
def _observe_reports(run: Run, project_id: UUID) -> Iterator[NativeReportDispatch]:
    reporter = NativeReportDispatch(project_id=project_id, run_id=run.run_id, live=True)
    stopped = Event()

    def watch() -> None:
        with Client(run, timeout=5) as client:
            while not stopped.is_set():
                status = client.status()
                reporter.tick(status, client)
                if status.get("status") in TERMINAL_STATUSES or stopped.wait(1.0):
                    return

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="hc-reporter") as pool:
        worker = pool.submit(watch)
        try:
            yield reporter
        finally:
            stopped.set()
        worker.result()


def _pause_if_active(run: Run) -> None:
    with Client(run, timeout=5) as client:
        status = client.status()
        if status["status"] not in TERMINAL_STATUSES and status["status"] != "paused":
            client.command(Command.PAUSE)
            observed = client.status()["status"]
            if observed != "paused" and observed not in TERMINAL_STATUSES:
                raise OperatorError(
                    "role_gateway_pause_unconfirmed",
                    "The daemon did not settle the pause.",
                )


@contextmanager
def _serve_gateway(
    roster: RoleModelRoster,
    token: str,
    work_dir: Path,
    quota: Mapping[str, tuple[QuotaWindow, ...]],
    on_route: Callable[[OperatorRole, RouteDecision], None],
    claim_consult: Callable[[str], Awaitable[bool]],
    on_quota_fallback: Callable[[OperatorRole, str, str], None],
    spend: SpendReceiptSink,
    refresh_quota: Callable[[], Awaitable[None]] | None,
) -> Iterator[str]:
    import uvicorn

    app = native_role_gateway_app(
        roster,
        token=token,
        work_dir=work_dir,
        timeout_seconds=75,
        quota=lambda: quota,
        refresh_quota=refresh_quota,
        on_role_route=on_route,
        reserve_consult=claim_consult,
        on_quota_fallback=on_quota_fallback,
        spend=spend,
    )
    server = uvicorn.Server(
        uvicorn.Config(app, log_level="error", timeout_graceful_shutdown=5)
    )
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        address, port = listener.getsockname()
        thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 5
            while (
                not server.started and thread.is_alive() and time.monotonic() < deadline
            ):
                time.sleep(0.02)
            if not server.started:
                raise OperatorError(
                    "role_gateway_start_failed",
                    "The private role gateway did not start.",
                )
            yield f"http://{address}:{port}"
        finally:
            server.should_exit = True
            thread.join(timeout=7)
            if thread.is_alive():
                raise OperatorError(
                    "role_gateway_stop_unconfirmed",
                    "The role gateway did not stop in time.",
                )
