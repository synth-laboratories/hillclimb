"""Headless and foreground AR operator commands."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from uuid import uuid4

from ..operator_glyph import OperatorError, read_fold
from ..operator_projects import (
    archive_project,
    list_projects,
    new_project,
    show_project,
)

__all__ = ["execute_operator_view"]


def _serve_web_dashboard(arguments: argparse.Namespace, stream: Path | None) -> int:
    """Serve the browser dashboard in the foreground until interrupted."""
    from uuid import UUID

    from ..client import Run
    from ..launcher import default_daemon
    from ..operator_web import DashboardServer, DashboardSources
    from ..operator_web_gepa import project_gepa_run

    if arguments.json:
        raise OperatorError("invalid_arguments", "--web serves HTML; drop --json.")
    if not 0 <= arguments.port <= 65535:
        raise OperatorError("invalid_arguments", "--port must be between 0 and 65535.")

    def locate(run_id: UUID, directory: Path | None) -> Path:
        return Run.locate(run_id, directory).directory

    daemon = default_daemon()
    sources = DashboardSources(
        load_fold=lambda: read_fold(stream),
        locate_run=locate,
        read_native_run=lambda run_id, directory, fold: project_gepa_run(
            run_id, directory, fold, daemon=daemon, immutable_backup=arguments.immutable_backup
        ),
    )
    try:
        server = DashboardServer(sources, port=arguments.port)
    except OSError as error:
        raise OperatorError(
            "dashboard_bind_failed", f"Could not bind 127.0.0.1:{arguments.port}: {error}", exit_code=75
        ) from error
    print(f"Hillclimb dashboard: {server.url} (Ctrl-C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.close()
    return 0


def execute_operator_view(arguments: argparse.Namespace) -> int:
    try:
        return _execute_operator_view(arguments)
    except OSError as error:
        raise OperatorError(
            "operator_io_failure",
            f"Could not access AR operator state: {error}",
            exit_code=75,
        ) from error


def _execute_operator_view(arguments: argparse.Namespace) -> int:
    operation = arguments.operation
    stream = arguments.glyph_stream
    schema = f"hillclimb.cli.{operation}.v1"
    human = None
    if operation == "batch":
        import time

        from ..operator_batch import advance, submit

        action = arguments.batch_action
        if action == "submit":
            job = submit(
                arguments.project,
                arguments.run_id,
                arguments.job_id,
                kind=arguments.kind,
                source=arguments.input,
                wall_seconds=arguments.wall_seconds,
                daemon=arguments.daemon,
                env_file=arguments.env_file,
                proof=arguments.proof,
            )
        else:
            while True:
                job = advance(
                    arguments.project,
                    arguments.job_id,
                    action=action,
                    daemon=arguments.daemon,
                    env_file=getattr(arguments, "env_file", None),
                )
                if action != "wait" or job["state"] != "submitted":
                    break
                time.sleep(max(0, min(5, job["deadline_at"] - time.time())))
        data = {"job": job}
        human = f"{job['job_id']}  {job['state']}  {job.get('reason') or ''}".rstrip()
    elif operation == "project":
        action = arguments.project_action
        if action == "new":
            if stream is not None:
                raise OperatorError(
                    "glyph_stream_read_only",
                    "Project writes require the local journal.",
                )
            data = {
                "project": new_project(
                    arguments.name,
                    project_id=arguments.project_id,
                    config_source=arguments.config,
                )
            }
        elif action == "archive":
            if stream is not None:
                raise OperatorError(
                    "glyph_stream_read_only",
                    "Project writes require the local journal.",
                )
            data = {"project": archive_project(arguments.project_id)}
        elif action == "show":
            data = {
                "project": show_project(
                    read_fold(stream, include_runs=False),
                    arguments.project_id,
                    local=stream is None,
                )
            }
        else:
            data = {"projects": list_projects(read_fold(stream, include_runs=False))}
        if not arguments.json:
            rows = data.get("projects", [data.get("project")])
            human = "\n".join(
                f"{row['project_id']}  {row['status']}  {row['name']}" for row in rows
            )
    elif operation == "feed":
        from ..operator_reports import ReportError, feed, render_feed

        if arguments.decisions_only and arguments.feed_action is not None:
            raise OperatorError(
                "invalid_arguments", "--decisions-only applies to reading the feed."
            )

        try:
            if arguments.feed_action == "reply":
                if stream is not None:
                    raise OperatorError(
                        "glyph_stream_read_only", "Replies require the local journal."
                    )
                operation_id = arguments.op_id or uuid4()
                from ..operator_report_runtime import send_native_steering, submit_reply

                try:
                    payload = submit_reply(
                        arguments.report_id,
                        arguments.text,
                        send_steering=send_native_steering,
                        operation_id=operation_id,
                    )
                except OperatorError as error:
                    if error.code == "glyph_write_in_doubt":
                        raise OperatorError(
                            error.code,
                            f"{error} Retry with --op-id {operation_id}.",
                            exit_code=75,
                        ) from error
                    raise
                data = {"reply": payload}
                if not arguments.json:
                    human = f"{payload['reply_id']}  {payload['action_taken']}"
            elif arguments.feed_action == "dispatch":
                if stream is not None:
                    raise OperatorError(
                        "glyph_stream_read_only", "Dispatch requires the local journal."
                    )
                from ..operator_report_runtime import dispatch_projects

                data = dispatch_projects(project_id=arguments.project)
                if not arguments.json:
                    human = render_feed(data["reports"])
                    if data["deferred"]:
                        deferred = "\n".join(
                            f"{item['project_id']} {item['code']}"
                            for item in data["deferred"]
                        )
                        human = "\n".join(filter(None, (human, deferred)))
            else:
                reports = feed(
                    read_fold(stream), decisions_only=arguments.decisions_only
                )
                data = {"reports": reports}
                if not arguments.json:
                    human = render_feed(reports)
        except ReportError as error:
            exit_code = (
                75
                if error.code
                in {
                    "report_lease_busy",
                    "report_decision_in_doubt",
                    "report_run_unavailable",
                }
                else 2
            )
            raise OperatorError(error.code, str(error), exit_code=exit_code) from error
    else:
        from ..operator_dashboard import (
            DashboardError,
            project_dashboard,
            render_dashboard,
        )

        try:
            if getattr(arguments, "web", False):
                return _serve_web_dashboard(arguments, stream)
            if arguments.immutable_backup:
                raise OperatorError("invalid_arguments", "--immutable-backup requires --web.")
            if arguments.tui or arguments.rex:
                if (
                    arguments.json
                    or arguments.non_interactive
                    or arguments.plain
                    or not sys.stdin.isatty()
                    or not sys.stdout.isatty()
                ):
                    raise OperatorError(
                        "dashboard_tty_required",
                        "Use dashboard --json for headless output.",
                    )
                from ..tui.operator_dashboard import (
                    open_operator_rex,
                    run_operator_panel,
                )

                if arguments.tui:
                    run_operator_panel(stream)
                else:
                    open_operator_rex(stream)
                return 0
            data = project_dashboard(read_fold(stream))
            if not arguments.json:
                human = render_dashboard(data)
        except DashboardError as error:
            raise OperatorError(error.code, str(error)) from error
    if arguments.json:
        print(json.dumps({**data, "schema_version": schema}, allow_nan=False))
    elif human:
        print(
            "".join(
                char if char.isprintable() or char in "\n\t" else "�" for char in human
            )
        )
    return 0
