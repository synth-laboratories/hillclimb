"""Shared headless AR operation boundary for the authenticated HTTP and MCP adapters."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from .operator_dashboard import DashboardError, project_dashboard
from .operator_glyph import OperatorError, read_fold
from .operator_projects import archive_project, list_projects, new_project, show_project
from .operator_report_runtime import (
    dispatch_projects,
    send_native_steering,
    submit_reply,
)
from .operator_reports import ReportError, feed
from .operator_wiki import run_wiki

__all__ = [
    "MUTATING_OPERATIONS",
    "OPERATOR_OPERATIONS",
    "operator_error_document",
    "perform_operator_operation",
]

_READ_OPERATIONS = frozenset(
    {"project_list", "project_show", "feed", "dashboard", "wiki_show", "wiki_search"}
)
MUTATING_OPERATIONS = frozenset(
    {
        "project_new",
        "project_archive",
        "feed_reply",
        "feed_dispatch",
        "wiki_put",
        "wiki_import",
        "wiki_maintain",
    }
)
OPERATOR_OPERATIONS = _READ_OPERATIONS | MUTATING_OPERATIONS
_ARGUMENTS = {
    "project_list": frozenset(),
    "project_show": frozenset({"project_id"}),
    "project_new": frozenset({"name", "project_id", "config_toml"}),
    "project_archive": frozenset({"project_id"}),
    "feed": frozenset({"decisions_only"}),
    "feed_reply": frozenset({"report_id", "text", "operation_id"}),
    "feed_dispatch": frozenset({"project_id"}),
    "dashboard": frozenset(),
    "wiki_show": frozenset({"project_id", "page"}),
    "wiki_search": frozenset({"project_id", "query"}),
    "wiki_put": frozenset(
        {"project_id", "page", "category", "markdown", "citations", "claims"}
    ),
    "wiki_import": frozenset({"project_id", "page", "source_project", "source_page"}),
    "wiki_maintain": frozenset({"project_id"}),
}
_CONFIG_BYTES_MAX = 64 * 1024


def _text(arguments: Mapping[str, object], field: str) -> str:
    value = arguments.get(field)
    if not isinstance(value, str):
        raise OperatorError("invalid_arguments", f"{field} must be a string")
    return value


def _uuid(arguments: Mapping[str, object], field: str) -> UUID:
    try:
        return UUID(_text(arguments, field))
    except ValueError as error:
        raise OperatorError("invalid_arguments", f"{field} must be a UUID") from error


def _optional_uuid(arguments: Mapping[str, object], field: str) -> UUID | None:
    return _uuid(arguments, field) if field in arguments else None


def _operator_schema(operation: str) -> str:
    return f"hillclimb.cli.{operation.split('_', 1)[0]}.v1"


def operator_error_document(operation: str, error: OperatorError) -> dict[str, Any]:
    """Build the operator command's versioned error inside transport framing."""
    actions = {
        "glyph_stream_read_only": "Use the live local operator journal for writes.",
        "glyph_stream_missing": "Pass a readable Glyph recording.",
        "operator_owner_required": "Use the configured gateway owner or writable local stdio profile.",
        "project_not_found": "List projects and choose an existing project ID.",
        "report_not_found": "Read the reports feed and choose an existing report ID.",
    }
    action = error.next_action or actions.get(error.code)
    if action is None:
        action = (
            "Retry using the same project or operation ID after the service recovers."
            if error.exit_code == 75
            else "Review the request fields and the operator error message."
        )
    return {
        "schema_version": _operator_schema(operation),
        "error": {"code": error.code, "message": str(error), "next_action": action},
        "exit_code": error.exit_code,
    }


def perform_operator_operation(
    operation: str,
    arguments: Mapping[str, object],
    *,
    stream: Path | None = None,
    owner_access: bool = False,
) -> dict[str, Any]:
    if operation not in OPERATOR_OPERATIONS:
        raise OperatorError(
            "invalid_operator_operation", "Unknown AR operator operation"
        )
    if operation in MUTATING_OPERATIONS:
        if stream is not None:
            raise OperatorError(
                "glyph_stream_read_only",
                "Project and feed writes require the local journal.",
            )
        if not owner_access:
            raise OperatorError(
                "operator_owner_required", "AR operator writes require owner access."
            )
    unknown = arguments.keys() - _ARGUMENTS[operation]
    if unknown:
        raise OperatorError(
            "invalid_arguments",
            f"Unexpected {operation} fields: {', '.join(sorted(unknown))}",
        )

    try:
        if operation.startswith("wiki_"):
            if stream is not None:
                raise OperatorError(
                    "wiki_local_required", "Wiki pages require a local project folder."
                )
            payload = run_wiki(
                operation.removeprefix("wiki_"),
                _uuid(arguments, "project_id"),
                arguments,
            )
        elif operation == "project_list":
            payload = {"projects": list_projects(read_fold(stream, include_runs=False))}
        elif operation == "project_show":
            project_id = _uuid(arguments, "project_id")
            payload = {
                "project": show_project(
                    read_fold(stream, include_runs=False),
                    project_id,
                    local=owner_access and stream is None,
                )
            }
        elif operation == "project_new":
            name = _text(arguments, "name")
            project_id = _optional_uuid(arguments, "project_id")
            config = (
                _text(arguments, "config_toml") if "config_toml" in arguments else None
            )
            if config is not None and len(config.encode()) > _CONFIG_BYTES_MAX:
                raise OperatorError(
                    "project_config_invalid", "Inline TOML exceeds 64 KiB."
                )
            payload = {
                "project": new_project(name, project_id=project_id, config_text=config)
            }
        elif operation == "project_archive":
            payload = {"project": archive_project(_uuid(arguments, "project_id"))}
        elif operation == "feed":
            decisions_only = arguments.get("decisions_only", False)
            if not isinstance(decisions_only, bool):
                raise OperatorError(
                    "invalid_arguments", "decisions_only must be a boolean"
                )
            fold = read_fold(stream)
            payload = {
                "schema": "hillclimb.feed.v1",
                "watermark": fold["watermark"],
                "reports": feed(fold, decisions_only=decisions_only),
            }
        elif operation == "feed_reply":
            reply = submit_reply(
                _uuid(arguments, "report_id"),
                _text(arguments, "text"),
                send_steering=send_native_steering,
                operation_id=_optional_uuid(arguments, "operation_id") or uuid4(),
            )
            payload = {"reply": reply}
        elif operation == "feed_dispatch":
            payload = dispatch_projects(
                project_id=_optional_uuid(arguments, "project_id")
            )
        else:
            payload = project_dashboard(read_fold(stream))
    except ReportError as error:
        exit_code = (
            75 if error.code in {"report_lease_busy", "report_decision_in_doubt"} else 2
        )
        raise OperatorError(error.code, str(error), exit_code=exit_code) from error
    except OSError as error:
        raise OperatorError("operator_io_failure", str(error), exit_code=75) from error
    except DashboardError as error:
        raise OperatorError(error.code, str(error)) from error
    return {**payload, "schema_version": _operator_schema(operation)}
