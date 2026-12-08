"""AR project lifecycle and run membership over the shared Glyph journal."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import tomllib

from .operator_glyph import OperatorError, append_record, operator_root, read_fold

__all__ = [
    "archive_project",
    "bind_run",
    "list_projects",
    "new_project",
    "show_project",
]


def list_projects(fold: dict[str, Any]) -> list[dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    memberships: dict[str, set[str]] = {}
    # All project lifecycle records for a project share the operator producer.
    for event in sorted(fold["extensions"], key=lambda row: row["seq"]):
        body = event["body"]
        if event["kind"] == "hillclimb:project":
            project_id = body["project_id"]
            rows[project_id] = {
                "project_id": project_id,
                "name": body["name"],
                "status": body["status"],
                "event_id": event["event_id"],
            }
        elif event["kind"] == "hillclimb:project_run":
            memberships.setdefault(body["project_id"], set()).add(event["run_id"])
    return [
        {**row, "run_ids": sorted(memberships.get(project_id, set()))}
        for project_id, row in sorted(
            rows.items(), key=lambda entry: (entry[1]["name"], entry[0])
        )
    ]


def show_project(
    fold: dict[str, Any], project_id: UUID, *, local: bool = False
) -> dict[str, Any]:
    project = next(
        (row for row in list_projects(fold) if row["project_id"] == str(project_id)),
        None,
    )
    if project is None:
        raise OperatorError("project_not_found", f"Unknown project {project_id}.")
    if local:
        config_path = operator_root() / "projects" / str(project_id) / "project.toml"
        try:
            with config_path.open("rb") as file:
                config = tomllib.load(file)
        except (UnicodeError, tomllib.TOMLDecodeError) as error:
            raise OperatorError(
                "project_config_invalid", f"Could not decode {config_path}: {error}"
            ) from error
        except OSError as error:
            raise OperatorError(
                "project_config_unavailable",
                f"Could not read {config_path}: {error}",
                exit_code=75,
            ) from error
        _validate_config_values(config, config_path)
        project.update(config_path=str(config_path), config=config)
    return project


def new_project(
    name: str,
    *,
    project_id: UUID | None = None,
    config_source: Path | None = None,
    config_text: str | None = None,
) -> dict[str, Any]:
    name = name.strip()
    if not name or len(name) > 120 or not name.isprintable():
        raise OperatorError(
            "project_name_invalid", "Use a printable project name of 1–120 characters."
        )
    project_id = project_id if project_id is not None else uuid4()
    config_path = operator_root() / "projects" / str(project_id) / "project.toml"
    _install_config(config_path, name=name, source=config_source, text=config_text)
    try:
        append_record(
            {
                "kind": "project",
                "project_id": str(project_id),
                "name": name,
                "status": "active",
            },
            operation_id=project_id,
        )
    except OperatorError as error:
        if error.code == "glyph_write_in_doubt":
            raise OperatorError(
                error.code,
                f"{error} Retry with --project-id {project_id}.",
                exit_code=75,
            ) from error
        raise
    return show_project(read_fold(include_runs=False), project_id, local=True)


def archive_project(project_id: UUID) -> dict[str, Any]:
    project = show_project(read_fold(include_runs=False), project_id)
    if project["status"] != "archived":
        append_record(
            {
                "kind": "project",
                "project_id": str(project_id),
                "name": project["name"],
                "status": "archived",
            },
            operation_id=project_id,
        )
    return show_project(read_fold(include_runs=False), project_id, local=True)


def _validate_config_values(config: dict[str, Any], path: Path | str) -> None:
    try:
        json.dumps(config, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise OperatorError(
            "project_config_invalid",
            f"{path} contains values outside the project data model.",
        ) from error


def _install_config(
    path: Path, *, name: str, source: Path | None, text: str | None
) -> None:
    if source is not None and text is not None:
        raise OperatorError(
            "project_config_invalid", "Supply one project configuration source."
        )
    if source is None and text is None:
        content = f'schema = "hillclimb.project.v1"\nname = {json.dumps(name, ensure_ascii=False)}\n'
    else:
        label = str(source) if source is not None else "Inline TOML"
        try:
            content = source.read_text(encoding="utf-8") if source is not None else text
            supplied = tomllib.loads(content)
        except (OSError, UnicodeError, TypeError, ValueError) as error:
            raise OperatorError(
                "project_config_invalid", f"Could not read {label}: {error}"
            ) from error
        if (
            supplied.get("schema") != "hillclimb.project.v1"
            or supplied.get("name") != name
        ):
            raise OperatorError(
                "project_config_invalid",
                f"{label} must use hillclimb.project.v1 and name {name!r}.",
            )
        _validate_config_values(supplied, label)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent
    ) as temporary:
        temporary.write(content)
        temporary.flush()
        os.fsync(temporary.fileno())
        try:
            os.link(temporary.name, path)
        except FileExistsError:
            try:
                old = path.read_text(encoding="utf-8")
            except (OSError, UnicodeError) as error:
                raise OperatorError(
                    "project_config_invalid", f"Could not read {path}: {error}"
                ) from error
            if old != content:
                raise OperatorError(
                    "project_conflict",
                    f"{path} already has different project configuration.",
                )


def bind_run(
    project_id: UUID | None,
    *,
    run_id: UUID,
    algorithm: str,
    directory: Path | None = None,
) -> None:
    if project_id is None:
        raise OperatorError("project_required", "Supply --project for an AR run.")
    project = show_project(read_fold(include_runs=False), project_id, local=True)
    if project["status"] != "active":
        raise OperatorError(
            "project_inactive", f"Project {project_id} is {project['status']}."
        )
    append_record(
        {
            "kind": "project_run",
            "project_id": str(project_id),
            "algorithm": algorithm,
            "run_directory": str(directory.resolve())
            if directory is not None
            else None,
        },
        operation_id=run_id,
        run_id=run_id,
    )
