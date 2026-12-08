"""Resolve the local AR operator Glyph authority and replay its extension fold."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import tempfile
from collections import defaultdict
from collections.abc import Iterator, Mapping
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any
from uuid import UUID

from .autoresearch.temper_operator import TEMPER_GLYPH_FILE
from .client import Run
from .launcher import default_daemon
from .typed_errors import ErrorCode

__all__ = [
    "OperatorError",
    "append_record",
    "fold_snapshot",
    "operator_root",
    "read_fold",
    "reserve_consult",
]

_TIMEOUT_SECONDS = 30


class OperatorError(Exception):
    def __init__(self, code: str, message: str, *, exit_code: int = 2, next_action: str | None = None):
        super().__init__(message)
        self.code = code
        self.exit_code = exit_code
        self.next_action = next_action


GLYPH_INSTALL_ACTION = (
    "pip install 'synth-hillclimb[project]' (or uv tool install 'synth-hillclimb[project]' "
    "--with-executables-from synth-glyph) so `glyph` is on PATH; then retry"
)


def operator_root() -> Path:
    return (
        Path(os.environ.get("HILLCLIMB_HOME", Path.home() / ".hillclimb")).expanduser()
        / "operator"
    )


def _invoke(argv: list[str], *, input_text: str | None = None) -> str:
    try:
        result = subprocess.run(
            argv,
            input=input_text,
            stdin=subprocess.DEVNULL if input_text is None else None,
            capture_output=True,
            text=True,
            timeout=_TIMEOUT_SECONDS,
            check=False,
        )
    except FileNotFoundError as error:
        # A missing executable is an install fault, never transient: exit 2, not 75.
        raise OperatorError(
            ErrorCode.GLYPH_DEPENDENCY_MISSING,
            f"{argv[0]} is not on PATH; AR projects need the Glyph CLI.",
            exit_code=2,
            next_action=GLYPH_INSTALL_ACTION,
        ) from error
    except subprocess.TimeoutExpired as error:
        code = (
            "glyph_write_in_doubt" if input_text is not None else "glyph_read_timeout"
        )
        raise OperatorError(
            code, f"{argv[0]} {argv[1]} timed out.", exit_code=75
        ) from error
    except OSError as error:
        raise OperatorError(
            "glyph_io_failure", f"Could not run {argv[0]}: {error}", exit_code=75
        ) from error
    if result.returncode != 0:
        if argv[1] == "operator-glyph" and argv[2] in {"append", "reserve-consult"}:
            code, _, message = result.stderr.strip().partition(":")
            if result.returncode not in (2, 75) or not code.startswith(
                ("glyph_", "project_", "consult_")
            ):
                raise OperatorError(
                    "glyph_bridge_failed", result.stderr.strip(), exit_code=75
                )
            raise OperatorError(code, message.strip(), exit_code=result.returncode)
        raise OperatorError("glyph_replay_failed", result.stderr.strip(), exit_code=75)
    return result.stdout


def _decode_fold(encoded: str) -> dict[str, Any]:
    try:
        decoded = json.loads(encoded)
    except ValueError as error:
        raise OperatorError(
            "glyph_fold_invalid", "Glyph replay returned malformed JSON."
        ) from error
    if not isinstance(decoded, dict) or not isinstance(decoded.get("extensions"), list):
        raise OperatorError(
            "glyph_fold_invalid", "Glyph replay omitted its extensions list."
        )
    return decoded


def _private_run_locations(database: Path) -> dict[str, Path]:
    try:
        uri = f"{database.resolve().as_uri()}?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as conn:
            if not conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'operator_run_locations'"
            ).fetchone():
                return {}
            return {
                key: Path(directory)
                for key, directory in conn.execute(
                    "SELECT run_id, directory FROM operator_run_locations"
                )
            }
    except sqlite3.Error as error:
        raise OperatorError(
            "project_run_location_unavailable", str(error), exit_code=75
        ) from error


def _run_lines(recording: Path, run: str) -> list[str]:
    kept: list[str] = []
    with recording.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                event = json.loads(line)
            except ValueError as error:
                raise OperatorError(
                    "glyph_record_invalid", f"Invalid Temper Glyph record in {recording}."
                ) from error
            if isinstance(event, dict) and event.get("run_id") == run:
                kept.append(line if line.endswith("\n") else line + "\n")
    return kept


def read_fold(
    stream: Path | None = None, *, include_runs: bool = True
) -> dict[str, Any]:
    """Replay explicit recording or the default local operator journal."""
    if stream is not None:
        if not stream.exists():
            raise OperatorError(
                "glyph_stream_missing", f"Glyph recording does not exist: {stream}"
            )
        return _decode_fold(
            _invoke(["glyph", "replay", str(stream.resolve()), "--format", "json"])
        )

    database = operator_root() / "glyph.sqlite"
    snapshot: dict[str, Any] = {
        "schema": "synth.glyph.fold.v1",
        "run_id": None,
        "extensions": [],
        "records": {},
        "watermark": 0,
    }
    if not database.exists():
        return snapshot
    ndjson = _invoke([default_daemon(), "operator-glyph", "replay", str(database)])
    by_run: dict[str, list[str]] = defaultdict(list)
    memberships: dict[str, dict[str, Any]] = {}
    try:
        for line in ndjson.splitlines(keepends=True):
            event = json.loads(line)
            run_id = event["run_id"]
            by_run[run_id].append(line)
            if event["kind"] == "hillclimb:project_run":
                memberships[run_id] = event["body"]
    except (KeyError, TypeError, ValueError) as error:
        raise OperatorError(
            "glyph_record_invalid", "The operator journal returned an invalid record."
        ) from error
    run_locations = _private_run_locations(database) if include_runs else {}
    with tempfile.TemporaryDirectory(prefix="hillclimb-glyph-") as directory:
        recording = Path(directory) / "operator.ndjson"
        for run in sorted(by_run):
            membership = memberships.get(run)
            lines = by_run[run]
            if include_runs and membership is not None:
                run_directory = Run.locate(UUID(run), run_locations.get(run)).directory
                if (run_directory / "ledger.sqlite").is_file():
                    exported = _invoke(
                        [
                            default_daemon(),
                            "operator-glyph",
                            "replay-run",
                            str(run_directory),
                        ]
                    )
                    lines.append(exported)
                elif (run_directory / TEMPER_GLYPH_FILE).is_file():
                    # A Temper-path AR run keeps its Glyph recording beside its events. A
                    # directory reused by a later run holds that run's records: keep only ours.
                    lines.extend(_run_lines(run_directory / TEMPER_GLYPH_FILE, run))
            recording.write_text("".join(lines), encoding="utf-8")
            fold = _decode_fold(
                _invoke(["glyph", "replay", str(recording), "--format", "json"])
            )
            if membership is not None:
                project_id = membership["project_id"]
                for event in fold["extensions"]:
                    if event["kind"].startswith("hillclimb:"):
                        event["body"].setdefault("project_id", project_id)
                if fold["records"]:
                    snapshot.setdefault("record_projects", {}).update(
                        dict.fromkeys(fold["records"], project_id)
                    )
            snapshot["extensions"].extend(fold["extensions"])
            snapshot["records"].update(fold["records"])
            snapshot["watermark"] += fold["watermark"]
    return snapshot


@contextmanager
def fold_snapshot(stream: Path | None = None) -> Iterator[Path]:
    """Provide a derived fold file for the duration of a foreground reader."""
    with tempfile.TemporaryDirectory(prefix="hillclimb-fold-") as directory:
        path = Path(directory) / "fold.json"
        path.write_text(json.dumps(read_fold(stream)), encoding="utf-8")
        yield path


def append_record(
    record: Mapping[str, Any],
    *,
    operation_id: UUID,
    run_id: UUID | None = None,
    database: Path | None = None,
) -> UUID:
    """Commit an operator event with the Rust Glyph journal (default: the local operator store)."""
    if database is None:
        root = operator_root()
        root.mkdir(parents=True, exist_ok=True)
        database = root / "glyph.sqlite"
    output = _invoke(
        [default_daemon(), "operator-glyph", "append", str(database)],
        input_text=json.dumps(
            {
                "operation_id": str(operation_id),
                "run_id": str(run_id) if run_id else None,
                "record": record,
            },
            allow_nan=False,
        ),
    )
    try:
        return UUID(output.strip())
    except ValueError as error:
        raise OperatorError(
            "glyph_write_in_doubt",
            "Glyph journal returned no valid event ID.",
            exit_code=75,
        ) from error


def reserve_consult(project_id: UUID, *, run_id: UUID, call_id: UUID, calls_max: int) -> bool:
    """Reserve a consult before dispatch. A replay may confirm custody without dispatch authority."""
    output = _invoke(
        [default_daemon(), "operator-glyph", "reserve-consult", str(operator_root() / "glyph.sqlite")],
        input_text=json.dumps({
            "project_id": str(project_id),
            "run_id": str(run_id),
            "call_id": str(call_id),
            "calls_max": calls_max,
        }),
    )
    try:
        receipt = json.loads(output)
        if type(receipt["new"]) is not bool:
            raise ValueError("missing consult reservation disposition")
        UUID(receipt["event_id"])
    except (KeyError, TypeError, ValueError) as error:
        raise OperatorError("glyph_write_in_doubt", "Malformed consult reservation receipt.", exit_code=75) from error
    return receipt["new"]
