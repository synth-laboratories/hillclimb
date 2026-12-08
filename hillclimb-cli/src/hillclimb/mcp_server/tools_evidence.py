"""Operator MCP handlers for `read_research_log` and `compare_runs`, plus the run-scope guard."""

from __future__ import annotations

import threading
from collections.abc import Mapping
from pathlib import Path
from uuid import UUID

from .evidence import (
    DEFAULT_RESEARCH_LOG_PAGE_LINES,
    EvidenceRefusal,
    EvidenceRefusalCode,
    compare_runs_document,
    observe_local_run,
    read_research_log_document,
    refuse_directory_of_other_run,
)
from .session import _parse_uuid, _RunSession
from .wire_ids import encode_wire_output_id, encode_wire_run_id

__all__ = ["_OperatorEvidenceMixin"]

_MIN_COMPARE_RUNS = 2
_MAX_COMPARE_RUNS = 6


def _session_run_dir(session: _RunSession) -> Path | None:
    if session.directory is not None:
        return session.directory
    ar = session.autoresearch_session
    if ar is not None and getattr(ar, "directory", None) is not None:
        return Path(ar.directory)
    if session.run is not None:
        return session.run.directory
    return None


class _OperatorEvidenceMixin:
    """Bounded evidence readers that refuse runs outside the server's scope."""

    _state_lock: threading.Lock
    _runs: dict[str, _RunSession]
    _scope_run_id: str | None

    def _resolve_session(
        self,
        *,
        run_id_value: object | None = None,
        directory_value: object | None = None,
    ) -> _RunSession:
        raise NotImplementedError

    def _scoped_session(
        self,
        *,
        run_id_value: object | None,
        directory_value: object | None,
    ) -> _RunSession:
        """Resolve a session, refusing runs outside a bound server's scope and foreign directories."""
        requested: UUID | None = None
        if run_id_value is not None:
            requested = _parse_uuid(run_id_value, field_name="run_id")
            if self._scope_run_id is not None and str(requested) != self._scope_run_id:
                raise EvidenceRefusal(
                    EvidenceRefusalCode.RUN_OUT_OF_SCOPE,
                    f"this MCP server is bound to run {encode_wire_run_id(UUID(self._scope_run_id))}; "
                    f"run {encode_wire_run_id(requested)} is outside its scope",
                    "Omit run_id to read the bound run, or connect an MCP server started for the other run.",
                    encode_wire_run_id(requested),
                )
            if directory_value is not None:
                refuse_directory_of_other_run(requested, Path(str(directory_value)).expanduser().resolve())
        return self._resolve_session(run_id_value=run_id_value, directory_value=directory_value)

    def _refuse_foreign_output(self, session: _RunSession, output_id: str, candidate_names: tuple[str, ...]) -> None:
        """Refuse an `output_id` that names an output of another tracked run."""
        with self._state_lock:
            others = [key for key in self._runs if key != session.run_id]
        for other in others:
            other_uuid = UUID(other)
            if any(encode_wire_output_id(other_uuid, name) == output_id for name in candidate_names):
                raise EvidenceRefusal(
                    EvidenceRefusalCode.CROSS_RUN_OUTPUT_REFUSED,
                    f"output {output_id} belongs to run {encode_wire_run_id(other_uuid)}, "
                    f"not {encode_wire_run_id(UUID(session.run_id))}",
                    "Pass the run_id that listed this output_id.",
                    encode_wire_run_id(UUID(session.run_id)),
                )

    def _tool_read_research_log(self, arguments: Mapping[str, object]) -> dict[str, object]:
        session = self._scoped_session(
            run_id_value=arguments.get("run_id"),
            directory_value=arguments.get("directory"),
        )
        include_failures = arguments.get("include_failures", True)
        if type(include_failures) is not bool:
            raise ValueError("include_failures must be a boolean")
        limit = arguments.get("limit", DEFAULT_RESEARCH_LOG_PAGE_LINES)
        return read_research_log_document(
            UUID(session.run_id),
            _session_run_dir(session),
            cursor=arguments.get("cursor"),
            limit=limit if type(limit) is int else -1,
            include_failures=include_failures,
        )

    def _tool_compare_runs(self, arguments: Mapping[str, object]) -> dict[str, object]:
        raw_ids = arguments.get("run_ids")
        if (
            not isinstance(raw_ids, list)
            or not _MIN_COMPARE_RUNS <= len(raw_ids) <= _MAX_COMPARE_RUNS
            or not all(isinstance(item, str) and item.strip() for item in raw_ids)
        ):
            raise ValueError(
                f"run_ids must be an array of {_MIN_COMPARE_RUNS} to {_MAX_COMPARE_RUNS} non-empty run ID strings"
            )
        observed = []
        seen: set[str] = set()
        for raw in raw_ids:
            session = self._scoped_session(run_id_value=raw, directory_value=None)
            if session.run_id in seen:
                raise ValueError(f"run_ids repeats run {encode_wire_run_id(UUID(session.run_id))}")
            seen.add(session.run_id)
            run_uuid = UUID(session.run_id)
            observed.append((run_uuid, observe_local_run(run_uuid, _session_run_dir(session))))
        return compare_runs_document(observed)
