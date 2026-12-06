"""Operator MCP lifecycle control (`run_control`) and checkpoint slicing (`run_fork`) handlers."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Optional, Union
from uuid import UUID

import tomllib

from ..client import Command, HillclimbError, Json
from ..logs import HttpClient
from ..request import Limits
from .failures import _mapping_to_toml
from .session import _TERMINAL_STATUSES, _RunSession, _new_run_id
from .tools_io import _derive_op_id
from .wire_ids import encode_wire_run_id

__all__ = ["_OperatorControlMixin", "_validate_operator_labels"]


def _validate_operator_labels(raw_labels: Mapping[object, object]) -> dict[str, str]:
    clean: dict[str, str] = {}
    for k, v in raw_labels.items():
        if not isinstance(k, str) or not k.strip() or not isinstance(v, str):
            raise ValueError("labels must map non-empty string keys to string values")
        if k.strip().lower().startswith("hillclimb."):
            raise ValueError(
                f"reserved_label_namespace: label key {k!r} uses reserved 'hillclimb.*' control namespace"
            )
        clean[k.strip()] = v
    return clean


class _OperatorControlMixin:
    """`run_control` and `run_fork` handlers mixed into `_ToolsMixin`."""

    _daemon: str

    def _resolve_session(
        self,
        *,
        run_id_value: Optional[object] = None,
        directory_value: Optional[object] = None,
    ) -> _RunSession:
        raise NotImplementedError

    def _tool_run_control(self, arguments: Mapping[str, object]) -> dict[str, object]:
        session = self._resolve_session(
            run_id_value=arguments.get("run_id"),
            directory_value=arguments.get("directory"),
        )
        action = str(arguments.get("action") or "")
        op_id = _derive_op_id(arguments.get("operation_id"))

        if action == "update_labels":
            raw_labels = arguments.get("labels")
            if not isinstance(raw_labels, Mapping):
                raise ValueError("update_labels requires a labels mapping")
            clean_labels = _validate_operator_labels(raw_labels)
            expected_rev = arguments.get("expected_revision")
            with session.lock:
                if expected_rev is not None and expected_rev != session.labels_revision:
                    raise ValueError(
                        f"labels_revision_conflict: expected {expected_rev}, current {session.labels_revision}"
                    )
                session.labels = clean_labels
                session.labels_revision += 1
                rev = session.labels_revision
            return {
                "run_id": encode_wire_run_id(UUID(session.run_id)),
                "action": "update_labels",
                "operation_id": str(op_id),
                "labels": clean_labels,
                "labels_revision": rev,
            }

        if action == "update_limits":
            raw_limits = arguments.get("limits")
            if not isinstance(raw_limits, Mapping) or not raw_limits:
                raise ValueError("update_limits requires a non-empty limits object")
            expected_rev = arguments.get("expected_revision")
            parsed_lim = Limits(
                cost_usd_max=raw_limits.get("cost_usd_max"),  # type: ignore[arg-type]
                wall_time_seconds_max=raw_limits.get("wall_time_seconds_max"),  # type: ignore[arg-type]
                tokens_max=raw_limits.get("tokens_max"),  # type: ignore[arg-type]
                evaluations_max=raw_limits.get("evaluations_max"),  # type: ignore[arg-type]
            )
            with session.lock:
                if expected_rev is not None and expected_rev != session.limits_revision:
                    raise ValueError(
                        f"limits_revision_conflict: expected {expected_rev}, current {session.limits_revision}"
                    )
                if parsed_lim.cost_usd_max is not None:
                    session.limits_overrides["cost_usd_max"] = parsed_lim.cost_usd_max
                if parsed_lim.wall_time_seconds_max is not None:
                    session.limits_overrides["wall_time_seconds_max"] = parsed_lim.wall_time_seconds_max
                session.limits_revision += 1
                rev = session.limits_revision
                overrides_copy = dict(session.limits_overrides)
            if parsed_lim.cost_usd_max_micros > 0 and session.autoresearch_session is None:
                with session.open_client() as client:
                    client.command(
                        Command.ADJUST_CAP,
                        value=parsed_lim.cost_usd_max_micros,
                        op_id=op_id,
                        enqueue=True,
                    )
            return {
                "run_id": encode_wire_run_id(UUID(session.run_id)),
                "action": "update_limits",
                "operation_id": str(op_id),
                "limits": overrides_copy,
                "limits_revision": rev,
            }

        if action == "cancel":
            if session.autoresearch_session is not None:
                receipt = session.autoresearch_session.handle_control("cancel")
                return {
                    "run_id": encode_wire_run_id(UUID(session.run_id)),
                    "action": "cancel",
                    "operation_id": str(op_id),
                    "state": "cancelled",
                    "receipt": receipt,
                }
            with session.open_client() as client:
                cur = dict(client.status())
                if str(cur.get("status") or "") not in _TERMINAL_STATUSES:
                    client.command(Command.CANCEL, op_id=op_id, enqueue=False)
                updated = dict(client.status())
            with session.lock:
                session.latest_status = updated
            return {
                "run_id": encode_wire_run_id(UUID(session.run_id)),
                "action": "cancel",
                "operation_id": str(op_id),
                "state": "cancelled",
            }

        if action not in {"pause", "resume", "steer_proposer", "inject_candidate", "algo_command"}:
            raise ValueError(f"Unsupported control action {action!r}")

        expected_epoch = arguments.get("expected_epoch")
        if expected_epoch is not None and (type(expected_epoch) is not int or expected_epoch < 0):
            raise ValueError("expected_epoch must be a non-negative integer")

        value: Optional[Union[str, int, Json]] = None
        if action == "pause":
            command = Command.PAUSE
        elif action == "resume":
            command = Command.RESUME
        elif action == "steer_proposer":
            note = arguments.get("note")
            if not isinstance(note, str) or not note.strip() or len(note) > 4096:
                raise ValueError("steer_proposer requires a non-empty note <= 4096 chars")
            command = Command.STEER_PROPOSER
            value = {"note": note, "next_proposals": arguments.get("next_proposals")}
        elif action == "algo_command":
            algo_cmd = arguments.get("algo_command")
            if not isinstance(algo_cmd, str) or not algo_cmd.strip():
                raise ValueError("algo_command requires a non-empty algo_command name")
            raw_payload = arguments.get("payload")
            algo_payload = dict(raw_payload) if isinstance(raw_payload, Mapping) else {}
            command = Command.ALGO
            value = {algo_cmd.strip(): algo_payload}
        else:
            parent_id = arguments.get("parent_id")
            intervention = arguments.get("intervention")
            if not isinstance(parent_id, str) or not parent_id.strip():
                raise ValueError("inject_candidate requires a non-empty parent_id")
            if not isinstance(intervention, Mapping) or not intervention:
                raise ValueError("inject_candidate requires a non-empty intervention object")
            command = Command.INJECT_CANDIDATE
            value = {"parent_id": parent_id, "intervention": dict(intervention)}

        if session.autoresearch_session is not None:
            receipt = session.autoresearch_session.handle_control(action)
            return {
                "run_id": encode_wire_run_id(UUID(session.run_id)),
                "action": action,
                "operation_id": str(op_id),
                "receipt": receipt,
            }

        with session.open_client() as client:
            receipt = dict(
                client.command(
                    command,
                    value=value,
                    op_id=op_id,
                    expected_epoch=expected_epoch,
                    enqueue=True,
                )
            )
        return {
            "run_id": encode_wire_run_id(UUID(session.run_id)),
            "action": action,
            "operation_id": str(op_id),
            "receipt": receipt,
        }

    def _tool_run_fork(self, arguments: Mapping[str, object]) -> dict[str, object]:
        session = self._resolve_session(
            run_id_value=arguments.get("run_id"),
            directory_value=arguments.get("directory"),
        )
        if session.autoresearch_session is not None:
            raise HillclimbError(
                "run_fork is not supported for in-process autoresearch sessions; "
                "use a daemon-backed run for checkpoint slicing"
            )
        at_seq = arguments.get("at_seq")
        if at_seq is not None and (type(at_seq) is not int or at_seq < 0):
            raise ValueError("at_seq must be a non-negative integer")

        raw_intervention = arguments.get("intervention")
        intervention_obj: Optional[dict[str, object]] = None
        intervention_path: Optional[Path] = None
        if isinstance(raw_intervention, str):
            intervention_path = Path(raw_intervention).expanduser().resolve()
            with intervention_path.open("rb") as stream:
                intervention_obj = tomllib.load(stream)
        elif isinstance(raw_intervention, Mapping):
            intervention_obj = dict(raw_intervention)
        elif raw_intervention is not None:
            raise ValueError("intervention must be an object or TOML file path")

        proposal = bool(arguments.get("proposal", intervention_obj is not None or at_seq is not None))
        dest_raw = arguments.get("destination")

        with session.open_client() as client:
            status = dict(client.status())
            run_dir = session.directory or (
                Path(str(status["directory"])) if status.get("directory") else None
            )
            if dest_raw is not None:
                dest_dir = Path(str(dest_raw)).expanduser().resolve()
            else:
                home = Path(os.environ.get("HILLCLIMB_HOME", Path.home() / ".hillclimb"))
                dest_dir = (home / "runs" / f"fork-{_new_run_id()}").resolve()

            if (
                at_seq is not None
                and run_dir is not None
                and (run_dir / "ledger.sqlite").is_file()
                and session.base_url is None
            ):
                with ExitStack() as stack:
                    args = [
                        self._daemon,
                        "slice-proposal" if proposal else "slice",
                        "--from",
                        str(run_dir),
                        "--to",
                        str(dest_dir),
                    ]
                    if proposal:
                        args.extend(("--at-seq", str(at_seq)))
                    if intervention_path is not None:
                        args.extend(("--intervention", str(intervention_path)))
                    elif intervention_obj is not None:
                        tmp_dir = stack.enter_context(tempfile.TemporaryDirectory())
                        tmp_toml = Path(tmp_dir) / "intervention.toml"
                        tmp_toml.write_text(_mapping_to_toml(intervention_obj), encoding="utf-8")
                        args.extend(("--intervention", str(tmp_toml)))
                    completed = subprocess.run(args, capture_output=True, text=True, check=True)
                    return dict(json.loads(completed.stdout))

            if isinstance(client, HttpClient):
                return dict(
                    client.slice(
                        dest_dir, proposal=proposal, intervention=intervention_obj, at_seq=at_seq
                    )
                )
            return dict(client.slice(dest_dir, proposal=proposal, intervention=intervention_obj))
