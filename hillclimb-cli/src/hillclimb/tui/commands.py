"""Typed OperatorCommand discriminated union and fail-closed parser/dispatcher.

Follows SynthStyle:
- `contracts_survive_transport` (#9): parse once at the UI edge into frozen typed commands.
- `progress_requires_receipts` (#11): every control mutation returns a `CommandReceipt`.
- `no_error_swallow` (#3): HTTP / validation failures raise `HillclimbError` with causal context.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Optional, Protocol, Union

from ..client import HillclimbError
from .models import CommandReceipt

__all__ = [
    "CancelRunCmd",
    "CiteEvidenceCmd",
    "CloudBackendCmd",
    "CompactAgentCmd",
    "ContextAgentCmd",
    "DevModeCmd",
    "ExportDashboardCmd",
    "LaunchCmd",
    "LoginCmd",
    "OpenEvidenceCmd",
    "OpenRunCmd",
    "OperatorCommand",
    "PauseRunCmd",
    "ResetAgentCmd",
    "ResumeRunCmd",
    "ShowMcpCmd",
    "SteerRunCmd",
    "SwitchModelCmd",
    "ToggleDashboardCmd",
    "VersionCmd",
    "execute_lifecycle_command",
    "parse_operator_command",
]


@dataclass(frozen=True, slots=True)
class PauseRunCmd:
    pass


@dataclass(frozen=True, slots=True)
class ResumeRunCmd:
    pass


@dataclass(frozen=True, slots=True)
class CancelRunCmd:
    pass


@dataclass(frozen=True, slots=True)
class SteerRunCmd:
    message: str
    recipient: str = "run"


@dataclass(frozen=True, slots=True)
class LoginCmd:
    device: bool = False


@dataclass(frozen=True, slots=True)
class LaunchCmd:
    raw_line: str


@dataclass(frozen=True, slots=True)
class OpenRunCmd:
    run_reference: str


@dataclass(frozen=True, slots=True)
class OpenEvidenceCmd:
    raw_args: str


@dataclass(frozen=True, slots=True)
class CiteEvidenceCmd:
    draft: str = ""


@dataclass(frozen=True, slots=True)
class ExportDashboardCmd:
    pass


@dataclass(frozen=True, slots=True)
class ToggleDashboardCmd:
    pass


@dataclass(frozen=True, slots=True)
class SwitchModelCmd:
    model: Optional[str] = None


@dataclass(frozen=True, slots=True)
class ShowMcpCmd:
    pass


@dataclass(frozen=True, slots=True)
class ResetAgentCmd:
    pass


@dataclass(frozen=True, slots=True)
class CompactAgentCmd:
    pass


@dataclass(frozen=True, slots=True)
class ContextAgentCmd:
    expanded: bool = False


@dataclass(frozen=True, slots=True)
class VersionCmd:
    pass


@dataclass(frozen=True, slots=True)
class DevModeCmd:
    action: str = "status"


@dataclass(frozen=True, slots=True)
class CloudBackendCmd:
    target: Optional[str] = None
    auth_token_env: Optional[str] = None


OperatorCommand = Union[
    PauseRunCmd,
    ResumeRunCmd,
    CancelRunCmd,
    SteerRunCmd,
    LoginCmd,
    LaunchCmd,
    OpenRunCmd,
    OpenEvidenceCmd,
    CiteEvidenceCmd,
    ExportDashboardCmd,
    ToggleDashboardCmd,
    SwitchModelCmd,
    ShowMcpCmd,
    ResetAgentCmd,
    CompactAgentCmd,
    ContextAgentCmd,
    VersionCmd,
    DevModeCmd,
    CloudBackendCmd,
]


class RunControlTarget(Protocol):
    """Minimal control interface satisfied by `SynthV1RunSource`."""

    @property
    def run_id(self) -> str: ...

    def control_run(self, action: str) -> dict[str, Any]: ...

    def read_control_state(self) -> Optional[dict[str, Any]]: ...

    def send_message(self, text: str, *, recipient: str = "run") -> dict[str, Any]: ...


def parse_operator_command(line: str) -> Optional[OperatorCommand]:
    """Parse a slash command from the TUI Operator bar into a typed `OperatorCommand`."""
    stripped = line.strip()
    if not stripped.startswith("/"):
        return None
    parts = stripped.split(maxsplit=1)
    verb = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if verb == "/pause":
        return PauseRunCmd()
    if verb == "/resume":
        return ResumeRunCmd()
    if verb == "/cancel":
        return CancelRunCmd()
    if verb == "/steer":
        if not arg:
            raise ValueError("usage: /steer <guidance message>")
        return SteerRunCmd(message=arg)
    if verb == "/login":
        tokens = arg.lower().split()
        return LoginCmd(device="--device" in tokens)
    if verb == "/launch":
        return LaunchCmd(raw_line=stripped)
    if verb == "/open":
        if len(arg.split()) != 1:
            raise ValueError("usage: /open <source:run_id>")
        return OpenRunCmd(run_reference=arg)
    if verb == "/evidence":
        if not arg:
            raise ValueError(
                "usage: /evidence [run=<id>] [worker=<id>] [stream=<name>] "
                "[cursor=<n>] [node=<id>] [artifact=<name>] [--follow]"
            )
        return OpenEvidenceCmd(raw_args=arg)
    if verb == "/cite":
        return CiteEvidenceCmd(draft=arg)
    if verb == "/export":
        return ExportDashboardCmd()
    if verb == "/dashboard":
        return ToggleDashboardCmd()
    if verb in {"/model", "/models"}:
        return SwitchModelCmd(model=arg or None)
    if verb == "/mcp":
        return ShowMcpCmd()
    if verb == "/compact":
        if arg:
            raise ValueError("usage: /compact")
        return CompactAgentCmd()
    if verb == "/context":
        if arg.lower() not in ("", "all"):
            raise ValueError("usage: /context [all]")
        return ContextAgentCmd(expanded=bool(arg))
    if verb == "/version":
        if arg:
            raise ValueError("usage: /version")
        return VersionCmd()
    if verb == "/dev":
        tokens = arg.split()
        if not tokens:
            return DevModeCmd(action="status")
        sub = tokens[0].lower()
        if sub in {"on", "off", "status"} and len(tokens) == 1:
            return DevModeCmd(action=sub)
        if sub in {"backend", "cloud"}:
            target = tokens[1] if len(tokens) >= 2 else None
            auth_env = tokens[2] if len(tokens) >= 3 else None
            if len(tokens) > 3:
                raise ValueError("usage: /dev backend [prod|staging|slotN|url] [auth_token_env]")
            return CloudBackendCmd(target=target, auth_token_env=auth_env)
        raise ValueError("usage: /dev [on|off|status|backend [prod|staging|slotN|url]]")
    if verb in {"/backend", "/cloud-backend"}:
        tokens = arg.split()
        if not tokens or (len(tokens) == 1 and tokens[0].lower() in {"list", "status"}):
            return CloudBackendCmd(target=None)
        if len(tokens) > 2:
            raise ValueError("usage: /backend [list|prod|staging|slotN|url] [auth_token_env]")
        return CloudBackendCmd(target=tokens[0], auth_token_env=tokens[1] if len(tokens) == 2 else None)
    if verb == "/reset":
        return ResetAgentCmd()
    if verb == "/autoresearch":
        sub = arg.lower()
        if sub in {"pause", "off"}:
            return PauseRunCmd()
        if sub == "resume":
            return ResumeRunCmd()
        if sub in {"cancel", "stop", "finalize"}:
            return CancelRunCmd()
        if sub == "export":
            return ExportDashboardCmd()
        if sub == "dashboard":
            return ToggleDashboardCmd()
        if arg:
            return SteerRunCmd(message=arg)
        raise ValueError("usage: /autoresearch <pause|resume|dashboard|export|finalize|guidance>")
    return None


def _lifecycle_receipt(action: str, target: RunControlTarget) -> CommandReceipt:
    doc = target.control_run(action)
    control = doc.get("control")
    control = control if isinstance(control, Mapping) and control.get("command") == action else {}
    op_id = str(control.get("operation_id") or doc.get("operation_id") or "") or None
    state = str(doc.get("state") or "unknown")
    compact_receipt = state in {"accepted", "noop"} or (state == "in_doubt" and not control and not op_id)
    request_status = state if compact_receipt else control.get("state")
    run_state = None if compact_receipt or state == "unknown" else state
    observation = doc
    if request_status == "accepted" and run_state is None and op_id:
        current = target.read_control_state()
        current_control = current.get("control") if current is not None else None
        if (current is not None and isinstance(current_control, Mapping) and current_control.get("operation_id") == op_id
                and current_control.get("command") == action and isinstance(current.get("state"), str)):
            observation = current
            run_state = current["state"]

    pause = observation.get("pause")
    pause_pending = None
    if run_state == "paused" and isinstance(pause, Mapping) and "drained_at_ms" in pause:
        pause_pending = pause["drained_at_ms"] is None
    execution_closed = observation.get("execution_closed")
    accounting_final = observation.get("accounting_final")
    cleanup_complete = observation.get("cleanup_complete")

    if request_status == "noop":
        detail = f"{target.run_id} · {doc.get('reason') or 'No change'}"
    elif request_status == "in_doubt":
        detail = f"{action.capitalize()} request unconfirmed for {target.run_id} · {doc.get('reason') or 'Check the run state'}"
    elif action == "cancel" and run_state in {"in_doubt", "cancelled"}:
        if run_state == "cancelled" and execution_closed is True:
            detail = f"Cancelled run {target.run_id}"
        else:
            detail = f"Cancellation for {target.run_id} · Run state {run_state.replace('_', ' ')}"
        for closed, label in (
            (execution_closed, "Worker shutdown unconfirmed"),
            (accounting_final, "Accounting pending"),
            (cleanup_complete, "Cleanup unconfirmed"),
        ):
            if closed is False:
                detail += f" · {label}"
    elif request_status == "accepted":
        label = "Waiting for admitted work to finish" if pause_pending else f"Run state {run_state or 'unconfirmed'}"
        detail = f"{action.capitalize()} accepted for {target.run_id} · {label}"
    else:
        detail = f"{action.capitalize()} requested for {target.run_id} ({state})"

    status = state
    if action == "cancel" and request_status == "accepted" and run_state in {"queued", "pending", "running", "paused"}:
        status = "cancelling"
    return CommandReceipt(
        command=f"/{action}", status=status, detail=detail, operation_id=op_id,
        request_status=request_status if isinstance(request_status, str) else None,
        run_state=run_state, pause_pending=pause_pending,
        execution_closed=execution_closed if isinstance(execution_closed, bool) else None,
        accounting_final=accounting_final if isinstance(accounting_final, bool) else None,
        cleanup_complete=cleanup_complete if isinstance(cleanup_complete, bool) else None,
    )


def execute_lifecycle_command(
    cmd: Union[PauseRunCmd, ResumeRunCmd, CancelRunCmd, SteerRunCmd],
    target: RunControlTarget,
) -> CommandReceipt:
    """Execute a lifecycle/steering command against a `RunControlTarget` and return a receipt."""
    if isinstance(cmd, PauseRunCmd):
        return _lifecycle_receipt("pause", target)
    if isinstance(cmd, ResumeRunCmd):
        return _lifecycle_receipt("resume", target)
    if isinstance(cmd, CancelRunCmd):
        return _lifecycle_receipt("cancel", target)
    if isinstance(cmd, SteerRunCmd):
        doc = target.send_message(cmd.message) if cmd.recipient == "run" else target.send_message(
            cmd.message, recipient=cmd.recipient,
        )
        msg_id = str(doc.get("message_id") or "") or None
        return CommandReceipt(
            command="/steer",
            status="sent",
            detail=f"directive accepted for {cmd.recipient} in {target.run_id}",
            operation_id=msg_id,
        )
    raise HillclimbError(f"Unsupported lifecycle command: {cmd!r}")
