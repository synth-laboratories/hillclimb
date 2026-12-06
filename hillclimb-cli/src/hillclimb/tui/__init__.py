"""Hillclimb TUI package — unified client/server operator cockpit.

Re-exports the public `hillclimb.tui` interface from `app.py` alongside the
structured SynthStyle `models`, `commands`, and `sections` submodules.
"""

from __future__ import annotations

from . import app as _app
from .app import *  # noqa: F401, F403
from .agent_session import (
    AgentProviderRoute,
    PiAgentSession,
    list_available_agent_models,
    resolve_agent_route,
)
from .cloud_backends import (
    CloudBackendResolution,
    CloudBackendTarget,
    discover_cloud_backends,
    resolve_cloud_backend,
)
from .commands import (
    CancelRunCmd,
    CiteEvidenceCmd,
    CloudBackendCmd,
    CompactAgentCmd,
    ContextAgentCmd,
    DevModeCmd,
    ExportDashboardCmd,
    LaunchCmd,
    LoginCmd,
    OpenEvidenceCmd,
    OpenRunCmd,
    OperatorCommand,
    PauseRunCmd,
    ResetAgentCmd,
    ResumeRunCmd,
    ShowMcpCmd,
    SteerRunCmd,
    SwitchModelCmd,
    ToggleDashboardCmd,
    VersionCmd,
    execute_lifecycle_command,
    parse_operator_command,
)
from .evidence import (
    EvidenceTarget,
    format_evidence_citation,
    parse_evidence_reference,
    render_evidence_lines,
)
from .mcp_bridge import TuiClientHooks, TuiMcpBridge
from .models import CommandReceipt, Measurement, MeasurementStatus, TemperSummary, UiClockState
from .pi_mode import (
    PiLedgerRow,
    compute_marginal_confidence,
    export_live_html_dashboard,
    extract_pi_ledger_rows,
    render_pi_ledger_lines,
)
from .sections import compute_cache_hit_pct, render_model_economics_rows, render_temper_strip

__all__ = [
    *_app.__all__,
    "AgentProviderRoute",
    "CancelRunCmd",
    "CiteEvidenceCmd",
    "CloudBackendCmd",
    "CloudBackendResolution",
    "CloudBackendTarget",
    "CompactAgentCmd",
    "ContextAgentCmd",
    "CommandReceipt",
    "DevModeCmd",
    "EvidenceTarget",
    "ExportDashboardCmd",
    "LaunchCmd",
    "LoginCmd",
    "Measurement",
    "MeasurementStatus",
    "OpenEvidenceCmd",
    "OpenRunCmd",
    "OperatorCommand",
    "PauseRunCmd",
    "PiAgentSession",
    "PiLedgerRow",
    "ResetAgentCmd",
    "ResumeRunCmd",
    "ShowMcpCmd",
    "SteerRunCmd",
    "SwitchModelCmd",
    "TemperSummary",
    "ToggleDashboardCmd",
    "VersionCmd",
    "TuiClientHooks",
    "TuiMcpBridge",
    "UiClockState",
    "compute_cache_hit_pct",
    "compute_marginal_confidence",
    "discover_cloud_backends",
    "execute_lifecycle_command",
    "export_live_html_dashboard",
    "extract_pi_ledger_rows",
    "format_evidence_citation",
    "list_available_agent_models",
    "parse_evidence_reference",
    "parse_operator_command",
    "render_evidence_lines",
    "render_model_economics_rows",
    "render_pi_ledger_lines",
    "render_temper_strip",
    "resolve_agent_route",
    "resolve_cloud_backend",
]
