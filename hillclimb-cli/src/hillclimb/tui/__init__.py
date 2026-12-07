"""Hillclimb TUI package — unified client/server operator cockpit.

Re-exports the public `hillclimb.tui` interface from `app.py` alongside the
structured SynthStyle `models`, `commands`, and `sections` submodules.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

# Import presenter modules only when their public name is requested.
_EXPORTS_BY_MODULE = {
    "agent_session": (
        "AgentProviderRoute",
        "PiAgentSession",
        "list_available_agent_models",
        "resolve_agent_route",
    ),
    "app": (
        "Board",
        "Divider",
        "PaneAnsiMemo",
        "RunStreamSupervisor",
        "TemperBoxTickEvaluator",
        "TuiController",
        "TuiSessionState",
        "UiMailbox",
        "apply_sse_stream_frame",
        "attach",
        "derive_operator_osc7501_state",
        "attach_synth_v1",
        "board",
        "fleet_tui",
    ),
    "cloud_backends": (
        "CloudBackendResolution",
        "CloudBackendTarget",
        "discover_cloud_backends",
        "resolve_cloud_backend",
    ),
    "commands": (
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
    ),
    "evidence": (
        "EvidenceTarget",
        "format_evidence_citation",
        "parse_evidence_reference",
        "render_evidence_lines",
    ),
    "mcp_bridge": (
        "TuiClientHooks",
        "TuiMcpBridge",
    ),
    "models": (
        "CommandReceipt",
        "Measurement",
        "MeasurementStatus",
        "TemperSummary",
        "UiClockState",
    ),
    "pi_mode": (
        "PiLedgerRow",
        "compute_marginal_confidence",
        "export_live_html_dashboard",
        "extract_pi_ledger_rows",
        "render_pi_ledger_lines",
    ),
    "sections": (
        "compute_cache_hit_pct",
        "render_model_economics_rows",
        "render_temper_strip",
    ),
}
_EXPORTS = {
    name: module for module, names in _EXPORTS_BY_MODULE.items() for name in names
}
__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        return getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *_EXPORTS})
