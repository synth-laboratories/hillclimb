"""Optional Rex workspace integration for the Hillclimb operator."""

from __future__ import annotations

from .panels import REX_PANEL_VIEWS, RexPanelError, RexPanels, format_rex_pane_label
from .protocol import (
    OSC7501_STATES,
    Osc7501Emitter,
    Osc7501State,
    Osc7577Emitter,
    format_operator_tab_label,
    format_osc2_title,
    format_osc7501_clear,
    format_osc7501_status,
    format_osc7577_clear,
    format_osc7577_resume,
    format_viewer_pane_label,
    parse_osc7501_status,
    parse_osc7577_resume,
    sanitize_terminal_label,
    short_run_id,
    write_osc_sequence,
)

__all__ = [
    "OSC7501_STATES",
    "Osc7501Emitter",
    "Osc7501State",
    "Osc7577Emitter",
    "REX_PANEL_VIEWS",
    "RexPanelError",
    "RexPanels",
    "format_operator_tab_label",
    "format_osc2_title",
    "format_osc7501_clear",
    "format_osc7501_status",
    "format_osc7577_clear",
    "format_osc7577_resume",
    "format_rex_pane_label",
    "format_viewer_pane_label",
    "parse_osc7501_status",
    "parse_osc7577_resume",
    "sanitize_terminal_label",
    "short_run_id",
    "write_osc_sequence",
]
