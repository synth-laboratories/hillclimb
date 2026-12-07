"""Color palette, Rich-to-ANSI bridge, and styled header/tab/footer builders for the TUI."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass, fields
import io
from pathlib import Path
from typing import Any, Optional

from prompt_toolkit.application import Application
from prompt_toolkit.formatted_text import ANSI, StyleAndTextTuples
from prompt_toolkit.styles import Attrs, Style, StyleTransformation
from rich.console import Console
from rich.text import Text

from .rex.protocol import sanitize_terminal_label, short_run_id
from .terminal_appearance import Appearance, ThemeMode, probe_terminal_appearance, watch_terminal_appearance
from .tui_model import (
    CloudAuthState,
    ConnectionState,
    FleetSnapshot,
    RunLifecycleState,
    RunObservation,
    RunOrigin,
    TuiTab,
    format_optional_usd,
)

__all__ = [
    "THEME_TOKENS",
    "TUI_STYLE",
    "ThemeTokens",
    "clear_terminal_title",
    "format_footer_styled",
    "format_header_styled",
    "format_osc_title_sequence",
    "format_tab_bar_styled",
    "format_terminal_title",
    "rich_lines_to_ansi",
    "save_board_png",
    "set_terminal_title",
    "short_run_id",
]


@dataclass(frozen=True, slots=True)
class ThemeTokens:
    """Shared semantic color tokens used across Rich renderers, TUI chrome, and Pi mode."""

    bg_canvas: str = "#24272e"
    bg_chrome: str = "#292927"
    bg_surface: str = "#2c2f38"
    bg_composer: str = "#2c2c2b"
    bg_elevated: str = "#30343c"
    bg_queued: str = "#292c34"
    bg_code: str = "#2e3836"
    bg_button: str = "#363a45"
    bg_shadow: str = "#14161a"
    fg_primary: str = "#d7d9df"
    fg_bright: str = "#eeece8"
    fg_muted: str = "#979baa"
    fg_footer: str = "#aaa397"
    fg_separator: str = "#626977"
    accent_brand: str = "#d5a560"
    accent_info: str = "#8faad1"
    accent_local: str = "#56d4dd"
    accent_cloud: str = "#d2a8ff"
    accent_link: str = "#9dbffd"
    accent_list: str = "#88c7c0"
    accent_strong: str = "#efadc5"
    accent_emphasis: str = "#d1bcef"
    accent_heading: str = "#f1cf90"
    accent_tool_name: str = "#a4c7f4"
    accent_tool_key: str = "#e3bc8b"
    accent_tool_value: str = "#adddb1"
    accent_code: str = "#c3d2e8"
    accent_markdown_marker: str = "#8e96a6"
    state_ok: str = "#85b8a6"
    state_running: str = "#1f6feb"
    state_completed: str = "#238636"
    state_warn: str = "#d29922"
    state_warn_badge: str = "#9e6a03"
    state_error: str = "#d28f91"
    state_error_badge: str = "#da3633"
    budget: str = "#f2cc60"
    select_bg: str = "#b69a70"
    select_fg: str = "#181a1f"


THEME_TOKENS = ThemeTokens()

LIGHT_THEME_TOKENS = ThemeTokens(
    bg_canvas="#f8fafc", bg_chrome="#e9edf2", bg_surface="#eaf0f7",
    bg_composer="#edf2f7", bg_elevated="#e4ebf4", bg_queued="#e9edf4",
    bg_code="#e3eee9", bg_button="#dce5f0", bg_shadow="#d5dee8",
    fg_primary="#263445", fg_bright="#182336", fg_muted="#4e5d70",
    fg_footer="#4c5969", fg_separator="#616c7b",
    accent_brand="#865516", accent_info="#375d89", accent_local="#0a6469",
    accent_cloud="#67449c", accent_link="#1e52a0", accent_list="#245f54",
    accent_strong="#932e59", accent_emphasis="#663e91", accent_heading="#744a15",
    accent_tool_name="#235787", accent_tool_key="#794814", accent_tool_value="#2a6740",
    accent_code="#344f78", accent_markdown_marker="#505c71",
    state_ok="#206553", state_running="#1b57b8", state_completed="#216733",
    state_warn="#81570a", state_warn_badge="#745007", state_error="#a02d41",
    state_error_badge="#a32835", budget="#745500", select_bg="#dec79f", select_fg="#181a1f",
)


class TerminalStyle(StyleTransformation):
    """Apply the same semantic palette to Prompt Toolkit styles and Rich fragments."""

    def __init__(self, mode: ThemeMode) -> None:
        self.mode = mode
        scheme, self.background_available = probe_terminal_appearance() if mode == "auto" else (mode, False)
        self._apply(scheme)

    def set_mode(self, mode: ThemeMode) -> None:
        """Switch theme mode (`auto`, `light`, or `dark`) live."""
        if mode not in {"auto", "light", "dark"}:
            raise ValueError(f"unsupported theme mode {mode!r}; expected auto|light|dark")
        self.mode = mode
        scheme, self.background_available = probe_terminal_appearance() if mode == "auto" else (mode, False)
        self._apply(scheme)

    def _apply(self, scheme: Appearance | None) -> None:
        self.scheme = scheme
        self.backgrounds: dict[str, str] = {}
        self.foregrounds: dict[str, str] = {}
        if scheme == "light":
            self.foregrounds = {
                getattr(THEME_TOKENS, f.name)[1:]: getattr(LIGHT_THEME_TOKENS, f.name)[1:]
                for f in fields(ThemeTokens)
            }
            self.backgrounds = self.foregrounds.copy()
            semantic_ansi = {
                "cyan": LIGHT_THEME_TOKENS.accent_local,
                "yellow": LIGHT_THEME_TOKENS.state_warn,
                "green": LIGHT_THEME_TOKENS.state_ok,
                "red": LIGHT_THEME_TOKENS.state_error,
                "blue": LIGHT_THEME_TOKENS.accent_link,
                "magenta": LIGHT_THEME_TOKENS.accent_cloud,
            }
            self.foregrounds.update({
                f"ansi{prefix}{color}": value[1:]
                for color, value in semantic_ansi.items() for prefix in ("", "bright")
            })
        if self.mode == "auto":
            # Keep the app canvas and terminal erase/resize cells on the same background.
            self.backgrounds[THEME_TOKENS.bg_canvas[1:]] = ""
        if scheme is None:
            self.backgrounds.update({
                getattr(THEME_TOKENS, f.name)[1:]: ""
                for f in fields(ThemeTokens) if f.name.startswith("bg_")
            })
            self.foregrounds.update({
                getattr(THEME_TOKENS, f.name)[1:]: ""
                for f in fields(ThemeTokens) if f.name.startswith("fg_")
            })
            self.foregrounds.update({
                THEME_TOKENS.accent_brand[1:]: "ansiyellow",
                THEME_TOKENS.state_ok[1:]: "ansigreen",
                THEME_TOKENS.state_warn[1:]: "ansiyellow",
                THEME_TOKENS.state_error[1:]: "ansired",
                THEME_TOKENS.budget[1:]: "ansiyellow",
            })

    def invalidation_hash(self) -> tuple[ThemeMode, Appearance | None]:
        return self.mode, self.scheme

    def follow(self, app: Application):
        if self.mode != "auto":
            return nullcontext()

        def changed(scheme: Appearance) -> None:
            if scheme != self.scheme:
                self._apply(scheme)
                app.invalidate()

        return watch_terminal_appearance(app, changed, background_available=self.background_available)

    def transform_attrs(self, attrs: Attrs) -> Attrs:
        color = self.foregrounds.get(attrs.color, attrs.color)
        bgcolor = self.backgrounds.get(attrs.bgcolor, attrs.bgcolor)
        return attrs._replace(color=color, bgcolor=bgcolor)


SCROLLBAR_STYLES = {
    "scrollbar.background": f"bg:{THEME_TOKENS.bg_elevated}",
    "scrollbar.button": f"bg:{THEME_TOKENS.fg_separator}",
}


TUI_STYLE = Style.from_dict(
    {
        **SCROLLBAR_STYLES,
        "": f"bg:{THEME_TOKENS.bg_canvas} fg:{THEME_TOKENS.fg_primary}",
        "panel-body": f"bg:{THEME_TOKENS.bg_canvas} fg:{THEME_TOKENS.fg_primary}",
        "header": f"bg:{THEME_TOKENS.bg_chrome} fg:{THEME_TOKENS.fg_primary} bold",
        "tabbar": f"bg:{THEME_TOKENS.bg_queued} fg:{THEME_TOKENS.fg_muted}",
        "footer": f"bg:{THEME_TOKENS.bg_chrome} fg:{THEME_TOKENS.fg_footer}",
        "pane-title": f"bg:{THEME_TOKENS.bg_surface} fg:{THEME_TOKENS.accent_brand} bold",
        "badge-local": f"bg:{THEME_TOKENS.bg_chrome} fg:{THEME_TOKENS.accent_local} bold",
        "badge-cloud": f"bg:{THEME_TOKENS.bg_chrome} fg:{THEME_TOKENS.accent_cloud} bold",
        "algo": f"bg:{THEME_TOKENS.bg_chrome} fg:{THEME_TOKENS.fg_bright} bold",
        "dim": f"bg:{THEME_TOKENS.bg_chrome} fg:{THEME_TOKENS.fg_muted}",
        "run-id": f"bg:{THEME_TOKENS.bg_chrome} fg:{THEME_TOKENS.accent_tool_name}",
        "budget": f"bg:{THEME_TOKENS.bg_chrome} fg:{THEME_TOKENS.budget} bold",
        "state-running": f"bg:{THEME_TOKENS.state_running} fg:#ffffff bold",
        "state-completed": f"bg:{THEME_TOKENS.state_completed} fg:#ffffff bold",
        "state-warn": f"bg:{THEME_TOKENS.state_warn_badge} fg:#ffffff bold",
        "state-error": f"bg:{THEME_TOKENS.state_error_badge} fg:#ffffff bold",
        "conn-ok": f"bg:{THEME_TOKENS.bg_chrome} fg:{THEME_TOKENS.state_ok} bold",
        "conn-warn": f"bg:{THEME_TOKENS.bg_chrome} fg:{THEME_TOKENS.state_warn} bold",
        "conn-err": f"bg:{THEME_TOKENS.bg_chrome} fg:{THEME_TOKENS.state_error} bold",
        "conn-off": f"bg:{THEME_TOKENS.bg_chrome} fg:{THEME_TOKENS.fg_muted}",
        "tab-active": f"bg:{THEME_TOKENS.state_completed} fg:#ffffff bold",
        "tab-inactive": f"bg:{THEME_TOKENS.bg_queued} fg:{THEME_TOKENS.fg_muted}",
        "key-valid": f"bg:{THEME_TOKENS.bg_queued} fg:{THEME_TOKENS.state_ok} bold",
        "key-err": f"bg:{THEME_TOKENS.bg_queued} fg:{THEME_TOKENS.state_error} bold",
        "key-warn": f"bg:{THEME_TOKENS.bg_queued} fg:{THEME_TOKENS.state_warn} bold",
        "footer-key": f"bg:{THEME_TOKENS.bg_chrome} fg:{THEME_TOKENS.accent_tool_name} bold",
    }
)

_TAB_ITEMS: tuple[tuple[str, TuiTab, str], ...] = (
    ("1", TuiTab.OVERVIEW, "Overview"),
    ("2", TuiTab.ALGO, "Algo/Workers"),
    ("3", TuiTab.RESEARCH_LOG, "Log Tree"),
    ("4", TuiTab.EVENTS, "Events"),
    ("5", TuiTab.OUTPUTS, "Outputs"),
)


def _state_class(state: RunLifecycleState) -> str:
    if state is RunLifecycleState.COMPLETED:
        return "class:state-completed"
    if state is RunLifecycleState.RUNNING:
        return "class:state-running"
    if state in {RunLifecycleState.FAILED, RunLifecycleState.CANCELLED}:
        return "class:state-error"
    return "class:state-warn"


def _conn_class(conn: ConnectionState) -> str:
    if conn is ConnectionState.CONNECTED:
        return "class:conn-ok"
    if conn is ConnectionState.DEGRADED:
        return "class:conn-err"
    if conn is ConnectionState.RECONNECTING:
        return "class:conn-warn"
    return "class:conn-off"


def _cloud_provider_header_tokens(
    cloud_url: Optional[str],
    cloud_backend_name: Optional[str],
) -> StyleAndTextTuples:
    """Format the active Synth Cloud backend label and URL for the top header bar."""
    if not cloud_url or not cloud_url.strip():
        return []
    norm_url = cloud_url.strip().rstrip("/")
    name = (cloud_backend_name or "").strip()
    if name and name != "custom":
        return [
            ("class:dim", "  ·  cloud: "),
            ("class:badge-cloud", f"{name} "),
            ("class:dim", f"{norm_url} "),
        ]
    return [("class:dim", f"  ·  cloud: {norm_url} ")]


def format_header_styled(
    obs: Optional[RunObservation],
    *,
    cloud_url: Optional[str] = None,
    cloud_backend_name: Optional[str] = None,
    fleet: Optional[FleetSnapshot] = None,
    local_optimizer_configured: bool = False,
) -> StyleAndTextTuples:
    """Build color-coded top header bar for prompt_toolkit."""
    from .tui.run_header import format_run_spend, observation_status_note

    cloud_tokens = _cloud_provider_header_tokens(cloud_url, cloud_backend_name)
    if fleet is not None:
        local_label = fleet.local_status.value if local_optimizer_configured else "unconfigured"
        local_class = _conn_class(fleet.local_status) if local_optimizer_configured else "class:conn-off"
        cloud_label = fleet.cloud_status.value if cloud_url else "unconfigured"
        if cloud_url and fleet.cloud_auth in {CloudAuthState.INVALID_KEY, CloudAuthState.MISSING_KEY}:
            cloud_label += f" ({fleet.cloud_auth.value.replace('_', ' ')})"
        cloud_tokens = [
            ("class:dim", "  ·  local optimizer: "),
            (local_class, local_label),
            *(cloud_tokens or [("class:dim", "  ·  cloud: ")]),
            (_conn_class(fleet.cloud_status), cloud_label),
        ]
    if obs is None:
        return [("class:algo", " hillclimb "), ("class:dim", "  no active run"), *cloud_tokens]
    summary = obs.summary
    origin_cls = (
        "class:badge-cloud" if summary.origin is RunOrigin.CLOUD_SWARMS else "class:badge-local"
    )
    budget_txt = (
        f"{format_run_spend(obs)} / {format_optional_usd(obs.budget.cap_usd)}"
    )
    conn_txt = obs.connection_state.value.upper()
    if obs.connection_state is not ConnectionState.CONNECTED:
        conn_txt = observation_status_note(obs) or conn_txt
    origin_label = summary.origin.badge if summary.controls_enabled else f"{summary.origin.badge} · READ ONLY"
    return [
        (origin_cls, f" [{origin_label}] "),
        ("class:algo", f"{summary.algorithm_id} "),
        ("class:dim", f"({summary.optimizer_type.value})  "),
        ("class:run-id", f"{summary.run_reference}  "),
        (_state_class(summary.state), f" {summary.state.value.upper()} "),
        ("class:header", "  "),
        ("class:budget", f"{budget_txt}  "),
        (_conn_class(obs.connection_state), f"● {conn_txt} "),
        *cloud_tokens,
    ]


def format_tab_bar_styled(
    active_tab: TuiTab,
    fleet: Optional[FleetSnapshot] = None,
    *,
    show_runs: bool = False,
) -> StyleAndTextTuples:
    """Build color-coded tab strip with run counts and cloud API key badge."""
    tokens: StyleAndTextTuples = [("class:tabbar", " ")]
    if fleet is not None:
        local_count = sum(1 for r in fleet.runs if r.origin is not RunOrigin.CLOUD_SWARMS)
        cloud_count = sum(1 for r in fleet.runs if r.origin is RunOrigin.CLOUD_SWARMS)
        counts = f"{local_count} local"
        if cloud_count > 0 or fleet.cloud_status is not ConnectionState.OFFLINE:
            counts += f" · {cloud_count} cloud"
        cls = "class:tab-active" if show_runs else "class:tab-inactive"
        tokens.append((cls, f" [r] Runs ({counts}) "))
        tokens.append(("class:tabbar", " "))

    for key, tab, label in _TAB_ITEMS:
        cls = "class:tab-active" if (not show_runs and tab is active_tab) else "class:tab-inactive"
        tokens.append((cls, f" [{key}] {label} "))
        tokens.append(("class:tabbar", " "))

    if fleet is not None and fleet.cloud_auth is not CloudAuthState.UNCONFIGURED:
        if fleet.cloud_auth is CloudAuthState.VALID:
            k_cls = "class:key-valid"
        elif fleet.cloud_auth in {CloudAuthState.INVALID_KEY, CloudAuthState.MISSING_KEY}:
            k_cls = "class:key-err"
        else:
            k_cls = "class:key-warn"
        tokens.append(("class:tabbar", "  "))
        tokens.append((k_cls, f"cloud key: {fleet.cloud_auth.value} "))
    return tokens


def format_footer_styled(*, fleet_enabled: bool = True) -> StyleAndTextTuples:
    """Build color-coded bottom keybinding bar."""
    pairs = (
        [
            ("↑/↓/click", "switch run"),
            ("1-5/←→", "tabs"),
            ("f", "filter"),
            ("Tab", "chat"),
            ("q", "quit"),
        ]
        if fleet_enabled
        else [("Tab", "focus"), ("1-5", "tabs"), ("/", "command"), ("q", "quit")]
    )
    tokens: StyleAndTextTuples = [("class:footer", " ")]
    for idx, (key, desc) in enumerate(pairs):
        if idx > 0:
            tokens.append(("class:footer", "  ·  "))
        tokens.append(("class:footer-key", key))
        tokens.append(("class:footer", f" {desc}"))
    return tokens


def format_terminal_title(
    view: Optional[str] = None,
    *,
    run_id: Optional[str] = None,
    label: Optional[str] = None,
    max_len: int = 48,
) -> str:
    """Build a concise window/tab title (`Hillclimb · <view/run>`) safe for OSC 0/2."""
    parts = ["Hillclimb"]
    if view:
        clean_view = sanitize_terminal_label(view, max_len=24)
        if clean_view:
            parts.append(clean_view.title())
    clean_label = sanitize_terminal_label(label or "", max_len=max_len)
    short_id = short_run_id(run_id) if run_id else ""
    if clean_label:
        parts.append(clean_label)
    elif short_id:
        parts.append(short_id)
    cap = max(12, max_len)
    return sanitize_terminal_label(" · ".join(parts), max_len=cap) or "Hillclimb"


def format_osc_title_sequence(title: str) -> str:
    """Wrap a sanitized title in an OSC 0 sequence (sets both terminal tab and window title)."""
    clean = sanitize_terminal_label(title, max_len=64)
    return f"\x1b]0;{clean}\x07"


def set_terminal_title(output: Any, title: str) -> str:
    """Emit a concise OSC 0/2 terminal title to a prompt_toolkit Output or TTY stream."""
    clean = sanitize_terminal_label(title, max_len=64)
    if output is None:
        return clean
    set_fn = getattr(output, "set_title", None)
    if callable(set_fn):
        set_fn(clean)
    write_raw = getattr(output, "write_raw", None)
    flush = getattr(output, "flush", None)
    if callable(write_raw):
        write_raw(format_osc_title_sequence(clean))
        if callable(flush):
            flush()
    return clean


def clear_terminal_title(output: Any) -> None:
    """Reset the terminal title cleanly when a TUI or standalone panel exits."""
    if output is None:
        return
    clear_fn = getattr(output, "clear_title", None)
    if callable(clear_fn):
        clear_fn()
    flush = getattr(output, "flush", None)
    if callable(flush):
        flush()


def rich_lines_to_ansi(
    lines: Sequence[Text],
    *,
    width: int = 120,
    bg: Optional[str] = THEME_TOKENS.bg_canvas,
) -> ANSI:
    """Render Rich Text lines to truecolor ANSI with consistent dark-panel background fill."""
    buf = io.StringIO()
    console_style = f"{THEME_TOKENS.fg_primary} on {bg}" if bg else None
    console = Console(
        file=buf,
        force_terminal=True,
        color_system="truecolor",
        width=max(40, width),
        soft_wrap=True,
        style=console_style,
    )
    for line in lines:
        console.print(Text(" ") + line, end="\n")
    return ANSI(buf.getvalue().rstrip("\n"))


def save_board_png(lines: list[Text], output: Path) -> None:
    """Render Rich Text lines to a PNG snapshot."""
    from math import ceil
    from PIL import Image, ImageDraw, ImageFont
    from rich.cells import cell_len

    for family in ("DejaVuSansMono.ttf", "/System/Library/Fonts/Menlo.ttc"):
        try:
            font = ImageFont.truetype(family, 16)
            break
        except OSError:
            continue
    else:
        font = ImageFont.load_default(size=16)
    cell = ceil(font.getlength("M"))
    width = max((cell_len(line.plain) for line in lines), default=1)
    picture = Image.new("RGB", (width * cell + 24, len(lines) * 22 + 20), "#15181d")
    draw = ImageDraw.Draw(picture)
    console = Console(color_system="truecolor")
    for row, line in enumerate(lines):
        x, y = 12, 10 + 22 * row
        for segment in line.render(console):
            style = segment.style
            color = style.color.get_truecolor() if style and style.color else "#e6e8ed"
            for char in segment.text:
                dots = ord(char) - 0x2800
                if 0 <= dots < 256:
                    for bit, (col, level) in enumerate(
                        ((0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (0, 3), (1, 3))
                    ):
                        if dots & (1 << bit):
                            left, top = x + 1 + col * (cell // 2), y + 3 + level * 4
                            draw.ellipse((left, top, left + 2, top + 2), fill=color)
                elif char.isprintable() and char != " ":
                    draw.text((x, y), char, font=font, fill=color)
                x += cell_len(char) * cell
    picture.save(output, format="PNG")
