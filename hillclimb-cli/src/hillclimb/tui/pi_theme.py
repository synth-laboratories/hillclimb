"""Visual theme, conversation lexer, and slash completions for `--piautoresearch`."""

from __future__ import annotations

import re
from collections.abc import Callable

from prompt_toolkit.document import Document
from prompt_toolkit.lexers import Lexer
from prompt_toolkit.styles import Style

from ..tui_theme import SCROLLBAR_STYLES, THEME_TOKENS

__all__ = [
    "PI_COMMANDS",
    "PI_COMPLETIONS",
    "PI_STYLE",
    "PiConversationLexer",
]

PI_COMMANDS: dict[str, str] = {
    "/model": "Choose an agent model across providers",
    "/models": "Choose an agent model across all providers",
    "/attach": "Attach an image",
    "/providers": "Show provider auth status or switch provider",
    "/effort": "Set reasoning effort (low|medium|high|xhigh|max)",
    "/skills": "List, read, or pin operator skills",
    "/algorithms": "List available first-class algorithms",
    "/sessions": "List persistent saved TUI sessions",
    "/boxes": "Open Temper Boxes panel or manage boxes",
    "/panel": "Open a run panel (native Rex split when supported)",
    "/evidence": "Open evidence beside chat (worker=, stream=, cursor=, node=, artifact=)",
    "/cite": "Insert last opened evidence citation into the composer draft",
    "/open": "Open an active or archived run by source:run_id",
    "/mcp": "List active MCP server/client tools",
    "/launch": "Launch local or cloud run",
    "/launch cloud": "Launch Cloud Swarm (swarms-v2)",
    "/launch inkling": "Launch local Inkling-2-Mini swarm",
    "/pause": "Pause active run",
    "/resume": "Resume paused run",
    "/cancel": "Cancel active run",
    "/steer": "Send direct steering to active run",
    "/force": "Interrupt Pi and force queued message through",
    "/cap": "Update USD budget cap",
    "/dashboard": "Expand or collapse experiment ledger",
    "/export": "Export dark-mode HTML ledger",
    "/login": "Sign into Synth Cloud",
    "/dev": "Toggle or inspect dev mode (on|off|status)",
    "/backend": "List or switch Synth Cloud backend (prod|staging|slotN|url)",
    "/compact": "Summarize Pi agent context",
    "/context": "Show Pi agent context usage",
    "/context all": "Show individual context items by size",
    "/version": "Show the Hillclimb client version",
    "/permissions": "Select approval mode or manage session folder grants",
    "/permissions grants": "List active session folder grants",
    "/permissions list": "List active session folder grants",
    "/permissions revoke": "Revoke a session folder grant or all grants",
    "/yolo": "Enable YOLO approvals",
    "/reset": "Clear Pi agent chat history",
    "/autoresearch pause": "Pause active run",
    "/autoresearch resume": "Resume paused run",
    "/autoresearch dashboard": "Toggle expanded ledger",
    "/autoresearch export": "Export HTML ledger",
    "/detach": "Exit TUI (runs keep executing)",
    "/exit": "Save session and exit TUI",
}

PI_COMPLETIONS: list[str] = list(PI_COMMANDS) + [
    "/panel events",
    "/panel workers",
    "/panel objectives",
    "/panel algorithm",
    "/permissions manual",
    "/permissions strict",
    "/permissions yolo",
    "/permissions revoke all",
    "/algorithms specialty",
    "/algorithms autoresearch",
    "/providers synth",
    "/providers morph",
    "/providers reflection",
    "/providers codex",
    "/effort low",
    "/effort medium",
    "/effort high",
    "/effort xhigh",
    "/effort max",
    "/model synth/inkling-2-mini",
    "/model synth/inkling-2-mini-dedicated",
    "/model morph/morph-dsv41flash",
    "/model morph/morph-kimik31",
    "/model morph/morph-glm53-744b",
    "/model reflection/beam-1.0",
    "/model codex/gpt-6.1-terra",
    "/model codex/gpt-5-mini",
    "/dev on",
    "/dev off",
    "/dev status",
    "/backend list",
    "/backend prod",
    "/backend staging",
    "/backend slot1",
    "/backend slot2",
    "/backend slot4",
    "/backend slot5",
    "/backend slot7",
]

PI_STYLE = Style.from_dict(
    {
        **SCROLLBAR_STYLES,
        "": f"bg:{THEME_TOKENS.bg_canvas} {THEME_TOKENS.fg_primary}",
        "panel-body": f"bg:{THEME_TOKENS.bg_canvas} {THEME_TOKENS.fg_primary}",
        "header": f"bg:{THEME_TOKENS.bg_chrome} {THEME_TOKENS.fg_primary} bold",
        "brand": f"{THEME_TOKENS.accent_brand} bold",
        "role": f"{THEME_TOKENS.accent_brand} bold",
        "user-text": THEME_TOKENS.fg_bright,
        "muted": THEME_TOKENS.fg_muted,
        "detail": f"{THEME_TOKENS.fg_muted} italic",
        "separator": THEME_TOKENS.fg_separator,
        "composer": f"bg:{THEME_TOKENS.bg_composer} {THEME_TOKENS.fg_bright}",
        "queued-bar": f"bg:{THEME_TOKENS.bg_queued} {THEME_TOKENS.fg_primary}",
        "footer": f"bg:{THEME_TOKENS.bg_chrome} {THEME_TOKENS.fg_footer}",
        "pane-title": f"{THEME_TOKENS.accent_brand} bold",
        "strong": f"{THEME_TOKENS.accent_strong} bold",
        "emphasis": f"{THEME_TOKENS.accent_emphasis} italic",
        "heading": f"{THEME_TOKENS.accent_heading} bold",
        "inline-code": f"bg:{THEME_TOKENS.bg_code} {THEME_TOKENS.accent_tool_value}",
        "code": THEME_TOKENS.accent_code,
        "markdown-marker": THEME_TOKENS.accent_markdown_marker,
        "markdown-list": THEME_TOKENS.accent_list,
        "markdown-link": f"{THEME_TOKENS.accent_link} underline",
        "tool-name": f"{THEME_TOKENS.accent_tool_name} bold",
        "tool-key": THEME_TOKENS.accent_tool_key,
        "tool-value": THEME_TOKENS.accent_tool_value,
        "tool-ok": THEME_TOKENS.state_ok,
        "tool-err": THEME_TOKENS.state_error,
        "tool-bullet": f"{THEME_TOKENS.accent_info} bold",
        "added": THEME_TOKENS.state_ok,
        "removed": THEME_TOKENS.state_error,
        "completion-menu.completion": f"bg:{THEME_TOKENS.bg_elevated} {THEME_TOKENS.fg_primary}",
        "completion-menu.completion.current": f"bg:{THEME_TOKENS.select_bg} {THEME_TOKENS.select_fg} bold",
        "completion-menu.meta.completion": f"bg:{THEME_TOKENS.bg_elevated} {THEME_TOKENS.fg_muted}",
        "completion-menu.meta.completion.current": f"bg:{THEME_TOKENS.select_bg} {THEME_TOKENS.select_fg}",
        "dialog": f"bg:{THEME_TOKENS.bg_canvas} {THEME_TOKENS.fg_primary}",
        "dialog.body": f"bg:{THEME_TOKENS.bg_surface} {THEME_TOKENS.fg_bright}",
        "dialog frame.label": f"bg:{THEME_TOKENS.bg_surface} {THEME_TOKENS.accent_brand} bold",
        "dialog.shadow": f"bg:{THEME_TOKENS.bg_shadow}",
        "button": f"bg:{THEME_TOKENS.bg_button} {THEME_TOKENS.fg_primary}",
        "button.focused": f"bg:{THEME_TOKENS.accent_brand} {THEME_TOKENS.select_fg} bold",
    }
)

_INLINE_RE = re.compile(
    r"(?<!`)(?P<code>`{1,8})(?P<literal>[^`\n]{1,512})(?P=code)(?!`)"
    r"|(?P<strong>\*\*|__)(?P<bold>\S(?:[^\n]{0,510}?\S)?)(?P=strong)"
    r"|(?P<emphasis>\*)(?!\*)(?P<italic>[^*\s](?:[^*\n]{0,510}?[^*\s])?)(?P=emphasis)"
    r"|\[(?P<label>[^\[\]\n]{1,512})\]\((?P<target>[^\s)]{1,2048})\)"
)
_HEADING_RE = re.compile(r"( {0,3}#{1,6})([ \t]+)(.*)")
_LIST_RE = re.compile(r"(\s*(?:[-*+>•]|\d{1,9}[.)])\s+)(.*)")
_FENCE_RE = re.compile(r" {0,3}(`{3,}|~{3,})(.*)")
_TOOL_NAME_RE = re.compile(r"[\w.-]+(?=\()")
_TOOL_ARGUMENT_RE = re.compile(r"""(?P<value>'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*")|\b\w+(?==)""")
_TOOL_STATUS_RE = re.compile(r"(?<=\)) (?=[✓✗ℹ](?: |$))| (?=✓$)")
_CODEX_TOOL_RE = re.compile(r"(Ran|Called|Edited) (.*) ([✓✗](?: .*)?)")


def _lex_inline(text: str, base_style: str = "") -> list[tuple[str, str]]:
    out = []
    end = 0
    for match in _INLINE_RE.finditer(text):
        out.append((base_style, text[end:match.start()]))
        if (marker := match["code"]) is not None:
            out.extend((
                ("class:markdown-marker", marker),
                ("class:inline-code", match["literal"]),
                ("class:markdown-marker", marker),
            ))
        elif (label := match["label"]) is not None:
            out.extend((
                ("class:markdown-marker", "["),
                ("class:markdown-link", label),
                ("class:markdown-marker", f"]({match['target']})"),
            ))
        else:
            marker = match["strong"] or match["emphasis"]
            style = "class:strong" if match["strong"] else "class:emphasis"
            inner = match["bold"] or match["italic"]
            out.append(("class:markdown-marker", marker))
            out.extend(_lex_inline(inner, style))
            out.append(("class:markdown-marker", marker))
        end = match.end()
    out.append((base_style, text[end:]))
    return [(style, part) for style, part in out if part]


def _lex_tool(text: str) -> list[tuple[str, str]]:
    out = [("class:tool-bullet", "  ● ")]
    if action := _CODEX_TOOL_RE.fullmatch(text):
        verb, label, status = action.groups()
        return [
            *out,
            ("class:tool-name", f"{verb} "),
            ("class:tool-value", label),
            ("class:tool-ok" if status == "✓" else "class:tool-err", f" {status}"),
        ]
    status = _TOOL_STATUS_RE.search(text)
    body = text[:status.start()] if status else text
    name = _TOOL_NAME_RE.match(body)
    if name:
        out.append(("class:tool-name", name[0]))
        end = name.end()
        for arg in _TOOL_ARGUMENT_RE.finditer(body, end):
            out.append(("class:muted", body[end:arg.start()]))
            style = "class:tool-value" if arg["value"] is not None else "class:tool-key"
            out.append((style, arg[0]))
            end = arg.end()
        out.append(("class:muted", body[end:]))
    else:
        out.append(("class:muted", body))
    if status:
        mark = text[status.end()]
        style = {"✓": "class:tool-ok", "✗": "class:tool-err", "ℹ": "class:detail"}[mark]
        out.append((style, text[status.start():]))
    return out


class PiConversationLexer(Lexer):
    """Color transcript fragments while preserving offsets for selection and copying."""

    def lex_document(self, document: Document) -> Callable[[int], list[tuple[str, str]]]:
        lines = document.lines
        fenced_rows: dict[int, str] = {}
        scanned = 0
        fence = ""
        diff = False

        def get_line(index: int) -> list[tuple[str, str]]:
            nonlocal scanned, fence, diff
            # Scan fence boundaries only. Inline styling is limited to requested rows.
            while scanned <= index:
                row = lines[scanned]
                if row.startswith(("› ", "✦ ", "  ● ")):
                    fence = ""
                if row.startswith("✦ "):
                    row = row[2:]
                marker = _FENCE_RE.fullmatch(row)
                if marker and (not fence or (marker[1].startswith(fence) and not marker[2].strip())):
                    fenced_rows[scanned] = "class:markdown-marker"
                    if fence:
                        fence = ""
                    else:
                        fence = marker[1]
                        diff = marker[2].strip() == "diff"
                elif fence:
                    style = "class:code"
                    if diff and row.startswith(("+", "-")):
                        style = "class:added" if row[0] == "+" else "class:removed"
                    fenced_rows[scanned] = style
                scanned += 1

            text = lines[index]
            if text.startswith("› "):
                return [("class:role", "› "), ("class:user-text", text[2:])]
            if text.startswith("  ● "):
                return _lex_tool(text[4:])
            if text.startswith(("    ↳ ", "    │ ")):
                return [("class:muted", text)]

            prefix = []
            if text.startswith("✦ "):
                prefix.append(("class:brand", "✦ "))
                text = text[2:]
            if code_style := fenced_rows.get(index):
                return [*prefix, (code_style, text)]
            if heading := _HEADING_RE.fullmatch(text):
                return [
                    *prefix, ("class:markdown-marker", heading[1] + heading[2]),
                    *_lex_inline(heading[3], "class:heading"),
                ]
            if item := _LIST_RE.fullmatch(text):
                return [*prefix, ("class:markdown-list", item[1]), *_lex_inline(item[2])]
            if text.startswith("──"):
                return [*prefix, ("class:separator", text)]
            return [*prefix, *_lex_inline(text)]

        return get_line
