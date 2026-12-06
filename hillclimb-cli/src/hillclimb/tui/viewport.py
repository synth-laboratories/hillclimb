"""Virtualized visual-line transcript viewport and cursor-independent scrollable panes.

Replaces `prompt_toolkit`'s cursor-chasing wrapped `TextArea` and cursor-anchored
`FormattedTextControl` scrolling with the Codex / Mirror-Code rendering model:

- Transcript entries are pre-lexed and soft-wrapped per `(entry, width)` into flat
  1-row visual lines (`O(1)` on append/stream, `O(viewport_height)` per frame).
- Scroll state is a single visual-row integer (`scroll_offset_from_bottom`, `0` =
  following live bottom), completely decoupled from `Buffer.cursor_position`.
- Streaming replies render inside the transcript viewport as a live trailing cell
  so the chat viewport height never jumps when tokens stream or settle.
- Non-chat panes (`ScrollablePaneWindow`) clamp an explicit visual `scroll_offset`
  independent of `FormattedTextControl`'s fixed `(0, 0)` cursor so wheel scrolling
  never snaps back to the top on repaint.
- Real VT100 outputs wrap each rendered frame in DEC synchronized output
  (`\\x1b[?2026h` ... `\\x1b[?2026l`) in one atomic flush to eliminate tearing.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Optional

from prompt_toolkit.application.current import get_app
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.data_structures import Point
from prompt_toolkit.document import Document
from prompt_toolkit.filters import FilterOrBool, to_filter
from prompt_toolkit.formatted_text import StyleAndTextTuples
from prompt_toolkit.layout.containers import Window, WindowRenderInfo
from prompt_toolkit.layout.controls import BufferControl, UIContent, UIControl
from prompt_toolkit.layout.margins import Margin
from prompt_toolkit.layout.screen import _CHAR_CACHE
from prompt_toolkit.lexers import Lexer
from prompt_toolkit.mouse_events import MouseButton, MouseEvent, MouseEventType
from prompt_toolkit.output.vt100 import Vt100_Output
from prompt_toolkit.selection import SelectionType

__all__ = [
    "DEFAULT_WHEEL_LINES",
    "MAX_COALESCED_ENTRY_CHARS",
    "MAX_COALESCED_ENTRY_LINES",
    "ScrollablePaneWindow",
    "TranscriptControl",
    "TranscriptViewport",
    "TranscriptWindow",
    "ViewportScrollbarMargin",
    "VisualLine",
    "coalesce_bullet_entry",
    "install_synchronized_output",
    "wrap_styled_fragments",
]

DEFAULT_WHEEL_LINES = 3
MAX_COALESCED_ENTRY_CHARS = 16_384
MAX_COALESCED_ENTRY_LINES = 80
_SYNC_BEGIN = "\x1b[?2026h"
_SYNC_END = "\x1b[?2026l"


@dataclass(frozen=True, slots=True)
class VisualLine:
    """One pre-wrapped single-row visual line inside a `TranscriptViewport`."""

    fragments: tuple[tuple[str, str], ...]
    plain: str
    entry_index: int
    char_start: int
    char_end: int


def _char_display_width(ch: str) -> int:
    width = _CHAR_CACHE[ch, ""].width
    return width if width >= 0 else 0


def _display_col_to_char_index(plain: str, display_x: int) -> int:
    """Map a 0-based terminal display column to the corresponding Python string index."""
    if display_x <= 0 or not plain:
        return 0
    col = 0
    for idx, ch in enumerate(plain):
        ch_w = _char_display_width(ch)
        if ch_w > 0 and display_x < col + ch_w:
            return idx
        col += ch_w
    return len(plain)


def coalesce_bullet_entry(
    entries: Any,
    formatted: str,
    *,
    max_chars: int = MAX_COALESCED_ENTRY_CHARS,
    max_lines: int = MAX_COALESCED_ENTRY_LINES,
) -> bool:
    """Append `formatted` to `entries`, coalescing `  ● ` items up to a strict size cap.

    Returns True when merged into the previous entry, False when appended as a new entry.
    """
    if entries and formatted.startswith("  ● ") and entries[-1].startswith("  ● "):
        prev = entries[-1]
        combined_chars = len(prev) + 1 + len(formatted)
        combined_lines = prev.count("\n") + 1 + formatted.count("\n") + 1
        if combined_chars <= max_chars and combined_lines <= max_lines:
            entries[-1] = f"{prev}\n{formatted}"
            return True
    entries.append(formatted)
    return False


def _clamp_bullet_entry(text: str) -> str:
    """Ensure a single coalesced `  ● ` entry cannot grow unboundedly in wrap work."""
    if not text.startswith("  ● ") or len(text) <= MAX_COALESCED_ENTRY_CHARS:
        return text
    prefix = "  ● …\n"
    keep = max(64, MAX_COALESCED_ENTRY_CHARS - len(prefix))
    tail = text[-keep:]
    nl = tail.find("\n")
    if nl >= 0 and nl + 1 < len(tail):
        tail = tail[nl + 1 :]
    return prefix + tail


def _merge_styled_chars(chars: list[tuple[str, str]]) -> tuple[tuple[str, str], ...]:
    if not chars:
        return ()
    merged: list[tuple[str, str]] = []
    cur_style, first_ch = chars[0]
    buf = [first_ch]
    for style, ch in chars[1:]:
        if style == cur_style:
            buf.append(ch)
        else:
            merged.append((cur_style, "".join(buf)))
            cur_style = style
            buf = [ch]
    merged.append((cur_style, "".join(buf)))
    return tuple(merged)


def wrap_styled_fragments(
    fragments: Sequence[tuple[str, str]],
    width: int,
    *,
    entry_index: int,
    base_char_offset: int,
) -> tuple[VisualLine, ...]:
    """Soft-wrap one logical line's styled fragments to `width` display columns.

    Preserves exact 1-to-1 character offsets (`"".join(v.plain for v in out) == logical_line`)
    so mouse clicks and drag selections map losslessly back to the logical document.
    """
    max_cols = max(1, int(width))
    # Flatten to (style, char, width) while preserving every logical character.
    flat: list[tuple[str, str, int]] = []
    for frag in fragments:
        style = frag[0]
        text = frag[1]
        if "[ZeroWidthEscape]" in style:
            continue
        for ch in text:
            flat.append((style, ch, _char_display_width(ch)))

    if not flat:
        return (
            VisualLine(
                fragments=(),
                plain="",
                entry_index=entry_index,
                char_start=base_char_offset,
                char_end=base_char_offset,
            ),
        )

    out: list[VisualLine] = []
    cur: list[tuple[str, str]] = []
    cur_width = 0
    cur_start = base_char_offset
    last_break_idx: Optional[int] = None
    last_break_width = 0

    def _emit(items: list[tuple[str, str]], start_offset: int) -> int:
        plain = "".join(ch for _, ch in items)
        end_offset = start_offset + len(plain)
        out.append(
            VisualLine(
                fragments=_merge_styled_chars(items),
                plain=plain,
                entry_index=entry_index,
                char_start=start_offset,
                char_end=end_offset,
            )
        )
        return end_offset

    for style, ch, ch_w in flat:
        if cur and cur_width + ch_w > max_cols:
            if (
                last_break_idx is not None
                and 0 < last_break_idx < len(cur)
                and ch not in (" ", "\t")
            ):
                head = cur[:last_break_idx]
                tail = cur[last_break_idx:]
                cur_start = _emit(head, cur_start)
                tail_w = cur_width - last_break_width
                # If carrying the word plus this char still overflows, emit tail first.
                if tail and tail_w + ch_w > max_cols:
                    cur_start = _emit(tail, cur_start)
                    cur = [(style, ch)]
                    cur_width = ch_w
                else:
                    cur = [*tail, (style, ch)]
                    cur_width = tail_w + ch_w
                last_break_idx = len(cur) if ch in (" ", "\t") else None
                last_break_width = cur_width if last_break_idx is not None else 0
            else:
                cur_start = _emit(cur, cur_start)
                cur = [(style, ch)]
                cur_width = ch_w
                last_break_idx = 1 if ch in (" ", "\t") else None
                last_break_width = ch_w if last_break_idx is not None else 0
        else:
            cur.append((style, ch))
            cur_width += ch_w
            if ch in (" ", "\t"):
                last_break_idx = len(cur)
                last_break_width = cur_width

    if cur:
        _emit(cur, cur_start)

    return tuple(out)


def _highlight_visual_line(
    line: VisualLine, sel_start: int, sel_end: int
) -> StyleAndTextTuples:
    """Apply `class:selected` to the character slice overlapping `[sel_start, sel_end)`."""
    if (
        line.char_start < 0
        or sel_end <= sel_start
        or line.char_end <= sel_start
        or line.char_start >= sel_end
    ):
        return list(line.fragments)

    local_lo = max(0, sel_start - line.char_start)
    local_hi = min(len(line.plain), sel_end - line.char_start)
    if local_hi <= local_lo:
        return list(line.fragments)

    result: StyleAndTextTuples = []
    pos = 0
    for style, text in line.fragments:
        end = pos + len(text)
        if end <= local_lo or pos >= local_hi:
            result.append((style, text))
        else:
            if pos < local_lo:
                result.append((style, text[: local_lo - pos]))
            ov_start = max(pos, local_lo) - pos
            ov_end = min(end, local_hi) - pos
            sel_style = f"{style} class:selected" if style else "class:selected"
            result.append((sel_style, text[ov_start:ov_end]))
            if end > local_hi:
                result.append((style, text[local_hi - pos :]))
        pos = end
    return result


class _CachedEntry:
    __slots__ = ("text", "width", "relative_lines")

    def __init__(self, text: str) -> None:
        self.text = text
        self.width: int = -1
        # Stored with char_start/char_end relative to the start of this entry (0..len(text)).
        self.relative_lines: tuple[VisualLine, ...] = ()


def _lex_and_wrap_entry(
    text: str,
    width: int,
    *,
    lexer: Optional[Lexer],
    entry_index: int,
) -> tuple[VisualLine, ...]:
    doc = Document(text, cursor_position=0)
    get_lexed = lexer.lex_document(doc) if lexer is not None else None
    logical_lines = doc.lines
    wrapped: list[VisualLine] = []
    offset = 0
    for line_idx, raw_line in enumerate(logical_lines):
        fragments: Sequence[tuple[str, str]]
        if get_lexed is not None:
            fragments = get_lexed(line_idx)
        else:
            fragments = [("", raw_line)]
        wrapped.extend(
            wrap_styled_fragments(
                fragments,
                width,
                entry_index=entry_index,
                base_char_offset=offset,
            )
        )
        offset += len(raw_line) + 1  # +1 for '\n'
    return tuple(wrapped)


class TranscriptControl(BufferControl):
    """Virtualized visual-line `BufferControl` with exact click/drag selection.

    Subclasses `BufferControl` so `Application.current_buffer`, `buffer.selection_state`,
    and `Document.cut_selection()` remain 100% compatible while completely replacing
    `create_content` and `mouse_handler`.
    """

    def __init__(
        self,
        viewport: TranscriptViewport,
        *,
        buffer: Buffer,
        lexer: Optional[Lexer] = None,
        focus_on_click: FilterOrBool = True,
    ) -> None:
        super().__init__(
            buffer=buffer,
            lexer=lexer,
            focus_on_click=focus_on_click,
            focusable=True,
        )
        self.viewport = viewport
        self._last_visible_lines: tuple[VisualLine, ...] = ()
        self._last_click_time: float = 0.0
        self._last_click_offset: int = -1
        self._mouse_down_offset: int = -1
        self._dragged: bool = False

    def preferred_height(
        self,
        width: int,
        max_available_height: int,
        wrap_lines: bool,
        get_line_prefix: Any = None,
    ) -> Optional[int]:
        del wrap_lines, get_line_prefix
        self.viewport._ensure_layout(width)
        return min(max_available_height, max(1, len(self.viewport._all_lines)))

    def create_content(self, width: int, height: int) -> UIContent:
        visible = self.viewport._slice_visible(width, height)
        self._last_visible_lines = visible

        selection = self.buffer.selection_state
        sel_lo = sel_hi = -1
        if selection is not None:
            lo, hi = self.buffer.document.selection_range()
            if hi >= lo:
                sel_lo = lo
                sel_hi = min(len(self.buffer.text), hi + 1)

        def get_line(index: int) -> StyleAndTextTuples:
            if index < 0 or index >= len(visible):
                return []
            line = visible[index]
            if sel_hi > sel_lo:
                return _highlight_visual_line(line, sel_lo, sel_hi)
            return list(line.fragments)

        return UIContent(
            get_line=get_line,
            line_count=max(1, len(visible)),
            cursor_position=Point(x=0, y=0),
            show_cursor=False,
        )

    def _point_to_doc_offset(self, point: Point) -> int:
        visible = self._last_visible_lines
        if not visible:
            return len(self.buffer.text)
        row = max(0, min(point.y, len(visible) - 1))
        line = visible[row]
        if line.char_start < 0:
            # Separator or streaming line: map to nearest valid logical document offset.
            for probe in range(row - 1, -1, -1):
                if visible[probe].char_start >= 0:
                    return visible[probe].char_end
            for probe in range(row + 1, len(visible)):
                if visible[probe].char_start >= 0:
                    return visible[probe].char_start
            return len(self.buffer.text)
        col = _display_col_to_char_index(line.plain, point.x)
        return min(len(self.buffer.text), line.char_start + col)

    def mouse_handler(self, mouse_event: MouseEvent) -> Any:
        ev_type = mouse_event.event_type
        if ev_type is MouseEventType.SCROLL_UP:
            if self.viewport.scroll_up():
                self.viewport._notify_scroll()
            return None
        if ev_type is MouseEventType.SCROLL_DOWN:
            if self.viewport.scroll_down():
                self.viewport._notify_scroll()
            return None

        app = get_app()
        buf = self.buffer

        if ev_type is MouseEventType.MOUSE_DOWN and mouse_event.button is MouseButton.LEFT:
            if app.layout.current_control is not self:
                app.layout.current_control = self
            offset = self._point_to_doc_offset(mouse_event.position)
            self._mouse_down_offset = offset
            self._dragged = False
            buf.exit_selection()
            buf.cursor_position = offset
            return None

        if (
            ev_type is MouseEventType.MOUSE_MOVE
            and mouse_event.button != MouseButton.NONE
            and app.layout.current_control is self
        ):
            offset = self._point_to_doc_offset(mouse_event.position)
            if self._mouse_down_offset < 0:
                self._mouse_down_offset = buf.cursor_position
            if offset != self._mouse_down_offset:
                self._dragged = True
                if buf.selection_state is None:
                    buf.cursor_position = self._mouse_down_offset
                    buf.start_selection(selection_type=SelectionType.CHARACTERS)
                buf.cursor_position = offset
            elif buf.selection_state is not None:
                buf.cursor_position = offset
            return None

        if ev_type is MouseEventType.MOUSE_UP and app.layout.current_control is self:
            offset = self._point_to_doc_offset(mouse_event.position)
            if self._mouse_down_offset >= 0 and abs(self._mouse_down_offset - offset) > 1:
                self._dragged = True
                if buf.selection_state is None:
                    buf.cursor_position = self._mouse_down_offset
                    buf.start_selection(selection_type=SelectionType.CHARACTERS)
                buf.cursor_position = offset
            now = time.monotonic()
            if (
                not self._dragged
                and buf.selection_state is None
                and self._last_click_time
                and (now - self._last_click_time) < 0.3
                and self._last_click_offset == offset
            ):
                start_rel, end_rel = buf.document.find_boundaries_of_current_word()
                if end_rel > start_rel:
                    buf.cursor_position += start_rel
                    buf.start_selection(selection_type=SelectionType.CHARACTERS)
                    buf.cursor_position += max(0, (end_rel - start_rel) - 1)
                self._last_click_time = 0.0
                self._last_click_offset = -1
            elif self._dragged or buf.selection_state is not None:
                self._last_click_time = 0.0
                self._last_click_offset = -1
            else:
                self._last_click_time = now
                self._last_click_offset = offset
            self._dragged = False
            self._mouse_down_offset = -1
            selection = buf.selection_state
            anchor = (
                selection.original_cursor_position
                if selection is not None
                else buf.cursor_position
            )
            self.viewport._notify_mouse_up(
                offset=anchor, has_selection=selection is not None
            )
            return None

        return NotImplemented


class ViewportScrollbarMargin(Margin):
    """Scrollbar margin backed by `TranscriptViewport`'s virtual visual-row totals."""

    def __init__(self, viewport: TranscriptViewport, *, display_arrows: bool = True) -> None:
        self._viewport = viewport
        self._display_arrows = to_filter(display_arrows)

    def get_width(self, get_ui_content: Callable[[], UIContent]) -> int:
        del get_ui_content
        return 1

    def create_margin(
        self, window_render_info: WindowRenderInfo, width: int, height: int
    ) -> StyleAndTextTuples:
        del width
        display_arrows = self._display_arrows()
        track_h = height - 2 if display_arrows else height
        if track_h <= 0:
            return []

        total = max(1, self._viewport.total_visual_lines)
        visible = max(1, min(total, window_render_info.window_height))
        top_row = self._viewport.scroll_top_row

        thumb_h = int(min(track_h, max(1, round(track_h * (visible / float(total))))))
        max_top = max(0, total - visible)
        if max_top > 0:
            thumb_top = int(round((track_h - thumb_h) * (top_row / float(max_top))))
        else:
            thumb_top = 0

        result: StyleAndTextTuples = []
        if display_arrows:
            result.extend([("class:scrollbar.arrow", "^"), ("class:scrollbar", "\n")])
        for row in range(track_h):
            in_thumb = thumb_top <= row < thumb_top + thumb_h
            style = "class:scrollbar.button" if in_thumb else "class:scrollbar.background"
            result.append((style, " "))
            if row < track_h - 1 or display_arrows:
                result.append(("", "\n"))
        if display_arrows:
            result.append(("class:scrollbar.arrow", "v"))
        return result


class TranscriptWindow(Window):
    """`Window` subclass that never invokes `prompt_toolkit`'s cursor-chasing scroll."""

    def __init__(
        self,
        viewport: TranscriptViewport,
        *,
        content: TranscriptControl,
        right_margins: Optional[list[Margin]] = None,
    ) -> None:
        super().__init__(
            content=content,
            right_margins=right_margins or [],
            # Advertise wrap_lines=True for layout invariants; actual wrapping is done
            # losslessly by `TranscriptViewport` and `_scroll` is always pinned to (0, 0).
            wrap_lines=True,
        )
        self.viewport = viewport

    def _scroll(self, ui_content: UIContent, width: int, height: int) -> None:
        del ui_content, width, height
        self.vertical_scroll = 0
        self.vertical_scroll_2 = 0
        self.horizontal_scroll = 0

    def _scroll_up(self) -> None:
        self.viewport.scroll_up()
        self.viewport._notify_scroll()

    def _scroll_down(self) -> None:
        self.viewport.scroll_down()
        self.viewport._notify_scroll()


class TranscriptViewport:
    """Codex-style virtualized visual-line chat transcript viewport.

    Exposes `.window`, `.control`, `.buffer`, `.text`, and `__pt_container__()` as a
    drop-in replacement for `TextArea(read_only=True, wrap_lines=True)`.
    """

    def __init__(
        self,
        entries: Sequence[str] = (),
        *,
        lexer: Optional[Lexer] = None,
        scrollbar: bool = False,
        wheel_lines: int = DEFAULT_WHEEL_LINES,
        on_scroll: Optional[Callable[[], None]] = None,
        on_mouse_up: Optional[Callable[[int, bool], None]] = None,
    ) -> None:
        self._lexer = lexer
        self._wheel_lines = max(1, int(wheel_lines))
        self._on_scroll = on_scroll
        self._on_mouse_up = on_mouse_up

        self._entries: list[_CachedEntry] = [_CachedEntry(item) for item in entries]
        self._streaming_cache: Optional[_CachedEntry] = None
        self._streaming_text: str = ""

        # Layout cache for the most recently rendered width.
        self._cached_width: int = 0
        self._layout_dirty: bool = True
        self._all_lines: list[VisualLine] = []
        self._last_viewport_height: int = 1
        self._last_scroll_top: int = 0

        # Single source of truth for scroll position: 0 = following live bottom.
        self._scroll_offset_from_bottom: int = 0

        joined = "\n\n".join(entries)
        self.buffer = Buffer(
            document=Document(joined, cursor_position=len(joined)),
            read_only=True,
        )
        self.control = TranscriptControl(
            self,
            buffer=self.buffer,
            lexer=lexer,
            focus_on_click=True,
        )
        margins: list[Margin] = (
            [ViewportScrollbarMargin(self, display_arrows=True)] if scrollbar else []
        )
        self.window = TranscriptWindow(
            self,
            content=self.control,
            right_margins=margins,
        )

    def __pt_container__(self) -> Window:
        return self.window

    @property
    def text(self) -> str:
        return self.buffer.text

    @text.setter
    def text(self, value: str) -> None:
        items = value.split("\n\n") if value else []
        self.set_entries(items)

    @property
    def streaming_text(self) -> str:
        return self._streaming_text

    @property
    def scroll_offset_from_bottom(self) -> int:
        return self._scroll_offset_from_bottom

    @property
    def following(self) -> bool:
        return self._scroll_offset_from_bottom == 0

    @property
    def total_visual_lines(self) -> int:
        if self._cached_width > 0 and self._layout_dirty:
            self._ensure_layout(self._cached_width)
        return len(self._all_lines)

    @property
    def scroll_top_row(self) -> int:
        return self._last_scroll_top

    @property
    def last_viewport_height(self) -> int:
        return self._last_viewport_height

    def _notify_scroll(self) -> None:
        if self._on_scroll is not None:
            self._on_scroll()

    def _notify_mouse_up(self, *, offset: int, has_selection: bool) -> None:
        if self._on_mouse_up is not None:
            self._on_mouse_up(offset, has_selection)

    def _sync_buffer(self, *, evicted_chars: int = 0) -> None:
        previous_text = self.buffer.text
        selection = self.buffer.selection_state
        old_cursor = self.buffer.cursor_position
        new_text = "\n\n".join(item.text for item in self._entries)
        if new_text == previous_text:
            return
        if selection is not None and evicted_chars > 0:
            shifted_orig = selection.original_cursor_position - evicted_chars
            shifted_cur = old_cursor - evicted_chars
            if 0 <= shifted_orig <= len(new_text) and 0 <= shifted_cur <= len(new_text):
                self.buffer.set_document(
                    Document(new_text, cursor_position=shifted_cur), bypass_readonly=True
                )
                selection.original_cursor_position = shifted_orig
                self.buffer.selection_state = selection
                return
        if selection is not None and new_text.startswith(previous_text):
            cursor = min(old_cursor, len(new_text))
            self.buffer.set_document(
                Document(new_text, cursor_position=cursor), bypass_readonly=True
            )
            self.buffer.selection_state = selection
        else:
            cursor = len(new_text) if self.following else min(old_cursor, len(new_text))
            self.buffer.set_document(
                Document(new_text, cursor_position=cursor), bypass_readonly=True
            )

    def _ensure_entry_wrapped(self, entry: _CachedEntry, width: int, entry_index: int) -> None:
        if entry.width == width:
            return
        entry.relative_lines = _lex_and_wrap_entry(
            entry.text,
            width,
            lexer=self._lexer,
            entry_index=entry_index,
        )
        entry.width = width

    def _rebuild_all_lines(self, width: int) -> None:
        all_lines: list[VisualLine] = []
        doc_offset = 0
        for idx, entry in enumerate(self._entries):
            if idx > 0:
                all_lines.append(
                    VisualLine(
                        fragments=(),
                        plain="",
                        entry_index=-1,
                        char_start=-1,
                        char_end=-1,
                    )
                )
                doc_offset += 2  # "\n\n" separator between entries
            self._ensure_entry_wrapped(entry, width, idx)
            for rel in entry.relative_lines:
                all_lines.append(
                    VisualLine(
                        fragments=rel.fragments,
                        plain=rel.plain,
                        entry_index=idx,
                        char_start=doc_offset + rel.char_start,
                        char_end=doc_offset + rel.char_end,
                    )
                )
            doc_offset += len(entry.text)

        if self._streaming_cache is not None and self._streaming_text:
            if self._entries:
                all_lines.append(
                    VisualLine(
                        fragments=(),
                        plain="",
                        entry_index=-1,
                        char_start=-1,
                        char_end=-1,
                    )
                )
            self._ensure_entry_wrapped(self._streaming_cache, width, -2)
            for rel in self._streaming_cache.relative_lines:
                all_lines.append(
                    VisualLine(
                        fragments=rel.fragments,
                        plain=rel.plain,
                        entry_index=-2,
                        char_start=-1,
                        char_end=-1,
                    )
                )

        self._all_lines = all_lines
        self._cached_width = width
        self._layout_dirty = False

    def _capture_top_anchor(self) -> Optional[tuple[int, int]]:
        """Capture `(entry_index, char_in_entry)` of the current top visible row."""
        if self._scroll_offset_from_bottom <= 0 or not self._all_lines:
            return None
        total = len(self._all_lines)
        vp_h = max(1, self._last_viewport_height)
        clamped = min(self._scroll_offset_from_bottom, max(0, total - vp_h))
        top_idx = max(0, total - clamped - vp_h)
        # Walk forward if the top row is a blank separator.
        for probe in range(top_idx, total):
            vl = self._all_lines[probe]
            if vl.entry_index >= 0 and vl.char_start >= 0:
                entry_start = 0
                for idx in range(vl.entry_index):
                    entry_start += len(self._entries[idx].text) + 2
                return (vl.entry_index, max(0, vl.char_start - entry_start))
        return None

    def _restore_top_anchor(self, anchor: tuple[int, int], viewport_height: int) -> None:
        entry_idx, rel_char = anchor
        if not self._all_lines:
            self._scroll_offset_from_bottom = 0
            return
        entry_start = 0
        for idx in range(min(entry_idx, len(self._entries))):
            entry_start += len(self._entries[idx].text) + 2
        target_doc = entry_start + rel_char
        matched_row = 0
        for row_idx, vl in enumerate(self._all_lines):
            if vl.entry_index == entry_idx:
                matched_row = row_idx
                if vl.char_start <= target_doc <= vl.char_end:
                    break
        total = len(self._all_lines)
        vp_h = max(1, viewport_height)
        max_scroll = max(0, total - vp_h)
        desired_offset = max(0, total - vp_h - matched_row)
        self._scroll_offset_from_bottom = min(max_scroll, desired_offset)

    def _ensure_layout(self, width: int, *, viewport_height: Optional[int] = None) -> None:
        target_w = max(1, int(width))
        if not self._layout_dirty and self._cached_width == target_w:
            return
        width_changed = self._cached_width > 0 and self._cached_width != target_w
        anchor = self._capture_top_anchor() if width_changed else None
        self._rebuild_all_lines(target_w)
        if anchor is not None:
            self._restore_top_anchor(
                anchor,
                viewport_height if viewport_height is not None else self._last_viewport_height,
            )

    def _slice_visible(self, width: int, height: int) -> tuple[VisualLine, ...]:
        vp_h = max(1, int(height))
        self._last_viewport_height = vp_h
        self._ensure_layout(width, viewport_height=vp_h)
        total = len(self._all_lines)
        max_scroll = max(0, total - vp_h)
        if self._scroll_offset_from_bottom > max_scroll:
            self._scroll_offset_from_bottom = max_scroll
        if self._scroll_offset_from_bottom < 0:
            self._scroll_offset_from_bottom = 0
        end_row = total - self._scroll_offset_from_bottom
        start_row = max(0, end_row - vp_h)
        self._last_scroll_top = start_row
        return tuple(self._all_lines[start_row:end_row])

    def _detect_rollover_eviction(self, new_list: Sequence[str]) -> Optional[tuple[int, bool]]:
        """Detect deque rollover where `k` oldest entries were evicted from the front.

        Returns `(k, tail_updated)` when `self._entries[k:]` matches a prefix of `new_list`
        (allowing the final retained entry to have been updated/coalesced).
        """
        old_len = len(self._entries)
        new_len = len(new_list)
        if old_len < 2 or new_len < 1:
            return None
        first_new = new_list[0]
        for k in range(1, old_len):
            overlap = old_len - k
            if overlap > new_len:
                continue
            if self._entries[k].text != first_new:
                continue
            if all(self._entries[k + i].text == new_list[i] for i in range(overlap)):
                return (k, False)
            if overlap >= 2 and all(
                self._entries[k + i].text == new_list[i] for i in range(overlap - 1)
            ):
                return (k, True)
        return None

    def _apply_content_change(
        self,
        *,
        entries: Optional[Sequence[str]],
        streaming_text: Optional[str],
    ) -> None:
        had_layout = self._cached_width > 0
        if had_layout and self._layout_dirty:
            self._ensure_layout(self._cached_width)
        old_total = len(self._all_lines) if had_layout else 0
        was_scrolled_up = self._scroll_offset_from_bottom > 0
        reset_scroll = False
        evicted_visual_lines = 0

        if entries is not None:
            new_list = [_clamp_bullet_entry(item) for item in entries]
            old_len = len(self._entries)
            new_len = len(new_list)
            evicted_chars = 0
            if (
                new_len == old_len + 1
                and all(self._entries[i].text == new_list[i] for i in range(old_len))
            ):
                # Fast path: single entry append.
                self._entries.append(_CachedEntry(new_list[-1]))
            elif (
                new_len == old_len
                and old_len > 0
                and all(self._entries[i].text == new_list[i] for i in range(old_len - 1))
            ):
                # Fast path: last entry coalesced/updated (e.g. grouped tool calls).
                if self._entries[-1].text != new_list[-1]:
                    self._entries[-1] = _CachedEntry(new_list[-1])
            elif (rollover := self._detect_rollover_eviction(new_list)) is not None:
                k, tail_updated = rollover
                overlap = old_len - k
                if had_layout:
                    for evicted_entry in self._entries[:k]:
                        self._ensure_entry_wrapped(evicted_entry, self._cached_width, 0)
                        evicted_visual_lines += len(evicted_entry.relative_lines) + 1
                evicted_chars = sum(len(e.text) + 2 for e in self._entries[:k])
                retained = self._entries[k:]
                if tail_updated and retained:
                    retained[-1] = _CachedEntry(new_list[overlap - 1])
                appended = [_CachedEntry(item) for item in new_list[overlap:]]
                self._entries = retained + appended
            else:
                # General replacement (reset, switch run, session restore).
                if new_len < old_len or new_len == 0:
                    reset_scroll = True
                self._entries = [_CachedEntry(item) for item in new_list]
            self._sync_buffer(evicted_chars=evicted_chars)

        if streaming_text is not None:
            if streaming_text != self._streaming_text:
                self._streaming_text = streaming_text
                self._streaming_cache = (
                    _CachedEntry(streaming_text) if streaming_text else None
                )

        self._layout_dirty = True

        if reset_scroll:
            self._scroll_offset_from_bottom = 0
            return

        if was_scrolled_up and had_layout:
            self._rebuild_all_lines(self._cached_width)
            new_total = len(self._all_lines)
            delta = new_total - old_total
            max_scroll = max(0, new_total - max(1, self._last_viewport_height))
            if max_scroll == 0:
                self._scroll_offset_from_bottom = 0
            else:
                self._scroll_offset_from_bottom = max(
                    1,
                    min(
                        max_scroll,
                        self._scroll_offset_from_bottom + delta + evicted_visual_lines,
                    ),
                )

    def set_entries(self, entries: Sequence[str]) -> None:
        self._apply_content_change(entries=entries, streaming_text=None)

    def set_streaming_text(self, text: str) -> None:
        self._apply_content_change(entries=None, streaming_text=text)

    def update(
        self,
        *,
        entries: Optional[Sequence[str]] = None,
        streaming_text: Optional[str] = None,
    ) -> None:
        """Atomically update entries and/or streaming text without scroll jitter."""
        self._apply_content_change(entries=entries, streaming_text=streaming_text)

    def _max_scroll(self) -> int:
        if self._cached_width <= 0:
            self._ensure_layout(80)
        elif self._layout_dirty:
            self._ensure_layout(self._cached_width)
        return max(0, len(self._all_lines) - max(1, self._last_viewport_height))

    def scroll_up(self, lines: Optional[int] = None) -> bool:
        step = self._wheel_lines if lines is None else max(1, int(lines))
        max_scroll = self._max_scroll()
        if max_scroll <= 0:
            self._scroll_offset_from_bottom = 0
            return False
        next_offset = min(max_scroll, self._scroll_offset_from_bottom + step)
        if next_offset == self._scroll_offset_from_bottom:
            return False
        self._scroll_offset_from_bottom = next_offset
        return True

    def scroll_down(self, lines: Optional[int] = None) -> bool:
        step = self._wheel_lines if lines is None else max(1, int(lines))
        if self._scroll_offset_from_bottom <= 0:
            return False
        next_offset = max(0, self._scroll_offset_from_bottom - step)
        if next_offset == self._scroll_offset_from_bottom:
            return False
        self._scroll_offset_from_bottom = next_offset
        return True

    def page_up(self) -> bool:
        return self.scroll_up(lines=max(1, self._last_viewport_height - 2))

    def page_down(self) -> bool:
        return self.scroll_down(lines=max(1, self._last_viewport_height - 2))

    def jump_to_top(self) -> bool:
        max_scroll = self._max_scroll()
        if self._scroll_offset_from_bottom == max_scroll:
            return False
        self._scroll_offset_from_bottom = max_scroll
        return True

    def jump_to_bottom(self) -> bool:
        if self._scroll_offset_from_bottom == 0:
            return False
        self._scroll_offset_from_bottom = 0
        return True


class ScrollablePaneWindow(Window):
    """Cursor-independent scrollable `Window` for `FormattedTextControl` panes.

    Standard `prompt_toolkit.Window._scroll_without_linewrapping` forces `vertical_scroll`
    back to `cursor_position.y` (`0` for `FormattedTextControl`) on every repaint,
    causing mouse-wheel scrolling in side/ledger/board panes to snap immediately back to
    the top. `ScrollablePaneWindow` maintains its own clamped `scroll_offset` and updates
    `vertical_scroll` directly so both content slicing and `ScrollbarMargin` stay exact.
    """

    def __init__(
        self,
        content: Optional[UIControl] = None,
        *,
        wheel_lines: int = DEFAULT_WHEEL_LINES,
        content_key: Optional[Callable[[], Any]] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(content=content, **kwargs)
        self._wheel_lines = max(1, int(wheel_lines))
        self._content_key = content_key
        self._last_content_key: Any = None
        self._has_content_key: bool = False
        self._scroll_offset: int = 0

    @property
    def scroll_offset(self) -> int:
        return self._scroll_offset

    def _scroll(self, ui_content: UIContent, width: int, height: int) -> None:
        del width
        if self._content_key is not None:
            current_key = self._content_key()
            if self._has_content_key and current_key != self._last_content_key:
                self._scroll_offset = 0
            self._last_content_key = current_key
            self._has_content_key = True
        max_scroll = max(0, ui_content.line_count - max(1, height))
        self._scroll_offset = max(0, min(self._scroll_offset, max_scroll))
        self.vertical_scroll = self._scroll_offset
        self.vertical_scroll_2 = 0
        self.horizontal_scroll = 0

    def scroll_by(self, delta: int) -> bool:
        info = self.render_info
        if info is not None:
            max_scroll = max(0, info.content_height - max(1, info.window_height))
            next_offset = max(0, min(self._scroll_offset + delta, max_scroll))
        else:
            next_offset = max(0, self._scroll_offset + delta)
        if next_offset == self._scroll_offset:
            return False
        self._scroll_offset = next_offset
        self.vertical_scroll = next_offset
        return True

    def page_up(self) -> bool:
        info = self.render_info
        step = max(1, (info.window_height - 2) if info is not None else 10)
        return self.scroll_by(-step)

    def page_down(self) -> bool:
        info = self.render_info
        step = max(1, (info.window_height - 2) if info is not None else 10)
        return self.scroll_by(step)

    def reset_scroll(self) -> None:
        self._scroll_offset = 0
        self.vertical_scroll = 0

    def _scroll_up(self) -> None:
        self.scroll_by(-self._wheel_lines)

    def _scroll_down(self) -> None:
        self.scroll_by(self._wheel_lines)

    def _mouse_handler(self, mouse_event: MouseEvent) -> Any:
        if mouse_event.event_type is MouseEventType.SCROLL_DOWN:
            return None if self.scroll_by(self._wheel_lines) else NotImplemented
        if mouse_event.event_type is MouseEventType.SCROLL_UP:
            return None if self.scroll_by(-self._wheel_lines) else NotImplemented
        return NotImplemented


def install_synchronized_output(app: Any) -> bool:
    """Wrap `Vt100_Output.flush` during `Renderer.render` in DEC 2026 sync brackets.

    Each rendered frame is sent in one atomic `flush_stdout` write bracketed by
    `\\x1b[?2026h` and `\\x1b[?2026l`, eliminating mid-frame tearing in Rex, Ghostty,
    iTerm2, Kitty, and WezTerm. Leaves `DummyOutput` and test fakes untouched.
    """
    output = getattr(app, "output", None)
    renderer = getattr(app, "renderer", None)
    if not isinstance(output, Vt100_Output) or renderer is None:
        return False
    if getattr(renderer, "_hillclimb_sync_installed", False):
        return True

    orig_render = renderer.render
    orig_flush = output.flush
    render_depth = 0

    def _sync_flush() -> None:
        if render_depth > 0 and output._buffer:
            output._buffer.insert(0, _SYNC_BEGIN)
            output._buffer.append(_SYNC_END)
        orig_flush()

    def _sync_render(*args: Any, **kwargs: Any) -> Any:
        nonlocal render_depth
        render_depth += 1
        try:
            return orig_render(*args, **kwargs)
        finally:
            render_depth -= 1

    output.flush = _sync_flush  # type: ignore[method-assign]
    renderer.render = _sync_render  # type: ignore[method-assign]
    renderer._hillclimb_sync_installed = True
    return True
