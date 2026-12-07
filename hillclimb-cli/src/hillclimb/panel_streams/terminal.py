"""Live terminal view shared by Hillclimb, Rex splits, and MCP capture (SYN-6234)."""

from __future__ import annotations

import asyncio
import json
import sys
import unicodedata
from collections.abc import Mapping
from copy import deepcopy
from threading import Lock
from typing import Any

from rich.console import Console
from rich.text import Text

from .client import PanelStreamClient, PanelStreamClientError
from .contracts import EventKind, StreamError
from .projection import (
    PanelDefinition,
    PanelProjection,
    PanelRow,
    TemperPanelReading,
    source_health,
    temper_context,
)
from .store import validate_identifier
from .views import PanelView

__all__ = [
    "TerminalPanel",
    "preview_terminal_panel",
    "render_terminal_panel",
    "run_terminal_panel",
]

_HISTORY_EVENTS_MAX = 1024
_REFRESH_INTERVAL_SECONDS = 1.0
_REQUEST_TIMEOUT_SECONDS = 4.0
_WRAP_CONSOLE = Console()
_DEFAULT_COLUMNS = ("candidate_id", "lane", "phase", "hypothesis", "test_outcome")
_LABELS = {
    "candidate_id": "Candidate",
    "candidate_revision": "Revision",
    "parent_revision": "Parent",
    "artifact_id": "Artifact",
    "test_outcome": "Tests",
}

_RowKey = tuple[str, EventKind, str]


class TerminalPanel:
    def __init__(
        self,
        base_url: str,
        panel_id: str,
        *,
        token: str | None = None,
        client: PanelStreamClient | None = None,
    ) -> None:
        self.panel_id = validate_identifier(panel_id, "panel_id")
        self._client = (
            client
            if client is not None
            else PanelStreamClient(
                base_url, token=token, timeout=_REQUEST_TIMEOUT_SECONDS
            )
        )
        self._owns_client = client is None
        self._refresh_lock = Lock()
        self._state_lock = Lock()
        self._view: PanelProjection | None = None
        self._selection: _RowKey | None = None
        self._details = True
        self._detail_offset = 0
        self._failure: str | None = None
        self._closed = False

    def close(self) -> None:
        with self._refresh_lock:
            if not self._closed and self._owns_client:
                self._client.close()
            self._closed = True

    def refresh(self) -> PanelProjection:
        """Refresh the definition and one journal page outside the render lock."""
        with self._refresh_lock:
            if self._closed:
                raise StreamError("panel_closed", f"Panel {self.panel_id} is closed")
            with self._state_lock:
                previous = self._view
            try:
                current = self._read_update(previous)
            except (PanelStreamClientError, StreamError) as exc:
                with self._state_lock:
                    self._failure = str(exc)
                raise
            with self._state_lock:
                self._view = current
                self._failure = None
                selected = _selected(current, self._selection)
                key = selected.key if selected is not None else None
                if key != self._selection:
                    self._selection = key
                    self._detail_offset = 0
            return current

    def _read_update(self, previous: PanelProjection | None) -> PanelProjection:
        panel = self._client.get_panel(self.panel_id)
        definition = PanelDefinition.from_payload(panel)
        if definition.panel_id != self.panel_id:
            raise StreamError(
                "invalid_panel", "Panel response returned a different panel ID"
            )
        if previous is None or previous.definition.stream_ids != definition.stream_ids:
            view = self._client.snapshot(definition.stream_ids)
        else:
            try:
                page = self._client.events(definition.stream_ids, after=previous.cursor)
            except PanelStreamClientError as exc:
                if exc.code != "snapshot_required":
                    raise
                view = self._client.snapshot(definition.stream_ids)
            else:
                received = page.get("events")
                cursor = page.get("cursor")
                has_more = page.get("has_more")
                if (
                    not isinstance(received, list)
                    or type(cursor) is not int
                    or cursor < previous.cursor
                    or type(has_more) is not bool
                    or (has_more and not received)
                ):
                    raise StreamError(
                        "invalid_snapshot", "Invalid journal page or cursor"
                    )
                if received and (
                    not isinstance(received[0], Mapping)
                    or type(received[0].get("cursor")) is not int
                    or received[0]["cursor"] <= previous.cursor
                ):
                    raise StreamError(
                        "invalid_snapshot", "Journal page contains a replayed cursor"
                    )
                if (
                    not received
                    and cursor == previous.cursor
                    and has_more == previous.has_more
                    and definition == previous.definition
                ):
                    return previous
                events = [*previous.events, *received]
                view = {
                    "events": events[-_HISTORY_EVENTS_MAX:],
                    "cursor": cursor,
                    "truncated": previous.truncated
                    or len(events) > _HISTORY_EVENTS_MAX,
                    "has_more": has_more,
                }
        return PanelProjection.from_payloads(panel, view)

    def move_selection(self, delta: int) -> None:
        with self._state_lock:
            if self._view is None or not self._view.rows:
                return
            rows = self._view.rows
            index = _selected_index(rows, self._selection)
            target = min(max(index + delta, 0), len(rows) - 1)
            if rows[target].key != self._selection:
                self._selection = rows[target].key
                self._detail_offset = 0

    def toggle_details(self) -> None:
        with self._state_lock:
            self._details = not self._details

    def scroll_detail(self, delta: int) -> None:
        with self._state_lock:
            self._detail_offset = max(self._detail_offset + delta, 0)

    def render(self, *, width: int, height: int) -> Text:
        with self._state_lock:
            return self._render_locked(width=width, height=height)

    def capture(self, *, width: int = 80, height: int = 24) -> dict[str, Any]:
        with self._state_lock:
            view = self._view
            row = _selected(view, self._selection)
            return {
                "text": self._render_locked(width=width, height=height).plain,
                "panel_id": self.panel_id,
                "revision": view.definition.revision if view is not None else None,
                "cursor": view.cursor if view is not None else None,
                "state": "degraded"
                if self._failure is not None
                else ("live" if view is not None else "loading"),
                "error": self._failure,
                "truncated": view.truncated if view is not None else None,
                "has_more": view.has_more if view is not None else None,
                "views": list(view.definition.views) if view is not None else [],
                "selection": (
                    {
                        "stream_id": row.stream_id,
                        "kind": str(row.kind),
                        "id": row.row_id,
                    }
                    if row is not None
                    else None
                ),
                "evidence": deepcopy(dict(row.fields)) if row is not None else None,
                "temper": deepcopy(list(view.temper)) if view is not None else [],
                "temper_status": deepcopy(list(view.temper_status))
                if view is not None
                else [],
            }

    def _render_locked(self, *, width: int, height: int) -> Text:
        return render_terminal_panel(
            self._view,
            width=width,
            height=height,
            selection=self._selection,
            details=self._details,
            detail_offset=self._detail_offset,
            failure=self._failure,
        )


def preview_terminal_panel(
    client: PanelStreamClient,
    panel_id: str,
    definition: Mapping[str, object],
    *,
    expected_revision: int,
) -> dict[str, Any]:
    receipt = client.preview_panel(
        panel_id, definition, expected_revision=expected_revision,
    )
    validated = receipt["definition"]
    snapshot = client.snapshot(validated["stream_ids"])
    projection = PanelProjection.from_payloads(
        {
            "panel_id": panel_id,
            "revision": expected_revision + 1,
            "definition": validated,
        },
        snapshot,
    )
    return {
        **receipt,
        "preview_text": render_terminal_panel(projection, width=88, height=24).plain,
        "preview_cursor": projection.cursor,
    }


def render_terminal_panel(
    projection: PanelProjection | None,
    *,
    width: int,
    height: int,
    selection: _RowKey | None = None,
    details: bool = True,
    detail_offset: int = 0,
    failure: str | None = None,
) -> Text:
    """Render a bounded terminal view without interpreting journal text as terminal markup."""
    if width < 1 or height < 1:
        return Text()
    if projection is None:
        return _crop(
            failure if failure is not None else "Loading panel…", width, style="dim"
        )
    definition = projection.definition
    status = f"Revision {definition.revision}  ·  Cursor {projection.cursor}"
    if projection.truncated:
        status += "  ·  Recent history"
    if projection.has_more:
        status += "  ·  Catching up"
    lines = [
        _crop(definition.title, width, style="bold cyan"),
        _crop(status, width, style="dim"),
    ]
    if failure is not None:
        lines.append(_crop(f"Stale · {failure}", width, style="bold yellow"))
    latest_health = {
        event["stream_id"]: state["state"]
        for event in projection.events
        if (state := source_health(event)) is not None
    }
    unavailable = [
        stream_id for stream_id, state in latest_health.items() if state == "unavailable"
    ]
    if unavailable:
        sources = ", ".join(unavailable)
        lines.append(_crop(f"Source unavailable · {sources}", width, style="yellow"))
    footer = _temper_footer(projection, width=width, height=min(max(height // 4, 1), 4))
    body_height = max(height - len(lines) - len(footer), 0)
    if projection.rows and body_height:
        index = _selected_index(projection.rows, selection)
        lines.extend(
            _render_views(
                projection,
                width=width,
                height=body_height,
                index=index,
                details=details,
                detail_offset=detail_offset,
            )
        )
    elif body_height:
        lines.append(_crop("No events", width, style="dim"))
    lines.extend(footer)
    if len(lines) > height and footer and height > 1:
        lines = [*lines[: height - len(footer)], *footer]
    return Text("\n").join(lines[:height])


def run_terminal_panel(
    base_url: str, panel_id: str, *, token: str | None = None, once: bool = False
) -> int:
    """Open a terminal panel or print a single capture for a noninteractive caller."""
    panel = TerminalPanel(base_url, panel_id, token=token)
    try:
        try:
            panel.refresh()
        except (PanelStreamClientError, StreamError) as exc:
            Console(stderr=True).print(Text(str(exc)))
            return 1
        if once or not (sys.stdin.isatty() and sys.stdout.isatty()):
            console = Console()
            console.print(panel.render(width=console.width, height=console.height))
            return 0
        _run_interactive(panel)
        return 0
    finally:
        panel.close()


def _run_interactive(panel: TerminalPanel) -> None:
    from prompt_toolkit.application import Application
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.layout import Layout, Window
    from prompt_toolkit.layout.controls import FormattedTextControl

    bindings = KeyBindings()

    @bindings.add("q")
    @bindings.add("c-c")
    def close(event: Any) -> None:
        event.app.exit()

    @bindings.add("up")
    def previous(event: Any) -> None:
        panel.move_selection(-1)

    @bindings.add("down")
    def next_row(event: Any) -> None:
        panel.move_selection(1)

    @bindings.add("pageup")
    def page_up(event: Any) -> None:
        panel.scroll_detail(-5)

    @bindings.add("pagedown")
    def page_down(event: Any) -> None:
        panel.scroll_detail(5)

    @bindings.add("enter")
    def toggle_details(event: Any) -> None:
        panel.toggle_details()

    def content() -> list[tuple[str, str]]:
        size = app.output.get_size()
        rich_text = panel.render(width=size.columns, height=size.rows)
        fragments = []
        for segment in rich_text.render(_WRAP_CONSOLE, end=""):
            style = segment.style
            if style is None:
                fragments.append(("", segment.text))
                continue
            attributes = []
            if style.bold:
                attributes.append("bold")
            if style.dim:
                attributes.append("#909090")
            if style.color is not None:
                attributes.append(f"ansi{style.color.name}")
            fragments.append((" ".join(attributes), segment.text))
        return fragments

    async def refresh() -> None:
        # The viewer owns this task for its lifetime. The controller records stale read failures.
        while True:
            await asyncio.sleep(_REFRESH_INTERVAL_SECONDS)
            try:
                await asyncio.to_thread(panel.refresh)
            except (PanelStreamClientError, StreamError):
                app.invalidate()
                continue
            app.invalidate()

    app: Application[None] = Application(
        layout=Layout(
            Window(FormattedTextControl(content, show_cursor=False), wrap_lines=False)
        ),
        key_bindings=bindings,
        full_screen=True,
    )
    app.run(pre_run=lambda: app.create_background_task(refresh()))


def _selected_index(rows: tuple[PanelRow, ...], key: _RowKey | None) -> int:
    return next((index for index, row in enumerate(rows) if row.key == key), 0)


def _selected(
    projection: PanelProjection | None, selection: _RowKey | None
) -> PanelRow | None:
    if projection is None or not projection.rows:
        return None
    return projection.rows[_selected_index(projection.rows, selection)]


def _render_views(
    projection: PanelProjection,
    *,
    width: int,
    height: int,
    index: int,
    details: bool,
    detail_offset: int,
) -> list[Text]:
    configured = projection.definition.views
    visible = tuple(
        view
        for view in configured
        if view != PanelView.EVIDENCE or details or len(configured) == 1
    )
    row = projection.rows[index]
    lines: list[Text] = []
    for position, view in enumerate(visible):
        remaining = height - len(lines)
        if remaining < 1:
            break
        later = len(visible) - position - 1
        reserve = 2 if remaining >= 2 * (later + 1) else 1
        available = max(remaining - later * reserve, 1)
        if later > 0:
            fraction = 2 if view == PanelView.EVIDENCE else 4
            available = min(available, max(height // fraction, 2))
        lines.append(_crop(str(view).capitalize(), width, style="bold"))
        body_height = available - 1
        if body_height == 0:
            continue
        if view == PanelView.TIMELINE:
            lines.extend(
                _render_rows(projection, width=width, height=body_height, index=index)
            )
        elif view == PanelView.EVIDENCE:
            lines.extend(
                _render_detail(
                    row, width=width, height=body_height, offset=detail_offset
                )
            )
        else:
            lines.extend(
                _render_measurements(projection, row, width=width, height=body_height)
            )
    return lines


def _render_measurements(
    projection: PanelProjection, row: PanelRow, *, width: int, height: int
) -> list[Text]:
    if row.kind == EventKind.CANDIDATE:
        samples = [(None, sample) for sample in row.fields.get("measurements", [])]
    else:
        samples = [
            (event["stream_id"], event["payload"])
            for event in projection.events
            if event["kind"] == EventKind.MEASUREMENT
        ]
    if not samples:
        return [_crop("No measurements", width, style="dim")]
    lines = []
    for stream_id, sample in samples[-height:]:
        summary = (
            f"{sample['objective_id']} [{sample['split']}] {_measurement_value(sample)}"
        )
        if stream_id is not None:
            summary += f" · {stream_id}"
        if "seed_id" in sample:
            summary += f" · Seed {sample['seed_id']}"
        lines.append(_crop(summary, width))
    return lines


def _render_rows(
    projection: PanelProjection, *, width: int, height: int, index: int
) -> list[Text]:
    rows = projection.rows
    columns = projection.definition.columns
    if not columns and rows[index].kind == EventKind.CANDIDATE:
        columns = _DEFAULT_COLUMNS
    # A compact summary displays the selected identity even when a custom column list omits it.
    wide = width >= 72 and bool(columns) and height >= 2
    lines = []
    if wide:
        lines.append(
            _row_line(
                [_label(column) for column in columns],
                width=width,
                marker="  ",
                style="dim",
            )
        )
    visible = height - len(lines)
    start = min(max(index - visible // 2, 0), max(len(rows) - visible, 0))
    for position in range(start, min(start + visible, len(rows))):
        row = rows[position]
        marker = "› " if position == index else "  "
        style = "bold cyan" if position == index else ""
        if wide:
            values = [_field_value(row, column) for column in columns]
            lines.append(_row_line(values, width=width, marker=marker, style=style))
        else:
            fields = [row.row_id]
            if row.kind == EventKind.CANDIDATE:
                fields.extend(_field_value(row, name) for name in ("lane", "phase"))
            else:
                fields = [row.stream_id, _event_summary(row), str(row.kind), row.row_id]
            lines.append(_crop(marker + " · ".join(fields), width, style=style))
    return lines


def _row_line(values: list[str], *, width: int, marker: str, style: str) -> Text:
    available = width - 2
    values = values[: max(1, available // 8)]
    cell_width = max((available - 2 * (len(values) - 1)) // len(values), 1)
    line = Text(marker, style=style)
    for value in values:
        cell = _crop(value, cell_width, style=style)
        cell.pad_right(cell_width - cell.cell_len)
        line.append(cell)
        line.append("  ")
    line.truncate(width)
    return line


def _field_value(row: PanelRow, field: str) -> str:
    if field == "stream_id":
        return row.stream_id
    if field == "kind":
        return str(row.kind)
    return _display(row.fields.get(field))


def _event_summary(row: PanelRow) -> str:
    fields = row.fields
    if row.kind == EventKind.MEASUREMENT:
        return f"{fields['objective_id']} {_measurement_value(fields)}"
    if row.kind == EventKind.PROGRESS:
        return f"{fields['completed']} {_display(fields['unit'])}"
    if row.kind == EventKind.PHASE:
        return _display(fields["state"])
    if row.kind == EventKind.ARTIFACT:
        return _display(fields["title"])
    if row.kind == EventKind.DERIVED:
        return _display(fields["box_id"])
    return _display(fields.get("schema_id"))


def _render_detail(
    row: PanelRow, *, width: int, height: int, offset: int
) -> list[Text]:
    if height == 1:
        return [_crop(f"{row.row_id} · {row.stream_id}", width, style="bold")]
    lines = [_crop(f"{row.row_id} · {row.stream_id}", width, style="bold")]
    values = _detail_values(row)
    wrap_width = max(width, 1)
    wrapped: list[Text] = []
    for label, raw in values:
        note = Text()
        note.append(label + "  ", style="dim")
        note.append(_clean(raw, multiline=True))
        wrapped.extend(note.wrap(_WRAP_CONSOLE, wrap_width, overflow="fold"))
    start = min(offset, max(0, len(wrapped) - height + 1))
    lines.extend(wrapped[start : start + height - 1])
    return lines


def _detail_values(row: PanelRow) -> list[tuple[str, str]]:
    fields = row.fields
    if row.kind == EventKind.CANDIDATE:
        artifact = fields.get("artifact")
        diff = fields.get("diff_artifact")
        evidence = [
            ("Lane", _display(fields.get("lane"))),
            ("Phase", _display(fields["phase"])),
            ("Hypothesis", _display(fields.get("hypothesis"))),
        ]
        if "test_outcome" in fields:
            evidence.append(("Tests", _display(fields["test_outcome"])))
        if isinstance(diff, Mapping):
            evidence.append(("Diff", _artifact_detail(diff)))
        elif "diff_artifact_id" in fields:
            evidence.append(("Diff", _display(fields["diff_artifact_id"])))
        if isinstance(artifact, Mapping):
            label = "Diff" if "diff" in str(artifact["title"]).lower() else "Artifact"
            evidence.append(
                (label, _artifact_detail(artifact, include_content=diff is None))
            )
        elif "artifact_id" in fields:
            evidence.append(("Artifact", _display(fields["artifact_id"])))
        return [
            *evidence,
            ("Revision", _display(fields["candidate_revision"])),
            ("Parent", _display(fields["parent_revision"])),
            ("Decision", _display(fields.get("decision"))),
        ]
    if row.kind == EventKind.MEASUREMENT:
        return [
            ("Objective", _display(fields["objective_id"])),
            ("Split", _display(fields["split"])),
            ("Measurement", _display(fields["measurement_kind"])),
            ("Evidence", _display(fields["evidence_id"])),
        ]
    return [(_label(key), _display(value)) for key, value in fields.items()]


def _artifact_detail(
    artifact: Mapping[str, Any], *, include_content: bool = True
) -> str:
    detail = f"{_display(artifact['title'])} · {_display(artifact['artifact_id'])}"
    if include_content and "content" in artifact:
        return detail + "\n" + _display(artifact["content"])
    return detail


def _measurement_value(fields: Mapping[str, Any]) -> str:
    if fields["value"] is None:
        return _display(fields.get("availability"))
    value = f"{_display(fields['value'])} {_display(fields['unit'])}"
    availability = fields.get("availability", "observed")
    return value if availability == "observed" else f"{value} ({availability})"


def _temper_footer(
    projection: PanelProjection, *, width: int, height: int
) -> list[Text]:
    readings = sorted(
        projection.temper_readings,
        key=lambda reading: (
            temper_context(reading.current).get("state") == "error",
            reading.current["cursor"],
        ),
        reverse=True,
    )
    return [_render_temper_reading(reading, width) for reading in readings[:height]]


def _render_temper_reading(reading: TemperPanelReading, width: int) -> Text:
    latest = temper_context(reading.current)
    if reading.current["kind"] == EventKind.EXTENSION:
        state = latest["state"]
        fields = ["Temper", state, f"{latest['box_id']} r{latest['box_revision']}"]
        if error := latest.get("error"):
            fields.append(error)
        elif reading.sample is not None:
            sample = temper_context(reading.sample)["value"]
            if isinstance(sample, Mapping):
                availability = sample.get("availability")
                if isinstance(availability, str):
                    fields.append(availability)
                if sample.get("value") is not None:
                    fields.append(
                        f"{_display(sample['value'])} {_display(sample.get('unit'))}"
                    )
            else:
                fields.append(_display(sample))
        if latest["source_cursor"] > 0:
            fields.append(f"Input #{latest['source_cursor']}")
        return _crop(
            " · ".join(fields),
            width,
            style="bold yellow" if state == "error" else "dim",
        )
    value = latest["value"]
    identity = f"{latest['box_id']} r{latest['box_revision']}"
    if isinstance(value, Mapping) and "phase" in value and "availability" in value:
        fields = ["Temper", _display(value["phase"]), _display(value["availability"])]
        if value.get("value") is not None:
            fields.append(f"{_display(value['value'])} {_display(value.get('unit'))}")
        fields.append(identity)
        fields.append(f"Input #{latest['source_cursor']}")
    else:
        if isinstance(value, Mapping):
            value = " · ".join(
                f"{_label(key)} {_display(item)}" for key, item in value.items()
            )
        fields = ["Temper", identity, _display(value)]
    return _crop(" · ".join(fields), width, style="dim")


def _label(field: str) -> str:
    return _LABELS.get(field, field.replace("_", " ").capitalize())


def _display(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _crop(value: str, width: int, *, style: str = "") -> Text:
    line = Text(_clean(value), style=style)
    line.truncate(width, overflow="ellipsis")
    return line


def _clean(value: str, *, multiline: bool = False) -> str:
    return "".join(
        character
        if unicodedata.category(character) not in {"Cc", "Cf"}
        or (multiline and character == "\n")
        else " "
        for character in value
    )
