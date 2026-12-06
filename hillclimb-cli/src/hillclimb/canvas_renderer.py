"""Standalone pure-Python Canvas v1 validator, Rich renderer, and split-pane containers."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

__all__ = [
    "Canvas",
    "PanelBoundary",
    "PanelSplit",
    "parse_canvas_spec",
    "render_canvas_bundle",
]

_VALID_KINDS = frozenset({"metrics", "series", "table", "heatmap", "scatter", "plot"})
_VALID_CELL_OPS = frozenset({"gt", "gte", "lt", "lte", "eq", "ne"})
_SPARK_BLOCKS = "▁▂▃▄▅▆▇█"
_BRAILLE_BITS = (
    (0, 0, 0x01),
    (0, 1, 0x02),
    (0, 2, 0x04),
    (1, 0, 0x08),
    (1, 1, 0x10),
    (1, 2, 0x20),
    (0, 3, 0x40),
    (1, 3, 0x80),
)


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _require_str(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _validate_source(source: object, inputs: Mapping[str, Any], idx: int) -> None:
    if not isinstance(source, dict):
        raise ValueError(f"panel[{idx}].from.source must be an object")
    input_name = _require_str(source.get("input"), f"panel[{idx}].from.source.input")
    if input_name not in inputs:
        raise ValueError(f"panel[{idx}] references undeclared input {input_name!r}")
    path = source.get("path")
    if not isinstance(path, str):
        raise ValueError(f"panel[{idx}].from.source.path must be a string")
    transforms = source.get("transform")
    if transforms is not None:
        if not isinstance(transforms, list):
            raise ValueError(f"panel[{idx}].from.source.transform must be a list")
        for t_idx, step in enumerate(transforms):
            if not isinstance(step, dict) or not isinstance(step.get("op"), str):
                raise ValueError(f"panel[{idx}].from.source.transform[{t_idx}] must specify 'op'")
            if step["op"] == "limit":
                count = step.get("count")
                if not _is_int(count) or count < 0:
                    raise ValueError(f"panel[{idx}] limit transform requires non-negative integer 'count'")


def _validate_cell_styles(styles: object, idx: int) -> None:
    if not isinstance(styles, list):
        raise ValueError(f"panel[{idx}].cellStyles must be a list")
    for s_idx, rule in enumerate(styles):
        if not isinstance(rule, dict):
            raise ValueError(f"panel[{idx}].cellStyles[{s_idx}] must be an object")
        _require_str(rule.get("column"), f"panel[{idx}].cellStyles[{s_idx}].column")
        op = rule.get("op")
        if op not in _VALID_CELL_OPS:
            raise ValueError(f"panel[{idx}].cellStyles[{s_idx}].op must be one of {sorted(_VALID_CELL_OPS)}")
        if "value" not in rule:
            raise ValueError(f"panel[{idx}].cellStyles[{s_idx}] missing 'value'")
        _require_str(rule.get("color"), f"panel[{idx}].cellStyles[{s_idx}].color")


def _validate_panel(panel: object, inputs: Mapping[str, Any], idx: int) -> None:
    if not isinstance(panel, dict):
        raise ValueError(f"panel[{idx}] must be an object")
    kind = panel.get("kind")
    if kind not in _VALID_KINDS:
        raise ValueError(f"panel[{idx}].kind {kind!r} is unsupported")
    title = panel.get("title")
    if title is not None and not isinstance(title, str):
        raise ValueError(f"panel[{idx}].title must be a string")
    binding = panel.get("from")
    if not isinstance(binding, dict):
        raise ValueError(f"panel[{idx}].from must be an object")
    _validate_source(binding.get("source"), inputs, idx)

    if kind == "metrics":
        items = binding.get("items")
        if not isinstance(items, list):
            raise ValueError(f"panel[{idx}].from.items must be a list")
        for item_idx, item in enumerate(items):
            if not isinstance(item, dict):
                raise ValueError(f"panel[{idx}].from.items[{item_idx}] must be an object")
            _require_str(item.get("label"), f"panel[{idx}].from.items[{item_idx}].label")
            _require_str(item.get("value"), f"panel[{idx}].from.items[{item_idx}].value")
    elif kind == "series":
        _require_str(binding.get("x"), f"panel[{idx}].from.x")
        _require_str(binding.get("y"), f"panel[{idx}].from.y")
    elif kind == "table":
        columns = binding.get("columns")
        if not isinstance(columns, list) or not columns:
            raise ValueError(f"panel[{idx}].from.columns must be a non-empty list")
        for c_idx, col in enumerate(columns):
            if not isinstance(col, dict):
                raise ValueError(f"panel[{idx}].from.columns[{c_idx}] must be an object")
            _require_str(col.get("header"), f"panel[{idx}].from.columns[{c_idx}].header")
            _require_str(col.get("field"), f"panel[{idx}].from.columns[{c_idx}].field")
        if "cellStyles" in panel and panel["cellStyles"] is not None:
            _validate_cell_styles(panel["cellStyles"], idx)
    elif kind == "heatmap":
        _require_str(binding.get("row"), f"panel[{idx}].from.row")
        _require_str(binding.get("column"), f"panel[{idx}].from.column")
        _require_str(binding.get("value"), f"panel[{idx}].from.value")
    elif kind == "scatter":
        _require_str(binding.get("x"), f"panel[{idx}].from.x")
        _require_str(binding.get("y"), f"panel[{idx}].from.y")
        if binding.get("label") is not None:
            _require_str(binding.get("label"), f"panel[{idx}].from.label")
    elif kind == "plot":
        has_heatmap = all(k in binding for k in ("row", "column", "value"))
        has_scatter = all(k in binding for k in ("x", "y"))
        if not (has_heatmap or has_scatter):
            raise ValueError(f"panel[{idx}] plot requires either (row, column, value) or (x, y)")


def parse_canvas_spec(raw: str) -> dict[str, Any]:
    """Parse and validate a Canvas v1 JSON specification."""
    if not isinstance(raw, str):
        raise ValueError("Canvas spec must be a JSON string")
    try:
        spec = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid Canvas JSON: {exc.msg}") from exc
    if not isinstance(spec, dict):
        raise ValueError("Canvas spec root must be a JSON object")

    version = spec.get("version")
    if not _is_int(version) or version != 1:
        raise ValueError(f"Unsupported Canvas version: {version!r}")

    title = spec.get("title")
    if title is not None and not isinstance(title, str):
        raise ValueError("Canvas title must be a string")

    layout = spec.get("layout")
    if layout is not None:
        if not isinstance(layout, dict):
            raise ValueError("Canvas layout must be an object")
        if "columns" in layout and (not _is_int(layout["columns"]) or layout["columns"] < 1):
            raise ValueError("Canvas layout.columns must be a positive integer")
        if "minColumnWidth" in layout and (
            not _is_int(layout["minColumnWidth"]) or layout["minColumnWidth"] < 1
        ):
            raise ValueError("Canvas layout.minColumnWidth must be a positive integer")

    inputs = spec.get("inputs")
    if not isinstance(inputs, dict) or not inputs:
        raise ValueError("Canvas inputs must be a non-empty object")
    for name, descriptor in inputs.items():
        _require_str(name, "Canvas input name")
        if not isinstance(descriptor, dict):
            raise ValueError(f"Canvas input {name!r} must be an object")
        _require_str(descriptor.get("path"), f"Canvas input {name!r}.path")

    panels = spec.get("panels")
    if not isinstance(panels, list):
        raise ValueError("Canvas panels must be a list")
    for idx, panel in enumerate(panels):
        _validate_panel(panel, inputs, idx)

    return spec


def _resolve_path(document: Any, path: str) -> Any:
    if not path:
        return document
    current = document
    for part in path.split("."):
        if isinstance(current, Mapping):
            current = current.get(part)
        elif isinstance(current, Sequence) and not isinstance(current, (str, bytes)):
            try:
                current = current[int(part)]
            except (ValueError, IndexError):
                return None
        else:
            return None
    return current


def _apply_transforms(data: Any, transforms: Sequence[Mapping[str, Any]] | None) -> Any:
    if not transforms or not isinstance(data, list):
        return data
    rows = list(data)
    for step in transforms:
        op = step.get("op")
        if op == "limit":
            rows = rows[: int(step["count"])]
        elif op == "reverse":
            rows.reverse()
        elif op == "sort":
            field = step.get("field")
            desc = bool(step.get("desc", False))
            if isinstance(field, str):
                rows.sort(
                    key=lambda row: (
                        row.get(field) is None if isinstance(row, Mapping) else True,
                        row.get(field) if isinstance(row, Mapping) else "",
                    ),
                    reverse=desc,
                )
    return rows


def _format_value(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if not math.isfinite(value):
            return "—"
        if abs(value) >= 1000:
            return f"{value:,.2f}"
        if abs(value) >= 1:
            return f"{value:.4g}"
        if value == 0:
            return "0"
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return str(value)


def _match_cell_style(value: Any, styles: Sequence[Mapping[str, Any]], header: str) -> str | None:
    for rule in styles:
        if rule.get("column") != header:
            continue
        op = rule.get("op")
        target = rule.get("value")
        if _is_number(value) and _is_number(target):
            lhs, rhs = float(value), float(target)
            matched = (
                (op == "gt" and lhs > rhs)
                or (op == "gte" and lhs >= rhs)
                or (op == "lt" and lhs < rhs)
                or (op == "lte" and lhs <= rhs)
                or (op == "eq" and lhs == rhs)
                or (op == "ne" and lhs != rhs)
            )
        else:
            matched = (op == "eq" and value == target) or (op == "ne" and value != target)
        if matched:
            return str(rule["color"])
    return None


def _render_to_lines(renderable: Any, width: int) -> list[Text]:
    safe_width = max(12, width)
    console = Console(
        width=safe_width,
        force_terminal=True,
        color_system="truecolor",
        legacy_windows=False,
        soft_wrap=False,
    )
    options = console.options.update_width(safe_width)
    rendered = console.render_lines(renderable, options, pad=True, new_lines=False)
    lines: list[Text] = []
    for segments in rendered:
        text = Text()
        for segment in segments:
            if segment.control is None:
                text.append(segment.text, style=segment.style)
        lines.append(text)
    return lines


def _render_metrics(title: str, binding: Mapping[str, Any], data: Any, width: int) -> Panel:
    source_map = data if isinstance(data, Mapping) else {}
    grid = Table.grid(expand=True, padding=(0, 1))
    grid.add_column(style="dim", no_wrap=True)
    grid.add_column(justify="right", style="bold")
    for item in binding.get("items", []):
        val = source_map.get(item["value"])
        grid.add_row(str(item["label"]), _format_value(val))
    return Panel(grid, title=title, border_style="cyan", box=box.ROUNDED, width=width)


def _render_series(title: str, binding: Mapping[str, Any], data: Any, width: int) -> Panel:
    x_field = str(binding["x"])
    y_field = str(binding["y"])
    rows = data if isinstance(data, list) else []
    points: list[tuple[Any, float]] = []
    for row in rows:
        if isinstance(row, Mapping) and _is_number(row.get(y_field)):
            points.append((row.get(x_field), float(row[y_field])))

    if not points:
        return Panel(Text("No data", style="dim"), title=title, border_style="blue", box=box.ROUNDED, width=width)

    ys = [pt[1] for pt in points]
    y_min, y_max = min(ys), max(ys)
    span = y_max - y_min
    chart_width = max(8, width - 6)
    if len(ys) > chart_width:
        step = len(ys) / chart_width
        sampled = [ys[min(len(ys) - 1, int(i * step))] for i in range(chart_width)]
    else:
        sampled = ys

    spark_chars = []
    for val in sampled:
        if span <= 0:
            idx = len(_SPARK_BLOCKS) // 2
        else:
            idx = int(round(((val - y_min) / span) * (len(_SPARK_BLOCKS) - 1)))
        spark_chars.append(_SPARK_BLOCKS[max(0, min(len(_SPARK_BLOCKS) - 1, idx))])

    body = Text()
    body.append("".join(spark_chars), style="bold green")
    body.append("\n")
    body.append(
        f"min {_format_value(y_min)}  max {_format_value(y_max)}  last {_format_value(ys[-1])}",
        style="dim",
    )
    if points[0][0] is not None and points[-1][0] is not None:
        body.append(
            f"  ({x_field}: {_format_value(points[0][0])}..{_format_value(points[-1][0])})",
            style="dim",
        )
    return Panel(body, title=title, border_style="blue", box=box.ROUNDED, width=width)


def _render_table(
    title: str,
    binding: Mapping[str, Any],
    data: Any,
    cell_styles: Sequence[Mapping[str, Any]],
    width: int,
) -> Panel:
    columns = binding.get("columns", [])
    rows = data if isinstance(data, list) else []
    table = Table(
        box=box.SIMPLE_HEAD,
        expand=True,
        show_edge=False,
        pad_edge=False,
        collapse_padding=True,
    )
    for col in columns:
        table.add_column(str(col["header"]), overflow="ellipsis")
    if not rows:
        table.add_row(*(["—"] + [""] * (len(columns) - 1)))
    else:
        for row in rows[:40]:
            if not isinstance(row, Mapping):
                continue
            rendered_cells: list[Text] = []
            for col in columns:
                header = str(col["header"])
                raw_val = row.get(col["field"])
                color = _match_cell_style(raw_val, cell_styles, header)
                rendered_cells.append(Text(_format_value(raw_val), style=color or ""))
            table.add_row(*rendered_cells)
    return Panel(table, title=title, border_style="magenta", box=box.ROUNDED, width=width)


def _render_heatmap(title: str, binding: Mapping[str, Any], data: Any, width: int) -> Panel:
    row_key = str(binding["row"])
    col_key = str(binding["column"])
    val_key = str(binding["value"])
    rows = data if isinstance(data, list) else []

    row_labels: list[str] = []
    col_labels: list[str] = []
    cells: dict[tuple[str, str], float] = {}
    for item in rows:
        if not isinstance(item, Mapping):
            continue
        r_lbl = str(item.get(row_key, ""))
        c_lbl = str(item.get(col_key, ""))
        raw_v = item.get(val_key)
        if not _is_number(raw_v):
            continue
        if r_lbl not in row_labels:
            row_labels.append(r_lbl)
        if c_lbl not in col_labels:
            col_labels.append(c_lbl)
        cells[(r_lbl, c_lbl)] = float(raw_v)

    if not cells:
        return Panel(Text("No data", style="dim"), title=title, border_style="yellow", box=box.ROUNDED, width=width)

    max_cols = max(1, min(len(col_labels), max(1, (width - 18) // 6)))
    shown_cols = col_labels[:max_cols]
    values = list(cells.values())
    v_min, v_max = min(values), max(values)
    v_span = v_max - v_min

    table = Table(box=box.SIMPLE_HEAD, expand=True, show_edge=False, pad_edge=False)
    table.add_column("", style="bold", no_wrap=True, overflow="ellipsis")
    for col in shown_cols:
        table.add_column(col[:8], justify="center", no_wrap=True, overflow="ellipsis")

    for r_lbl in row_labels[:24]:
        rendered: list[Text] = [Text(r_lbl[:14], style="bold")]
        for c_lbl in shown_cols:
            val = cells.get((r_lbl, c_lbl))
            if val is None:
                rendered.append(Text("·", style="dim"))
            else:
                norm = 0.5 if v_span <= 0 else (val - v_min) / v_span
                if val > 0:
                    style = "#45B78D" if norm >= 0.5 else "#8FD6B8"
                elif val < 0:
                    style = "#CF655F"
                else:
                    style = "dim"
                rendered.append(Text(_format_value(val), style=style))
        table.add_row(*rendered)

    return Panel(table, title=title, border_style="yellow", box=box.ROUNDED, width=width)


def _render_scatter(title: str, binding: Mapping[str, Any], data: Any, width: int) -> Panel:
    x_key = str(binding["x"])
    y_key = str(binding["y"])
    label_key = binding.get("label")
    rows = data if isinstance(data, list) else []

    points: list[tuple[float, float, str]] = []
    for item in rows:
        if not isinstance(item, Mapping):
            continue
        x_val = item.get(x_key)
        y_val = item.get(y_key)
        if _is_number(x_val) and _is_number(y_val):
            lbl = str(item.get(label_key, "")) if isinstance(label_key, str) else ""
            points.append((float(x_val), float(y_val), lbl))

    if not points:
        return Panel(Text("No data", style="dim"), title=title, border_style="green", box=box.ROUNDED, width=width)

    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    x_span = x_max - x_min
    y_span = y_max - y_min

    plot_cols = max(10, min(44, width - 16))
    plot_rows = 6
    grid = [[0 for _ in range(plot_cols)] for _ in range(plot_rows)]

    for px, py, _ in points:
        nx = 0.5 if x_span <= 0 else (px - x_min) / x_span
        ny = 0.5 if y_span <= 0 else (py - y_min) / y_span
        dot_x = min(plot_cols * 2 - 1, max(0, int(round(nx * (plot_cols * 2 - 1)))))
        dot_y = min(plot_rows * 4 - 1, max(0, int(round((1.0 - ny) * (plot_rows * 4 - 1)))))
        cell_x, sub_x = divmod(dot_x, 2)
        cell_y, sub_y = divmod(dot_y, 4)
        for bx, by, bit in _BRAILLE_BITS:
            if bx == sub_x and by == sub_y:
                grid[cell_y][cell_x] |= bit
                break

    body = Text()
    for r_idx, row_bits in enumerate(grid):
        if r_idx == 0:
            axis = f"{_format_value(y_max):>8} │"
        elif r_idx == plot_rows - 1:
            axis = f"{_format_value(y_min):>8} │"
        else:
            axis = "         │"
        body.append(axis, style="dim")
        body.append("".join(chr(0x2800 + bits) for bits in row_bits), style="bold cyan")
        body.append("\n")

    body.append("         └" + "─" * plot_cols + "\n", style="dim")
    body.append(
        f"         {x_key}: {_format_value(x_min)} .. {_format_value(x_max)}   {y_key}: {_format_value(y_min)} .. {_format_value(y_max)}",
        style="dim",
    )
    labeled = [lbl for _, _, lbl in points if lbl][:6]
    if labeled:
        body.append("\n" + ", ".join(labeled), style="dim")
    return Panel(body, title=title, border_style="green", box=box.ROUNDED, width=width)


def _pad_line(line: Text, width: int) -> Text:
    copy = line.copy()
    shortfall = width - copy.cell_len
    if shortfall > 0:
        copy.append(" " * shortfall)
    elif shortfall < 0:
        copy.truncate(width)
    return copy


class Canvas:
    """Declarative Canvas v1 loader and Rich line renderer."""

    def __init__(self) -> None:
        self.error: str | None = None
        self.resolved: list[dict[str, Any]] = []
        self._path: Path | None = None
        self._spec: dict[str, Any] | None = None
        self._memory_inputs: Mapping[str, Any] | None = None

    def load(self, path: str | Path) -> None:
        """Load and validate a Canvas v1 JSON view from disk."""
        target = Path(path)
        try:
            raw = target.read_text(encoding="utf-8")
            spec = parse_canvas_spec(raw)
        except (OSError, UnicodeDecodeError, ValueError, TypeError) as exc:
            self.error = str(exc)
            self._spec = None
            self._memory_inputs = None
            self.resolved = []
            return
        self._path = target
        self._spec = spec
        self._memory_inputs = None
        self.error = None

    def load_bundle(self, spec: Mapping[str, Any], inputs: Mapping[str, Any]) -> None:
        """Load and validate a Canvas v1 spec + in-memory input documents with zero I/O."""
        try:
            validated = parse_canvas_spec(json.dumps(dict(spec), separators=(",", ":")))
        except (ValueError, TypeError) as exc:
            self.error, self._spec, self._memory_inputs, self.resolved = str(exc), None, None, []
            return
        self._path, self._spec, self._memory_inputs, self.error = None, validated, dict(inputs), None

    def _load_inputs(self) -> dict[str, Any]:
        assert self._spec is not None
        if self._memory_inputs is not None:
            return {k: self._memory_inputs[k] for k in self._spec["inputs"] if k in self._memory_inputs}
        assert self._path is not None
        base_dir = self._path.parent
        return {k: json.loads((base_dir / d["path"]).read_text(encoding="utf-8")) for k, d in self._spec["inputs"].items()}

    def _render_panel(
        self,
        panel: Mapping[str, Any],
        inputs: Mapping[str, Any],
        width: int,
    ) -> tuple[list[Text], dict[str, Any]]:
        kind = str(panel["kind"])
        title = str(panel.get("title") or kind)
        binding = panel["from"]
        source = binding["source"]
        try:
            root = inputs[source["input"]]
            data = _resolve_path(root, source["path"])
            data = _apply_transforms(data, source.get("transform"))
            if kind == "metrics":
                renderable = _render_metrics(title, binding, data, width)
            elif kind == "series":
                renderable = _render_series(title, binding, data, width)
            elif kind == "table":
                renderable = _render_table(title, binding, data, panel.get("cellStyles") or (), width)
            elif kind == "heatmap":
                renderable = _render_heatmap(title, binding, data, width)
            elif kind == "scatter":
                renderable = _render_scatter(title, binding, data, width)
            elif kind == "plot":
                if "row" in binding and "column" in binding:
                    renderable = _render_heatmap(title, binding, data, width)
                else:
                    renderable = _render_scatter(title, binding, data, width)
            else:
                raise ValueError(f"Unsupported panel kind: {kind}")
            return _render_to_lines(renderable, width), {
                "title": title,
                "kind": kind,
                "error": None,
            }
        except (KeyError, ValueError, TypeError, ZeroDivisionError) as exc:
            err_panel = Panel(
                Text(str(exc), style="bold red"),
                title=title,
                border_style="red",
                box=box.ROUNDED,
                width=width,
            )
            return _render_to_lines(err_panel, width), {
                "title": title,
                "kind": kind,
                "error": str(exc),
            }

    def lines(
        self,
        context: Mapping[str, Any],
        revision: Any,
        width: int,
    ) -> list[tuple[Text, Any]]:
        """Render the loaded Canvas into styled Rich Text lines."""
        del context, revision
        safe_width = max(20, int(width))
        if self.error or self._spec is None or (self._path is None and self._memory_inputs is None):
            message = self.error or "No canvas loaded"
            return [(Text(message, style="bold red"), None)]

        try:
            inputs = self._load_inputs()
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            self.error = str(exc)
            self.resolved = []
            return [(Text(self.error, style="bold red"), None)]

        layout_cfg = self._spec.get("layout") or {}
        requested_cols = int(layout_cfg.get("columns", 1))
        min_col_width = int(layout_cfg.get("minColumnWidth", 36))
        gap = 2
        if requested_cols > 1 and safe_width >= requested_cols * min_col_width + (requested_cols - 1) * gap:
            num_cols = requested_cols
            col_width = (safe_width - (num_cols - 1) * gap) // num_cols
        else:
            num_cols = 1
            col_width = safe_width

        output: list[tuple[Text, Any]] = []
        title = self._spec.get("title")
        if title:
            output.append((Text(str(title), style="bold white"), None))

        self.resolved = []
        rendered_blocks: list[list[Text]] = []
        for panel in self._spec.get("panels", []):
            panel_lines, meta = self._render_panel(panel, inputs, col_width)
            self.resolved.append(meta)
            rendered_blocks.append(panel_lines)

        if num_cols == 1:
            for block in rendered_blocks:
                for line in block:
                    output.append((line, None))
        else:
            for idx in range(0, len(rendered_blocks), num_cols):
                row_blocks = rendered_blocks[idx : idx + num_cols]
                height = max((len(block) for block in row_blocks), default=0)
                blank = Text(" " * col_width)
                for row_i in range(height):
                    combined = Text()
                    for col_i, block in enumerate(row_blocks):
                        if col_i > 0:
                            combined.append(" " * gap)
                        cell_line = _pad_line(block[row_i], col_width) if row_i < len(block) else blank
                        combined.append_text(cell_line)
                    output.append((combined, None))

        return output


def render_canvas_bundle(
    spec: Mapping[str, Any],
    inputs: Mapping[str, Any],
    *,
    width: int = 100,
) -> list[Text]:
    """Pure zero-I/O Canvas v1 rendering over in-memory projected documents."""
    canvas = Canvas()
    canvas.load_bundle(spec, inputs)
    return [line for line, _ in canvas.lines({}, 0, max(20, int(width)))]


try:
    from prompt_toolkit.layout.containers import Container, VSplit, Window
    from prompt_toolkit.layout.controls import FormattedTextControl
    from prompt_toolkit.layout.dimension import Dimension
    from prompt_toolkit.mouse_events import MouseEvent, MouseEventType

    class _BoundaryControl(FormattedTextControl):
        def __init__(self, divider: Any) -> None:
            super().__init__(text="│")
            self._divider = divider

        def mouse_handler(self, mouse_event: MouseEvent):
            if mouse_event.event_type == MouseEventType.MOUSE_DOWN:
                self._divider.panel_dragging = True
                return None
            if mouse_event.event_type == MouseEventType.MOUSE_UP:
                self._divider.panel_dragging = False
                return None
            return NotImplemented

    class PanelBoundary(Window):
        """Draggable 1-column vertical divider between split panes."""

        def __init__(self, divider: Any) -> None:
            self.divider = divider
            super().__init__(
                content=_BoundaryControl(divider),
                width=Dimension.exact(1),
                char="│",
                style="class:panel-boundary",
            )

    class PanelSplit(Container):
        """Horizontal split container supporting mouse-drag pane resizing."""

        def __init__(self, divider: Any, children: Sequence[Any]) -> None:
            self.divider = divider
            self._inner = VSplit(list(children))
            self._last_width = 0

        def reset(self) -> None:
            self._inner.reset()

        def preferred_width(self, max_available_width: int) -> Dimension:
            return self._inner.preferred_width(max_available_width)

        def preferred_height(self, width: int, max_available_height: int) -> Dimension:
            return self._inner.preferred_height(width, max_available_height)

        def write_to_screen(
            self,
            screen,
            mouse_handlers,
            write_position,
            parent_style: str,
            erase_bg: bool,
            z_index: int | None,
        ) -> None:
            self._last_width = write_position.width
            right_cols = self.divider.columns or (write_position.width // 2)
            self.divider.panel_boundary_x = max(0, write_position.width - right_cols - 1)
            self._inner.write_to_screen(
                screen,
                mouse_handlers,
                write_position,
                parent_style,
                erase_bg,
                z_index,
            )

            def _drag_handler(mouse_event: MouseEvent):
                if not getattr(self.divider, "panel_dragging", False):
                    return NotImplemented
                if mouse_event.event_type in (
                    MouseEventType.MOUSE_MOVE,
                    MouseEventType.MOUSE_UP,
                ):
                    new_right = max(24, self._last_width - mouse_event.position.x - 1)
                    self.divider.resize_panel(new_right)
                    if mouse_event.event_type == MouseEventType.MOUSE_UP:
                        self.divider.panel_dragging = False
                    return None
                return NotImplemented

            if getattr(self.divider, "panel_dragging", False):
                mouse_handlers.set_mouse_handler_for_range(
                    x_min=write_position.xpos,
                    x_max=write_position.xpos + write_position.width,
                    y_min=write_position.ypos,
                    y_max=write_position.ypos + write_position.height,
                    handler=_drag_handler,
                )

        def get_children(self) -> list[Container]:
            return [self._inner]

except ModuleNotFoundError:

    class PanelBoundary:  # type: ignore[no-redef]
        """Placeholder raising when prompt_toolkit is not installed."""

        def __init__(self, divider: Any) -> None:
            del divider
            raise ModuleNotFoundError("No module named 'prompt_toolkit'", name="prompt_toolkit")

    class PanelSplit:  # type: ignore[no-redef]
        """Placeholder raising when prompt_toolkit is not installed."""

        def __init__(self, divider: Any, children: Sequence[Any]) -> None:
            del divider, children
            raise ModuleNotFoundError("No module named 'prompt_toolkit'", name="prompt_toolkit")
