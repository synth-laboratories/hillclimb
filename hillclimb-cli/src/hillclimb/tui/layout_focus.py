"""Cycle focus over visible TUI layout windows."""

from __future__ import annotations

from typing import Any

__all__ = ["cycle_focus_window", "ensure_focus_visible"]


def _window_is_focusable(window: Any) -> bool:
    content = getattr(window, "content", None)
    check = getattr(content, "is_focusable", None)
    return bool(check()) if callable(check) else True


def _live_layout_windows(layout: Any) -> set[Any] | None:
    finder = getattr(layout, "find_all_windows", None)
    if not callable(finder):
        return None
    try:
        return set(finder())
    except Exception:
        return None


def cycle_focus_window(
    layout: Any,
    candidates: list[Any],
    *,
    fallback: Any,
    reverse: bool = False,
) -> Any:
    """Safely cycle focus across currently visible, focusable windows without jumping to hidden panes."""
    live_windows = _live_layout_windows(layout)
    visible: list[Any] = []
    for win in candidates:
        if win is None or win in visible:
            continue
        if live_windows is not None and win not in live_windows:
            continue
        if not _window_is_focusable(win):
            continue
        visible.append(win)
    if not visible:
        visible = [fallback]

    current = getattr(layout, "current_window", None)
    if current in visible:
        step = -1 if reverse else 1
        target = visible[(visible.index(current) + step) % len(visible)]
    else:
        target = visible[0]
    try:
        layout.focus(target)
        return target
    except ValueError:
        if target is not fallback:
            try:
                layout.focus(fallback)
                return fallback
            except ValueError:
                return current
        return current


def ensure_focus_visible(
    layout: Any,
    visible_windows: list[Any],
    *,
    managed_windows: tuple[Any, ...],
    fallback: Any,
) -> bool:
    """Return focus to `fallback` if a managed panel currently has focus while hidden."""
    current = getattr(layout, "current_window", None)
    if current not in managed_windows:
        return False
    live_windows = _live_layout_windows(layout)
    in_visible = current in visible_windows and (
        live_windows is None or current in live_windows
    )
    if in_visible:
        return False
    try:
        layout.focus(fallback)
        return True
    except ValueError:
        return False
