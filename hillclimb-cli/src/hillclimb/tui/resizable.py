"""Mouse-drag resizable vertical (`│`) and horizontal (`─`) split containers for the TUI."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Optional

from prompt_toolkit.layout.containers import Container, HSplit, VSplit, Window
from prompt_toolkit.layout.controls import UIContent, UIControl
from prompt_toolkit.layout.dimension import Dimension
from prompt_toolkit.mouse_events import MouseButton, MouseEvent, MouseEventType

__all__ = [
    "SplitDragState",
    "ResizableHSplit",
    "ResizableVSplit",
]


@dataclass(slots=True)
class SplitDragState:
    """Mutable drag/size state for a single resizable split axis."""

    size: Optional[int] = None
    dragging: bool = False
    min_size: int = 8
    min_other: int = 10
    on_resize: Optional[Callable[[], None]] = None

    def set_clamped(self, candidate: int, total: int) -> int:
        upper = max(self.min_size, total - self.min_other - 1)
        clamped = max(self.min_size, min(int(candidate), upper))
        if clamped != self.size:
            self.size = clamped
            if self.on_resize is not None:
                self.on_resize()
        return clamped


class _DividerControl(UIControl):
    def __init__(self, state: SplitDragState) -> None:
        self._state = state

    def create_content(self, width: int, height: int) -> UIContent:
        return UIContent(line_count=max(1, height))

    def mouse_handler(self, mouse_event: MouseEvent) -> Any:
        if mouse_event.event_type is MouseEventType.MOUSE_DOWN and mouse_event.button is MouseButton.LEFT:
            self._state.dragging = True
            return None
        if mouse_event.event_type is MouseEventType.MOUSE_UP:
            self._state.dragging = False
            return None
        return NotImplemented


class ResizableVSplit(Container):
    """Left | draggable `│` | Right split that resizes `right_state.size` on mouse drag."""

    def __init__(
        self,
        left: Any,
        right: Any,
        state: SplitDragState,
        *,
        divider_style: str = "class:separator",
    ) -> None:
        self.state = state
        self._divider = Window(
            content=_DividerControl(state),
            width=Dimension.exact(1),
            char="│",
            style=divider_style,
        )
        self._inner = VSplit([left, self._divider, right])

    def reset(self) -> None:
        self._inner.reset()

    def preferred_width(self, max_available_width: int) -> Dimension:
        return self._inner.preferred_width(max_available_width)

    def preferred_height(self, width: int, max_available_height: int) -> Dimension:
        return self._inner.preferred_height(width, max_available_height)

    def write_to_screen(
        self,
        screen: Any,
        mouse_handlers: Any,
        write_position: Any,
        parent_style: str,
        erase_bg: bool,
        z_index: Optional[int],
    ) -> None:
        self._inner.write_to_screen(
            screen, mouse_handlers, write_position, parent_style, erase_bg, z_index
        )
        if self.state.dragging:
            x0 = write_position.xpos
            total_w = write_position.width

            def _drag(mouse_event: MouseEvent) -> Any:
                if not self.state.dragging:
                    return NotImplemented
                if mouse_event.event_type in (MouseEventType.MOUSE_MOVE, MouseEventType.MOUSE_UP):
                    rel_x = mouse_event.position.x - x0
                    new_right = total_w - rel_x - 1
                    self.state.set_clamped(new_right, total_w)
                    if mouse_event.event_type is MouseEventType.MOUSE_UP:
                        self.state.dragging = False
                    return None
                return NotImplemented

            mouse_handlers.set_mouse_handler_for_range(
                x_min=write_position.xpos,
                x_max=write_position.xpos + write_position.width,
                y_min=write_position.ypos,
                y_max=write_position.ypos + write_position.height,
                handler=_drag,
            )

    def get_children(self) -> list[Container]:
        return [self._inner]


class ResizableHSplit(Container):
    """Top / draggable `─` / Bottom split that resizes `top_state.size` on mouse drag."""

    def __init__(
        self,
        top: Any,
        bottom: Any,
        state: SplitDragState,
        *,
        divider_style: str = "class:separator",
        show_top: Optional[Callable[[], bool]] = None,
    ) -> None:
        self.state = state
        self._divider = Window(
            content=_DividerControl(state),
            height=Dimension.exact(1),
            char="─",
            style=divider_style,
        )
        if show_top is None:
            self._inner = HSplit([top, self._divider, bottom])
        else:
            from prompt_toolkit.filters import Condition
            from prompt_toolkit.layout import ConditionalContainer

            self._inner = HSplit(
                [ConditionalContainer(HSplit([top, self._divider]), filter=Condition(show_top)), bottom]
            )

    def reset(self) -> None:
        self._inner.reset()

    def preferred_width(self, max_available_width: int) -> Dimension:
        return self._inner.preferred_width(max_available_width)

    def preferred_height(self, width: int, max_available_height: int) -> Dimension:
        return self._inner.preferred_height(width, max_available_height)

    def write_to_screen(
        self,
        screen: Any,
        mouse_handlers: Any,
        write_position: Any,
        parent_style: str,
        erase_bg: bool,
        z_index: Optional[int],
    ) -> None:
        self._inner.write_to_screen(
            screen, mouse_handlers, write_position, parent_style, erase_bg, z_index
        )
        if self.state.dragging:
            y0 = write_position.ypos
            total_h = write_position.height

            def _drag(mouse_event: MouseEvent) -> Any:
                if not self.state.dragging:
                    return NotImplemented
                if mouse_event.event_type in (MouseEventType.MOUSE_MOVE, MouseEventType.MOUSE_UP):
                    new_top = mouse_event.position.y - y0
                    self.state.set_clamped(new_top, total_h)
                    if mouse_event.event_type is MouseEventType.MOUSE_UP:
                        self.state.dragging = False
                    return None
                return NotImplemented

            mouse_handlers.set_mouse_handler_for_range(
                x_min=write_position.xpos,
                x_max=write_position.xpos + write_position.width,
                y_min=write_position.ypos,
                y_max=write_position.ypos + write_position.height,
                handler=_drag,
            )

    def get_children(self) -> list[Container]:
        return [self._inner]
