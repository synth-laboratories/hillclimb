"""Self-contained interactive approval popup workflow for Hillclimb TUI.

Provides a thread-safe FIFO approval queue (`ApprovalQueueController`) and a
reusable prompt_toolkit modal builder (`build_approval_popup`). Worker threads
call `request_decision` / `request_simple`; the UI thread renders the active
request and resolves it via keyboard shortcuts (`y`, `a`, `n`, `Esc`) or
dialog buttons.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import threading
from typing import Any, Callable, Literal, Optional
import uuid

ApprovalChoice = Literal["approve", "always", "deny", "timeout", "cancelled"]
DecisionInput = Literal["approve", "always", "deny"]

DEFAULT_APPROVAL_TIMEOUT_SECONDS = 120.0

__all__ = [
    "ApprovalChoice",
    "ApprovalDecision",
    "ApprovalPopup",
    "ApprovalQueueController",
    "ApprovalRequest",
    "DEFAULT_APPROVAL_TIMEOUT_SECONDS",
    "DecisionInput",
    "build_approval_popup",
]


@dataclass(frozen=True, slots=True)
class ApprovalRequest:
    """One approval prompt presented to the operator."""

    title: str
    body: str
    scope_key: Optional[str] = None
    allow_always: bool = False
    timeout_seconds: float = DEFAULT_APPROVAL_TIMEOUT_SECONDS
    request_id: str = ""

    def __post_init__(self) -> None:
        if not self.title.strip():
            raise ValueError("ApprovalRequest.title must be non-empty")
        if self.timeout_seconds <= 0:
            raise ValueError("ApprovalRequest.timeout_seconds must be positive")
        if not self.request_id:
            object.__setattr__(self, "request_id", f"apr_{uuid.uuid4().hex[:10]}")


@dataclass(frozen=True, slots=True)
class ApprovalDecision:
    """Outcome of an `ApprovalRequest`."""

    approved: bool
    choice: ApprovalChoice
    remember: bool = False


class _PendingEntry:
    __slots__ = ("request", "event", "decision")

    def __init__(self, request: ApprovalRequest) -> None:
        self.request = request
        self.event = threading.Event()
        self.decision: Optional[ApprovalDecision] = None


class ApprovalQueueController:
    """Thread-safe FIFO queue and session-approval policy for TUI popups."""

    def __init__(
        self,
        *,
        on_state_change: Optional[Callable[[], None]] = None,
    ) -> None:
        self._lock = threading.Lock()
        self._queue: deque[_PendingEntry] = deque()
        self._session_allowed: set[str] = set()
        self._on_state_change = on_state_change

    def set_on_state_change(self, callback: Optional[Callable[[], None]]) -> None:
        with self._lock:
            self._on_state_change = callback

    def _notify(self) -> None:
        with self._lock:
            cb = self._on_state_change
        if cb is not None:
            cb()

    @property
    def is_open(self) -> bool:
        with self._lock:
            return bool(self._queue)

    @property
    def pending_count(self) -> int:
        with self._lock:
            return len(self._queue)

    @property
    def active_request(self) -> Optional[ApprovalRequest]:
        with self._lock:
            return self._queue[0].request if self._queue else None

    @property
    def session_allowed_scopes(self) -> frozenset[str]:
        with self._lock:
            return frozenset(self._session_allowed)

    def is_session_allowed(self, scope_key: Optional[str]) -> bool:
        if not scope_key:
            return False
        with self._lock:
            return scope_key in self._session_allowed

    def clear_session_allows(self) -> None:
        with self._lock:
            self._session_allowed.clear()

    def request_decision(
        self, request: ApprovalRequest, *, auto_approve: Optional[Callable[[], bool]] = None,
    ) -> ApprovalDecision:
        """Block the calling worker thread until the operator decides or times out."""
        with self._lock:
            if auto_approve is not None and auto_approve():
                return ApprovalDecision(approved=True, choice="approve")
            if (
                request.allow_always
                and request.scope_key
                and request.scope_key in self._session_allowed
            ):
                return ApprovalDecision(approved=True, choice="always", remember=True)
            entry = _PendingEntry(request)
            self._queue.append(entry)
        self._notify()

        answered = entry.event.wait(timeout=request.timeout_seconds)
        if answered and entry.decision is not None:
            return entry.decision

        with self._lock:
            try:
                self._queue.remove(entry)
            except ValueError:
                pass
            if entry.decision is not None:
                return entry.decision
            entry.decision = ApprovalDecision(approved=False, choice="timeout", remember=False)
        self._notify()
        return entry.decision

    def request_simple(
        self,
        title: str,
        body: str,
        *,
        scope_key: Optional[str] = None,
        allow_always: bool = False,
        timeout_seconds: float = DEFAULT_APPROVAL_TIMEOUT_SECONDS,
    ) -> bool:
        """Adapter matching `(title, body) -> bool` hooks."""
        decision = self.request_decision(
            ApprovalRequest(
                title=title,
                body=body,
                scope_key=scope_key,
                allow_always=allow_always,
                timeout_seconds=timeout_seconds,
            )
        )
        return decision.approved

    def decide(self, choice: DecisionInput) -> bool:
        """Resolve the currently active approval request from the UI thread."""
        if choice not in ("approve", "always", "deny"):
            raise ValueError(f"Unsupported approval choice: {choice!r}")
        entry: Optional[_PendingEntry] = None
        with self._lock:
            if not self._queue:
                return False
            active = self._queue[0]
            if choice == "always" and not active.request.allow_always:
                return False
            entry = self._queue.popleft()
            if choice == "always":
                remember = bool(entry.request.scope_key)
                if entry.request.scope_key:
                    self._session_allowed.add(entry.request.scope_key)
                entry.decision = ApprovalDecision(approved=True, choice="always", remember=remember)
            elif choice == "approve":
                entry.decision = ApprovalDecision(approved=True, choice="approve", remember=False)
            else:
                entry.decision = ApprovalDecision(approved=False, choice="deny", remember=False)
            entry.event.set()
        self._notify()
        return True

    def cancel_all(self) -> int:
        """Deny and wake all pending requests (used on TUI shutdown)."""
        cancelled: list[_PendingEntry] = []
        with self._lock:
            while self._queue:
                entry = self._queue.popleft()
                entry.decision = ApprovalDecision(approved=False, choice="cancelled", remember=False)
                cancelled.append(entry)
        for entry in cancelled:
            entry.event.set()
        if cancelled:
            self._notify()
        return len(cancelled)

    def approve_tool_requests(self) -> None:
        """Resolve pending tool approvals while retaining other prompts."""
        with self._lock:
            approved = [
                entry for entry in self._queue
                if (entry.request.scope_key or "").startswith("tool:")
            ]
            for entry in approved:
                self._queue.remove(entry)
                entry.decision = ApprovalDecision(approved=True, choice="approve")
                entry.event.set()
        if approved:
            self._notify()


@dataclass(frozen=True, slots=True)
class ApprovalPopup:
    """Mounted prompt_toolkit approval dialog float and condition."""

    float_container: Any
    dialog: Any
    is_open_filter: Any
    refocus: Callable[[], None]


def build_approval_popup(
    controller: ApprovalQueueController,
    *,
    keys: Any,
    get_app: Callable[[], Any],
    fallback_focus: Any,
    schedule_ui: Callable[[Callable[[], None]], None],
    request_repaint: Callable[[], None],
    suspended: Callable[[], bool] = lambda: False,
) -> ApprovalPopup:
    """Build a self-contained prompt_toolkit approval modal bound to `controller`."""
    from prompt_toolkit.filters import Condition
    from prompt_toolkit.layout import ConditionalContainer, Float
    from prompt_toolkit.widgets import Button, Dialog, Label

    is_open_cond = Condition(lambda: controller.is_open and not suspended())
    allow_always_cond = Condition(
        lambda: (req := controller.active_request) is not None and req.allow_always
    )

    prev_focus_ref: list[Any] = [None]
    was_open_ref: list[bool] = [False]

    def _title_text() -> str:
        req = controller.active_request
        if req is None:
            return "Approval Required"
        count = controller.pending_count
        return f"{req.title}  (1/{count})" if count > 1 else req.title

    def _body_text() -> str:
        req = controller.active_request
        return req.body if req is not None else ""

    approve_btn = Button("Approve (y)", handler=lambda: controller.decide("approve"))
    always_btn = Button("Always (a)", handler=lambda: controller.decide("always"))
    deny_btn = Button("Deny (n)", handler=lambda: controller.decide("deny"))

    def _visible_buttons() -> list[Any]:
        req = controller.active_request
        if req is not None and req.allow_always:
            return [approve_btn, always_btn, deny_btn]
        return [approve_btn, deny_btn]

    def _cycle_button(delta: int) -> None:
        app = get_app()
        if app is None:
            return
        buttons = _visible_buttons()
        current = app.layout.current_control
        idx = 0
        for i, btn in enumerate(buttons):
            if getattr(btn, "control", None) is current or btn is current:
                idx = i
                break
        target = buttons[(idx + delta) % len(buttons)]
        try:
            app.layout.focus(target)
        except ValueError:
            pass
        request_repaint()

    def _sync_focus_on_ui() -> None:
        if suspended():
            return
        app = get_app()
        now_open = controller.is_open
        was_open = was_open_ref[0]
        was_open_ref[0] = now_open
        if app is not None:
            if now_open and not was_open:
                prev_focus_ref[0] = app.layout.current_control
                try:
                    app.layout.focus(approve_btn)
                except ValueError:
                    pass
            elif now_open and was_open:
                # Advance to next queued approval: re-focus Approve button cleanly.
                try:
                    app.layout.focus(approve_btn)
                except ValueError:
                    pass
            elif not now_open and was_open:
                target = prev_focus_ref[0] if prev_focus_ref[0] is not None else fallback_focus
                prev_focus_ref[0] = None
                try:
                    app.layout.focus(target)
                except ValueError:
                    try:
                        app.layout.focus(fallback_focus)
                    except ValueError:
                        pass
        request_repaint()

    controller.set_on_state_change(lambda: schedule_ui(_sync_focus_on_ui))

    @keys.add("y", filter=is_open_cond, eager=True)
    @keys.add("Y", filter=is_open_cond, eager=True)
    def _on_approve(event: Any) -> None:
        del event
        controller.decide("approve")

    @keys.add("a", filter=is_open_cond & allow_always_cond, eager=True)
    @keys.add("A", filter=is_open_cond & allow_always_cond, eager=True)
    def _on_always(event: Any) -> None:
        del event
        controller.decide("always")

    @keys.add("n", filter=is_open_cond, eager=True)
    @keys.add("N", filter=is_open_cond, eager=True)
    @keys.add("escape", filter=is_open_cond, eager=True)
    def _on_deny(event: Any) -> None:
        del event
        controller.decide("deny")

    @keys.add("right", filter=is_open_cond, eager=True)
    @keys.add("tab", filter=is_open_cond, eager=True)
    def _on_next_btn(event: Any) -> None:
        del event
        _cycle_button(1)

    @keys.add("left", filter=is_open_cond, eager=True)
    @keys.add("s-tab", filter=is_open_cond, eager=True)
    def _on_prev_btn(event: Any) -> None:
        del event
        _cycle_button(-1)

    dialog = ConditionalContainer(
        Dialog(
            title=_title_text,
            body=Label(_body_text, dont_extend_height=True),
            buttons=[
                approve_btn,
                ConditionalContainer(always_btn, filter=allow_always_cond),
                deny_btn,
            ],
            with_background=True,
        ),
        filter=is_open_cond,
    )
    return ApprovalPopup(
        float_container=Float(content=dialog),
        dialog=dialog,
        is_open_filter=is_open_cond,
        refocus=_sync_focus_on_ui,
    )
