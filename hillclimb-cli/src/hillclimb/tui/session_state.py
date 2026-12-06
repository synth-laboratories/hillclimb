"""Single-writer TUI session state and main-thread UI mailbox.

Follows SynthStyle:
- `one_authoritative_source`: session-scoped mutable state lives on one
  `TuiSessionState` object mutated strictly on the asyncio UI thread.
- `delayed_effects_are_attempt_fenced`: background MCP/attach threads dispatch
  reads and writes through `UiMailbox` instead of mutating live TUI objects.
- Zero bare `except:` / `except ...: pass`.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from concurrent.futures import Future as ThreadFuture
from dataclasses import dataclass, field
from enum import StrEnum
import threading
from typing import Any, Optional, TypeVar

from ..tui_model import RunObservation, RunSource, TuiTab
from ..tui_sources import FleetSourceProvider, MultiSourceFleetManager, source_run_reference
from ..tui_synth_v1 import SynthV1FleetDirectory, is_loopback_url

__all__ = [
    "BusyPhase",
    "PiAgentUiState",
    "ResumeEndpointSelection",
    "TuiSessionState",
    "UiMailbox",
    "resolve_resume_endpoints",
]

_T = TypeVar("_T")


class BusyPhase(StrEnum):
    """Lifecycle phase of the embedded Pi agent working indicator."""

    IDLE = "idle"
    THINKING = "thinking"
    TOOL_START = "tool_start"
    GENERATING = "generating"
    RETRYING = "retrying"
    COMPACTING = "compacting"
    CANCELLING = "cancelling"
    CUSTOM = "custom"


@dataclass(frozen=True, slots=True)
class ResumeEndpointSelection:
    """Resolved CLI endpoint arguments for `format_resume_command` without duplicates."""

    url: Optional[str]
    cloud_url: Optional[str]
    cloud_backend: Optional[str]
    sources_config: Optional[Any]


def resolve_resume_endpoints(
    *,
    url: Optional[str],
    cloud_url: Optional[str],
    fleet_dir: FleetSourceProvider,
    dev_mode_enabled: bool,
    active_cloud_backend_name: Optional[str],
    active_cloud_backend_kind: Optional[str],
) -> ResumeEndpointSelection:
    """Resolve non-overlapping `--url`, `--cloud-url`, `--cloud-backend`, and `--sources-config`.

    Never emits a cloud `--url` simultaneously with `--cloud-backend`.
    """
    is_config_multi = (
        isinstance(fleet_dir, MultiSourceFleetManager)
        and getattr(fleet_dir, "config_path", None) is not None
    )
    effective_url: Optional[str] = url.strip() if isinstance(url, str) and url.strip() else None
    effective_cloud_url: Optional[str] = (
        cloud_url.strip() if isinstance(cloud_url, str) and cloud_url.strip() else None
    )

    if (
        effective_url is None
        and effective_cloud_url is None
        and isinstance(fleet_dir, SynthV1FleetDirectory)
    ):
        if fleet_dir._local is not None:
            effective_url = fleet_dir._local.url
        if fleet_dir._cloud is not None:
            effective_cloud_url = fleet_dir._cloud.url

    effective_cloud_backend = (
        active_cloud_backend_name
        if (
            (dev_mode_enabled or active_cloud_backend_kind != "prod")
            and active_cloud_backend_name
            and active_cloud_backend_name != "custom"
            and not is_config_multi
        )
        else None
    )

    if effective_cloud_backend is not None:
        # Never pair --cloud-backend with --cloud-url or a cloud/duplicate --url.
        effective_cloud_url = None
        if effective_url is not None:
            cloud_ep_url = (
                fleet_dir._cloud.url.rstrip("/")
                if isinstance(fleet_dir, SynthV1FleetDirectory) and fleet_dir._cloud is not None
                else None
            )
            if (not is_loopback_url(effective_url)) or (
                cloud_ep_url is not None and effective_url.rstrip("/") == cloud_ep_url
            ):
                effective_url = None

    sources_config = (
        fleet_dir.config_path
        if is_config_multi and isinstance(fleet_dir, MultiSourceFleetManager)
        else None
    )
    return ResumeEndpointSelection(
        url=effective_url,
        cloud_url=effective_cloud_url,
        cloud_backend=effective_cloud_backend,
        sources_config=sources_config,
    )


class UiMailbox:
    """Main-thread UI command dispatcher backed by the running asyncio event loop.

    - Calls from the UI event-loop thread execute synchronously (preventing deadlock).
    - Calls from worker/MCP/attach threads hop onto the event loop via
      `loop.call_soon_threadsafe` and block on a `concurrent.futures.Future`.
    """

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        *,
        ui_thread_id: Optional[int] = None,
    ) -> None:
        self._loop = loop
        self._ui_thread_id = threading.get_ident() if ui_thread_id is None else int(ui_thread_id)
        self._closed = threading.Event()

    @property
    def loop(self) -> asyncio.AbstractEventLoop:
        return self._loop

    @property
    def ui_thread_id(self) -> int:
        return self._ui_thread_id

    @property
    def is_closed(self) -> bool:
        return self._closed.is_set() or self._loop.is_closed()

    def is_ui_thread(self) -> bool:
        return threading.get_ident() == self._ui_thread_id

    def close(self) -> None:
        self._closed.set()

    def post_on_ui(self, fn: Callable[[], Any]) -> bool:
        """Execute `fn` on the UI thread without waiting for a result.

        Executes synchronously when already on the UI event-loop thread; schedules
        via `loop.call_soon_threadsafe` when called from another thread.
        """
        if self.is_closed:
            return False
        if self.is_ui_thread():
            fn()
            return True
        try:
            self._loop.call_soon_threadsafe(fn)
        except RuntimeError:
            return False
        return True

    def call_on_ui(self, fn: Callable[[], _T], *, timeout: float = 30.0) -> _T:
        """Execute `fn` on the UI thread and return its result (or re-raise its error).

        Executes synchronously when called from the UI event-loop thread; otherwise
        dispatches via `loop.call_soon_threadsafe` and waits up to `timeout` seconds.
        """
        if self.is_ui_thread():
            return fn()
        if self.is_closed:
            raise RuntimeError("TUI session UI mailbox is closed")

        future: ThreadFuture[_T] = ThreadFuture()

        def _run_on_ui() -> None:
            if future.cancelled():
                return
            try:
                result = fn()
            except BaseException as exc:  # noqa: BLE001 — forward exact exception across threads
                future.set_exception(exc)
            else:
                future.set_result(result)

        try:
            self._loop.call_soon_threadsafe(_run_on_ui)
        except RuntimeError as exc:
            raise RuntimeError("TUI event loop is closed") from exc
        return future.result(timeout=timeout)


@dataclass(slots=True)
class PiAgentUiState:
    """Mutable working-indicator and streaming state owned by the UI thread."""

    busy_started_at: Optional[float] = None
    busy_label: str = "Ready"
    busy_phase: str = BusyPhase.IDLE.value
    busy_detail: dict[str, Any] = field(default_factory=dict)
    stream_buf_chars: int = 0
    status_reported_chars: int = 0
    stream_chars: int = 0
    cancel_event: Optional[threading.Event] = None
    cancelling_label: Optional[str] = None

    def start_turn(self, started_at: float, cancel_event: threading.Event) -> None:
        self.busy_started_at = started_at
        self.busy_phase = BusyPhase.THINKING.value
        self.busy_detail = {}
        self.busy_label = "Thinking"
        self.stream_buf_chars = 0
        self.status_reported_chars = 0
        self.stream_chars = 0
        self.cancel_event = cancel_event
        self.cancelling_label = None

    def reset_idle(self) -> None:
        self.busy_started_at = None
        self.busy_phase = BusyPhase.IDLE.value
        self.busy_detail = {}
        self.busy_label = "Ready"
        self.stream_buf_chars = 0
        self.status_reported_chars = 0
        self.stream_chars = 0
        self.cancel_event = None
        self.cancelling_label = None

    def reset_stream_counters(self) -> None:
        self.stream_buf_chars = 0
        self.status_reported_chars = 0
        self.stream_chars = 0

    def is_cancelling(self) -> bool:
        if self.cancelling_label is not None:
            return True
        if self.cancel_event is not None and self.cancel_event.is_set():
            return True
        return self.busy_label.startswith(("Forcing:", "Interrupting"))

    def mark_cancelling(self, label: str = "Interrupting…") -> None:
        if self.cancel_event is not None and not self.cancel_event.is_set():
            self.cancel_event.set()
        # Preserve an explicit "Forcing: ..." label over a generic "Interrupting…".
        if self.cancelling_label is not None and self.cancelling_label.startswith("Forcing:") and not label.startswith("Forcing:"):
            return
        self.cancelling_label = label
        self.busy_phase = BusyPhase.CUSTOM.value
        self.busy_detail = {}
        self.busy_label = label

    def apply_status(self, phase: str, payload: Mapping[str, Any]) -> None:
        if self.busy_started_at is None:
            return
        if self.is_cancelling():
            if self.cancelling_label is not None:
                self.busy_phase = BusyPhase.CUSTOM.value
                self.busy_detail = {}
                self.busy_label = self.cancelling_label
            return
        data = dict(payload) if payload else {}
        if phase == "thinking":
            self.busy_phase = BusyPhase.THINKING.value
            self.busy_detail = data
            self.reset_stream_counters()
            self.busy_label = "Thinking"
        elif phase == "tool_start":
            self.busy_phase = BusyPhase.TOOL_START.value
            self.busy_detail = data
            self.reset_stream_counters()
            tool_name = str(data.get("name") or data.get("tool_name") or "").strip()
            self.busy_label = f"Running {tool_name}" if tool_name else "Running tool"
        elif phase == "tool_done":
            self.busy_phase = BusyPhase.THINKING.value
            self.busy_detail = {}
            self.reset_stream_counters()
            self.busy_label = "Thinking"
        elif phase == "generating":
            self.busy_phase = BusyPhase.GENERATING.value
            chars = data.get("chars")
            if isinstance(chars, int) and not isinstance(chars, bool) and chars > 0:
                self.status_reported_chars = max(self.status_reported_chars, chars)
            self.stream_chars = max(self.stream_buf_chars, self.status_reported_chars)
            merged = dict(data)
            if self.stream_chars > 0:
                merged["chars"] = self.stream_chars
            est_tokens = data.get("est_tokens")
            if (
                isinstance(est_tokens, int)
                and not isinstance(est_tokens, bool)
                and est_tokens > 0
            ):
                merged["est_tokens"] = max(
                    est_tokens,
                    (self.stream_chars // 4) if self.stream_chars > 0 else 0,
                )
            elif self.stream_chars > 0:
                merged["est_tokens"] = max(1, self.stream_chars // 4)
            self.busy_detail = merged
            self.busy_label = "Generating"
        elif phase == "retrying":
            self.busy_phase = BusyPhase.RETRYING.value
            self.busy_detail = data
            self.reset_stream_counters()
            self.busy_label = "Retrying"
        else:
            self.busy_phase = phase
            self.busy_detail = data
            custom_label = str(data.get("label") or phase).strip()
            self.busy_label = custom_label or "Working"

    def apply_text_delta(self, chunk: str) -> None:
        if self.busy_started_at is None:
            return
        if self.busy_phase != BusyPhase.GENERATING.value and not self.is_cancelling():
            self.stream_buf_chars = 0
        self.stream_buf_chars += len(chunk)
        self.stream_chars = max(self.stream_buf_chars, self.status_reported_chars)
        if self.is_cancelling():
            if self.cancelling_label is not None:
                self.busy_phase = BusyPhase.CUSTOM.value
                self.busy_detail = {}
                self.busy_label = self.cancelling_label
            return
        self.busy_phase = BusyPhase.GENERATING.value
        if self.stream_chars > 0:
            self.busy_detail = {
                "chars": self.stream_chars,
                "est_tokens": max(1, self.stream_chars // 4),
            }
        else:
            self.busy_detail = {}
        self.busy_label = "Generating"

    def apply_tool_finished(self) -> None:
        if self.busy_started_at is None:
            return
        self.reset_stream_counters()
        if self.is_cancelling():
            if self.cancelling_label is not None:
                self.busy_phase = BusyPhase.CUSTOM.value
                self.busy_detail = {}
                self.busy_label = self.cancelling_label
            return
        self.busy_phase = BusyPhase.THINKING.value
        self.busy_detail = {}
        self.busy_label = "Thinking"


@dataclass(slots=True)
class TuiSessionState:
    """Single-writer mutable session state owned by the TUI event-loop thread."""

    fleet_dir: FleetSourceProvider
    mailbox: UiMailbox
    active_source: Optional[RunSource] = None
    obs: Optional[RunObservation] = None
    active_tab: TuiTab = TuiTab.OVERVIEW
    retired_sources: list[Any] = field(default_factory=list)
    last_event_time: Optional[float] = None
    active_cloud_backend_name: Optional[str] = None
    active_cloud_backend_kind: Optional[str] = None
    active_auth_token_env: str = "SYNTH_API_KEY"
    pi_ui: PiAgentUiState = field(default_factory=PiAgentUiState)

    @property
    def active_run_id(self) -> Optional[str]:
        if self.active_source is not None:
            return source_run_reference(self.active_source)
        if self.obs is not None:
            return self.obs.summary.run_reference
        return None

    def sync_observation(self, obs: Optional[RunObservation]) -> None:
        self.obs = obs
        if obs is not None and obs.last_event_at_epoch_s is not None:
            self.last_event_time = obs.last_event_at_epoch_s
