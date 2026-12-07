"""Observation cache and live renderer loading for the Temper fleet panel."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

from ..launcher import OptimizerType
from ..temper_boxes import set_fleet_row_columns
from ..tui_model import (
    ConnectionState,
    FleetSnapshot,
    QualifiedRunId,
    RunLifecycleState,
    RunObservation,
    RunOrigin,
    RunSummary,
    TemperBoxSnapshot,
)
from . import fleet_panel_render
from .fleet_panel_render import render_fleet_panel

__all__ = ["FleetPanelCache", "render_fleet_panel", "select_fleet_panel"]

DETAIL_BATCH_SIZE = 6
STALE_AFTER_SECONDS = 20.0
_FINAL_FLAGS = ("execution_closed", "accounting_final", "cleanup_complete")
_UNAVAILABLE = "unavailable"


def select_fleet_panel(
    boxes: tuple[TemperBoxSnapshot, ...],
) -> TemperBoxSnapshot | None:
    """Select the most recently created fleet definition."""
    return boxes[-1] if boxes else None


@dataclass(slots=True)
class _Row:
    summary: RunSummary
    observation: RunObservation | None = None
    checked_at: float | None = None
    source_unavailable: bool = False
    observation_unavailable: bool = False

    @property
    def final(self) -> bool:
        observation = self.observation
        return (
            self.summary.state.is_terminal
            and observation is not None
            and observation.summary.state.is_terminal
            and observation.connection_state is ConnectionState.CONNECTED
            and all(observation.raw_status.get(flag) is True for flag in _FINAL_FLAGS)
        )

    def freshness(self, now: float) -> str:
        if self.final:
            return "final"
        if self.observation is None:
            return (
                _UNAVAILABLE
                if self.source_unavailable or self.observation_unavailable
                else "loading"
            )
        if (
            self.source_unavailable
            or self.observation_unavailable
            or self.observation.connection_state is not ConnectionState.CONNECTED
            or (self.checked_at is not None and now - self.checked_at > STALE_AFTER_SECONDS)
        ):
            return "stale"
        return "provisional" if self.summary.state.is_terminal else "current"


class FleetPanelCache:
    """Keep terminal evidence and isolate failures by qualified run identity."""

    def __init__(self) -> None:
        self._rows: dict[QualifiedRunId, _Row] = {}
        self.discovery_unavailable = False
        self.history_truncated = False

    @staticmethod
    def _source_unavailable(fleet: FleetSnapshot, summary: RunSummary) -> bool:
        health = fleet.health_for(summary.qualified_run_id.source_name)
        if health is not None:
            return health.status is not ConnectionState.CONNECTED
        status = (
            fleet.cloud_status if summary.origin is RunOrigin.CLOUD_SWARMS else fleet.local_status
        )
        return status is not ConnectionState.CONNECTED

    def update_fleet(self, fleet: FleetSnapshot) -> None:
        self.history_truncated = fleet.history_truncated
        self.discovery_unavailable = (
            fleet.local_status is not ConnectionState.CONNECTED
            and fleet.cloud_status is not ConnectionState.CONNECTED
            and not any(entry.status is ConnectionState.CONNECTED for entry in fleet.source_health)
        )
        previous = self._rows
        self._rows = {}
        for summary in fleet.runs:
            key = summary.qualified_run_id
            row = previous.get(key)
            if row is None:
                row = _Row(summary)
            elif row.summary.state is not summary.state:
                row.summary = summary
                if not row.final:
                    # The lifecycle change should refresh ahead of the steady-state cadence.
                    row.checked_at = None
            else:
                row.summary = summary
            row.source_unavailable = self._source_unavailable(fleet, summary)
            self._rows[key] = row
        for key, row in previous.items():
            if key not in self._rows and (
                fleet.history_truncated or self._source_unavailable(fleet, row.summary)
            ):
                row.source_unavailable = True
                self._rows[key] = row

    def mark_sources_unavailable(self) -> None:
        self.discovery_unavailable = True
        for row in self._rows.values():
            row.source_unavailable = True

    def clock_bucket(self, now_epoch_s: float) -> int | None:
        return int(now_epoch_s) if any(not row.final for row in self._rows.values()) else None

    def _selected(self, selection: str) -> tuple[_Row, ...]:
        return tuple(
            row
            for row in self._rows.values()
            if selection == "all" or row.summary.state.is_terminal == (selection == "completed")
        )

    def due(self, selection: str) -> tuple[RunSummary, ...]:
        eligible = (
            row for row in self._selected(selection) if not row.final and not row.source_unavailable
        )
        queued = sorted(
            eligible,
            key=lambda row: (
                row.checked_at is not None,
                row.checked_at if row.checked_at is not None else 0.0,
            ),
        )
        return tuple(row.summary for row in queued[:DETAIL_BATCH_SIZE])

    def update_observation(
        self,
        key: QualifiedRunId,
        observation: RunObservation | None,
        *,
        now_epoch_s: float,
    ) -> None:
        row = self._rows[key]
        row.checked_at = now_epoch_s
        if observation is None or observation.summary.qualified_run_id != key:
            row.observation_unavailable = True
            return
        if (
            observation.connection_state is not ConnectionState.CONNECTED
            and row.observation is not None
        ):
            row.observation_unavailable = True
            return
        row.observation = observation
        row.observation_unavailable = False
        # Terminal discovery can lead a detail response during convergence.
        if not row.summary.state.is_terminal or observation.summary.state.is_terminal:
            row.summary = observation.summary


def register_fleet_renderer(
    renderer: ModuleType, cache: FleetPanelCache, *, now_epoch_s: float,
) -> tuple[str, ...]:
    """Publish a renderer's column schema after checking it against fleet data."""
    summary = RunSummary(
        "fleet-reload-probe", RunOrigin.LOCAL_AR_BRIDGE, "autoresearch",
        OptimizerType.AUTORESEARCH, RunLifecycleState.PENDING,
    )
    columns = tuple(renderer.collect_fleet_row_fields(_Row(summary), now_epoch_s))
    definition = TemperBoxSnapshot("probe", "Probe", "fleet_rows", params={
        "selection": "all", "layout": "wrap", "columns": list(columns),
    })
    renderer.render_fleet_panel(cache, definition, width=80, now_epoch_s=now_epoch_s)
    set_fleet_row_columns(columns)
    return columns


def reload_fleet_renderer(
    cache: FleetPanelCache, *, now_epoch_s: float,
) -> tuple[ModuleType, tuple[str, ...]]:
    """Load fresh source from the bundled renderer into a separate namespace."""
    path = Path(fleet_panel_render.__file__)
    candidate = ModuleType(fleet_panel_render.__name__)
    candidate.__file__ = str(path)
    candidate.__package__ = fleet_panel_render.__package__
    try:
        exec(compile(path.read_bytes(), str(path), "exec"), candidate.__dict__)
        columns = register_fleet_renderer(candidate, cache, now_epoch_s=now_epoch_s)
    except Exception as error:
        raise ValueError(f"Fleet panel reload failed ({type(error).__name__}): {error}") from error
    return candidate, columns
