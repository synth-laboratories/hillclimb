"""Coordinator phases shared by the autoresearch producers and run observers."""

from __future__ import annotations

from collections.abc import Mapping
from enum import IntEnum

__all__ = ["AR_PHASE_EVENT", "ARPhase"]

AR_PHASE_EVENT = "run.ar_phase"
_SCHEMA_VERSION = "hillclimb.ar-phase.v1"


class ARPhase(IntEnum):
    SEED = 1
    AWAITING_SEARCH = 2
    SEARCH = 3

    def to_payload(self) -> dict[str, str]:
        return {"schema_version": _SCHEMA_VERSION, "phase": self.name.lower()}

    @classmethod
    def parse(cls, payload: object) -> ARPhase | None:
        if not isinstance(payload, Mapping) or payload.get("schema_version") != _SCHEMA_VERSION:
            return None
        phase = payload.get("phase")
        if not isinstance(phase, str):
            return None
        member = cls.__members__.get(phase.upper())
        return member if member is not None and phase == member.name.lower() else None
