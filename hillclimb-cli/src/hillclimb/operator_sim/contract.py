"""Shared scenario and outcome contract for headless and installed-UI operator simulations.

A scenario pins the target, the user-visible outcome, a deterministic control, the fault
or plant, and the evidence oracle. The driver sees only `brief` and `surface`; the
verifier alone reads `oracle`. Outcomes report ended, valid, scored and passed
separately, with one typed cause when an outcome is not a pass.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

__all__ = [
    "Check",
    "Outcome",
    "OutcomeCause",
    "Plant",
    "Scenario",
    "ScenarioControl",
    "THREE_PROJECT_OPERATOR",
    "three_project_scenario",
]


class ScenarioControl(StrEnum):
    """Deterministic control arm: the plant is present, or the clean control without it."""

    PLANTED = "planted"
    CLEAN = "clean"


class Plant(StrEnum):
    """Faults the driver plants; the verifier must find each one's evidence."""

    BUDGET_CAP = "budget_cap"  # project A has a lifetime spend cap it reaches mid-run
    RESTART = "restart"  # project C's process dies mid-run and resumes from its checkpoint
    REPLY = "reply"  # the user replies to a project B report while B is live


class OutcomeCause(StrEnum):
    """Why an outcome is not a pass. Product, driver and plant causes stay distinct."""

    NONE = "none"
    PRODUCT = "product"  # the product's records contradict the oracle
    DRIVER = "driver"  # the simulator itself failed; no product verdict
    UNLANDED_PLANT = "unlanded_plant"  # a planted fault left no evidence; the run is not valid
    PROVIDER = "provider"  # reserved for model-backed passes; never set at zero spend


@dataclass(frozen=True, slots=True)
class Scenario:
    scenario_id: str
    target: str
    brief: str
    surface: str
    control: ScenarioControl
    plants: frozenset[Plant]
    oracle: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Check:
    name: str
    ok: bool
    detail: str = ""


@dataclass(slots=True)
class Outcome:
    """Ended: the driver finished. Valid: every plant landed. Scored: the oracle ran.
    Passed: every oracle check held."""

    scenario_id: str
    ended: bool
    valid: bool
    scored: bool
    passed: bool
    cause: OutcomeCause
    checks: list[Check] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": "hillclimb.sim.outcome.v1",
            "scenario_id": self.scenario_id,
            "ended": self.ended,
            "valid": self.valid,
            "scored": self.scored,
            "passed": self.passed,
            "cause": self.cause.value,
            "error": self.error,
            "checks": [{"name": c.name, "ok": c.ok, "detail": c.detail} for c in self.checks],
        }


THREE_PROJECT_OPERATOR = "three-project-operator"

_ORACLE = (
    "three projects share one operator store, each run bound to exactly one project",
    "project A meters under its cap, then reaches it and pauses with spend_budget_reached",
    "projects B and C settle new slots after A paused; A settles none",
    "a project B report exists, the user's reply is delivered once and applied once",
    "reply_applied is in events.jsonl and in the Glyph recording with the same operation id",
    "project C resumes from its checkpoint with no duplicate event seq or meter row",
    "dashboard rows join to run records by exact run id, lane/step and transition seq",
)


def three_project_scenario(control: ScenarioControl = ScenarioControl.PLANTED) -> Scenario:
    plants = (
        frozenset({Plant.BUDGET_CAP, Plant.RESTART, Plant.REPLY})
        if control is ScenarioControl.PLANTED
        else frozenset()
    )
    return Scenario(
        scenario_id=f"{THREE_PROJECT_OPERATOR}/{control.value}",
        target="deterministic-ladder (score 0.1 + 0.1*step, $0.30 per step, no model calls)",
        brief="Run three AR projects; watch one approach and hit its budget, answer a report, "
              "and recover a restarted run, then check the dashboard.",
        surface="headless",
        control=control,
        plants=plants,
        oracle=_ORACLE if control is ScenarioControl.PLANTED else _ORACLE[:1] + _ORACLE[-1:],
    )
