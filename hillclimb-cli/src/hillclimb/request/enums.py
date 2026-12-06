"""Enumerations and schema constants for ``RunRequest`` (`synth.run.request.v2`)."""

from __future__ import annotations

from enum import StrEnum

from ..launcher import OptimizerType

__all__ = [
    "AggregationMode",
    "ApprovalGate",
    "Comparator",
    "Domicile",
    "ExecutionMode",
    "ExploreBias",
    "GuidancePriority",
    "IsolationFloor",
    "MetricDirection",
    "MetricSource",
    "MissingPolicy",
    "NetworkPolicy",
    "OptimizerType",
    "Posture",
    "QuestionMode",
    "QuestionTimeoutAction",
    "RUN_REQUEST_SCHEMA_V2",
    "ReportingLevel",
    "ResolutionSource",
    "ScoringMode",
    "SteeringDelivery",
    "TargetKind",
]

RUN_REQUEST_SCHEMA_V2 = "synth.run.request.v2"


class ExecutionMode(StrEnum):
    LIVE = "live"
    LOOPBACK = "loopback"
    SYNTHETIC = "synthetic"


class AggregationMode(StrEnum):
    WEIGHTED_SUM = "weighted_sum"
    CONSTRAINED_ARGMAX = "constrained_argmax"
    LEXICOGRAPHIC = "lexicographic"
    PARETO = "pareto"
    PYTHON_CALLABLE = "python_callable"


class MetricDirection(StrEnum):
    MAXIMIZE = "maximize"
    MINIMIZE = "minimize"


class MetricSource(StrEnum):
    VERIFIER = "verifier"
    RUBRIC = "rubric"
    ROLLOUT_SCORE = "rollout_score"
    RUNTIME_SENSOR = "runtime_sensor"
    CUSTOM = "custom"


class ScoringMode(StrEnum):
    VERIFIER = "verifier"
    RUBRIC = "rubric"
    HYBRID = "hybrid"


class Domicile(StrEnum):
    US_ONLY = "us_only"
    US_OR_EUROPE = "us_or_europe"
    UNRESTRICTED = "unrestricted"


class IsolationFloor(StrEnum):
    ISOLATED = "isolated"
    SHARED_PERMITTED = "shared_permitted"


class NetworkPolicy(StrEnum):
    NO_EGRESS = "no_egress"
    PROXY_ONLY = "proxy_only"
    ALLOWLIST = "allowlist"


class Comparator(StrEnum):
    EQ = "eq"
    GE = "ge"
    GT = "gt"
    LE = "le"
    LT = "lt"


class MissingPolicy(StrEnum):
    FAIL_CLOSED = "fail_closed"
    INCONCLUSIVE = "inconclusive"


class Posture(StrEnum):
    FAST = "fast"
    FRUGAL = "frugal"
    BALANCED = "balanced"
    MAX_REWARD = "max_reward"


class ExploreBias(StrEnum):
    EXPLOIT = "exploit"
    BALANCED = "balanced"
    EXPLORE = "explore"


class GuidancePriority(StrEnum):
    SHOULD = "should"
    NICE = "nice"


class TargetKind(StrEnum):
    CALLBACK = "callback"
    CONTAINER = "container"
    HARBOR = "harbor"
    WORKSPACE = "workspace"


class QuestionMode(StrEnum):
    AUTONOMOUS = "autonomous"
    ASK_NONBLOCKING = "ask_nonblocking"
    PAUSE_ON_QUESTION = "pause_on_question"


class QuestionTimeoutAction(StrEnum):
    PROCEED_WITH_ASSUMPTION = "proceed_with_assumption"
    PAUSE_INDEFINITELY = "pause_indefinitely"
    CANCEL = "cancel"


class SteeringDelivery(StrEnum):
    IMMEDIATE = "immediate"
    NEXT_BOUNDARY = "next_boundary"


class ApprovalGate(StrEnum):
    BUDGET_EXTENSION = "budget_extension"
    PROMOTION = "promotion"


class ReportingLevel(StrEnum):
    QUIET = "quiet"
    MILESTONES = "milestones"
    STEP_SUMMARIES = "step_summaries"
    VERBOSE = "verbose"


class ResolutionSource(StrEnum):
    CALLER_EXPLICIT = "caller_explicit"
    PROGRAM_DERIVED = "program_derived"
    SCHEMA_DEFAULT = "schema_default"
    PLANNER_SELECTED = "planner_selected"
    TOPOLOGY_ADAPTED = "topology_adapted"
    LIVE_STEERED = "live_steered"
    EXECUTION_OVERRIDE = "execution_override"
