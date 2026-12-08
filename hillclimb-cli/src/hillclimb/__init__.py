"""Hillclimb: Declarative 6-pillar Swarms & Optimizer SDK (`synth.run.request.v2`)."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from . import autoresearch, compat, online
from .client import Client, Command, Event, HillclimbError, Run, launch
from .diagnostics_log import ensure_hillclimb_null_handler
from .config_toml import (
    OptimizerConfigError,
    OptimizerType,
    PathSecurityError,
    WriteMaskConfig,
    WriteMaskViolation,
    parse_optimizer_toml,
)
from .inference import provider_status
from .program import Lever, MeasuredU64, Program, Sensor
from .request import (
    Affordances,
    AllowOnly,
    CallbackTarget,
    Communication,
    Comparator,
    ComputeAffordances,
    Constraints,
    ContextAffordances,
    Domicile,
    Exclude,
    ExecutionMode,
    ExecutionOverride,
    FormatConstraints,
    Guidance,
    IsolationFloor,
    Limits,
    LineageAffordances,
    MeasuredF64,
    Money,
    NetworkPolicy,
    ObjectiveMetric,
    Objectives,
    Posture,
    Preferences,
    QuestionMode,
    RequestRefusalError,
    ResolutionSource,
    ResolvedRunPlan,
    RoutingConstraints,
    RunRequest,
    SandboxConstraints,
    SensorConstraint,
    SkillAffordances,
    SkillBundle,
    SkillNamespace,
    TargetSpec,
    ToolAffordances,
    Tradeoffs,
    WorkspaceTarget,
    WriteMask,
    load_run_request,
    parse_run_request_toml,
    plan,
    plan_run,
    run_request_to_dict,
)
from .sdk import (
    Campaign,
    ContainerTarget,
    HarborCatalog,
    HarborTarget,
    OnlineClient,
    OptimizationResult,
    RunReceipt,
    harbor_catalog,
    optimize,
    start,
)
from .target_identity import TargetPins

__all__ = [
    "Affordances",
    "AllowOnly",
    "CallbackTarget",
    "Campaign",
    "Client",
    "Command",
    "Communication",
    "Comparator",
    "ComputeAffordances",
    "Constraints",
    "ContainerTarget",
    "ContextAffordances",
    "Domicile",
    "Event",
    "Exclude",
    "ExecutionMode",
    "ExecutionOverride",
    "FormatConstraints",
    "Guidance",
    "HarborCatalog",
    "HarborTarget",
    "HillclimbError",
    "IsolationFloor",
    "Lever",
    "Limits",
    "LineageAffordances",
    "MeasuredF64",
    "MeasuredU64",
    "Money",
    "NetworkPolicy",
    "ObjectiveMetric",
    "Objectives",
    "OnlineClient",
    "OptimizationResult",
    "OptimizerConfigError",
    "OptimizerType",
    "PathSecurityError",
    "Posture",
    "Preferences",
    "Program",
    "QuestionMode",
    "RequestRefusalError",
    "ResolutionSource",
    "ResolvedRunPlan",
    "RoutingConstraints",
    "Run",
    "RunReceipt",
    "RunRequest",
    "SandboxConstraints",
    "Sensor",
    "SensorConstraint",
    "SkillAffordances",
    "SkillBundle",
    "SkillNamespace",
    "TargetPins",
    "TargetSpec",
    "ToolAffordances",
    "Tradeoffs",
    "WorkspaceTarget",
    "WriteMask",
    "WriteMaskConfig",
    "WriteMaskViolation",
    "autoresearch",
    "compat",
    "harbor_catalog",
    "launch",
    "load_run_request",
    "online",
    "optimize",
    "parse_optimizer_toml",
    "parse_run_request_toml",
    "plan",
    "plan_run",
    "provider_status",
    "run_request_to_dict",
    "start",
]

# Heavy subpackages load on first attribute access (PEP 562), so `import hillclimb` and every CLI
# process start do not pay for the autoresearch/MCP stack they rarely use.
_LAZY_SUBMODULES = frozenset({"autoresearch", "compat", "online"})


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _LAZY_SUBMODULES)


ensure_hillclimb_null_handler()
