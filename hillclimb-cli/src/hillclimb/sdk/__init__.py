"""High-level ergonomic Python SDK over the Hillclimb daemon, swarms, and targets."""

from __future__ import annotations

from ..autoresearch.proposers import Proposal as AutoresearchProposal
from ..autoresearch.target_types import CallbackCandidateRejected
from ._common import (
    _MAX_SUN_PATH_BYTES,
    _POLICY_SCHEMA,
    _PROFILE,
    _TERMINAL_STATUSES,
    _TRACE_SCHEMA,
    _allocate_socket,
    _canonical_json,
    _new_run_id,
    _normalize_eval_output,
    _policy_digest,
    _serve_fastapi,
    _sha256_hex,
    _terminate_daemon_pid,
)
from .campaign import Campaign, OptimizationResult, start
from .container_rollout_v2 import ContainerRolloutError
from .heldout import HeldoutStatus
from .inprocess import (
    _build_optimizer_config,
    _evaluate_heldout,
    _run_inprocess_loopback,
    _select_from_target_metrics,
)
from .loopback import _LoopbackCallbackTarget, _LoopbackProposerServer
from .local_admission import LocalRunAdmission, launch_local
from .optimize import optimize
from .receipt import RUN_RECEIPT_SCHEMA_V2, RunReceipt
from .harbor import HarborCatalog, HarborTaskIdentity, harbor_catalog
from .targets import ContainerTarget, HarborTarget, OnlineClient

__all__ = [
    "AutoresearchProposal",
    "CallbackCandidateRejected",
    "Campaign",
    "ContainerRolloutError",
    "ContainerTarget",
    "HarborCatalog",
    "HarborTarget",
    "HarborTaskIdentity",
    "HeldoutStatus",
    "LocalRunAdmission",
    "OnlineClient",
    "OptimizationResult",
    "RUN_RECEIPT_SCHEMA_V2",
    "RunReceipt",
    "harbor_catalog",
    "launch_local",
    "optimize",
    "start",
]
