"""Compile the approved Craftax Classic recipe using the installed native daemon."""

from __future__ import annotations

import json
import os
import subprocess
from enum import StrEnum
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID

from ._common import OptimizerConfigError

__all__ = [
    "CRAFTAX_SUITE",
    "SHOAL_ORIGINS",
    "ShoalDeployment",
    "ShoalOriginUnknown",
    "compile_native_craftax",
]

CRAFTAX_SUITE = "craftax-classic-rust-policy-v1"
_POLICY_PATH = "submission/policy.rs"


class ShoalDeployment(StrEnum):
    """The Shoal deployments a native Craftax request may select for its proposer."""

    PRODUCTION = "production"
    STAGING = "staging"


# Pinned proposer origins. The request names a deployment; it never supplies a URL,
# and no environment variable can redirect it.
SHOAL_ORIGINS: dict[ShoalDeployment, str] = {
    ShoalDeployment.PRODUCTION: "https://shoal.usesynth.ai",
    ShoalDeployment.STAGING: "https://shoal-v2-staging-staging.up.railway.app",
}


class ShoalOriginUnknown(OptimizerConfigError):
    """The request named a Shoal deployment outside ``ShoalDeployment``."""

    code = "shoal_origin_unknown"


_INFERENCE_MODEL = "inkling-2-mini"
_AUTH_ENV = "SHOAL_API_KEY"
_INPUT_BYTES_MAX = 65_536
_MANIFEST_BYTES_MAX = 262_144
_PANEL_FIELDS = {"train", "validation", "heldout", "steps"}
_OPTIONAL_FIELDS = {"shoal"}
_DATA_FILES = {
    "contract": "environment/files/CONTRACT.md",
    "public_suite": "environment/files/public_suite.json",
    "sealed_suite": "tests/sealed_suite.json",
}


def _shoal_deployment(value: object) -> ShoalDeployment:
    if isinstance(value, str) and value in ShoalDeployment._value2member_map_:
        return ShoalDeployment(value)
    allowed = ", ".join(repr(member.value) for member in ShoalDeployment)
    raise ShoalOriginUnknown(f"Native Craftax shoal must be one of {allowed}, got {value!r}")


def compile_native_craftax(plan, run_id: UUID | str | None, daemon: str) -> dict:
    from ..request.pillars import ExecutionMode, NetworkPolicy, TargetKind

    target = plan.target
    if (
        target.kind is not TargetKind.WORKSPACE
        or plan.execution_mode is not ExecutionMode.LIVE
        or plan.engine_family != "specialty"
        or plan.algorithm != "gepa"
        or run_id is None
    ):
        raise OptimizerConfigError("Native Craftax requires a live GEPA workspace request and run ID")
    if target.provider != "synth" or plan.role_models.author_balanced != _INFERENCE_MODEL:
        raise OptimizerConfigError("Native Craftax requires the Synth Inkling proposer")
    if plan.sandbox_backend != "docker" or plan.network is not NetworkPolicy.PROXY_ONLY:
        raise OptimizerConfigError("Native Craftax requires Docker rollouts and proxy-only proposer egress")
    if plan.continue_from is not None:
        raise OptimizerConfigError("Resume the existing Craftax run instead of compiling a new manifest")
    if (
        plan.tokens_max is not None
        or plan.target_score is not None
        or plan.llm_cost_usd_max_micros not in (None, plan.cost_usd_max_micros)
    ):
        raise OptimizerConfigError("Native Craftax cannot enforce the requested supplemental stop limits")
    if set(target.tasks or ()) != {"native_craftax"}:
        raise OptimizerConfigError("Native Craftax requires one approved native_craftax recipe")
    recipe = target.tasks["native_craftax"]
    seed = target.seed_policy or {}
    required = _PANEL_FIELDS | set(_DATA_FILES)
    if not required <= set(recipe) <= required | _OPTIONAL_FIELDS or set(seed) != {"path", "source"}:
        raise OptimizerConfigError("Native Craftax recipe or seed policy has unsupported fields")
    deployment = _shoal_deployment(recipe.get("shoal", ShoalDeployment.PRODUCTION.value))
    inference_origin = SHOAL_ORIGINS[deployment]
    for field in _PANEL_FIELDS:
        limit = 1200 if field == "steps" else 256
        value = recipe[field]
        minimum = 2 if field in {"train", "heldout"} else 1
        if type(value) is not int or not minimum <= value <= limit:
            raise OptimizerConfigError(f"Native Craftax recipe has an invalid {field} value")
    if seed["path"] != _POLICY_PATH:
        raise OptimizerConfigError(f"Native Craftax seed must name {_POLICY_PATH}")
    inputs = [seed["source"], *(recipe[key] for key in _DATA_FILES)]
    if any(not isinstance(value, str) or not value for value in inputs):
        raise OptimizerConfigError("Native Craftax requires nonempty text for each approved input")
    if sum(len(value.encode("utf-8")) for value in inputs) > _INPUT_BYTES_MAX:
        raise OptimizerConfigError("Native Craftax inputs exceed the request budget")
    parallelism = min(16, plan.evaluations_concurrent_max)
    if parallelism < 1:
        raise OptimizerConfigError("Native Craftax requires positive rollout parallelism")

    with TemporaryDirectory(prefix="craftax-manifest-") as directory:
        root = Path(directory)
        task = root / "tasks" / CRAFTAX_SUITE
        for key, relative in _DATA_FILES.items():
            destination = task / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(recipe[key], encoding="utf-8")
        policy = task / "environment/files/policy.rs"
        policy.write_text(seed["source"], encoding="utf-8")
        command = [
            daemon, "craftax", "--live", "--manifest", "--donor-root", str(root),
            "--seed-policy", str(policy), "--seed-sha256", sha256(seed["source"].encode()).hexdigest(),
            "--train", str(recipe["train"]), "--validation", str(recipe["validation"]),
            "--heldout", str(recipe["heldout"]), "--steps", str(recipe["steps"]),
            "--parallelism", str(parallelism), "--seed", str(plan.random_seed),
            "--cap-usd", plan.cost_usd_max, "--model", _INFERENCE_MODEL,
            "--provider", "custom", "--upstream-origin", inference_origin,
            "--auth-env", _AUTH_ENV, "--reasoning-effort", plan.role_models.reasoning_effort,
        ]
        environment = {key: os.environ[key] for key in ("PATH", "LANG") if key in os.environ}
        try:
            result = subprocess.run(
                command, capture_output=True, timeout=15, check=False, env=environment
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise OptimizerConfigError("Installed daemon could not compile native Craftax") from error
    if result.returncode or len(result.stdout) > _MANIFEST_BYTES_MAX:
        raise OptimizerConfigError(f"Native Craftax manifest rejected by the daemon (exit {result.returncode})")
    try:
        campaign = json.loads(result.stdout)
        runtime = campaign["runtime"]["craftax"]
        role = runtime["role"]
        search = campaign["search"]
        valid = (
            campaign["algorithm_id"] == "gepa"
            and type(campaign["cap_micros"]) is int
            and campaign["cap_micros"] == plan.cost_usd_max_micros
            and runtime["replay_edit"] is None
            and runtime["seed_policy"]["harness"] == {_POLICY_PATH: seed["source"]}
            and role["agent"]["model"] == _INFERENCE_MODEL
            and role["proxy"]["upstream_origin"] == inference_origin
            and role["proxy"]["upstream_authorization_env"] == _AUTH_ENV
            and len(search["train"]) == recipe["train"]
            and len(search["validation"]) == recipe["validation"]
            and len(search["final_test"]) == recipe["heldout"]
        )
    except (KeyError, ValueError, TypeError) as error:
        raise OptimizerConfigError("Installed daemon returned an invalid Craftax manifest") from error
    if not valid:
        raise OptimizerConfigError("Native Craftax manifest conflicts with the approved recipe")
    if plan.evaluations_max is not None:
        total_rollouts = search["options"]["max_search_rollouts"] + 2 * recipe["heldout"]
        if total_rollouts > plan.evaluations_max:
            raise OptimizerConfigError("Native Craftax recipe exceeds the approved evaluation limit")
    for queue in (role["proxy"]["queue"], runtime["rollout"]["queue"]):
        for key, cap in (
            ("requests_per_minute", plan.requests_per_minute_max),
            ("tokens_per_minute", plan.tokens_per_minute_max),
        ):
            cap_queue_lane(queue, key, cap)
    campaign["run_id"] = str(UUID(str(run_id)))
    return campaign


QUEUE_LANES_MIN = 2  # one unit each for the proposer and rollout lanes


def cap_queue_lane(queue: dict, key: str, cap: int) -> None:
    """Cap one queue rate at the approved limit and keep capacity in both daemon lanes.

    The daemon reserves `proposer_<key>` of `<key>` for the proposer and gives rollouts the
    rest; it refuses limits unless `1 <= proposer_<key> < <key>`. Capping both to the same
    value leaves the rollout lane empty, so keep the daemon's rollout share (at most all but
    one unit of the capped total) and give the proposer what remains.
    """
    total = queue[key]
    proposer_key = f"proposer_{key}"
    capped = min(total, cap)
    if capped < QUEUE_LANES_MIN:
        raise OptimizerConfigError(
            f"Approved {key} limit {cap} leaves no capacity for both proposer and rollout lanes"
        )
    rollout = min(total - queue[proposer_key], capped - 1)
    queue[key] = capped
    queue[proposer_key] = capped - rollout
