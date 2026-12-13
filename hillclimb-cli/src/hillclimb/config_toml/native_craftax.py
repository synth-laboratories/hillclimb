"""Compile the approved Craftax Classic recipe using the installed native daemon."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import os
import shutil
import subprocess
from enum import StrEnum
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from uuid import UUID

from ..logs import PreflightCode, PreflightError
from ..target_identity import TargetPinRefusal, parse_digest
from ._common import OptimizerConfigError

__all__ = [
    "CRAFTAX_DOCKER_TIMEOUT_SECONDS",
    "CRAFTAX_SUITE",
    "CraftaxImageReadiness",
    "SHOAL_ORIGINS",
    "ShoalDeployment",
    "ShoalOriginUnknown",
    "compile_native_craftax",
    "craftax_compiler_image",
    "require_craftax_compiler_image",
]

CRAFTAX_SUITE = "craftax-classic-rust-policy-v1"
CRAFTAX_DOCKER_TIMEOUT_SECONDS = 8
_POLICY_PATH = "submission/policy.rs"
_STDERR_DETAIL_MAX = 240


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
        target_cfg = runtime["target"]
        parse_digest(target_cfg["image"], field="runtime.craftax.target.image")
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
    except (KeyError, ValueError, TypeError, TargetPinRefusal) as error:
        raise OptimizerConfigError(f"Installed daemon returned an invalid Craftax manifest: {error}") from error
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


@dataclass(frozen=True, slots=True)
class CraftaxImageReadiness:
    """Verified presence of the pinned Craftax compiler image on the active Docker daemon."""

    image: str
    docker_daemon_id: str
    ready: bool = True

    def to_dict(self) -> dict[str, object]:
        return {
            "image": self.image,
            "ready": self.ready,
            "docker_daemon_id": self.docker_daemon_id,
        }


def _stderr_detail(raw: str) -> str:
    cleaned = " ".join(
        "".join(ch if ch.isprintable() else " " for ch in raw).split()
    )
    if len(cleaned) <= _STDERR_DETAIL_MAX:
        return cleaned
    return f"{cleaned[:_STDERR_DETAIL_MAX - 3]}..."


def craftax_compiler_image(campaign: Mapping[str, Any]) -> str:
    """Return the validated ``sha256:...`` digest from ``runtime.craftax.target.image``."""
    try:
        raw = campaign["runtime"]["craftax"]["target"]["image"]
        return parse_digest(raw, field="runtime.craftax.target.image")
    except (KeyError, TypeError, TargetPinRefusal) as error:
        raise PreflightError(
            f"Native Craftax manifest lacks a valid pinned compiler image digest: {error}",
            code=PreflightCode.INVALID_REQUEST,
        ) from error


def require_craftax_compiler_image(
    campaign: Mapping[str, Any],
    *,
    timeout: float = CRAFTAX_DOCKER_TIMEOUT_SECONDS,
) -> CraftaxImageReadiness:
    """Verify the active Docker daemon is reachable and holds the exact pinned compiler image."""
    expected = craftax_compiler_image(campaign)
    docker = shutil.which("docker")
    if docker is None:
        raise PreflightError(
            f"Native Craftax requires Docker to verify pinned compiler image {expected}, "
            "but `docker` was not found on PATH",
            code=PreflightCode.CRAFTAX_DOCKER_UNAVAILABLE,
            details={"image": expected, "ready": False},
        )
    options: dict[str, Any] = {
        "check": False,
        "capture_output": True,
        "text": True,
        "stdin": subprocess.DEVNULL,
        "timeout": timeout,
    }
    try:
        info = subprocess.run([docker, "info", "--format", "{{.ID}}"], **options)
    except subprocess.TimeoutExpired as error:
        raise PreflightError(
            f"Timed out probing the active Docker daemon while verifying Craftax compiler image {expected}",
            code=PreflightCode.CRAFTAX_DOCKER_UNAVAILABLE,
            details={"image": expected, "ready": False},
        ) from error
    except OSError as error:
        raise PreflightError(
            f"Could not execute Docker while verifying Craftax compiler image {expected}: {error}",
            code=PreflightCode.CRAFTAX_DOCKER_UNAVAILABLE,
            details={"image": expected, "ready": False},
        ) from error
    daemon_id = info.stdout.strip()
    if info.returncode != 0 or not daemon_id or "\n" in daemon_id:
        detail = _stderr_detail(info.stderr)
        suffix = f": {detail}" if detail else f" (exit {info.returncode})"
        raise PreflightError(
            f"Active Docker daemon is unavailable while verifying Craftax compiler image {expected}{suffix}",
            code=PreflightCode.CRAFTAX_DOCKER_UNAVAILABLE,
            details={"image": expected, "ready": False},
        )

    try:
        inspect = subprocess.run(
            [docker, "image", "inspect", "--format", "{{.Id}}", expected], **options
        )
    except subprocess.TimeoutExpired as error:
        raise PreflightError(
            f"Timed out inspecting Craftax compiler image {expected} on the active Docker daemon",
            code=PreflightCode.CRAFTAX_DOCKER_UNAVAILABLE,
            details={"image": expected, "ready": False},
        ) from error
    except OSError as error:
        raise PreflightError(
            f"Could not execute Docker image inspect for Craftax compiler image {expected}: {error}",
            code=PreflightCode.CRAFTAX_DOCKER_UNAVAILABLE,
            details={"image": expected, "ready": False},
        ) from error
    if inspect.returncode != 0:
        detail = _stderr_detail(inspect.stderr)
        suffix = f": {detail}" if detail else f" (exit {inspect.returncode})"
        raise PreflightError(
            f"Native Craftax compiler image {expected} is not present on the active Docker daemon{suffix}",
            code=PreflightCode.CRAFTAX_IMAGE_UNAVAILABLE,
            details={"image": expected, "ready": False},
        )

    raw_observed = _stderr_detail(inspect.stdout)
    try:
        observed = parse_digest(inspect.stdout.strip(), field="docker image ID")
    except TargetPinRefusal as error:
        raise PreflightError(
            f"Active Docker daemon returned a malformed ID {raw_observed!r} for Craftax compiler image {expected}",
            code=PreflightCode.CRAFTAX_IMAGE_DIGEST_MISMATCH,
            details={"image": expected, "observed_image": raw_observed, "ready": False},
        ) from error
    if observed != expected:
        raise PreflightError(
            f"Active Docker daemon resolved Craftax compiler image {expected} to mismatched ID {observed}",
            code=PreflightCode.CRAFTAX_IMAGE_DIGEST_MISMATCH,
            details={"image": expected, "observed_image": observed, "ready": False},
        )
    return CraftaxImageReadiness(image=expected, docker_daemon_id=daemon_id, ready=True)
