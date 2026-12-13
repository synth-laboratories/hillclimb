"""Admit an explicit local Craftax task to the Temper actor and sealed verifier."""

from __future__ import annotations

from collections.abc import Mapping
import json
import os
from pathlib import Path
import signal
import subprocess
from threading import Event
from uuid import UUID

from ..ar_phase import ARPhase
from ..autoresearch.plan_runner import run_plan_autoresearch
from ..autoresearch.pricing import (
    estimate_agent_cost_usd,
    is_morph_model,
    is_shoal_model,
    resolve_shoal_api_key,
)
from ..autoresearch.sandboxes.docker_sb import task_image_tag
from ..autoresearch.target import HarborTargetAdapter
from ..client import Run
from ..config_toml.native_craftax import CRAFTAX_SUITE
from ..launcher import ExperimentalOptInRequired
from ..provider_auth import resolve_provider_credential
from ..request.errors import RequestRefusalError
from ..request.pillars import TargetKind
from ..request.plan_types import ResolvedRunPlan
from ..sdk.receipt import RunReceipt
from ..target_identity import TargetPinRefusal, parse_digest
from ..typed_errors import ErrorCode

__all__ = ["is_craftax_ar_target", "run_craftax_ar"]

_TASK_FILES = (
    "task.toml",
    "instruction.md",
    "environment/Dockerfile",
    "environment/files/CONTRACT.md",
    "environment/files/policy.rs",
    "environment/files/public_suite.json",
    "environment/files/run_public_eval.sh",
    "tests/test.sh",
    "tests/sealed_suite.json",
)
_POLICY = "submission/policy.rs"
_DOCKER_TIMEOUT_SECONDS = 8


def is_craftax_ar_target(plan: ResolvedRunPlan) -> bool:
    target = plan.target
    return target is not None and (
        target.suite == CRAFTAX_SUITE
        or (
            target.kind is TargetKind.HARBOR
            and target.workspace is not None
            and Path(target.workspace).name == CRAFTAX_SUITE
        )
    )


def run_craftax_ar(
    plan: ResolvedRunPlan, *, run: Run, project_id: UUID, detach: bool
) -> RunReceipt:
    """Run the approved actor in this process and acknowledge before seed dispatch."""
    adapter = _prepare_target(plan, run_id=run.run_id, detach=detach)
    identity = adapter.run_identity_receipt()
    if run.directory.is_relative_to(adapter.workspace):
        raise RequestRefusalError(
            "Place the run directory outside the Craftax task source.",
            field="directory",
        )
    try:
        run.directory.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise RequestRefusalError(
            "Craftax AR requires a fresh run directory.",
            code=ErrorCode.AR_RUN_DIRECTORY_EXISTS,
            field="directory",
        ) from error
    launch = {
        "schema_version": "hillclimb.ar-launch.v1",
        "status": "accepted",
        "run_id": str(run.run_id),
        "project_id": str(project_id),
        "plan_digest_sha256": plan.plan_digest_sha256,
        "target_identity": identity,
        "algorithm": plan.algorithm,
        "topology": plan.topology,
        "cost_usd_max_micros": plan.cost_usd_max_micros,
        "wall_time_seconds_max": plan.wall_time_seconds_max,
        "evaluations_max": plan.evaluations_max,
    }
    receipt_data = (json.dumps(launch, sort_keys=True) + "\n").encode()
    if len(receipt_data) > 8192:
        raise RequestRefusalError(
            "Craftax AR launch identity exceeds the receipt size limit.",
            field="affordances.target",
        )
    stop = Event()

    def request_stop(_signum: int, _frame: object) -> None:
        stop.set()

    def acknowledge(event: Mapping[str, object]) -> None:
        if event.get("kind") != "ar_phase" or ARPhase.parse(event) is not ARPhase.SEED:
            return
        staging = run.directory / ".launch.json.tmp"
        with staging.open("xb") as handle:
            handle.write(receipt_data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(staging, run.directory / "launch.json")
        descriptor = os.open(run.directory, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    handlers = {
        signum: signal.signal(signum, request_stop)
        for signum in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        receipt, _ = run_plan_autoresearch(
            plan,
            target=adapter,
            output_dir=run.directory,
            run_id=str(run.run_id),
            project_id=project_id,
            on_event=acknowledge,
            stop_event=stop,
            require_verified_seed=True,
        )
        return receipt
    finally:
        try:
            adapter.close()
        finally:
            for signum, handler in handlers.items():
                signal.signal(signum, handler)


def _prepare_target(
    plan: ResolvedRunPlan, *, run_id: UUID, detach: bool
) -> HarborTargetAdapter:
    """Validate the local actor and sealed task before allocating run resources."""
    if not plan.request.experimental:
        raise ExperimentalOptInRequired(plan.algorithm)
    target = plan.target
    assert target is not None and is_craftax_ar_target(plan)
    workspace = Path(target.workspace).resolve() if target.workspace else None
    if (
        target.kind not in (TargetKind.WORKSPACE, TargetKind.HARBOR)
        or workspace is None
        or workspace.name != CRAFTAX_SUITE
        or target.tasks
        or any(not (workspace / relative).is_file() for relative in _TASK_FILES)
    ):
        raise RequestRefusalError(
            "Craftax AR needs the complete Craftax Harbor task directory and its checked-in suites.",
            code=ErrorCode.TARGET_CAPABILITY_MISSING,
            field="affordances.target.workspace",
        )
    if target.seed_policy is not None and (
        set(target.seed_policy) != {_POLICY}
        or not isinstance(target.seed_policy[_POLICY], str)
        or not target.seed_policy[_POLICY].strip()
    ):
        raise RequestRefusalError(
            "The Craftax AR seed policy must map submission/policy.rs to Rust source.",
            field="affordances.target.seed_policy",
        )
    if detach:
        raise RequestRefusalError(
            "Direct Craftax AR runs in the foreground.",
            code=ErrorCode.AR_ATTACHMENT_REQUIRED,
            field="detach",
        )
    if plan.sandbox_backend != "docker" or plan.sandbox_placement.topology != "isolated":
        raise RequestRefusalError(
            "The Craftax actor and sealed verifier need isolated Docker sandboxes.",
            code=ErrorCode.TARGET_CAPABILITY_MISSING,
            field="affordances.compute",
        )
    if plan.evaluations_max is None or plan.cost_usd_max_micros <= 0:
        raise RequestRefusalError(
            "Set an explicit evaluation count and a positive USD cap for Craftax AR.",
            field="limits",
        )
    _require_actor_route(plan)
    image_id = _resolve_docker_image(workspace)
    adapter = HarborTargetAdapter(
        workspace=workspace,
        sandbox_provider="docker",
        seed_policy=target.seed_policy,
        timeout_seconds=plan.slot_timeout_seconds,
        placement=plan.sandbox_placement,
        workers=plan.workers,
        max_wall_seconds=float(plan.wall_time_seconds_max),
        pins=target.pins,
        docker_image_id=image_id,
    )
    assert adapter.supports_craftax_checkpoint
    adapter.bind_run_id(str(run_id))
    return adapter


def _require_actor_route(plan: ResolvedRunPlan) -> None:
    override = plan.request.execution_override
    models = plan.role_models.model_pool
    if override is None or not override.model_pool or any(
        not (is_morph_model(model) or is_shoal_model(model))
        or estimate_agent_cost_usd({"n_input_tokens": 1, "n_output_tokens": 1}, model)[0] is None
        for model in models
    ):
        raise RequestRefusalError(
            "Pin Craftax AR worker models to explicit priced Morph or Synth/Shoal actor routes.",
            code=ErrorCode.PROPOSER_REQUIRED,
            field="execution_override.model_pool",
        )
    missing = []
    if any(is_morph_model(model) for model in models) and resolve_provider_credential("morph") is None:
        missing.append("MORPH_API_KEY")
    if any(is_shoal_model(model) for model in models) and not resolve_shoal_api_key(os.environ):
        missing.append("SHOAL_API_KEY or SYNTH_API_KEY")
    if missing:
        raise RequestRefusalError(
            f"Craftax AR has no actor grant for {', '.join(missing)}.",
            code=ErrorCode.AR_PROPOSER_GRANT_MISSING,
            field="execution_override.model_pool",
        )


def _resolve_docker_image(workspace: Path) -> str:
    options = {
        "check": False,
        "capture_output": True,
        "text": True,
        "stdin": subprocess.DEVNULL,
        "timeout": _DOCKER_TIMEOUT_SECONDS,
    }
    refusal = RequestRefusalError(
        "Craftax AR needs a reachable Docker daemon.",
        code=ErrorCode.AR_DOCKER_UNAVAILABLE,
        field="affordances.compute",
    )
    try:
        result = subprocess.run(["docker", "info", "--format", "{{.ID}}"], **options)
        if result.returncode != 0 or not result.stdout.strip():
            raise refusal
        task_image = task_image_tag(workspace.name, workspace / "environment")
        image = subprocess.run(
            ["docker", "image", "inspect", "--format", "{{.Id}}", task_image], **options
        )
        if image.returncode == 0:
            return parse_digest(image.stdout.strip(), field="docker image ID")
    except (OSError, subprocess.TimeoutExpired) as error:
        raise refusal from error
    except TargetPinRefusal as error:
        raise RequestRefusalError(
            "Docker returned an invalid Craftax task image ID.",
            code=ErrorCode.AR_DOCKER_IMAGE_UNAVAILABLE,
            field="affordances.compute",
        ) from error
    raise RequestRefusalError(
        f"Craftax AR needs the locally staged task image {task_image}.",
        code=ErrorCode.AR_DOCKER_IMAGE_UNAVAILABLE,
        field="affordances.compute",
    )
