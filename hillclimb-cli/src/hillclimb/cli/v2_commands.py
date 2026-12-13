"""Declarative `RunRequest` v2 CLI execution, `--dry-run` planner, `limits`, `messages`, `reply`, and `operator`."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import sqlite3
import sys
import time
from typing import Optional
from uuid import UUID, uuid4

from ..autoresearch.plan_runner import run_plan_autoresearch
from ..client import Client, Command, Run, launch as _default_launch
from ..config_toml import compile_plan_to_daemon_campaign
from ..config_toml._common import OptimizerConfigError
from ..config_toml.native_craftax import (
    CRAFTAX_SUITE,
    CraftaxImageReadiness,
    ShoalOriginUnknown,
    require_craftax_compiler_image,
)
from ..target_admission import require_container_target_capabilities
from ..typed_errors import live_execution_required
from ..logs import ExitCode, PreflightCode, PreflightError, exit_code_for_status, open_run_client
from ..operator_glyph import OperatorError
from ..request import (
    Communication,
    ExecutionMode,
    Limits,
    Money,
    Posture,
    Preferences,
    QuestionMode,
    RequestRefusalError,
    RunRequest,
    load_run_request,
    plan_run,
)
from .craftax_ar import is_craftax_ar_target, run_craftax_ar
from .follow import _attach, _result

__all__ = [
    "execute_limits_command",
    "execute_messages_or_reply",
    "execute_operator_subcommand",
    "execute_v2_run",
]


def _resolve_launch():
    cli_pkg = sys.modules.get("hillclimb.cli")
    if cli_pkg is not None and hasattr(cli_pkg, "launch"):
        return cli_pkg.launch
    return _default_launch


def apply_cli_v2_overrides(req: RunRequest, arguments: argparse.Namespace) -> RunRequest:
    out = req
    if req.execution_mode is not ExecutionMode.LIVE:
        raise live_execution_required("Only live execution is supported. Set execution_mode='live' in the run request.", PreflightError)

    rseed = getattr(arguments, "random_seed", None)
    if rseed is None:
        rseed = getattr(arguments, "seed", None)
    if rseed is not None:
        out = replace(out, random_seed=int(rseed))

    cost_max = getattr(arguments, "cost_usd_max", None)
    wall_max = getattr(arguments, "wall_seconds_max", None)
    if cost_max is not None or wall_max is not None:
        cur_lim = out.limits or Limits()
        out = replace(
            out,
            limits=replace(
                cur_lim,
                cost_usd_max=str(cost_max) if cost_max is not None else cur_lim.cost_usd_max,
                wall_time_seconds_max=int(wall_max) if wall_max is not None else cur_lim.wall_time_seconds_max,
            ),
        )

    posture = getattr(arguments, "posture", None)
    if posture is not None:
        cur_pref = out.preferences or Preferences()
        out = replace(out, preferences=replace(cur_pref, posture=Posture(str(posture))))

    if getattr(arguments, "experimental", False):
        out = replace(out, experimental=True)

    q_mode = getattr(arguments, "question_mode", None)
    if q_mode is not None:
        cur_com = out.communication or Communication()
        out = replace(out, communication=replace(cur_com, question_mode=QuestionMode(str(q_mode))))
    return out


CRAFTAX_WALL_RUN_KEY_PREFIX = "run_"


def craftax_wall_run_key(run_id: UUID) -> str:
    """The daemon's wall-policy run key: `run_`-prefixed, derived from the bare UUIDv7 run id."""
    return f"{CRAFTAX_WALL_RUN_KEY_PREFIX}{run_id}"


def _bind_craftax_wall_limit(campaign: dict, run: Run, wall_seconds: int) -> None:
    """Keep the approved wall limit available to the detached daemon.

    The daemon refuses a policy whose `run_key` lacks the `run_` prefix and looks the deadline
    up by `(run_key, native_run_id)`, where `native_run_id` is the campaign's bare UUIDv7.
    """
    run.directory.parent.mkdir(parents=True, exist_ok=True)
    identity = campaign["run_id"]
    run_key = craftax_wall_run_key(UUID(identity))
    database = run.directory.parent / f".craftax-wall-{identity}.sqlite"
    try:
        descriptor = os.open(database, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as error:
        raise PreflightError(f"Craftax run {identity} already has an admission deadline") from error
    os.close(descriptor)
    connection = None
    try:
        connection = sqlite3.connect(database)
        with connection:
            connection.execute(
                "CREATE TABLE native_gateway_wall_deadlines "
                "(run_key TEXT PRIMARY KEY, native_run_id TEXT NOT NULL, deadline_ms INTEGER NOT NULL)"
            )
            deadline_ms = time.time_ns() // 1_000_000 + wall_seconds * 1000
            connection.execute(
                "INSERT INTO native_gateway_wall_deadlines VALUES (?, ?, ?)",
                (run_key, identity, deadline_ms),
            )
    except sqlite3.Error as error:
        database.unlink(missing_ok=True)
        raise PreflightError(f"Could not persist the Craftax deadline for {identity}") from error
    finally:
        if connection is not None:
            connection.close()
    campaign["gateway_wall_policy"] = {"database": str(database.resolve()), "run_key": run_key}


def execute_v2_run(
    config_path: Path,
    arguments: argparse.Namespace,
    *,
    run_id: UUID,
    json_mode: bool,
    plain_mode: bool,
) -> int:
    try:
        req = load_run_request(config_path)
        req = apply_cli_v2_overrides(req, arguments)
        plan = plan_run(
            req,
            base_dir=config_path.resolve().parent,
            interactive_tty=sys.stdout.isatty() and not plain_mode,
        )
    except RequestRefusalError as refusal:
        from ..launcher import ReleaseAlgorithmRefusal
        if isinstance(refusal.__cause__, ReleaseAlgorithmRefusal):
            raise refusal.__cause__
        raise

    project_id = getattr(arguments, "project", None)
    if project_id is not None and plan.engine_family != "autoresearch":
        raise OperatorError("project_ar_only", "--project is available for AR-SINGLE and AR-SWARM.")

    native_craftax = (
        plan.engine_family == "specialty"
        and plan.target is not None
        and plan.target.suite == CRAFTAX_SUITE
    )
    campaign = None
    craftax_image: CraftaxImageReadiness | None = None
    if native_craftax:
        try:
            campaign = compile_plan_to_daemon_campaign(plan, run_id=run_id, daemon=arguments.daemon)
        except ShoalOriginUnknown as error:
            raise PreflightError(str(error), code=PreflightCode.SHOAL_ORIGIN_UNKNOWN) from error
        except OptimizerConfigError as error:
            raise PreflightError(str(error)) from error
        craftax_image = require_craftax_compiler_image(campaign)

    if getattr(arguments, "dry_run", False):
        projection = plan.to_dict()
        if campaign is not None:
            assert craftax_image is not None
            projection["native_campaign"] = {
                "target": CRAFTAX_SUITE,
                "proposer": "synth-inference",
                "shoal_origin": campaign["runtime"]["craftax"]["role"]["proxy"]["upstream_origin"],
                "cap_micros": campaign["cap_micros"],
                "compiler_image": craftax_image.to_dict(),
            }
        if json_mode or not sys.stdout.isatty():
            _result(projection)
        else:
            print(f"ResolvedRunPlan ({plan.plan_digest_sha256[:19]}): {plan.rationale}")
            _result(projection)
        return int(ExitCode.COMPLETED)

    if project_id is None and plan.engine_family == "autoresearch":
        raise OperatorError("project_required", "Supply --project for an AR run (a dry run needs none).")
    run = Run.locate(run_id, getattr(arguments, "directory", None))
    if plan.engine_family == "autoresearch":
        # The run's operator binds it to the project with the directory it really uses.
        if is_craftax_ar_target(plan):
            receipt = run_craftax_ar(
                plan, run=run, project_id=project_id, detach=arguments.detach,
            )
        else:
            receipt, _ = run_plan_autoresearch(
                plan,
                output_dir=run.directory,
                run_id=str(run_id),
                project_id=project_id,
            )
        _result(receipt.to_dict())
        return exit_code_for_status({"status": receipt.status})

    import tempfile

    if campaign is None:
        campaign = compile_plan_to_daemon_campaign(plan, run_id=run_id)
    else:
        if not os.environ.get("SHOAL_API_KEY"):
            raise PreflightError(
                "Native Craftax launch requires a scoped Shoal grant in SHOAL_API_KEY",
                code=PreflightCode.SHOAL_GRANT_MISSING,
            )
        _bind_craftax_wall_limit(campaign, run, plan.wall_time_seconds_max)
    # Refuse a container target that cannot serve a fresh rollout before the daemon books spend.
    require_container_target_capabilities(campaign)
    run.directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w+", dir=run.directory.parent, suffix=".json") as tmp:
        tmp.write(json.dumps(campaign))
        tmp.flush()
        _result(
            _resolve_launch()(
                run,
                daemon=arguments.daemon,
                mode="run",
                config=Path(tmp.name),
                tick_millis=getattr(arguments, "tick_millis", None),
            )
        )
    if not getattr(arguments, "detach", False):
        final_status = _attach(
            run,
            0,
            getattr(arguments, "headless", False),
            json_mode=json_mode,
            plain_mode=plain_mode,
        )
        if final_status is not None:
            return exit_code_for_status(final_status)
    return int(ExitCode.COMPLETED)


def execute_limits_command(
    arguments: argparse.Namespace,
    *,
    run: Optional[Run],
    run_id: Optional[UUID],
    target_url: Optional[str],
    auth_token_env: Optional[str],
) -> int:
    ctx = (
        open_run_client(
            run_id=run_id,
            directory=arguments.directory,
            url=target_url,
            auth_token_env=auth_token_env,
        )
        if target_url is not None
        else Client(run)  # type: ignore[arg-type]
    )
    cost_usd_max = getattr(arguments, "cost_usd_max", None)
    micros_arg = getattr(arguments, "micros", None)
    with ctx as client:
        if cost_usd_max is None and micros_arg is None:
            st = dict(client.status())
            _result(
                {
                    "run_id": st.get("run_id"),
                    "cap_micros": st.get("cap_micros"),
                    "spent_micros": st.get("spent_micros"),
                    "status": st.get("status"),
                }
            )
            return int(ExitCode.COMPLETED)
        try:
            new_micros = (
                int(micros_arg)
                if micros_arg is not None
                else Money.parse(str(cost_usd_max), field="cost_usd_max", allow_zero=False).usd_micros
            )
        except RequestRefusalError as refusal:
            raise PreflightError(str(refusal)) from refusal
        _result(
            client.command(
                Command.CAP,
                value=new_micros,
                op_id=getattr(arguments, "op_id", None) or uuid4(),
                expected_epoch=getattr(arguments, "expected_epoch", None),
            )
        )
    return int(ExitCode.COMPLETED)


def execute_messages_or_reply(
    operation: str,
    arguments: argparse.Namespace,
    *,
    run: Optional[Run],
    run_id: Optional[UUID],
    target_url: Optional[str],
    auth_token_env: Optional[str],
) -> int:
    if operation == "messages" and getattr(arguments, "text", None) is None:
        run_dir = arguments.directory or (run.directory if run is not None else None)
        items: list[dict[str, object]] = []
        if run_dir is not None and (run_dir / "messages.jsonl").is_file():
            for line in (run_dir / "messages.jsonl").read_text(encoding="utf-8").splitlines():
                if line.strip():
                    items.append(json.loads(line))
        _result({"run_id": str(run_id) if run_id else None, "items": items})
        return int(ExitCode.COMPLETED)

    text = getattr(arguments, "text", None) or getattr(arguments, "direction", None)
    if not isinstance(text, str) or not text.strip():
        raise PreflightError("Specify non-empty message text")
    ctx = (
        open_run_client(
            run_id=run_id,
            directory=arguments.directory,
            url=target_url,
            auth_token_env=auth_token_env,
        )
        if target_url is not None
        else Client(run)  # type: ignore[arg-type]
    )
    with ctx as client:
        _result(
            client.command(
                Command.STEER,
                value=text.strip(),
                op_id=getattr(arguments, "op_id", None) or uuid4(),
                expected_epoch=getattr(arguments, "expected_epoch", None),
            )
        )
    return int(ExitCode.COMPLETED)


def execute_operator_subcommand(arguments: argparse.Namespace, *, run: Run) -> int:
    sub = str(arguments.operator_action)
    with Client(run) as client:
        if sub == "send":
            name = arguments.command
            val = arguments.payload
            if name in client.status().get("optimizer_commands", {}):
                cmd, payload_val = Command.ALGO, {name: json.loads(val or "{}")}
            else:
                cmd = Command(name)
                payload_val = json.loads(val) if (val is not None and cmd != Command.STEER) else val
            _result(
                client.command(
                    cmd,
                    value=payload_val,
                    op_id=arguments.op_id or uuid4(),
                    expected_epoch=arguments.expected_epoch,
                    enqueue=True,
                )
            )
            return int(ExitCode.COMPLETED)

        cmd = Command(sub.replace("-", "_"))
        if cmd is Command.CONFIRM_PRICE:
            val_obj: object = {"effect_id": arguments.effect_id, "proof": arguments.proof}
        elif cmd is Command.RECONCILE:
            val_obj = {"proof": arguments.proof}
        elif cmd is Command.EDIT_RUNTIME:
            val_obj = {
                "expected_revision": arguments.expected_revision,
                "path": arguments.path,
                "content": arguments.content_file.read_text(encoding="utf-8"),
                "rationale": arguments.rationale,
            }
        else:
            val_obj = {"expected": arguments.expected_revision, "target": arguments.target_revision}
        _result(
            client.command(
                cmd,
                value=val_obj,  # type: ignore[arg-type]
                op_id=arguments.op_id or uuid4(),
                expected_epoch=arguments.expected_epoch,
            )
        )
    return int(ExitCode.COMPLETED)
