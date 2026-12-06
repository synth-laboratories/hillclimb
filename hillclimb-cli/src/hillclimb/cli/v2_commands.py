"""Declarative `RunRequest` v2 CLI execution, `--dry-run` planner, `limits`, `messages`, `reply`, and `operator`."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from typing import Optional
from uuid import UUID, uuid4

from ..autoresearch.plan_runner import run_plan_autoresearch
from ..client import Client, Command, Run, launch as _default_launch
from ..config_toml import compile_plan_to_daemon_campaign
from ..logs import ExitCode, PreflightError, exit_code_for_status, open_run_client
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
        raise PreflightError("Only live execution is supported. Set execution_mode='live' in the run request.")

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

    q_mode = getattr(arguments, "question_mode", None)
    if q_mode is not None:
        cur_com = out.communication or Communication()
        out = replace(out, communication=replace(cur_com, question_mode=QuestionMode(str(q_mode))))
    return out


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
        from ..launcher import AlgorithmNotShipped
        if isinstance(refusal.__cause__, AlgorithmNotShipped):
            raise refusal.__cause__
        raise PreflightError(f"{refusal.code}: {refusal}") from refusal

    if getattr(arguments, "dry_run", False):
        if json_mode or not sys.stdout.isatty():
            _result(plan.to_dict())
        else:
            print(f"ResolvedRunPlan ({plan.plan_digest_sha256[:19]}): {plan.rationale}")
            _result(plan.to_dict())
        return int(ExitCode.COMPLETED)

    run = Run.locate(run_id, getattr(arguments, "directory", None))
    if plan.engine_family == "autoresearch":
        receipt, _ = run_plan_autoresearch(
            plan,
            output_dir=arguments.directory or run.directory,
            run_id=str(run_id),
        )
        _result(receipt.to_dict())
        return exit_code_for_status({"status": receipt.status})

    import tempfile

    campaign = compile_plan_to_daemon_campaign(plan, run_id=run_id)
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
