"""CLI adapter for the native results receipt."""

from __future__ import annotations

import argparse

import httpx

from ..client import Run
from ..logs import PreflightError, validate_daemon_url
from ..mcp_server.gateway import GatewayReader
from ..run_results import RESULTS_SCHEMA, result_receipt
from ..typed_errors import ErrorCode
from .campaign_admission import _read_campaign_config
from .follow import _result

# EX_TEMPFAIL: the JSON exit code the CLI already uses for an unavailable operation and a 503 result.
IN_DOUBT_EXIT = 75


def read_results(arguments: argparse.Namespace) -> int:
    if getattr(arguments, "gateway_url", None) is not None:
        if arguments.directory is not None or arguments.immutable_backup:
            raise PreflightError("Gateway results do not accept a local directory or immutable backup")
        base, headers = validate_daemon_url(arguments.gateway_url, auth_token_env=arguments.auth_token_env)
        request: dict[str, object] = {"run_id": str(arguments.run_id), "projection": RESULTS_SCHEMA}
        if arguments.attempts_after is not None:
            request["attempts_after"] = arguments.attempts_after
        receipt = GatewayReader(base, headers).call("run_result", request)
        _result(receipt)
        return 75 if "error" in receipt else 0
    if isinstance(arguments.run_id, str):
        raise PreflightError("A public run ID requires --gateway-url")
    run = Run.locate(arguments.run_id, arguments.directory)
    receipt, code = result_receipt(run.directory, run.run_id, daemon=arguments.daemon,
                                  immutable_backup=getattr(arguments, "immutable_backup", False),
                                  attempts_after=getattr(arguments, "attempts_after", None))
    _result(receipt)
    return code


def launch_gateway_run(arguments: argparse.Namespace, *, transport: httpx.BaseTransport | None = None) -> int:
    config = arguments.config or arguments.config_file
    if config is None or not (arguments.idempotency_key or arguments.dry_run):
        raise PreflightError("Gateway launch requires a request file and --idempotency-key")
    overrides = (
        "algorithm", "config_dir", "container", "directory", "run_id", "tick_millis",
        "cost_usd_max", "wall_seconds_max", "posture", "question_mode", "execution_mode",
        "random_seed", "seed",
    )
    if any(getattr(arguments, name, None) is not None for name in overrides):
        raise PreflightError("Set run parameters in the gateway request file")
    request = _read_campaign_config(config)
    if arguments.experimental:
        request["experimental"] = True
    if arguments.project is not None:
        request["project_id"] = str(arguments.project)
    base, headers = validate_daemon_url(arguments.gateway_url, auth_token_env=arguments.auth_token_env)
    receipt = GatewayReader(base, headers, transport=transport, allow_launch=True).launch(
        request, arguments.idempotency_key or None, dry_run=arguments.dry_run,
    )
    _result(receipt)
    return launch_exit_code(receipt)


def launch_exit_code(receipt: dict[str, object]) -> int:
    """0 on success, 75 when the outcome is unknown or retryable, 2 for a conflict or refusal."""
    error = receipt.get("error")
    if not isinstance(error, dict):
        return 0
    return IN_DOUBT_EXIT if error.get("code") == ErrorCode.IN_DOUBT or error.get("retryable") is True else 2


def read_gateway_status(arguments: argparse.Namespace, *, transport: httpx.BaseTransport | None = None) -> int:
    if (arguments.run_id is None or arguments.url is not None or arguments.directory is not None
            or arguments.offline or arguments.immutable_backup):
        raise PreflightError("Gateway status requires a run ID without local or daemon options")
    base, headers = validate_daemon_url(arguments.gateway_url, auth_token_env=arguments.auth_token_env)
    receipt = GatewayReader(base, headers, transport=transport).call("run_get", {"run_id": str(arguments.run_id)})
    _result(receipt)
    return 2 if "error" in receipt else 0
