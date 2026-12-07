"""Hillclimb CLI package entrypoint and backward-compatible re-exports."""

from __future__ import annotations

import json
import subprocess
import sys
import tomllib

from ..client import HillclimbError, LaunchRefusal, launch
from ..logs import PREFLIGHT_JSON_EXIT_CODES, ExitCode, PreflightCode, PreflightError
from .commands import (
    _control_value,
    _discover_single_run,
    _execute,
    _is_json,
    _is_plain,
    _new_run_id,
    _print_capabilities_human,
    _read_campaign_config,
    _read_intervention,
    _select_start,
)
from .follow import (
    COMPOSER_LIMIT,
    STATUS_INTERVAL,
    TERMINAL,
    VISUAL_INTERVAL,
    Composer,
    output_operation,
    _attach,
    _compose,
    _follow,
    _headless,
    _rails,
    _result,
    _terminal_input,
)
from .interaction import InputRequired
from .parser import _output_parent, _parser

from ..launcher import AlgorithmNotShipped
from ..subscription import SubscriptionError
from ..synth_auth import SynthAuthError

__all__ = ["main"]

_PREFLIGHT_NEXT_ACTIONS = {
    PreflightCode.RUN_ID_NOT_UUIDV7: "Pass a UUIDv7 run ID, or omit --run-id.",
    PreflightCode.SHOAL_ORIGIN_UNKNOWN: "Set shoal to 'production' or 'staging' in the native_craftax recipe.",
    PreflightCode.SHOAL_GRANT_MISSING: "Export a scoped Shoal grant for the selected deployment in SHOAL_API_KEY.",
}


def main() -> None:
    argv = sys.argv[1:]
    json_requested = "--json" in (argv[:argv.index("--")] if "--" in argv else argv)
    operation = "command"
    token = output_operation.set(None)
    try:
        arguments = _parser().parse_args()
        operation = arguments.operation
        if json_requested:
            output_operation.set(operation)
        code = getattr(arguments, "handler", _execute)(arguments)
        if code:
            raise SystemExit(code)
    except KeyboardInterrupt:
        raise SystemExit(130)
    except InputRequired as error:
        if json_requested:
            print(json.dumps({"schema_version": f"hillclimb.cli.{error.operation}.v1",
                              "error": {"code": error.code, "next_action": error.next_action}}))
        else:
            print(f"hillclimb: {error}", file=sys.stderr)
        raise SystemExit(2) from error
    except AlgorithmNotShipped as error:
        if json_requested:
            print(json.dumps({"schema_version": "hillclimb.cli.algorithm-refusal.v1",
                              "error": {"code": error.code, "algorithm": error.algorithm,
                                        "release": "0.2.1", "planned_release": error.planned_release,
                                        "next_action": "Use an optimizer listed by hillclimb algorithms --json."},
                              "exit_code": 2}), file=sys.stderr)
        else:
            print(f"hillclimb: {error}", file=sys.stderr)
        raise SystemExit(2) from error
    except LaunchRefusal as error:
        if json_requested:
            print(json.dumps({"schema_version": f"hillclimb.cli.{operation}.v1",
                              "error": {"code": error.code, "next_action": error.next_action},
                              "exit_code": error.exit_code}), file=sys.stderr)
        else:
            print(f"hillclimb: {error}", file=sys.stderr)
        raise SystemExit(error.exit_code) from error
    except SynthAuthError as error:
        if json_requested:
            print(json.dumps({"schema_version": f"hillclimb.cli.{operation}.v1",
                              "error": {"code": "sign_in_failed",
                                        "next_action": "Verify the sign-in endpoint and repeat login."},
                              "exit_code": 3}), file=sys.stderr)
        else:
            print(f"hillclimb: {error}", file=sys.stderr)
        raise SystemExit(3) from error
    except SubscriptionError as error:
        code = {"invalid_subscription_request": 2, "subscription_not_signed_in": 3,
                "subscription_quota_exhausted": 4, "subscription_turn_failed": 5}.get(error.code, 75)
        if json_requested:
            print(json.dumps({"schema_version": "hillclimb.subscription-turn.v1",
                              "error": {"code": error.code, "resets_at": error.resets_at,
                                        "next_action": "Check subscription status and retry the request."},
                              "exit_code": code}), file=sys.stderr)
        else:
            print(f"hillclimb: {error}", file=sys.stderr)
        raise SystemExit(code) from error
    except (PreflightError, ValueError, tomllib.TOMLDecodeError) as error:
        preflight = error.code if isinstance(error, PreflightError) else PreflightCode.INVALID_REQUEST
        code = PREFLIGHT_JSON_EXIT_CODES[preflight] if json_requested else int(ExitCode.PREFLIGHT_ERROR)
        if json_requested:
            print(json.dumps({"schema_version": f"hillclimb.cli.{operation}.v1",
                              "error": {"code": preflight.value, "cause": str(error),
                                        "next_action": _PREFLIGHT_NEXT_ACTIONS.get(
                                            preflight,
                                            f"Check hillclimb {operation} --help and the request file.")},
                              "exit_code": code}), file=sys.stderr)
        else:
            print(f"hillclimb: {error}", file=sys.stderr)
        raise SystemExit(code) from error
    except (HillclimbError, OSError, subprocess.SubprocessError) as error:
        code = 75 if json_requested else 1
        if json_requested:
            print(json.dumps({"schema_version": f"hillclimb.cli.{operation}.v1",
                              "error": {"code": "operation_unavailable",
                                        "next_action": "Check daemon and provider status before retrying."},
                              "exit_code": code}), file=sys.stderr)
        else:
            print(f"hillclimb: {error}", file=sys.stderr)
        raise SystemExit(code) from error
    finally:
        output_operation.reset(token)
