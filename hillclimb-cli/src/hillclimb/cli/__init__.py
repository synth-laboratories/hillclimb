"""Hillclimb CLI package entrypoint and backward-compatible re-exports."""

from __future__ import annotations

import json
import subprocess
import sys
import tomllib

from ..client import DaemonExited, HillclimbError, LaunchRefusal, launch
from ..logs import PREFLIGHT_JSON_EXIT_CODES, ExitCode, PreflightCode, PreflightError
from ..operator_glyph import OperatorError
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

from ..launcher import ReleaseAlgorithmRefusal
from ..request.errors import RequestRefusalError
from ..provider_policy import ProviderNotApproved
from ..subscription import SubscriptionError
from ..synth_auth import SynthAuthError
from ..typed_errors import RELEASE_REFUSAL_NEXT_ACTIONS as _RELEASE_REFUSAL_NEXT_ACTIONS, release_refusal_fields, request_refusal_next_action, typed_error

__all__ = ["main"]

_PREFLIGHT_NEXT_ACTIONS = {
    PreflightCode.RUN_ID_NOT_UUIDV7: "Pass a UUIDv7 run ID, or omit --run-id.",
    PreflightCode.SHOAL_ORIGIN_UNKNOWN: "Set shoal to 'production' or 'staging' in the native_craftax recipe.",
    PreflightCode.SHOAL_GRANT_MISSING: "Export a scoped Shoal grant for the selected deployment in SHOAL_API_KEY.",
    PreflightCode.CRAFTAX_DOCKER_UNAVAILABLE: (
        "Start or select the active Docker context and verify `docker info` succeeds, then retry --dry-run."
    ),
    PreflightCode.CRAFTAX_IMAGE_UNAVAILABLE: (
        "Load or build the exact pinned Craftax compiler image in the active Docker context, "
        "or install a Hillclimb wheel pinned to the local image, then retry --dry-run."
    ),
    PreflightCode.CRAFTAX_IMAGE_DIGEST_MISMATCH: (
        "Stage the exact pinned Craftax compiler image digest in the active Docker context and retry --dry-run."
    ),
}


_release_refusal_fields = release_refusal_fields


def _printable(error: BaseException) -> str:
    return "".join(char if char.isprintable() else "\ufffd" for char in str(error))


def main() -> None:
    argv = sys.argv[1:]
    options = argv[:argv.index("--")] if "--" in argv else argv
    json_requested = "--json" in options
    operation = "usage-error"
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
        if operation not in {"project", "feed", "dashboard", "wiki"}:
            raise SystemExit(130) from None
        if json_requested:
            print(json.dumps({
                "schema_version": f"hillclimb.cli.{operation}.v1",
                "error": {"code": "operator_cancelled", "message": "Operator command cancelled."},
                "exit_code": 6,
            }), file=sys.stderr)
        else:
            print("hillclimb: Operator command cancelled.", file=sys.stderr)
        raise SystemExit(6) from None
    except OperatorError as error:
        if json_requested:
            print(json.dumps({
                "schema_version": f"hillclimb.cli.{operation}.v1",
                "error": {"code": error.code, "message": str(error),
                          **({"next_action": error.next_action} if error.next_action else {})},
                "exit_code": error.exit_code,
            }), file=sys.stderr)
        else:
            message = "".join(char if char.isprintable() else "�" for char in str(error))
            print(f"hillclimb: {message}", file=sys.stderr)
            if error.next_action:
                print(f"hillclimb: next: {error.next_action}", file=sys.stderr)
        raise SystemExit(error.exit_code) from error
    except InputRequired as error:
        if json_requested:
            print(json.dumps({"schema_version": f"hillclimb.cli.{error.operation}.v1",
                              "error": {"code": error.code, "next_action": error.next_action}}))
        else:
            print(f"hillclimb: {error}", file=sys.stderr)
        raise SystemExit(2) from error
    except ReleaseAlgorithmRefusal as error:
        if json_requested:
            print(json.dumps({"schema_version": "hillclimb.cli.algorithm-refusal.v1",
                              "error": {**_release_refusal_fields(error), "message": _printable(error)},
                              "exit_code": 2}), file=sys.stderr)
        else:
            print(f"hillclimb: {error}", file=sys.stderr)
        raise SystemExit(2) from error
    except DaemonExited as error:
        if json_requested:
            if error.refusal is not None and error.code != "campaign_config_invalid":
                body: dict[str, object] = _release_refusal_fields(error.refusal)
            else:
                body = {"code": error.code,
                        "next_action": "Fix the campaign field named in cause, then retry."
                        if error.code == "campaign_config_invalid"
                        else "Read the daemon log named in log_path."}
            print(json.dumps({"schema_version": f"hillclimb.cli.{operation}.v1",
                              "error": {**body, "message": _printable(error), "cause": error.cause,
                                        "exit_status": error.exit_status, "log_path": str(error.log_path)},
                              "exit_code": error.exit_code}), file=sys.stderr)
        else:
            print(f"hillclimb: {error}", file=sys.stderr)
        raise SystemExit(error.exit_code) from error
    except LaunchRefusal as error:
        if json_requested:
            print(json.dumps({"schema_version": f"hillclimb.cli.{operation}.v1",
                              "error": {"code": error.code, "message": _printable(error),
                                        "next_action": error.next_action},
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
        code = error.exit_code
        if json_requested:
            print(json.dumps({"schema_version": "hillclimb.subscription-turn.v1",
                              "error": {**typed_error(error).to_dict(), "message": _printable(error.message),
                                        "provider": error.provider, "resets_at": error.resets_at},
                              "exit_code": code}), file=sys.stderr)
        else:
            print(f"hillclimb: {_printable(error.message)}\nhillclimb: next: {error.next_action}",
                  file=sys.stderr)
        raise SystemExit(code) from error
    except ProviderNotApproved as error:
        code = 2 if json_requested else int(ExitCode.PREFLIGHT_ERROR)
        if json_requested:
            print(json.dumps({"schema_version": f"hillclimb.cli.{operation}.v1",
                              "error": {**typed_error(error).to_dict(), "message": _printable(error),
                                        "provider": error.provider, "allowed": list(error.allowed)},
                              "exit_code": code}), file=sys.stderr)
        else:
            print(f"hillclimb: {_printable(error)}\nhillclimb: next: {error.next_action}", file=sys.stderr)
        raise SystemExit(code) from error
    except RequestRefusalError as error:
        code = 2 if json_requested else int(ExitCode.PREFLIGHT_ERROR)
        if json_requested:
            refusal: dict[str, object] = {
                "code": error.code,
                "message": _printable(error),
                "violations": [item.to_dict() for item in error.violations],
                "next_action": request_refusal_next_action(error, operation),
            }
            if error.field is not None:
                refusal["field"] = error.field
            print(json.dumps({"schema_version": f"hillclimb.cli.{operation}.v1",
                              "error": refusal, "exit_code": code}), file=sys.stderr)
        else:
            print(f"hillclimb: {error.code}: {error}", file=sys.stderr)
        raise SystemExit(code) from error
    except (PreflightError, ValueError, tomllib.TOMLDecodeError) as error:
        preflight = error.code if isinstance(error, PreflightError) else PreflightCode.INVALID_REQUEST
        code = PREFLIGHT_JSON_EXIT_CODES[preflight] if json_requested else int(ExitCode.PREFLIGHT_ERROR)
        next_action = _PREFLIGHT_NEXT_ACTIONS.get(
            preflight,
            f"Check hillclimb {operation} --help and the request file.",
        )
        if json_requested:
            body = {
                "code": preflight.value,
                "message": _printable(error),
                "cause": _printable(error),
                "next_action": next_action,
            }
            if isinstance(error, PreflightError) and error.details:
                body.update(error.details)
            print(json.dumps({"schema_version": f"hillclimb.cli.{operation}.v1",
                              "error": body,
                              "exit_code": code}), file=sys.stderr)
        else:
            print(f"hillclimb: {_printable(error)}", file=sys.stderr)
            if preflight in _PREFLIGHT_NEXT_ACTIONS:
                print(f"hillclimb: next: {next_action}", file=sys.stderr)
        raise SystemExit(code) from error
    except (HillclimbError, OSError, subprocess.SubprocessError) as error:
        code = 75 if json_requested else 1
        if json_requested:
            print(json.dumps({"schema_version": f"hillclimb.cli.{operation}.v1",
                              "error": {"code": "operation_unavailable", "message": _printable(error),
                                        "next_action": "Check daemon and provider status before retrying."},
                              "exit_code": code}), file=sys.stderr)
        else:
            print(f"hillclimb: {error}", file=sys.stderr)
        raise SystemExit(code) from error
    finally:
        output_operation.reset(token)
