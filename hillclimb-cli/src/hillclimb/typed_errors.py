"""The typed error fields every surface shares: `code`, `message` and `next_action`.

The CLI JSON envelope, MCP tool errors, SDK exceptions and HTTP refusals all draw their
`next_action` from here, so one refusal reads the same wherever it surfaces.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .request.errors import RequestRefusalError

__all__ = [
    "RELEASE_REFUSAL_NEXT_ACTIONS",
    "ErrorCode",
    "TypedError",
    "live_execution_required",
    "release_refusal_fields",
    "request_refusal_next_action",
    "typed_error",
    "typed_error_fields",
]


class ErrorCode(StrEnum):
    """Codes whose meaning the 0.3.0 typed-error pass fixed; each value is wire-stable."""

    PROVIDER_CONFIG_INVALID = "provider_config_invalid"
    NOT_INSTALLED = "not_installed"
    SUBSCRIPTION_NOT_SIGNED_IN = "subscription_not_signed_in"
    PROVIDER_NOT_APPROVED = "provider_not_approved"
    MISSING_RUN_REQUEST = "missing_run_request"
    GLYPH_DEPENDENCY_MISSING = "glyph_dependency_missing"
    RUN_ALREADY_FINISHED = "run_already_finished"
    RUN_NOT_FOUND = "run_not_found"
    DAEMON_NOT_RUNNING = "daemon_not_running"
    PROPOSER_REQUIRED = "proposer_required"
    PROPOSER_SIGNATURE_INVALID = "proposer_signature_invalid"
    TARGET_CAPABILITY_MISSING = "target_capability_missing"
    AR_ATTACHMENT_REQUIRED = "ar_attachment_required"
    AR_DOCKER_UNAVAILABLE = "ar_docker_unavailable"
    AR_DOCKER_IMAGE_UNAVAILABLE = "ar_docker_image_unavailable"
    AR_PROPOSER_GRANT_MISSING = "ar_proposer_grant_missing"
    AR_RUN_DIRECTORY_EXISTS = "ar_run_directory_exists"
    AR_BASELINE_FAILED = "ar_baseline_failed"
    INVALID_REQUEST = "invalid_request"
    LIVE_EXECUTION_REQUIRED = "live_execution_required"
    OPERATION_UNAVAILABLE = "operation_unavailable"
    IN_DOUBT = "in_doubt"


_LIVE_EXECUTION_ERROR_TYPES: dict[type[Exception], type[Exception]] = {}


def live_execution_required(message: str, exc_type: type[Exception] = ValueError) -> Exception:
    """Return an ``exc_type`` instance tagged with ``code = 'live_execution_required'``."""
    sub = _LIVE_EXECUTION_ERROR_TYPES.get(exc_type)
    if sub is None:
        sub = type(
            f"LiveExecutionRequired{exc_type.__name__}",
            (exc_type,),
            {"code": ErrorCode.LIVE_EXECUTION_REQUIRED},
        )
        _LIVE_EXECUTION_ERROR_TYPES[exc_type] = sub
    err = sub(message)
    err.code = ErrorCode.LIVE_EXECUTION_REQUIRED  # type: ignore[attr-defined]
    return err


@dataclass(frozen=True, slots=True)
class TypedError:
    """The fields every surface renders for one failure."""

    code: str
    message: str
    next_action: str
    cause: str | None = None

    def to_dict(self) -> dict[str, str | None]:
        return {"code": self.code, "message": self.message, "next_action": self.next_action,
                "cause": self.cause}


RELEASE_REFUSAL_NEXT_ACTIONS = {
    "experimental_opt_in_required": "Pass --experimental (or experimental = true in the request) to opt in.",
    "algorithm_not_shipped": "Use an optimizer listed by hillclimb algorithms --json.",
    "topology_not_temper_backed": (
        "Use a Temper-backed topology: 'single' for AR-SINGLE or 'agy-inspired' for AR-SWARM."
    ),
    "temper_backend_mismatch": (
        "Reinstall the Hillclimb wheel: its Temper machine differs from the release pin "
        "(compare observed and pinned)."
    ),
    "temper_backend_required": (
        "Launch AR from a synth.run.request.v2 file: hillclimb run --config request.json "
        "--experimental --project P."
    ),
}


def release_refusal_fields(source: object) -> dict[str, object]:
    """The typed fields of a release refusal (exception attributes or a daemon JSON payload)."""
    get = source.get if isinstance(source, dict) else (lambda key: getattr(source, key, None))
    fields: dict[str, object] = {
        "code": get("code"),
        "algorithm": get("algorithm"),
        "release": get("release"),
        "planned_release": get("planned_release"),
    }
    for extra in ("topology", "observed", "pinned"):
        value = get(extra)
        if value is not None:
            fields[extra] = value
    fields["next_action"] = RELEASE_REFUSAL_NEXT_ACTIONS.get(
        str(fields["code"]), "Use an optimizer listed by hillclimb algorithms --json."
    )
    return fields


def request_refusal_next_action(error: RequestRefusalError, operation: str = "run") -> str:
    """The fix-it action for a `RequestRefusalError`, keyed on its code and violation codes."""
    if error.code in RELEASE_REFUSAL_NEXT_ACTIONS:
        return RELEASE_REFUSAL_NEXT_ACTIONS[error.code]
    codes = {error.code, *(item.code for item in error.violations)}
    if ErrorCode.PROVIDER_NOT_APPROVED in codes:
        from .provider_policy import APPROVED_FAMILY_KEYS

        return (
            f"Use only approved providers ({', '.join(APPROVED_FAMILY_KEYS)}) in the field named in "
            "violations; see hillclimb providers --json."
        )
    if ErrorCode.TARGET_CAPABILITY_MISSING in codes:
        return (
            "Choose a target with a live AR evaluator or use an optimizer that supports "
            "this target."
        )
    if ErrorCode.AR_RUN_DIRECTORY_EXISTS in codes:
        return "Use a fresh run ID and a directory that does not exist yet."
    if ErrorCode.AR_ATTACHMENT_REQUIRED in codes:
        return "Run the direct CLI in the foreground, or submit the Harbor task through hillclimb serve."
    if ErrorCode.AR_DOCKER_IMAGE_UNAVAILABLE in codes:
        return "Stage the exact Craftax task image in the active Docker context."
    if ErrorCode.AR_DOCKER_UNAVAILABLE in codes:
        return "Check the local Docker context and verify that docker info succeeds."
    if ErrorCode.AR_PROPOSER_GRANT_MISSING in codes:
        return "Provide a scoped grant for each configured worker model through the local environment."
    if ErrorCode.PROPOSER_REQUIRED in codes and error.field == "execution_override.model_pool":
        return "Pin an available Morph or Synth/Shoal model in execution_override.model_pool."
    if ErrorCode.PROPOSER_REQUIRED in codes:
        return "Supply an explicit proposer callable through the Hillclimb Python SDK."
    if ErrorCode.PROPOSER_SIGNATURE_INVALID in codes:
        return (
            "Define the proposer as propose(slot, incumbent, state, step) or "
            "propose(incumbent), then retry."
        )
    if any(code.startswith("proposer_guidance_") for code in codes):
        return (
            "Fix proposer_guidance (verify configured prompt levers, character limits, and "
            "absence of reserved placeholders <curr_param>/<side_info>), then retry."
        )
    return f"Fix the request field named in violations; see hillclimb {operation} --help."


def _cause(error: BaseException) -> str | None:
    return None if error.__cause__ is None else f"{type(error.__cause__).__name__}: {error.__cause__}"


def typed_error(error: BaseException) -> TypedError:
    """The typed fields of a Hillclimb failure, dispatched on its exception class.

    An error class without a typed code maps like the CLI envelope: a `ValueError` is
    `invalid_request`, anything else `operation_unavailable`.
    """
    from .client import DaemonExited, LaunchRefusal
    from .sdk.container_rollout_v2 import ContainerRolloutError
    from .sdk.eval_diagnostics import EvalDiagnosticsError
    from .launcher import ReleaseAlgorithmRefusal
    from .operator_glyph import OperatorError
    from .provider_policy import ProviderNotApproved
    from .request.errors import RequestRefusalError
    from .subscription import SubscriptionError

    cause = _cause(error)
    if isinstance(error, (ReleaseAlgorithmRefusal, RequestRefusalError, ProviderNotApproved,
                          LaunchRefusal)):
        return TypedError(error.code, str(error), error.next_action, cause)
    if isinstance(error, DaemonExited):
        if error.code.startswith("proposer_guidance_"):
            action = (
                "Fix proposer_guidance (verify configured prompt levers, character limits, and "
                "absence of reserved placeholders <curr_param>/<side_info>), then retry."
            )
        elif error.refusal is not None and error.code != "campaign_config_invalid":
            action = str(release_refusal_fields(error.refusal)["next_action"])
        elif error.code == "campaign_config_invalid":
            action = "Fix the campaign field named in cause, then retry."
        else:
            action = f"Read the daemon log at {error.log_path}."
        return TypedError(error.code, str(error), action, error.cause or cause)
    if isinstance(error, (ContainerRolloutError, EvalDiagnosticsError)):
        return TypedError(str(error.code), str(error),
                          "Read message for the failing target or case, fix it, then retry.", cause)
    if isinstance(error, SubscriptionError):
        return TypedError(error.code, error.message, error.next_action, error.detail or cause)
    if isinstance(error, OperatorError):
        return TypedError(error.code, str(error), error.next_action
                          or "Review the request fields and the operator error message.", cause)
    if getattr(error, "code", None) == ErrorCode.LIVE_EXECUTION_REQUIRED:
        return TypedError(
            ErrorCode.LIVE_EXECUTION_REQUIRED,
            str(error),
            "Set execution_mode='live' and remove loopback or synthetic settings before retrying.",
            cause,
        )
    if isinstance(error, ValueError):
        return TypedError(ErrorCode.INVALID_REQUEST, str(error),
                          "Check the arguments against the command's or tool's input schema.", cause)
    return TypedError(ErrorCode.OPERATION_UNAVAILABLE, str(error),
                      "Check daemon and provider status before retrying.", cause)


def typed_error_fields(error: BaseException) -> dict[str, object]:
    """`typed_error` as a JSON object, plus a refusal's own typed extras."""
    from .launcher import ReleaseAlgorithmRefusal
    from .request.errors import RequestRefusalError

    fields: dict[str, object] = dict(typed_error(error).to_dict())
    if isinstance(error, ReleaseAlgorithmRefusal):
        fields.update(release_refusal_fields(error))
    elif isinstance(error, RequestRefusalError):
        fields["violations"] = [item.to_dict() for item in error.violations]
        if error.field is not None:
            fields["field"] = error.field
    return fields
