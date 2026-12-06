"""Authentication commands for interactive and scripted clients."""

from __future__ import annotations

import argparse
import sys

from ..logs import ExitCode
from .follow import _result
from .interaction import InputRequired, can_prompt


def read_key(arguments: argparse.Namespace) -> str | None:
    if arguments.api_key_file is not None:
        with arguments.api_key_file.open(encoding="utf-8") as stream:
            key = stream.read(8193)
    elif arguments.api_key:
        key = sys.stdin.readline(8193)
    else:
        return None
    value = key.strip()
    if len(key) > 8192 or not value or any(char.isspace() for char in value):
        raise InputRequired(arguments.operation, "api_key_invalid", "Supply one API key on stdin or via --api-key-file.")
    return value


def execute_auth(arguments: argparse.Namespace, operation: str, json_mode: bool) -> int:
    from .. import synth_auth

    action = arguments.auth_action if operation == "auth" else ("status" if operation == "whoami" else operation)
    if action == "login":
        device = bool(arguments.device)
        key = read_key(arguments)
        interactive = can_prompt(arguments)
        if not interactive and not device and key is None:
            raise InputRequired(operation, "login_method_required", "Pass --device or --api-key.")
        res = synth_auth.login_synth(
            api_base=getattr(arguments, "api_base", None),
            oauth_base=getattr(arguments, "oauth_base", None),
            device=device,
            api_key=key,
            label=getattr(arguments, "label", None),
            ttl_days=int(getattr(arguments, "ttl_days", 90) or 90),
            open_browser=interactive and not bool(getattr(arguments, "no_browser", False)),
            notify=lambda msg: print(msg, file=sys.stderr),
        )
        payload = {
            "api_base": res.api_base,
            "credential_path": str(res.credential_path),
            "checked_out_key": res.checked_out_key,
            "key_id": res.key_id,
            "org_id": res.org_id,
            "user_id": res.user_id,
            "verified_shoal": res.verified_shoal,
            "warning": res.warning,
        }
        if json_mode:
            _result(payload)
        else:
            print(f"Signed in to Synth ({res.api_base})")
            print(f"Credential saved: {res.credential_path} (0600)")
            if res.checked_out_key and res.key_id:
                print(f"Checked out Hillclimb API key: {res.key_id}")
            if res.verified_shoal:
                print("Verified: synth/inkling-2-mini ready")
            if res.warning:
                print(f"Warning: {res.warning}", file=sys.stderr)
        return int(ExitCode.COMPLETED)

    if action == "logout":
        removed = synth_auth.logout_synth()
        if json_mode:
            _result({"removed": [str(p) for p in removed]})
        else:
            print(
                "Removed: " + ", ".join(str(p) for p in removed)
                if removed
                else "No local Synth credentials found."
            )
        return int(ExitCode.COMPLETED)

    status = synth_auth.synth_auth_status(
        api_base=getattr(arguments, "api_base", None),
        check=bool(getattr(arguments, "check", False)) or operation == "whoami",
    )
    failure = None
    code = 0
    if arguments.check:
        if not status.configured or status.identity_check == "unauthorized":
            code = 3
            failure = {"code": "not_signed_in", "next_action": "Run hillclimb login --device."}
        elif status.identity_check != "verified":
            code = 75
            failure = {"code": "identity_unavailable", "next_action": "Check the API endpoint and retry whoami."}
    if json_mode:
        _result(
            {
                "configured": status.configured,
                "identity_check": status.identity_check,
                **({"error": failure} if failure else {}),
                "source": status.source,
                "shoal_verified": status.shoal_verified,
                "org_id": status.org_id,
                "user_id": status.user_id,
                "credential_id": status.credential_id,
                "detail": status.detail,
            }
        )
    elif not status.configured:
        print(status.detail or "Not signed in to Synth.")
        return 3
    else:
        parts = [f"Synth: {status.source}"]
        if status.org_id:
            parts.append(f"org={status.org_id}")
        if status.user_id:
            parts.append(f"user={status.user_id}")
        if status.shoal_verified:
            parts.append("synth/inkling-2-mini=verified")
        print("  ".join(parts))
    return code
