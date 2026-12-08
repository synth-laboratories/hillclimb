"""`agy usage`: the Antigravity CLI's sign-in and Gemini quota, as a closed set of states.

Only agy's own signed-out reply ("Please sign in ...") means not signed in. Every other
failure to read the status is `subscription_status_unavailable` with a typed cause, so a
signed-in user is never told to sign in again.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

__all__ = [
    "AGY_USAGE_TIMEOUT_SECONDS",
    "AgyState",
    "AgyStatus",
    "AgyStatusCause",
    "Readiness",
    "SignIn",
    "agy_path",
    "read_agy_status",
]

AGY_USAGE_TIMEOUT_SECONDS = 15
_SIGNED_OUT = re.compile(r"\bsign[ -]?in\b", re.IGNORECASE)
_DETAIL_CHARS = 240


class AgyState(StrEnum):
    NOT_INSTALLED = "not_installed"
    SIGNED_IN = "signed_in"
    SUBSCRIPTION_NOT_SIGNED_IN = "subscription_not_signed_in"
    PROVIDER_QUOTA_EXHAUSTED = "provider_quota_exhausted"
    SUBSCRIPTION_STATUS_UNAVAILABLE = "subscription_status_unavailable"


class AgyStatusCause(StrEnum):
    """Why `agy usage` could not say whether the subscription is usable."""

    TIMEOUT = "timeout"
    OS_ERROR = "os_error"
    NONZERO_EXIT = "nonzero_exit"
    UNPARSEABLE_USAGE = "unparseable_usage"


class SignIn(StrEnum):
    SIGNED_IN = "signed_in"
    SIGNED_OUT = "signed_out"
    UNKNOWN = "unknown"

    def to_wire(self) -> bool | None:
        return {SignIn.SIGNED_IN: True, SignIn.SIGNED_OUT: False}.get(self)


class Readiness(StrEnum):
    READY = "ready"
    NOT_READY = "not_ready"
    UNKNOWN = "unknown"

    def to_wire(self) -> bool | None:
        return {Readiness.READY: True, Readiness.NOT_READY: False}.get(self)


_SIGN_IN_READINESS: dict[AgyState, tuple[SignIn, Readiness]] = {
    AgyState.NOT_INSTALLED: (SignIn.SIGNED_OUT, Readiness.NOT_READY),
    AgyState.SIGNED_IN: (SignIn.SIGNED_IN, Readiness.READY),
    AgyState.SUBSCRIPTION_NOT_SIGNED_IN: (SignIn.SIGNED_OUT, Readiness.NOT_READY),
    AgyState.PROVIDER_QUOTA_EXHAUSTED: (SignIn.SIGNED_IN, Readiness.NOT_READY),
}


@dataclass(frozen=True, slots=True)
class AgyStatus:
    """One `agy usage` reading; `cause`/`detail` are set only for an unavailable status."""

    state: AgyState
    sign_in: SignIn
    readiness: Readiness
    cause: AgyStatusCause | None = None
    detail: str | None = None
    quota_remaining: float | None = None
    quota_resets_at: int | None = None

    @classmethod
    def of(cls, state: AgyState, *, remaining: float | None = None,
           resets_at: int | None = None) -> AgyStatus:
        sign_in, readiness = _SIGN_IN_READINESS[state]
        return cls(state, sign_in, readiness, quota_remaining=remaining, quota_resets_at=resets_at)

    @classmethod
    def unavailable(cls, cause: AgyStatusCause, detail: str, *, sign_in: SignIn = SignIn.UNKNOWN) -> AgyStatus:
        return cls(AgyState.SUBSCRIPTION_STATUS_UNAVAILABLE, sign_in, Readiness.UNKNOWN,
                   cause=cause, detail=f"{cause}: {detail}"[:_DETAIL_CHARS])


def agy_path(env: dict[str, str]) -> str | None:
    return shutil.which("agy", path=env.get("PATH"))


def read_agy_status(env: dict[str, str]) -> AgyStatus:
    """Installed, signed in (`agy usage` succeeds) and the tightest Gemini quota window."""
    binary = agy_path(env)
    if binary is None:
        return AgyStatus.of(AgyState.NOT_INSTALLED)
    try:
        result = subprocess.run(
            [binary, "usage"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, timeout=AGY_USAGE_TIMEOUT_SECONDS, env=env, check=False,
        )
    except FileNotFoundError:
        return AgyStatus.of(AgyState.NOT_INSTALLED)
    except subprocess.TimeoutExpired:
        return AgyStatus.unavailable(
            AgyStatusCause.TIMEOUT, f"agy usage did not answer within {AGY_USAGE_TIMEOUT_SECONDS} s"
        )
    except (OSError, subprocess.SubprocessError) as error:
        return AgyStatus.unavailable(AgyStatusCause.OS_ERROR, f"{type(error).__name__}: {error}")
    stderr = result.stderr.decode(errors="replace").strip()
    if result.returncode != 0:
        if _SIGNED_OUT.search(stderr):
            return AgyStatus.of(AgyState.SUBSCRIPTION_NOT_SIGNED_IN)
        return AgyStatus.unavailable(
            AgyStatusCause.NONZERO_EXIT, f"agy usage exited {result.returncode}: {stderr or '(no stderr)'}"
        )
    windows = _gemini_windows(result.stdout.decode(errors="replace"))
    if not windows:
        return AgyStatus.unavailable(
            AgyStatusCause.UNPARSEABLE_USAGE, "agy usage printed no 'Gemini Models' quota row",
            sign_in=SignIn.SIGNED_IN,
        )
    remaining, resets_at = min(windows, key=lambda window: window[0])
    if remaining <= 0:
        return AgyStatus.of(AgyState.PROVIDER_QUOTA_EXHAUSTED, remaining=remaining, resets_at=resets_at)
    return AgyStatus.of(AgyState.SIGNED_IN, remaining=remaining, resets_at=resets_at)


def _gemini_windows(text: str) -> list[tuple[float, int | None]]:
    windows: list[tuple[float, int | None]] = []
    for line in text.splitlines():
        cells = [cell.strip() for cell in line.split("\t")]
        if len(cells) < 3 or cells[0] != "Gemini Models" or not cells[2].endswith("%"):
            continue
        try:
            remaining = float(cells[2].removesuffix("%"))
        except ValueError:
            continue
        resets_at = None
        if len(cells) > 3:
            try:
                resets_at = int(datetime.fromisoformat(cells[3]).timestamp())
            except ValueError:
                resets_at = None  # SP11 (deferred): an unparsed reset reads as not reported.
        windows.append((remaining, resets_at))
    return windows
