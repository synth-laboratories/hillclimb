"""Interactive input policy and machine-readable missing-input errors."""

from __future__ import annotations

import argparse
import sys

from ..logs import PreflightError


class InputRequired(PreflightError):
    def __init__(self, operation: str, code: str, next_action: str) -> None:
        super().__init__(f"{code}: {next_action}")
        self.operation = operation
        self.code = code
        self.next_action = next_action


def can_prompt(arguments: argparse.Namespace) -> bool:
    return not (_is_plain(arguments) or _is_json(arguments) or getattr(arguments, "headless", False))


def _is_plain(arguments: argparse.Namespace) -> bool:
    return (bool(getattr(arguments, "plain", False) or getattr(arguments, "non_interactive", False))
            or not sys.stdin.isatty() or not sys.stdout.isatty())


def _is_json(arguments: argparse.Namespace) -> bool:
    return bool(getattr(arguments, "json", False))
