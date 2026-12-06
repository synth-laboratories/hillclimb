"""CLI adapter for the native results receipt."""

from __future__ import annotations

import argparse

from ..client import Run
from ..run_results import result_receipt
from .follow import _result


def read_results(arguments: argparse.Namespace) -> int:
    run = Run.locate(arguments.run_id, arguments.directory)
    receipt, code = result_receipt(run.directory, run.run_id, daemon=arguments.daemon,
                                  immutable_backup=getattr(arguments, "immutable_backup", False))
    _result(receipt)
    return code
