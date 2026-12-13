"""Read and authorize headless campaign launch requests."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path
from typing import Optional

import tomllib

from .. import launcher
from ..client import (
    HillclimbError,
)
from ..config_toml import (
    OptimizerConfigError,
    compile_optimizer_toml_to_campaign,
    is_declarative_optimizer_toml,
    load_optimizer_toml,
)
from ..logs import (
    PreflightError,
)
from .interaction import InputRequired, can_prompt

__all__ = []


def _experimental_opt_in(
    arguments: argparse.Namespace, contents: Optional[Mapping]
) -> bool:
    """The user's explicit opt-in: `--experimental`, or `experimental = true` in an AR request."""
    if getattr(arguments, "experimental", False):
        return True
    if contents is None:
        return False
    from ..autoresearch.request import (
        is_autoresearch_config_mapping,
        requested_autoresearch_admission,
    )

    if is_autoresearch_config_mapping(contents):
        return requested_autoresearch_admission(contents)[1]
    # A daemon-format CampaignConfig carries the opt-in as its own top-level field.
    return contents.get("experimental") is True


def _admit_preloaded_launch(arguments: argparse.Namespace, preloaded: Mapping) -> None:
    from ..autoresearch.request import (
        is_autoresearch_config_mapping,
        requested_autoresearch_admission,
    )

    if is_autoresearch_config_mapping(preloaded):
        algorithm, _ = requested_autoresearch_admission(preloaded)
    else:
        algorithm = preloaded.get("algorithm_id")
    if isinstance(algorithm, str):
        launcher.require_shipped_algorithm(
            algorithm, experimental=_experimental_opt_in(arguments, preloaded)
        )


def _read_campaign_config(path: Path) -> dict:
    if not path.is_file():
        raise PreflightError(f"Campaign configuration file not found: {path}")
    try:
        return launcher.read_config(path)
    except (OSError, ValueError, tomllib.TOMLDecodeError, HillclimbError) as error:
        raise PreflightError(
            f"Invalid campaign configuration {path}: {error}"
        ) from error


def _select_start(arguments: argparse.Namespace) -> bool:
    algorithm = (
        launcher.canonical_algorithm(arguments.algorithm)
        if arguments.algorithm
        else None
    )
    config = arguments.config or arguments.config_file
    if algorithm is not None and config is None:
        # No request document can carry the opt-in, so only the flag admits it.
        launcher.require_shipped_algorithm(
            algorithm, experimental=_experimental_opt_in(arguments, None)
        )
    contents = None
    target = None
    if config is None:
        if not arguments.container and not can_prompt(arguments):
            raise InputRequired(
                arguments.operation,
                "request_required",
                "Pass --config PATH or --container ID.",
            )
        targets = launcher.containers(Path.cwd(), arguments.config_dir)
        if arguments.container:
            target = next(
                (item for item in targets if item.id == arguments.container), None
            )
            if target is None:
                raise PreflightError(f"Unknown container {arguments.container!r}")
        else:
            try:
                selection = launcher.pick_campaign(targets, algorithm)
            except HillclimbError as error:
                if "outside a terminal" in str(error):
                    raise PreflightError(str(error)) from error
                raise
            if selection is None:
                return False
            target, algorithm, contents = selection
    if target is not None:
        launcher.require_shipped_algorithm(
            target.algorithm, experimental=_experimental_opt_in(arguments, None)
        )
        if algorithm and target.algorithm != algorithm:
            raise PreflightError(
                f"Container algorithm is {target.algorithm!r}, expected {algorithm!r}"
            )
        if target.id == "craftax-rs-gepa" and target.entrypoint is not None:
            arguments.config_contents = launcher.craftax_manifest(target, arguments)
            arguments.algorithm = None
            arguments.seed = None
            return True
        if target.entrypoint is not None:
            launcher.start_benchmark(target, arguments)
            return False
        config = target.config
    if config is not None:
        if contents is None:
            contents = _read_campaign_config(config)
        from ..autoresearch.request import is_autoresearch_config_mapping

        if is_autoresearch_config_mapping(contents):
            arguments.config = config
            arguments.config_contents = contents
            arguments.algorithm = algorithm
            return True
        if is_declarative_optimizer_toml(contents):
            try:
                opt_cfg = load_optimizer_toml(config)
                if algorithm and opt_cfg.algorithm != algorithm:
                    raise PreflightError(
                        f"Campaign algorithm is {opt_cfg.algorithm!r}, expected {algorithm!r}"
                    )
                contents = compile_optimizer_toml_to_campaign(
                    opt_cfg, seed_override=arguments.seed
                )
            except OptimizerConfigError as error:
                raise PreflightError(str(error)) from error
            arguments.algorithm = None
            arguments.seed = None
            arguments.config = config
            arguments.config_contents = contents
            return True
        configured = contents.get("algorithm_id")
        if isinstance(configured, str):
            launcher.require_shipped_algorithm(
                configured, experimental=_experimental_opt_in(arguments, contents)
            )
        if (
            not isinstance(configured, str)
            or configured not in launcher.ALGORITHM_CHOICES
        ):
            expected = ", ".join(launcher.ALGORITHM_CHOICES)
            raise PreflightError(
                f"Unsupported campaign algorithm {configured!r}; expected one of {expected}"
            )
        configured = launcher.canonical_algorithm(configured)
        contents["algorithm_id"] = configured
        from ..proposer_guidance import normalize_campaign_proposer_guidance

        normalize_campaign_proposer_guidance(contents)
        if algorithm and configured != algorithm:
            raise PreflightError(
                f"Campaign algorithm is {configured!r}, expected {algorithm!r}"
            )
        if arguments.seed is not None:
            raise PreflightError("Set the seed in the campaign file")
        arguments.algorithm = None
    else:
        arguments.algorithm = algorithm
    arguments.config = config
    arguments.config_contents = contents
    return True
