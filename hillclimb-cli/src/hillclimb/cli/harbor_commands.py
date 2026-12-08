"""``hillclimb harbor`` — discover Harbor tasks and check their image/evaluator pins."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
from typing import Optional

from ..harbor_catalog import discover_harbor_tasks, inspect_harbor_task, resolve_harbor_identity
from ..target_identity import ImageResolver, TargetPinCode, TargetPinRefusal, TargetPins, parse_digest

__all__ = ["docker_image_resolver", "register_harbor"]


def docker_image_resolver(image_ref: str) -> str:
    """Resolve a local image reference to its content digest via ``docker image inspect``."""
    docker = shutil.which("docker")
    if docker is None:
        raise TargetPinRefusal(
            TargetPinCode.IMAGE_UNRESOLVED, "docker is not available to resolve the image digest"
        )
    proc = subprocess.run(
        [docker, "image", "inspect", "--format", "{{.Id}}", image_ref],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        raise TargetPinRefusal(
            TargetPinCode.IMAGE_UNRESOLVED, f"image {image_ref!r} is not present locally"
        )
    return parse_digest(proc.stdout.strip(), field="image digest")


def _list(args: argparse.Namespace) -> int:
    catalog = discover_harbor_tasks(args.root)
    if getattr(args, "json", False):
        print(json.dumps(catalog.to_dict(), allow_nan=False))
        return 0
    if not catalog.tasks:
        print(f"No Harbor tasks under {catalog.root}")
        return 0
    for task in catalog.tasks:
        prefix = f"{task.dataset}/" if task.dataset else ""
        evaluator = task.evaluator_digest[:19] if task.evaluator_digest else "none"
        print(f"{prefix}{task.task_id}  task={task.task_digest[:19]}  evaluator={evaluator}")
    return 0


def _inspect(args: argparse.Namespace, *, image_resolver: Optional[ImageResolver] = None) -> int:
    task = inspect_harbor_task(args.task)
    pins = TargetPins(image_digest=args.pin_image, evaluator_digest=args.pin_evaluator)
    image_ref: Optional[str] = args.image or task.image_ref
    resolver = image_resolver
    if resolver is None and pins.image_digest is not None and image_ref is not None:
        resolver = docker_image_resolver
    identity = resolve_harbor_identity(
        task, image_resolver=resolver, image_ref=image_ref, pins=pins
    )
    receipt = {"task": task.to_dict(), "identity": identity.to_receipt(pins)}
    if getattr(args, "json", False):
        print(json.dumps(receipt, allow_nan=False))
    else:
        print(f"{task.task_id}  evaluator={identity.evaluator_digest}  image={identity.image_digest or 'unresolved'}")
    return 0


def _execute(args: argparse.Namespace) -> int:
    return _list(args) if args.harbor_action == "list" else _inspect(args)


def register_harbor(
    commands: argparse._SubParsersAction, output: argparse.ArgumentParser
) -> None:
    harbor = commands.add_parser(
        "harbor", parents=[output], help="Discover Harbor tasks and check image/evaluator pins"
    )
    harbor.set_defaults(handler=_execute)
    actions = harbor.add_subparsers(dest="harbor_action", required=True)
    listing = actions.add_parser(
        "list", parents=[output], help="List Harbor tasks and datasets with their identities"
    )
    listing.add_argument("root", nargs="?", type=Path, default=Path("."), help="Task, dataset, or datasets root")
    inspect_cmd = actions.add_parser(
        "inspect", parents=[output], help="Resolve one task's identity and enforce pins"
    )
    inspect_cmd.add_argument("task", type=Path, help="Harbor task directory")
    inspect_cmd.add_argument("--image", help="Environment image reference (default: task.toml docker_image)")
    inspect_cmd.add_argument("--pin-image", metavar="SHA256_DIGEST", help="Refuse unless the image digest matches")
    inspect_cmd.add_argument(
        "--pin-evaluator", metavar="SHA256_DIGEST", help="Refuse unless the evaluator digest matches"
    )
