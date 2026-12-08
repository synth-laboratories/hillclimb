"""Harbor task discovery with exact task, environment, and evaluator identities.

A Harbor task is a directory holding ``instruction.md`` and an isolated verifier at
``tests/test.sh`` (optionally ``task.toml``, ``environment/``, ``VERIFIER_MANIFEST.json``). A
dataset is a directory whose immediate children are tasks. Discovery is read-only and
deterministic: digests depend only on file paths and bytes.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
import hashlib
from pathlib import Path
import tomllib
from typing import Optional
import uuid

from .client import LaunchRefusal
from .target_identity import (
    ImageResolver,
    ResolvedTargetIdentity,
    TargetIdentityKind,
    TargetPins,
    digest_from_image_ref,
    enforce_pins,
)

__all__ = [
    "CATALOG_SCHEMA_VERSION",
    "HarborCatalog",
    "HarborDiscoveryCode",
    "HarborDiscoveryError",
    "HarborTaskIdentity",
    "discover_harbor_tasks",
    "inspect_harbor_task",
    "is_harbor_task",
    "mint_harbor_trial_id",
    "resolve_harbor_identity",
    "resolve_harbor_runtime_identity",
]

CATALOG_SCHEMA_VERSION = "hillclimb.harbor-catalog.v1"
_VERIFIER = Path("tests") / "test.sh"
_SKIP_DIRS = frozenset({".git", "__pycache__", ".venv", "node_modules", "jobs", "logs", "target"})


class HarborDiscoveryCode(str, Enum):
    ROOT_MISSING = "harbor_root_missing"
    NOT_A_TASK = "harbor_task_invalid"
    TASK_TOML_INVALID = "harbor_task_toml_invalid"


class HarborDiscoveryError(LaunchRefusal):
    """Typed refusal for an unreadable Harbor root or malformed task."""

    def __init__(self, code: HarborDiscoveryCode, message: str) -> None:
        super().__init__(code.value, message, 2)
        self.discovery_code = code
        self.message = message


def is_harbor_task(path: Path) -> bool:
    return (path / "instruction.md").is_file() and (path / _VERIFIER).is_file()


def _iter_files(root: Path) -> Iterable[Path]:
    for entry in sorted(root.rglob("*")):
        rel = entry.relative_to(root)
        if any(part in _SKIP_DIRS for part in rel.parts):
            continue
        if entry.is_file() and not entry.is_symlink():
            yield entry


def _tree_digest(root: Path, paths: Iterable[Path]) -> str:
    """Digest of ``(relative path, sha256(bytes))`` pairs in sorted path order."""
    hasher = hashlib.sha256()
    for path in sorted(paths, key=lambda item: item.relative_to(root).as_posix()):
        rel = path.relative_to(root).as_posix().encode("utf-8")
        hasher.update(len(rel).to_bytes(8, "big"))
        hasher.update(rel)
        hasher.update(hashlib.sha256(path.read_bytes()).digest())
    return "sha256:" + hasher.hexdigest()


@dataclass(frozen=True, slots=True)
class HarborTaskIdentity:
    """Discovered Harbor task with content digests for its task, environment, and evaluator."""

    task_id: str
    name: str
    dataset: Optional[str]
    path: Path
    task_digest: str
    environment_digest: Optional[str]
    evaluator_digest: Optional[str]
    image_ref: Optional[str]
    verifier_mode: Optional[str]

    def to_dict(self) -> dict[str, object]:
        return {
            "task_id": self.task_id,
            "name": self.name,
            "dataset": self.dataset,
            "path": str(self.path),
            "task_digest": self.task_digest,
            "environment_digest": self.environment_digest,
            "evaluator_digest": self.evaluator_digest,
            "image_ref": self.image_ref,
            "verifier_mode": self.verifier_mode,
        }


@dataclass(frozen=True, slots=True)
class HarborCatalog:
    root: Path
    tasks: tuple[HarborTaskIdentity, ...]

    @property
    def datasets(self) -> tuple[str, ...]:
        return tuple(sorted({task.dataset for task in self.tasks if task.dataset is not None}))

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": CATALOG_SCHEMA_VERSION,
            "root": str(self.root),
            "datasets": list(self.datasets),
            "tasks": [task.to_dict() for task in self.tasks],
        }


def _read_task_toml(task_dir: Path) -> dict[str, object]:
    path = task_dir / "task.toml"
    if not path.is_file():
        return {}
    try:
        with path.open("rb") as stream:
            return tomllib.load(stream)
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise HarborDiscoveryError(
            HarborDiscoveryCode.TASK_TOML_INVALID, f"{path} is not valid TOML: {error}"
        ) from error


def _section(doc: dict[str, object], key: str) -> dict[str, object]:
    value = doc.get(key)
    return value if isinstance(value, dict) else {}


def inspect_harbor_task(
    task_dir: Path, *, dataset: Optional[str] = None, require_layout: bool = True
) -> HarborTaskIdentity:
    """Compute the identity of one Harbor task directory.

    ``require_layout=False`` admits workspaces whose verifier is supplied by the sandbox image;
    their ``evaluator_digest`` is ``None`` (so an evaluator pin refuses as unresolved).
    """
    task_dir = task_dir.expanduser().resolve()
    if not task_dir.is_dir() or (require_layout and not is_harbor_task(task_dir)):
        raise HarborDiscoveryError(
            HarborDiscoveryCode.NOT_A_TASK,
            f"{task_dir} is not a Harbor task (needs instruction.md and tests/test.sh)",
        )
    doc = _read_task_toml(task_dir)
    metadata = _section(doc, "metadata")
    environment = _section(doc, "environment")
    verifier = _section(doc, "verifier")
    files = tuple(_iter_files(task_dir))
    env_dir = task_dir / "environment"
    env_files = tuple(path for path in files if path.is_relative_to(env_dir))
    evaluator_files = tuple(
        path
        for path in files
        if path.is_relative_to(task_dir / "tests")
        or (path.name == "VERIFIER_MANIFEST.json" and path.parent == task_dir)
    )
    raw_id = metadata.get("id")
    raw_name = metadata.get("name")
    raw_image = environment.get("docker_image")
    raw_mode = verifier.get("environment_mode")
    return HarborTaskIdentity(
        task_id=raw_id if isinstance(raw_id, str) and raw_id.strip() else task_dir.name,
        name=raw_name if isinstance(raw_name, str) and raw_name.strip() else task_dir.name,
        dataset=dataset,
        path=task_dir,
        task_digest=_tree_digest(task_dir, files),
        environment_digest=_tree_digest(task_dir, env_files) if env_files else None,
        evaluator_digest=_tree_digest(task_dir, evaluator_files) if evaluator_files else None,
        image_ref=raw_image if isinstance(raw_image, str) and raw_image.strip() else None,
        verifier_mode=raw_mode if isinstance(raw_mode, str) else None,
    )


def discover_harbor_tasks(root: Path) -> HarborCatalog:
    """Discover tasks at ``root``: a task itself, a dataset of tasks, or a directory of datasets."""
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise HarborDiscoveryError(
            HarborDiscoveryCode.ROOT_MISSING, f"Harbor root {root} is not a directory"
        )
    if is_harbor_task(root):
        return HarborCatalog(root=root, tasks=(inspect_harbor_task(root),))
    tasks: list[HarborTaskIdentity] = []
    for child in sorted(p for p in root.iterdir() if p.is_dir() and p.name not in _SKIP_DIRS):
        if is_harbor_task(child):
            tasks.append(inspect_harbor_task(child, dataset=root.name))
            continue
        for grandchild in sorted(p for p in child.iterdir() if p.is_dir()):
            if is_harbor_task(grandchild):
                tasks.append(inspect_harbor_task(grandchild, dataset=child.name))
    return HarborCatalog(root=root, tasks=tuple(tasks))


def resolve_harbor_identity(
    task: HarborTaskIdentity,
    *,
    image_resolver: Optional[ImageResolver] = None,
    image_ref: Optional[str] = None,
    pins: Optional[TargetPins] = None,
) -> ResolvedTargetIdentity:
    """Resolve a Harbor task's image and evaluator digests and enforce ``pins``.

    ``image_ref`` overrides the task's declared ``environment.docker_image``. Without a resolver
    a digest-qualified reference (``repo@sha256:<hex>``) supplies its own digest; otherwise the
    image digest stays unresolved, which refuses only if it is pinned.
    """
    ref = image_ref or task.image_ref
    if image_resolver is not None and ref is not None:
        digest: Optional[str] = image_resolver(ref)
    else:
        digest = digest_from_image_ref(ref)
    identity = ResolvedTargetIdentity(
        kind=TargetIdentityKind.HARBOR,
        task_id=task.task_id,
        image_ref=ref,
        image_digest=digest,
        evaluator_digest=task.evaluator_digest,
        task_digest=task.task_digest,
    )
    return enforce_pins(identity, pins)


def resolve_harbor_runtime_identity(
    *,
    task_id: str,
    image_ref: Optional[str],
    image_resolver: Optional[ImageResolver] = None,
    pins: Optional[TargetPins] = None,
) -> ResolvedTargetIdentity:
    """Image-only identity for a Harbor runtime workspace that is not itself a task directory."""
    if image_resolver is not None and image_ref is not None:
        digest: Optional[str] = image_resolver(image_ref)
    else:
        digest = digest_from_image_ref(image_ref)
    identity = ResolvedTargetIdentity(
        kind=TargetIdentityKind.HARBOR,
        task_id=task_id,
        image_ref=image_ref,
        image_digest=digest,
        evaluator_digest=None,
    )
    return enforce_pins(identity, pins)


def mint_harbor_trial_id(task_name: str) -> str:
    """Harbor-style trial name ``<task>__<7 hex>`` used to join Hillclimb receipts to Harbor results."""
    return f"{task_name}__{uuid.uuid4().hex[:7]}"
