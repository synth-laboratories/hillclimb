"""Harbor task discovery for SDK callers (SYN-6484): the same catalog `hillclimb harbor list` prints."""

from __future__ import annotations

from pathlib import Path

from ..harbor_catalog import HarborCatalog, HarborTaskIdentity, discover_harbor_tasks

__all__ = ["HarborCatalog", "HarborTaskIdentity", "harbor_catalog"]


def harbor_catalog(root: Path | str) -> HarborCatalog:
    """Discover the Harbor tasks under ``root`` (a task, a dataset, or a directory of datasets).

    Read-only and deterministic: each task carries task, environment, and evaluator digests that
    ``TargetPins`` can pin. Refuses with ``HarborDiscoveryError`` (``harbor_root_missing``,
    ``harbor_task_toml_invalid``).
    """
    return discover_harbor_tasks(Path(root))
