"""Coordinate local Docker verifier jobs across Hillclimb gateway processes."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import stat
import time


@contextmanager
def local_verifier_slot(
    *, finalist: bool, should_stop: Callable[[], bool], root: Path | None = None,
) -> Iterator[bool]:
    """Lease one of two general slots or the slot reserved for candidate evaluation.

    Keep the advisory lock through sandbox teardown. POSIX releases it if the
    gateway exits, and all gateway processes for the local user share the path.
    """
    if root is None:
        root = Path("/tmp") / f"hillclimb-docker-verifiers-{os.getuid()}"
    if should_stop():
        yield False
        return
    root.mkdir(mode=0o700, exist_ok=True)
    info = root.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise RuntimeError("Unsafe local Docker verifier capacity directory")

    slots = (2, 0, 1) if finalist else (0, 1)
    while not should_stop():
        for slot in slots:
            fd = os.open(root / f"slot-{slot}.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            try:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                yield not should_stop()
                return
            finally:
                os.close(fd)
        time.sleep(0.05)
    yield False
