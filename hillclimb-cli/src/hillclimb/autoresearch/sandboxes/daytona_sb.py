"""Native Daytona SDK sandbox backend (`provider="daytona"`) with Swarms-style placement."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shlex
import threading
from typing import Any, Callable, Optional
from uuid import uuid4

from .placement import SandboxPlacement
from .pooled_base import PooledContainerSandbox, _ManagedSandbox

__all__ = [
    "DaytonaSandbox",
]

_SNAP_LOCKS_GUARD = threading.Lock()
_SNAP_LOCKS: dict[str, threading.Lock] = {}


def _snap_lock(name: str) -> threading.Lock:
    with _SNAP_LOCKS_GUARD:
        lock = _SNAP_LOCKS.get(name)
        if lock is None:
            lock = threading.Lock()
            _SNAP_LOCKS[name] = lock
        return lock


def _hash_dir(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(x for x in root.rglob("*") if x.is_file()):
        h.update(str(p.relative_to(root)).encode("utf-8"))
        try:
            st = p.stat()
            if st.st_size <= 256 * 1024:
                h.update(p.read_bytes())
            else:
                h.update(f"size:{st.st_size}:mtime:{int(st.st_mtime)}".encode("utf-8"))
        except OSError:
            pass
    return h.hexdigest()[:10]


class DaytonaSandbox(PooledContainerSandbox):
    """Task-scoped native Daytona SDK sandbox pool supporting isolated/batch/shared placement."""

    provider = "daytona"

    def __init__(
        self,
        *,
        run_id: str,
        label_slug: str = "task",
        task_source_dir: Optional[Path] = None,
        workers: int = 1,
        placement: Optional[SandboxPlacement] = None,
        max_wall_seconds: float = 1200.0,
        daytona_module: Any = None,
        emit_fn: Optional[Callable[[str], None]] = None,
    ) -> None:
        super().__init__(
            run_id=run_id,
            label_slug=label_slug,
            task_source_dir=task_source_dir,
            workers=workers,
            placement=placement,
            max_wall_seconds=max_wall_seconds,
            emit_fn=emit_fn,
        )
        self._daytona_override = daytona_module
        self._daytona_mod: Any = None
        self._client: Any = None
        self._snapshot_name: Optional[str] = None
        self._eff_cpu = max(1, min(8, int(round(self.placement.cpus))))
        self._eff_mem_gib = max(1, min(16, int(round(self.placement.memory_mb / 1024.0))))

    def _provider_errors(self) -> tuple[type[BaseException], ...]:
        daytona_err = getattr(self._daytona_mod, "DaytonaError", None)
        if isinstance(daytona_err, type) and issubclass(daytona_err, BaseException):
            return (OSError, RuntimeError, TimeoutError, ValueError, daytona_err)
        return (OSError, RuntimeError, TimeoutError, ValueError)

    def _resolve_client(self) -> tuple[Any, Any]:
        if self._daytona_mod is not None and self._client is not None:
            return self._daytona_mod, self._client
        if self._daytona_override is not None:
            mod = self._daytona_override
        else:
            try:
                import daytona as mod  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError("Daytona Python SDK (`daytona`) is required for DaytonaSandbox") from exc
        api_key = os.environ.get("DAYTONA_API_KEY", "").strip()
        if not api_key and self._daytona_override is None:
            raise RuntimeError("DAYTONA_API_KEY is required for DaytonaSandbox")
        cfg_kwargs: dict[str, Any] = {"api_key": api_key or "test-key"}
        api_url = (
            os.environ.get("DAYTONA_API_URL", "").strip()
            or os.environ.get("DAYTONA_SERVER_URL", "").strip()
            or None
        )
        if api_url:
            cfg_kwargs["api_url"] = api_url
        self._daytona_mod = mod
        self._client = mod.Daytona(mod.DaytonaConfig(**cfg_kwargs))
        return self._daytona_mod, self._client

    def _ensure_image(self, bundle_dir: Optional[Path] = None) -> None:
        if self._snapshot_name is not None:
            return
        mod, client = self._resolve_client()
        dockerfile, context_dir = self._resolve_dockerfile(bundle_dir)
        sha = _hash_dir(context_dir)
        snap_name = f"hc-ar-{self.label_slug}-c{self._eff_cpu}m{self._eff_mem_gib}-{sha}"
        with _snap_lock(snap_name):
            try:
                existing = client.snapshot.get(snap_name)
                state = str(getattr(existing, "state", "")).lower()
                if "active" in state or "ready" in state:
                    self._snapshot_name = snap_name
                    return
            except self._provider_errors():
                pass
            img = mod.Image.from_dockerfile(dockerfile)
            params = mod.CreateSnapshotParams(
                name=snap_name,
                image=img,
                resources=mod.Resources(cpu=self._eff_cpu, memory=self._eff_mem_gib, disk=10),
            )
            client.snapshot.create(params, timeout=900)
            self._snapshot_name = snap_name

    def _create_raw_sandbox(self, *, lifetime_seconds: int) -> tuple[Any, str]:
        mod, client = self._resolve_client()
        assert self._snapshot_name is not None
        auto_stop_min = max(10, min(120, int(lifetime_seconds // 60) + 5))
        params = mod.CreateSandboxFromSnapshotParams(
            snapshot=self._snapshot_name,
            ephemeral=True,
            auto_stop_interval=auto_stop_min,
            labels={"hillclimb.run_id": self.run_id[:60]},
        )
        sb = client.create(params, timeout=180)
        oid = str(getattr(sb, "id", None) or getattr(sb, "name", None) or "daytona-unknown")
        return sb, oid

    def _terminate_raw_sandbox(self, handle: Any, object_id: str) -> None:
        del object_id
        _, client = self._resolve_client()
        client.delete(handle, timeout=60, wait=False)

    def _write_remote_bytes(self, handle: Any, remote_path: str, data: bytes) -> None:
        handle.fs.upload_file(data, remote_path)

    def _read_remote_bytes(self, handle: Any, remote_path: str) -> Optional[bytes]:
        try:
            raw = handle.fs.download_file(remote_path)
            if raw is None:
                return None
            if isinstance(raw, str):
                return raw.encode("utf-8", errors="replace")
            return bytes(raw)
        except self._provider_errors():
            return None

    def _exec_bash(
        self,
        handle: Any,
        script: str,
        *,
        workdir: str = "/workspace",
        timeout: int = 300,
        env: Optional[dict[str, str]] = None,
    ) -> tuple[int, str, str]:
        script_path = f"/tmp/hc-exec-{uuid4().hex[:10]}.sh"
        handle.fs.upload_file(script.encode("utf-8"), script_path)
        cmd = f"bash {shlex.quote(script_path)}; _rc=$?; rm -f {shlex.quote(script_path)}; exit $_rc"
        try:
            resp = handle.process.exec(cmd, cwd=workdir, env=env, timeout=max(10, int(timeout)))
        except self._provider_errors() as exc:
            msg = str(exc)
            if "timeout" in msg.lower() or isinstance(exc, TimeoutError):
                return 124, "", msg
            raise
        rc = int(getattr(resp, "exit_code", 0) or 0)
        out = str(getattr(resp, "result", "") or "")
        return rc, out, ""

    def _extra_metadata(self, entry: _ManagedSandbox) -> dict[str, Any]:
        del entry
        return {"daytona_snapshot": self._snapshot_name}
