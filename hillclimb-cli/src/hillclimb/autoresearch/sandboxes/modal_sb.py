"""Native Modal SDK sandbox backend (`provider="modal"`) with Swarms-style placement."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import time
from typing import Any, Callable, Iterable, Optional

from .base import SandboxUsage, usd_to_micros
from .placement import SandboxPlacement
from .pooled_base import PooledContainerSandbox, _ManagedSandbox

__all__ = [
    "MODAL_BIN",
    "PROTECTED_MODAL_APPS",
    "ModalSandbox",
    "cleanup_owned_modal_apps",
    "fetch_modal_exact_billing",
]

MODAL_BIN = Path.home() / ".local" / "share" / "uv" / "tools" / "harbor" / "bin" / "modal"
PROTECTED_MODAL_APPS: frozenset[str] = frozenset(
    {
        "laguna-vllm",
        "laguna-xs-vllm",
        "laguna-xs-h100-vllm",
        "shoal-vllm",
    }
)


def fetch_modal_exact_billing(
    app_name: str,
    *,
    modal_bin: Path = MODAL_BIN,
    retries: int = 3,
    delay_sec: float = 5.0,
) -> Optional[dict[str, float]]:
    """Query `modal billing report` for exact CPU/Memory/Egress USD of one owned Modal app."""
    if not modal_bin.is_file():
        return None
    for attempt in range(max(1, retries)):
        try:
            proc = subprocess.run(
                [str(modal_bin), "billing", "report", "--for", "today", "-r", "h", "--show-resources", "--json"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=30,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                rows = json.loads(proc.stdout)
                if isinstance(rows, list):
                    matched = [r for r in rows if isinstance(r, dict) and r.get("Description") == app_name]
                    if matched:
                        cpu_c = sum(float(r.get("CPU Cost") or 0.0) for r in matched)
                        mem_c = sum(float(r.get("Memory Cost") or 0.0) for r in matched)
                        net_c = sum(float(r.get("Network Cost") or 0.0) for r in matched)
                        tot_c = sum(float(r.get("Cost") or 0.0) for r in matched)
                        return {
                            "total_usd": round(tot_c, 6),
                            "cpu_usd": round(cpu_c, 6),
                            "memory_usd": round(mem_c, 6),
                            "network_usd": round(net_c, 6),
                        }
        except (subprocess.SubprocessError, OSError, ValueError, KeyError):
            pass
        if attempt + 1 < retries:
            time.sleep(delay_sec)
    return None


def cleanup_owned_modal_apps(
    app_ids: Iterable[str],
    *,
    modal_bin: Path = MODAL_BIN,
    dry_run: bool = False,
) -> dict[str, list[str]]:
    """Stop only explicitly owned Modal apps while strictly preserving Shoal deployments."""
    stopped: list[str] = []
    skipped_protected: list[str] = []
    failed: list[str] = []
    for app_id in dict.fromkeys(str(aid).strip() for aid in app_ids if str(aid).strip()):
        if app_id in PROTECTED_MODAL_APPS:
            skipped_protected.append(app_id)
            continue
        if dry_run:
            stopped.append(app_id)
            continue
        if not modal_bin.is_file():
            failed.append(app_id)
            continue
        try:
            proc = subprocess.run(
                [str(modal_bin), "app", "stop", app_id],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=30,
            )
            if proc.returncode == 0:
                stopped.append(app_id)
            else:
                failed.append(app_id)
        except (subprocess.SubprocessError, OSError):
            failed.append(app_id)
    return {
        "stopped_app_ids": stopped,
        "skipped_protected": skipped_protected,
        "failed_app_ids": failed,
    }


class ModalSandbox(PooledContainerSandbox):
    """Task-scoped native Modal SDK sandbox pool supporting isolated/batch/shared placement."""

    provider = "modal"

    def __init__(
        self,
        *,
        run_id: str,
        label_slug: str = "task",
        task_source_dir: Optional[Path] = None,
        workers: int = 1,
        placement: Optional[SandboxPlacement] = None,
        max_wall_seconds: float = 1200.0,
        modal_bin: Path = MODAL_BIN,
        modal_module: Any = None,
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
        self.app_name = f"ar-{label_slug}-{hashlib.sha256(run_id.encode('utf-8')).hexdigest()[:8]}"
        self.modal_bin = modal_bin
        self._modal_override = modal_module
        self._modal: Any = None
        self._app: Any = None
        self._image: Any = None
        self._exact_billing: Optional[dict[str, float]] = None

    def _provider_errors(self) -> tuple[type[BaseException], ...]:
        exc_mod = getattr(self._modal, "exception", None)
        modal_err = getattr(exc_mod, "Error", None)
        if isinstance(modal_err, type) and issubclass(modal_err, BaseException):
            return (OSError, RuntimeError, TimeoutError, ValueError, modal_err)
        return (OSError, RuntimeError, TimeoutError, ValueError)

    def _resolve_modal(self) -> Any:
        if self._modal is not None:
            return self._modal
        if self._modal_override is not None:
            self._modal = self._modal_override
            return self._modal
        try:
            import modal  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("Modal Python SDK (`modal`) is required for ModalSandbox") from exc
        self._modal = modal
        return self._modal

    def _ensure_image(self, bundle_dir: Optional[Path] = None) -> None:
        if self._app is not None and self._image is not None:
            return
        modal = self._resolve_modal()
        dockerfile, context_dir = self._resolve_dockerfile(bundle_dir)
        self._app = modal.App.lookup(self.app_name, create_if_missing=True)
        self._image = modal.Image.from_dockerfile(dockerfile, context_dir=context_dir)

    def _create_raw_sandbox(self, *, lifetime_seconds: int) -> tuple[Any, str]:
        modal = self._resolve_modal()
        assert self._app is not None and self._image is not None
        min_cpu = 0.125 if self.placement.topology == "isolated" else 0.25
        min_mem = 256 if self.placement.topology == "isolated" else 512
        sb = modal.Sandbox.create(
            app=self._app,
            image=self._image,
            cpu=(min_cpu, float(self.placement.cpus)),
            memory=(min_mem, int(self.placement.memory_mb)),
            timeout=max(300, min(7200, int(lifetime_seconds))),
            workdir="/workspace",
        )
        oid = str(getattr(sb, "object_id", "sbx-unknown"))
        return sb, oid

    def _terminate_raw_sandbox(self, handle: Any, object_id: str) -> None:
        del object_id
        handle.terminate(wait=False)

    def _write_remote_bytes(self, handle: Any, remote_path: str, data: bytes) -> None:
        handle.filesystem.write_bytes(data, remote_path)

    def _read_remote_bytes(self, handle: Any, remote_path: str) -> Optional[bytes]:
        try:
            raw = handle.filesystem.read_bytes(remote_path)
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
        proc = handle.exec("bash", "-lc", script, workdir=workdir, timeout=timeout, env=env)
        out = proc.stdout.read()
        err = proc.stderr.read()
        rc = proc.wait()
        return int(rc or 0), str(out or ""), str(err or "")

    def _extra_metadata(self, entry: _ManagedSandbox) -> dict[str, Any]:
        del entry
        return {"modal_app": self.app_name}

    def teardown(self) -> None:
        super().teardown()
        if self.sandboxes_created > 0 and self._modal_override is None:
            self._exact_billing = fetch_modal_exact_billing(
                self.app_name, modal_bin=self.modal_bin, retries=2, delay_sec=2.0
            )

    def usage(self) -> SandboxUsage:
        if self.sandboxes_created == 0:
            return SandboxUsage(provider=self.placement.describe("modal"), sandboxes=0, billing_source="unmeasured")
        exact_usd = self._exact_billing["total_usd"] if self._exact_billing is not None else None
        compute_usd = exact_usd if exact_usd is not None else self._estimated_compute_usd
        bill_src = "exact" if exact_usd is not None else ("estimated" if compute_usd is not None else "unmeasured")
        return SandboxUsage(
            provider=f"{self.placement.describe('modal')} ({bill_src})",
            sandboxes=self.sandboxes_created,
            sandbox_seconds=round(self._sandbox_seconds, 2),
            vcpu_hours=(self._sandbox_seconds * self.placement.cpus) / 3600.0,
            gib_hours=(self._sandbox_seconds * (self.placement.memory_mb / 1024.0)) / 3600.0,
            compute_cost_micros=usd_to_micros(compute_usd),
            compute_cost_usd=compute_usd,
            llm_cost_micros=usd_to_micros(self._llm_cost_usd_sum),
            llm_cost_usd=self._llm_cost_usd_sum,
            billing_source=bill_src,
        )
