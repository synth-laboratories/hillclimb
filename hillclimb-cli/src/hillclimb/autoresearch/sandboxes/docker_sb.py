"""Native local Docker sandbox backend (`provider="docker"`) with Swarms-style placement."""

from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any, Callable, Optional
from uuid import uuid4

from .base import SandboxCleanupError
from .placement import SandboxPlacement
from .pooled_base import PooledContainerSandbox, _ManagedSandbox

__all__ = [
    "DockerSandbox",
    "find_created_docker_container",
    "recover_docker_leases",
    "task_image_tag",
]

_CONTAINER_ID = re.compile(r"[0-9a-f]{64}")
_CONTAINER_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]+")

_IMAGE_LOCKS_GUARD = threading.Lock()
_IMAGE_LOCKS: dict[str, threading.Lock] = {}


def find_created_docker_container(run_id: str, *, daemon_id: str, name: str) -> str | None:
    """Recover an ID only when the original daemon, exact name, and run label match."""
    if not _CONTAINER_NAME.fullmatch(name):
        return None
    options = dict(capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=10)
    try:
        daemon = subprocess.run(["docker", "info", "--format", "{{.ID}}"], **options)
        if daemon.returncode or not daemon_id or daemon.stdout.strip() != daemon_id:
            return None
        result = subprocess.run(
            ["docker", "container", "inspect", "--format",
             '{{.Id}} {{.Name}} {{index .Config.Labels "hillclimb.run_id"}}', name],
            **options,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    fields = result.stdout.split()
    if result.returncode or len(fields) != 3:
        return None
    container_id, observed_name, observed_run_id = fields
    if not _CONTAINER_ID.fullmatch(container_id) or observed_name != f"/{name}" or observed_run_id != run_id:
        return None
    return container_id


def recover_docker_leases(
    run_id: str, leases: list[tuple[str, str | None]],
    *, run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> bool:
    """Remove recorded containers on their original daemon and confirm absence."""
    if not leases:
        return False
    options = dict(capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=10)
    try:
        daemon = run(["docker", "info", "--format", "{{.ID}}"], **options)
        daemon_id = daemon.stdout.strip()
        if daemon.returncode or not daemon_id:
            return False
        confirmed = True
        for expected_daemon, container_id in leases:
            if expected_daemon != daemon_id or container_id is None or not _CONTAINER_ID.fullmatch(container_id):
                confirmed = False
                continue
            command = ["docker", "ps", "-aq", "--no-trunc", "--filter", f"id={container_id}"]
            listed = run(command, **options)
            if listed.returncode:
                confirmed = False
                continue
            if not listed.stdout.strip():
                continue
            owned = run([*command, "--filter", f"label=hillclimb.run_id={run_id}"], **options)
            if owned.returncode or owned.stdout.strip() != container_id:
                confirmed = False
                continue
            run(["docker", "rm", "-f", container_id], **options)
            remaining = run(command, **options)
            if remaining.returncode or remaining.stdout.strip():
                confirmed = False
        return confirmed
    except (OSError, subprocess.SubprocessError):
        return False


def _image_lock(tag: str) -> threading.Lock:
    with _IMAGE_LOCKS_GUARD:
        lock = _IMAGE_LOCKS.get(tag)
        if lock is None:
            lock = threading.Lock()
            _IMAGE_LOCKS[tag] = lock
        return lock


def _hash_dir(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(x for x in root.rglob("*") if x.is_file()):
        h.update(str(p.relative_to(root)).encode("utf-8"))
        with p.open("rb") as source:
            for chunk in iter(lambda: source.read(256 * 1024), b""):
                h.update(chunk)
    return h.hexdigest()[:10]


def task_image_tag(task_name: str, context_dir: Path) -> str:
    """Return the image cache key the local Docker actor and verifier share."""
    return f"hc-ar-{task_name}:{_hash_dir(context_dir)}"


class DockerSandbox(PooledContainerSandbox):
    """Task-scoped local Docker container pool ($0 sandbox cost) with Swarms-style placement."""

    provider = "docker"

    def __init__(
        self,
        *,
        run_id: str,
        label_slug: str = "task",
        task_source_dir: Optional[Path] = None,
        image: Optional[str] = None,
        workers: int = 1,
        placement: Optional[SandboxPlacement] = None,
        max_wall_seconds: float = 1200.0,
        docker_runner: Optional[Callable[..., subprocess.CompletedProcess[Any]]] = None,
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
        self._explicit_image = image
        self._image_tag: Optional[str] = image
        self._docker_bin: str = "docker"
        self._run_fn = docker_runner or subprocess.run
        self._create_lock = threading.Lock()
        self.record_lease: Callable[[str, str, str | None], None] | None = None
        self._host_limits_cache: Optional[tuple[float, int]] = None

    def _effective_container_limits(self) -> tuple[float, int, int]:
        """Return (cpus, memory_mb, cargo_build_jobs) right-sized for worker concurrency."""
        if self._host_limits_cache is None:
            host_cpus = 16.0
            host_mem_mb = 28672
            if self._run_fn is subprocess.run:
                try:
                    info = self._run_fn(
                        [self._docker_bin, "info", "--format", "{{.NCPU}} {{.MemTotal}}"],
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        timeout=5,
                    )
                    if info.returncode == 0:
                        parts = (info.stdout or "").strip().split()
                        if len(parts) == 2:
                            host_cpus = max(2.0, float(parts[0]))
                            host_mem_mb = max(2048, int(int(parts[1]) // (1024 * 1024)))
                except (OSError, ValueError, subprocess.SubprocessError):
                    pass
            self._host_limits_cache = (host_cpus, host_mem_mb)

        host_cpus, host_mem_mb = self._host_limits_cache
        eff_workers = max(1, int(self.workers))
        cpus = min(float(self.placement.cpus), max(1.0, round((host_cpus * 0.90) / eff_workers, 2)))
        mem_mb = min(int(self.placement.memory_mb), max(1536, int((host_mem_mb * 0.82) / eff_workers)))
        cargo_jobs = 1 if eff_workers >= 8 else (2 if eff_workers >= 4 else 4)
        return cpus, mem_mb, cargo_jobs

    def _provider_errors(self) -> tuple[type[BaseException], ...]:
        return (OSError, RuntimeError, TimeoutError, ValueError, subprocess.SubprocessError)

    def _compute_cost_usd(self, wall_s: float) -> Optional[float]:
        del wall_s
        return 0.0

    def _ensure_image(self, bundle_dir: Optional[Path] = None) -> None:
        if self._run_fn is subprocess.run:
            found = shutil.which("docker")
            if not found:
                raise RuntimeError("`docker` CLI is required for DockerSandbox")
            self._docker_bin = found
        if self._image_tag is not None:
            return
        dockerfile, context_dir = self._resolve_dockerfile(bundle_dir)
        tag = task_image_tag(self.label_slug, context_dir)
        with _image_lock(tag):
            check = self._run_fn(
                [self._docker_bin, "image", "inspect", tag],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=15,
            )
            if check.returncode == 0:
                self._image_tag = tag
                return
            build = self._run_fn(
                [self._docker_bin, "build", "-t", tag, "-f", str(dockerfile), str(context_dir)],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=900,
            )
            if build.returncode != 0:
                output = (build.stderr or build.stdout or "").rstrip()
                # BuildKit adds a Dockerfile excerpt after the compiler diagnostic.
                raise RuntimeError(f"docker build failed for {tag}: {output[-4000:]}")
            self._image_tag = tag

    def _create_raw_sandbox(self, *, lifetime_seconds: int) -> tuple[Any, str]:
        assert self._image_tag is not None
        cname = f"hc-ar-{self.label_slug}-{uuid4().hex[:10]}"
        sleep_s = max(300, min(7200, int(lifetime_seconds)))
        eff_cpus, eff_mem_mb, cargo_jobs = self._effective_container_limits()
        container_options = [
            "--rm",
            "--name",
            cname,
            "--cpus",
            f"{eff_cpus:.2f}",
            "--memory",
            f"{eff_mem_mb}m",
            "-e",
            f"CARGO_BUILD_JOBS={cargo_jobs}",
            "--label",
            f"hillclimb.run_id={self.run_id}",
            "--add-host=host.docker.internal:host-gateway",
            self._image_tag,
            "sleep",
            str(sleep_s),
        ]
        if self._image_tag.startswith("sha256:"):
            container_options.insert(0, "--pull=never")
        with self._create_lock:
            if self.record_lease is not None:
                return self._create_recorded_container(cname, container_options)
            try:
                res = self._run_fn(
                    [self._docker_bin, "run", "-d", *container_options],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=180,
                )
            except subprocess.TimeoutExpired as exc:
                try:
                    self._terminate_raw_sandbox(cname, cname)
                except (OSError, subprocess.SubprocessError):
                    pass
                raise RuntimeError(
                    f"sandbox_create_timeout: docker run -d timed out after 180s "
                    f"(container={cname}, image={self._image_tag}, "
                    f"cpus={self.placement.cpus:.2f}, memory_mb={int(self.placement.memory_mb)}, "
                    f"workers={self.workers}); reduce parallel workers or container memory/CPU"
                ) from exc
        if res.returncode != 0:
            raise RuntimeError(f"docker run failed for {cname}: {(res.stderr or res.stdout or '')[-600:]}")
        return cname, cname

    def _create_recorded_container(self, name: str, container_options: list[str]) -> tuple[str, str]:
        record_lease = self.record_lease
        assert record_lease is not None
        options = dict(stdin=subprocess.DEVNULL, capture_output=True, text=True)
        daemon = self._run_fn([self._docker_bin, "info", "--format", "{{.ID}}"], timeout=10, **options)
        daemon_id = daemon.stdout.strip()
        if daemon.returncode or not daemon_id:
            raise RuntimeError("Docker could not identify the daemon for the worker lease")
        record_lease(name, daemon_id, None)
        try:
            created = self._run_fn([self._docker_bin, "create", *container_options], timeout=180, **options)
        except (OSError, subprocess.SubprocessError) as error:
            raise SandboxCleanupError(f"Docker could not confirm creation of sandbox {name}") from error
        container_id = created.stdout.strip()
        if created.returncode or not _CONTAINER_ID.fullmatch(container_id):
            raise SandboxCleanupError(f"Docker could not confirm creation of sandbox {name}")
        try:
            record_lease(name, daemon_id, container_id)
            started = self._run_fn([self._docker_bin, "start", container_id], timeout=30, **options)
            if started.returncode:
                raise RuntimeError(f"Docker could not start sandbox {name}")
        except (OSError, RuntimeError, subprocess.SubprocessError):
            self._terminate_raw_sandbox(container_id, container_id)
            raise
        return container_id, container_id

    def _terminate_raw_sandbox(self, handle: Any, object_id: str) -> None:
        cname = str(handle or object_id)
        options = dict(stdin=subprocess.DEVNULL, capture_output=True, text=True)
        try:
            result = self._run_fn([self._docker_bin, "rm", "-f", cname], timeout=30, **options)
        except (OSError, subprocess.SubprocessError) as exc:
            removal_error = exc
        else:
            if result.returncode == 0 or "No such container:" in (result.stderr or ""):
                return
            removal_error = RuntimeError(f"docker rm {cname} failed with exit status {result.returncode}")
        # A timeout or concurrent teardown can win even though rm returned an error.
        try:
            observed = self._run_fn([self._docker_bin, "container", "inspect", cname], timeout=5, **options)
        except (OSError, subprocess.SubprocessError):
            raise removal_error
        if observed.returncode and "No such container:" in (observed.stderr or ""):
            return
        raise removal_error

    def _write_remote_bytes(self, handle: Any, remote_path: str, data: bytes) -> None:
        cname = str(handle)
        res = self._run_fn(
            [
                self._docker_bin,
                "exec",
                "-i",
                cname,
                "bash",
                "-c",
                'mkdir -p "$(dirname "$1")" && cat > "$1"',
                "_",
                remote_path,
            ],
            input=data,
            capture_output=True,
            timeout=60,
        )
        if res.returncode != 0:
            err = res.stderr.decode("utf-8", errors="replace") if isinstance(res.stderr, bytes) else str(res.stderr)
            raise RuntimeError(f"docker write_bytes {remote_path} failed: {err[-400:]}")

    def _read_remote_bytes(self, handle: Any, remote_path: str) -> Optional[bytes]:
        cname = str(handle)
        res = self._run_fn(
            [self._docker_bin, "exec", cname, "cat", remote_path],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=60,
        )
        if res.returncode != 0:
            return None
        return bytes(res.stdout) if isinstance(res.stdout, (bytes, bytearray)) else str(res.stdout).encode("utf-8")

    def _exec_bash(
        self,
        handle: Any,
        script: str,
        *,
        workdir: str = "/workspace",
        timeout: int = 300,
        env: Optional[dict[str, str]] = None,
    ) -> tuple[int, str, str]:
        cname = str(handle)
        cmd = [self._docker_bin, "exec", "-w", workdir]
        for k, v in (env or {}).items():
            cmd.extend(["-e", f"{k}={v}"])
        # A login shell can replace the image's PATH and hide globally installed worker CLIs.
        cmd.extend([cname, "bash", "-c", script])
        try:
            res = self._run_fn(
                cmd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=max(10, int(timeout)),
            )
            return int(res.returncode), str(res.stdout or ""), str(res.stderr or "")
        except subprocess.TimeoutExpired as exc:
            out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else str(exc.stdout or "")
            err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else str(exc.stderr or "")
            return 124, out, err

    def _extra_metadata(self, entry: _ManagedSandbox) -> dict[str, Any]:
        return {"container": entry.object_id, "image": self._image_tag}
