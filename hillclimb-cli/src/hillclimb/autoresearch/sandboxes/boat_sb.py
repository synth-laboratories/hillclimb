"""Ephemeral Boat VM sandbox backend (`provider="boat"`) for Autoresearch & Swarms.

Spins up a metered Boat Linux VM via `~/.synth-dev/bin/boatctl create`, builds the task
Docker image once for the job, runs isolated agent + network-disabled verifier containers,
pulls back logs/artifacts, and always tears the VM down in `teardown()` / `__exit__()`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shlex
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Mapping, Optional

from ..pricing import (
    build_shoal_model_catalog_json,
    estimate_agent_cost_usd,
    inject_shoal_codex_config,
    is_morph_model,
    is_shoal_model,
    resolve_shoal_api_key,
    resolve_shoal_base_url,
    resolve_shoal_session_id,
    validate_allowed_model,
)
from ... import provider_auth
from .inference import (
    codex_auth_bytes,
    is_chatgpt_model,
    morph_codex_config,
    pi_message_usage,
    reflection_models_json,
    reflection_script,
)
from ..run_logs import start_agent_log_mirror
from .base import (
    SandboxBackend,
    SandboxExecutionResult,
    SandboxStatus,
    SandboxUsage,
    usd_to_micros,
)
from .slot_mcp_config import read_slot_mcp_env

__all__ = [
    "BOATCTL_BIN",
    "BoatJobSandbox",
    "BoatVmInfo",
    "parse_codex_jsonl_tokens",
]

BOATCTL_BIN = Path.home() / ".synth-dev" / "bin" / "boatctl"
BOAT_IDENTITY = Path.home() / "GitHub" / "runtime" / "boat-slots" / "identity"
BOAT_RUNTIME_DIR = Path.home() / "GitHub" / "runtime" / "boat-slots"


@dataclass(frozen=True, slots=True)
class BoatVmInfo:
    sandbox_id: str
    label: str
    size: str
    vcpu: int
    memory_gib: float
    usd_per_hour: float
    ssh_target: str
    ssh_port: int
    known_hosts_file: Path


def _run_boatctl(args: list[str], *, timeout: int = 180) -> dict[str, Any]:
    if not BOATCTL_BIN.is_file():
        raise FileNotFoundError(f"boatctl not found at {BOATCTL_BIN}")
    proc = subprocess.run(
        [str(BOATCTL_BIN), *args],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"boatctl {' '.join(args)} failed (exit {proc.returncode}): {detail}")
    raw = proc.stdout.strip()
    if not raw:
        return {}
    decoded = json.loads(raw)
    if not isinstance(decoded, dict):
        raise ValueError(f"boatctl {' '.join(args)} returned non-object JSON")
    return decoded


def _usage_triplet(usage: Mapping[str, Any]) -> Optional[tuple[int, int, int]]:
    """Extract `(input_tokens, cached_input_tokens, output_tokens)` from a usage mapping."""
    raw_in = usage.get("input_tokens")
    if raw_in is None:
        raw_in = usage.get("prompt_tokens")
    raw_out = usage.get("output_tokens")
    if raw_out is None:
        raw_out = usage.get("completion_tokens")
    raw_cache = usage.get("cached_input_tokens")
    if raw_cache is None:
        raw_cache = usage.get("cached_tokens")
    if raw_cache is None:
        details = usage.get("input_tokens_details") or usage.get("prompt_tokens_details")
        if isinstance(details, Mapping):
            raw_cache = details.get("cached_tokens")
    has_any = any(
        isinstance(v, int) and not isinstance(v, bool) and v >= 0
        for v in (raw_in, raw_cache, raw_out)
    )
    if not has_any:
        return None
    in_v = raw_in if isinstance(raw_in, int) and not isinstance(raw_in, bool) and raw_in >= 0 else 0
    cache_v = raw_cache if isinstance(raw_cache, int) and not isinstance(raw_cache, bool) and raw_cache >= 0 else 0
    out_v = raw_out if isinstance(raw_out, int) and not isinstance(raw_out, bool) and raw_out >= 0 else 0
    return in_v, cache_v, out_v


def parse_codex_jsonl_tokens(
    codex_txt_path: Path,
    sessions_dir: Optional[Path] = None,
) -> tuple[Optional[int], Optional[int], Optional[int]]:
    """Return `(input_tokens, cached_input_tokens, output_tokens)` or `(None, None, None)` if unmeasured."""
    in_tok = cache_tok = out_tok = 0
    saw_usage = False
    max_live_in = max_live_cache = max_live_out = 0
    saw_live_usage = False
    if codex_txt_path.is_file():
        for line in codex_txt_path.read_text(encoding="utf-8", errors="replace").splitlines():
            stripped = line.strip()
            if not stripped or not stripped.startswith("{"):
                continue
            try:
                ev = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if not isinstance(ev, dict):
                continue
            if ev.get("type") == "turn.completed" and isinstance(ev.get("usage"), dict):
                triplet = _usage_triplet(ev["usage"])
                if triplet is not None:
                    in_tok += triplet[0]
                    cache_tok += triplet[1]
                    out_tok += triplet[2]
                    saw_usage = True
            elif ev.get("type") == "event_msg" and isinstance(ev.get("payload"), dict):
                payload = ev["payload"]
                if payload.get("type") == "token_count":
                    info = payload.get("info") if isinstance(payload.get("info"), dict) else {}
                    tot = info.get("total_token_usage") if isinstance(info.get("total_token_usage"), dict) else {}
                    triplet = _usage_triplet(tot) if tot else None
                    if triplet is not None:
                        saw_live_usage = True
                        max_live_in = max(max_live_in, triplet[0])
                        max_live_cache = max(max_live_cache, triplet[1])
                        max_live_out = max(max_live_out, triplet[2])
            if (pi_usage := pi_message_usage(ev)) is not None:
                in_tok += pi_usage[0]
                cache_tok += pi_usage[1]
                out_tok += pi_usage[2]
                saw_usage = True

    if saw_usage and (in_tok > 0 or out_tok > 0):
        return in_tok, cache_tok, out_tok
    if saw_live_usage and (max_live_in > 0 or max_live_out > 0):
        return max_live_in, max_live_cache, max_live_out
    if sessions_dir is None or not sessions_dir.is_dir():
        if saw_usage:
            return in_tok, cache_tok, out_tok
        if saw_live_usage:
            return max_live_in, max_live_cache, max_live_out
        return None, None, None

    sess_in = sess_cache = sess_out = 0
    saw_sess = False
    for sess in sorted(sessions_dir.rglob("*.jsonl")):
        last_in = last_cache = last_out = 0
        for line in sess.read_text(encoding="utf-8", errors="replace").splitlines():
            if '"token_count"' not in line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(ev, dict):
                continue
            payload = ev.get("payload") if isinstance(ev.get("payload"), dict) else {}
            info = payload.get("info") if isinstance(payload.get("info"), dict) else {}
            tot = info.get("total_token_usage") if isinstance(info.get("total_token_usage"), dict) else {}
            triplet = _usage_triplet(tot) if tot else None
            if triplet is not None:
                saw_sess = True
                last_in = max(last_in, triplet[0])
                last_cache = max(last_cache, triplet[1])
                last_out = max(last_out, triplet[2])
        sess_in += last_in
        sess_cache += last_cache
        sess_out += last_out
    if saw_sess and (sess_in > 0 or sess_out > 0 or not (saw_usage or saw_live_usage)):
        return sess_in, sess_cache, sess_out
    if saw_usage:
        return in_tok, cache_tok, out_tok
    if saw_live_usage:
        return max_live_in, max_live_cache, max_live_out
    return None, None, None


class BoatJobSandbox(SandboxBackend):
    """Ephemeral Boat VM backend with deterministic `boatctl stop` cleanup and exact spend tracking."""

    provider = "boat"
    # Seconds between live agent-transcript polls (each poll is its own short ssh session).
    mirror_interval_seconds: float = 5.0

    def __init__(
        self,
        *,
        run_id: str,
        task_source_dir: Optional[Path] = None,
        label_slug: str = "task",
        size: str = "default",
        ttl_minutes: int = 45,
        emit_fn: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.run_id = run_id
        self.task_source_dir = task_source_dir
        self.label_slug = label_slug
        self.size = size
        self.ttl_minutes = max(10, min(480, int(ttl_minutes)))
        self._emit = emit_fn or (lambda _msg: None)
        self.vm: Optional[BoatVmInfo] = None
        self._provisioned_sandbox_id: Optional[str] = None
        self.image_tag = f"ar-{label_slug}:latest"
        self.t_created: float = 0.0
        self.boot_seconds: float = 0.0
        self.image_build_seconds: float = 0.0
        self.destroyed_at: float = 0.0
        self.server_billed_usd: Optional[float] = None
        self._llm_cost_usd_sum: Optional[float] = None
        self._executions: int = 0

    def _ssh_base(self) -> list[str]:
        if self.vm is None:
            raise RuntimeError("BoatJobSandbox is not provisioned")
        return [
            "/usr/bin/ssh",
            "-i",
            str(BOAT_IDENTITY),
            "-o",
            f"UserKnownHostsFile={self.vm.known_hosts_file}",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            "IdentitiesOnly=yes",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=15",
            "-p",
            str(self.vm.ssh_port),
            self.vm.ssh_target,
        ]

    def _ssh_run(
        self,
        cmd: str,
        *,
        stdin_bytes: Optional[bytes] = None,
        timeout: int = 600,
    ) -> subprocess.CompletedProcess[bytes]:
        return subprocess.run(
            [*self._ssh_base(), cmd],
            input=stdin_bytes,
            capture_output=True,
            timeout=timeout,
        )

    def _upload_dir(self, local_dir: Path, remote_dir: str, *, timeout: int = 300) -> None:
        tar_proc = subprocess.Popen(
            ["tar", "-czf", "-", "-C", str(local_dir), "."],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        remote_cmd = (
            f"rm -rf {shlex.quote(remote_dir)} && mkdir -p {shlex.quote(remote_dir)} && "
            f"tar -xzf - -C {shlex.quote(remote_dir)}"
        )
        ssh_proc = subprocess.Popen(
            [*self._ssh_base(), remote_cmd],
            stdin=tar_proc.stdout,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert tar_proc.stdout is not None
        tar_proc.stdout.close()
        try:
            _, err = ssh_proc.communicate(timeout=timeout)
            tar_err = tar_proc.stderr.read() if tar_proc.stderr else b""
            tar_rc = tar_proc.wait(timeout=30)
        except subprocess.TimeoutExpired as exc:
            ssh_proc.kill()
            tar_proc.kill()
            raise RuntimeError(f"Boat upload {local_dir} -> {remote_dir} timed out") from exc
        if tar_rc != 0 or ssh_proc.returncode != 0:
            raise RuntimeError(
                f"Boat upload {local_dir} -> {remote_dir} failed (tar={tar_rc}, ssh={ssh_proc.returncode}): "
                f"{err.decode('utf-8', 'replace')[:300]} {tar_err.decode('utf-8', 'replace')[:200]}"
            )

    def _download_dir(self, remote_dir: str, local_dir: Path, *, timeout: int = 180) -> None:
        local_dir.mkdir(parents=True, exist_ok=True)
        ssh_proc = subprocess.Popen(
            [*self._ssh_base(), f"tar -czf - -C {shlex.quote(remote_dir)} ."],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        tar_proc = subprocess.Popen(
            ["tar", "-xzf", "-", "-C", str(local_dir)],
            stdin=ssh_proc.stdout,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert ssh_proc.stdout is not None
        ssh_proc.stdout.close()
        try:
            _, tar_err = tar_proc.communicate(timeout=timeout)
            ssh_err = ssh_proc.stderr.read() if ssh_proc.stderr else b""
            ssh_rc = ssh_proc.wait(timeout=30)
        except subprocess.TimeoutExpired as exc:
            ssh_proc.kill()
            tar_proc.kill()
            raise RuntimeError(f"Boat download {remote_dir} -> {local_dir} timed out") from exc
        if ssh_rc != 0 or tar_proc.returncode != 0:
            raise RuntimeError(
                f"Boat download {remote_dir} -> {local_dir} failed (ssh={ssh_rc}, tar={tar_proc.returncode}): "
                f"{ssh_err.decode('utf-8', 'replace')[:300]} {tar_err.decode('utf-8', 'replace')[:200]}"
            )

    def provision(self) -> None:
        short_id = hashlib.sha256(self.run_id.encode("utf-8")).hexdigest()[:6]
        label = f"ar-{self.label_slug}-{short_id}"
        t0 = time.monotonic()
        self._emit(f"  [boat] provisioning ephemeral Boat VM (label={label}, size={self.size}, ttl={self.ttl_minutes}m)...")
        created = _run_boatctl(
            [
                "create",
                "--json",
                "--label",
                label,
                "--purpose",
                f"autoresearch {self.label_slug} ({self.run_id})",
                "--ttl-minutes",
                str(self.ttl_minutes),
                "--size",
                self.size,
            ],
            timeout=240,
        )
        sandbox_id = str(created["sandbox_id"])
        self._provisioned_sandbox_id = sandbox_id
        self.t_created = t0
        try:
            status = _run_boatctl(["status", "--json", sandbox_id], timeout=60)
            self.vm = BoatVmInfo(
                sandbox_id=sandbox_id,
                label=label,
                size=self.size,
                vcpu=int(status.get("vcpu") or (8 if self.size == "large" else 4)),
                memory_gib=float(status.get("memory_gb") or (16.0 if self.size == "large" else 8.0)),
                usd_per_hour=float(status.get("usd_per_hour") or (0.072 if self.size == "large" else 0.036)),
                ssh_target=str(status.get("ssh_target") or created["ssh_target"]),
                ssh_port=int(status.get("ssh_port") or created["ssh_port"]),
                known_hosts_file=BOAT_RUNTIME_DIR / f"known_hosts_{sandbox_id}",
            )
            self.boot_seconds = time.monotonic() - t0
            if self.task_source_dir is not None:
                env_dir = self.task_source_dir / "environment"
                if not (env_dir / "Dockerfile").is_file():
                    raise FileNotFoundError(f"Dockerfile not found under {env_dir}")
                t_build = time.monotonic()
                self._upload_dir(self.task_source_dir, "/tmp/ar-task-src", timeout=300)
                res = self._ssh_run(
                    f"docker build -t {shlex.quote(self.image_tag)} /tmp/ar-task-src/environment",
                    timeout=900,
                )
                if res.returncode != 0:
                    tail = (res.stderr or res.stdout).decode("utf-8", "replace")[-1200:]
                    raise RuntimeError(f"Boat docker build failed (exit {res.returncode}):\n{tail}")
                self.image_build_seconds = time.monotonic() - t_build
        except BaseException:
            self.teardown()
            raise

    def teardown(self) -> None:
        sid = self.vm.sandbox_id if self.vm is not None else self._provisioned_sandbox_id
        if not sid or self.destroyed_at > 0.0:
            return
        halt_doc: dict[str, Any] = {}
        try:
            halt_doc = _run_boatctl(["stop", "--json", sid], timeout=120)
        except (subprocess.SubprocessError, OSError, RuntimeError, ValueError, json.JSONDecodeError):
            try:
                halt_doc = _run_boatctl(
                    ["stop", "--json", "--force", "--reason", f"autoresearch job {self.run_id} finished", sid],
                    timeout=120,
                )
            except (subprocess.SubprocessError, OSError, RuntimeError, ValueError, json.JSONDecodeError) as err2:
                self._emit(f"  [boat] WARNING: failed to stop {sid}: {err2}")
        if isinstance(halt_doc.get("today_usd"), (int, float)) and float(halt_doc["today_usd"]) > 0.0:
            self.server_billed_usd = round(float(halt_doc["today_usd"]), 6)
        self.destroyed_at = time.monotonic()

    def uptime_seconds(self) -> Optional[float]:
        if self.t_created <= 0.0:
            return None
        end = self.destroyed_at if self.destroyed_at > 0.0 else time.monotonic()
        return max(0.0, end - self.t_created)

    def total_vm_cost_usd(self) -> Optional[float]:
        if self.server_billed_usd is not None:
            return self.server_billed_usd
        uptime = self.uptime_seconds()
        if self.vm is None or uptime is None:
            return None
        return round((uptime / 3600.0) * self.vm.usd_per_hour, 6)

    def usage(self) -> SandboxUsage:
        uptime = self.uptime_seconds()
        vm_cost = self.total_vm_cost_usd()
        if self.vm is None:
            return SandboxUsage(provider="boat", sandboxes=0, billing_source="unmeasured")
        bill_src = "exact" if self.server_billed_usd is not None else ("estimated" if vm_cost is not None else "unmeasured")
        vcpu_h = ((uptime * self.vm.vcpu) / 3600.0) if uptime is not None else None
        gib_h = ((uptime * self.vm.memory_gib) / 3600.0) if uptime is not None else None
        return SandboxUsage(
            provider=f"boat ({bill_src}, {self.vm.size})",
            sandboxes=1,
            sandbox_seconds=round(uptime, 2) if uptime is not None else None,
            vcpu_hours=vcpu_h,
            gib_hours=gib_h,
            compute_cost_micros=usd_to_micros(vm_cost),
            compute_cost_usd=vm_cost,
            llm_cost_micros=usd_to_micros(self._llm_cost_usd_sum),
            llm_cost_usd=self._llm_cost_usd_sum,
            billing_source=bill_src,
        )

    def execute_bundle(
        self,
        *,
        tag: str,
        bundle_dir: Path,
        work_dir: Path,
        model: str,
        reasoning_effort: str,
        agent_timeout_sec: int,
        verifier_network_disabled: bool = True,
    ) -> SandboxExecutionResult:
        if self.vm is None:
            raise RuntimeError("BoatJobSandbox must be provisioned before execute_bundle")
        selected_model = validate_allowed_model(model)
        t0 = time.monotonic()
        self._executions += 1
        remote_run = f"/tmp/ar-runs/{tag}"
        short = hashlib.sha256(f"{self.run_id}:{tag}:{self._executions}".encode("utf-8")).hexdigest()[:10]
        cname_agent = f"hc-ar-agent-{short}"
        cname_verifier = f"hc-ar-ver-{short}"
        self._upload_dir(bundle_dir, f"{remote_run}/bundle", timeout=120)

        # Stage agent-visible input directory excluding verifier tests so the agent container
        # mounts ONLY /bundle/input and NEVER /bundle/tests/test.sh.
        stage_input_cmd = (
            f"rm -rf {shlex.quote(remote_run)}/bundle/input && "
            f"mkdir -p {shlex.quote(remote_run)}/bundle/input && "
            f"for item in {shlex.quote(remote_run)}/bundle/*; do "
            f'base=$(basename "$item"); '
            f'[ "$base" = "tests" ] || [ "$base" = "input" ] && continue; '
            f'cp -a "$item" {shlex.quote(remote_run)}/bundle/input/; '
            f"done"
        )
        stage_res = self._ssh_run(stage_input_cmd, timeout=60)
        if stage_res.returncode != 0:
            detail = (stage_res.stderr or stage_res.stdout).decode("utf-8", "replace")[:400]
            raise RuntimeError(f"Boat failed to stage /bundle/input: {detail}")

        env_lines: list[str] = []
        for slot_k, slot_v in read_slot_mcp_env(bundle_dir, single_line_only=True).items():
            env_lines.append(f"{slot_k}={slot_v}")
        is_morph = is_morph_model(selected_model)
        is_shoal = is_shoal_model(selected_model)
        is_reflection = selected_model.lower().startswith("reflection/")
        is_chatgpt = is_chatgpt_model(selected_model)
        model_arg = selected_model.split("/", 1)[-1]
        auth_bytes = codex_auth_bytes(selected_model) if is_chatgpt else None
        shoal_session_id: Optional[str] = None
        shoal_base: Optional[str] = None
        if is_morph:
            credential = provider_auth.resolve_provider_credential("morph")
            if credential is None:
                raise RuntimeError("MORPH_API_KEY is required for Morph OSS models on Boat")
            env_lines.append(f"MORPH_API_KEY={credential.key}")
        elif is_reflection:
            credential = provider_auth.resolve_provider_credential("reflection")
            if credential is None:
                raise RuntimeError("REFLECTION_API_KEY is required for Reflection models on Boat")
            env_lines.append(f"REFLECTION_API_KEY={credential.key}")
            model_arg, models_json = reflection_models_json(selected_model)
        elif is_shoal:
            shoal_key = resolve_shoal_api_key(os.environ)
            if not shoal_key:
                raise RuntimeError(
                    "SHOAL_API_KEY (or SYNTH_API_KEY) is required for Shoal v2 models on Boat"
                )
            shoal_base = resolve_shoal_base_url()
            shoal_session_id = resolve_shoal_session_id(fallback=f"{self.run_id}:{tag}")
            env_lines.append(f"SHOAL_API_KEY={shoal_key}")
            env_lines.append(f"SHOAL_BASE_URL={shoal_base}")
            if shoal_session_id:
                env_lines.append(f"SHOAL_SESSION_ID={shoal_session_id}")
            if self.run_id:
                env_lines.append(f"SHOAL_RUN_ID={self.run_id}")
        elif not is_chatgpt:
            raise ValueError(f"Unsupported Boat agent model route {selected_model!r}")
        env_payload = ("\n".join(env_lines) + "\n").encode("utf-8") if env_lines else b""

        try:
            if auth_bytes is not None:
                self._ssh_run(
                    f"umask 077 && cat > {shlex.quote(remote_run)}/bundle/input/auth.json",
                    stdin_bytes=auth_bytes,
                    timeout=30,
                )
            if is_reflection:
                self._ssh_run(
                    f"cat > {shlex.quote(remote_run)}/bundle/input/models.json",
                    stdin_bytes=models_json,
                    timeout=30,
                )
            if is_morph or is_shoal:
                raw_cfg = ""
                for candidate_cfg in (bundle_dir / "config.toml", bundle_dir / "codex.toml"):
                    if candidate_cfg.is_file():
                        raw_cfg = candidate_cfg.read_text(encoding="utf-8")
                        break
                codex_config = morph_codex_config(raw_cfg) if is_morph else inject_shoal_codex_config(
                    raw_cfg,
                    model=selected_model,
                    base_url=shoal_base,
                    session_id=shoal_session_id,
                    run_id=self.run_id,
                    model_catalog_path="/tmp/codex-home/shoal_models.json",
                )
                self._ssh_run(
                    f"cat > {shlex.quote(remote_run)}/bundle/input/config.toml",
                    stdin_bytes=codex_config.encode("utf-8"),
                    timeout=30,
                )
            if is_shoal:
                catalog_json = build_shoal_model_catalog_json((selected_model,))
                self._ssh_run(
                    f"cat > {shlex.quote(remote_run)}/bundle/input/shoal_models.json",
                    stdin_bytes=catalog_json.encode("utf-8"),
                    timeout=30,
                )
            self._ssh_run(
                f"umask 077 && mkdir -p {shlex.quote(remote_run)}/logs/agent {shlex.quote(remote_run)}/logs/verifier && "
                f"cat > {shlex.quote(remote_run)}/secret.env",
                stdin_bytes=env_payload,
                timeout=30,
            )

            codex_provider = " -c " + shlex.quote('model_provider="openai"') if is_chatgpt else ""
            inner_script = (
                "set -uo pipefail\n"
                "mkdir -p /tmp/codex-home /logs/agent /logs/verifier\n"
                "[ -f /bundle/input/config.toml ] && cp /bundle/input/config.toml /tmp/codex-home/config.toml\n"
                "[ -f /bundle/input/shoal_models.json ] && cp /bundle/input/shoal_models.json /tmp/codex-home/shoal_models.json\n"
                "[ -f /bundle/input/auth.json ] && cp /bundle/input/auth.json /tmp/codex-home/auth.json\n"
                f"CODEX_HOME=/tmp/codex-home timeout --signal=TERM --kill-after=15 {int(agent_timeout_sec)} "
                f"codex exec --dangerously-bypass-approvals-and-sandbox --skip-git-repo-check "
                f"--model {shlex.quote(model_arg)} -c model_reasoning_effort={shlex.quote(reasoning_effort)}{codex_provider} "
                f'--json -- "$(cat /bundle/input/instruction.md)" > /logs/agent/codex.txt 2>&1\n'
                "echo $? > /logs/agent/exit_code.txt\n"
                "[ -d /tmp/codex-home/sessions ] && cp -r /tmp/codex-home/sessions /logs/agent/sessions 2>/dev/null || true\n"
            )
            if is_reflection:
                inner_script = (
                    "set -uo pipefail\n"
                    "mkdir -p /tmp/pi-agent /logs/agent /logs/verifier\n"
                    "cp /bundle/input/models.json /tmp/pi-agent/models.json\n"
                    + reflection_script(
                        model=model_arg, effort=reasoning_effort, timeout=int(agent_timeout_sec),
                        instruction="/bundle/input/instruction.md", home="/tmp/pi-agent",
                        logs="/logs/agent",
                    )
                )
            self._ssh_run(
                f"cat > {shlex.quote(remote_run)}/run_inner.sh && chmod +x {shlex.quote(remote_run)}/run_inner.sh",
                stdin_bytes=inner_script.encode("utf-8"),
                timeout=30,
            )

            per_cpus = max(2, min(4, self.vm.vcpu))
            per_mem_gib = max(3, min(6, int(self.vm.memory_gib) - 1))
            verifier_net = "--network=none " if verifier_network_disabled else ""
            docker_cmd = (
                f"docker run --name {shlex.quote(cname_agent)} --rm --cpus {per_cpus} --memory {per_mem_gib}g "
                f"--env-file {shlex.quote(remote_run)}/secret.env "
                f"-v {shlex.quote(remote_run)}/bundle/input:/bundle/input:ro "
                f"-v {shlex.quote(remote_run)}/run_inner.sh:/run_inner.sh:ro "
                f"-v {shlex.quote(remote_run)}/logs:/logs "
                f"{shlex.quote(self.image_tag)} bash /run_inner.sh && "
                f'test "$(cat {shlex.quote(remote_run)}/logs/agent/exit_code.txt)" = 0 && '
                f"docker run --name {shlex.quote(cname_verifier)} --rm {verifier_net}--cpus {per_cpus} --memory {per_mem_gib}g "
                f"-v {shlex.quote(remote_run)}/bundle:/bundle:ro "
                f"-v {shlex.quote(remote_run)}/logs:/logs "
                f"{shlex.quote(self.image_tag)} bash /bundle/tests/test.sh > {shlex.quote(remote_run)}/logs/verifier/test_stdout.txt 2>&1"
            )

            def _mirror_exec(cmd: str) -> tuple[int, str, str]:
                res = self._ssh_run(cmd, timeout=30)
                return (
                    res.returncode,
                    res.stdout.decode("utf-8", errors="replace"),
                    res.stderr.decode("utf-8", errors="replace"),
                )

            log_mirror = start_agent_log_mirror(
                _mirror_exec,
                f"{remote_run}/logs/agent/codex.txt",
                work_dir / "boat_trial" / "agent" / "codex.txt",
                interval_seconds=self.mirror_interval_seconds,
            )
            try:
                self._ssh_run(docker_cmd, timeout=agent_timeout_sec + 420)
            except subprocess.TimeoutExpired:
                wall_s = time.monotonic() - t0
                sb_cost = round((wall_s / 3600.0) * self.vm.usd_per_hour, 6)
                return SandboxExecutionResult(
                    status=SandboxStatus.IN_DOUBT,
                    exit_code=None,
                    score=None,
                    raw_score=None,
                    wall_seconds=wall_s,
                    compute_cost_micros=usd_to_micros(sb_cost),
                    compute_cost_usd=sb_cost,
                    diagnostics=(f"boat:{self.vm.sandbox_id}:{tag} SSH/docker timeout after dispatch (in_doubt)",),
                    metadata=MappingProxyType({"sandbox_provider": "boat", "sandbox_id": self.vm.sandbox_id}),
                )
            finally:
                log_mirror.stop()
        finally:
            cleanup_cmd = (
                f"docker rm -f {shlex.quote(cname_agent)} {shlex.quote(cname_verifier)} >/dev/null 2>&1 || true; "
                f"rm -f {shlex.quote(remote_run)}/secret.env "
                f"{shlex.quote(remote_run)}/bundle/auth.json "
                f"{shlex.quote(remote_run)}/bundle/input/auth.json"
            )
            try:
                self._ssh_run(cleanup_cmd, timeout=30)
            except (subprocess.SubprocessError, OSError, RuntimeError) as cleanup_err:
                self._emit(
                    f"  [boat] WARNING: remote cleanup failed for {remote_run} ({cname_agent}): {cleanup_err}"
                )

        wall_s = time.monotonic() - t0
        local_logs = work_dir / "boat_trial"
        self._download_dir(f"{remote_run}/logs", local_logs, timeout=180)
        verifier_dir = local_logs / "verifier"
        agent_dir = local_logs / "agent"
        in_tok, cache_tok, out_tok = parse_codex_jsonl_tokens(agent_dir / "codex.txt", agent_dir / "sessions")

        llm_cost: Optional[float] = None
        if in_tok is not None and out_tok is not None:
            llm_cost, _, _, _ = estimate_agent_cost_usd(
                {"n_input_tokens": in_tok, "n_cache_tokens": cache_tok or 0, "n_output_tokens": out_tok},
                selected_model,
            )
            self._llm_cost_usd_sum = round((self._llm_cost_usd_sum or 0.0) + llm_cost, 6)

        timed_out = False
        rc_file = agent_dir / "exit_code.txt"
        exit_code: Optional[int] = None
        if rc_file.is_file():
            try:
                exit_code = int(rc_file.read_text(encoding="utf-8").strip())
                timed_out = exit_code == 124
            except ValueError as err:
                self._emit(f"  [boat] WARNING: unparseable exit_code.txt in {rc_file}: {err}")

        score: Optional[float] = None
        reward_txt = verifier_dir / "reward.txt"
        if reward_txt.is_file():
            try:
                val = float(reward_txt.read_text(encoding="utf-8").strip())
                if math.isfinite(val):
                    score = max(0.0, min(1.0, val))
            except ValueError:
                score = None

        status = SandboxStatus.TIMED_OUT if timed_out else (
            SandboxStatus.COMPLETED if exit_code == 0 and score is not None else SandboxStatus.FAILED
        )
        sb_cost = round((wall_s / 3600.0) * self.vm.usd_per_hour, 6)
        artifact_text: Optional[str] = None
        artifact_sha = ""
        for cand_name in ("policy.rs", "solution.patch"):
            cand_path = verifier_dir / cand_name
            if cand_path.is_file():
                raw_bytes = cand_path.read_bytes()
                artifact_sha = hashlib.sha256(raw_bytes).hexdigest()
                artifact_text = raw_bytes.decode("utf-8", errors="replace")
                break

        return SandboxExecutionResult(
            status=status,
            exit_code=exit_code,
            score=score,
            raw_score=(score * 100.0) if score is not None else None,
            wall_seconds=wall_s,
            input_tokens=in_tok,
            cached_tokens=cache_tok,
            output_tokens=out_tok,
            llm_cost_micros=usd_to_micros(llm_cost),
            llm_cost_usd=llm_cost,
            compute_cost_micros=usd_to_micros(sb_cost),
            compute_cost_usd=sb_cost,
            artifact_text=artifact_text,
            artifact_sha256=artifact_sha,
            diagnostics=(
                f"boat/{self.vm.sandbox_id}:{tag} model={selected_model} rc={exit_code} score={score}",
                *(
                    ("Reflection requires Pi in the sandbox image",)
                    if is_reflection and exit_code == 127 else ()
                ),
            ),
            metadata=MappingProxyType(
                {
                    "sandbox_provider": "boat",
                    "sandbox_id": self.vm.sandbox_id,
                    "sandbox_seconds": round(wall_s, 2),
                }
            ),
        )
