"""Package already-qualified native hillclimb-daemon bytes; never silently invokes cargo."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import runpy
import subprocess
from tempfile import TemporaryDirectory
from pathlib import Path
from typing import Any

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

PLATFORM_TAGS: dict[tuple[str, str], str] = {
    ("Darwin", "arm64"): "macosx_11_0_arm64",
    ("Linux", "x86_64"): "manylinux_2_28_x86_64",
    ("Linux", "aarch64"): "manylinux_2_28_aarch64",
}

AR_SWARM_QUALIFICATION_ENV = "HILLCLIMB_AR_SWARM_QUALIFICATION"

DAEMON_BINARY_ENV = "HILLCLIMB_DAEMON_BINARY"
PLATFORM_TAG_ENV = "HILLCLIMB_PLATFORM_TAG"
SOURCE_COMMIT_ENV = "HILLCLIMB_SOURCE_COMMIT"
NOTICE_FILES = ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.txt", "PROVENANCE.md")


def _verify_optional_receipt(
    binary: Path,
    binary_sha256: str,
    expected_version: str,
    expected_platform: str,
) -> dict[str, Any]:
    receipt_path = Path(f"{binary}.build.json")
    if not receipt_path.exists():
        return {}
    if not receipt_path.is_file():
        raise RuntimeError(f"Native build receipt is not a regular file: {receipt_path}")
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise RuntimeError(f"Failed to parse native build receipt {receipt_path}: {error}") from error
    if not isinstance(receipt, dict):
        raise RuntimeError(f"Native build receipt must be a JSON object: {receipt_path}")

    receipt_sha256 = receipt.get("binary_sha256")
    if not isinstance(receipt_sha256, str) or receipt_sha256 != binary_sha256:
        raise RuntimeError(
            f"Native binary SHA-256 ({binary_sha256}) does not match receipt ({receipt_sha256!r})"
        )

    receipt_version = receipt.get("version")
    if receipt_version is not None:
        accepted_versions = {expected_version, expected_version.replace(".dev", "-dev.")}
        if receipt_version not in accepted_versions:
            raise RuntimeError(
                f"Native receipt version {receipt_version!r} disagrees with Python version {expected_version!r}"
            )

    receipt_platform = receipt.get("platform")
    if receipt_platform is not None and receipt_platform != expected_platform:
        raise RuntimeError(
            f"Native receipt platform {receipt_platform!r} disagrees with wheel platform {expected_platform!r}"
        )

    return receipt


def _git_provenance(repo: Path, receipt: dict[str, Any]) -> tuple[str, bool]:
    try:
        probe = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=repo,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        probe = None
    if probe is not None and probe.returncode == 0 and probe.stdout.strip() == "true":
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True).strip())
        return commit, dirty

    fallback_commit = os.environ.get(SOURCE_COMMIT_ENV) or receipt.get("sourceCommit") or "unavailable"
    return str(fallback_commit), False


def _verify_release_provenance(
    repo: Path, receipt: dict[str, Any], commit: str, dirty: bool, version: str, tag: str,
) -> str:
    if not receipt:
        raise RuntimeError("Release wheels require a native .build.json receipt")
    if dirty or not (repo / ".git").exists():
        raise RuntimeError("Release wheels require a clean Git checkout")
    if receipt.get("sourceCommit") != commit:
        raise RuntimeError("Native receipt sourceCommit disagrees with the checkout")
    if receipt.get("version") != version or receipt.get("platform") != tag:
        raise RuntimeError("Native receipt must pin the release version and platform")
    source_files = subprocess.check_output(["git", "ls-tree", "-rz", "--full-tree", commit], cwd=repo)
    digest = hashlib.sha256(source_files).hexdigest()
    if receipt.get("sourceFilesSha256") != digest:
        raise RuntimeError("Native receipt sourceFilesSha256 disagrees with the tracked source tree")
    return digest


def _verify_linux_abi(binary: Path, tag: str) -> None:
    match = re.fullmatch(r"manylinux_(\d+)_(\d+)_(x86_64|aarch64)", tag)
    if match is None:
        return
    max_glibc = (int(match.group(1)), int(match.group(2)))
    try:
        headers = subprocess.check_output(
            ["readelf", "--file-header", "--version-info", str(binary)],
            text=True, env={**os.environ, "LC_ALL": "C"}, stderr=subprocess.PIPE,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError("Linux release wheels require readelf and an inspectable ELF daemon") from error
    machine = "AArch64" if tag.endswith("aarch64") else "Advanced Micro Devices X86-64"
    if re.search(r"^\s*Machine:\s+" + re.escape(machine) + r"\s*$", headers, re.M) is None:
        raise RuntimeError(f"Native daemon architecture disagrees with {tag}")
    versions = re.findall(r"\bName: GLIBC_(\d+)\.(\d+)", headers)
    if "Name: GLIBC_PRIVATE" in headers or any((int(major), int(minor)) > max_glibc for major, minor in versions):
        raise RuntimeError(f"Native daemon requires GLIBC symbols newer than the {tag} ABI")


def _verify_macos_abi(binary: Path, tag: str) -> None:
    if tag != "macosx_11_0_arm64":
        return
    try:
        load_commands = subprocess.check_output(
            ["otool", "-arch", "arm64", "-l", str(binary)], text=True, stderr=subprocess.PIPE,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError("macOS release wheels require otool and an arm64 Mach-O daemon") from error
    match = re.search(r"^\s*minos (\d+)\.(\d+)(?:\.(\d+))?\s*$", load_commands, re.M)
    if match is None or tuple(int(part or 0) for part in match.groups()) > (11, 0, 0):
        raise RuntimeError("Native daemon deployment target disagrees with macosx_11_0_arm64")


class NativeHook(BuildHookInterface):
    """Hatchling wheel hook bundling pre-qualified hillclimb-daemon native bytes."""

    PLUGIN_NAME = "custom"

    def initialize(self, version: str, build_data: dict[str, Any]) -> None:
        if self.target_name != "wheel" or version == "editable":
            return

        configured = os.environ.get(DAEMON_BINARY_ENV, "").strip()
        if not configured:
            raise RuntimeError(
                f"{DAEMON_BINARY_ENV} must identify the pre-qualified hillclimb-daemon binary"
            )
        binary = Path(configured).expanduser()
        if not binary.is_file():
            raise RuntimeError(
                f"{DAEMON_BINARY_ENV} must point to an existing file: {binary}"
            )

        host = (platform.system(), platform.machine())
        if host not in PLATFORM_TAGS:
            raise RuntimeError(f"Unqualified wheel platform: {host}")
        target_tag = PLATFORM_TAGS[host]
        configured_tag = os.environ.get(PLATFORM_TAG_ENV, "").strip()
        if configured_tag:
            expected_arch = "arm64" if host == ("Darwin", "arm64") else host[1]
            expected_prefix = "macosx_" if host[0] == "Darwin" else "manylinux_"
            if not (configured_tag.startswith(expected_prefix) and configured_tag.endswith(f"_{expected_arch}")):
                raise RuntimeError(f"{PLATFORM_TAG_ENV} {configured_tag!r} disagrees with host {host}")
            target_tag = configured_tag

        binary_sha256 = hashlib.sha256(binary.read_bytes()).hexdigest()
        receipt = _verify_optional_receipt(
            binary,
            binary_sha256,
            self.metadata.version,
            target_tag,
        )

        root = Path(self.root).resolve()
        repo = root.parent if (root.parent / ".git").exists() else root
        source_commit, source_dirty = _git_provenance(repo, receipt)

        manifest_payload: dict[str, Any] = {
            "version": self.metadata.version,
            "sha256": binary_sha256,
            "sourceCommit": source_commit,
            "sourceDirty": source_dirty,
            "platform": target_tag,
        }
        channel = os.environ.get("HILLCLIMB_BUILD_CHANNEL", "").strip().lower()
        if channel:
            if channel not in {"dev", "nightly", "release"}:
                raise RuntimeError(f"Unsupported HILLCLIMB_BUILD_CHANNEL: {channel!r}")
            manifest_payload["channel"] = channel
        gate_data: bytes | None = None
        gate_filename: str | None = None
        if channel == "release":
            manifest_payload["sourceFilesSha256"] = _verify_release_provenance(
                repo, receipt, source_commit, source_dirty, self.metadata.version, target_tag,
            )
            _verify_linux_abi(binary.resolve(), target_tag)
            _verify_macos_abi(binary.resolve(), target_tag)
            release_profile = runpy.run_path(
                str(root / "src/hillclimb/release_profile.py")
            )
            profile = release_profile["RELEASE_PROFILES"].get(self.metadata.version)
            if profile is None:
                raise RuntimeError(f"No native release profile for Hillclimb {self.metadata.version}")
            configured_gate = os.environ.get(AR_SWARM_QUALIFICATION_ENV, "").strip()
            receipt_gate = receipt.get("arSwarmQualificationSha256")
            if configured_gate:
                gate = Path(configured_gate).expanduser().resolve()
                with gate.open("rb") as stream:
                    gate_data = stream.read(release_profile["AR_GATE_BYTES_MAX"] + 1)
                gate_digest = hashlib.sha256(gate_data).hexdigest()
                if receipt_gate != gate_digest:
                    raise RuntimeError("Native build and wheel require the same AR-SWARM promotion evidence")
                manifest_payload["arSwarmQualificationSha256"] = gate_digest
                gate_filename = release_profile["AR_GATE_FILENAME"]
            elif receipt_gate is not None:
                raise RuntimeError(
                    f"Native receipt binds AR-SWARM promotion evidence; set {AR_SWARM_QUALIFICATION_ENV}"
                )
            release_profile["validate_release_manifest"](
                {**manifest_payload, "algorithms": list(profile[1])}, gate=gate_data,
            )
            manifest_payload["algorithmStatus"] = dict(
                release_profile["RELEASE_STATUS"][self.metadata.version]
            )
            expected_algorithms = list(profile[1])
            capabilities = json.loads(subprocess.check_output(
                [str(binary.resolve()), "capabilities"], timeout=10,
            ))
            if capabilities.get("algorithms") != expected_algorithms:
                raise RuntimeError(f"Native release algorithms must be {expected_algorithms}")
            if capabilities.get("algorithm_status") != manifest_payload["algorithmStatus"]:
                raise RuntimeError(
                    f"Native release algorithm status must be {manifest_payload['algorithmStatus']}"
                )
            manifest_payload["algorithms"] = capabilities["algorithms"]
            helper = binary.with_name("hillclimb-self-trial-mcp")
            _verify_linux_abi(helper.resolve(), target_tag)
            _verify_macos_abi(helper.resolve(), target_tag)
            with helper.open("rb") as stream:
                helper_digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if helper_digest != receipt.get("self_trial_sha256"):
                raise RuntimeError("Native self-trial MCP helper disagrees with its build receipt")
            manifest_payload["self_trial_sha256"] = helper_digest
            build_data.setdefault("force_include", {})[str(helper)] = "hillclimb/native/" + helper.name
        kernel_inputs = receipt.get("kernel_inputs")
        if isinstance(kernel_inputs, dict) and isinstance(kernel_inputs.get("sha256"), str):
            manifest_payload["kernelInputsSha256"] = kernel_inputs["sha256"]

        self._manifest_dir = TemporaryDirectory(prefix="hillclimb-wheel-")
        manifest_path = Path(self._manifest_dir.name) / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest_payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        build_data["pure_python"] = False
        build_data["tag"] = f"py3-none-{target_tag}"
        force_include = build_data.setdefault("force_include", {})
        force_include[str(binary.resolve())] = "hillclimb/native/hillclimb-daemon"
        force_include[str(manifest_path)] = "hillclimb/native/manifest.json"
        if gate_data is not None and gate_filename is not None:
            staged_gate = manifest_path.with_name(gate_filename)
            staged_gate.write_bytes(gate_data)
            force_include[str(staged_gate)] = "hillclimb/native/" + gate_filename
        for notice_name in NOTICE_FILES:
            for candidate in (repo / notice_name, repo / "docs" / notice_name):
                if candidate.is_file():
                    force_include[str(candidate)] = f"hillclimb/notices/{notice_name}"
                    break

    def finalize(self, version: str, build_data: dict[str, Any], artifact_path: str) -> None:
        manifest_dir = getattr(self, "_manifest_dir", None)
        if manifest_dir is not None:
            manifest_dir.cleanup()
