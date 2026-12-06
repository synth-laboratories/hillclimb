"""Dev-mode Synth Cloud backend discovery and target resolution.

Supports switching the Hillclimb TUI + Pi agent's Synth Cloud endpoint between:
- ``prod`` (``https://api.usesynth.ai``, override via ``SYNTH_PROD_API_BASE_URL``)
- ``staging`` (``https://core-api-staging-staging-acef.up.railway.app``, override via ``SYNTH_STAGING_API_BASE_URL``)
- local Synth Dev slots (``slot1``, ``slot2``, ``slot4``, ``slot5``, ``slot7``, ``platform``, etc.)
- explicit custom ``http://`` / ``https://`` gateway URLs

Follows SynthStyle:
- Zero raw secret material in public dicts, logs, or tool outputs.
- Explicit failure classification on unknown/retired backends, malformed URLs, or missing credentials.
- Bounded subprocess and HTTP timeouts for live discovery/probing.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import re
import subprocess
import tomllib
from typing import Any, Literal, Optional
from urllib.parse import urlsplit

import httpx

from .. import provider_auth
from ..client import HillclimbError
from ..tui_model import RunOrigin
from ..tui_synth_v1 import SynthV1Endpoint, is_loopback_url

__all__ = [
    "PROD_CLOUD_URL",
    "STAGING_CLOUD_URL",
    "CloudBackendKind",
    "CloudBackendResolution",
    "CloudBackendTarget",
    "discover_cloud_backends",
    "env_dev_mode_enabled",
    "format_missing_cloud_credentials_error",
    "identify_cloud_backend",
    "probe_cloud_backend",
    "resolve_cloud_backend",
]

PROD_CLOUD_URL = "https://api.usesynth.ai"
STAGING_CLOUD_URL = "https://core-api-staging-staging-acef.up.railway.app"
_DEFAULT_SLOTCTL_PATH = Path.home() / ".synth-dev" / "bin" / "slotctl"
_DEFAULT_SYNTH_DEV_ROOT = Path.home() / "GitHub" / "synth-dev"
_DEFAULT_STATE_ROOT = Path.home() / "GitHub" / "runtime" / "slot-manager"
_SLOT_NAME_RE = re.compile(r"^(?:platform|slot[0-9]+)$")
_SLOTCTL_TIMEOUT_SECONDS = 2.5
_PROBE_TIMEOUT_SECONDS = 1.5

CloudBackendKind = Literal["prod", "staging", "slot", "custom"]
SlotctlRunner = Callable[[Sequence[str], float], tuple[int, str, str]]


@dataclass(frozen=True, slots=True)
class CloudBackendTarget:
    """Public, secret-free descriptor for a selectable Synth Cloud backend."""

    name: str
    kind: CloudBackendKind
    url: str
    auth_token_env: Optional[str] = None
    slot_id: Optional[str] = None
    slot_phase: Optional[str] = None
    slot_ready: Optional[bool] = None
    slot_owner: Optional[str] = None
    slot_claim_state: Optional[str] = None
    has_credentials: bool = False
    credential_source: Optional[str] = None
    detail: Optional[str] = None
    reachable: Optional[bool] = None
    probe_status: Optional[int] = None
    probe_detail: Optional[str] = None

    def to_public_dict(self, *, active_url: Optional[str] = None, active_name: Optional[str] = None) -> dict[str, Any]:
        """Serialize into a JSON-safe dictionary containing zero secret material."""
        norm_self = self.url.rstrip("/")
        norm_active = active_url.rstrip("/") if active_url else None
        is_active = (active_name == self.name) if active_name else (norm_active == norm_self)
        payload: dict[str, Any] = {
            "name": self.name,
            "kind": self.kind,
            "url": norm_self,
            "active": is_active,
            "has_credentials": self.has_credentials,
            "credential_source": self.credential_source,
        }
        if self.auth_token_env is not None:
            payload["auth_token_env"] = self.auth_token_env
        if self.slot_id is not None:
            payload["slot_id"] = self.slot_id
            payload["slot_phase"] = self.slot_phase
            payload["slot_ready"] = self.slot_ready
            payload["slot_claim_state"] = self.slot_claim_state
            if self.slot_owner:
                payload["slot_owner"] = self.slot_owner
        if self.detail:
            payload["detail"] = self.detail
        if self.reachable is not None:
            payload["reachable"] = self.reachable
        if self.probe_status is not None:
            payload["probe_status"] = self.probe_status
        if self.probe_detail:
            payload["probe_detail"] = self.probe_detail
        return payload


@dataclass(frozen=True, slots=True)
class CloudBackendResolution:
    """Resolved backend target paired with its ready-to-use `SynthV1Endpoint`."""

    target: CloudBackendTarget
    endpoint: SynthV1Endpoint
    auth_token_env: str


def env_dev_mode_enabled(environ: Optional[Mapping[str, str]] = None) -> bool:
    """Return True when `HILLCLIMB_DEV_MODE` explicitly enables dev mode."""
    env = environ if environ is not None else os.environ
    return env.get("HILLCLIMB_DEV_MODE", "").strip().lower() in {"1", "true", "yes", "on"}


def _validate_origin_url(raw: str, *, allow_http: bool, label: str) -> str:
    cleaned = raw.strip().rstrip("/")
    parsed = urlsplit(cleaned)
    valid_scheme = parsed.scheme == "https" or (allow_http and parsed.scheme == "http")
    if (
        not valid_scheme
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.path not in {"", "/"}
    ):
        raise ValueError(f"Invalid {label} origin URL: {raw!r}")
    return cleaned


def _prod_url(environ: Mapping[str, str]) -> str:
    raw = environ.get("SYNTH_PROD_API_BASE_URL", "").strip() or PROD_CLOUD_URL
    return _validate_origin_url(raw, allow_http=False, label="prod cloud")


def _staging_url(environ: Mapping[str, str]) -> str:
    raw = environ.get("SYNTH_STAGING_API_BASE_URL", "").strip() or STAGING_CLOUD_URL
    return _validate_origin_url(raw, allow_http=False, label="staging cloud")


def _default_slotctl_runner(argv: Sequence[str], timeout_s: float) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            list(argv),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except FileNotFoundError as exc:
        return 127, "", str(exc)
    except subprocess.TimeoutExpired:
        return 124, "", f"timed out after {timeout_s:.1f}s"
    except OSError as exc:
        return 1, "", str(exc)


def _slotctl_bin(environ: Mapping[str, str]) -> Path:
    configured = environ.get("SYNTH_SLOTCTL_BIN", "").strip()
    if configured:
        return Path(configured).expanduser()
    return _DEFAULT_SLOTCTL_PATH


def _read_oauth_credentials_token(origin: str, environ: Mapping[str, str]) -> tuple[Optional[str], Optional[str]]:
    configured = environ.get("SYNTH_AUTH_FILE", "").strip()
    path = Path(configured).expanduser() if configured else (Path.home() / ".config" / "synth" / "credentials.json")
    if not path.is_file():
        return None, None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None, None
    if not isinstance(raw, Mapping):
        return None, None
    entry = raw.get(origin.rstrip("/"))
    if not isinstance(entry, Mapping):
        return None, None
    token = str(entry.get("access_token") or entry.get("token") or "").strip()
    if token:
        return token, f"oauth:{path.name}"
    return None, None


def _resolve_prod_token(
    url: str,
    *,
    auth_token_env: Optional[str],
    environ: Mapping[str, str],
    use_provider_auth: bool,
) -> tuple[Optional[str], Optional[str], str]:
    env_name = (auth_token_env or "SYNTH_API_KEY").strip() or "SYNTH_API_KEY"
    env_val = environ.get(env_name, "").strip()
    if env_val:
        return env_val, f"env:{env_name}", env_name
    if use_provider_auth and env_name in {"SYNTH_API_KEY", "SHOAL_API_KEY"}:
        try:
            cred = provider_auth.resolve_key(env_name)
            if cred is not None and cred.key:
                return cred.key, cred.source, env_name
        except ValueError:
            pass
    tok, src = _read_oauth_credentials_token(url, environ)
    if tok:
        return tok, src, env_name
    return None, None, env_name


def _resolve_staging_token(
    url: str,
    *,
    auth_token_env: Optional[str],
    environ: Mapping[str, str],
    require: bool = False,
) -> tuple[Optional[str], Optional[str], str]:
    """Resolve staging credentials strictly from staging sources (never prod `SYNTH_API_KEY`)."""
    if auth_token_env is not None and auth_token_env.strip():
        env_name = auth_token_env.strip()
        env_val = environ.get(env_name, "").strip()
        if env_val:
            return env_val, f"env:{env_name}", env_name
        if require:
            raise HillclimbError(
                f"Missing credentials for staging backend ({url}). "
                f"Checked env var {env_name!r} (production SYNTH_API_KEY is never used for staging). "
                f"Export {env_name}=<key> or SYNTH_STAGING_API_KEY=<key> before launching."
            )
        return None, None, env_name
    staging_val = environ.get("SYNTH_STAGING_API_KEY", "").strip()
    if staging_val:
        return staging_val, "env:SYNTH_STAGING_API_KEY", "SYNTH_STAGING_API_KEY"
    tok, src = _read_oauth_credentials_token(url, environ)
    if tok:
        return tok, src, "SYNTH_STAGING_API_KEY"
    if require:
        raise HillclimbError(
            f"Missing credentials for staging backend ({url}). "
            "Checked env var 'SYNTH_STAGING_API_KEY' and staging OAuth credentials "
            "(production SYNTH_API_KEY is never used for staging). "
            "Export SYNTH_STAGING_API_KEY=<key> before launching."
        )
    return None, None, "SYNTH_STAGING_API_KEY"


def _resolve_slot_token(
    slot_id: str,
    *,
    auth_token_env: Optional[str],
    state_root: Optional[Path],
    environ: Mapping[str, str],
    slotctl_runner: SlotctlRunner,
    allow_slotctl_mint: bool = False,
) -> tuple[Optional[str], Optional[str], str]:
    if auth_token_env is not None and auth_token_env.strip():
        env_name = auth_token_env.strip()
        env_val = environ.get(env_name, "").strip()
        return (env_val, f"env:{env_name}", env_name) if env_val else (None, None, env_name)

    root = state_root or _DEFAULT_STATE_ROOT
    dev_keys_path = root / "slots" / slot_id / "private" / "dev-keys.json"
    if dev_keys_path.is_file():
        try:
            data = json.loads(dev_keys_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = None
        if isinstance(data, Mapping):
            api_key = str(data.get("api_key") or "").strip()
            if api_key:
                return api_key, f"file:dev-keys.json:{slot_id}", "SYNTH_API_KEY"

    if allow_slotctl_mint:
        slotctl = _slotctl_bin(environ)
        if slotctl.is_file() or slotctl_runner is not _default_slotctl_runner:
            rc, out, _ = slotctl_runner([str(slotctl), "dev-keys", slot_id, "--json"], _SLOTCTL_TIMEOUT_SECONDS)
            if rc == 0 and out.strip():
                try:
                    parsed = json.loads(out)
                except json.JSONDecodeError:
                    parsed = None
                if isinstance(parsed, Mapping):
                    dev_keys = parsed.get("dev_keys") if isinstance(parsed.get("dev_keys"), Mapping) else parsed
                    api_key = str(dev_keys.get("api_key") or "").strip() if isinstance(dev_keys, Mapping) else ""
                    if api_key:
                        return api_key, f"slotctl:dev-keys:{slot_id}", "SYNTH_API_KEY"

    return None, None, "SYNTH_API_KEY"


@dataclass(frozen=True, slots=True)
class _SlotConfigEntry:
    slot_id: str
    api_port: int
    state_root: Optional[Path]
    retired: bool = False


def _read_instance_core_api_port(synth_dev_root: Path, slot_id: str) -> Optional[int]:
    """Read non-secret `LOCAL_CORE_API_PORT` from `config/instances/<slot>.env` when declared."""
    env_file = synth_dev_root / "config" / "instances" / f"{slot_id}.env"
    if not env_file.is_file():
        return None
    try:
        for raw_line in env_file.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or not line.startswith("LOCAL_CORE_API_PORT="):
                continue
            val = line.split("=", 1)[1].strip().strip('"').strip("'")
            if val.isdigit() and int(val) > 0:
                return int(val)
    except OSError:
        return None
    return None


def _load_slot_configs(
    *,
    synth_dev_root: Path,
) -> dict[str, _SlotConfigEntry]:
    manifest_path = synth_dev_root / "config" / "local_slots.toml"
    entries: dict[str, _SlotConfigEntry] = {}
    if not manifest_path.is_file():
        return entries
    try:
        manifest = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return entries
    slots_table = manifest.get("slots") if isinstance(manifest, Mapping) else None
    if not isinstance(slots_table, Mapping):
        return entries

    for rel_list, retired in (
        (slots_table.get("slot_files") or (), False),
        (slots_table.get("retired_slot_files") or (), True),
    ):
        if not isinstance(rel_list, list):
            continue
        for rel in rel_list:
            if not isinstance(rel, str):
                continue
            slot_file = synth_dev_root / "config" / rel
            if not slot_file.is_file():
                continue
            try:
                doc = tomllib.loads(slot_file.read_text(encoding="utf-8"))
            except (OSError, tomllib.TOMLDecodeError):
                continue
            slot_id = str(doc.get("id") or "").strip()
            ports = doc.get("ports") if isinstance(doc.get("ports"), Mapping) else {}
            core_port = _read_instance_core_api_port(synth_dev_root, slot_id) if slot_id else None
            py_port = ports.get("python") if isinstance(ports, Mapping) else None
            api_port = (
                core_port
                if core_port is not None
                else (
                    py_port
                    if isinstance(py_port, int) and not isinstance(py_port, bool) and py_port > 0
                    else None
                )
            )
            if not slot_id or api_port is None:
                continue
            raw_state_root = doc.get("state_root")
            parsed_state_root = Path(raw_state_root) if isinstance(raw_state_root, str) and raw_state_root.strip() else None
            entries[slot_id] = _SlotConfigEntry(
                slot_id=slot_id,
                api_port=api_port,
                state_root=parsed_state_root,
                retired=retired,
            )
    return entries


def _query_slotctl_state(
    *,
    environ: Mapping[str, str],
    slotctl_runner: SlotctlRunner,
) -> tuple[list[Mapping[str, Any]], Optional[Path], Optional[str]]:
    slotctl = _slotctl_bin(environ)
    if slotctl_runner is _default_slotctl_runner and not slotctl.is_file():
        return [], None, f"slotctl not found at {slotctl}"

    rc, out, err = slotctl_runner([str(slotctl), "api-get", "/v1/snapshot"], _SLOTCTL_TIMEOUT_SECONDS)
    if rc == 0 and out.strip():
        try:
            doc = json.loads(out)
        except json.JSONDecodeError as exc:
            return [], None, f"invalid slotctl snapshot JSON: {exc}"
        payload = doc.get("payload") if (isinstance(doc, Mapping) and isinstance(doc.get("payload"), Mapping)) else doc
        if isinstance(payload, Mapping) and isinstance(payload.get("slots"), list):
            raw_root = payload.get("authority_repo_root")
            authority_root = Path(raw_root) if isinstance(raw_root, str) and raw_root.strip() else None
            rows = [row for row in payload["slots"] if isinstance(row, Mapping)]
            stale_note = "slot manager snapshot is stale" if payload.get("stale") is True else None
            return rows, authority_root, stale_note

    detail = (err or out).strip()[:160] or f"slotctl api-get /v1/snapshot exited {rc}"
    return [], None, detail


def probe_cloud_backend(
    url: str,
    *,
    auth_token: Optional[str] = None,
    timeout_seconds: float = _PROBE_TIMEOUT_SECONDS,
    http_client: Optional[httpx.Client] = None,
) -> tuple[bool, Optional[int], str]:
    """Probe a Synth Cloud backend's readiness endpoint with a strict timeout."""
    base = url.rstrip("/")
    headers = {"Accept": "application/json"}
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"
    owns = http_client is None
    client = http_client if http_client is not None else httpx.Client(base_url=base, headers=headers, timeout=timeout_seconds)
    try:
        for path in ("/readyz", "/healthz"):
            try:
                resp = client.get(path)
            except httpx.HTTPError as exc:
                return False, None, f"{type(exc).__name__}: {exc}"
            if resp.status_code != 404:
                ok = 200 <= resp.status_code < 300
                return ok, resp.status_code, f"{path} HTTP {resp.status_code}"
        return False, 404, "/readyz and /healthz returned 404"
    finally:
        if owns:
            client.close()


def discover_cloud_backends(
    *,
    environ: Optional[Mapping[str, str]] = None,
    synth_dev_root: Optional[Path] = None,
    state_root: Optional[Path] = None,
    slotctl_runner: Optional[SlotctlRunner] = None,
    probe: bool = False,
    http_client: Optional[httpx.Client] = None,
) -> tuple[tuple[CloudBackendTarget, ...], Optional[str]]:
    """Discover selectable Synth Cloud backends (`prod`, `staging`, and local Synth Dev slots)."""
    env = environ if environ is not None else os.environ
    use_provider_auth = environ is None
    runner = slotctl_runner if slotctl_runner is not None else _default_slotctl_runner

    targets: list[CloudBackendTarget] = []

    prod_url = _prod_url(env)
    prod_tok, prod_src, prod_env = _resolve_prod_token(
        prod_url, auth_token_env=None, environ=env, use_provider_auth=use_provider_auth
    )
    targets.append(
        CloudBackendTarget(
            name="prod",
            kind="prod",
            url=prod_url,
            auth_token_env=prod_env,
            has_credentials=bool(prod_tok),
            credential_source=prod_src,
        )
    )

    staging_url = _staging_url(env)
    stg_tok, stg_src, stg_env = _resolve_staging_token(
        staging_url, auth_token_env=None, environ=env, require=False
    )
    targets.append(
        CloudBackendTarget(
            name="staging",
            kind="staging",
            url=staging_url,
            auth_token_env=stg_env,
            has_credentials=bool(stg_tok),
            credential_source=stg_src,
        )
    )

    live_rows, authority_root, discovery_error = _query_slotctl_state(environ=env, slotctl_runner=runner)
    configured_root = synth_dev_root or (
        Path(env["SYNTH_DEV_ROOT"]).expanduser() if env.get("SYNTH_DEV_ROOT", "").strip() else None
    )
    config_root = configured_root or authority_root or _DEFAULT_SYNTH_DEV_ROOT
    slot_configs = _load_slot_configs(synth_dev_root=config_root)
    if not slot_configs and config_root != _DEFAULT_SYNTH_DEV_ROOT:
        slot_configs = _load_slot_configs(synth_dev_root=_DEFAULT_SYNTH_DEV_ROOT)

    live_by_id: dict[str, Mapping[str, Any]] = {}
    ordered_slot_ids: list[str] = []
    for row in live_rows:
        sid = str(row.get("slot_id") or "").strip()
        if sid:
            live_by_id[sid] = row
            if sid not in ordered_slot_ids:
                ordered_slot_ids.append(sid)
    for sid, cfg in slot_configs.items():
        if not cfg.retired and sid not in ordered_slot_ids:
            ordered_slot_ids.append(sid)

    for sid in ordered_slot_ids:
        row = live_by_id.get(sid)
        cfg = slot_configs.get(sid)
        live_ports = row.get("ports") if (row is not None and isinstance(row.get("ports"), Mapping)) else {}
        live_core_port = live_ports.get("core_api") if isinstance(live_ports, Mapping) else None
        live_py_port = live_ports.get("python") if isinstance(live_ports, Mapping) else None
        port: Optional[int] = (
            live_core_port
            if isinstance(live_core_port, int) and not isinstance(live_core_port, bool) and live_core_port > 0
            else (
                cfg.api_port
                if cfg is not None
                else (
                    live_py_port
                    if isinstance(live_py_port, int) and not isinstance(live_py_port, bool) and live_py_port > 0
                    else None
                )
            )
        )
        if port is None:
            continue

        effective_state_root = state_root or (cfg.state_root if cfg is not None else None) or _DEFAULT_STATE_ROOT
        slot_tok, slot_src, slot_env = _resolve_slot_token(
            sid,
            auth_token_env=None,
            state_root=effective_state_root,
            environ=env,
            slotctl_runner=runner,
        )
        phase = str(row.get("phase") or "unknown") if row is not None else "unknown"
        claim_state = str(row.get("claim_state") or "unknown") if row is not None else None
        owner = str(row.get("owner") or "") or None if row is not None else None
        launch = row.get("launch") if (row is not None and isinstance(row.get("launch"), Mapping)) else {}
        smr_runnable = launch.get("smr_runnable") if isinstance(launch, Mapping) else None
        services = row.get("services") if (row is not None and isinstance(row.get("services"), list)) else ()
        core_api_ready = any(
            isinstance(svc, Mapping)
            and str(svc.get("service") or "") == "core-api"
            and bool(svc.get("ready"))
            for svc in services
        )
        slot_ready = bool(
            smr_runnable is True
            or core_api_ready
            or (smr_runnable is None and phase in ("running", "healthy"))
        )
        detail: Optional[str] = None
        if row is not None:
            avail = row.get("availability") if isinstance(row.get("availability"), Mapping) else {}
            reason = str(avail.get("reason_code") or "").strip()
            if not slot_ready and phase not in ("running", "healthy") and reason:
                detail = f"phase={phase}, {reason}"
            elif not slot_ready and phase not in ("running", "healthy"):
                detail = f"phase={phase}"
            elif not slot_tok:
                detail = f"{phase}, missing dev-keys.json"
        elif discovery_error:
            detail = f"from config ({discovery_error})"

        targets.append(
            CloudBackendTarget(
                name=sid,
                kind="slot",
                url=f"http://127.0.0.1:{port}",
                auth_token_env=slot_env,
                slot_id=sid,
                slot_phase=phase,
                slot_ready=slot_ready,
                slot_owner=owner,
                slot_claim_state=claim_state,
                has_credentials=bool(slot_tok),
                credential_source=slot_src,
                detail=detail,
            )
        )

    if probe:
        probed: list[CloudBackendTarget] = []
        for target in targets:
            tok_for_probe: Optional[str] = None
            if target.kind == "prod":
                tok_for_probe = prod_tok
            elif target.kind == "staging":
                tok_for_probe = stg_tok
            elif target.slot_id is not None:
                cfg = slot_configs.get(target.slot_id)
                eff_root = state_root or (cfg.state_root if cfg is not None else None) or _DEFAULT_STATE_ROOT
                tok_for_probe, _, _ = _resolve_slot_token(
                    target.slot_id,
                    auth_token_env=None,
                    state_root=eff_root,
                    environ=env,
                    slotctl_runner=runner,
                )
            ok, status, pdetail = probe_cloud_backend(
                target.url, auth_token=tok_for_probe, http_client=http_client
            )
            eff_ready = True if (target.kind == "slot" and ok) else target.slot_ready
            probed.append(
                replace(
                    target,
                    slot_ready=eff_ready,
                    reachable=ok,
                    probe_status=status,
                    probe_detail=pdetail,
                )
            )
        targets = probed

    return tuple(targets), discovery_error


def identify_cloud_backend(
    url: Optional[str],
    *,
    backends: Sequence[CloudBackendTarget] = (),
    environ: Optional[Mapping[str, str]] = None,
) -> tuple[Optional[str], Optional[CloudBackendKind]]:
    """Identify the friendly backend name and kind matching an existing cloud URL."""
    if not url or not url.strip():
        return None, None
    norm = url.strip().rstrip("/")
    for target in backends:
        if target.url.rstrip("/") == norm:
            return target.name, target.kind
    env = environ if environ is not None else os.environ
    if norm == _prod_url(env):
        return "prod", "prod"
    if norm == _staging_url(env):
        return "staging", "staging"
    parsed = urlsplit(norm)
    if is_loopback_url(norm) and parsed.port is not None:
        if parsed.port == 8019:
            return "platform", "slot"
        if parsed.port == 41730:
            return "slot7", "slot"
        if 41109 <= parsed.port <= 41909 and (parsed.port - 41009) % 100 == 0:
            slot_num = (parsed.port - 41009) // 100
            return f"slot{slot_num}", "slot"
        if parsed.port in {8081, 8082, 8084, 8088, 8090}:
            port_map = {8081: "slot1", 8082: "slot2", 8084: "slot4", 8088: "slot4", 8090: "slot5"}
            return port_map[parsed.port], "slot"
    return "custom", "custom"


def format_missing_cloud_credentials_error(
    target: CloudBackendTarget,
    *,
    auth_token_env: str,
    state_root: Optional[Path] = None,
) -> str:
    """Build a fail-early operator error naming the exact missing env vars and secret paths."""
    if target.kind == "slot" and target.slot_id:
        slot = target.slot_id
        root = state_root or _DEFAULT_STATE_ROOT
        dev_keys_path = root / "slots" / slot / "private" / "dev-keys.json"
        return (
            f"Missing credentials for local slot {slot!r} ({target.url}). "
            f"Checked env var {auth_token_env!r} and {dev_keys_path}. "
            f"Run `slotctl dev-keys {slot}` or export {auth_token_env}=<key>."
        )
    if target.kind == "staging":
        checked = ", ".join(dict.fromkeys([auth_token_env, "SYNTH_STAGING_API_KEY"]))
        return (
            f"Missing credentials for staging backend ({target.url}). "
            f"Checked env vars [{checked}] and staging OAuth credentials "
            f"(production SYNTH_API_KEY is never used for staging). "
            f"Export {auth_token_env}=<key> before launching."
        )
    checked = ", ".join(dict.fromkeys([auth_token_env, "SYNTH_API_KEY"]))
    return (
        f"Missing credentials for Synth Cloud backend {target.name!r} ({target.url}). "
        f"Checked env vars [{checked}] and ~/.config/synth/api_key. "
        f"Export {auth_token_env}=<key> or run `hillclimb connect synth`."
    )


def resolve_cloud_backend(
    selector: str,
    *,
    auth_token_env: Optional[str] = None,
    environ: Optional[Mapping[str, str]] = None,
    synth_dev_root: Optional[Path] = None,
    state_root: Optional[Path] = None,
    slotctl_runner: Optional[SlotctlRunner] = None,
    require_credentials: bool = False,
) -> CloudBackendResolution:
    """Resolve a backend selector (`prod`, `staging`, `slotN`, `platform`, or URL) into an endpoint."""
    raw = str(selector or "").strip()
    if not raw:
        raise ValueError("Cloud backend selector cannot be empty (use prod, staging, slotN, platform, or a URL)")

    env = environ if environ is not None else os.environ
    use_provider_auth = environ is None
    runner = slotctl_runner if slotctl_runner is not None else _default_slotctl_runner
    low = raw.lower()

    def _build_resolution(
        target: CloudBackendTarget,
        token: Optional[str],
        env_name: str,
        *,
        slot_state_root: Optional[Path] = None,
    ) -> CloudBackendResolution:
        if require_credentials and not token:
            raise HillclimbError(
                format_missing_cloud_credentials_error(
                    target, auth_token_env=env_name, state_root=slot_state_root
                )
            )
        return CloudBackendResolution(
            target=target,
            endpoint=SynthV1Endpoint(url=target.url, origin=RunOrigin.CLOUD_SWARMS, auth_token=token),
            auth_token_env=env_name,
        )

    if low in {"prod", "production"}:
        url = _prod_url(env)
        token, cred_src, env_name = _resolve_prod_token(
            url, auth_token_env=auth_token_env, environ=env, use_provider_auth=use_provider_auth
        )
        return _build_resolution(
            CloudBackendTarget(
                name="prod", kind="prod", url=url, auth_token_env=env_name,
                has_credentials=bool(token), credential_source=cred_src,
            ),
            token, env_name,
        )

    if low in {"staging", "stage"}:
        url = _staging_url(env)
        token, cred_src, env_name = _resolve_staging_token(
            url, auth_token_env=auth_token_env, environ=env, require=True
        )
        return _build_resolution(
            CloudBackendTarget(
                name="staging", kind="staging", url=url, auth_token_env=env_name,
                has_credentials=bool(token), credential_source=cred_src,
            ),
            token, env_name,
        )

    if "://" in raw:
        url = _validate_origin_url(raw, allow_http=True, label="custom cloud")
        name, kind = identify_cloud_backend(url, environ=env)
        resolved_kind: CloudBackendKind = kind or "custom"
        resolved_name = name or "custom"
        slot_state_root: Optional[Path] = None
        slot_id_val: Optional[str] = None
        explicit_env = auth_token_env.strip() if auth_token_env and auth_token_env.strip() else None
        is_plaintext_remote = urlsplit(url).scheme == "http" and not is_loopback_url(url)
        if is_plaintext_remote:
            if explicit_env is None:
                raise HillclimbError(
                    f"Refusing to implicitly attach production SYNTH_API_KEY to plaintext HTTP backend {url!r}. "
                    "Use https:// or pass an explicit auth_token_env override."
                )
            token = env.get(explicit_env, "").strip() or None
            cred_src = f"env:{explicit_env}" if token else None
            resolved_env = explicit_env
        elif resolved_kind == "slot" and name:
            slot_id_val = name
            configured_root = synth_dev_root or (
                Path(env["SYNTH_DEV_ROOT"]).expanduser()
                if env.get("SYNTH_DEV_ROOT", "").strip()
                else _DEFAULT_SYNTH_DEV_ROOT
            )
            slot_configs = _load_slot_configs(synth_dev_root=configured_root)
            slot_cfg = slot_configs.get(name)
            slot_state_root = (
                state_root
                or (slot_cfg.state_root if slot_cfg is not None else None)
                or _DEFAULT_STATE_ROOT
            )
            token, cred_src, resolved_env = _resolve_slot_token(
                name,
                auth_token_env=explicit_env,
                state_root=slot_state_root,
                environ=env,
                slotctl_runner=runner,
                allow_slotctl_mint=require_credentials,
            )
        elif resolved_kind == "staging":
            token, cred_src, resolved_env = _resolve_staging_token(
                url,
                auth_token_env=explicit_env,
                environ=env,
                require=require_credentials,
            )
        else:
            env_name = explicit_env or "SYNTH_API_KEY"
            token, cred_src, resolved_env = _resolve_prod_token(
                url,
                auth_token_env=env_name,
                environ=env,
                use_provider_auth=use_provider_auth,
            )
        return _build_resolution(
            CloudBackendTarget(
                name=resolved_name,
                kind=resolved_kind,
                url=url,
                auth_token_env=resolved_env,
                slot_id=slot_id_val,
                has_credentials=bool(token),
                credential_source=cred_src,
            ),
            token,
            resolved_env,
            slot_state_root=slot_state_root,
        )

    slot_id = low.removeprefix("slot:") if low.startswith("slot:") else low
    if not _SLOT_NAME_RE.match(slot_id):
        raise ValueError(
            f"Unknown Synth Cloud backend {raw!r}; expected 'prod', 'staging', a slot name "
            "(e.g. 'slot1', 'slot2', 'slot4', 'slot5', 'slot7', 'platform'), or an http(s):// URL"
        )

    backends, discovery_error = discover_cloud_backends(
        environ=env,
        synth_dev_root=synth_dev_root,
        state_root=state_root,
        slotctl_runner=runner,
    )
    matched = next((item for item in backends if item.kind == "slot" and item.name == slot_id), None)
    if matched is None:
        configured_root = synth_dev_root or (
            Path(env["SYNTH_DEV_ROOT"]).expanduser() if env.get("SYNTH_DEV_ROOT", "").strip() else _DEFAULT_SYNTH_DEV_ROOT
        )
        slot_configs = _load_slot_configs(synth_dev_root=configured_root)
        cfg = slot_configs.get(slot_id)
        if cfg is not None and cfg.retired:
            raise HillclimbError(f"Slot {slot_id!r} is retired and cannot be selected as a Synth Cloud backend")
        available_slots = [item.name for item in backends if item.kind == "slot"]
        suffix = f" (available slots: {', '.join(available_slots)})" if available_slots else ""
        if discovery_error:
            suffix = f"{suffix} [slot discovery: {discovery_error}]"
        raise HillclimbError(f"Unknown or unconfigured local slot {slot_id!r}{suffix}")

    configured_root = synth_dev_root or (
        Path(env["SYNTH_DEV_ROOT"]).expanduser() if env.get("SYNTH_DEV_ROOT", "").strip() else _DEFAULT_SYNTH_DEV_ROOT
    )
    slot_configs = _load_slot_configs(synth_dev_root=configured_root)
    cfg = slot_configs.get(slot_id)
    effective_state_root = state_root or (cfg.state_root if cfg is not None else None) or _DEFAULT_STATE_ROOT
    token, cred_src, env_name = _resolve_slot_token(
        slot_id,
        auth_token_env=auth_token_env,
        state_root=effective_state_root,
        environ=env,
        slotctl_runner=runner,
        allow_slotctl_mint=True,
    )
    return _build_resolution(
        replace(matched, auth_token_env=env_name, has_credentials=bool(token), credential_source=cred_src),
        token,
        env_name,
        slot_state_root=effective_state_root,
    )
