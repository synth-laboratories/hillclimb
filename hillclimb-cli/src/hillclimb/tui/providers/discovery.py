"""Secret-safe local provider credential discovery for approval-gated TUI connection.

Scans only documented local workspace `.env` files and standard user config files to find
candidate credentials for a disconnected provider. Raw secrets are NEVER returned to the
LLM or included in `repr()` / `to_dict()` — only redacted previews and source paths are
surfaced for the user's explicit TUI approval modal.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import stat
from typing import Any, Optional

from ...client import HillclimbError
from ...provider_auth import codex_auth_path, resolve_codex_oauth
from .base import ProviderAuthStatus

__all__ = [
    "DiscoveredCredential",
    "discover_local_provider_credential",
    "redact_secret_preview",
]

_PROVIDER_ENV_VARS: dict[str, tuple[str, ...]] = {
    "synth": ("SYNTH_API_KEY", "SHOAL_API_KEY"),
    "morph": ("MORPH_API_KEY",),
    "reflection": ("REFLECTION_API_KEY", "OPENROUTER_API_KEY"),
}


def redact_secret_preview(secret: str) -> str:
    """Return a non-recoverable redacted preview (e.g. `sk-…9f2a`) for approval dialogs."""
    cleaned = secret.strip()
    if len(cleaned) <= 8:
        return "***"
    return f"{cleaned[:3]}…{cleaned[-4:]}"


@dataclass(frozen=True, slots=True)
class DiscoveredCredential:
    """Metadata for a locally discovered provider credential (`raw_secret` hidden from repr/dict)."""

    provider: str
    variable: str
    source_path: str
    redacted_preview: str
    raw_secret: str = field(repr=False)

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "variable": self.variable,
            "source_path": self.source_path,
            "redacted_preview": self.redacted_preview,
        }


def _parse_dotenv_for_vars(path: Path, variables: tuple[str, ...]) -> Optional[tuple[str, str]]:
    if path.is_symlink() or not path.is_file():
        return None
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return None
        chunks: list[bytes] = []
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            chunks.append(chunk)
        text = b"".join(chunks).decode("utf-8", errors="replace")
    except OSError:
        return None
    finally:
        os.close(fd)
    wanted = set(variables)
    found: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, _, val = line.partition("=")
        k = key.strip()
        if k not in wanted:
            continue
        v = val.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in {"'", '"'}:
            v = v[1:-1].strip()
        if v and not any(ch.isspace() for ch in v):
            found[k] = v
    for var in variables:
        if var in found:
            return var, found[var]
    return None


def _candidate_env_files(extra_roots: tuple[Path, ...] = ()) -> list[Path]:
    home = Path.home()
    roots: list[Path] = [Path.cwd(), *extra_roots]
    for candidate_dir in (
        home / "GitHub" / "hillclimb-beta",
        home / "GitHub" / "hillclimb-beta" / "hillclimb-cli",
        home / "GitHub" / "synth-backend",
        home / "GitHub" / "synth-code",
        home / ".hillclimb",
        home / ".synth",
    ):
        if candidate_dir not in roots:
            roots.append(candidate_dir)
    files: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        for name in (".env", ".env.local", ".env.hillclimb"):
            p = (root / name).expanduser()
            if p not in seen:
                seen.add(p)
                files.append(p)
    return files


def discover_local_provider_credential(
    provider_name: str,
    *,
    source_path: Optional[str | Path] = None,
    extra_roots: tuple[Path, ...] = (),
) -> Optional[DiscoveredCredential]:
    """Find a local credential for `provider_name` without leaking the raw secret to callers.

    For `codex`/`chatgpt`, never searches `.env` API keys — only verifies `~/.codex/auth.json`.
    """
    norm = provider_name.strip().lower()
    if norm in {"codex", "chatgpt"}:
        cred = resolve_codex_oauth()
        if cred is None:
            return None
        return DiscoveredCredential(
            provider="codex",
            variable="CODEX_OAUTH",
            source_path=str(codex_auth_path()),
            redacted_preview=redact_secret_preview(cred.key),
            raw_secret=cred.key,
        )
    if norm == "shoal":
        norm = "synth"
    elif norm == "openrouter":
        norm = "reflection"
    variables = _PROVIDER_ENV_VARS.get(norm)
    if not variables:
        raise HillclimbError(f"Unsupported provider for local credential discovery: {provider_name!r}")

    source_text = str(source_path).strip() if source_path is not None else ""
    if source_text:
        raw_explicit = Path(source_text).expanduser()
        if raw_explicit.is_symlink():
            return None
        explicit = raw_explicit.resolve()
        hit = _parse_dotenv_for_vars(explicit, variables)
        if hit is not None:
            var, val = hit
            return DiscoveredCredential(
                provider=norm,
                variable=var,
                source_path=str(explicit),
                redacted_preview=redact_secret_preview(val),
                raw_secret=val,
            )
        return None

    for var in variables:
        env_val = os.environ.get(var, "").strip()
        if env_val and not any(ch.isspace() for ch in env_val):
            return DiscoveredCredential(
                provider=norm,
                variable=var,
                source_path="environment",
                redacted_preview=redact_secret_preview(env_val),
                raw_secret=env_val,
            )

    for candidate in _candidate_env_files(extra_roots=extra_roots):
        hit = _parse_dotenv_for_vars(candidate, variables)
        if hit is not None:
            var, val = hit
            return DiscoveredCredential(
                provider=norm,
                variable=var,
                source_path=str(candidate),
                redacted_preview=redact_secret_preview(val),
                raw_secret=val,
            )
    return None
