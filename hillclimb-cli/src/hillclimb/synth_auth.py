"""First-class Synth OAuth PKCE / RFC 8628 device sign-in and Hillclimb API key checkout.

Mirrors the sign-in ergonomics of Mirror Code, Gemini AGY, and `synth-ai`:
- `hillclimb login` opens browser OAuth PKCE (`https://mcp.usesynth.ai`), stores
  tokens in `~/.config/synth/credentials.json` (`0600`), checks out a scoped
  Hillclimb CLI API key via `POST /v1/hillclimb/auth/checkout-key`, saves it to
  `~/.config/synth/api_key` (`0600`), and verifies `synth/inkling-2-mini` + Swarms.
- `hillclimb login --device` runs RFC 8628 device sign-in for headless/SSH hosts.
- `hillclimb login --api-key` saves a manually supplied `SYNTH_API_KEY`.
"""

from __future__ import annotations

import base64
from collections.abc import Callable, Mapping
from dataclasses import dataclass
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import secrets
import socket
import tempfile
import time
from typing import Any, Optional
from urllib.parse import parse_qs, urlencode, urlparse
import webbrowser

import httpx

from . import provider_auth
from .autoresearch.shoal import resolve_shoal_base_url

__all__ = [
    "DEFAULT_API_BASE_URL",
    "DEFAULT_OAUTH_BASE_URL",
    "DEVICE_CLIENT_ID",
    "DEVICE_GRANT_TYPE",
    "HILLCLIMB_CHECKOUT_PATH",
    "HILLCLIMB_WHOAMI_PATH",
    "INDEX_OAUTH_SCOPES",
    "SynthAuthError",
    "SynthLoginResult",
    "SynthStatusResult",
    "api_key_path",
    "checkout_hillclimb_api_key",
    "credentials_path",
    "login_device",
    "login_pkce",
    "login_synth",
    "logout_synth",
    "requested_oauth_scopes",
    "save_api_key",
    "synth_auth_status",
]

DEFAULT_API_BASE_URL = "https://api.usesynth.ai"
DEFAULT_OAUTH_BASE_URL = "https://mcp.usesynth.ai"
DEVICE_CLIENT_ID = "synth-ai-cli"
DEVICE_GRANT_TYPE = "urn:ietf:params:oauth:grant-type:device_code"
HILLCLIMB_CHECKOUT_PATH = "/v1/hillclimb/auth/checkout-key"
HILLCLIMB_WHOAMI_PATH = "/v1/hillclimb/auth/whoami"
# Must match `synth-ai`'s SDK_OAUTH_SCOPES accepted by `mcp.usesynth.ai` / `mcpoauth`.
_OAUTH_SCOPES = (
    "account:billing:read",
    "account:billing:write",
    "offline_access",
    "user:org:read",
    "synth:read",
    "synth:action",
)
# Index scopes (SYN-6224). Hillclimb runs use Index search, and the checked-out key
# only carries `index:read`/`index:search` when the OAuth grant does. Neither implies
# the other. They are requested only where the OAuth server advertises them in
# `scopes_supported` (Core advertises them once Index is exposed); a Core that does not
# know them answers `invalid_scope`, so they are never requested blindly.
INDEX_OAUTH_SCOPES = ("index:read", "index:search")


def requested_oauth_scopes(meta: Mapping[str, Any]) -> tuple[str, ...]:
    """The OAuth scopes to request: the SDK set plus every advertised Index scope."""
    supported = meta.get("scopes_supported")
    if not isinstance(supported, list):
        return _OAUTH_SCOPES
    return _OAUTH_SCOPES + tuple(scope for scope in INDEX_OAUTH_SCOPES if scope in supported)


class SynthAuthError(RuntimeError):
    """Actionable failure during Synth sign-in, key checkout, or verification."""


@dataclass(frozen=True, slots=True)
class SynthLoginResult:
    api_base: str
    credential_path: Path
    checked_out_key: bool
    key_id: Optional[str] = None
    org_id: Optional[str] = None
    user_id: Optional[str] = None
    verified_shoal: bool = False
    warning: Optional[str] = None


@dataclass(frozen=True, slots=True)
class SynthStatusResult:
    configured: bool
    identity_check: Optional[str] = None
    source: Optional[str] = None
    shoal_verified: bool = False
    org_id: Optional[str] = None
    user_id: Optional[str] = None
    credential_id: Optional[str] = None
    detail: Optional[str] = None


def _resolve_api_base(api_base: Optional[str] = None) -> str:
    raw = (api_base or os.getenv("SYNTH_API_BASE_URL") or DEFAULT_API_BASE_URL).strip().rstrip("/")
    parsed = urlparse(raw)
    if parsed.scheme not in ("https", "http") or not parsed.netloc:
        raise SynthAuthError(f"Invalid Synth API base URL: {raw!r}")
    return raw


def _resolve_oauth_base(api_base: str, oauth_base: Optional[str] = None) -> str:
    raw = (oauth_base or os.getenv("SYNTH_OAUTH_BASE_URL") or "").strip().rstrip("/")
    if raw:
        return raw
    return DEFAULT_OAUTH_BASE_URL if api_base == DEFAULT_API_BASE_URL else api_base


def credentials_path() -> Path:
    configured = os.getenv("SYNTH_AUTH_FILE", "").strip()
    if configured:
        return Path(configured).expanduser()
    return Path.home() / ".config" / "synth" / "credentials.json"


def api_key_path() -> Path:
    configured = os.getenv("SYNTH_API_KEY_FILE", "").strip()
    if configured:
        return Path(configured).expanduser()
    return Path.home() / ".config" / "synth" / "api_key"


def _write_private_atomic(path: Path, content: str) -> Path:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return path


def save_api_key(key: str, *, path: Optional[Path] = None) -> Path:
    cleaned = (key or "").strip()
    if not cleaned:
        raise SynthAuthError("Synth API key cannot be empty")
    target = path or api_key_path()
    return _write_private_atomic(target, cleaned + "\n")


def _save_oauth_record(api_base: str, record: Mapping[str, Any]) -> Path:
    target = credentials_path()
    existing: dict[str, Any] = {}
    if target.is_file():
        try:
            loaded = json.loads(target.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except (OSError, json.JSONDecodeError):
            existing = {}
    existing[api_base] = dict(record)
    return _write_private_atomic(target, json.dumps(existing, indent=2, sort_keys=True) + "\n")


def _discover_oauth(client: httpx.Client, oauth_origin: str) -> dict[str, Any]:
    try:
        resp = client.get(f"{oauth_origin}/.well-known/oauth-authorization-server")
    except httpx.TransportError as exc:
        raise SynthAuthError(f"OAuth discovery failed for {oauth_origin}: {exc}") from exc
    if not resp.is_success:
        raise SynthAuthError(f"OAuth discovery refused (HTTP {resp.status_code})")
    data = resp.json()
    if not isinstance(data, dict) or not data.get("authorization_endpoint") or not data.get("token_endpoint"):
        raise SynthAuthError("OAuth discovery metadata is incomplete")
    return data


def login_pkce(
    *,
    api_base: Optional[str] = None,
    oauth_base: Optional[str] = None,
    timeout: float = 180.0,
    open_browser: bool = True,
    notify: Optional[Callable[[str], None]] = None,
    client: Optional[httpx.Client] = None,
) -> dict[str, Any]:
    """Run browser OAuth 2.0 PKCE S256 sign-in and persist tokens to `~/.config/synth/credentials.json`."""
    resolved_api = _resolve_api_base(api_base)
    resolved_oauth = _resolve_oauth_base(resolved_api, oauth_base)
    state = secrets.token_urlsafe(32)
    verifier = secrets.token_urlsafe(64)
    challenge = (
        base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("utf-8")).digest())
        .decode("ascii")
        .rstrip("=")
    )
    callback_result: dict[str, str] = {}

    class _CallbackHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            if parsed.path != "/callback" or qs.get("state") != [state]:
                self.send_response(400)
                self.end_headers()
                return
            for key in ("code", "error"):
                vals = qs.get(key, [])
                if len(vals) == 1:
                    callback_result[key] = vals[0]
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(b"Synth sign-in complete. You can close this window and return to Hillclimb.\n")

        def log_message(self, format: str, *args: object) -> None:
            del format, args

    owns_client = client is None
    http_client = client or httpx.Client(timeout=30.0, follow_redirects=False)
    try:
        with HTTPServer(("127.0.0.1", 0), _CallbackHandler) as server:
            redirect_uri = f"http://127.0.0.1:{server.server_port}/callback"
            meta = _discover_oauth(http_client, resolved_oauth)
            reg_ep = meta.get("registration_endpoint")
            if not isinstance(reg_ep, str) or not reg_ep:
                raise SynthAuthError("OAuth server missing registration_endpoint")
            reg_resp = http_client.post(
                reg_ep,
                json={
                    "client_name": "Hillclimb CLI",
                    "redirect_uris": [redirect_uri],
                    "grant_types": ["authorization_code", "refresh_token"],
                    "response_types": ["code"],
                    "token_endpoint_auth_method": "none",
                },
            )
            if not reg_resp.is_success:
                raise SynthAuthError(f"OAuth client registration failed (HTTP {reg_resp.status_code})")
            client_id = str(reg_resp.json().get("client_id") or "").strip()
            if not client_id:
                raise SynthAuthError("OAuth client registration returned empty client_id")

            auth_url = (
                str(meta["authorization_endpoint"])
                + "?"
                + urlencode(
                    {
                        "client_id": client_id,
                        "redirect_uri": redirect_uri,
                        "response_type": "code",
                        "code_challenge": challenge,
                        "code_challenge_method": "S256",
                        "state": state,
                        "resource": f"{resolved_oauth}/mcp",
                        "scope": " ".join(requested_oauth_scopes(meta)),
                    }
                )
            )
            if notify:
                notify(f"Opening Synth sign-in in browser: {auth_url}")
            if open_browser:
                webbrowser.open(auth_url)

            deadline = time.monotonic() + timeout
            server.timeout = 1.0
            while not callback_result and time.monotonic() < deadline:
                server.handle_request()
            if "error" in callback_result:
                raise SynthAuthError(f"Synth sign-in refused: {callback_result['error']}")
            code = callback_result.get("code", "")
            if not code:
                raise SynthAuthError("Synth sign-in timed out waiting for browser callback")

            tok_resp = http_client.post(
                str(meta["token_endpoint"]),
                data={
                    "grant_type": "authorization_code",
                    "client_id": client_id,
                    "code": code,
                    "redirect_uri": redirect_uri,
                    "code_verifier": verifier,
                    "resource": f"{resolved_oauth}/mcp",
                },
            )
            if not tok_resp.is_success:
                raise SynthAuthError(f"OAuth token exchange failed (HTTP {tok_resp.status_code})")
            tok = tok_resp.json()
            access_token = str(tok.get("access_token") or "").strip()
            if not access_token:
                raise SynthAuthError("OAuth token response missing access_token")
            record = {
                "access_token": access_token,
                "refresh_token": tok.get("refresh_token"),
                "client_id": client_id,
                "expires_at": time.time() + float(tok.get("expires_in", 3600)),
            }
            _save_oauth_record(resolved_api, record)
            return record
    finally:
        if owns_client:
            http_client.close()


def login_device(
    *,
    api_base: Optional[str] = None,
    oauth_base: Optional[str] = None,
    notify: Optional[Callable[[str], None]] = None,
    client: Optional[httpx.Client] = None,
) -> dict[str, Any]:
    """Run RFC 8628 device sign-in for headless/SSH environments."""
    resolved_api = _resolve_api_base(api_base)
    resolved_oauth = _resolve_oauth_base(resolved_api, oauth_base)
    owns_client = client is None
    http_client = client or httpx.Client(timeout=30.0, follow_redirects=False)
    try:
        meta = _discover_oauth(http_client, resolved_oauth)
        dev_ep = meta.get("device_authorization_endpoint")
        if not isinstance(dev_ep, str) or not dev_ep:
            raise SynthAuthError("OAuth server does not advertise device_authorization_endpoint")
        start = http_client.post(
            dev_ep,
            data={
                "client_id": DEVICE_CLIENT_ID,
                "scope": " ".join(requested_oauth_scopes(meta)),
                "resource": f"{resolved_oauth}/mcp",
            },
        )
        if not start.is_success:
            raise SynthAuthError(f"Device authorization failed (HTTP {start.status_code})")
        body = start.json()
        device_code = str(body.get("device_code") or "").strip()
        user_code = str(body.get("user_code") or "").strip()
        verify_uri = str(body.get("verification_uri_complete") or body.get("verification_uri") or "").strip()
        interval = max(1.0, float(body.get("interval", 5)))
        expires_in = max(30.0, float(body.get("expires_in", 600)))
        if not device_code or not verify_uri:
            raise SynthAuthError("Device authorization response incomplete")
        if notify:
            notify(f"Visit {verify_uri} and enter code: {user_code}")

        deadline = time.monotonic() + expires_in
        while time.monotonic() < deadline:
            time.sleep(interval)
            poll = http_client.post(
                str(meta["token_endpoint"]),
                data={
                    "grant_type": DEVICE_GRANT_TYPE,
                    "client_id": DEVICE_CLIENT_ID,
                    "device_code": device_code,
                    "resource": f"{resolved_oauth}/mcp",
                },
            )
            if poll.is_success:
                tok = poll.json()
                access_token = str(tok.get("access_token") or "").strip()
                if not access_token:
                    raise SynthAuthError("Device token response missing access_token")
                record = {
                    "access_token": access_token,
                    "refresh_token": tok.get("refresh_token"),
                    "client_id": DEVICE_CLIENT_ID,
                    "expires_at": time.time() + float(tok.get("expires_in", 3600)),
                }
                _save_oauth_record(resolved_api, record)
                return record
            err_code = ""
            try:
                err_code = str(poll.json().get("error") or "")
            except ValueError:
                err_code = ""
            if err_code == "authorization_pending":
                continue
            if err_code == "slow_down":
                interval += 5.0
                continue
            raise SynthAuthError(f"Device sign-in failed: {err_code or f'HTTP {poll.status_code}'}")
        raise SynthAuthError("Device sign-in expired before approval")
    finally:
        if owns_client:
            http_client.close()


def checkout_hillclimb_api_key(
    access_token: str,
    *,
    api_base: Optional[str] = None,
    label: Optional[str] = None,
    ttl_days: int = 90,
    client: Optional[httpx.Client] = None,
) -> dict[str, Any]:
    """Check out a scoped Hillclimb CLI API key via `POST /v1/hillclimb/auth/checkout-key`."""
    resolved_api = _resolve_api_base(api_base)
    host_label = (label or socket.gethostname() or "local").strip()[:100]
    owns_client = client is None
    http_client = client or httpx.Client(timeout=20.0, follow_redirects=False)
    try:
        resp = http_client.post(
            f"{resolved_api}{HILLCLIMB_CHECKOUT_PATH}",
            headers={"Authorization": f"Bearer {access_token}"},
            json={"label": host_label, "ttl_days": int(ttl_days)},
        )
    except httpx.TransportError as exc:
        raise SynthAuthError(f"Hillclimb key checkout request failed: {exc}") from exc
    finally:
        if owns_client:
            http_client.close()
    if not resp.is_success:
        raise SynthAuthError(f"Hillclimb key checkout refused (HTTP {resp.status_code})")
    data = resp.json()
    secret = str(data.get("api_key") or "").strip()
    if not secret:
        raise SynthAuthError("Hillclimb key checkout returned empty api_key")
    save_api_key(secret)
    return data


def _verify_shoal(token: str, *, client: Optional[httpx.Client] = None) -> bool:
    url = f"{resolve_shoal_base_url()}/models"
    owns_client = client is None
    http_client = client or httpx.Client(timeout=15.0, follow_redirects=False)
    try:
        resp = http_client.get(url, headers={"Authorization": f"Bearer {token}"})
        return bool(resp.is_success)
    except httpx.TransportError:
        return False
    finally:
        if owns_client:
            http_client.close()


def login_synth(
    *,
    api_base: Optional[str] = None,
    oauth_base: Optional[str] = None,
    device: bool = False,
    api_key: Optional[str] = None,
    label: Optional[str] = None,
    ttl_days: int = 90,
    open_browser: bool = True,
    notify: Optional[Callable[[str], None]] = None,
    client: Optional[httpx.Client] = None,
) -> SynthLoginResult:
    """Sign in to Synth and persist a verified Hillclimb credential."""
    resolved_api = _resolve_api_base(api_base)
    if api_key is not None and api_key.strip():
        saved = save_api_key(api_key.strip())
        verified = _verify_shoal(api_key.strip(), client=client)
        return SynthLoginResult(
            api_base=resolved_api,
            credential_path=saved,
            checked_out_key=False,
            verified_shoal=verified,
        )

    record = (
        login_device(api_base=resolved_api, oauth_base=oauth_base, notify=notify, client=client)
        if device
        else login_pkce(
            api_base=resolved_api,
            oauth_base=oauth_base,
            open_browser=open_browser,
            notify=notify,
            client=client,
        )
    )
    access_token = str(record["access_token"])
    try:
        checked = checkout_hillclimb_api_key(
            access_token,
            api_base=resolved_api,
            label=label,
            ttl_days=ttl_days,
            client=client,
        )
        secret = str(checked["api_key"])
        return SynthLoginResult(
            api_base=resolved_api,
            credential_path=api_key_path(),
            checked_out_key=True,
            key_id=checked.get("key_id"),
            org_id=checked.get("org_id"),
            user_id=checked.get("user_id"),
            verified_shoal=_verify_shoal(secret, client=client),
        )
    except SynthAuthError as exc:
        # OAuth sign-in succeeded even if backend key-checkout route is not yet deployed on target origin.
        return SynthLoginResult(
            api_base=resolved_api,
            credential_path=credentials_path(),
            checked_out_key=False,
            verified_shoal=_verify_shoal(access_token, client=client),
            warning=f"Signed in via OAuth; API key checkout skipped ({exc})",
        )


def logout_synth() -> list[Path]:
    """Remove local Synth CLI credentials (`api_key` and `credentials.json`)."""
    removed: list[Path] = []
    for path in (api_key_path(), credentials_path()):
        if path.is_file():
            path.unlink()
            removed.append(path)
    return removed


def synth_auth_status(
    *,
    api_base: Optional[str] = None,
    check: bool = False,
    client: Optional[httpx.Client] = None,
) -> SynthStatusResult:
    """Return active Synth credential source and optionally verify whoami + Inkling-2-Mini access."""
    cred = provider_auth.resolve_key("SYNTH_API_KEY")
    if cred is None:
        return SynthStatusResult(
            configured=False,
            detail="Not signed in. Run `hillclimb login` or set SYNTH_API_KEY.",
        )
    if not check:
        return SynthStatusResult(configured=True, source=cred.source)

    resolved_api = _resolve_api_base(api_base)
    shoal_ok = _verify_shoal(cred.key, client=client)
    org_id: Optional[str] = None
    user_id: Optional[str] = None
    credential_id: Optional[str] = None
    identity_check = "unavailable"
    owns_client = client is None
    http_client = client or httpx.Client(timeout=15.0, follow_redirects=False)
    try:
        resp = http_client.get(
            f"{resolved_api}{HILLCLIMB_WHOAMI_PATH}",
            headers={"Authorization": f"Bearer {cred.key}"},
        )
        if resp.is_success:
            doc = resp.json()
            if isinstance(doc, dict):
                identity_check = "verified"
                org_id = doc.get("org_id")
                user_id = doc.get("user_id")
                credential_id = doc.get("credential_id")
        elif resp.status_code in (401, 403):
            identity_check = "unauthorized"
    except (httpx.TransportError, ValueError):
        identity_check = "unavailable"
    finally:
        if owns_client:
            http_client.close()

    return SynthStatusResult(
        configured=True,
        identity_check=identity_check,
        source=cred.source,
        shoal_verified=shoal_ok,
        org_id=org_id,
        user_id=user_id,
        credential_id=credential_id,
    )
