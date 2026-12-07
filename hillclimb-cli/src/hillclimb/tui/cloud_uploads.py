"""Synth Cloud file & workspace bundle presigned upload, digest verification, and receipt store.

Implements the authoritative Synth Core `/v1/uploads` and `/v1/files` wire contract
(matching `synth-ai` and `synth-backend/contracts/public/file-limits.json`):
- `POST /v1/uploads` -> direct `PUT <presigned_url>` (no Synth auth header) -> `POST /v1/uploads/{id}/finalize`
- `POST /v1/files` for small inline UTF-8 text (<= 32 KiB)
- `GET /v1/files` for listing committed organization files

Follows SynthStyle:
- Delegates staging, mandatory `PROTECTED_PATH_EXCLUDES`, symlink, and size/count checks to
  `cloud_upload_staging` and re-verifies protected exclusions before any HTTP request.
- Verifies server-returned SHA-256 digests and sizes against local bytes on every file.
- Derives deterministic per-file idempotency keys (`synth-directory.v1`) for safe retries/resume.
- Persists secret-free upload receipts scoped to `$HILLCLIMB_HOME/cloud-uploads` (mode 0700/0600)
  and bound to `backend_url` so cross-backend/cross-tenant receipt reuse fails closed.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NoReturn, Optional

import httpx

from ..client import HillclimbError
from ..tui_synth_v1 import SynthV1Endpoint, is_loopback_url
from .cloud_upload_staging import (
    DEFAULT_EXCLUDES,
    FILE_MAX_BYTES,
    INLINE_CONTENT_MAX_BYTES,
    LAUNCH_MAX_BYTES,
    LAUNCH_MAX_FILES,
    PROTECTED_PATH_EXCLUDES,
    ExcludedCloudPathError,
    StagedBundle,
    StagedFile,
    ensure_cloud_path_not_excluded,
    find_matching_exclude,
    stage_cloud_bundle,
)

__all__ = [
    "DEFAULT_EXCLUDES",
    "ExcludedCloudPathError",
    "FILE_MAX_BYTES",
    "INLINE_CONTENT_MAX_BYTES",
    "LAUNCH_MAX_BYTES",
    "LAUNCH_MAX_FILES",
    "PROTECTED_PATH_EXCLUDES",
    "StagedBundle",
    "StagedFile",
    "UPLOAD_RECEIPT_SCHEMA_VERSION",
    "UploadReceipt",
    "UploadedFileRef",
    "cloud_upload_receipts_dir",
    "derive_file_idempotency_key",
    "ensure_cloud_path_not_excluded",
    "find_matching_exclude",
    "list_remote_cloud_files",
    "load_upload_receipt",
    "save_upload_receipt",
    "stage_cloud_bundle",
    "upload_cloud_bundle",
]

UPLOAD_RECEIPT_SCHEMA_VERSION = "hillclimb.cloud-upload-receipt.v1"
_ALLOWED_SIGNED_PUT_HEADERS = frozenset(
    {"content-type", "x-amz-content-sha256", "if-none-match", "content-length"}
)
_RECEIPT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_UPLOAD_CHUNK_BYTES = 64 * 1024
_UPLOAD_RATE_LIMIT_WAIT_SECONDS = 240
_UPLOAD_RATE_LIMIT_ATTEMPTS = 4


@dataclass(frozen=True, slots=True)
class UploadedFileRef:
    """Finalized, server-verified Cloud file revision reference."""

    path: str
    file_id: str
    revision_id: str
    digest_sha256: str
    size_bytes: int
    media_type: str
    reused: bool = False

    def to_input_file(self) -> dict[str, str]:
        return {
            "file_id": self.file_id,
            "revision_id": self.revision_id,
            "digest_sha256": self.digest_sha256,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "file_id": self.file_id,
            "revision_id": self.revision_id,
            "digest_sha256": self.digest_sha256,
            "size_bytes": self.size_bytes,
            "media_type": self.media_type,
            "reused": self.reused,
        }


@dataclass(frozen=True, slots=True)
class UploadReceipt:
    """Durable, secret-free receipt for an uploaded Cloud bundle."""

    receipt_id: str
    backend_url: str
    idempotency_key: str
    manifest_digest: str
    source_root: str
    created_at: str
    files: tuple[UploadedFileRef, ...]

    @property
    def total_bytes(self) -> int:
        return sum(item.size_bytes for item in self.files)

    def to_input_files(self) -> list[dict[str, str]]:
        return [item.to_input_file() for item in self.files]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": UPLOAD_RECEIPT_SCHEMA_VERSION,
            "receipt_id": self.receipt_id,
            "backend_url": self.backend_url,
            "idempotency_key": self.idempotency_key,
            "manifest_digest": self.manifest_digest,
            "source_root": self.source_root,
            "created_at": self.created_at,
            "file_count": len(self.files),
            "total_bytes": self.total_bytes,
            "files": [item.to_dict() for item in self.files],
        }


def cloud_upload_receipts_dir(base_dir: Optional[Path] = None) -> Path:
    """Return the receipt directory scoped to `base_dir` or `$HILLCLIMB_HOME/cloud-uploads`."""
    if base_dir is not None:
        return base_dir
    home = Path(os.environ.get("HILLCLIMB_HOME", Path.home() / ".hillclimb"))
    return home / "cloud-uploads"


def derive_file_idempotency_key(bundle_idempotency_key: str, relative_path: str) -> str:
    """Derive deterministic per-file Idempotency-Key matching `synth-ai`'s `synth-directory.v1` scheme."""
    return hashlib.sha256(
        b"synth-directory.v1\0"
        + bundle_idempotency_key.encode("utf-8")
        + b"\0"
        + relative_path.encode("ascii")
    ).hexdigest()


def _format_api_error(resp: httpx.Response, *, context: str) -> str:
    detail = resp.text[:240]
    code = ""
    try:
        body = resp.json()
    except ValueError:
        body = None
    if isinstance(body, Mapping):
        code = str(body.get("code") or "").strip()
        parts = [str(body[k]).strip() for k in ("detail", "title", "message") if body.get(k)]
        if parts:
            detail = " · ".join(dict.fromkeys(parts))
    return (
        f"{context}: {code} ({resp.status_code}) · {detail}"
        if code
        else f"{context} failed (HTTP {resp.status_code}): {detail}"
    )


@dataclass(slots=True)
class _UploadRateLimit:
    remaining_wait_seconds: int = _UPLOAD_RATE_LIMIT_WAIT_SECONDS

    def request(self, client: httpx.Client, method: str, path: str, **kwargs: Any) -> httpx.Response:
        for attempt in range(_UPLOAD_RATE_LIMIT_ATTEMPTS):
            response = client.request(method, path, **kwargs)
            if response.status_code != 429 or attempt == _UPLOAD_RATE_LIMIT_ATTEMPTS - 1:
                return response
            retry_after = response.headers.get("Retry-After", "")
            # Core's limiter returns delta seconds and refuses before applying the write.
            if re.fullmatch(r"[0-9]{1,3}", retry_after) is None:
                return response
            delay_seconds = max(1, int(retry_after))
            if delay_seconds > self.remaining_wait_seconds:
                return response
            self.remaining_wait_seconds -= delay_seconds
            time.sleep(delay_seconds)
        raise AssertionError("Upload retry loop must return its final response")


def _verify_file_record(
    record: Mapping[str, Any],
    *,
    staged: StagedFile,
    reused: bool,
) -> UploadedFileRef:
    file_id = str(record.get("file_id") or "").strip()
    revision_id = str(record.get("revision_id") or "").strip()
    digest = str(record.get("digest_sha256") or "").strip().lower()
    size = record.get("size_bytes")
    if not file_id or not revision_id:
        raise HillclimbError(
            f"Cloud upload for {staged.relative_path!r} returned incomplete file identifiers"
        )
    if digest != staged.digest_sha256:
        raise HillclimbError(
            f"Digest mismatch for {staged.relative_path!r}: expected {staged.digest_sha256}, got {digest!r}"
        )
    if size is not None and (isinstance(size, bool) or int(size) != staged.size_bytes):
        raise HillclimbError(
            f"Size mismatch for {staged.relative_path!r}: expected {staged.size_bytes}, got {size!r}"
        )
    return UploadedFileRef(
        path=staged.relative_path,
        file_id=file_id,
        revision_id=revision_id,
        digest_sha256=digest,
        size_bytes=staged.size_bytes,
        media_type=staged.media_type,
        reused=reused,
    )


def _decode_inline_utf8(raw_bytes: bytes) -> Optional[str]:
    """Return decoded UTF-8 text if `raw_bytes` fits Core's inline `POST /v1/files` contract."""
    if len(raw_bytes) > INLINE_CONTENT_MAX_BYTES or b"\x00" in raw_bytes:
        return None
    try:
        return raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _raise_upload_timeout_in_doubt(
    exc: httpx.TimeoutException,
    *,
    operation: str,
    relative_path: str,
    idempotency_key: str,
    committed_files: Sequence[UploadedFileRef] = (),
) -> NoReturn:
    committed_summary = (
        ", ".join(f"{item.path} ({item.file_id})" for item in committed_files)
        if committed_files
        else "none"
    )
    raise HillclimbError(
        f"Cloud upload outcome is in_doubt after upstream timeout during {operation} "
        f"for {relative_path!r} (idempotency_key={idempotency_key}; "
        f"already committed earlier in bundle: {committed_summary}). "
        f"Remote state may have mutated; reconcile or retry with the same idempotency_key: {exc}"
    ) from exc


def _put_grant_expired(put_info: Mapping[str, Any] | None) -> bool:
    if put_info is None or not put_info.get("url"):
        return True
    raw_expires = put_info.get("expires_at")
    if not isinstance(raw_expires, str) or not raw_expires.strip():
        return False
    normalized = re.sub(r"\.(\d{6})\d+", r".\1", raw_expires.strip())
    try:
        expires_at = datetime.fromisoformat(normalized.replace("Z", "+00:00"))
    except ValueError:
        return True
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    return expires_at.timestamp() <= time.time() + 30.0


def _upload_single_staged_file(
    api_client: httpx.Client,
    storage_client: httpx.Client,
    staged: StagedFile,
    *,
    rate_limit: _UploadRateLimit,
    bundle_idempotency_key: str,
    prefer_inline_text: bool = False,
    committed_files: Sequence[UploadedFileRef] = (),
) -> UploadedFileRef:
    file_key = derive_file_idempotency_key(bundle_idempotency_key, staged.relative_path)
    raw_bytes = staged.absolute_path.read_bytes()
    if (
        len(raw_bytes) != staged.size_bytes
        or hashlib.sha256(raw_bytes).hexdigest() != staged.digest_sha256
    ):
        raise HillclimbError(f"File {staged.relative_path!r} changed on disk before upload")

    # Deterministic pre-I/O route selection (zero catch-and-fallback): local loopback
    # Core slots run MinIO on an internal Docker network (http://core-minio:9000), so
    # eligible <=32 KiB UTF-8 text files use Core's explicit POST /v1/files route.
    if prefer_inline_text:
        inline_text = _decode_inline_utf8(raw_bytes)
        if inline_text is not None:
            inline_key = hashlib.sha256(f"inline:{file_key}".encode("ascii")).hexdigest()
            try:
                inline_resp = rate_limit.request(
                    api_client, "POST",
                    "/v1/files",
                    headers={"Idempotency-Key": inline_key},
                    json={
                        "name": staged.relative_path,
                        "media_type": staged.media_type,
                        "content": inline_text,
                    },
                )
            except httpx.TimeoutException as exc:
                _raise_upload_timeout_in_doubt(
                    exc,
                    operation="POST /v1/files",
                    relative_path=staged.relative_path,
                    idempotency_key=inline_key,
                    committed_files=committed_files,
                )
            if inline_resp.status_code not in {200, 201}:
                raise HillclimbError(
                    _format_api_error(inline_resp, context=f"POST /v1/files ({staged.relative_path})")
                )
            inline_doc = inline_resp.json()
            if not isinstance(inline_doc, Mapping):
                raise HillclimbError(
                    f"POST /v1/files returned non-object payload for {staged.relative_path!r}"
                )
            return _verify_file_record(inline_doc, staged=staged, reused=False)

    try:
        create_resp = rate_limit.request(
            api_client, "POST",
            "/v1/uploads",
            headers={"Idempotency-Key": file_key},
            json={
                "name": staged.relative_path,
                "media_type": staged.media_type,
                "size_bytes": staged.size_bytes,
                "digest_sha256": staged.digest_sha256,
            },
        )
    except httpx.TimeoutException as exc:
        _raise_upload_timeout_in_doubt(
            exc,
            operation="POST /v1/uploads",
            relative_path=staged.relative_path,
            idempotency_key=file_key,
            committed_files=committed_files,
        )
    if create_resp.status_code not in {200, 201}:
        raise HillclimbError(
            _format_api_error(create_resp, context=f"POST /v1/uploads ({staged.relative_path})")
        )
    upload_doc = create_resp.json()
    if not isinstance(upload_doc, Mapping):
        raise HillclimbError(
            f"POST /v1/uploads returned non-object payload for {staged.relative_path!r}"
        )

    upload_id = str(upload_doc.get("upload_id") or "").strip()
    if not upload_id:
        raise HillclimbError(f"POST /v1/uploads missing upload_id for {staged.relative_path!r}")

    state = str(upload_doc.get("state") or "").strip().lower()
    if state == "committed" and isinstance(upload_doc.get("file"), Mapping):
        return _verify_file_record(upload_doc["file"], staged=staged, reused=True)

    put_info = upload_doc.get("put") if isinstance(upload_doc.get("put"), Mapping) else None
    if _put_grant_expired(put_info):
        try:
            refresh_resp = rate_limit.request(api_client, "GET", f"/v1/uploads/{upload_id}")
        except httpx.TimeoutException as exc:
            _raise_upload_timeout_in_doubt(
                exc,
                operation=f"GET /v1/uploads/{upload_id}",
                relative_path=staged.relative_path,
                idempotency_key=file_key,
                committed_files=committed_files,
            )
        if refresh_resp.status_code != 200:
            raise HillclimbError(
                _format_api_error(
                    refresh_resp, context=f"GET /v1/uploads/{upload_id} ({staged.relative_path})"
                )
            )
        refreshed = refresh_resp.json()
        if not isinstance(refreshed, Mapping):
            raise HillclimbError(f"GET /v1/uploads/{upload_id} returned non-object payload")
        if str(refreshed.get("state") or "").strip().lower() == "committed" and isinstance(
            refreshed.get("file"), Mapping
        ):
            return _verify_file_record(refreshed["file"], staged=staged, reused=True)
        put_info = refreshed.get("put") if isinstance(refreshed.get("put"), Mapping) else None

    if put_info is None or not isinstance(put_info.get("url"), str) or not put_info["url"].strip():
        raise HillclimbError(
            f"Upload {upload_id} for {staged.relative_path!r} is pending with no presigned PUT URL"
        )

    raw_put_headers = put_info.get("headers") if isinstance(put_info.get("headers"), Mapping) else {}
    put_headers = {
        str(k): str(v)
        for k, v in raw_put_headers.items()
        if str(k).strip().lower() in _ALLOWED_SIGNED_PUT_HEADERS
    }
    try:
        put_resp = storage_client.put(put_info["url"], headers=put_headers, content=raw_bytes)
    except httpx.TimeoutException as exc:
        _raise_upload_timeout_in_doubt(
            exc,
            operation=f"PUT presigned storage ({upload_id})",
            relative_path=staged.relative_path,
            idempotency_key=file_key,
            committed_files=committed_files,
        )
    except httpx.ConnectError as exc:
        parsed_put = httpx.URL(put_info["url"])
        raise HillclimbError(
            f"Presigned storage host {parsed_put.host!r} is unreachable from this host for "
            f"{staged.relative_path!r} ({staged.size_bytes} bytes). Check backend WASABI_ENDPOINT "
            f"(on local Core slots, http://core-minio:9000 is Docker-internal; binary or >32 KiB "
            f"uploads require a host-reachable object store endpoint): {exc}"
        ) from exc
    if put_resp.status_code not in {200, 201, 204, 412}:
        raise HillclimbError(
            f"Storage PUT failed for {staged.relative_path!r} (HTTP {put_resp.status_code}): {put_resp.text[:200]}"
        )

    finalize_key = hashlib.sha256(f"finalize:{file_key}".encode("ascii")).hexdigest()
    try:
        fin_resp = rate_limit.request(
            api_client, "POST",
            f"/v1/uploads/{upload_id}/finalize",
            headers={"Idempotency-Key": finalize_key},
        )
    except httpx.TimeoutException as exc:
        _raise_upload_timeout_in_doubt(
            exc,
            operation=f"POST /v1/uploads/{upload_id}/finalize",
            relative_path=staged.relative_path,
            idempotency_key=finalize_key,
            committed_files=committed_files,
        )
    if fin_resp.status_code not in {200, 201}:
        raise HillclimbError(
            _format_api_error(
                fin_resp, context=f"POST /v1/uploads/{upload_id}/finalize ({staged.relative_path})"
            )
        )
    fin_doc = fin_resp.json()
    if not isinstance(fin_doc, Mapping):
        raise HillclimbError(f"Finalize for {staged.relative_path!r} returned non-object payload")
    file_rec = fin_doc.get("file") if isinstance(fin_doc.get("file"), Mapping) else fin_doc
    if not isinstance(file_rec, Mapping):
        raise HillclimbError(f"Finalize for {staged.relative_path!r} missing file record")
    return _verify_file_record(file_rec, staged=staged, reused=(put_resp.status_code == 412))


def save_upload_receipt(receipt: UploadReceipt, *, receipts_dir: Optional[Path] = None) -> Path:
    """Persist an upload receipt atomically with mode 0600 inside a 0700 directory."""
    if _RECEIPT_ID_RE.fullmatch(receipt.receipt_id) is None:
        raise ValueError(f"Invalid upload receipt_id: {receipt.receipt_id!r}")
    if not isinstance(receipt.backend_url, str) or not receipt.backend_url.strip():
        raise ValueError("UploadReceipt.backend_url must be non-empty")
    target_dir = cloud_upload_receipts_dir(receipts_dir)
    if target_dir.is_symlink():
        raise ValueError(f"Refusing symlinked upload receipts directory: {target_dir}")
    target_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(target_dir, 0o700)
    dest = target_dir / f"{receipt.receipt_id}.json"
    if dest.is_symlink():
        raise ValueError(f"Refusing symlinked upload receipt: {dest}")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{receipt.receipt_id}.", dir=target_dir)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(receipt.to_dict(), handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, dest)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return dest


def load_upload_receipt(receipt_id: str, *, receipts_dir: Optional[Path] = None) -> UploadReceipt:
    """Load a persisted Cloud upload receipt scoped to `receipts_dir` / `$HILLCLIMB_HOME/cloud-uploads`.

    Receipts are bound to the originating `backend_url` and isolated per `HILLCLIMB_HOME`; missing
    lookups report the searched directory without scanning or disclosing receipts from other scopes.
    """
    cleaned = str(receipt_id or "").strip()
    if _RECEIPT_ID_RE.fullmatch(cleaned) is None:
        raise ValueError(f"Invalid bundle_receipt_id: {receipt_id!r}")
    target_dir = cloud_upload_receipts_dir(receipts_dir)
    if target_dir.is_symlink():
        raise ValueError(f"Refusing symlinked upload receipts directory: {target_dir}")
    path = target_dir / f"{cleaned}.json"
    if path.is_symlink():
        raise ValueError(f"Refusing symlinked upload receipt: {path}")
    if not path.is_file():
        raise HillclimbError(
            f"Cloud upload receipt not found: {cleaned!r} "
            f"(searched receipts_dir={str(target_dir)!r}; verify HILLCLIMB_HOME matches the upload "
            f"session or run upload_cloud_files on the active Cloud backend)"
        )
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        raise HillclimbError(f"Failed to read cloud upload receipt {cleaned!r}: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Refusing non-regular upload receipt file: {path}")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(fd, _UPLOAD_CHUNK_BYTES)
            if not chunk:
                break
            chunks.append(chunk)
        doc = json.loads(b"".join(chunks).decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HillclimbError(f"Failed to read cloud upload receipt {cleaned!r}: {exc}") from exc
    finally:
        os.close(fd)
    if not isinstance(doc, Mapping) or not isinstance(doc.get("files"), list):
        raise HillclimbError(f"Malformed cloud upload receipt {cleaned!r}")
    schema_version = doc.get("schema_version")
    if schema_version != UPLOAD_RECEIPT_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported cloud upload receipt schema_version in {cleaned!r}: {schema_version!r} "
            f"(expected {UPLOAD_RECEIPT_SCHEMA_VERSION!r})"
        )
    raw_backend_url = doc.get("backend_url")
    if not isinstance(raw_backend_url, str) or not raw_backend_url.strip():
        raise ValueError(f"Cloud upload receipt {cleaned!r} has missing or empty backend_url")
    backend_url = raw_backend_url.strip().rstrip("/")
    refs: list[UploadedFileRef] = []
    for item in doc["files"]:
        if not isinstance(item, Mapping):
            raise HillclimbError(f"Malformed file entry in receipt {cleaned!r}")
        refs.append(
            UploadedFileRef(
                path=str(item["path"]),
                file_id=str(item["file_id"]),
                revision_id=str(item["revision_id"]),
                digest_sha256=str(item["digest_sha256"]),
                size_bytes=int(item["size_bytes"]),
                media_type=str(item.get("media_type") or "application/octet-stream"),
                reused=bool(item.get("reused", False)),
            )
        )
    return UploadReceipt(
        receipt_id=str(doc.get("receipt_id") or cleaned),
        backend_url=backend_url,
        idempotency_key=str(doc.get("idempotency_key") or ""),
        manifest_digest=str(doc.get("manifest_digest") or ""),
        source_root=str(doc.get("source_root") or ""),
        created_at=str(doc.get("created_at") or ""),
        files=tuple(refs),
    )


def upload_cloud_bundle(
    endpoint: SynthV1Endpoint,
    staged: StagedBundle,
    *,
    idempotency_key: Optional[str] = None,
    api_http_client: Optional[httpx.Client] = None,
    storage_http_client: Optional[httpx.Client] = None,
    receipts_dir: Optional[Path] = None,
) -> tuple[UploadReceipt, Path]:
    """Upload all staged files to `endpoint` via `/v1/uploads`, verify digests, and save receipt."""
    for item in staged.files:
        ensure_cloud_path_not_excluded(
            item.relative_path,
            PROTECTED_PATH_EXCLUDES,
            context="staged file in Cloud bundle",
        )
    if not endpoint.auth_token and api_http_client is None:
        raise HillclimbError(
            f"Cloud API key missing for upload to {endpoint.url!r}. "
            "Export SYNTH_API_KEY (or SYNTH_STAGING_API_KEY / local slot dev-keys.json) before uploading."
        )
    base_url = endpoint.url.rstrip("/")
    idem_key = (
        str(idempotency_key).strip()
        if idempotency_key is not None and str(idempotency_key).strip()
        else f"bundle-{staged.manifest_digest[:24]}"
    )
    if len(idem_key) > 128:
        raise ValueError("idempotency_key must be at most 128 characters")

    owns_api = api_http_client is None
    owns_storage = storage_http_client is None
    api_client = (
        api_http_client
        if api_http_client is not None
        else httpx.Client(
            base_url=base_url,
            headers=endpoint.headers(),
            timeout=max(endpoint.timeout_seconds, 30.0),
        )
    )
    storage_client = (
        storage_http_client
        if storage_http_client is not None
        else httpx.Client(timeout=60.0, follow_redirects=False)
    )
    prefer_inline = is_loopback_url(base_url)
    uploaded: list[UploadedFileRef] = []
    rate_limit = _UploadRateLimit()
    try:
        for item in staged.files:
            uploaded.append(
                _upload_single_staged_file(
                    api_client,
                    storage_client,
                    item,
                    rate_limit=rate_limit,
                    bundle_idempotency_key=idem_key,
                    prefer_inline_text=prefer_inline,
                    committed_files=tuple(uploaded),
                )
            )
    finally:
        if owns_api:
            api_client.close()
        if owns_storage:
            storage_client.close()

    receipt_identity = hashlib.sha256(
        json.dumps([base_url, staged.manifest_digest, idem_key], separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()[:16]
    receipt = UploadReceipt(
        receipt_id=f"bnd_{receipt_identity}",
        backend_url=base_url,
        idempotency_key=idem_key,
        manifest_digest=staged.manifest_digest,
        source_root=str(staged.root),
        created_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        files=tuple(uploaded),
    )
    receipt_path = save_upload_receipt(receipt, receipts_dir=receipts_dir)
    return receipt, receipt_path


def list_remote_cloud_files(
    endpoint: SynthV1Endpoint,
    *,
    limit: int = 50,
    cursor: Optional[str] = None,
    http_client: Optional[httpx.Client] = None,
) -> dict[str, Any]:
    """List committed files on the active Synth Cloud backend (`GET /v1/files`)."""
    if not endpoint.auth_token and http_client is None:
        raise HillclimbError(
            f"Cloud API key missing for {endpoint.url!r}. "
            "Export SYNTH_API_KEY (or SYNTH_STAGING_API_KEY / local slot dev-keys.json) before listing files."
        )
    bounded_limit = max(1, min(100, int(limit)))
    params: dict[str, Any] = {"limit": bounded_limit}
    if cursor and str(cursor).strip():
        params["cursor"] = str(cursor).strip()
    owns = http_client is None
    client = (
        http_client
        if http_client is not None
        else httpx.Client(
            base_url=endpoint.url.rstrip("/"),
            headers=endpoint.headers(),
            timeout=max(endpoint.timeout_seconds, 15.0),
        )
    )
    try:
        try:
            resp = client.get("/v1/files", params=params)
        except httpx.TimeoutException as exc:
            raise HillclimbError(
                f"GET /v1/files timed out against {endpoint.url.rstrip('/')!r}: {exc}"
            ) from exc
        if resp.status_code != 200:
            raise HillclimbError(_format_api_error(resp, context="GET /v1/files"))
        doc = resp.json()
        if not isinstance(doc, Mapping):
            raise HillclimbError("GET /v1/files returned non-object payload")
        items = doc.get("items") if isinstance(doc.get("items"), list) else []
        return {
            "backend_url": endpoint.url.rstrip("/"),
            "count": len(items),
            "has_more": bool(doc.get("has_more", False)),
            "next_cursor": doc.get("next_cursor"),
            "files": [dict(item) for item in items if isinstance(item, Mapping)],
        }
    finally:
        if owns:
            client.close()
