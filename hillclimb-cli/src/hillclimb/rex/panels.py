"""Open read-only Hillclimb panels beside their owning Rex terminal."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re
import shutil
import socket
import subprocess
import threading
from uuid import UUID
from typing import Any

from .protocol import format_viewer_pane_label
from .settings import RexPaneSettings

__all__ = [
    "REX_PANEL_VIEWS",
    "RexPanelError",
    "RexPanels",
    "format_rex_pane_label",
]

REX_PANEL_VIEWS: tuple[str, ...] = (
    "events",
    "workers",
    "objectives",
    "research",
    "algorithm",
    "preview",
    "candidates",
    "cards",
    "evidence",
    "boxes",
    "stream",
    "lenses",
    "dashboard",
)
_CAPTURE_BYTES_MAX = 16_384


def _validate_pane_target(view: str, run_id: str) -> None:
    if view not in REX_PANEL_VIEWS or not isinstance(run_id, str):
        raise ValueError("Invalid saved Rex view or run ID")
    if view == "dashboard" and run_id:
        raise ValueError("The operator dashboard is not bound to a run")
    if view != "dashboard" and not run_id.strip():
        raise ValueError("A Rex run view requires a run ID")


def format_rex_pane_label(view: str, run_id: str, *, source_name: str | None = None) -> str:
    """Format a sanitized Rex split/pane label such as `Events · AaIuvepQ`."""
    return format_viewer_pane_label(view, run_id, source_name=source_name)


class RexPanelError(ValueError):
    """A Rex panel operation could not be verified."""


class _BlockMissing(RexPanelError):
    """Rex confirmed that a particular block no longer exists."""


class _UnconfirmedResult(RexPanelError):
    """The request may have reached Rex, but its result could not be decoded."""


@dataclass(frozen=True, slots=True)
class SavedRexPane:
    view: str
    run_id: str
    source_digest: str
    block_id: str
    server_digest: str
    observer_socket: str | None = None
    server_instance_id: str | None = None
    evidence_key: str | None = None

    def __post_init__(self) -> None:
        _validate_pane_target(self.view, self.run_id)
        if any(not isinstance(item, str) or not re.fullmatch(r"[a-f0-9]{64}", item)
               for item in (self.source_digest, self.server_digest)):
            raise ValueError("Invalid saved Rex source or server fingerprint")
        if not isinstance(self.block_id, str) or not re.fullmatch(r"block:[a-zA-Z0-9-]+", self.block_id):
            raise ValueError("Invalid saved Rex block ID")
        if self.observer_socket is not None and (
            not isinstance(self.observer_socket, str) or not Path(self.observer_socket).is_absolute()
        ):
            raise ValueError("Invalid saved Rex observer path")

        if self.server_instance_id is not None:
            try:
                UUID(self.server_instance_id)
            except (AttributeError, TypeError, ValueError) as error:
                raise ValueError("Invalid saved Rex server instance") from error
        if self.evidence_key is not None and not isinstance(self.evidence_key, str):
            raise ValueError("Invalid saved Rex evidence key")


def rex_source_digest(source: str) -> str:
    return sha256(source.encode()).hexdigest()


def observer_is_listening(path: str) -> bool:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(0.15)
        try:
            client.connect(path)
        except OSError:
            return False
        return True


class RexPanels:
    def __init__(self, executable: str, server: str, origin: str) -> None:
        self._command = [executable, "-S", server]
        self._server_digest = rex_source_digest(server)
        self._origin = origin
        self._server_instance_id: str | None = None
        self._blocks: dict[tuple[str, str, str, str], SavedRexPane] = {}
        self._confirmed: set[tuple[str, str, str, str]] = set()
        self._uncertain: set[tuple[str, str, str, str]] = set()
        self._lock = threading.Lock()

    @classmethod
    def discover(cls, *, explain_unavailable: bool = False) -> RexPanels | None:
        origin = os.environ.get("REX_BLOCK", "")
        server = os.environ.get("REX_SERVER", "")
        if not origin.startswith("block:") or not server:
            return None
        bin_dir = os.environ.get("REX_BIN_DIR")
        executable = (shutil.which("rex", path=bin_dir) if bin_dir else None) or shutil.which("rex")
        if executable is None:
            if explain_unavailable:
                raise RexPanelError("The Rex CLI is unavailable. Hillclimb can use embedded panels.")
            return None
        panels = cls(executable, server, origin)
        try:
            if not panels._inspect(origin)["block"].get("window_id"):
                return None
            panels._json("api", "describe", "session.new_split", "--json")
        except (RexPanelError, KeyError, AttributeError) as error:
            if explain_unavailable:
                raise RexPanelError(f"Native Rex panels are unavailable. {error}") from error
            return None
        try:
            instance_id = panels._json("server", "status", "--json").get("instance_id")
            if isinstance(instance_id, str):
                panels._server_instance_id = str(UUID(instance_id))
        except (RexPanelError, ValueError):
            # Older Rex servers can still use observer and terminal process checks.
            pass
        return panels

    def _json(self, *args: str) -> dict[str, Any]:
        try:
            result = subprocess.run(
                [*self._command, *args],
                env={**os.environ, "REX_AUTOSTART": "0"},
                capture_output=True,
                text=True,
                timeout=4,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise _UnconfirmedResult(f"Rex timed out during {args[0]}") from error
        except OSError as error:
            raise RexPanelError(f"Could not contact Rex for {args[0]}") from error
        if result.returncode == 3 and args[:2] == ("block", "inspect"):
            raise _BlockMissing("Rex block is no longer available")
        if result.returncode:
            stderr = result.stderr.lower()
            if "remote control" in stderr and any(word in stderr for word in ("disabled", "denied", "enable", "allow")):
                raise RexPanelError("Enable Remote Control in Rex under Settings → General → Client Info.")
            raise RexPanelError(f"Rex {args[0]} exited with status {result.returncode}")
        try:
            value = json.loads(result.stdout)
        except ValueError as error:
            raise _UnconfirmedResult("Rex did not return valid JSON") from error
        if not isinstance(value, dict):
            raise _UnconfirmedResult("Rex did not return a JSON object")
        return value

    def _inspect(self, block: str) -> dict[str, Any]:
        result = self._json("block", "inspect", block, "--json")
        if not isinstance(result.get("block"), dict):
            raise RexPanelError("Rex did not describe the requested block")
        return result

    def _restored_as_shell(self, block_id: str) -> bool:
        """Recognize a saved pane whose original terminal program has exited."""
        try:
            process = self._json("block", "call", "-b", block_id, "process")
        except RexPanelError:
            return False
        child = process.get("child")
        foreground = process.get("foreground")
        if not isinstance(child, dict) or not isinstance(foreground, dict):
            return process.get("last_exit") is not None and foreground is None
        shell = Path(str(foreground.get("path", ""))).name
        return (
            type(child.get("pid")) is int and child["pid"] == foreground.get("pid")
            and shell in {"zsh", "bash", "fish", "sh", "dash", "ksh", "tcsh", "csh"}
        )

    def open(
        self, *, view: str, run_id: str, source: str, cwd: Path, command: list[str],
        settings: RexPaneSettings | None = None, observer_socket: Path | None = None,
        restoring: bool = False, source_name: str | None = None, evidence_key: str | None = None,
    ) -> dict[str, Any]:
        _validate_pane_target(view, run_id)
        fingerprint = rex_source_digest(source)
        key = (view, run_id, fingerprint, evidence_key or "")
        config = settings or RexPaneSettings()
        relay = str(observer_socket) if observer_socket is not None else None
        with self._lock:
            if key in self._uncertain:
                raise RexPanelError(
                    "Rex could not confirm the earlier split. Check the current tab before retrying."
                )
            origin = self._inspect(self._origin)
            session_id = origin.get("session_id")
            window_id = origin["block"].get("window_id")
            if not isinstance(session_id, str) or not window_id:
                raise RexPanelError("The operator is no longer in a Rex tab")
            pane_label = format_viewer_pane_label(view, run_id, source_name=source_name)
            existing = self._blocks.get(key)
            if existing and existing.server_digest == self._server_digest:
                try:
                    viewer = self._inspect(existing.block_id)["block"]
                except _BlockMissing:
                    pass
                else:
                    if viewer.get("window_id") == window_id:
                        restarted = (
                            self._server_instance_id is not None and existing.server_instance_id is not None
                            and self._server_instance_id != existing.server_instance_id
                        )
                        dead_relay = (
                            existing.observer_socket is not None and existing.observer_socket != relay
                            and not observer_is_listening(existing.observer_socket)
                        )
                        shell_restarted = (
                            restoring and existing.observer_socket is None
                            and (existing.server_instance_id is None or self._server_instance_id is None)
                            and self._restored_as_shell(existing.block_id)
                        )
                        if not (restarted or dead_relay or shell_restarted):
                            self._confirm(key, restoring=restoring)
                            return self._receipt(view, run_id, existing.block_id, reused=True)
                        if viewer.get("label") != pane_label:
                            raise RexPanelError("A saved Rex pane was renamed. Close it before reopening the Hillclimb view.")
                        self._close(existing.block_id)
            try:
                response = self._json(
                    "split", "--json", "-s", session_id, "-b", self._origin,
                    f"--split={config.placement}", f"--ratio={config.size_percent}",
                    f"--focus={'true' if config.focus_on_open and not restoring else 'false'}",
                    "--shell=none", "--cwd", str(cwd), "--label", pane_label,
                    "--", *command,
                )
                block_ids = response.get("block_ids")
                if not isinstance(block_ids, list) or len(block_ids) != 1:
                    raise _UnconfirmedResult("Rex did not return the new panel's block ID")
                block = block_ids[0]
                if not isinstance(block, str) or not block.startswith("block:"):
                    raise _UnconfirmedResult("Rex returned an invalid block ID")
            except _UnconfirmedResult:
                self._uncertain.add(key)
                raise
            self._blocks[key] = SavedRexPane(
                view,
                run_id,
                fingerprint,
                block,
                self._server_digest,
                relay,
                self._server_instance_id,
                evidence_key or None,
            )
            self._confirm(key, restoring=restoring)
        return self._receipt(view, run_id, block, reused=False)

    def _confirm(self, key: tuple[str, str, str, str], *, restoring: bool) -> None:
        self._confirmed.add(key)
        if restoring or ":" not in key[1]:
            return
        # An explicit open adopts the current source for this named run. The old
        # pane may still be open elsewhere, so only remove its saved record.
        for prior in tuple(self._blocks):
            if prior != key and prior[:2] == key[:2] and prior[3] == key[3]:
                del self._blocks[prior]
                self._confirmed.discard(prior)

    def _close(self, block: str) -> None:
        # This CLI mutation has no JSON response. Check a read back before creating its replacement.
        try:
            response = subprocess.run(
                [*self._command, "block", "close", block],
                env={**os.environ, "REX_AUTOSTART": "0"}, capture_output=True, text=True, timeout=4, check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise RexPanelError("Could not confirm the old Rex pane closed") from error
        if response.returncode:
            raise RexPanelError("Could not close the previous Hillclimb pane in Rex")
        try:
            self._inspect(block)
        except _BlockMissing:
            return
        raise RexPanelError("Rex still reports the old Hillclimb pane")

    def remember(self, panes: tuple[SavedRexPane, ...]) -> None:
        with self._lock:
            for pane in panes:
                self._blocks[(pane.view, pane.run_id, pane.source_digest, pane.evidence_key or "")] = pane

    def saved_panes(self, *, prune_closed: bool = False) -> tuple[SavedRexPane, ...]:
        with self._lock:
            if prune_closed:
                for key, pane in tuple(self._blocks.items()):
                    if key not in self._confirmed or pane.server_digest != self._server_digest:
                        continue
                    try:
                        self._inspect(pane.block_id)
                    except _BlockMissing:
                        del self._blocks[key]
                        self._confirmed.discard(key)
                    except RexPanelError:
                        continue
            return tuple(self._blocks.values())

    def list_open(self, *, prune_closed: bool = True) -> list[dict[str, Any]]:
        """Return currently tracked open Hillclimb Rex panes."""
        return [
            {
                "panel": pane.view,
                "run_id": pane.run_id,
                "block_id": pane.block_id,
            }
            for pane in self.saved_panes(prune_closed=prune_closed)
        ]

    def _find_managed_entries(
        self,
        *,
        block_id: str | None = None,
        view: str | None = None,
        run_id: str | None = None,
    ) -> list[tuple[tuple[str, str, str, str], SavedRexPane]]:
        matches: list[tuple[tuple[str, str, str, str], SavedRexPane]] = []
        for key, pane in self._blocks.items():
            if block_id is not None and pane.block_id != block_id:
                continue
            if view is not None and pane.view != view:
                continue
            if run_id is not None and pane.run_id != run_id:
                continue
            matches.append((key, pane))
        return matches

    def capture(
        self,
        *,
        view: str,
        run_id: str,
        source: str,
        evidence_key: str | None = None,
    ) -> dict[str, Any]:
        """Read the bounded visible frame of a confirmed native viewer."""
        _validate_pane_target(view, run_id)
        key = (view, run_id, rex_source_digest(source), evidence_key or "")
        with self._lock:
            pane = self._blocks.get(key)
            if pane is None or key not in self._confirmed:
                raise RexPanelError("Open this panel in a Rex split before capturing it.")
            block = pane.block_id
            try:
                self._inspect(block)
            except _BlockMissing as error:
                del self._blocks[key]
                self._confirmed.discard(key)
                raise RexPanelError("The Hillclimb Rex pane is no longer open.") from error
            if self._json("block", "call", "-b", block, "modes").get("screen") != "alternate":
                raise RexPanelError(
                    "The Hillclimb Rex viewer is not displaying a full-screen frame."
                )
            capture = self._json(
                "block",
                "call",
                "-b",
                block,
                "format",
                json.dumps(
                    {
                        "format": "text",
                        "trim": True,
                        "unwrap": True,
                        "max_bytes": _CAPTURE_BYTES_MAX,
                    }
                ),
            )
            if self._json("block", "call", "-b", block, "modes").get("screen") != "alternate":
                raise RexPanelError(
                    "The Hillclimb Rex viewer stopped while capturing its frame."
                )
            content = capture.get("content")
            if not isinstance(content, str) or len(content.encode()) > _CAPTURE_BYTES_MAX:
                raise RexPanelError("Rex returned an invalid Hillclimb viewer frame.")
            return {
                "block_id": block,
                "text": content,
                "truncated": capture.get("id") is not None or capture.get("eof") is False,
            }

    def close(
        self,
        *,
        block_id: str | None = None,
        view: str | None = None,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        """Close one or more managed Hillclimb Rex panes (never touches foreign user panes)."""
        if block_id is None and view is None and run_id is None:
            raise ValueError("close requires block_id, panel/view, or run_id")
        with self._lock:
            matches = self._find_managed_entries(block_id=block_id, view=view, run_id=run_id)
            if not matches:
                return {
                    "closed": False,
                    "closed_blocks": [],
                    "panel": view,
                    "run_id": run_id,
                    "block_id": block_id,
                }
            closed_blocks: list[str] = []
            for key, pane in matches:
                try:
                    self._inspect(pane.block_id)
                except _BlockMissing:
                    pass
                else:
                    self._close(pane.block_id)
                closed_blocks.append(pane.block_id)
                self._blocks.pop(key, None)
                self._confirmed.discard(key)
            return {
                "closed": True,
                "closed_blocks": closed_blocks,
                "panel": matches[0][1].view if len(matches) == 1 else view,
                "run_id": matches[0][1].run_id if len(matches) == 1 else run_id,
                "block_id": closed_blocks[0] if len(closed_blocks) == 1 else block_id,
            }

    def focus(
        self,
        *,
        block_id: str | None = None,
        view: str | None = None,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        """Focus a managed Hillclimb Rex pane."""
        if block_id is None and view is None and run_id is None:
            raise ValueError("focus requires block_id, panel/view, or run_id")
        with self._lock:
            matches = self._find_managed_entries(block_id=block_id, view=view, run_id=run_id)
            if not matches:
                raise RexPanelError("No matching open Hillclimb Rex pane found.")
            key, pane = matches[-1]
            try:
                self._inspect(pane.block_id)
            except _BlockMissing as error:
                self._blocks.pop(key, None)
                self._confirmed.discard(key)
                raise RexPanelError("The requested Hillclimb Rex pane is no longer open.") from error
            try:
                response = subprocess.run(
                    [*self._command, "block", "focus", pane.block_id],
                    env={**os.environ, "REX_AUTOSTART": "0"},
                    capture_output=True,
                    text=True,
                    timeout=4,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired) as error:
                raise RexPanelError("Could not focus the Hillclimb Rex pane.") from error
            if response.returncode:
                raise RexPanelError("Rex refused to focus the requested pane.")
            return {
                "focused": True,
                "presentation": "rex",
                "block_id": pane.block_id,
                "panel": pane.view,
                "run_id": pane.run_id,
            }

    @staticmethod
    def _receipt(view: str, run_id: str, block: str, *, reused: bool) -> dict[str, Any]:
        return {
            "panel": view,
            "run_id": run_id,
            "presentation": "rex",
            "placement": "split",
            "block_id": block,
            "reused": reused,
        }
