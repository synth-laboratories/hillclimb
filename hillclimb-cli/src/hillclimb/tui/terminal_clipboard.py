"""Write selected TUI text to a native or terminal clipboard."""

from __future__ import annotations

import base64
import os
import shutil
import subprocess
import sys

from prompt_toolkit.output import Output

_OSC52_MAX_BYTES = 72_000


def copy_terminal_text(text: str, output: Output) -> str:
    """Return the clipboard transport used, or raise if copying failed."""
    if sys.platform == "darwin" and (pbcopy := shutil.which("pbcopy")):
        subprocess.run([pbcopy], input=text.encode("utf-8"), check=True, timeout=3)
        return "native"
    if os.environ.get("WAYLAND_DISPLAY") and (wl_copy := shutil.which("wl-copy")):
        subprocess.run([wl_copy], input=text.encode("utf-8"), check=True, timeout=3)
        return "native"
    if os.environ.get("DISPLAY") and (xclip := shutil.which("xclip")):
        subprocess.run(
            [xclip, "-selection", "clipboard"], input=text.encode("utf-8"),
            check=True, timeout=3,
        )
        return "native"

    data = text.encode("utf-8")
    if len(data) > _OSC52_MAX_BYTES:
        raise ValueError("Selection is too large for terminal clipboard copy")
    encoded = base64.b64encode(data).decode("ascii")
    output.write_raw(f"\x1b]52;c;{encoded}\x07")
    output.flush()
    return "terminal"
