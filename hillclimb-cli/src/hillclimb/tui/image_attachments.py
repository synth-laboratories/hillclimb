"""Load explicit local image attachments for the Pi composer."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from io import BytesIO
import os
from pathlib import Path
import re
import stat
from urllib.parse import unquote, urlsplit

from PIL import Image, ImageOps

MAX_IMAGES = 4
_MAX_FILE_BYTES = 12 * 1024 * 1024
_MAX_INLINE_BYTES = 3 * 1024 * 1024
_MAX_PIXELS = 24_000_000
_MAX_EDGE = 2048
_FORMATS = ("PNG", "JPEG", "WEBP")
_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp"})
_PATH_PREFIX = re.compile(
    r"""^(?P<quote>["']?)(?P<path>(?:file://|/|~/|\.\.?/).*?\.(?:png|jpe?g|webp))(?P=quote)(?P<rest>.*)$""",
    re.IGNORECASE | re.DOTALL,
)
_ESCAPED_PATH_CHAR = re.compile(r"""\\([\s\\'"()\[\]#])""")


@dataclass(frozen=True, slots=True)
class ImageAttachment:
    name: str
    data_url: str = field(repr=False)


def sanitize_attachment_name(raw_name: str) -> str:
    """Normalize Unicode whitespace (e.g. macOS U+202F narrow no-break space) and drop control chars."""
    chars: list[str] = []
    for char in raw_name:
        if char.isspace():
            chars.append(" ")
        elif char.isprintable():
            chars.append(char)
    cleaned = re.sub(r" +", " ", "".join(chars)).strip()
    return cleaned or "image"


def split_image_path(text: str) -> tuple[Path, str] | None:
    """Extract a dragged image path and the following text from the draft."""
    text = text.strip()
    if re.fullmatch(r"[\w.-]+\.(?:png|jpe?g|webp)", text, re.IGNORECASE):
        return Path(text), ""
    if re.match(r"^/[\w-]+\s", text):
        return None
    match = _PATH_PREFIX.match(text)
    if match is None:
        return None
    raw = match["path"]
    if raw.lower().startswith("file://"):
        uri = urlsplit(raw)
        if uri.netloc not in ("", "localhost") or uri.query or uri.fragment:
            raise ValueError("Image attachments require a local file path")
        raw = unquote(uri.path)
    elif match["quote"] != "'":
        raw = _ESCAPED_PATH_CHAR.sub(r"\1", raw)
    return Path(raw).expanduser(), match["rest"].strip()


def load_image_attachment(path: Path) -> ImageAttachment:
    """Snapshot a bounded raster image and strip metadata before upload."""
    if path.suffix.lower() not in _SUFFIXES:
        raise ValueError("Image attachments support PNG, JPEG and WebP")
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
        with os.fdopen(fd, "rb") as image_file:
            if not stat.S_ISREG(os.fstat(image_file.fileno()).st_mode):
                raise ValueError("Image attachment must be a regular file")
            source = image_file.read(_MAX_FILE_BYTES + 1)
    except OSError as exc:
        raise ValueError(f"Could not read image attachment {sanitize_attachment_name(path.name)!r}") from exc
    if len(source) > _MAX_FILE_BYTES:
        raise ValueError("Image attachments must be 12 MiB or smaller")
    try:
        with Image.open(BytesIO(source), formats=_FORMATS) as decoded:
            if decoded.width * decoded.height > _MAX_PIXELS:
                raise ValueError("Image attachments must contain at most 24 million pixels")
            if getattr(decoded, "n_frames", 1) != 1:
                raise ValueError("Image attachments must be still images")
            image = ImageOps.exif_transpose(decoded)
            image.thumbnail((_MAX_EDGE, _MAX_EDGE))
            # A fresh RGB canvas removes EXIF, PNG text chunks, and embedded color profiles.
            clean = Image.new("RGB", image.size, "white")
            rgba = image.convert("RGBA")
            clean.paste(rgba, mask=rgba.getchannel("A"))
            output = BytesIO()
            clean.save(output, format="PNG")
            media_type = "image/png"
            if output.tell() > _MAX_INLINE_BYTES:
                output = BytesIO()
                clean.save(output, format="JPEG", quality=88)
                media_type = "image/jpeg"
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Could not decode image attachment {sanitize_attachment_name(path.name)!r}") from exc
    if output.tell() > _MAX_INLINE_BYTES:
        raise ValueError("Image attachment exceeds the 3 MiB upload limit")
    encoded = base64.b64encode(output.getbuffer()).decode("ascii")
    name = sanitize_attachment_name(path.name)
    return ImageAttachment(name, f"data:{media_type};base64,{encoded}")
