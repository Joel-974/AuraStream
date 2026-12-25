"""Image integrity validation and perceptual hashing (pHash)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import imagehash
from PIL import Image, UnidentifiedImageError

from authenticity.config import MIN_IMAGE_HEIGHT, MIN_IMAGE_WIDTH


@dataclass(frozen=True)
class ImageAuditInfo:
    exists: bool
    valid: bool
    width: Optional[int] = None
    height: Optional[int] = None
    phash: Optional[str] = None
    error: Optional[str] = None


def inspect_image(
    image_path: str | Path,
    *,
    min_width: int = MIN_IMAGE_WIDTH,
    min_height: int = MIN_IMAGE_HEIGHT,
) -> ImageAuditInfo:
    """Verify image readability, minimum dimensions, and compute 64-bit pHash."""
    path = Path(image_path)
    if not path.is_file():
        return ImageAuditInfo(exists=False, valid=False, error="file_not_found")

    try:
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            width, height = rgb.size
            if width < min_width or height < min_height:
                return ImageAuditInfo(
                    exists=True,
                    valid=False,
                    width=width,
                    height=height,
                    error=f"too_small:{width}x{height}",
                )
            phash_str = str(imagehash.phash(rgb))
            return ImageAuditInfo(
                exists=True,
                valid=True,
                width=width,
                height=height,
                phash=phash_str,
            )
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return ImageAuditInfo(exists=True, valid=False, error=f"decode_error:{exc}")
