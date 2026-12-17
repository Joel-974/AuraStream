
"""
Image preprocessing and validation for AuraStream.
Validates image format, file size, image integrity and dimensions.
"""

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from PIL import Image, UnidentifiedImageError


ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}

MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_IMAGE_PIXELS = 25_000_000


@dataclass
class PreprocessedImage:
    valid: bool
    filename: str
    size_bytes: int
    width: Optional[int] = None
    height: Optional[int] = None
    error: Optional[str] = None


def preprocess_image_bytes(
    data: bytes,
    filename: str = "image.jpg",
    max_bytes: int = MAX_IMAGE_BYTES,
) -> PreprocessedImage:
    """Validate uploaded image bytes and extract image dimensions."""

    size = len(data) if data else 0
    ext = Path(filename).suffix.lower()

    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        return PreprocessedImage(
            valid=False,
            filename=filename,
            size_bytes=size,
            error=f"Unsupported image extension: {ext}",
        )

    if not data:
        return PreprocessedImage(
            valid=False,
            filename=filename,
            size_bytes=0,
            error="Image payload is empty.",
        )

    if size > max_bytes:
        return PreprocessedImage(
            valid=False,
            filename=filename,
            size_bytes=size,
            error=f"Image exceeds the {max_bytes}-byte size limit.",
        )

    try:
        with Image.open(io.BytesIO(data)) as img:
            if img.format not in ALLOWED_IMAGE_FORMATS:
                raise ValueError("Unsupported actual image format.")

            width, height = img.size

            if width <= 0 or height <= 0:
                raise ValueError("Invalid image dimensions.")

            if width * height > MAX_IMAGE_PIXELS:
                raise ValueError("Image dimensions exceed the pixel limit.")

            img.verify()

        return PreprocessedImage(
            valid=True,
            filename=filename,
            size_bytes=size,
            width=width,
            height=height,
        )

    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as exc:
        return PreprocessedImage(
            valid=False,
            filename=filename,
            size_bytes=size,
            error=f"Invalid or corrupted image: {exc}",
        )
