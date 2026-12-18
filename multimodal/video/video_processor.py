"""
Video validation and frame extraction for AuraStream.
Uses OpenCV (cv2) when available; degrades gracefully when not installed.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
MAX_VIDEO_BYTES = 50 * 1024 * 1024  # 50 MB


@dataclass
class ExtractedVideoFrames:
    valid: bool
    filename: str
    size_bytes: int
    frames: List[bytes] = field(default_factory=list)
    error: Optional[str] = None


def validate_video_bytes(
    data: bytes,
    filename: str = "video.mp4",
    max_bytes: int = MAX_VIDEO_BYTES,
) -> ExtractedVideoFrames:
    """Validate video bytes, extension, and size."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        return ExtractedVideoFrames(
            valid=False,
            filename=filename,
            size_bytes=len(data) if data else 0,
            error=f"Unsupported video extension '{ext}'. Allowed: {sorted(ALLOWED_VIDEO_EXTENSIONS)}",
        )

    if not data or len(data) == 0:
        return ExtractedVideoFrames(
            valid=False,
            filename=filename,
            size_bytes=0,
            error="Video payload is empty.",
        )

    if len(data) > max_bytes:
        return ExtractedVideoFrames(
            valid=False,
            filename=filename,
            size_bytes=len(data),
            error=f"Video size ({len(data)} bytes) exceeds limit ({max_bytes} bytes).",
        )

    return ExtractedVideoFrames(valid=True, filename=filename, size_bytes=len(data))
