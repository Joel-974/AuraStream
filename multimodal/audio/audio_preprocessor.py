"""
Audio preprocessing and validation for AuraStream.
Supports WAV, MP3, OGG, FLAC, and M4A with size limits.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".ogg", ".flac", ".m4a"}
MAX_AUDIO_BYTES = 25 * 1024 * 1024  # 25 MB


@dataclass
class PreprocessedAudio:
    valid: bool
    filename: str
    size_bytes: int
    error: Optional[str] = None


def preprocess_audio_bytes(
    data: bytes,
    filename: str = "audio.wav",
    max_bytes: int = MAX_AUDIO_BYTES,
) -> PreprocessedAudio:
    """Validate audio bytes, extension, and size."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_AUDIO_EXTENSIONS:
        return PreprocessedAudio(
            valid=False,
            filename=filename,
            size_bytes=len(data) if data else 0,
            error=f"Unsupported audio extension '{ext}'. Allowed: {sorted(ALLOWED_AUDIO_EXTENSIONS)}",
        )

    if not data or len(data) == 0:
        return PreprocessedAudio(
            valid=False,
            filename=filename,
            size_bytes=0,
            error="Audio payload is empty.",
        )

    if len(data) > max_bytes:
        return PreprocessedAudio(
            valid=False,
            filename=filename,
            size_bytes=len(data),
            error=f"Audio size ({len(data)} bytes) exceeds limit ({max_bytes} bytes).",
        )

    return PreprocessedAudio(valid=True, filename=filename, size_bytes=len(data))
