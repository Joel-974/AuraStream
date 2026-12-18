
"""
Lightweight local filesystem multimedia storage and validation for AuraStream.
Streams uploads in fixed-size chunks, computes SHA-256 checksums incrementally,
validates actual file signatures, and supports safe rollback deletion.
"""

import hashlib
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Set, Tuple

from fastapi import UploadFile

from database.config import MediaStorageSettings, get_media_storage_settings


class MediaStorageError(Exception):
    """Base exception for multimedia validation and storage failures."""


class MediaValidationError(MediaStorageError):
    """Raised when media descriptors or file signatures are invalid."""


class MediaTooLargeError(MediaStorageError):
    """Raised when an uploaded file exceeds the configured maximum size."""


ALLOWED_MEDIA_SPECS: Dict[str, Dict[str, Set[str]]] = {
    "image": {
        ".jpg": {"image/jpeg", "image/jpg"},
        ".jpeg": {"image/jpeg", "image/jpg"},
        ".png": {"image/png"},
        ".webp": {"image/webp"},
        ".gif": {"image/gif"},
    },
    "audio": {
        ".wav": {"audio/wav", "audio/x-wav", "audio/wave"},
        ".mp3": {"audio/mpeg", "audio/mp3"},
        ".ogg": {"audio/ogg", "application/ogg"},
        ".webm": {"audio/webm"},
        ".m4a": {"audio/mp4", "audio/x-m4a", "audio/m4a"},
        ".aac": {"audio/aac", "audio/x-aac"},
    },
    "video": {
        ".mp4": {"video/mp4"},
        ".webm": {"video/webm"},
        ".mov": {"video/quicktime"},
        ".avi": {"video/x-msvideo", "video/avi"},
        ".mkv": {"video/x-matroska"},
    },
}

_SAFE_SEGMENT_RE = re.compile(r"[^A-Za-z0-9._-]")
_MEDIA_SUBDIRS: Dict[str, str] = {
    "image": "images",
    "audio": "audio",
    "video": "video",
}


@dataclass(frozen=True)
class StoredMediaFile:
    """Metadata describing a validated file stored on the local filesystem."""

    media_type: str
    mime_type: str
    original_filename: str
    storage_backend: str
    storage_uri: str
    absolute_path: Path
    file_size_bytes: int
    checksum_sha256: str


def _normalize_mime_type(content_type: Optional[str]) -> str:
    if not content_type:
        return ""
    return content_type.split(";", 1)[0].strip().lower()


def _sanitize_segment(value: str) -> str:
    cleaned = _SAFE_SEGMENT_RE.sub("_", value.strip())
    if not cleaned or cleaned in {".", ".."}:
        raise MediaValidationError(
            "Invalid report identifier for media storage path."
        )
    return cleaned


def validate_media_descriptor(
    filename: Optional[str],
    content_type: Optional[str],
    media_type: Optional[str] = None,
) -> Tuple[str, str, str, str]:
    """Validate filename, extension, MIME type, and media category."""

    original_filename = Path(filename or "").name.strip()

    if not original_filename:
        raise MediaValidationError(
            "Uploaded file must include a valid filename."
        )

    ext = Path(original_filename).suffix.lower()

    if not ext:
        raise MediaValidationError(
            "Uploaded file must include a supported file extension."
        )

    mime_type = _normalize_mime_type(content_type)

    if not mime_type:
        raise MediaValidationError(
            "Uploaded file must include a valid MIME content type."
        )

    resolved_type: Optional[str] = None

    if media_type is not None:
        normalized_type = media_type.strip().lower()

        if normalized_type not in ALLOWED_MEDIA_SPECS:
            raise MediaValidationError(
                f"Unsupported media_type '{media_type}'. "
                "Expected one of: image, audio, video."
            )

        resolved_type = normalized_type

    else:
        for candidate_type, ext_map in ALLOWED_MEDIA_SPECS.items():
            if ext in ext_map and mime_type in ext_map[ext]:
                resolved_type = candidate_type
                break

        if resolved_type is None:
            raise MediaValidationError(
                f"Unsupported media file combination "
                f"(extension '{ext}', MIME '{mime_type}')."
            )

    allowed_exts = ALLOWED_MEDIA_SPECS[resolved_type]

    if ext not in allowed_exts:
        raise MediaValidationError(
            f"File extension '{ext}' is not supported "
            f"for media_type '{resolved_type}'."
        )

    if mime_type not in allowed_exts[ext]:
        raise MediaValidationError(
            f"MIME type '{mime_type}' does not match "
            f"extension '{ext}' for media_type '{resolved_type}'."
        )

    return resolved_type, mime_type, original_filename, ext


def validate_file_signature(
    header: bytes,
    media_type: str,
    ext: str,
) -> None:
    """
    Validate file magic bytes against the declared media category
    and extension.

    This checks file format signatures, not whether the entire file
    is structurally valid or free from malicious content.
    """

    valid = False

    if media_type == "image":
        if ext in {".jpg", ".jpeg"}:
            valid = header.startswith(b"\xff\xd8\xff")

        elif ext == ".png":
            valid = header.startswith(b"\x89PNG\r\n\x1a\n")

        elif ext == ".gif":
            valid = header.startswith((b"GIF87a", b"GIF89a"))

        elif ext == ".webp":
            valid = (
                len(header) >= 12
                and header[:4] == b"RIFF"
                and header[8:12] == b"WEBP"
            )

    elif media_type == "audio":
        if ext == ".wav":
            valid = (
                len(header) >= 12
                and header[:4] == b"RIFF"
                and header[8:12] == b"WAVE"
            )

        elif ext == ".mp3":
            valid = (
                header.startswith(b"ID3")
                or (
                    len(header) >= 2
                    and header[0] == 0xFF
                    and (header[1] & 0xE0) == 0xE0
                )
            )

        elif ext == ".ogg":
            valid = header.startswith(b"OggS")

        elif ext == ".webm":
            valid = header.startswith(b"\x1a\x45\xdf\xa3")

        elif ext == ".m4a":
            valid = (
                len(header) >= 8
                and header[4:8] == b"ftyp"
            )

        elif ext == ".aac":
            valid = (
                len(header) >= 2
                and header[0] == 0xFF
                and (header[1] & 0xF6) == 0xF0
            )

    elif media_type == "video":
        if ext in {".mp4", ".mov"}:
            valid = (
                len(header) >= 12
                and header[4:8] == b"ftyp"
            )

            if valid and ext == ".mov":
                brand = header[8:12]
                valid = brand == b"qt  "

        elif ext == ".avi":
            valid = (
                len(header) >= 12
                and header[:4] == b"RIFF"
                and header[8:12] == b"AVI "
            )

        elif ext in {".webm", ".mkv"}:
            valid = header.startswith(b"\x1a\x45\xdf\xa3")

    if not valid:
        raise MediaValidationError(
            "Uploaded file content does not match its declared "
            f"media type or extension ({media_type}, {ext})."
        )


class LocalMediaStorage:
    """Stores validated disaster report media files locally."""

    storage_backend = "local"

    def __init__(
        self,
        settings: Optional[MediaStorageSettings] = None,
    ):
        self.settings = settings or get_media_storage_settings()

    def _resolve_target_path(
        self,
        safe_report_id: str,
        media_type: str,
        ext: str,
    ) -> Tuple[Path, str]:

        storage_root = self.settings.storage_root.resolve()
        stored_name = f"{uuid.uuid4().hex}{ext}"

        subdir = _MEDIA_SUBDIRS.get(media_type, media_type)
        rel_path = Path(subdir) / safe_report_id / stored_name
        abs_path = (storage_root / rel_path).resolve()

        if not abs_path.is_relative_to(storage_root):
            raise MediaValidationError(
                "Resolved media path escapes configured storage root."
            )

        abs_path.parent.mkdir(parents=True, exist_ok=True)

        return abs_path, rel_path.as_posix()

    def save_upload(
        self,
        report_id: str,
        upload_file: UploadFile,
        media_type: Optional[str] = None,
    ) -> StoredMediaFile:
        """
        Stream an upload to disk, enforce its size limit,
        validate its signature, and compute its SHA-256 checksum.
        """

        resolved_type, mime_type, original_filename, ext = (
            validate_media_descriptor(
                filename=upload_file.filename,
                content_type=upload_file.content_type,
                media_type=media_type,
            )
        )

        safe_report_id = _sanitize_segment(report_id)

        abs_path, storage_uri = self._resolve_target_path(
            safe_report_id,
            resolved_type,
            ext,
        )

        hasher = hashlib.sha256()
        total_bytes = 0
        chunk_size = self.settings.chunk_size_bytes
        max_bytes = self.settings.max_upload_size_bytes

        # Only a small prefix is retained for signature inspection.
        signature_header = bytearray()

        try:
            upload_file.file.seek(0)

            with abs_path.open("wb") as out_file:
                while True:
                    chunk = upload_file.file.read(chunk_size)

                    if not chunk:
                        break

                    total_bytes += len(chunk)

                    if total_bytes > max_bytes:
                        raise MediaTooLargeError(
                            f"Uploaded file exceeds maximum allowed "
                            f"size of {max_bytes} bytes."
                        )

                    if len(signature_header) < 32:
                        remaining = 32 - len(signature_header)
                        signature_header.extend(chunk[:remaining])

                    hasher.update(chunk)
                    out_file.write(chunk)

            if total_bytes == 0:
                raise MediaValidationError(
                    "Uploaded file cannot be empty."
                )

            validate_file_signature(
                bytes(signature_header),
                resolved_type,
                ext,
            )

            return StoredMediaFile(
                media_type=resolved_type,
                mime_type=mime_type,
                original_filename=original_filename,
                storage_backend=self.storage_backend,
                storage_uri=storage_uri,
                absolute_path=abs_path,
                file_size_bytes=total_bytes,
                checksum_sha256=hasher.hexdigest(),
            )

        except Exception:
            abs_path.unlink(missing_ok=True)
            raise

    def delete_file(self, storage_uri: str) -> bool:
        """Safely delete a stored media file by relative storage URI."""

        if not storage_uri:
            return False

        storage_root = self.settings.storage_root.resolve()
        candidate = (storage_root / storage_uri).resolve()

        if not candidate.is_relative_to(storage_root):
            return False

        if candidate.is_file():
            candidate.unlink(missing_ok=True)
            return True

        return False
