"""
Database and multimedia storage configuration for AuraStream.
Reads connection parameters strictly from environment variables.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from sqlalchemy.engine import URL

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MEDIA_ROOT = PROJECT_ROOT / "media"
DEFAULT_MAX_MEDIA_SIZE_MB = 25
DEFAULT_MEDIA_CHUNK_SIZE_BYTES = 65536


def _parse_bool(value: Optional[str], default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _normalize_postgres_url(raw_url: str) -> str:
    """Ensure PostgreSQL URLs use the asyncpg SQLAlchemy dialect."""
    cleaned = raw_url.strip()
    for prefix in (
        "postgres://",
        "postgresql://",
        "postgresql+psycopg://",
        "postgresql+psycopg2://",
        "postgresql+asyncpg://",
    ):
        if cleaned.startswith(prefix):
            return "postgresql+asyncpg://" + cleaned[len(prefix):]
    return cleaned


@dataclass(frozen=True)
class DatabaseSettings:
    """Database connection settings loaded from environment variables."""

    database_url: Optional[str]
    echo: bool = False
    pool_size: int = 5
    max_overflow: int = 10

    @property
    def is_configured(self) -> bool:
        return bool(self.database_url)


def get_database_settings() -> DatabaseSettings:
    """
    Build DatabaseSettings from environment variables.

    Priority:
    1. DATABASE_URL (full SQLAlchemy / PostgreSQL connection URL)
    2. Individual AURASTREAM_DB_* variables:
       - AURASTREAM_DB_HOST (default: localhost)
       - AURASTREAM_DB_PORT (default: 5432)
       - AURASTREAM_DB_NAME (required if DATABASE_URL not set)
       - AURASTREAM_DB_USER (required if DATABASE_URL not set)
       - AURASTREAM_DB_PASSWORD (optional; read from env, never hardcoded)
    """
    raw_url = os.getenv("DATABASE_URL")
    database_url: Optional[str] = None

    if raw_url and raw_url.strip():
        database_url = _normalize_postgres_url(raw_url)
    else:
        db_name = os.getenv("AURASTREAM_DB_NAME")
        db_user = os.getenv("AURASTREAM_DB_USER")
        if db_name and db_user:
            db_host = os.getenv("AURASTREAM_DB_HOST", "localhost")
            db_port = int(os.getenv("AURASTREAM_DB_PORT", "5432"))
            db_password = os.getenv("AURASTREAM_DB_PASSWORD")
            url_obj = URL.create(
                drivername="postgresql+asyncpg",
                username=db_user,
                password=db_password,
                host=db_host,
                port=db_port,
                database=db_name,
            )
            database_url = url_obj.render_as_string(hide_password=False)

    return DatabaseSettings(
        database_url=database_url,
        echo=_parse_bool(os.getenv("AURASTREAM_DB_ECHO"), default=False),
        pool_size=int(os.getenv("AURASTREAM_DB_POOL_SIZE", "5")),
        max_overflow=int(os.getenv("AURASTREAM_DB_MAX_OVERFLOW", "10")),
    )


@dataclass(frozen=True)
class MediaStorageSettings:
    """Local filesystem multimedia storage settings loaded from environment variables."""

    storage_root: Path
    max_upload_size_bytes: int
    chunk_size_bytes: int = DEFAULT_MEDIA_CHUNK_SIZE_BYTES


def get_media_storage_settings() -> MediaStorageSettings:
    """
    Build MediaStorageSettings from environment variables.

    Environment variables:
    - AURASTREAM_MEDIA_ROOT: Base directory for uploaded media (default: <project_root>/media)
    - AURASTREAM_MAX_MEDIA_SIZE_BYTES: Explicit byte limit (overrides MB setting if set)
    - AURASTREAM_MAX_MEDIA_SIZE_MB: Maximum upload size in MiB (default: 25)
    """
    raw_root = os.getenv("AURASTREAM_MEDIA_ROOT")
    if raw_root and raw_root.strip():
        candidate = Path(raw_root.strip())
        storage_root = candidate if candidate.is_absolute() else (PROJECT_ROOT / candidate)
    else:
        storage_root = DEFAULT_MEDIA_ROOT

    raw_max_bytes = os.getenv("AURASTREAM_MAX_MEDIA_SIZE_BYTES")
    if raw_max_bytes and raw_max_bytes.strip():
        max_upload_size_bytes = int(raw_max_bytes.strip())
    else:
        max_mb = float(os.getenv("AURASTREAM_MAX_MEDIA_SIZE_MB", str(DEFAULT_MAX_MEDIA_SIZE_MB)))
        max_upload_size_bytes = int(max_mb * 1024 * 1024)

    if max_upload_size_bytes <= 0:
        raise ValueError("Maximum media upload size must be positive.")

    return MediaStorageSettings(
        storage_root=storage_root.resolve(),
        max_upload_size_bytes=max_upload_size_bytes,
    )
