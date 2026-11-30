"""
Database configuration for AuraStream PostgreSQL persistence.
Reads connection parameters strictly from environment variables.
"""

import os
from dataclasses import dataclass
from typing import Optional
from sqlalchemy.engine import URL


def _parse_bool(value: Optional[str], default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _normalize_postgres_url(raw_url: str) -> str:
    """Ensure PostgreSQL URLs use the psycopg (v3) SQLAlchemy dialect."""
    cleaned = raw_url.strip()
    if cleaned.startswith("postgres://"):
        return "postgresql+psycopg://" + cleaned[len("postgres://"):]
    if cleaned.startswith("postgresql://"):
        return "postgresql+psycopg://" + cleaned[len("postgresql://"):]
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
                drivername="postgresql+psycopg",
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
