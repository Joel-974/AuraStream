"""
ingestion/db.py — SQLAlchemy 2 async engine + session factory.

Everything that needs a DB connection imports get_session() from here.
The engine is created lazily on first use.
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase


def _normalize_postgres_url(raw_url: str, *, async_driver: bool = True) -> str:
    """Normalize PostgreSQL URLs to asyncpg (app) or psycopg2 (Alembic CLI)."""
    cleaned = raw_url.strip()
    target_scheme = "postgresql+asyncpg://" if async_driver else "postgresql+psycopg2://"
    for prefix in (
        "postgres://",
        "postgresql://",
        "postgresql+psycopg://",
        "postgresql+psycopg2://",
        "postgresql+asyncpg://",
    ):
        if cleaned.startswith(prefix):
            return target_scheme + cleaned[len(prefix):]
    return cleaned


def build_database_url(*, async_driver: bool = True) -> str:
    """
    Resolve database connection URL from DATABASE_URL or AURASTREAM_DB_* env vars.
    Canonical async driver is postgresql+asyncpg://; Alembic CLI uses postgresql+psycopg2://.
    """
    url = os.environ.get("DATABASE_URL", "").strip()
    if url:
        return _normalize_postgres_url(url, async_driver=async_driver)

    db_name = os.environ.get("AURASTREAM_DB_NAME", "").strip()
    db_user = os.environ.get("AURASTREAM_DB_USER", "").strip()
    if db_name and db_user:
        db_host = os.environ.get("AURASTREAM_DB_HOST", "localhost").strip() or "localhost"
        db_port = int(os.environ.get("AURASTREAM_DB_PORT", "5432") or "5432")
        db_password = os.environ.get("AURASTREAM_DB_PASSWORD")
        url_obj = URL.create(
            drivername="postgresql+asyncpg" if async_driver else "postgresql+psycopg2",
            username=db_user,
            password=db_password,
            host=db_host,
            port=db_port,
            database=db_name,
        )
        return url_obj.render_as_string(hide_password=False)

    raise RuntimeError(
        "DATABASE_URL environment variable is not set "
        "(and AURASTREAM_DB_NAME / AURASTREAM_DB_USER fallback is incomplete)."
    )


def _database_url() -> str:
    return build_database_url(async_driver=True)


# Lazy engine — created once, reused.
_engine = None
_session_factory = None


def get_engine():
    global _engine
    if _engine is None:
        from sqlalchemy.pool import NullPool
        is_testing = os.environ.get("TESTING", "").lower() in ("1", "true")
        if is_testing:
            _engine = create_async_engine(
                _database_url(),
                poolclass=NullPool,
                echo=os.environ.get("SQL_ECHO", "").lower() in ("1", "true"),
            )
        else:
            _engine = create_async_engine(
                _database_url(),
                pool_pre_ping=True,
                pool_size=5,
                max_overflow=10,
                echo=os.environ.get("SQL_ECHO", "").lower() in ("1", "true"),
            )
    return _engine


async def close_engine() -> None:
    global _engine, _session_factory
    if _engine is not None:
        await _engine.dispose()
        _engine = None
        _session_factory = None


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    global _session_factory
    if _session_factory is None:
        _session_factory = async_sessionmaker(
            get_engine(),
            expire_on_commit=False,
            class_=AsyncSession,
        )
    return _session_factory


@asynccontextmanager
async def get_session() -> AsyncGenerator[AsyncSession, None]:
    """Yield an AsyncSession. Commits on clean exit, rolls back on exception."""
    factory = get_session_factory()
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


class Base(DeclarativeBase):
    """Shared declarative base for all ORM models."""
    pass
