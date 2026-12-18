"""
Async SQLAlchemy 2 engine and AsyncSession management for AuraStream.

Replaces legacy synchronous Session / Base.metadata.create_all() setup with
create_async_engine / AsyncSession / async_sessionmaker aligned with ingestion/db.py.
"""
from __future__ import annotations

import os
from typing import AsyncGenerator, Optional

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool

from database.config import DatabaseSettings, get_database_settings

_engine: Optional[AsyncEngine] = None
_SessionLocal: Optional[async_sessionmaker[AsyncSession]] = None
_configured_url: Optional[str] = None


def create_db_engine(settings: Optional[DatabaseSettings] = None) -> Optional[AsyncEngine]:
    """Create an AsyncEngine from settings, or return None if not configured."""
    resolved = settings or get_database_settings()
    if not resolved.is_configured or not resolved.database_url:
        return None

    url = resolved.database_url
    is_testing = os.environ.get("TESTING", "").lower() in ("1", "true")
    if url.startswith("sqlite"):
        return create_async_engine(
            url,
            echo=resolved.echo,
            poolclass=NullPool,
        )

    if is_testing:
        return create_async_engine(
            url,
            echo=resolved.echo,
            poolclass=NullPool,
        )

    return create_async_engine(
        url,
        echo=resolved.echo,
        pool_pre_ping=True,
        pool_size=resolved.pool_size,
        max_overflow=resolved.max_overflow,
    )


def get_engine() -> Optional[AsyncEngine]:
    """Return a cached AsyncEngine if database settings are configured."""
    global _engine, _SessionLocal, _configured_url
    settings = get_database_settings()
    if not settings.is_configured:
        return None

    if _engine is None or _configured_url != settings.database_url:
        _engine = create_db_engine(settings)
        _configured_url = settings.database_url
        _SessionLocal = (
            async_sessionmaker(
                bind=_engine,
                class_=AsyncSession,
                autocommit=False,
                autoflush=False,
                expire_on_commit=False,
            )
            if _engine is not None
            else None
        )
    return _engine


def get_session_factory() -> Optional[async_sessionmaker[AsyncSession]]:
    """Return a cached async_sessionmaker if the database is configured."""
    get_engine()
    return _SessionLocal


async def get_db() -> AsyncGenerator[Optional[AsyncSession], None]:
    """
    FastAPI async dependency yielding an AsyncSession when configured,
    or None when running without database configuration.
    """
    session_factory = get_session_factory()
    if session_factory is None:
        yield None
        return

    async with session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def check_db_connection(target_engine: Optional[AsyncEngine] = None) -> Optional[bool]:
    """
    Verify database connectivity with a lightweight SELECT 1 query.
    Returns None if not configured, True if reachable, False on failure.
    """
    engine = target_engine or get_engine()
    if engine is None:
        return None
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


async def reset_db_state() -> None:
    """Dispose cached async engine and reset module-level session factory."""
    global _engine, _SessionLocal, _configured_url
    if _engine is not None:
        await _engine.dispose()
    _engine = None
    _SessionLocal = None
    _configured_url = None
