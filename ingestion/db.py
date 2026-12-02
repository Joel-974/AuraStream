"""
ingestion/db.py — SQLAlchemy 2 async engine + session factory.

Everything that needs a DB connection imports get_session() from here.
The engine is created lazily on first use.
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase


def _database_url() -> str:
    url = os.environ.get("DATABASE_URL", "")
    if not url:
        raise RuntimeError("DATABASE_URL environment variable is not set.")
    return url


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
