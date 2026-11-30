"""
Database engine and SQLAlchemy session management for AuraStream.
"""

from typing import Generator, Optional
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from database.config import DatabaseSettings, get_database_settings
from database.models import Base

_engine: Optional[Engine] = None
_SessionLocal: Optional[sessionmaker[Session]] = None
_configured_url: Optional[str] = None


def create_db_engine(settings: Optional[DatabaseSettings] = None) -> Optional[Engine]:
    """Create a SQLAlchemy Engine from settings, or return None if not configured."""
    resolved = settings or get_database_settings()
    if not resolved.is_configured or not resolved.database_url:
        return None

    url = resolved.database_url
    if url.startswith("sqlite"):
        return create_engine(
            url,
            echo=resolved.echo,
            connect_args={"check_same_thread": False},
        )

    return create_engine(
        url,
        echo=resolved.echo,
        pool_pre_ping=True,
        pool_size=resolved.pool_size,
        max_overflow=resolved.max_overflow,
    )


def get_engine() -> Optional[Engine]:
    """Return a cached SQLAlchemy Engine if database settings are configured."""
    global _engine, _SessionLocal, _configured_url
    settings = get_database_settings()
    if not settings.is_configured:
        return None

    if _engine is None or _configured_url != settings.database_url:
        if _engine is not None:
            _engine.dispose()
        _engine = create_db_engine(settings)
        _configured_url = settings.database_url
        _SessionLocal = (
            sessionmaker(bind=_engine, autocommit=False, autoflush=False, expire_on_commit=False)
            if _engine is not None
            else None
        )
    return _engine


def get_session_factory() -> Optional[sessionmaker[Session]]:
    """Return a cached sessionmaker if the database is configured."""
    get_engine()
    return _SessionLocal


def init_db(target_engine: Optional[Engine] = None) -> bool:
    """
    Create database tables defined in Base.metadata.
    Returns True if initialization ran, False if no database is configured.
    """
    engine = target_engine or get_engine()
    if engine is None:
        return False
    Base.metadata.create_all(bind=engine)
    return True


def get_db() -> Generator[Optional[Session], None, None]:
    """
    FastAPI dependency yielding a SQLAlchemy Session when the database is configured,
    or None when running without database configuration.
    """
    session_factory = get_session_factory()
    if session_factory is None:
        yield None
        return

    session = session_factory()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def check_db_connection(target_engine: Optional[Engine] = None) -> Optional[bool]:
    """
    Verify database connectivity with a lightweight SELECT 1 query.
    Returns None if not configured, True if reachable, False on failure.
    """
    engine = target_engine or get_engine()
    if engine is None:
        return None
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


def reset_db_state() -> None:
    """Dispose cached engine and reset module-level session factory (primarily for tests)."""
    global _engine, _SessionLocal, _configured_url
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _SessionLocal = None
    _configured_url = None
