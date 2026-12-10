"""
migrations/env.py — Alembic environment.

Reads DATABASE_URL from the environment (sync psycopg2 URL for CLI use).
Supports both online (run_migrations_online) and offline modes.
"""
from __future__ import annotations

import os
import sys
from logging.config import fileConfig
from pathlib import Path

from alembic import context
from sqlalchemy import engine_from_config, pool

# Make repo root importable so models can be imported.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Import all models so Alembic sees their metadata.
from ingestion.models import Base  # noqa: F401  (registers all tables)

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def _get_url() -> str:
    """
    Build a *synchronous* psycopg2 URL for the Alembic CLI.
    The app uses asyncpg; we swap the driver here for migration-only use.
    """
    url = os.environ.get("DATABASE_URL", "")
    if not url:
        raise RuntimeError("Set DATABASE_URL before running alembic commands.")
    # Replace asyncpg driver with psycopg2 for sync Alembic CLI
    return (
        url.replace("postgresql+asyncpg://", "postgresql+psycopg2://")
           .replace("postgresql://", "postgresql+psycopg2://")
    )


def run_migrations_offline() -> None:
    url = _get_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    cfg = config.get_section(config.config_ini_section, {})
    cfg["sqlalchemy.url"] = _get_url()
    connectable = engine_from_config(
        cfg,
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
