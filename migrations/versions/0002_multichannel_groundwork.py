"""Add multi-channel RawReport fields and collector_state table.

Revision: 0002
Revises: 0001
"""
from __future__ import annotations

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        ALTER TABLE raw_reports
            ADD COLUMN IF NOT EXISTS author_hash  VARCHAR(64),
            ADD COLUMN IF NOT EXISTS source_url   TEXT,
            ADD COLUMN IF NOT EXISTS event_time   TIMESTAMPTZ,
            ADD COLUMN IF NOT EXISTS channel_meta JSONB
    """)

    op.execute("""
        CREATE TABLE IF NOT EXISTS collector_state (
            collector_name VARCHAR(64)  PRIMARY KEY,
            cursor         VARCHAR(256),
            last_run_at    TIMESTAMPTZ,
            budget_date    DATE,
            items_today    INTEGER      NOT NULL DEFAULT 0,
            total_items    INTEGER      NOT NULL DEFAULT 0,
            meta           JSONB,
            updated_at     TIMESTAMPTZ  NOT NULL DEFAULT NOW()
        )
    """)


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS collector_state CASCADE")
    op.execute("""
        ALTER TABLE raw_reports
            DROP COLUMN IF EXISTS channel_meta,
            DROP COLUMN IF EXISTS event_time,
            DROP COLUMN IF EXISTS source_url,
            DROP COLUMN IF EXISTS author_hash
    """)
