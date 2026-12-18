"""Add report_media table with UUID FK to raw_reports.

Revision: 0005
Revises: 0004
"""
from __future__ import annotations

from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE IF NOT EXISTS report_media (
            id                UUID             PRIMARY KEY DEFAULT uuid_generate_v4(),
            report_id         UUID             NOT NULL REFERENCES raw_reports(id) ON DELETE CASCADE,
            media_type        VARCHAR(20)      NOT NULL,
            mime_type         VARCHAR(128)     NOT NULL,
            original_filename VARCHAR(255),
            storage_backend   VARCHAR(50)      NOT NULL DEFAULT 'local',
            storage_uri       TEXT             NOT NULL,
            file_size_bytes   BIGINT,
            checksum_sha256   VARCHAR(64),
            duration_seconds  DOUBLE PRECISION,
            width             INTEGER,
            height            INTEGER,
            extracted_text    TEXT,
            media_metadata    JSONB            NOT NULL DEFAULT '{}'::jsonb,
            created_at        TIMESTAMPTZ      NOT NULL DEFAULT NOW(),
            CONSTRAINT ck_report_media_media_type
                CHECK (media_type IN ('image', 'audio', 'video'))
        )
    """)
    op.execute("CREATE INDEX IF NOT EXISTS ix_report_media_report_id ON report_media (report_id)")
    op.execute("CREATE INDEX IF NOT EXISTS ix_report_media_media_type ON report_media (media_type)")
    op.execute("CREATE INDEX IF NOT EXISTS ix_report_media_checksum_sha256 ON report_media (checksum_sha256)")


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_report_media_checksum_sha256")
    op.execute("DROP INDEX IF EXISTS ix_report_media_media_type")
    op.execute("DROP INDEX IF EXISTS ix_report_media_report_id")
    op.execute("DROP TABLE IF EXISTS report_media CASCADE")
