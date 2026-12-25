"""Standalone authenticity_assessments table.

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
        CREATE TABLE IF NOT EXISTS authenticity_assessments (
            id                    UUID             PRIMARY KEY DEFAULT uuid_generate_v4(),
            report_id             UUID             REFERENCES raw_reports(id) ON DELETE SET NULL,
            external_report_id    VARCHAR(255),
            outcome               VARCHAR(32)      NOT NULL,
            confidence            DOUBLE PRECISION NOT NULL DEFAULT 0.0,
            uncertainty           JSONB            NOT NULL DEFAULT '{}',
            modality_availability JSONB            NOT NULL DEFAULT '{}',
            model_name            VARCHAR(128)     NOT NULL,
            model_version         VARCHAR(64)      NOT NULL,
            evidence_metadata     JSONB            NOT NULL DEFAULT '{}',
            limitations           JSONB            NOT NULL DEFAULT '[]',
            created_at            TIMESTAMPTZ      NOT NULL DEFAULT NOW()
        )
    """)
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_authenticity_assessments_report_id "
        "ON authenticity_assessments (report_id)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_authenticity_assessments_outcome "
        "ON authenticity_assessments (outcome)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_authenticity_assessments_created_at "
        "ON authenticity_assessments (created_at)"
    )


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS authenticity_assessments CASCADE")
