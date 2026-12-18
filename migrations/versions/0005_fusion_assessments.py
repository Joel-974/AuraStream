"""Persist unified four-modality fusion assessments per report/incident.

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
        CREATE TABLE IF NOT EXISTS fusion_assessments (
            id                        UUID             PRIMARY KEY DEFAULT uuid_generate_v4(),
            report_id                 UUID             NOT NULL UNIQUE REFERENCES raw_reports(id) ON DELETE CASCADE,
            incident_id               UUID             REFERENCES incidents(id) ON DELETE SET NULL,
            is_report                 BOOLEAN          NOT NULL DEFAULT FALSE,
            incident_type             VARCHAR(32)      NOT NULL DEFAULT 'none',
            fusion_status             VARCHAR(32)      NOT NULL DEFAULT 'insufficient_evidence',
            fusion_strategy           VARCHAR(64)      NOT NULL DEFAULT 'late_fusion_discrete_v1',
            modality_agreement_ratio  DOUBLE PRECISION,
            requires_human_review     BOOLEAN          NOT NULL DEFAULT TRUE,
            conflict_detected         BOOLEAN          NOT NULL DEFAULT FALSE,
            location_conflict         BOOLEAN          NOT NULL DEFAULT FALSE,
            assessment_payload        JSONB            NOT NULL DEFAULT '{}',
            created_at                TIMESTAMPTZ      NOT NULL DEFAULT NOW(),
            updated_at                TIMESTAMPTZ      NOT NULL DEFAULT NOW()
        )
    """)
    op.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS ix_fusion_assessments_report_id "
        "ON fusion_assessments (report_id)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_fusion_assessments_incident_id "
        "ON fusion_assessments (incident_id)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_fusion_assessments_fusion_status "
        "ON fusion_assessments (fusion_status)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_fusion_assessments_requires_human_review "
        "ON fusion_assessments (requires_human_review)"
    )


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS fusion_assessments CASCADE")
