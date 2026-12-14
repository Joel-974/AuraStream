"""Unified classification persistence and incident merge support.

Revision: 0004
Revises: 0003
"""
from __future__ import annotations

from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # ------------------------------------------------------------------
    # Extend canonical PostGIS incidents table for codes and cluster merges
    # ------------------------------------------------------------------
    op.execute("ALTER TABLE incidents ADD COLUMN IF NOT EXISTS incident_code VARCHAR(32)")
    op.execute(
        "ALTER TABLE incidents "
        "ADD COLUMN IF NOT EXISTS merged_into UUID REFERENCES incidents(id) ON DELETE SET NULL"
    )
    op.execute("CREATE UNIQUE INDEX IF NOT EXISTS ix_incidents_incident_code ON incidents (incident_code)")
    op.execute("CREATE INDEX IF NOT EXISTS ix_incidents_merged_into ON incidents (merged_into)")

    # ------------------------------------------------------------------
    # classification_results
    # ------------------------------------------------------------------
    op.execute("""
        CREATE TABLE IF NOT EXISTS classification_results (
            id                      UUID             PRIMARY KEY DEFAULT uuid_generate_v4(),
            report_id               UUID             REFERENCES raw_reports(id) ON DELETE SET NULL,
            external_report_id      VARCHAR(255),
            is_informative          BOOLEAN          NOT NULL DEFAULT TRUE,
            informative_confidence  DOUBLE PRECISION NOT NULL DEFAULT 0.0,
            humanitarian_category   VARCHAR(128),
            humanitarian_confidence DOUBLE PRECISION NOT NULL DEFAULT 0.0,
            model_version           VARCHAR(128),
            created_at              TIMESTAMPTZ      NOT NULL DEFAULT NOW()
        )
    """)
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_classification_results_report_id "
        "ON classification_results (report_id)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_classification_results_external_report_id "
        "ON classification_results (external_report_id)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_classification_results_humanitarian_category "
        "ON classification_results (humanitarian_category)"
    )

    # ------------------------------------------------------------------
    # decisions
    # ------------------------------------------------------------------
    op.execute("""
        CREATE TABLE IF NOT EXISTS decisions (
            id                    UUID         PRIMARY KEY DEFAULT uuid_generate_v4(),
            classification_id     UUID         NOT NULL REFERENCES classification_results(id) ON DELETE CASCADE,
            incident_id           UUID         REFERENCES incidents(id) ON DELETE SET NULL,
            suggested_priority    VARCHAR(64)  NOT NULL,
            assigned_authority    VARCHAR(128) NOT NULL DEFAULT 'operator_review',
            human_review_required BOOLEAN      NOT NULL DEFAULT TRUE,
            reason_codes          JSONB        NOT NULL DEFAULT '[]',
            created_at            TIMESTAMPTZ  NOT NULL DEFAULT NOW()
        )
    """)
    op.execute("CREATE INDEX IF NOT EXISTS ix_decisions_classification_id     ON decisions (classification_id)")
    op.execute("CREATE INDEX IF NOT EXISTS ix_decisions_incident_id           ON decisions (incident_id)")
    op.execute("CREATE INDEX IF NOT EXISTS ix_decisions_suggested_priority    ON decisions (suggested_priority)")
    op.execute("CREATE INDEX IF NOT EXISTS ix_decisions_human_review_required ON decisions (human_review_required)")


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS decisions CASCADE")
    op.execute("DROP TABLE IF EXISTS classification_results CASCADE")

    op.execute("DROP INDEX IF EXISTS ix_incidents_merged_into")
    op.execute("DROP INDEX IF EXISTS ix_incidents_incident_code")
    op.execute("ALTER TABLE incidents DROP COLUMN IF EXISTS merged_into")
    op.execute("ALTER TABLE incidents DROP COLUMN IF EXISTS incident_code")
