"""Initial schema — raw_reports, events_outbox, extracted_details.

Revision: 0001
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB, UUID

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    # ------------------------------------------------------------------
    # Extensions
    # ------------------------------------------------------------------
    op.execute('CREATE EXTENSION IF NOT EXISTS "uuid-ossp"')
    op.execute("""
        DO $$ BEGIN
            CREATE EXTENSION IF NOT EXISTS postgis;
        EXCEPTION WHEN OTHERS THEN
            RAISE NOTICE 'PostGIS extension not available, continuing without spatial index.';
        END $$;
    """)

    # ------------------------------------------------------------------
    # Enum types
    # ------------------------------------------------------------------
    op.execute("""
        DO $$ BEGIN
            CREATE TYPE modality_enum AS ENUM ('text','image','audio','location');
        EXCEPTION WHEN duplicate_object THEN NULL;
        END $$
    """)
    op.execute("""
        DO $$ BEGIN
            CREATE TYPE report_status_enum AS ENUM ('received','processing','done','failed');
        EXCEPTION WHEN duplicate_object THEN NULL;
        END $$
    """)
    op.execute("""
        DO $$ BEGIN
            CREATE TYPE incident_type_enum AS ENUM (
                'flood','fire','landslide','accident',
                'building_collapse','medical','other','none'
            );
        EXCEPTION WHEN duplicate_object THEN NULL;
        END $$
    """)

    # ------------------------------------------------------------------
    # raw_reports
    # ------------------------------------------------------------------
    op.execute("""
        CREATE TABLE IF NOT EXISTS raw_reports (
            id              UUID            PRIMARY KEY DEFAULT uuid_generate_v4(),
            source          VARCHAR(64)     NOT NULL,
            source_chat_id  VARCHAR(128)    NOT NULL,
            source_msg_id   VARCHAR(128)    NOT NULL,
            user_hash       VARCHAR(64)     NOT NULL,
            received_at     TIMESTAMPTZ     NOT NULL,
            modality        modality_enum   NOT NULL,
            text            TEXT,
            media_path      TEXT,
            lat             DOUBLE PRECISION,
            lon             DOUBLE PRECISION,
            lang            VARCHAR(16),
            raw_payload     JSONB           NOT NULL,
            status          report_status_enum NOT NULL DEFAULT 'received',
            CONSTRAINT uq_raw_reports_source_chat_msg
                UNIQUE (source, source_chat_id, source_msg_id)
        )
    """)

    # Indexes for common query patterns
    op.execute("CREATE INDEX IF NOT EXISTS ix_raw_reports_status     ON raw_reports (status)")
    op.execute("CREATE INDEX IF NOT EXISTS ix_raw_reports_received_at ON raw_reports (received_at DESC)")
    op.execute("CREATE INDEX IF NOT EXISTS ix_raw_reports_source      ON raw_reports (source)")

    # ------------------------------------------------------------------
    # events_outbox  (Postgres outbox pattern)
    # ------------------------------------------------------------------
    op.execute("""
        CREATE TABLE IF NOT EXISTS events_outbox (
            id          UUID        PRIMARY KEY DEFAULT uuid_generate_v4(),
            report_id   UUID        NOT NULL REFERENCES raw_reports(id) ON DELETE CASCADE,
            topic       VARCHAR(128) NOT NULL DEFAULT 'reports.raw',
            payload     JSONB       NOT NULL,
            created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            locked_at   TIMESTAMPTZ,
            attempts    INTEGER     NOT NULL DEFAULT 0,
            status      VARCHAR(16) NOT NULL DEFAULT 'pending'
        )
    """)

    # Worker poll index: pending events ordered by creation, skipping locked
    op.execute("""
        CREATE INDEX IF NOT EXISTS ix_outbox_pending
            ON events_outbox (created_at ASC)
            WHERE status = 'pending'
    """)

    # ------------------------------------------------------------------
    # extracted_details  (written by worker after LLM/STT/VLM)
    # ------------------------------------------------------------------
    op.execute("""
        CREATE TABLE IF NOT EXISTS extracted_details (
            id              UUID                PRIMARY KEY DEFAULT uuid_generate_v4(),
            report_id       UUID                NOT NULL REFERENCES raw_reports(id) ON DELETE CASCADE,
            is_report       BOOLEAN             NOT NULL,
            incident_type   incident_type_enum  NOT NULL DEFAULT 'none',
            location_text   TEXT,
            people_affected INTEGER,
            urgency_cues    JSONB               NOT NULL DEFAULT '[]',
            language        VARCHAR(16),
            transcript      TEXT,
            image_caption   TEXT,
            model           VARCHAR(128)        NOT NULL DEFAULT '',
            prompt_version  VARCHAR(32)         NOT NULL DEFAULT '',
            created_at      TIMESTAMPTZ         NOT NULL DEFAULT NOW()
        )
    """)

    op.execute("CREATE INDEX IF NOT EXISTS ix_extracted_report_id ON extracted_details (report_id)")


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS extracted_details CASCADE")
    op.execute("DROP TABLE IF EXISTS events_outbox CASCADE")
    op.execute("DROP TABLE IF EXISTS raw_reports CASCADE")
    op.execute("DROP TYPE IF EXISTS incident_type_enum")
    op.execute("DROP TYPE IF EXISTS report_status_enum")
    op.execute("DROP TYPE IF EXISTS modality_enum")
