"""Geospatial routing & incident management — emergency_resources, incidents, dispatch_routes, raw_reports.geom.

Revision: 0003
Revises: 0002
"""
from __future__ import annotations

from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # ------------------------------------------------------------------
    # PostGIS Extension (fail loudly if PostGIS is unavailable/broken)
    # ------------------------------------------------------------------
    op.execute("CREATE EXTENSION IF NOT EXISTS postgis")

    # ------------------------------------------------------------------
    # Enum types
    # ------------------------------------------------------------------
    op.execute("""
        DO $$ BEGIN
            CREATE TYPE resource_type_enum AS ENUM (
                'hospital', 'fire_station', 'police', 'ndrf_hub'
            );
        EXCEPTION WHEN duplicate_object THEN NULL;
        END $$
    """)

    # ------------------------------------------------------------------
    # Trigger helpers to keep PostGIS Geography(POINT, 4326) synced
    # ------------------------------------------------------------------
    op.execute("""
        CREATE OR REPLACE FUNCTION sync_lat_lon_geom()
        RETURNS TRIGGER AS $$
        BEGIN
            IF NEW.lat IS NOT NULL AND NEW.lon IS NOT NULL THEN
                NEW.geom := ST_SetSRID(ST_MakePoint(NEW.lon, NEW.lat), 4326)::geography;
            ELSIF TG_OP = 'UPDATE' AND (OLD.lat IS DISTINCT FROM NEW.lat OR OLD.lon IS DISTINCT FROM NEW.lon) THEN
                NEW.geom := NULL;
            END IF;
            RETURN NEW;
        END;
        $$ LANGUAGE plpgsql
    """)

    op.execute("""
        CREATE OR REPLACE FUNCTION sync_centroid_geom()
        RETURNS TRIGGER AS $$
        BEGIN
            IF NEW.centroid_lat IS NOT NULL AND NEW.centroid_lon IS NOT NULL THEN
                NEW.geom := ST_SetSRID(ST_MakePoint(NEW.centroid_lon, NEW.centroid_lat), 4326)::geography;
            ELSIF TG_OP = 'UPDATE' AND (OLD.centroid_lat IS DISTINCT FROM NEW.centroid_lat OR OLD.centroid_lon IS DISTINCT FROM NEW.centroid_lon) THEN
                NEW.geom := NULL;
            END IF;
            RETURN NEW;
        END;
        $$ LANGUAGE plpgsql
    """)

    # ------------------------------------------------------------------
    # emergency_resources
    # ------------------------------------------------------------------
    op.execute("""
        CREATE TABLE IF NOT EXISTS emergency_resources (
            id              UUID                 PRIMARY KEY DEFAULT uuid_generate_v4(),
            name            VARCHAR(255)         NOT NULL,
            resource_type   resource_type_enum   NOT NULL,
            district        VARCHAR(128)         NOT NULL,
            lat             DOUBLE PRECISION     NOT NULL,
            lon             DOUBLE PRECISION     NOT NULL,
            geom            GEOGRAPHY(POINT, 4326),
            total_units     INTEGER              NOT NULL DEFAULT 1,
            available_units INTEGER              NOT NULL DEFAULT 1,
            contact_phone   VARCHAR(32),
            is_active       BOOLEAN              NOT NULL DEFAULT TRUE,
            CONSTRAINT uq_emergency_resources_name_district UNIQUE (name, district)
        )
    """)
    op.execute("CREATE INDEX IF NOT EXISTS ix_emergency_resources_geom          ON emergency_resources USING GIST (geom)")
    op.execute("CREATE INDEX IF NOT EXISTS ix_emergency_resources_type_district ON emergency_resources (resource_type, district)")
    op.execute("CREATE INDEX IF NOT EXISTS ix_emergency_resources_active        ON emergency_resources (is_active)")

    op.execute("DROP TRIGGER IF EXISTS trg_emergency_resources_sync_geom ON emergency_resources")
    op.execute("""
        CREATE TRIGGER trg_emergency_resources_sync_geom
            BEFORE INSERT OR UPDATE OF lat, lon ON emergency_resources
            FOR EACH ROW
            EXECUTE FUNCTION sync_lat_lon_geom()
    """)

    # ------------------------------------------------------------------
    # incidents  (Consolidated/Deduplicated Kerala Disaster Incidents)
    # ------------------------------------------------------------------
    op.execute("""
        CREATE TABLE IF NOT EXISTS incidents (
            id                  UUID               PRIMARY KEY DEFAULT uuid_generate_v4(),
            incident_type       incident_type_enum NOT NULL,
            status              VARCHAR(32)        NOT NULL DEFAULT 'open',
            severity_score      DOUBLE PRECISION   NOT NULL DEFAULT 0.0
                                CHECK (severity_score >= 0.0 AND severity_score <= 10.0),
            district            VARCHAR(128),
            location_text       TEXT,
            centroid_lat        DOUBLE PRECISION   NOT NULL,
            centroid_lon        DOUBLE PRECISION   NOT NULL,
            geom                GEOGRAPHY(POINT, 4326),
            report_count        INTEGER            NOT NULL DEFAULT 1,
            people_affected_est INTEGER            NOT NULL DEFAULT 0,
            first_seen_at       TIMESTAMPTZ        NOT NULL DEFAULT NOW(),
            last_updated_at     TIMESTAMPTZ        NOT NULL DEFAULT NOW()
        )
    """)
    op.execute("CREATE INDEX IF NOT EXISTS ix_incidents_geom            ON incidents USING GIST (geom)")
    op.execute("CREATE INDEX IF NOT EXISTS ix_incidents_status          ON incidents (status)")
    op.execute("CREATE INDEX IF NOT EXISTS ix_incidents_last_updated_at ON incidents (last_updated_at DESC)")

    op.execute("DROP TRIGGER IF EXISTS trg_incidents_sync_geom ON incidents")
    op.execute("""
        CREATE TRIGGER trg_incidents_sync_geom
            BEFORE INSERT OR UPDATE OF centroid_lat, centroid_lon ON incidents
            FOR EACH ROW
            EXECUTE FUNCTION sync_centroid_geom()
    """)

    # ------------------------------------------------------------------
    # dispatch_routes
    # ------------------------------------------------------------------
    op.execute("""
        CREATE TABLE IF NOT EXISTS dispatch_routes (
            id              UUID             PRIMARY KEY DEFAULT uuid_generate_v4(),
            incident_id     UUID             NOT NULL REFERENCES incidents(id) ON DELETE CASCADE,
            resource_id     UUID             NOT NULL REFERENCES emergency_resources(id) ON DELETE CASCADE,
            distance_meters DOUBLE PRECISION NOT NULL,
            eta_seconds     DOUBLE PRECISION NOT NULL,
            route_geojson   JSONB            NOT NULL,
            status          VARCHAR(32)      NOT NULL DEFAULT 'recommended',
            created_at      TIMESTAMPTZ      NOT NULL DEFAULT NOW()
        )
    """)
    op.execute("CREATE INDEX IF NOT EXISTS ix_dispatch_routes_incident_id ON dispatch_routes (incident_id)")
    op.execute("CREATE INDEX IF NOT EXISTS ix_dispatch_routes_resource_id ON dispatch_routes (resource_id)")
    op.execute("CREATE INDEX IF NOT EXISTS ix_dispatch_routes_status      ON dispatch_routes (status)")

    # ------------------------------------------------------------------
    # raw_reports geospatial & incident cluster linkage
    # ------------------------------------------------------------------
    op.execute("ALTER TABLE raw_reports ADD COLUMN IF NOT EXISTS geom GEOGRAPHY(POINT, 4326)")
    op.execute("ALTER TABLE raw_reports ADD COLUMN IF NOT EXISTS incident_id UUID REFERENCES incidents(id) ON DELETE SET NULL")
    op.execute("CREATE INDEX IF NOT EXISTS ix_raw_reports_geom        ON raw_reports USING GIST (geom)")
    op.execute("CREATE INDEX IF NOT EXISTS ix_raw_reports_incident_id ON raw_reports (incident_id)")

    # Backfill existing raw_reports rows that already have lat/lon
    op.execute("""
        UPDATE raw_reports
        SET geom = ST_SetSRID(ST_MakePoint(lon, lat), 4326)::geography
        WHERE lat IS NOT NULL AND lon IS NOT NULL AND geom IS NULL
    """)

    op.execute("DROP TRIGGER IF EXISTS trg_raw_reports_sync_geom ON raw_reports")
    op.execute("""
        CREATE TRIGGER trg_raw_reports_sync_geom
            BEFORE INSERT OR UPDATE OF lat, lon ON raw_reports
            FOR EACH ROW
            EXECUTE FUNCTION sync_lat_lon_geom()
    """)


def downgrade() -> None:
    op.execute("DROP TRIGGER IF EXISTS trg_raw_reports_sync_geom ON raw_reports")
    op.execute("DROP INDEX IF EXISTS ix_raw_reports_incident_id")
    op.execute("DROP INDEX IF EXISTS ix_raw_reports_geom")
    op.execute("ALTER TABLE raw_reports DROP COLUMN IF EXISTS incident_id")
    op.execute("ALTER TABLE raw_reports DROP COLUMN IF EXISTS geom")

    op.execute("DROP TABLE IF EXISTS dispatch_routes CASCADE")

    op.execute("DROP TRIGGER IF EXISTS trg_incidents_sync_geom ON incidents")
    op.execute("DROP TABLE IF EXISTS incidents CASCADE")

    op.execute("DROP TRIGGER IF EXISTS trg_emergency_resources_sync_geom ON emergency_resources")
    op.execute("DROP TABLE IF EXISTS emergency_resources CASCADE")

    op.execute("DROP FUNCTION IF EXISTS sync_centroid_geom()")
    op.execute("DROP FUNCTION IF EXISTS sync_lat_lon_geom()")
    op.execute("DROP TYPE IF EXISTS resource_type_enum")
