"""
tests/test_geospatial_phase1.py — Unit & schema tests for Geospatial Routing Phase 1.

Covers:
  1. Pydantic v2 schemas (existing contracts + new EmergencyResourceSchema, IncidentSchema, DispatchRouteSchema).
  2. SQLAlchemy ORM metadata & PostGIS Geography/ST_DWithin compilation.
  3. Kerala emergency resource seed dataset validation (25+ resources, bounds, uniqueness, districts).
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError
from sqlalchemy import func, select
from sqlalchemy.dialects import postgresql

from ingestion.db import Base
from ingestion.models import (
    DispatchRoute,
    EmergencyResource,
    Incident,
    RawReport as RawReportModel,
    geography_point,
)
from scripts.seed_kerala_resources import (
    KERALA_LAT_MAX,
    KERALA_LAT_MIN,
    KERALA_LON_MAX,
    KERALA_LON_MIN,
    KERALA_RESOURCES,
    validate_kerala_resources,
)
from shared.schemas import (
    DispatchRouteSchema,
    DispatchStatus,
    EmergencyResourceSchema,
    ExtractedDetails,
    IncidentSchema,
    IncidentStatus,
    IncidentType,
    Modality,
    OutboxEvent,
    RawReport,
    ReportStatus,
    ResourceType,
)


def test_existing_schemas_preserved():
    """Verify RawReport, ExtractedDetails, and OutboxEvent contracts remain intact."""
    report = RawReport(
        source="telegram",
        source_chat_id="chat_1",
        source_msg_id="msg_1",
        user_hash="abc123",
        modality=Modality.text,
        text="Flooding in Kottayam town",
        lat=9.5916,
        lon=76.5222,
        raw_payload={"text": "Flooding in Kottayam town"},
    )
    assert report.status == ReportStatus.received

    details = ExtractedDetails(
        report_id=report.id,
        is_report=True,
        incident_type=IncidentType.flood,
        location_text="Kottayam town",
        people_affected=5,
        urgency_cues=["flooding"],
    )
    assert details.incident_type == IncidentType.flood

    event = OutboxEvent(payload=report.model_dump(mode="json"))
    assert event.topic == "reports.raw"
    assert event.status == "pending"


def test_geospatial_pydantic_schemas_and_orm_roundtrip():
    """Verify new enums, Pydantic v2 schemas, validation bounds, and ORM attribute conversion."""
    res_orm = EmergencyResource(
        id=uuid.uuid4(),
        name="General Hospital Ernakulam",
        resource_type=ResourceType.hospital.value,
        district="Ernakulam",
        lat=9.9746,
        lon=76.2804,
        total_units=10,
        available_units=8,
        contact_phone="+91-484-2360002",
        is_active=True,
    )
    res_schema = EmergencyResourceSchema.model_validate(res_orm)
    assert res_schema.resource_type == ResourceType.hospital
    assert res_schema.available_units == 8

    inc_orm = Incident(
        id=uuid.uuid4(),
        incident_type=IncidentType.landslide.value,
        status=IncidentStatus.open.value,
        severity_score=8.5,
        district="Wayanad",
        location_text="Meppadi",
        centroid_lat=11.555,
        centroid_lon=76.135,
        report_count=4,
        people_affected_est=12,
        first_seen_at=datetime.now(timezone.utc),
        last_updated_at=datetime.now(timezone.utc),
    )
    inc_schema = IncidentSchema.model_validate(inc_orm)
    assert inc_schema.status == IncidentStatus.open
    assert inc_schema.severity_score == 8.5

    route_orm = DispatchRoute(
        id=uuid.uuid4(),
        incident_id=inc_orm.id,
        resource_id=res_orm.id,
        distance_meters=14200.5,
        eta_seconds=1140.0,
        route_geojson={
            "type": "LineString",
            "coordinates": [[76.2804, 9.9746], [76.135, 11.555]],
        },
        status=DispatchStatus.recommended.value,
        created_at=datetime.now(timezone.utc),
    )
    route_schema = DispatchRouteSchema.model_validate(route_orm)
    assert route_schema.status == DispatchStatus.recommended
    assert route_schema.route_geojson["type"] == "LineString"

    with pytest.raises(ValidationError):
        IncidentSchema(
            incident_type=IncidentType.flood,
            severity_score=10.5,
            centroid_lat=10.0,
            centroid_lon=76.0,
        )


def test_orm_metadata_and_postgis_query_compilation():
    """Verify SQLAlchemy tables, columns, and PostGIS ST_DWithin query compilation."""
    tables = Base.metadata.tables
    assert {"raw_reports", "emergency_resources", "incidents", "dispatch_routes"}.issubset(tables.keys())
    assert "geom" in tables["raw_reports"].c
    assert "incident_id" in tables["raw_reports"].c
    assert tables["raw_reports"].c["geom"].nullable is True
    assert tables["raw_reports"].c["incident_id"].nullable is True

    # Compile a PostGIS ST_DWithin query against PostgreSQL dialect
    target_pt = geography_point(9.9746, 76.2804)
    stmt = (
        select(EmergencyResource.id, EmergencyResource.name)
        .where(EmergencyResource.is_active.is_(True))
        .where(func.ST_DWithin(EmergencyResource.geom, target_pt, 25000.0))
    )
    compiled = str(stmt.compile(dialect=postgresql.dialect()))
    assert "ST_DWithin" in compiled
    assert "ST_MakePoint" in compiled
    assert "GEOGRAPHY(POINT, 4326)" in compiled


def test_kerala_seed_dataset_validity():
    """Verify 90+ Kerala resources across all 14 districts, strict bounding box, and uniqueness."""
    validated = validate_kerala_resources()
    assert len(validated) >= 90
    assert len(validated) == len(KERALA_RESOURCES)

    districts = {r.district for r in validated}
    assert len(districts) == 14
    assert {"Thiruvananthapuram", "Kottayam", "Ernakulam", "Idukki", "Wayanad"}.issubset(districts)

    resource_types = {r.resource_type for r in validated}
    assert resource_types == {
        ResourceType.hospital,
        ResourceType.fire_station,
        ResourceType.police,
        ResourceType.ndrf_hub,
    }

    keys = [(r.name, r.district) for r in validated]
    assert len(keys) == len(set(keys))

    for r in validated:
        assert KERALA_LAT_MIN <= r.lat <= KERALA_LAT_MAX
        assert KERALA_LON_MIN <= r.lon <= KERALA_LON_MAX
        assert r.available_units <= r.total_units

    with pytest.raises(ValueError):
        validate_kerala_resources([
            {
                "name": "Out of Bounds Resource",
                "resource_type": ResourceType.hospital,
                "district": "Chennai",
                "lat": 13.0827,
                "lon": 80.2707,
            }
        ])
