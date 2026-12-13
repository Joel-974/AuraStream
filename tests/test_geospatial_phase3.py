"""
tests/test_geospatial_phase3.py — Unit & end-to-end tests for Geospatial Phase 3.

Covers:
  1. Severity score calculation and [0.0, 10.0] clamping.
  2. Spatiotemporal clustering (500 m PostGIS ST_DWithin + 60 min window):
     first report -> is_new=True; nearby report within 500 m & 60 m -> is_new=False
     with weighted centroid & count merge; >500 m away -> is_new=True.
  3. End-to-end geospatial.worker.process_extracted_event publishing 'incidents.routed'
     (with location backfill) and skipping/acking out-of-Kerala reports.
  4. Schema validation of data/kerala_demo.json via ReplayXAdapter & RawReport.
"""
from __future__ import annotations

import json
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy.dialects import postgresql

from geospatial.cluster import cluster_or_create_incident, compute_severity_score
from geospatial.geocoder import haversine_meters, resolve_kerala_location
from geospatial.worker import process_extracted_event
from ingestion.adapters.replay_x import ReplayXAdapter
from ingestion.models import (
    DispatchRoute,
    EmergencyResource,
    ExtractedDetails,
    Incident,
    RawReport as RawReportModel,
)
from shared.schemas import (
    DispatchStatus,
    IncidentStatus,
    IncidentType,
    RawReport,
    ReportExtractedEvent,
    ResourceType,
)


# ---------------------------------------------------------------------------
# 1. Severity scoring
# ---------------------------------------------------------------------------

def test_compute_severity_score_and_clamping():
    """Verify base scores by incident type, bounded boosts, and [0.0, 10.0] clamping."""
    base_other = compute_severity_score(IncidentType.other, None, [], report_count=1)
    assert base_other == 4.0

    # Landslide base 7.5 + 4 people (0.6) + 2 cues (0.6) + 2nd report (0.2) = 8.9
    score_landslide = compute_severity_score(
        IncidentType.landslide,
        people_affected=4,
        urgency_cues=["people trapped", "urgent rescue"],
        report_count=2,
    )
    assert score_landslide == pytest.approx(8.9)

    # Extreme values must clamp cleanly to 10.0
    clamped_max = compute_severity_score(
        IncidentType.building_collapse,
        people_affected=500,
        urgency_cues=["trapped", "submerged", "critical", "collapsed", "urgent", "missing", "sos"],
        report_count=25,
    )
    assert clamped_max == 10.0

    clamped_min = compute_severity_score(IncidentType.none, people_affected=0, urgency_cues=[], report_count=1)
    assert clamped_min == 0.0


# ---------------------------------------------------------------------------
# 2. Spatiotemporal clustering
# ---------------------------------------------------------------------------

def _make_report_and_extracted(
    *,
    incident_type: IncidentType,
    lat: float | None,
    lon: float | None,
    received_at: datetime,
    location_text: str | None = "Meppadi",
    people_affected: int | None = 3,
    urgency_cues: list[str] | None = None,
) -> tuple[RawReportModel, ExtractedDetails]:
    report_id = uuid.uuid4()
    report = RawReportModel(
        id=report_id,
        source="x",
        source_chat_id="chat_cluster",
        source_msg_id=f"msg_{uuid.uuid4().hex[:8]}",
        user_hash="hash_cluster",
        received_at=received_at,
        modality="location" if (lat is not None and lon is not None) else "text",
        text=f"Emergency at {location_text}",
        lat=lat,
        lon=lon,
        raw_payload={"text": f"Emergency at {location_text}"},
        status="done",
    )
    extracted = ExtractedDetails(
        id=uuid.uuid4(),
        report_id=report_id,
        is_report=True,
        incident_type=incident_type.value,
        location_text=location_text,
        people_affected=people_affected,
        urgency_cues=urgency_cues or ["trapped"],
        model="qwen2.5:1.5b",
        prompt_version="v1",
        created_at=received_at,
    )
    return report, extracted


@pytest.mark.asyncio
async def test_spatiotemporal_clustering_merge_and_split():
    """
    Verify:
      - First report creates a new incident (is_new=True).
      - Second report within 500 m & 60 min merges (is_new=False, centroid weighted avg, count=2).
      - Third report > 500 m away creates a separate incident (is_new=True).
    """
    t0 = datetime(2026, 7, 30, 6, 5, tzinfo=timezone.utc)
    stored_incidents: list[Incident] = []

    class FakeClusterSession:
        def __init__(self) -> None:
            self.last_stmt = None

        def add(self, obj) -> None:
            if isinstance(obj, Incident):
                stored_incidents.append(obj)

        async def flush(self) -> None:
            return None

        async def execute(self, stmt):
            self.last_stmt = stmt
            compiled = str(stmt.compile(dialect=postgresql.dialect()))
            assert "ST_DWithin" in compiled

            # Extract probe point & cutoff from bound params in SQLAlchemy statement
            params = stmt.compile().params
            probe_lat = next(
                v for k, v in params.items() if "ST_MakePoint_2" in k
            )
            probe_lon = next(
                v for k, v in params.items() if "ST_MakePoint_1" in k
            )
            cutoff = next(
                v for k, v in params.items() if "last_updated_at" in k
            )
            inc_type = next(
                v for k, v in params.items() if "incident_type" in k
            )

            match = None
            for inc in stored_incidents:
                if inc.incident_type != inc_type:
                    continue
                if inc.status not in (IncidentStatus.open.value, IncidentStatus.dispatched.value):
                    continue
                if inc.last_updated_at < cutoff:
                    continue
                dist_m = haversine_meters(inc.centroid_lat, inc.centroid_lon, probe_lat, probe_lon)
                if dist_m <= 500.0:
                    match = inc
                    break

            res = MagicMock()
            res.scalar_one_or_none.return_value = match
            return res

    session = FakeClusterSession()

    # 1. First report at Meppadi
    r1, e1 = _make_report_and_extracted(
        incident_type=IncidentType.landslide,
        lat=11.5553,
        lon=76.1353,
        received_at=t0,
        people_affected=4,
        urgency_cues=["trapped"],
    )
    inc1, is_new1 = await cluster_or_create_incident(session, r1, e1, 11.5553, 76.1353, "Wayanad")
    assert is_new1 is True
    assert inc1.report_count == 1
    assert r1.incident_id == inc1.id

    # 2. Second report ~210 m away and 6 minutes later -> merges into inc1
    r2, e2 = _make_report_and_extracted(
        incident_type=IncidentType.landslide,
        lat=11.5568,
        lon=76.1365,
        received_at=t0 + timedelta(minutes=6),
        people_affected=8,
        urgency_cues=["urgent", "missing"],
    )
    inc2, is_new2 = await cluster_or_create_incident(session, r2, e2, 11.5568, 76.1365, "Wayanad")
    assert is_new2 is False
    assert inc2.id == inc1.id
    assert inc2.report_count == 2
    assert inc2.people_affected_est == 8
    assert inc2.centroid_lat == pytest.approx((11.5553 + 11.5568) / 2.0)
    assert inc2.centroid_lon == pytest.approx((76.1353 + 76.1365) / 2.0)
    assert inc2.severity_score > 7.5
    assert r2.incident_id == inc1.id

    # 3. Third report ~5 km away (> 500 m) -> creates new incident
    r3, e3 = _make_report_and_extracted(
        incident_type=IncidentType.landslide,
        lat=11.6000,
        lon=76.1353,
        received_at=t0 + timedelta(minutes=10),
        people_affected=2,
    )
    inc3, is_new3 = await cluster_or_create_incident(session, r3, e3, 11.6000, 76.1353, "Wayanad")
    assert is_new3 is True
    assert inc3.id != inc1.id
    assert len(stored_incidents) == 2


# ---------------------------------------------------------------------------
# 3. Geospatial worker end-to-end event processing
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_geospatial_worker_routes_kerala_and_skips_outside():
    """Verify geospatial worker publishes 'incidents.routed' for Kerala and skips Chennai."""
    # --- Case A: Kerala report geocoded from location_text -> routed ---
    report_id = uuid.uuid4()
    extracted_id = uuid.uuid4()
    event_id = uuid.uuid4()

    report_orm = RawReportModel(
        id=report_id,
        source="x",
        source_chat_id="chat_w1",
        source_msg_id="msg_w1",
        user_hash="hash_w1",
        received_at=datetime(2026, 7, 30, 6, 42, tzinfo=timezone.utc),
        modality="text",
        text="Periyar river overflowing in Aluva, Ernakulam!",
        lat=None,
        lon=None,
        raw_payload={"text": "Periyar river overflowing in Aluva, Ernakulam!"},
        status="done",
    )
    extracted_orm = ExtractedDetails(
        id=extracted_id,
        report_id=report_id,
        is_report=True,
        incident_type=IncidentType.flood.value,
        location_text="Aluva, Ernakulam",
        people_affected=5,
        urgency_cues=["submerged"],
        model="qwen2.5:1.5b",
        prompt_version="v1",
        created_at=datetime(2026, 7, 30, 6, 42, tzinfo=timezone.utc),
    )
    resource_orm = EmergencyResource(
        id=uuid.uuid4(),
        name="Kerala Fire & Rescue Station Aluva",
        resource_type=ResourceType.fire_station.value,
        district="Ernakulam",
        lat=10.1076,
        lon=76.3516,
        total_units=4,
        available_units=3,
        is_active=True,
    )
    incident_orm = Incident(
        id=uuid.uuid4(),
        incident_type=IncidentType.flood.value,
        status=IncidentStatus.dispatched.value,
        severity_score=7.55,
        district="Ernakulam",
        location_text="Aluva, Ernakulam",
        centroid_lat=10.1004,
        centroid_lon=76.3570,
        report_count=1,
        people_affected_est=5,
        first_seen_at=datetime(2026, 7, 30, 6, 42, tzinfo=timezone.utc),
        last_updated_at=datetime(2026, 7, 30, 6, 42, tzinfo=timezone.utc),
    )
    route_orm = DispatchRoute(
        id=uuid.uuid4(),
        incident_id=incident_orm.id,
        resource_id=resource_orm.id,
        distance_meters=1250.0,
        eta_seconds=115.0,
        route_geojson={"type": "LineString", "coordinates": [[76.3516, 10.1076], [76.3570, 10.1004]]},
        status=DispatchStatus.recommended.value,
        created_at=datetime(2026, 7, 30, 6, 42, tzinfo=timezone.utc),
    )

    mock_session = AsyncMock()
    res_report = MagicMock()
    res_report.scalar_one_or_none.return_value = report_orm
    res_extracted = MagicMock()
    res_extracted.scalar_one_or_none.return_value = extracted_orm
    res_resources = MagicMock()
    res_resources.scalars.return_value.all.return_value = [resource_orm]
    mock_session.execute.side_effect = [res_report, res_extracted, res_resources]

    @asynccontextmanager
    async def fake_get_session():
        yield mock_session

    mock_bus = MagicMock()
    mock_bus.publish = AsyncMock()
    mock_bus.ack = AsyncMock()
    mock_bus.nack = AsyncMock()

    extracted_payload = ReportExtractedEvent(
        report_id=report_id,
        extracted_id=extracted_id,
        incident_type=IncidentType.flood,
        location_text="Aluva, Ernakulam",
        people_affected=5,
        urgency_cues=["submerged"],
        lat=None,
        lon=None,
        received_at=report_orm.received_at,
        text=report_orm.text,
    ).model_dump(mode="json")

    with (
        patch("geospatial.worker.get_session", side_effect=fake_get_session),
        patch("geospatial.worker.event_bus", mock_bus),
        patch("geospatial.worker.cluster_or_create_incident", AsyncMock(return_value=(incident_orm, True))),
        patch("geospatial.worker.compute_dispatch_plan", AsyncMock(return_value=[route_orm])),
    ):
        ok = await process_extracted_event(
            {
                "id": event_id,
                "report_id": report_id,
                "topic": "reports.extracted",
                "payload": extracted_payload,
                "attempts": 0,
            }
        )

    assert ok is True
    # Report coordinates backfilled from offline geocoder
    assert report_orm.lat == pytest.approx(10.1004)
    assert report_orm.lon == pytest.approx(76.3570)

    mock_bus.publish.assert_awaited_once()
    pub_kwargs = mock_bus.publish.call_args.kwargs
    assert pub_kwargs["topic"] == "incidents.routed"
    assert pub_kwargs["report_id"] == report_id
    routed_payload = pub_kwargs["payload"]
    assert routed_payload["is_new_incident"] is True
    assert routed_payload["incident"]["district"] == "Ernakulam"
    assert len(routed_payload["routes"]) == 1
    assert routed_payload["routes"][0]["resource_name"] == "Kerala Fire & Rescue Station Aluva"
    assert routed_payload["routes"][0]["route_geojson"]["type"] == "LineString"
    mock_bus.ack.assert_awaited_once_with(event_id, session=mock_session)

    # --- Case B: Out-of-Kerala report (Chennai) -> skipped & acked ---
    chennai_event_id = uuid.uuid4()
    chennai_report_id = uuid.uuid4()
    mock_bus.publish.reset_mock()
    mock_bus.ack.reset_mock()
    mock_session.execute.side_effect = None

    chennai_payload = ReportExtractedEvent(
        report_id=chennai_report_id,
        extracted_id=uuid.uuid4(),
        incident_type=IncidentType.flood,
        location_text="Anna Salai, Chennai",
        lat=13.0827,
        lon=80.2707,
    ).model_dump(mode="json")

    with (
        patch("geospatial.worker.get_session", side_effect=fake_get_session),
        patch("geospatial.worker.event_bus", mock_bus),
        patch("geospatial.worker.cluster_or_create_incident", AsyncMock()) as mock_cluster,
    ):
        ok_outside = await process_extracted_event(
            {
                "id": chennai_event_id,
                "report_id": chennai_report_id,
                "topic": "reports.extracted",
                "payload": chennai_payload,
                "attempts": 0,
            }
        )

    assert ok_outside is True
    mock_cluster.assert_not_awaited()
    mock_bus.publish.assert_not_awaited()
    mock_bus.ack.assert_awaited_once_with(chennai_event_id, session=mock_session)


# ---------------------------------------------------------------------------
# 4. Kerala demo dataset validation
# ---------------------------------------------------------------------------

def test_kerala_demo_dataset_schema_and_coverage():
    """Verify data/kerala_demo.json validates cleanly through ReplayXAdapter & RawReport."""
    demo_path = Path(__file__).resolve().parent.parent / "data" / "kerala_demo.json"
    assert demo_path.exists()

    records = json.loads(demo_path.read_text(encoding="utf-8"))
    assert len(records) == 10

    adapter = ReplayXAdapter()
    raw_reports = [adapter.to_raw_report(rec) for rec in records]
    assert all(isinstance(r, RawReport) for r in raw_reports)

    # First 3 Wayanad landslide reports must be within 15 minutes and inside Wayanad
    landslides = [rec for rec in records if rec["label"] == "landslide"]
    assert len(landslides) == 3
    t_first = datetime.fromisoformat(landslides[0]["created_at"].replace("Z", "+00:00"))
    t_last = datetime.fromisoformat(landslides[-1]["created_at"].replace("Z", "+00:00"))
    assert (t_last - t_first) <= timedelta(minutes=15)

    # Confirm 9 records resolve inside Kerala and 1 Chennai record is filtered out
    resolved = [
        resolve_kerala_location(rec.get("lat"), rec.get("lon"), rec.get("text"))
        for rec in records
    ]
    in_kerala = [r for r in resolved if r is not None]
    out_of_kerala = [r for r in resolved if r is None]
    assert len(in_kerala) == 9
    assert len(out_of_kerala) == 1
    assert records[-1]["lat"] == pytest.approx(13.0827)
    assert records[-1]["lon"] == pytest.approx(80.2707)
