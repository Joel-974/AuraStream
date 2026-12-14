"""
tests/test_end_to_end_integration.py — Unified Step 3 End-to-End Integration Tests.

Covers:
  1. Unified FastAPI app (ingestion.api.main:app) serving /dashboard, /v1/geospatial/resources,
     /api/v1/preprocess/report, /api/v1/classify-report, and /ws/incidents from one instance.
  2. End-to-end pipeline simulation:
     raw noisy Kerala text report -> clean_text() -> extract_details() + DisasterClassifier
     + DecisionEngine -> ClassificationResultRecord + DecisionRecord persistence
     -> ReportExtractedEvent with triage priority -> cluster_or_create_incident (with priority boost)
     -> compute_dispatch_plan -> enriched incident payload with priority, review flag, & OSRM route.
  3. POST /v1/geospatial/incidents/{source_id}/merge/{target_id} merges clusters and
     broadcasts incident_merged over WebSockets.
"""
from __future__ import annotations

import os
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient

os.environ["TESTING"] = "1"
os.environ.setdefault(
    "DATABASE_URL",
    "postgresql+asyncpg://aura:aura_secret@localhost:5432/aurastream",
)

from classification.ingestion_adapter import get_async_decision_repository
from geospatial.api import fetch_enriched_incidents, ws_manager
from geospatial.cluster import cluster_or_create_incident, compute_severity_score
from geospatial.router import compute_dispatch_plan
from ingestion.api.main import app
from ingestion.models import (
    ClassificationResultRecord,
    DecisionRecord,
    DispatchRoute,
    EmergencyResource,
    ExtractedDetails,
    Incident,
    RawReport,
)
from ingestion.worker import main as worker_main
from ingestion.worker.extract import RawExtraction
from shared.schemas import (
    DispatchStatus,
    IncidentStatus,
    IncidentType,
    ReportExtractedEvent,
    ResourceType,
)


# ---------------------------------------------------------------------------
# 1. Unified FastAPI App Route & WebSocket Coverage
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_unified_app_serves_all_module_endpoints_and_websocket():
    """Verify ingestion.api.main:app exposes dashboard, geospatial, preprocessing, classification & WS."""
    mock_session = AsyncMock()

    @asynccontextmanager
    async def fake_get_session():
        yield mock_session

    resource_payload = {
        "id": str(uuid.uuid4()),
        "name": "Kerala Fire & Rescue Station Aluva",
        "resource_type": ResourceType.fire_station.value,
        "district": "Ernakulam",
        "lat": 10.1076,
        "lon": 76.3516,
        "total_units": 4,
        "available_units": 4,
        "contact_phone": "+91-484-2624101",
        "is_active": True,
    }

    async def no_db_repo():
        yield None

    app.dependency_overrides[get_async_decision_repository] = no_db_repo
    try:
        transport = ASGITransport(app=app)
        with (
            patch("geospatial.api.get_session", side_effect=fake_get_session),
            patch("geospatial.api.fetch_active_resources", AsyncMock(return_value=[resource_payload])),
        ):
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                dash_resp = await client.get("/dashboard")
                assert dash_resp.status_code == 200
                assert "NEEDS REVIEW" in dash_resp.text
                assert "incident_merged" in dash_resp.text

                res_resp = await client.get("/v1/geospatial/resources")
                assert res_resp.status_code == 200
                assert res_resp.json()["count"] == 1

                prep_resp = await client.post(
                    "/api/v1/preprocess/report",
                    json={
                        "report_id": "e2e-prep-1",
                        "text": "SEVERE FLOOD!! https://t.co/abc #Aluva 5 people trapped!",
                    },
                )
                assert prep_resp.status_code == 200
                prep_body = prep_resp.json()
                assert prep_body["processing_status"] == "valid"
                assert prep_body["cleaned_text"] == "severe flood! aluva 5 people trapped!"

                cls_resp = await client.post(
                    "/api/v1/classify-report",
                    json={
                        "report_id": "e2e-cls-1",
                        "text": "4 people injured and trapped in Aluva landslide needing immediate rescue",
                    },
                )
                assert cls_resp.status_code == 200
                cls_body = cls_resp.json()
                assert cls_body["report_id"] == "e2e-cls-1"
                assert "classification" in cls_body
                assert "decision" in cls_body

        sample_snapshot = {
            "type": "snapshot",
            "resources": [resource_payload],
            "incidents": [
                {
                    "id": str(uuid.uuid4()),
                    "incident_type": "flood",
                    "status": "dispatched",
                    "severity_score": 8.4,
                    "district": "Ernakulam",
                    "location_text": "Aluva",
                    "centroid_lat": 10.1004,
                    "centroid_lon": 76.3570,
                    "report_count": 1,
                    "people_affected_est": 5,
                    "suggested_priority": "immediate",
                    "assigned_authority": "medical_and_rescue",
                    "human_review_required": True,
                    "decisions": [],
                    "dispatch_routes": [],
                    "reports_summary": {"linked_count": 1, "channels": ["telegram"], "urgency_cues": []},
                }
            ],
        }
        with (
            patch.object(ws_manager, "build_snapshot", AsyncMock(return_value=sample_snapshot)),
            patch.object(ws_manager, "ensure_poller_started", MagicMock()),
        ):
            with TestClient(app) as ws_client:
                with ws_client.websocket_connect("/ws/incidents") as ws:
                    msg = ws.receive_json()
                    assert msg["type"] == "snapshot"
                    assert msg["incidents"][0]["suggested_priority"] == "immediate"
                    assert msg["incidents"][0]["human_review_required"] is True
    finally:
        app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# 2. End-to-End Pipeline: RawReport -> Worker Triage -> Cluster -> OSRM -> API
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_end_to_end_worker_triage_clustering_dispatch_and_enriched_api():
    """
    Simulate full pipeline flow for a noisy Kerala report:
    clean_text -> extract_details + DisasterClassifier + DecisionEngine
    -> persisted ClassificationResultRecord & DecisionRecord -> ReportExtractedEvent
    -> cluster_or_create_incident (with priority boost) -> compute_dispatch_plan
    -> fetch_enriched_incidents payload with priority, review flag, and OSRM route.
    """
    report_id = uuid.uuid4()
    event_id = uuid.uuid4()
    received_at = datetime(2026, 7, 30, 10, 0, tzinfo=timezone.utc)
    noisy_text = "URGENT!! 6 people injured and trapped in Aluva flood!! https://t.co/xyz @kerala"

    raw_report = RawReport(
        id=report_id,
        source="telegram",
        source_chat_id="kerala_sos",
        source_msg_id="msg_e2e_1",
        user_hash="user_hash_e2e",
        received_at=received_at,
        modality="text",
        text=noisy_text,
        lat=10.1004,
        lon=76.3570,
        raw_payload={"text": noisy_text},
        status="received",
    )

    added_worker_objects: list[object] = []
    published_events: list[tuple[str, dict]] = []

    worker_session = AsyncMock()
    worker_session.add = MagicMock(side_effect=lambda obj: added_worker_objects.append(obj))

    @asynccontextmanager
    async def fake_worker_session():
        yield worker_session

    async def fake_extract(cleaned: str):
        assert "https://" not in cleaned
        assert "@kerala" not in cleaned
        assert cleaned == "urgent! 6 people injured and trapped in aluva flood!"
        return (
            RawExtraction(
                is_report=True,
                incident_type=IncidentType.flood,
                location_text="Aluva, Ernakulam",
                people_affected=6,
                urgency_cues=["trapped", "urgent"],
                language="en",
            ),
            "qwen2.5:3b",
            "v1",
        )

    async def fake_publish(topic: str, payload: dict, *, session=None, report_id=None):
        published_events.append((topic, payload))
        return uuid.uuid4()

    with (
        patch.object(worker_main, "extract_details", side_effect=fake_extract),
        patch.object(worker_main, "get_session", side_effect=fake_worker_session),
        patch.object(worker_main.event_bus, "publish", side_effect=fake_publish),
        patch.object(worker_main.event_bus, "ack", AsyncMock()),
    ):
        ok = await worker_main.process_event(
            {
                "id": str(event_id),
                "report_id": str(report_id),
                "payload": {
                    "id": str(report_id),
                    "modality": "text",
                    "text": noisy_text,
                    "lat": 10.1004,
                    "lon": 76.3570,
                    "received_at": received_at.isoformat(),
                },
                "attempts": 0,
            }
        )

    assert ok is True
    # RawReport original text untouched; worker persisted ExtractedDetails, ClassificationResultRecord, DecisionRecord
    assert raw_report.text == noisy_text
    extracted_orm = next(o for o in added_worker_objects if isinstance(o, ExtractedDetails))
    cls_orm = next(o for o in added_worker_objects if isinstance(o, ClassificationResultRecord))
    dec_orm = next(o for o in added_worker_objects if isinstance(o, DecisionRecord))

    assert cls_orm.report_id == report_id
    assert dec_orm.classification_id == cls_orm.id
    assert dec_orm.suggested_priority in (
        "immediate",
        "high",
        "medium",
        "low",
        "requires_review",
    )
    assert dec_orm.human_review_required is True

    # Verify published ReportExtractedEvent carries triage fields
    assert len(published_events) == 1
    pub_topic, pub_payload = published_events[0]
    assert pub_topic == "reports.extracted"
    extracted_event = ReportExtractedEvent.model_validate(pub_payload)
    assert extracted_event.suggested_priority == dec_orm.suggested_priority
    assert extracted_event.assigned_authority == dec_orm.assigned_authority
    assert extracted_event.human_review_required is True

    # Verify priority severity boost on cluster_or_create_incident
    base_score = compute_severity_score(
        IncidentType.flood, 6, ["trapped", "urgent"], report_count=1
    )
    boosted_score = compute_severity_score(
        IncidentType.flood, 6, ["trapped", "urgent"], report_count=1, suggested_priority="immediate"
    )
    assert boosted_score == pytest.approx(min(10.0, round(base_score + 0.8, 2)))

    cluster_session = AsyncMock()
    cluster_session.add = MagicMock()
    no_match = MagicMock()
    no_match.scalar_one_or_none.return_value = None
    no_ext_match = MagicMock()
    no_ext_match.scalars.return_value.all.return_value = []
    cluster_session.execute.side_effect = [no_match, no_ext_match]

    incident_orm, is_new = await cluster_or_create_incident(
        cluster_session,
        raw_report,
        extracted_orm,
        10.1004,
        76.3570,
        "Ernakulam",
        suggested_priority="immediate",
    )
    assert is_new is True
    assert incident_orm.severity_score == boosted_score
    assert raw_report.incident_id == incident_orm.id

    # Compute OSRM dispatch plan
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
    osrm_geometry = {
        "type": "LineString",
        "coordinates": [[76.3516, 10.1076], [76.3570, 10.1004]],
    }

    dispatch_session = AsyncMock()
    dispatch_session.add = MagicMock()
    existing_routes_res = MagicMock()
    existing_routes_res.scalars.return_value.all.return_value = []
    empty_res = MagicMock()
    empty_res.all.return_value = []
    nearest_res = MagicMock()
    nearest_res.all.return_value = [(resource_orm, 950.0)]
    dispatch_session.execute.side_effect = [
        existing_routes_res,
        empty_res,      # ndrf_hub
        nearest_res,    # fire_station
        empty_res,      # hospital
    ]

    with patch(
        "geospatial.router.fetch_osrm_route",
        AsyncMock(
            return_value={
                "distance_meters": 1180.0,
                "eta_seconds": 110.0,
                "geometry": osrm_geometry,
            }
        ),
    ):
        routes = await compute_dispatch_plan(dispatch_session, incident_orm)

    assert len(routes) == 1
    route_orm = routes[0]
    assert route_orm.route_geojson == osrm_geometry
    assert incident_orm.status == IncidentStatus.dispatched.value

    # Enriched API payload surfaces priority, assigned_authority, human_review_required, and dispatch route
    api_session = AsyncMock()
    r_inc = MagicMock()
    r_inc.scalars.return_value.all.return_value = [incident_orm]
    r_routes = MagicMock()
    r_routes.all.return_value = [(route_orm, resource_orm)]
    r_reports = MagicMock()
    r_reports.scalars.return_value.all.return_value = [raw_report]
    r_ext = MagicMock()
    r_ext.all.return_value = [(raw_report.id, extracted_orm.urgency_cues)]
    r_dec = MagicMock()
    r_dec.all.return_value = [(dec_orm, cls_orm)]
    api_session.execute.side_effect = [r_inc, r_routes, r_reports, r_ext, r_dec]

    enriched = await fetch_enriched_incidents(api_session)
    assert len(enriched) == 1
    item = enriched[0]
    assert item["suggested_priority"] == dec_orm.suggested_priority
    assert item["assigned_authority"] == dec_orm.assigned_authority
    assert item["human_review_required"] is True
    assert len(item["decisions"]) == 1
    assert len(item["dispatch_routes"]) == 1
    assert item["dispatch_routes"][0]["route_geojson"] == osrm_geometry


# ---------------------------------------------------------------------------
# 3. POST /v1/geospatial/incidents/{source_id}/merge/{target_id}
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_merge_geospatial_incidents_endpoint_merges_and_broadcasts():
    """POST /v1/geospatial/incidents/{source}/merge/{target} merges clusters and broadcasts WS update."""
    source_id = uuid.uuid4()
    target_id = uuid.uuid4()

    target_orm = Incident(
        id=target_id,
        incident_code="INC-0001",
        incident_type=IncidentType.flood.value,
        status=IncidentStatus.open.value,
        severity_score=7.5,
        district="Ernakulam",
        location_text="Aluva",
        centroid_lat=10.1004,
        centroid_lon=76.3570,
        report_count=3,
        people_affected_est=8,
        first_seen_at=datetime.now(timezone.utc),
        last_updated_at=datetime.now(timezone.utc),
    )

    merged_payload = {
        "id": str(target_id),
        "incident_code": "INC-0001",
        "incident_type": "flood",
        "status": "open",
        "merged_into": None,
        "severity_score": 7.5,
        "district": "Ernakulam",
        "location_text": "Aluva",
        "centroid_lat": 10.1004,
        "centroid_lon": 76.3570,
        "report_count": 3,
        "people_affected_est": 8,
        "suggested_priority": "immediate",
        "assigned_authority": "medical_and_rescue",
        "human_review_required": True,
        "reason_codes": ["CRITICAL_HUMANITARIAN_NEED"],
        "decisions": [],
        "dispatch_routes": [],
        "reports_summary": {"linked_count": 3, "channels": ["telegram"], "urgency_cues": []},
    }

    mock_session = AsyncMock()

    @asynccontextmanager
    async def fake_get_session():
        yield mock_session

    mock_broadcast = AsyncMock()
    transport = ASGITransport(app=app)

    with (
        patch("geospatial.api.get_session", side_effect=fake_get_session),
        patch("geospatial.api.merge_incidents", AsyncMock(return_value=target_orm)) as mock_merge,
        patch("geospatial.api.fetch_enriched_incidents", AsyncMock(return_value=[merged_payload])),
        patch.object(ws_manager, "broadcast", mock_broadcast),
    ):
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(f"/v1/geospatial/incidents/{source_id}/merge/{target_id}")
            assert resp.status_code == 200
            body = resp.json()
            assert body["status"] == "merged"
            assert body["source_incident_id"] == str(source_id)
            assert body["incident"]["id"] == str(target_id)
            assert body["incident"]["report_count"] == 3

    mock_merge.assert_awaited_once_with(mock_session, source_id, target_id)
    mock_broadcast.assert_awaited_once()
    ws_msg = mock_broadcast.call_args.args[0]
    assert ws_msg["type"] == "incident_merged"
    assert ws_msg["source_incident_id"] == str(source_id)
    assert ws_msg["incident"]["id"] == str(target_id)
