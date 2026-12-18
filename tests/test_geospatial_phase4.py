"""
tests/test_geospatial_phase4.py — API, Dashboard & WebSocket tests for Geospatial Phase 4.

Covers:
  1. GET /dashboard returns HTTP 200 with Leaflet and /ws/incidents wiring intact,
     and GET / redirects to /dashboard.
  2. GET /v1/geospatial/resources, GET /v1/geospatial/incidents, and
     POST /v1/geospatial/incidents/{id}/resolve return valid JSON, mark routes arrived,
     restore available_units cleanly (capped at total_units), and broadcast resolved events.
  3. WebSocket /ws/incidents handshake sends initial snapshot payload.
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

from geospatial.api import ws_manager
from ingestion.api.main import app
from ingestion.models import DispatchRoute, EmergencyResource, Incident
from shared.schemas import DispatchStatus, IncidentStatus, IncidentType, ResourceType


@pytest.mark.asyncio
async def test_dashboard_html_and_root_redirect():
    """GET /dashboard serves Leaflet + /ws/incidents UI; GET / redirects to /dashboard."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        root_resp = await client.get("/", follow_redirects=False)
        assert root_resp.status_code in (302, 307)
        assert root_resp.headers["location"] == "/dashboard"

        dash_resp = await client.get("/dashboard")
        assert dash_resp.status_code == 200
        html = dash_resp.text
        assert "leaflet" in html.lower()
        assert "World_Dark_Gray_Base" in html
        assert "World_Dark_Gray_Reference" in html
        assert "/ws/incidents" in html
        assert "/v1/geospatial/incidents/" in html
        assert "toast-container" in html
        assert "sound-toggle-btn" in html
        assert "setFeedTab('active')" in html
        assert "setFeedTab('resolved')" in html
        assert "RECOMMENDED ROUTES" in html
        assert "displayIncidentStatus" in html


@pytest.mark.asyncio
async def test_geospatial_rest_endpoints_and_resolve_restores_units():
    """Verify resources, incidents, and resolve endpoint behavior & unit restoration."""
    resource_id = uuid.uuid4()
    incident_id = uuid.uuid4()
    route_id = uuid.uuid4()

    resource_payload = {
        "id": str(resource_id),
        "name": "NDRF Forward Staging Hub Wayanad",
        "resource_type": ResourceType.ndrf_hub.value,
        "district": "Wayanad",
        "lat": 11.5847,
        "lon": 76.1154,
        "total_units": 4,
        "available_units": 3,
        "contact_phone": "+91-4936-204112",
        "is_active": True,
    }
    incident_payload = {
        "id": str(incident_id),
        "incident_type": IncidentType.landslide.value,
        "status": IncidentStatus.dispatched.value,
        "severity_score": 8.9,
        "district": "Wayanad",
        "location_text": "Meppadi",
        "centroid_lat": 11.5553,
        "centroid_lon": 76.1353,
        "report_count": 3,
        "people_affected_est": 8,
        "first_seen_at": datetime.now(timezone.utc).isoformat(),
        "last_updated_at": datetime.now(timezone.utc).isoformat(),
        "dispatch_routes": [
            {
                "id": str(route_id),
                "incident_id": str(incident_id),
                "resource_id": str(resource_id),
                "resource_name": "NDRF Forward Staging Hub Wayanad",
                "resource_type": ResourceType.ndrf_hub.value,
                "resource_district": "Wayanad",
                "resource_lat": 11.5847,
                "resource_lon": 76.1154,
                "distance_meters": 4500.0,
                "eta_seconds": 360.0,
                "route_geojson": {
                    "type": "LineString",
                    "coordinates": [[76.1154, 11.5847], [76.1353, 11.5553]],
                },
                "status": DispatchStatus.recommended.value,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
        ],
        "reports_summary": {
            "linked_count": 3,
            "channels": ["x"],
            "urgency_cues": ["trapped", "urgent"],
            "recent_reports": [],
        },
    }

    mock_session = AsyncMock()

    @asynccontextmanager
    async def fake_get_session():
        yield mock_session

    transport = ASGITransport(app=app)

    # 1. GET /v1/geospatial/resources & GET /v1/geospatial/incidents
    with (
        patch("geospatial.api.get_session", side_effect=fake_get_session),
        patch("geospatial.api.fetch_active_resources", AsyncMock(return_value=[resource_payload])),
        patch("geospatial.api.fetch_enriched_incidents", AsyncMock(return_value=[incident_payload])),
    ):
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            res_resp = await client.get("/v1/geospatial/resources")
            assert res_resp.status_code == 200
            res_data = res_resp.json()
            assert res_data["count"] == 1
            assert res_data["resources"][0]["name"] == "NDRF Forward Staging Hub Wayanad"

            inc_resp = await client.get("/v1/geospatial/incidents")
            assert inc_resp.status_code == 200
            inc_data = inc_resp.json()
            assert inc_data["count"] == 1
            assert inc_data["incidents"][0]["report_count"] == 3
            assert inc_data["incidents"][0]["dispatch_routes"][0]["route_geojson"]["type"] == "LineString"

    # 2. POST /v1/geospatial/incidents/{id}/resolve
    inc_orm = Incident(
        id=incident_id,
        incident_type=IncidentType.landslide.value,
        status=IncidentStatus.dispatched.value,
        severity_score=8.9,
        district="Wayanad",
        location_text="Meppadi",
        centroid_lat=11.5553,
        centroid_lon=76.1353,
        report_count=3,
        people_affected_est=8,
        first_seen_at=datetime.now(timezone.utc),
        last_updated_at=datetime.now(timezone.utc),
    )
    route_orm = DispatchRoute(
        id=route_id,
        incident_id=incident_id,
        resource_id=resource_id,
        distance_meters=4500.0,
        eta_seconds=360.0,
        route_geojson={"type": "LineString", "coordinates": [[76.1154, 11.5847], [76.1353, 11.5553]]},
        status=DispatchStatus.recommended.value,
        created_at=datetime.now(timezone.utc),
    )
    res_orm = EmergencyResource(
        id=resource_id,
        name="NDRF Forward Staging Hub Wayanad",
        resource_type=ResourceType.ndrf_hub.value,
        district="Wayanad",
        lat=11.5847,
        lon=76.1154,
        total_units=4,
        available_units=3,
        is_active=True,
    )

    resolved_dict = {
        **incident_payload,
        "status": IncidentStatus.resolved.value,
        "dispatch_routes": [
            {**incident_payload["dispatch_routes"][0], "status": DispatchStatus.arrived.value}
        ],
    }

    exec_inc = MagicMock()
    exec_inc.scalar_one_or_none.return_value = inc_orm
    exec_routes = MagicMock()
    exec_routes.scalars.return_value.all.return_value = [route_orm]
    exec_resources = MagicMock()
    exec_resources.scalars.return_value.all.return_value = [res_orm]

    resolve_session = AsyncMock()
    resolve_session.execute.side_effect = [exec_inc, exec_routes, exec_resources]

    @asynccontextmanager
    async def fake_resolve_session():
        yield resolve_session

    mock_broadcast = AsyncMock()
    with (
        patch("geospatial.api.get_session", side_effect=fake_resolve_session),
        patch("geospatial.api.fetch_enriched_incidents", AsyncMock(return_value=[resolved_dict])),
        patch.object(ws_manager, "broadcast", mock_broadcast),
    ):
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(f"/v1/geospatial/incidents/{incident_id}/resolve")
            assert resp.status_code == 200
            body = resp.json()
            assert body["status"] == "resolved"
            assert body["incident"]["status"] == "resolved"

    assert inc_orm.status == IncidentStatus.resolved.value
    assert route_orm.status == DispatchStatus.arrived.value
    assert res_orm.available_units == 4  # restored from 3 -> 4 (capped at total_units=4)
    mock_broadcast.assert_awaited_once()
    assert mock_broadcast.call_args.args[0]["type"] == "incident_resolved"


def test_websocket_incidents_initial_snapshot():
    """WS /ws/incidents handshake must send initial snapshot JSON immediately."""
    sample_snapshot = {
        "type": "snapshot",
        "resources": [
            {
                "id": str(uuid.uuid4()),
                "name": "General Hospital Ernakulam",
                "resource_type": "hospital",
                "district": "Ernakulam",
                "lat": 9.9746,
                "lon": 76.2804,
                "total_units": 10,
                "available_units": 10,
                "contact_phone": "+91-484-2360002",
                "is_active": True,
            }
        ],
        "incidents": [],
    }

    with (
        patch.object(ws_manager, "build_snapshot", AsyncMock(return_value=sample_snapshot)),
        patch.object(ws_manager, "ensure_poller_started", MagicMock()),
    ):
        with TestClient(app) as client:
            with client.websocket_connect("/ws/incidents") as ws:
                msg = ws.receive_json()
                assert msg["type"] == "snapshot"
                assert len(msg["resources"]) == 1
                assert msg["resources"][0]["name"] == "General Hospital Ernakulam"
                assert msg["incidents"] == []


@pytest.mark.asyncio
async def test_geospatial_incidents_status_filter_and_snapshot_counts():
    """GET /v1/geospatial/incidents supports ?status=active|resolved|all and snapshot includes counts."""
    active_inc = {
        "id": str(uuid.uuid4()),
        "incident_type": IncidentType.flood.value,
        "status": IncidentStatus.dispatched.value,
        "severity_score": 7.5,
        "district": "Kollam",
        "centroid_lat": 8.8932,
        "centroid_lon": 76.6141,
        "report_count": 1,
        "people_affected_est": 4,
        "dispatch_routes": [],
    }
    resolved_inc = {
        "id": str(uuid.uuid4()),
        "incident_type": IncidentType.landslide.value,
        "status": IncidentStatus.resolved.value,
        "severity_score": 8.1,
        "district": "Wayanad",
        "centroid_lat": 11.5553,
        "centroid_lon": 76.1353,
        "report_count": 2,
        "people_affected_est": 6,
        "dispatch_routes": [],
    }

    mock_session = AsyncMock()

    @asynccontextmanager
    async def fake_get_session():
        yield mock_session

    transport = ASGITransport(app=app)
    with (
        patch("geospatial.api.get_session", side_effect=fake_get_session),
        patch("geospatial.api.fetch_active_resources", AsyncMock(return_value=[])),
        patch(
            "geospatial.api.fetch_enriched_incidents",
            AsyncMock(return_value=[active_inc, resolved_inc]),
        ),
    ):
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            all_resp = await client.get("/v1/geospatial/incidents?status=all")
            assert all_resp.status_code == 200
            all_data = all_resp.json()
            assert all_data["count"] == 2
            assert all_data["active_count"] == 1
            assert all_data["resolved_count"] == 1

            act_resp = await client.get("/v1/geospatial/incidents?status=active")
            assert act_resp.status_code == 200
            act_data = act_resp.json()
            assert act_data["count"] == 1
            assert act_data["incidents"][0]["id"] == active_inc["id"]

            res_resp = await client.get("/v1/geospatial/incidents?status=resolved")
            assert res_resp.status_code == 200
            res_data = res_resp.json()
            assert res_data["count"] == 1
            assert res_data["incidents"][0]["id"] == resolved_inc["id"]

        snapshot = await ws_manager.build_snapshot()
        assert snapshot["counts"] == {"active": 1, "resolved": 1, "total": 2}
