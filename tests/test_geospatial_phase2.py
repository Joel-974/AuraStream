"""
tests/test_geospatial_phase2.py — Unit & integration tests for Geospatial Phase 2.

Covers:
  1. Kerala bounding-box validation, nearest-district centroid mapping, and
     offline-first Kerala text geocoding (60+ places).
  2. OSRM response parsing with mocked httpx responses and Haversine/tortuosity
     fallback when OSRM is unreachable, timed out, or rate-limited.
  3. PostGIS find_nearest_resources query compilation and end-to-end
     compute_dispatch_plan generation, fastest-ETA selection, GeoJSON LineString
     structure, unit decrement, and idempotency.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from sqlalchemy.dialects import postgresql

from geospatial.geocoder import (
    KERALA_DISTRICT_CENTROIDS,
    KERALA_PLACES,
    haversine_meters,
    is_within_kerala,
    resolve_kerala_location,
)
from geospatial.router import (
    FALLBACK_SPEED_MPS,
    FALLBACK_TORTUOSITY_FACTOR,
    INCIDENT_RESOURCE_REQUIREMENTS,
    OSRM_USER_AGENT,
    compute_dispatch_plan,
    fetch_osrm_route,
    find_nearest_resources,
)
from ingestion.models import DispatchRoute, EmergencyResource, Incident
from shared.schemas import DispatchStatus, IncidentStatus, IncidentType, ResourceType


# ---------------------------------------------------------------------------
# 1. Geocoder tests
# ---------------------------------------------------------------------------

def test_kerala_places_catalog_coverage_and_bounds():
    """Verify 14 district centroids and 60+ Kerala places all inside Kerala bounds."""
    assert len(KERALA_DISTRICT_CENTROIDS) == 14
    assert len(KERALA_PLACES) >= 60

    for district, (lat, lon) in KERALA_DISTRICT_CENTROIDS.items():
        assert is_within_kerala(lat, lon), f"Centroid out of bounds for {district}"

    for place, (lat, lon, district) in KERALA_PLACES.items():
        assert is_within_kerala(lat, lon), f"Place out of bounds: {place}"
        assert district in KERALA_DISTRICT_CENTROIDS


def test_resolve_kerala_location_coordinates():
    """Valid Kerala coords resolve to nearest district; out-of-state coords return None."""
    # Kochi / Ernakulam
    res = resolve_kerala_location(9.9746, 76.2804, None)
    assert res == (9.9746, 76.2804, "Ernakulam")

    # Meppadi / Wayanad
    res_w = resolve_kerala_location(11.5553, 76.1353, None)
    assert res_w == (11.5553, 76.1353, "Wayanad")

    # Out-of-state (Bengaluru, Chennai) must return None
    assert resolve_kerala_location(12.9716, 77.5946, None) is None
    assert resolve_kerala_location(13.0827, 80.2707, "Meppadi") is None


def test_resolve_kerala_location_text():
    """Text geocoding resolves hotspots/towns case-insensitively with town priority."""
    res = resolve_kerala_location(None, None, "Heavy landslide near Meppadi, Wayanad")
    assert res is not None
    lat, lon, district = res
    assert district == "Wayanad"
    assert (lat, lon) == KERALA_PLACES["meppadi"][:2]

    # Multi-word match should beat single-word substring ("Fort Kochi" vs "Kochi")
    fk = resolve_kerala_location(None, None, "Seawall breach reported at Fort Kochi!")
    assert fk == KERALA_PLACES["fort kochi"]

    # Other key Kerala towns/hotspots
    assert resolve_kerala_location(None, None, "Water rising in Kuttanad")[2] == "Alappuzha"
    assert resolve_kerala_location(None, None, "Bridge flooded near Erattupetta")[2] == "Kottayam"
    assert resolve_kerala_location(None, None, "Fire at Kazhakkoottam")[2] == "Thiruvananthapuram"

    # Unresolvable text returns None
    assert resolve_kerala_location(None, None, "Unknown street somewhere far away") is None
    assert resolve_kerala_location(None, None, "   ") is None


# ---------------------------------------------------------------------------
# 2. OSRM client & fallback tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_fetch_osrm_route_success(monkeypatch):
    """Verify OSRM HTTP 200 parsing, URL, and custom User-Agent header."""
    monkeypatch.setenv("OSRM_BASE_URL", "http://mock-osrm.local")
    monkeypatch.setenv("OSRM_TIMEOUT_SECONDS", "3.0")

    mock_geojson = {
        "type": "LineString",
        "coordinates": [[76.0830, 11.6085], [76.1100, 11.5800], [76.1353, 11.5553]],
    }
    mock_response = httpx.Response(
        200,
        json={
            "code": "Ok",
            "routes": [
                {
                    "distance": 18450.2,
                    "duration": 1520.5,
                    "geometry": mock_geojson,
                }
            ],
        },
    )

    mock_get = AsyncMock(return_value=mock_response)

    with patch("geospatial.router.httpx.AsyncClient.get", new=mock_get):
        route = await fetch_osrm_route(76.0830, 11.6085, 76.1353, 11.5553)

    assert route["fallback"] is False
    assert route["distance_meters"] == pytest.approx(18450.2)
    assert route["eta_seconds"] == pytest.approx(1520.5)
    assert route["geometry"] == mock_geojson

    called_url = mock_get.call_args.args[0]
    called_headers = mock_get.call_args.kwargs["headers"]
    assert called_url == (
        "http://mock-osrm.local/route/v1/driving/"
        "76.083,11.6085;76.1353,11.5553?overview=full&geometries=geojson"
    )
    assert called_headers["User-Agent"] == OSRM_USER_AGENT


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "side_effect_or_resp",
    [
        httpx.ReadTimeout("OSRM timeout"),
        httpx.ConnectError("OSRM unreachable"),
        httpx.Response(429, json={"message": "Too Many Requests"}),
        httpx.Response(200, json={"code": "NoRoute", "routes": []}),
    ],
)
async def test_fetch_osrm_route_fallback(side_effect_or_resp):
    """Verify graceful Haversine * 1.35 tortuosity fallback on errors/timeouts."""
    origin_lon, origin_lat = 76.0830, 11.6085
    dest_lon, dest_lat = 76.1353, 11.5553

    if isinstance(side_effect_or_resp, Exception):
        mock_get = AsyncMock(side_effect=side_effect_or_resp)
    else:
        mock_get = AsyncMock(return_value=side_effect_or_resp)

    with patch("geospatial.router.httpx.AsyncClient.get", new=mock_get):
        route = await fetch_osrm_route(origin_lon, origin_lat, dest_lon, dest_lat)

    expected_dist = haversine_meters(origin_lat, origin_lon, dest_lat, dest_lon) * FALLBACK_TORTUOSITY_FACTOR
    expected_eta = expected_dist / FALLBACK_SPEED_MPS

    assert route["fallback"] is True
    assert route["distance_meters"] == pytest.approx(expected_dist)
    assert route["eta_seconds"] == pytest.approx(expected_eta)
    assert route["geometry"] == {
        "type": "LineString",
        "coordinates": [[origin_lon, origin_lat], [dest_lon, dest_lat]],
    }


# ---------------------------------------------------------------------------
# 3. PostGIS query & compute_dispatch_plan end-to-end tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_find_nearest_resources_query_structure():
    """Verify find_nearest_resources executes PostGIS ST_Distance ordering and returns tuples."""
    res_1 = EmergencyResource(
        id=uuid.uuid4(),
        name="NDRF Forward Staging Hub Wayanad",
        resource_type=ResourceType.ndrf_hub.value,
        district="Wayanad",
        lat=11.5847,
        lon=76.1154,
        total_units=4,
        available_units=4,
        is_active=True,
    )
    mock_result = MagicMock()
    mock_result.all.return_value = [(res_1, 3910.4)]

    session = AsyncMock()
    session.execute.return_value = mock_result

    results = await find_nearest_resources(session, 11.5553, 76.1353, ResourceType.ndrf_hub, limit=2)
    assert results == [(res_1, 3910.4)]

    stmt = session.execute.call_args.args[0]
    compiled = str(stmt.compile(dialect=postgresql.dialect()))
    assert "ST_Distance" in compiled
    assert "emergency_resources.is_active IS true" in compiled
    assert "emergency_resources.available_units >" in compiled
    assert "ORDER BY distance_meters ASC" in compiled


@pytest.mark.asyncio
async def test_compute_dispatch_plan_end_to_end_and_idempotent():
    """Verify fastest-ETA selection, DispatchRoute creation, unit decrement, and idempotency."""
    assert set(INCIDENT_RESOURCE_REQUIREMENTS.keys()) == {
        IncidentType.flood,
        IncidentType.landslide,
        IncidentType.fire,
        IncidentType.building_collapse,
        IncidentType.accident,
        IncidentType.medical,
        IncidentType.other,
    }

    incident = Incident(
        id=uuid.uuid4(),
        incident_type=IncidentType.landslide.value,
        status=IncidentStatus.open.value,
        severity_score=9.0,
        district="Wayanad",
        location_text="Meppadi",
        centroid_lat=11.5553,
        centroid_lon=76.1353,
        report_count=3,
        people_affected_est=10,
        first_seen_at=datetime.now(timezone.utc),
        last_updated_at=datetime.now(timezone.utc),
    )

    ndrf = EmergencyResource(
        id=uuid.uuid4(),
        name="NDRF Forward Staging Hub Wayanad",
        resource_type=ResourceType.ndrf_hub.value,
        district="Wayanad",
        lat=11.5847,
        lon=76.1154,
        total_units=4,
        available_units=4,
        is_active=True,
    )
    fire_slow = EmergencyResource(
        id=uuid.uuid4(),
        name="Kerala Fire & Rescue Station Kalpetta",
        resource_type=ResourceType.fire_station.value,
        district="Wayanad",
        lat=11.6104,
        lon=76.0852,
        total_units=4,
        available_units=3,
        is_active=True,
    )
    fire_fast = EmergencyResource(
        id=uuid.uuid4(),
        name="Kerala Fire & Rescue Station Meppadi Outpost",
        resource_type=ResourceType.fire_station.value,
        district="Wayanad",
        lat=11.5600,
        lon=76.1300,
        total_units=2,
        available_units=1,
        is_active=True,
    )
    hospital = EmergencyResource(
        id=uuid.uuid4(),
        name="General Hospital Kalpetta",
        resource_type=ResourceType.hospital.value,
        district="Wayanad",
        lat=11.6085,
        lon=76.0830,
        total_units=6,
        available_units=5,
        is_active=True,
    )

    # First call sees no existing routes
    existing_none_result = MagicMock()
    existing_none_result.scalars.return_value.all.return_value = []

    session = AsyncMock()
    session.add = MagicMock()
    session.execute.return_value = existing_none_result

    async def fake_find_nearest(_sess, _lat, _lon, res_type, limit=3):
        if res_type == ResourceType.ndrf_hub:
            return [(ndrf, 3900.0)]
        if res_type == ResourceType.fire_station:
            return [(fire_slow, 8200.0), (fire_fast, 8500.0)]
        if res_type == ResourceType.hospital:
            return [(hospital, 8100.0)]
        return []

    async def fake_osrm(origin_lon, origin_lat, dest_lon, dest_lat):
        # Give fire_fast a noticeably shorter ETA than fire_slow
        is_fire_fast = abs(origin_lat - fire_fast.lat) < 1e-6
        eta = 240.0 if is_fire_fast else 900.0
        dist = 2100.0 if is_fire_fast else 9500.0
        return {
            "distance_meters": dist,
            "eta_seconds": eta,
            "geometry": {
                "type": "LineString",
                "coordinates": [[origin_lon, origin_lat], [dest_lon, dest_lat]],
            },
            "fallback": False,
        }

    with (
        patch("geospatial.router.find_nearest_resources", side_effect=fake_find_nearest),
        patch("geospatial.router.fetch_osrm_route", side_effect=fake_osrm),
    ):
        routes = await compute_dispatch_plan(session, incident)

    # Landslide requires ndrf_hub, fire_station, hospital -> 3 routes
    assert len(routes) == 3
    by_resource_id = {r.resource_id: r for r in routes}
    assert ndrf.id in by_resource_id
    assert fire_fast.id in by_resource_id
    assert fire_slow.id not in by_resource_id
    assert hospital.id in by_resource_id

    for route in routes:
        assert isinstance(route, DispatchRoute)
        assert route.incident_id == incident.id
        assert route.status == DispatchStatus.recommended.value
        assert route.route_geojson["type"] == "LineString"
        assert len(route.route_geojson["coordinates"]) == 2
        assert route.distance_meters > 0
        assert route.eta_seconds > 0

    assert ndrf.available_units == 3
    assert fire_fast.available_units == 0
    assert fire_slow.available_units == 3  # untouched
    assert hospital.available_units == 4
    assert incident.status == IncidentStatus.dispatched.value
    assert session.flush.await_count == 1

    # Second call must be idempotent: returns existing routes, no new adds/decrements
    existing_some_result = MagicMock()
    existing_some_result.scalars.return_value.all.return_value = routes
    session.execute.return_value = existing_some_result
    session.add.reset_mock()

    routes_second = await compute_dispatch_plan(session, incident)
    assert routes_second == routes
    assert session.add.call_count == 0
    assert ndrf.available_units == 3
    assert fire_fast.available_units == 0
    assert hospital.available_units == 4
