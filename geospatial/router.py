"""
geospatial/router.py — PostGIS + OSRM Emergency Dispatch Routing Engine.

Maps consolidated disaster incidents to required emergency resource types,
finds the nearest available units in PostGIS, fetches road-network routes & ETAs
via OSRM (with graceful Haversine + tortuosity fallback), and persists
idempotent DispatchRoute recommendations.
"""
from __future__ import annotations

import asyncio
import logging
import os
import uuid
from datetime import datetime, timezone
from typing import Any

import httpx
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from geospatial.geocoder import haversine_meters
from ingestion.models import DispatchRoute, EmergencyResource, Incident, geography_point
from shared.schemas import (
    DispatchStatus,
    IncidentStatus,
    IncidentType,
    ResourceType,
)

logger = logging.getLogger("aurastream.geospatial.router")

DEFAULT_OSRM_BASE_URL = "https://router.project-osrm.org"
DEFAULT_OSRM_TIMEOUT_SECONDS = 5.0
OSRM_USER_AGENT = "AuraStream-DisasterRouter/1.0"

FALLBACK_TORTUOSITY_FACTOR = 1.35
FALLBACK_SPEED_KMH = 40.0
FALLBACK_SPEED_MPS = (FALLBACK_SPEED_KMH * 1000.0) / 3600.0

INCIDENT_RESOURCE_REQUIREMENTS: dict[IncidentType, list[ResourceType]] = {
    IncidentType.flood: [
        ResourceType.ndrf_hub,
        ResourceType.fire_station,
        ResourceType.hospital,
    ],
    IncidentType.landslide: [
        ResourceType.ndrf_hub,
        ResourceType.fire_station,
        ResourceType.hospital,
    ],
    IncidentType.fire: [
        ResourceType.fire_station,
        ResourceType.hospital,
        ResourceType.police,
    ],
    IncidentType.building_collapse: [
        ResourceType.ndrf_hub,
        ResourceType.fire_station,
        ResourceType.hospital,
    ],
    IncidentType.accident: [
        ResourceType.hospital,
        ResourceType.police,
        ResourceType.fire_station,
    ],
    IncidentType.medical: [
        ResourceType.hospital,
    ],
    IncidentType.other: [
        ResourceType.police,
        ResourceType.fire_station,
    ],
}


def _fallback_route(
    origin_lon: float,
    origin_lat: float,
    dest_lon: float,
    dest_lat: float,
) -> dict[str, Any]:
    """Compute conservative straight-line tortuosity route & ETA fallback."""
    straight_m = haversine_meters(origin_lat, origin_lon, dest_lat, dest_lon)
    road_distance_m = straight_m * FALLBACK_TORTUOSITY_FACTOR
    eta_seconds = road_distance_m / FALLBACK_SPEED_MPS
    return {
        "distance_meters": float(road_distance_m),
        "eta_seconds": float(eta_seconds),
        "geometry": {
            "type": "LineString",
            "coordinates": [
                [float(origin_lon), float(origin_lat)],
                [float(dest_lon), float(dest_lat)],
            ],
        },
        "fallback": True,
    }


async def find_nearest_resources(
    session: AsyncSession,
    lat: float,
    lon: float,
    resource_type: ResourceType,
    limit: int = 3,
) -> list[tuple[EmergencyResource, float]]:
    """
    Query active emergency resources with available units ordered by PostGIS
    spherical geography distance ascending.
    """
    res_type_value = resource_type.value if isinstance(resource_type, ResourceType) else str(resource_type)
    target_geog = geography_point(lat, lon)
    distance_expr = func.ST_Distance(EmergencyResource.geom, target_geog).label("distance_meters")

    stmt = (
        select(EmergencyResource, distance_expr)
        .where(
            EmergencyResource.is_active.is_(True),
            EmergencyResource.available_units > 0,
            EmergencyResource.resource_type == res_type_value,
        )
        .order_by(distance_expr.asc())
        .limit(limit)
    )
    rows = (await session.execute(stmt)).all()
    return [(resource, float(distance_m)) for resource, distance_m in rows]


async def fetch_osrm_route(
    origin_lon: float,
    origin_lat: float,
    dest_lon: float,
    dest_lat: float,
) -> dict[str, Any]:
    """
    Fetch road-network route and ETA from OSRM.

    Falls back to Haversine * 1.35 tortuosity at 40 km/h with a 2-point
    GeoJSON LineString when OSRM is unavailable, times out, or returns an error.
    """
    base_url = os.environ.get("OSRM_BASE_URL", DEFAULT_OSRM_BASE_URL).rstrip("/")
    try:
        timeout_secs = float(os.environ.get("OSRM_TIMEOUT_SECONDS", DEFAULT_OSRM_TIMEOUT_SECONDS))
    except ValueError:
        timeout_secs = DEFAULT_OSRM_TIMEOUT_SECONDS

    url = (
        f"{base_url}/route/v1/driving/"
        f"{origin_lon},{origin_lat};{dest_lon},{dest_lat}"
        "?overview=full&geometries=geojson"
    )
    headers = {"User-Agent": OSRM_USER_AGENT}

    try:
        async with httpx.AsyncClient(timeout=timeout_secs) as client:
            resp = await client.get(url, headers=headers)

        if resp.status_code != 200:
            logger.warning(
                "OSRM returned HTTP %s for (%s,%s)->(%s,%s); using Haversine fallback.",
                resp.status_code,
                origin_lat,
                origin_lon,
                dest_lat,
                dest_lon,
            )
            return _fallback_route(origin_lon, origin_lat, dest_lon, dest_lat)

        data = resp.json()
        routes = data.get("routes") or []
        if data.get("code") != "Ok" or not routes:
            logger.warning(
                "OSRM returned code=%r with %d routes; using Haversine fallback.",
                data.get("code"),
                len(routes),
            )
            return _fallback_route(origin_lon, origin_lat, dest_lon, dest_lat)

        top_route = routes[0]
        geometry = top_route.get("geometry")
        if not isinstance(geometry, dict) or geometry.get("type") != "LineString":
            logger.warning("OSRM route missing LineString geometry; using Haversine fallback.")
            return _fallback_route(origin_lon, origin_lat, dest_lon, dest_lat)

        return {
            "distance_meters": float(top_route["distance"]),
            "eta_seconds": float(top_route["duration"]),
            "geometry": geometry,
            "fallback": False,
        }

    except (httpx.TimeoutException, httpx.RequestError, ValueError, KeyError, TypeError) as exc:
        logger.warning(
            "OSRM request failed (%s) for (%s,%s)->(%s,%s); using Haversine fallback.",
            exc,
            origin_lat,
            origin_lon,
            dest_lat,
            dest_lon,
        )
        return _fallback_route(origin_lon, origin_lat, dest_lon, dest_lat)


async def compute_dispatch_plan(
    session: AsyncSession,
    incident: Incident,
) -> list[DispatchRoute]:
    """
    Generate (or return existing) optimal dispatch routes for an incident.

    Idempotent: if DispatchRoute records already exist for `incident.id`,
    returns those existing routes without duplicating records or re-decrementing units.
    """
    existing_routes = (
        await session.execute(
            select(DispatchRoute)
            .where(DispatchRoute.incident_id == incident.id)
            .order_by(DispatchRoute.created_at.asc())
        )
    ).scalars().all()
    if existing_routes:
        return list(existing_routes)

    inc_type = (
        IncidentType(incident.incident_type)
        if isinstance(incident.incident_type, str)
        else incident.incident_type
    )
    required_types = INCIDENT_RESOURCE_REQUIREMENTS.get(inc_type, [])
    if not required_types:
        return []

    created_routes: list[DispatchRoute] = []

    for res_type in required_types:
        candidates = await find_nearest_resources(
            session,
            incident.centroid_lat,
            incident.centroid_lon,
            res_type,
            limit=2,
        )
        if not candidates:
            logger.warning(
                "No available %s resources found for incident %s.",
                res_type.value,
                incident.id,
            )
            continue

        route_results = await asyncio.gather(
            *(
                fetch_osrm_route(
                    resource.lon,
                    resource.lat,
                    incident.centroid_lon,
                    incident.centroid_lat,
                )
                for resource, _ in candidates
            )
        )

        best_resource, best_route = min(
            zip((resource for resource, _ in candidates), route_results),
            key=lambda pair: pair[1]["eta_seconds"],
        )

        dispatch_route = DispatchRoute(
            id=uuid.uuid4(),
            incident_id=incident.id,
            resource_id=best_resource.id,
            distance_meters=best_route["distance_meters"],
            eta_seconds=best_route["eta_seconds"],
            route_geojson=best_route["geometry"],
            status=DispatchStatus.recommended.value,
            created_at=datetime.now(timezone.utc),
        )
        session.add(dispatch_route)
        created_routes.append(dispatch_route)

        best_resource.available_units = max(0, int(best_resource.available_units) - 1)

    if created_routes:
        incident.status = IncidentStatus.dispatched.value
        incident.last_updated_at = datetime.now(timezone.utc)

    await session.flush()
    return created_routes
