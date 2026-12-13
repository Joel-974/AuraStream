"""
geospatial — Kerala offline-first geocoder and PostGIS + OSRM dispatch router.
"""
from __future__ import annotations

from geospatial.cluster import cluster_or_create_incident, compute_severity_score
from geospatial.geocoder import resolve_kerala_location
from geospatial.router import (
    INCIDENT_RESOURCE_REQUIREMENTS,
    compute_dispatch_plan,
    fetch_osrm_route,
    find_nearest_resources,
)
from geospatial.worker import process_extracted_event, run_geospatial_worker

__all__ = [
    "INCIDENT_RESOURCE_REQUIREMENTS",
    "cluster_or_create_incident",
    "compute_dispatch_plan",
    "compute_severity_score",
    "fetch_osrm_route",
    "find_nearest_resources",
    "process_extracted_event",
    "resolve_kerala_location",
    "run_geospatial_worker",
]
