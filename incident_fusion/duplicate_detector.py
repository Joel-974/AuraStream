"""Pure, ORM-free duplicate report detection for incident fusion."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Mapping, Optional, Tuple

from incident_fusion.spatiotemporal import (
    are_reports_spatiotemporally_related,
    calculate_text_similarity,
)


def _extract_report_fields(
    report: Any,
) -> Tuple[Optional[float], Optional[float], Optional[datetime], Optional[str]]:
    """
    Extract (latitude, longitude, timestamp, text) from either a Pydantic model
    (e.g. DisasterReportInput, shared.schemas.RawReport), an incident/cluster dict,
    or any duck-typed object without requiring SQLAlchemy ORM dependencies.
    """
    if isinstance(report, Mapping):
        location = report.get("location")
        if isinstance(location, Mapping):
            lat = location.get("latitude", location.get("lat"))
            lon = location.get("longitude", location.get("lon"))
        else:
            lat = report.get("latitude", report.get("lat", report.get("centroid_lat")))
            lon = report.get("longitude", report.get("lon", report.get("centroid_lon")))
        ts = report.get("timestamp", report.get("received_at", report.get("last_updated_at")))
        text = report.get("text")
        return lat, lon, ts, text

    location = getattr(report, "location", None)
    if location is not None:
        lat = getattr(location, "latitude", getattr(location, "lat", None))
        lon = getattr(location, "longitude", getattr(location, "lon", None))
    else:
        lat = getattr(report, "latitude", getattr(report, "lat", getattr(report, "centroid_lat", None)))
        lon = getattr(report, "longitude", getattr(report, "lon", getattr(report, "centroid_lon", None)))

    ts = getattr(report, "timestamp", getattr(report, "received_at", getattr(report, "last_updated_at", None)))
    text = getattr(report, "text", None)
    return lat, lon, ts, text


def are_reports_duplicates(
    report1: Any,
    report2: Any,
    max_distance_km: float = 5.0,
    max_time_difference_hours: float = 2.0,
    min_text_similarity: float = 0.70,
) -> bool:
    """
    Determine whether two disaster reports (dicts or Pydantic models) describe
    the same potential incident based on location, time, and text similarity.
    """
    if not 0.0 <= min_text_similarity <= 1.0:
        raise ValueError("min_text_similarity must be between 0 and 1")

    lat1, lon1, ts1, text1 = _extract_report_fields(report1)
    lat2, lon2, ts2, text2 = _extract_report_fields(report2)

    if any(value is None for value in (lat1, lon1, lat2, lon2)):
        return False

    if ts1 is None or ts2 is None:
        return False

    if not text1 or not text2:
        return False

    if not are_reports_spatiotemporally_related(
        float(lat1),
        float(lon1),
        ts1,
        float(lat2),
        float(lon2),
        ts2,
        max_distance_km,
        max_time_difference_hours,
    ):
        return False

    similarity = calculate_text_similarity(text1, text2)
    return similarity >= min_text_similarity
