"""Pure spatiotemporal and text-similarity utilities for incident fusion."""
from __future__ import annotations

import math
from datetime import datetime, timezone
from difflib import SequenceMatcher


def normalize_timestamp_utc(timestamp: datetime) -> datetime:
    """Normalize a datetime to timezone-aware UTC, treating naive datetimes as UTC."""
    if timestamp.tzinfo is None:
        return timestamp.replace(tzinfo=timezone.utc)
    return timestamp.astimezone(timezone.utc)


def calculate_distance_km(
    latitude1: float,
    longitude1: float,
    latitude2: float,
    longitude2: float,
) -> float:
    """
    Calculate the distance between two geographic coordinates
    using the Haversine formula.

    Returns distance in kilometres.
    """
    earth_radius_km = 6371.0

    lat1 = math.radians(latitude1)
    lat2 = math.radians(latitude2)

    delta_lat = math.radians(latitude2 - latitude1)
    delta_lon = math.radians(longitude2 - longitude1)

    a = (
        math.sin(delta_lat / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(delta_lon / 2) ** 2
    )
    a = min(1.0, max(0.0, a))

    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))

    return earth_radius_km * c


def are_locations_nearby(
    latitude1: float,
    longitude1: float,
    latitude2: float,
    longitude2: float,
    max_distance_km: float = 5.0,
) -> bool:
    """
    Check whether two locations are within the given distance.
    Default maximum distance is 5 kilometres.
    """
    if max_distance_km < 0:
        raise ValueError("max_distance_km cannot be negative")

    distance = calculate_distance_km(
        latitude1,
        longitude1,
        latitude2,
        longitude2,
    )

    return distance <= max_distance_km


def are_reports_close_in_time(
    timestamp1: datetime,
    timestamp2: datetime,
    max_time_difference_hours: float = 2.0,
) -> bool:
    """
    Check whether two disaster reports were submitted
    within the specified number of hours.
    """
    if max_time_difference_hours < 0:
        raise ValueError("max_time_difference_hours cannot be negative")

    if timestamp1.tzinfo is None or timestamp2.tzinfo is None:
        raise ValueError("Both timestamps must include timezone information")

    time_difference = abs((timestamp1 - timestamp2).total_seconds())

    return time_difference <= max_time_difference_hours * 3600


def are_reports_spatiotemporally_related(
    latitude1: float,
    longitude1: float,
    timestamp1: datetime,
    latitude2: float,
    longitude2: float,
    timestamp2: datetime,
    max_distance_km: float = 5.0,
    max_time_difference_hours: float = 2.0,
) -> bool:
    """
    Check whether two reports are close in both location and time.
    """
    return are_locations_nearby(
        latitude1,
        longitude1,
        latitude2,
        longitude2,
        max_distance_km,
    ) and are_reports_close_in_time(
        timestamp1,
        timestamp2,
        max_time_difference_hours,
    )


def calculate_text_similarity(text1: str, text2: str) -> float:
    """
    Calculate text similarity between two disaster reports.
    Returns a score between 0.0 and 1.0.
    """
    if not isinstance(text1, str) or not isinstance(text2, str):
        raise TypeError("Both report texts must be strings")

    normalized_text1 = " ".join(text1.lower().split())
    normalized_text2 = " ".join(text2.lower().split())

    if not normalized_text1 or not normalized_text2:
        return 0.0

    return SequenceMatcher(
        None,
        normalized_text1,
        normalized_text2,
    ).ratio()
