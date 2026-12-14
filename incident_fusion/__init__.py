"""Pure, ORM-free spatiotemporal and text-similarity fusion utilities."""

from incident_fusion.duplicate_detector import are_reports_duplicates
from incident_fusion.spatiotemporal import (
    are_locations_nearby,
    are_reports_close_in_time,
    are_reports_spatiotemporally_related,
    calculate_distance_km,
    calculate_text_similarity,
)

__all__ = [
    "are_locations_nearby",
    "are_reports_close_in_time",
    "are_reports_duplicates",
    "are_reports_spatiotemporally_related",
    "calculate_distance_km",
    "calculate_text_similarity",
]
