from classification.schemas import DisasterReportInput

from incident_fusion.spatiotemporal import (
    are_reports_spatiotemporally_related,
    calculate_text_similarity,
)


def are_reports_duplicates(
    report1: DisasterReportInput,
    report2: DisasterReportInput,
    max_distance_km: float = 5.0,
    max_time_difference_hours: float = 2.0,
    min_text_similarity: float = 0.70,
) -> bool:
    """
    Determine whether two disaster reports describe
    the same potential incident.

    Reports must be similar in location, time, and text.
    """

    if not 0.0 <= min_text_similarity <= 1.0:
        raise ValueError("min_text_similarity must be between 0 and 1")

    # Both reports must contain location coordinates.
    if report1.location is None or report2.location is None:
        return False

    coordinates1 = (
        report1.location.latitude,
        report1.location.longitude,
    )
    coordinates2 = (
        report2.location.latitude,
        report2.location.longitude,
    )

    if any(value is None for value in coordinates1 + coordinates2):
        return False

    # Both reports must have timestamps.
    if report1.timestamp is None or report2.timestamp is None:
        return False

    # Both reports must contain text.
    if not report1.text or not report2.text:
        return False

    # Check location and time together.
    if not are_reports_spatiotemporally_related(
        report1.location.latitude,
        report1.location.longitude,
        report1.timestamp,
        report2.location.latitude,
        report2.location.longitude,
        report2.timestamp,
        max_distance_km,
        max_time_difference_hours,
    ):
        return False

    # Finally compare report descriptions.
    similarity = calculate_text_similarity(
        report1.text,
        report2.text,
    )

    return similarity >= min_text_similarity