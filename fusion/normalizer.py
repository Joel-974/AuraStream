"""
fusion/normalizer.py — Category normalization and evidence-consistency invariants.

Maps compatible upstream incident labels to the canonical 8-class `shared.schemas.IncidentType`
enum without fabricating categories or silently accepting unknown labels.
"""
from __future__ import annotations

import re
from typing import Optional

from shared.schemas import IncidentType

_NULL_STRINGS = {"", "null", "none", "unknown", "n/a", "na", "unspecified"}

_CATEGORY_ALIASES: dict[str, IncidentType] = {
    # Canonical 8 classes
    "flood": IncidentType.flood,
    "fire": IncidentType.fire,
    "landslide": IncidentType.landslide,
    "accident": IncidentType.accident,
    "building_collapse": IncidentType.building_collapse,
    "medical": IncidentType.medical,
    "other": IncidentType.other,
    "none": IncidentType.none,
    # Compatible synonyms / domain aliases
    "floods": IncidentType.flood,
    "flooding": IncidentType.flood,
    "flash_flood": IncidentType.flood,
    "waterlogging": IncidentType.flood,
    "inundation": IncidentType.flood,
    "wildfire": IncidentType.fire,
    "blaze": IncidentType.fire,
    "structural_fire": IncidentType.fire,
    "forest_fire": IncidentType.fire,
    "mudslide": IncidentType.landslide,
    "rockfall": IncidentType.landslide,
    "earth_slip": IncidentType.landslide,
    "debris_flow": IncidentType.landslide,
    "crash": IncidentType.accident,
    "collision": IncidentType.accident,
    "road_accident": IncidentType.accident,
    "traffic_accident": IncidentType.accident,
    "boat_capsize": IncidentType.accident,
    "derailment": IncidentType.accident,
    "vehicle_damage": IncidentType.accident,
    "collapse": IncidentType.building_collapse,
    "structural_collapse": IncidentType.building_collapse,
    "roof_collapse": IncidentType.building_collapse,
    "bridge_collapse": IncidentType.building_collapse,
    "injury": IncidentType.medical,
    "injuries": IncidentType.medical,
    "casualty": IncidentType.medical,
    "casualties": IncidentType.medical,
    "medical_emergency": IncidentType.medical,
    "injured_or_dead_people": IncidentType.medical,
    "infrastructure_and_utility_damage": IncidentType.other,
    "rescue_volunteering_or_donation_effort": IncidentType.other,
    "affected_individuals": IncidentType.other,
    "missing_or_found_people": IncidentType.other,
    "other_relevant_information": IncidentType.other,
    "hazard": IncidentType.other,
    "not_humanitarian": IncidentType.none,
    "not_informative": IncidentType.none,
    "non_disaster": IncidentType.none,
    "no_incident": IncidentType.none,
    "irrelevant": IncidentType.none,
    "unrelated": IncidentType.none,
}


class InvalidCategoryError(ValueError):
    """Raised when a modality reports an unknown or unmapped incident category."""


def normalize_incident_category(raw_category: IncidentType | str | None) -> IncidentType:
    """
    Normalize a category string or enum into `shared.schemas.IncidentType`.
    Raises `InvalidCategoryError` for unrecognized labels.
    """
    if isinstance(raw_category, IncidentType):
        return raw_category
    if raw_category is None:
        return IncidentType.none

    cleaned = re.sub(r"[\s\-]+", "_", str(raw_category).strip().lower())
    if cleaned in _NULL_STRINGS:
        return IncidentType.none
    if cleaned in _CATEGORY_ALIASES:
        return _CATEGORY_ALIASES[cleaned]

    raise InvalidCategoryError(f"Unrecognized incident category: {raw_category!r}")


def enforce_report_invariants(
    *,
    is_report: bool,
    incident_type: IncidentType,
    urgency_cues: list[str] | None = None,
) -> tuple[bool, IncidentType, list[str]]:
    """
    Enforce consistency between `is_report` and `IncidentType.none`, matching
    `ingestion.worker.audio_classify.validate_and_normalize_extraction`.
    """
    normalized_cues = clean_urgency_cues(urgency_cues or [])
    if not is_report or incident_type == IncidentType.none:
        return False, IncidentType.none, []
    return True, incident_type, normalized_cues


def clean_urgency_cues(cues: list[str]) -> list[str]:
    """Deduplicate and trim urgency cues while preserving order."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for cue in cues:
        item = str(cue).strip()
        if not item:
            continue
        key = item.lower()
        if key not in seen:
            seen.add(key)
            cleaned.append(item)
    return cleaned


def clean_optional_text(value: Optional[str]) -> Optional[str]:
    """Normalize blank/sentinel strings to None."""
    if value is None:
        return None
    stripped = str(value).strip()
    if not stripped or stripped.lower() in _NULL_STRINGS:
        return None
    return stripped
