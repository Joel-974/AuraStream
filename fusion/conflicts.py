"""
fusion/conflicts.py — Category and geospatial/textual location conflict detection.

Reuses `incident_fusion.spatiotemporal.calculate_distance_km` for Haversine coordinate
comparisons without duplicating geospatial math.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from difflib import SequenceMatcher
from typing import Optional

from fusion.schemas import (
    LocationConflict,
    LocationPrediction,
    ModalityConflict,
    ModalityName,
    ModalityPrediction,
)
from incident_fusion.spatiotemporal import calculate_distance_km
from shared.schemas import IncidentType

DEFAULT_LOCATION_CONFLICT_KM = 5.0


def _normalize_loc_text(text: Optional[str]) -> str:
    if not text:
        return ""
    return " ".join(text.lower().replace(",", " ").split())


def _locations_textually_compatible(text1: str, text2: str) -> bool:
    norm1 = _normalize_loc_text(text1)
    norm2 = _normalize_loc_text(text2)
    if not norm1 or not norm2:
        return True
    if norm1 in norm2 or norm2 in norm1:
        return True

    toks1 = set(norm1.split())
    toks2 = set(norm2.split())
    union = toks1 | toks2
    if union and (len(toks1 & toks2) / len(union)) >= 0.5:
        return True

    return SequenceMatcher(None, norm1, norm2).ratio() >= 0.65


def detect_category_conflict(
    active_predictions: dict[ModalityName, ModalityPrediction],
    *,
    selected_category: IncidentType,
    resolution: str,
) -> list[ModalityConflict]:
    """Detect whether active modalities disagree on incident category or report status."""
    if len(active_predictions) <= 1:
        return []

    by_category: dict[str, list[str]] = defaultdict(list)
    for mod, pred in active_predictions.items():
        by_category[pred.incident_type.value].append(mod.value)

    if len(by_category) <= 1:
        return []

    has_none = IncidentType.none.value in by_category
    has_disaster = any(k != IncidentType.none.value for k in by_category)
    if resolution == "unresolved_tie":
        conflict_type = "unresolved_tie"
    elif has_none and has_disaster:
        conflict_type = "report_vs_non_report"
    else:
        conflict_type = "category_disagreement"

    summary = ", ".join(f"{cat}: {mods}" for cat, mods in sorted(by_category.items()))
    return [
        ModalityConflict(
            conflict_type=conflict_type,
            selected_category=selected_category,
            modalities_by_category=dict(by_category),
            resolution=resolution,
            details=f"Modalities disagreed ({summary}); resolved via '{resolution}' -> '{selected_category.value}'.",
        )
    ]


def reconcile_locations(
    active_predictions: dict[ModalityName, ModalityPrediction],
    *,
    distance_threshold_km: float = DEFAULT_LOCATION_CONFLICT_KM,
    intra_video_location_conflict: bool = False,
) -> tuple[Optional[LocationPrediction], list[LocationConflict], dict[str, LocationPrediction]]:
    """
    Compare locations reported by active modalities and surface any spatial or textual
    contradictions without silently discarding conflicting locations.
    """
    reported: dict[str, LocationPrediction] = {}
    for mod, pred in active_predictions.items():
        if pred.location is not None and pred.location.has_any_location():
            reported[mod.value] = pred.location

    if not reported:
        if intra_video_location_conflict:
            return (
                None,
                [
                    LocationConflict(
                        conflict_type="location_text_mismatch",
                        modalities_involved=[ModalityName.video.value],
                        distance_km=None,
                        locations={},
                        details="Conflicting locations detected across frames within the video stream.",
                    )
                ],
                {},
            )
        return None, [], {}

    conflicts: list[LocationConflict] = []

    # 1. Check coordinate mismatches across modalities
    coord_mods = [(m, loc) for m, loc in reported.items() if loc.has_coordinates()]
    max_dist_km = 0.0
    coord_mismatch_mods: list[str] = []
    if len(coord_mods) >= 2:
        for i in range(len(coord_mods)):
            m1, l1 = coord_mods[i]
            for j in range(i + 1, len(coord_mods)):
                m2, l2 = coord_mods[j]
                dist = calculate_distance_km(float(l1.lat), float(l1.lon), float(l2.lat), float(l2.lon))
                if dist > distance_threshold_km:
                    max_dist_km = max(max_dist_km, dist)
                    for m in (m1, m2):
                        if m not in coord_mismatch_mods:
                            coord_mismatch_mods.append(m)

    if coord_mismatch_mods:
        conflicts.append(
            LocationConflict(
                conflict_type="coordinate_mismatch",
                modalities_involved=coord_mismatch_mods,
                distance_km=round(max_dist_km, 3),
                locations={m: reported[m] for m in coord_mismatch_mods},
                details=(
                    f"Coordinates differ by up to {max_dist_km:.2f} km "
                    f"(threshold {distance_threshold_km:.1f} km) across {coord_mismatch_mods}."
                ),
            )
        )

    # 2. Check textual location mismatches across modalities
    text_mods = [(m, loc) for m, loc in reported.items() if loc.location_text]
    text_mismatch_mods: list[str] = []
    if len(text_mods) >= 2:
        for i in range(len(text_mods)):
            m1, l1 = text_mods[i]
            for j in range(i + 1, len(text_mods)):
                m2, l2 = text_mods[j]
                if not _locations_textually_compatible(str(l1.location_text), str(l2.location_text)):
                    for m in (m1, m2):
                        if m not in text_mismatch_mods:
                            text_mismatch_mods.append(m)

    if text_mismatch_mods:
        conflicts.append(
            LocationConflict(
                conflict_type="location_text_mismatch",
                modalities_involved=text_mismatch_mods,
                distance_km=None,
                locations={m: reported[m] for m in text_mismatch_mods},
                details=f"Incompatible location names reported across {text_mismatch_mods}.",
            )
        )

    if intra_video_location_conflict and ModalityName.video.value not in text_mismatch_mods:
        # Video frames internally disagreed on location
        if ModalityName.video.value in reported or len(reported) >= 1:
            conflicts.append(
                LocationConflict(
                    conflict_type="location_text_mismatch",
                    modalities_involved=[ModalityName.video.value],
                    distance_km=None,
                    locations=reported,
                    details="Conflicting locations detected across frames within the video stream.",
                )
            )

    if conflicts:
        # Check if a strict majority of text locations agree on one canonical place
        if len(text_mods) >= 3 and not coord_mismatch_mods:
            norm_counts = Counter(_normalize_loc_text(loc.location_text) for _, loc in text_mods)
            top_norm, top_count = norm_counts.most_common(1)[0]
            if top_count > len(text_mods) / 2:
                chosen_text = next(
                    loc.location_text for _, loc in text_mods
                    if _normalize_loc_text(loc.location_text) == top_norm
                )
                chosen_lat, chosen_lon = coord_mods[0][1].lat, coord_mods[0][1].lon if coord_mods else (None, None)
                return LocationPrediction(location_text=chosen_text, lat=chosen_lat, lon=chosen_lon), conflicts, reported
        # Do not guess a single winner when locations conflict without majority
        return None, conflicts, reported

    # No conflicts: merge best available text + coordinates
    best_text = next((loc.location_text for _, loc in text_mods), None)
    best_lat = coord_mods[0][1].lat if coord_mods else None
    best_lon = coord_mods[0][1].lon if coord_mods else None
    return LocationPrediction(location_text=best_text, lat=best_lat, lon=best_lon), [], reported
