"""
fusion/validator.py — Input validation and strict cross-report isolation for Multimodal Fusion.

Ensures:
  - Modalities belonging to different `report_id`s are NEVER fused together.
  - Malformed, incomplete, or invalid modality inputs are caught cleanly without
    crashing the entire pipeline or inventing disaster categories.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from pydantic import ValidationError

from fusion.normalizer import (
    InvalidCategoryError,
    clean_optional_text,
    enforce_report_invariants,
    normalize_incident_category,
)
from fusion.schemas import (
    LocationPrediction,
    ModalityName,
    ModalityPrediction,
    ModalityStatus,
    VideoPredictionInput,
)
from shared.schemas import IncidentType


class CrossReportFusionError(ValueError):
    """Raised whenever inputs from different report_ids are supplied to the same fusion call."""


class InvalidModalityInputError(ValueError):
    """Raised when top-level fusion input structure is invalid (e.g. duplicate modality)."""


@dataclass
class ValidatedFusionInputs:
    report_id: str
    modality_predictions: dict[ModalityName, ModalityPrediction] = field(default_factory=dict)
    video_input: VideoPredictionInput | None = None
    invalid_modalities: list[ModalityName] = field(default_factory=list)
    validation_warnings: list[str] = field(default_factory=list)


def _extract_raw_report_id(item: Any) -> str | None:
    if isinstance(item, Mapping):
        rid = item.get("report_id")
    else:
        rid = getattr(item, "report_id", None)
    if rid is None:
        return None
    cleaned = str(rid).strip()
    return cleaned or None


def _extract_raw_modality(item: Any) -> ModalityName | None:
    if isinstance(item, VideoPredictionInput):
        return ModalityName.video
    if isinstance(item, ModalityPrediction):
        return item.modality
    if isinstance(item, Mapping):
        raw_mod = item.get("modality")
        if raw_mod is None and "frames" in item and "video_id" in item:
            return ModalityName.video
    else:
        raw_mod = getattr(item, "modality", None)
    if raw_mod is None:
        return None
    try:
        return ModalityName(str(raw_mod).strip().lower())
    except ValueError:
        return None


def _coerce_modality_prediction(raw_item: Any, expected_report_id: str) -> ModalityPrediction:
    if isinstance(raw_item, ModalityPrediction):
        raw_cat = raw_item.raw_category if raw_item.raw_category is not None else raw_item.incident_type
        norm_type = normalize_incident_category(raw_cat)
        is_rep, norm_type, norm_cues = enforce_report_invariants(
            is_report=raw_item.is_report,
            incident_type=norm_type,
            urgency_cues=raw_item.urgency_cues,
        )
        return raw_item.model_copy(
            update={
                "incident_type": norm_type,
                "is_report": is_rep,
                "raw_category": str(raw_cat) if raw_cat is not None else None,
                "urgency_cues": norm_cues,
                "evidence_text": clean_optional_text(raw_item.evidence_text),
            }
        )

    if not isinstance(raw_item, Mapping):
        raise ValueError(f"Unsupported modality input type: {type(raw_item).__name__}")

    data = dict(raw_item)
    data.setdefault("report_id", expected_report_id)

    raw_cat = data.get("raw_category", data.get("incident_type"))
    if raw_cat is None:
        raw_cat = IncidentType.none.value

    norm_type = normalize_incident_category(raw_cat)
    is_rep_raw = data.get("is_report")
    if is_rep_raw is None:
        is_rep_raw = norm_type != IncidentType.none
    if not isinstance(is_rep_raw, bool):
        raise ValueError(f"is_report must be boolean, got {type(is_rep_raw).__name__}")

    is_rep, norm_type, norm_cues = enforce_report_invariants(
        is_report=is_rep_raw,
        incident_type=norm_type,
        urgency_cues=list(data.get("urgency_cues") or []),
    )

    loc = data.get("location")
    if loc is None and any(k in data for k in ("location_text", "lat", "lon")):
        loc = LocationPrediction(
            location_text=data.get("location_text"),
            lat=data.get("lat"),
            lon=data.get("lon"),
        )
        if not loc.has_any_location():
            loc = None

    payload = {
        **data,
        "incident_type": norm_type,
        "is_report": is_rep,
        "raw_category": str(raw_cat) if raw_cat is not None else None,
        "urgency_cues": norm_cues,
        "location": loc,
        "evidence_text": clean_optional_text(data.get("evidence_text")),
    }
    return ModalityPrediction.model_validate(payload)


def validate_modality_inputs(
    target_report_id: Any,
    inputs: Sequence[ModalityPrediction | VideoPredictionInput | Mapping[str, Any] | None],
) -> ValidatedFusionInputs:
    """
    Validate incoming modality predictions for a single `target_report_id`.

    Raises:
      - `ValueError` if `target_report_id` is empty.
      - `CrossReportFusionError` if any input belongs to a different report_id.
      - `InvalidModalityInputError` if multiple predictions are supplied for the same modality.

    Individual malformed/invalid modality payloads (e.g. invalid category, invalid schema
    fields) are quarantined in `invalid_modalities` with descriptive warnings rather than
    crashing fusion when other valid modalities exist.
    """
    if target_report_id is None or not str(target_report_id).strip():
        raise ValueError("target_report_id must be a non-empty identifier")
    canonical_report_id = str(target_report_id).strip()

    result = ValidatedFusionInputs(report_id=canonical_report_id)

    for idx, item in enumerate(inputs):
        if item is None:
            continue

        item_report_id = _extract_raw_report_id(item)
        if item_report_id is not None and item_report_id != canonical_report_id:
            raise CrossReportFusionError(
                f"Cross-report fusion rejected: target report_id={canonical_report_id!r}, "
                f"but modality item[{idx}] belongs to report_id={item_report_id!r}."
            )

        mod_name = _extract_raw_modality(item)
        if mod_name is None:
            result.validation_warnings.append(
                f"Ignored modality item[{idx}] with missing or unrecognized modality identifier."
            )
            continue

        if mod_name in result.modality_predictions or (
            mod_name == ModalityName.video and result.video_input is not None
        ):
            raise InvalidModalityInputError(
                f"Duplicate input supplied for modality '{mod_name.value}' on report '{canonical_report_id}'."
            )

        # Handle VideoPredictionInput or video dict
        if isinstance(item, VideoPredictionInput) or (
            isinstance(item, Mapping) and "frames" in item and "video_id" in item
        ):
            try:
                video_obj = (
                    item
                    if isinstance(item, VideoPredictionInput)
                    else VideoPredictionInput.model_validate({**item, "report_id": canonical_report_id})
                )
                result.video_input = video_obj
            except (ValidationError, ValueError) as exc:
                result.invalid_modalities.append(ModalityName.video)
                result.validation_warnings.append(f"Invalid video input: {exc}")
            continue

        # Explicit missing status passed in input
        if isinstance(item, Mapping) and item.get("status") == ModalityStatus.missing.value:
            continue
        if isinstance(item, ModalityPrediction) and item.status == ModalityStatus.missing:
            continue

        try:
            pred = _coerce_modality_prediction(item, canonical_report_id)
            if pred.status == ModalityStatus.invalid:
                result.invalid_modalities.append(pred.modality)
                result.validation_warnings.append(
                    f"Modality '{pred.modality.value}' marked invalid by upstream."
                )
                continue
            result.modality_predictions[pred.modality] = pred
        except (InvalidCategoryError, ValidationError, ValueError, TypeError) as exc:
            result.invalid_modalities.append(mod_name)
            result.validation_warnings.append(
                f"Invalid '{mod_name.value}' modality prediction quarantined: {exc}"
            )

    return result
