"""
fusion/adapters.py — Bridges between existing AuraStream modality pipelines and MultimodalFusionEngine.

Connects:
  - Text extraction (`ingestion/worker/extract.py`: `RawExtraction`) and optional
    `classification.schemas.ClassificationResult`
  - Image VLM captioning (`ingestion/worker/vision.py`) + extraction
  - Audio STT & classification (`ingestion/worker/audio_classify.py`: `AudioClassificationResult`)
  - Video interface (`fusion/schemas.py`: `VideoPredictionInput`)
  - Persisted `shared.schemas.ExtractedDetails` / ORM rows (enforcing report isolation)
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Optional, Sequence

from classification.schemas import ClassificationResult
from fusion.normalizer import clean_optional_text, normalize_incident_category
from fusion.schemas import (
    LocationPrediction,
    ModalityName,
    ModalityPrediction,
    ModalityStatus,
    UnifiedIncidentAssessment,
    VideoPredictionInput,
)
from ingestion.worker.audio_classify import AudioClassificationResult
from ingestion.worker.extract import RawExtraction
from shared.schemas import ExtractedDetails, IncidentType


def _build_location(
    *,
    location_text: Optional[str] = None,
    lat: Optional[float] = None,
    lon: Optional[float] = None,
) -> Optional[LocationPrediction]:
    loc = LocationPrediction(location_text=location_text, lat=lat, lon=lon)
    return loc if loc.has_any_location() else None


def from_text_extraction(
    *,
    report_id: uuid.UUID | str,
    extraction: RawExtraction,
    evidence_text: Optional[str] = None,
    source_id: Optional[str] = None,
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    model: str = "",
    prompt_version: str = "",
    timestamp: Optional[datetime] = None,
    classification: Optional[ClassificationResult] = None,
) -> ModalityPrediction:
    """Convert text `RawExtraction` (and optional `ClassificationResult`) into `ModalityPrediction`."""
    # Note: ClassificationResult uses CrisisMMD humanitarian labels (not IncidentType) and
    # Naive Bayes scores are uncalibrated, so we preserve them in metadata rather than
    # treating them as calibrated IncidentType probabilities.
    meta: dict[str, Any] = {}
    if classification is not None:
        meta["humanitarian_classification"] = {
            "status": classification.status,
            "predicted_label": classification.predicted_label,
            "uncalibrated_confidence": classification.confidence,
            "model_version": classification.model_version,
        }
    if extraction.language:
        meta["language"] = extraction.language

    return ModalityPrediction(
        report_id=str(report_id),
        modality=ModalityName.text,
        source_id=source_id,
        status=ModalityStatus.available,
        is_report=extraction.is_report,
        incident_type=extraction.incident_type,
        raw_category=extraction.incident_type.value,
        confidence=None,
        confidence_type="none",
        confidence_is_calibrated=False,
        location=_build_location(location_text=extraction.location_text, lat=lat, lon=lon),
        people_affected=extraction.people_affected,
        urgency_cues=list(extraction.urgency_cues or []),
        evidence_text=clean_optional_text(evidence_text),
        timestamp=timestamp,
        model=model,
        prompt_version=prompt_version,
        metadata=meta,
    )


def from_image_extraction(
    *,
    report_id: uuid.UUID | str,
    image_caption: Optional[str],
    extraction: RawExtraction,
    source_id: Optional[str] = None,
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    vlm_model: str = "",
    extractor_model: str = "",
    prompt_version: str = "",
    timestamp: Optional[datetime] = None,
) -> ModalityPrediction:
    """Convert VLM image caption + structured extraction into `ModalityPrediction`."""
    cleaned_caption = clean_optional_text(image_caption)
    status = ModalityStatus.available if cleaned_caption else ModalityStatus.insufficient_evidence
    model_tag = f"{vlm_model}+{extractor_model}".strip("+")
    return ModalityPrediction(
        report_id=str(report_id),
        modality=ModalityName.image,
        source_id=source_id,
        status=status,
        is_report=extraction.is_report if cleaned_caption else False,
        incident_type=extraction.incident_type if cleaned_caption else IncidentType.none,
        raw_category=extraction.incident_type.value,
        confidence=None,
        confidence_type="none",
        confidence_is_calibrated=False,
        location=_build_location(location_text=extraction.location_text, lat=lat, lon=lon),
        people_affected=extraction.people_affected,
        urgency_cues=list(extraction.urgency_cues or []) if cleaned_caption else [],
        evidence_text=cleaned_caption,
        timestamp=timestamp,
        model=model_tag,
        prompt_version=prompt_version,
        metadata={"vlm_model": vlm_model} if vlm_model else {},
    )


def from_audio_classification(
    *,
    report_id: uuid.UUID | str,
    audio_result: AudioClassificationResult,
    source_id: Optional[str] = None,
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    timestamp: Optional[datetime] = None,
) -> ModalityPrediction:
    """
    Convert `AudioClassificationResult` into `ModalityPrediction`.
    Note: `stt_confidence` is Whisper STT speech-recognition confidence, NOT a disaster
    class probability, so `confidence_is_calibrated` remains False.
    """
    ext = audio_result.extraction
    guard_reason = audio_result.supporting_evidence.get("guard_reason")
    status = (
        ModalityStatus.insufficient_evidence
        if guard_reason in {"silent", "empty", "insufficient_speech", "unintelligible_speech"}
        and not ext.is_report
        else ModalityStatus.available
    )

    meta: dict[str, Any] = {
        "speech_clarity": audio_result.speech_clarity,
        "language": audio_result.language,
        **audio_result.supporting_evidence,
    }
    if audio_result.emotion_result is not None and hasattr(
        audio_result.emotion_result, "to_metadata_dict"
    ):
        meta["acoustic_emotion"] = audio_result.emotion_result.to_metadata_dict()

    return ModalityPrediction(
        report_id=str(report_id),
        modality=ModalityName.audio,
        source_id=source_id,
        status=status,
        is_report=ext.is_report,
        incident_type=ext.incident_type,
        raw_category=ext.incident_type.value,
        confidence=audio_result.stt_confidence,
        confidence_type="stt_recognition" if audio_result.stt_confidence is not None else "none",
        confidence_is_calibrated=False,
        location=_build_location(location_text=ext.location_text, lat=lat, lon=lon),
        people_affected=ext.people_affected,
        urgency_cues=list(ext.urgency_cues or []),
        evidence_text=clean_optional_text(audio_result.transcript),
        timestamp=timestamp,
        model=audio_result.model,
        prompt_version=audio_result.prompt_version,
        metadata=meta,
    )


def from_video_input(video_input: VideoPredictionInput) -> VideoPredictionInput:
    """Pass-through helper for `VideoPredictionInput`."""
    return video_input


def from_extracted_details(
    details: ExtractedDetails | Any,
    *,
    modality: ModalityName | str,
    source_id: Optional[str] = None,
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    evidence_text: Optional[str] = None,
) -> ModalityPrediction:
    """Convert a persisted `ExtractedDetails` schema/ORM object into `ModalityPrediction`."""
    mod_enum = ModalityName(modality) if not isinstance(modality, ModalityName) else modality
    raw_cat = getattr(details, "incident_type", IncidentType.none)
    norm_cat = normalize_incident_category(raw_cat)

    if evidence_text is None:
        if mod_enum == ModalityName.audio:
            evidence_text = getattr(details, "transcript", None)
        elif mod_enum == ModalityName.image:
            evidence_text = getattr(details, "image_caption", None)

    return ModalityPrediction(
        report_id=str(getattr(details, "report_id")),
        modality=mod_enum,
        source_id=source_id or str(getattr(details, "id", "")),
        status=ModalityStatus.available,
        is_report=bool(getattr(details, "is_report", False)),
        incident_type=norm_cat,
        raw_category=str(raw_cat.value if isinstance(raw_cat, IncidentType) else raw_cat),
        confidence=None,
        confidence_type="none",
        confidence_is_calibrated=False,
        location=_build_location(
            location_text=getattr(details, "location_text", None),
            lat=lat,
            lon=lon,
        ),
        people_affected=getattr(details, "people_affected", None),
        urgency_cues=list(getattr(details, "urgency_cues", None) or []),
        evidence_text=clean_optional_text(evidence_text),
        timestamp=getattr(details, "created_at", None),
        model=str(getattr(details, "model", "") or ""),
        prompt_version=str(getattr(details, "prompt_version", "") or ""),
    )


def build_extracted_details_from_assessment(
    assessment: UnifiedIncidentAssessment,
    *,
    transcript: Optional[str] = None,
    image_caption: Optional[str] = None,
    language: Optional[str] = None,
    model: str = "multimodal_fusion_v1",
    prompt_version: str = "fusion_v1",
    extracted_id: Optional[uuid.UUID] = None,
) -> ExtractedDetails:
    """
    Build a validated `shared.schemas.ExtractedDetails` from a `UnifiedIncidentAssessment`
    when `assessment.report_id` is a valid UUID.
    """
    report_uuid = uuid.UUID(str(assessment.report_id))
    return ExtractedDetails(
        id=extracted_id or uuid.uuid4(),
        report_id=report_uuid,
        is_report=assessment.is_report,
        incident_type=assessment.incident_type,
        location_text=assessment.location.location_text if assessment.location else None,
        people_affected=assessment.people_affected,
        urgency_cues=list(assessment.urgency_cues),
        language=language,
        transcript=transcript,
        image_caption=image_caption,
        model=model,
        prompt_version=prompt_version,
        created_at=assessment.created_at or datetime.now(timezone.utc),
    )


def from_extracted_details_rows(
    *,
    report_id: uuid.UUID | str,
    rows: Sequence[tuple[ModalityName | str, ExtractedDetails | Any]],
) -> list[ModalityPrediction]:
    """Convert multiple modality-tagged `ExtractedDetails` objects for the same report."""
    return [
        from_extracted_details(row, modality=mod)
        for mod, row in rows
    ]
