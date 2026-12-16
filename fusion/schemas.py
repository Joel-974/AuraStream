"""
fusion/schemas.py — Pydantic v2 schemas for Four-Modality Fusion (Text, Image, Audio, Video).

Defines strict data contracts for:
  - Per-modality normalized predictions (`ModalityPrediction`)
  - Temporal video frame & segment interfaces (`VideoFramePrediction`, `VideoPredictionInput`,
    `VideoTemporalSegment`, `VideoAggregationResult`)
  - Conflict & missing-modality records (`ModalityConflict`, `LocationConflict`)
  - Unified multimodal output (`UnifiedIncidentAssessment`)

Design rules:
  - Reuses `shared.schemas.IncidentType` as the canonical 8-class incident label space.
  - Does NOT modify `shared.schemas.Modality` so existing ingestion/DB invariants remain intact.
  - Never fabricates calibrated probabilities (`calibrated_confidence` stays `None` when
    upstream modalities do not supply genuinely calibrated probabilities).
"""
from __future__ import annotations

import math
import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from shared.schemas import IncidentType


class ModalityName(str, Enum):
    text = "text"
    image = "image"
    audio = "audio"
    video = "video"


class ModalityStatus(str, Enum):
    available = "available"
    missing = "missing"
    invalid = "invalid"
    insufficient_evidence = "insufficient_evidence"


class FusionStatus(str, Enum):
    unanimous_agreement = "unanimous_agreement"
    majority_agreement = "majority_agreement"
    single_modality = "single_modality"
    conflicted = "conflicted"
    insufficient_evidence = "insufficient_evidence"


def _validate_finite_float(value: Optional[float], field_name: str) -> Optional[float]:
    if value is None:
        return None
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{field_name} must be a finite number")
    return val


class LocationPrediction(BaseModel):
    """Geographic location evidence provided by a modality."""

    model_config = ConfigDict(from_attributes=True)

    location_text: Optional[str] = None
    lat: Optional[float] = Field(default=None, ge=-90.0, le=90.0)
    lon: Optional[float] = Field(default=None, ge=-180.0, le=180.0)

    @field_validator("lat", "lon")
    @classmethod
    def check_finite_coords(cls, v: Optional[float], info) -> Optional[float]:
        return _validate_finite_float(v, info.field_name)

    @field_validator("location_text")
    @classmethod
    def clean_location_text(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        cleaned = v.strip()
        if not cleaned or cleaned.lower() in {"null", "none", "unknown", "n/a", "na", "unspecified"}:
            return None
        return cleaned

    def has_coordinates(self) -> bool:
        return self.lat is not None and self.lon is not None

    def has_any_location(self) -> bool:
        return bool(self.location_text) or self.has_coordinates()


class ModalityPrediction(BaseModel):
    """Normalized prediction and provenance for a single modality of a report."""

    model_config = ConfigDict(from_attributes=True)

    report_id: str
    modality: ModalityName
    source_id: Optional[str] = None
    status: ModalityStatus = ModalityStatus.available
    is_report: bool = False
    incident_type: IncidentType = IncidentType.none
    raw_category: Optional[str] = None
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    confidence_type: Optional[str] = None
    confidence_is_calibrated: bool = False
    location: Optional[LocationPrediction] = None
    people_affected: Optional[int] = Field(default=None, ge=0)
    urgency_cues: list[str] = Field(default_factory=list)
    evidence_text: Optional[str] = None
    timestamp: Optional[datetime] = None
    model: str = ""
    prompt_version: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("report_id", mode="before")
    @classmethod
    def coerce_report_id(cls, v: Any) -> str:
        if v is None:
            raise ValueError("report_id cannot be None")
        cleaned = str(v).strip()
        if not cleaned:
            raise ValueError("report_id cannot be empty")
        return cleaned

    @field_validator("confidence")
    @classmethod
    def check_finite_confidence(cls, v: Optional[float]) -> Optional[float]:
        return _validate_finite_float(v, "confidence")


class VideoFramePrediction(BaseModel):
    """Single sampled video frame prediction with temporal metadata."""

    model_config = ConfigDict(from_attributes=True)

    frame_index: int = Field(..., ge=0)
    timestamp_secs: float = Field(..., ge=0.0)
    status: Literal["ok", "unreadable", "corrupted", "missing"] = "ok"
    is_report: bool = False
    incident_type: Optional[str] = IncidentType.none.value
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    confidence_is_calibrated: bool = False
    visual_evidence: Optional[str] = None
    perceptual_hash: Optional[str] = None
    location: Optional[LocationPrediction] = None
    people_affected: Optional[int] = Field(default=None, ge=0)
    urgency_cues: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("timestamp_secs", "confidence")
    @classmethod
    def check_finite_numbers(cls, v: Optional[float], info) -> Optional[float]:
        return _validate_finite_float(v, info.field_name)


class VideoTemporalSegment(BaseModel):
    """Deduplicated temporal segment aggregating repeated/near-identical frames."""

    model_config = ConfigDict(from_attributes=True)

    segment_id: int = Field(..., ge=0)
    start_timestamp_secs: float = Field(..., ge=0.0)
    end_timestamp_secs: float = Field(..., ge=0.0)
    frame_indices: list[int] = Field(default_factory=list)
    frame_count: int = Field(..., ge=1)
    incident_type: IncidentType
    is_report: bool
    visual_evidence: list[str] = Field(default_factory=list)
    people_affected_max: Optional[int] = Field(default=None, ge=0)
    urgency_cues: list[str] = Field(default_factory=list)
    representative_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class VideoPredictionInput(BaseModel):
    """Structured video-level input preserving frame-level predictions and timestamps."""

    model_config = ConfigDict(from_attributes=True)

    report_id: str
    video_id: str
    source: Optional[str] = None
    captured_at: Optional[datetime] = None
    duration_secs: Optional[float] = Field(default=None, ge=0.0)
    fps: Optional[float] = Field(default=None, gt=0.0)
    location: Optional[LocationPrediction] = None
    model: str = ""
    prompt_version: str = ""
    processing_metadata: dict[str, Any] = Field(default_factory=dict)
    frames: list[VideoFramePrediction] = Field(default_factory=list)

    @field_validator("report_id", "video_id", mode="before")
    @classmethod
    def require_non_empty_id(cls, v: Any, info) -> str:
        if v is None:
            raise ValueError(f"{info.field_name} cannot be None")
        cleaned = str(v).strip()
        if not cleaned:
            raise ValueError(f"{info.field_name} cannot be empty")
        return cleaned

    @field_validator("duration_secs", "fps")
    @classmethod
    def check_finite_video_metrics(cls, v: Optional[float], info) -> Optional[float]:
        return _validate_finite_float(v, info.field_name)


class VideoAggregationResult(BaseModel):
    """Auditable output of temporal aggregation across video frames."""

    model_config = ConfigDict(from_attributes=True)

    report_id: str
    video_id: str
    status: ModalityStatus
    is_report: bool
    incident_type: IncidentType
    total_frames: int = Field(ge=0)
    valid_frames: int = Field(ge=0)
    unreadable_frames: int = Field(ge=0)
    unreadable_frame_indices: list[int] = Field(default_factory=list)
    distinct_segment_count: int = Field(ge=0)
    duplicate_frames_suppressed: int = Field(ge=0)
    temporal_span_secs: float = Field(ge=0.0)
    segments: list[VideoTemporalSegment] = Field(default_factory=list)
    frame_predictions_preserved: list[VideoFramePrediction] = Field(default_factory=list)
    aggregated_evidence: list[str] = Field(default_factory=list)
    people_affected: Optional[int] = Field(default=None, ge=0)
    urgency_cues: list[str] = Field(default_factory=list)
    location: Optional[LocationPrediction] = None
    location_conflict_within_video: bool = False
    reason_codes: list[str] = Field(default_factory=list)


class ModalityConflict(BaseModel):
    """Captures disagreement between modalities on incident classification."""

    model_config = ConfigDict(from_attributes=True)

    conflict_type: Literal["category_disagreement", "report_vs_non_report", "unresolved_tie"]
    selected_category: IncidentType
    modalities_by_category: dict[str, list[str]] = Field(default_factory=dict)
    resolution: str
    details: str


class LocationConflict(BaseModel):
    """Captures spatial or textual location disagreement across modalities."""

    model_config = ConfigDict(from_attributes=True)

    conflict_type: Literal["coordinate_mismatch", "location_text_mismatch"]
    modalities_involved: list[str] = Field(default_factory=list)
    distance_km: Optional[float] = Field(default=None, ge=0.0)
    locations: dict[str, LocationPrediction] = Field(default_factory=dict)
    details: str


class ModalityEvidenceRecord(BaseModel):
    """Preserved source-specific evidence for each submitted modality."""

    model_config = ConfigDict(from_attributes=True)

    modality: ModalityName
    status: ModalityStatus
    source_id: Optional[str] = None
    is_report: bool
    incident_type: IncidentType
    raw_category: Optional[str] = None
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    confidence_type: Optional[str] = None
    confidence_is_calibrated: bool = False
    location: Optional[LocationPrediction] = None
    people_affected: Optional[int] = Field(default=None, ge=0)
    urgency_cues: list[str] = Field(default_factory=list)
    evidence_text: Optional[str] = None
    timestamp: Optional[datetime] = None
    model: str = ""
    prompt_version: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class UnifiedIncidentAssessment(BaseModel):
    """Validated multimodal incident assessment produced by the Fusion Engine."""

    model_config = ConfigDict(from_attributes=True)

    assessment_id: uuid.UUID = Field(default_factory=uuid.uuid4)
    report_id: str
    is_report: bool
    incident_type: IncidentType = IncidentType.none
    fusion_status: FusionStatus
    fusion_strategy: str = "late_fusion_v1"
    calibrated_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    modality_agreement_ratio: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    requires_human_review: bool = True
    location: Optional[LocationPrediction] = None
    location_conflict: bool = False
    reported_locations: dict[str, LocationPrediction] = Field(default_factory=dict)
    people_affected: Optional[int] = Field(default=None, ge=0)
    urgency_cues: list[str] = Field(default_factory=list)
    available_modalities: list[ModalityName] = Field(default_factory=list)
    missing_modalities: list[ModalityName] = Field(default_factory=list)
    invalid_modalities: list[ModalityName] = Field(default_factory=list)
    supporting_modalities: list[ModalityName] = Field(default_factory=list)
    dissenting_modalities: list[ModalityName] = Field(default_factory=list)
    conflict_detected: bool = False
    category_conflicts: list[ModalityConflict] = Field(default_factory=list)
    location_conflicts: list[LocationConflict] = Field(default_factory=list)
    candidate_categories: dict[str, list[str]] = Field(default_factory=dict)
    modality_evidence: dict[str, ModalityEvidenceRecord] = Field(default_factory=dict)
    video_aggregation: Optional[VideoAggregationResult] = None
    reason_codes: list[str] = Field(default_factory=list)
    explanation: str = ""
    validation_warnings: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @model_validator(mode="after")
    def enforce_report_consistency(self) -> "UnifiedIncidentAssessment":
        if not self.is_report and self.incident_type != IncidentType.none:
            raise ValueError("UnifiedIncidentAssessment cannot have is_report=False with non-none incident_type")
        if self.is_report and self.incident_type == IncidentType.none:
            raise ValueError("UnifiedIncidentAssessment cannot have is_report=True with incident_type='none'")
        return self
