"""
fusion/api_schemas.py — Pydantic v2 request & response schemas for Fusion FastAPI endpoints.

Provides strictly validated contracts and OpenAPI examples for:
  - POST /api/v1/reports
  - GET  /api/v1/incidents/{incident_id}/fusion
  - GET  /api/v1/reports/{report_id}/modalities
  - GET  /api/v1/reports/{report_id}/fusion-status
"""
from __future__ import annotations

import math
import uuid
from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from fusion.normalizer import InvalidCategoryError, normalize_incident_category
from fusion.schemas import (
    FusionStatus,
    LocationConflict,
    LocationPrediction,
    ModalityConflict,
    ModalityName,
    ModalityStatus,
    VideoPredictionInput,
)
from shared.schemas import IncidentType, ReportStatus


class ApiErrorResponse(BaseModel):
    """Consistent structured error payload without internal stack traces or secrets."""

    error_code: str
    detail: str
    status_code: int


class FusionReportSubmitRequest(BaseModel):
    """JSON submission payload for `/api/v1/reports` supporting up to 4 modalities."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "source": "web_app",
                    "source_chat_id": "citizen_portal",
                    "source_msg_id": "sub_2026_001",
                    "user_id": "citizen-42",
                    "text": "Flash flood entering ground floor near Aluva market, 4 trapped!",
                    "lat": 10.1004,
                    "lon": 76.3570,
                    "location_text": "Aluva market",
                    "modalities": ["text"],
                }
            ]
        }
    )

    report_id: Optional[uuid.UUID] = None
    source: str = Field(default="api", min_length=1, max_length=64)
    source_chat_id: str = Field(default="api", min_length=1, max_length=128)
    source_msg_id: Optional[str] = Field(default=None, min_length=1, max_length=128)
    user_id: Optional[str] = Field(default=None, max_length=256)
    user_hash: Optional[str] = Field(default=None, min_length=8, max_length=64)
    text: Optional[str] = Field(default=None, max_length=10000)
    image_url: Optional[str] = Field(default=None, max_length=2048)
    audio_url: Optional[str] = Field(default=None, max_length=2048)
    video_url: Optional[str] = Field(default=None, max_length=2048)
    video_prediction: Optional[VideoPredictionInput] = None
    modalities: Optional[list[ModalityName]] = None
    incident_type: Optional[IncidentType] = None
    lat: Optional[float] = Field(default=None, ge=-90.0, le=90.0)
    lon: Optional[float] = Field(default=None, ge=-180.0, le=180.0)
    location_text: Optional[str] = Field(default=None, max_length=512)
    lang: Optional[str] = Field(default=None, max_length=16)
    event_time: Optional[datetime] = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("incident_type", mode="before")
    @classmethod
    def validate_incident_category(cls, v: Any) -> Optional[IncidentType]:
        if v is None:
            return None
        try:
            return normalize_incident_category(v)
        except InvalidCategoryError as exc:
            raise ValueError(str(exc)) from exc

    @field_validator("lat", "lon")
    @classmethod
    def check_finite_coords(cls, v: Optional[float], info) -> Optional[float]:
        if v is not None and not math.isfinite(float(v)):
            raise ValueError(f"{info.field_name} must be a finite number")
        return v

    @field_validator("text", "image_url", "audio_url", "video_url", "location_text", "lang")
    @classmethod
    def strip_optional_strings(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        cleaned = v.strip()
        return cleaned or None

    @model_validator(mode="after")
    def validate_at_least_one_modality_input(self) -> "FusionReportSubmitRequest":
        has_any = any(
            [
                bool(self.text),
                bool(self.image_url),
                bool(self.audio_url),
                bool(self.video_url),
                self.video_prediction is not None,
                self.modalities is not None and len(self.modalities) > 0,
            ]
        )
        if not has_any:
            raise ValueError(
                "At least one modality input (text, image_url, audio_url, or video_prediction) is required."
            )
        return self


class FusionReportSubmitResponse(BaseModel):
    """Response for `POST /api/v1/reports`."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "report_id": "2c8b0f4e-7b2d-4a5f-9e42-7f95e9d01a11",
                    "submission_status": "accepted",
                    "processing_status": "received",
                    "accepted_modalities": ["text"],
                    "duplicate": False,
                    "message": "Report queued asynchronously on 'reports.raw'.",
                }
            ]
        }
    )

    report_id: uuid.UUID
    submission_status: Literal["accepted", "duplicate"]
    processing_status: ReportStatus
    accepted_modalities: list[ModalityName]
    duplicate: bool = False
    message: str = ""


class SanitizedEvidenceItem(BaseModel):
    """Per-modality evidence exposed safely without internal filesystem paths."""

    modality: ModalityName
    status: ModalityStatus
    is_report: bool
    incident_type: IncidentType
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    confidence_type: Optional[str] = None
    confidence_is_calibrated: bool = False
    location: Optional[LocationPrediction] = None
    people_affected: Optional[int] = Field(default=None, ge=0)
    urgency_cues: list[str] = Field(default_factory=list)
    evidence_text: Optional[str] = None
    source_filename: Optional[str] = None
    model: str = ""
    prompt_version: str = ""
    timestamp: Optional[datetime] = None


class IncidentFusionResponse(BaseModel):
    """Unified fusion assessment retrieved for an incident (`GET /api/v1/incidents/{incident_id}/fusion`)."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "incident_id": "9f27a1d4-6147-4a7b-83b5-1152b00a9e01",
                    "report_id": "2c8b0f4e-7b2d-4a5f-9e42-7f95e9d01a11",
                    "unified_incident_category": "flood",
                    "is_report": True,
                    "fusion_status": "majority_agreement",
                    "fusion_strategy": "late_fusion_discrete_v1",
                    "supporting_modalities": ["text", "image", "audio"],
                    "dissenting_modalities": ["video"],
                    "available_modalities": ["text", "image", "audio", "video"],
                    "missing_modalities": [],
                    "requires_human_review": True,
                    "conflict_detected": True,
                    "location_conflict": False,
                    "category_conflicts": [],
                    "location_conflicts": [],
                    "location_assessment": {"location_text": "Aluva market", "lat": 10.1004, "lon": 76.357},
                    "reported_locations": {},
                    "people_affected": 4,
                    "urgency_cues": ["trapped", "rising water"],
                    "available_evidence": {},
                    "modality_agreement_ratio": 0.75,
                    "calibrated_confidence": None,
                    "reason_codes": ["MODALITY_CONFLICT", "MAJORITY_CONSENSUS"],
                    "explanation": "Majority (3/4) modalities indicate 'flood'; dissenting modalities=['video'].",
                    "processed_at": "2026-12-16T10:15:00Z",
                }
            ]
        }
    )

    incident_id: uuid.UUID
    report_id: uuid.UUID
    unified_incident_category: IncidentType
    is_report: bool
    fusion_status: FusionStatus
    fusion_strategy: str
    supporting_modalities: list[ModalityName] = Field(default_factory=list)
    dissenting_modalities: list[ModalityName] = Field(default_factory=list)
    available_modalities: list[ModalityName] = Field(default_factory=list)
    missing_modalities: list[ModalityName] = Field(default_factory=list)
    requires_human_review: bool = True
    conflict_detected: bool = False
    location_conflict: bool = False
    category_conflicts: list[ModalityConflict] = Field(default_factory=list)
    location_conflicts: list[LocationConflict] = Field(default_factory=list)
    location_assessment: Optional[LocationPrediction] = None
    reported_locations: dict[str, LocationPrediction] = Field(default_factory=dict)
    people_affected: Optional[int] = Field(default=None, ge=0)
    urgency_cues: list[str] = Field(default_factory=list)
    available_evidence: dict[str, SanitizedEvidenceItem] = Field(default_factory=dict)
    modality_agreement_ratio: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    calibrated_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    reason_codes: list[str] = Field(default_factory=list)
    explanation: str = ""
    processed_at: datetime


class ReportModalitiesResponse(BaseModel):
    """Per-modality evidence retrieved for a report (`GET /api/v1/reports/{report_id}/modalities`)."""

    report_id: uuid.UUID
    processing_state: ReportStatus
    source: str
    available_modalities: list[ModalityName] = Field(default_factory=list)
    missing_modalities: list[ModalityName] = Field(default_factory=list)
    modalities: dict[str, SanitizedEvidenceItem] = Field(default_factory=dict)
    video_aggregation_summary: Optional[dict[str, Any]] = None


class ReportFusionStatusResponse(BaseModel):
    """Fusion lifecycle status for a report (`GET /api/v1/reports/{report_id}/fusion-status`)."""

    report_id: uuid.UUID
    incident_id: Optional[uuid.UUID] = None
    processing_state: ReportStatus
    available_modalities: list[ModalityName] = Field(default_factory=list)
    missing_modalities: list[ModalityName] = Field(default_factory=list)
    invalid_modalities: list[ModalityName] = Field(default_factory=list)
    fusion_status: str
    requires_human_review: bool = True
    conflict_detected: bool = False
    location_conflict: bool = False
    error: Optional[str] = None
    updated_at: Optional[datetime] = None
