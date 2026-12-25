"""Pydantic v2 response schemas for the standalone Authenticity Verification API."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class ModalityAvailability(BaseModel):
    text_provided: bool
    image_provided: bool
    text_valid: bool
    image_valid: bool


class UncertaintyInfo(BaseModel):
    predictive_entropy: Optional[float] = Field(default=None, ge=0.0)
    epistemic_std: Optional[float] = Field(default=None, ge=0.0)
    temperature_scaled: bool = False
    mc_passes: int = 0


class AuthenticityAssessmentResponse(BaseModel):
    assessment_id: uuid.UUID = Field(default_factory=uuid.uuid4)
    request_id: Optional[str] = None
    report_id: Optional[str] = None
    outcome: Literal["consistent", "suspicious", "inconclusive"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    uncertainty: UncertaintyInfo
    modality_availability: ModalityAvailability
    model_name: str
    model_version: str
    evidence_metadata: dict[str, Any] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)
    persisted: bool = False
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class AuthenticityHealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str
    model_version: str
    supported_modalities: list[str]
    persistence_enabled: bool
    database_configured: bool
