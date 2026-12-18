"""
Pydantic schemas for AuraStream Multimodal Classification & Late Fusion.
"""

from typing import Dict, List, Optional
from pydantic import BaseModel, Field

from classification.schemas import DecisionResult


class ModalityPrediction(BaseModel):
    """Standardized prediction output from any single modality."""
    modality: str = Field(..., description="'text', 'image', 'audio', or 'video'")
    status: str = Field(..., description="'predicted', 'low_confidence', 'model_unavailable', 'invalid_input', or 'error'")
    predicted_label: Optional[str] = None
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    class_probabilities: Dict[str, float] = Field(default_factory=dict)
    model_version: str = "unavailable"
    notes: Optional[str] = None


class AudioClassificationResult(ModalityPrediction):
    """Audio modality output including optional speech-to-text transcription."""
    modality: str = "audio"
    transcription: Optional[str] = None
    transcription_status: str = "unavailable"


class VideoClassificationResult(ModalityPrediction):
    """Video modality output including frame-level sampling metadata."""
    modality: str = "video"
    frames_processed: int = 0
    frame_predictions: List[ModalityPrediction] = Field(default_factory=list)


class MultimodalFusionResult(BaseModel):
    """Consolidated late-fusion result across available modalities."""
    status: str = Field(..., description="'fused', 'partial', 'no_modalities', or 'requires_review'")
    consolidated_label: Optional[str] = None
    consolidated_confidence: float = Field(0.0, ge=0.0, le=1.0)
    modalities_used: List[str] = Field(default_factory=list)
    has_conflict: bool = False
    modality_results: Dict[str, ModalityPrediction] = Field(default_factory=dict)
    fusion_notes: List[str] = Field(default_factory=list)


class MultimodalDecisionResponse(BaseModel):
    """End-to-end multimodal classification + DecisionEngine response."""
    report_id: str
    fusion: MultimodalFusionResult
    decision: DecisionResult
