"""
Pydantic schemas for AuraStream Module 2 (Preprocessing & Feature Preparation).
Reuses LocationModel and DisasterReportInput from classification.schemas
to maintain a single shared contract across modules.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from classification.schemas import DisasterReportInput, LocationModel
from preprocessing.config import PREPROCESSING_VERSION


class PreprocessedReport(BaseModel):
    """Structured output of Module 2 ready for Module 3 (Classification) and Module 4 (Storage)."""
    report_id: str = Field(..., description="Unique report identifier")
    original_text: Optional[str] = Field(None, description="Unmodified original report text")
    cleaned_text: str = Field("", description="Normalized, disaster-aware cleaned text")
    processing_status: str = Field(..., description="'valid' or 'invalid'")
    validation_errors: List[str] = Field(default_factory=list, description="List of validation error messages")
    preprocessing_version: str = Field(PREPROCESSING_VERSION, description="Preprocessing pipeline version")
    timestamp: Optional[datetime] = Field(None, description="Report timestamp")
    source: Optional[str] = Field(None, description="Report source if provided")
    location: Optional[LocationModel] = Field(None, description="Nested geographic location if provided")
    modalities_available: List[str] = Field(default_factory=lambda: ["text"])
    metadata: Dict[str, Any] = Field(default_factory=dict)
    label: Optional[str] = Field(None, description="Ground-truth label for dataset records")


class BatchPreprocessingStats(BaseModel):
    """Summary statistics for a batch preprocessing run."""
    total_records: int
    succeeded: int
    failed: int
    empty_or_invalid: int
    processing_duration_seconds: float


class BatchPreprocessingResponse(BaseModel):
    """Structured response for batch preprocessing."""
    processed_records: List[PreprocessedReport]
    failed_records: List[PreprocessedReport]
    stats: BatchPreprocessingStats
