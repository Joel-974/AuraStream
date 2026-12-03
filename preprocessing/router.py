"""
FastAPI router for AuraStream Module 2 (Preprocessing & Feature Preparation).
Mounted into main.py alongside Module 3 without altering existing endpoints.
"""

from typing import Any, Dict, List
from fastapi import APIRouter, status

from preprocessing.batch_processor import preprocess_batch
from preprocessing.processor import preprocess_report
from preprocessing.schemas import BatchPreprocessingResponse, PreprocessedReport

router = APIRouter(prefix="/api/v1/preprocess", tags=["Preprocessing"])


@router.post(
    "/report",
    response_model=PreprocessedReport,
    status_code=status.HTTP_200_OK,
    summary="Preprocess and validate a single disaster report",
)
def preprocess_single_endpoint(report: Dict[str, Any]):
    """Validate and clean a single disaster report."""
    return preprocess_report(report)


@router.post(
    "/batch",
    response_model=BatchPreprocessingResponse,
    status_code=status.HTTP_200_OK,
    summary="Batch preprocess multiple disaster reports",
)
def preprocess_batch_endpoint(reports: List[Dict[str, Any]]):
    """Validate and clean a batch of disaster reports independently."""
    return preprocess_batch(reports)
