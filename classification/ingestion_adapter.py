"""
Ingestion Adapter for AuraStream.
FastAPI integration layer connecting the ingestion pipeline to the Classification & Decision Engine
and persisting classification/decision payloads asynchronously via AsyncDecisionRepository.
"""
from __future__ import annotations

import logging
from typing import AsyncGenerator, List, Optional

from fastapi import APIRouter, Depends, HTTPException, status

from classification.decision_engine import DecisionEngine, process_report
from classification.predict import DisasterClassifier
from classification.schemas import (
    AuraStreamDecisionPayload,
    DisasterReportInput,
)
from database.async_repository import AsyncDecisionRepository
from ingestion.db import build_database_url, get_session

logger = logging.getLogger("aurastream.classification.api")

router = APIRouter(prefix="/api/v1", tags=["Classification and Decision"])

# Global singleton classifier and decision engine instances
_classifier = DisasterClassifier(task="humanitarian")
_decision_engine = DecisionEngine()


def get_classifier() -> DisasterClassifier:
    """Dependency injector / accessor for classifier."""
    return _classifier


def get_decision_engine() -> DecisionEngine:
    """Dependency injector / accessor for decision engine."""
    return _decision_engine


async def get_async_decision_repository() -> AsyncGenerator[Optional[AsyncDecisionRepository], None]:
    """
    Yield an AsyncDecisionRepository backed by AsyncSession when database settings
    are configured, or None when running in standalone mode without a database.
    """
    try:
        build_database_url(async_driver=True)
    except RuntimeError:
        yield None
        return

    async with get_session() as session:
        yield AsyncDecisionRepository(session)


async def _try_persist_payloads(
    repository: Optional[AsyncDecisionRepository],
    items: list[tuple[DisasterReportInput, AuraStreamDecisionPayload]],
) -> None:
    """Persist decision payloads when DB is available; degrade gracefully otherwise."""
    if repository is None or not items:
        return
    try:
        for report, payload in items:
            await repository.save_classification_and_decision(
                report_id=report.report_id,
                external_report_id=report.report_id,
                payload=payload,
            )
    except Exception as exc:
        logger.warning(
            "Async decision persistence skipped (standalone/unmigrated DB fallback): %s",
            exc,
        )
        try:
            await repository.session.rollback()
        except Exception:
            pass


@router.get("/health", status_code=status.HTTP_200_OK)
def health_check():
    """
    Check the health of the classification and decision engine service.
    Indicates whether a trained model is loaded and whether DB config is present.
    """
    classifier = get_classifier()
    try:
        build_database_url(async_driver=True)
        db_configured = True
    except RuntimeError:
        db_configured = False

    return {
        "status": "healthy",
        "model_loaded": classifier.is_available,
        "task": classifier.task,
        "model_path": str(classifier.model_path),
        "database_configured": db_configured,
        "note": "Ready for inference" if classifier.is_available else "Model artifact not found. Run training script.",
    }


def _prepare_report_for_classification(report: DisasterReportInput) -> DisasterReportInput:
    """Apply canonical Module 2 preprocessing before classification."""
    from preprocessing.feature_extractor import to_classifier_input
    from preprocessing.processor import preprocess_report

    preprocessed = preprocess_report(report)
    if preprocessed.processing_status == "valid":
        return to_classifier_input(preprocessed)
    return report


@router.post(
    "/classify-report",
    response_model=AuraStreamDecisionPayload,
    status_code=status.HTTP_200_OK,
    summary="Classify a single disaster report and produce triage decision",
)
async def classify_single_report(
    report: DisasterReportInput,
    classifier: DisasterClassifier = Depends(get_classifier),
    engine: DecisionEngine = Depends(get_decision_engine),
    repository: Optional[AsyncDecisionRepository] = Depends(get_async_decision_repository),
):
    """
    Process an incoming disaster report through Module 2 preprocessing,
    the classification model, and the decision engine, persisting outputs
    when an async database session is available.
    """
    try:
        prepared = _prepare_report_for_classification(report)
        payload = process_report(classifier, engine, prepared)
        await _try_persist_payloads(repository, [(report, payload)])
        return payload
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Classification pipeline processing error: {str(exc)}",
        )


@router.post(
    "/batch-classify",
    response_model=List[AuraStreamDecisionPayload],
    status_code=status.HTTP_200_OK,
    summary="Batch classify multiple disaster reports",
)
async def classify_batch_reports(
    reports: List[DisasterReportInput],
    classifier: DisasterClassifier = Depends(get_classifier),
    engine: DecisionEngine = Depends(get_decision_engine),
    repository: Optional[AsyncDecisionRepository] = Depends(get_async_decision_repository),
):
    """
    Process multiple incoming disaster reports in a single request and persist
    results asynchronously when a database session is available.
    """
    classifier_items: list[tuple[DisasterReportInput, AuraStreamDecisionPayload]] = []
    results: List[AuraStreamDecisionPayload] = []
    for report in reports:
        prepared = _prepare_report_for_classification(report)
        payload = process_report(classifier, engine, prepared)
        results.append(payload)
        classifier_items.append((report, payload))

    await _try_persist_payloads(repository, classifier_items)
    return results
