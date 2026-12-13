
"""
Ingestion Adapter for AuraStream.
FastAPI integration layer connecting ingestion, classification,
decision-making, persistence, and incident fusion.
"""

from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from classification.schemas import (
    DisasterReportInput,
    AuraStreamDecisionPayload,
)
from classification.predict import DisasterClassifier
from classification.decision_engine import DecisionEngine, process_report

from database.repository import DecisionRepository
from database.session import check_db_connection, get_db

from incident_fusion.incident_manager import IncidentManager


router = APIRouter(
    prefix="/api/v1",
    tags=["Classification and Decision"],
)

# Global classifier and decision engine instances.
_classifier = DisasterClassifier(task="humanitarian")
_decision_engine = DecisionEngine()


def get_classifier() -> DisasterClassifier:
    return _classifier


def get_decision_engine() -> DecisionEngine:
    return _decision_engine


def get_decision_repository(
    db: Optional[Session] = Depends(get_db),
) -> Optional[DecisionRepository]:
    """Return a repository when database access is available."""
    if db is None:
        return None
    return DecisionRepository(db)


@router.get("/health", status_code=status.HTTP_200_OK)
def health_check():
    """Check classification service and database health."""

    classifier = get_classifier()
    db_connected = check_db_connection()

    if db_connected is True:
        db_status = "connected"
    elif db_connected is False:
        db_status = "unreachable"
    else:
        db_status = "not_configured"

    return {
        "status": "healthy",
        "model_loaded": classifier.is_available,
        "task": classifier.task,
        "model_path": str(classifier.model_path),
        "database_status": db_status,
        "note": (
            "Ready for inference"
            if classifier.is_available
            else "Model artifact not found. Run training script."
        ),
    }


@router.post(
    "/classify-report",
    response_model=AuraStreamDecisionPayload,
    status_code=status.HTTP_200_OK,
    summary="Classify a disaster report and assign it to an incident",
)
def classify_single_report(
    report: DisasterReportInput,
    classifier: DisasterClassifier = Depends(get_classifier),
    engine: DecisionEngine = Depends(get_decision_engine),
    repository: Optional[DecisionRepository] = Depends(
        get_decision_repository
    ),
):
    """
    Classify and persist a report, then assign it to an incident.
    """

    try:
        payload = process_report(classifier, engine, report)

        if repository is not None:
            # First save the report, classification and decision.
            repository.save_decision_payload(report, payload)

            # Then group the saved report into an incident.
            incident_manager = IncidentManager(repository.session)
            incident_manager.add_report(report)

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
def classify_batch_reports(
    reports: List[DisasterReportInput],
    classifier: DisasterClassifier = Depends(get_classifier),
    engine: DecisionEngine = Depends(get_decision_engine),
    repository: Optional[DecisionRepository] = Depends(
        get_decision_repository
    ),
):
    """Classify, persist and assign multiple reports to incidents."""

    try:
        results: List[AuraStreamDecisionPayload] = []
        items_to_persist = []

        for report in reports:
            payload = process_report(classifier, engine, report)
            results.append(payload)
            items_to_persist.append((report, payload))

        if repository is not None and items_to_persist:
            # Persist the batch first.
            repository.save_batch_decision_payloads(items_to_persist)

            # Assign each saved report to an incident.
            incident_manager = IncidentManager(repository.session)

            for report, payload in items_to_persist:
                incident_manager.add_report(report)

        return results

    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch classification pipeline processing error: {str(exc)}",
        )
