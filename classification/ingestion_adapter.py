
"""
Ingestion Adapter for AuraStream.
FastAPI integration layer connecting ingestion, classification,
decision-making, persistence, and incident fusion.
"""

import json
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from classification.schemas import (
    DisasterReportInput,
    AuraStreamDecisionPayload,
    ReportMediaResponse,
)
from classification.predict import DisasterClassifier
from classification.decision_engine import DecisionEngine, process_report

from database.media_storage import (
    LocalMediaStorage,
    MediaTooLargeError,
    MediaValidationError,
)
from database.models import ReportMedia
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


def get_media_storage() -> LocalMediaStorage:
    """Dependency injector for local filesystem multimedia storage."""
    return LocalMediaStorage()


def _parse_media_metadata(raw_metadata: Optional[str]) -> Dict[str, Any]:
    if raw_metadata is None or not raw_metadata.strip():
        return {}
    try:
        parsed = json.loads(raw_metadata)
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid media_metadata JSON: {exc.msg}",
        ) from exc
    if not isinstance(parsed, dict):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="media_metadata must be a JSON object.",
        )
    return parsed


def _to_media_response(record: ReportMedia, external_report_id: str) -> ReportMediaResponse:
    return ReportMediaResponse(
        id=record.id,
        report_id=external_report_id,
        media_type=record.media_type,
        mime_type=record.mime_type,
        original_filename=record.original_filename,
        storage_backend=record.storage_backend,
        storage_uri=record.storage_uri,
        file_size_bytes=record.file_size_bytes,
        checksum_sha256=record.checksum_sha256,
        duration_seconds=record.duration_seconds,
        width=record.width,
        height=record.height,
        extracted_text=record.extracted_text,
        media_metadata=record.media_metadata or {},
        created_at=record.created_at,
    )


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
            try:
                # Save report, classification, decision, and incident assignment atomically.
                repository.save_decision_payload(report, payload, commit=False)
                incident_manager = IncidentManager(repository.session)
                incident_manager.add_report(report, commit=False)
                repository.session.commit()
            except Exception:
                repository.session.rollback()
                raise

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
            try:
                # Persist the batch and incident assignments in one transaction.
                repository.save_batch_decision_payloads(items_to_persist, commit=False)

                incident_manager = IncidentManager(repository.session)
                for report, _payload in items_to_persist:
                    incident_manager.add_report(report, commit=False)

                repository.session.commit()
            except Exception:
                repository.session.rollback()
                raise

        return results

    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch classification pipeline processing error: {str(exc)}",
        )


@router.post(
    "/reports/{report_id}/media",
    response_model=ReportMediaResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a multimedia attachment for an existing disaster report",
)
def upload_report_media(
    report_id: str,
    file: UploadFile = File(...),
    media_type: Optional[str] = Form(None),
    duration_seconds: Optional[float] = Form(None),
    width: Optional[int] = Form(None),
    height: Optional[int] = Form(None),
    extracted_text: Optional[str] = Form(None),
    media_metadata: Optional[str] = Form(None),
    repository: Optional[DecisionRepository] = Depends(get_decision_repository),
    media_storage: LocalMediaStorage = Depends(get_media_storage),
):
    """
    Validate and store an image, audio, or video file on the local filesystem
    and persist its metadata and storage URI in report_media.
    """
    if repository is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database persistence is not configured.",
        )

    if repository.get_report_by_report_id(report_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Disaster report '{report_id}' not found.",
        )

    if duration_seconds is not None and duration_seconds < 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="duration_seconds cannot be negative.",
        )
    if width is not None and width <= 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="width must be positive.",
        )
    if height is not None and height <= 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="height must be positive.",
        )
    parsed_metadata = _parse_media_metadata(media_metadata)

    try:
        stored = media_storage.save_upload(
            report_id=report_id,
            upload_file=file,
            media_type=media_type,
        )
    except MediaTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except MediaValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    try:
        record = repository.save_report_media(
            report_id,
            media_type=stored.media_type,
            mime_type=stored.mime_type,
            original_filename=stored.original_filename,
            storage_backend=stored.storage_backend,
            storage_uri=stored.storage_uri,
            file_size_bytes=stored.file_size_bytes,
            checksum_sha256=stored.checksum_sha256,
            duration_seconds=duration_seconds,
            width=width,
            height=height,
            extracted_text=extracted_text,
            media_metadata=parsed_metadata,
        )
        return _to_media_response(record, report_id)
    except Exception as exc:
        media_storage.delete_file(stored.storage_uri)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to persist media metadata: {str(exc)}",
        ) from exc


@router.get(
    "/reports/{report_id}/media",
    response_model=List[ReportMediaResponse],
    status_code=status.HTTP_200_OK,
    summary="List multimedia attachment metadata for a disaster report",
)
def get_report_media(
    report_id: str,
    repository: Optional[DecisionRepository] = Depends(get_decision_repository),
):
    """Return all stored multimedia metadata records for an existing disaster report."""
    if repository is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database persistence is not configured.",
        )

    if repository.get_report_by_report_id(report_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Disaster report '{report_id}' not found.",
        )

    records = repository.get_media_for_report(report_id)
    return [_to_media_response(record, report_id) for record in records]
