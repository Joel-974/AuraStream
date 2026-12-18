"""
Ingestion Adapter for AuraStream.
FastAPI integration layer connecting ingestion, classification, decision-making,
async persistence (AsyncDecisionRepository), incident fusion, and report media uploads.
"""
from __future__ import annotations

import json
import logging
from typing import Any, AsyncGenerator, Dict, List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from classification.decision_engine import DecisionEngine, process_report
from classification.predict import DisasterClassifier
from classification.schemas import (
    AuraStreamDecisionPayload,
    DisasterReportInput,
    ReportMediaResponse,
)
from database.async_repository import AsyncDecisionRepository
from database.media_storage import (
    LocalMediaStorage,
    MediaTooLargeError,
    MediaValidationError,
)
from database.models import ReportMedia
from incident_fusion.incident_manager import IncidentManager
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


def _to_media_response(
    record: ReportMedia,
    external_report_id: Optional[str] = None,
) -> ReportMediaResponse:
    return ReportMediaResponse(
        id=record.id,
        report_id=external_report_id or record.report_id,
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


def _prepare_report_for_classification(report: DisasterReportInput) -> DisasterReportInput:
    """Apply canonical Module 2 preprocessing when available."""
    try:
        from preprocessing.feature_extractor import to_classifier_input
        from preprocessing.processor import preprocess_report
    except ImportError:
        return report

    preprocessed = preprocess_report(report)
    if preprocessed.processing_status == "valid":
        return to_classifier_input(preprocessed)
    return report


async def _try_persist_payloads(
    repository: Optional[AsyncDecisionRepository],
    items: list[tuple[DisasterReportInput, AuraStreamDecisionPayload]],
) -> None:
    """Persist decision payloads and fuse linked RawReport rows when DB is available."""
    if repository is None or not items:
        return
    try:
        incident_manager = IncidentManager(
            repository.session, decision_repository=repository
        )
        for report, payload in items:
            saved_report = await repository.get_report_by_id_or_external(report.report_id)
            await repository.save_classification_and_decision(
                report_id=saved_report.id if saved_report is not None else report.report_id,
                external_report_id=report.report_id,
                payload=payload,
            )
            if saved_report is not None:
                await incident_manager.add_report(saved_report, commit=False)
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
    summary="Classify a single disaster report and produce triage decision",
)
async def classify_single_report(
    report: DisasterReportInput,
    classifier: DisasterClassifier = Depends(get_classifier),
    engine: DecisionEngine = Depends(get_decision_engine),
    repository: Optional[AsyncDecisionRepository] = Depends(
        get_async_decision_repository
    ),
):
    """
    Process an incoming disaster report through preprocessing (if available),
    the classification model, and the decision engine, persisting outputs
    and linking incidents asynchronously when an async database session is available.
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
    repository: Optional[AsyncDecisionRepository] = Depends(
        get_async_decision_repository
    ),
):
    """
    Process multiple incoming disaster reports in a single request and persist
    results asynchronously when a database session is available.
    """
    try:
        classifier_items: list[tuple[DisasterReportInput, AuraStreamDecisionPayload]] = []
        results: List[AuraStreamDecisionPayload] = []
        for report in reports:
            prepared = _prepare_report_for_classification(report)
            payload = process_report(classifier, engine, prepared)
            results.append(payload)
            classifier_items.append((report, payload))

        await _try_persist_payloads(repository, classifier_items)
        return results
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch classification pipeline processing error: {str(exc)}",
        )


def _multipart_available() -> bool:
    try:
        import python_multipart  # noqa: F401
        return True
    except ImportError:
        try:
            import multipart  # noqa: F401
            return True
        except ImportError:
            return False


async def upload_report_media(
    report_id: str,
    file: UploadFile = File(...),
    media_type: Optional[str] = Form(None),
    duration_seconds: Optional[float] = Form(None),
    width: Optional[int] = Form(None),
    height: Optional[int] = Form(None),
    extracted_text: Optional[str] = Form(None),
    media_metadata: Optional[str] = Form(None),
    repository: Optional[AsyncDecisionRepository] = Depends(
        get_async_decision_repository
    ),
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

    existing_report = await repository.get_report_by_id_or_external(report_id)
    if existing_report is None:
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
            report_id=str(existing_report.id),
            upload_file=file,
            media_type=media_type,
        )
    except MediaTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except MediaValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    try:
        record = await repository.save_report_media(
            existing_report.id,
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
            commit=True,
        )
        return _to_media_response(record, report_id)
    except Exception as exc:
        media_storage.delete_file(stored.storage_uri)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to persist media metadata: {str(exc)}",
        ) from exc


if _multipart_available():
    router.add_api_route(
        "/reports/{report_id}/media",
        upload_report_media,
        methods=["POST"],
        response_model=ReportMediaResponse,
        status_code=status.HTTP_201_CREATED,
        summary="Upload a multimedia attachment for an existing raw report",
    )
else:
    logger.warning(
        "python-multipart is not installed; POST /api/v1/reports/{report_id}/media disabled."
    )


@router.get(
    "/reports/{report_id}/media",
    response_model=List[ReportMediaResponse],
    status_code=status.HTTP_200_OK,
    summary="List multimedia attachment metadata for a raw report",
)
async def get_report_media(
    report_id: str,
    repository: Optional[AsyncDecisionRepository] = Depends(
        get_async_decision_repository
    ),
):
    """Return all stored multimedia metadata records for an existing raw report."""
    if repository is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database persistence is not configured.",
        )

    existing_report = await repository.get_report_by_id_or_external(report_id)
    if existing_report is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Disaster report '{report_id}' not found.",
        )

    records = await repository.get_media_for_report(existing_report.id)
    return [_to_media_response(record, report_id) for record in records]
