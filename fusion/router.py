"""
fusion/router.py — FastAPI integration router for Four-Modality Fusion.

Endpoints:
  POST /api/v1/reports                        — Submit multimodal incident report (async queued via reports.raw)
  GET  /api/v1/incidents/{incident_id}/fusion — Retrieve persisted unified incident fusion assessment
  GET  /api/v1/reports/{report_id}/modalities — Retrieve sanitized per-modality evidence
  GET  /api/v1/reports/{report_id}/fusion-status — Retrieve async processing & fusion status
"""
from __future__ import annotations

import hashlib
import ipaddress
import logging
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

from fastapi import APIRouter, Depends, HTTPException, Request, Response, Security, status
from fastapi.encoders import jsonable_encoder
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from database.async_repository import AsyncDecisionRepository
from fusion.api_schemas import (
    ApiErrorResponse,
    FusionReportSubmitRequest,
    FusionReportSubmitResponse,
    IncidentFusionResponse,
    ReportFusionStatusResponse,
    ReportModalitiesResponse,
    SanitizedEvidenceItem,
)
from fusion.missing import ALL_MODALITIES
from fusion.schemas import (
    FusionStatus,
    LocationPrediction,
    ModalityName,
    ModalityStatus,
    UnifiedIncidentAssessment,
    VideoPredictionInput,
)
from ingestion.api.rate_limiter import check_rate_limit
from ingestion.api.routes import persist_raw_report
from ingestion.api.signatures import verify_shared_secret
from ingestion.db import build_database_url, get_session
from ingestion.media import MediaDownloadError, MediaTooLargeError, download_media
from ingestion.models import RawReport as RawReportORM
from shared.schemas import IncidentType, Modality, RawReport, ReportStatus

logger = logging.getLogger("aurastream.fusion.api")

router = APIRouter(prefix="/api/v1", tags=["Multimodal Fusion"])

MAX_UPLOAD_BYTES = int(os.environ.get("FUSION_MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
MEDIA_IMAGES_DIR = Path(os.environ.get("MEDIA_IMAGES_DIR", "media/images"))
MEDIA_AUDIO_DIR = Path(os.environ.get("MEDIA_AUDIO_DIR", "media/audio"))

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".ogg", ".oga", ".opus", ".m4a", ".flac", ".webm", ".aac"}
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

_COMMON_ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    400: {"model": ApiErrorResponse, "description": "Invalid request or unsupported file format"},
    401: {"model": ApiErrorResponse, "description": "Missing or invalid API authentication credentials"},
    404: {"model": ApiErrorResponse, "description": "Report or incident assessment not found"},
    422: {"model": ApiErrorResponse, "description": "Pydantic request validation error"},
    500: {"model": ApiErrorResponse, "description": "Unexpected internal error"},
    501: {"model": ApiErrorResponse, "description": "Unsupported raw video binary/URL inference capability"},
    503: {"model": ApiErrorResponse, "description": "Database or required downstream service unavailable"},
}


_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
_bearer_scheme = HTTPBearer(auto_error=False)


def require_api_auth(
    api_key: Optional[str] = Security(_api_key_header),
    bearer: Optional[HTTPAuthorizationCredentials] = Security(_bearer_scheme),
) -> None:
    """
    Reuse existing shared-secret authentication (`verify_shared_secret`) when
    `AURASTREAM_API_KEY` is configured in the environment. When unconfigured,
    preserve existing open local/test behavior consistent with `webhooks.py`.
    """
    expected_key = os.environ.get("AURASTREAM_API_KEY", "").strip()
    if not expected_key:
        return

    provided = api_key
    if not provided and bearer is not None and bearer.scheme.lower() == "bearer":
        provided = bearer.credentials

    if not verify_shared_secret(provided, expected_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
        )


def _hash_user_identifier(user_id: Optional[str], user_hash: Optional[str]) -> str:
    if user_hash:
        return user_hash.strip()
    raw = (user_id or f"anon_{uuid.uuid4().hex}").strip()
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _validate_http_url(url: str, field_name: str) -> str:
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").strip().lower()
    if parsed.scheme.lower() not in {"http", "https"} or not host:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid URL scheme or host for '{field_name}'. Only http/https URLs are allowed.",
        )
    if host in {"localhost", "localhost.localdomain"} or host.endswith(".local"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Disallowed local host for '{field_name}'.",
        )
    try:
        ip_obj = ipaddress.ip_address(host)
        if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local or ip_obj.is_reserved or ip_obj.is_multicast:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Disallowed private or internal IP address for '{field_name}'.",
            )
    except ValueError:
        pass
    return url.strip()


_NON_AUDIO_MAGIC_PREFIXES: tuple[bytes, ...] = (
    b"\xff\xd8\xff",
    b"\x89PNG\r\n\x1a\n",
    b"%PDF",
    b"PK\x03\x04",
    b"MZ",
    b"\x7fELF",
    b"<!doctype",
    b"<html",
)


def _validate_image_magic_bytes(data: bytes, ext: str) -> bool:
    if ext in {".jpg", ".jpeg"}:
        return data.startswith(b"\xff\xd8\xff")
    if ext == ".png":
        return data.startswith(b"\x89PNG\r\n\x1a\n")
    if ext == ".webp":
        return len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP"
    return False


def _validate_audio_magic_bytes(data: bytes, ext: str) -> bool:
    head_lower = data[:16].lower()
    if any(data.startswith(sig) or head_lower.startswith(sig) for sig in _NON_AUDIO_MAGIC_PREFIXES):
        return False
    if ext == ".wav":
        return len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE"
    if ext in {".ogg", ".oga", ".opus"}:
        return data.startswith(b"OggS")
    if ext == ".flac":
        return data.startswith(b"fLaC")
    if ext == ".mp3":
        return data.startswith(b"ID3") or (len(data) >= 2 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0)
    if ext == ".m4a":
        return len(data) >= 8 and data[4:8] == b"ftyp"
    return True


def _cleanup_files(paths: list[Path]) -> None:
    for p in paths:
        try:
            if p.exists():
                p.unlink(missing_ok=True)
        except OSError:
            pass


def _save_validated_upload(
    *,
    filename: Optional[str],
    content: bytes,
    allowed_exts: set[str],
    dest_dir: Path,
    kind: str,
) -> Path:
    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Uploaded {kind} file is empty.",
        )
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Uploaded {kind} file exceeds maximum size limit of {MAX_UPLOAD_BYTES} bytes.",
        )

    ext = Path(filename or "").suffix.lower()
    if ext not in allowed_exts:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported {kind} file extension '{ext or 'none'}'. Allowed: {sorted(allowed_exts)}",
        )

    if kind == "image" and not _validate_image_magic_bytes(content, ext):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded image content does not match its declared image format.",
        )
    if kind == "audio" and not _validate_audio_magic_bytes(content, ext):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded audio content does not match a valid audio format.",
        )

    dest_dir.mkdir(parents=True, exist_ok=True)
    safe_name = f"{uuid.uuid4().hex}{ext}"
    target = dest_dir / safe_name
    target.write_bytes(content)
    return target


def _safe_filename(raw_path: Optional[str]) -> Optional[str]:
    """Return only basename, never exposing internal directory paths."""
    if not raw_path:
        return None
    name = Path(str(raw_path)).name.strip()
    return name or None


def _sanitize_evidence_item(raw_ev: dict[str, Any]) -> SanitizedEvidenceItem:
    src = raw_ev.get("source_id")
    return SanitizedEvidenceItem(
        modality=ModalityName(raw_ev["modality"]),
        status=ModalityStatus(raw_ev.get("status", "available")),
        is_report=bool(raw_ev.get("is_report", False)),
        incident_type=IncidentType(raw_ev.get("incident_type", "none")),
        confidence=raw_ev.get("confidence"),
        confidence_type=raw_ev.get("confidence_type"),
        confidence_is_calibrated=bool(raw_ev.get("confidence_is_calibrated", False)),
        location=LocationPrediction.model_validate(raw_ev["location"]) if raw_ev.get("location") else None,
        people_affected=raw_ev.get("people_affected"),
        urgency_cues=list(raw_ev.get("urgency_cues") or []),
        evidence_text=raw_ev.get("evidence_text"),
        source_filename=_safe_filename(src) if raw_ev.get("modality") in {"image", "audio", "video"} else None,
        model=str(raw_ev.get("model") or ""),
        prompt_version=str(raw_ev.get("prompt_version") or ""),
        timestamp=raw_ev.get("timestamp"),
    )


async def _parse_submission_request(
    request: Request,
) -> tuple[FusionReportSubmitRequest, Optional[tuple[Optional[str], bytes]], Optional[tuple[Optional[str], bytes]], bool]:
    """
    Parse either `application/json` or `multipart/form-data` report submissions cleanly.
    Returns `(validated_payload, uploaded_image, uploaded_audio, has_uploaded_video)`.
    """
    content_type = (request.headers.get("content-type") or "").lower()
    if "multipart/form-data" in content_type:
        form = await request.form()
        data: dict[str, Any] = {}
        uploaded_image: Optional[tuple[Optional[str], bytes]] = None
        uploaded_audio: Optional[tuple[Optional[str], bytes]] = None
        has_uploaded_video = False

        for key, value in form.multi_items():
            if hasattr(value, "read") and hasattr(value, "filename"):
                file_bytes = await value.read()
                if key == "image":
                    uploaded_image = (value.filename, file_bytes)
                elif key == "audio":
                    uploaded_audio = (value.filename, file_bytes)
                elif key == "video":
                    has_uploaded_video = True
                else:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=f"Unsupported upload field '{key}'.",
                    )
            else:
                if key == "modalities":
                    cleaned_mod = str(value).strip()
                    if cleaned_mod:
                        data.setdefault("modalities", []).append(cleaned_mod)
                elif key in {"video_prediction", "metadata"} and isinstance(value, str) and value.strip():
                    import json
                    try:
                        data[key] = json.loads(value)
                    except json.JSONDecodeError as exc:
                        raise HTTPException(
                            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                            detail=f"Invalid JSON in form field '{key}': {exc}",
                        )
                else:
                    if isinstance(value, str):
                        stripped_val = value.strip()
                        if not stripped_val:
                            continue
                        data[key] = stripped_val
                    else:
                        data[key] = value

        if uploaded_image is not None:
            data.setdefault("modalities", [])
            if "image" not in data["modalities"]:
                data["modalities"].append("image")
        if uploaded_audio is not None:
            data.setdefault("modalities", [])
            if "audio" not in data["modalities"]:
                data["modalities"].append("audio")
        if has_uploaded_video:
            data.setdefault("modalities", [])
            if "video" not in data["modalities"]:
                data["modalities"].append("video")

        try:
            parsed = FusionReportSubmitRequest.model_validate(data)
        except ValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=jsonable_encoder(exc.errors(include_url=False)),
            )
        return parsed, uploaded_image, uploaded_audio, has_uploaded_video

    # Default JSON body
    try:
        raw_json = await request.json()
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Malformed JSON request body.",
        )
    if not isinstance(raw_json, dict):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="JSON request body must be an object.",
        )
    try:
        parsed = FusionReportSubmitRequest.model_validate(raw_json)
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=jsonable_encoder(exc.errors(include_url=False)),
        )
    return parsed, None, None, False


def _ensure_db_configured() -> None:
    try:
        build_database_url(async_driver=True)
    except RuntimeError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database service is unavailable.",
        )


@router.post(
    "/reports",
    response_model=FusionReportSubmitResponse,
    status_code=status.HTTP_202_ACCEPTED,
    responses=_COMMON_ERROR_RESPONSES,
    summary="Submit a single or multimodal disaster report for async fusion",
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "application/json": {
                    "schema": FusionReportSubmitRequest.model_json_schema(),
                },
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "properties": {
                            "text": {"type": "string"},
                            "image": {"type": "string", "format": "binary"},
                            "audio": {"type": "string", "format": "binary"},
                            "video": {"type": "string", "format": "binary"},
                            "lat": {"type": "number"},
                            "lon": {"type": "number"},
                            "location_text": {"type": "string"},
                        },
                    }
                },
            },
        }
    },
)
async def submit_multimodal_report(
    request: Request,
    response: Response,
    _: None = Depends(require_api_auth),
) -> FusionReportSubmitResponse:
    """
    Submit text, image, audio, and/or structured video predictions into the existing
    PostgreSQL outbox (`reports.raw`) for asynchronous worker extraction & fusion.

    - Preserves `persist_raw_report()` idempotency (`ON CONFLICT DO NOTHING`) and `PostgresEventBus`.
    - Returns HTTP `202` when queued, `200` on duplicate submission, and `501` if raw
      binary/URL video inference is requested (native video decoding/inference is not implemented).
    """
    payload, uploaded_image, uploaded_audio, has_uploaded_video = await _parse_submission_request(request)

    user_hash = _hash_user_identifier(payload.user_id, payload.user_hash)
    check_rate_limit(request, user_hash=user_hash)

    # Check unsupported raw video decoding/inference honestly before persisting anything
    video_requested_without_structured_preds = (
        has_uploaded_video
        or payload.video_url is not None
        or (
            payload.modalities is not None
            and ModalityName.video in payload.modalities
            and payload.video_prediction is None
        )
    )
    if video_requested_without_structured_preds:
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail=(
                "Raw video binary/URL decoding and inference are not implemented in AuraStream. "
                "Submit structured frame-level 'video_prediction' payloads or supported text/image/audio modalities."
            ),
        )

    _ensure_db_configured()

    image_path: Optional[str] = None
    audio_path: Optional[str] = None
    created_files: list[Path] = []

    try:
        if uploaded_image is not None:
            saved_img = _save_validated_upload(
                filename=uploaded_image[0],
                content=uploaded_image[1],
                allowed_exts=ALLOWED_IMAGE_EXTENSIONS,
                dest_dir=MEDIA_IMAGES_DIR,
                kind="image",
            )
            created_files.append(saved_img)
            image_path = str(saved_img)
        elif payload.image_url is not None:
            safe_url = _validate_http_url(payload.image_url, "image_url")
            try:
                saved_img = await download_media(safe_url, MEDIA_IMAGES_DIR, max_bytes=MAX_UPLOAD_BYTES)
                created_files.append(saved_img)
                image_path = str(saved_img)
            except MediaTooLargeError as exc:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
            except MediaDownloadError:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Failed to download image_url media.",
                )

        if uploaded_audio is not None:
            saved_aud = _save_validated_upload(
                filename=uploaded_audio[0],
                content=uploaded_audio[1],
                allowed_exts=ALLOWED_AUDIO_EXTENSIONS,
                dest_dir=MEDIA_AUDIO_DIR,
                kind="audio",
            )
            created_files.append(saved_aud)
            audio_path = str(saved_aud)
        elif payload.audio_url is not None:
            safe_url = _validate_http_url(payload.audio_url, "audio_url")
            try:
                saved_aud = await download_media(safe_url, MEDIA_AUDIO_DIR, max_bytes=MAX_UPLOAD_BYTES)
                created_files.append(saved_aud)
                audio_path = str(saved_aud)
            except MediaTooLargeError as exc:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
            except MediaDownloadError:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Failed to download audio_url media.",
                )

        accepted_modalities: list[ModalityName] = []
        if payload.text:
            accepted_modalities.append(ModalityName.text)
        if image_path is not None:
            accepted_modalities.append(ModalityName.image)
        if audio_path is not None:
            accepted_modalities.append(ModalityName.audio)
        if payload.video_prediction is not None:
            accepted_modalities.append(ModalityName.video)

        if not accepted_modalities:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="No usable modality content provided (empty text and no media or video_prediction).",
            )

        # Determine canonical RawReport.modality (preserving shared.schemas.Modality enum)
        if audio_path is not None and image_path is None:
            primary_modality = Modality.audio
            primary_media_path = audio_path
        elif image_path is not None:
            primary_modality = Modality.image
            primary_media_path = image_path
        else:
            primary_modality = Modality.text
            primary_media_path = None

        report_id = payload.report_id or uuid.uuid4()
        msg_id = payload.source_msg_id or str(report_id)

        channel_meta: dict[str, Any] = {
            "requested_modalities": [m.value for m in accepted_modalities],
        }
        if payload.incident_type is not None:
            channel_meta["submitted_incident_type_hint"] = payload.incident_type.value
        if payload.location_text:
            channel_meta["submitted_location_text"] = payload.location_text
        if image_path is not None and audio_path is not None:
            channel_meta["additional_audio_path"] = audio_path
        if payload.video_prediction is not None:
            # Enforce report_id alignment on incoming structured video_prediction
            aligned_video = payload.video_prediction.model_copy(update={"report_id": str(report_id)})
            channel_meta["video_prediction"] = aligned_video.model_dump(mode="json")
        if payload.metadata:
            channel_meta["client_metadata"] = payload.metadata

        raw_report = RawReport(
            id=report_id,
            source=payload.source,
            source_chat_id=payload.source_chat_id,
            source_msg_id=msg_id,
            user_hash=user_hash,
            received_at=datetime.now(timezone.utc),
            modality=primary_modality,
            text=payload.text,
            media_path=primary_media_path,
            lat=payload.lat,
            lon=payload.lon,
            lang=payload.lang,
            event_time=payload.event_time,
            channel_meta=channel_meta,
            raw_payload={
                "source": payload.source,
                "requested_modalities": [m.value for m in accepted_modalities],
                "has_text": bool(payload.text),
                "has_image": image_path is not None,
                "has_audio": audio_path is not None,
                "has_video_prediction": payload.video_prediction is not None,
            },
            status=ReportStatus.received,
        )

        existing_proc_status = ReportStatus.received
        try:
            async with get_session() as session:
                result = await persist_raw_report(raw_report, session)
                if result.duplicate:
                    existing_row_status = (
                        await session.execute(
                            select(RawReportORM.status).where(RawReportORM.id == result.report_id)
                        )
                    ).scalar_one_or_none()
                    if isinstance(existing_row_status, str) and existing_row_status in ReportStatus._value2member_map_:
                        existing_proc_status = ReportStatus(existing_row_status)
        except HTTPException:
            raise
        except IntegrityError:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Report ID '{report_id}' conflicts with an existing report.",
            )
        except (SQLAlchemyError, OSError, ConnectionError, TimeoutError, RuntimeError) as exc:
            logger.error("Database unavailable persisting multimodal report %s: %s", report_id, exc, exc_info=True)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Database service is unavailable.",
            )
        except Exception as exc:
            logger.error("Unexpected error persisting multimodal report %s: %s", report_id, exc, exc_info=True)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Unexpected internal error while submitting report.",
            )

        if result.duplicate:
            _cleanup_files(created_files)
            response.status_code = status.HTTP_200_OK
            return FusionReportSubmitResponse(
                report_id=result.report_id,
                submission_status="duplicate",
                processing_status=existing_proc_status,
                accepted_modalities=accepted_modalities,
                duplicate=True,
                message="Duplicate report detected; existing report preserved idempotently.",
            )

        return FusionReportSubmitResponse(
            report_id=result.report_id,
            submission_status="accepted",
            processing_status=ReportStatus.received,
            accepted_modalities=accepted_modalities,
            duplicate=False,
            message="Report accepted and queued asynchronously on 'reports.raw'.",
        )
    except Exception:
        _cleanup_files(created_files)
        raise


@router.get(
    "/incidents/{incident_id}/fusion",
    response_model=IncidentFusionResponse,
    status_code=status.HTTP_200_OK,
    responses=_COMMON_ERROR_RESPONSES,
    summary="Retrieve unified multimodal fusion assessment for an incident",
)
async def get_incident_fusion_assessment(
    incident_id: uuid.UUID,
    _: None = Depends(require_api_auth),
) -> IncidentFusionResponse:
    """Retrieve the persisted `UnifiedIncidentAssessment` associated with `incident_id`."""
    _ensure_db_configured()

    try:
        async with get_session() as session:
            repo = AsyncDecisionRepository(session)
            records = await repo.get_fusion_assessments_by_incident(incident_id)
            if not records:
                incident = await repo.get_incident_record(incident_id)
                if incident is None:
                    raise HTTPException(
                        status_code=status.HTTP_404_NOT_FOUND,
                        detail=f"Incident {incident_id} not found.",
                    )
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"No fusion assessment stored yet for incident {incident_id}.",
                )
    except HTTPException:
        raise
    except (SQLAlchemyError, OSError, ConnectionError, TimeoutError, RuntimeError) as exc:
        logger.error("Database unavailable fetching incident fusion %s: %s", incident_id, exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database service is unavailable.",
        )
    except Exception as exc:
        logger.error("Unexpected error fetching incident fusion %s: %s", incident_id, exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unexpected internal error while retrieving incident fusion assessment.",
        )

    rec = records[0]
    stored = rec.assessment_payload or {}
    raw_ev_map = stored.get("modality_evidence") or {}
    sanitized_ev = {
        mod_key: _sanitize_evidence_item(ev_dict)
        for mod_key, ev_dict in raw_ev_map.items()
        if isinstance(ev_dict, dict)
    }

    return IncidentFusionResponse(
        incident_id=incident_id,
        report_id=rec.report_id,
        unified_incident_category=IncidentType(stored.get("incident_type", rec.incident_type)),
        is_report=bool(stored.get("is_report", rec.is_report)),
        fusion_status=FusionStatus(stored.get("fusion_status", rec.fusion_status)),
        fusion_strategy=str(stored.get("fusion_strategy", rec.fusion_strategy)),
        supporting_modalities=[ModalityName(m) for m in (stored.get("supporting_modalities") or [])],
        dissenting_modalities=[ModalityName(m) for m in (stored.get("dissenting_modalities") or [])],
        available_modalities=[ModalityName(m) for m in (stored.get("available_modalities") or [])],
        missing_modalities=[ModalityName(m) for m in (stored.get("missing_modalities") or [])],
        requires_human_review=bool(stored.get("requires_human_review", rec.requires_human_review)),
        conflict_detected=bool(stored.get("conflict_detected", rec.conflict_detected)),
        location_conflict=bool(stored.get("location_conflict", rec.location_conflict)),
        category_conflicts=list(stored.get("category_conflicts") or []),
        location_conflicts=list(stored.get("location_conflicts") or []),
        location_assessment=(
            LocationPrediction.model_validate(stored["location"])
            if stored.get("location")
            else None
        ),
        reported_locations={
            k: LocationPrediction.model_validate(v)
            for k, v in (stored.get("reported_locations") or {}).items()
            if isinstance(v, dict)
        },
        people_affected=stored.get("people_affected"),
        urgency_cues=list(stored.get("urgency_cues") or []),
        available_evidence=sanitized_ev,
        modality_agreement_ratio=stored.get("modality_agreement_ratio", rec.modality_agreement_ratio),
        calibrated_confidence=stored.get("calibrated_confidence"),
        reason_codes=list(stored.get("reason_codes") or []),
        explanation=str(stored.get("explanation") or ""),
        processed_at=rec.updated_at or rec.created_at,
    )


@router.get(
    "/reports/{report_id}/modalities",
    response_model=ReportModalitiesResponse,
    status_code=status.HTTP_200_OK,
    responses=_COMMON_ERROR_RESPONSES,
    summary="Retrieve sanitized modality-specific evidence for a report",
)
async def get_report_modalities(
    report_id: uuid.UUID,
    _: None = Depends(require_api_auth),
) -> ReportModalitiesResponse:
    """Return available text, image, audio, and video evidence for `report_id` without internal paths."""
    _ensure_db_configured()

    try:
        async with get_session() as session:
            raw_row, extractions, fusion_row, _ = await AsyncDecisionRepository(session).get_report_fusion_bundle(
                report_id
            )
    except HTTPException:
        raise
    except (SQLAlchemyError, OSError, ConnectionError, TimeoutError, RuntimeError) as exc:
        logger.error("Database unavailable fetching report modalities %s: %s", report_id, exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database service is unavailable.",
        )
    except Exception as exc:
        logger.error("Unexpected error fetching report modalities %s: %s", report_id, exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unexpected internal error while retrieving report modalities.",
        )

    if raw_row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Report {report_id} not found.",
        )

    modalities_map: dict[str, SanitizedEvidenceItem] = {}
    video_summary: Optional[dict[str, Any]] = None

    if fusion_row is not None and isinstance(fusion_row.assessment_payload, dict):
        stored = fusion_row.assessment_payload
        for mod_key, ev_dict in (stored.get("modality_evidence") or {}).items():
            if isinstance(ev_dict, dict):
                modalities_map[mod_key] = _sanitize_evidence_item(ev_dict)
        if stored.get("video_aggregation"):
            va = stored["video_aggregation"]
            video_summary = {
                "video_id": va.get("video_id"),
                "status": va.get("status"),
                "total_frames": va.get("total_frames"),
                "valid_frames": va.get("valid_frames"),
                "unreadable_frames": va.get("unreadable_frames"),
                "distinct_segment_count": va.get("distinct_segment_count"),
                "duplicate_frames_suppressed": va.get("duplicate_frames_suppressed"),
                "temporal_span_secs": va.get("temporal_span_secs"),
            }
        available = [ModalityName(m) for m in (stored.get("available_modalities") or [])]
        missing = [ModalityName(m) for m in (stored.get("missing_modalities") or [])]
    else:
        # Fallback before fusion record exists: expose extracted details safely
        latest = extractions[0] if extractions else None
        if latest is not None:
            raw_mod = raw_row.modality if raw_row.modality in {"text", "image", "audio"} else "text"
            ev_text = (
                latest.transcript
                if raw_mod == "audio"
                else (latest.image_caption if raw_mod == "image" else raw_row.text)
            )
            modalities_map[raw_mod] = SanitizedEvidenceItem(
                modality=ModalityName(raw_mod),
                status=ModalityStatus.available,
                is_report=bool(latest.is_report),
                incident_type=IncidentType(latest.incident_type),
                location=LocationPrediction(
                    location_text=latest.location_text,
                    lat=raw_row.lat,
                    lon=raw_row.lon,
                )
                if (latest.location_text or (raw_row.lat is not None and raw_row.lon is not None))
                else None,
                people_affected=latest.people_affected,
                urgency_cues=list(latest.urgency_cues or []),
                evidence_text=ev_text,
                source_filename=_safe_filename(raw_row.media_path) if raw_mod in {"image", "audio"} else None,
                model=latest.model,
                prompt_version=latest.prompt_version,
                timestamp=latest.created_at,
            )
        available = [ModalityName(m) for m in modalities_map.keys()]
        missing = [m for m in ALL_MODALITIES if m not in available]

    return ReportModalitiesResponse(
        report_id=report_id,
        processing_state=ReportStatus(raw_row.status),
        source=raw_row.source,
        available_modalities=available,
        missing_modalities=missing,
        modalities=modalities_map,
        video_aggregation_summary=video_summary,
    )


@router.get(
    "/reports/{report_id}/fusion-status",
    response_model=ReportFusionStatusResponse,
    status_code=status.HTTP_200_OK,
    responses=_COMMON_ERROR_RESPONSES,
    summary="Retrieve asynchronous processing and fusion status for a report",
)
async def get_report_fusion_status(
    report_id: uuid.UUID,
    _: None = Depends(require_api_auth),
) -> ReportFusionStatusResponse:
    """Return report processing state, available/missing modalities, fusion status, and safe errors."""
    _ensure_db_configured()

    try:
        async with get_session() as session:
            raw_row, _, fusion_row, latest_outbox = await AsyncDecisionRepository(session).get_report_fusion_bundle(
                report_id
            )
    except HTTPException:
        raise
    except (SQLAlchemyError, OSError, ConnectionError, TimeoutError, RuntimeError) as exc:
        logger.error("Database unavailable fetching fusion status %s: %s", report_id, exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database service is unavailable.",
        )
    except Exception as exc:
        logger.error("Unexpected error fetching fusion status %s: %s", report_id, exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unexpected internal error while retrieving fusion status.",
        )

    if raw_row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Report {report_id} not found.",
        )

    proc_state = ReportStatus(raw_row.status)
    error_msg: Optional[str] = None
    if proc_state == ReportStatus.failed or (latest_outbox is not None and latest_outbox.status == "failed"):
        error_msg = "Asynchronous report processing failed after configured retries."

    if fusion_row is not None and isinstance(fusion_row.assessment_payload, dict):
        stored = fusion_row.assessment_payload
        return ReportFusionStatusResponse(
            report_id=report_id,
            incident_id=fusion_row.incident_id or raw_row.incident_id,
            processing_state=proc_state,
            available_modalities=[ModalityName(m) for m in (stored.get("available_modalities") or [])],
            missing_modalities=[ModalityName(m) for m in (stored.get("missing_modalities") or [])],
            invalid_modalities=[ModalityName(m) for m in (stored.get("invalid_modalities") or [])],
            fusion_status=str(stored.get("fusion_status", fusion_row.fusion_status)),
            requires_human_review=bool(stored.get("requires_human_review", fusion_row.requires_human_review)),
            conflict_detected=bool(stored.get("conflict_detected", fusion_row.conflict_detected)),
            location_conflict=bool(stored.get("location_conflict", fusion_row.location_conflict)),
            error=error_msg,
            updated_at=fusion_row.updated_at or fusion_row.created_at,
        )

    requested = []
    if isinstance(raw_row.channel_meta, dict):
        for m in raw_row.channel_meta.get("requested_modalities") or []:
            try:
                requested.append(ModalityName(m))
            except ValueError:
                pass
    if not requested and raw_row.modality in {"text", "image", "audio"}:
        requested = [ModalityName(raw_row.modality)]

    missing = [m for m in ALL_MODALITIES if m not in requested]
    return ReportFusionStatusResponse(
        report_id=report_id,
        incident_id=raw_row.incident_id,
        processing_state=proc_state,
        available_modalities=[],
        missing_modalities=missing,
        invalid_modalities=[],
        fusion_status="failed" if error_msg else "pending",
        requires_human_review=True,
        conflict_detected=False,
        location_conflict=False,
        error=error_msg,
        updated_at=raw_row.received_at,
    )
