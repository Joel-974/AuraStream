"""
Standalone FastAPI router for AuraStream Authenticity Verification (/api/v1/authenticity/*).
Completely isolated from incident classification, fusion, and ingestion workers.
"""

from __future__ import annotations

import asyncio
import hmac
import logging
import os
import time
import uuid
from typing import AsyncGenerator, Optional

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, Request, Response, UploadFile, status

from authenticity.api_schemas import AuthenticityAssessmentResponse, AuthenticityHealthResponse
from authenticity.repository import AsyncAuthenticityRepository
from authenticity.service import (
    MAX_IMAGE_BYTES,
    MODEL_NAME,
    MODEL_VERSION,
    AuthenticityInferenceError,
    AuthenticityService,
    InvalidUploadError,
    OversizedUploadError,
)
from ingestion.api.rate_limiter import SlidingWindowRateLimiter
from ingestion.db import build_database_url, get_session

logger = logging.getLogger("aurastream.authenticity.api")

router = APIRouter(prefix="/api/v1/authenticity", tags=["Authenticity Verification"])

_service = AuthenticityService()

AUTH_RATE_LIMIT_WINDOW = int(os.environ.get("AUTH_RATE_LIMIT_WINDOW_SECS", "60"))
AUTH_RATE_LIMIT_MAX = int(os.environ.get("AUTH_RATE_LIMIT_MAX_REQUESTS", "30"))
auth_rate_limiter = SlidingWindowRateLimiter(
    window_seconds=AUTH_RATE_LIMIT_WINDOW,
    max_requests=AUTH_RATE_LIMIT_MAX,
)


def get_authenticity_service() -> AuthenticityService:
    return _service


def is_persistence_enabled() -> bool:
    return os.environ.get("AUTH_PERSISTENCE_ENABLED", "true").strip().lower() in ("1", "true", "yes")


def _resolve_request_id(x_request_id: Optional[str]) -> str:
    cleaned = (x_request_id or "").strip()
    return cleaned[:128] if cleaned else str(uuid.uuid4())


def verify_api_key(
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
) -> None:
    """
    Enforce API-key authentication when AUTH_API_KEY is configured.
    Accepts either `X-API-Key: <key>` or `Authorization: Bearer <key>`.
    """
    expected = os.environ.get("AUTH_API_KEY", "").strip()
    if not expected:
        return

    candidate = (x_api_key or "").strip()
    if not candidate and authorization and authorization.lower().startswith("bearer "):
        candidate = authorization[7:].strip()

    if not candidate or not hmac.compare_digest(candidate, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing authenticity API key.",
        )


def enforce_auth_rate_limit(request: Request) -> None:
    client_ip = request.client.host if request.client else "unknown"
    if auth_rate_limiter.is_rate_limited(f"auth:ip:{client_ip}"):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=(
                f"Rate limit exceeded. Maximum {auth_rate_limiter.max_requests} "
                f"requests per {auth_rate_limiter.window_seconds}s allowed."
            ),
        )


async def get_async_authenticity_repository() -> AsyncGenerator[Optional[AsyncAuthenticityRepository], None]:
    if not is_persistence_enabled():
        yield None
        return
    try:
        build_database_url(async_driver=True)
    except RuntimeError:
        yield None
        return

    async with get_session() as session:
        yield AsyncAuthenticityRepository(session)


@router.get(
    "/health",
    response_model=AuthenticityHealthResponse,
    status_code=status.HTTP_200_OK,
    summary="Authenticity service health and model readiness",
    description=(
        "Reports model availability, version, supported modalities (`text`, `image`), "
        "and database persistence configuration. Does not expose internal filesystem paths."
    ),
)
def authenticity_health(service: AuthenticityService = Depends(get_authenticity_service)):
    """Report model availability, version, supported modalities, and persistence status."""
    try:
        build_database_url(async_driver=True)
        db_configured = True
    except RuntimeError:
        db_configured = False

    return AuthenticityHealthResponse(
        status="healthy",
        model_loaded=service.is_model_available,
        model_name=MODEL_NAME,
        model_version=MODEL_VERSION,
        supported_modalities=["text", "image"],
        persistence_enabled=is_persistence_enabled(),
        database_configured=db_configured,
    )


@router.post(
    "/assess",
    response_model=AuthenticityAssessmentResponse,
    status_code=status.HTTP_200_OK,
    summary="Assess cross-modal consistency of a report",
    description=(
        "Accepts `text`, `image` (JPEG/PNG/WebP), or both. If either modality is missing or "
        "uncertainty is high, returns `outcome='inconclusive'`. Consistency predictions reflect "
        "cross-modal alignment cues only and are not external fact-checks."
    ),
    responses={
        401: {"description": "Missing or invalid API key when AUTH_API_KEY is configured."},
        413: {"description": "Uploaded image exceeds AUTH_MAX_IMAGE_BYTES."},
        422: {"description": "Unsupported MIME type, unreadable image, or below minimum resolution."},
        429: {"description": "Per-IP rate limit exceeded."},
        500: {"description": "Controlled inference failure (no internal paths exposed)."},
    },
)
async def assess_authenticity(
    request: Request,
    response: Response,
    text: Optional[str] = Form(default=None),
    report_id: Optional[str] = Form(default=None),
    image: Optional[UploadFile] = File(default=None),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-ID"),
    _: None = Depends(verify_api_key),
    __: None = Depends(enforce_auth_rate_limit),
    service: AuthenticityService = Depends(get_authenticity_service),
    repository: Optional[AsyncAuthenticityRepository] = Depends(get_async_authenticity_repository),
):
    """
    Assess cross-modal consistency of a report (text, image, or both).
    Explicitly returns 'inconclusive' when a modality is missing or uncertainty is high.
    """
    t0 = time.perf_counter()
    req_id = _resolve_request_id(x_request_id)
    response.headers["X-Request-ID"] = req_id

    image_bytes: Optional[bytes] = None
    image_content_type: Optional[str] = None
    if image is not None:
        image_content_type = image.content_type
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = await image.read(65536)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_IMAGE_BYTES:
                raise HTTPException(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    detail=f"Uploaded image exceeds maximum allowed size of {MAX_IMAGE_BYTES} bytes.",
                )
            chunks.append(chunk)
        image_bytes = b"".join(chunks)

    try:
        result = await asyncio.to_thread(
            service.assess,
            text=text,
            image_bytes=image_bytes,
            image_content_type=image_content_type,
            report_id=report_id,
        )
    except OversizedUploadError as exc:
        raise HTTPException(status_code=status.HTTP_413_CONTENT_TOO_LARGE, detail=str(exc)) from exc
    except InvalidUploadError as exc:
        raise HTTPException(status_code=status.HTTP_422_CONTENT_TOO_LARGE if hasattr(status, "HTTP_422_CONTENT_TOO_LARGE") else status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    except AuthenticityInferenceError as exc:
        logger.error(
            "authenticity_assess_error request_id=%s error_type=AuthenticityInferenceError",
            req_id,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc

    result.request_id = req_id

    if repository is not None:
        try:
            await repository.save_assessment(result, commit=True)
            result.persisted = True
        except Exception as exc:
            logger.warning(
                "authenticity_persistence_skipped request_id=%s assessment_id=%s err=%s",
                req_id,
                result.assessment_id,
                type(exc).__name__,
            )
            try:
                await repository.session.rollback()
            except Exception:
                pass

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    logger.info(
        "authenticity_assess request_id=%s assessment_id=%s outcome=%s text_valid=%s image_valid=%s persisted=%s latency_ms=%.2f",
        req_id,
        result.assessment_id,
        result.outcome,
        result.modality_availability.text_valid,
        result.modality_availability.image_valid,
        result.persisted,
        elapsed_ms,
    )
    return result


@router.get(
    "/assessments/{assessment_id}",
    response_model=AuthenticityAssessmentResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve a persisted authenticity assessment",
    responses={
        401: {"description": "Missing or invalid API key when AUTH_API_KEY is configured."},
        404: {"description": "Assessment UUID not found."},
        503: {"description": "Persistence is disabled or database is not configured."},
    },
)
async def get_authenticity_assessment(
    assessment_id: uuid.UUID,
    response: Response,
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-ID"),
    _: None = Depends(verify_api_key),
    repository: Optional[AsyncAuthenticityRepository] = Depends(get_async_authenticity_repository),
):
    """Retrieve a previously persisted authenticity assessment by UUID."""
    req_id = _resolve_request_id(x_request_id)
    response.headers["X-Request-ID"] = req_id

    if repository is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authenticity persistence is disabled or database is not configured.",
        )
    record = await repository.get_assessment(assessment_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Assessment {assessment_id} not found.",
        )
    record.request_id = req_id
    return record
