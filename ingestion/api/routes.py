"""
ingestion/api/routes.py — FastAPI routes for report ingestion.

Endpoints:
  GET  /healthz     — Liveness & DB connectivity check.
  POST /v1/reports  — Ingest raw reports with idempotency and atomic outbox write.
"""
from __future__ import annotations

import logging
import uuid
from typing import Any

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel
from sqlalchemy import select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from ingestion.api.rate_limiter import check_rate_limit
from ingestion.bus import KafkaEventBus, event_bus
from ingestion.db import get_session
from ingestion.models import RawReport as RawReportModel
from shared.schemas import RawReport

logger = logging.getLogger("aurastream.api")
router = APIRouter()


class ReportResponse(BaseModel):
    status: str
    report_id: uuid.UUID
    duplicate: bool = False


class HealthResponse(BaseModel):
    status: str
    db: str


async def persist_raw_report(report: RawReport, session: AsyncSession) -> ReportResponse:
    """
    Persist a RawReport idempotently and atomically publish an outbox event
    in the same database transaction.
    """
    stmt = (
        pg_insert(RawReportModel)
        .values(
            id=report.id,
            source=report.source,
            source_chat_id=report.source_chat_id,
            source_msg_id=report.source_msg_id,
            user_hash=report.user_hash,
            received_at=report.received_at,
            modality=report.modality.value,
            text=report.text,
            media_path=report.media_path,
            lat=report.lat,
            lon=report.lon,
            lang=report.lang,
            author_hash=report.author_hash,
            source_url=report.source_url,
            event_time=report.event_time,
            channel_meta=report.channel_meta,
            raw_payload=report.raw_payload,
            status=report.status.value,
        )
        .on_conflict_do_nothing(
            index_elements=["source", "source_chat_id", "source_msg_id"]
        )
        .returning(RawReportModel.id)
    )
    res = await session.execute(stmt)
    inserted_id = res.scalar_one_or_none()

    if inserted_id is not None:
        if isinstance(event_bus, KafkaEventBus):
            # Commit raw_reports row before publishing to Kafka so workers observe it immediately
            await session.commit()
        await event_bus.publish(
            topic="reports.raw",
            payload=report.model_dump(mode="json"),
            session=session,
            report_id=inserted_id,
        )
        logger.info(
            f"Ingested new report {inserted_id} from {report.source} "
            f"(chat={report.source_chat_id}, msg={report.source_msg_id})"
        )
        return ReportResponse(
            status="accepted",
            report_id=inserted_id,
            duplicate=False,
        )

    existing_res = await session.execute(
        select(RawReportModel.id).where(
            RawReportModel.source == report.source,
            RawReportModel.source_chat_id == report.source_chat_id,
            RawReportModel.source_msg_id == report.source_msg_id,
        )
    )
    existing_id = existing_res.scalar_one_or_none() or report.id

    logger.warning(
        f"Duplicate report detected: {report.source} "
        f"(chat={report.source_chat_id}, msg={report.source_msg_id}) -> existing_id={existing_id}"
    )
    return ReportResponse(
        status="duplicate",
        report_id=existing_id,
        duplicate=True,
    )


@router.get("/healthz", response_model=HealthResponse)
async def healthz() -> HealthResponse:
    """Health check: verifies DB connectivity with SELECT 1."""
    try:
        async with get_session() as session:
            await session.execute(text("SELECT 1"))
        return HealthResponse(status="ok", db="connected")
    except Exception as exc:
        logger.error(f"Health check failed: {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"status": "degraded", "db": "disconnected", "error": str(exc)},
        )


@router.post(
    "/v1/reports",
    response_model=ReportResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def ingest_report(report: RawReport, request: Request) -> ReportResponse:
    """
    Ingest a raw report.
    - Rate limits by sender user_hash and client IP.
    - Validates payload structure (Pydantic v2).
    - Inserts raw report with ON CONFLICT (source, source_chat_id, source_msg_id) DO NOTHING.
    - If new: atomically writes outbox event to topic 'reports.raw' and returns 202.
    - If duplicate: returns 202 with duplicate=True without creating duplicate outbox events.
    - Fast and dumb: NO AI calls in the ingestion API.
    """
    check_rate_limit(request, user_hash=report.user_hash)

    async with get_session() as session:
        return await persist_raw_report(report, session)
