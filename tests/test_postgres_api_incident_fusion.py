"""Live PostgreSQL API integration test (explicit opt-in via AURASTREAM_TEST_DATABASE_URL)."""
from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import delete, select

from classification.ingestion_adapter import get_async_decision_repository, router
from database.async_repository import AsyncDecisionRepository
from database.session import get_session_factory, reset_db_state
from ingestion.models import DecisionRecord, Incident, RawReport


@pytest.mark.skipif(
    not os.getenv("AURASTREAM_TEST_DATABASE_URL"),
    reason="Set AURASTREAM_TEST_DATABASE_URL to run live PostgreSQL API integration test.",
)
@pytest.mark.asyncio
async def test_postgres_api_assigns_report_to_incident(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", os.environ["AURASTREAM_TEST_DATABASE_URL"])
    await reset_db_state()
    session_factory = get_session_factory()
    assert session_factory is not None

    report_uuid = uuid.uuid4()
    msg_id = f"api-test-{uuid.uuid4().hex}"
    unique_text = f"Unique emergency incident {uuid.uuid4().hex}: severe flooding damaged bridge."

    async with session_factory() as session:
        session.add(
            RawReport(
                id=report_uuid,
                source="test",
                source_chat_id="test",
                source_msg_id=msg_id,
                user_hash="u" * 64,
                received_at=datetime.now(timezone.utc),
                modality="text",
                text=unique_text,
                lat=9.9312,
                lon=76.2673,
                raw_payload={},
                status="received",
            )
        )
        await session.commit()

    app = FastAPI()
    app.include_router(router)

    async def provide_repository():
        async with session_factory() as session:
            yield AsyncDecisionRepository(session)
            await session.commit()

    app.dependency_overrides[get_async_decision_repository] = provide_repository

    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/classify-report",
                json={
                    "report_id": str(report_uuid),
                    "text": unique_text,
                    "modalities_available": ["text"],
                    "location": {"latitude": 9.9312, "longitude": 76.2673},
                },
            )
        assert response.status_code == 200, response.text

        async with session_factory() as session:
            saved = (
                await session.execute(select(RawReport).where(RawReport.id == report_uuid))
            ).scalar_one_or_none()
            assert saved is not None
            assert saved.incident_id is not None
            incident = await session.get(Incident, saved.incident_id)
            assert incident is not None
    finally:
        async with session_factory() as session:
            saved = (
                await session.execute(select(RawReport).where(RawReport.id == report_uuid))
            ).scalar_one_or_none()
            inc_id = saved.incident_id if saved else None
            await session.execute(delete(DecisionRecord).where(DecisionRecord.incident_id == inc_id))
            await session.execute(delete(RawReport).where(RawReport.id == report_uuid))
            if inc_id is not None:
                await session.execute(delete(Incident).where(Incident.id == inc_id))
            await session.commit()
        await reset_db_state()
