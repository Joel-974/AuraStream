"""
tests/test_api.py — Phase 2 Ingest API tests.

Tests:
  1. GET /healthz returns 200 and db: connected.
  2. POST /v1/reports with valid payload saves to raw_reports, publishes outbox event, returns 202.
  3. POST /v1/reports with duplicate payload is idempotent: returns 202, duplicate=True, no extra outbox event.
  4. POST /v1/reports with invalid payloads returns 422 Unprocessable Entity.
"""
from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone
import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select

os.environ["TESTING"] = "1"
os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://aura:aura_secret@localhost:5432/aurastream")

from ingestion.api.main import app
from ingestion.db import get_session
from ingestion.models import OutboxEvent as OutboxModel, RawReport as RawReportModel


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.asyncio
async def test_healthz():
    """GET /healthz should verify DB connectivity and return 200."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/healthz")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["db"] == "connected"


@pytest.mark.asyncio
async def test_ingest_valid_report():
    """POST /v1/reports with valid payload should store raw report and create outbox event."""
    unique_msg_id = f"msg_{uuid.uuid4().hex[:8]}"
    payload = {
        "source": "telegram",
        "source_chat_id": "chat_12345",
        "source_msg_id": unique_msg_id,
        "user_hash": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "modality": "text",
        "text": "Flood water entering houses on 5th avenue! Need rescue.",
        "lat": 12.9716,
        "lon": 77.5946,
        "raw_payload": {
            "message_id": unique_msg_id,
            "text": "Flood water entering houses on 5th avenue! Need rescue.",
            "from": {"id": 987654321, "first_name": "TestUser"},
        },
    }

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/v1/reports", json=payload)
        assert response.status_code == 202
        data = response.json()
        assert data["status"] == "accepted"
        assert data["duplicate"] is False
        report_id = uuid.UUID(data["report_id"])

    # Verify database persistence
    async with get_session() as session:
        # Check raw_reports table
        raw_res = await session.execute(
            select(RawReportModel).where(RawReportModel.id == report_id)
        )
        report = raw_res.scalar_one()
        assert report.source == "telegram"
        assert report.source_chat_id == "chat_12345"
        assert report.source_msg_id == unique_msg_id
        assert report.text == "Flood water entering houses on 5th avenue! Need rescue."
        assert report.status == "received"

        # Check events_outbox table
        outbox_res = await session.execute(
            select(OutboxModel).where(OutboxModel.report_id == report_id)
        )
        outbox = outbox_res.scalar_one()
        assert outbox.topic == "reports.raw"
        assert outbox.status == "pending"
        assert outbox.payload["text"] == report.text


@pytest.mark.asyncio
async def test_ingest_duplicate_report_idempotency():
    """Posting the exact same message twice must be idempotent (no duplicate rows, no extra outbox)."""
    unique_msg_id = f"msg_dup_{uuid.uuid4().hex[:8]}"
    payload = {
        "source": "telegram",
        "source_chat_id": "chat_999",
        "source_msg_id": unique_msg_id,
        "user_hash": "user_hash_12345",
        "modality": "location",
        "lat": 13.0827,
        "lon": 80.2707,
        "raw_payload": {"location": {"latitude": 13.0827, "longitude": 80.2707}},
    }

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # First submission
        res1 = await client.post("/v1/reports", json=payload)
        assert res1.status_code == 202
        data1 = res1.json()
        assert data1["status"] == "accepted"
        assert data1["duplicate"] is False
        report_id1 = data1["report_id"]

        # Duplicate submission
        res2 = await client.post("/v1/reports", json=payload)
        assert res2.status_code == 202
        data2 = res2.json()
        assert data2["status"] == "duplicate"
        assert data2["duplicate"] is True
        assert data2["report_id"] == report_id1

    # Verify only ONE outbox event exists for this report
    async with get_session() as session:
        outbox_res = await session.execute(
            select(OutboxModel).where(OutboxModel.report_id == uuid.UUID(report_id1))
        )
        events = outbox_res.scalars().all()
        assert len(events) == 1


@pytest.mark.asyncio
async def test_ingest_invalid_payloads():
    """Invalid payloads should be rejected with 422 Unprocessable Entity."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Missing required field 'user_hash'
        bad_payload_1 = {
            "source": "telegram",
            "source_chat_id": "chat_1",
            "source_msg_id": "msg_1",
            "modality": "text",
            "raw_payload": {},
        }
        res1 = await client.post("/v1/reports", json=bad_payload_1)
        assert res1.status_code == 422

        # 2. Invalid modality
        bad_payload_2 = {
            "source": "telegram",
            "source_chat_id": "chat_1",
            "source_msg_id": "msg_2",
            "user_hash": "some_hash",
            "modality": "telepathy",  # not in text/image/audio/location
            "raw_payload": {},
        }
        res2 = await client.post("/v1/reports", json=bad_payload_2)
        assert res2.status_code == 422

        # 3. Missing raw_payload (violates rule: Never lose a raw message)
        bad_payload_3 = {
            "source": "telegram",
            "source_chat_id": "chat_1",
            "source_msg_id": "msg_3",
            "user_hash": "some_hash",
            "modality": "text",
        }
        res3 = await client.post("/v1/reports", json=bad_payload_3)
        assert res3.status_code == 422


@pytest.mark.asyncio
async def test_ingest_rate_limiting():
    """Verify rate limiter blocks client when exceeding max requests in sliding window."""
    from ingestion.api.rate_limiter import rate_limiter
    rate_limiter.reset()

    user_hash = "rate_limit_test_user_hash"
    transport = ASGITransport(app=app)

    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # Send up to the limit
        for i in range(rate_limiter.max_requests):
            payload = {
                "source": "telegram",
                "source_chat_id": "rate_chat",
                "source_msg_id": f"msg_rl_{i}_{uuid.uuid4().hex[:6]}",
                "user_hash": user_hash,
                "modality": "text",
                "text": f"Emergency report #{i}",
                "raw_payload": {"test": True},
            }
            resp = await client.post("/v1/reports", json=payload)
            assert resp.status_code == 202

        # (max_requests + 1)-th request should be rate-limited (HTTP 429)
        overflow_payload = {
            "source": "telegram",
            "source_chat_id": "rate_chat",
            "source_msg_id": f"msg_overflow_{uuid.uuid4().hex[:6]}",
            "user_hash": user_hash,
            "modality": "text",
            "text": "Overflow report beyond limit",
            "raw_payload": {"test": True},
        }
        resp = await client.post("/v1/reports", json=overflow_payload)
        assert resp.status_code == 429
        assert "Rate limit exceeded" in resp.json()["detail"]

    rate_limiter.reset()
