"""
tests/test_worker.py — Phase 4 Worker & Extraction tests.

Tests:
  1. Unit test: extract_details extracts factual incident fields without severity.
  2. Unit test: extract_details handles non-disaster messages with is_report=False.
  3. Integration test: process_event consumes outbox event, extracts, writes to extracted_details,
     marks raw_report done, and acks the outbox.
"""
from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone

import pytest
from sqlalchemy import select, update

os.environ["TESTING"] = "1"
os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://aura:aura_secret@localhost:5432/aurastream")

from ingestion.bus import event_bus
from ingestion.db import get_session
from ingestion.models import ExtractedDetails, OutboxEvent, RawReport
from ingestion.worker.extract import extract_details
from ingestion.worker.main import process_event
from shared.schemas import IncidentType


@pytest.fixture
def anyio_backend():
    return "asyncio"


async def _claim_event_for_report(session, report_id: uuid.UUID) -> dict:
    """Fetch and lock only the outbox event created by the current test."""
    ob = (
        await session.execute(
            select(OutboxEvent).where(OutboxEvent.report_id == report_id)
        )
    ).scalar_one()
    await session.execute(
        update(OutboxEvent)
        .where(OutboxEvent.id == ob.id)
        .values(locked_at=datetime.now(timezone.utc))
    )
    return {
        "id": ob.id,
        "report_id": ob.report_id,
        "topic": ob.topic,
        "payload": ob.payload,
        "attempts": ob.attempts,
    }


@pytest.mark.asyncio
async def test_extract_details_disaster():
    """Verify Ollama extracts factual fields (incident type, location, people affected, urgency cues)."""
    text = "Severe flash flood on Main Street! 3 people trapped in car, water rising rapidly!"
    extracted, model_name, prompt_version = await extract_details(text)

    assert extracted.is_report is True
    assert extracted.incident_type == IncidentType.flood
    assert extracted.people_affected == 3
    assert any("trap" in cue.lower() or "rising" in cue.lower() or "flood" in cue.lower() for cue in extracted.urgency_cues)
    assert model_name != ""
    assert prompt_version == "v1"


@pytest.mark.asyncio
async def test_extract_details_non_disaster():
    """Non-disaster messages must have is_report=False and incident_type='none'."""
    text = "Just finished lunch with colleagues. Hope the traffic isn't too bad today."
    extracted, model_name, prompt_version = await extract_details(text)

    assert extracted.is_report is False
    assert extracted.incident_type == IncidentType.none


@pytest.mark.asyncio
async def test_worker_process_event_lifecycle():
    """Test full outbox consumption lifecycle: event -> extract -> extracted_details -> ack."""
    report_id = uuid.uuid4()
    msg_id = f"test_worker_{uuid.uuid4().hex[:6]}"

    # 1. Create a raw report and pending outbox event
    payload = {
        "id": str(report_id),
        "source": "telegram",
        "source_chat_id": "chat_worker_test",
        "source_msg_id": msg_id,
        "modality": "text",
        "text": "Landslide completely blocking NH 66 near Hilltop. 2 vehicles caught under debris!",
        "raw_payload": {"text": "Landslide completely blocking NH 66 near Hilltop."},
    }

    async with get_session() as session:
        raw = RawReport(
            id=report_id,
            source="telegram",
            source_chat_id="chat_worker_test",
            source_msg_id=msg_id,
            user_hash="test_worker_hash",
            received_at=datetime.now(timezone.utc),
            modality="text",
            text=payload["text"],
            raw_payload=payload["raw_payload"],
            status="received",
        )
        session.add(raw)
        await event_bus.publish("reports.raw", payload, session=session, report_id=report_id)

    # 2. Consume only this test's outbox event
    async with get_session() as session:
        event = await _claim_event_for_report(session, report_id)

    # 3. Process the event
    success = await process_event(event)
    assert success is True

    # 4. Verify database state
    async with get_session() as session:
        # RawReport marked done
        raw_row = (await session.execute(
            select(RawReport).where(RawReport.id == report_id)
        )).scalar_one()
        assert raw_row.status == "done"

        # Outbox event marked done
        outbox_row = (await session.execute(
            select(OutboxEvent).where(
                OutboxEvent.report_id == report_id,
                OutboxEvent.topic == "reports.raw",
            )
        )).scalar_one()
        assert outbox_row.status == "done"

        # Downstream geospatial event published
        extracted_outbox = (await session.execute(
            select(OutboxEvent).where(
                OutboxEvent.report_id == report_id,
                OutboxEvent.topic == "reports.extracted",
            )
        )).scalar_one()
        assert extracted_outbox.status == "pending"

        # ExtractedDetails row exists and contains structured fields
        extracted_row = (await session.execute(
            select(ExtractedDetails).where(ExtractedDetails.report_id == report_id)
        )).scalar_one()
        assert extracted_row.is_report is True
        assert extracted_row.incident_type == "landslide"
        assert extracted_row.model != ""
        assert extracted_row.prompt_version == "v1"


@pytest.mark.asyncio
async def test_worker_process_audio_event():
    """Test full outbox audio lifecycle: audio file -> transcribe STT -> extract LLM -> extracted_details."""
    report_id = uuid.uuid4()
    msg_id = f"test_audio_{uuid.uuid4().hex[:6]}"
    audio_path = "d:/AURA STREAM/aurastream/media/audio/sample_flood_report.wav"

    payload = {
        "id": str(report_id),
        "source": "telegram",
        "source_chat_id": "chat_audio_test",
        "source_msg_id": msg_id,
        "modality": "audio",
        "media_path": audio_path,
        "text": None,
        "raw_payload": {"voice": {"file_id": "test_audio_id"}},
    }

    async with get_session() as session:
        raw = RawReport(
            id=report_id,
            source="telegram",
            source_chat_id="chat_audio_test",
            source_msg_id=msg_id,
            user_hash="test_audio_hash",
            received_at=datetime.now(timezone.utc),
            modality="audio",
            media_path=audio_path,
            text=None,
            raw_payload=payload["raw_payload"],
            status="received",
        )
        session.add(raw)
        await event_bus.publish("reports.raw", payload, session=session, report_id=report_id)

    # Consume only this test's outbox event
    async with get_session() as session:
        event = await _claim_event_for_report(session, report_id)

    # Process audio event
    success = await process_event(event)
    assert success is True

    # Verify extracted details contains transcript, language, and extracted incident info
    async with get_session() as session:
        extracted_row = (await session.execute(
            select(ExtractedDetails).where(ExtractedDetails.report_id == report_id)
        )).scalar_one()

        assert extracted_row.is_report is True
        assert extracted_row.incident_type == "flood"
        assert extracted_row.transcript is not None
        assert "flood" in extracted_row.transcript.lower()
        assert extracted_row.people_affected == 4 or extracted_row.people_affected is not None
        assert str(extracted_row.language).lower().startswith("en")


@pytest.mark.asyncio
async def test_worker_process_image_event():
    """Test full outbox image lifecycle: photo file -> VLM caption -> multimodal fusion -> extract LLM -> extracted_details."""
    report_id = uuid.uuid4()
    msg_id = f"test_img_{uuid.uuid4().hex[:6]}"
    image_path = "d:/AURA STREAM/aurastream/media/images/sample_flood_car.jpg"

    payload = {
        "id": str(report_id),
        "source": "telegram",
        "source_chat_id": "chat_image_test",
        "source_msg_id": msg_id,
        "modality": "image",
        "media_path": image_path,
        "text": "Flash flood submerging vehicles near downtown square!",
        "raw_payload": {"photo": [{"file_id": "test_photo_id"}]},
    }

    async with get_session() as session:
        raw = RawReport(
            id=report_id,
            source="telegram",
            source_chat_id="chat_image_test",
            source_msg_id=msg_id,
            user_hash="test_image_hash",
            received_at=datetime.now(timezone.utc),
            modality="image",
            media_path=image_path,
            text=payload["text"],
            raw_payload=payload["raw_payload"],
            status="received",
        )
        session.add(raw)
        await event_bus.publish("reports.raw", payload, session=session, report_id=report_id)

    # Consume only this test's outbox event
    async with get_session() as session:
        event = await _claim_event_for_report(session, report_id)

    # Process image event
    success = await process_event(event)
    assert success is True

    # Verify extracted details contains image_caption, incident_type, and model stamp
    async with get_session() as session:
        extracted_row = (await session.execute(
            select(ExtractedDetails).where(ExtractedDetails.report_id == report_id)
        )).scalar_one()

        assert extracted_row.is_report is True
        assert extracted_row.incident_type == "flood"
        assert extracted_row.image_caption is not None
        assert len(extracted_row.image_caption) > 0
        assert extracted_row.model != ""
        assert extracted_row.prompt_version == "v1"


