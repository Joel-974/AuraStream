"""
tests/test_bot_notifications.py — Tests for Telegram citizen follow-up notifications.
"""
from __future__ import annotations

import os
import uuid
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

os.environ["TESTING"] = "1"
os.environ.setdefault(
    "DATABASE_URL",
    "postgresql+asyncpg://aura:aura_secret@localhost:5432/aurastream",
)

from ingestion.bot import main as bot_main
from ingestion.models import RawReport


@pytest.mark.asyncio
async def test_handle_routed_event_sends_telegram_followup_and_resilient_on_error():
    """Telegram-sourced routed events send authority + ETA reply and never crash on send failure."""
    event_id = uuid.uuid4()
    report_id = uuid.uuid4()
    incident_id = uuid.uuid4()

    raw_tg = RawReport(
        id=report_id,
        source="telegram",
        source_chat_id="123456789",
        source_msg_id="42",
        user_hash="abc",
        modality="text",
        text="Flooding in Kollam",
        raw_payload={},
        status="done",
    )

    res_report = MagicMock()
    res_report.scalar_one_or_none.return_value = raw_tg
    res_auth = MagicMock()
    res_auth.scalar_one_or_none.return_value = "State_Disaster_Response_Force"

    mock_session = AsyncMock()
    mock_session.execute.side_effect = [res_report, res_auth]

    @asynccontextmanager
    async def fake_session():
        yield mock_session

    mock_bot = MagicMock()
    mock_bot.send_message = AsyncMock()
    mock_bus = MagicMock()
    mock_bus.ack = AsyncMock()

    event = {
        "id": event_id,
        "report_id": report_id,
        "topic": "incidents.routed",
        "payload": {
            "is_new_incident": True,
            "incident": {
                "id": str(incident_id),
                "incident_type": "flood",
                "district": "Kollam",
                "status": "dispatched",
            },
            "routes": [
                {
                    "resource_name": "Kerala Fire & Rescue Kollam",
                    "eta_seconds": 420.0,
                }
            ],
        },
        "attempts": 0,
    }

    with (
        patch.object(bot_main, "get_session", side_effect=fake_session),
        patch.object(bot_main, "event_bus", mock_bus),
    ):
        await bot_main.handle_routed_event(event, mock_bot)

    mock_bot.send_message.assert_awaited_once()
    send_kwargs = mock_bot.send_message.call_args.kwargs
    assert send_kwargs["chat_id"] == 123456789
    assert send_kwargs["reply_to_message_id"] == 42
    assert "Flood" in send_kwargs["text"]
    assert "Kollam" in send_kwargs["text"]
    assert "State Disaster Response Force" in send_kwargs["text"]
    assert "Kerala Fire & Rescue Kollam" in send_kwargs["text"]
    assert "Recommended Station" in send_kwargs["text"]
    assert "7 min road ETA" in send_kwargs["text"]
    mock_bus.ack.assert_awaited_once()

    # Telegram API error must not propagate
    mock_session.execute.side_effect = [res_report, res_auth]
    mock_bot.send_message = AsyncMock(side_effect=RuntimeError("Telegram 403 Forbidden"))
    mock_bus.ack.reset_mock()

    with (
        patch.object(bot_main, "get_session", side_effect=fake_session),
        patch.object(bot_main, "event_bus", mock_bus),
    ):
        await bot_main.handle_routed_event(event, mock_bot)

    mock_bus.ack.assert_awaited_once()


@pytest.mark.asyncio
async def test_handle_routed_event_resolved_and_non_telegram_skipped():
    """Resolved incidents notify Telegram reporters once per chat; non-Telegram reports are skipped."""
    event_id = uuid.uuid4()
    incident_id = uuid.uuid4()
    report_id = uuid.uuid4()

    raw_tg = RawReport(
        id=report_id,
        source="telegram",
        source_chat_id="987654321",
        source_msg_id="77",
        user_hash="xyz",
        modality="text",
        text="Landslide in Meppadi",
        raw_payload={},
        status="done",
    )

    res_tg_list = MagicMock()
    res_tg_list.scalars.return_value.all.return_value = [raw_tg]

    mock_session = AsyncMock()
    mock_session.execute.side_effect = [res_tg_list]

    @asynccontextmanager
    async def fake_session():
        yield mock_session

    mock_bot = MagicMock()
    mock_bot.send_message = AsyncMock()
    mock_bus = MagicMock()
    mock_bus.ack = AsyncMock()

    resolved_event = {
        "id": event_id,
        "report_id": report_id,
        "topic": "incidents.routed",
        "payload": {
            "event_type": "incident_resolved",
            "incident": {
                "id": str(incident_id),
                "incident_type": "landslide",
                "district": "Wayanad",
                "status": "resolved",
            },
            "routes": [],
        },
        "attempts": 0,
    }

    with (
        patch.object(bot_main, "get_session", side_effect=fake_session),
        patch.object(bot_main, "event_bus", mock_bus),
    ):
        await bot_main.handle_routed_event(resolved_event, mock_bot)

    mock_bot.send_message.assert_awaited_once()
    assert "RESOLVED" in mock_bot.send_message.call_args.kwargs["text"]
    mock_bus.ack.assert_awaited_once()

    # Non-Telegram report -> skipped without sending message
    raw_x = RawReport(
        id=uuid.uuid4(),
        source="x",
        source_chat_id="x_stream",
        source_msg_id="x_1",
        user_hash="x_hash",
        modality="text",
        text="Flood",
        raw_payload={},
        status="done",
    )
    res_x = MagicMock()
    res_x.scalar_one_or_none.return_value = raw_x
    mock_session.execute.side_effect = [res_x]
    mock_bot.send_message.reset_mock()
    mock_bus.ack.reset_mock()

    non_tg_event = {
        "id": uuid.uuid4(),
        "report_id": raw_x.id,
        "topic": "incidents.routed",
        "payload": {
            "incident": {"id": str(incident_id), "incident_type": "flood", "district": "Aluva", "status": "dispatched"},
            "routes": [],
        },
        "attempts": 0,
    }

    with (
        patch.object(bot_main, "get_session", side_effect=fake_session),
        patch.object(bot_main, "event_bus", mock_bus),
    ):
        await bot_main.handle_routed_event(non_tg_event, mock_bot)

    mock_bot.send_message.assert_not_awaited()
    mock_bus.ack.assert_awaited_once()
