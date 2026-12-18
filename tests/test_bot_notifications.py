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


@pytest.mark.asyncio
async def test_location_then_text_attaches_gps_and_respects_ttl():
    """Location pin is saved in pending_locations and attached to the next text report unless expired."""
    bot_main.pending_locations.clear()
    bot_main.pending_location_payloads.clear()
    chat_id = 555777999

    # 1. User sends a location pin -> saved without calling API
    loc_msg = MagicMock()
    loc_msg.chat = MagicMock(id=chat_id)
    loc_msg.message_id = 101
    loc_msg.location = MagicMock(latitude=9.9312, longitude=76.2673)
    loc_msg.model_dump.return_value = {
        "message_id": 101,
        "from": {"id": chat_id},
        "chat": {"id": chat_id, "type": "private"},
        "location": {"latitude": 9.9312, "longitude": 76.2673},
    }
    loc_msg.reply = AsyncMock()

    await bot_main.handle_location_message(loc_msg)
    assert chat_id in bot_main.pending_locations
    lat, lon, _ = bot_main.pending_locations[chat_id]
    assert lat == pytest.approx(9.9312)
    assert lon == pytest.approx(76.2673)
    loc_msg.reply.assert_awaited_once()
    assert "Location saved" in loc_msg.reply.call_args.args[0]

    # 2. User sends a follow-up text report -> attaches saved GPS & clears store
    text_msg = MagicMock()
    text_msg.chat = MagicMock(id=chat_id)
    text_msg.message_id = 102
    text_msg.voice = None
    text_msg.audio = None
    text_msg.photo = None
    text_msg.location = None
    text_msg.model_dump.return_value = {
        "message_id": 102,
        "from": {"id": chat_id},
        "chat": {"id": chat_id, "type": "private"},
        "text": "Severe road flooding near Ernakulam South",
    }
    text_msg.reply = AsyncMock()

    rep_id = str(uuid.uuid4())
    mock_resp = MagicMock(status_code=202)
    mock_resp.json.return_value = {"report_id": rep_id, "duplicate": False}
    mock_post = AsyncMock(return_value=mock_resp)

    mock_client = MagicMock()
    mock_client.post = mock_post
    mock_client_cm = AsyncMock()
    mock_client_cm.__aenter__.return_value = mock_client

    with patch.object(bot_main.httpx, "AsyncClient", return_value=mock_client_cm):
        await bot_main.forward_to_api(text_msg, bot=None)

    assert chat_id not in bot_main.pending_locations
    posted_json = mock_post.call_args.kwargs["json"]
    assert posted_json["lat"] == pytest.approx(9.9312)
    assert posted_json["lon"] == pytest.approx(76.2673)
    assert posted_json["text"] == "Severe road flooding near Ernakulam South"
    assert f"✅ Report #{rep_id[:8]} received with your GPS location." in text_msg.reply.call_args.args[0]

    # 3. Expired location (> 5 min old) is NOT attached
    bot_main.pending_locations[chat_id] = (10.5, 76.2, 0.0)
    text_msg2 = MagicMock()
    text_msg2.chat = MagicMock(id=chat_id)
    text_msg2.message_id = 103
    text_msg2.voice = None
    text_msg2.audio = None
    text_msg2.photo = None
    text_msg2.location = None
    text_msg2.model_dump.return_value = {
        "message_id": 103,
        "from": {"id": chat_id},
        "chat": {"id": chat_id, "type": "private"},
        "text": "Power line down",
    }
    text_msg2.reply = AsyncMock()
    mock_post.reset_mock()

    with patch.object(bot_main.httpx, "AsyncClient", return_value=mock_client_cm):
        await bot_main.forward_to_api(text_msg2, bot=None)

    posted_json2 = mock_post.call_args.kwargs["json"]
    assert posted_json2["lat"] is None
    assert posted_json2["lon"] is None
    assert "with your GPS location" not in text_msg2.reply.call_args.args[0]
