"""
ingestion/bot/main.py — Telegram bot entrypoint using aiogram 3.

Features:
  - Long-polling only (NOT webhooks/websockets).
  - /start command with custom reply keyboard offering a "Share Location" button.
  - Handlers for text messages and location pins.
  - Forwards reports to Ingestion API (POST /v1/reports) via httpx.
  - Responds "Report #<short id> received".
  - Crash-safe: catches all exceptions, logs them, and notifies user without crashing.
  - Fast and dumb: zero AI processing in the bot handler.
"""
from __future__ import annotations

import asyncio
import logging
import os
import sys
import time
import uuid
from typing import Any

from dotenv import load_dotenv

# Load environment configuration
load_dotenv()

from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command, CommandStart
from aiogram.types import (
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    KeyboardButton,
    Message,
    ReplyKeyboardMarkup,
)
import httpx
from sqlalchemy import select

from ingestion.adapters.telegram import TelegramAdapter
from ingestion.bus import KafkaEventBus, event_bus
from ingestion.db import close_engine, get_session
from ingestion.logging import setup_structured_logging
from ingestion.models import ClassificationResultRecord, DecisionRecord, RawReport

setup_structured_logging(service_name="telegram-bot")
logger = logging.getLogger("aurastream.bot")

BOT_TOKEN = os.environ.get("BOT_TOKEN", "").strip()
API_BASE_URL = os.environ.get("INGEST_API_URL", "http://127.0.0.1:8000").rstrip("/")

adapter = TelegramAdapter()

PENDING_LOCATION_TTL_SECS = 300.0
pending_locations: dict[int, tuple[float, float, float]] = {}
pending_location_payloads: dict[int, dict[str, Any]] = {}


def pop_pending_location(chat_id: int) -> tuple[float, float] | None:
    """Return and remove a non-expired (lat, lon) saved for `chat_id`, or None."""
    entry = pending_locations.pop(chat_id, None)
    pending_location_payloads.pop(chat_id, None)
    if entry is None:
        return None
    lat, lon, saved_at = entry
    if (time.time() - saved_at) > PENDING_LOCATION_TTL_SECS:
        return None
    return lat, lon


def get_send_pin_keyboard() -> InlineKeyboardMarkup:
    """Quick inline button allowing a user to submit a bare pin without a description."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text="📌 Send Pin Only", callback_data="send_pin_only")]
        ]
    )


def get_emergency_keyboard() -> ReplyKeyboardMarkup:
    """Creates a custom reply keyboard with an emergency location button."""
    return ReplyKeyboardMarkup(
        keyboard=[
            [KeyboardButton(text="📍 Share Location", request_location=True)]
        ],
        resize_keyboard=True,
        one_time_keyboard=False,
    )


MEDIA_AUDIO_DIR = os.environ.get("MEDIA_AUDIO_DIR", "d:\\AURA STREAM\\aurastream\\media\\audio")
MEDIA_IMAGES_DIR = os.environ.get("MEDIA_IMAGES_DIR", "d:\\AURA STREAM\\aurastream\\media\\images")
os.makedirs(MEDIA_AUDIO_DIR, exist_ok=True)
os.makedirs(MEDIA_IMAGES_DIR, exist_ok=True)


async def forward_to_api(message: Message, bot: Bot | None = None) -> None:
    """
    Transforms the Telegram message into a RawReport via TelegramAdapter
    and forwards it to the Ingest API. If the message contains audio or photos, downloads them.
    Catches all errors to ensure crash resilience.
    """
    try:
        saved_media_path = None

        # 1. Check for voice or audio attachments
        if (message.voice or message.audio) and bot:
            media_obj = message.voice or message.audio
            ext = ".ogg" if message.voice else ".mp3"
            if hasattr(media_obj, "file_name") and media_obj.file_name:
                _, explicit_ext = os.path.splitext(media_obj.file_name)
                if explicit_ext:
                    ext = explicit_ext

            local_filename = f"{message.chat.id}_{message.message_id}_{media_obj.file_unique_id}{ext}"
            saved_media_path = os.path.join(MEDIA_AUDIO_DIR, local_filename)

            logger.info(f"Downloading Telegram audio file {media_obj.file_id} to {saved_media_path}...")
            file = await bot.get_file(media_obj.file_id)
            if file.file_path:
                await bot.download_file(file.file_path, destination=saved_media_path)
                logger.info(f"Saved audio file to {saved_media_path}")

        # 2. Check for photo attachments (select best/highest resolution photo size)
        elif message.photo and bot:
            best_photo = message.photo[-1]
            local_filename = f"{message.chat.id}_{message.message_id}_{best_photo.file_unique_id}.jpg"
            saved_media_path = os.path.join(MEDIA_IMAGES_DIR, local_filename)

            logger.info(f"Downloading Telegram photo {best_photo.file_id} to {saved_media_path}...")
            file = await bot.get_file(best_photo.file_id)
            if file.file_path:
                await bot.download_file(file.file_path, destination=saved_media_path)
                logger.info(f"Saved photo to {saved_media_path}")

        # Convert Telegram message model to raw dictionary
        payload = message.model_dump(mode="json")
        raw_report = adapter.to_raw_report({"message": payload})

        # Set the local absolute media path if downloaded
        if saved_media_path:
            raw_report.media_path = saved_media_path

        # Attach saved GPS coordinates if user previously shared a location pin
        attached_gps = False
        if not message.location and getattr(message, "chat", None) is not None:
            saved_coords = pop_pending_location(int(message.chat.id))
            if saved_coords is not None:
                raw_report.lat, raw_report.lon = saved_coords
                attached_gps = True

        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(
                f"{API_BASE_URL}/v1/reports",
                json=raw_report.model_dump(mode="json"),
            )

        if resp.status_code == 202:
            data = resp.json()
            report_id = data.get("report_id", "")
            short_id = str(report_id)[:8]
            is_dup = data.get("duplicate", False)

            if is_dup:
                await message.reply(
                    f"ℹ️ Report #{short_id} already received (duplicate logged)."
                )
            else:
                extra_note = ""
                if message.voice or message.audio:
                    extra_note = " (Audio recorded & queued for transcription)"
                elif message.photo:
                    extra_note = " (Photo captured & queued for vision analysis)"
                if attached_gps:
                    await message.reply(
                        f"✅ Report #{short_id} received with your GPS location.{extra_note}"
                    )
                else:
                    await message.reply(
                        f"✅ Report #{short_id} received.{extra_note}"
                    )
            logger.info(
                f"Successfully forwarded message {message.message_id} -> Report #{short_id}"
            )
        else:
            logger.error(f"Ingestion API error ({resp.status_code}): {resp.text}")
            await message.reply(
                "⚠️ Report could not be recorded at this moment. Please try again shortly."
            )
    except Exception as exc:
        # Hard rule: Must NEVER crash on handler exceptions
        logger.exception(f"Unhandled exception in message handler: {exc}")
        try:
            await message.reply(
                "⚠️ An error occurred while processing your report. Please try again."
            )
        except Exception:
            pass


async def handle_location_message(message: Message) -> None:
    """Save the user's GPS pin for up to 5 minutes so the next description attaches it."""
    try:
        if not message.location or not getattr(message, "chat", None):
            return
        chat_id = int(message.chat.id)
        pending_locations[chat_id] = (
            float(message.location.latitude),
            float(message.location.longitude),
            time.time(),
        )
        pending_location_payloads[chat_id] = message.model_dump(mode="json")
        await message.reply(
            "📍 Location saved. Now send a short message, voice note, or photo describing "
            "the emergency (this location will be attached automatically for the next 5 minutes).\n\n"
            "Or tap **📌 Send Pin Only** (or send /send_pin) to submit just the GPS pin.",
            reply_markup=get_send_pin_keyboard(),
            parse_mode="Markdown",
        )
    except Exception as exc:
        logger.exception("Unhandled exception saving location: %s", exc)


async def submit_pending_pin(chat_id: int, reply_target: Message) -> None:
    """Submit a previously saved bare GPS pin if the user chooses not to add a description."""
    try:
        saved_payload = pending_location_payloads.pop(chat_id, None)
        saved_coords = pop_pending_location(chat_id)
        if saved_coords is None or saved_payload is None:
            await reply_target.reply(
                "ℹ️ No saved location found (locations expire after 5 minutes). "
                "Tap 📍 Share Location to send a new pin."
            )
            return

        raw_report = adapter.to_raw_report({"message": saved_payload})
        raw_report.lat, raw_report.lon = saved_coords

        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(
                f"{API_BASE_URL}/v1/reports",
                json=raw_report.model_dump(mode="json"),
            )

        if resp.status_code == 202:
            data = resp.json()
            short_id = str(data.get("report_id", ""))[:8]
            if data.get("duplicate", False):
                await reply_target.reply(
                    f"ℹ️ Report #{short_id} already received (duplicate logged)."
                )
            else:
                await reply_target.reply(
                    f"✅ Report #{short_id} received with your GPS location."
                )
        else:
            logger.error("Ingestion API error submitting bare pin (%s): %s", resp.status_code, resp.text)
            await reply_target.reply(
                "⚠️ Report could not be recorded at this moment. Please try again shortly."
            )
    except Exception as exc:
        logger.exception("Unhandled exception submitting pending pin: %s", exc)


def format_routed_notification(
    incident: dict[str, Any],
    routes: list[dict[str, Any]],
    authority: str | None,
    report_id: uuid.UUID,
) -> str:
    """Format a concise citizen update confirming dispatch & nearest responder ETA."""
    short_id = str(report_id)[:8]
    inc_type = str(incident.get("incident_type") or "incident").replace("_", " ").title()
    district = str(incident.get("district") or "Kerala")
    auth_label = (
        str(authority).replace("_", " ")
        if authority
        else "Emergency Operations Center"
    )

    lines = [
        f"🚨 Update on Report #{short_id}:",
        f"• Incident: {inc_type} ({district})",
        f"• Routed Authority: {auth_label}",
    ]
    if routes:
        nearest = min(routes, key=lambda r: float(r.get("eta_seconds") or 0))
        eta_mins = max(1, round(float(nearest.get("eta_seconds") or 0) / 60))
        responder = str(nearest.get("resource_name") or "Nearest response station")
        lines.append(
            f"• Recommended Station: {responder} (est. ~{eta_mins} min road ETA)"
        )
    else:
        lines.append("• Recommended Station: Route calculation in progress")

    return "\n".join(lines)


def format_resolved_notification(incident: dict[str, Any]) -> str:
    """Format a concise citizen update confirming incident resolution."""
    inc_type = str(incident.get("incident_type") or "incident").replace("_", " ").title()
    district = str(incident.get("district") or "Kerala")
    return (
        f"✅ Update on your {inc_type} report ({district}):\n"
        "This incident has been marked RESOLVED by emergency authorities. Stay safe!"
    )


async def _send_telegram_safe(
    bot: Bot,
    *,
    chat_id_raw: str,
    msg_id_raw: str | None,
    text: str,
) -> None:
    """Send a Telegram update safely without crashing the consumer on invalid/unreachable chats."""
    try:
        chat_id = int(str(chat_id_raw).strip())
    except (TypeError, ValueError):
        logger.debug("Skipping non-numeric Telegram chat_id=%r", chat_id_raw)
        return

    reply_to: int | None = None
    if msg_id_raw and str(msg_id_raw).strip().isdigit():
        reply_to = int(str(msg_id_raw).strip())

    try:
        await bot.send_message(
            chat_id=chat_id,
            text=text,
            reply_to_message_id=reply_to,
        )
    except Exception as exc:
        if reply_to is not None:
            try:
                await bot.send_message(chat_id=chat_id, text=text)
                return
            except Exception as inner_exc:
                logger.warning("Failed to send Telegram follow-up to chat %s: %s", chat_id, inner_exc)
                return
        logger.warning("Failed to send Telegram follow-up to chat %s: %s", chat_id, exc)


async def handle_routed_event(event: dict[str, Any], bot: Bot) -> None:
    """
    Process a single 'incidents.routed' event:
    - Looks up linked Telegram RawReport(s) and assigned authority.
    - Sends a citizen update back via Telegram (dispatched or resolved).
    - Always acks the event cleanly so Telegram API errors never stall the consumer.
    """
    event_id = uuid.UUID(str(event["id"]))
    payload = event.get("payload") or {}
    incident = payload.get("incident") or {}
    routes = payload.get("routes") or []
    is_resolved_event = (
        payload.get("event_type") == "incident_resolved"
        or incident.get("status") == "resolved"
    )

    try:
        if is_resolved_event:
            inc_id_raw = incident.get("id")
            if inc_id_raw:
                inc_uuid = uuid.UUID(str(inc_id_raw))
                async with get_session() as session:
                    tg_reports = (
                        await session.execute(
                            select(RawReport)
                            .where(
                                RawReport.incident_id == inc_uuid,
                                RawReport.source == "telegram",
                            )
                            .order_by(RawReport.received_at.desc())
                        )
                    ).scalars().all()

                seen_chats: set[str] = set()
                text = format_resolved_notification(incident)
                for rep in tg_reports:
                    if rep.source_chat_id in seen_chats:
                        continue
                    seen_chats.add(rep.source_chat_id)
                    await _send_telegram_safe(
                        bot,
                        chat_id_raw=rep.source_chat_id,
                        msg_id_raw=rep.source_msg_id,
                        text=text,
                    )
        else:
            report_id_raw = event.get("report_id")
            if report_id_raw:
                rep_uuid = uuid.UUID(str(report_id_raw))
                async with get_session() as session:
                    raw_report = (
                        await session.execute(
                            select(RawReport).where(RawReport.id == rep_uuid)
                        )
                    ).scalar_one_or_none()

                    authority: str | None = None
                    if raw_report is not None and raw_report.source == "telegram":
                        authority = (
                            await session.execute(
                                select(DecisionRecord.assigned_authority)
                                .join(
                                    ClassificationResultRecord,
                                    DecisionRecord.classification_id == ClassificationResultRecord.id,
                                )
                                .where(ClassificationResultRecord.report_id == rep_uuid)
                                .order_by(DecisionRecord.created_at.desc())
                                .limit(1)
                            )
                        ).scalar_one_or_none()
                        if authority is None and incident.get("id"):
                            authority = (
                                await session.execute(
                                    select(DecisionRecord.assigned_authority)
                                    .where(DecisionRecord.incident_id == uuid.UUID(str(incident["id"])))
                                    .order_by(DecisionRecord.created_at.desc())
                                    .limit(1)
                                )
                            ).scalar_one_or_none()

                if raw_report is not None and raw_report.source == "telegram":
                    text = format_routed_notification(incident, routes, authority, rep_uuid)
                    await _send_telegram_safe(
                        bot,
                        chat_id_raw=raw_report.source_chat_id,
                        msg_id_raw=raw_report.source_msg_id,
                        text=text,
                    )
    except Exception as exc:
        logger.warning("Error handling incidents.routed event %s: %s", event_id, exc, exc_info=True)
    finally:
        if isinstance(event_bus, KafkaEventBus):
            await event_bus.ack(event_id)
        else:
            async with get_session() as session:
                await event_bus.ack(event_id, session=session)


async def run_incidents_routed_listener(bot: Bot) -> None:
    """Background consumer listening on 'incidents.routed' for Telegram citizen follow-ups."""
    logger.info("Telegram citizen notification listener started on 'incidents.routed'...")
    while True:
        try:
            if isinstance(event_bus, KafkaEventBus):
                events = await event_bus.consume(topic="incidents.routed", batch_size=10)
            else:
                async with get_session() as session:
                    events = await event_bus.consume(
                        topic="incidents.routed",
                        session=session,
                        batch_size=10,
                    )

            if events:
                for ev in events:
                    await handle_routed_event(ev, bot)
            else:
                await asyncio.sleep(2.0)
        except asyncio.CancelledError:
            logger.info("Telegram citizen notification listener stopping...")
            break
        except Exception as exc:
            logger.warning("Telegram notification listener error: %s", exc)
            await asyncio.sleep(2.0)


async def main() -> None:
    if not BOT_TOKEN or BOT_TOKEN.startswith("REPLACE_"):
        logger.error("BOT_TOKEN is not configured in .env. Exiting.")
        sys.exit(1)

    bot = Bot(token=BOT_TOKEN)
    dp = Dispatcher()

    @dp.message(CommandStart())
    async def cmd_start(message: Message) -> None:
        try:
            greeting = (
                "🚨 **AuraStream Disaster Intelligence Bot**\n\n"
                "Please describe any incident or emergency you are witnessing, "
                "or tap **📍 Share Location** below to send your GPS coordinates.\n\n"
                "• Modalities supported: Text, Photo / Image, Voice / Audio Memo, Location\n"
                "• Your user ID is cryptographically hashed for privacy\n"
                "• Reports are processed in real-time"
            )
            await message.answer(
                greeting,
                reply_markup=get_emergency_keyboard(),
                parse_mode="Markdown",
            )
        except Exception as exc:
            logger.exception(f"Error handling /start: {exc}")

    @dp.message(Command("send_pin"))
    async def cmd_send_pin(message: Message) -> None:
        if getattr(message, "chat", None) is not None:
            await submit_pending_pin(int(message.chat.id), message)

    @dp.callback_query(F.data == "send_pin_only")
    async def cb_send_pin_only(callback: CallbackQuery) -> None:
        try:
            await callback.answer()
            if callback.message is not None:
                await submit_pending_pin(int(callback.message.chat.id), callback.message)
        except Exception as exc:
            logger.exception("Error in send_pin_only callback: %s", exc)

    @dp.message(F.text & ~F.text.startswith("/"))
    async def msg_text_handler(message: Message) -> None:
        await forward_to_api(message, bot)

    @dp.message(F.location)
    async def msg_location_handler(message: Message) -> None:
        await handle_location_message(message)

    @dp.message(F.voice | F.audio)
    async def msg_audio_handler(message: Message) -> None:
        await forward_to_api(message, bot)

    @dp.message(F.photo)
    async def msg_photo_handler(message: Message) -> None:
        await forward_to_api(message, bot)

    # Catch-all for unsupported message types (stickers, documents, etc.)
    @dp.message(~F.text & ~F.location & ~F.voice & ~F.audio & ~F.photo)
    async def msg_other_handler(message: Message) -> None:
        try:
            await message.reply(
                "ℹ️ Please send text, photos, voice notes, or your GPS location pin."
            )
        except Exception as exc:
            logger.exception(f"Error handling generic message: {exc}")

    logger.info("Starting Telegram bot in long-polling mode...")
    # Delete webhook if any was set, then start long-polling + incidents.routed listener
    await bot.delete_webhook(drop_pending_updates=True)
    listener_task = asyncio.create_task(run_incidents_routed_listener(bot))
    try:
        await dp.start_polling(bot)
    finally:
        listener_task.cancel()
        try:
            await listener_task
        except asyncio.CancelledError:
            pass
        await event_bus.close()
        await close_engine()


if __name__ == "__main__":
    asyncio.run(main())
