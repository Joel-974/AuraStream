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

from dotenv import load_dotenv

# Load environment configuration
load_dotenv()

from aiogram import Bot, Dispatcher, F
from aiogram.filters import CommandStart
from aiogram.types import KeyboardButton, Message, ReplyKeyboardMarkup
import httpx

from ingestion.adapters.telegram import TelegramAdapter
from ingestion.logging import setup_structured_logging

setup_structured_logging(service_name="telegram-bot")
logger = logging.getLogger("aurastream.bot")

BOT_TOKEN = os.environ.get("BOT_TOKEN", "").strip()
API_BASE_URL = os.environ.get("INGEST_API_URL", "http://127.0.0.1:8000").rstrip("/")

adapter = TelegramAdapter()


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

    @dp.message(F.text & ~F.text.startswith("/"))
    async def msg_text_handler(message: Message) -> None:
        await forward_to_api(message, bot)

    @dp.message(F.location)
    async def msg_location_handler(message: Message) -> None:
        await forward_to_api(message, bot)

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
    # Delete webhook if any was set, then start long-polling
    await bot.delete_webhook(drop_pending_updates=True)
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
