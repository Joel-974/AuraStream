"""
ingestion/adapters/telegram.py

Concrete ChannelAdapter for Telegram (aiogram 3 Update objects).
Converts a raw Telegram payload dict into a RawReport.

Supported modalities: text, location, image, audio/voice.
Platform-specific extras (chat type, username, etc.) go into raw_payload.
"""
from __future__ import annotations

import hashlib
import uuid
from datetime import datetime, timezone
from typing import Any

from shared.schemas import Modality, RawReport
from ingestion.adapters.base import ChannelAdapter


def _hash_user_id(telegram_user_id: int | str) -> str:
    """SHA-256 of the raw Telegram user ID string."""
    raw = str(telegram_user_id).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class TelegramAdapter(ChannelAdapter):
    """
    Converts an aiogram-style Telegram Update payload dict into a RawReport.

    Expected shape of `platform_payload` (built by the bot handler):
    {
        "update_id":   int,
        "message": {
            "message_id": int,
            "from":   {"id": int, "first_name": str, ...},
            "chat":   {"id": int, "type": str, ...},
            "date":   int,                           # Unix timestamp
            "text":   str | None,
            "location": {"latitude": float, "longitude": float} | None,
            "photo":  [...] | None,                  # list of PhotoSize
            "voice":  {...} | None,
            "audio":  {...} | None,
            "caption": str | None,
            ...
        }
    }
    """

    @property
    def source(self) -> str:
        return "telegram"

    def to_raw_report(self, platform_payload: dict[str, Any]) -> RawReport:
        msg = platform_payload.get("message", platform_payload)

        # --- Identity -------------------------------------------------------
        sender      = msg.get("from") or {}
        user_id_raw = sender.get("id", "unknown")
        user_hash   = _hash_user_id(user_id_raw)

        chat        = msg.get("chat") or {}
        chat_id     = str(chat.get("id", "unknown"))
        msg_id      = str(msg.get("message_id", str(uuid.uuid4())))

        # --- Timestamp -------------------------------------------------------
        ts = msg.get("date")
        received_at = (
            datetime.fromtimestamp(ts, tz=timezone.utc)
            if isinstance(ts, (int, float))
            else datetime.now(tz=timezone.utc)
        )

        # --- Modality detection ---------------------------------------------
        text        = msg.get("text") or msg.get("caption")
        location    = msg.get("location")
        photo       = msg.get("photo")
        voice       = msg.get("voice")
        audio       = msg.get("audio")

        lat: float | None = None
        lon: float | None = None
        media_path: str | None = None

        if location:
            modality = Modality.location
            lat = location.get("latitude")
            lon = location.get("longitude")
        elif photo:
            modality = Modality.image
            # Largest size is last in the list
            best = photo[-1] if isinstance(photo, list) else photo
            media_path = best.get("file_id")
        elif voice or audio:
            modality = Modality.audio
            src      = voice or audio
            media_path = src.get("file_id")
        else:
            modality = Modality.text

        return RawReport(
            source         = self.source,
            source_chat_id = chat_id,
            source_msg_id  = msg_id,
            user_hash      = user_hash,
            received_at    = received_at,
            modality       = modality,
            text           = text,
            media_path     = media_path,
            lat            = lat,
            lon            = lon,
            raw_payload    = platform_payload,   # full original, never modified
        )
