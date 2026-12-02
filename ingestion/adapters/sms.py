"""
ingestion/adapters/sms.py — Concrete ChannelAdapter for SMS webhooks.

Supports two payload formats:
  1. Twilio SMS webhook form payload (`From`, `To`, `Body`, `MessageSid` / `SmsSid`, ...)
  2. Generic JSON SMS payload (`from`, `body`, `timestamp`, optional `message_id`/`lat`/`lon`)

All phone numbers are SHA-256 hashed before storing in `user_hash` / `author_hash`.
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any

from ingestion.adapters.base import ChannelAdapter
from shared.schemas import Modality, RawReport


def _hash_phone(phone: str | int) -> str:
    return hashlib.sha256(str(phone).strip().encode("utf-8")).hexdigest()


def _parse_ts(ts_raw: Any) -> datetime:
    if isinstance(ts_raw, (int, float)):
        return datetime.fromtimestamp(ts_raw, tz=timezone.utc)
    if isinstance(ts_raw, str) and ts_raw.strip():
        try:
            dt = datetime.fromisoformat(ts_raw.strip().replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        except ValueError:
            pass
    return datetime.now(tz=timezone.utc)


class SmsAdapter(ChannelAdapter):
    """ChannelAdapter for incoming SMS reports (Twilio form & generic JSON)."""

    @property
    def source(self) -> str:
        return "sms"

    def to_raw_report(self, platform_payload: dict[str, Any]) -> RawReport:
        is_twilio = any(
            k in platform_payload for k in ("MessageSid", "SmsSid", "SmsMessageSid", "From", "Body")
        )

        sender_raw = (
            platform_payload.get("From")
            or platform_payload.get("from")
            or platform_payload.get("sender")
            or "unknown"
        )
        user_hash = _hash_phone(sender_raw)

        text = platform_payload.get("Body")
        if text is None:
            text = platform_payload.get("body")
        if text is None:
            text = platform_payload.get("text")

        ts_raw = (
            platform_payload.get("timestamp")
            or platform_payload.get("created_at")
            or platform_payload.get("date_sent")
        )
        event_time = _parse_ts(ts_raw) if ts_raw is not None else datetime.now(tz=timezone.utc)

        msg_id_raw = (
            platform_payload.get("MessageSid")
            or platform_payload.get("SmsSid")
            or platform_payload.get("SmsMessageSid")
            or platform_payload.get("message_id")
            or platform_payload.get("id")
        )
        if msg_id_raw:
            source_msg_id = str(msg_id_raw)
        else:
            # Deterministic fallback so retries of identical {from, body, timestamp} stay idempotent
            dedup_seed = f"{user_hash}|{ts_raw or ''}|{text or ''}"
            source_msg_id = f"sms_{hashlib.sha256(dedup_seed.encode('utf-8')).hexdigest()[:24]}"

        lat = platform_payload.get("lat")
        lon = platform_payload.get("lon")
        media_url = platform_payload.get("MediaUrl0") or platform_payload.get("media_url")

        if lat is not None and lon is not None:
            modality = Modality.location
            lat_f, lon_f = float(lat), float(lon)
        elif media_url:
            modality = Modality.image
            lat_f, lon_f = None, None
        else:
            modality = Modality.text
            lat_f, lon_f = None, None

        channel_meta: dict[str, Any] = {
            "format": "twilio" if is_twilio else "generic_json",
        }
        for src_key, meta_key in (
            ("FromCity", "from_city"),
            ("FromState", "from_state"),
            ("FromCountry", "from_country"),
            ("NumMedia", "num_media"),
            ("label", "label"),
            ("is_report", "is_report"),
        ):
            if platform_payload.get(src_key) is not None:
                channel_meta[meta_key] = platform_payload[src_key]

        return RawReport(
            source=self.source,
            source_chat_id=user_hash[:16],
            source_msg_id=source_msg_id,
            user_hash=user_hash,
            author_hash=user_hash,
            event_time=event_time,
            received_at=event_time,
            modality=modality,
            text=text,
            media_path=str(media_url) if media_url else None,
            lat=lat_f,
            lon=lon_f,
            lang=platform_payload.get("lang"),
            channel_meta=channel_meta,
            raw_payload=platform_payload,
        )
