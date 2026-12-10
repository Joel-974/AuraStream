"""
ingestion/adapters/call.py — Concrete ChannelAdapter for Voice / Call reports.

Supports:
  1. Telephony provider callbacks (e.g. `{caller, recording_url, duration, call_id}`
     or Twilio Voice recording callback `{From/Caller, RecordingUrl, RecordingDuration, CallSid}`).
  2. Direct audio uploads saved locally by `/webhooks/call`.

Reuses the existing worker audio STT pipeline (`modality="audio"`, `media_path=...`)
with zero changes to `ingestion/worker/`.
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any

from ingestion.adapters.base import ChannelAdapter
from shared.schemas import Modality, RawReport


def _hash_caller(caller: str | int) -> str:
    return hashlib.sha256(str(caller).strip().encode("utf-8")).hexdigest()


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


def _parse_duration(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


class CallAdapter(ChannelAdapter):
    """ChannelAdapter for voice call recordings (callbacks & direct uploads)."""

    @property
    def source(self) -> str:
        return "call"

    def to_raw_report(self, platform_payload: dict[str, Any]) -> RawReport:
        caller_raw = (
            platform_payload.get("caller")
            or platform_payload.get("Caller")
            or platform_payload.get("From")
            or platform_payload.get("from")
            or "unknown"
        )
        user_hash = _hash_caller(caller_raw)

        recording_url = (
            platform_payload.get("recording_url")
            or platform_payload.get("RecordingUrl")
        )
        media_path = platform_payload.get("media_path") or recording_url
        duration_secs = _parse_duration(
            platform_payload.get("duration")
            if platform_payload.get("duration") is not None
            else (
                platform_payload.get("RecordingDuration")
                or platform_payload.get("CallDuration")
            )
        )

        ts_raw = platform_payload.get("timestamp") or platform_payload.get("created_at")
        event_time = _parse_ts(ts_raw) if ts_raw is not None else datetime.now(tz=timezone.utc)

        call_id_raw = (
            platform_payload.get("call_id")
            or platform_payload.get("CallSid")
            or platform_payload.get("RecordingSid")
            or platform_payload.get("id")
        )
        if call_id_raw:
            source_msg_id = str(call_id_raw)
        else:
            seed = f"{user_hash}|{recording_url or media_path or ''}|{duration_secs or ''}|{ts_raw or ''}"
            source_msg_id = f"call_{hashlib.sha256(seed.encode('utf-8')).hexdigest()[:24]}"

        upload_mode = platform_payload.get("upload_mode") or (
            "direct_upload" if not recording_url else "provider_callback"
        )
        channel_meta: dict[str, Any] = {
            "upload_mode": upload_mode,
        }
        if duration_secs is not None:
            channel_meta["duration_secs"] = duration_secs
        if recording_url:
            channel_meta["recording_url"] = str(recording_url)
        if platform_payload.get("filename"):
            channel_meta["filename"] = str(platform_payload["filename"])

        return RawReport(
            source=self.source,
            source_chat_id=user_hash[:16],
            source_msg_id=source_msg_id,
            user_hash=user_hash,
            author_hash=user_hash,
            source_url=str(recording_url) if recording_url else None,
            event_time=event_time,
            received_at=event_time,
            modality=Modality.audio,
            text=platform_payload.get("notes") or platform_payload.get("text"),
            media_path=str(media_path) if media_path else None,
            lang=platform_payload.get("lang"),
            channel_meta=channel_meta,
            raw_payload=platform_payload,
        )
