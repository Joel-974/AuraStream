"""
ingestion/adapters/instagram.py — Concrete ChannelAdapter for Instagram Messaging webhooks.

Follows official Meta Instagram Messaging API webhook structure:
  {
    "object": "instagram",
    "entry": [{
      "id": "<ig_business_account_id>",
      "time": 1740000000000,
      "messaging": [{
        "sender": {"id": "<igsid>"},
        "recipient": {"id": "<igid>"},
        "timestamp": 1740000000123,
        "message": {
          "mid": "...",
          "text": "...",
          "is_echo": false,
          "attachments": [{"type": "image", "payload": {"url": "..."}}]
        }
      }]
    }]
  }

Ignores message echoes (`is_echo=True`), read receipts (`read`), and delivery receipts (`delivery`).
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any

from ingestion.adapters.base import ChannelAdapter
from shared.schemas import Modality, RawReport


def _hash_ig_id(ig_id: str | int) -> str:
    return hashlib.sha256(str(ig_id).strip().encode("utf-8")).hexdigest()


def _parse_meta_timestamp(ts_raw: Any) -> datetime:
    if isinstance(ts_raw, (int, float)):
        # Meta messaging timestamps are milliseconds since epoch
        seconds = ts_raw / 1000.0 if ts_raw > 1e12 else float(ts_raw)
        return datetime.fromtimestamp(seconds, tz=timezone.utc)
    if isinstance(ts_raw, str) and ts_raw.strip():
        try:
            dt = datetime.fromisoformat(ts_raw.strip().replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        except ValueError:
            pass
    return datetime.now(tz=timezone.utc)


def is_ignored_messaging_event(event: dict[str, Any]) -> bool:
    """
    Return True for non-report Meta Instagram events that must be ignored:
      - message echoes (`message.is_echo == True`)
      - read receipts (`read` key present)
      - delivery receipts (`delivery` key present)
      - events lacking a `message` object
    """
    if "read" in event or "delivery" in event:
        return True
    msg = event.get("message")
    if not isinstance(msg, dict):
        return True
    if msg.get("is_echo") is True:
        return True
    return False


class InstagramAdapter(ChannelAdapter):
    """ChannelAdapter for Meta Instagram Messaging API webhook events."""

    @property
    def source(self) -> str:
        return "instagram"

    def parse_webhook_events(self, webhook_payload: dict[str, Any]) -> list[RawReport]:
        """
        Parse a full Meta Instagram webhook envelope (`object`, `entry[]`, `messaging[]`)
        into zero or more `RawReport` instances, skipping echoes and read/delivery receipts.
        """
        if "entry" not in webhook_payload:
            if is_ignored_messaging_event(webhook_payload):
                return []
            return [self.to_raw_report(webhook_payload)]

        reports: list[RawReport] = []
        for entry in webhook_payload.get("entry") or []:
            if not isinstance(entry, dict):
                continue
            entry_id = entry.get("id")
            for event in entry.get("messaging") or []:
                if not isinstance(event, dict) or is_ignored_messaging_event(event):
                    continue
                enriched = dict(event)
                if entry_id is not None and "_entry_id" not in enriched:
                    enriched["_entry_id"] = str(entry_id)
                reports.append(self.to_raw_report(enriched))
        return reports

    def to_raw_report(self, platform_payload: dict[str, Any]) -> RawReport:
        # Allow callers to pass either a single messaging event or a 1-event envelope
        event = platform_payload
        if "entry" in platform_payload:
            entries = platform_payload.get("entry") or []
            for entry in entries:
                for ev in (entry.get("messaging") or []):
                    if isinstance(ev, dict) and not is_ignored_messaging_event(ev):
                        event = ev
                        break

        if is_ignored_messaging_event(event):
            raise ValueError("Instagram event is an echo, read receipt, or non-message event.")

        sender = event.get("sender") or {}
        recipient = event.get("recipient") or {}
        sender_id = sender.get("id") or "unknown"
        recipient_id = recipient.get("id") or event.get("_entry_id") or "unknown"

        user_hash = _hash_ig_id(sender_id)
        chat_hash = hashlib.sha256(f"{recipient_id}:{sender_id}".encode("utf-8")).hexdigest()[:24]

        msg = event["message"]
        mid = msg.get("mid")
        text = msg.get("text")
        attachments = msg.get("attachments") or []

        event_time = _parse_meta_timestamp(event.get("timestamp"))

        if mid:
            source_msg_id = str(mid)
        else:
            seed = f"{user_hash}|{event.get('timestamp', '')}|{text or ''}"
            source_msg_id = f"ig_{hashlib.sha256(seed.encode('utf-8')).hexdigest()[:24]}"

        media_url: str | None = None
        attachment_types: list[str] = []
        for att in attachments:
            if not isinstance(att, dict):
                continue
            att_type = str(att.get("type") or "").lower()
            if att_type:
                attachment_types.append(att_type)
            att_payload = att.get("payload") or {}
            if not media_url and isinstance(att_payload, dict) and att_payload.get("url"):
                media_url = str(att_payload["url"])

        local_media_path = event.get("_local_media_path") or event.get("media_path")
        media_path = str(local_media_path) if local_media_path else media_url

        if any(t == "audio" for t in attachment_types):
            modality = Modality.audio
        elif attachment_types or media_path:
            modality = Modality.image
        else:
            modality = Modality.text

        channel_meta: dict[str, Any] = {
            "object": "instagram",
            "attachment_types": attachment_types,
            "recipient_hash": _hash_ig_id(recipient_id),
        }
        if media_url:
            channel_meta["media_url"] = media_url

        return RawReport(
            source=self.source,
            source_chat_id=chat_hash,
            source_msg_id=source_msg_id,
            user_hash=user_hash,
            author_hash=user_hash,
            source_url=media_url,
            event_time=event_time,
            received_at=event_time,
            modality=modality,
            text=text,
            media_path=media_path,
            channel_meta=channel_meta,
            raw_payload=platform_payload,
        )
