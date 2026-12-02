"""
ingestion/adapters/replay_x.py

Stub "X" (Twitter) channel adapter for Phase 5 replay.

Reads CrisisMMD-style tweet dicts from data/sample.json and converts
them to RawReport with source="x".  Proves a second channel plugs in
with ZERO changes to API, DB schema, outbox, or worker.

Expected tweet dict shape (CrisisMMD / TREC-IS style):
{
    "tweet_id":   "1234567890",
    "user_id":    "9876543210",
    "text":       "Building collapsed near main street #flood",
    "created_at": "2023-01-15T10:30:00Z",   # ISO-8601 or epoch int
    "lat":        null,
    "lon":        null,
    "lang":       "en",
    ...extra fields preserved in raw_payload...
}
"""
from __future__ import annotations

import hashlib
import uuid
from datetime import datetime, timezone
from typing import Any

from shared.schemas import Modality, RawReport
from ingestion.adapters.base import ChannelAdapter


def _hash_user_id(x_user_id: str | int) -> str:
    raw = str(x_user_id).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class ReplayXAdapter(ChannelAdapter):
    """
    Stub adapter for replaying CrisisMMD-style X (Twitter) posts.
    Source = "x".
    """

    @property
    def source(self) -> str:
        return "x"

    def to_raw_report(self, platform_payload: dict[str, Any]) -> RawReport:
        tweet_id  = str(platform_payload.get("tweet_id", str(uuid.uuid4())))
        user_id   = platform_payload.get("user_id", "unknown")
        user_hash = _hash_user_id(user_id)

        # Parse timestamp
        ts_raw = platform_payload.get("created_at")
        try:
            if isinstance(ts_raw, (int, float)):
                received_at = datetime.fromtimestamp(ts_raw, tz=timezone.utc)
            elif isinstance(ts_raw, str):
                received_at = datetime.fromisoformat(ts_raw.replace("Z", "+00:00"))
            else:
                received_at = datetime.now(tz=timezone.utc)
        except ValueError:
            received_at = datetime.now(tz=timezone.utc)

        text = platform_payload.get("text")
        lat  = platform_payload.get("lat")
        lon  = platform_payload.get("lon")

        modality = Modality.location if (lat is not None and lon is not None) else Modality.text

        return RawReport(
            source         = self.source,
            source_chat_id = str(platform_payload.get("conversation_id", tweet_id)),
            source_msg_id  = tweet_id,
            user_hash      = user_hash,
            received_at    = received_at,
            modality       = modality,
            text           = text,
            lat            = float(lat) if lat is not None else None,
            lon            = float(lon) if lon is not None else None,
            lang           = platform_payload.get("lang"),
            raw_payload    = platform_payload,
        )
