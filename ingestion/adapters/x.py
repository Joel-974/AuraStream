"""
ingestion/adapters/x.py — Concrete ChannelAdapter for X (Twitter).

Supports:
  1. CrisisMMD / TREC-IS replay dicts from data/sample.json
     (tweet_id, user_id, text, created_at, lat, lon, lang, media_path/image_path).
  2. Official X API v2 Recent Search tweet objects (`GET /2/tweets/search/recent`),
     including optional `_includes` metadata merged by XPoller.

Populates additive RawReport fields: author_hash, source_url, event_time, channel_meta.
"""
from __future__ import annotations

import hashlib
import uuid
from datetime import datetime, timezone
from typing import Any

from ingestion.adapters.base import ChannelAdapter
from shared.schemas import Modality, RawReport


def _hash_id(raw_id: str | int) -> str:
    return hashlib.sha256(str(raw_id).encode("utf-8")).hexdigest()


def _parse_timestamp(ts_raw: Any) -> datetime:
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


def _extract_coordinates(payload: dict[str, Any]) -> tuple[float | None, float | None]:
    lat = payload.get("lat")
    lon = payload.get("lon")
    if lat is not None and lon is not None:
        return float(lat), float(lon)

    geo = payload.get("geo")
    if isinstance(geo, dict):
        coords = geo.get("coordinates")
        if isinstance(coords, dict):
            # X API v2 Point GeoJSON: {"type": "Point", "coordinates": [lon, lat]}
            pts = coords.get("coordinates")
            if isinstance(pts, (list, tuple)) and len(pts) == 2:
                return float(pts[1]), float(pts[0])
    return None, None


class XAdapter(ChannelAdapter):
    """
    ChannelAdapter for X (Twitter) posts (dry-run replay & X API v2 recent search).
    """

    @property
    def source(self) -> str:
        return "x"

    def to_raw_report(self, platform_payload: dict[str, Any]) -> RawReport:
        tweet_id = str(
            platform_payload.get("tweet_id")
            or platform_payload.get("id")
            or uuid.uuid4()
        )
        author_raw = (
            platform_payload.get("author_id")
            or platform_payload.get("user_id")
            or "unknown"
        )
        user_hash = _hash_id(author_raw)

        event_time = _parse_timestamp(platform_payload.get("created_at"))
        text = platform_payload.get("text")
        lat, lon = _extract_coordinates(platform_payload)

        includes = platform_payload.get("_includes") or {}
        media_list = includes.get("media") or []
        media_path = (
            platform_payload.get("media_path")
            or platform_payload.get("image_path")
        )
        media_urls: list[str] = []
        for m in media_list:
            if isinstance(m, dict):
                url = m.get("url") or m.get("preview_image_url")
                if url:
                    media_urls.append(url)
        if not media_path and media_urls:
            media_path = media_urls[0]

        if lat is not None and lon is not None:
            modality = Modality.location
        elif media_path:
            modality = Modality.image
        else:
            modality = Modality.text

        conversation_id = str(platform_payload.get("conversation_id") or tweet_id)
        source_url = platform_payload.get("source_url") or f"https://x.com/i/web/status/{tweet_id}"

        channel_meta: dict[str, Any] = {
            "conversation_id": conversation_id,
        }
        if "public_metrics" in platform_payload:
            channel_meta["public_metrics"] = platform_payload["public_metrics"]
        if media_urls:
            channel_meta["media_urls"] = media_urls
        place = includes.get("place")
        if isinstance(place, dict) and place.get("full_name"):
            channel_meta["place_name"] = place["full_name"]
        if platform_payload.get("label") is not None:
            channel_meta["label"] = platform_payload["label"]
        if platform_payload.get("is_report") is not None:
            channel_meta["is_report"] = platform_payload["is_report"]

        return RawReport(
            source=self.source,
            source_chat_id=conversation_id,
            source_msg_id=tweet_id,
            user_hash=user_hash,
            author_hash=user_hash,
            source_url=source_url,
            event_time=event_time,
            received_at=event_time,
            modality=modality,
            text=text,
            media_path=media_path,
            lat=lat,
            lon=lon,
            lang=platform_payload.get("lang"),
            channel_meta=channel_meta,
            raw_payload=platform_payload,
        )
