"""
ingestion/collectors/x_poller.py — Pull-based X (Twitter) collector with dry-run default.

Modes:
  - X_DRY_RUN=true (DEFAULT): Reads CrisisMMD-style tweets from `data/sample.json`,
    tracks cursor offset in `collector_state`, never calls the X API.
  - X_DRY_RUN=false (LIVE, disabled by default): Queries X API v2 Recent Search
    (`GET /2/tweets/search/recent`) per https://docs.x.com using `X_BEARER_TOKEN`.

Enforces `MAX_POSTS_PER_DAY` daily budget guard via `BaseCollector`.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import httpx

from ingestion.adapters.x import XAdapter
from ingestion.collectors.base import BaseCollector
from shared.schemas import RawReport

logger = logging.getLogger("aurastream.collectors.x")

DEFAULT_X_API_BASE = "https://api.x.com/2"
DEFAULT_X_QUERY = "(flood OR landslide OR earthquake OR wildfire OR rescue) -is:retweet lang:en"


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


class XPoller(BaseCollector):
    """
    Pull-based collector for X posts with strict daily budget (`MAX_POSTS_PER_DAY`).
    Defaults to dry-run mode (`X_DRY_RUN=true`).
    """

    def __init__(
        self,
        *,
        dry_run: bool | None = None,
        sample_file: Path | str = "data/sample.json",
        max_per_day: int | None = None,
        max_per_run: int = 25,
        query: str | None = None,
        bearer_token: str | None = None,
        api_base_url: str | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        resolved_budget = (
            max_per_day
            if max_per_day is not None
            else int(os.environ.get("MAX_POSTS_PER_DAY", "500"))
        )
        super().__init__(max_per_day=resolved_budget, max_per_run=max_per_run)
        self.dry_run = _env_bool("X_DRY_RUN", True) if dry_run is None else dry_run
        self.sample_file = Path(sample_file)
        self.query = query or os.environ.get("X_SEARCH_QUERY", DEFAULT_X_QUERY)
        self.bearer_token = (
            bearer_token if bearer_token is not None else os.environ.get("X_BEARER_TOKEN", "")
        ).strip()
        self.api_base_url = (
            api_base_url or os.environ.get("X_API_BASE_URL", DEFAULT_X_API_BASE)
        ).rstrip("/")
        self._http_client = http_client
        self._adapter = XAdapter()

    @property
    def collector_name(self) -> str:
        return "x_poller"

    @property
    def source(self) -> str:
        return "x"

    async def fetch_items(
        self, cursor: str | None, limit: int
    ) -> tuple[list[dict[str, Any]], str | None]:
        if self.dry_run:
            return self._fetch_dry_run(cursor, limit)
        return await self._fetch_live(cursor, limit)

    def _fetch_dry_run(
        self, cursor: str | None, limit: int
    ) -> tuple[list[dict[str, Any]], str | None]:
        if not self.sample_file.is_file():
            logger.warning(f"X dry-run sample file not found: {self.sample_file}")
            return [], cursor

        with open(self.sample_file, "r", encoding="utf-8") as fh:
            records = json.load(fh)
        if not isinstance(records, list):
            raise ValueError(f"Expected JSON array in {self.sample_file}")

        start_idx = 0
        if cursor is not None:
            try:
                start_idx = max(0, int(cursor))
            except ValueError:
                start_idx = 0

        batch = records[start_idx : start_idx + limit]
        next_cursor = str(start_idx + len(batch)) if batch else cursor
        logger.info(
            f"XPoller dry-run fetched {len(batch)} items from {self.sample_file} "
            f"(offset {start_idx} -> {next_cursor})"
        )
        return batch, next_cursor

    async def _fetch_live(
        self, cursor: str | None, limit: int
    ) -> tuple[list[dict[str, Any]], str | None]:
        """
        Query X API v2 Recent Search (`GET /2/tweets/search/recent`).
        Disabled unless `X_DRY_RUN=false`. Never called in dry-run tests.
        """
        if not self.bearer_token:
            raise RuntimeError("X_BEARER_TOKEN must be set when X_DRY_RUN=false")

        # X API v2 `max_results` must be between 10 and 100.
        api_max_results = max(10, min(limit, 100))
        params: dict[str, Any] = {
            "query": self.query,
            "max_results": api_max_results,
            "sort_order": "recency",
            "tweet.fields": "id,text,created_at,author_id,conversation_id,geo,lang,public_metrics,attachments",
            "expansions": "author_id,attachments.media_keys,geo.place_id",
            "user.fields": "id,name,username,verified",
            "media.fields": "media_key,type,url,preview_image_url",
            "place.fields": "id,full_name,country_code,geo",
        }
        if cursor:
            params["since_id"] = cursor

        headers = {"Authorization": f"Bearer {self.bearer_token}"}
        owns_client = self._http_client is None
        client = self._http_client or httpx.AsyncClient(timeout=15.0)
        try:
            resp = await client.get(
                f"{self.api_base_url}/tweets/search/recent",
                params=params,
                headers=headers,
            )
            resp.raise_for_status()
            payload = resp.json()
        finally:
            if owns_client:
                await client.aclose()

        tweets = payload.get("data") or []
        includes = payload.get("includes") or {}
        users_by_id = {u["id"]: u for u in includes.get("users") or [] if "id" in u}
        media_by_key = {m["media_key"]: m for m in includes.get("media") or [] if "media_key" in m}
        places_by_id = {p["id"]: p for p in includes.get("places") or [] if "id" in p}

        enriched: list[dict[str, Any]] = []
        for tweet in tweets[:limit]:
            item = dict(tweet)
            tweet_includes: dict[str, Any] = {}
            if tweet.get("author_id") in users_by_id:
                tweet_includes["author"] = users_by_id[tweet["author_id"]]
            media_keys = (tweet.get("attachments") or {}).get("media_keys") or []
            if media_keys:
                tweet_includes["media"] = [
                    media_by_key[k] for k in media_keys if k in media_by_key
                ]
            place_id = (tweet.get("geo") or {}).get("place_id")
            if place_id and place_id in places_by_id:
                tweet_includes["place"] = places_by_id[place_id]
            if tweet_includes:
                item["_includes"] = tweet_includes
            enriched.append(item)

        meta = payload.get("meta") or {}
        newest_id = meta.get("newest_id") or cursor
        return enriched, newest_id

    def adapt_item(self, item: dict[str, Any]) -> RawReport | None:
        return self._adapter.to_raw_report(item)
