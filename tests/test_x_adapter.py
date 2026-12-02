"""
tests/test_x_adapter.py — Phase 2 X adapter & dry-run poller tests.

Note: Live X API v2 is disabled by default (`X_DRY_RUN=true`) and never called
against the network in tests. Live parsing is tested only with httpx.MockTransport.
"""
from __future__ import annotations

import hashlib
import json
import os
import uuid
from datetime import date, timezone
from pathlib import Path

import httpx
import pytest
from sqlalchemy import delete, select

os.environ["TESTING"] = "1"
os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://aura:aura_secret@localhost:5432/aurastream")

from ingestion.adapters.replay_x import ReplayXAdapter
from ingestion.adapters.x import XAdapter
from ingestion.collectors.x_poller import XPoller
from ingestion.db import get_session
from ingestion.models import CollectorState, RawReport as RawReportModel
from shared.schemas import Modality


def test_x_adapter_crisismmd_sample_format():
    adapter = XAdapter()
    sample = {
        "tweet_id": "1000000002",
        "user_id": "555002",
        "text": "Huge fire at textile market #fire",
        "created_at": "2024-07-10T09:00:00Z",
        "lang": "en",
        "lat": 12.9716,
        "lon": 77.5946,
        "label": "fire",
        "is_report": True,
    }
    report = adapter.to_raw_report(sample)
    expected_hash = hashlib.sha256(b"555002").hexdigest()

    assert report.source == "x"
    assert report.source_msg_id == "1000000002"
    assert report.user_hash == expected_hash
    assert report.author_hash == expected_hash
    assert report.source_url == "https://x.com/i/web/status/1000000002"
    assert report.event_time is not None
    assert report.event_time.tzinfo == timezone.utc
    assert report.modality == Modality.location
    assert report.channel_meta["label"] == "fire"
    assert report.raw_payload == sample


def test_x_adapter_v2_recent_search_shape():
    adapter = XAdapter()
    v2_tweet = {
        "id": "1899999999999",
        "author_id": "777888999",
        "conversation_id": "1899999999999",
        "text": "Heavy flooding near Ernakulam South junction",
        "created_at": "2026-12-02T08:30:00.000Z",
        "lang": "en",
        "public_metrics": {"retweet_count": 12, "reply_count": 1, "like_count": 20},
        "_includes": {
            "media": [{"media_key": "3_1", "type": "photo", "url": "https://pbs.twimg.com/media/abc.jpg"}],
            "place": {"id": "p1", "full_name": "Kochi, India"},
        },
    }
    report = adapter.to_raw_report(v2_tweet)
    expected_hash = hashlib.sha256(b"777888999").hexdigest()

    assert report.source == "x"
    assert report.source_msg_id == "1899999999999"
    assert report.user_hash == expected_hash
    assert report.author_hash == expected_hash
    assert report.modality == Modality.image
    assert report.media_path == "https://pbs.twimg.com/media/abc.jpg"
    assert report.channel_meta["place_name"] == "Kochi, India"
    assert report.channel_meta["public_metrics"]["retweet_count"] == 12


def test_replay_x_adapter_backward_compatibility():
    adapter = ReplayXAdapter()
    assert adapter.source == "x"
    rep = adapter.to_raw_report({"tweet_id": "111", "user_id": "222", "text": "Help"})
    assert rep.source == "x"
    assert rep.source_msg_id == "111"


def test_sample_json_has_at_least_50_crisismmd_tweets():
    sample_path = Path(__file__).resolve().parent.parent / "data" / "sample.json"
    records = json.loads(sample_path.read_text(encoding="utf-8"))
    assert len(records) >= 50
    adapter = XAdapter()
    seen_ids = set()
    for rec in records:
        rep = adapter.to_raw_report(rec)
        assert rep.source == "x"
        assert rep.source_msg_id not in seen_ids
        seen_ids.add(rep.source_msg_id)


@pytest.mark.asyncio
async def test_x_poller_dry_run_reads_sample_and_respects_budget(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("X_DRY_RUN", raising=False)
    sample_data = [
        {
            "tweet_id": f"dry_{uuid.uuid4().hex[:8]}_{i}",
            "user_id": f"u_{i}",
            "text": f"Flood alert {i}",
            "created_at": "2026-12-02T09:00:00Z",
            "lang": "en",
        }
        for i in range(4)
    ]
    sample_file = tmp_path / "x_sample.json"
    sample_file.write_text(json.dumps(sample_data), encoding="utf-8")

    # Default dry_run must be True when X_DRY_RUN is unset
    poller = XPoller(sample_file=sample_file, max_per_day=3, max_per_run=2)
    assert poller.dry_run is True

    # Ensure unique collector_name row cleanup
    day = date(2026, 12, 2)
    async with get_session() as session:
        await session.execute(delete(CollectorState).where(CollectorState.collector_name == "x_poller"))

    try:
        r1 = await poller.run_once(today=day)
        assert r1.fetched == 2
        assert r1.accepted == 2
        assert r1.cursor == "2"
        assert r1.remaining_budget == 1

        r2 = await poller.run_once(today=day)
        assert r2.fetched == 1
        assert r2.accepted == 1
        assert r2.cursor == "3"
        assert r2.remaining_budget == 0

        r3 = await poller.run_once(today=day)
        assert r3.skipped_budget is True
        assert r3.fetched == 0
    finally:
        async with get_session() as session:
            await session.execute(delete(CollectorState).where(CollectorState.collector_name == "x_poller"))
            for item in sample_data:
                await session.execute(
                    delete(RawReportModel).where(
                        RawReportModel.source == "x",
                        RawReportModel.source_msg_id == item["tweet_id"],
                    )
                )


@pytest.mark.asyncio
async def test_x_poller_live_mode_parses_v2_response_with_mock_transport():
    captured_params = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_params["url"] = str(request.url)
        captured_params["auth"] = request.headers.get("authorization")
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "9001",
                        "author_id": "42",
                        "text": "Landslide in Idukki",
                        "created_at": "2026-12-02T10:00:00Z",
                        "lang": "en",
                    }
                ],
                "includes": {"users": [{"id": "42", "username": "reporter42"}]},
                "meta": {"newest_id": "9001", "result_count": 1},
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        poller = XPoller(
            dry_run=False,
            bearer_token="fake_test_token",
            max_per_day=50,
            max_per_run=10,
            http_client=client,
        )
        items, next_cursor = await poller.fetch_items(cursor="8999", limit=10)

    assert captured_params["auth"] == "Bearer fake_test_token"
    assert "since_id=8999" in captured_params["url"]
    assert "tweets/search/recent" in captured_params["url"]
    assert len(items) == 1
    assert items[0]["_includes"]["author"]["username"] == "reporter42"
    assert next_cursor == "9001"
