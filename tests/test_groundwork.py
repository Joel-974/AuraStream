"""
tests/test_groundwork.py — Phase 1 Groundwork tests.

Covers:
  1. Additive RawReport fields (author_hash, source_url, event_time, channel_meta) + DB persistence.
  2. Signature helpers (Meta X-Hub-Signature-256 + hub.challenge, Twilio X-Twilio-Signature, shared secret).
  3. /webhooks/{source} router (GET challenge, POST signed + idempotent outbox write, ignored payloads, 401/403/404).
  4. Shared media downloader (retries, size limit, auth headers, cleanup).
  5. collector_state table + BaseCollector budget guard and UTC date rollover.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import uuid
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import delete, select

os.environ["TESTING"] = "1"
os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://aura:aura_secret@localhost:5432/aurastream")

from ingestion.adapters.base import ChannelAdapter
from ingestion.api.main import app
from ingestion.api.rate_limiter import rate_limiter
from ingestion.api.signatures import (
    compute_twilio_signature,
    verify_meta_challenge,
    verify_meta_signature,
    verify_shared_secret,
    verify_twilio_signature,
)
from ingestion.api.webhooks import WebhookSpec, register_webhook, unregister_webhook
from ingestion.collectors.base import BaseCollector
from ingestion.db import get_session
from ingestion.media import MediaDownloadError, MediaTooLargeError, download_media
from ingestion.models import CollectorState, OutboxEvent as OutboxModel, RawReport as RawReportModel
from shared.schemas import Modality, RawReport


@pytest.fixture(autouse=True)
def _reset_rate_limiter():
    rate_limiter.reset()
    yield
    rate_limiter.reset()


# ---------------------------------------------------------------------------
# 1. Additive RawReport schema & DB persistence
# ---------------------------------------------------------------------------

def test_raw_report_new_fields_optional_backward_compatible():
    report = RawReport(
        source="telegram",
        source_chat_id="c1",
        source_msg_id="m1",
        user_hash="uh1",
        modality=Modality.text,
        text="Flood near bridge",
        raw_payload={"text": "Flood near bridge"},
    )
    assert report.author_hash is None
    assert report.source_url is None
    assert report.event_time is None
    assert report.channel_meta is None


@pytest.mark.asyncio
async def test_ingest_persists_additive_raw_report_fields():
    msg_id = f"gw_{uuid.uuid4().hex[:8]}"
    event_ts = "2026-12-02T10:00:00+00:00"
    payload = {
        "source": "x",
        "source_chat_id": "conv_1",
        "source_msg_id": msg_id,
        "user_hash": "u_hash_1",
        "author_hash": "a_hash_1",
        "source_url": "https://x.com/i/web/status/123",
        "event_time": event_ts,
        "channel_meta": {"retweet_count": 4, "verified": False},
        "modality": "text",
        "text": "Water entering shops in Aluva",
        "raw_payload": {"tweet_id": msg_id},
    }

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post("/v1/reports", json=payload)
        assert resp.status_code == 202
        report_id = uuid.UUID(resp.json()["report_id"])

    async with get_session() as session:
        row = (
            await session.execute(select(RawReportModel).where(RawReportModel.id == report_id))
        ).scalar_one()
        assert row.author_hash == "a_hash_1"
        assert row.source_url == "https://x.com/i/web/status/123"
        assert row.event_time is not None
        assert row.channel_meta == {"retweet_count": 4, "verified": False}


# ---------------------------------------------------------------------------
# 2. Signature verification helpers
# ---------------------------------------------------------------------------

def test_meta_signature_and_challenge():
    secret = "meta_app_secret_123"
    body = b'{"object":"instagram","entry":[]}'
    digest = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()

    assert verify_meta_signature(body, f"sha256={digest}", secret) is True
    assert verify_meta_signature(body, "sha256=deadbeef", secret) is False
    assert verify_meta_signature(body, digest, secret) is False
    assert verify_meta_signature(body, None, secret) is False

    assert verify_meta_challenge("subscribe", "tok123", "chal_99", "tok123") == "chal_99"
    assert verify_meta_challenge("subscribe", "wrong", "chal_99", "tok123") is None
    assert verify_meta_challenge("unsubscribe", "tok123", "chal_99", "tok123") is None


def test_twilio_signature_helper():
    auth_token = "twilio_secret_token"
    url = "https://example.com/webhooks/sms"
    params = {"From": "+919999999999", "Body": "Flood help", "MessageSid": "SM123"}
    sig = compute_twilio_signature(url, params, auth_token)

    assert verify_twilio_signature(url, params, sig, auth_token) is True
    assert verify_twilio_signature(url, {"From": "+9100", "Body": "Flood help"}, sig, auth_token) is False
    assert verify_twilio_signature(url, params, "bad-sig", auth_token) is False


def test_shared_secret_helper():
    assert verify_shared_secret("my-secret", "my-secret") is True
    assert verify_shared_secret("wrong", "my-secret") is False
    assert verify_shared_secret(None, "my-secret") is False


# ---------------------------------------------------------------------------
# 3. /webhooks/{source} router
# ---------------------------------------------------------------------------

class _DummyWebhookAdapter(ChannelAdapter):
    def __init__(self, source_name: str = "dummy"):
        self._source = source_name

    @property
    def source(self) -> str:
        return self._source

    def to_raw_report(self, platform_payload: dict[str, Any]) -> RawReport:
        msg_id = str(platform_payload["id"])
        sender = str(platform_payload.get("sender", "anon"))
        user_hash = hashlib.sha256(sender.encode("utf-8")).hexdigest()
        return RawReport(
            source=self._source,
            source_chat_id=user_hash[:16],
            source_msg_id=msg_id,
            user_hash=user_hash,
            author_hash=user_hash,
            modality=Modality.text,
            text=platform_payload.get("text"),
            channel_meta={"adapter": "dummy"},
            raw_payload=platform_payload,
        )


@pytest.mark.asyncio
async def test_webhook_router_unknown_source_returns_404():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post("/webhooks/nonexistent_channel", json={"hello": "world"})
        assert resp.status_code == 404


@pytest.mark.asyncio
async def test_webhook_router_shared_secret_and_idempotency(monkeypatch):
    source_name = f"wh_test_{uuid.uuid4().hex[:6]}"
    monkeypatch.setenv("TEST_WH_SECRET", "super_secret_xyz")
    register_webhook(
        WebhookSpec(
            source=source_name,
            scheme="shared_secret",
            secret_env="TEST_WH_SECRET",
            allow_unsigned_when_unconfigured=False,
            adapter=_DummyWebhookAdapter(source_name),
        )
    )
    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            payload = {"id": f"m_{uuid.uuid4().hex[:8]}", "sender": "user_1", "text": "Bridge washed out"}

            # Missing secret -> 401
            r_unauth = await client.post(f"/webhooks/{source_name}", json=payload)
            assert r_unauth.status_code == 401

            # Valid secret -> 202 + outbox
            r_ok = await client.post(
                f"/webhooks/{source_name}",
                json=payload,
                headers={"X-Webhook-Secret": "super_secret_xyz"},
            )
            assert r_ok.status_code == 202
            body1 = r_ok.json()
            assert body1["status"] == "accepted"
            assert body1["duplicate"] is False

            # Duplicate -> 202 duplicate=True, single outbox event
            r_dup = await client.post(
                f"/webhooks/{source_name}",
                json=payload,
                headers={"X-Webhook-Secret": "super_secret_xyz"},
            )
            assert r_dup.status_code == 202
            body2 = r_dup.json()
            assert body2["duplicate"] is True
            assert body2["report_id"] == body1["report_id"]

        async with get_session() as session:
            events = (
                await session.execute(
                    select(OutboxModel).where(OutboxModel.report_id == uuid.UUID(body1["report_id"]))
                )
            ).scalars().all()
            assert len(events) == 1
    finally:
        unregister_webhook(source_name)


@pytest.mark.asyncio
async def test_webhook_router_meta_challenge_and_twilio_form(monkeypatch):
    meta_src = f"wh_meta_{uuid.uuid4().hex[:6]}"
    twilio_src = f"wh_tw_{uuid.uuid4().hex[:6]}"
    monkeypatch.setenv("TEST_META_VERIFY", "verify_tok_1")
    monkeypatch.setenv("TEST_META_SECRET", "app_sec_1")
    monkeypatch.setenv("TEST_TWILIO_TOKEN", "tw_tok_1")

    register_webhook(
        WebhookSpec(
            source=meta_src,
            scheme="meta",
            secret_env="TEST_META_SECRET",
            verify_token_env="TEST_META_VERIFY",
            allow_unsigned_when_unconfigured=False,
            handler=lambda req, raw, data: None if data.get("ignore") else _DummyWebhookAdapter(meta_src).to_raw_report(data),
        )
    )
    register_webhook(
        WebhookSpec(
            source=twilio_src,
            scheme="twilio",
            secret_env="TEST_TWILIO_TOKEN",
            allow_unsigned_when_unconfigured=False,
            handler=lambda req, raw, data: _DummyWebhookAdapter(twilio_src).to_raw_report(
                {"id": data["MessageSid"], "sender": data["From"], "text": data["Body"]}
            ),
        )
    )

    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            # Meta GET handshake
            g_ok = await client.get(
                f"/webhooks/{meta_src}",
                params={"hub.mode": "subscribe", "hub.verify_token": "verify_tok_1", "hub.challenge": "98765"},
            )
            assert g_ok.status_code == 200
            assert g_ok.text == "98765"

            g_bad = await client.get(
                f"/webhooks/{meta_src}",
                params={"hub.mode": "subscribe", "hub.verify_token": "wrong", "hub.challenge": "98765"},
            )
            assert g_bad.status_code == 403

            # Meta signed POST ignored event -> 200
            ignore_bytes = json.dumps({"ignore": True}).encode("utf-8")
            sig_ignore = "sha256=" + hmac.new(b"app_sec_1", ignore_bytes, hashlib.sha256).hexdigest()
            p_ign = await client.post(
                f"/webhooks/{meta_src}",
                content=ignore_bytes,
                headers={"Content-Type": "application/json", "X-Hub-Signature-256": sig_ignore},
            )
            assert p_ign.status_code == 200
            assert p_ign.json()["status"] == "ignored"

            # Twilio signed form POST -> 202
            form_params = {
                "MessageSid": f"SM_{uuid.uuid4().hex[:8]}",
                "From": "+919876543210",
                "Body": "Need ambulance at Kochi Metro",
            }
            tw_url = f"http://test/webhooks/{twilio_src}"
            tw_sig = compute_twilio_signature(tw_url, form_params, "tw_tok_1")
            p_tw = await client.post(
                f"/webhooks/{twilio_src}",
                data=form_params,
                headers={"X-Twilio-Signature": tw_sig},
            )
            assert p_tw.status_code == 202

            p_tw_bad = await client.post(
                f"/webhooks/{twilio_src}",
                data=form_params,
                headers={"X-Twilio-Signature": "invalid"},
            )
            assert p_tw_bad.status_code == 403
    finally:
        unregister_webhook(meta_src)
        unregister_webhook(twilio_src)


# ---------------------------------------------------------------------------
# 4. Shared media downloader
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_media_downloader_retries_auth_and_size_limit(tmp_path: Path):
    attempts = {"count": 0}
    seen_auth = {"header": None}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/flaky.wav":
            seen_auth["header"] = request.headers.get("authorization")
            attempts["count"] += 1
            if attempts["count"] == 1:
                return httpx.Response(503, content=b"try again")
            return httpx.Response(200, content=b"RIFFWAVE_DATA", headers={"content-type": "audio/wav"})
        if request.url.path == "/toolarge.bin":
            return httpx.Response(200, content=b"X" * 50, headers={"content-type": "application/octet-stream"})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        out = await download_media(
            "https://media.local/flaky.wav",
            tmp_path,
            headers={"Authorization": "Bearer secret123"},
            max_bytes=1024,
            max_retries=3,
            backoff_base=0.01,
            client=client,
        )
        assert out.exists()
        assert out.suffix == ".wav"
        assert out.read_bytes() == b"RIFFWAVE_DATA"
        assert attempts["count"] == 2
        assert seen_auth["header"] == "Bearer secret123"

        with pytest.raises(MediaTooLargeError):
            await download_media(
                "https://media.local/toolarge.bin",
                tmp_path,
                max_bytes=10,
                max_retries=2,
                backoff_base=0.01,
                client=client,
            )
        assert not list(tmp_path.glob("*.part"))

        with pytest.raises(MediaDownloadError):
            await download_media(
                "https://media.local/missing.jpg",
                tmp_path,
                max_retries=3,
                backoff_base=0.01,
                client=client,
            )


# ---------------------------------------------------------------------------
# 5. collector_state & BaseCollector budget guard
# ---------------------------------------------------------------------------

class _StubCollector(BaseCollector):
    def __init__(self, name: str, items: list[dict[str, Any]], max_per_day: int = 3, max_per_run: int = 2):
        super().__init__(max_per_day=max_per_day, max_per_run=max_per_run)
        self._name = name
        self._items = items
        self.fetch_calls = 0

    @property
    def collector_name(self) -> str:
        return self._name

    @property
    def source(self) -> str:
        return "x"

    async def fetch_items(self, cursor: str | None, limit: int) -> tuple[list[dict[str, Any]], str | None]:
        self.fetch_calls += 1
        start = int(cursor) if cursor is not None else 0
        batch = self._items[start : start + limit]
        next_cursor = str(start + len(batch)) if batch else cursor
        return batch, next_cursor

    def adapt_item(self, item: dict[str, Any]) -> RawReport | None:
        uid = hashlib.sha256(str(item["id"]).encode()).hexdigest()
        return RawReport(
            source="x",
            source_chat_id=item["id"],
            source_msg_id=item["id"],
            user_hash=uid,
            modality=Modality.text,
            text=item["text"],
            raw_payload=item,
        )


@pytest.mark.asyncio
async def test_collector_state_cursor_budget_guard_and_rollover():
    cname = f"test_col_{uuid.uuid4().hex[:8]}"
    items = [
        {"id": f"tw_{cname}_{i}", "text": f"Disaster post {i}"}
        for i in range(6)
    ]
    collector = _StubCollector(cname, items, max_per_day=3, max_per_run=2)
    day1 = date(2026, 12, 2)
    day2 = day1 + timedelta(days=1)

    try:
        # Run 1: fetches 2 (remaining budget 1)
        r1 = await collector.run_once(today=day1)
        assert r1.fetched == 2
        assert r1.accepted == 2
        assert r1.cursor == "2"
        assert r1.remaining_budget == 1
        assert r1.skipped_budget is False

        # Run 2: capped by remaining budget -> fetches 1 (remaining 0)
        r2 = await collector.run_once(today=day1)
        assert r2.fetched == 1
        assert r2.accepted == 1
        assert r2.cursor == "3"
        assert r2.remaining_budget == 0
        assert r2.skipped_budget is False

        # Run 3 same day: budget exhausted -> skipped_budget=True, fetch_items NOT called
        calls_before = collector.fetch_calls
        r3 = await collector.run_once(today=day1)
        assert r3.skipped_budget is True
        assert r3.fetched == 0
        assert collector.fetch_calls == calls_before

        # Run 4 next UTC day: daily counter resets -> fetches 2 more starting from cursor "3"
        r4 = await collector.run_once(today=day2)
        assert r4.skipped_budget is False
        assert r4.fetched == 2
        assert r4.cursor == "5"
        assert r4.remaining_budget == 1
    finally:
        async with get_session() as session:
            await session.execute(delete(CollectorState).where(CollectorState.collector_name == cname))
            for it in items:
                await session.execute(
                    delete(RawReportModel).where(
                        RawReportModel.source == "x",
                        RawReportModel.source_msg_id == it["id"],
                    )
                )
