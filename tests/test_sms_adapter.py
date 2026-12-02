"""
tests/test_sms_adapter.py — Phase 3 SMS adapter, webhook, and sample dataset tests.
"""
from __future__ import annotations

import hashlib
import json
import os
import uuid
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select

os.environ["TESTING"] = "1"
os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://aura:aura_secret@localhost:5432/aurastream")

from ingestion.adapters.sms import SmsAdapter
from ingestion.api.main import app
from ingestion.api.rate_limiter import rate_limiter
from ingestion.api.signatures import compute_twilio_signature
from ingestion.db import get_session
from ingestion.models import OutboxEvent as OutboxModel, RawReport as RawReportModel
from shared.schemas import Modality


@pytest.fixture(autouse=True)
def _reset_rate_limiter():
    rate_limiter.reset()
    yield
    rate_limiter.reset()


def test_sms_adapter_generic_json_and_deterministic_id():
    adapter = SmsAdapter()
    payload = {
        "from": "+919000000999",
        "body": "Aluva road flooded, need help",
        "timestamp": "2026-12-02T09:15:00Z",
    }
    rep1 = adapter.to_raw_report(payload)
    rep2 = adapter.to_raw_report(payload)

    expected_hash = hashlib.sha256(b"+919000000999").hexdigest()
    assert rep1.source == "sms"
    assert rep1.user_hash == expected_hash
    assert rep1.author_hash == expected_hash
    assert rep1.user_hash != "+919000000999"
    assert rep1.modality == Modality.text
    assert rep1.text == "Aluva road flooded, need help"
    assert rep1.source_msg_id == rep2.source_msg_id
    assert rep1.channel_meta["format"] == "generic_json"


def test_sms_adapter_twilio_form_payload():
    adapter = SmsAdapter()
    payload = {
        "MessageSid": "SM999000111",
        "From": "+919000000888",
        "To": "+919000000000",
        "Body": "Wayanad roadil mannu idichil!",
        "FromState": "KL",
        "FromCountry": "IN",
    }
    rep = adapter.to_raw_report(payload)
    assert rep.source == "sms"
    assert rep.source_msg_id == "SM999000111"
    assert rep.user_hash == hashlib.sha256(b"+919000000888").hexdigest()
    assert rep.channel_meta["format"] == "twilio"
    assert rep.channel_meta["from_state"] == "KL"


def test_sms_sample_json_valid_and_has_kerala_context():
    path = Path(__file__).resolve().parent.parent / "data" / "sms_sample.json"
    records = json.loads(path.read_text(encoding="utf-8"))
    assert len(records) == 20
    adapter = SmsAdapter()
    reports = [adapter.to_raw_report(r) for r in records]
    assert all(rep.source == "sms" for rep in reports)
    assert any(r.get("is_report") is False for r in records)
    assert any(r.get("lang") == "ml-Latn" for r in records)
    # Ensure all demo numbers are clearly synthetic (+9190000...)
    assert all(r["from"].startswith("+9190000") for r in records)


@pytest.mark.asyncio
async def test_webhook_sms_generic_json_and_idempotency(monkeypatch):
    monkeypatch.delenv("SMS_WEBHOOK_SECRET", raising=False)
    monkeypatch.delenv("TWILIO_AUTH_TOKEN", raising=False)

    msg_id = f"sms_json_{uuid.uuid4().hex[:8]}"
    payload = {
        "message_id": msg_id,
        "from": "+919000000101",
        "body": "Chalakudy river overflowing near bridge",
        "timestamp": "2026-12-02T10:00:00Z",
    }

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        r1 = await client.post("/webhooks/sms", json=payload)
        assert r1.status_code == 202
        d1 = r1.json()
        assert d1["status"] == "accepted"
        assert d1["duplicate"] is False

        r2 = await client.post("/webhooks/sms", json=payload)
        assert r2.status_code == 202
        d2 = r2.json()
        assert d2["duplicate"] is True
        assert d2["report_id"] == d1["report_id"]

    async with get_session() as session:
        raw = (
            await session.execute(select(RawReportModel).where(RawReportModel.id == uuid.UUID(d1["report_id"])))
        ).scalar_one()
        assert raw.source == "sms"
        assert raw.text == "Chalakudy river overflowing near bridge"
        outboxes = (
            await session.execute(select(OutboxModel).where(OutboxModel.report_id == raw.id))
        ).scalars().all()
        assert len(outboxes) == 1


@pytest.mark.asyncio
async def test_webhook_sms_twilio_form_and_signatures(monkeypatch):
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "test_tw_sms_tok")
    monkeypatch.setenv("SMS_WEBHOOK_SECRET", "test_sms_json_sec")

    sid = f"SM_{uuid.uuid4().hex[:8]}"
    form_data = {
        "MessageSid": sid,
        "From": "+919000000202",
        "To": "+919000000000",
        "Body": "Need ambulance at Idukki town",
    }
    url = "http://test/webhooks/sms"
    sig = compute_twilio_signature(url, form_data, "test_tw_sms_tok")

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # Bad Twilio signature -> 403
        r_bad_tw = await client.post("/webhooks/sms", data=form_data, headers={"X-Twilio-Signature": "bad"})
        assert r_bad_tw.status_code == 403

        # Valid Twilio signature -> 202
        r_ok_tw = await client.post("/webhooks/sms", data=form_data, headers={"X-Twilio-Signature": sig})
        assert r_ok_tw.status_code == 202
        assert r_ok_tw.json()["duplicate"] is False

        # JSON without X-Webhook-Secret -> 401
        json_payload = {
            "message_id": f"sms_j_{uuid.uuid4().hex[:8]}",
            "from": "+919000000203",
            "body": "Fire near Ernakulam market",
            "timestamp": "2026-12-02T10:15:00Z",
        }
        r_bad_j = await client.post("/webhooks/sms", json=json_payload)
        assert r_bad_j.status_code == 401

        # JSON with valid X-Webhook-Secret -> 202
        r_ok_j = await client.post(
            "/webhooks/sms",
            json=json_payload,
            headers={"X-Webhook-Secret": "test_sms_json_sec"},
        )
        assert r_ok_j.status_code == 202
