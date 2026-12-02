"""
tests/test_instagram_adapter.py — Phase 5 Instagram Messaging webhook & adapter tests.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import uuid
from pathlib import Path
from unittest.mock import patch

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select

os.environ["TESTING"] = "1"
os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://aura:aura_secret@localhost:5432/aurastream")

from ingestion.adapters.instagram import InstagramAdapter, is_ignored_messaging_event
from ingestion.api.main import app
from ingestion.api.rate_limiter import rate_limiter
from ingestion.db import get_session
from ingestion.models import OutboxEvent as OutboxModel, RawReport as RawReportModel
from shared.schemas import Modality


def _sign_meta(body: bytes, secret: str) -> str:
    return "sha256=" + hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()


@pytest.fixture(autouse=True)
def _reset_rate_limiter():
    rate_limiter.reset()
    yield
    rate_limiter.reset()


def test_instagram_adapter_parses_text_image_and_ignores_echo_read():
    adapter = InstagramAdapter()

    text_envelope = {
        "object": "instagram",
        "entry": [
            {
                "id": "17841400000000001",
                "messaging": [
                    {
                        "sender": {"id": "ig_user_1"},
                        "recipient": {"id": "17841400000000001"},
                        "timestamp": 1740000000123,
                        "message": {"mid": "mid_1", "text": "Flood water rising in Fort Kochi"},
                    },
                    {
                        "sender": {"id": "17841400000000001"},
                        "recipient": {"id": "ig_user_1"},
                        "timestamp": 1740000001000,
                        "message": {"mid": "mid_echo", "text": "Bot reply", "is_echo": True},
                    },
                    {
                        "sender": {"id": "ig_user_1"},
                        "recipient": {"id": "17841400000000001"},
                        "timestamp": 1740000002000,
                        "read": {"watermark": 1740000001000},
                    },
                ],
            }
        ],
    }

    reports = adapter.parse_webhook_events(text_envelope)
    assert len(reports) == 1
    rep = reports[0]
    expected_hash = hashlib.sha256(b"ig_user_1").hexdigest()
    assert rep.source == "instagram"
    assert rep.source_msg_id == "mid_1"
    assert rep.user_hash == expected_hash
    assert rep.author_hash == expected_hash
    assert rep.modality == Modality.text
    assert rep.event_time is not None

    assert is_ignored_messaging_event({"message": {"mid": "e", "is_echo": True}}) is True
    assert is_ignored_messaging_event({"read": {"watermark": 123}}) is True


@pytest.mark.asyncio
async def test_webhook_instagram_get_verify_and_signed_post_flow(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("INSTAGRAM_VERIFY_TOKEN", "ig_verify_tok")
    monkeypatch.setenv("INSTAGRAM_APP_SECRET", "ig_app_sec")
    monkeypatch.setenv("MEDIA_IMAGES_DIR", str(tmp_path))

    sample_img = Path(__file__).resolve().parent.parent / "media" / "images" / "sample_flood_car.jpg"
    downloaded_copy = tmp_path / "ig_flood.jpg"
    downloaded_copy.write_bytes(sample_img.read_bytes())

    async def fake_download(url, dest_dir, **kwargs):
        assert url == "https://ig.local/flood.jpg"
        return downloaded_copy

    mid_text = f"ig_txt_{uuid.uuid4().hex[:8]}"
    mid_img = f"ig_img_{uuid.uuid4().hex[:8]}"

    text_payload = json.dumps(
        {
            "object": "instagram",
            "entry": [
                {
                    "id": "17841400000000001",
                    "messaging": [
                        {
                            "sender": {"id": "90001"},
                            "recipient": {"id": "17841400000000001"},
                            "timestamp": 1740000000000,
                            "message": {"mid": mid_text, "text": "Aluva bridge underwater!"},
                        }
                    ],
                }
            ],
        }
    ).encode("utf-8")

    img_payload = json.dumps(
        {
            "object": "instagram",
            "entry": [
                {
                    "id": "17841400000000001",
                    "messaging": [
                        {
                            "sender": {"id": "90002"},
                            "recipient": {"id": "17841400000000001"},
                            "timestamp": 1740000001000,
                            "message": {
                                "mid": mid_img,
                                "text": "Cars submerged",
                                "attachments": [{"type": "image", "payload": {"url": "https://ig.local/flood.jpg"}}],
                            },
                        }
                    ],
                }
            ],
        }
    ).encode("utf-8")

    echo_and_read_payload = json.dumps(
        {
            "object": "instagram",
            "entry": [
                {
                    "id": "17841400000000001",
                    "messaging": [
                        {
                            "sender": {"id": "17841400000000001"},
                            "recipient": {"id": "90001"},
                            "timestamp": 1740000002000,
                            "message": {"mid": "echo_1", "text": "Echo", "is_echo": True},
                        },
                        {
                            "sender": {"id": "90001"},
                            "recipient": {"id": "17841400000000001"},
                            "timestamp": 1740000003000,
                            "read": {"watermark": 1740000001000},
                        },
                    ],
                }
            ],
        }
    ).encode("utf-8")

    transport = ASGITransport(app=app)
    with patch("ingestion.api.webhooks.download_media", side_effect=fake_download):
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. GET verification
            g_ok = await client.get(
                "/webhooks/instagram",
                params={"hub.mode": "subscribe", "hub.verify_token": "ig_verify_tok", "hub.challenge": "ch_42"},
            )
            assert g_ok.status_code == 200
            assert g_ok.text == "ch_42"

            g_bad = await client.get(
                "/webhooks/instagram",
                params={"hub.mode": "subscribe", "hub.verify_token": "bad_tok", "hub.challenge": "ch_42"},
            )
            assert g_bad.status_code == 403

            # 2. Invalid signature -> 403
            r_bad_sig = await client.post(
                "/webhooks/instagram",
                content=text_payload,
                headers={"Content-Type": "application/json", "X-Hub-Signature-256": "sha256=deadbeef"},
            )
            assert r_bad_sig.status_code == 403

            # 3. Signed text DM -> 202 + idempotency
            r_txt = await client.post(
                "/webhooks/instagram",
                content=text_payload,
                headers={"Content-Type": "application/json", "X-Hub-Signature-256": _sign_meta(text_payload, "ig_app_sec")},
            )
            assert r_txt.status_code == 202
            d_txt = r_txt.json()
            assert d_txt["duplicate"] is False

            r_txt_dup = await client.post(
                "/webhooks/instagram",
                content=text_payload,
                headers={"Content-Type": "application/json", "X-Hub-Signature-256": _sign_meta(text_payload, "ig_app_sec")},
            )
            assert r_txt_dup.status_code == 202
            assert r_txt_dup.json()["duplicate"] is True

            # 4. Signed image DM -> 202 + downloaded local media_path
            r_img = await client.post(
                "/webhooks/instagram",
                content=img_payload,
                headers={"Content-Type": "application/json", "X-Hub-Signature-256": _sign_meta(img_payload, "ig_app_sec")},
            )
            assert r_img.status_code == 202
            img_id = uuid.UUID(r_img.json()["report_id"])

            # 5. Signed echo + read receipt -> 200 ignored
            r_ign = await client.post(
                "/webhooks/instagram",
                content=echo_and_read_payload,
                headers={
                    "Content-Type": "application/json",
                    "X-Hub-Signature-256": _sign_meta(echo_and_read_payload, "ig_app_sec"),
                },
            )
            assert r_ign.status_code == 200
            assert r_ign.json()["status"] == "ignored"

    async with get_session() as session:
        img_row = (
            await session.execute(select(RawReportModel).where(RawReportModel.id == img_id))
        ).scalar_one()
        assert img_row.source == "instagram"
        assert img_row.modality == "image"
        assert img_row.media_path == str(downloaded_copy)
        assert img_row.source_url == "https://ig.local/flood.jpg"

        outboxes = (
            await session.execute(select(OutboxModel).where(OutboxModel.report_id == uuid.UUID(d_txt["report_id"])))
        ).scalars().all()
        assert len(outboxes) == 1
