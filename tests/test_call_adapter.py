"""
tests/test_call_adapter.py — Phase 4 Call adapter, /webhooks/call, and worker audio reuse tests.
"""
from __future__ import annotations

import hashlib
import io
import os
import uuid
import wave
from pathlib import Path
from unittest.mock import patch

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select

os.environ["TESTING"] = "1"
os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://aura:aura_secret@localhost:5432/aurastream")

from ingestion.adapters.call import CallAdapter
from ingestion.api.main import app
from ingestion.api.rate_limiter import rate_limiter
from ingestion.bus import event_bus
from ingestion.db import get_session
from ingestion.models import ExtractedDetails, OutboxEvent as OutboxModel, RawReport as RawReportModel
from ingestion.worker.extract import RawExtraction
from ingestion.worker.main import process_event
from ingestion.worker.transcribe import resolve_whisper_language
from shared.schemas import IncidentType, Modality


def _make_wav_bytes(duration_ms: int = 100) -> bytes:
    buf = io.BytesIO()
    sample_rate = 16000
    n_frames = int(sample_rate * duration_ms / 1000)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * n_frames)
    return buf.getvalue()


@pytest.fixture(autouse=True)
def _reset_rate_limiter():
    rate_limiter.reset()
    yield
    rate_limiter.reset()


def test_call_adapter_callback_and_upload():
    adapter = CallAdapter()
    cb_report = adapter.to_raw_report(
        {
            "caller": "+919000000301",
            "recording_url": "https://recordings.example.com/rec_1.wav",
            "duration": 14.5,
            "call_id": "CA_001",
            "media_path": "/tmp/rec_1.wav",
        }
    )
    expected_hash = hashlib.sha256(b"+919000000301").hexdigest()
    assert cb_report.source == "call"
    assert cb_report.source_msg_id == "CA_001"
    assert cb_report.user_hash == expected_hash
    assert cb_report.author_hash == expected_hash
    assert cb_report.modality == Modality.audio
    assert cb_report.media_path == "/tmp/rec_1.wav"
    assert cb_report.source_url == "https://recordings.example.com/rec_1.wav"
    assert cb_report.channel_meta["duration_secs"] == 14.5


def test_whisper_language_resolution(monkeypatch):
    monkeypatch.delenv("WHISPER_LANGUAGE", raising=False)
    assert resolve_whisper_language() == "en"
    monkeypatch.setenv("WHISPER_LANGUAGE", "auto")
    assert resolve_whisper_language() is None
    monkeypatch.setenv("WHISPER_LANGUAGE", "ml")
    assert resolve_whisper_language() == "ml"
    assert resolve_whisper_language("auto") is None


@pytest.mark.asyncio
async def test_webhook_call_direct_audio_upload_and_idempotency(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MEDIA_AUDIO_DIR", str(tmp_path))
    monkeypatch.delenv("CALL_WEBHOOK_SECRET", raising=False)
    monkeypatch.delenv("TWILIO_AUTH_TOKEN", raising=False)

    wav_bytes = _make_wav_bytes()
    call_id = f"call_up_{uuid.uuid4().hex[:8]}"
    transport = ASGITransport(app=app)

    async with AsyncClient(transport=transport, base_url="http://test") as client:
        r1 = await client.post(
            "/webhooks/call",
            data={"caller": "+919000000302", "duration": "1.2", "call_id": call_id},
            files={"audio": ("distress.wav", wav_bytes, "audio/wav")},
        )
        assert r1.status_code == 202
        d1 = r1.json()
        assert d1["duplicate"] is False

        r2 = await client.post(
            "/webhooks/call",
            data={"caller": "+919000000302", "duration": "1.2", "call_id": call_id},
            files={"audio": ("distress.wav", wav_bytes, "audio/wav")},
        )
        assert r2.status_code == 202
        d2 = r2.json()
        assert d2["duplicate"] is True
        assert d2["report_id"] == d1["report_id"]

    async with get_session() as session:
        raw = (
            await session.execute(select(RawReportModel).where(RawReportModel.id == uuid.UUID(d1["report_id"])))
        ).scalar_one()
        assert raw.source == "call"
        assert raw.modality == "audio"
        assert raw.media_path is not None
        assert Path(raw.media_path).is_file()
        assert raw.channel_meta["upload_mode"] == "direct_upload"
        assert raw.channel_meta["duration_secs"] == 1.2


@pytest.mark.asyncio
async def test_webhook_call_provider_callback_downloads_audio_and_reuses_worker(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MEDIA_AUDIO_DIR", str(tmp_path))
    monkeypatch.delenv("CALL_WEBHOOK_SECRET", raising=False)
    monkeypatch.delenv("TWILIO_AUTH_TOKEN", raising=False)

    fake_downloaded = tmp_path / "downloaded_rec.wav"
    fake_downloaded.write_bytes(_make_wav_bytes())

    async def fake_download(url, dest_dir, **kwargs):
        assert url == "https://provider.local/calls/rec_abc.wav"
        return fake_downloaded

    call_id = f"call_cb_{uuid.uuid4().hex[:8]}"
    transport = ASGITransport(app=app)

    with patch("ingestion.api.webhooks.download_media", side_effect=fake_download):
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/webhooks/call",
                json={
                    "caller": "+919000000303",
                    "recording_url": "https://provider.local/calls/rec_abc.wav",
                    "duration": 18,
                    "call_id": call_id,
                },
            )
            assert resp.status_code == 202
            report_id = uuid.UUID(resp.json()["report_id"])

    # Verify worker reuses existing transcribe_audio() pipeline with zero worker changes
    async with get_session() as session:
        ob = (
            await session.execute(select(OutboxModel).where(OutboxModel.report_id == report_id))
        ).scalar_one()
        event = {
            "id": ob.id,
            "report_id": ob.report_id,
            "topic": ob.topic,
            "payload": ob.payload,
            "attempts": ob.attempts,
        }

    mock_extraction = RawExtraction(
        is_report=True,
        incident_type=IncidentType.flood,
        location_text="Aluva",
        people_affected=3,
        urgency_cues=["trapped"],
        language="en",
    )

    with (
        patch("ingestion.worker.transcribe.transcribe_audio", return_value=("Water rising in Aluva, 3 trapped", "en")) as mock_stt,
        patch("ingestion.worker.main.extract_details", return_value=(mock_extraction, "mock-llm", "v1")),
    ):
        ok = await process_event(event)
        assert ok is True
        mock_stt.assert_called_once_with(str(fake_downloaded))

    async with get_session() as session:
        ext = (
            await session.execute(select(ExtractedDetails).where(ExtractedDetails.report_id == report_id))
        ).scalar_one()
        assert ext.transcript == "Water rising in Aluva, 3 trapped"
        assert ext.incident_type == "flood"
