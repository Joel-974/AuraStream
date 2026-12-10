"""
tests/test_demo.py — End-to-end verification of scripts/demo.py across all 5 channels.
"""
from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pytest

os.environ["TESTING"] = "1"
os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://aura:aura_secret@localhost:5432/aurastream")

from ingestion.worker.extract import RawExtraction
from scripts.demo import run_demo
from shared.schemas import IncidentType


@pytest.mark.asyncio
async def test_demo_runs_all_five_channels_and_renders_summary(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MEDIA_AUDIO_DIR", str(tmp_path / "audio"))
    monkeypatch.setenv("MEDIA_IMAGES_DIR", str(tmp_path / "images"))
    monkeypatch.delenv("SMS_WEBHOOK_SECRET", raising=False)
    monkeypatch.delenv("CALL_WEBHOOK_SECRET", raising=False)
    monkeypatch.delenv("TWILIO_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("INSTAGRAM_APP_SECRET", raising=False)
    monkeypatch.delenv("META_APP_SECRET", raising=False)

    async def fake_extract(text: str, *, model: str | None = None, client=None):
        return (
            RawExtraction(
                is_report=True,
                incident_type=IncidentType.flood,
                location_text="Aluva",
                people_affected=3,
                urgency_cues=["trapped"],
                language="en",
            ),
            "mock-llm",
            "v1",
        )

    with (
        patch("ingestion.worker.transcribe.transcribe_audio", return_value=("Flood near Aluva market", "en")),
        patch("ingestion.worker.vision.caption_image", return_value=("Cars partially submerged in flood water", "moondream")),
        patch("ingestion.worker.main.extract_details", side_effect=fake_extract),
    ):
        rows = await run_demo(in_process=True, run_worker_inline=True)

    sources = {r["source"] for r in rows}
    assert sources == {"telegram", "x", "sms", "call", "instagram"}
    assert len(rows) == 6  # 1 tg + 1 x + 1 sms + 1 call + 2 instagram (text + image)
    assert all(r["is_report"] is True for r in rows)
    assert all(r["incident_type"] == "flood" for r in rows)
