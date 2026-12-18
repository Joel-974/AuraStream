"""
tests/test_fusion_fastapi.py — FastAPI Integration Tests for Four-Modality Fusion.

Note: Database sessions and AI model calls are mocked; these tests verify FastAPI
routing, validation, auth, sanitization, persistence integration, OpenAPI docs,
and error handling without claiming live Postgres/Ollama integration.
"""
from __future__ import annotations

import os
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

os.environ["TESTING"] = "1"
os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://aura:aura_secret@localhost:5432/aurastream")

from database.async_repository import AsyncDecisionRepository
from fusion import FusionStatus, ModalityName, MultimodalFusionEngine, VideoFramePrediction, VideoPredictionInput
from ingestion.api.main import app
from ingestion.api.rate_limiter import rate_limiter
from ingestion.api.routes import ReportResponse
from ingestion.models import ExtractedDetails, FusionAssessmentRecord, Incident, OutboxEvent, RawReport
from ingestion.worker import main as worker_main
from ingestion.worker.extract import RawExtraction
from shared.schemas import IncidentType, ReportStatus


@pytest.fixture(autouse=True)
def _reset_rate_limiter_and_env(monkeypatch, tmp_path: Path):
    rate_limiter.reset()
    monkeypatch.delenv("AURASTREAM_API_KEY", raising=False)
    monkeypatch.setattr("fusion.router.MEDIA_IMAGES_DIR", tmp_path / "images")
    monkeypatch.setattr("fusion.router.MEDIA_AUDIO_DIR", tmp_path / "audio")
    yield
    rate_limiter.reset()


def _fake_session_ctx():
    mock_session = AsyncMock()
    mock_session.add = MagicMock()
    exec_result = MagicMock()
    exec_result.scalar_one_or_none.return_value = None
    mock_session.execute.return_value = exec_result

    @asynccontextmanager
    async def ctx():
        yield mock_session

    return ctx, mock_session


# ---------------------------------------------------------------------------
# 1–4. Submit Text, Image, Audio, and Video reports
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_submit_text_report_returns_202_and_queues_async():
    ctx, _ = _fake_session_ctx()
    captured: list = []

    async def fake_persist(raw_report, session):
        captured.append(raw_report)
        return ReportResponse(status="accepted", report_id=raw_report.id, duplicate=False)

    transport = ASGITransport(app=app)
    with (
        patch("fusion.router.get_session", ctx),
        patch("fusion.router.persist_raw_report", side_effect=fake_persist),
    ):
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/api/v1/reports",
                json={
                    "source": "web_app",
                    "source_chat_id": "portal_1",
                    "source_msg_id": "msg_text_1",
                    "user_id": "citizen-100",
                    "text": "Flash flood near Aluva market, 4 trapped!",
                    "lat": 10.1004,
                    "lon": 76.3570,
                    "incident_type": "flood",
                },
            )

    assert resp.status_code == 202
    body = resp.json()
    assert body["submission_status"] == "accepted"
    assert body["processing_status"] == "received"
    assert body["accepted_modalities"] == ["text"]
    assert body["duplicate"] is False
    assert len(captured) == 1
    assert captured[0].modality.value == "text"
    # Raw user_id must be SHA-256 hashed
    assert captured[0].user_hash != "citizen-100"
    assert len(captured[0].user_hash) == 64


@pytest.mark.asyncio
async def test_submit_image_report_multipart_validates_and_queues(tmp_path: Path):
    ctx, _ = _fake_session_ctx()
    captured: list = []

    async def fake_persist(raw_report, session):
        captured.append(raw_report)
        return ReportResponse(status="accepted", report_id=raw_report.id, duplicate=False)

    jpeg_bytes = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9"
    transport = ASGITransport(app=app)
    with (
        patch("fusion.router.get_session", ctx),
        patch("fusion.router.persist_raw_report", side_effect=fake_persist),
    ):
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/api/v1/reports",
                data={"text": "Flooded street in Aluva", "lat": "10.1004", "lon": "76.3570"},
                files={"image": ("flood_photo.jpg", jpeg_bytes, "image/jpeg")},
            )

    assert resp.status_code == 202
    body = resp.json()
    assert set(body["accepted_modalities"]) == {"text", "image"}
    assert captured[0].modality.value == "image"
    assert captured[0].media_path is not None
    assert Path(captured[0].media_path).exists()
    # Original filename must NOT be trusted directly on disk
    assert Path(captured[0].media_path).name != "flood_photo.jpg"


@pytest.mark.asyncio
async def test_submit_audio_report_multipart_queues():
    ctx, _ = _fake_session_ctx()
    captured: list = []

    async def fake_persist(raw_report, session):
        captured.append(raw_report)
        return ReportResponse(status="accepted", report_id=raw_report.id, duplicate=False)

    wav_bytes = b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00"
    transport = ASGITransport(app=app)
    with (
        patch("fusion.router.get_session", ctx),
        patch("fusion.router.persist_raw_report", side_effect=fake_persist),
    ):
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/api/v1/reports",
                files={"audio": ("call_01.wav", wav_bytes, "audio/wav")},
            )

    assert resp.status_code == 202
    body = resp.json()
    assert body["accepted_modalities"] == ["audio"]
    assert captured[0].modality.value == "audio"


@pytest.mark.asyncio
async def test_submit_video_raw_returns_501_and_structured_video_prediction_succeeds():
    ctx, _ = _fake_session_ctx()
    captured: list = []

    async def fake_persist(raw_report, session):
        captured.append(raw_report)
        return ReportResponse(status="accepted", report_id=raw_report.id, duplicate=False)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Raw binary video upload is unsupported -> honest 501
        resp_bin = await client.post(
            "/api/v1/reports",
            files={"video": ("clip.mp4", b"\x00\x00\x00\x18ftypmp42", "video/mp4")},
        )
        assert resp_bin.status_code == 501
        assert "not implemented" in resp_bin.json()["detail"].lower()

        # 2. video_url / modality="video" without video_prediction -> honest 501
        resp_url = await client.post(
            "/api/v1/reports",
            json={"video_url": "https://example.com/clip.mp4", "modalities": ["video"]},
        )
        assert resp_url.status_code == 501

    # 3. Structured VideoPredictionInput paired with text -> accepted cleanly
    rid = uuid.uuid4()
    video_payload = VideoPredictionInput(
        report_id=str(rid),
        video_id="vid_api_1",
        frames=[
            VideoFramePrediction(
                frame_index=0,
                timestamp_secs=0.0,
                status="ok",
                is_report=True,
                incident_type="flood",
                visual_evidence="Water rising on street",
            )
        ],
    ).model_dump(mode="json")

    with (
        patch("fusion.router.get_session", ctx),
        patch("fusion.router.persist_raw_report", side_effect=fake_persist),
    ):
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp_ok = await client.post(
                "/api/v1/reports",
                json={
                    "report_id": str(rid),
                    "text": "Flood video report from Aluva",
                    "video_prediction": video_payload,
                },
            )

    assert resp_ok.status_code == 202
    assert set(resp_ok.json()["accepted_modalities"]) == {"text", "video"}
    assert "video_prediction" in captured[0].channel_meta


# ---------------------------------------------------------------------------
# 5–7. Retrieval endpoints: fusion assessment, modalities, fusion-status
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_retrieve_incident_fusion_modalities_and_status():
    ctx, _ = _fake_session_ctx()
    report_id = uuid.uuid4()
    incident_id = uuid.uuid4()
    now = datetime.now(timezone.utc)

    assessment = MultimodalFusionEngine().fuse(
        str(report_id),
        [
            {
                "report_id": str(report_id),
                "modality": "text",
                "is_report": True,
                "incident_type": "flood",
                "location_text": "Aluva",
                "people_affected": 4,
                "urgency_cues": ["trapped"],
                "evidence_text": "Water entering houses in Aluva",
            },
            {
                "report_id": str(report_id),
                "modality": "image",
                "source_id": "/var/private/uploads/secret_dir/photo_01.jpg",
                "is_report": True,
                "incident_type": "flood",
                "location_text": "Aluva",
                "evidence_text": "Submerged cars in Aluva",
            },
        ],
    )
    fusion_row = FusionAssessmentRecord(
        id=assessment.assessment_id,
        report_id=report_id,
        incident_id=incident_id,
        is_report=True,
        incident_type="flood",
        fusion_status=FusionStatus.unanimous_agreement.value,
        fusion_strategy=assessment.fusion_strategy,
        modality_agreement_ratio=1.0,
        requires_human_review=True,
        conflict_detected=False,
        location_conflict=False,
        assessment_payload=assessment.model_dump(mode="json"),
        created_at=now,
        updated_at=now,
    )
    raw_row = RawReport(
        id=report_id,
        source="api",
        source_chat_id="c1",
        source_msg_id="m1",
        user_hash="u_hash",
        received_at=now,
        modality="image",
        text="Water entering houses in Aluva",
        media_path="/var/private/uploads/secret_dir/photo_01.jpg",
        raw_payload={},
        status="done",
        incident_id=incident_id,
    )

    transport = ASGITransport(app=app)
    with (
        patch("fusion.router.get_session", ctx),
        patch.object(
            AsyncDecisionRepository,
            "get_fusion_assessments_by_incident",
            AsyncMock(return_value=[fusion_row]),
        ),
        patch.object(
            AsyncDecisionRepository,
            "get_report_fusion_bundle",
            AsyncMock(return_value=(raw_row, [], fusion_row, None)),
        ),
    ):
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            r_fusion = await client.get(f"/api/v1/incidents/{incident_id}/fusion")
            r_mods = await client.get(f"/api/v1/reports/{report_id}/modalities")
            r_status = await client.get(f"/api/v1/reports/{report_id}/fusion-status")

    assert r_fusion.status_code == 200
    f_body = r_fusion.json()
    assert f_body["incident_id"] == str(incident_id)
    assert f_body["unified_incident_category"] == "flood"
    assert f_body["fusion_status"] == "unanimous_agreement"
    assert set(f_body["supporting_modalities"]) == {"text", "image"}
    assert f_body["calibrated_confidence"] is None
    # Internal filesystem path must NEVER leak
    assert "/var/private/uploads" not in r_fusion.text
    assert f_body["available_evidence"]["image"]["source_filename"] == "photo_01.jpg"

    assert r_mods.status_code == 200
    m_body = r_mods.json()
    assert m_body["report_id"] == str(report_id)
    assert set(m_body["available_modalities"]) == {"text", "image"}
    assert set(m_body["missing_modalities"]) == {"audio", "video"}
    assert "/var/private/uploads" not in r_mods.text
    assert m_body["modalities"]["image"]["source_filename"] == "photo_01.jpg"

    assert r_status.status_code == 200
    s_body = r_status.json()
    assert s_body["processing_state"] == "done"
    assert s_body["fusion_status"] == "unanimous_agreement"
    assert s_body["requires_human_review"] is True
    assert s_body["error"] is None


# ---------------------------------------------------------------------------
# 8–14. Validation errors, 404s, DB unavailable, failure, duplicate
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_missing_ids_validation_errors_and_upload_security():
    ctx, _ = _fake_session_ctx()
    missing_id = uuid.uuid4()
    transport = ASGITransport(app=app)

    with (
        patch("fusion.router.get_session", ctx),
        patch.object(AsyncDecisionRepository, "get_fusion_assessments_by_incident", AsyncMock(return_value=[])),
        patch.object(AsyncDecisionRepository, "get_incident_record", AsyncMock(return_value=None)),
        patch.object(AsyncDecisionRepository, "get_report_fusion_bundle", AsyncMock(return_value=(None, [], None, None))),
    ):
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            assert (await client.get(f"/api/v1/incidents/{missing_id}/fusion")).status_code == 404
            assert (await client.get(f"/api/v1/reports/{missing_id}/modalities")).status_code == 404
            assert (await client.get(f"/api/v1/reports/{missing_id}/fusion-status")).status_code == 404

            # Malformed UUID -> 422
            assert (await client.get("/api/v1/reports/not-a-uuid/fusion-status")).status_code == 422

            # Invalid incident category -> 422
            bad_cat = await client.post(
                "/api/v1/reports",
                json={"text": "Storm alert", "incident_type": "cyclone"},
            )
            assert bad_cat.status_code == 422

            # Invalid modality -> 422
            bad_mod = await client.post(
                "/api/v1/reports",
                json={"text": "Storm alert", "modalities": ["radar"]},
            )
            assert bad_mod.status_code == 422

            # Empty/malformed payload -> 400 / 422
            empty_payload = await client.post("/api/v1/reports", json={})
            assert empty_payload.status_code == 422

            bad_json = await client.post(
                "/api/v1/reports",
                content="{bad json",
                headers={"Content-Type": "application/json"},
            )
            assert bad_json.status_code == 400

            # Disallowed image extension & spoofed magic bytes -> 400
            bad_ext = await client.post(
                "/api/v1/reports",
                files={"image": ("payload.exe", b"MZ\x90\x00", "application/octet-stream")},
            )
            assert bad_ext.status_code == 400

            spoofed_jpg = await client.post(
                "/api/v1/reports",
                files={"image": ("fake.jpg", b"not-a-real-jpeg", "image/jpeg")},
            )
            assert spoofed_jpg.status_code == 400


@pytest.mark.asyncio
async def test_upload_size_limit_enforced(monkeypatch):
    monkeypatch.setattr("fusion.router.MAX_UPLOAD_BYTES", 32)
    ctx, _ = _fake_session_ctx()
    transport = ASGITransport(app=app)
    big_jpeg = b"\xff\xd8\xff" + (b"0" * 64)
    with patch("fusion.router.get_session", ctx):
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/api/v1/reports",
                files={"image": ("big.jpg", big_jpeg, "image/jpeg")},
            )
    assert resp.status_code == 400
    assert "size limit" in resp.json()["detail"].lower()


@pytest.mark.asyncio
async def test_database_unavailable_returns_503_without_leaking_credentials(monkeypatch):
    # Case 1: DATABASE_URL unset
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("AURASTREAM_DB_NAME", raising=False)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        r1 = await client.post("/api/v1/reports", json={"text": "Flood near bridge"})
        assert r1.status_code == 503
        assert "aura_secret" not in r1.text

    # Case 2: Connection fails at runtime
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://aura:aura_secret@localhost:5432/aurastream")
    with patch("fusion.router.get_session", side_effect=ConnectionRefusedError("secret pg failure")):
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            r2 = await client.get(f"/api/v1/reports/{uuid.uuid4()}/fusion-status")
            assert r2.status_code == 503
            assert "secret pg failure" not in r2.text
            assert "aura_secret" not in r2.text


@pytest.mark.asyncio
async def test_duplicate_submission_returns_200_idempotently():
    ctx, _ = _fake_session_ctx()
    fixed_id = uuid.uuid4()

    async def fake_persist(raw_report, session):
        return ReportResponse(status="duplicate", report_id=fixed_id, duplicate=True)

    transport = ASGITransport(app=app)
    with (
        patch("fusion.router.get_session", ctx),
        patch("fusion.router.persist_raw_report", side_effect=fake_persist),
    ):
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/api/v1/reports",
                json={"source_msg_id": "dup_1", "text": "Landslide in Wayanad"},
            )
    assert resp.status_code == 200
    body = resp.json()
    assert body["report_id"] == str(fixed_id)
    assert body["submission_status"] == "duplicate"
    assert body["duplicate"] is True


# ---------------------------------------------------------------------------
# 13 & 15. Processing failure & Async processing status progression
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_async_processing_status_pending_then_failed_or_done():
    ctx, mock_session = _fake_session_ctx()
    report_id = uuid.uuid4()
    now = datetime.now(timezone.utc)

    raw_pending = RawReport(
        id=report_id,
        source="api",
        source_chat_id="c1",
        source_msg_id="m_async",
        user_hash="u_hash",
        received_at=now,
        modality="text",
        text="Fire near Kalamassery",
        channel_meta={"requested_modalities": ["text"]},
        raw_payload={},
        status="received",
    )
    raw_failed = RawReport(
        id=report_id,
        source="api",
        source_chat_id="c1",
        source_msg_id="m_async",
        user_hash="u_hash",
        received_at=now,
        modality="text",
        text="Fire near Kalamassery",
        channel_meta={"requested_modalities": ["text"]},
        raw_payload={},
        status="failed",
    )
    outbox_failed = OutboxEvent(
        id=uuid.uuid4(),
        report_id=report_id,
        topic="reports.raw",
        payload={},
        attempts=3,
        status="failed",
    )

    transport = ASGITransport(app=app)
    with (
        patch("fusion.router.get_session", ctx),
        patch.object(
            AsyncDecisionRepository,
            "get_report_fusion_bundle",
            AsyncMock(side_effect=[
                (raw_pending, [], None, None),
                (raw_failed, [], None, outbox_failed),
            ]),
        ),
    ):
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            r_pending = await client.get(f"/api/v1/reports/{report_id}/fusion-status")
            r_failed = await client.get(f"/api/v1/reports/{report_id}/fusion-status")

    assert r_pending.status_code == 200
    assert r_pending.json()["processing_state"] == "received"
    assert r_pending.json()["fusion_status"] == "pending"
    assert r_pending.json()["error"] is None

    assert r_failed.status_code == 200
    assert r_failed.json()["processing_state"] == "failed"
    assert r_failed.json()["fusion_status"] == "failed"
    assert r_failed.json()["error"] is not None

    # Also verify worker persists FusionAssessmentRecord via upsert_fusion_assessment
    @asynccontextmanager
    async def worker_ctx():
        yield mock_session

    with (
        patch.object(
            worker_main,
            "extract_details",
            AsyncMock(
                return_value=(
                    RawExtraction(
                        is_report=True,
                        incident_type=IncidentType.fire,
                        location_text="Kalamassery",
                        urgency_cues=["fire"],
                    ),
                    "qwen2.5:3b",
                    "v1",
                )
            ),
        ),
        patch.object(worker_main, "get_session", worker_ctx),
        patch.object(worker_main.event_bus, "publish", AsyncMock()),
        patch.object(worker_main.event_bus, "ack", AsyncMock()),
        patch.object(AsyncDecisionRepository, "upsert_fusion_assessment", AsyncMock()) as mock_upsert,
    ):
        ok = await worker_main.process_event(
            {
                "id": str(uuid.uuid4()),
                "report_id": str(report_id),
                "attempts": 0,
                "payload": {
                    "id": str(report_id),
                    "source": "api",
                    "source_chat_id": "c1",
                    "source_msg_id": "m_async",
                    "user_hash": "u_hash",
                    "modality": "text",
                    "text": "Fire near Kalamassery",
                    "raw_payload": {},
                },
            }
        )

    assert ok is True
    mock_upsert.assert_awaited_once()
    assert mock_upsert.await_args.kwargs["report_id"] == report_id
    assert mock_upsert.await_args.kwargs["assessment"].incident_type == IncidentType.fire


# ---------------------------------------------------------------------------
# 16. Authentication & OpenAPI Documentation
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_api_key_authentication_and_openapi_docs(monkeypatch):
    ctx, _ = _fake_session_ctx()
    monkeypatch.setenv("AURASTREAM_API_KEY", "test-secret-token")
    transport = ASGITransport(app=app)

    async def fake_persist(raw_report, session):
        return ReportResponse(status="accepted", report_id=raw_report.id, duplicate=False)

    with (
        patch("fusion.router.get_session", ctx),
        patch("fusion.router.persist_raw_report", side_effect=fake_persist),
    ):
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            # Missing key -> 401
            r_unauth = await client.post("/api/v1/reports", json={"text": "Flood alert"})
            assert r_unauth.status_code == 401

            # Wrong key -> 401
            r_wrong = await client.post(
                "/api/v1/reports",
                json={"text": "Flood alert"},
                headers={"X-API-Key": "wrong"},
            )
            assert r_wrong.status_code == 401

            # Valid X-API-Key -> 202
            r_ok_key = await client.post(
                "/api/v1/reports",
                json={"text": "Flood alert"},
                headers={"X-API-Key": "test-secret-token"},
            )
            assert r_ok_key.status_code == 202

            # Valid Bearer token -> 202
            r_ok_bearer = await client.post(
                "/api/v1/reports",
                json={"text": "Flood alert 2"},
                headers={"Authorization": "Bearer test-secret-token"},
            )
            assert r_ok_bearer.status_code == 202

            # OpenAPI & /docs accessible and document all 4 endpoints
            docs_resp = await client.get("/docs")
            assert docs_resp.status_code == 200
            spec = (await client.get("/openapi.json")).json()
            for expected_path in (
                "/api/v1/reports",
                "/api/v1/incidents/{incident_id}/fusion",
                "/api/v1/reports/{report_id}/modalities",
                "/api/v1/reports/{report_id}/fusion-status",
            ):
                assert expected_path in spec["paths"]


@pytest.mark.asyncio
async def test_four_modality_submission_and_worker_fusion_persistence(tmp_path: Path):
    """Submit text + image + audio + structured video_prediction -> worker fuses all 4 modalities."""
    ctx, mock_session = _fake_session_ctx()
    captured: list = []

    async def fake_persist(raw_report, session):
        captured.append(raw_report)
        return ReportResponse(status="accepted", report_id=raw_report.id, duplicate=False)

    rid = uuid.uuid4()
    jpeg_bytes = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9"
    wav_bytes = b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00"
    video_json = VideoPredictionInput(
        report_id=str(rid),
        video_id="vid_4m",
        frames=[
            VideoFramePrediction(
                frame_index=0,
                timestamp_secs=0.0,
                status="ok",
                is_report=True,
                incident_type="flood",
                visual_evidence="Flooded road",
            )
        ],
    ).model_dump_json()

    transport = ASGITransport(app=app)
    with (
        patch("fusion.router.get_session", ctx),
        patch("fusion.router.persist_raw_report", side_effect=fake_persist),
    ):
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/api/v1/reports",
                data={
                    "report_id": str(rid),
                    "text": "Flash flood near Aluva bridge",
                    "video_prediction": video_json,
                },
                files=[
                    ("image", ("flood.jpg", jpeg_bytes, "image/jpeg")),
                    ("audio", ("call.wav", wav_bytes, "audio/wav")),
                ],
            )

    assert resp.status_code == 202
    assert set(resp.json()["accepted_modalities"]) == {"text", "image", "audio", "video"}
    raw_report = captured[0]
    assert "additional_audio_path" in raw_report.channel_meta
    assert "video_prediction" in raw_report.channel_meta

    @asynccontextmanager
    async def worker_ctx():
        yield mock_session

    with (
        patch("ingestion.worker.vision.caption_image", return_value=("Submerged cars near bridge", "moondream")),
        patch("ingestion.worker.transcribe.transcribe_audio", return_value=("Floodwater rising near Aluva bridge", "en")),
        patch.object(
            worker_main,
            "extract_details",
            AsyncMock(
                return_value=(
                    RawExtraction(
                        is_report=True,
                        incident_type=IncidentType.flood,
                        location_text="Aluva bridge",
                        urgency_cues=["flood"],
                    ),
                    "qwen2.5:3b",
                    "v1",
                )
            ),
        ),
        patch.object(worker_main, "get_session", worker_ctx),
        patch.object(worker_main.event_bus, "publish", AsyncMock()),
        patch.object(worker_main.event_bus, "ack", AsyncMock()),
        patch.object(AsyncDecisionRepository, "upsert_fusion_assessment", AsyncMock()) as mock_upsert,
    ):
        ok = await worker_main.process_event(
            {
                "id": str(uuid.uuid4()),
                "report_id": str(rid),
                "attempts": 0,
                "payload": raw_report.model_dump(mode="json"),
            }
        )

    assert ok is True
    mock_upsert.assert_awaited_once()
    fused = mock_upsert.await_args.kwargs["assessment"]
    assert set(fused.available_modalities) == {
        ModalityName.text,
        ModalityName.image,
        ModalityName.audio,
        ModalityName.video,
    }
    assert fused.incident_type == IncidentType.flood
    assert fused.fusion_status == FusionStatus.unanimous_agreement


@pytest.mark.asyncio
async def test_upload_cleanup_on_failure_duplicate_and_security_guards(tmp_path: Path):
    """Verify uploaded files are cleaned up on duplicate/failure, SSRF/spoofing blocked, and 409 handled."""
    from sqlalchemy.exc import IntegrityError

    ctx, _ = _fake_session_ctx()
    img_dir = tmp_path / "images"
    jpeg_bytes = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9"

    transport = ASGITransport(app=app)
    with patch("fusion.router.get_session", ctx):
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Image succeeds, audio is spoofed EXE -> uploaded image MUST be cleaned up!
            r_bad_audio = await client.post(
                "/api/v1/reports",
                files=[
                    ("image", ("ok.jpg", jpeg_bytes, "image/jpeg")),
                    ("audio", ("bad.wav", b"MZ\x90\x00notwav", "audio/wav")),
                ],
            )
            assert r_bad_audio.status_code == 400
            assert not list(img_dir.glob("*")) if img_dir.exists() else True

            # 2. Private/loopback image_url rejected (SSRF protection)
            r_ssrf = await client.post(
                "/api/v1/reports",
                json={"image_url": "http://127.0.0.1:8080/internal.jpg"},
            )
            assert r_ssrf.status_code == 400

    # 3. Duplicate submission cleans up uploaded file & returns existing report status
    async def fake_dup_persist(raw_report, session):
        return ReportResponse(status="duplicate", report_id=raw_report.id, duplicate=True)

    with (
        patch("fusion.router.get_session", ctx),
        patch("fusion.router.persist_raw_report", side_effect=fake_dup_persist),
    ):
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            r_dup = await client.post(
                "/api/v1/reports",
                data={"lat": "", "lon": "", "incident_type": "", "text": "Flood near bridge"},
                files={"image": ("ok.jpg", jpeg_bytes, "image/jpeg")},
            )
    assert r_dup.status_code == 200
    assert r_dup.json()["duplicate"] is True
    assert not list(img_dir.glob("*"))

    # 4. IntegrityError -> 409 Conflict and file cleaned up
    with (
        patch("fusion.router.get_session", ctx),
        patch("fusion.router.persist_raw_report", side_effect=IntegrityError("stmt", {}, Exception("pk"))),
    ):
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            r_conflict = await client.post(
                "/api/v1/reports",
                files={"image": ("ok.jpg", jpeg_bytes, "image/jpeg")},
            )
    assert r_conflict.status_code == 409
    assert not list(img_dir.glob("*"))


@pytest.mark.asyncio
async def test_worker_image_without_media_falls_back_to_text_fusion():
    """If an image-modality report lacks media_path but has text, fusion preserves text evidence."""
    ctx, mock_session = _fake_session_ctx()
    rid = uuid.uuid4()

    with (
        patch.object(
            worker_main,
            "extract_details",
            AsyncMock(
                return_value=(
                    RawExtraction(
                        is_report=True,
                        incident_type=IncidentType.landslide,
                        location_text="Meppadi",
                        urgency_cues=["blocked"],
                    ),
                    "qwen2.5:3b",
                    "v1",
                )
            ),
        ),
        patch.object(worker_main, "get_session", ctx),
        patch.object(worker_main.event_bus, "publish", AsyncMock()),
        patch.object(worker_main.event_bus, "ack", AsyncMock()),
        patch.object(AsyncDecisionRepository, "upsert_fusion_assessment", AsyncMock()) as mock_upsert,
    ):
        ok = await worker_main.process_event(
            {
                "id": str(uuid.uuid4()),
                "report_id": str(rid),
                "attempts": 0,
                "payload": {
                    "id": str(rid),
                    "source": "api",
                    "source_chat_id": "c1",
                    "source_msg_id": "m_no_img",
                    "user_hash": "u_hash",
                    "modality": "image",
                    "media_path": None,
                    "text": "Landslide blocking road at Meppadi",
                    "raw_payload": {},
                },
            }
        )

    assert ok is True
    fused = mock_upsert.await_args.kwargs["assessment"]
    assert fused.is_report is True
    assert fused.incident_type == IncidentType.landslide
    assert fused.available_modalities == [ModalityName.text]

