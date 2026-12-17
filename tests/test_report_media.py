"""
Tests for AuraStream multimedia storage, validation, checksum calculation,
ReportMedia persistence, orphan-file rollback, and FastAPI endpoints.
"""

import hashlib
import json
from pathlib import Path
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from classification.ingestion_adapter import (
    get_decision_repository,
    get_media_storage,
    router,
)
from classification.schemas import DisasterReportInput
from database.config import MediaStorageSettings, get_media_storage_settings
from database.media_storage import LocalMediaStorage
from database.models import Base, DisasterReport, ReportMedia
from database.repository import DecisionRepository
from database.session import get_db


@pytest.fixture()
def media_env(tmp_path: Path):
    """Isolated in-memory SQLAlchemy session, FastAPI TestClient, and temp media root."""
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(
        bind=engine, autocommit=False, autoflush=False, expire_on_commit=False
    )
    session = TestingSessionLocal()

    media_root = tmp_path / "media"
    storage = LocalMediaStorage(
        MediaStorageSettings(
            storage_root=media_root,
            max_upload_size_bytes=1024,
            chunk_size_bytes=256,
        )
    )

    test_app = FastAPI()
    test_app.include_router(router)

    def _override_get_db():
        yield session

    test_app.dependency_overrides[get_db] = _override_get_db
    test_app.dependency_overrides[get_media_storage] = lambda: storage

    repo = DecisionRepository(session)
    repo.save_report(
        DisasterReportInput(
            report_id="rep-media-001",
            text="Bridge collapsed near river bank; attaching photo and audio.",
            modalities_available=["text", "image", "audio", "video"],
        )
    )

    client = TestClient(test_app)
    try:
        yield client, session, repo, media_root, test_app
    finally:
        test_app.dependency_overrides.clear()
        session.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def _all_files(root: Path):
    if not root.exists():
        return []
    return [p for p in root.rglob("*") if p.is_file()]


def test_media_storage_settings_from_env(monkeypatch, tmp_path: Path):
    custom_root = tmp_path / "custom_media"
    monkeypatch.setenv("AURASTREAM_MEDIA_ROOT", str(custom_root))
    monkeypatch.setenv("AURASTREAM_MAX_MEDIA_SIZE_MB", "10")
    monkeypatch.delenv("AURASTREAM_MAX_MEDIA_SIZE_BYTES", raising=False)

    settings = get_media_storage_settings()
    assert settings.storage_root == custom_root.resolve()
    assert settings.max_upload_size_bytes == 10 * 1024 * 1024

    monkeypatch.setenv("AURASTREAM_MAX_MEDIA_SIZE_BYTES", "2048")
    assert get_media_storage_settings().max_upload_size_bytes == 2048

    monkeypatch.setenv("AURASTREAM_MAX_MEDIA_SIZE_BYTES", "0")
    with pytest.raises(ValueError):
        get_media_storage_settings()


def test_upload_image_audio_video_and_retrieve_metadata(media_env):
    client, session, _repo, media_root, _app = media_env

    img_bytes = b"\xff\xd8\xff\xe0fake-jpeg-payload"
    aud_bytes = b"RIFFxxxxWAVEfmt fake-audio"
    vid_bytes = b"\x00\x00\x00\x18ftypmp42fake-video"

    # 1. Image upload with explicit media_type and metadata
    img_resp = client.post(
        "/api/v1/reports/rep-media-001/media",
        files={"file": ("flood_scene.jpg", img_bytes, "image/jpeg")},
        data={
            "media_type": "image",
            "width": "1280",
            "height": "720",
            "media_metadata": json.dumps({"camera": "phone"}),
        },
    )
    assert img_resp.status_code == 201, img_resp.text
    img_data = img_resp.json()
    assert img_data["report_id"] == "rep-media-001"
    assert img_data["media_type"] == "image"
    assert img_data["mime_type"] == "image/jpeg"
    assert img_data["original_filename"] == "flood_scene.jpg"
    assert img_data["storage_backend"] == "local"
    assert img_data["file_size_bytes"] == len(img_bytes)
    assert img_data["checksum_sha256"] == hashlib.sha256(img_bytes).hexdigest()
    assert img_data["width"] == 1280
    assert img_data["height"] == 720
    assert img_data["media_metadata"] == {"camera": "phone"}
    assert (media_root / img_data["storage_uri"]).read_bytes() == img_bytes

    # 2. Audio upload
    aud_resp = client.post(
        "/api/v1/reports/rep-media-001/media",
        files={"file": ("sos_call.wav", aud_bytes, "audio/wav")},
        data={
            "media_type": "audio",
            "duration_seconds": "12.5",
            "extracted_text": "Water rising near main bridge",
        },
    )
    assert aud_resp.status_code == 201, aud_resp.text
    aud_data = aud_resp.json()
    assert aud_data["media_type"] == "audio"
    assert aud_data["checksum_sha256"] == hashlib.sha256(aud_bytes).hexdigest()
    assert aud_data["duration_seconds"] == pytest.approx(12.5)
    assert aud_data["extracted_text"] == "Water rising near main bridge"

    # 3. Video upload with media_type inferred automatically
    vid_resp = client.post(
        "/api/v1/reports/rep-media-001/media",
        files={"file": ("road_washout.mp4", vid_bytes, "video/mp4")},
        data={"duration_seconds": "8.0", "width": "1920", "height": "1080"},
    )
    assert vid_resp.status_code == 201, vid_resp.text
    vid_data = vid_resp.json()
    assert vid_data["media_type"] == "video"
    assert vid_data["checksum_sha256"] == hashlib.sha256(vid_bytes).hexdigest()

    # 4. Retrieve all media metadata for the report
    list_resp = client.get("/api/v1/reports/rep-media-001/media")
    assert list_resp.status_code == 200
    items = list_resp.json()
    assert len(items) == 3
    assert [item["media_type"] for item in items] == ["image", "audio", "video"]

    # Verify DB rows exist and binary bytes are not stored in DB
    db_rows = session.scalars(select(ReportMedia)).all()
    assert len(db_rows) == 3
    assert len(_all_files(media_root)) == 3


@pytest.mark.parametrize(
    "filename,content,content_type,media_type",
    [
        ("malware.exe", b"MZ...", "application/x-msdownload", None),
        ("notes.txt", b"hello", "text/plain", "image"),
        ("clip.mp4", b"ftyp", "video/mp4", "image"),
        ("photo.jpg", b"not-png", "image/png", "image"),
        ("empty.png", b"", "image/png", "image"),
    ],
)
def test_reject_invalid_media_uploads_without_saving_files(
    media_env, filename, content, content_type, media_type
):
    client, session, _repo, media_root, _app = media_env
    data = {"media_type": media_type} if media_type is not None else {}

    resp = client.post(
        "/api/v1/reports/rep-media-001/media",
        files={"file": (filename, content, content_type)},
        data=data,
    )
    assert resp.status_code == 400
    assert session.scalars(select(ReportMedia)).all() == []
    assert _all_files(media_root) == []


def test_reject_oversized_upload_without_leaving_partial_file(media_env):
    client, session, _repo, media_root, _app = media_env
    # Fixture configures max_upload_size_bytes=1024 and chunk_size_bytes=256
    oversized = b"x" * 1500

    resp = client.post(
        "/api/v1/reports/rep-media-001/media",
        files={"file": ("huge.png", oversized, "image/png")},
        data={"media_type": "image"},
    )
    assert resp.status_code == 413
    assert session.scalars(select(ReportMedia)).all() == []
    assert _all_files(media_root) == []


def test_upload_and_get_missing_report_return_404(media_env):
    client, _session, _repo, media_root, _app = media_env

    upload_resp = client.post(
        "/api/v1/reports/missing-report-999/media",
        files={"file": ("photo.png", b"\x89PNG\r\n\x1a\n", "image/png")},
        data={"media_type": "image"},
    )
    assert upload_resp.status_code == 404
    assert _all_files(media_root) == []

    get_resp = client.get("/api/v1/reports/missing-report-999/media")
    assert get_resp.status_code == 404


def test_no_orphaned_file_when_metadata_persistence_fails(media_env, monkeypatch):
    client, session, _repo, media_root, _app = media_env

    def _fail_save(*_args, **_kwargs):
        raise RuntimeError("Simulated database failure")

    monkeypatch.setattr(DecisionRepository, "save_report_media", _fail_save)

    resp = client.post(
        "/api/v1/reports/rep-media-001/media",
        files={"file": ("photo.png", b"\x89PNG\r\n\x1a\ncontent", "image/png")},
        data={"media_type": "image"},
    )
    assert resp.status_code == 500
    assert session.scalars(select(ReportMedia)).all() == []
    assert _all_files(media_root) == []


def test_media_endpoints_return_503_when_db_unconfigured():
    test_app = FastAPI()
    test_app.include_router(router)
    test_app.dependency_overrides[get_decision_repository] = lambda: None
    client = TestClient(test_app)

    upload_resp = client.post(
        "/api/v1/reports/rep-1/media",
        files={"file": ("photo.png", b"data", "image/png")},
    )
    assert upload_resp.status_code == 503

    get_resp = client.get("/api/v1/reports/rep-1/media")
    assert get_resp.status_code == 503
    test_app.dependency_overrides.clear()


def test_cascade_delete_removes_report_media_rows(media_env):
    client, session, _repo, _media_root, _app = media_env

    resp = client.post(
        "/api/v1/reports/rep-media-001/media",
        files={"file": ("photo.png", b"\x89PNG\r\n\x1a\n", "image/png")},
        data={"media_type": "image"},
    )
    assert resp.status_code == 201
    assert len(session.scalars(select(ReportMedia)).all()) == 1

    parent = session.scalar(
        select(DisasterReport).where(DisasterReport.report_id == "rep-media-001")
    )
    session.delete(parent)
    session.commit()
    assert session.scalars(select(ReportMedia)).all() == []

def test_reject_fake_jpeg_signature(media_env):
    client, session, _repo, media_root, _app = media_env

    response = client.post(
        "/api/v1/reports/rep-media-001/media",
        files={
            "file": (
                "fake.jpg",
                b"THIS IS NOT A REAL JPEG FILE",
                "image/jpeg",
            )
        },
        data={"media_type": "image"},
    )

    assert response.status_code == 400
    assert session.scalars(select(ReportMedia)).all() == []
    assert _all_files(media_root) == []


def test_accept_valid_png_signature(media_env):
    client, session, _repo, media_root, _app = media_env

    # Valid PNG signature followed by test payload bytes.
    png_bytes = b"\x89PNG\r\n\x1a\n" + b"test-payload"

    response = client.post(
        "/api/v1/reports/rep-media-001/media",
        files={
            "file": (
                "valid.png",
                png_bytes,
                "image/png",
            )
        },
        data={"media_type": "image"},
    )

    assert response.status_code == 201, response.text
    assert len(session.scalars(select(ReportMedia)).all()) == 1
    assert len(_all_files(media_root)) == 1

