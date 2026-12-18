"""
Tests for AuraStream multimedia storage, validation, checksum calculation,
UUID ReportMedia persistence, orphan-file rollback, and async FastAPI endpoints.
"""
from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from classification.ingestion_adapter import (
    get_async_decision_repository,
    get_media_storage,
    router,
)
from database.config import PROJECT_ROOT, MediaStorageSettings, get_media_storage_settings
from database.media_storage import LocalMediaStorage
from database.models import Base, RawReport, ReportMedia


class InMemoryMediaRepository:
    """In-memory async repository mimicking AsyncDecisionRepository for media endpoints."""

    def __init__(self, reports: Dict[uuid.UUID, RawReport]):
        self.reports = reports
        self.media_rows: List[ReportMedia] = []

    async def get_report_by_id_or_external(self, report_id: uuid.UUID | str) -> Optional[RawReport]:
        try:
            uid = report_id if isinstance(report_id, uuid.UUID) else uuid.UUID(str(report_id))
            if uid in self.reports:
                return self.reports[uid]
        except ValueError:
            pass
        for rep in self.reports.values():
            if rep.source_msg_id == str(report_id):
                return rep
        return None

    async def save_report_media(
        self,
        report_id: uuid.UUID | str,
        *,
        media_type: str,
        mime_type: str,
        storage_backend: str,
        storage_uri: str,
        original_filename: Optional[str] = None,
        file_size_bytes: Optional[int] = None,
        checksum_sha256: Optional[str] = None,
        duration_seconds: Optional[float] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        extracted_text: Optional[str] = None,
        media_metadata: Optional[dict] = None,
        commit: bool = False,
    ) -> ReportMedia:
        report = await self.get_report_by_id_or_external(report_id)
        if report is None:
            raise LookupError(f"Disaster report '{report_id}' not found.")

        record = ReportMedia(
            id=uuid.uuid4(),
            report_id=report.id,
            media_type=media_type,
            mime_type=mime_type,
            original_filename=original_filename,
            storage_backend=storage_backend,
            storage_uri=storage_uri,
            file_size_bytes=file_size_bytes,
            checksum_sha256=checksum_sha256,
            duration_seconds=duration_seconds,
            width=width,
            height=height,
            extracted_text=extracted_text,
            media_metadata=dict(media_metadata or {}),
            created_at=datetime.now(timezone.utc),
        )
        self.media_rows.append(record)
        return record

    async def get_media_for_report(self, report_id: uuid.UUID | str) -> List[ReportMedia]:
        report = await self.get_report_by_id_or_external(report_id)
        if report is None:
            return []
        return [row for row in self.media_rows if row.report_id == report.id]


@pytest.fixture()
def media_env(tmp_path: Path):
    """Isolated async FastAPI TestClient, in-memory UUID RawReport store, and temp media root."""
    report_uuid = uuid.uuid4()
    raw_report = RawReport(
        id=report_uuid,
        source="telegram",
        source_chat_id="chat-1",
        source_msg_id="rep-media-001",
        user_hash="u" * 64,
        received_at=datetime.now(timezone.utc),
        modality="text",
        text="Bridge collapsed near river bank; attaching photo and audio.",
        raw_payload={},
        status="received",
    )
    repo = InMemoryMediaRepository({report_uuid: raw_report})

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
    test_app.dependency_overrides[get_async_decision_repository] = lambda: repo
    test_app.dependency_overrides[get_media_storage] = lambda: storage

    client = TestClient(test_app)
    try:
        yield client, repo, raw_report, media_root, test_app
    finally:
        test_app.dependency_overrides.clear()


def _all_files(root: Path):
    if not root.exists():
        return []
    return [p for p in root.rglob("*") if p.is_file()]


def test_media_storage_settings_from_env(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("AURASTREAM_MEDIA_ROOT", raising=False)
    monkeypatch.delenv("AURASTREAM_MAX_MEDIA_SIZE_BYTES", raising=False)
    monkeypatch.delenv("AURASTREAM_MAX_MEDIA_SIZE_MB", raising=False)

    default_settings = get_media_storage_settings()
    assert default_settings.storage_root == (PROJECT_ROOT / "media").resolve()

    custom_root = tmp_path / "custom_media"
    monkeypatch.setenv("AURASTREAM_MEDIA_ROOT", str(custom_root))
    monkeypatch.setenv("AURASTREAM_MAX_MEDIA_SIZE_MB", "10")

    settings = get_media_storage_settings()
    assert settings.storage_root == custom_root.resolve()
    assert settings.max_upload_size_bytes == 10 * 1024 * 1024

    monkeypatch.setenv("AURASTREAM_MAX_MEDIA_SIZE_BYTES", "2048")
    assert get_media_storage_settings().max_upload_size_bytes == 2048

    monkeypatch.setenv("AURASTREAM_MAX_MEDIA_SIZE_BYTES", "0")
    with pytest.raises(ValueError):
        get_media_storage_settings()


def test_report_media_orm_uses_uuid_and_cascade_fk():
    table = Base.metadata.tables["report_media"]
    assert str(table.c["id"].type).startswith("UUID")
    assert str(table.c["report_id"].type).startswith("UUID")
    fk = next(iter(table.c["report_id"].foreign_keys))
    assert fk.target_fullname == "raw_reports.id"
    assert fk.ondelete == "CASCADE"


def test_upload_image_audio_video_and_retrieve_metadata(media_env):
    client, repo, raw_report, media_root, _app = media_env
    report_key = str(raw_report.id)

    img_bytes = b"\xff\xd8\xff\xe0fake-jpeg-payload"
    aud_bytes = b"RIFFxxxxWAVEfmt fake-audio"
    vid_bytes = b"\x00\x00\x00\x18ftypmp42fake-video"

    # 1. Image upload -> stored under images/
    img_resp = client.post(
        f"/api/v1/reports/{report_key}/media",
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
    assert uuid.UUID(img_data["id"])
    assert img_data["report_id"] == report_key
    assert img_data["media_type"] == "image"
    assert img_data["mime_type"] == "image/jpeg"
    assert img_data["original_filename"] == "flood_scene.jpg"
    assert img_data["storage_backend"] == "local"
    assert img_data["storage_uri"].startswith(f"images/{report_key}/")
    assert img_data["file_size_bytes"] == len(img_bytes)
    assert img_data["checksum_sha256"] == hashlib.sha256(img_bytes).hexdigest()
    assert img_data["width"] == 1280
    assert img_data["height"] == 720
    assert img_data["media_metadata"] == {"camera": "phone"}
    assert (media_root / img_data["storage_uri"]).read_bytes() == img_bytes

    # 2. Audio upload via external source_msg_id -> stored under audio/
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
    assert aud_data["storage_uri"].startswith(f"audio/{report_key}/")
    assert aud_data["checksum_sha256"] == hashlib.sha256(aud_bytes).hexdigest()
    assert aud_data["duration_seconds"] == pytest.approx(12.5)
    assert aud_data["extracted_text"] == "Water rising near main bridge"

    # 3. Video upload with media_type inferred automatically -> stored under video/
    vid_resp = client.post(
        f"/api/v1/reports/{report_key}/media",
        files={"file": ("road_washout.mp4", vid_bytes, "video/mp4")},
        data={"duration_seconds": "8.0", "width": "1920", "height": "1080"},
    )
    assert vid_resp.status_code == 201, vid_resp.text
    vid_data = vid_resp.json()
    assert vid_data["media_type"] == "video"
    assert vid_data["storage_uri"].startswith(f"video/{report_key}/")
    assert vid_data["checksum_sha256"] == hashlib.sha256(vid_bytes).hexdigest()

    # 4. Retrieve all media metadata for the report
    list_resp = client.get(f"/api/v1/reports/{report_key}/media")
    assert list_resp.status_code == 200
    items = list_resp.json()
    assert len(items) == 3
    assert [item["media_type"] for item in items] == ["image", "audio", "video"]
    assert len(repo.media_rows) == 3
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
    client, repo, raw_report, media_root, _app = media_env
    data = {"media_type": media_type} if media_type is not None else {}

    resp = client.post(
        f"/api/v1/reports/{raw_report.id}/media",
        files={"file": (filename, content, content_type)},
        data=data,
    )
    assert resp.status_code == 400
    assert repo.media_rows == []
    assert _all_files(media_root) == []


def test_reject_oversized_upload_without_leaving_partial_file(media_env):
    client, repo, raw_report, media_root, _app = media_env
    oversized = b"x" * 1500

    resp = client.post(
        f"/api/v1/reports/{raw_report.id}/media",
        files={"file": ("huge.png", oversized, "image/png")},
        data={"media_type": "image"},
    )
    assert resp.status_code == 413
    assert repo.media_rows == []
    assert _all_files(media_root) == []


def test_upload_and_get_missing_report_return_404(media_env):
    client, _repo, _raw_report, media_root, _app = media_env
    missing_id = str(uuid.uuid4())

    upload_resp = client.post(
        f"/api/v1/reports/{missing_id}/media",
        files={"file": ("photo.png", b"\x89PNG\r\n\x1a\n", "image/png")},
        data={"media_type": "image"},
    )
    assert upload_resp.status_code == 404
    assert _all_files(media_root) == []

    get_resp = client.get(f"/api/v1/reports/{missing_id}/media")
    assert get_resp.status_code == 404


def test_no_orphaned_file_when_metadata_persistence_fails(media_env, monkeypatch):
    client, repo, raw_report, media_root, _app = media_env

    async def _fail_save(*_args, **_kwargs):
        raise RuntimeError("Simulated database failure")

    monkeypatch.setattr(repo, "save_report_media", _fail_save)

    resp = client.post(
        f"/api/v1/reports/{raw_report.id}/media",
        files={"file": ("photo.png", b"\x89PNG\r\n\x1a\ncontent", "image/png")},
        data={"media_type": "image"},
    )
    assert resp.status_code == 500
    assert repo.media_rows == []
    assert _all_files(media_root) == []


def test_media_endpoints_return_503_when_db_unconfigured():
    test_app = FastAPI()
    test_app.include_router(router)
    test_app.dependency_overrides[get_async_decision_repository] = lambda: None
    client = TestClient(test_app)

    upload_resp = client.post(
        f"/api/v1/reports/{uuid.uuid4()}/media",
        files={"file": ("photo.png", b"data", "image/png")},
    )
    assert upload_resp.status_code == 503

    get_resp = client.get(f"/api/v1/reports/{uuid.uuid4()}/media")
    assert get_resp.status_code == 503
    test_app.dependency_overrides.clear()


def test_reject_fake_jpeg_signature(media_env):
    client, repo, raw_report, media_root, _app = media_env

    response = client.post(
        f"/api/v1/reports/{raw_report.id}/media",
        files={"file": ("fake.jpg", b"THIS IS NOT A REAL JPEG FILE", "image/jpeg")},
        data={"media_type": "image"},
    )

    assert response.status_code == 400
    assert repo.media_rows == []
    assert _all_files(media_root) == []


def test_accept_valid_png_signature(media_env):
    client, repo, raw_report, media_root, _app = media_env
    png_bytes = b"\x89PNG\r\n\x1a\n" + b"test-payload"

    response = client.post(
        f"/api/v1/reports/{raw_report.id}/media",
        files={"file": ("valid.png", png_bytes, "image/png")},
        data={"media_type": "image"},
    )

    assert response.status_code == 201, response.text
    assert len(repo.media_rows) == 1
    assert len(_all_files(media_root)) == 1
