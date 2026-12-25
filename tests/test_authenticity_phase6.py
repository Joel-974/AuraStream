"""Integration and unit tests for AuraStream Authenticity Verification Phase 6 API & persistence."""

from __future__ import annotations

import io
import uuid
from typing import Optional

from fastapi.testclient import TestClient
from PIL import Image

import authenticity.router as auth_router_mod
from authenticity.api_schemas import AuthenticityAssessmentResponse
from main import app

client = TestClient(app)


def _make_png_bytes(width: int = 128, height: int = 128) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=(20, 110, 210)).save(buf, format="PNG")
    return buf.getvalue()


class _InMemoryAuthenticityRepo:
    def __init__(self) -> None:
        self.store: dict[uuid.UUID, AuthenticityAssessmentResponse] = {}

    async def save_assessment(self, assessment: AuthenticityAssessmentResponse, *, commit: bool = True):
        saved = assessment.model_copy(update={"persisted": True})
        self.store[assessment.assessment_id] = saved
        return saved

    async def get_assessment(self, assessment_id: uuid.UUID) -> Optional[AuthenticityAssessmentResponse]:
        return self.store.get(assessment_id)


def test_authenticity_health_endpoint(monkeypatch):
    monkeypatch.setenv("AUTH_PERSISTENCE_ENABLED", "false")
    resp = client.get("/api/v1/authenticity/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"
    assert data["supported_modalities"] == ["text", "image"]
    assert data["persistence_enabled"] is False
    assert "model_loaded" in data
    assert "model_version" in data


def test_assess_text_only_returns_inconclusive(monkeypatch):
    monkeypatch.setenv("AUTH_PERSISTENCE_ENABLED", "false")
    resp = client.post(
        "/api/v1/authenticity/assess",
        data={"text": "Bridge collapsed near river bank after heavy rain", "report_id": "rep-text-1"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["outcome"] == "inconclusive"
    assert body["confidence"] == 0.0
    assert body["modality_availability"] == {
        "text_provided": True,
        "image_provided": False,
        "text_valid": True,
        "image_valid": False,
    }
    assert body["persisted"] is False
    assert "MISSING_MODALITY_INCONCLUSIVE" in body["evidence_metadata"]["reason_codes"]


def test_assess_image_only_returns_inconclusive(monkeypatch):
    monkeypatch.setenv("AUTH_PERSISTENCE_ENABLED", "false")
    resp = client.post(
        "/api/v1/authenticity/assess",
        files={"image": ("flood.png", _make_png_bytes(), "image/png")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["outcome"] == "inconclusive"
    assert body["modality_availability"]["image_valid"] is True
    assert body["modality_availability"]["text_valid"] is False


def test_assess_missing_both_modalities_returns_inconclusive(monkeypatch):
    monkeypatch.setenv("AUTH_PERSISTENCE_ENABLED", "false")
    resp = client.post("/api/v1/authenticity/assess", data={})
    assert resp.status_code == 200
    assert resp.json()["outcome"] == "inconclusive"


def test_assess_text_plus_image_with_uncertainty_and_no_path_leak(monkeypatch):
    monkeypatch.setenv("AUTH_PERSISTENCE_ENABLED", "false")
    resp = client.post(
        "/api/v1/authenticity/assess",
        data={"text": "Floodwaters submerged the main road near town center"},
        files={"image": ("scene.png", _make_png_bytes(), "image/png")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["outcome"] in ("consistent", "suspicious", "inconclusive")
    assert 0.0 <= body["confidence"] <= 1.0
    assert body["modality_availability"] == {
        "text_provided": True,
        "image_provided": True,
        "text_valid": True,
        "image_valid": True,
    }
    assert "uncertainty" in body
    assert "predictive_entropy" in body["uncertainty"]
    assert "epistemic_std" in body["uncertainty"]
    assert body["evidence_metadata"]["external_fact_check"] is False
    assert len(body["limitations"]) >= 2
    assert "C:\\" not in str(body)


def test_invalid_and_oversized_uploads(monkeypatch):
    monkeypatch.setenv("AUTH_PERSISTENCE_ENABLED", "false")
    # Non-image bytes
    bad_bytes = client.post(
        "/api/v1/authenticity/assess",
        data={"text": "test"},
        files={"image": ("bad.png", b"not-an-image", "image/png")},
    )
    assert bad_bytes.status_code == 422

    # Unsupported MIME type
    bad_mime = client.post(
        "/api/v1/authenticity/assess",
        data={"text": "test"},
        files={"image": ("doc.pdf", b"%PDF-1.4", "application/pdf")},
    )
    assert bad_mime.status_code == 422

    # Too small image (< 64x64)
    small_img = client.post(
        "/api/v1/authenticity/assess",
        data={"text": "test"},
        files={"image": ("tiny.png", _make_png_bytes(16, 16), "image/png")},
    )
    assert small_img.status_code == 422

    # Oversized upload
    monkeypatch.setattr(auth_router_mod, "MAX_IMAGE_BYTES", 100)
    monkeypatch.setattr("authenticity.service.MAX_IMAGE_BYTES", 100)
    too_big = client.post(
        "/api/v1/authenticity/assess",
        data={"text": "test"},
        files={"image": ("big.png", _make_png_bytes(128, 128), "image/png")},
    )
    assert too_big.status_code == 413


def test_persistence_disabled_retrieval_returns_503(monkeypatch):
    monkeypatch.setenv("AUTH_PERSISTENCE_ENABLED", "false")
    resp = client.get(f"/api/v1/authenticity/assessments/{uuid.uuid4()}")
    assert resp.status_code == 503


def test_persistence_enabled_save_and_retrieve():
    repo = _InMemoryAuthenticityRepo()

    async def _override_repo():
        yield repo

    app.dependency_overrides[auth_router_mod.get_async_authenticity_repository] = _override_repo
    try:
        post_resp = client.post(
            "/api/v1/authenticity/assess",
            data={"text": "Rescue boats deployed in flooded neighborhood", "report_id": "rep-persist-1"},
            files={"image": ("boat.png", _make_png_bytes(), "image/png")},
        )
        assert post_resp.status_code == 200
        created = post_resp.json()
        assert created["persisted"] is True
        aid = created["assessment_id"]

        get_resp = client.get(f"/api/v1/authenticity/assessments/{aid}")
        assert get_resp.status_code == 200
        fetched = get_resp.json()
        assert fetched["assessment_id"] == aid
        assert fetched["report_id"] == "rep-persist-1"
        assert fetched["outcome"] == created["outcome"]

        missing_resp = client.get(f"/api/v1/authenticity/assessments/{uuid.uuid4()}")
        assert missing_resp.status_code == 404
    finally:
        app.dependency_overrides.pop(auth_router_mod.get_async_authenticity_repository, None)
