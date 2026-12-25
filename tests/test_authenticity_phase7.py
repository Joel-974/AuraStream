"""Phase 7 deployment readiness tests: OpenAPI, model-unavailable/corrupted, auth, rate limit, tracing."""

from __future__ import annotations

import io
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

import authenticity.router as auth_router_mod
from authenticity.service import AuthenticityInferenceError, AuthenticityService
from ingestion.api.main import app as ingestion_app
from main import app

client = TestClient(app)
ingestion_client = TestClient(ingestion_app)


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (128, 128), color=(30, 140, 220)).save(buf, format="PNG")
    return buf.getvalue()


def test_openapi_documents_authenticity_endpoints_and_limitations():
    resp = client.get("/openapi.json")
    assert resp.status_code == 200
    spec = resp.json()
    paths = spec["paths"]
    assert "/api/v1/authenticity/health" in paths
    assert "/api/v1/authenticity/assess" in paths
    assert "/api/v1/authenticity/assessments/{assessment_id}" in paths

    assess_desc = paths["/api/v1/authenticity/assess"]["post"]["description"]
    assert "inconclusive" in assess_desc
    assert "not external fact-checks" in assess_desc

    # Also verify ingestion/api/main.py mounts the router
    ing_resp = ingestion_client.get("/api/v1/authenticity/health")
    assert ing_resp.status_code == 200
    assert ing_resp.json()["supported_modalities"] == ["text", "image"]


def test_model_missing_and_corrupted_checkpoints_degrade_gracefully(tmp_path: Path):
    missing_svc = AuthenticityService(checkpoint_path=tmp_path / "nonexistent.pt")
    assert missing_svc.is_model_available is False
    res_missing = missing_svc.assess(
        text="Flooded bridge",
        image_bytes=_png_bytes(),
        image_content_type="image/png",
    )
    assert res_missing.outcome == "inconclusive"
    assert "MODEL_UNAVAILABLE_INCONCLUSIVE" in res_missing.evidence_metadata["reason_codes"]
    assert str(tmp_path) not in str(res_missing.model_dump())

    corrupt_ckpt = tmp_path / "corrupt.pt"
    corrupt_ckpt.write_bytes(b"corrupted-not-a-pytorch-state-dict")
    corrupt_svc = AuthenticityService(checkpoint_path=corrupt_ckpt)
    assert corrupt_svc.is_model_available is False
    res_corrupt = corrupt_svc.assess(
        text="Flooded bridge",
        image_bytes=_png_bytes(),
        image_content_type="image/png",
    )
    assert res_corrupt.outcome == "inconclusive"
    assert str(tmp_path) not in str(res_corrupt.model_dump())


def test_controlled_inference_failure_hides_internals(monkeypatch):
    monkeypatch.setenv("AUTH_PERSISTENCE_ENABLED", "false")
    auth_router_mod.auth_rate_limiter.reset()

    class _BrokenService:
        def assess(self, **kwargs):
            raise AuthenticityInferenceError("Authenticity model inference failed.")

    app.dependency_overrides[auth_router_mod.get_authenticity_service] = lambda: _BrokenService()
    try:
        resp = client.post(
            "/api/v1/authenticity/assess",
            data={"text": "Bridge collapse"},
            files={"image": ("img.png", _png_bytes(), "image/png")},
        )
        assert resp.status_code == 500
        assert resp.json()["detail"] == "Authenticity model inference failed."
    finally:
        app.dependency_overrides.pop(auth_router_mod.get_authenticity_service, None)


def test_api_key_authentication_enforced_when_configured(monkeypatch):
    monkeypatch.setenv("AUTH_PERSISTENCE_ENABLED", "false")
    monkeypatch.setenv("AUTH_API_KEY", "secret-test-key-123")
    auth_router_mod.auth_rate_limiter.reset()

    # Missing key -> 401
    r_missing = client.post("/api/v1/authenticity/assess", data={"text": "Flood"})
    assert r_missing.status_code == 401

    # Wrong key -> 401
    r_wrong = client.post(
        "/api/v1/authenticity/assess",
        data={"text": "Flood"},
        headers={"X-API-Key": "wrong-key"},
    )
    assert r_wrong.status_code == 401

    # Valid X-API-Key -> 200
    r_ok = client.post(
        "/api/v1/authenticity/assess",
        data={"text": "Flood"},
        headers={"X-API-Key": "secret-test-key-123", "X-Request-ID": "req-trace-001"},
    )
    assert r_ok.status_code == 200
    assert r_ok.headers["X-Request-ID"] == "req-trace-001"
    assert r_ok.json()["request_id"] == "req-trace-001"

    # Valid Bearer token -> 200
    r_bearer = client.post(
        "/api/v1/authenticity/assess",
        data={"text": "Flood"},
        headers={"Authorization": "Bearer secret-test-key-123"},
    )
    assert r_bearer.status_code == 200


def test_rate_limiting_returns_429_and_resets(monkeypatch):
    monkeypatch.setenv("AUTH_PERSISTENCE_ENABLED", "false")
    monkeypatch.delenv("AUTH_API_KEY", raising=False)

    old_max = auth_router_mod.auth_rate_limiter.max_requests
    auth_router_mod.auth_rate_limiter.max_requests = 2
    auth_router_mod.auth_rate_limiter.reset()
    try:
        assert client.post("/api/v1/authenticity/assess", data={"text": "one"}).status_code == 200
        assert client.post("/api/v1/authenticity/assess", data={"text": "two"}).status_code == 200
        r3 = client.post("/api/v1/authenticity/assess", data={"text": "three"})
        assert r3.status_code == 429
    finally:
        auth_router_mod.auth_rate_limiter.max_requests = old_max
        auth_router_mod.auth_rate_limiter.reset()
