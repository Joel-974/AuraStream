"""Phase 8 concurrency, session isolation, and DB-error resilience tests."""

from __future__ import annotations

import asyncio
import io
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient
from PIL import Image

import authenticity.router as auth_router_mod
from authenticity.service import AuthenticityService
from main import app

client = TestClient(app)


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (128, 128), color=(40, 130, 210)).save(buf, format="PNG")
    return buf.getvalue()


def test_lazy_load_single_instance_and_concurrent_mc_dropout(tmp_path):
    """Verify simultaneous calls load the model once and serialize MC Dropout safely."""
    svc = AuthenticityService()
    load_calls = 0
    orig_load = svc._try_load

    def _counted():
        nonlocal load_calls
        load_calls += 1
        return orig_load()

    svc._try_load = _counted
    img = _png_bytes()

    def _run(idx: int):
        res = svc.assess(
            text=f"Flood report {idx}",
            image_bytes=img,
            image_content_type="image/png",
            report_id=f"conc-{idx}",
        )
        return res.outcome, id(svc._model)

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_run, range(4)))

    assert load_calls == 1
    assert len({r[1] for r in results}) == 1
    assert all(r[0] in ("consistent", "suspicious", "inconclusive") for r in results)
    # After inference, model must be left in eval mode
    if svc._model is not None:
        assert svc._model.training is False


@pytest.mark.asyncio
async def test_concurrent_api_requests_and_isolated_sessions(monkeypatch):
    """Verify simultaneous async HTTP requests keep request IDs and DB sessions isolated."""
    monkeypatch.setenv("AUTH_PERSISTENCE_ENABLED", "true")
    monkeypatch.delenv("AUTH_API_KEY", raising=False)
    auth_router_mod.auth_rate_limiter.reset()

    sessions_created: list[str] = []

    class _IsolatedRepo:
        def __init__(self, sid: str) -> None:
            self.sid = sid
            self.saved_ids: list[uuid.UUID] = []

        async def save_assessment(self, assessment, *, commit: bool = True):
            self.saved_ids.append(assessment.assessment_id)
            return assessment

    async def _repo_per_request():
        sid = str(uuid.uuid4())
        sessions_created.append(sid)
        yield _IsolatedRepo(sid)

    app.dependency_overrides[auth_router_mod.get_async_authenticity_repository] = _repo_per_request
    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            async def _post(i: int):
                return await ac.post(
                    "/api/v1/authenticity/assess",
                    data={"text": f"Bridge damage report {i}"},
                    files={"image": ("img.png", _png_bytes(), "image/png")},
                    headers={"X-Request-ID": f"req-conc-{i}"},
                )

            responses = await asyncio.gather(*[_post(i) for i in range(4)])

        assert len(sessions_created) == 4
        assert len(set(sessions_created)) == 4
        for i, resp in enumerate(responses):
            assert resp.status_code == 200
            body = resp.json()
            assert body["request_id"] == f"req-conc-{i}"
            assert body["persisted"] is True
    finally:
        app.dependency_overrides.pop(auth_router_mod.get_async_authenticity_repository, None)


def test_db_error_degrades_gracefully_without_500(monkeypatch):
    """If DB persistence raises an exception, /assess still returns 200 with persisted=False."""
    monkeypatch.setenv("AUTH_PERSISTENCE_ENABLED", "true")
    monkeypatch.delenv("AUTH_API_KEY", raising=False)
    auth_router_mod.auth_rate_limiter.reset()

    class _FailingSession:
        async def rollback(self):
            return None

    class _FailingRepo:
        def __init__(self) -> None:
            self.session = _FailingSession()

        async def save_assessment(self, assessment, *, commit: bool = True):
            raise ConnectionError("Simulated DB outage")

    async def _failing_repo():
        yield _FailingRepo()

    app.dependency_overrides[auth_router_mod.get_async_authenticity_repository] = _failing_repo
    try:
        resp = client.post(
            "/api/v1/authenticity/assess",
            data={"text": "Flooded street"},
            files={"image": ("img.png", _png_bytes(), "image/png")},
        )
        assert resp.status_code == 200
        assert resp.json()["persisted"] is False
    finally:
        app.dependency_overrides.pop(auth_router_mod.get_async_authenticity_repository, None)
