"""
Tests for AuraStream async PostgreSQL configuration, UUID/PostGIS SQLAlchemy models,
AsyncDecisionRepository, and FastAPI async persistence dependency injection.
"""
from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from classification.ingestion_adapter import get_async_decision_repository, router
from classification.schemas import (
    AuraStreamDecisionPayload,
    ClassificationResult,
    DecisionResult,
)
from database.async_repository import AsyncDecisionRepository
from database.config import get_database_settings
from database.models import (
    Base,
    ClassificationResultRecord,
    DecisionRecord,
    Incident,
    RawReport,
    ReportMedia,
)
from database.session import check_db_connection, create_db_engine, get_session_factory, reset_db_state
from ingestion.db import build_database_url


def test_database_config_unconfigured_by_default(monkeypatch):
    for var in (
        "DATABASE_URL",
        "AURASTREAM_DB_HOST",
        "AURASTREAM_DB_PORT",
        "AURASTREAM_DB_NAME",
        "AURASTREAM_DB_USER",
        "AURASTREAM_DB_PASSWORD",
    ):
        monkeypatch.delenv(var, raising=False)

    settings = get_database_settings()
    assert settings.is_configured is False
    assert settings.database_url is None


def test_database_config_from_database_url(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://tester:secret@localhost:5432/aurastream_db")
    settings = get_database_settings()
    assert settings.is_configured is True
    assert settings.database_url == "postgresql+asyncpg://tester:secret@localhost:5432/aurastream_db"


def test_database_config_from_individual_env_vars(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("AURASTREAM_DB_HOST", "127.0.0.1")
    monkeypatch.setenv("AURASTREAM_DB_PORT", "5433")
    monkeypatch.setenv("AURASTREAM_DB_NAME", "aurastream")
    monkeypatch.setenv("AURASTREAM_DB_USER", "aurastream_user")
    monkeypatch.setenv("AURASTREAM_DB_PASSWORD", "env-secret")

    settings = get_database_settings()
    assert settings.is_configured is True
    assert (
        settings.database_url
        == "postgresql+asyncpg://aurastream_user:env-secret@127.0.0.1:5433/aurastream"
    )
    assert build_database_url(async_driver=True) == settings.database_url
    assert (
        build_database_url(async_driver=False)
        == "postgresql+psycopg2://aurastream_user:env-secret@127.0.0.1:5433/aurastream"
    )


def test_uuid_postgis_orm_metadata_and_report_media_fk():
    tables = Base.metadata.tables
    assert {"raw_reports", "incidents", "classification_results", "decisions", "report_media"}.issubset(
        tables.keys()
    )

    assert str(tables["raw_reports"].c["id"].type).startswith("UUID")
    assert str(tables["incidents"].c["id"].type).startswith("UUID")
    assert str(tables["report_media"].c["id"].type).startswith("UUID")
    assert str(tables["report_media"].c["report_id"].type).startswith("UUID")

    fk_targets = {fk.target_fullname for fk in tables["report_media"].c["report_id"].foreign_keys}
    assert "raw_reports.id" in fk_targets


@pytest.mark.asyncio
async def test_async_session_unconfigured_returns_none(monkeypatch):
    for var in ("DATABASE_URL", "AURASTREAM_DB_NAME", "AURASTREAM_DB_USER"):
        monkeypatch.delenv(var, raising=False)
    await reset_db_state()
    assert create_db_engine() is None
    assert get_session_factory() is None
    assert await check_db_connection() is None


@pytest.mark.asyncio
async def test_async_repository_save_and_query_decision_payload():
    added_objects: list[object] = []
    mock_session = AsyncMock()
    mock_session.add = MagicMock(side_effect=lambda obj: added_objects.append(obj))

    repo = AsyncDecisionRepository(mock_session)
    report_uuid = uuid.uuid4()
    inc_uuid = uuid.uuid4()

    classification = ClassificationResult(
        status="predicted",
        predicted_label="injured_or_dead_people",
        confidence=0.91,
        class_probabilities={"injured_or_dead_people": 0.91, "not_humanitarian": 0.09},
        model_version="humanitarian-baseline-v1",
    )
    decision = DecisionResult(
        suggested_priority="immediate",
        human_review_required=True,
        reason_codes=["CRITICAL_HUMANITARIAN_NEED", "HIGH_CONFIDENCE_CRITICAL"],
        explanation="High confidence prediction of 'injured_or_dead_people'.",
    )
    payload = AuraStreamDecisionPayload(
        report_id=str(report_uuid),
        timestamp=datetime(2026, 11, 30, 12, 0, 5, tzinfo=timezone.utc),
        classification=classification,
        decision=decision,
    )

    saved_cls, saved_dec = await repo.save_classification_and_decision(
        report_id=report_uuid,
        external_report_id="rep-db-001",
        incident_id=inc_uuid,
        payload=payload,
        commit=True,
    )

    assert isinstance(saved_cls, ClassificationResultRecord)
    assert isinstance(saved_dec, DecisionRecord)
    assert saved_cls.report_id == report_uuid
    assert saved_cls.external_report_id == "rep-db-001"
    assert saved_cls.humanitarian_category == "injured_or_dead_people"
    assert saved_cls.humanitarian_confidence == pytest.approx(0.91)

    assert saved_dec.classification_id == saved_cls.id
    assert saved_dec.incident_id == inc_uuid
    assert saved_dec.suggested_priority == "immediate"
    assert saved_dec.assigned_authority == "medical_and_rescue"
    assert saved_dec.human_review_required is True
    assert "CRITICAL_HUMANITARIAN_NEED" in saved_dec.reason_codes
    assert len(added_objects) == 2
    assert mock_session.flush.await_count == 2
    mock_session.commit.assert_awaited_once()

    latest_result = MagicMock()
    latest_result.scalar_one_or_none.return_value = saved_dec
    list_result = MagicMock()
    list_result.scalars.return_value.all.return_value = [saved_dec]
    mock_session.execute = AsyncMock(side_effect=[latest_result, list_result])

    latest = await repo.get_latest_decision_for_report(report_uuid)
    assert latest is saved_dec
    listed = await repo.list_decisions(priority="immediate", human_review_required=True)
    assert listed == [saved_dec]


def test_fastapi_endpoints_persist_with_async_dependency_override():
    saved_calls: list[tuple] = []

    class FakeAsyncRepo:
        def __init__(self):
            self.session = AsyncMock()

        async def get_report_by_id_or_external(self, _report_id):
            return None

        async def save_classification_and_decision(self, **kwargs):
            saved_calls.append((kwargs.get("external_report_id"), kwargs.get("payload")))
            return MagicMock(spec=ClassificationResultRecord), MagicMock(spec=DecisionRecord)

    test_app = FastAPI()
    test_app.include_router(router)
    fake_repo = FakeAsyncRepo()

    async def _override_repo():
        yield fake_repo

    test_app.dependency_overrides[get_async_decision_repository] = _override_repo
    client = TestClient(test_app)

    single_resp = client.post(
        "/api/v1/classify-report",
        json={
            "report_id": "api-db-001",
            "text": "People trapped under collapsed building needing urgent rescue",
            "location": {"latitude": 12.9716, "longitude": 77.5946, "address": "MG Road"},
        },
    )
    assert single_resp.status_code == 200
    assert single_resp.json()["report_id"] == "api-db-001"

    batch_resp = client.post(
        "/api/v1/batch-classify",
        json=[
            {"report_id": "api-db-batch-1", "text": "Volunteers distributing drinking water"},
            {"report_id": "api-db-batch-2", "text": ""},
        ],
    )
    assert batch_resp.status_code == 200
    assert len(batch_resp.json()) == 2
    assert [call[0] for call in saved_calls] == [
        "api-db-001",
        "api-db-batch-1",
        "api-db-batch-2",
    ]
    assert saved_calls[2][1].decision.suggested_priority == "invalid"
    test_app.dependency_overrides.clear()


def test_fastapi_endpoints_work_without_database_override():
    test_app = FastAPI()
    test_app.include_router(router)
    test_app.dependency_overrides[get_async_decision_repository] = lambda: None
    client = TestClient(test_app)

    resp = client.post(
        "/api/v1/classify-report",
        json={"report_id": "api-no-db-1", "text": "Power lines down on highway"},
    )
    assert resp.status_code == 200
    assert resp.json()["report_id"] == "api-no-db-1"
    test_app.dependency_overrides.clear()


@pytest.mark.skipif(
    not os.getenv("AURASTREAM_TEST_DATABASE_URL"),
    reason="Set AURASTREAM_TEST_DATABASE_URL to run live PostgreSQL integration test.",
)
@pytest.mark.asyncio
async def test_live_postgres_integration(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", os.environ["AURASTREAM_TEST_DATABASE_URL"])
    await reset_db_state()
    try:
        assert await check_db_connection() is True
    finally:
        await reset_db_state()
