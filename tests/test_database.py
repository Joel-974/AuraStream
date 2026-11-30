"""
Tests for AuraStream PostgreSQL configuration, SQLAlchemy models,
DecisionRepository, and FastAPI persistence dependency injection.
"""

import os
from datetime import datetime, timezone
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from classification.ingestion_adapter import get_decision_repository, router
from classification.schemas import (
    AuraStreamDecisionPayload,
    ClassificationResult,
    DecisionResult,
    DisasterReportInput,
    LocationModel,
)
from database.config import get_database_settings
from database.models import Base, ClassificationResultRecord, DecisionRecord, DisasterReport
from database.repository import DecisionRepository
from database.session import check_db_connection, get_db, init_db, reset_db_state


@pytest.fixture()
def db_session():
    """Provide an isolated in-memory SQLite SQLAlchemy session for fast offline tests."""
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
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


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
    assert settings.database_url == "postgresql+psycopg://tester:secret@localhost:5432/aurastream_db"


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
        == "postgresql+psycopg://aurastream_user:env-secret@127.0.0.1:5433/aurastream"
    )


def test_repository_save_and_query_decision_payload(db_session):
    repo = DecisionRepository(db_session)
    report = DisasterReportInput(
        report_id="rep-db-001",
        text="Bridge collapsed after flash floods; multiple injured people stranded.",
        timestamp=datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc),
        location=LocationModel(latitude=9.9312, longitude=76.2673, address="Route 9, Ernakulam"),
        modalities_available=["text"],
        metadata={"source": "citizen_app"},
    )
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
        report_id=report.report_id,
        timestamp=datetime(2026, 11, 30, 12, 0, 5, tzinfo=timezone.utc),
        classification=classification,
        decision=decision,
    )

    saved_report, saved_cls, saved_dec = repo.save_decision_payload(report, payload)

    assert saved_report.id is not None
    assert saved_report.report_id == "rep-db-001"
    assert saved_report.latitude == pytest.approx(9.9312)
    assert saved_report.longitude == pytest.approx(76.2673)
    assert saved_report.address == "Route 9, Ernakulam"
    assert saved_report.report_metadata == {"source": "citizen_app"}

    assert saved_cls.report_id == saved_report.id
    assert saved_cls.predicted_label == "injured_or_dead_people"
    assert saved_cls.class_probabilities["injured_or_dead_people"] == pytest.approx(0.91)

    assert saved_dec.report_id == saved_report.id
    assert saved_dec.classification_id == saved_cls.id
    assert saved_dec.suggested_priority == "immediate"
    assert saved_dec.human_review_required is True
    assert "CRITICAL_HUMANITARIAN_NEED" in saved_dec.reason_codes

    latest = repo.get_latest_decision_for_report("rep-db-001")
    assert latest is not None
    assert latest.id == saved_dec.id
    assert latest.report.report_id == "rep-db-001"
    assert latest.classification.model_version == "humanitarian-baseline-v1"


def test_repository_reuses_report_row_on_duplicate_report_id(db_session):
    repo = DecisionRepository(db_session)
    report = DisasterReportInput(report_id="rep-dup-1", text="Initial flood update")

    payload_v1 = AuraStreamDecisionPayload(
        report_id="rep-dup-1",
        classification=ClassificationResult(
            status="predicted",
            predicted_label="other_relevant_information",
            confidence=0.70,
            model_version="v1",
        ),
        decision=DecisionResult(
            suggested_priority="medium",
            human_review_required=True,
            reason_codes=["SITUATIONAL_AWARENESS"],
            explanation="Initial triage",
        ),
    )
    payload_v2 = AuraStreamDecisionPayload(
        report_id="rep-dup-1",
        classification=ClassificationResult(
            status="predicted",
            predicted_label="infrastructure_and_utility_damage",
            confidence=0.85,
            model_version="v2",
        ),
        decision=DecisionResult(
            suggested_priority="immediate",
            human_review_required=True,
            reason_codes=["CRITICAL_HUMANITARIAN_NEED", "HIGH_CONFIDENCE_CRITICAL"],
            explanation="Re-evaluated triage",
        ),
    )

    repo.save_decision_payload(report, payload_v1)
    repo.save_decision_payload(report, payload_v2)

    reports = db_session.scalars(select(DisasterReport)).all()
    classifications = db_session.scalars(select(ClassificationResultRecord)).all()
    decisions = repo.list_decisions()

    assert len(reports) == 1
    assert len(classifications) == 2
    assert len(decisions) == 2
    assert repo.get_latest_decision_for_report("rep-dup-1").suggested_priority == "immediate"


def test_repository_filter_decisions_by_priority_and_review(db_session):
    repo = DecisionRepository(db_session)
    samples = [
        ("r1", "immediate", True),
        ("r2", "low", False),
        ("r3", "requires_review", True),
    ]
    for rep_id, priority, review_req in samples:
        report = DisasterReportInput(report_id=rep_id, text=f"Sample report {rep_id}")
        payload = AuraStreamDecisionPayload(
            report_id=rep_id,
            classification=ClassificationResult(
                status="predicted",
                predicted_label="not_humanitarian" if not review_req else "injured_or_dead_people",
                confidence=0.90,
                model_version="test-v1",
            ),
            decision=DecisionResult(
                suggested_priority=priority,
                human_review_required=review_req,
                reason_codes=["TEST_CODE"],
                explanation="Test",
            ),
        )
        repo.save_decision_payload(report, payload)

    assert len(repo.list_decisions(priority="immediate")) == 1
    assert len(repo.list_decisions(human_review_required=True)) == 2
    assert len(repo.list_decisions(human_review_required=False)) == 1


def test_fastapi_endpoints_persist_with_dependency_override(db_session):
    test_app = FastAPI()
    test_app.include_router(router)

    def _override_get_db():
        yield db_session

    test_app.dependency_overrides[get_db] = _override_get_db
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
    single_data = single_resp.json()
    assert single_data["report_id"] == "api-db-001"

    batch_resp = client.post(
        "/api/v1/batch-classify",
        json=[
            {"report_id": "api-db-batch-1", "text": "Volunteers distributing drinking water"},
            {"report_id": "api-db-batch-2", "text": ""},
        ],
    )
    assert batch_resp.status_code == 200
    assert len(batch_resp.json()) == 2

    repo = DecisionRepository(db_session)
    assert repo.get_report_by_report_id("api-db-001") is not None
    assert repo.get_report_by_report_id("api-db-batch-1") is not None
    empty_dec = repo.get_latest_decision_for_report("api-db-batch-2")
    assert empty_dec is not None
    assert empty_dec.suggested_priority == "invalid"

    test_app.dependency_overrides.clear()


def test_fastapi_endpoints_work_without_database_override():
    test_app = FastAPI()
    test_app.include_router(router)
    test_app.dependency_overrides[get_decision_repository] = lambda: None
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
def test_live_postgres_integration(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", os.environ["AURASTREAM_TEST_DATABASE_URL"])
    reset_db_state()
    try:
        assert check_db_connection() is True
        assert init_db() is True

        gen = get_db()
        session = next(gen)
        assert session is not None
        repo = DecisionRepository(session)
        report = DisasterReportInput(
            report_id="pg-live-test-001",
            text="Flash floods damaged main highway bridge",
        )
        payload = AuraStreamDecisionPayload(
            report_id="pg-live-test-001",
            classification=ClassificationResult(
                status="predicted",
                predicted_label="infrastructure_and_utility_damage",
                confidence=0.88,
                class_probabilities={"infrastructure_and_utility_damage": 0.88},
                model_version="humanitarian-baseline-v1",
            ),
            decision=DecisionResult(
                suggested_priority="immediate",
                human_review_required=True,
                reason_codes=["CRITICAL_HUMANITARIAN_NEED", "HIGH_CONFIDENCE_CRITICAL"],
                explanation="Live PostgreSQL verification record",
            ),
        )
        repo.save_decision_payload(report, payload)
        fetched = repo.get_latest_decision_for_report("pg-live-test-001")
        assert fetched is not None
        assert fetched.suggested_priority == "immediate"
        session.close()
    finally:
        reset_db_state()
