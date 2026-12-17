
from datetime import datetime, timezone, timedelta

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from classification.ingestion_adapter import router as api_router
from classification.schemas import DisasterReportInput, LocationModel
from database.models import (
    Base,
    ClassificationResultRecord,
    DecisionRecord,
    DisasterReport,
    Incident,
)
from database.repository import DecisionRepository
from database.session import get_db
from incident_fusion.duplicate_detector import are_reports_duplicates
from incident_fusion.incident_manager import IncidentManager
from incident_fusion.incident_repository import IncidentRepository
from incident_fusion.spatiotemporal import (
    calculate_distance_km,
    are_locations_nearby,
    are_reports_close_in_time,
    are_reports_spatiotemporally_related,
    calculate_text_similarity,
    normalize_timestamp_utc,
)


@pytest.fixture
def db_session():
    """Create a temporary SQLite database for each test."""

    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)

    TestingSession = sessionmaker(
        bind=engine,
        autoflush=False,
        expire_on_commit=False,
    )

    session = TestingSession()
    yield session

    session.close()
    engine.dispose()


@pytest.fixture
def manager(db_session):
    return IncidentManager(db_session)


@pytest.fixture
def save_report(db_session):
    """Save a report using the existing DecisionRepository."""

    repository = DecisionRepository(db_session)

    def _save(report):
        repository.save_report(report)
        return report

    return _save


# --------------------------------------------------
# Spatiotemporal tests
# --------------------------------------------------

def test_calculate_distance():
    distance = calculate_distance_km(
        9.9312, 76.2673,
        9.9412, 76.2673,
    )
    assert 1.0 < distance < 1.2


def test_locations_nearby():
    assert are_locations_nearby(
        9.9312, 76.2673,
        9.9412, 76.2673,
    )


def test_locations_far_apart():
    assert not are_locations_nearby(
        9.9312, 76.2673,
        10.5, 76.2673,
    )


def test_negative_distance_raises_error():
    with pytest.raises(ValueError):
        are_locations_nearby(
            9.9312, 76.2673,
            9.9412, 76.2673,
            max_distance_km=-1,
        )


def test_reports_close_in_time():
    timestamp = datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc)

    assert are_reports_close_in_time(
        timestamp,
        timestamp + timedelta(hours=1),
    )


def test_reports_far_apart_in_time():
    timestamp = datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc)

    assert not are_reports_close_in_time(
        timestamp,
        timestamp + timedelta(hours=3),
    )


def test_spatiotemporal_match():
    timestamp = datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc)

    assert are_reports_spatiotemporally_related(
        9.9312, 76.2673, timestamp,
        9.9412, 76.2673, timestamp + timedelta(hours=1),
    )


def test_spatiotemporal_mismatch():
    timestamp = datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc)

    assert not are_reports_spatiotemporally_related(
        9.9312, 76.2673, timestamp,
        10.5, 76.2673, timestamp + timedelta(hours=1),
    )


# --------------------------------------------------
# Text similarity tests
# --------------------------------------------------

def test_similar_report_text():
    similarity = calculate_text_similarity(
        "Flooding reported near the city bridge",
        "Flooding reported near the city bridge area",
    )
    assert similarity > 0.8


def test_different_report_text():
    similarity = calculate_text_similarity(
        "Flooding near the bridge",
        "Fire reported in a forest",
    )
    assert similarity < 0.5


def test_empty_report_text():
    assert calculate_text_similarity(
        "",
        "Flooding near the bridge",
    ) == 0.0


# --------------------------------------------------
# Duplicate detection tests
# --------------------------------------------------

def test_similar_reports_are_duplicates():
    timestamp = datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc)

    report1 = DisasterReportInput(
        report_id="R1",
        text="Severe flooding reported near the city bridge",
        timestamp=timestamp,
        location=LocationModel(latitude=9.9312, longitude=76.2673),
    )

    report2 = DisasterReportInput(
        report_id="R2",
        text="Severe flooding reported near the city bridge area",
        timestamp=timestamp + timedelta(hours=1),
        location=LocationModel(latitude=9.9412, longitude=76.2673),
    )

    assert are_reports_duplicates(report1, report2)


def test_different_reports_are_not_duplicates():
    timestamp = datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc)

    report1 = DisasterReportInput(
        report_id="R1",
        text="Severe flooding reported near the city bridge",
        timestamp=timestamp,
        location=LocationModel(latitude=9.9312, longitude=76.2673),
    )

    report2 = DisasterReportInput(
        report_id="R2",
        text="Forest fire reported in a nearby forest",
        timestamp=timestamp + timedelta(hours=1),
        location=LocationModel(latitude=9.9412, longitude=76.2673),
    )

    assert not are_reports_duplicates(report1, report2)


def test_reports_without_location_are_not_duplicates():
    timestamp = datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc)

    report1 = DisasterReportInput(
        report_id="R1",
        text="Severe flooding reported near the city bridge",
        timestamp=timestamp,
    )

    report2 = DisasterReportInput(
        report_id="R2",
        text="Severe flooding reported near the city bridge",
        timestamp=timestamp,
    )

    assert not are_reports_duplicates(report1, report2)


# --------------------------------------------------
# Database-backed IncidentManager tests
# --------------------------------------------------

def test_incident_manager_creates_new_incident(
    db_session, manager, save_report
):
    timestamp = datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc)

    report = DisasterReportInput(
        report_id="R1",
        text="Flooding near the city bridge",
        timestamp=timestamp,
        location=LocationModel(latitude=9.9312, longitude=76.2673),
    )

    save_report(report)

    incident_id = manager.add_report(report)

    assert incident_id == "INC-0001"
    assert len(manager.get_incident(incident_id)) == 1


def test_incident_manager_groups_duplicate_reports(
    db_session, manager, save_report
):
    timestamp = datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc)

    report1 = DisasterReportInput(
        report_id="R1",
        text="Severe flooding near the city bridge",
        timestamp=timestamp,
        location=LocationModel(latitude=9.9312, longitude=76.2673),
    )

    report2 = DisasterReportInput(
        report_id="R2",
        text="Severe flooding near the city bridge area",
        timestamp=timestamp + timedelta(hours=1),
        location=LocationModel(latitude=9.9412, longitude=76.2673),
    )

    save_report(report1)
    save_report(report2)

    incident1 = manager.add_report(report1)
    incident2 = manager.add_report(report2)

    assert incident1 == incident2
    assert len(manager.get_incident(incident1)) == 2


def test_incident_manager_separates_different_incidents(
    db_session, manager, save_report
):
    timestamp = datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc)

    report1 = DisasterReportInput(
        report_id="R1",
        text="Severe flooding near the city bridge",
        timestamp=timestamp,
        location=LocationModel(latitude=9.9312, longitude=76.2673),
    )

    report2 = DisasterReportInput(
        report_id="R2",
        text="Forest fire reported in a nearby forest",
        timestamp=timestamp + timedelta(hours=1),
        location=LocationModel(latitude=9.9412, longitude=76.2673),
    )

    save_report(report1)
    save_report(report2)

    incident1 = manager.add_report(report1)
    incident2 = manager.add_report(report2)

    assert incident1 != incident2
    assert len(manager.get_incident(incident1)) == 1
    assert len(manager.get_incident(incident2)) == 1


def test_incident_manager_does_not_add_same_report_twice(
    db_session, manager, save_report
):
    timestamp = datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc)

    report = DisasterReportInput(
        report_id="R1",
        text="Flooding near the city bridge",
        timestamp=timestamp,
        location=LocationModel(latitude=9.9312, longitude=76.2673),
    )

    save_report(report)

    first_incident = manager.add_report(report)
    second_incident = manager.add_report(report)

    assert first_incident == second_incident
    assert len(manager.get_incident(first_incident)) == 1


def test_incident_manager_retrieves_existing_incident(
    manager, save_report
):
    timestamp = datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc)

    report = DisasterReportInput(
        report_id="R1",
        text="Flooding near the city bridge",
        timestamp=timestamp,
        location=LocationModel(latitude=9.9312, longitude=76.2673),
    )

    save_report(report)

    incident_id = manager.add_report(report)
    retrieved_reports = manager.get_incident(incident_id)

    assert len(retrieved_reports) == 1
    assert retrieved_reports[0].report_id == "R1"


def test_incident_manager_returns_empty_list_for_unknown_incident(manager):
    result = manager.get_incident("INC-9999")

    assert result == []


def test_incident_manager_merges_two_incidents(
    manager, save_report
):
    timestamp = datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc)

    report1 = DisasterReportInput(
        report_id="R1",
        text="Flooding near the city bridge",
        timestamp=timestamp,
        location=LocationModel(latitude=9.9312, longitude=76.2673),
    )

    report2 = DisasterReportInput(
        report_id="R2",
        text="Forest fire in the nearby forest",
        timestamp=timestamp,
        location=LocationModel(latitude=10.5, longitude=76.2673),
    )

    save_report(report1)
    save_report(report2)

    incident1 = manager.add_report(report1)
    incident2 = manager.add_report(report2)

    result = manager.merge_incidents(incident1, incident2)

    assert result is True
    assert len(manager.get_incident(incident1)) == 2
    assert manager.get_incident(incident2) == []


def test_incident_manager_does_not_merge_unknown_incident(manager):
    result = manager.merge_incidents("INC-0001", "INC-9999")

    assert result is False


def test_incident_manager_does_not_merge_same_incident(manager):
    result = manager.merge_incidents("INC-0001", "INC-0001")

    assert result is False


# --------------------------------------------------
# Stage 1 regression tests
# --------------------------------------------------

def test_calculate_distance_antipodal_clamping():
    eq_antipodal = calculate_distance_km(0.0, 0.0, 0.0, 180.0)
    pole_antipodal = calculate_distance_km(90.0, 0.0, -90.0, 0.0)
    general_antipodal = calculate_distance_km(37.7749, -122.4194, -37.7749, 57.5806)

    for distance in (eq_antipodal, pole_antipodal, general_antipodal):
        assert 20000.0 < distance < 20030.0


def test_naive_and_mixed_timezone_timestamps_normalized_to_utc():
    naive_ts = datetime(2026, 12, 9, 10, 0)
    utc_ts = datetime(2026, 12, 9, 11, 0, tzinfo=timezone.utc)
    ist_ts = datetime(2026, 12, 9, 16, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))  # 10:30 UTC

    assert normalize_timestamp_utc(naive_ts) == datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc)
    assert normalize_timestamp_utc(ist_ts) == datetime(2026, 12, 9, 10, 30, tzinfo=timezone.utc)
    assert are_reports_close_in_time(naive_ts, utc_ts, max_time_difference_hours=2.0)
    assert are_reports_close_in_time(ist_ts, utc_ts, max_time_difference_hours=1.0)


def test_incident_manager_handles_naive_incoming_timestamp(db_session, manager, save_report):
    aware_ts = datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc)
    naive_ts = datetime(2026, 12, 9, 10, 30)

    report1 = DisasterReportInput(
        report_id="R-TS-1",
        text="Severe flooding reported near the city bridge",
        timestamp=aware_ts,
        location=LocationModel(latitude=9.9312, longitude=76.2673),
    )
    report2 = DisasterReportInput(
        report_id="R-TS-2",
        text="Severe flooding reported near the city bridge area",
        timestamp=naive_ts,
        location=LocationModel(latitude=9.9412, longitude=76.2673),
    )

    save_report(report1)
    save_report(report2)

    inc1 = manager.add_report(report1)
    inc2 = manager.add_report(report2)
    assert inc1 == inc2


def test_add_report_rolls_back_orphan_incident_when_assignment_fails(
    db_session, manager, save_report, monkeypatch
):
    report = DisasterReportInput(
        report_id="R-ORPHAN-1",
        text="Bridge collapsed after flash floods",
        timestamp=datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc),
        location=LocationModel(latitude=9.9312, longitude=76.2673),
    )
    save_report(report)

    monkeypatch.setattr(manager.repository, "assign_report", lambda *args, **kwargs: False)

    with pytest.raises(RuntimeError, match="Could not assign report"):
        manager.add_report(report)

    assert db_session.scalars(select(Incident)).all() == []


def test_api_single_and_batch_atomic_commit_and_rollback(db_session, monkeypatch):
    test_app = FastAPI()
    test_app.include_router(api_router)
    test_app.dependency_overrides[get_db] = lambda: db_session
    client = TestClient(test_app)

    # 1. Batch classify groups duplicate reports in one atomic transaction
    batch_resp = client.post(
        "/api/v1/batch-classify",
        json=[
            {
                "report_id": "BATCH-FUSE-1",
                "text": "Severe flooding reported near the city bridge",
                "timestamp": "2026-12-09T10:00:00Z",
                "location": {"latitude": 9.9312, "longitude": 76.2673},
            },
            {
                "report_id": "BATCH-FUSE-2",
                "text": "Severe flooding reported near the city bridge area",
                "timestamp": "2026-12-09T10:30:00",
                "location": {"latitude": 9.9412, "longitude": 76.2673},
            },
        ],
    )
    assert batch_resp.status_code == 200
    incidents = db_session.scalars(select(Incident)).all()
    reports = db_session.scalars(select(DisasterReport)).all()
    assert len(incidents) == 1
    assert len(reports) == 2
    assert reports[0].incident_id == incidents[0].id
    assert reports[1].incident_id == incidents[0].id

    # 2. Failure during IncidentManager.add_report rolls back report, classification, decision, and incident
    def _fail_add_report(*_args, **_kwargs):
        raise RuntimeError("Simulated fusion failure")

    monkeypatch.setattr(IncidentManager, "add_report", _fail_add_report)

    fail_resp = client.post(
        "/api/v1/classify-report",
        json={
            "report_id": "SINGLE-FAIL-1",
            "text": "Collapsed building on main street",
            "timestamp": "2026-12-09T11:00:00",
            "location": {"latitude": 9.9312, "longitude": 76.2673},
        },
    )
    assert fail_resp.status_code == 500
    assert db_session.scalar(
        select(DisasterReport).where(DisasterReport.report_id == "SINGLE-FAIL-1")
    ) is None
    assert len(db_session.scalars(select(ClassificationResultRecord)).all()) == 2
    assert len(db_session.scalars(select(DecisionRecord)).all()) == 2
    assert len(db_session.scalars(select(Incident)).all()) == 1

    test_app.dependency_overrides.clear()
