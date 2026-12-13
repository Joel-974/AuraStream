
from datetime import datetime, timezone, timedelta

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from classification.schemas import DisasterReportInput, LocationModel
from database.models import Base
from database.repository import DecisionRepository
from incident_fusion.duplicate_detector import are_reports_duplicates
from incident_fusion.incident_manager import IncidentManager
from incident_fusion.incident_repository import IncidentRepository
from incident_fusion.spatiotemporal import (
    calculate_distance_km,
    are_locations_nearby,
    are_reports_close_in_time,
    are_reports_spatiotemporally_related,
    calculate_text_similarity,
)


@pytest.fixture
def db_session():
    """Create a temporary SQLite database for each test."""

    engine = create_engine("sqlite:///:memory:")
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
