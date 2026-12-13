
import pytest

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database.models import Base, DisasterReport, Incident
from incident_fusion.incident_repository import IncidentRepository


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
def repository():
    return IncidentRepository()


def test_create_incident(db_session, repository):
    incident = repository.create_incident(
        db_session,
        "INC-0001",
    )

    assert incident.incident_id == "INC-0001"
    assert incident.status == "active"


def test_get_existing_incident(db_session, repository):
    repository.create_incident(db_session, "INC-0001")

    incident = repository.get_incident(
        db_session,
        "INC-0001",
    )

    assert incident is not None
    assert incident.incident_id == "INC-0001"


def test_get_unknown_incident(db_session, repository):
    incident = repository.get_incident(
        db_session,
        "INC-9999",
    )

    assert incident is None


def test_assign_report_to_incident(db_session, repository):
    incident = repository.create_incident(
        db_session,
        "INC-0001",
    )

    report = DisasterReport(
        report_id="R1",
        text="Flooding near the city bridge",
        latitude=9.9312,
        longitude=76.2673,
    )

    db_session.add(report)
    db_session.commit()

    result = repository.assign_report(
        db_session,
        "R1",
        "INC-0001",
    )

    assert result is True
    assert report.incident_id == incident.id


def test_get_incident_reports(db_session, repository):
    incident = repository.create_incident(
        db_session,
        "INC-0001",
    )

    report = DisasterReport(
        report_id="R1",
        text="Flooding near the city bridge",
        incident_id=incident.id,
    )

    db_session.add(report)
    db_session.commit()

    reports = repository.get_incident_reports(
        db_session,
        "INC-0001",
    )

    assert len(reports) == 1
    assert reports[0].report_id == "R1"


def test_merge_incidents(db_session, repository):
    primary = repository.create_incident(
        db_session,
        "INC-0001",
    )

    secondary = repository.create_incident(
        db_session,
        "INC-0002",
    )

    report = DisasterReport(
        report_id="R2",
        text="Another flooding report",
        incident_id=secondary.id,
    )

    db_session.add(report)
    db_session.commit()

    result = repository.merge_incidents(
        db_session,
        "INC-0001",
        "INC-0002",
    )

    db_session.refresh(report)
    db_session.refresh(secondary)

    assert result is True
    assert report.incident_id == primary.id
    assert secondary.status == "merged"
    assert secondary.merged_into == primary.id
