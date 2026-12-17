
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


def test_cannot_reassign_report_to_another_incident(
    db_session,
    repository,
):
    first = repository.create_incident(
        db_session,
        "INC-0001",
    )

    repository.create_incident(
        db_session,
        "INC-0002",
    )

    report = DisasterReport(
        report_id="R1",
        text="Flooding near the city bridge",
        incident_id=first.id,
    )

    db_session.add(report)
    db_session.commit()

    result = repository.assign_report(
        db_session,
        "R1",
        "INC-0002",
    )

    db_session.refresh(report)

    assert result is False
    assert report.incident_id == first.id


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


def test_merge_rejects_existing_circular_merge_chain(
    db_session,
    repository,
):
    primary = repository.create_incident(
        db_session,
        "INC-0001",
    )

    secondary = repository.create_incident(
        db_session,
        "INC-0002",
    )

    # Simulate an existing merge chain that points from
    # the primary incident to the proposed secondary.
    primary.merged_into = secondary.id
    db_session.commit()

    result = repository.merge_incidents(
        db_session,
        "INC-0001",
        "INC-0002",
    )

    assert result is False

    db_session.refresh(primary)
    db_session.refresh(secondary)

    assert primary.merged_into == secondary.id
    assert secondary.status == "active"
    assert secondary.merged_into is None


def test_repository_commit_false_rolls_back_atomically(
    db_session,
    repository,
):
    repository.create_incident(
        db_session,
        "INC-ATOMIC-1",
        commit=False,
    )

    assert repository.get_incident(
        db_session,
        "INC-ATOMIC-1",
    ) is not None

    db_session.rollback()

    assert repository.get_incident(
        db_session,
        "INC-ATOMIC-1",
    ) is None

def test_merge_rejects_longer_chain_that_would_create_cycle(
    db_session,
    repository,
):
    primary = repository.create_incident(db_session, "INC-0001")
    middle = repository.create_incident(db_session, "INC-0002")
    secondary = repository.create_incident(db_session, "INC-0003")

    # Existing chain: Primary -> Middle -> Secondary
    primary.merged_into = middle.id
    middle.merged_into = secondary.id
    db_session.commit()

    result = repository.merge_incidents(
        db_session,
        "INC-0001",
        "INC-0003",
    )

    assert result is False

    db_session.refresh(primary)
    db_session.refresh(middle)
    db_session.refresh(secondary)

    assert primary.merged_into == middle.id
    assert middle.merged_into == secondary.id
    assert secondary.status == "active"
    assert secondary.merged_into is None


def test_merge_rejects_already_corrupted_circular_chain(
    db_session,
    repository,
):
    primary = repository.create_incident(db_session, "INC-0001")
    middle = repository.create_incident(db_session, "INC-0002")
    secondary = repository.create_incident(db_session, "INC-0003")

    # Corrupted chain: Primary -> Middle -> Primary
    primary.merged_into = middle.id
    middle.merged_into = primary.id
    db_session.commit()

    result = repository.merge_incidents(
        db_session,
        "INC-0001",
        "INC-0003",
    )

    assert result is False

    db_session.refresh(primary)
    db_session.refresh(middle)
    db_session.refresh(secondary)

    assert primary.merged_into == middle.id
    assert middle.merged_into == primary.id
    assert secondary.status == "active"
    assert secondary.merged_into is None
