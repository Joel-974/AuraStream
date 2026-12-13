
"""Live PostgreSQL integration test for Module 6 incident fusion."""

from datetime import datetime, timezone, timedelta
from uuid import uuid4

import pytest
from sqlalchemy import delete, select

from database.models import DisasterReport, Incident
from database.repository import DecisionRepository
from database.session import get_engine, get_session_factory
from classification.schemas import DisasterReportInput, LocationModel
from incident_fusion.incident_manager import IncidentManager


def test_postgres_incident_fusion():
    """Test incident creation, duplicate grouping, merging and cleanup."""

    engine = get_engine()

    if engine is None:
        pytest.skip("PostgreSQL database is not configured.")

    if engine.dialect.name != "postgresql":
        pytest.skip("This integration test requires PostgreSQL.")

    session_factory = get_session_factory()

    if session_factory is None:
        pytest.skip("PostgreSQL session factory is unavailable.")

    test_tag = uuid4().hex

    report_ids = [
        f"pg-module6-{test_tag}-{number}"
        for number in range(1, 4)
    ]

    session = session_factory()

    created_public_incident_ids = set()

    try:
        # Record existing incidents so cleanup never deletes them.
        preexisting_incident_ids = set(
            session.scalars(select(Incident.id)).all()
        )

        repository = DecisionRepository(session)
        manager = IncidentManager(session)

        timestamp = datetime.now(timezone.utc)

        # Unique identifier at the beginning reduces accidental
        # similarity with reports from previous tests.
        report1 = DisasterReportInput(
            report_id=report_ids[0],
            text=f"{test_tag} severe flooding near the city bridge",
            timestamp=timestamp,
            location=LocationModel(
                latitude=9.9312,
                longitude=76.2673,
            ),
        )

        report2 = DisasterReportInput(
            report_id=report_ids[1],
            text=f"{test_tag} severe flooding near the city bridge area",
            timestamp=timestamp + timedelta(minutes=30),
            location=LocationModel(
                latitude=9.9322,
                longitude=76.2673,
            ),
        )

        report3 = DisasterReportInput(
            report_id=report_ids[2],
            text=f"{test_tag} forest fire reported in a distant forest",
            timestamp=timestamp + timedelta(hours=5),
            location=LocationModel(
                latitude=10.5,
                longitude=76.2673,
            ),
        )

        # Save reports before incident assignment.
        for report in (report1, report2, report3):
            repository.save_report(report)

        # Similar reports should join the same incident.
        incident1 = manager.add_report(report1)
        created_public_incident_ids.add(incident1)

        incident2 = manager.add_report(report2)
        created_public_incident_ids.add(incident2)

        assert incident1 == incident2, (
            f"Expected duplicate reports to share an incident, "
            f"but received {incident1} and {incident2}."
        )

        # A different event should create another incident.
        incident3 = manager.add_report(report3)
        created_public_incident_ids.add(incident3)

        assert incident3 != incident1

        assert len(manager.get_incident(incident1)) == 2
        assert len(manager.get_incident(incident3)) == 1

        # Merge the two incidents.
        assert manager.merge_incidents(incident1, incident3) is True

        assert len(manager.get_incident(incident1)) == 3
        assert manager.get_incident(incident3) == []

    finally:
        try:
            session.rollback()

            # Find only incidents created by this test.
            test_incident_ids = set()

            if created_public_incident_ids:
                found_ids = session.scalars(
                    select(Incident.id).where(
                        Incident.incident_id.in_(
                            created_public_incident_ids
                        )
                    )
                ).all()

                test_incident_ids = (
                    set(found_ids) - preexisting_incident_ids
                )

            # Delete only this test's reports.
            session.execute(
                delete(DisasterReport).where(
                    DisasterReport.report_id.in_(report_ids)
                )
            )

            if test_incident_ids:
                # Clear references between test-created incidents.
                session.execute(
                    Incident.__table__.update()
                    .where(
                        Incident.id.in_(test_incident_ids)
                    )
                    .values(merged_into=None)
                )

                # Delete only incidents created by this test.
                session.execute(
                    delete(Incident).where(
                        Incident.id.in_(test_incident_ids)
                    )
                )

            session.commit()

        except Exception:
            session.rollback()
            raise

        finally:
            session.close()
