import uuid

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import select

from classification.ingestion_adapter import (
    get_decision_repository,
    router,
)
from database.models import DisasterReport, Incident
from database.repository import DecisionRepository
from database.session import get_session_factory


@pytest.mark.skipif(
    get_session_factory() is None,
    reason="PostgreSQL database is not configured",
)
def test_postgres_api_assigns_report_to_incident():
    SessionLocal = get_session_factory()
    assert SessionLocal is not None

    app = FastAPI()
    app.include_router(router)

    def provide_repository():
        with SessionLocal() as session:
            yield DecisionRepository(session)

    app.dependency_overrides[get_decision_repository] = provide_repository

    report_id = f"api-test-{uuid.uuid4().hex}"
    unique_text = (
        f"Unique emergency incident {uuid.uuid4().hex}: "
        "severe flooding damaged a remote bridge."
    )

    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/classify-report",
                json={
                    "report_id": report_id,
                    "text": unique_text,
                    "modalities_available": ["text"],
                },
            )

        assert response.status_code == 200, response.text

        with SessionLocal() as session:
            saved_report = session.scalars(
                select(DisasterReport).where(
                    DisasterReport.report_id == report_id
                )
            ).first()

            assert saved_report is not None
            assert saved_report.incident_id is not None

            incident = session.get(Incident, saved_report.incident_id)
            assert incident is not None
            assert incident.status == "active"

    finally:
        with SessionLocal() as session:
            saved_report = session.scalars(
                select(DisasterReport).where(
                    DisasterReport.report_id == report_id
                )
            ).first()

            if saved_report is not None:
                incident_internal_id = saved_report.incident_id
                session.delete(saved_report)
                session.flush()

                if incident_internal_id is not None:
                    incident = session.get(Incident, incident_internal_id)

                    if incident is not None:
                        # Delete only the incident created for this test,
                        # and only if no reports still reference it.
                        remaining_reports = session.scalars(
                            select(DisasterReport).where(
                                DisasterReport.incident_id == incident.id
                            )
                        ).first()

                        if remaining_reports is None:
                            session.delete(incident)

                session.commit()