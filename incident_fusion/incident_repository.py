
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from database.models import Incident, DisasterReport


class IncidentRepository:
    """Handle database operations for disaster incidents."""

    def create_incident(
        self,
        session: Session,
        incident_id: str,
    ) -> Incident:
        """Create and save a new incident."""

        try:
            incident = Incident(
                incident_id=incident_id,
                status="active",
            )
            session.add(incident)
            session.commit()
            session.refresh(incident)
            return incident
        except Exception:
            session.rollback()
            raise

    def get_incident(
        self,
        session: Session,
        incident_id: str,
    ) -> Optional[Incident]:
        """Retrieve an incident using its public incident ID."""

        statement = select(Incident).where(
            Incident.incident_id == incident_id
        )
        return session.scalars(statement).first()

    def assign_report(
        self,
        session: Session,
        report_id: str,
        incident_id: str,
    ) -> bool:
        """Assign an existing disaster report to an active incident."""

        try:
            report = session.scalars(
                select(DisasterReport).where(
                    DisasterReport.report_id == report_id
                )
            ).first()

            incident = self.get_incident(session, incident_id)

            if (
                report is None
                or incident is None
                or incident.status != "active"
                or incident.merged_into is not None
            ):
                return False

            report.incident_id = incident.id
            session.commit()
            return True

        except Exception:
            session.rollback()
            raise

    def get_incident_reports(
        self,
        session: Session,
        incident_id: str,
    ) -> list[DisasterReport]:
        """Retrieve all reports belonging to an incident."""

        incident = self.get_incident(session, incident_id)

        if incident is None:
            return []

        return list(incident.reports)

    def merge_incidents(
        self,
        session: Session,
        primary_incident_id: str,
        secondary_incident_id: str,
    ) -> bool:
        """Merge a secondary incident into a primary incident."""

        if primary_incident_id == secondary_incident_id:
            return False

        try:
            primary = self.get_incident(session, primary_incident_id)
            secondary = self.get_incident(session, secondary_incident_id)

            if primary is None or secondary is None:
                return False

            if (
                primary.status != "active"
                or primary.merged_into is not None
                or secondary.status != "active"
                or secondary.merged_into is not None
            ):
                return False

            # Prevent merging an incident into one of its descendants.
            current = primary
            visited = set()

            while current.merged_into is not None:
                if current.id in visited:
                    return False

                visited.add(current.id)

                if current.merged_into == secondary.id:
                    return False

                current = session.get(Incident, current.merged_into)

                if current is None:
                    return False

            # Move all reports into the primary incident.
            for report in list(secondary.reports):
                report.incident_id = primary.id

            secondary.status = "merged"
            secondary.merged_into = primary.id

            session.commit()
            return True

        except Exception:
            session.rollback()
            raise
