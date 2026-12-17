
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from database.models import Incident, DisasterReport


class IncidentRepository:
    """Handle database operations for disaster incidents."""

    LOCK_KEY = 724190001

    def _acquire_incident_lock(self, session: Session) -> None:
        """Serialize incident mutations on PostgreSQL."""
        if session.get_bind().dialect.name == "postgresql":
            session.execute(
                text("SELECT pg_advisory_xact_lock(:lock_key)"),
                {"lock_key": self.LOCK_KEY},
            )

    def _would_create_merge_cycle(
        self,
        session: Session,
        primary: Incident,
        secondary: Incident,
    ) -> bool:
        """Check whether merging secondary into primary creates a cycle.

        Follow the existing merged_into chain from the primary incident.
        A cycle exists if that chain reaches the secondary incident or
        revisits an incident already encountered.
        """
        current_id = primary.merged_into
        visited = {primary.id}

        while current_id is not None:
            if current_id == secondary.id:
                return True

            if current_id in visited:
                return True

            visited.add(current_id)

            current = session.get(Incident, current_id)

            if current is None:
                # Treat an invalid merge chain as unsafe.
                return True

            current_id = current.merged_into

        return False

    def create_incident(
        self,
        session,
        incident_id,
        *,
        commit=True,
    ):
        try:
            self._acquire_incident_lock(session)

            incident = Incident(
                incident_id=incident_id,
                status="active",
            )

            session.add(incident)
            session.flush()

            if commit:
                session.commit()
                session.refresh(incident)

            return incident

        except Exception:
            if commit:
                session.rollback()
            raise

    def get_incident(self, session, incident_id):
        statement = select(Incident).where(
            Incident.incident_id == incident_id
        )
        return session.scalars(statement).first()

    def assign_report(
        self,
        session,
        report_id,
        incident_id,
        *,
        commit=True,
    ):
        try:
            self._acquire_incident_lock(session)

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

            # Prevent silently moving a report between incidents.
            if (
                report.incident_id is not None
                and report.incident_id != incident.id
            ):
                return False

            report.incident_id = incident.id
            session.flush()

            if commit:
                session.commit()

            return True

        except Exception:
            if commit:
                session.rollback()
            raise

    def get_incident_reports(self, session, incident_id):
        incident = self.get_incident(session, incident_id)

        if incident is None:
            return []

        statement = select(DisasterReport).where(
            DisasterReport.incident_id == incident.id
        )

        return list(session.scalars(statement).all())

    def merge_incidents(
        self,
        session,
        primary_incident_id,
        secondary_incident_id,
        *,
        commit=True,
    ):
        if primary_incident_id == secondary_incident_id:
            return False

        try:
            self._acquire_incident_lock(session)

            incident_ids = sorted(
                [primary_incident_id, secondary_incident_id]
            )

            statement = (
                select(Incident)
                .where(Incident.incident_id.in_(incident_ids))
                .order_by(Incident.id)
                .with_for_update()
            )

            incidents = session.scalars(statement).all()

            incident_map = {
                incident.incident_id: incident
                for incident in incidents
            }

            primary = incident_map.get(primary_incident_id)
            secondary = incident_map.get(secondary_incident_id)

            if primary is None or secondary is None:
                return False

            # Check the merge chain before changing either incident.
            if self._would_create_merge_cycle(
                session,
                primary,
                secondary,
            ):
                return False

            if (
                primary.status != "active"
                or primary.merged_into is not None
                or secondary.status != "active"
                or secondary.merged_into is not None
            ):
                return False

            secondary_reports = session.scalars(
                select(DisasterReport).where(
                    DisasterReport.incident_id == secondary.id
                )
            ).all()

            for report in secondary_reports:
                report.incident_id = primary.id

            secondary.status = "merged"
            secondary.merged_into = primary.id

            session.flush()

            if commit:
                session.commit()

            return True

        except Exception:
            if commit:
                session.rollback()
            raise
