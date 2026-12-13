
from datetime import timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from classification.schemas import DisasterReportInput
from database.models import DisasterReport, Incident
from incident_fusion.duplicate_detector import are_reports_duplicates
from incident_fusion.incident_repository import IncidentRepository


class IncidentManager:
    """Detect duplicate reports and group them into persisted incidents."""

    def __init__(
        self,
        session: Session,
        repository: IncidentRepository | None = None,
    ):
        self.session = session
        self.repository = repository or IncidentRepository()

    def add_report(self, report: DisasterReportInput) -> str:
        """Assign an already-persisted report to an incident."""

        try:
            # Find the report already saved in the database.
            saved_report = self.session.scalars(
                select(DisasterReport).where(
                    DisasterReport.report_id == report.report_id
                )
            ).first()

            if saved_report is None:
                raise ValueError(
                    f"Report {report.report_id} must be saved before incident assignment."
                )

            # Avoid assigning the same report more than once.
            if saved_report.incident_id is not None:
                existing_incident = self.session.get(
                    Incident,
                    saved_report.incident_id,
                )

                if existing_incident is not None:
                    return existing_incident.incident_id

            # Get all active incidents.
            active_incidents = self.session.scalars(
                select(Incident).where(
                    Incident.status == "active",
                    Incident.merged_into.is_(None),
                )
            ).all()

            # Compare the new report with reports in existing incidents.
            for incident in active_incidents:
                existing_reports = self.repository.get_incident_reports(
                    self.session,
                    incident.incident_id,
                )

                for existing_record in existing_reports:
                    stored_timestamp = existing_record.report_timestamp

                    # SQLite may return timezone-aware timestamps as naive.
                    if (
                        stored_timestamp is not None
                        and stored_timestamp.tzinfo is None
                    ):
                        stored_timestamp = stored_timestamp.replace(
                            tzinfo=timezone.utc
                        )

                    existing_input = DisasterReportInput(
                        report_id=existing_record.report_id,
                        text=existing_record.text,
                        timestamp=stored_timestamp,
                        location=(
                            {
                                "latitude": existing_record.latitude,
                                "longitude": existing_record.longitude,
                                "address": existing_record.address,
                            }
                            if (
                                existing_record.latitude is not None
                                and existing_record.longitude is not None
                            )
                            else None
                        ),
                        modalities_available=(
                            existing_record.modalities_available
                        ),
                        metadata=existing_record.report_metadata,
                    )

                    if are_reports_duplicates(existing_input, report):
                        assigned = self.repository.assign_report(
                            self.session,
                            report.report_id,
                            incident.incident_id,
                        )

                        if assigned:
                            return incident.incident_id

            # No duplicate found: generate a new incident ID.
            existing_ids = self.session.scalars(
                select(Incident.incident_id)
            ).all()

            numbers = [
                int(value.split("-")[1])
                for value in existing_ids
                if value.startswith("INC-")
                and value.split("-")[1].isdigit()
            ]

            next_number = max(numbers, default=0) + 1
            new_incident_id = f"INC-{next_number:04d}"

            # Create the incident and assign the saved report.
            self.repository.create_incident(
                self.session,
                new_incident_id,
            )

            assigned = self.repository.assign_report(
                self.session,
                report.report_id,
                new_incident_id,
            )

            if not assigned:
                raise RuntimeError(
                    "Could not assign report to the new incident."
                )

            return new_incident_id

        except Exception:
            self.session.rollback()
            raise

    def get_incident(self, incident_id: str) -> list[DisasterReport]:
        """Retrieve all reports belonging to an incident."""

        return self.repository.get_incident_reports(
            self.session,
            incident_id,
        )

    def merge_incidents(
        self,
        primary_incident_id: str,
        secondary_incident_id: str,
    ) -> bool:
        """Merge two persisted incidents."""

        return self.repository.merge_incidents(
            self.session,
            primary_incident_id,
            secondary_incident_id,
        )
