"""
Async IncidentManager for deduplicating RawReport records into UUID/PostGIS
Incident clusters and linking decisions via AsyncDecisionRepository.
"""
from __future__ import annotations

import uuid
from typing import Optional

from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from classification.schemas import DisasterReportInput
from database.async_repository import AsyncDecisionRepository
from incident_fusion.duplicate_detector import are_reports_duplicates
from incident_fusion.incident_repository import AsyncIncidentRepository
from incident_fusion.spatiotemporal import normalize_timestamp_utc
from ingestion.models import Incident, RawReport
from shared.schemas import IncidentStatus, IncidentType


def _extract_incoming_fields(
    report: DisasterReportInput | RawReport,
) -> tuple[uuid.UUID | str, Optional[str], Optional[float], Optional[float], Optional[str], Optional[object]]:
    """Extract common identifier, text, coordinates, address, and timestamp."""
    if isinstance(report, RawReport):
        return (
            report.id,
            report.text,
            report.lat,
            report.lon,
            None,
            normalize_timestamp_utc(report.received_at) if report.received_at else None,
        )

    lat = report.location.latitude if report.location else None
    lon = report.location.longitude if report.location else None
    address = report.location.address if report.location else None
    ts = normalize_timestamp_utc(report.timestamp) if report.timestamp else None
    return report.report_id, report.text, lat, lon, address, ts


class IncidentManager:
    """Async manager that detects duplicate reports and groups them into Incidents."""

    def __init__(
        self,
        session: AsyncSession,
        repository: Optional[AsyncIncidentRepository] = None,
        decision_repository: Optional[AsyncDecisionRepository] = None,
    ) -> None:
        self.session = session
        self.repository = repository or AsyncIncidentRepository()
        self.decision_repository = decision_repository or AsyncDecisionRepository(session)

    async def _acquire_incident_creation_lock(self) -> None:
        """Serialize incident fusion operations across PostgreSQL transactions."""
        bind = getattr(self.session, "bind", None)
        if bind is None and hasattr(self.session, "get_bind"):
            try:
                bind = self.session.get_bind()
            except Exception:
                bind = None
        if bind is not None and getattr(getattr(bind, "dialect", None), "name", None) == "postgresql":
            await self.session.execute(
                text("SELECT pg_advisory_xact_lock(:lock_key)"),
                {"lock_key": AsyncIncidentRepository.LOCK_KEY},
            )

    async def _link_latest_decision(
        self,
        report: RawReport,
        incident_uuid: uuid.UUID,
    ) -> None:
        """Attach incident_id to the latest DecisionRecord for this report, if any."""
        latest_dec = await self.decision_repository.get_latest_decision_for_report(report.id)
        if latest_dec is None and report.source_msg_id:
            latest_dec = await self.decision_repository.get_latest_decision_for_report(
                report.source_msg_id
            )
        if latest_dec is not None and latest_dec.incident_id is None:
            latest_dec.incident_id = incident_uuid
            await self.session.flush()

    async def add_report(
        self,
        report: DisasterReportInput | RawReport | uuid.UUID | str,
        *,
        incident_type: str = IncidentType.other.value,
        commit: bool = True,
    ) -> str:
        """
        Assign an already-persisted RawReport to a matching open/dispatched Incident
        or create a new Incident cluster. Returns the incident_code (or str(UUID)).
        """
        try:
            await self._acquire_incident_creation_lock()

            if isinstance(report, (uuid.UUID, str)):
                saved_report = await self.repository.get_report(self.session, report)
                if saved_report is None:
                    raise ValueError(
                        f"Report {report} must be saved before incident assignment."
                    )
                incoming_for_match = DisasterReportInput(
                    report_id=str(saved_report.id),
                    text=saved_report.text,
                    timestamp=(
                        normalize_timestamp_utc(saved_report.received_at)
                        if saved_report.received_at
                        else None
                    ),
                    location=(
                        {"latitude": saved_report.lat, "longitude": saved_report.lon}
                        if saved_report.lat is not None and saved_report.lon is not None
                        else None
                    ),
                )
                in_lat, in_lon, in_addr = saved_report.lat, saved_report.lon, None
            else:
                identifier, in_text, in_lat, in_lon, in_addr, in_ts = _extract_incoming_fields(report)
                saved_report = await self.repository.get_report(self.session, identifier)
                if saved_report is None:
                    raise ValueError(
                        f"Report {identifier} must be saved before incident assignment."
                    )
                incoming_for_match = DisasterReportInput(
                    report_id=str(saved_report.id),
                    text=in_text if in_text is not None else saved_report.text,
                    timestamp=in_ts
                    or (
                        normalize_timestamp_utc(saved_report.received_at)
                        if saved_report.received_at
                        else None
                    ),
                    location=(
                        {"latitude": in_lat, "longitude": in_lon, "address": in_addr}
                        if in_lat is not None and in_lon is not None
                        else (
                            {"latitude": saved_report.lat, "longitude": saved_report.lon}
                            if saved_report.lat is not None and saved_report.lon is not None
                            else None
                        )
                    ),
                )

            if saved_report.incident_id is not None:
                existing_incident = await self.session.get(Incident, saved_report.incident_id)
                if existing_incident is not None:
                    await self._link_latest_decision(saved_report, existing_incident.id)
                    return existing_incident.incident_code or str(existing_incident.id)

            active_incidents = list(
                (
                    await self.session.execute(
                        select(Incident).where(
                            Incident.status.in_(
                                [IncidentStatus.open.value, IncidentStatus.dispatched.value]
                            ),
                            Incident.merged_into.is_(None),
                        )
                    )
                )
                .scalars()
                .all()
            )

            for incident in active_incidents:
                existing_reports = await self.repository.get_incident_reports(
                    self.session, incident.id
                )
                for existing_record in existing_reports:
                    stored_ts = (
                        normalize_timestamp_utc(existing_record.received_at)
                        if existing_record.received_at is not None
                        else None
                    )
                    existing_input = DisasterReportInput(
                        report_id=str(existing_record.id),
                        text=existing_record.text,
                        timestamp=stored_ts,
                        location=(
                            {
                                "latitude": existing_record.lat,
                                "longitude": existing_record.lon,
                            }
                            if existing_record.lat is not None and existing_record.lon is not None
                            else None
                        ),
                    )
                    if are_reports_duplicates(existing_input, incoming_for_match):
                        assigned = await self.repository.assign_report(
                            self.session,
                            saved_report.id,
                            incident.id,
                            commit=False,
                        )
                        if assigned:
                            await self._link_latest_decision(saved_report, incident.id)
                            if commit:
                                await self.session.commit()
                            return incident.incident_code or str(incident.id)

            existing_codes = list(
                (
                    await self.session.execute(
                        select(Incident.incident_code).where(Incident.incident_code.is_not(None))
                    )
                )
                .scalars()
                .all()
            )
            numbers = [
                int(code.split("-")[1])
                for code in existing_codes
                if isinstance(code, str)
                and code.startswith("INC-")
                and len(code.split("-")) == 2
                and code.split("-")[1].isdigit()
            ]
            next_number = max(numbers, default=0) + 1
            new_incident_code = f"INC-{next_number:04d}"

            centroid_lat = (
                float(in_lat)
                if in_lat is not None
                else (float(saved_report.lat) if saved_report.lat is not None else 0.0)
            )
            centroid_lon = (
                float(in_lon)
                if in_lon is not None
                else (float(saved_report.lon) if saved_report.lon is not None else 0.0)
            )

            created = await self.repository.create_incident(
                self.session,
                new_incident_code,
                incident_type=incident_type,
                centroid_lat=centroid_lat,
                centroid_lon=centroid_lon,
                location_text=in_addr,
                commit=False,
            )

            assigned = await self.repository.assign_report(
                self.session,
                saved_report.id,
                created.id,
                commit=False,
            )
            if not assigned:
                raise RuntimeError("Could not assign report to the new incident.")

            await self._link_latest_decision(saved_report, created.id)

            if commit:
                await self.session.commit()

            return created.incident_code or str(created.id)
        except Exception:
            if commit:
                await self.session.rollback()
            raise

    async def get_incident(self, incident_identifier: uuid.UUID | str) -> list[RawReport]:
        """Retrieve all RawReport records belonging to an incident."""
        return await self.repository.get_incident_reports(
            self.session, incident_identifier
        )

    async def merge_incidents(
        self,
        primary_incident_id: uuid.UUID | str,
        secondary_incident_id: uuid.UUID | str,
        *,
        commit: bool = True,
    ) -> bool:
        """Merge two persisted incidents."""
        return await self.repository.merge_incidents(
            self.session,
            primary_incident_id,
            secondary_incident_id,
            commit=commit,
        )
