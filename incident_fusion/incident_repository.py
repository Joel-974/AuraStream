"""
Async SQLAlchemy repository for disaster incidents (`incidents`) and
linked `raw_reports` / `decisions` using UUID primary/foreign keys.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import select, text, update
from sqlalchemy.ext.asyncio import AsyncSession

from ingestion.models import DecisionRecord, Incident, RawReport
from shared.schemas import IncidentStatus, IncidentType


def _parse_uuid(value: uuid.UUID | str) -> Optional[uuid.UUID]:
    if isinstance(value, uuid.UUID):
        return value
    try:
        return uuid.UUID(str(value).strip())
    except (ValueError, AttributeError):
        return None


class AsyncIncidentRepository:
    """Async database operations for PostGIS/UUID disaster incidents."""

    LOCK_KEY = 724190001
    ACTIVE_STATUSES = (IncidentStatus.open.value, IncidentStatus.dispatched.value)

    async def _acquire_incident_lock(self, session: AsyncSession) -> None:
        """Serialize incident mutations on PostgreSQL."""
        bind = getattr(session, "bind", None)
        if bind is None and hasattr(session, "get_bind"):
            try:
                bind = session.get_bind()
            except Exception:
                bind = None
        if bind is not None and getattr(getattr(bind, "dialect", None), "name", None) == "postgresql":
            await session.execute(
                text("SELECT pg_advisory_xact_lock(:lock_key)"),
                {"lock_key": self.LOCK_KEY},
            )

    async def _would_create_merge_cycle(
        self,
        session: AsyncSession,
        primary: Incident,
        secondary: Incident,
    ) -> bool:
        """Check whether merging secondary into primary creates a merge cycle."""
        current_id = primary.merged_into
        visited = {primary.id}

        while current_id is not None:
            if current_id == secondary.id or current_id in visited:
                return True
            visited.add(current_id)

            current = await session.get(Incident, current_id)
            if current is None:
                return True
            current_id = current.merged_into

        return False

    async def get_report(
        self,
        session: AsyncSession,
        report_identifier: uuid.UUID | str,
    ) -> Optional[RawReport]:
        """Lookup a RawReport by UUID primary key or external source_msg_id."""
        report_uuid = _parse_uuid(report_identifier)
        if report_uuid is not None:
            stmt = select(RawReport).where(RawReport.id == report_uuid)
        else:
            stmt = (
                select(RawReport)
                .where(RawReport.source_msg_id == str(report_identifier))
                .order_by(RawReport.received_at.desc())
                .limit(1)
            )
        return (await session.execute(stmt)).scalar_one_or_none()

    async def create_incident(
        self,
        session: AsyncSession,
        incident_code: str,
        *,
        incident_type: str = IncidentType.other.value,
        centroid_lat: float = 0.0,
        centroid_lon: float = 0.0,
        location_text: Optional[str] = None,
        district: Optional[str] = None,
        severity_score: float = 0.0,
        commit: bool = True,
    ) -> Incident:
        """Create a new UUID-keyed Incident row."""
        try:
            await self._acquire_incident_lock(session)
            now = datetime.now(timezone.utc)
            incident = Incident(
                id=uuid.uuid4(),
                incident_code=incident_code,
                incident_type=incident_type,
                status=IncidentStatus.open.value,
                severity_score=severity_score,
                district=district,
                location_text=location_text,
                centroid_lat=centroid_lat,
                centroid_lon=centroid_lon,
                report_count=0,
                people_affected_est=0,
                first_seen_at=now,
                last_updated_at=now,
            )
            session.add(incident)
            await session.flush()

            if commit:
                await session.commit()
                await session.refresh(incident)

            return incident
        except Exception:
            if commit:
                await session.rollback()
            raise

    async def get_incident(
        self,
        session: AsyncSession,
        incident_identifier: uuid.UUID | str,
    ) -> Optional[Incident]:
        """Lookup an Incident by UUID primary key or incident_code (e.g. 'INC-0001')."""
        inc_uuid = _parse_uuid(incident_identifier)
        if inc_uuid is not None:
            stmt = select(Incident).where(Incident.id == inc_uuid)
        else:
            stmt = select(Incident).where(Incident.incident_code == str(incident_identifier))
        return (await session.execute(stmt)).scalar_one_or_none()

    async def assign_report(
        self,
        session: AsyncSession,
        report_identifier: uuid.UUID | str,
        incident_identifier: uuid.UUID | str,
        *,
        commit: bool = True,
    ) -> bool:
        """Assign an existing RawReport to an open/dispatched Incident."""
        try:
            await self._acquire_incident_lock(session)
            report = await self.get_report(session, report_identifier)
            incident = await self.get_incident(session, incident_identifier)

            if (
                report is None
                or incident is None
                or incident.status not in self.ACTIVE_STATUSES
                or incident.merged_into is not None
            ):
                return False

            # Prevent silently moving a report between different incidents.
            if report.incident_id is not None and report.incident_id != incident.id:
                return False

            if report.incident_id != incident.id:
                report.incident_id = incident.id
                incident.report_count = int(incident.report_count or 0) + 1
                incident.last_updated_at = datetime.now(timezone.utc)
            await session.flush()

            if commit:
                await session.commit()

            return True
        except Exception:
            if commit:
                await session.rollback()
            raise

    async def get_incident_reports(
        self,
        session: AsyncSession,
        incident_identifier: uuid.UUID | str,
    ) -> list[RawReport]:
        """Return all RawReport records assigned to an Incident."""
        incident = await self.get_incident(session, incident_identifier)
        if incident is None:
            return []

        stmt = select(RawReport).where(RawReport.incident_id == incident.id)
        return list((await session.execute(stmt)).scalars().all())

    async def merge_incidents(
        self,
        session: AsyncSession,
        primary_identifier: uuid.UUID | str,
        secondary_identifier: uuid.UUID | str,
        *,
        commit: bool = True,
    ) -> bool:
        """Merge a secondary Incident into a primary Incident safely."""
        if str(primary_identifier) == str(secondary_identifier):
            return False

        try:
            await self._acquire_incident_lock(session)

            primary = await self.get_incident(session, primary_identifier)
            secondary = await self.get_incident(session, secondary_identifier)
            if primary is None or secondary is None or primary.id == secondary.id:
                return False

            # Lock both incidents in deterministic UUID order where supported.
            ordered_ids = sorted([primary.id, secondary.id])
            lock_stmt = (
                select(Incident)
                .where(Incident.id.in_(ordered_ids))
                .order_by(Incident.id)
                .with_for_update()
            )
            locked = list((await session.execute(lock_stmt)).scalars().all())
            locked_map = {inc.id: inc for inc in locked}
            primary = locked_map.get(primary.id, primary)
            secondary = locked_map.get(secondary.id, secondary)

            if await self._would_create_merge_cycle(session, primary, secondary):
                return False

            if (
                primary.status not in self.ACTIVE_STATUSES
                or primary.merged_into is not None
                or secondary.status not in self.ACTIVE_STATUSES
                or secondary.merged_into is not None
            ):
                return False

            secondary_reports = list(
                (
                    await session.execute(
                        select(RawReport).where(RawReport.incident_id == secondary.id)
                    )
                )
                .scalars()
                .all()
            )
            for rep in secondary_reports:
                rep.incident_id = primary.id

            await session.execute(
                update(DecisionRecord)
                .where(DecisionRecord.incident_id == secondary.id)
                .values(incident_id=primary.id)
            )

            primary.report_count = int(primary.report_count or 0) + len(secondary_reports)
            primary.last_updated_at = datetime.now(timezone.utc)
            secondary.status = IncidentStatus.merged.value
            secondary.merged_into = primary.id
            secondary.last_updated_at = datetime.now(timezone.utc)

            await session.flush()

            if commit:
                await session.commit()

            return True
        except Exception:
            if commit:
                await session.rollback()
            raise


IncidentRepository = AsyncIncidentRepository
