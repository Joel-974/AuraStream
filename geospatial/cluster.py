"""
geospatial/cluster.py — Severity scoring & spatiotemporal incident clustering.

Deduplicates incoming disaster reports into unified Kerala incident clusters
using a 500 m PostGIS ST_DWithin radius and a 60-minute sliding time window.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from ingestion.models import ExtractedDetails, Incident, RawReport, geography_point
from shared.schemas import IncidentStatus, IncidentType

CLUSTER_RADIUS_METERS = 500.0
CLUSTER_WINDOW_MINUTES = 60

BASE_SEVERITY_BY_TYPE: dict[IncidentType, float] = {
    IncidentType.building_collapse: 8.0,
    IncidentType.landslide: 7.5,
    IncidentType.fire: 7.0,
    IncidentType.flood: 6.5,
    IncidentType.medical: 6.0,
    IncidentType.accident: 5.5,
    IncidentType.other: 4.0,
    IncidentType.none: 0.0,
}

URGENCY_KEYWORDS: tuple[str, ...] = (
    "trapped",
    "submerged",
    "critical",
    "collapsed",
    "urgent",
    "missing",
    "sos",
)


def compute_severity_score(
    incident_type: IncidentType,
    people_affected: int | None,
    urgency_cues: list[str],
    report_count: int = 1,
) -> float:
    """
    Compute a deterministic severity score in [0.0, 10.0] from incident type,
    estimated casualties/affected persons, urgency keywords, and corroboration.
    """
    inc_type = (
        IncidentType(incident_type)
        if isinstance(incident_type, str)
        else incident_type
    )
    base = BASE_SEVERITY_BY_TYPE.get(inc_type, 4.0)

    people_boost = 0.0
    if people_affected is not None and people_affected > 0:
        people_boost = min(1.5, people_affected * 0.15)

    lowered_cues = [str(cue).lower() for cue in (urgency_cues or []) if cue]
    matched_keywords = sum(
        1 for kw in URGENCY_KEYWORDS if any(kw in cue for cue in lowered_cues)
    )
    urgency_boost = min(1.0, matched_keywords * 0.3)

    corroboration_boost = min(0.8, max(0, int(report_count) - 1) * 0.2)

    score = base + people_boost + urgency_boost + corroboration_boost
    return round(min(10.0, max(0.0, score)), 2)


def _as_utc(dt: datetime | None) -> datetime:
    if dt is None:
        return datetime.now(timezone.utc)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


async def cluster_or_create_incident(
    session: AsyncSession,
    report: RawReport,
    extracted: ExtractedDetails,
    lat: float,
    lon: float,
    district: str,
) -> tuple[Incident, bool]:
    """
    Cluster a report into an active/dispatched incident within 500 m and 60 minutes,
    or create a new Incident row if no matching cluster exists.

    Returns `(incident, is_new)`.
    """
    inc_type = (
        IncidentType(extracted.incident_type)
        if isinstance(extracted.incident_type, str)
        else extracted.incident_type
    )
    inc_type_val = inc_type.value

    report_time = _as_utc(report.received_at)
    cutoff_time = report_time - timedelta(minutes=CLUSTER_WINDOW_MINUTES)
    target_geog = geography_point(lat, lon)

    stmt = (
        select(Incident)
        .where(
            Incident.incident_type == inc_type_val,
            Incident.status.in_(
                [IncidentStatus.open.value, IncidentStatus.dispatched.value]
            ),
            Incident.last_updated_at >= cutoff_time,
            func.ST_DWithin(Incident.geom, target_geog, CLUSTER_RADIUS_METERS),
        )
        .order_by(Incident.last_updated_at.desc())
        .limit(1)
    )
    existing = (await session.execute(stmt)).scalar_one_or_none()

    if existing is not None:
        n = max(1, int(existing.report_count or 1))
        new_lat = ((float(existing.centroid_lat) * n) + float(lat)) / (n + 1)
        new_lon = ((float(existing.centroid_lon) * n) + float(lon)) / (n + 1)

        existing.centroid_lat = new_lat
        existing.centroid_lon = new_lon
        existing.geom = geography_point(new_lat, new_lon)
        existing.report_count = n + 1
        existing.people_affected_est = max(
            int(existing.people_affected_est or 0),
            max(0, int(extracted.people_affected or 0)),
        )
        recalculated = compute_severity_score(
            inc_type,
            existing.people_affected_est,
            list(extracted.urgency_cues or []),
            report_count=existing.report_count,
        )
        existing.severity_score = max(float(existing.severity_score or 0.0), recalculated)
        existing.last_updated_at = max(_as_utc(existing.last_updated_at), report_time)
        if not existing.district and district:
            existing.district = district
        if not existing.location_text and extracted.location_text:
            existing.location_text = extracted.location_text

        report.incident_id = existing.id
        await session.flush()
        return existing, False

    people_est = max(0, int(extracted.people_affected or 0))
    initial_score = compute_severity_score(
        inc_type,
        people_est,
        list(extracted.urgency_cues or []),
        report_count=1,
    )
    incident = Incident(
        id=uuid.uuid4(),
        incident_type=inc_type_val,
        status=IncidentStatus.open.value,
        severity_score=initial_score,
        district=district,
        location_text=extracted.location_text,
        centroid_lat=float(lat),
        centroid_lon=float(lon),
        geom=geography_point(float(lat), float(lon)),
        report_count=1,
        people_affected_est=people_est,
        first_seen_at=report_time,
        last_updated_at=report_time,
    )
    session.add(incident)
    await session.flush()

    report.incident_id = incident.id
    await session.flush()
    return incident, True
