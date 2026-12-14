"""
geospatial/cluster.py — Severity scoring & spatiotemporal incident clustering.

Deduplicates incoming disaster reports into unified Kerala incident clusters
using a 500 m PostGIS ST_DWithin radius (expandable to 750 m when text
similarity >= 0.65) and a 60-minute sliding time window, and supports merging
split clusters with ancestry cycle detection.
"""
from __future__ import annotations

import logging
import uuid
from collections import defaultdict
from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from incident_fusion.spatiotemporal import calculate_text_similarity
from ingestion.models import (
    DecisionRecord,
    DispatchRoute,
    ExtractedDetails,
    Incident,
    RawReport,
    geography_point,
)
from shared.schemas import IncidentStatus, IncidentType

logger = logging.getLogger("aurastream.geospatial.cluster")

CLUSTER_RADIUS_METERS = 500.0
EXTENDED_TEXT_RADIUS_METERS = 750.0
TEXT_SIMILARITY_MERGE_THRESHOLD = 0.65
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
    suggested_priority: str | None = None,
) -> float:
    """
    Compute a deterministic severity score in [0.0, 10.0] from incident type,
    estimated casualties/affected persons, urgency keywords, corroboration,
    and optional triage priority boost.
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

    priority_norm = (suggested_priority or "").strip().lower()
    priority_boost = 0.8 if priority_norm == "immediate" else (0.4 if priority_norm == "high" else 0.0)

    score = base + people_boost + urgency_boost + corroboration_boost + priority_boost
    return round(min(10.0, max(0.0, score)), 2)


def _as_utc(dt: datetime | None) -> datetime:
    if dt is None:
        return datetime.now(timezone.utc)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _incoming_report_text(report: RawReport, extracted: ExtractedDetails) -> str:
    parts = [
        part.strip()
        for part in (report.text, extracted.transcript, extracted.image_caption)
        if isinstance(part, str) and part.strip()
    ]
    return " ".join(parts)


async def _find_text_assisted_candidate(
    session: AsyncSession,
    *,
    inc_type_val: str,
    cutoff_time: datetime,
    target_geog,
    incoming_text: str,
) -> Incident | None:
    """
    Look within an expanded 750 m PostGIS radius and return the highest-similarity
    active incident if calculate_text_similarity >= 0.65.
    """
    if not incoming_text:
        return None

    stmt = (
        select(Incident)
        .where(
            Incident.incident_type == inc_type_val,
            Incident.status.in_(
                [IncidentStatus.open.value, IncidentStatus.dispatched.value]
            ),
            Incident.last_updated_at >= cutoff_time,
            func.ST_DWithin(Incident.geom, target_geog, EXTENDED_TEXT_RADIUS_METERS),
        )
        .order_by(Incident.last_updated_at.desc())
        .limit(5)
    )
    result = await session.execute(stmt)
    raw_candidates = result.scalars().all()
    if not isinstance(raw_candidates, (list, tuple)) or not raw_candidates:
        return None

    cand_ids = [cand.id for cand in raw_candidates]
    texts_by_incident: dict[uuid.UUID, list[str]] = defaultdict(list)

    report_stmt = select(RawReport.incident_id, RawReport.text).where(
        RawReport.incident_id.in_(cand_ids),
        RawReport.text.is_not(None),
    )
    report_rows = (await session.execute(report_stmt)).all()
    if isinstance(report_rows, (list, tuple)):
        for inc_id, txt in report_rows:
            if inc_id is not None and isinstance(txt, str) and txt.strip():
                texts_by_incident[inc_id].append(txt)

    best_candidate: Incident | None = None
    best_similarity = 0.0

    for cand in raw_candidates:
        candidate_texts = list(texts_by_incident.get(cand.id, []))
        if not candidate_texts and cand.location_text:
            candidate_texts.append(cand.location_text)

        for cand_text in candidate_texts:
            similarity = calculate_text_similarity(incoming_text, cand_text)
            if similarity >= TEXT_SIMILARITY_MERGE_THRESHOLD and similarity > best_similarity:
                best_similarity = similarity
                best_candidate = cand

    if best_candidate is not None:
        logger.info(
            "Text-assisted cluster match within %.0f m -> incident %s (similarity=%.2f).",
            EXTENDED_TEXT_RADIUS_METERS,
            best_candidate.id,
            best_similarity,
        )
    return best_candidate


async def cluster_or_create_incident(
    session: AsyncSession,
    report: RawReport,
    extracted: ExtractedDetails,
    lat: float,
    lon: float,
    district: str,
    *,
    suggested_priority: str | None = None,
) -> tuple[Incident, bool]:
    """
    Cluster a report into an active/dispatched incident within 500 m (or 750 m when
    text similarity >= 0.65) and 60 minutes, or create a new Incident row if no
    matching cluster exists.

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
    incoming_text = _incoming_report_text(report, extracted)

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

    if existing is None and incoming_text:
        existing = await _find_text_assisted_candidate(
            session,
            inc_type_val=inc_type_val,
            cutoff_time=cutoff_time,
            target_geog=target_geog,
            incoming_text=incoming_text,
        )

    if existing is not None:
        if incoming_text and existing.location_text:
            corroboration_sim = calculate_text_similarity(incoming_text, existing.location_text)
            if corroboration_sim >= TEXT_SIMILARITY_MERGE_THRESHOLD:
                logger.debug(
                    "Secondary text corroboration for incident %s (similarity=%.2f).",
                    existing.id,
                    corroboration_sim,
                )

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
            suggested_priority=suggested_priority,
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
        suggested_priority=suggested_priority,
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


async def merge_incidents(
    session: AsyncSession,
    source_incident_id: uuid.UUID,
    target_incident_id: uuid.UUID,
) -> Incident:
    """
    Merge `source_incident_id` into `target_incident_id`:
    - Validates against self-merge, already-merged incidents, and ancestry cycles.
    - Re-links raw_reports, dispatch_routes, and decisions to target.
    - Recalculates target centroid, report_count, people_affected_est, and severity_score.
    - Marks source.status = 'merged' and source.merged_into = target_incident_id.
    """
    if source_incident_id == target_incident_id:
        raise ValueError("Cannot merge an incident into itself.")

    source = await session.get(Incident, source_incident_id)
    if source is None:
        raise ValueError(f"Source incident {source_incident_id} not found.")

    target = await session.get(Incident, target_incident_id)
    if target is None:
        raise ValueError(f"Target incident {target_incident_id} not found.")

    # Walk ancestry chain from target to guard against merge cycles.
    visited: set[uuid.UUID] = {target.id}
    ancestor_id = target.merged_into
    while ancestor_id is not None:
        if ancestor_id == source_incident_id:
            raise ValueError("Cannot merge an incident into its own descendant (cycle detected).")
        if ancestor_id in visited:
            raise ValueError("Cycle detected in incident merge ancestry.")
        visited.add(ancestor_id)
        ancestor = await session.get(Incident, ancestor_id)
        ancestor_id = ancestor.merged_into if ancestor is not None else None

    if source.status == IncidentStatus.merged.value or source.merged_into is not None:
        raise ValueError(f"Source incident {source_incident_id} is already merged.")
    if target.status == IncidentStatus.merged.value or target.merged_into is not None:
        raise ValueError(f"Target incident {target_incident_id} is already merged.")

    # Re-link raw_reports from source -> target.
    source_reports = (
        await session.execute(
            select(RawReport).where(RawReport.incident_id == source_incident_id)
        )
    ).scalars().all()
    for rep in source_reports:
        rep.incident_id = target_incident_id

    # Re-link dispatch_routes from source -> target (deduplicating same resource_id).
    target_resource_ids = set(
        (
            await session.execute(
                select(DispatchRoute.resource_id).where(
                    DispatchRoute.incident_id == target_incident_id
                )
            )
        ).scalars().all()
    )
    source_routes = (
        await session.execute(
            select(DispatchRoute).where(DispatchRoute.incident_id == source_incident_id)
        )
    ).scalars().all()
    for route in source_routes:
        if route.resource_id in target_resource_ids:
            await session.delete(route)
        else:
            route.incident_id = target_incident_id
            target_resource_ids.add(route.resource_id)

    # Re-link decisions from source -> target.
    source_decisions = (
        await session.execute(
            select(DecisionRecord).where(DecisionRecord.incident_id == source_incident_id)
        )
    ).scalars().all()
    for dec in source_decisions:
        dec.incident_id = target_incident_id

    # Recalculate consolidated cluster metrics on target.
    n_target = max(1, int(target.report_count or 1))
    n_source = max(1, int(source.report_count or 1))
    total_reports = n_target + n_source

    new_lat = ((float(target.centroid_lat) * n_target) + (float(source.centroid_lat) * n_source)) / total_reports
    new_lon = ((float(target.centroid_lon) * n_target) + (float(source.centroid_lon) * n_source)) / total_reports

    target.centroid_lat = new_lat
    target.centroid_lon = new_lon
    target.geom = geography_point(new_lat, new_lon)
    target.report_count = total_reports
    target.people_affected_est = max(
        int(target.people_affected_est or 0),
        int(source.people_affected_est or 0),
    )

    inc_type = (
        IncidentType(target.incident_type)
        if isinstance(target.incident_type, str)
        else target.incident_type
    )
    recalculated = compute_severity_score(
        inc_type,
        target.people_affected_est,
        [],
        report_count=total_reports,
    )
    target.severity_score = max(
        float(target.severity_score or 0.0),
        float(source.severity_score or 0.0),
        recalculated,
    )
    target.first_seen_at = min(_as_utc(target.first_seen_at), _as_utc(source.first_seen_at))
    target.last_updated_at = max(_as_utc(target.last_updated_at), _as_utc(source.last_updated_at))
    if not target.district and source.district:
        target.district = source.district
    if not target.location_text and source.location_text:
        target.location_text = source.location_text

    source.status = IncidentStatus.merged.value
    source.merged_into = target.id
    source.last_updated_at = datetime.now(timezone.utc)

    await session.flush()
    return target
