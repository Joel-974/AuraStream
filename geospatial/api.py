"""
geospatial/api.py — Geospatial REST & Live WebSocket API for AuraStream.

Endpoints:
  GET  /dashboard                                    — Interactive Kerala Disaster Command UI
  GET  /                                             — Redirects to /dashboard
  GET  /v1/geospatial/resources                      — Active Kerala emergency resources
  GET  /v1/geospatial/incidents                      — Consolidated incidents + routes + report summaries
  POST /v1/geospatial/incidents/{incident_id}/resolve — Mark incident resolved & restore units
  WS   /ws/incidents                                 — Real-time snapshot & incident update stream
"""
from __future__ import annotations

import asyncio
import logging
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query, WebSocket, WebSocketDisconnect, status
from fastapi.responses import FileResponse, RedirectResponse
from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from geospatial.cluster import merge_incidents
from ingestion.bus import KafkaEventBus, event_bus
from ingestion.db import get_session
from ingestion.models import (
    ClassificationResultRecord,
    DecisionRecord,
    DispatchRoute,
    EmergencyResource,
    ExtractedDetails,
    Incident,
    OutboxEvent,
    RawReport,
)
from shared.schemas import DispatchStatus, IncidentStatus

logger = logging.getLogger("aurastream.geospatial.api")
router = APIRouter()

STATIC_DIR = Path(__file__).resolve().parent / "static"
DASHBOARD_HTML_PATH = STATIC_DIR / "dashboard.html"
WS_POLL_INTERVAL_SECONDS = 1.5


def _iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc).isoformat()
    return dt.astimezone(timezone.utc).isoformat()


def _compute_incident_counts(incidents: list[dict[str, Any]]) -> dict[str, int]:
    active = sum(1 for i in incidents if i.get("status") != IncidentStatus.resolved.value)
    resolved = len(incidents) - active
    return {"active": active, "resolved": resolved, "total": len(incidents)}


def _serialize_resource(res: EmergencyResource) -> dict[str, Any]:
    return {
        "id": str(res.id),
        "name": res.name,
        "resource_type": res.resource_type,
        "district": res.district,
        "lat": float(res.lat),
        "lon": float(res.lon),
        "total_units": int(res.total_units),
        "available_units": int(res.available_units),
        "contact_phone": res.contact_phone,
        "is_active": bool(res.is_active),
    }


async def fetch_active_resources(session: AsyncSession) -> list[dict[str, Any]]:
    """Return all active emergency resources in Kerala ordered by district and name."""
    rows = (
        await session.execute(
            select(EmergencyResource)
            .where(EmergencyResource.is_active.is_(True))
            .order_by(
                EmergencyResource.district.asc(),
                EmergencyResource.resource_type.asc(),
                EmergencyResource.name.asc(),
            )
        )
    ).scalars().all()
    return [_serialize_resource(r) for r in rows]


async def fetch_enriched_incidents(
    session: AsyncSession,
    *,
    incident_id: uuid.UUID | None = None,
) -> list[dict[str, Any]]:
    """
    Fetch incidents ordered by last_updated_at DESC, joined with their
    dispatch_routes (+ assigned resource metadata) and linked raw_reports summaries.
    """
    stmt = select(Incident).order_by(Incident.last_updated_at.desc())
    if incident_id is not None:
        stmt = stmt.where(Incident.id == incident_id)

    incidents = (await session.execute(stmt)).scalars().all()
    if not incidents:
        return []

    inc_ids = [inc.id for inc in incidents]

    # 1. Fetch dispatch routes joined with emergency resources
    route_rows = (
        await session.execute(
            select(DispatchRoute, EmergencyResource)
            .join(EmergencyResource, DispatchRoute.resource_id == EmergencyResource.id)
            .where(DispatchRoute.incident_id.in_(inc_ids))
            .order_by(DispatchRoute.eta_seconds.asc())
        )
    ).all()

    routes_by_inc: dict[uuid.UUID, list[dict[str, Any]]] = defaultdict(list)
    for route, resource in route_rows:
        routes_by_inc[route.incident_id].append(
            {
                "id": str(route.id),
                "incident_id": str(route.incident_id),
                "resource_id": str(route.resource_id),
                "resource_name": resource.name,
                "resource_type": resource.resource_type,
                "resource_district": resource.district,
                "resource_lat": float(resource.lat),
                "resource_lon": float(resource.lon),
                "distance_meters": float(route.distance_meters),
                "eta_seconds": float(route.eta_seconds),
                "route_geojson": route.route_geojson,
                "status": route.status,
                "created_at": _iso(route.created_at),
            }
        )

    # 2. Fetch linked raw_reports and their extracted urgency cues
    report_rows = (
        await session.execute(
            select(RawReport)
            .where(RawReport.incident_id.in_(inc_ids))
            .order_by(RawReport.received_at.desc())
        )
    ).scalars().all()

    report_ids = [r.id for r in report_rows]
    cues_by_report: dict[uuid.UUID, list[str]] = defaultdict(list)
    if report_ids:
        ext_rows = (
            await session.execute(
                select(ExtractedDetails.report_id, ExtractedDetails.urgency_cues).where(
                    ExtractedDetails.report_id.in_(report_ids)
                )
            )
        ).all()
        for rep_id, cues in ext_rows:
            if cues:
                cues_by_report[rep_id].extend(str(c) for c in cues if c)

    reports_by_inc: dict[uuid.UUID, list[RawReport]] = defaultdict(list)
    report_to_inc: dict[uuid.UUID, uuid.UUID] = {}
    for rep in report_rows:
        if rep.incident_id is not None:
            reports_by_inc[rep.incident_id].append(rep)
            report_to_inc[rep.id] = rep.incident_id

    # 3. Fetch linked triage decisions (by incident_id or linked report_id)
    dec_filters = [DecisionRecord.incident_id.in_(inc_ids)]
    if report_ids:
        dec_filters.append(ClassificationResultRecord.report_id.in_(report_ids))

    dec_rows = (
        await session.execute(
            select(DecisionRecord, ClassificationResultRecord)
            .join(
                ClassificationResultRecord,
                DecisionRecord.classification_id == ClassificationResultRecord.id,
            )
            .where(or_(*dec_filters))
            .order_by(DecisionRecord.created_at.desc())
        )
    ).all()

    decisions_by_inc: dict[uuid.UUID, list[dict[str, Any]]] = defaultdict(list)
    seen_decision_ids: dict[uuid.UUID, set[uuid.UUID]] = defaultdict(set)
    for dec, cls_rec in dec_rows:
        target_inc_id = dec.incident_id or (
            report_to_inc.get(cls_rec.report_id) if cls_rec.report_id else None
        )
        if target_inc_id is None or dec.id in seen_decision_ids[target_inc_id]:
            continue
        seen_decision_ids[target_inc_id].add(dec.id)
        decisions_by_inc[target_inc_id].append(
            {
                "id": str(dec.id),
                "classification_id": str(dec.classification_id),
                "incident_id": str(target_inc_id),
                "suggested_priority": dec.suggested_priority,
                "assigned_authority": dec.assigned_authority,
                "human_review_required": bool(dec.human_review_required),
                "reason_codes": list(dec.reason_codes or []),
                "humanitarian_category": cls_rec.humanitarian_category,
                "is_informative": bool(cls_rec.is_informative),
                "created_at": _iso(dec.created_at),
            }
        )

    priority_rank = {
        "immediate": 0,
        "high": 1,
        "medium": 2,
        "requires_review": 3,
        "low": 4,
        "invalid": 5,
    }

    payloads: list[dict[str, Any]] = []
    for inc in incidents:
        linked = reports_by_inc.get(inc.id, [])
        channels = sorted({r.source for r in linked})
        seen_cues: set[str] = set()
        urgency_cues: list[str] = []
        for rep in linked:
            for cue in cues_by_report.get(rep.id, []):
                key = cue.strip().lower()
                if key and key not in seen_cues:
                    seen_cues.add(key)
                    urgency_cues.append(cue)

        inc_decisions = decisions_by_inc.get(inc.id, [])
        primary_dec = (
            min(
                inc_decisions,
                key=lambda d: priority_rank.get((d.get("suggested_priority") or "").lower(), 99),
            )
            if inc_decisions
            else None
        )

        payloads.append(
            {
                "id": str(inc.id),
                "incident_code": inc.incident_code,
                "incident_type": inc.incident_type,
                "status": inc.status,
                "merged_into": str(inc.merged_into) if inc.merged_into else None,
                "severity_score": float(inc.severity_score),
                "district": inc.district,
                "location_text": inc.location_text,
                "centroid_lat": float(inc.centroid_lat),
                "centroid_lon": float(inc.centroid_lon),
                "report_count": int(inc.report_count),
                "people_affected_est": int(inc.people_affected_est),
                "first_seen_at": _iso(inc.first_seen_at),
                "last_updated_at": _iso(inc.last_updated_at),
                "suggested_priority": primary_dec["suggested_priority"] if primary_dec else None,
                "assigned_authority": primary_dec["assigned_authority"] if primary_dec else None,
                "human_review_required": any(d["human_review_required"] for d in inc_decisions),
                "reason_codes": primary_dec["reason_codes"] if primary_dec else [],
                "decisions": inc_decisions,
                "dispatch_routes": routes_by_inc.get(inc.id, []),
                "reports_summary": {
                    "linked_count": len(linked),
                    "channels": channels,
                    "urgency_cues": urgency_cues[:8],
                    "recent_reports": [
                        {
                            "id": str(r.id),
                            "source": r.source,
                            "modality": r.modality,
                            "text": r.text,
                            "received_at": _iso(r.received_at),
                        }
                        for r in linked[:5]
                    ],
                },
            }
        )

    return payloads


class IncidentConnectionManager:
    """Manages connected dashboard WebSocket clients and live DB update polling."""

    def __init__(self) -> None:
        self.active_connections: list[WebSocket] = []
        self._poller_task: asyncio.Task[None] | None = None
        self._last_incident_ts: datetime | None = None
        self._last_outbox_ts: datetime | None = None

    async def build_snapshot(self) -> dict[str, Any]:
        async with get_session() as session:
            resources = await fetch_active_resources(session)
            incidents = await fetch_enriched_incidents(session)
        return {
            "type": "snapshot",
            "resources": resources,
            "incidents": incidents,
            "counts": _compute_incident_counts(incidents),
        }

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self.active_connections.append(websocket)
        snapshot = await self.build_snapshot()
        await websocket.send_json(snapshot)
        self._seed_cursors_from_snapshot(snapshot)
        self.ensure_poller_started()

    def _seed_cursors_from_snapshot(self, snapshot: dict[str, Any]) -> None:
        if self._last_outbox_ts is None:
            self._last_outbox_ts = datetime.now(timezone.utc)
        for inc in snapshot.get("incidents", []):
            raw_ts = inc.get("last_updated_at")
            if raw_ts:
                parsed = datetime.fromisoformat(raw_ts)
                if self._last_incident_ts is None or parsed > self._last_incident_ts:
                    self._last_incident_ts = parsed
        if self._last_incident_ts is None:
            self._last_incident_ts = datetime.now(timezone.utc)

    async def disconnect(self, websocket: WebSocket) -> None:
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
        if not self.active_connections:
            await self.stop_poller()

    async def broadcast(self, message: dict[str, Any]) -> None:
        if not self.active_connections:
            return
        stale: list[WebSocket] = []
        for ws in list(self.active_connections):
            try:
                await ws.send_json(message)
            except Exception:
                stale.append(ws)
        for ws in stale:
            if ws in self.active_connections:
                self.active_connections.remove(ws)

    def ensure_poller_started(self) -> None:
        if self._poller_task is None or self._poller_task.done():
            self._poller_task = asyncio.create_task(self._poll_updates())

    async def stop_poller(self) -> None:
        if self._poller_task is not None and not self._poller_task.done():
            self._poller_task.cancel()
            try:
                await self._poller_task
            except asyncio.CancelledError:
                pass
        self._poller_task = None

    async def _poll_updates(self) -> None:
        """Poll incidents.last_updated_at and events_outbox('incidents.routed') every 1.5s."""
        while self.active_connections:
            try:
                await asyncio.sleep(WS_POLL_INTERVAL_SECONDS)
                if not self.active_connections:
                    break

                updated_incident_ids: set[uuid.UUID] = set()
                async with get_session() as session:
                    if self._last_incident_ts is not None:
                        inc_rows = (
                            await session.execute(
                                select(Incident.id, Incident.last_updated_at)
                                .where(Incident.last_updated_at > self._last_incident_ts)
                                .order_by(Incident.last_updated_at.asc())
                            )
                        ).all()
                        for inc_id, upd_at in inc_rows:
                            updated_incident_ids.add(inc_id)
                            if upd_at is not None and (
                                self._last_incident_ts is None or upd_at > self._last_incident_ts
                            ):
                                self._last_incident_ts = upd_at

                    if self._last_outbox_ts is not None:
                        outbox_rows = (
                            await session.execute(
                                select(OutboxEvent.payload, OutboxEvent.created_at)
                                .where(
                                    OutboxEvent.topic == "incidents.routed",
                                    OutboxEvent.created_at > self._last_outbox_ts,
                                )
                                .order_by(OutboxEvent.created_at.asc())
                            )
                        ).all()
                        for payload, created_at in outbox_rows:
                            inc_data = (payload or {}).get("incident") or {}
                            inc_id_raw = inc_data.get("id")
                            if inc_id_raw:
                                updated_incident_ids.add(uuid.UUID(str(inc_id_raw)))
                            if created_at is not None and (
                                self._last_outbox_ts is None or created_at > self._last_outbox_ts
                            ):
                                self._last_outbox_ts = created_at

                    if updated_incident_ids:
                        enriched = await fetch_enriched_incidents(session)
                        counts = _compute_incident_counts(enriched)
                        by_id = {uuid.UUID(item["id"]): item for item in enriched}
                        for inc_id in updated_incident_ids:
                            inc_payload = by_id.get(inc_id)
                            if inc_payload is not None:
                                await self.broadcast(
                                    {
                                        "type": "incident_update",
                                        "incident": inc_payload,
                                        "counts": counts,
                                    }
                                )
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning("WebSocket incident poller error: %s", exc)


ws_manager = IncidentConnectionManager()


# ---------------------------------------------------------------------------
# UI Routes
# ---------------------------------------------------------------------------

@router.get("/", include_in_schema=False)
async def root_redirect() -> RedirectResponse:
    return RedirectResponse(url="/dashboard")


@router.get("/dashboard", include_in_schema=False)
async def get_dashboard() -> FileResponse:
    if not DASHBOARD_HTML_PATH.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dashboard UI asset not found.",
        )
    return FileResponse(DASHBOARD_HTML_PATH, media_type="text/html")


# ---------------------------------------------------------------------------
# Geospatial REST Endpoints
# ---------------------------------------------------------------------------

@router.get("/v1/geospatial/resources")
async def list_geospatial_resources() -> dict[str, Any]:
    """Return all active emergency resources across Kerala."""
    async with get_session() as session:
        resources = await fetch_active_resources(session)
    return {"resources": resources, "count": len(resources)}


@router.get("/v1/geospatial/incidents")
async def list_geospatial_incidents(
    status_filter: Literal["active", "resolved", "all"] = Query(default="all", alias="status"),
) -> dict[str, Any]:
    """Return incidents ordered by recency, optionally filtered by status ('active'|'resolved'|'all')."""
    async with get_session() as session:
        all_incidents = await fetch_enriched_incidents(session)

    counts = _compute_incident_counts(all_incidents)
    if status_filter == "active":
        incidents = [i for i in all_incidents if i.get("status") != IncidentStatus.resolved.value]
    elif status_filter == "resolved":
        incidents = [i for i in all_incidents if i.get("status") == IncidentStatus.resolved.value]
    else:
        incidents = all_incidents

    return {
        "incidents": incidents,
        "count": len(incidents),
        "active_count": counts["active"],
        "resolved_count": counts["resolved"],
        "status": status_filter,
    }


@router.post("/v1/geospatial/incidents/{incident_id}/resolve")
async def resolve_incident(incident_id: uuid.UUID) -> dict[str, Any]:
    """
    Mark an incident as resolved, update its dispatch routes to arrived,
    restore available_units on assigned emergency resources (capped at total_units),
    and broadcast an 'incident_resolved' event to connected WebSocket clients.
    """
    async with get_session() as session:
        incident = (
            await session.execute(
                select(Incident).where(Incident.id == incident_id)
            )
        ).scalar_one_or_none()

        if incident is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Incident {incident_id} not found.",
            )

        routes = (
            await session.execute(
                select(DispatchRoute).where(DispatchRoute.incident_id == incident.id)
            )
        ).scalars().all()

        resource_ids_to_restore = [
            r.resource_id
            for r in routes
            if r.status != DispatchStatus.arrived.value
        ]

        if resource_ids_to_restore:
            resources = (
                await session.execute(
                    select(EmergencyResource).where(
                        EmergencyResource.id.in_(set(resource_ids_to_restore))
                    )
                )
            ).scalars().all()
            resources_by_id = {res.id: res for res in resources}
            for res_id in resource_ids_to_restore:
                res_obj = resources_by_id.get(res_id)
                if res_obj is not None:
                    res_obj.available_units = min(
                        int(res_obj.total_units),
                        int(res_obj.available_units) + 1,
                    )

        for route in routes:
            route.status = DispatchStatus.arrived.value

        incident.status = IncidentStatus.resolved.value
        incident.last_updated_at = datetime.now(timezone.utc)
        await session.flush()

        enriched = await fetch_enriched_incidents(session, incident_id=incident.id)
        resolved_payload = enriched[0]

    await ws_manager.broadcast(
        {"type": "incident_resolved", "incident": resolved_payload}
    )

    if isinstance(event_bus, KafkaEventBus):
        recent_reports = (resolved_payload.get("reports_summary") or {}).get("recent_reports") or []
        tg_reports = [r for r in recent_reports if r.get("source") == "telegram" and r.get("id")]
        if tg_reports:
            try:
                await event_bus.publish(
                    topic="incidents.routed",
                    payload={
                        "event_type": "incident_resolved",
                        "is_new_incident": False,
                        "incident": resolved_payload,
                        "routes": resolved_payload.get("dispatch_routes", []),
                    },
                    report_id=uuid.UUID(str(tg_reports[0]["id"])),
                )
            except Exception as exc:
                logger.warning("Failed to publish incident_resolved event to Kafka: %s", exc)

    return {"status": "resolved", "incident": resolved_payload}


@router.post("/v1/geospatial/incidents/{source_id}/merge/{target_id}")
async def merge_geospatial_incidents(
    source_id: uuid.UUID,
    target_id: uuid.UUID,
) -> dict[str, Any]:
    """
    Merge a split incident cluster (`source_id`) into `target_id`, re-link reports,
    dispatch routes, and decisions, and broadcast the update over WebSockets.
    """
    try:
        async with get_session() as session:
            target = await merge_incidents(session, source_id, target_id)
            enriched = await fetch_enriched_incidents(session, incident_id=target.id)
            merged_payload = enriched[0]
    except ValueError as exc:
        msg = str(exc)
        code = (
            status.HTTP_404_NOT_FOUND
            if "not found" in msg.lower()
            else status.HTTP_400_BAD_REQUEST
        )
        raise HTTPException(status_code=code, detail=msg)

    await ws_manager.broadcast(
        {
            "type": "incident_merged",
            "source_incident_id": str(source_id),
            "incident": merged_payload,
        }
    )

    return {
        "status": "merged",
        "source_incident_id": str(source_id),
        "incident": merged_payload,
    }


# ---------------------------------------------------------------------------
# WebSocket Endpoint
# ---------------------------------------------------------------------------

@router.websocket("/ws/incidents")
async def websocket_incidents(websocket: WebSocket) -> None:
    """Real-time WebSocket stream for Kerala disaster incidents and dispatch routes."""
    await ws_manager.connect(websocket)
    try:
        while True:
            # Keep socket alive and allow optional client ping frames
            await websocket.receive_text()
    except WebSocketDisconnect:
        await ws_manager.disconnect(websocket)
    except Exception:
        await ws_manager.disconnect(websocket)
