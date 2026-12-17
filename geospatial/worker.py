"""
geospatial/worker.py — Geospatial Routing & Incident Clustering Worker.

Architecture:
  - Consumes events from events_outbox on topic 'reports.extracted' via PostgresEventBus.
  - Resolves coordinates via Kerala offline-first geocoder (filters non-Kerala reports).
  - Clusters/deduplicates into incidents (500 m PostGIS ST_DWithin + 60 min window).
  - Computes nearest-resource road dispatch routes via PostGIS + OSRM.
  - Publishes serialized incident + dispatch route bundles on topic 'incidents.routed'.

Run via:
  python -m geospatial.worker
"""
from __future__ import annotations

import asyncio
import logging
import os
import uuid

from dotenv import load_dotenv

load_dotenv()

from sqlalchemy import select

from geospatial.cluster import cluster_or_create_incident
from geospatial.geocoder import resolve_kerala_location
from geospatial.router import compute_dispatch_plan
from ingestion.bus import KafkaEventBus, event_bus
from ingestion.db import close_engine, get_session
from ingestion.logging import setup_structured_logging
from ingestion.models import (
    EmergencyResource,
    ExtractedDetails,
    RawReport,
    geography_point,
)
from shared.schemas import (
    DispatchRouteSchema,
    IncidentSchema,
    ReportExtractedEvent,
)

setup_structured_logging(service_name="geospatial-worker")
logger = logging.getLogger("aurastream.geospatial.worker")

BATCH_SIZE = int(os.environ.get("WORKER_BATCH_SIZE", "10"))
POLL_INTERVAL = float(os.environ.get("WORKER_POLL_INTERVAL_SECS", "2.0"))
MAX_RETRIES = int(os.environ.get("WORKER_MAX_RETRIES", "3"))
BACKOFF_BASE = float(os.environ.get("WORKER_BACKOFF_BASE_SECS", "2.0"))


async def process_extracted_event(event: dict) -> bool:
    """
    Process a single 'reports.extracted' outbox event:
    1. Validate payload with ReportExtractedEvent.
    2. Resolve Kerala (lat, lon, district); ack & skip if unresolvable/outside Kerala.
    3. Backfill report.lat / report.lon when geocoded from location_text.
    4. Cluster into existing or new Incident.
    5. Compute idempotent OSRM + PostGIS DispatchRoute plan.
    6. Publish 'incidents.routed' outbox payload and ack 'reports.extracted'.
    """
    event_id = uuid.UUID(str(event["id"]))
    report_id = uuid.UUID(str(event["report_id"]))
    attempts = int(event.get("attempts", 0))

    try:
        extracted_payload = ReportExtractedEvent.model_validate(event["payload"])
        resolved = resolve_kerala_location(
            extracted_payload.lat,
            extracted_payload.lon,
            extracted_payload.location_text,
        )

        async with get_session() as session:
            if resolved is None:
                logger.warning(
                    "Skipping non-Kerala or unresolvable report %s "
                    "(lat=%s, lon=%s, location_text=%r).",
                    report_id,
                    extracted_payload.lat,
                    extracted_payload.lon,
                    extracted_payload.location_text,
                    extra={
                        "report_id": str(report_id),
                        "lat": extracted_payload.lat,
                        "lon": extracted_payload.lon,
                        "location_text": extracted_payload.location_text,
                    },
                )
                await event_bus.ack(event_id, session=session)
                return True

            lat, lon, district = resolved

            report = (
                await session.execute(
                    select(RawReport).where(RawReport.id == report_id)
                )
            ).scalar_one_or_none()
            if report is None:
                raise RuntimeError(f"RawReport {report_id} not found for extracted event {event_id}")

            extracted = (
                await session.execute(
                    select(ExtractedDetails).where(
                        ExtractedDetails.id == extracted_payload.extracted_id
                    )
                )
            ).scalar_one_or_none()
            if extracted is None:
                extracted = (
                    await session.execute(
                        select(ExtractedDetails)
                        .where(ExtractedDetails.report_id == report_id)
                        .order_by(ExtractedDetails.created_at.desc())
                        .limit(1)
                    )
                ).scalar_one_or_none()
            if extracted is None:
                raise RuntimeError(
                    f"ExtractedDetails {extracted_payload.extracted_id} not found for report {report_id}"
                )

            if report.lat is None or report.lon is None:
                report.lat = lat
                report.lon = lon
                report.geom = geography_point(lat, lon)

            incident, is_new = await cluster_or_create_incident(
                session,
                report,
                extracted,
                lat,
                lon,
                district,
                suggested_priority=extracted_payload.suggested_priority,
            )
            routes = await compute_dispatch_plan(session, incident)

            resource_ids = [r.resource_id for r in routes]
            resources_by_id: dict[uuid.UUID, EmergencyResource] = {}
            if resource_ids:
                res_rows = (
                    await session.execute(
                        select(EmergencyResource).where(
                            EmergencyResource.id.in_(resource_ids)
                        )
                    )
                ).scalars().all()
                resources_by_id = {res.id: res for res in res_rows}

            incident_schema = IncidentSchema.model_validate(incident)
            route_payloads: list[dict] = []
            for route in routes:
                route_dict = DispatchRouteSchema.model_validate(route).model_dump(mode="json")
                res_obj = resources_by_id.get(route.resource_id)
                if res_obj is not None:
                    route_dict["resource_name"] = res_obj.name
                    route_dict["resource_type"] = res_obj.resource_type
                    route_dict["resource_district"] = res_obj.district
                    route_dict["resource_lat"] = res_obj.lat
                    route_dict["resource_lon"] = res_obj.lon
                route_payloads.append(route_dict)

            routed_payload = {
                "is_new_incident": is_new,
                "incident": incident_schema.model_dump(mode="json"),
                "routes": route_payloads,
            }

            if isinstance(event_bus, KafkaEventBus):
                await session.commit()

            await event_bus.publish(
                topic="incidents.routed",
                payload=routed_payload,
                session=session,
                report_id=report_id,
            )
            await event_bus.ack(event_id, session=session)

        logger.info(
            "Routed report %s -> incident %s (is_new=%s, district=%s, routes=%d).",
            report_id,
            incident.id,
            is_new,
            district,
            len(routes),
        )
        return True

    except Exception as exc:
        logger.error(
            "Error processing reports.extracted event %s (report %s): %s",
            event_id,
            report_id,
            exc,
            exc_info=True,
        )
        async with get_session() as session:
            await event_bus.nack(
                event_id,
                session=session,
                error=str(exc),
                max_attempts=MAX_RETRIES,
            )

        backoff = BACKOFF_BASE ** (attempts + 1)
        await asyncio.sleep(backoff)
        return False


async def run_geospatial_worker() -> None:
    """Main worker loop: polls 'reports.extracted' from events_outbox."""
    logger.info("AuraStream Geospatial Worker started. Polling 'reports.extracted' outbox...")

    try:
        while True:
            try:
                async with get_session() as session:
                    events = await event_bus.consume(
                        topic="reports.extracted",
                        session=session,
                        batch_size=BATCH_SIZE,
                    )

                if events:
                    logger.info("Claimed %d extracted event(s) from outbox.", len(events))
                    for ev in events:
                        await process_extracted_event(ev)
                else:
                    await asyncio.sleep(POLL_INTERVAL)

            except asyncio.CancelledError:
                logger.info("Geospatial worker received cancel signal. Shutting down...")
                break
            except Exception as exc:
                logger.error("Unexpected error in geospatial worker loop: %s", exc, exc_info=True)
                await asyncio.sleep(POLL_INTERVAL)
    finally:
        await event_bus.close()
        await close_engine()


if __name__ == "__main__":
    try:
        asyncio.run(run_geospatial_worker())
    except KeyboardInterrupt:
        print("\nGeospatial worker stopped by user.")
