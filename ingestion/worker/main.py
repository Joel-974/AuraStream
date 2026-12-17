"""
ingestion/worker/main.py — Outbox event consumer and intelligence extraction worker.

Architecture:
  - Consumes events from events_outbox using SELECT ... FOR UPDATE SKIP LOCKED via EventBus.
  - Calls Ollama extractor (constrained JSON schema, temp 0, model name + prompt version stamped).
  - Writes structured results to extracted_details.
  - Updates raw_reports status ('done' on success, 'failed' on max attempts exceeded).
  - Retries with exponential backoff on failure.
"""
from __future__ import annotations

import asyncio
import logging
import os
import sys
import uuid
from datetime import datetime, timezone

from dotenv import load_dotenv

load_dotenv()

from sqlalchemy import select, update

from classification.decision_engine import DecisionEngine, process_report
from classification.predict import DisasterClassifier
from classification.schemas import (
    AuraStreamDecisionPayload,
    DisasterReportInput,
    LocationModel,
)
from database.async_repository import AsyncDecisionRepository, _resolve_authority
from ingestion.bus import KafkaEventBus, event_bus
from ingestion.db import close_engine, get_session
from ingestion.logging import setup_structured_logging
from ingestion.models import ExtractedDetails, RawReport
from ingestion.worker.extract import RawExtraction, extract_details
from preprocessing.text_cleaner import clean_text
from shared.schemas import IncidentType, ReportExtractedEvent

setup_structured_logging(service_name="intelligence-worker")
logger = logging.getLogger("aurastream.worker")

BATCH_SIZE = int(os.environ.get("WORKER_BATCH_SIZE", "10"))
POLL_INTERVAL = float(os.environ.get("WORKER_POLL_INTERVAL_SECS", "2.0"))
MAX_RETRIES = int(os.environ.get("WORKER_MAX_RETRIES", "3"))
BACKOFF_BASE = float(os.environ.get("WORKER_BACKOFF_BASE_SECS", "2.0"))

_classifier: DisasterClassifier | None = None
_decision_engine: DecisionEngine | None = None


def get_classifier() -> DisasterClassifier:
    global _classifier
    if _classifier is None:
        _classifier = DisasterClassifier(task="humanitarian")
    return _classifier


def get_decision_engine() -> DecisionEngine:
    global _decision_engine
    if _decision_engine is None:
        _decision_engine = DecisionEngine()
    return _decision_engine


def _run_triage(
    report_id: uuid.UUID,
    cleaned_text: str,
    modality: str,
    payload: dict,
) -> tuple[AuraStreamDecisionPayload, bool, str]:
    """Run DisasterClassifier + DecisionEngine on normalized report text."""
    lat = payload.get("lat")
    lon = payload.get("lon")
    location = (
        LocationModel(latitude=lat, longitude=lon)
        if lat is not None and lon is not None
        else None
    )
    report_input = DisasterReportInput(
        report_id=str(report_id),
        text=cleaned_text or None,
        location=location,
        modalities_available=[modality],
    )
    triage = process_report(get_classifier(), get_decision_engine(), report_input)
    category = triage.classification.predicted_label
    is_informative = (
        triage.classification.status not in ("no_text", "error")
        and category != "not_humanitarian"
    )
    assigned_authority = _resolve_authority(category, triage.decision.suggested_priority)
    return triage, is_informative, assigned_authority


async def process_event(event: dict) -> bool:
    """
    Processes a single outbox event:
    1. Reads payload.
    2. Runs extraction on text.
    3. Persists to extracted_details.
    4. Updates raw_reports.status to 'done'.
    5. Acks outbox event.
    Returns True if succeeded, False if failed.
    """
    event_id = event["id"]
    report_id = uuid.UUID(str(event["report_id"]))
    payload = event["payload"]
    attempts = event.get("attempts", 0)

    logger.info(f"Processing report {report_id} (attempt {attempts + 1}/{MAX_RETRIES})...")

    try:
        modality = payload.get("modality", "text")
        text_content = payload.get("text") or ""
        media_path = payload.get("media_path")

        extracted = None
        model_name = ""
        prompt_version = ""
        audio_transcript = None
        image_caption = None
        detected_lang = None

        # 1. Process Audio modality (STT)
        if modality == "audio" and media_path:
            from ingestion.worker.transcribe import transcribe_audio
            logger.info(f"Transcribing audio file for report {report_id}: {media_path}...")
            # Run blocking STT in threadpool to avoid blocking async event loop
            audio_transcript, detected_lang = await asyncio.to_thread(transcribe_audio, media_path)
            # Combine any accompanying caption/text with transcribed speech
            if audio_transcript:
                text_content = f"{text_content} {audio_transcript}".strip() if text_content else audio_transcript

        # 2. Process Image modality (VLM)
        elif modality == "image" and media_path:
            from ingestion.worker.vision import caption_image
            logger.info(f"Analyzing image file for report {report_id} via VLM: {media_path}...")
            image_caption, vlm_name = await asyncio.to_thread(caption_image, media_path)
            # Multimodal fusion: fuse user text + visual caption into comprehensive description
            if text_content and image_caption:
                text_content = f"{text_content} [Visual confirmation from photo: {image_caption}]"
            elif image_caption:
                text_content = image_caption

        # 3. Normalize fused text and extract structured intelligence if available
        cleaned_text = clean_text(text_content) if text_content and text_content.strip() else ""
        if cleaned_text:
            extracted, model_name, prompt_version = await extract_details(cleaned_text)
            if detected_lang and not extracted.language:
                extracted.language = detected_lang
            logger.info(
                f"Extracted for {report_id}: is_report={extracted.is_report}, "
                f"type={extracted.incident_type.value}, loc='{extracted.location_text}', "
                f"affected={extracted.people_affected}, cues={extracted.urgency_cues}"
            )
        elif modality == "location":
            # Pure location report without text
            lat = payload.get("lat")
            lon = payload.get("lon")
            extracted = RawExtraction(
                is_report=True,
                incident_type=IncidentType.other,
                location_text=f"GPS: {lat}, {lon}" if lat and lon else None,
                people_affected=None,
                urgency_cues=["emergency_location_ping"],
                language=None,
            )
            model_name = "system_rule"
            prompt_version = "v1"

        if extracted is None:
            # Empty or unrecognized payload
            extracted = RawExtraction(
                is_report=False,
                incident_type=IncidentType.none,
                location_text=None,
                people_affected=None,
                urgency_cues=[],
                language=None,
            )
            model_name = "system_rule"
            prompt_version = "v1"

        # 4. Run DisasterClassifier + DecisionEngine on cleaned text
        triage_payload, is_informative, assigned_authority = _run_triage(
            report_id, cleaned_text, modality, payload
        )

        # Persist extracted intelligence, classification, decision & mark done atomically
        async with get_session() as session:
            details = ExtractedDetails(
                id=uuid.uuid4(),
                report_id=report_id,
                is_report=extracted.is_report,
                incident_type=extracted.incident_type.value,
                location_text=extracted.location_text,
                people_affected=extracted.people_affected,
                urgency_cues=extracted.urgency_cues,
                language=extracted.language or detected_lang,
                transcript=audio_transcript,
                image_caption=image_caption,
                model=model_name,
                prompt_version=prompt_version,
                created_at=datetime.now(timezone.utc),
            )
            session.add(details)

            await AsyncDecisionRepository(session).save_classification_and_decision(
                report_id=report_id,
                external_report_id=str(report_id),
                payload=triage_payload,
                is_informative=is_informative,
                assigned_authority=assigned_authority,
            )

            # Update raw report status to 'done'
            await session.execute(
                update(RawReport)
                .where(RawReport.id == report_id)
                .values(status="done")
            )

            if isinstance(event_bus, KafkaEventBus):
                # Commit DB changes before publishing to Kafka so downstream consumers see committed rows
                await session.commit()

            # Publish downstream geospatial routing event atomically in same transaction (Postgres) or post-commit (Kafka)
            if extracted.is_report and extracted.incident_type != IncidentType.none:
                extracted_event = ReportExtractedEvent(
                    report_id=report_id,
                    extracted_id=details.id,
                    incident_type=extracted.incident_type,
                    location_text=extracted.location_text,
                    people_affected=extracted.people_affected,
                    urgency_cues=list(extracted.urgency_cues or []),
                    lat=payload.get("lat"),
                    lon=payload.get("lon"),
                    received_at=payload.get("received_at"),
                    text=payload.get("text"),
                    transcript=audio_transcript,
                    image_caption=image_caption,
                    is_informative=is_informative,
                    humanitarian_category=triage_payload.classification.predicted_label,
                    suggested_priority=triage_payload.decision.suggested_priority,
                    assigned_authority=assigned_authority,
                    human_review_required=triage_payload.decision.human_review_required,
                    reason_codes=list(triage_payload.decision.reason_codes),
                )
                await event_bus.publish(
                    topic="reports.extracted",
                    payload=extracted_event.model_dump(mode="json"),
                    session=session,
                    report_id=report_id,
                )

            # Ack outbox event
            await event_bus.ack(uuid.UUID(str(event_id)), session=session)

        logger.info(f"Report {report_id} successfully extracted and marked DONE.")
        return True

    except Exception as exc:
        logger.error(f"Error processing event {event_id} (report {report_id}): {exc}", exc_info=True)
        async with get_session() as session:
            await event_bus.nack(
                uuid.UUID(str(event_id)),
                session=session,
                error=str(exc),
                max_attempts=MAX_RETRIES,
            )
            if attempts + 1 >= MAX_RETRIES:
                logger.critical(f"Report {report_id} exceeded max retries ({MAX_RETRIES}). Marking FAILED.")
                await session.execute(
                    update(RawReport)
                    .where(RawReport.id == report_id)
                    .values(status="failed")
                )

        # Exponential backoff
        backoff = BACKOFF_BASE ** (attempts + 1)
        logger.info(f"Applying backoff delay of {backoff:.1f}s...")
        await asyncio.sleep(backoff)
        return False


async def run_worker() -> None:
    """Main worker loop: polls event bus and processes events."""
    logger.info("AuraStream Ingestion Worker started. Polling 'reports.raw'...")

    try:
        while True:
            try:
                async with get_session() as session:
                    events = await event_bus.consume(
                        topic="reports.raw",
                        session=session,
                        batch_size=BATCH_SIZE,
                    )

                if events:
                    logger.info(f"Claimed {len(events)} event(s) from bus.")
                    for ev in events:
                        await process_event(ev)
                else:
                    await asyncio.sleep(POLL_INTERVAL)

            except asyncio.CancelledError:
                logger.info("Worker received cancel signal. Shutting down gracefully...")
                break
            except Exception as exc:
                logger.error(f"Unexpected error in worker loop: {exc}", exc_info=True)
                await asyncio.sleep(POLL_INTERVAL)
    finally:
        await event_bus.close()
        await close_engine()


if __name__ == "__main__":
    try:
        asyncio.run(run_worker())
    except KeyboardInterrupt:
        print("\nWorker stopped by user.")
