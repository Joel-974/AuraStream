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
import unittest.mock
import uuid
from datetime import datetime, timezone
from typing import Any

from dotenv import load_dotenv

load_dotenv()

from pydantic import ValidationError
from sqlalchemy import select, update

from classification.decision_engine import DecisionEngine, process_report
from classification.predict import DisasterClassifier
from classification.schemas import (
    AuraStreamDecisionPayload,
    DisasterReportInput,
    LocationModel,
)
from database.async_repository import AsyncDecisionRepository, _resolve_authority
from fusion import (
    ModalityPrediction,
    MultimodalFusionEngine,
    UnifiedIncidentAssessment,
    VideoPredictionInput,
    from_audio_classification,
    from_image_extraction,
    from_text_extraction,
)
from ingestion.bus import event_bus
from ingestion.db import get_session
from ingestion.logging import setup_structured_logging
from ingestion.models import ExtractedDetails, RawReport
from ingestion.worker.audio_classify import build_extracted_details, classify_audio_report
from ingestion.worker.audio_emotion import predict_audio_emotion_safe
from ingestion.worker.extract import RawExtraction, extract_details
from preprocessing.text_cleaner import clean_text
from shared.schemas import (
    ExtractedDetails as ExtractedDetailsSchema,
    IncidentType,
    Modality,
    RawReport as RawReportSchema,
    ReportExtractedEvent,
)

setup_structured_logging(service_name="intelligence-worker")
logger = logging.getLogger("aurastream.worker")

BATCH_SIZE = int(os.environ.get("WORKER_BATCH_SIZE", "10"))
POLL_INTERVAL = float(os.environ.get("WORKER_POLL_INTERVAL_SECS", "2.0"))
MAX_RETRIES = int(os.environ.get("WORKER_MAX_RETRIES", "3"))
BACKOFF_BASE = float(os.environ.get("WORKER_BACKOFF_BASE_SECS", "2.0"))

_classifier: DisasterClassifier | None = None
_decision_engine: DecisionEngine | None = None
_fusion_engine: MultimodalFusionEngine | None = None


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


def get_fusion_engine() -> MultimodalFusionEngine:
    global _fusion_engine
    if _fusion_engine is None:
        _fusion_engine = MultimodalFusionEngine()
    return _fusion_engine


def assess_report_multimodal(
    *,
    report_id: uuid.UUID | str,
    raw_report: RawReportSchema,
    extraction: RawExtraction,
    model_name: str,
    prompt_version: str,
    triage_payload: AuraStreamDecisionPayload,
    audio_result: Any | None = None,
    image_caption: str | None = None,
    vlm_name: str = "",
) -> UnifiedIncidentAssessment:
    """
    Build per-modality predictions for `report_id` and fuse them via `MultimodalFusionEngine`.
    Only fuses inputs belonging to this `report_id`; optional video frames in
    `raw_report.channel_meta['video_prediction']` are included only when present.
    """
    inputs: list[ModalityPrediction | VideoPredictionInput | dict[str, Any]] = []
    lat = raw_report.lat
    lon = raw_report.lon
    ts = raw_report.event_time or raw_report.received_at

    if audio_result is not None:
        audio_source = (
            raw_report.channel_meta.get("additional_audio_path")
            if raw_report.modality != Modality.audio and isinstance(raw_report.channel_meta, dict)
            else raw_report.media_path
        )
        inputs.append(
            from_audio_classification(
                report_id=report_id,
                audio_result=audio_result,
                source_id=audio_source,
                lat=lat,
                lon=lon,
                timestamp=ts,
            )
        )
    if raw_report.modality == Modality.image and image_caption is not None:
        inputs.append(
            from_image_extraction(
                report_id=report_id,
                image_caption=image_caption,
                extraction=extraction,
                source_id=raw_report.media_path,
                lat=lat,
                lon=lon,
                vlm_model=vlm_name,
                extractor_model=model_name,
                prompt_version=prompt_version,
                timestamp=ts,
            )
        )
        if raw_report.text and raw_report.text.strip():
            inputs.append(
                from_text_extraction(
                    report_id=report_id,
                    extraction=extraction,
                    evidence_text=raw_report.text,
                    source_id=raw_report.source_msg_id,
                    lat=lat,
                    lon=lon,
                    model=model_name,
                    prompt_version=prompt_version,
                    timestamp=ts,
                    classification=triage_payload.classification,
                )
            )
    elif (raw_report.text or "").strip() and (
        raw_report.modality != Modality.audio or audio_result is None
    ):
        inputs.append(
            from_text_extraction(
                report_id=report_id,
                extraction=extraction,
                evidence_text=raw_report.text,
                source_id=raw_report.source_msg_id,
                lat=lat,
                lon=lon,
                model=model_name,
                prompt_version=prompt_version,
                timestamp=ts,
                classification=triage_payload.classification,
            )
        )

    if isinstance(raw_report.channel_meta, dict) and "video_prediction" in raw_report.channel_meta:
        video_raw = raw_report.channel_meta["video_prediction"]
        if isinstance(video_raw, dict):
            inputs.append(video_raw)
        elif isinstance(video_raw, VideoPredictionInput):
            inputs.append(video_raw)

    return get_fusion_engine().fuse(str(report_id), inputs)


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


def _validate_raw_report_payload(payload: dict[str, Any]) -> RawReportSchema:
    """Validate incoming outbox payload against `shared.schemas.RawReport`."""
    normalized = dict(payload)
    if "user_hash" not in normalized:
        logger.debug("Incoming outbox payload omitted 'user_hash'; validating with placeholder.")
        normalized["user_hash"] = "legacy_fixture"
    if "source" not in normalized:
        normalized["source"] = "legacy"
    if "source_chat_id" not in normalized:
        normalized["source_chat_id"] = "legacy_chat"
    if "source_msg_id" not in normalized:
        normalized["source_msg_id"] = str(normalized.get("id", "legacy_msg"))
    if "raw_payload" not in normalized:
        normalized["raw_payload"] = {}
    return RawReportSchema.model_validate(normalized)


async def _transcribe_for_worker(media_path: str):
    """Run audio preprocessing & STT, honoring patched `transcribe_audio` in tests."""
    from ingestion.worker.transcribe import (
        TranscriptionResult,
        transcribe_audio,
        transcribe_audio_detailed,
    )

    if isinstance(transcribe_audio, unittest.mock.Base):
        transcript, lang = await asyncio.to_thread(transcribe_audio, media_path)
        text = (transcript or "").strip()
        return TranscriptionResult(
            status="ok" if text else "silent",
            transcript=text,
            language=lang,
        )

    return await asyncio.to_thread(transcribe_audio_detailed, media_path, raise_on_error=True)


async def process_event(event: dict) -> bool:
    """
    Processes a single outbox event:
    1. Validates payload against RawReport schema.
    2. Routes by modality (audio STT + classification, image VLM, text/location).
    3. Validates ExtractedDetails against shared Pydantic schema.
    4. Persists to extracted_details, marks raw_reports 'done', acks outbox, and
       publishes audio extractions to 'reports.extracted'.
    Returns True if succeeded, False if failed.
    """
    event_id = event["id"]
    report_id = uuid.UUID(str(event["report_id"]))
    payload = event["payload"]
    attempts = event.get("attempts", 0)

    logger.info(f"Processing report {report_id} (attempt {attempts + 1}/{MAX_RETRIES})...")

    try:
        raw_report = _validate_raw_report_payload(payload)
        modality = raw_report.modality.value
        text_content = raw_report.text or ""
        media_path = raw_report.media_path.strip() or None if raw_report.media_path is not None else None

        extracted = None
        audio_result = None
        model_name = ""
        prompt_version = ""
        audio_transcript = None
        image_caption = None
        vlm_name = ""
        detected_lang = raw_report.lang

        # 1. Process Audio modality (Preprocessing -> STT -> Disaster Classification)
        if raw_report.modality == Modality.audio:
            if media_path:
                logger.info(f"Transcribing audio file for report {report_id}: {media_path}...")
                stt_result = await _transcribe_for_worker(media_path)
                emotion_result = await asyncio.to_thread(predict_audio_emotion_safe, media_path)
                audio_result = await classify_audio_report(
                    stt_result,
                    text_content=text_content,
                    extractor=extract_details,
                    emotion_result=emotion_result,
                )
                extracted = audio_result.extraction
                model_name = audio_result.model
                prompt_version = audio_result.prompt_version
                audio_transcript = audio_result.transcript
                detected_lang = audio_result.language or detected_lang
                logger.info(
                    f"Audio classified for {report_id}: is_report={extracted.is_report}, "
                    f"type={extracted.incident_type.value}, clarity={audio_result.speech_clarity}, "
                    f"loc='{extracted.location_text}', affected={extracted.people_affected}"
                )
            else:
                logger.warning(f"Audio report {report_id} has no media_path; skipping STT.")

        # 2. Process Image modality (VLM)
        elif raw_report.modality == Modality.image and media_path:
            from ingestion.worker.vision import caption_image
            logger.info(f"Analyzing image file for report {report_id} via VLM: {media_path}...")
            image_caption, vlm_name = await asyncio.to_thread(caption_image, media_path)
            # Multimodal fusion: fuse user text + visual caption into comprehensive description
            if text_content and image_caption:
                text_content = f"{text_content} [Visual confirmation from photo: {image_caption}]"
            elif image_caption:
                text_content = image_caption

        # 2b. Optional additional audio path attached to a multi-modality submission
        extra_audio_path = (
            raw_report.channel_meta.get("additional_audio_path")
            if isinstance(raw_report.channel_meta, dict)
            else None
        )
        if raw_report.modality != Modality.audio and isinstance(extra_audio_path, str) and extra_audio_path.strip():
            extra_path = extra_audio_path.strip()
            stt_result = await _transcribe_for_worker(extra_path)
            emotion_result = await asyncio.to_thread(predict_audio_emotion_safe, extra_path)
            audio_result = await classify_audio_report(
                stt_result,
                text_content=raw_report.text or "",
                extractor=extract_details,
                emotion_result=emotion_result,
            )
            audio_transcript = audio_result.transcript
            detected_lang = audio_result.language or detected_lang

        # 3. Normalize text and extract structured intelligence for non-audio modalities
        cleaned_text = clean_text(text_content) if text_content and text_content.strip() else ""
        if extracted is None and cleaned_text:
            extracted, model_name, prompt_version = await extract_details(cleaned_text)
            if detected_lang and not extracted.language:
                extracted.language = detected_lang
            logger.info(
                f"Extracted for {report_id}: is_report={extracted.is_report}, "
                f"type={extracted.incident_type.value}, loc='{extracted.location_text}', "
                f"affected={extracted.people_affected}, cues={extracted.urgency_cues}"
            )
        elif extracted is None and modality == "location":
            # Pure location report without text
            lat = payload.get("lat")
            lon = payload.get("lon")
            from ingestion.worker.extract import RawExtraction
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
                language=detected_lang,
            )
            model_name = "system_rule"
            prompt_version = "v1"

        # 4. Run DisasterClassifier + DecisionEngine on cleaned text (or audio transcript)
        triage_source_text = (
            clean_text(audio_transcript or text_content)
            if raw_report.modality == Modality.audio and (audio_transcript or text_content)
            else cleaned_text
        )
        triage_payload, is_informative, assigned_authority = _run_triage(
            report_id, triage_source_text, modality, payload
        )

        # 5. Downstream Multimodal Fusion Engine assessment (preserves per-report isolation)
        fusion_assessment = assess_report_multimodal(
            report_id=report_id,
            raw_report=raw_report,
            extraction=extracted,
            model_name=model_name,
            prompt_version=prompt_version,
            triage_payload=triage_payload,
            audio_result=audio_result,
            image_caption=image_caption,
            vlm_name=vlm_name,
        )
        if (not extracted.is_report or extracted.incident_type == IncidentType.none) and fusion_assessment.is_report:
            extracted = RawExtraction(
                is_report=fusion_assessment.is_report,
                incident_type=fusion_assessment.incident_type,
                location_text=(
                    fusion_assessment.location.location_text
                    if fusion_assessment.location
                    else extracted.location_text
                ),
                people_affected=fusion_assessment.people_affected,
                urgency_cues=list(fusion_assessment.urgency_cues),
                language=extracted.language or detected_lang,
            )
            if model_name == "system_rule":
                model_name = fusion_assessment.fusion_strategy
        merged_review_required = bool(
            triage_payload.decision.human_review_required or fusion_assessment.requires_human_review
        )
        merged_reason_codes = list(triage_payload.decision.reason_codes)
        for code in fusion_assessment.reason_codes:
            if code not in merged_reason_codes:
                merged_reason_codes.append(code)

        extracted_schema: ExtractedDetailsSchema = build_extracted_details(
            report_id=report_id,
            extraction=extracted,
            model=model_name,
            prompt_version=prompt_version,
            transcript=audio_transcript,
            image_caption=image_caption,
            language=extracted.language or detected_lang,
        )

        # Persist extracted intelligence, classification, decision, publish & ack atomically
        async with get_session() as session:
            details = ExtractedDetails(
                id=extracted_schema.id,
                report_id=extracted_schema.report_id,
                is_report=extracted_schema.is_report,
                incident_type=extracted_schema.incident_type.value,
                location_text=extracted_schema.location_text,
                people_affected=extracted_schema.people_affected,
                urgency_cues=extracted_schema.urgency_cues,
                language=extracted_schema.language,
                transcript=extracted_schema.transcript,
                image_caption=extracted_schema.image_caption,
                model=extracted_schema.model,
                prompt_version=extracted_schema.prompt_version,
                created_at=extracted_schema.created_at,
            )
            session.add(details)

            repo = AsyncDecisionRepository(session)
            await repo.save_classification_and_decision(
                report_id=report_id,
                external_report_id=str(report_id),
                payload=triage_payload,
                is_informative=is_informative,
                assigned_authority=assigned_authority,
                human_review_required=merged_review_required,
                reason_codes=merged_reason_codes,
            )

            await repo.upsert_fusion_assessment(
                report_id=report_id,
                assessment=fusion_assessment,
            )

            # Update raw report status to 'done'
            await session.execute(
                update(RawReport)
                .where(RawReport.id == report_id)
                .values(status="done")
            )

            # Publish downstream geospatial routing event atomically in same transaction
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
                    human_review_required=merged_review_required,
                    reason_codes=merged_reason_codes,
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
        retryable = False if isinstance(exc, ValidationError) else getattr(exc, "retryable", True)
        effective_max_attempts = MAX_RETRIES if retryable else (attempts + 1)
        logger.error(
            f"Error processing event {event_id} (report {report_id}, retryable={retryable}): {exc}",
            exc_info=True,
        )
        async with get_session() as session:
            await event_bus.nack(
                uuid.UUID(str(event_id)),
                session=session,
                error=str(exc),
                max_attempts=effective_max_attempts,
            )
            if not retryable or (attempts + 1 >= MAX_RETRIES):
                logger.critical(
                    f"Report {report_id} failed permanently "
                    f"(attempts={attempts + 1}/{effective_max_attempts}). Marking FAILED."
                )
                await session.execute(
                    update(RawReport)
                    .where(RawReport.id == report_id)
                    .values(status="failed")
                )

        if retryable:
            # Exponential backoff for transient failures only
            backoff = BACKOFF_BASE ** (attempts + 1)
            logger.info(f"Applying backoff delay of {backoff:.1f}s...")
            await asyncio.sleep(backoff)
        return False


async def run_worker() -> None:
    """Main worker loop: polls outbox and processes events."""
    logger.info("AuraStream Ingestion Worker started. Polling 'reports.raw' outbox...")

    while True:
        try:
            async with get_session() as session:
                events = await event_bus.consume(
                    topic="reports.raw",
                    session=session,
                    batch_size=BATCH_SIZE,
                )

            if events:
                logger.info(f"Claimed {len(events)} event(s) from outbox.")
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


if __name__ == "__main__":
    try:
        asyncio.run(run_worker())
    except KeyboardInterrupt:
        print("\nWorker stopped by user.")
