"""
ingestion/worker/audio_classify.py — Audio disaster classification and structured extraction.

Reuses the existing Ollama structured extraction pipeline (`ingestion/worker/extract.py`)
and `shared.schemas` (`IncidentType`, `ExtractedDetails`) to turn STT transcripts and
supporting acoustic metadata into validated disaster intelligence.
"""
from __future__ import annotations

import inspect
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Optional

import httpx

from ingestion.worker.extract import (
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    RawExtraction,
    extract_details,
)
from ingestion.worker.transcribe import TranscriptionResult
from shared.schemas import ExtractedDetails, IncidentType

if TYPE_CHECKING:
    from ingestion.worker.audio_emotion import AudioEmotionResult

logger = logging.getLogger("aurastream.worker.audio_classify")

ExtractorFn = Callable[..., Awaitable[tuple[RawExtraction, str, str]]]

_NULL_STRINGS = {"", "null", "none", "unknown", "n/a", "na", "unspecified"}

AUDIO_SYSTEM_PROMPT = (
    SYSTEM_PROMPT
    + """

Additional rules for AUDIO transcripts and acoustic metadata:
8. Treat the speech transcript (and any accompanying user text/caption) as primary factual evidence.
9. Treat acoustic/clarity metadata (STT confidence, speech activity ratio, duration, or background sound context) strictly as supporting evidence—never infer a specific disaster from isolated sirens, shouting, or background noise alone without corroborating emergency details.
10. Set is_report=false and incident_type="none" for normal conversations, music or song lyrics, unrelated voice messages, jokes, unintelligible/garbled transcripts, or urgent-sounding recordings that contain no identifiable disaster, emergency, or hazard.
11. Never invent coordinates, addresses, victim counts, injuries, or severity levels. Preserve explicitly mentioned place names in location_text (or null) so downstream geospatial routing can geocode them."""
)


@dataclass(frozen=True)
class AudioClassificationResult:
    extraction: RawExtraction
    model: str
    prompt_version: str
    transcript: str | None
    language: str | None
    stt_confidence: float | None = None
    speech_clarity: str = "none"
    supporting_evidence: dict[str, Any] = field(default_factory=dict)
    emotion_result: Any | None = None


def assess_speech_clarity(transcription: TranscriptionResult) -> str:
    """Map STT status and confidence into a coarse clarity tier."""
    if transcription.status in {"silent", "empty", "insufficient_speech"} or not transcription.transcript.strip():
        return "none"
    conf = transcription.confidence
    if conf is None:
        return "unknown"
    if conf >= 0.75:
        return "high"
    if conf >= 0.45:
        return "moderate"
    return "low"


def _is_unintelligible_transcript(transcription: TranscriptionResult) -> bool:
    """Detect extremely low-confidence, mostly non-speech STT fragments."""
    text = transcription.transcript.strip()
    if not text:
        return True
    conf = transcription.confidence
    no_speech_probs = [
        s.no_speech_prob for s in transcription.segments if s.no_speech_prob is not None
    ]
    mean_no_speech = (sum(no_speech_probs) / len(no_speech_probs)) if no_speech_probs else 0.0
    if conf is not None and conf < 0.25 and mean_no_speech >= 0.85:
        return True
    return False


def _build_supporting_evidence(transcription: TranscriptionResult, clarity: str) -> dict[str, Any]:
    meta = transcription.audio_metadata
    evidence: dict[str, Any] = {
        "stt_status": transcription.status,
        "speech_clarity": clarity,
        "stt_confidence": transcription.confidence,
        "language_probability": transcription.language_probability,
        "segment_count": len(transcription.segments),
    }
    if meta is not None:
        evidence.update(
            {
                "detected_format": meta.detected_format,
                "duration_secs": meta.duration_secs,
                "rms_db": meta.rms_db,
                "active_frame_ratio": meta.active_frame_ratio,
                "is_silent": meta.is_silent,
                "normalized": meta.normalized,
            }
        )
    return evidence


def build_audio_extraction_input(
    transcription: TranscriptionResult,
    *,
    text_content: str = "",
) -> str:
    """
    Combine STT transcript, optional accompanying text/caption, and factual acoustic
    metadata into a clean prompt string for `extract_details`.
    """
    parts: list[str] = []
    transcript = transcription.transcript.strip()
    caption = text_content.strip()

    if caption and transcript:
        parts.append(f"Accompanying text: {caption}")
        parts.append(f"Audio transcript: {transcript}")
    elif transcript:
        parts.append(f"Audio transcript: {transcript}")
    elif caption:
        parts.append(f"Accompanying text: {caption}")

    clarity = assess_speech_clarity(transcription)
    meta = transcription.audio_metadata
    ctx_bits: list[str] = []
    if transcription.language:
        ctx_bits.append(f"stt_lang={transcription.language}")
    if clarity not in {"none", "unknown"}:
        ctx_bits.append(f"clarity={clarity}")
    if transcription.confidence is not None:
        ctx_bits.append(f"stt_conf={transcription.confidence:.2f}")
    if meta is not None:
        ctx_bits.append(f"duration={meta.duration_secs}s")
        ctx_bits.append(f"speech_activity={meta.active_frame_ratio:.2f}")
    if ctx_bits:
        parts.append(f"[Supporting acoustic context: {', '.join(ctx_bits)}]")

    return "\n".join(parts)


def validate_and_normalize_extraction(
    raw: RawExtraction | dict[str, Any],
    *,
    fallback_language: str | None = None,
) -> RawExtraction:
    """
    Validate untrusted LLM extraction against `RawExtraction` and enforce schema
    invariants without inventing missing facts.
    """
    validated = raw if isinstance(raw, RawExtraction) else RawExtraction.model_validate(raw)

    is_report = bool(validated.is_report)
    incident_type = IncidentType(validated.incident_type)

    # Enforce strict consistency between is_report and IncidentType.none
    if not is_report:
        incident_type = IncidentType.none
    elif incident_type == IncidentType.none:
        is_report = False

    loc: Optional[str] = validated.location_text
    if loc is not None:
        cleaned_loc = loc.strip()
        loc = None if cleaned_loc.lower() in _NULL_STRINGS else cleaned_loc

    people = validated.people_affected
    if people is not None and people < 0:
        people = None

    cues: list[str] = []
    if is_report:
        seen: set[str] = set()
        for cue in validated.urgency_cues:
            cleaned_cue = str(cue).strip()
            if not cleaned_cue:
                continue
            key = cleaned_cue.lower()
            if key not in seen:
                seen.add(key)
                cues.append(cleaned_cue)
            if len(cues) >= 6:
                break

    lang = validated.language.strip() if isinstance(validated.language, str) else None
    if lang and lang.lower() in _NULL_STRINGS:
        lang = None
    if not lang:
        lang = fallback_language

    return RawExtraction(
        is_report=is_report,
        incident_type=incident_type,
        location_text=loc,
        people_affected=people,
        urgency_cues=cues,
        language=lang,
    )


async def _call_extractor(
    extractor: ExtractorFn,
    prompt_text: str,
    *,
    model: str | None,
    client: httpx.AsyncClient | None,
) -> tuple[RawExtraction, str, str]:
    kwargs: dict[str, Any] = {}
    try:
        sig = inspect.signature(extractor)
        if "model" in sig.parameters and model is not None:
            kwargs["model"] = model
        if "client" in sig.parameters and client is not None:
            kwargs["client"] = client
        if "system_prompt" in sig.parameters:
            kwargs["system_prompt"] = AUDIO_SYSTEM_PROMPT
    except (TypeError, ValueError):
        pass
    return await extractor(prompt_text, **kwargs)


async def classify_audio_report(
    transcription: TranscriptionResult,
    *,
    text_content: str = "",
    model: str | None = None,
    client: httpx.AsyncClient | None = None,
    extractor: ExtractorFn | None = None,
    emotion_result: Any | None = None,
) -> AudioClassificationResult:
    """
    Classify an audio report into `IncidentType` and extract structured disaster fields.

    - Reuses `extract_details` (Ollama constrained JSON) when speech/text is available.
    - Safely classifies silent, empty, or unintelligible audio without speech/caption
      as non-disaster (`is_report=False`, `IncidentType.none`) without inventing details.
    - Preserves optional `emotion_result` strictly as auxiliary acoustic evidence.
    """
    clarity = assess_speech_clarity(transcription)
    evidence = _build_supporting_evidence(transcription, clarity)
    if emotion_result is not None and hasattr(emotion_result, "to_metadata_dict"):
        evidence["acoustic_emotion"] = emotion_result.to_metadata_dict()
    transcript_str = transcription.transcript.strip() or None
    caption_str = text_content.strip()

    # Non-disaster fast guard: silent, empty, or insufficient speech with no caption
    if (
        transcription.status in {"silent", "empty", "insufficient_speech"}
        or not transcript_str
    ) and not caption_str:
        evidence["guard_reason"] = transcription.error_code or transcription.status
        logger.info(
            f"Audio classified as non-report via guard (reason={evidence['guard_reason']})."
        )
        return AudioClassificationResult(
            extraction=RawExtraction(
                is_report=False,
                incident_type=IncidentType.none,
                location_text=None,
                people_affected=None,
                urgency_cues=[],
                language=transcription.language,
            ),
            model="audio_guard",
            prompt_version=PROMPT_VERSION,
            transcript=transcription.transcript if transcription.transcript != "" else None,
            language=transcription.language,
            stt_confidence=transcription.confidence,
            speech_clarity=clarity,
            supporting_evidence=evidence,
            emotion_result=emotion_result,
        )

    # Unintelligible STT fragment guard (extremely low confidence + high no_speech_prob)
    if _is_unintelligible_transcript(transcription) and not caption_str:
        evidence["guard_reason"] = "unintelligible_speech"
        logger.info(
            f"Audio classified as non-report due to unintelligible STT "
            f"(conf={transcription.confidence})."
        )
        return AudioClassificationResult(
            extraction=RawExtraction(
                is_report=False,
                incident_type=IncidentType.none,
                location_text=None,
                people_affected=None,
                urgency_cues=[],
                language=transcription.language,
            ),
            model="audio_guard",
            prompt_version=PROMPT_VERSION,
            transcript=transcript_str,
            language=transcription.language,
            stt_confidence=transcription.confidence,
            speech_clarity=clarity,
            supporting_evidence=evidence,
            emotion_result=emotion_result,
        )

    prompt_input = build_audio_extraction_input(transcription, text_content=caption_str)
    active_extractor = extractor or extract_details
    raw_extraction, model_name, prompt_version = await _call_extractor(
        active_extractor,
        prompt_input,
        model=model,
        client=client,
    )
    normalized = validate_and_normalize_extraction(
        raw_extraction,
        fallback_language=transcription.language,
    )

    return AudioClassificationResult(
        extraction=normalized,
        model=model_name,
        prompt_version=prompt_version,
        transcript=transcript_str,
        language=normalized.language or transcription.language,
        stt_confidence=transcription.confidence,
        speech_clarity=clarity,
        supporting_evidence=evidence,
        emotion_result=emotion_result,
    )


def build_extracted_details(
    *,
    report_id: uuid.UUID,
    extraction: RawExtraction,
    model: str,
    prompt_version: str,
    transcript: str | None = None,
    image_caption: str | None = None,
    language: str | None = None,
    created_at: datetime | None = None,
) -> ExtractedDetails:
    """Construct and validate a `shared.schemas.ExtractedDetails` Pydantic model."""
    return ExtractedDetails.model_validate(
        {
            "id": uuid.uuid4(),
            "report_id": report_id,
            "is_report": extraction.is_report,
            "incident_type": extraction.incident_type,
            "location_text": extraction.location_text,
            "people_affected": extraction.people_affected,
            "urgency_cues": extraction.urgency_cues,
            "language": language or extraction.language,
            "transcript": transcript,
            "image_caption": image_caption,
            "model": model,
            "prompt_version": prompt_version,
            "created_at": created_at or datetime.now(timezone.utc),
        }
    )
