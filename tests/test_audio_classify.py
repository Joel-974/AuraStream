"""
tests/test_audio_classify.py — Unit and integration tests for Audio Disaster Classification
and end-to-end worker routing (`RawReport(Modality.audio)` -> `reports.extracted`).
"""
from __future__ import annotations

import array
import math
import uuid
import wave
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import ValidationError

from ingestion.models import ClassificationResultRecord, DecisionRecord, ExtractedDetails as ExtractedDetailsORM
from ingestion.worker import main as worker_main
from ingestion.worker.audio_classify import (
    AudioClassificationResult,
    assess_speech_clarity,
    build_audio_extraction_input,
    build_extracted_details,
    classify_audio_report,
    validate_and_normalize_extraction,
)
from ingestion.worker.extract import RawExtraction
from ingestion.worker.transcribe import AudioMetadata, TranscriptSegment, TranscriptionResult
from shared.schemas import ExtractedDetails, IncidentType, Modality, ReportExtractedEvent


def _write_tone_wav(path: Path, *, duration_secs: float = 1.0, amplitude: float = 0.25) -> Path:
    sr = 16000
    n_frames = int(round(sr * duration_secs))
    samples = array.array(
        "h",
        (
            max(-32768, min(32767, int(round(amplitude * 32767.0 * math.sin(2.0 * math.pi * 440.0 * i / sr)))))
            for i in range(n_frames)
        ),
    )
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())
    return path


def _make_transcription(
    *,
    status: str = "ok",
    transcript: str = "",
    language: str | None = "en",
    confidence: float | None = 0.85,
    no_speech_prob: float = 0.05,
    duration_secs: float = 4.2,
) -> TranscriptionResult:
    meta = AudioMetadata(
        source_path="sample.wav",
        detected_format="wav",
        sample_rate=16000,
        channels=1,
        duration_secs=duration_secs,
        sample_count=int(16000 * duration_secs),
        rms_db=-18.0 if status == "ok" else -70.0,
        peak_amplitude=0.35 if status == "ok" else 0.0,
        active_frame_ratio=0.75 if status == "ok" else 0.0,
        is_silent=(status == "silent"),
        has_speech=(status == "ok"),
        normalized=False,
        gain_db=0.0,
    )
    segs = (
        [
            TranscriptSegment(
                start=0.0,
                end=duration_secs,
                text=transcript,
                avg_logprob=-0.2,
                no_speech_prob=no_speech_prob,
                confidence=confidence,
            )
        ]
        if transcript
        else []
    )
    return TranscriptionResult(
        status=status,
        transcript=transcript,
        language=language,
        language_probability=0.95,
        confidence=confidence,
        segments=segs,
        duration_secs=duration_secs,
        audio_metadata=meta,
        model="small",
        device="cpu",
        compute_type="float32",
    )


# ---------------------------------------------------------------------------
# 1. IncidentType coverage & prompt building
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize(
    "category",
    [
        IncidentType.flood,
        IncidentType.fire,
        IncidentType.landslide,
        IncidentType.accident,
        IncidentType.building_collapse,
        IncidentType.medical,
        IncidentType.other,
        IncidentType.none,
    ],
)
async def test_classify_supports_all_shared_incident_types(category: IncidentType):
    stt = _make_transcription(
        transcript="Emergency reported near Aluva bridge.",
        language="en",
        confidence=0.88,
    )
    is_rep = category != IncidentType.none
    mock_extractor = AsyncMock(
        return_value=(
            RawExtraction(
                is_report=is_rep,
                incident_type=category,
                location_text="Aluva bridge" if is_rep else None,
                people_affected=2 if is_rep else None,
                urgency_cues=["urgent"] if is_rep else [],
                language="en",
            ),
            "qwen2.5:3b",
            "v1",
        )
    )

    res = await classify_audio_report(stt, extractor=mock_extractor)
    assert isinstance(res, AudioClassificationResult)
    assert isinstance(res.extraction.incident_type, IncidentType)
    assert res.extraction.incident_type is category
    assert res.extraction.is_report is is_rep


def test_build_audio_extraction_input_includes_supporting_acoustic_context():
    stt = _make_transcription(
        transcript="Water entered ground floor near Aluva market, 4 trapped.",
        language="en",
        confidence=0.82,
    )
    prompt_text = build_audio_extraction_input(stt, text_content="Caller near river")
    assert "Accompanying text: Caller near river" in prompt_text
    assert "Audio transcript: Water entered ground floor near Aluva market, 4 trapped." in prompt_text
    assert "stt_lang=en" in prompt_text
    assert "clarity=high" in prompt_text
    assert "stt_conf=0.82" in prompt_text


# ---------------------------------------------------------------------------
# 2. Non-disaster handling (silence, empty, unintelligible, music, chitchat)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["silent", "empty", "insufficient_speech"])
async def test_non_disaster_guard_skips_llm_for_no_speech(status: str):
    stt = _make_transcription(status=status, transcript="", language=None, confidence=None)
    mock_extractor = AsyncMock()

    res = await classify_audio_report(stt, extractor=mock_extractor)
    mock_extractor.assert_not_awaited()
    assert res.extraction.is_report is False
    assert res.extraction.incident_type == IncidentType.none
    assert res.extraction.location_text is None
    assert res.extraction.people_affected is None
    assert res.extraction.urgency_cues == []
    assert res.model == "audio_guard"


@pytest.mark.asyncio
async def test_unintelligible_low_confidence_speech_classified_as_none():
    stt = _make_transcription(
        status="ok",
        transcript="uh mmm...",
        language="en",
        confidence=0.15,
        no_speech_prob=0.92,
    )
    mock_extractor = AsyncMock()

    res = await classify_audio_report(stt, extractor=mock_extractor)
    mock_extractor.assert_not_awaited()
    assert res.extraction.is_report is False
    assert res.extraction.incident_type == IncidentType.none
    assert res.supporting_evidence["guard_reason"] == "unintelligible_speech"
    assert assess_speech_clarity(stt) == "low"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "transcript",
    [
        "Hey, are we still meeting for coffee at 5 pm?",
        "Playing chorus lyrics on the radio tonight, turn up the music!",
        "Hurry up or we will miss the movie showtime!",
    ],
)
async def test_non_disaster_conversation_music_urgent_chatter_returns_none(transcript: str):
    stt = _make_transcription(transcript=transcript, language="en", confidence=0.91)
    mock_extractor = AsyncMock(
        return_value=(
            RawExtraction(
                is_report=False,
                incident_type=IncidentType.none,
                location_text=None,
                people_affected=None,
                urgency_cues=["hurry up"],  # Should be cleared when is_report=False
                language="en",
            ),
            "qwen2.5:3b",
            "v1",
        )
    )
    res = await classify_audio_report(stt, extractor=mock_extractor)
    assert res.extraction.is_report is False
    assert res.extraction.incident_type == IncidentType.none
    assert res.extraction.urgency_cues == []


# ---------------------------------------------------------------------------
# 3. Validation & ExtractedDetails mapping
# ---------------------------------------------------------------------------

def test_validate_and_normalize_extraction_enforces_invariants():
    # Inconsistent is_report=False with non-none type -> coerced to none
    fixed = validate_and_normalize_extraction(
        RawExtraction(
            is_report=False,
            incident_type=IncidentType.fire,
            location_text="  unknown ",
            people_affected=-3,
            urgency_cues=["smoke"],
            language=None,
        ),
        fallback_language="ml",
    )
    assert fixed.is_report is False
    assert fixed.incident_type == IncidentType.none
    assert fixed.location_text is None
    assert fixed.people_affected is None
    assert fixed.urgency_cues == []
    assert fixed.language == "ml"

    # Deduplicate and cap urgency_cues at 6
    capped = validate_and_normalize_extraction(
        RawExtraction(
            is_report=True,
            incident_type=IncidentType.flood,
            location_text="  Aluva Market  ",
            people_affected=4,
            urgency_cues=["trapped", "Trapped", "rising water", "help", "boat", "elderly", "urgent", "extra"],
            language="en",
        )
    )
    assert capped.location_text == "Aluva Market"
    assert len(capped.urgency_cues) == 6
    assert capped.urgency_cues[0] == "trapped"

    with pytest.raises(ValidationError):
        validate_and_normalize_extraction({"is_report": True, "incident_type": "tsunami_invented"})


def test_build_extracted_details_produces_valid_shared_schema():
    rid = uuid.uuid4()
    ext = RawExtraction(
        is_report=True,
        incident_type=IncidentType.landslide,
        location_text="Mundakkai, Wayanad",
        people_affected=5,
        urgency_cues=["buried", "road blocked"],
        language="ml",
    )
    schema = build_extracted_details(
        report_id=rid,
        extraction=ext,
        model="qwen2.5:3b",
        prompt_version="v1",
        transcript="Landslide near Mundakkai in Wayanad, 5 people trapped.",
    )
    assert isinstance(schema, ExtractedDetails)
    assert schema.report_id == rid
    assert schema.incident_type == IncidentType.landslide
    assert schema.location_text == "Mundakkai, Wayanad"
    assert schema.people_affected == 5
    assert schema.transcript is not None
    dumped = schema.model_dump(mode="json")
    assert dumped["incident_type"] == "landslide"
    assert dumped["report_id"] == str(rid)


# ---------------------------------------------------------------------------
# 4. End-to-end Worker Integration (`Modality.audio` -> `reports.extracted`)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_worker_audio_pipeline_end_to_end_publishes_reports_extracted(tmp_path: Path):
    wav_path = _write_tone_wav(tmp_path / "call_flood.wav", duration_secs=1.2, amplitude=0.3)
    report_id = uuid.uuid4()
    event_id = uuid.uuid4()

    fake_session = MagicMock()
    fake_session.execute = AsyncMock()
    fake_session.flush = AsyncMock()
    fake_session.add = MagicMock()

    @asynccontextmanager
    async def fake_get_session():
        yield fake_session

    fake_bus = MagicMock()
    fake_bus.ack = AsyncMock()
    fake_bus.publish = AsyncMock()
    fake_bus.nack = AsyncMock()

    fake_whisper_segments = [
        SimpleNamespace(
            start=0.0,
            end=1.1,
            text="Flash flood near Aluva market, 4 people trapped on terrace.",
            avg_logprob=-0.18,
            no_speech_prob=0.01,
        )
    ]
    fake_whisper_info = SimpleNamespace(language="en", language_probability=0.98)
    fake_whisper_model = MagicMock()
    fake_whisper_model.transcribe.return_value = (iter(fake_whisper_segments), fake_whisper_info)

    fake_extraction = RawExtraction(
        is_report=True,
        incident_type=IncidentType.flood,
        location_text="Aluva market",
        people_affected=4,
        urgency_cues=["flash flood", "trapped"],
        language="en",
    )

    event = {
        "id": event_id,
        "report_id": report_id,
        "topic": "reports.raw",
        "attempts": 0,
        "payload": {
            "id": str(report_id),
            "source": "call",
            "source_chat_id": "caller_hash_123",
            "source_msg_id": "call_01",
            "user_hash": "u_hash_abc",
            "modality": "audio",
            "media_path": str(wav_path),
            "text": None,
            "raw_payload": {"call_id": "call_01"},
        },
    }

    with (
        patch("ingestion.worker.transcribe.get_whisper_model", return_value=fake_whisper_model),
        patch.object(worker_main, "extract_details", AsyncMock(return_value=(fake_extraction, "qwen2.5:3b", "v1"))),
        patch.object(worker_main, "get_session", fake_get_session),
        patch.object(worker_main, "event_bus", fake_bus),
    ):
        ok = await worker_main.process_event(event)

    assert ok is True
    added_objects = [c.args[0] for c in fake_session.add.call_args_list]
    orm_details = next(o for o in added_objects if isinstance(o, ExtractedDetailsORM))
    assert any(isinstance(o, ClassificationResultRecord) for o in added_objects)
    assert any(isinstance(o, DecisionRecord) for o in added_objects)
    assert orm_details.report_id == report_id
    assert orm_details.incident_type == "flood"
    assert orm_details.location_text == "Aluva market"
    assert orm_details.people_affected == 4
    assert orm_details.transcript == "Flash flood near Aluva market, 4 people trapped on terrace."

    fake_bus.ack.assert_awaited_once_with(event_id, session=fake_session)
    fake_bus.publish.assert_awaited_once()
    pub_kwargs = fake_bus.publish.await_args.kwargs
    assert pub_kwargs["topic"] == "reports.extracted"
    assert pub_kwargs["report_id"] == report_id
    published_payload = pub_kwargs["payload"]
    # Validate published payload round-trips cleanly through integrated ReportExtractedEvent
    roundtripped = ReportExtractedEvent.model_validate(published_payload)
    assert roundtripped.incident_type == IncidentType.flood
    assert roundtripped.location_text == "Aluva market"
    assert roundtripped.people_affected == 4
    assert roundtripped.transcript == "Flash flood near Aluva market, 4 people trapped on terrace."


@pytest.mark.asyncio
async def test_worker_respects_patched_transcribe_audio_compatibility(tmp_path: Path):
    """Preserve compatibility with tests patching `ingestion.worker.transcribe.transcribe_audio`."""
    report_id = uuid.uuid4()
    event_id = uuid.uuid4()
    fake_audio = str(tmp_path / "rec.wav")

    fake_session = MagicMock()
    fake_session.execute = AsyncMock()
    fake_session.flush = AsyncMock()
    fake_session.add = MagicMock()

    @asynccontextmanager
    async def fake_get_session():
        yield fake_session

    fake_bus = MagicMock()
    fake_bus.ack = AsyncMock()
    fake_bus.publish = AsyncMock()

    mock_extraction = RawExtraction(
        is_report=True,
        incident_type=IncidentType.flood,
        location_text="Aluva",
        people_affected=3,
        urgency_cues=["trapped"],
        language="en",
    )

    event = {
        "id": event_id,
        "report_id": report_id,
        "topic": "reports.raw",
        "attempts": 0,
        "payload": {
            "id": str(report_id),
            "source": "call",
            "source_chat_id": "chat_1",
            "source_msg_id": "msg_1",
            "user_hash": "hash_1",
            "modality": "audio",
            "media_path": fake_audio,
            "raw_payload": {"call_id": "msg_1"},
        },
    }

    with (
        patch("ingestion.worker.transcribe.transcribe_audio", return_value=("Water rising in Aluva, 3 trapped", "en")) as mock_stt,
        patch.object(worker_main, "extract_details", AsyncMock(return_value=(mock_extraction, "mock-llm", "v1"))),
        patch.object(worker_main, "get_session", fake_get_session),
        patch.object(worker_main, "event_bus", fake_bus),
    ):
        ok = await worker_main.process_event(event)

    assert ok is True
    mock_stt.assert_called_once_with(fake_audio)
    fake_bus.publish.assert_awaited_once()
    assert fake_bus.publish.await_args.kwargs["topic"] == "reports.extracted"


@pytest.mark.asyncio
async def test_worker_text_modality_unaffected_and_invalid_raw_report_fails_fast():
    report_id = uuid.uuid4()
    event_id = uuid.uuid4()

    fake_session = MagicMock()
    fake_session.execute = AsyncMock()
    fake_session.flush = AsyncMock()
    fake_session.add = MagicMock()

    @asynccontextmanager
    async def fake_get_session():
        yield fake_session

    fake_bus = MagicMock()
    fake_bus.ack = AsyncMock()
    fake_bus.publish = AsyncMock()
    fake_bus.nack = AsyncMock()

    # 1. Text disaster modality publishes exactly ONE ReportExtractedEvent (no duplicate outbox row)
    text_event = {
        "id": event_id,
        "report_id": report_id,
        "topic": "reports.raw",
        "attempts": 0,
        "payload": {
            "id": str(report_id),
            "source": "telegram",
            "source_chat_id": "chat_txt",
            "source_msg_id": "msg_txt",
            "modality": "text",
            "text": "Fire in Kalamassery warehouse",
            "raw_payload": {"text": "Fire in Kalamassery warehouse"},
        },
    }
    mock_ext = RawExtraction(
        is_report=True,
        incident_type=IncidentType.fire,
        location_text="Kalamassery",
        people_affected=None,
        urgency_cues=["fire"],
        language="en",
    )
    with (
        patch.object(worker_main, "extract_details", AsyncMock(return_value=(mock_ext, "qwen2.5:3b", "v1"))),
        patch.object(worker_main, "get_session", fake_get_session),
        patch.object(worker_main, "event_bus", fake_bus),
    ):
        ok = await worker_main.process_event(text_event)

    assert ok is True
    fake_bus.ack.assert_awaited_once()
    fake_bus.publish.assert_awaited_once()
    pub_kwargs = fake_bus.publish.await_args.kwargs
    assert pub_kwargs["topic"] == "reports.extracted"
    assert ReportExtractedEvent.model_validate(pub_kwargs["payload"]).incident_type == IncidentType.fire

    # 1b. Non-report text does NOT publish to reports.extracted
    fake_bus.ack.reset_mock()
    fake_bus.publish.reset_mock()
    non_report_event = {
        "id": uuid.uuid4(),
        "report_id": uuid.uuid4(),
        "topic": "reports.raw",
        "attempts": 0,
        "payload": {
            "id": str(uuid.uuid4()),
            "source": "telegram",
            "source_chat_id": "chat_txt",
            "source_msg_id": "msg_chatter",
            "modality": "text",
            "text": "Heading to cafe for lunch",
            "raw_payload": {"text": "Heading to cafe for lunch"},
        },
    }
    non_report_ext = RawExtraction(
        is_report=False,
        incident_type=IncidentType.none,
        location_text=None,
        people_affected=None,
        urgency_cues=[],
        language="en",
    )
    with (
        patch.object(worker_main, "extract_details", AsyncMock(return_value=(non_report_ext, "qwen2.5:3b", "v1"))),
        patch.object(worker_main, "get_session", fake_get_session),
        patch.object(worker_main, "event_bus", fake_bus),
    ):
        ok_non_rep = await worker_main.process_event(non_report_event)

    assert ok_non_rep is True
    fake_bus.ack.assert_awaited_once()
    fake_bus.publish.assert_not_awaited()

    # 2. Invalid RawReport modality fails fast without backoff sleep
    bad_event = {
        "id": uuid.uuid4(),
        "report_id": uuid.uuid4(),
        "topic": "reports.raw",
        "attempts": 0,
        "payload": {
            "source": "call",
            "source_chat_id": "c",
            "source_msg_id": "m",
            "user_hash": "u",
            "modality": "video_unsupported",
            "raw_payload": {},
        },
    }
    with (
        patch.object(worker_main, "get_session", fake_get_session),
        patch.object(worker_main, "event_bus", fake_bus),
        patch.object(worker_main.asyncio, "sleep", new_callable=AsyncMock) as mock_sleep,
    ):
        ok_bad = await worker_main.process_event(bad_event)

    assert ok_bad is False
    fake_bus.nack.assert_awaited_once()
    assert fake_bus.nack.await_args.kwargs["max_attempts"] == 1
    mock_sleep.assert_not_awaited()



# ---------------------------------------------------------------------------
# 5. Additional classification edge cases (Part 2)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_classification_ambiguous_missing_location_missing_people_and_contradictory():
    # Ambiguous description with missing location and missing people count
    stt_ambig = _make_transcription(
        transcript="Something bad happened outside, loud crash, please send help quickly!",
        language="en",
        confidence=0.81,
    )
    mock_ext_ambig = AsyncMock(
        return_value=(
            RawExtraction(
                is_report=True,
                incident_type=IncidentType.other,
                location_text=None,
                people_affected=None,
                urgency_cues=["loud crash", "send help"],
                language="en",
            ),
            "qwen2.5:3b",
            "v1",
        )
    )
    res_ambig = await classify_audio_report(stt_ambig, extractor=mock_ext_ambig)
    assert res_ambig.extraction.is_report is True
    assert res_ambig.extraction.incident_type == IncidentType.other
    assert res_ambig.extraction.location_text is None
    assert res_ambig.extraction.people_affected is None
    assert res_ambig.extraction.urgency_cues == ["loud crash", "send help"]

    # Contradictory LLM output: is_report=True with incident_type='none' -> coerced to non-report
    stt_contra = _make_transcription(
        transcript="Heard a siren pass by on the main road, nothing else visible.",
        language="en",
        confidence=0.79,
    )
    mock_ext_contra = AsyncMock(
        return_value=(
            RawExtraction(
                is_report=True,
                incident_type=IncidentType.none,
                location_text=None,
                people_affected=None,
                urgency_cues=["siren"],
                language="en",
            ),
            "qwen2.5:3b",
            "v1",
        )
    )
    res_contra = await classify_audio_report(stt_contra, extractor=mock_ext_contra)
    assert res_contra.extraction.is_report is False
    assert res_contra.extraction.incident_type == IncidentType.none
    assert res_contra.extraction.urgency_cues == []


# ---------------------------------------------------------------------------
# 6. Shared Pydantic v2 Schema Validation & Round-trip Tests (Part 3)
# ---------------------------------------------------------------------------

def test_shared_raw_report_audio_validation_and_roundtrip():
    from shared.schemas import RawReport, ReportStatus

    rid = uuid.uuid4()
    report = RawReport(
        id=rid,
        source="call",
        source_chat_id="caller_12",
        source_msg_id="call_msg_99",
        user_hash="abc123hash",
        modality=Modality.audio,
        text=None,
        media_path="/tmp/call_99.wav",
        lat=None,
        lon=None,
        lang=None,
        channel_meta={"duration_secs": 12.5, "upload_mode": "direct_upload"},
        raw_payload={"call_id": "call_msg_99"},
    )
    assert report.modality == Modality.audio
    assert report.status == ReportStatus.received
    assert report.text is None

    # Round-trip JSON serialization & deserialization
    json_str = report.model_dump_json()
    restored = RawReport.model_validate_json(json_str)
    assert restored.id == rid
    assert restored.modality == Modality.audio
    assert restored.channel_meta == {"duration_secs": 12.5, "upload_mode": "direct_upload"}

    # Reject invalid modality
    with pytest.raises(ValidationError):
        RawReport(
            source="call",
            source_chat_id="c1",
            source_msg_id="m1",
            user_hash="u1",
            modality="video",  # type: ignore[arg-type]
            raw_payload={},
        )

    # Reject missing required fields
    with pytest.raises(ValidationError):
        RawReport.model_validate({"modality": "audio"})

    # Reject incompatible field types
    with pytest.raises(ValidationError):
        RawReport(
            source="call",
            source_chat_id="c1",
            source_msg_id="m1",
            user_hash="u1",
            modality=Modality.audio,
            media_path=12345,  # type: ignore[arg-type]
            raw_payload={},
        )


def test_shared_extracted_details_validation_and_roundtrip():
    rid = uuid.uuid4()
    details = ExtractedDetails(
        report_id=rid,
        is_report=True,
        incident_type=IncidentType.medical,
        location_text=None,
        people_affected=None,
        urgency_cues=["bleeding", "ambulance needed"],
        language="en",
        transcript="Passenger bleeding, need ambulance immediately.",
        image_caption=None,
        model="qwen2.5:3b",
        prompt_version="v1",
    )
    dumped = details.model_dump(mode="json")
    assert dumped["incident_type"] == "medical"
    assert dumped["location_text"] is None
    assert dumped["people_affected"] is None

    roundtripped = ExtractedDetails.model_validate_json(details.model_dump_json())
    assert roundtripped.report_id == rid
    assert roundtripped.incident_type == IncidentType.medical
    assert roundtripped.urgency_cues == ["bleeding", "ambulance needed"]

    # Reject invalid IncidentType
    with pytest.raises(ValidationError):
        ExtractedDetails(report_id=rid, is_report=True, incident_type="cyclone")  # type: ignore[arg-type]

    # Reject missing required fields (report_id, is_report)
    with pytest.raises(ValidationError):
        ExtractedDetails.model_validate({"incident_type": "flood"})

    # Reject incompatible types
    with pytest.raises(ValidationError):
        ExtractedDetails.model_validate(
            {
                "report_id": "not-a-uuid",
                "is_report": True,
                "incident_type": "flood",
            }
        )
    with pytest.raises(ValidationError):
        ExtractedDetails.model_validate(
            {
                "report_id": str(rid),
                "is_report": True,
                "people_affected": "four people",
                "urgency_cues": "trapped",
            }
        )


# ---------------------------------------------------------------------------
# 7. Failed STT never fabricates ExtractedDetails or publishes reports.extracted
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_worker_failed_transcription_does_not_fabricate_extraction_or_publish(tmp_path: Path):
    from ingestion.worker.transcribe import TranscriptionTimeoutError

    wav_path = _write_tone_wav(tmp_path / "timeout_call.wav", duration_secs=1.0)
    report_id = uuid.uuid4()
    event_id = uuid.uuid4()

    fake_session = MagicMock()
    fake_session.execute = AsyncMock()
    fake_session.add = MagicMock()

    @asynccontextmanager
    async def fake_get_session():
        yield fake_session

    fake_bus = MagicMock()
    fake_bus.ack = AsyncMock()
    fake_bus.publish = AsyncMock()
    fake_bus.nack = AsyncMock()

    mock_extract = AsyncMock()
    event = {
        "id": event_id,
        "report_id": report_id,
        "topic": "reports.raw",
        "attempts": 0,
        "payload": {
            "id": str(report_id),
            "source": "call",
            "source_chat_id": "caller_9",
            "source_msg_id": "call_timeout_1",
            "user_hash": "hash_9",
            "modality": "audio",
            "media_path": str(wav_path),
            "raw_payload": {"call_id": "call_timeout_1"},
        },
    }

    with (
        patch("ingestion.worker.transcribe.transcribe_audio_detailed", side_effect=TranscriptionTimeoutError("timed out")),
        patch.object(worker_main, "extract_details", mock_extract),
        patch.object(worker_main, "get_session", fake_get_session),
        patch.object(worker_main, "event_bus", fake_bus),
        patch.object(worker_main.asyncio, "sleep", new_callable=AsyncMock) as mock_sleep,
    ):
        ok = await worker_main.process_event(event)

    assert ok is False
    mock_extract.assert_not_awaited()
    fake_session.add.assert_not_called()
    fake_bus.ack.assert_not_awaited()
    fake_bus.publish.assert_not_awaited()
    fake_bus.nack.assert_awaited_once()
    assert fake_bus.nack.await_args.kwargs["max_attempts"] == worker_main.MAX_RETRIES
    mock_sleep.assert_awaited_once()
