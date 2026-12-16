"""
tests/test_multimodal_fusion.py — Comprehensive tests for Four-Modality Fusion (Text, Image, Audio, Video).

Covers all required scenarios A–S, video temporal aggregation & duplicate frame suppression,
category normalization, uncalibrated confidence preservation, cross-report isolation,
evaluation harness (15 configurations + empirical BLOCKED check), and downstream worker integration.
"""
from __future__ import annotations

import os
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import ValidationError

os.environ["TESTING"] = "1"
os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://aura:aura_secret@localhost:5432/aurastream")

from fusion import (
    CrossReportFusionError,
    FusionStatus,
    InvalidCategoryError,
    InvalidModalityInputError,
    LocationPrediction,
    ModalityName,
    ModalityPrediction,
    ModalityStatus,
    MultimodalFusionEngine,
    UnifiedIncidentAssessment,
    VideoFramePrediction,
    VideoPredictionInput,
    aggregate_video_frames,
    build_extracted_details_from_assessment,
    from_audio_classification,
    from_extracted_details_rows,
    from_image_extraction,
    from_text_extraction,
    normalize_incident_category,
)
from fusion.evaluate import (
    ALL_15_MODALITY_SUBSETS,
    build_synthetic_benchmark_samples,
    check_empirical_multimodal_dataset,
    evaluate_all_15_configurations,
)
from ingestion.worker import main as worker_main
from ingestion.worker.audio_classify import AudioClassificationResult
from ingestion.worker.extract import RawExtraction
from shared.schemas import ExtractedDetails, IncidentType, ReportExtractedEvent


def _pred(
    report_id: str,
    modality: ModalityName,
    incident_type: IncidentType,
    *,
    is_report: bool | None = None,
    location_text: str | None = "Aluva",
    lat: float | None = None,
    lon: float | None = None,
    people: int | None = None,
    cues: list[str] | None = None,
    evidence: str | None = None,
    confidence: float | None = None,
    status: ModalityStatus = ModalityStatus.available,
) -> ModalityPrediction:
    rep = (incident_type != IncidentType.none) if is_report is None else is_report
    loc = (
        LocationPrediction(location_text=location_text, lat=lat, lon=lon)
        if (location_text is not None or lat is not None or lon is not None)
        else None
    )
    return ModalityPrediction(
        report_id=report_id,
        modality=modality,
        source_id=f"src_{modality.value}",
        status=status,
        is_report=rep,
        incident_type=incident_type,
        confidence=confidence,
        location=loc,
        people_affected=people,
        urgency_cues=cues if cues is not None else ([incident_type.value] if rep else []),
        evidence_text=evidence if evidence is not None else (f"{modality.value} evidence for {incident_type.value}" if rep else None),
    )


def _video(
    report_id: str,
    incident_type: IncidentType,
    *,
    video_id: str = "vid_1",
    location_text: str | None = "Aluva",
    lat: float | None = None,
    lon: float | None = None,
    people: int | None = None,
    n_frames: int = 3,
    evidence: str | None = None,
) -> VideoPredictionInput:
    rep = incident_type != IncidentType.none
    loc = (
        LocationPrediction(location_text=location_text, lat=lat, lon=lon)
        if (location_text is not None or lat is not None or lon is not None)
        else None
    )
    frames = [
        VideoFramePrediction(
            frame_index=i,
            timestamp_secs=float(i) * 0.5,
            status="ok",
            is_report=rep,
            incident_type=incident_type.value,
            visual_evidence=evidence or (f"Frame shows {incident_type.value}" if rep else "Normal street"),
            perceptual_hash=f"phash_{incident_type.value}",
            people_affected=people if rep else None,
            urgency_cues=[incident_type.value] if rep else [],
        )
        for i in range(n_frames)
    ]
    return VideoPredictionInput(
        report_id=report_id,
        video_id=video_id,
        location=loc,
        model="mock_video_v0",
        frames=frames,
    )


# ---------------------------------------------------------------------------
# Scenarios A–E: Four-modality agreement and single-modality dissent
# ---------------------------------------------------------------------------

def test_scenario_a_all_four_modalities_agree():
    engine = MultimodalFusionEngine()
    rid = "rep-A"
    res = engine.fuse(
        rid,
        [
            _pred(rid, ModalityName.text, IncidentType.flood, people=4, cues=["trapped", "rising water"]),
            _pred(rid, ModalityName.image, IncidentType.flood, evidence="Cars submerged in floodwater"),
            _pred(rid, ModalityName.audio, IncidentType.flood, people=5, cues=["send boat"]),
            _video(rid, IncidentType.flood, people=3),
        ],
    )
    assert isinstance(res, UnifiedIncidentAssessment)
    assert res.report_id == rid
    assert res.is_report is True
    assert res.incident_type == IncidentType.flood
    assert res.fusion_status == FusionStatus.unanimous_agreement
    assert res.conflict_detected is False
    assert res.calibrated_confidence is None  # Never fabricated
    assert res.modality_agreement_ratio == 1.0
    assert set(res.available_modalities) == {ModalityName.text, ModalityName.image, ModalityName.audio, ModalityName.video}
    assert res.missing_modalities == []
    assert res.people_affected == 5  # Max, not sum
    assert "trapped" in res.urgency_cues and "send boat" in res.urgency_cues


@pytest.mark.parametrize(
    "dissenting_mod",
    [
        ModalityName.video,  # Scenario B
        ModalityName.audio,  # Scenario C
        ModalityName.image,  # Scenario D
        ModalityName.text,   # Scenario E
    ],
)
def test_scenarios_b_to_e_three_agree_one_disagrees(dissenting_mod: ModalityName):
    engine = MultimodalFusionEngine()
    rid = f"rep-dissent-{dissenting_mod.value}"
    inputs = []
    for mod in (ModalityName.text, ModalityName.image, ModalityName.audio):
        cat = IncidentType.fire if mod == dissenting_mod else IncidentType.landslide
        inputs.append(_pred(rid, mod, cat))
    vid_cat = IncidentType.fire if dissenting_mod == ModalityName.video else IncidentType.landslide
    inputs.append(_video(rid, vid_cat))

    res = engine.fuse(rid, inputs)
    assert res.is_report is True
    assert res.incident_type == IncidentType.landslide
    assert res.fusion_status == FusionStatus.majority_agreement
    assert res.conflict_detected is True
    assert res.requires_human_review is True
    assert res.dissenting_modalities == [dissenting_mod]
    assert res.modality_agreement_ratio == 0.75
    assert len(res.category_conflicts) == 1
    assert res.category_conflicts[0].conflict_type == "category_disagreement"
    assert res.modality_evidence[dissenting_mod.value].incident_type == IncidentType.fire


# ---------------------------------------------------------------------------
# Scenarios F–K: Pairwise combinations
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "mod1,mod2",
    [
        (ModalityName.text, ModalityName.image),   # F
        (ModalityName.text, ModalityName.audio),   # G
        (ModalityName.text, ModalityName.video),   # H
        (ModalityName.image, ModalityName.audio),  # I
        (ModalityName.image, ModalityName.video),  # J
        (ModalityName.audio, ModalityName.video),  # K
    ],
)
def test_scenarios_f_to_k_pairwise_fusion(mod1: ModalityName, mod2: ModalityName):
    engine = MultimodalFusionEngine()
    rid = f"rep-pair-{mod1.value}-{mod2.value}"
    items = []
    for mod in (mod1, mod2):
        if mod == ModalityName.video:
            items.append(_video(rid, IncidentType.building_collapse))
        else:
            items.append(_pred(rid, mod, IncidentType.building_collapse))

    res = engine.fuse(rid, items)
    assert res.is_report is True
    assert res.incident_type == IncidentType.building_collapse
    assert res.fusion_status == FusionStatus.unanimous_agreement
    assert set(res.available_modalities) == {mod1, mod2}
    assert len(res.missing_modalities) == 2
    assert res.conflict_detected is False


# ---------------------------------------------------------------------------
# Scenarios L & M: Single modality / three modalities missing
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "only_mod",
    [ModalityName.text, ModalityName.image, ModalityName.audio, ModalityName.video],
)
def test_scenarios_l_and_m_single_modality_three_missing(only_mod: ModalityName):
    engine = MultimodalFusionEngine()
    rid = f"rep-only-{only_mod.value}"
    payload = _video(rid, IncidentType.accident) if only_mod == ModalityName.video else _pred(rid, only_mod, IncidentType.accident)

    res = engine.fuse(rid, [payload])
    assert res.is_report is True
    assert res.incident_type == IncidentType.accident
    assert res.fusion_status == FusionStatus.single_modality
    assert res.available_modalities == [only_mod]
    assert len(res.missing_modalities) == 3
    # Missing modalities must NOT create a conflict or count as negative `none` evidence
    assert res.conflict_detected is False
    assert res.dissenting_modalities == []
    assert res.requires_human_review is True
    assert "SINGLE_MODALITY_ONLY" in res.reason_codes


# ---------------------------------------------------------------------------
# Scenario N: All modalities missing
# ---------------------------------------------------------------------------

def test_scenario_n_all_modalities_missing():
    engine = MultimodalFusionEngine()
    res = engine.fuse("rep-empty", [])
    assert res.is_report is False
    assert res.incident_type == IncidentType.none
    assert res.fusion_status == FusionStatus.insufficient_evidence
    assert res.available_modalities == []
    assert set(res.missing_modalities) == {ModalityName.text, ModalityName.image, ModalityName.audio, ModalityName.video}
    assert res.requires_human_review is True
    assert "ALL_MODALITIES_MISSING" in res.reason_codes


# ---------------------------------------------------------------------------
# Scenario O: Invalid or incomplete modality outputs
# ---------------------------------------------------------------------------

def test_scenario_o_invalid_and_incomplete_modality_outputs():
    engine = MultimodalFusionEngine()
    rid = "rep-invalid"

    # 1. Invalid category quarantined while valid modality still succeeds
    res = engine.fuse(
        rid,
        [
            {"report_id": rid, "modality": "text", "is_report": True, "incident_type": "cyclone"},  # invalid
            {"report_id": rid, "modality": "image", "is_report": True, "incident_type": "flood", "evidence_text": "Flooded road"},
            {"report_id": rid, "modality": "audio", "is_report": True, "incident_type": "flood", "confidence": float("nan")},  # invalid NaN
        ],
    )
    assert res.is_report is True
    assert res.incident_type == IncidentType.flood
    assert ModalityName.text in res.invalid_modalities
    assert ModalityName.audio in res.invalid_modalities
    assert res.available_modalities == [ModalityName.image]
    assert len(res.validation_warnings) == 2

    # 2. All inputs invalid -> never invents an incident category
    res_all_bad = engine.fuse(
        rid,
        [
            {"report_id": rid, "modality": "text", "is_report": True, "incident_type": "meteor_strike"},
        ],
    )
    assert res_all_bad.is_report is False
    assert res_all_bad.incident_type == IncidentType.none
    assert res_all_bad.fusion_status == FusionStatus.insufficient_evidence


# ---------------------------------------------------------------------------
# Scenario P: Conflicting location information
# ---------------------------------------------------------------------------

def test_scenario_p_conflicting_locations():
    engine = MultimodalFusionEngine()
    rid = "rep-loc-conflict"

    # Aluva (10.1004, 76.3570) vs Wayanad (11.6854, 76.1320) -> ~177 km apart
    res = engine.fuse(
        rid,
        [
            _pred(rid, ModalityName.text, IncidentType.landslide, location_text="Aluva", lat=10.1004, lon=76.3570),
            _pred(rid, ModalityName.image, IncidentType.landslide, location_text="Mundakkai, Wayanad", lat=11.6854, lon=76.1320),
        ],
    )
    assert res.incident_type == IncidentType.landslide
    assert res.location_conflict is True
    assert res.conflict_detected is True
    assert res.requires_human_review is True
    assert res.location is None  # Irreconcilable 2-way location split -> do not guess
    assert len(res.location_conflicts) == 2  # coordinate_mismatch + location_text_mismatch
    assert set(res.reported_locations.keys()) == {"text", "image"}
    assert "LOCATION_CONFLICT" in res.reason_codes


# ---------------------------------------------------------------------------
# Scenario Q: Insufficient evidence to establish a genuine incident
# ---------------------------------------------------------------------------

def test_scenario_q_insufficient_evidence():
    engine = MultimodalFusionEngine()
    rid = "rep-no-incident"

    # Silent audio + non-disaster text + degenerate empty 'other' + unreadable video frames
    res = engine.fuse(
        rid,
        [
            _pred(rid, ModalityName.text, IncidentType.none, is_report=False, evidence="Heading to cafe for lunch"),
            _pred(rid, ModalityName.audio, IncidentType.none, is_report=False, status=ModalityStatus.insufficient_evidence),
            ModalityPrediction(
                report_id=rid,
                modality=ModalityName.image,
                is_report=True,
                incident_type=IncidentType.other,  # Empty evidence -> downgraded
                evidence_text=None,
            ),
            VideoPredictionInput(
                report_id=rid,
                video_id="vid_bad",
                frames=[
                    VideoFramePrediction(frame_index=0, timestamp_secs=0.0, status="unreadable"),
                    VideoFramePrediction(frame_index=1, timestamp_secs=0.5, status="corrupted"),
                ],
            ),
        ],
    )
    assert res.is_report is False
    assert res.incident_type == IncidentType.none
    assert res.fusion_status == FusionStatus.insufficient_evidence


# ---------------------------------------------------------------------------
# Scenario R: Repeated video frames containing the same visual event
# ---------------------------------------------------------------------------

def test_scenario_r_repeated_video_frames_deduplication():
    rid = "rep-video-dup"
    # 10 repeated frames of the SAME flood scene + 2 distinct segments of landslide
    frames = [
        VideoFramePrediction(
            frame_index=i,
            timestamp_secs=i * 0.25,
            status="ok",
            is_report=True,
            incident_type="flood",
            visual_evidence="Water entering ground floor near Aluva market",
            perceptual_hash="same_flood_scene_hash",
            people_affected=4,
            urgency_cues=["trapped"],
        )
        for i in range(10)
    ]
    # Add one missing frame that must NOT invent an event
    frames.append(VideoFramePrediction(frame_index=10, timestamp_secs=2.75, status="missing"))

    video_input = VideoPredictionInput(
        report_id=rid,
        video_id="vid_dup_test",
        fps=4.0,
        duration_secs=3.0,
        frames=frames,
    )
    agg = aggregate_video_frames(video_input)
    assert agg.total_frames == 11
    assert agg.valid_frames == 10
    assert agg.unreadable_frames == 1
    assert agg.unreadable_frame_indices == [10]
    assert agg.distinct_segment_count == 1  # All 10 repeated frames collapsed to 1 segment!
    assert agg.duplicate_frames_suppressed == 9
    assert agg.people_affected == 4  # MAX (4), NEVER 4 * 10 = 40!
    assert agg.incident_type == IncidentType.flood
    assert len(agg.frame_predictions_preserved) == 11

    # Also verify that 10 repeated frames in Video only get 1 video vote in fusion (cannot outvote 2 other modalities)
    engine = MultimodalFusionEngine()
    res = engine.fuse(
        rid,
        [
            _pred(rid, ModalityName.text, IncidentType.fire, evidence="Warehouse on fire"),
            _pred(rid, ModalityName.audio, IncidentType.fire, evidence="Call reporting fire"),
            video_input,
        ],
    )
    assert res.incident_type == IncidentType.fire
    assert res.supporting_modalities == [ModalityName.text, ModalityName.audio]
    assert res.dissenting_modalities == [ModalityName.video]


# ---------------------------------------------------------------------------
# Scenario S: Different reports containing similar evidence (Cross-report isolation)
# ---------------------------------------------------------------------------

def test_scenario_s_cross_report_isolation():
    engine = MultimodalFusionEngine()

    # 1. Mixing two different report_ids in one fuse() call MUST fail loudly
    with pytest.raises(CrossReportFusionError):
        engine.fuse(
            "report-001",
            [
                _pred("report-001", ModalityName.text, IncidentType.flood, evidence="Flood near Aluva"),
                _pred("report-002", ModalityName.image, IncidentType.flood, evidence="Flood near Aluva"),
            ],
        )

    # 2. Mixing video from a different report_id MUST fail loudly
    with pytest.raises(CrossReportFusionError):
        engine.fuse(
            "report-001",
            [
                _pred("report-001", ModalityName.text, IncidentType.flood),
                _video("report-999", IncidentType.flood),
            ],
        )

    # 3. Fusing two separate reports with identical text/evidence remains completely isolated
    a1 = engine.fuse("report-A", [_pred("report-A", ModalityName.text, IncidentType.fire, evidence="Fire on Main St")])
    a2 = engine.fuse("report-B", [_pred("report-B", ModalityName.text, IncidentType.fire, evidence="Fire on Main St")])
    assert a1.report_id == "report-A"
    assert a2.report_id == "report-B"
    assert a1.assessment_id != a2.assessment_id


# ---------------------------------------------------------------------------
# Conflict tie-breaking, normalization, and schema validation
# ---------------------------------------------------------------------------

def test_category_normalization_and_tie_resolution():
    assert normalize_incident_category("flash_flood") == IncidentType.flood
    assert normalize_incident_category("Wildfire") == IncidentType.fire
    assert normalize_incident_category("mudslide") == IncidentType.landslide
    assert normalize_incident_category("road-accident") == IncidentType.accident
    assert normalize_incident_category("structural collapse") == IncidentType.building_collapse
    assert normalize_incident_category("not_humanitarian") == IncidentType.none
    with pytest.raises(InvalidCategoryError):
        normalize_incident_category("tsunami_unknown")

    engine = MultimodalFusionEngine()
    # Exact tie with identical completeness -> assigned `other` with candidates preserved
    rid = "rep-tie"
    res = engine.fuse(
        rid,
        [
            ModalityPrediction(
                report_id=rid,
                modality=ModalityName.text,
                is_report=True,
                incident_type=IncidentType.flood,
                evidence_text="Water visible",
            ),
            ModalityPrediction(
                report_id=rid,
                modality=ModalityName.image,
                is_report=True,
                incident_type=IncidentType.fire,
                evidence_text="Smoke visible",
            ),
        ],
    )
    assert res.is_report is True
    assert res.incident_type == IncidentType.other
    assert res.fusion_status == FusionStatus.conflicted
    assert res.requires_human_review is True
    assert set(res.candidate_categories.keys()) == {"flood", "fire"}
    assert "UNRESOLVED_HAZARD_TIE" in res.reason_codes

    # Duplicate modality in same call rejected
    with pytest.raises(InvalidModalityInputError):
        engine.fuse(rid, [_pred(rid, ModalityName.text, IncidentType.flood), _pred(rid, ModalityName.text, IncidentType.fire)])

    # JSON roundtrip validation
    roundtripped = UnifiedIncidentAssessment.model_validate_json(res.model_dump_json())
    assert roundtripped.report_id == rid
    assert roundtripped.incident_type == IncidentType.other


# ---------------------------------------------------------------------------
# Adapters & Worker Integration
# ---------------------------------------------------------------------------

def test_adapters_connect_existing_pipelines_to_fusion():
    rid = uuid.uuid4()
    text_ext = RawExtraction(
        is_report=True,
        incident_type=IncidentType.flood,
        location_text="Aluva",
        people_affected=3,
        urgency_cues=["trapped"],
        language="en",
    )
    img_ext = RawExtraction(
        is_report=True,
        incident_type=IncidentType.flood,
        location_text="Aluva",
        people_affected=None,
        urgency_cues=["submerged"],
        language="en",
    )
    audio_res = AudioClassificationResult(
        extraction=RawExtraction(
            is_report=True,
            incident_type=IncidentType.flood,
            location_text="Aluva market",
            people_affected=4,
            urgency_cues=["rescue boat"],
            language="en",
        ),
        model="qwen2.5:3b",
        prompt_version="v1",
        transcript="Water entered Aluva market, 4 trapped.",
        language="en",
        stt_confidence=0.88,
        speech_clarity="high",
    )

    preds = [
        from_text_extraction(report_id=rid, extraction=text_ext, evidence_text="Flood in Aluva"),
        from_image_extraction(report_id=rid, image_caption="Submerged cars in Aluva", extraction=img_ext, vlm_model="moondream"),
        from_audio_classification(report_id=rid, audio_result=audio_res),
    ]
    res = MultimodalFusionEngine().fuse(rid, preds)
    assert res.incident_type == IncidentType.flood
    assert res.fusion_status == FusionStatus.unanimous_agreement
    assert res.people_affected == 4
    # STT confidence preserved transparently as uncalibrated recognition confidence
    assert res.modality_evidence["audio"].confidence == 0.88
    assert res.modality_evidence["audio"].confidence_is_calibrated is False
    assert res.calibrated_confidence is None

    details = build_extracted_details_from_assessment(res, transcript=audio_res.transcript)
    assert isinstance(details, ExtractedDetails)
    assert details.report_id == rid
    assert details.incident_type == IncidentType.flood

    # ExtractedDetails rows adapter
    rows_preds = from_extracted_details_rows(report_id=rid, rows=[(ModalityName.text, details)])
    assert len(rows_preds) == 1


@pytest.mark.asyncio
async def test_worker_integration_preserves_pipeline_and_fuses_video_channel_meta():
    report_id = uuid.uuid4()
    event_id = uuid.uuid4()
    video_payload = _video(str(report_id), IncidentType.fire, location_text="Aluva").model_dump(mode="json")

    added_objs: list[object] = []
    published: list[tuple[str, dict]] = []

    mock_session = AsyncMock()
    mock_session.add = MagicMock(side_effect=lambda obj: added_objs.append(obj))

    @asynccontextmanager
    async def fake_session():
        yield mock_session

    async def fake_publish(topic: str, payload: dict, *, session=None, report_id=None):
        published.append((topic, payload))

    fake_extract = AsyncMock(
        return_value=(
            RawExtraction(
                is_report=True,
                incident_type=IncidentType.flood,
                location_text="Aluva",
                people_affected=2,
                urgency_cues=["flood"],
                language="en",
            ),
            "qwen2.5:3b",
            "v1",
        )
    )

    with (
        patch.object(worker_main, "extract_details", fake_extract),
        patch.object(worker_main, "get_session", fake_session),
        patch.object(worker_main.event_bus, "publish", side_effect=fake_publish),
        patch.object(worker_main.event_bus, "ack", AsyncMock()),
    ):
        ok = await worker_main.process_event(
            {
                "id": str(event_id),
                "report_id": str(report_id),
                "attempts": 0,
                "payload": {
                    "id": str(report_id),
                    "source": "telegram",
                    "source_chat_id": "chat_1",
                    "source_msg_id": "msg_1",
                    "user_hash": "u_hash",
                    "modality": "text",
                    "text": "Flooding near Aluva market, 2 trapped",
                    "channel_meta": {"video_prediction": video_payload},
                    "raw_payload": {},
                },
            }
        )

    assert ok is True
    assert len(published) == 1
    topic, payload = published[0]
    assert topic == "reports.extracted"
    ev = ReportExtractedEvent.model_validate(payload)
    # Conflict between text (flood) and video (fire) is surfaced in reason_codes & forces review
    assert ev.human_review_required is True
    assert "MODALITY_CONFLICT" in ev.reason_codes


# ---------------------------------------------------------------------------
# Evaluation Harness & Empirical BLOCKED Check
# ---------------------------------------------------------------------------

def test_evaluation_empirical_blocked_and_15_synthetic_subsets():
    check = check_empirical_multimodal_dataset()
    assert check.status == "BLOCKED"

    samples = build_synthetic_benchmark_samples()
    report = evaluate_all_15_configurations(samples, is_synthetic=True)
    assert report["empirical_evaluation_status"] == "BLOCKED"
    assert report["is_synthetic_benchmark"] is True
    assert len(report["configurations"]) == 15
    assert len(ALL_15_MODALITY_SUBSETS) == 15

    by_cfg = {c["configuration"]: c for c in report["configurations"]}
    # Verify 4-modality fusion achieves higher accuracy than single noisy modalities on synthetic suite
    four_mod = by_cfg["text+image+audio+video"]
    assert four_mod["accuracy"] > by_cfg["text"]["accuracy"]
    assert four_mod["diagnostics"]["duplicate_frames_suppressed"] > 0


@pytest.mark.parametrize(
    "mods",
    [
        (ModalityName.text, ModalityName.image, ModalityName.audio),
        (ModalityName.text, ModalityName.image, ModalityName.video),
        (ModalityName.text, ModalityName.audio, ModalityName.video),
        (ModalityName.image, ModalityName.audio, ModalityName.video),
    ],
)
def test_three_modality_combinations_and_one_missing(mods: tuple[ModalityName, ...]):
    engine = MultimodalFusionEngine()
    rid = f"rep-3mod-{'-'.join(m.value for m in mods)}"
    items = [
        _video(rid, IncidentType.medical) if m == ModalityName.video else _pred(rid, m, IncidentType.medical)
        for m in mods
    ]
    res = engine.fuse(rid, items)
    assert res.is_report is True
    assert res.incident_type == IncidentType.medical
    assert res.fusion_status == FusionStatus.unanimous_agreement
    assert len(res.available_modalities) == 3
    assert len(res.missing_modalities) == 1


def test_video_chronological_sorting_distinct_segments_and_intra_video_location_conflict():
    rid = "rep-video-temporal"
    frames = [
        # Out-of-order timestamps
        VideoFramePrediction(
            frame_index=2,
            timestamp_secs=12.0,
            status="ok",
            is_report=True,
            incident_type="flood",
            visual_evidence="Bridge submerged at Aluva",
            location=LocationPrediction(location_text="Aluva", lat=10.1004, lon=76.3570),
        ),
        VideoFramePrediction(
            frame_index=0,
            timestamp_secs=0.5,
            status="ok",
            is_report=True,
            incident_type="fire",
            visual_evidence="Smoke rising near warehouse",
            location=LocationPrediction(location_text="Wayanad", lat=11.6854, lon=76.1320),
        ),
        VideoFramePrediction(
            frame_index=1,
            timestamp_secs=1.0,
            status="ok",
            is_report=True,
            incident_type="fire",
            visual_evidence="Smoke rising near warehouse",
            location=LocationPrediction(location_text="Wayanad", lat=11.6854, lon=76.1320),
        ),
    ]
    vid = VideoPredictionInput(report_id=rid, video_id="vid_temp", frames=frames)
    agg = aggregate_video_frames(vid)
    # Chronological order preserved
    assert [f.frame_index for f in agg.frame_predictions_preserved] == [0, 1, 2]
    # Frames 0 & 1 collapse into 1 fire segment; frame 2 is separate flood segment
    assert agg.distinct_segment_count == 2
    assert agg.duplicate_frames_suppressed == 1
    assert agg.location_conflict_within_video is True
    assert "VIDEO_INTERNAL_LOCATION_CONFLICT" in agg.reason_codes

    res = MultimodalFusionEngine().fuse(rid, [vid])
    assert res.location_conflict is True
    assert res.requires_human_review is True


def test_hazard_vs_none_tie_escalation_and_completeness_tie_break():
    engine = MultimodalFusionEngine()
    rid1 = "rep-haz-none-tie"
    res1 = engine.fuse(
        rid1,
        [
            _pred(rid1, ModalityName.text, IncidentType.flood, location_text="Aluva", cues=["trapped"], evidence="Flooded home"),
            _pred(rid1, ModalityName.image, IncidentType.none, is_report=False, location_text=None, cues=[], evidence=None),
        ],
    )
    assert res1.is_report is True
    assert res1.incident_type == IncidentType.flood
    assert res1.fusion_status == FusionStatus.conflicted
    assert res1.requires_human_review is True
    assert "HAZARD_VS_NONE_TIE_ESCALATED" in res1.reason_codes

    rid2 = "rep-completeness-tie"
    res2 = engine.fuse(
        rid2,
        [
            ModalityPrediction(
                report_id=rid2,
                modality=ModalityName.text,
                is_report=True,
                incident_type=IncidentType.landslide,
                location=LocationPrediction(location_text="Mundakkai"),
                people_affected=4,
                urgency_cues=["buried", "ambulance"],
                evidence_text="Landslide buried two houses in Mundakkai",
            ),
            ModalityPrediction(
                report_id=rid2,
                modality=ModalityName.image,
                is_report=True,
                incident_type=IncidentType.other,
                evidence_text="Muddy road",
            ),
        ],
    )
    assert res2.incident_type == IncidentType.landslide
    assert res2.fusion_status == FusionStatus.conflicted
    assert "TIE_BROKEN_BY_EVIDENCE_COMPLETENESS" in res2.reason_codes


@pytest.mark.asyncio
async def test_worker_image_modality_preserves_caption_image_and_runs_fusion():
    report_id = uuid.uuid4()
    event_id = uuid.uuid4()
    added_objs: list[object] = []
    published: list[tuple[str, dict]] = []

    mock_session = AsyncMock()
    mock_session.add = MagicMock(side_effect=lambda obj: added_objs.append(obj))

    @asynccontextmanager
    async def fake_session():
        yield mock_session

    async def fake_publish(topic: str, payload: dict, *, session=None, report_id=None):
        published.append((topic, payload))

    fake_extract = AsyncMock(
        return_value=(
            RawExtraction(
                is_report=True,
                incident_type=IncidentType.flood,
                location_text="Ernakulam",
                people_affected=2,
                urgency_cues=["submerged"],
                language="en",
            ),
            "qwen2.5:3b",
            "v1",
        )
    )

    with (
        patch("ingestion.worker.vision.caption_image", return_value=("Cars submerged in floodwater", "moondream")) as mock_vlm,
        patch.object(worker_main, "extract_details", fake_extract),
        patch.object(worker_main, "get_session", fake_session),
        patch.object(worker_main.event_bus, "publish", side_effect=fake_publish),
        patch.object(worker_main.event_bus, "ack", AsyncMock()),
    ):
        ok = await worker_main.process_event(
            {
                "id": str(event_id),
                "report_id": str(report_id),
                "attempts": 0,
                "payload": {
                    "id": str(report_id),
                    "source": "telegram",
                    "source_chat_id": "chat_img",
                    "source_msg_id": "msg_img",
                    "user_hash": "u_hash",
                    "modality": "image",
                    "media_path": "media/images/sample_flood_car.jpg",
                    "text": "Flash flood in Ernakulam",
                    "raw_payload": {},
                },
            }
        )

    assert ok is True
    mock_vlm.assert_called_once_with("media/images/sample_flood_car.jpg")
    assert len(published) == 1
    ev = ReportExtractedEvent.model_validate(published[0][1])
    assert ev.incident_type == IncidentType.flood
    assert ev.image_caption == "Cars submerged in floodwater"

