"""
tests/test_audio_emotion.py — Unit and integration tests for Emergency Speech
Emotion Recognition (SER) and its integration into AuraStream audio + fusion.
"""
from __future__ import annotations

import json
import math
import struct
import uuid
import wave
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
import torch

from fusion import ModalityName, ModalityStatus, MultimodalFusionEngine, from_audio_classification
from ingestion.worker.audio_classify import AudioClassificationResult, classify_audio_report
from ingestion.worker.audio_emotion import (
    AudioEmotionResult,
    EmergencyEmotionCNN,
    EmergencyEmotionRecognizer,
    clear_emotion_recognizer_cache,
    predict_audio_emotion_safe,
)
from ingestion.worker.audio_emotion_dataset import (
    DEFAULT_SPLIT_SPEAKERS,
    load_emergency_audio_dataset,
    parse_emergency_filename,
)
from ingestion.worker.audio_emotion_features import (
    EMOTION_LABELS,
    FEATURE_CONFIG,
    augment_waveform,
    compute_log_mel_spectrogram,
    extract_mfcc_summary,
    pad_or_crop_spectrogram,
    preprocess_to_waveform,
)
from ingestion.worker.extract import RawExtraction
from ingestion.worker.transcribe import AudioMetadata, TranscriptionResult
from shared.schemas import IncidentType, Modality


def _write_wav(
    path: Path,
    *,
    sr: int = 16000,
    channels: int = 1,
    duration_secs: float = 1.5,
    freq_hz: float = 220.0,
    amplitude: float = 0.4,
) -> Path:
    n_frames = int(sr * duration_secs)
    t = np.linspace(0.0, duration_secs, n_frames, endpoint=False)
    sig = amplitude * np.sin(2.0 * math.pi * freq_hz * t)
    pcm = np.clip(sig * 32767.0, -32768, 32767).astype(np.int16)
    if channels == 2:
        pcm = np.repeat(pcm[:, None], 2, axis=1).reshape(-1)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def _save_temp_cnn_model(model_dir: Path) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    net = EmergencyEmotionCNN(num_classes=4, dropout=0.35)
    torch.save(
        {
            "state_dict": net.state_dict(),
            "num_classes": 4,
            "dropout": 0.35,
            "feature_config": FEATURE_CONFIG,
        },
        model_dir / "cnn_model.pt",
    )
    (model_dir / "label_mapping.json").write_text(
        json.dumps({"labels": list(EMOTION_LABELS)}), encoding="utf-8"
    )
    (model_dir / "preprocessing_config.json").write_text(
        json.dumps(FEATURE_CONFIG), encoding="utf-8"
    )
    (model_dir / "training_config.json").write_text(
        json.dumps({"selected_model": "logmel_cnn", "artifact_file": "cnn_model.pt"}),
        encoding="utf-8",
    )
    return model_dir


# ---------------------------------------------------------------------------
# 1. Dataset & Label Mapping Tests
# ---------------------------------------------------------------------------

def test_dataset_loader_and_speaker_split_invariants(tmp_path: Path) -> None:
    root = tmp_path / "emergency_calls"
    # Create one natural file per speaker across train, val, test + synthetic only in train
    _write_wav(root / "Speaker1" / "01_01_01_01_01.wav")
    _write_wav(root / "Speaker2" / "02_02_00_02_02.wav")  # synthetic in train
    _write_wav(root / "Speaker12" / "03_01_01_01_12.wav")
    _write_wav(root / "Speaker16" / "04_04_02_01_16.wav")

    samples = load_emergency_audio_dataset(root)
    assert len(samples) == 4
    by_spk = {s.speaker_id: s for s in samples}
    assert by_spk["Speaker1"].emotion == "angry"
    assert by_spk["Speaker1"].split == "train"
    assert by_spk["Speaker2"].emotion == "drunk"
    assert by_spk["Speaker2"].is_synthetic is True
    assert by_spk["Speaker2"].split == "train"
    assert by_spk["Speaker12"].emotion == "painful"
    assert by_spk["Speaker12"].split == "val"
    assert by_spk["Speaker16"].emotion == "stressful"
    assert by_spk["Speaker16"].split == "test"


def test_dataset_loader_rejects_synthetic_in_test_split(tmp_path: Path) -> None:
    root = tmp_path / "emergency_calls"
    _write_wav(root / "Speaker16" / "01_01_00_02_16.wav")
    with pytest.raises(ValueError, match="Data leakage guard"):
        load_emergency_audio_dataset(root)


def test_parse_invalid_filename_raises(tmp_path: Path) -> None:
    bad = tmp_path / "bad_name.wav"
    _write_wav(bad)
    with pytest.raises(ValueError, match="Unexpected filename format"):
        parse_emergency_filename(bad)


# ---------------------------------------------------------------------------
# 2. Preprocessing & Feature Extraction Tests
# ---------------------------------------------------------------------------

def test_preprocessing_and_feature_extraction_shapes(tmp_path: Path) -> None:
    wav_path = _write_wav(tmp_path / "stereo_48k.wav", sr=48000, channels=2, duration_secs=1.5)
    samples, sr, meta = preprocess_to_waveform(wav_path)
    assert sr == 16000
    assert meta.sample_rate == 16000
    assert meta.channels == 1
    assert samples.dtype == np.float32
    assert samples.ndim == 1

    log_mel = compute_log_mel_spectrogram(samples, FEATURE_CONFIG)
    assert log_mel.shape[0] == FEATURE_CONFIG["n_mels"]
    assert np.all(np.isfinite(log_mel))

    padded = pad_or_crop_spectrogram(log_mel, max_frames=FEATURE_CONFIG["max_frames"])
    assert padded.shape == (64, 400)

    mfcc_vec = extract_mfcc_summary(samples, FEATURE_CONFIG)
    assert mfcc_vec.shape == (128,)
    assert np.all(np.isfinite(mfcc_vec))

    aug = augment_waveform(samples, rng=np.random.default_rng(7))
    assert aug.shape == samples.shape
    assert float(np.max(np.abs(aug))) <= 1.0


# ---------------------------------------------------------------------------
# 3. Model Loading, Emotion Inference & Error Handling Tests
# ---------------------------------------------------------------------------

def test_emotion_recognizer_loads_and_predicts(tmp_path: Path) -> None:
    clear_emotion_recognizer_cache()
    model_dir = _save_temp_cnn_model(tmp_path / "ser_model")
    wav_path = _write_wav(tmp_path / "call.wav", sr=16000, channels=1, duration_secs=1.5)

    recognizer = EmergencyEmotionRecognizer(model_dir=model_dir)
    res = recognizer.predict_file(wav_path)
    assert res.status == "ok"
    assert res.predicted_emotion in EMOTION_LABELS
    assert res.confidence is not None and 0.0 <= res.confidence <= 1.0
    assert res.confidence_is_calibrated is False
    assert set(res.probabilities.keys()) == set(EMOTION_LABELS)
    assert abs(sum(res.probabilities.values()) - 1.0) < 0.01


def test_emotion_inference_handles_missing_invalid_and_silent_audio(tmp_path: Path) -> None:
    clear_emotion_recognizer_cache()
    model_dir = _save_temp_cnn_model(tmp_path / "ser_model")

    missing = predict_audio_emotion_safe(tmp_path / "does_not_exist.wav", model_dir=model_dir)
    assert missing.status == "invalid"
    assert missing.error_code == "file_not_found"
    assert missing.predicted_emotion is None

    bad_file = tmp_path / "not_audio.wav"
    bad_file.write_bytes(b"\x89PNG\r\n\x1a\nfake_png_payload")
    invalid = predict_audio_emotion_safe(bad_file, model_dir=model_dir)
    assert invalid.status == "invalid"
    assert invalid.predicted_emotion is None

    silent_wav = _write_wav(tmp_path / "silent.wav", amplitude=0.0)
    silent = predict_audio_emotion_safe(silent_wav, model_dir=model_dir)
    assert silent.status == "silent"
    assert silent.error_code == "silent_audio"
    assert silent.predicted_emotion is None


def test_emotion_inference_handles_missing_model_gracefully(tmp_path: Path) -> None:
    clear_emotion_recognizer_cache()
    wav_path = _write_wav(tmp_path / "call.wav")
    res = predict_audio_emotion_safe(wav_path, model_dir=tmp_path / "nonexistent_model_dir")
    assert res.status == "error"
    assert res.error_code == "model_not_found"
    assert res.predicted_emotion is None


# ---------------------------------------------------------------------------
# 4. AuraStream & Fusion Integration Tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_emotion_does_not_override_non_disaster_audio_classification() -> None:
    emo = AudioEmotionResult(
        status="ok",
        predicted_emotion="stressful",
        confidence=0.82,
        probabilities={"angry": 0.08, "drunk": 0.05, "painful": 0.05, "stressful": 0.82},
        model_name="logmel_cnn",
        confidence_is_calibrated=False,
    )
    silent_stt = TranscriptionResult(
        status="silent",
        transcript="",
        language=None,
        audio_metadata=AudioMetadata(
            source_path="x.wav",
            detected_format="wav",
            sample_rate=16000,
            channels=1,
            duration_secs=2.0,
            sample_count=32000,
            rms_db=-60.0,
            peak_amplitude=0.0,
            active_frame_ratio=0.0,
            is_silent=True,
            has_speech=False,
            normalized=False,
            gain_db=0.0,
        ),
    )
    res = await classify_audio_report(silent_stt, emotion_result=emo)
    assert res.extraction.is_report is False
    assert res.extraction.incident_type == IncidentType.none
    assert res.emotion_result == emo
    assert res.supporting_evidence["acoustic_emotion"]["predicted_emotion"] == "stressful"
    assert res.supporting_evidence["acoustic_emotion"]["auxiliary_only"] is True


def test_fusion_adapter_preserves_stt_confidence_and_auxiliary_emotion() -> None:
    emo = AudioEmotionResult(
        status="ok",
        predicted_emotion="painful",
        confidence=0.71,
        probabilities={"angry": 0.10, "drunk": 0.04, "painful": 0.71, "stressful": 0.15},
        model_name="logmel_cnn",
        confidence_is_calibrated=False,
    )
    audio_res = AudioClassificationResult(
        extraction=RawExtraction(
            is_report=True,
            incident_type=IncidentType.medical,
            location_text="Main Street",
            people_affected=1,
            urgency_cues=["ambulance"],
            language="en",
        ),
        model="qwen2.5:7b",
        prompt_version="v1",
        transcript="We need an ambulance on Main Street.",
        language="en",
        stt_confidence=0.91,
        speech_clarity="high",
        supporting_evidence={"stt_status": "ok"},
        emotion_result=emo,
    )
    pred = from_audio_classification(
        report_id=str(uuid.uuid4()),
        audio_result=audio_res,
        source_id="call.wav",
    )
    assert pred.modality == ModalityName.audio
    assert pred.status == ModalityStatus.available
    assert pred.incident_type == IncidentType.medical
    assert pred.confidence == 0.91
    assert pred.confidence_type == "stt_recognition"
    assert pred.confidence_is_calibrated is False
    assert pred.metadata["acoustic_emotion"]["predicted_emotion"] == "painful"
    assert pred.metadata["acoustic_emotion"]["uncalibrated_confidence"] == 0.71
    assert pred.metadata["acoustic_emotion"]["confidence_is_calibrated"] is False

    fused = MultimodalFusionEngine().fuse(pred.report_id, [pred])
    assert fused.incident_type == IncidentType.medical
    assert fused.is_report is True


@pytest.mark.asyncio
async def test_worker_process_event_runs_stt_and_emotion_for_audio(tmp_path: Path) -> None:
    clear_emotion_recognizer_cache()
    model_dir = _save_temp_cnn_model(tmp_path / "ser_model")
    wav_path = _write_wav(tmp_path / "incoming_call.wav", sr=16000, channels=1, duration_secs=1.5)
    report_id = uuid.uuid4()

    mock_session = AsyncMock()
    mock_session.add = MagicMock()
    mock_session.execute = AsyncMock()
    mock_ctx = AsyncMock()
    mock_ctx.__aenter__ = AsyncMock(return_value=mock_session)
    mock_ctx.__aexit__ = AsyncMock(return_value=False)

    mock_repo = MagicMock()
    mock_repo.save_classification_and_decision = AsyncMock()
    mock_repo.upsert_fusion_assessment = AsyncMock()

    mock_bus = MagicMock()
    mock_bus.publish = AsyncMock()
    mock_bus.ack = AsyncMock()

    fake_ext = RawExtraction(
        is_report=True,
        incident_type=IncidentType.fire,
        location_text="Oak Avenue",
        people_affected=None,
        urgency_cues=["fire"],
        language="en",
    )

    from ingestion.worker import main as worker_main

    with (
        patch.dict("os.environ", {"EMERGENCY_EMOTION_MODEL_DIR": str(model_dir)}),
        patch("ingestion.worker.transcribe.transcribe_audio", return_value=("This place is on fire.", "en")),
        patch.object(worker_main, "extract_details", new=AsyncMock(return_value=(fake_ext, "mock-llm", "v1"))),
        patch.object(worker_main, "get_session", return_value=mock_ctx),
        patch.object(worker_main, "AsyncDecisionRepository", return_value=mock_repo),
        patch.object(worker_main, "event_bus", mock_bus),
    ):
        ok = await worker_main.process_event(
            {
                "id": str(uuid.uuid4()),
                "report_id": str(report_id),
                "attempts": 0,
                "payload": {
                    "id": str(report_id),
                    "modality": Modality.audio.value,
                    "media_path": str(wav_path),
                    "text": "",
                    "lang": "en",
                },
            }
        )

    assert ok is True
    mock_repo.upsert_fusion_assessment.assert_awaited_once()
    assessment = mock_repo.upsert_fusion_assessment.call_args.kwargs["assessment"]
    assert assessment.incident_type == IncidentType.fire
    audio_pred = assessment.modality_evidence["audio"]
    assert audio_pred.metadata["acoustic_emotion"]["status"] == "ok"
    assert audio_pred.metadata["acoustic_emotion"]["predicted_emotion"] in EMOTION_LABELS
    assert audio_pred.metadata["acoustic_emotion"]["auxiliary_only"] is True
