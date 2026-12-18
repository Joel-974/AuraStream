"""
ingestion/worker/audio_emotion.py — Auxiliary Emergency Speech Emotion Recognition (SER) inference.

Predicts paralinguistic speaker emotion (`angry`, `drunk`, `painful`, `stressful`)
from incoming audio as separate auxiliary evidence for downstream multimodal fusion.

Important invariants:
  - Does NOT map emotions to disaster IncidentType categories.
  - Does NOT replace Faster-Whisper STT or `audio_classify.py` disaster classification.
  - Does NOT fabricate calibrated probabilities (`confidence_is_calibrated` is False).
"""
from __future__ import annotations

import json
import logging
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from ingestion.worker.audio_emotion_features import (
    EMOTION_LABELS,
    FEATURE_CONFIG,
    compute_log_mel_spectrogram,
    extract_mfcc_summary,
    pad_or_crop_spectrogram,
    preprocess_to_waveform,
)
from ingestion.worker.transcribe import AudioProcessingError

logger = logging.getLogger("aurastream.worker.audio_emotion")

DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "emergency_audio_emotion"


class EmergencyEmotionCNN(nn.Module):
    """Lightweight 2D CNN over Log-Mel spectrograms `(B, 1, 64, 400)`."""

    def __init__(self, num_classes: int = 4, dropout: float = 0.35) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


@dataclass(frozen=True)
class AudioEmotionResult:
    """Structured auxiliary output from acoustic emotion recognition."""

    status: str  # "ok" | "silent" | "invalid" | "error"
    predicted_emotion: str | None = None
    confidence: float | None = None
    probabilities: dict[str, float] = field(default_factory=dict)
    model_name: str = ""
    confidence_is_calibrated: bool = False
    error_code: str | None = None
    error_message: str | None = None

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "predicted_emotion": self.predicted_emotion,
            "uncalibrated_confidence": self.confidence,
            "confidence_is_calibrated": self.confidence_is_calibrated,
            "probabilities": dict(self.probabilities),
            "model_name": self.model_name,
            "error_code": self.error_code,
            "auxiliary_only": True,
        }


class EmergencyEmotionRecognizer:
    """Loads saved SER artifacts and runs CPU-safe inference on standardized audio."""

    def __init__(self, model_dir: str | Path | None = None) -> None:
        resolved_dir = Path(
            model_dir
            or os.environ.get("EMERGENCY_EMOTION_MODEL_DIR", "")
            or DEFAULT_MODEL_DIR
        )
        self.model_dir = resolved_dir
        if not self.model_dir.exists():
            raise FileNotFoundError(f"Emotion model directory not found: {self.model_dir}")

        train_cfg_path = self.model_dir / "training_config.json"
        label_map_path = self.model_dir / "label_mapping.json"
        prep_cfg_path = self.model_dir / "preprocessing_config.json"

        if not train_cfg_path.exists() or not label_map_path.exists():
            raise FileNotFoundError(
                f"Missing required SER metadata files in '{self.model_dir}'."
            )

        train_cfg = json.loads(train_cfg_path.read_text(encoding="utf-8"))
        label_map = json.loads(label_map_path.read_text(encoding="utf-8"))
        self.feature_config: dict[str, Any] = (
            json.loads(prep_cfg_path.read_text(encoding="utf-8"))
            if prep_cfg_path.exists()
            else dict(FEATURE_CONFIG)
        )

        self.model_name: str = str(train_cfg.get("selected_model", "logmel_cnn"))
        self.artifact_file: str = str(train_cfg.get("artifact_file", "cnn_model.pt"))
        self.labels: tuple[str, ...] = tuple(label_map.get("labels", EMOTION_LABELS))

        artifact_path = self.model_dir / self.artifact_file
        if not artifact_path.exists():
            raise FileNotFoundError(f"SER model weights not found: {artifact_path}")

        if self.model_name == "logmel_cnn" or artifact_path.suffix == ".pt":
            ckpt = torch.load(artifact_path, map_location="cpu", weights_only=False)
            num_classes = int(ckpt.get("num_classes", len(self.labels)))
            dropout = float(ckpt.get("dropout", 0.35))
            net = EmergencyEmotionCNN(num_classes=num_classes, dropout=dropout)
            net.load_state_dict(ckpt["state_dict"])
            net.eval()
            self._backend = "torch_cnn"
            self._model: Any = net
        else:
            import joblib

            self._backend = "sklearn"
            self._model = joblib.load(artifact_path)

    def predict_from_waveform(self, samples: np.ndarray) -> AudioEmotionResult:
        """Predict emotion probabilities from an already standardized 16 kHz mono waveform."""
        if samples.size == 0:
            return AudioEmotionResult(
                status="invalid",
                model_name=self.model_name,
                error_code="empty_audio",
                error_message="Waveform contains 0 samples.",
            )

        if self._backend == "torch_cnn":
            log_mel = compute_log_mel_spectrogram(samples, self.feature_config)
            spec = pad_or_crop_spectrogram(
                log_mel, max_frames=int(self.feature_config.get("max_frames", 400))
            )
            tensor = torch.from_numpy(spec[None, None, :, :].astype(np.float32))
            with torch.no_grad():
                logits = self._model(tensor)
                probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        else:
            feats = extract_mfcc_summary(samples, self.feature_config).reshape(1, -1)
            probs = self._model.predict_proba(feats)[0]

        prob_map = {
            lbl: round(float(probs[idx]), 4) for idx, lbl in enumerate(self.labels)
        }
        best_idx = int(np.argmax(probs))
        return AudioEmotionResult(
            status="ok",
            predicted_emotion=self.labels[best_idx],
            confidence=round(float(probs[best_idx]), 4),
            probabilities=prob_map,
            model_name=self.model_name,
            confidence_is_calibrated=False,
        )

    def predict_file(self, audio_path: str | Path) -> AudioEmotionResult:
        """Validate, preprocess to 16 kHz mono via existing pipeline, and predict emotion."""
        try:
            samples, _, meta = preprocess_to_waveform(
                audio_path,
                target_sr=int(self.feature_config.get("sample_rate", 16000)),
            )
        except AudioProcessingError as exc:
            return AudioEmotionResult(
                status="invalid",
                model_name=self.model_name,
                error_code=exc.code,
                error_message=str(exc),
            )
        except Exception as exc:
            return AudioEmotionResult(
                status="error",
                model_name=self.model_name,
                error_code="preprocessing_error",
                error_message=str(exc),
            )

        if meta.is_silent or not meta.has_speech:
            return AudioEmotionResult(
                status="silent",
                model_name=self.model_name,
                error_code="silent_audio",
                error_message="Audio is silent or below speech energy threshold.",
            )

        return self.predict_from_waveform(samples)


_RECOGNIZER_LOCK = threading.Lock()
_RECOGNIZER_CACHE: dict[str, EmergencyEmotionRecognizer] = {}


def get_emotion_recognizer(model_dir: str | Path | None = None) -> EmergencyEmotionRecognizer:
    """Return a cached `EmergencyEmotionRecognizer` instance."""
    key = str(
        Path(model_dir or os.environ.get("EMERGENCY_EMOTION_MODEL_DIR", "") or DEFAULT_MODEL_DIR)
        .resolve()
    )
    with _RECOGNIZER_LOCK:
        if key not in _RECOGNIZER_CACHE:
            _RECOGNIZER_CACHE[key] = EmergencyEmotionRecognizer(model_dir=key)
        return _RECOGNIZER_CACHE[key]


def clear_emotion_recognizer_cache() -> None:
    """Clear cached recognizers (useful in tests)."""
    with _RECOGNIZER_LOCK:
        _RECOGNIZER_CACHE.clear()


def predict_audio_emotion_safe(
    audio_path: str | Path,
    *,
    model_dir: str | Path | None = None,
) -> AudioEmotionResult:
    """
    Non-throwing entry point for worker integration.
    Returns `AudioEmotionResult(status='error', ...)` if model loading or inference fails.
    """
    try:
        recognizer = get_emotion_recognizer(model_dir=model_dir)
        return recognizer.predict_file(audio_path)
    except FileNotFoundError as exc:
        logger.warning(f"SER model artifacts missing; skipping emotion inference: {exc}")
        return AudioEmotionResult(
            status="error",
            model_name="",
            error_code="model_not_found",
            error_message=str(exc),
        )
    except Exception as exc:
        logger.warning(f"SER inference failed for '{audio_path}': {exc}")
        return AudioEmotionResult(
            status="error",
            model_name="",
            error_code="emotion_inference_error",
            error_message=str(exc),
        )
