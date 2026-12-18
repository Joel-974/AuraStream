"""
Audio-event classification interface for AuraStream (sirens, distress, rainfall/flood sounds).
"""

from pathlib import Path
from typing import Optional

from classification.config import MODELS_DIR
from multimodal.audio.audio_preprocessor import preprocess_audio_bytes
from multimodal.audio.speech_transcriber import SpeechTranscriber
from multimodal.schemas import AudioClassificationResult


class AudioDisasterClassifier:
    """Modular audio-event classifier + optional speech transcriber."""

    def __init__(self, weights_path: Optional[Path] = None, transcriber: Optional[SpeechTranscriber] = None):
        self.weights_path = weights_path or (MODELS_DIR / "audio_classifier.pt")
        self.transcriber = transcriber or SpeechTranscriber()
        self._model = None

    @property
    def is_available(self) -> bool:
        return self._model is not None

    def predict_bytes(self, data: bytes, filename: str = "audio.wav") -> AudioClassificationResult:
        prep = preprocess_audio_bytes(data, filename=filename)
        if not prep.valid:
            return AudioClassificationResult(
                status="invalid_input",
                predicted_label=None,
                confidence=0.0,
                model_version="unavailable",
                notes=prep.error,
            )

        t_status, t_text = self.transcriber.transcribe_bytes(data, filename=filename)

        if not self.is_available:
            return AudioClassificationResult(
                status="model_unavailable",
                predicted_label=None,
                confidence=0.0,
                model_version="unavailable",
                transcription=t_text,
                transcription_status=t_status,
                notes="Audio-event model weights not trained/loaded yet.",
            )

        return AudioClassificationResult(
            status="predicted",
            predicted_label="other_relevant_information",
            confidence=0.0,
            model_version="audio-baseline-v1",
            transcription=t_text,
            transcription_status=t_status,
        )
