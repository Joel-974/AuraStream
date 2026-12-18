"""
Speech-to-text transcription interface (e.g. Whisper) for AuraStream.
Kept strictly separate from audio-event classification.
"""

from typing import Optional, Tuple


class SpeechTranscriber:
    """Optional speech-to-text transcriber with safe fallback when Whisper is unavailable."""

    def __init__(self, model_size: str = "base"):
        self.model_size = model_size
        self._model = None

    @property
    def is_available(self) -> bool:
        return self._model is not None

    def transcribe_bytes(self, data: bytes, filename: str = "audio.wav") -> Tuple[str, Optional[str]]:
        """Return (transcription_status, transcription_text)."""
        if not self.is_available:
            return "unavailable", None
        return "transcribed", ""
