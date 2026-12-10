"""
ingestion/worker/transcribe.py — Multilingual speech-to-text pipeline using faster-whisper.

Converts voice notes / audio files into 16kHz mono WAV using ffmpeg or PyAV,
and transcribes them using faster-whisper (Systran/faster-whisper-small) on CPU.
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Tuple

logger = logging.getLogger("aurastream.transcribe")

# Lazy-loaded singleton model instance to conserve memory and startup time
_whisper_model = None

HF_CACHE = os.environ.get("HF_HOME", "D:\\hf_cache")
WHISPER_MODEL_NAME = os.environ.get("WHISPER_MODEL", "small")
WHISPER_DEVICE = os.environ.get("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE_TYPE = os.environ.get("WHISPER_COMPUTE_TYPE", "float32")
WHISPER_LANGUAGE = os.environ.get("WHISPER_LANGUAGE", "en")


def resolve_whisper_language(language: str | None = None) -> str | None:
    """
    Resolve Whisper language setting from argument or `WHISPER_LANGUAGE` env var.
    Defaults to 'en'; 'auto' (or empty string) enables Whisper auto-detection (None).
    """
    raw = (language if language is not None else os.environ.get("WHISPER_LANGUAGE", WHISPER_LANGUAGE)).strip()
    if not raw or raw.lower() == "auto":
        return None
    return raw


def get_whisper_model():
    """Returns the cached faster-whisper model instance."""
    global _whisper_model
    if _whisper_model is None:
        from faster_whisper import WhisperModel
        logger.info(
            f"Loading faster-whisper model '{WHISPER_MODEL_NAME}' "
            f"(device={WHISPER_DEVICE}, compute_type={WHISPER_COMPUTE_TYPE}, root={HF_CACHE})..."
        )
        _whisper_model = WhisperModel(
            model_size_or_path=WHISPER_MODEL_NAME,
            device=WHISPER_DEVICE,
            compute_type=WHISPER_COMPUTE_TYPE,
            download_root=HF_CACHE,
        )
        logger.info("faster-whisper model loaded successfully.")
    return _whisper_model


def convert_audio_to_wav16k(input_path: str | Path, output_path: str | Path | None = None) -> Path:
    """
    Converts any input audio file (OGG/Opus, MP3, M4A, etc.) to 16kHz mono 16-bit PCM WAV.
    First tries calling ffmpeg binary directly; falls back to PyAV if ffmpeg is not found.
    """
    input_path = Path(input_path)
    if not input_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {input_path}")

    if output_path is None:
        output_path = input_path.with_name(f"{input_path.stem}_16k.wav")
    else:
        output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Try ffmpeg CLI
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        cmd = [
            ffmpeg_bin,
            "-y",  # overwrite
            "-i", str(input_path),
            "-ar", "16000",
            "-ac", "1",
            "-c:a", "pcm_s16le",
            str(output_path),
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode == 0 and output_path.exists():
            logger.info(f"Audio converted via ffmpeg CLI -> {output_path}")
            return output_path
        else:
            logger.warning(f"ffmpeg CLI conversion failed: {res.stderr}. Attempting PyAV fallback...")

    # 2. Fallback to PyAV
    import av
    import numpy as np
    import wave

    resampler = av.audio.resampler.AudioResampler(
        format="s16",
        layout="mono",
        rate=16000,
    )

    with av.open(str(input_path), mode="r") as container:
        frames = []
        for frame in container.decode(audio=0):
            resampled = resampler.resample(frame)
            if resampled:
                for rf in resampled:
                    frames.append(rf.to_ndarray())

    if not frames:
        raise ValueError(f"No audio frames decoded from {input_path}")

    audio_data = np.concatenate(frames, axis=-1).tobytes()

    with wave.open(str(output_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(audio_data)

    logger.info(f"Audio converted via PyAV fallback -> {output_path}")
    return output_path


def transcribe_audio(
    audio_path: str | Path,
    *,
    language: str | None = None,
) -> Tuple[str, str | None]:
    """
    Transcribes audio file to text using faster-whisper.
    Returns:
        (transcript_text, detected_language)
    """
    audio_path = Path(audio_path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file does not exist: {audio_path}")

    # Ensure 16kHz mono WAV format
    if not str(audio_path).endswith("_16k.wav"):
        target_wav = convert_audio_to_wav16k(audio_path)
    else:
        target_wav = audio_path

    lang_arg = resolve_whisper_language(language)
    model = get_whisper_model()
    segments, info = model.transcribe(
        str(target_wav),
        beam_size=5,
        language=lang_arg,
        vad_filter=True,
    )

    transcript_parts = [segment.text.strip() for segment in segments]
    full_transcript = " ".join(transcript_parts).strip()
    detected_lang = info.language if info else None

    logger.info(f"Transcribed audio ({detected_lang}): '{full_transcript}'")
    return full_transcript, detected_lang
