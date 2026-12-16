"""
ingestion/worker/transcribe.py — Audio preprocessing and multilingual STT pipeline using faster-whisper.

Supports:
  - Input validation & magic-byte format detection (WAV, MP3, OGG, OGG/Opus Telegram voice notes, M4A, FLAC, WebM)
  - Decoding via FFmpeg CLI with PyAV fallback and stdlib PCM WAV fallback
  - Resampling to 16 kHz mono 16-bit PCM WAV with gentle peak normalization
  - Duration bounds, empty/corrupted audio rejection, and silence/insufficient-speech detection
  - Safe temporary file cleanup
  - Configurable faster-whisper STT on CPU or GPU with timeout and structured results
"""
from __future__ import annotations

import array
import concurrent.futures
import contextlib
import functools
import logging
import math
import os
import shutil
import subprocess
import tempfile
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional, Tuple

logger = logging.getLogger("aurastream.transcribe")

# Backward-compatible module-level defaults (dynamic lookups happen in get_audio_config())
HF_CACHE = os.environ.get("HF_HOME") or None
WHISPER_MODEL_NAME = os.environ.get("WHISPER_MODEL") or os.environ.get("WHISPER_MODEL_SIZE") or "small"
WHISPER_DEVICE = os.environ.get("WHISPER_DEVICE", "auto")
WHISPER_COMPUTE_TYPE = os.environ.get("WHISPER_COMPUTE_TYPE", "auto")
WHISPER_LANGUAGE = os.environ.get("WHISPER_LANGUAGE", "en")

SUPPORTED_AUDIO_EXTENSIONS = {
    ".wav",
    ".mp3",
    ".ogg",
    ".oga",
    ".opus",
    ".m4a",
    ".flac",
    ".webm",
    ".aac",
}

SUPPORTED_AUDIO_FORMATS = {
    "wav",
    "mp3",
    "ogg",
    "ogg_opus",
    "m4a",
    "flac",
    "webm",
    "aac",
}

_NON_AUDIO_SIGNATURES: tuple[tuple[bytes, str], ...] = (
    (b"\xff\xd8\xff", "jpeg"),
    (b"\x89PNG\r\n\x1a\n", "png"),
    (b"GIF87a", "gif"),
    (b"GIF89a", "gif"),
    (b"%PDF", "pdf"),
    (b"PK\x03\x04", "zip"),
    (b"\x7fELF", "elf"),
    (b"MZ", "pe"),
    (b"<!doctype", "html"),
    (b"<html", "html"),
    (b"<?xml", "xml"),
)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class AudioProcessingError(RuntimeError):
    """Base error for audio preprocessing and transcription failures."""

    def __init__(self, message: str, *, code: str = "audio_error", retryable: bool = False) -> None:
        super().__init__(message)
        self.code = code
        self.retryable = retryable


class AudioFileNotFoundError(AudioProcessingError, FileNotFoundError):
    """Raised when the input audio path does not exist."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="file_not_found", retryable=False)


class UnsupportedAudioFormatError(AudioProcessingError, ValueError):
    """Raised when the file format is unsupported or non-audio."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="unsupported_format", retryable=False)


class CorruptedAudioError(AudioProcessingError, ValueError):
    """Raised when an audio file is truncated or cannot be decoded."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="corrupted_audio", retryable=False)


class EmptyAudioError(AudioProcessingError, ValueError):
    """Raised when an audio file has 0 bytes or 0 decoded samples."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="empty_audio", retryable=False)


class AudioDurationError(AudioProcessingError, ValueError):
    """Raised when audio duration violates configured min/max limits."""

    def __init__(self, message: str, *, code: str = "invalid_duration") -> None:
        super().__init__(message, code=code, retryable=False)


class SilentAudioError(AudioProcessingError, ValueError):
    """Raised when audio is strictly silent or below speech energy threshold."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="silent_audio", retryable=False)


class AudioBackendUnavailableError(AudioProcessingError, RuntimeError):
    """Raised when a required decoder or STT backend is unavailable."""

    def __init__(self, message: str, *, code: str = "backend_unavailable", retryable: bool = True) -> None:
        super().__init__(message, code=code, retryable=retryable)


class ModelWeightsNotFoundError(AudioBackendUnavailableError):
    """Raised when Whisper model weights are missing or cannot be loaded locally."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="missing_model_weights", retryable=False)


class STTInitializationError(AudioBackendUnavailableError):
    """Raised when faster-whisper fails to initialize."""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message, code="stt_init_error", retryable=retryable)


class TranscriptionTimeoutError(AudioProcessingError, TimeoutError):
    """Raised when STT transcription exceeds the configured timeout."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="transcription_timeout", retryable=True)


# ---------------------------------------------------------------------------
# Configuration & structured result models
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AudioConfig:
    sample_rate: int
    min_duration_secs: float
    max_duration_secs: float
    silence_rms_db: float
    target_peak_db: float
    normalize: bool
    transcribe_timeout_secs: float
    whisper_model: str
    whisper_device: str
    whisper_compute_type: str
    whisper_language: str | None
    whisper_local_files_only: bool
    hf_home: str | None


@dataclass(frozen=True)
class AudioMetadata:
    source_path: str
    detected_format: str
    sample_rate: int
    channels: int
    duration_secs: float
    sample_count: int
    rms_db: float
    peak_amplitude: float
    active_frame_ratio: float
    is_silent: bool
    has_speech: bool
    normalized: bool
    gain_db: float


@dataclass
class PreprocessedAudio:
    wav_path: Path
    metadata: AudioMetadata
    is_temp: bool = False

    def cleanup(self) -> None:
        """Delete temporary preprocessed WAV file if owned by this instance."""
        if self.is_temp and self.wav_path.exists():
            try:
                self.wav_path.unlink(missing_ok=True)
            except OSError as exc:
                logger.warning(f"Failed to clean up temp audio file '{self.wav_path}': {exc}")


@dataclass(frozen=True)
class TranscriptSegment:
    start: float
    end: float
    text: str
    avg_logprob: float | None = None
    no_speech_prob: float | None = None
    confidence: float | None = None


@dataclass(frozen=True)
class TranscriptionResult:
    status: str  # "ok" | "silent" | "empty" | "insufficient_speech" | "error"
    transcript: str
    language: str | None = None
    language_probability: float | None = None
    confidence: float | None = None
    segments: list[TranscriptSegment] = field(default_factory=list)
    duration_secs: float | None = None
    audio_metadata: AudioMetadata | None = None
    model: str = ""
    device: str = ""
    compute_type: str = ""
    error_code: str | None = None
    error_message: str | None = None
    retryable: bool = False


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning(f"Invalid float for {name}={raw!r}; using default {default}.")
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning(f"Invalid int for {name}={raw!r}; using default {default}.")
        return default


def resolve_whisper_language(language: str | None = None) -> str | None:
    """
    Resolve Whisper language setting from argument or `WHISPER_LANGUAGE` env var.
    Defaults to 'en'; 'auto' (or empty string) enables Whisper auto-detection (None).
    """
    raw = (language if language is not None else os.environ.get("WHISPER_LANGUAGE", WHISPER_LANGUAGE)).strip()
    if not raw or raw.lower() == "auto":
        return None
    return raw


def _resolve_device(raw_device: str | None = None) -> str:
    device = (raw_device or os.environ.get("WHISPER_DEVICE", "auto")).strip().lower()
    if device and device != "auto":
        return device
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda"
    except Exception:
        pass
    return "cpu"


def _resolve_compute_type(raw_compute_type: str | None, device: str) -> str:
    compute_type = (raw_compute_type or os.environ.get("WHISPER_COMPUTE_TYPE", "auto")).strip().lower()
    if compute_type and compute_type != "auto":
        return compute_type
    return "float16" if device == "cuda" else "float32"


def get_audio_config() -> AudioConfig:
    """Build current audio preprocessing and STT configuration from environment variables."""
    sample_rate = max(8000, _env_int("AUDIO_SAMPLE_RATE", 16000))
    min_dur = max(0.0, _env_float("AUDIO_MIN_DURATION", 0.25))
    max_dur = max(min_dur + 0.1, _env_float("AUDIO_MAX_DURATION", 300.0))
    silence_rms_db = _env_float("AUDIO_SILENCE_RMS_DB", -50.0)
    target_peak_db = min(-0.5, _env_float("AUDIO_TARGET_PEAK_DB", -3.0))
    normalize = _env_bool("AUDIO_NORMALIZE", True)
    timeout_secs = _env_float("AUDIO_TRANSCRIBE_TIMEOUT", 120.0)

    whisper_model = (
        os.environ.get("WHISPER_MODEL")
        or os.environ.get("WHISPER_MODEL_SIZE")
        or "small"
    ).strip()
    device = _resolve_device(os.environ.get("WHISPER_DEVICE", "auto"))
    compute_type = _resolve_compute_type(os.environ.get("WHISPER_COMPUTE_TYPE", "auto"), device)
    language = resolve_whisper_language()
    local_only = _env_bool("WHISPER_LOCAL_FILES_ONLY", False)
    hf_home = os.environ.get("HF_HOME", "").strip() or None

    return AudioConfig(
        sample_rate=sample_rate,
        min_duration_secs=min_dur,
        max_duration_secs=max_dur,
        silence_rms_db=silence_rms_db,
        target_peak_db=target_peak_db,
        normalize=normalize,
        transcribe_timeout_secs=timeout_secs,
        whisper_model=whisper_model,
        whisper_device=device,
        whisper_compute_type=compute_type,
        whisper_language=language,
        whisper_local_files_only=local_only,
        hf_home=hf_home,
    )


# ---------------------------------------------------------------------------
# Format detection & probing
# ---------------------------------------------------------------------------

def detect_audio_format(audio_path: str | Path) -> str:
    """
    Validate file existence/non-emptiness and detect container format from magic bytes
    and file extension.
    """
    path = Path(audio_path)
    if not path.is_file():
        raise AudioFileNotFoundError(f"Audio file not found: {path}")

    size = path.stat().st_size
    if size == 0:
        raise EmptyAudioError(f"Audio file is empty (0 bytes): {path}")

    with open(path, "rb") as fh:
        header = fh.read(64)

    if not header:
        raise EmptyAudioError(f"Audio file is empty: {path}")

    lowered = header.lstrip().lower()
    for sig, label in _NON_AUDIO_SIGNATURES:
        if header.startswith(sig) or (sig.isascii() and lowered.startswith(sig)):
            raise UnsupportedAudioFormatError(
                f"File '{path.name}' appears to be '{label}', not a supported audio file."
            )

    ext = path.suffix.lower()

    if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WAVE":
        return "wav"
    if header[:4] == b"OggS":
        return "ogg_opus" if b"OpusHead" in header else "ogg"
    if header[:4] == b"fLaC":
        return "flac"
    if len(header) >= 12 and header[4:8] == b"ftyp":
        return "m4a"
    if header[:4] == b"\x1a\x45\xdf\xa3":
        return "webm"
    if header[:3] == b"ID3":
        return "mp3"
    if len(header) >= 2 and header[0] == 0xFF and (header[1] & 0xE0) == 0xE0:
        # ADTS AAC has layer bits == 00; MP3 frame sync has layer bits != 00
        layer_bits = (header[1] >> 1) & 0x03
        if layer_bits == 0 and ext == ".aac":
            return "aac"
        if layer_bits != 0 and ext in {".mp3", ".mp2", ""}:
            return "mp3"
        if ext in {".aac", ".mp3"}:
            return ext.lstrip(".")

    if ext in SUPPORTED_AUDIO_EXTENSIONS:
        raise CorruptedAudioError(
            f"File '{path.name}' has audio extension '{ext}' but unrecognized or corrupted header."
        )

    raise UnsupportedAudioFormatError(
        f"Unsupported audio format for '{path.name}' (extension='{ext or 'none'}')."
    )


def _probe_duration_secs(path: Path, detected_format: str) -> float | None:
    """Fast header-level duration probe before decoding large streams into memory."""
    if detected_format == "wav":
        try:
            with wave.open(str(path), "rb") as wf:
                rate = wf.getframerate()
                nframes = wf.getnframes()
                if rate <= 0:
                    raise CorruptedAudioError(f"WAV file has invalid sample rate ({rate}): {path}")
                if nframes == 0:
                    raise EmptyAudioError(f"WAV file contains 0 audio frames: {path}")
                return nframes / float(rate)
        except (EmptyAudioError, CorruptedAudioError):
            raise
        except (wave.Error, EOFError):
            return None

    ffprobe_bin = shutil.which("ffprobe")
    if ffprobe_bin:
        cmd = [
            ffprobe_bin,
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(path),
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode == 0:
            raw = res.stdout.strip()
            if raw and raw.upper() != "N/A":
                try:
                    return float(raw)
                except ValueError:
                    pass

    try:
        import av

        with av.open(str(path), mode="r") as container:
            if container.duration is not None and container.duration > 0:
                return float(container.duration / av.time_base)
    except ImportError:
        pass
    except Exception:
        return None

    return None


# ---------------------------------------------------------------------------
# Decoding & normalization
# ---------------------------------------------------------------------------

def _decode_via_ffmpeg(input_path: Path, output_wav: Path, target_sr: int) -> bool:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return False

    cmd = [
        ffmpeg_bin,
        "-y",
        "-v", "error",
        "-i", str(input_path),
        "-vn", "-sn", "-dn",
        "-ar", str(target_sr),
        "-ac", "1",
        "-c:a", "pcm_s16le",
        str(output_wav),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode == 0 and output_wav.exists() and output_wav.stat().st_size > 44:
        logger.debug(f"Decoded audio via ffmpeg CLI -> {output_wav}")
        return True

    logger.warning(f"ffmpeg CLI decode failed for '{input_path.name}': {res.stderr.strip()}")
    output_wav.unlink(missing_ok=True)
    return False


def _decode_via_pyav(input_path: Path, output_wav: Path, target_sr: int) -> bool:
    try:
        import av
        import numpy as np
    except ImportError:
        return False

    resampler = av.audio.resampler.AudioResampler(
        format="s16",
        layout="mono",
        rate=target_sr,
    )

    frames: list[np.ndarray] = []
    try:
        with av.open(str(input_path), mode="r") as container:
            if not container.streams.audio:
                raise UnsupportedAudioFormatError(f"No audio stream found in '{input_path.name}'.")
            for frame in container.decode(audio=0):
                for rf in resampler.resample(frame):
                    frames.append(rf.to_ndarray())
            # Flush buffered resampler frames
            for rf in resampler.resample(None):
                frames.append(rf.to_ndarray())
    except (UnsupportedAudioFormatError, EmptyAudioError):
        raise
    except Exception as exc:
        raise CorruptedAudioError(f"PyAV failed to decode '{input_path.name}': {exc}") from exc

    if not frames:
        raise EmptyAudioError(f"No audio frames decoded from '{input_path.name}'.")

    pcm_bytes = np.concatenate(frames, axis=-1).astype(np.int16, copy=False).tobytes()
    if not pcm_bytes:
        raise EmptyAudioError(f"Decoded audio stream is empty for '{input_path.name}'.")

    with wave.open(str(output_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(target_sr)
        wf.writeframes(pcm_bytes)

    logger.debug(f"Decoded audio via PyAV fallback -> {output_wav}")
    return True


def _pcm_bytes_to_mono_floats(raw_frames: bytes, sampwidth: int, nchannels: int) -> list[float]:
    """Decode 8/16/24/32-bit PCM bytes into mono float samples in [-1.0, 1.0]."""
    if sampwidth == 1:
        samples = [(b - 128) / 128.0 for b in raw_frames]
    elif sampwidth == 2:
        arr = array.array("h")
        arr.frombytes(raw_frames)
        samples = [v / 32768.0 for v in arr]
    elif sampwidth == 3:
        samples = []
        for idx in range(0, len(raw_frames) - 2, 3):
            val = int.from_bytes(raw_frames[idx : idx + 3], byteorder="little", signed=True)
            samples.append(val / 8388608.0)
    elif sampwidth == 4:
        arr_i32 = array.array("i")
        arr_i32.frombytes(raw_frames)
        samples = [v / 2147483648.0 for v in arr_i32]
    else:
        raise UnsupportedAudioFormatError(f"Unsupported PCM sample width: {sampwidth * 8}-bit")

    if nchannels == 1:
        return samples

    mono: list[float] = []
    usable = len(samples) - (len(samples) % nchannels)
    for idx in range(0, usable, nchannels):
        mono.append(sum(samples[idx : idx + nchannels]) / float(nchannels))
    return mono


def _resample_linear(samples: list[float], src_sr: int, dst_sr: int) -> list[float]:
    if src_sr == dst_sr or len(samples) < 2:
        return samples
    out_len = max(1, int(round(len(samples) * (dst_sr / float(src_sr)))))
    ratio = (len(samples) - 1) / float(max(1, out_len - 1))
    out: list[float] = []
    for i in range(out_len):
        pos = i * ratio
        lo = int(pos)
        hi = min(lo + 1, len(samples) - 1)
        frac = pos - lo
        out.append(samples[lo] * (1.0 - frac) + samples[hi] * frac)
    return out


def _decode_wav_stdlib(input_path: Path, output_wav: Path, target_sr: int) -> bool:
    """Stdlib PCM WAV decoder/resampler fallback when FFmpeg and PyAV are absent."""
    try:
        with wave.open(str(input_path), "rb") as wf:
            nchannels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            src_sr = wf.getframerate()
            nframes = wf.getnframes()
            if nchannels < 1 or src_sr <= 0:
                raise CorruptedAudioError(f"Invalid WAV stream parameters in '{input_path.name}'.")
            if nframes == 0:
                raise EmptyAudioError(f"WAV file contains 0 audio frames: '{input_path.name}'.")
            raw_frames = wf.readframes(nframes)
    except (EmptyAudioError, CorruptedAudioError, UnsupportedAudioFormatError):
        raise
    except (wave.Error, EOFError) as exc:
        raise CorruptedAudioError(f"Corrupted or non-PCM WAV file '{input_path.name}': {exc}") from exc

    expected_bytes = nframes * nchannels * sampwidth
    if len(raw_frames) < min(expected_bytes, nchannels * sampwidth):
        raise CorruptedAudioError(f"Truncated WAV data in '{input_path.name}'.")

    mono = _pcm_bytes_to_mono_floats(raw_frames, sampwidth, nchannels)
    if not mono:
        raise EmptyAudioError(f"No samples decoded from WAV '{input_path.name}'.")

    if src_sr != target_sr:
        mono = _resample_linear(mono, src_sr, target_sr)

    pcm16 = array.array(
        "h",
        (max(-32768, min(32767, int(round(s * 32767.0)))) for s in mono),
    )
    with wave.open(str(output_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(target_sr)
        wf.writeframes(pcm16.tobytes())

    logger.debug(f"Decoded WAV via stdlib fallback -> {output_wav}")
    return True


def _decode_to_pcm16_wav(
    input_path: Path,
    raw_wav_path: Path,
    detected_format: str,
    target_sr: int,
) -> None:
    ffmpeg_present = shutil.which("ffmpeg") is not None
    if ffmpeg_present and _decode_via_ffmpeg(input_path, raw_wav_path, target_sr):
        return

    if _decode_via_pyav(input_path, raw_wav_path, target_sr):
        return

    if detected_format == "wav" and _decode_wav_stdlib(input_path, raw_wav_path, target_sr):
        return

    if ffmpeg_present:
        raise CorruptedAudioError(f"Failed to decode audio file '{input_path.name}'.")

    raise AudioBackendUnavailableError(
        f"Cannot decode '{detected_format}' audio: neither ffmpeg CLI nor PyAV (av) is installed.",
        code="decoder_unavailable",
        retryable=False,
    )


def _analyze_and_normalize_wav(
    raw_wav_path: Path,
    output_wav_path: Path,
    *,
    source_path: Path,
    detected_format: str,
    cfg: AudioConfig,
) -> AudioMetadata:
    """
    Validate decoded 16 kHz mono WAV duration, compute signal energy & speech-activity metrics,
    detect silence, and apply gentle non-destructive peak normalization when appropriate.
    """
    with wave.open(str(raw_wav_path), "rb") as wf:
        sr = wf.getframerate()
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        nframes = wf.getnframes()
        raw_bytes = wf.readframes(nframes)

    if sr <= 0 or channels != 1 or sampwidth != 2:
        raise CorruptedAudioError(f"Unexpected decoded WAV format ({sr}Hz, ch={channels}, sw={sampwidth}).")

    pcm_arr = array.array("h")
    pcm_arr.frombytes(raw_bytes)
    n_samples = len(pcm_arr)
    if n_samples == 0:
        raise EmptyAudioError(f"Decoded audio contains 0 samples: '{source_path.name}'.")

    duration_secs = n_samples / float(sr)
    if duration_secs < cfg.min_duration_secs:
        raise AudioDurationError(
            f"Audio duration ({duration_secs:.2f}s) is below minimum ({cfg.min_duration_secs:.2f}s).",
            code="audio_too_short",
        )
    if duration_secs > cfg.max_duration_secs:
        raise AudioDurationError(
            f"Audio duration ({duration_secs:.2f}s) exceeds maximum ({cfg.max_duration_secs:.2f}s).",
            code="audio_too_long",
        )

    floats = [v / 32768.0 for v in pcm_arr]
    mean_dc = sum(floats) / float(n_samples)
    if abs(mean_dc) > 1e-4:
        floats = [s - mean_dc for s in floats]

    peak = max(abs(s) for s in floats)
    rms = math.sqrt(sum(s * s for s in floats) / float(n_samples))
    rms_db = 20.0 * math.log10(rms) if rms > 1e-12 else -120.0

    # 20 ms frame activity ratio (at -45 dBFS or slightly above silence floor)
    frame_len = max(1, int(sr * 0.02))
    frame_threshold = max(10.0 ** (cfg.silence_rms_db / 20.0), 10.0 ** (-45.0 / 20.0))
    active_frames = 0
    total_frames = 0
    for start in range(0, n_samples, frame_len):
        chunk = floats[start : start + frame_len]
        if not chunk:
            continue
        total_frames += 1
        frame_rms = math.sqrt(sum(s * s for s in chunk) / float(len(chunk)))
        if frame_rms >= frame_threshold:
            active_frames += 1

    active_frame_ratio = (active_frames / float(total_frames)) if total_frames else 0.0
    is_silent = (rms_db < cfg.silence_rms_db) or (peak < 1e-4)
    has_speech = (not is_silent) and (active_frame_ratio > 0.0)

    # Gentle peak normalization for quiet audible audio (never amplify pure silence or clip)
    target_peak = 10.0 ** (cfg.target_peak_db / 20.0)
    normalized = False
    gain_db = 0.0
    final_floats = floats
    if cfg.normalize and (not is_silent) and (0.0 < peak < target_peak * 0.85):
        gain = min(target_peak / peak, 10.0)
        gain_db = round(20.0 * math.log10(gain), 2)
        final_floats = [max(-1.0, min(1.0, s * gain)) for s in floats]
        normalized = True

    output_wav_path.parent.mkdir(parents=True, exist_ok=True)
    if normalized or abs(mean_dc) > 1e-4 or raw_wav_path.resolve() != output_wav_path.resolve():
        out_pcm = array.array(
            "h",
            (max(-32768, min(32767, int(round(s * 32767.0)))) for s in final_floats),
        )
        with wave.open(str(output_wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(out_pcm.tobytes())

    return AudioMetadata(
        source_path=str(source_path),
        detected_format=detected_format,
        sample_rate=sr,
        channels=1,
        duration_secs=round(duration_secs, 3),
        sample_count=n_samples,
        rms_db=round(rms_db, 2),
        peak_amplitude=round(peak, 4),
        active_frame_ratio=round(active_frame_ratio, 3),
        is_silent=is_silent,
        has_speech=has_speech,
        normalized=normalized,
        gain_db=gain_db,
    )


def preprocess_audio(
    audio_path: str | Path,
    output_path: str | Path | None = None,
    *,
    config: AudioConfig | None = None,
) -> PreprocessedAudio:
    """
    Validate, detect format, decode, resample to 16 kHz mono WAV, check duration/silence,
    and gently normalize an input audio file.
    """
    cfg = config or get_audio_config()
    src = Path(audio_path)
    detected_format = detect_audio_format(src)

    probed_duration = _probe_duration_secs(src, detected_format)
    if probed_duration is not None:
        if probed_duration < cfg.min_duration_secs:
            raise AudioDurationError(
                f"Audio duration ({probed_duration:.2f}s) is below minimum ({cfg.min_duration_secs:.2f}s).",
                code="audio_too_short",
            )
        if probed_duration > cfg.max_duration_secs:
            raise AudioDurationError(
                f"Audio duration ({probed_duration:.2f}s) exceeds maximum ({cfg.max_duration_secs:.2f}s).",
                code="audio_too_long",
            )

    owns_temp = output_path is None
    if output_path is None:
        fd, tmp_name = tempfile.mkstemp(prefix=f"{src.stem}_16k_", suffix=".wav")
        os.close(fd)
        dest_wav = Path(tmp_name)
    else:
        dest_wav = Path(output_path)

    with tempfile.TemporaryDirectory(prefix="aurastream_decode_") as tmp_dir:
        raw_wav = Path(tmp_dir) / "decoded_raw.wav"
        try:
            _decode_to_pcm16_wav(src, raw_wav, detected_format, cfg.sample_rate)
            metadata = _analyze_and_normalize_wav(
                raw_wav,
                dest_wav,
                source_path=src,
                detected_format=detected_format,
                cfg=cfg,
            )
        except Exception:
            if owns_temp:
                dest_wav.unlink(missing_ok=True)
            raise

    logger.info(
        f"Preprocessed '{src.name}' (fmt={metadata.detected_format}, dur={metadata.duration_secs}s, "
        f"rms={metadata.rms_db}dBFS, silent={metadata.is_silent}, norm={metadata.normalized})"
    )
    return PreprocessedAudio(wav_path=dest_wav, metadata=metadata, is_temp=owns_temp)


@contextlib.contextmanager
def prepared_wav16k(
    audio_path: str | Path,
    *,
    config: AudioConfig | None = None,
) -> Iterator[PreprocessedAudio]:
    """Context manager that preprocesses audio into a temporary WAV and guarantees cleanup."""
    prep = preprocess_audio(audio_path, output_path=None, config=config)
    try:
        yield prep
    finally:
        prep.cleanup()


def convert_audio_to_wav16k(input_path: str | Path, output_path: str | Path | None = None) -> Path:
    """
    Converts any supported input audio file (WAV, MP3, OGG/Opus, M4A, etc.) to
    16kHz mono 16-bit PCM WAV. Preserved public signature for backward compatibility.
    """
    src = Path(input_path)
    target = Path(output_path) if output_path is not None else src.with_name(f"{src.stem}_16k.wav")
    prep = preprocess_audio(src, output_path=target)
    return prep.wav_path


# ---------------------------------------------------------------------------
# Whisper model loading & STT execution
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=2)
def _load_whisper_model(
    model_name: str,
    device: str,
    compute_type: str,
    download_root: str | None,
    local_files_only: bool,
):
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise STTInitializationError(
            "faster-whisper package is not installed.",
            retryable=False,
        ) from exc

    logger.info(
        f"Loading faster-whisper model '{model_name}' "
        f"(device={device}, compute_type={compute_type}, root={download_root or 'default'})..."
    )
    try:
        kwargs = {
            "model_size_or_path": model_name,
            "device": device,
            "compute_type": compute_type,
            "local_files_only": local_files_only,
        }
        if download_root:
            kwargs["download_root"] = download_root
        model = WhisperModel(**kwargs)
        logger.info("faster-whisper model loaded successfully.")
        return model
    except FileNotFoundError as exc:
        raise ModelWeightsNotFoundError(
            f"Whisper model weights not found for '{model_name}': {exc}"
        ) from exc
    except Exception as exc:
        msg = str(exc)
        lowered = msg.lower()
        if any(tok in lowered for tok in ("local_files_only", "cannot find the requested files", "model.bin", "weights")):
            raise ModelWeightsNotFoundError(
                f"Whisper model weights unavailable for '{model_name}': {exc}"
            ) from exc
        raise STTInitializationError(
            f"Failed to initialize Whisper model '{model_name}' on {device}/{compute_type}: {exc}",
            retryable=False,
        ) from exc


def get_whisper_model(
    *,
    model_name: str | None = None,
    device: str | None = None,
    compute_type: str | None = None,
    download_root: str | None = None,
    local_files_only: bool | None = None,
):
    """Returns the cached faster-whisper model instance."""
    cfg = get_audio_config()
    resolved_device = _resolve_device(device or cfg.whisper_device)
    resolved_compute = _resolve_compute_type(compute_type or cfg.whisper_compute_type, resolved_device)
    return _load_whisper_model(
        model_name or cfg.whisper_model,
        resolved_device,
        resolved_compute,
        download_root if download_root is not None else cfg.hf_home,
        cfg.whisper_local_files_only if local_files_only is None else local_files_only,
    )


get_whisper_model.cache_clear = _load_whisper_model.cache_clear  # type: ignore[attr-defined]


def _run_whisper_sync(
    model,
    wav_path: Path,
    language: str | None,
) -> tuple[list[TranscriptSegment], str | None, float | None]:
    raw_segments, info = model.transcribe(
        str(wav_path),
        beam_size=5,
        language=language,
        task="transcribe",
        vad_filter=True,
    )
    segments: list[TranscriptSegment] = []
    for seg in raw_segments:
        avg_lp = getattr(seg, "avg_logprob", None)
        no_sp = getattr(seg, "no_speech_prob", None)
        conf = round(max(0.0, min(1.0, math.exp(avg_lp))), 4) if isinstance(avg_lp, (int, float)) else None
        segments.append(
            TranscriptSegment(
                start=round(float(getattr(seg, "start", 0.0)), 3),
                end=round(float(getattr(seg, "end", 0.0)), 3),
                text=str(getattr(seg, "text", "")).strip(),
                avg_logprob=round(float(avg_lp), 4) if isinstance(avg_lp, (int, float)) else None,
                no_speech_prob=round(float(no_sp), 4) if isinstance(no_sp, (int, float)) else None,
                confidence=conf,
            )
        )
    detected_lang = getattr(info, "language", None) if info is not None else language
    lang_prob = getattr(info, "language_probability", None) if info is not None else None
    if isinstance(lang_prob, (int, float)):
        lang_prob = round(float(lang_prob), 4)
    return segments, detected_lang, lang_prob


def transcribe_audio_detailed(
    audio_path: str | Path,
    *,
    language: str | None = None,
    timeout_secs: float | None = None,
    raise_on_error: bool = False,
) -> TranscriptionResult:
    """
    Preprocess and transcribe an audio file using faster-whisper, returning structured
    transcript text, detected language, confidence, segment timestamps, and audio metadata.
    """
    cfg = get_audio_config()
    lang_arg = resolve_whisper_language(language)
    effective_timeout = cfg.transcribe_timeout_secs if timeout_secs is None else timeout_secs

    try:
        with prepared_wav16k(audio_path, config=cfg) as prep:
            meta = prep.metadata

            if meta.is_silent or not meta.has_speech:
                logger.info(
                    f"Skipping STT for silent audio '{Path(audio_path).name}' "
                    f"(rms={meta.rms_db}dBFS, dur={meta.duration_secs}s)."
                )
                return TranscriptionResult(
                    status="silent",
                    transcript="",
                    language=None,
                    duration_secs=meta.duration_secs,
                    audio_metadata=meta,
                    model=cfg.whisper_model,
                    device=cfg.whisper_device,
                    compute_type=cfg.whisper_compute_type,
                    error_code="silent_audio",
                    error_message="Audio is silent or below speech energy threshold.",
                    retryable=False,
                )

            model = get_whisper_model(
                model_name=cfg.whisper_model,
                device=cfg.whisper_device,
                compute_type=cfg.whisper_compute_type,
                download_root=cfg.hf_home,
                local_files_only=cfg.whisper_local_files_only,
            )

            if effective_timeout > 0:
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    future = pool.submit(_run_whisper_sync, model, prep.wav_path, lang_arg)
                    try:
                        segments, detected_lang, lang_prob = future.result(timeout=effective_timeout)
                    except concurrent.futures.TimeoutError as exc:
                        raise TranscriptionTimeoutError(
                            f"Transcription timed out after {effective_timeout:.1f}s for '{Path(audio_path).name}'."
                        ) from exc
            else:
                segments, detected_lang, lang_prob = _run_whisper_sync(model, prep.wav_path, lang_arg)

            parts = [s.text for s in segments if s.text]
            full_transcript = " ".join(parts).strip()
            confs = [s.confidence for s in segments if s.confidence is not None]
            overall_conf = round(sum(confs) / len(confs), 4) if confs else None

            if not full_transcript:
                logger.info(f"STT detected insufficient speech in '{Path(audio_path).name}' ({detected_lang}).")
                return TranscriptionResult(
                    status="insufficient_speech",
                    transcript="",
                    language=detected_lang,
                    language_probability=lang_prob,
                    confidence=overall_conf,
                    segments=segments,
                    duration_secs=meta.duration_secs,
                    audio_metadata=meta,
                    model=cfg.whisper_model,
                    device=cfg.whisper_device,
                    compute_type=cfg.whisper_compute_type,
                    error_code="insufficient_speech",
                    error_message="No intelligible speech detected in audio.",
                    retryable=False,
                )

            logger.info(
                f"Transcribed audio ({detected_lang}, conf={overall_conf}, dur={meta.duration_secs}s): "
                f"'{full_transcript}'"
            )
            return TranscriptionResult(
                status="ok",
                transcript=full_transcript,
                language=detected_lang,
                language_probability=lang_prob,
                confidence=overall_conf,
                segments=segments,
                duration_secs=meta.duration_secs,
                audio_metadata=meta,
                model=cfg.whisper_model,
                device=cfg.whisper_device,
                compute_type=cfg.whisper_compute_type,
            )

    except AudioProcessingError as exc:
        logger.error(f"Audio processing error [{exc.code}] for '{audio_path}': {exc}")
        if raise_on_error:
            raise
        status = "empty" if isinstance(exc, EmptyAudioError) else "error"
        return TranscriptionResult(
            status=status,
            transcript="",
            language=None,
            model=cfg.whisper_model,
            device=cfg.whisper_device,
            compute_type=cfg.whisper_compute_type,
            error_code=exc.code,
            error_message=str(exc),
            retryable=exc.retryable,
        )
    except Exception as exc:
        logger.error(f"Unexpected STT failure for '{audio_path}': {exc}", exc_info=True)
        wrapped = AudioProcessingError(f"STT transcription failed: {exc}", code="stt_runtime_error", retryable=True)
        if raise_on_error:
            raise wrapped from exc
        return TranscriptionResult(
            status="error",
            transcript="",
            language=None,
            model=cfg.whisper_model,
            device=cfg.whisper_device,
            compute_type=cfg.whisper_compute_type,
            error_code="stt_runtime_error",
            error_message=str(exc),
            retryable=True,
        )


def _raise_for_failed_result(result: TranscriptionResult) -> None:
    code = result.error_code or "audio_error"
    msg = result.error_message or "Audio processing failed."
    mapping = {
        "file_not_found": AudioFileNotFoundError,
        "unsupported_format": UnsupportedAudioFormatError,
        "corrupted_audio": CorruptedAudioError,
        "empty_audio": EmptyAudioError,
        "missing_model_weights": ModelWeightsNotFoundError,
        "stt_init_error": STTInitializationError,
        "transcription_timeout": TranscriptionTimeoutError,
    }
    if code in mapping:
        raise mapping[code](msg)
    if code in {"audio_too_short", "audio_too_long", "invalid_duration"}:
        raise AudioDurationError(msg, code=code)
    if code in {"backend_unavailable", "decoder_unavailable"}:
        raise AudioBackendUnavailableError(msg, code=code, retryable=result.retryable)
    raise AudioProcessingError(msg, code=code, retryable=result.retryable)


def transcribe_audio(
    audio_path: str | Path,
    *,
    language: str | None = None,
) -> Tuple[str, str | None]:
    """
    Transcribes audio file to text using faster-whisper.
    Returns:
        (transcript_text, detected_language)
    Silent or insufficient-speech audio returns ("", detected_language) cleanly;
    invalid/corrupted/empty inputs and backend failures raise AudioProcessingError.
    """
    result = transcribe_audio_detailed(audio_path, language=language, raise_on_error=False)
    if result.status in {"ok", "silent", "insufficient_speech"}:
        return result.transcript, result.language
    _raise_for_failed_result(result)
    return "", None  # unreachable
