"""
tests/test_transcribe.py — Unit tests for audio preprocessing and faster-whisper STT pipeline.
"""
from __future__ import annotations

import array
import io
import math
import sys
import time
import types
import uuid
import wave
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from ingestion.worker.transcribe import (
    AudioBackendUnavailableError,
    AudioDurationError,
    AudioFileNotFoundError,
    CorruptedAudioError,
    EmptyAudioError,
    ModelWeightsNotFoundError,
    STTInitializationError,
    TranscriptionTimeoutError,
    UnsupportedAudioFormatError,
    _resolve_compute_type,
    _resolve_device,
    convert_audio_to_wav16k,
    detect_audio_format,
    get_whisper_model,
    preprocess_audio,
    prepared_wav16k,
    resolve_whisper_language,
    transcribe_audio,
    transcribe_audio_detailed,
)


def _write_tone_wav(
    path: Path,
    *,
    duration_secs: float = 1.0,
    sample_rate: int = 16000,
    channels: int = 1,
    amplitude: float = 0.25,
    freq_hz: float = 440.0,
) -> Path:
    n_frames = int(round(sample_rate * duration_secs))
    samples = array.array("h")
    for i in range(n_frames):
        val = int(round(amplitude * 32767.0 * math.sin(2.0 * math.pi * freq_hz * i / sample_rate)))
        val = max(-32768, min(32767, val))
        for _ in range(channels):
            samples.append(val)

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())
    return path


def _write_silent_wav(path: Path, *, duration_secs: float = 1.0, sample_rate: int = 16000) -> Path:
    return _write_tone_wav(path, duration_secs=duration_secs, sample_rate=sample_rate, amplitude=0.0)


@pytest.fixture(autouse=True)
def _clear_model_cache():
    get_whisper_model.cache_clear()
    yield
    get_whisper_model.cache_clear()


# ---------------------------------------------------------------------------
# 1. Format detection & validation
# ---------------------------------------------------------------------------

def test_detect_audio_formats(tmp_path: Path):
    wav_p = _write_tone_wav(tmp_path / "sample.wav", duration_secs=0.5)
    assert detect_audio_format(wav_p) == "wav"

    ogg_p = tmp_path / "voice.ogg"
    ogg_p.write_bytes(b"OggS\x00\x02" + b"\x00" * 32)
    assert detect_audio_format(ogg_p) == "ogg"

    opus_p = tmp_path / "tg_voice.oga"
    opus_p.write_bytes(b"OggS\x00\x02" + b"\x00" * 22 + b"OpusHead" + b"\x00" * 16)
    assert detect_audio_format(opus_p) == "ogg_opus"

    mp3_p = tmp_path / "clip.mp3"
    mp3_p.write_bytes(b"ID3\x03\x00" + b"\x00" * 32)
    assert detect_audio_format(mp3_p) == "mp3"

    flac_p = tmp_path / "clip.flac"
    flac_p.write_bytes(b"fLaC" + b"\x00" * 32)
    assert detect_audio_format(flac_p) == "flac"

    m4a_p = tmp_path / "clip.m4a"
    m4a_p.write_bytes(b"\x00\x00\x00\x18ftypM4A " + b"\x00" * 32)
    assert detect_audio_format(m4a_p) == "m4a"


def test_detect_invalid_empty_and_corrupted_files(tmp_path: Path):
    with pytest.raises(AudioFileNotFoundError):
        detect_audio_format(tmp_path / "does_not_exist.wav")

    empty_p = tmp_path / "empty.wav"
    empty_p.write_bytes(b"")
    with pytest.raises(EmptyAudioError):
        detect_audio_format(empty_p)

    txt_p = tmp_path / "notes.txt"
    txt_p.write_text("Flood at Aluva", encoding="utf-8")
    with pytest.raises(UnsupportedAudioFormatError):
        detect_audio_format(txt_p)

    jpg_pretend_wav = tmp_path / "fake.wav"
    jpg_pretend_wav.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 32)
    with pytest.raises(UnsupportedAudioFormatError):
        detect_audio_format(jpg_pretend_wav)

    corrupt_ogg = tmp_path / "corrupt.ogg"
    corrupt_ogg.write_bytes(b"NOT_AN_OGG_HEADER" * 4)
    with pytest.raises(CorruptedAudioError):
        detect_audio_format(corrupt_ogg)


# ---------------------------------------------------------------------------
# 2. Preprocessing: stereo->mono, resample, normalization, duration, cleanup
# ---------------------------------------------------------------------------

def test_preprocess_stereo_44k_wav_to_16k_mono_normalized(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("AUDIO_SAMPLE_RATE", "16000")
    monkeypatch.setenv("AUDIO_NORMALIZE", "true")

    src = _write_tone_wav(
        tmp_path / "stereo_quiet.wav",
        duration_secs=1.0,
        sample_rate=44100,
        channels=2,
        amplitude=0.05,
    )
    out = tmp_path / "out_16k.wav"
    prep = preprocess_audio(src, output_path=out)

    assert prep.wav_path == out
    assert out.is_file()
    assert prep.metadata.detected_format == "wav"
    assert prep.metadata.sample_rate == 16000
    assert prep.metadata.channels == 1
    assert abs(prep.metadata.duration_secs - 1.0) < 0.05
    assert prep.metadata.is_silent is False
    assert prep.metadata.has_speech is True
    assert prep.metadata.normalized is True
    assert prep.metadata.gain_db > 0.0

    with wave.open(str(out), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000


def test_preprocess_silence_detected_and_not_amplified(tmp_path: Path):
    src = _write_silent_wav(tmp_path / "silence.wav", duration_secs=0.8)
    with prepared_wav16k(src) as prep:
        temp_path = prep.wav_path
        assert temp_path.is_file()
        assert prep.metadata.is_silent is True
        assert prep.metadata.has_speech is False
        assert prep.metadata.normalized is False
        assert prep.metadata.gain_db == 0.0
    # Temp file cleaned up on context exit
    assert not temp_path.exists()


def test_preprocess_duration_limits_and_zero_frames(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("AUDIO_MIN_DURATION", "0.5")
    monkeypatch.setenv("AUDIO_MAX_DURATION", "2.0")

    short_wav = _write_tone_wav(tmp_path / "short.wav", duration_secs=0.1)
    with pytest.raises(AudioDurationError) as exc_short:
        preprocess_audio(short_wav)
    assert exc_short.value.code == "audio_too_short"

    long_wav = _write_tone_wav(tmp_path / "long.wav", duration_secs=3.0)
    with pytest.raises(AudioDurationError) as exc_long:
        preprocess_audio(long_wav)
    assert exc_long.value.code == "audio_too_long"

    zero_frame_wav = tmp_path / "zero_frames.wav"
    with wave.open(str(zero_frame_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"")
    with pytest.raises(EmptyAudioError):
        preprocess_audio(zero_frame_wav)


def test_preprocess_missing_decoder_for_non_wav(tmp_path: Path, monkeypatch):
    ogg_p = tmp_path / "voice.ogg"
    ogg_p.write_bytes(b"OggS\x00\x02" + b"\x00" * 64)

    monkeypatch.setattr("ingestion.worker.transcribe.shutil.which", lambda name: None)
    monkeypatch.setitem(sys.modules, "av", None)

    with pytest.raises(AudioBackendUnavailableError) as exc:
        preprocess_audio(ogg_p)
    assert exc.value.code == "decoder_unavailable"


def test_convert_audio_to_wav16k_preserves_signature(tmp_path: Path):
    src = _write_tone_wav(tmp_path / "call.wav", duration_secs=0.6, sample_rate=8000)
    out = convert_audio_to_wav16k(src)
    assert out == tmp_path / "call_16k.wav"
    assert out.is_file()


# ---------------------------------------------------------------------------
# 3. Whisper configuration, STT output, and failure handling
# ---------------------------------------------------------------------------

def test_language_device_and_compute_type_resolution(monkeypatch):
    monkeypatch.delenv("WHISPER_LANGUAGE", raising=False)
    assert resolve_whisper_language() == "en"
    monkeypatch.setenv("WHISPER_LANGUAGE", "auto")
    assert resolve_whisper_language() is None
    monkeypatch.setenv("WHISPER_LANGUAGE", "ml")
    assert resolve_whisper_language() == "ml"

    assert _resolve_device("cpu") == "cpu"
    assert _resolve_compute_type("auto", "cpu") == "float32"
    assert _resolve_compute_type("auto", "cuda") == "float16"
    assert _resolve_compute_type("int8", "cpu") == "int8"


def test_transcribe_silent_audio_skips_whisper(tmp_path: Path):
    silent = _write_silent_wav(tmp_path / "silent.wav", duration_secs=1.0)
    with patch("ingestion.worker.transcribe.get_whisper_model") as mock_get_model:
        res = transcribe_audio_detailed(silent)
        mock_get_model.assert_not_called()

    assert res.status == "silent"
    assert res.transcript == ""
    assert res.error_code == "silent_audio"
    assert res.retryable is False

    text, lang = transcribe_audio(silent)
    assert text == ""
    assert lang is None


def test_transcribe_audio_detailed_preserves_segments_confidence_and_language(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("WHISPER_LANGUAGE", "auto")
    monkeypatch.setenv("WHISPER_MODEL", "small")
    src = _write_tone_wav(tmp_path / "speech.wav", duration_secs=1.0, amplitude=0.3)

    fake_segments = [
        SimpleNamespace(start=0.0, end=0.55, text=" Water rising near Aluva ", avg_logprob=-0.2, no_speech_prob=0.02),
        SimpleNamespace(start=0.55, end=0.98, text=" two people trapped ", avg_logprob=-0.3, no_speech_prob=0.01),
    ]
    fake_info = SimpleNamespace(language="ml", language_probability=0.94)
    fake_model = MagicMock()
    fake_model.transcribe.return_value = (iter(fake_segments), fake_info)

    with patch("ingestion.worker.transcribe.get_whisper_model", return_value=fake_model):
        res = transcribe_audio_detailed(src)

    assert res.status == "ok"
    assert res.transcript == "Water rising near Aluva two people trapped"
    assert res.language == "ml"
    assert res.language_probability == 0.94
    assert res.confidence is not None and 0.0 < res.confidence <= 1.0
    assert len(res.segments) == 2
    assert res.segments[0].start == 0.0
    assert res.segments[0].end == 0.55
    assert res.audio_metadata is not None
    assert res.model == "small"

    # Also verify backward-compatible 2-tuple wrapper
    fake_model.transcribe.return_value = (iter(fake_segments), fake_info)
    with patch("ingestion.worker.transcribe.get_whisper_model", return_value=fake_model):
        text, lang = transcribe_audio(src)
    assert text == "Water rising near Aluva two people trapped"
    assert lang == "ml"


def test_transcribe_insufficient_speech_vs_errors(tmp_path: Path):
    src = _write_tone_wav(tmp_path / "noise.wav", duration_secs=1.0, amplitude=0.2)
    fake_model = MagicMock()
    fake_model.transcribe.return_value = (
        iter([SimpleNamespace(start=0.0, end=0.5, text="   ", avg_logprob=-1.5, no_speech_prob=0.95)]),
        SimpleNamespace(language="en", language_probability=0.6),
    )

    with patch("ingestion.worker.transcribe.get_whisper_model", return_value=fake_model):
        res = transcribe_audio_detailed(src)
    assert res.status == "insufficient_speech"
    assert res.transcript == ""
    assert res.language == "en"

    with patch("ingestion.worker.transcribe.get_whisper_model", return_value=fake_model):
        fake_model.transcribe.return_value = (iter([]), SimpleNamespace(language="en", language_probability=0.6))
        text, lang = transcribe_audio(src)
    assert text == ""
    assert lang == "en"


def test_transcribe_handles_missing_weights_init_error_and_timeout(tmp_path: Path, monkeypatch):
    src = _write_tone_wav(tmp_path / "speech.wav", duration_secs=0.8, amplitude=0.3)

    # Missing model weights
    with patch(
        "ingestion.worker.transcribe.get_whisper_model",
        side_effect=ModelWeightsNotFoundError("weights missing"),
    ):
        res_weights = transcribe_audio_detailed(src)
        assert res_weights.status == "error"
        assert res_weights.error_code == "missing_model_weights"
        assert res_weights.retryable is False
        with pytest.raises(ModelWeightsNotFoundError):
            transcribe_audio(src)

    # STT init error (e.g. missing faster-whisper)
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    res_init = transcribe_audio_detailed(src)
    assert res_init.status == "error"
    assert res_init.error_code == "stt_init_error"
    with pytest.raises(STTInitializationError):
        transcribe_audio(src)

    # Timeout handling
    def slow_transcribe(*args, **kwargs):
        time.sleep(0.3)
        return iter([]), SimpleNamespace(language="en", language_probability=0.9)

    slow_model = MagicMock()
    slow_model.transcribe.side_effect = slow_transcribe
    with patch("ingestion.worker.transcribe.get_whisper_model", return_value=slow_model):
        res_to = transcribe_audio_detailed(src, timeout_secs=0.05)
        assert res_to.status == "error"
        assert res_to.error_code == "transcription_timeout"
        assert res_to.retryable is True
        monkeypatch.setenv("AUDIO_TRANSCRIBE_TIMEOUT", "0.05")
        with pytest.raises(TranscriptionTimeoutError):
            transcribe_audio(src)


@pytest.mark.asyncio
async def test_worker_process_event_marks_non_retryable_audio_error_failed_without_sleep(tmp_path: Path):
    """Ensure worker/main.py marks corrupted/unsupported audio failed immediately without backoff sleep."""
    try:
        from ingestion.worker import main as worker_main
    except ImportError:
        pytest.skip("Worker DB/SQLAlchemy dependencies not installed in this Python environment.")

    bad_file = tmp_path / "bad.txt"
    bad_file.write_text("not audio", encoding="utf-8")

    fake_session = MagicMock()
    fake_session.execute = AsyncMock()
    fake_session.add = MagicMock()

    @asynccontextmanager
    async def fake_get_session():
        yield fake_session

    fake_bus = MagicMock()
    fake_bus.nack = AsyncMock()

    event = {
        "id": uuid.uuid4(),
        "report_id": uuid.uuid4(),
        "topic": "reports.raw",
        "attempts": 0,
        "payload": {
            "modality": "audio",
            "media_path": str(bad_file),
            "text": None,
        },
    }

    with (
        patch.object(worker_main, "get_session", fake_get_session),
        patch.object(worker_main, "event_bus", fake_bus),
        patch.object(worker_main.asyncio, "sleep", new_callable=AsyncMock) as mock_sleep,
    ):
        ok = await worker_main.process_event(event)

    assert ok is False
    fake_bus.nack.assert_awaited_once()
    assert fake_bus.nack.await_args.kwargs["max_attempts"] == 1
    mock_sleep.assert_not_awaited()



def test_preprocess_valid_mp3_and_ogg_opus_via_ffmpeg_decoder(tmp_path: Path, monkeypatch):
    """Verify MP3 and OGG/Opus Telegram voice notes preprocess cleanly via ffmpeg decode path."""
    mp3_p = tmp_path / "voice.mp3"
    mp3_p.write_bytes(b"ID3\x03\x00" + b"\x00" * 64)

    opus_p = tmp_path / "tg_voice.ogg"
    opus_p.write_bytes(b"OggS\x00\x02" + b"\x00" * 22 + b"OpusHead" + b"\x00" * 32)

    def fake_ffmpeg_decode(in_path: Path, out_wav: Path, target_sr: int) -> bool:
        _write_tone_wav(out_wav, duration_secs=0.75, sample_rate=target_sr, amplitude=0.2)
        return True

    monkeypatch.setattr("ingestion.worker.transcribe.shutil.which", lambda name: "ffmpeg" if name == "ffmpeg" else None)
    monkeypatch.setattr("ingestion.worker.transcribe._decode_via_ffmpeg", fake_ffmpeg_decode)

    prep_mp3 = preprocess_audio(mp3_p)
    try:
        assert prep_mp3.metadata.detected_format == "mp3"
        assert prep_mp3.metadata.sample_rate == 16000
        assert prep_mp3.metadata.channels == 1
    finally:
        prep_mp3.cleanup()

    prep_opus = preprocess_audio(opus_p)
    try:
        assert prep_opus.metadata.detected_format == "ogg_opus"
        assert prep_opus.metadata.sample_rate == 16000
        assert prep_opus.metadata.has_speech is True
    finally:
        prep_opus.cleanup()


def test_incorrect_extension_corrupted_wav_invalid_sample_rate_and_decode_error(tmp_path: Path, monkeypatch):
    from ingestion.worker.transcribe import get_audio_config

    # 1. Real WAV bytes with mismatched .mp3 extension -> magic-byte detection handles safely
    mismatched = _write_tone_wav(tmp_path / "actually_wav.mp3", duration_secs=0.6)
    assert detect_audio_format(mismatched) == "wav"
    with prepared_wav16k(mismatched) as prep:
        assert prep.metadata.detected_format == "wav"

    # 2. Unknown extension + non-audio bytes -> UnsupportedAudioFormatError
    bin_file = tmp_path / "random.bin"
    bin_file.write_bytes(b"\x01\x02\x03\x04" * 16)
    with pytest.raises(UnsupportedAudioFormatError):
        detect_audio_format(bin_file)

    # 3. Corrupted WAV header
    corrupt_wav = tmp_path / "broken.wav"
    corrupt_wav.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00CORRUPT")
    with pytest.raises(CorruptedAudioError):
        preprocess_audio(corrupt_wav)

    # 4. WAV with invalid 0 Hz sample rate in header
    zero_sr_wav = tmp_path / "zero_sr.wav"
    # Minimal RIFF/WAVE header with sample_rate = 0
    zero_sr_wav.write_bytes(
        b"RIFF\x28\x00\x00\x00WAVE"
        b"fmt \x10\x00\x00\x00\x01\x00\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x02\x00\x10\x00"
        b"data\x04\x00\x00\x00\x00\x00\x00\x00"
    )
    with pytest.raises(CorruptedAudioError):
        preprocess_audio(zero_sr_wav)

    # 5. Invalid AUDIO_SAMPLE_RATE env var falls back safely
    monkeypatch.setenv("AUDIO_SAMPLE_RATE", "not_a_number")
    assert get_audio_config().sample_rate == 16000
    monkeypatch.setenv("AUDIO_SAMPLE_RATE", "-500")
    assert get_audio_config().sample_rate == 8000

    # 6. Decoding failure when ffmpeg returns error and PyAV unavailable
    ogg_p = tmp_path / "bad_stream.ogg"
    ogg_p.write_bytes(b"OggS\x00\x02" + b"\x00" * 64)
    monkeypatch.setattr("ingestion.worker.transcribe.shutil.which", lambda name: "ffmpeg" if name == "ffmpeg" else None)
    monkeypatch.setattr("ingestion.worker.transcribe._decode_via_ffmpeg", lambda *args: False)
    monkeypatch.setitem(sys.modules, "av", None)
    with pytest.raises(CorruptedAudioError):
        preprocess_audio(ogg_p)


def test_transcribe_low_confidence_model_init_failure_and_runtime_exception(tmp_path: Path, monkeypatch):
    from ingestion.worker.transcribe import AudioProcessingError

    src = _write_tone_wav(tmp_path / "speech.wav", duration_secs=0.8, amplitude=0.3)

    # 1. Low-confidence transcription preserved in result
    low_conf_model = MagicMock()
    low_conf_model.transcribe.return_value = (
        iter([SimpleNamespace(start=0.0, end=0.8, text="muffled noise help", avg_logprob=-1.6, no_speech_prob=0.4)]),
        SimpleNamespace(language="en", language_probability=0.52),
    )
    with patch("ingestion.worker.transcribe.get_whisper_model", return_value=low_conf_model):
        res_low = transcribe_audio_detailed(src)
    assert res_low.status == "ok"
    assert res_low.confidence is not None and res_low.confidence < 0.3
    assert res_low.language_probability == 0.52

    # 2. WhisperModel constructor failure -> STTInitializationError
    fake_fw = types.ModuleType("faster_whisper")

    class BrokenWhisperModel:
        def __init__(self, **kwargs):
            raise RuntimeError("CUDA out of memory")

    fake_fw.WhisperModel = BrokenWhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_fw)
    get_whisper_model.cache_clear()
    res_init_err = transcribe_audio_detailed(src)
    assert res_init_err.status == "error"
    assert res_init_err.error_code == "stt_init_error"
    with pytest.raises(STTInitializationError):
        transcribe_audio(src)

    # 3. Runtime exception during model.transcribe -> stt_runtime_error (retryable)
    crashing_model = MagicMock()
    crashing_model.transcribe.side_effect = RuntimeError("internal decoder segfault")
    with patch("ingestion.worker.transcribe.get_whisper_model", return_value=crashing_model):
        res_crash = transcribe_audio_detailed(src)
        assert res_crash.status == "error"
        assert res_crash.error_code == "stt_runtime_error"
        assert res_crash.retryable is True
        with pytest.raises(AudioProcessingError):
            transcribe_audio(src)
