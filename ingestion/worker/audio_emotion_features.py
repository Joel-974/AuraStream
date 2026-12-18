"""
ingestion/worker/audio_emotion_features.py — Acoustic preprocessing & feature extraction
for Emergency Speech Emotion Recognition (SER).

Reuses `ingestion.worker.transcribe.preprocess_audio` for format validation, decoding,
16 kHz mono 16-bit PCM standardization, silence detection, and temp-file cleanup.
Extracts deterministic Log-Mel spectrograms (for CNN) and MFCC + delta summary
features (for SVM / Random Forest) using NumPy and SciPy.
"""
from __future__ import annotations

import wave
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from scipy.fft import dct

from ingestion.worker.transcribe import (
    AudioMetadata,
    AudioProcessingError,
    EmptyAudioError,
    get_audio_config,
    prepared_wav16k,
)

EMOTION_LABELS: tuple[str, ...] = ("angry", "drunk", "painful", "stressful")

FEATURE_CONFIG: dict[str, Any] = {
    "sample_rate": 16000,
    "n_fft": 512,
    "win_length": 400,   # 25 ms at 16 kHz
    "hop_length": 160,   # 10 ms at 16 kHz
    "n_mels": 64,
    "fmin": 50.0,
    "fmax": 8000.0,
    "n_mfcc": 20,
    "max_frames": 400,   # 4.0 seconds at 100 fps
    "pre_emphasis": 0.97,
}


def load_pcm16_wav_samples(wav_path: str | Path) -> tuple[np.ndarray, int]:
    """Load a mono/stereo 16-bit PCM WAV file as float32 samples in [-1.0, 1.0]."""
    path = Path(wav_path)
    with wave.open(str(path), "rb") as wf:
        nchannels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        nframes = wf.getnframes()
        if sampwidth != 2:
            raise AudioProcessingError(
                f"Expected 16-bit PCM WAV, got {sampwidth * 8}-bit in '{path.name}'.",
                code="unsupported_pcm_width",
            )
        if nframes == 0:
            raise EmptyAudioError(f"WAV file contains 0 frames: '{path.name}'.")
        raw = wf.readframes(nframes)

    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if nchannels > 1:
        usable = len(samples) - (len(samples) % nchannels)
        samples = samples[:usable].reshape(-1, nchannels).mean(axis=1)
    return samples, sr


def preprocess_to_waveform(
    audio_path: str | Path,
    *,
    target_sr: int = 16000,
    min_duration_secs: float = 0.25,
    max_duration_secs: float = 30.0,
) -> tuple[np.ndarray, int, AudioMetadata]:
    """
    Validate, detect format, decode, standardize to 16 kHz mono 16-bit PCM via existing
    `prepared_wav16k`, and return `(float32_waveform, sample_rate, metadata)`.
    """
    cfg = replace(
        get_audio_config(),
        sample_rate=target_sr,
        min_duration_secs=min_duration_secs,
        max_duration_secs=max_duration_secs,
    )
    with prepared_wav16k(audio_path, config=cfg) as prep:
        samples, sr = load_pcm16_wav_samples(prep.wav_path)
        return samples, sr, prep.metadata


def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def _mel_to_hz(mel: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def build_mel_filterbank(
    *,
    sr: int = 16000,
    n_fft: int = 512,
    n_mels: int = 64,
    fmin: float = 50.0,
    fmax: float = 8000.0,
) -> np.ndarray:
    """Create a Slaney-area-normalized triangular Mel filterbank `(n_mels, n_fft // 2 + 1)`."""
    n_freqs = n_fft // 2 + 1
    mel_points = np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2)
    hz_points = _mel_to_hz(mel_points)
    fft_freqs = np.linspace(0.0, sr / 2.0, n_freqs)

    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(n_mels):
        f_left, f_center, f_right = hz_points[m], hz_points[m + 1], hz_points[m + 2]
        if f_center > f_left:
            left_slope = (fft_freqs - f_left) / (f_center - f_left)
        else:
            left_slope = np.zeros_like(fft_freqs)
        if f_right > f_center:
            right_slope = (f_right - fft_freqs) / (f_right - f_center)
        else:
            right_slope = np.zeros_like(fft_freqs)
        tri = np.maximum(0.0, np.minimum(left_slope, right_slope))
        enorm = 2.0 / max(f_right - f_left, 1e-8)
        fb[m] = (tri * enorm).astype(np.float32)
    return fb


_MEL_FB_CACHE: dict[tuple[int, int, int, float, float], np.ndarray] = {}


def _get_mel_fb(cfg: dict[str, Any]) -> np.ndarray:
    key = (
        int(cfg["sample_rate"]),
        int(cfg["n_fft"]),
        int(cfg["n_mels"]),
        float(cfg["fmin"]),
        float(cfg["fmax"]),
    )
    if key not in _MEL_FB_CACHE:
        _MEL_FB_CACHE[key] = build_mel_filterbank(
            sr=key[0], n_fft=key[1], n_mels=key[2], fmin=key[3], fmax=key[4]
        )
    return _MEL_FB_CACHE[key]


def compute_log_mel_spectrogram(
    samples: np.ndarray,
    config: dict[str, Any] | None = None,
) -> np.ndarray:
    """
    Compute Log-Mel spectrogram of shape `(n_mels, n_frames)` from 16 kHz mono float32 audio.
    """
    cfg = config or FEATURE_CONFIG
    x = np.asarray(samples, dtype=np.float32).flatten()
    if x.size == 0:
        raise EmptyAudioError("Cannot extract features from empty waveform.")

    pre_emph = float(cfg.get("pre_emphasis", 0.97))
    if pre_emph > 0.0 and x.size > 1:
        x = np.concatenate(([x[0]], x[1:] - pre_emph * x[:-1]))

    win_len = int(cfg["win_length"])
    hop_len = int(cfg["hop_length"])
    n_fft = int(cfg["n_fft"])

    if x.size < win_len:
        x = np.pad(x, (0, win_len - x.size), mode="constant")

    n_frames = 1 + (x.size - win_len) // hop_len
    strides = (x.strides[0] * hop_len, x.strides[0])
    frames = np.lib.stride_tricks.as_strided(x, shape=(n_frames, win_len), strides=strides).copy()
    window = np.hanning(win_len).astype(np.float32)
    frames *= window[None, :]

    spec = np.fft.rfft(frames, n=n_fft, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)

    mel_fb = _get_mel_fb(cfg)
    mel_spec = np.matmul(mel_fb, power.T)
    log_mel = np.log(np.maximum(mel_spec, 1e-10)).astype(np.float32)
    return log_mel


def pad_or_crop_spectrogram(log_mel: np.ndarray, max_frames: int = 400) -> np.ndarray:
    """Standardize `(n_mels, n_frames)` spectrogram to `(n_mels, max_frames)` with per-utterance CMVN."""
    n_mels, n_frames = log_mel.shape
    mean = float(np.mean(log_mel))
    std = float(np.std(log_mel)) + 1e-6
    norm = (log_mel - mean) / std
    if n_frames == max_frames:
        return norm.astype(np.float32)
    if n_frames > max_frames:
        start = (n_frames - max_frames) // 2
        return norm[:, start : start + max_frames].astype(np.float32)
    out = np.zeros((n_mels, max_frames), dtype=np.float32)
    out[:, :n_frames] = norm
    return out


def _delta(feat: np.ndarray, width: int = 2) -> np.ndarray:
    """Compute regression delta along axis=1 for `(dim, n_frames)`."""
    if feat.shape[1] < 2:
        return np.zeros_like(feat)
    padded = np.pad(feat, ((0, 0), (width, width)), mode="edge")
    denom = 2.0 * sum(n * n for n in range(1, width + 1))
    out = np.zeros_like(feat, dtype=np.float32)
    for n in range(1, width + 1):
        out += n * (padded[:, width + n : width + n + feat.shape[1]] - padded[:, width - n : width - n + feat.shape[1]])
    return (out / denom).astype(np.float32)


def extract_mfcc_summary(
    samples: np.ndarray,
    config: dict[str, Any] | None = None,
) -> np.ndarray:
    """
    Extract utterance-level 128-dim acoustic feature vector:
    - 20 MFCCs (mean, std) -> 40
    - 20 Δ-MFCCs (mean, std) -> 40
    - 20 ΔΔ-MFCCs (mean, std) -> 40
    - Log-energy (mean, std), ZCR (mean, std), Spectral centroid (mean, std), Spectral rolloff (mean, std) -> 8
    """
    cfg = config or FEATURE_CONFIG
    n_mfcc = int(cfg["n_mfcc"])
    log_mel = compute_log_mel_spectrogram(samples, cfg)
    mfcc = dct(log_mel, type=2, axis=0, norm="ortho")[:n_mfcc, :].astype(np.float32)
    d1 = _delta(mfcc)
    d2 = _delta(d1)

    # Frame-level waveform / spectral descriptors
    x = np.asarray(samples, dtype=np.float32).flatten()
    win_len = int(cfg["win_length"])
    hop_len = int(cfg["hop_length"])
    n_fft = int(cfg["n_fft"])
    sr = int(cfg["sample_rate"])

    if x.size < win_len:
        x = np.pad(x, (0, win_len - x.size), mode="constant")
    n_frames = 1 + (x.size - win_len) // hop_len
    strides = (x.strides[0] * hop_len, x.strides[0])
    frames = np.lib.stride_tricks.as_strided(x, shape=(n_frames, win_len), strides=strides)

    frame_energy = np.log(np.mean(frames ** 2, axis=1) + 1e-10)
    zcr = np.mean(np.abs(np.diff(np.signbit(frames), axis=1)), axis=1).astype(np.float32)

    window = np.hanning(win_len).astype(np.float32)
    mag = np.abs(np.fft.rfft(frames * window[None, :], n=n_fft, axis=1)).astype(np.float32)
    freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1, dtype=np.float32)
    mag_sum = np.sum(mag, axis=1) + 1e-8
    centroid = np.sum(mag * freqs[None, :], axis=1) / mag_sum

    cumsum = np.cumsum(mag, axis=1)
    rolloff_thresh = 0.85 * cumsum[:, -1:]
    rolloff_idx = np.argmax(cumsum >= rolloff_thresh, axis=1)
    rolloff = freqs[rolloff_idx]

    stats = [
        np.mean(mfcc, axis=1),
        np.std(mfcc, axis=1),
        np.mean(d1, axis=1),
        np.std(d1, axis=1),
        np.mean(d2, axis=1),
        np.std(d2, axis=1),
        np.array(
            [
                float(np.mean(frame_energy)),
                float(np.std(frame_energy)),
                float(np.mean(zcr)),
                float(np.std(zcr)),
                float(np.mean(centroid)) / (sr / 2.0),
                float(np.std(centroid)) / (sr / 2.0),
                float(np.mean(rolloff)) / (sr / 2.0),
                float(np.std(rolloff)) / (sr / 2.0),
            ],
            dtype=np.float32,
        ),
    ]
    return np.concatenate(stats).astype(np.float32)


def augment_waveform(
    samples: np.ndarray,
    *,
    rng: np.random.Generator,
    snr_db_range: tuple[float, float] = (15.0, 25.0),
    gain_range: tuple[float, float] = (0.75, 1.25),
) -> np.ndarray:
    """
    Apply controlled volume scaling and additive Gaussian noise for noisy
    emergency-call robustness. Intended strictly for training data augmentation.
    """
    x = np.asarray(samples, dtype=np.float32).copy()
    gain = float(rng.uniform(*gain_range))
    x *= gain

    sig_power = float(np.mean(x ** 2)) + 1e-10
    snr_db = float(rng.uniform(*snr_db_range))
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=x.shape).astype(np.float32)
    return np.clip(x + noise, -1.0, 1.0).astype(np.float32)
