"""
scripts/check_models.py - Phase 0 verification script.

Checks:
  (a) Ollama is reachable
  (b) gemma3n:e2b has vision capability; falls back to gemma3:4b if not
  (c) faster-whisper (multilingual "small") can transcribe a sample audio

Usage:
    python scripts/check_models.py [--audio path/to/audio.wav]
    python scripts/check_models.py --ollama-url http://localhost:11434
"""
from __future__ import annotations

import argparse
import io
import os
import sys
import tempfile
import time
import urllib.request
import warnings
from pathlib import Path

# Suppress HuggingFace symlink warning on Windows (no symlink support without
# Developer Mode - caching still works fine in degraded mode).
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# Force UTF-8 output on Windows consoles that default to cp1252.
if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "buffer"):
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _banner(title: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")
    sys.stdout.flush()


def _ok(msg: str) -> None:
    print(f"  [OK]   {msg}")
    sys.stdout.flush()


def _warn(msg: str) -> None:
    print(f"  [WARN] {msg}")
    sys.stdout.flush()


def _fail(msg: str) -> None:
    print(f"  [FAIL] {msg}")
    sys.stdout.flush()


def _info(msg: str) -> None:
    print(f"  [INFO] {msg}")
    sys.stdout.flush()


# ---------------------------------------------------------------------------
# (a) Check Ollama is up
# ---------------------------------------------------------------------------

def check_ollama(base_url: str) -> bool:
    """Return True if Ollama is reachable."""
    _banner("(a) Checking Ollama availability")
    try:
        import httpx
    except ImportError:
        _fail("httpx not installed. Run: pip install httpx")
        return False

    try:
        with httpx.Client(timeout=8.0) as client:
            r = client.get(f"{base_url}/api/tags")
            r.raise_for_status()
        _ok(f"Ollama is UP at {base_url}  (HTTP {r.status_code})")
        data = r.json()
        models = [m["name"] for m in data.get("models", [])]
        if models:
            _info(f"Local models pulled: {', '.join(models)}")
        else:
            _warn("No models pulled yet (fine for Phase 0).")
        return True
    except Exception as exc:
        _fail(f"Cannot reach Ollama at {base_url}: {exc}")
        _info("Start Ollama with:  ollama serve")
        return False


# ---------------------------------------------------------------------------
# (b) Check vision capability; fall back to gemma3:4b
# ---------------------------------------------------------------------------

PREFERRED_VLM = "gemma3n:e2b"
FALLBACK_VLM  = "gemma3:4b"


def _show_model(base_url: str, model: str) -> dict | None:
    """Call POST /api/show for a model. Returns parsed JSON or None."""
    import httpx
    try:
        with httpx.Client(timeout=15.0) as client:
            r = client.post(f"{base_url}/api/show", json={"model": model})
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.json()
    except Exception as exc:
        _warn(f"/api/show for '{model}' raised: {exc}")
        return None


def _has_vision(show_data: dict) -> bool:
    """Return True if the model reports 'vision' in its capabilities list."""
    return "vision" in show_data.get("capabilities", [])


def check_vlm(base_url: str) -> str:
    """
    Determines which VLM to use. Returns the chosen model name.
    Priority: gemma3n:e2b (if vision) -> gemma3:4b (fallback).
    """
    _banner("(b) Checking Vision-Language Model (VLM)")

    # --- Try preferred model -------------------------------------------------
    _info(f"Querying Ollama for '{PREFERRED_VLM}' ...")
    data = _show_model(base_url, PREFERRED_VLM)

    if data is None:
        _warn(f"'{PREFERRED_VLM}' is NOT pulled locally.")
        _info(f"Pull it with:  ollama pull {PREFERRED_VLM}")
    else:
        caps = data.get("capabilities", [])
        _info(f"'{PREFERRED_VLM}' capabilities: {caps}")
        if _has_vision(data):
            _ok(f"'{PREFERRED_VLM}' supports VISION -- using this as VLM.")
            return PREFERRED_VLM
        else:
            _warn(
                f"'{PREFERRED_VLM}' does NOT report vision capability. "
                f"Falling back to '{FALLBACK_VLM}'."
            )

    # --- Try fallback --------------------------------------------------------
    _info(f"Querying Ollama for '{FALLBACK_VLM}' ...")
    data2 = _show_model(base_url, FALLBACK_VLM)

    if data2 is None:
        _warn(f"'{FALLBACK_VLM}' is NOT pulled locally either.")
        _info(f"Pull it with:  ollama pull {FALLBACK_VLM}")
        _warn("No LLM available -- worker will skip extraction until a model is pulled.")
        return FALLBACK_VLM

    caps2 = data2.get("capabilities", [])
    _info(f"'{FALLBACK_VLM}' capabilities: {caps2}")
    if _has_vision(data2):
        _ok(f"'{FALLBACK_VLM}' supports VISION -- using as VLM.")
    else:
        _ok(f"'{FALLBACK_VLM}' is available (text-only). Will be used for text extraction.")
        _warn("Image captioning unavailable until a vision model is pulled.")

    return FALLBACK_VLM


# ---------------------------------------------------------------------------
# (c) Transcription with faster-whisper
# ---------------------------------------------------------------------------

SAMPLE_AUDIO_URL = "https://www.soundhelix.com/examples/mp3/SoundHelix-Song-1.mp3"

# Try these compute types in order until one works (guards against OOM on
# machines with limited RAM or no AVX2 support).
_COMPUTE_TYPE_CANDIDATES = ["int8", "float32"]


def _download_sample(dest: Path) -> bool:
    """Download a short public sample audio clip. Returns True on success."""
    try:
        _info("Downloading sample audio from SoundHelix ...")
        urllib.request.urlretrieve(SAMPLE_AUDIO_URL, dest)
        _ok(f"Downloaded to {dest}")
        return True
    except Exception as exc:
        _fail(f"Could not download sample audio: {exc}")
        return False


def check_whisper(audio_path: Path | None) -> bool:
    """
    Load faster-whisper 'small' multilingual model and transcribe audio.
    Tries int8 first, falls back to float32 if memory allocation fails.
    """
    _banner("(c) Checking faster-whisper STT (multilingual 'small')")

    # --- Import guard --------------------------------------------------------
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        _fail("faster_whisper not installed. Run:  pip install faster-whisper")
        return False

    # --- Resolve audio file --------------------------------------------------
    if audio_path is None:
        repo_root  = Path(__file__).resolve().parent.parent
        sample_dir = repo_root / "data" / "sample_audio"
        candidates = (
            list(sample_dir.glob("*.wav")) +
            list(sample_dir.glob("*.mp3")) +
            list(sample_dir.glob("*.ogg"))
        )
        if candidates:
            audio_path = candidates[0]
            _info(f"Using local sample audio: {audio_path}")
        else:
            tmp_dir    = Path(tempfile.mkdtemp())
            audio_path = tmp_dir / "sample.mp3"
            if not _download_sample(audio_path):
                return False
    else:
        if not audio_path.exists():
            _fail(f"Provided audio file does not exist: {audio_path}")
            return False
        _info(f"Using provided audio: {audio_path}")

    # --- Load model (with compute_type fallback) -----------------------------
    _info("Loading faster-whisper 'small' multilingual model ...")
    _info("  (First run downloads ~460 MB from HuggingFace -- please wait)")

    model = None
    used_compute_type = None

    for compute_type in _COMPUTE_TYPE_CANDIDATES:
        _info(f"  Trying compute_type='{compute_type}' ...")
        t0 = time.perf_counter()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = WhisperModel("small", device="cpu", compute_type=compute_type)
            load_time = time.perf_counter() - t0
            used_compute_type = compute_type
            _ok(f"Model loaded in {load_time:.1f}s  (compute_type={compute_type})")
            break
        except Exception as exc:
            _warn(f"  compute_type='{compute_type}' failed: {exc}")
            model = None

    if model is None:
        _fail("Could not load faster-whisper model with any compute type.")
        _info("Try installing a newer ctranslate2:  pip install --upgrade ctranslate2")
        return False

    # --- Transcribe ----------------------------------------------------------
    _info(f"Transcribing '{audio_path.name}' ...")
    t1 = time.perf_counter()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            segments, info = model.transcribe(
                str(audio_path),
                beam_size=5,
                language=None,      # multilingual auto-detection
                vad_filter=True,
            )
            # Materialise the lazy generator
            text_parts = [seg.text for seg in segments]
        transcript = " ".join(text_parts).strip()
    except Exception as exc:
        _fail(f"Transcription failed: {exc}")
        return False

    xscribe_time = time.perf_counter() - t1
    _ok(f"Transcription completed in {xscribe_time:.1f}s")
    _ok(f"Detected language : '{info.language}' (probability={info.language_probability:.2f})")
    if transcript:
        preview = transcript[:200] + ("..." if len(transcript) > 200 else "")
        _ok(f"Transcript preview: {preview}")
    else:
        _warn("Transcript is empty (sample may be non-speech / music -- that is fine).")

    return True


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="AuraStream Phase 0 -- model verification")
    parser.add_argument(
        "--ollama-url",
        default=os.getenv("OLLAMA_URL", "http://localhost:11434"),
        help="Ollama base URL (default: http://localhost:11434)",
    )
    parser.add_argument(
        "--audio",
        type=Path,
        default=None,
        help="Path to a local audio file for STT test (optional)",
    )
    args = parser.parse_args()

    results: dict[str, bool] = {}

    # (a) Ollama reachable?
    ollama_ok = check_ollama(args.ollama_url)
    results["ollama_up"] = ollama_ok

    # (b) VLM selection
    if ollama_ok:
        chosen_vlm = check_vlm(args.ollama_url)
        results["vlm_chosen"] = True
    else:
        chosen_vlm = None
        results["vlm_chosen"] = False
        _warn("Skipping VLM check -- Ollama is not reachable.")

    # (c) faster-whisper
    whisper_ok = check_whisper(args.audio)
    results["whisper_ok"] = whisper_ok

    # --- Summary -------------------------------------------------------------
    _banner("Phase 0 --- Summary")
    for key, val in results.items():
        icon = "[PASS]" if val else "[FAIL]"
        print(f"  {icon}  {key}")

    if chosen_vlm:
        print(f"\n  [VLM]  Active model for this session: {chosen_vlm}")

    all_ok = all(results.values())
    if all_ok:
        _ok("All checks passed -- ready to proceed to Phase 1.")
        return 0
    else:
        _warn("Some checks failed. Review output above and fix before proceeding.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
