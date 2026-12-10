"""
scripts/simulate_call.py — Replay local audio files from data/calls/ into POST /webhooks/call.

Usage:
  python scripts/simulate_call.py [--api http://127.0.0.1:8000] [--dir data/calls] [--rate 1]
"""
from __future__ import annotations

import argparse
import asyncio
import sys
import time
import wave
from pathlib import Path

if sys.platform == "win32":
    import io

    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import httpx

AUDIO_EXTENSIONS = {".wav", ".mp3", ".ogg", ".m4a", ".flac"}


def _wav_duration_secs(path: Path) -> float | None:
    if path.suffix.lower() != ".wav":
        return None
    try:
        with wave.open(str(path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            return round(frames / float(rate), 2) if rate else None
    except Exception:
        return None


async def run_call_simulation(
    calls_dir: Path,
    api_url: str,
    rate: float = 1.0,
    secret: str | None = None,
) -> int:
    if not calls_dir.exists():
        print(f"[INFO] Calls directory does not exist yet: {calls_dir}")
        return 0

    audio_files = sorted(
        p for p in calls_dir.iterdir()
        if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    )
    if not audio_files:
        print(f"[INFO] No audio files found in {calls_dir} ({', '.join(sorted(AUDIO_EXTENSIONS))}).")
        return 0

    endpoint = f"{api_url.rstrip('/')}/webhooks/call"
    delay = 1.0 / rate if rate > 0 else 0.0

    print("=" * 80)
    print("  [AuraStream] Simulated Voice Call Replay")
    print(f"  Endpoint : {endpoint}")
    print(f"  Audio Dir: {calls_dir} ({len(audio_files)} files)")
    print("=" * 80)

    accepted = 0
    duplicates = 0
    errors = 0

    async with httpx.AsyncClient(timeout=20.0) as client:
        for i, audio_path in enumerate(audio_files, 1):
            duration = _wav_duration_secs(audio_path)
            caller = f"+9190000003{i:02d}"
            call_id = f"sim_call_{audio_path.stem}"
            form_data = {
                "caller": caller,
                "call_id": call_id,
            }
            if duration is not None:
                form_data["duration"] = str(duration)

            headers = {}
            if secret:
                headers["X-Webhook-Secret"] = secret

            t0 = time.perf_counter()
            try:
                with open(audio_path, "rb") as fh:
                    files = {"audio": (audio_path.name, fh.read(), "audio/wav")}
                resp = await client.post(endpoint, data=form_data, files=files, headers=headers)
                lat_ms = (time.perf_counter() - t0) * 1000
                if resp.status_code == 202:
                    data = resp.json()
                    short_id = str(data["report_id"])[:8]
                    if data.get("duplicate"):
                        duplicates += 1
                        tag = "DUP"
                    else:
                        accepted += 1
                        tag = "NEW"
                    print(f"[{i:02d}/{len(audio_files):02d}] [{tag}] #{short_id} {lat_ms:5.1f}ms | {audio_path.name}")
                else:
                    errors += 1
                    print(f"[{i:02d}/{len(audio_files):02d}] [ERR {resp.status_code}] {resp.text}")
            except Exception as exc:
                errors += 1
                print(f"[{i:02d}/{len(audio_files):02d}] [FAIL] {exc}")

            if delay > 0 and i < len(audio_files):
                await asyncio.sleep(delay)

    print("-" * 80)
    print(f"Summary: accepted={accepted}, duplicates={duplicates}, errors={errors}")
    return len(audio_files)


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay audio files from data/calls/ into /webhooks/call")
    parser.add_argument("--api", default="http://127.0.0.1:8000", help="Base API URL")
    parser.add_argument("--dir", default="data/calls", help="Directory containing call audio files")
    parser.add_argument("--rate", type=float, default=1.0, help="Calls per second")
    parser.add_argument("--secret", default=None, help="Optional X-Webhook-Secret header")
    args = parser.parse_args()

    asyncio.run(
        run_call_simulation(
            calls_dir=Path(args.dir),
            api_url=args.api,
            rate=args.rate,
            secret=args.secret,
        )
    )


if __name__ == "__main__":
    main()
