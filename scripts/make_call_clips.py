"""
scripts/make_call_clips.py — Generate synthetic phone-effect call audio clips.

Uses `edge-tts` (Indian English neural voices, varied speaking rates) plus
`ffmpeg` (8 kHz resample, 300-3400 Hz telephone band-pass, light pink noise,
16-bit mono PCM WAV) and writes ground-truth metadata to `data/calls/scripts.json`.

Requires: `pip install edge-tts` and `ffmpeg` on PATH.

Usage:
  python scripts/make_call_clips.py [--out-dir data/calls] [--only call_01_flood.wav]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CallClipSpec:
    filename: str
    voice: str
    rate: str
    noise_amplitude: float
    incident_type: str
    script: str


CALL_CLIPS: tuple[CallClipSpec, ...] = (
    CallClipSpec(
        filename="call_01_flood.wav",
        voice="en-IN-NeerjaNeural",
        rate="+10%",
        noise_amplitude=0.004,
        incident_type="flood",
        script=(
            "Hello, water has entered the ground floor near Aluva market. "
            "Four people including an elderly woman are trapped on the terrace, "
            "please send a rescue boat."
        ),
    ),
    CallClipSpec(
        filename="call_02_landslide.wav",
        voice="en-IN-PrabhatNeural",
        rate="+5%",
        noise_amplitude=0.006,
        incident_type="landslide",
        script=(
            "Please help, there has been a landslide near Mundakkai in Wayanad. "
            "Two houses are buried and some people are trapped. "
            "The road is blocked, we need rescue teams and an ambulance."
        ),
    ),
    CallClipSpec(
        filename="call_03_fire.wav",
        voice="en-IN-NeerjaExpressiveNeural",
        rate="+15%",
        noise_amplitude=0.003,
        incident_type="fire",
        script=(
            "There is a big fire in a godown near Kalamassery. "
            "Thick black smoke is spreading towards the houses. "
            "Please send fire engines fast, people are running out of their homes."
        ),
    ),
    CallClipSpec(
        filename="call_04_road_accident.wav",
        voice="en-IN-PrabhatNeural",
        rate="+12%",
        noise_amplitude=0.008,
        incident_type="accident",
        script=(
            "Accident on NH-66 near Cherthala. A KSRTC bus hit a lorry. "
            "Many passengers are injured and some are bleeding. "
            "We need ambulances immediately."
        ),
    ),
    CallClipSpec(
        filename="call_05_boat_capsize.wav",
        voice="en-IN-NeerjaNeural",
        rate="-5%",
        noise_amplitude=0.005,
        incident_type="accident",
        script=(
            "A tourist boat has capsized in the backwaters near Kumarakom. "
            "About ten people are in the water. "
            "Please send the rescue boat and police quickly."
        ),
    ),
    CallClipSpec(
        filename="call_06_tree_fall.wav",
        voice="en-IN-PrabhatNeural",
        rate="+0%",
        noise_amplitude=0.007,
        incident_type="other",
        script=(
            "Heavy rain since morning, and a big tree has fallen on a house at "
            "Peringavu in Thrissur. An old man is stuck inside. "
            "Please send the fire force."
        ),
    ),
)


def synthesize_phone_clip(spec: CallClipSpec, out_dir: Path) -> Path:
    """Synthesize a single phone-effect 8 kHz 16-bit mono WAV clip."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_wav = out_dir / spec.filename

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_mp3 = Path(tmp_dir) / f"{Path(spec.filename).stem}.mp3"

        tts_cmd = [
            sys.executable,
            "-m",
            "edge_tts",
            "--voice",
            spec.voice,
            f"--rate={spec.rate}",
            "--text",
            spec.script,
            "--write-media",
            str(tmp_mp3),
        ]
        subprocess.run(tts_cmd, check=True)

        filter_complex = (
            "[0:a]aresample=8000,highpass=f=300,lowpass=f=3400[voice];"
            "[voice][1:a]amix=inputs=2:duration=first:normalize=0[out]"
        )
        ffmpeg_cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(tmp_mp3),
            "-f",
            "lavfi",
            "-i",
            f"anoisesrc=color=pink:amplitude={spec.noise_amplitude}:sample_rate=8000",
            "-filter_complex",
            filter_complex,
            "-map",
            "[out]",
            "-ac",
            "1",
            "-ar",
            "8000",
            "-c:a",
            "pcm_s16le",
            str(out_wav),
        ]
        subprocess.run(ffmpeg_cmd, check=True)

    return out_wav


def write_scripts_manifest(out_dir: Path) -> Path:
    """Write `scripts.json` mapping filename -> {script, incident_type}."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        spec.filename: {
            "script": spec.script,
            "incident_type": spec.incident_type,
        }
        for spec in CALL_CLIPS
    }
    manifest_path = out_dir / "scripts.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic phone-effect call WAV clips")
    parser.add_argument("--out-dir", default="data/calls", help="Target directory (default: data/calls)")
    parser.add_argument("--only", default=None, help="Generate only a specific filename")
    parser.add_argument("--manifest-only", action="store_true", help="Only write scripts.json")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    manifest_path = write_scripts_manifest(out_dir)
    print(f"Wrote manifest: {manifest_path}")

    if args.manifest_only:
        return

    targets = [s for s in CALL_CLIPS if not args.only or s.filename == args.only]
    if not targets:
        raise SystemExit(f"No clip spec matching --only {args.only!r}")

    for spec in targets:
        out_wav = synthesize_phone_clip(spec, out_dir)
        print(
            f"Generated {out_wav} "
            f"(voice={spec.voice}, rate={spec.rate}, noise={spec.noise_amplitude})"
        )


if __name__ == "__main__":
    main()
