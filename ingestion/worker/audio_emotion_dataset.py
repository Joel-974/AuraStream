"""
ingestion/worker/audio_emotion_dataset.py — Dataset loader and speaker-independent
splitting for the Emergency Calls Speech Emotion Recognition dataset.

Raw files under `data/raw/emergency_calls/` are never modified.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

EMOTION_CODE_MAP: dict[str, str] = {
    "01": "angry",
    "02": "drunk",
    "03": "painful",
    "04": "stressful",
}

SENTENCE_CODE_MAP: dict[str, str] = {
    "01": "We need an ambulance as soon as possible.",
    "02": "Someone has been lying dead on the street.",
    "03": "A neighbor of mine is shot dead.",
    "04": "This place is on fire. Please send help.",
}

GENDER_CODE_MAP: dict[str, str] = {
    "00": "unspecified",
    "01": "female",
    "02": "male",
}

RECORDING_TYPE_MAP: dict[str, str] = {
    "01": "natural",
    "02": "synthetic",
}

DEFAULT_SPLIT_SPEAKERS: dict[str, tuple[str, ...]] = {
    "train": (
        "Speaker1",
        "Speaker2",
        "Speaker3",
        "Speaker4",
        "Speaker5",
        "Speaker6",
        "Speaker7",
        "Speaker8",
        "Speaker9",
        "Speaker10",
        "Speaker11",
        "Speaker13",
    ),
    "val": ("Speaker12", "Speaker14", "Speaker15"),
    "test": ("Speaker16", "Speaker17", "Speaker18"),
}


@dataclass(frozen=True)
class EmergencyAudioSample:
    path: Path
    emotion: str
    emotion_code: str
    sentence_code: str
    gender: str
    recording_type: str  # "natural" | "synthetic"
    speaker_id: str
    split: str  # "train" | "val" | "test"

    @property
    def is_synthetic(self) -> bool:
        return self.recording_type == "synthetic"


def parse_emergency_filename(
    wav_path: Path,
    split_speakers: dict[str, tuple[str, ...]] | None = None,
) -> EmergencyAudioSample:
    """Parse `<Emotion>_<Sentence>_<Gender>_<Type>_<Speaker>.wav` into an `EmergencyAudioSample`."""
    parts = wav_path.stem.split("_")
    if len(parts) != 5:
        raise ValueError(f"Unexpected filename format '{wav_path.name}' (expected 5 underscore parts).")

    emo_code, sent_code, gen_code, type_code, spk_num_str = parts
    if emo_code not in EMOTION_CODE_MAP:
        raise ValueError(f"Unknown emotion code '{emo_code}' in '{wav_path.name}'.")
    if type_code not in RECORDING_TYPE_MAP:
        raise ValueError(f"Unknown recording type code '{type_code}' in '{wav_path.name}'.")

    speaker_id = f"Speaker{int(spk_num_str)}"
    mapping = split_speakers or DEFAULT_SPLIT_SPEAKERS
    assigned_split = ""
    for split_name, speakers in mapping.items():
        if speaker_id in speakers:
            assigned_split = split_name
            break
    if not assigned_split:
        raise ValueError(f"Speaker '{speaker_id}' is not assigned to any split.")

    return EmergencyAudioSample(
        path=wav_path,
        emotion=EMOTION_CODE_MAP[emo_code],
        emotion_code=emo_code,
        sentence_code=sent_code,
        gender=GENDER_CODE_MAP.get(gen_code, "unspecified"),
        recording_type=RECORDING_TYPE_MAP[type_code],
        speaker_id=speaker_id,
        split=assigned_split,
    )


def load_emergency_audio_dataset(
    dataset_root: str | Path = Path("data/raw/emergency_calls"),
    split_speakers: dict[str, tuple[str, ...]] | None = None,
) -> list[EmergencyAudioSample]:
    """
    Recursively load all `.wav` samples under `dataset_root` and verify
    speaker-independent split invariants (no speaker overlap; no synthetic in val/test).
    """
    root = Path(dataset_root)
    if not root.exists():
        raise FileNotFoundError(f"Emergency audio dataset directory not found: {root}")

    wav_files = sorted(root.rglob("*.wav"))
    if not wav_files:
        raise FileNotFoundError(f"No .wav files found under: {root}")

    samples = [parse_emergency_filename(p, split_speakers=split_speakers) for p in wav_files]

    split_to_speakers: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for s in samples:
        split_to_speakers[s.split].add(s.speaker_id)
        if s.split in {"val", "test"} and s.is_synthetic:
            raise ValueError(
                f"Data leakage guard: synthetic recording '{s.path.name}' assigned to '{s.split}'."
            )

    if split_to_speakers["train"] & split_to_speakers["val"]:
        raise ValueError("Speaker overlap between train and val splits.")
    if split_to_speakers["train"] & split_to_speakers["test"]:
        raise ValueError("Speaker overlap between train and test splits.")
    if split_to_speakers["val"] & split_to_speakers["test"]:
        raise ValueError("Speaker overlap between val and test splits.")

    return samples
