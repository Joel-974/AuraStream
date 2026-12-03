"""
CrisisMMD local dataset loader and preprocessor for AuraStream Module 2.
Loads local JSON annotation files without automatic large downloads.
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple

from preprocessing.config import SUPPORTED_TASKS
from preprocessing.text_cleaner import clean_text


def load_local_crisismmd_split(
    file_path: Path,
    task: str = "humanitarian",
) -> Tuple[List[Dict], Dict]:
    """
    Load and preprocess a local CrisisMMD JSON split file.

    Returns:
        (cleaned_records, stats)
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(
            f"CrisisMMD dataset file not found at '{path}'. "
            "Please provide a valid local path or run classification/dataset_inspection.py."
        )

    with open(path, "r", encoding="utf-8") as f:
        raw_records = json.load(f)

    if not isinstance(raw_records, list):
        raise ValueError("Dataset JSON must be a list of record objects.")

    if len(raw_records) > 0:
        sample = raw_records[0]
        if "tweet_text" not in sample and "text" not in sample:
            raise KeyError("Dataset records missing required text column ('tweet_text' or 'text').")
        if "label" not in sample:
            raise KeyError("Dataset records missing required 'label' column.")

    valid_labels = set(SUPPORTED_TASKS.get(task, []))
    seen_keys = set()
    cleaned_records: List[Dict] = []

    missing_text = 0
    missing_label = 0
    invalid_label = 0
    duplicate_rows = 0

    for rec in raw_records:
        raw_text = rec.get("tweet_text") if "tweet_text" in rec else rec.get("text")
        raw_label = rec.get("label")

        if raw_text is None or not str(raw_text).strip():
            missing_text += 1
            continue
        if raw_label is None or not str(raw_label).strip():
            missing_label += 1
            continue

        label_str = str(raw_label).strip()
        if valid_labels and label_str not in valid_labels:
            invalid_label += 1
            continue

        cleaned = clean_text(str(raw_text))
        if not cleaned:
            missing_text += 1
            continue

        # Prefer stable source identifier (tweet_id) for deduplication;
        # fall back to cleaned_text only when tweet_id is unavailable.
        tweet_id_str = str(rec.get("tweet_id") or "").strip()
        dedup_key = ("id", tweet_id_str) if tweet_id_str else ("text", cleaned)
        if dedup_key in seen_keys:
            duplicate_rows += 1
            continue
        seen_keys.add(dedup_key)

        cleaned_records.append({
            "tweet_id": tweet_id_str,
            "event_name": rec.get("event_name", ""),
            "original_text": str(raw_text),
            "cleaned_text": cleaned,
            "label": label_str,
        })

    stats = {
        "total_raw": len(raw_records),
        "valid_cleaned": len(cleaned_records),
        "missing_text": missing_text,
        "missing_label": missing_label,
        "invalid_label": invalid_label,
        "duplicate_rows": duplicate_rows,
    }
    return cleaned_records, stats
