"""
Dataset loaders for CrisisMMD v2.0 and PHEME 9-Event.
Strictly preserves provenance and never fabricates authenticity labels.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Optional

from tqdm import tqdm

from authenticity.cleaning import clean_disaster_text, compute_normalized_text_hash, repair_mojibake
from authenticity.config import (
    RAW_CRISISMDD_DIR,
    RAW_CRISISMDD_HUMANITARIAN_DIR,
    RAW_DATA_DIR,
    RAW_PHEME_DIR,
)
from authenticity.hashing import inspect_image
from authenticity.schemas import UnifiedAuthenticityRecord


def _resolve_crisismmd_root() -> Optional[Path]:
    for candidate in [
        RAW_CRISISMDD_DIR / "CrisisMMD_v2.0",
        RAW_CRISISMDD_DIR,
    ]:
        if (candidate / "data_image").is_dir() or (candidate / "annotations").is_dir():
            return candidate
    return None


def _load_crisismmd_aux_maps(crisismmd_root: Path) -> dict[str, dict[str, str]]:
    """
    Load informative and damage_severity annotations keyed by image_id from
    data/raw/{informative,damage}/*.json or CrisisMMD_v2.0/annotations/*.tsv.
    """
    aux_by_image: dict[str, dict[str, str]] = {}
    for task in ("informative", "damage"):
        task_dir = RAW_DATA_DIR / task
        if task_dir.is_dir():
            for split in ("train", "dev", "test"):
                jp = task_dir / f"{split}.json"
                if jp.is_file():
                    for row in json.loads(jp.read_text(encoding="utf-8")):
                        img_id = str(row.get("image_id") or "").strip()
                        lbl = str(row.get("label") or "").strip()
                        if img_id and lbl:
                            aux_by_image.setdefault(img_id, {})[task] = lbl

    ann_dir = crisismmd_root / "annotations"
    if not ann_dir.is_dir():
        return aux_by_image

    for tsv_path in sorted(ann_dir.glob("*.tsv")):
        with open(tsv_path, "r", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                img_id = str(row.get("image_id") or "").strip()
                if not img_id:
                    continue
                entry = aux_by_image.setdefault(img_id, {})
                for key in ("text_info", "image_info", "text_human", "image_human", "image_damage"):
                    val = (row.get(key) or "").strip()
                    if val:
                        entry[key] = val
    return aux_by_image


def load_crisismmd(
    *,
    humanitarian_dir: Path = RAW_CRISISMDD_HUMANITARIAN_DIR,
    crisismmd_root: Optional[Path] = None,
    verify_images: bool = True,
) -> list[UnifiedAuthenticityRecord]:
    """
    Load CrisisMMD v2.0 humanitarian splits and enrich with local data_image/ & TSV annotations.
    `authenticity_label` is ALWAYS None (CrisisMMD has no authenticity ground truth).
    """
    root = crisismmd_root or _resolve_crisismmd_root()
    aux_map = _load_crisismmd_aux_maps(root) if root is not None else {}

    records: list[UnifiedAuthenticityRecord] = []
    for split in ("train", "dev", "test"):
        json_path = humanitarian_dir / f"{split}.json"
        if not json_path.is_file():
            continue
        rows = json.loads(json_path.read_text(encoding="utf-8"))
        for row in tqdm(rows, desc=f"CrisisMMD {split}", leave=False):
            tweet_id = str(row.get("tweet_id") or "").strip()
            image_id = str(row.get("image_id") or "").strip()
            event_name = str(row.get("event_name") or "unknown").strip()
            raw_text = row.get("tweet_text") or ""
            repaired_text = repair_mojibake(raw_text)
            cleaned_text = clean_disaster_text(raw_text)
            text_hash = compute_normalized_text_hash(raw_text)

            rel_img = str(row.get("image_path") or "").strip()
            img_abs: Optional[Path] = (root / rel_img) if (root is not None and rel_img) else None

            img_exists = False
            img_w = img_h = None
            img_phash = None
            if img_abs is not None and verify_images:
                audit = inspect_image(img_abs)
                img_exists = audit.exists and audit.valid
                img_w = audit.width
                img_h = audit.height
                img_phash = audit.phash
            elif img_abs is not None and img_abs.is_file():
                img_exists = True

            modalities: list[Any] = []
            if cleaned_text:
                modalities.append("text")
            if img_exists:
                modalities.append("image")

            aux_entry = dict(aux_map.get(image_id, {}))
            aux_entry["humanitarian"] = str(row.get("label") or "").strip()

            records.append(
                UnifiedAuthenticityRecord(
                    sample_id=f"crisismmd:{image_id or tweet_id}",
                    source_dataset="crisismmd",
                    source_split_original=split,
                    event_id=event_name,
                    source_post_id=tweet_id or None,
                    image_id=image_id or None,
                    text_raw=repaired_text,
                    text_clean=cleaned_text,
                    image_path=str(img_abs) if img_abs else rel_img or None,
                    image_exists=img_exists,
                    image_width=img_w,
                    image_height=img_h,
                    image_phash=img_phash,
                    text_hash=text_hash,
                    modalities_present=modalities,
                    rumour_label=None,
                    veracity_label=None,  # Strict: CrisisMMD has NO veracity/authenticity labels
                    consistency_label=None,  # Strict: co-occurring tweet pair != verified consistency
                    disaster_aux=aux_entry,
                    original_label_raw={
                        "humanitarian": row.get("label"),
                        "co_occurring_tweet_pair": bool(cleaned_text and img_exists),
                        **aux_map.get(image_id, {}),
                    },
                    is_synthetic=False,
                )
            )
    return records


def _resolve_pheme_veracity(annotation: dict[str, Any], is_rumour: bool) -> Optional[str]:
    """
    Standard PHEME veracity mapping (Kochkina et al. / Zubiaga et al.):
      - non-rumour -> None (veracity is only defined for rumour threads)
      - rumour with misinformation=0 & true=1 -> 'true'
      - rumour with misinformation=1 & true=0 -> 'false'
      - otherwise -> 'unverified'
    """
    if not is_rumour:
        return None
    misinfo = annotation.get("misinformation")
    true_flag = annotation.get("true")
    m = str(misinfo) if misinfo is not None else None
    t = str(true_flag) if true_flag is not None else None
    if m == "0" and t == "1":
        return "true"
    if m == "1" and t == "0":
        return "false"
    return "unverified"


def load_pheme(pheme_root: Path = RAW_PHEME_DIR) -> list[UnifiedAuthenticityRecord]:
    """Load PHEME 9-Event threads from `all-rnr-annotated-threads`."""
    threads_root = pheme_root / "all-rnr-annotated-threads"
    if not threads_root.is_dir():
        # Fallback if extracted directly
        threads_root = pheme_root

    event_dirs = sorted(
        p for p in threads_root.iterdir()
        if p.is_dir() and not p.name.startswith(".") and p.name != "__MACOSX"
    )

    records: list[UnifiedAuthenticityRecord] = []
    for event_dir in event_dirs:
        event_name = event_dir.name
        for category_dir_name, is_rumour in (("rumours", True), ("non-rumours", False)):
            cat_dir = event_dir / category_dir_name
            if not cat_dir.is_dir():
                continue
            for thread_dir in sorted(p for p in cat_dir.iterdir() if p.is_dir() and not p.name.startswith(".")):
                tid = thread_dir.name
                src_dir = thread_dir / "source-tweets"
                if not src_dir.is_dir():
                    src_dir = thread_dir / "source-tweet"
                src_files = [
                    f for f in (src_dir.glob("*.json") if src_dir.is_dir() else [])
                    if not f.name.startswith(".")
                ]
                if not src_files:
                    continue
                tweet_obj = json.loads(src_files[0].read_text(encoding="utf-8", errors="replace"))
                raw_text = tweet_obj.get("text") or tweet_obj.get("full_text") or ""
                repaired_text = repair_mojibake(raw_text)
                cleaned_text = clean_disaster_text(raw_text)
                text_hash = compute_normalized_text_hash(raw_text)

                ann_path = thread_dir / "annotation.json"
                ann = json.loads(ann_path.read_text(encoding="utf-8")) if ann_path.is_file() else {}
                veracity_label = _resolve_pheme_veracity(ann, is_rumour=is_rumour)

                user_id = str((tweet_obj.get("user") or {}).get("id_str") or (tweet_obj.get("user") or {}).get("id") or "")

                records.append(
                    UnifiedAuthenticityRecord(
                        sample_id=f"pheme:{tid}",
                        source_dataset="pheme",
                        source_split_original=None,
                        event_id=event_name,
                        source_post_id=str(tweet_obj.get("id_str") or tid),
                        image_id=None,
                        author_or_outlet_id=user_id or None,
                        text_raw=repaired_text,
                        text_clean=cleaned_text,
                        image_path=None,
                        image_exists=False,
                        modalities_present=["text"] if cleaned_text else [],
                        text_hash=text_hash,
                        rumour_label="rumour" if is_rumour else "non-rumour",
                        veracity_label=veracity_label,  # type: ignore[arg-type]
                        consistency_label=None,
                        disaster_aux={},
                        original_label_raw={
                            "category": category_dir_name,
                            "is_rumour": ann.get("is_rumour"),
                            "misinformation": ann.get("misinformation"),
                            "true": ann.get("true"),
                        },
                        is_synthetic=False,
                    )
                )
    return records
