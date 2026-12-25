"""Unit and integration tests for AuraStream Authenticity Verification Phase 3 & 4 data pipeline."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from authenticity.cleaning import clean_disaster_text, compute_normalized_text_hash, repair_mojibake
from authenticity.hashing import inspect_image
from authenticity.loaders import load_crisismmd, load_pheme
from authenticity.schemas import UnifiedAuthenticityRecord
from authenticity.splitter import audit_splits, split_grouped_records


def test_mojibake_repair_and_text_hash_dedup():
    raw_a = "RT @Cal_OES: We\u00e2\u20ac\u2122re capturing wildfire info https://t.co/abc123"
    raw_b = "@otheruser We’re capturing wildfire info https://t.co/xyz999"
    assert "We're" in repair_mojibake(raw_a)
    assert "We're" in repair_mojibake(raw_b)
    assert compute_normalized_text_hash(raw_a) == compute_normalized_text_hash(raw_b)
    cleaned = clean_disaster_text(raw_a)
    assert "rt " not in cleaned
    assert "http" not in cleaned


def test_image_inspection_valid_and_missing(tmp_path: Path):
    missing = inspect_image(tmp_path / "missing.jpg")
    assert not missing.exists and not missing.valid

    small_path = tmp_path / "small.png"
    Image.new("RGB", (32, 32), color=(255, 0, 0)).save(small_path)
    small = inspect_image(small_path)
    assert small.exists and not small.valid and small.error == "too_small:32x32"

    ok_path = tmp_path / "ok.png"
    Image.new("RGB", (128, 128), color=(10, 120, 200)).save(ok_path)
    ok = inspect_image(ok_path)
    assert ok.exists and ok.valid and ok.phash is not None


def test_leakage_resistant_event_disjoint_grouping():
    recs = [
        UnifiedAuthenticityRecord(
            sample_id=f"crisismmd:img_{i}",
            source_dataset="crisismmd",
            event_id="california_wildfires" if i < 4 else ("mexico_earthquake" if i < 8 else "hurricane_harvey"),
            source_post_id="tweet_shared" if i in (0, 4) else f"tweet_{i}",
            text_hash="hash_shared" if i in (4, 8) else f"hash_{i}",
            image_phash=f"phash_{i}",
        )
        for i in range(12)
    ]
    kept = split_grouped_records(recs, event_disjoint=True)
    # 0, 4, 8 are linked across california_wildfires (val), mexico_earthquake (test), hurricane_harvey (train)
    # Only the train-split row (8) of the bridging component is retained -> 0 event overlap & 0 hash overlap!
    assert {r.sample_id for r in kept if r.sample_id in {"crisismmd:img_0", "crisismmd:img_4", "crisismmd:img_8"}} == {"crisismmd:img_8"}

    audit = audit_splits(kept, require_event_disjoint=True)
    assert audit.leakage_free is True
    assert audit.overlap_source_post_id == {"train-val": 0, "train-test": 0, "val-test": 0}
    assert audit.overlap_text_hash == {"train-val": 0, "train-test": 0, "val-test": 0}
    assert audit.crisismmd_veracity_labels_non_null == 0
    assert audit.crisismmd_consistency_labels_non_null == 0


def test_loaders_preserve_strict_label_separation(tmp_path: Path):
    # Minimal CrisisMMD fixture
    hum_dir = tmp_path / "humanitarian"
    hum_dir.mkdir()
    img_dir = tmp_path / "cmmd" / "data_image" / "ev1"
    img_dir.mkdir(parents=True)
    img_file = img_dir / "1_0.jpg"
    Image.new("RGB", (100, 100), color=(0, 128, 255)).save(img_file)

    sample = [{
        "event_name": "ev1",
        "tweet_id": 1,
        "image_id": "1_0",
        "tweet_text": "Bridge collapsed in flood https://t.co/1",
        "image_path": "data_image/ev1/1_0.jpg",
        "label": "infrastructure_and_utility_damage",
    }]
    (hum_dir / "train.json").write_text(json.dumps(sample), encoding="utf-8")

    cmmd_recs = load_crisismmd(humanitarian_dir=hum_dir, crisismmd_root=tmp_path / "cmmd", verify_images=True)
    assert len(cmmd_recs) == 1
    assert cmmd_recs[0].veracity_label is None
    assert cmmd_recs[0].rumour_label is None
    assert cmmd_recs[0].consistency_label is None
    assert cmmd_recs[0].disaster_aux["humanitarian"] == "infrastructure_and_utility_damage"
    assert cmmd_recs[0].image_exists is True

    # Minimal PHEME fixture: rumour (false) + non-rumour (veracity=None)
    pheme_r = tmp_path / "pheme" / "all-rnr-annotated-threads" / "charliehebdo" / "rumours" / "999"
    (pheme_r / "source-tweets").mkdir(parents=True)
    (pheme_r / "source-tweets" / "999.json").write_text(
        json.dumps({"id_str": "999", "text": "Breaking rumour", "user": {"id_str": "u1"}}),
        encoding="utf-8",
    )
    (pheme_r / "annotation.json").write_text(
        json.dumps({"is_rumour": "rumour", "misinformation": 1, "true": 0}),
        encoding="utf-8",
    )
    pheme_nr = tmp_path / "pheme" / "all-rnr-annotated-threads" / "charliehebdo" / "non-rumours" / "1000"
    (pheme_nr / "source-tweets").mkdir(parents=True)
    (pheme_nr / "source-tweets" / "1000.json").write_text(
        json.dumps({"id_str": "1000", "text": "Official update", "user": {"id_str": "u2"}}),
        encoding="utf-8",
    )
    (pheme_nr / "annotation.json").write_text(json.dumps({"is_rumour": "non-rumour"}), encoding="utf-8")

    pheme_recs = load_pheme(tmp_path / "pheme")
    by_id = {r.source_post_id: r for r in pheme_recs}
    assert by_id["999"].rumour_label == "rumour"
    assert by_id["999"].veracity_label == "false"
    assert by_id["1000"].rumour_label == "non-rumour"
    assert by_id["1000"].veracity_label is None
