"""
Unit tests for Module 2 local CrisisMMD dataset loader (`preprocessing/dataset_loader.py`).
"""

import json
import pytest
from preprocessing.dataset_loader import load_local_crisismmd_split


def test_valid_crisismmd_loading_and_dedup(tmp_path):
    sample_file = tmp_path / "sample.json"
    records = [
        {"tweet_id": 1, "tweet_text": "Bridge collapsed in flood!", "label": "infrastructure_and_utility_damage"},
        {"tweet_id": 2, "tweet_text": "Bridge collapsed in flood!", "label": "infrastructure_and_utility_damage"},
        {"tweet_id": 2, "tweet_text": "Bridge collapsed in flood!", "label": "infrastructure_and_utility_damage"},
        {"tweet_id": 3, "tweet_text": "", "label": "not_humanitarian"},
        {"tweet_id": 4, "tweet_text": "Need water", "label": ""},
    ]
    sample_file.write_text(json.dumps(records), encoding="utf-8")

    cleaned, stats = load_local_crisismmd_split(sample_file, task="humanitarian")
    # tweet_id 1 and tweet_id 2 have identical text but different IDs -> both retained;
    # repeated tweet_id 2 -> discarded as duplicate.
    assert len(cleaned) == 2
    assert stats["total_raw"] == 5
    assert stats["valid_cleaned"] == 2
    assert stats["duplicate_rows"] == 1
    assert stats["missing_text"] == 1
    assert stats["missing_label"] == 1


def test_missing_columns_raises(tmp_path):
    bad_file = tmp_path / "bad.json"
    bad_file.write_text(json.dumps([{"wrong_col": "hello"}]), encoding="utf-8")
    with pytest.raises(KeyError):
        load_local_crisismmd_split(bad_file)


def test_invalid_dataset_path_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_local_crisismmd_split(tmp_path / "does_not_exist.json")
