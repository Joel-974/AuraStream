"""
Unit tests for Image Dataset Loader and ImageDisasterClassifier pipeline.
Uses synthetic temporary files without requiring downloaded datasets or PyTorch.
"""

import json
import pytest

from multimodal.image.image_dataset import DAMAGE_LABELS, load_damage_records
from multimodal.image.image_classifier import ImageDisasterClassifier


def test_load_damage_records_valid_and_missing(tmp_path):
    img_dir = tmp_path / "data_image"
    img_dir.mkdir()
    img_file = img_dir / "sample1.jpg"
    img_file.write_bytes(b"fake-jpg-data")

    ann_file = tmp_path / "train.json"
    records = [
        {"tweet_id": 1, "image_path": "data_image/sample1.jpg", "label": "severe_damage"},
        {"tweet_id": 2, "image_path": "data_image/missing.jpg", "label": "mild_damage"},
        {"tweet_id": 3, "image_path": "data_image/sample1.jpg", "label": "not_a_damage_label"},
    ]
    ann_file.write_text(json.dumps(records), encoding="utf-8")

    valid, stats = load_damage_records(ann_file, tmp_path)
    assert len(valid) == 1
    assert valid[0]["label"] == "severe_damage"
    assert stats["total_raw"] == 3
    assert stats["valid_records"] == 1
    assert stats["missing_images"] == 1
    assert stats["invalid_labels"] == 1


def test_load_damage_records_missing_json_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_damage_records(tmp_path / "missing.json", tmp_path)


def test_image_classifier_missing_weights_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr("multimodal.image.image_classifier.MODELS_DIR", tmp_path)
    clf = ImageDisasterClassifier(weights_path=tmp_path / "nonexistent.pt")
    assert clf.is_available is False
    res = clf.predict_bytes(b"fake-jpg-bytes", filename="damage.jpg")
    assert res.status in ("model_unavailable", "invalid_input")
    assert res.predicted_label is None


def test_damage_labels_ontology():
    assert DAMAGE_LABELS == ["little_or_no_damage", "mild_damage", "severe_damage"]
