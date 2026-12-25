"""Unit and artifact verification tests for AuraStream Authenticity Phase 4 baselines."""

from __future__ import annotations

import json
from pathlib import Path

from authenticity.config import MANIFESTS_DIR
from authenticity.metrics import compute_classification_metrics


def test_compute_classification_metrics_shapes():
    res = compute_classification_metrics(
        y_true=[0, 1, 1, 0, 2, 2],
        y_pred=[0, 1, 0, 0, 2, 1],
        label_names=["a", "b", "c"],
    )
    assert 0.0 <= res["accuracy"] <= 1.0
    assert 0.0 <= res["macro_f1"] <= 1.0
    assert len(res["confusion_matrix"]) == 3
    assert len(res["confusion_matrix"][0]) == 3


def test_phase4_eval_manifests_present_and_valid():
    expected = [
        "eval_pheme_rumour.json",
        "eval_pheme_veracity.json",
        "eval_crisismmd_informative_text.json",
        "eval_crisismmd_damage_image.json",
        "eval_crisismmd_informative_image.json",
    ]
    for fname in expected:
        p = MANIFESTS_DIR / fname
        assert p.is_file(), f"Missing eval manifest: {p}"
        data = json.loads(p.read_text(encoding="utf-8"))
        assert "test_metrics" in data
        assert "confusion_matrix" in data["test_metrics"]
        assert "macro_f1" in data["test_metrics"]
