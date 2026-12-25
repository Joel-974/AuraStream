"""Unit tests for AuraStream Authenticity Phase 5 multimodal fusion, calibration, and MediaEval loader."""

from __future__ import annotations

import numpy as np
import torch

from authenticity.calibration import assess_consistency_outcome, compute_ece, fit_temperature
from authenticity.mediaeval_loader import load_mediaeval2016
from authenticity.multimodal_models import ConcatFusionClassifier, CrossModalAttentionClassifier


def test_calibration_and_consistency_outcome_gate():
    logits = np.array([[2.0, -1.0], [-2.0, 2.5], [0.2, 0.3], [1.5, -1.2]], dtype=np.float32)
    labels = np.array([0, 1, 1, 0], dtype=np.int64)
    temp = fit_temperature(logits, labels)
    assert 0.05 <= temp <= 10.0
    probs = np.array([[0.9, 0.1], [0.1, 0.9], [0.45, 0.55], [0.85, 0.15]], dtype=np.float32)
    ece = compute_ece(probs, labels)
    assert 0.0 <= ece <= 1.0

    # Missing modality -> inconclusive
    res_missing = assess_consistency_outcome(
        prob_consistent=0.95,
        prob_suspicious=0.05,
        entropy=0.1,
        epistemic_std=0.01,
        cosine_similarity=None,
        has_text=True,
        has_image=False,
    )
    assert res_missing["consistency_outcome"] == "inconclusive"
    assert "MISSING_MODALITY_INCONCLUSIVE" in res_missing["reason_codes"]

    # High uncertainty -> inconclusive
    res_unc = assess_consistency_outcome(
        prob_consistent=0.52,
        prob_suspicious=0.48,
        entropy=0.69,
        epistemic_std=0.05,
        cosine_similarity=0.1,
        has_text=True,
        has_image=True,
    )
    assert res_unc["consistency_outcome"] == "inconclusive"

    # Confident suspicious -> suspicious
    res_susp = assess_consistency_outcome(
        prob_consistent=0.15,
        prob_suspicious=0.85,
        entropy=0.25,
        epistemic_std=0.02,
        cosine_similarity=-0.2,
        has_text=True,
        has_image=True,
    )
    assert res_susp["consistency_outcome"] == "suspicious"


def test_multimodal_models_handle_missing_modalities():
    for cls in (ConcatFusionClassifier, CrossModalAttentionClassifier):
        model = cls(num_classes=2)
        model.eval()
        input_ids = torch.randint(0, 100, (2, 16))
        attention_mask = torch.ones((2, 16), dtype=torch.long)
        images = torch.randn(2, 3, 224, 224)
        has_text = torch.tensor([1, 0])
        has_image = torch.tensor([0, 1])
        logits, cos_sim = model(input_ids, attention_mask, images, has_text, has_image)
        assert logits.shape == (2, 2)
        assert cos_sim.shape == (2,)


def test_mediaeval2016_loader_leakage_free():
    recs, manifest = load_mediaeval2016()
    assert len(recs) == 1103
    assert manifest["leakage_free"] is True
