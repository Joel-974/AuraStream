"""
Confidence calibration (Temperature Scaling), ECE, AUROC, and 3-way uncertainty
outcome gating (consistent | suspicious | inconclusive) for Phase 5.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import brier_score_loss, roc_auc_score


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Fit scalar temperature T > 0 on validation logits by minimizing NLL."""
    logits_t = torch.tensor(val_logits, dtype=torch.float32)
    labels_t = torch.tensor(val_labels, dtype=torch.long)
    log_temp = nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.LBFGS([log_temp], lr=0.05, max_iter=50)
    criterion = nn.CrossEntropyLoss()

    def _closure():
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(min=0.05, max=10.0)
        loss = criterion(logits_t / temp, labels_t)
        loss.backward()
        return loss

    optimizer.step(_closure)
    return float(torch.exp(log_temp).clamp(min=0.05, max=10.0).item())


def softmax_with_temperature(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / max(temperature, 1e-4)
    scaled = scaled - np.max(scaled, axis=-1, keepdims=True)
    exp = np.exp(scaled)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) over top-class confidence."""
    confidences = np.max(probs, axis=-1)
    predictions = np.argmax(probs, axis=-1)
    accuracies = (predictions == labels).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (confidences > lo) & (confidences <= hi) if i > 0 else (confidences >= lo) & (confidences <= hi)
        if np.any(mask):
            bin_acc = float(np.mean(accuracies[mask]))
            bin_conf = float(np.mean(confidences[mask]))
            ece += (np.sum(mask) / n) * abs(bin_acc - bin_conf)
    return float(ece)


def compute_calibration_and_ranking(
    logits: np.ndarray,
    labels: Sequence[int],
    temperature: float,
) -> dict[str, Any]:
    y_true = np.asarray(labels, dtype=np.int64)
    probs_raw = softmax_with_temperature(logits, 1.0)
    probs_cal = softmax_with_temperature(logits, temperature)

    out: dict[str, Any] = {
        "temperature": float(temperature),
        "ece_before": compute_ece(probs_raw, y_true),
        "ece_after": compute_ece(probs_cal, y_true),
    }
    if probs_cal.shape[1] == 2 and len(np.unique(y_true)) == 2:
        p1 = probs_cal[:, 1]
        out["auroc"] = float(roc_auc_score(y_true, p1))
        out["brier_before"] = float(brier_score_loss(y_true, probs_raw[:, 1]))
        out["brier_after"] = float(brier_score_loss(y_true, p1))
    return out


def predictive_entropy(probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-8, 1.0)
    return -np.sum(p * np.log(p), axis=-1)


def assess_consistency_outcome(
    *,
    prob_consistent: float,
    prob_suspicious: float,
    entropy: float,
    epistemic_std: float,
    cosine_similarity: float | None,
    has_text: bool,
    has_image: bool,
    conf_threshold: float = 0.65,
    entropy_threshold: float = 0.60,
    std_threshold: float = 0.12,
) -> dict[str, Any]:
    """
    Map calibrated probabilities + uncertainty into 'consistent', 'suspicious', or 'inconclusive'.
    Never claims that consistency proves absolute truth.
    """
    modalities_used = []
    if has_text:
        modalities_used.append("text")
    if has_image:
        modalities_used.append("image")

    max_prob = max(prob_consistent, prob_suspicious)
    reasons: list[str] = []

    if not has_text or not has_image:
        reasons.append("MISSING_MODALITY_INCONCLUSIVE")
        outcome = "inconclusive"
    elif entropy > entropy_threshold or epistemic_std > std_threshold or max_prob < conf_threshold:
        reasons.append("HIGH_UNCERTAINTY_ABSTAIN")
        outcome = "inconclusive"
    elif prob_suspicious >= prob_consistent:
        reasons.append("MULTIMODAL_MISMATCH_OR_MANIPULATION_SIGNAL")
        outcome = "suspicious"
    else:
        reasons.append("CROSS_MODAL_EVIDENCE_CONSISTENT")
        outcome = "consistent"

    return {
        "consistency_outcome": outcome,
        "prob_consistent": round(float(prob_consistent), 4),
        "prob_suspicious": round(float(prob_suspicious), 4),
        "predictive_entropy": round(float(entropy), 4),
        "epistemic_std": round(float(epistemic_std), 4),
        "cosine_similarity": round(float(cosine_similarity), 4) if cosine_similarity is not None else None,
        "modalities_used": modalities_used,
        "reason_codes": reasons,
        "epistemic_note": (
            "Image-text consistency assesses cross-modal alignment and multimedia-use cues only; "
            "it does not independently prove whether a disaster claim is factually true."
        ),
    }
