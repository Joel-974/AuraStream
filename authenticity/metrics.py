"""Evaluation metrics and reproducible artifact saving for Phase 4 baselines."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def set_reproducible_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    label_names: Sequence[str],
) -> dict[str, Any]:
    """Compute Accuracy, Macro/Weighted Precision, Recall, F1, per-class report, and Confusion Matrix."""
    labels_idx = list(range(len(label_names)))
    acc = float(accuracy_score(y_true, y_pred))
    prec_macro = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    prec_w = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    rec_w = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    f1_w = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=labels_idx).tolist()
    report = classification_report(
        y_true,
        y_pred,
        labels=labels_idx,
        target_names=list(label_names),
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": acc,
        "precision_macro": prec_macro,
        "recall_macro": rec_macro,
        "macro_f1": f1_macro,
        "precision_weighted": prec_w,
        "recall_weighted": rec_w,
        "weighted_f1": f1_w,
        "label_names": list(label_names),
        "confusion_matrix": cm,
        "per_class": {name: report[name] for name in label_names if name in report},
    }


def save_eval_report(
    eval_path: Path,
    payload: dict[str, Any],
) -> None:
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    eval_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
