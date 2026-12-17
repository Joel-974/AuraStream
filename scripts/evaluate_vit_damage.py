"""
Evaluate the fine-tuned Vision Transformer (ViT) damage classifier
on the held-out CrisisMMD v2.0 damage test split (529 images).
"""

import csv
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from multimodal.image.image_dataset import DAMAGE_LABELS
from multimodal.image.image_classifier import ImageDisasterClassifier


def main():
    data_root = PROJECT_ROOT / "CrisisMMD_v2.0"
    test_json = data_root / "damage" / "test.json"
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    csv_out = reports_dir / "vit_damage_test_predictions.csv"
    json_out = reports_dir / "vit_damage_evaluation.json"

    classifier = ImageDisasterClassifier()
    if classifier._backend != "vit":
        raise RuntimeError(
            f"Expected active backend 'vit', got '{classifier._backend}'. "
            f"Load error: {classifier._load_error}"
        )

    with open(test_json, "r", encoding="utf-8") as f:
        records = json.load(f)

    y_true = []
    y_pred = []
    rows = []
    failed_count = 0
    start_time = time.time()

    for idx, rec in enumerate(records, start=1):
        rel_path = rec.get("image_path", "")
        true_label = rec.get("label", "")
        img_path = data_root / rel_path

        if not img_path.exists():
            failed_count += 1
            rows.append({
                "tweet_id": rec.get("tweet_id", ""),
                "image_path": rel_path,
                "true_label": true_label,
                "predicted_label": "",
                "confidence": 0.0,
                "status": "missing_file",
            })
            continue

        res = classifier.predict_bytes(img_path.read_bytes(), filename=img_path.name)
        if res.status not in ("predicted", "low_confidence") or not res.predicted_label:
            failed_count += 1
            rows.append({
                "tweet_id": rec.get("tweet_id", ""),
                "image_path": rel_path,
                "true_label": true_label,
                "predicted_label": "",
                "confidence": res.confidence,
                "status": res.status,
            })
            continue

        y_true.append(true_label)
        y_pred.append(res.predicted_label)
        rows.append({
            "tweet_id": rec.get("tweet_id", ""),
            "image_path": rel_path,
            "true_label": true_label,
            "predicted_label": res.predicted_label,
            "confidence": res.confidence,
            "status": res.status,
        })

        if idx % 100 == 0 or idx == len(records):
            print(f"Processed {idx}/{len(records)} images...", flush=True)

    duration = round(time.time() - start_time, 2)

    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["tweet_id", "image_path", "true_label", "predicted_label", "confidence", "status"],
        )
        writer.writeheader()
        writer.writerows(rows)

    acc = accuracy_score(y_true, y_pred)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=DAMAGE_LABELS, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=DAMAGE_LABELS, average="weighted", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=DAMAGE_LABELS).tolist()
    per_class = classification_report(
        y_true, y_pred, labels=DAMAGE_LABELS, output_dict=True, zero_division=0
    )

    metrics = {
        "backend": classifier._backend,
        "model_path": str(classifier.vit_path),
        "total_test_records": len(records),
        "successful_predictions": len(y_true),
        "failed_predictions": failed_count,
        "evaluation_time_seconds": duration,
        "accuracy": round(float(acc), 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_precision": round(float(weighted_p), 4),
        "weighted_recall": round(float(weighted_r), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "labels": DAMAGE_LABELS,
        "confusion_matrix": cm,
        "per_class_metrics": per_class,
    }

    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\n=== ViT Damage Test Evaluation ===")
    print(f"Successful: {len(y_true)} | Failed: {failed_count} | Time: {duration}s")
    print(f"Accuracy:    {metrics['accuracy']:.4f}")
    print(f"Macro-F1:    {metrics['macro_f1']:.4f}")
    print(f"Weighted-F1: {metrics['weighted_f1']:.4f}")
    print(f"Confusion Matrix ({DAMAGE_LABELS}): {cm}")


if __name__ == "__main__":
    main()
