"""
Evaluation Script for AuraStream Classification Models.

Computes classification metrics and ROC-AUC using held-out test probabilities
via DisasterClassifier.
"""

import json
import sys
from pathlib import Path
from statistics import mean

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from classification.config import MODELS_DIR
from classification.dataset import get_dataset_splits
from classification.metrics import compute_classification_metrics
from classification.predict import DisasterClassifier


def calculate_binary_auc(
    y_true,
    y_scores,
    positive_class,
):
    """Calculate ROC-AUC using the rank-sum method, including tied scores."""
    if len(y_true) != len(y_scores):
        raise ValueError("y_true and y_scores must have the same length.")

    positives = [
        (score, label == positive_class)
        for label, score in zip(y_true, y_scores)
    ]

    positive_count = sum(is_positive for _, is_positive in positives)
    negative_count = len(positives) - positive_count

    if positive_count == 0 or negative_count == 0:
        return None

    positives.sort(key=lambda item: item[0])

    rank_sum = 0.0
    index = 0

    while index < len(positives):
        end = index + 1

        while (
            end < len(positives)
            and positives[end][0] == positives[index][0]
        ):
            end += 1

        average_rank = ((index + 1) + end) / 2.0

        for _, is_positive in positives[index:end]:
            if is_positive:
                rank_sum += average_rank

        index = end

    auc = (
        rank_sum - positive_count * (positive_count + 1) / 2.0
    ) / (positive_count * negative_count)

    return round(auc, 6)


def evaluate_model(task: str = "humanitarian") -> dict:
    """Evaluate a trained model on the held-out test split."""
    if task not in {"humanitarian", "informative"}:
        raise ValueError(
            "Unsupported task. Expected 'humanitarian' or 'informative'."
        )

    model_path = MODELS_DIR / f"baseline_{task}.json"
    classifier = DisasterClassifier(task=task, model_path=model_path)

    if not classifier.is_available:
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run train_baseline.py first."
        )

    _, _, test_records = get_dataset_splits(task=task)

    X_test = [record["text"] for record in test_records]
    y_test = [record["label"] for record in test_records]

    results = [classifier.predict(text) for text in X_test]
    predictions = [res.predicted_label or "unknown" for res in results]
    probabilities = [res.class_probabilities for res in results]

    metrics = compute_classification_metrics(
        y_test,
        predictions,
    )

    classes = metrics["classes"]
    per_class_auc = {}

    for class_name in classes:
        class_scores = [
            probability.get(class_name, 0.0)
            for probability in probabilities
        ]

        per_class_auc[class_name] = calculate_binary_auc(
            y_test,
            class_scores,
            class_name,
        )

    if task == "informative":
        auc = per_class_auc.get("informative")
        auc_method = "binary ROC-AUC (positive class: informative)"
    else:
        valid_auc_values = [
            value
            for value in per_class_auc.values()
            if value is not None
        ]

        auc = (
            round(mean(valid_auc_values), 6)
            if valid_auc_values
            else None
        )

        auc_method = "macro one-vs-rest ROC-AUC"

    per_class_metrics = {}

    for class_name, class_metrics in metrics["per_class"].items():
        per_class_metrics[class_name] = {
            **class_metrics,
            "auc": per_class_auc.get(class_name),
        }

    result = {
        "task": task,
        "test_sample_count": len(y_test),
        "classes": classes,
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_avg"]["f1-score"],
        "weighted_f1": metrics["weighted_avg"]["f1-score"],
        "auc": auc,
        "auc_method": auc_method,
        "confusion_matrix": metrics["confusion_matrix"],
        "per_class_metrics": per_class_metrics,
    }

    report_path = MODELS_DIR / f"evaluation_{task}.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)

    print("\n=======================================================")
    print(f"       EVALUATION REPORT: {task.upper()} TASK")
    print("=======================================================")

    print(f"Test samples: {len(y_test)}")
    print(f"Accuracy:     {metrics['accuracy']:.4f}")
    print(f"Macro-F1:     {metrics['macro_avg']['f1-score']:.4f}")
    print(f"Weighted-F1:  {metrics['weighted_avg']['f1-score']:.4f}")
    print(f"AUC:          {auc if auc is not None else 'N/A'}")
    print(f"AUC method:   {auc_method}")
    print(f"Report saved to: {report_path}")

    return result


def main():
    evaluate_model("humanitarian")
    evaluate_model("informative")


if __name__ == "__main__":
    main()
