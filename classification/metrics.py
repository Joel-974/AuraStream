
"""
Pure-Python Evaluation Metrics for Classification.
Computes Confusion Matrix, Accuracy, Precision, Recall, Macro-F1,
and Weighted-F1.
"""

from collections import Counter
from typing import Dict, List


def compute_classification_metrics(
    y_true: List[str],
    y_pred: List[str],
) -> Dict:
    """
    Compute classification metrics and confusion matrix.

    Raises:
        ValueError: If input lengths differ or labels are invalid.
    """
    if len(y_true) != len(y_pred):
        raise ValueError(
            "y_true and y_pred must contain the same number of labels."
        )

    if not y_true:
        return {}

    if any(not isinstance(label, str) or not label.strip()
           for label in y_true + y_pred):
        raise ValueError("All labels must be non-empty strings.")

    total = len(y_true)

    classes = sorted(set(y_true).union(set(y_pred)))
    correct = sum(
        1 for actual, predicted in zip(y_true, y_pred)
        if actual == predicted
    )
    accuracy = correct / total

    # Confusion matrix
    class_indices = {
        class_name: index
        for index, class_name in enumerate(classes)
    }

    cm = [[0] * len(classes) for _ in range(len(classes))]

    for actual, predicted in zip(y_true, y_pred):
        cm[class_indices[actual]][class_indices[predicted]] += 1

    per_class = {}
    macro_p = 0.0
    macro_r = 0.0
    macro_f1 = 0.0
    weighted_f1 = 0.0

    true_counts = Counter(y_true)

    for class_name in classes:
        index = class_indices[class_name]

        tp = cm[index][index]
        fp = sum(
            cm[row][index]
            for row in range(len(classes))
            if row != index
        )
        fn = sum(
            cm[index][column]
            for column in range(len(classes))
            if column != index
        )

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0

        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall)
            else 0.0
        )

        support = true_counts.get(class_name, 0)

        per_class[class_name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1-score": round(f1, 4),
            "support": support,
        }

        macro_p += precision
        macro_r += recall
        macro_f1 += f1
        weighted_f1 += f1 * (support / total)

    number_of_classes = len(classes)

    macro_p /= number_of_classes
    macro_r /= number_of_classes
    macro_f1 /= number_of_classes

    return {
        "accuracy": round(accuracy, 4),
        "macro_avg": {
            "precision": round(macro_p, 4),
            "recall": round(macro_r, 4),
            "f1-score": round(macro_f1, 4),
        },
        "weighted_avg": {
            "f1-score": round(weighted_f1, 4),
        },
        "per_class": per_class,
        "classes": classes,
        "confusion_matrix": cm,
    }
