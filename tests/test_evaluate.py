
import pytest

from classification.evaluate import calculate_binary_auc, evaluate_model


def test_binary_auc_perfect_ranking():
    result = calculate_binary_auc(
        ["positive", "negative", "positive", "negative"],
        [0.9, 0.2, 0.8, 0.1],
        "positive",
    )

    assert result == 1.0


def test_binary_auc_reversed_ranking():
    result = calculate_binary_auc(
        ["positive", "negative", "positive", "negative"],
        [0.1, 0.9, 0.2, 0.8],
        "positive",
    )

    assert result == 0.0


def test_binary_auc_handles_tied_scores():
    result = calculate_binary_auc(
        ["positive", "negative"],
        [0.5, 0.5],
        "positive",
    )

    assert result == 0.5


def test_binary_auc_returns_none_without_both_classes():
    result = calculate_binary_auc(
        ["positive", "positive"],
        [0.8, 0.9],
        "positive",
    )

    assert result is None


def test_evaluate_model_rejects_unsupported_task():
    with pytest.raises(ValueError, match="Unsupported task"):
        evaluate_model("unknown")
