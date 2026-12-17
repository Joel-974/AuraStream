
import pytest

from classification.metrics import compute_classification_metrics


def test_metrics_calculate_correctly():
    result = compute_classification_metrics(
        ["flood", "fire", "flood", "fire"],
        ["flood", "fire", "fire", "fire"],
    )

    assert result["accuracy"] == 0.75
    assert result["classes"] == ["fire", "flood"]
    assert result["confusion_matrix"] == [
        [2, 0],
        [1, 1],
    ]


def test_metrics_return_empty_for_empty_inputs():
    assert compute_classification_metrics([], []) == {}


def test_metrics_reject_different_input_lengths():
    with pytest.raises(ValueError, match="same number"):
        compute_classification_metrics(
            ["flood", "fire"],
            ["flood"],
        )


@pytest.mark.parametrize(
    "y_true, y_pred",
    [
        (["flood", ""], ["flood", "fire"]),
        (["flood", None], ["flood", "fire"]),
        (["flood"], [""]),
    ],
)
def test_metrics_reject_invalid_labels(y_true, y_pred):
    with pytest.raises(ValueError, match="non-empty strings"):
        compute_classification_metrics(y_true, y_pred)
