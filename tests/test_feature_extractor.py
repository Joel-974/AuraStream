"""
Unit and integration tests for Module 2 feature preparation (`preprocessing/feature_extractor.py`).
"""

from classification.predict import DisasterClassifier
from preprocessing.feature_extractor import extract_tokens, to_classifier_input
from preprocessing.processor import preprocess_report


def test_extract_tokens_and_empty_handling():
    assert extract_tokens("flood water entered 20 houses") == ["flood", "water", "entered", "houses"]
    assert extract_tokens("") == []
    assert extract_tokens(None) == []


def test_preprocessed_output_compatible_with_classifier():
    preprocessed = preprocess_report({
        "report_id": "feat-001",
        "text": "  URGENT: Bridge collapsed in Kochi!! Need rescue. ",
    })
    assert preprocessed.processing_status == "valid"

    clf_input = to_classifier_input(preprocessed)
    classifier = DisasterClassifier(task="humanitarian")
    res = classifier.predict(clf_input)

    assert res.status in ("predicted", "low_confidence")
    assert res.predicted_label is not None
    assert 0.0 <= res.confidence <= 1.0


def test_unknown_vocabulary_handling():
    classifier = DisasterClassifier(task="humanitarian")
    res = classifier.predict("xyzzyqwertyuiop12345")
    assert res.status in ("predicted", "low_confidence")
    assert res.predicted_label is not None
