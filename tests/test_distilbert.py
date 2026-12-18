"""
Unit and integration tests for DistilBERT text classification and baseline fallback.
"""

from types import SimpleNamespace
import torch

from classification.distilbert_classifier import DistilBERTDisasterClassifier
from classification.predict import DisasterClassifier


def test_distilbert_missing_model_fallback(tmp_path):
    clf = DistilBERTDisasterClassifier(task="humanitarian", model_dir=tmp_path / "missing")
    assert clf.is_available is False
    res = clf.predict("Flooding in downtown area")
    assert res.status == "model_unavailable"
    assert res.predicted_label is None


def test_distilbert_empty_text_handling(tmp_path):
    clf = DistilBERTDisasterClassifier(task="informative", model_dir=tmp_path / "missing")
    res = clf.predict("   ")
    assert res.status == "no_text"
    assert res.confidence == 0.0


def test_disaster_classifier_auto_falls_back_to_baseline():
    clf = DisasterClassifier(task="humanitarian", backend="auto")
    assert clf.is_available is True
    res = clf.predict("Bridge collapsed and people need rescue")
    assert res.status in ("predicted", "low_confidence")
    assert res.predicted_label is not None


def test_distilbert_mocked_inference(tmp_path):
    clf = DistilBERTDisasterClassifier(task="informative", model_dir=tmp_path / "missing")

    class DummyTokenizer:
        def __call__(self, text, **kwargs):
            class Batch(dict):
                def to(self, device):
                    return self
            return Batch({"input_ids": torch.tensor([[101, 2000, 102]])})

    class DummyModel:
        config = SimpleNamespace(id2label={0: "informative", 1: "not_informative"})
        def __call__(self, **kwargs):
            return SimpleNamespace(logits=torch.tensor([[2.0, 0.5]]))

    clf._tokenizer = DummyTokenizer()
    clf._model = DummyModel()
    assert clf.is_available is True

    res = clf.predict("Flash flood warning issued for coastal district")
    assert res.status == "predicted"
    assert res.predicted_label == "informative"
    assert res.model_version == "informative-distilbert-v1"
    assert set(res.class_probabilities.keys()) == {"informative", "not_informative"}
