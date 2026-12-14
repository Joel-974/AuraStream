"""
Unit tests for single-report preprocessing (`preprocessing/processor.py`).
"""

from preprocessing.processor import preprocess_report
from preprocessing.storage_interface import InMemoryPreprocessingStore


def test_preprocess_valid_report_preserves_original_and_nested_location():
    raw = {
        "report_id": "proc-001",
        "text": "  FLOOD water has entered 20 houses!!! Need immediate rescue in Alappuzha. ",
        "location": {"latitude": 9.4981, "longitude": 76.3388, "address": "Alappuzha"},
        "metadata": {"source": "citizen_app"},
    }
    res = preprocess_report(raw)
    assert res.processing_status == "valid"
    assert res.validation_errors == []
    assert res.original_text == raw["text"]
    assert res.cleaned_text == "flood water has entered 20 houses! need immediate rescue in alappuzha."
    assert res.location is not None
    assert res.location.latitude == 9.4981
    assert res.source == "citizen_app"


def test_preprocess_invalid_report_returns_errors():
    res = preprocess_report({"report_id": "", "text": None})
    assert res.processing_status == "invalid"
    assert len(res.validation_errors) >= 1
    assert res.cleaned_text == ""


def test_storage_interface_idempotency():
    store = InMemoryPreprocessingStore()
    rep = preprocess_report({"report_id": "store-1", "text": "Power lines down"})
    assert store.save_preprocessed_report(rep) is True
    assert store.save_preprocessed_report(rep) is False
    assert store.get_preprocessed_report("store-1") is not None
