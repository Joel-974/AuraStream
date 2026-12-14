"""
Unit tests for Module 2 input validation (`preprocessing/validator.py`).
"""

from preprocessing.validator import validate_report


def test_valid_report_with_optional_location_missing():
    ok, errors, parsed = validate_report({
        "report_id": "rep-100",
        "text": "Bridge collapsed near river",
    })
    assert ok is True
    assert errors == []
    assert parsed is not None
    assert parsed.location is None


def test_missing_report_id():
    ok, errors, parsed = validate_report({"report_id": "  ", "text": "Flooding"})
    assert ok is False
    assert any("report_id" in e for e in errors)
    assert parsed is None


def test_missing_text():
    ok, errors, _ = validate_report({"report_id": "rep-101", "text": ""})
    assert ok is False
    assert any("text" in e for e in errors)


def test_invalid_timestamp():
    ok, errors, _ = validate_report({
        "report_id": "rep-102",
        "text": "Flooding",
        "timestamp": "not-a-date",
    })
    assert ok is False
    assert len(errors) > 0


def test_invalid_coordinates():
    ok, errors, _ = validate_report({
        "report_id": "rep-103",
        "text": "Flooding",
        "location": {"latitude": 120.0, "longitude": 76.0},
    })
    assert ok is False
    assert len(errors) > 0


def test_invalid_data_type():
    ok, errors, _ = validate_report("not-a-dict")
    assert ok is False
    assert "Invalid input type" in errors[0]
