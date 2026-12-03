"""
Unit and FastAPI integration tests for batch preprocessing (`preprocessing/batch_processor.py` and `preprocessing/router.py`).
"""

from fastapi.testclient import TestClient

from main import app
from preprocessing.batch_processor import preprocess_batch

client = TestClient(app)


def test_batch_mixed_valid_and_invalid_preserves_order():
    reports = [
        {"report_id": "b-1", "text": "Flooding in Ernakulam"},
        {"report_id": "b-bad", "text": ""},
        {"report_id": "b-2", "text": "Bridge damaged"},
    ]
    res = preprocess_batch(reports)
    assert res.stats.total_records == 3
    assert res.stats.succeeded == 2
    assert res.stats.failed == 1
    assert res.stats.empty_or_invalid == 1
    assert [r.report_id for r in res.processed_records] == ["b-1", "b-2"]
    assert [r.report_id for r in res.failed_records] == ["b-bad"]


def test_fastapi_preprocess_single_endpoint():
    resp = client.post(
        "/api/v1/preprocess/report",
        json={"report_id": "api-p1", "text": "  Road blocked by fallen tree!! "},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["processing_status"] == "valid"
    assert data["cleaned_text"] == "road blocked by fallen tree!"


def test_fastapi_preprocess_batch_endpoint():
    resp = client.post(
        "/api/v1/preprocess/batch",
        json=[
            {"report_id": "api-b1", "text": "Need ambulances"},
            {"report_id": "", "text": "Missing id"},
        ],
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["stats"]["total_records"] == 2
    assert data["stats"]["succeeded"] == 1
    assert data["stats"]["failed"] == 1
