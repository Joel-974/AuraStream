"""
tests/test_eval.py — Unit tests for scripts/eval.py and Phase 6 labeling artifacts.
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from ingestion.worker.extract import RawExtraction
from scripts.eval import (
    SampleEval,
    compute_metrics,
    evaluate_dataset,
    fuzzy_location_match,
    load_and_validate_records,
)
from shared.schemas import IncidentType


def test_fuzzy_location_match_variants():
    assert fuzzy_location_match(None, None) is True
    assert fuzzy_location_match("", None) is True
    assert fuzzy_location_match("Aluva", None) is False
    assert fuzzy_location_match(None, "Aluva") is False
    assert fuzzy_location_match("Aluva market", "Aluva") is True
    assert fuzzy_location_match("NH 66 near Cherthala bypass", "NH-66, Cherthala") is True
    assert fuzzy_location_match("Mundakke", "Mundakkai") is True
    assert fuzzy_location_match("Kochi", "Trivandrum") is False


def test_compute_metrics_precision_recall_and_per_source():
    samples = [
        SampleEval("sms", True, True, "flood", "flood", "Aluva", "Aluva market", True, 100.0),
        SampleEval("sms", False, True, "none", "other", None, None, True, 200.0),  # FP
        SampleEval("call", True, False, "fire", "none", "Kalamassery", None, False, 300.0),  # FN
        SampleEval("call", True, True, "accident", "accident", "Cherthala", "Cherthala", True, 400.0),
    ]
    m = compute_metrics(samples, "qwen2.5:1.5b")
    # TP=2, FP=1, FN=1 => precision=66.67, recall=66.67
    assert m["is_report_acc"] == 50.0
    assert m["is_report_precision"] == 66.67
    assert m["is_report_recall"] == 66.67
    assert m["incident_type_acc"] == 50.0
    assert m["location_fuzzy_acc"] == 75.0
    assert m["per_source"]["sms"]["n"] == 2
    assert m["per_source"]["call"]["n"] == 2
    assert m["per_source"]["sms"]["p50_ms"] == 150.0


def test_labels_template_structure_and_unlabeled_guard(tmp_path: Path):
    template_path = Path(__file__).resolve().parent.parent / "data" / "labels_template.json"
    records = json.loads(template_path.read_text(encoding="utf-8"))
    assert len(records) == 50
    sources = {r["source"] for r in records}
    assert sources == {"call", "sms", "x", "telegram", "instagram"}

    blank_path = tmp_path / "blank_labels.json"
    blank_path.write_text(
        json.dumps([{"id": "1", "source": "sms", "text": "Flood", "is_report": None, "incident_type": ""}]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="blank labels"):
        load_and_validate_records(blank_path)


def test_labeling_guide_has_definitions_without_fewshot_examples():
    guide = (Path(__file__).resolve().parent.parent / "data" / "labeling_guide.md").read_text(encoding="utf-8")
    for lbl in ("flood", "fire", "landslide", "accident", "building_collapse", "medical", "other", "none"):
        assert f"`{lbl}`" in guide
    # Ensure few-shot examples from extract.py are NOT included
    assert "Riverside Colony" not in guide
    assert "Harbor Lane" not in guide
    assert "Oak Avenue" not in guide


@pytest.mark.asyncio
async def test_evaluate_dataset_compares_two_models_mocked(tmp_path: Path):
    labeled = tmp_path / "labeled.json"
    labeled.write_text(
        json.dumps(
            [
                {
                    "id": "1",
                    "source": "sms",
                    "text": "Flood water in Aluva",
                    "is_report": True,
                    "incident_type": "flood",
                    "location_text": "Aluva",
                },
                {
                    "id": "2",
                    "source": "x",
                    "text": "Had nice tea today",
                    "is_report": False,
                    "incident_type": "none",
                    "location_text": None,
                },
            ]
        ),
        encoding="utf-8",
    )

    async def fake_extract(text: str, *, model: str | None = None, client=None):
        if "Aluva" in text:
            return (
                RawExtraction(
                    is_report=True,
                    incident_type=IncidentType.flood,
                    location_text="Aluva town",
                    people_affected=None,
                    urgency_cues=["flood"],
                    language="en",
                ),
                model or "qwen2.5:1.5b",
                "v1",
            )
        return (
            RawExtraction(
                is_report=False,
                incident_type=IncidentType.none,
                location_text=None,
                people_affected=None,
                urgency_cues=[],
                language="en",
            ),
            model or "qwen2.5:1.5b",
            "v1",
        )

    out_json = tmp_path / "report.json"
    with patch("scripts.eval.extract_details", side_effect=fake_extract):
        reports = await evaluate_dataset(
            labeled,
            models=["qwen2.5:1.5b", "qwen2.5:3b"],
            output_path=out_json,
        )

    assert len(reports) == 2
    assert [r["model"] for r in reports] == ["qwen2.5:1.5b", "qwen2.5:3b"]
    assert all(r["is_report_acc"] == 100.0 for r in reports)
    assert all(r["location_fuzzy_acc"] == 100.0 for r in reports)
    assert out_json.is_file()


@pytest.mark.asyncio
async def test_evaluate_dataset_saves_50_rows_and_matches_aggregate_accuracy(tmp_path: Path):
    template_path = Path(__file__).resolve().parent.parent / "data" / "labels_template.json"

    async def fake_extract(text: str, *, model: str | None = None, client=None):
        is_rep = "aluva" in text.lower() or "flood" in text.lower()
        return (
            RawExtraction(
                is_report=is_rep,
                incident_type=IncidentType.flood if is_rep else IncidentType.none,
                location_text="Aluva" if is_rep else None,
                people_affected=None,
                urgency_cues=[],
                language="en",
            ),
            model or "qwen2.5:3b",
            "v1",
        )

    out_json = tmp_path / "eval_50.json"
    with patch("scripts.eval.extract_details", side_effect=fake_extract):
        await evaluate_dataset(
            template_path,
            models=["qwen2.5:1.5b", "qwen2.5:3b"],
            output_path=out_json,
        )

    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(saved) == 2
    for model_report in saved:
        rows = model_report["rows"]
        assert len(rows) == 50
        assert [row["index"] for row in rows] == list(range(1, 51))
        for row in rows:
            assert set(row.keys()) == {
                "index", "source", "text", "gold", "pred", "location_ok", "latency_ms"
            }
            assert set(row["gold"].keys()) == {"is_report", "incident_type", "location_text"}
            assert set(row["pred"].keys()) == {"is_report", "incident_type", "location_text"}
            assert isinstance(row["location_ok"], bool)
            assert isinstance(row["latency_ms"], (int, float))
        recomputed_acc = round(
            sum(1 for row in rows if row["pred"]["is_report"] == row["gold"]["is_report"])
            / len(rows)
            * 100.0,
            2,
        )
        assert recomputed_acc == model_report["is_report_acc"]
