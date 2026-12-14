"""
Single-report preprocessing orchestrator for AuraStream Module 2.
"""

from typing import Any

from preprocessing.config import PREPROCESSING_VERSION
from preprocessing.schemas import PreprocessedReport
from preprocessing.text_cleaner import clean_text
from preprocessing.validator import validate_report


def preprocess_report(raw_data: Any) -> PreprocessedReport:
    """
    Validate, clean, and structure a single incoming disaster report.
    Never overwrites original_text.
    """
    is_valid, errors, parsed = validate_report(raw_data)

    if not is_valid or parsed is None:
        raw_id = "unknown"
        raw_text = None
        if isinstance(raw_data, dict):
            raw_id = str(raw_data.get("report_id") or "unknown")
            raw_text = raw_data.get("text") if isinstance(raw_data.get("text"), str) else None

        return PreprocessedReport(
            report_id=raw_id,
            original_text=raw_text,
            cleaned_text="",
            processing_status="invalid",
            validation_errors=errors,
            preprocessing_version=PREPROCESSING_VERSION,
        )

    cleaned = clean_text(parsed.text)
    if not cleaned:
        return PreprocessedReport(
            report_id=parsed.report_id,
            original_text=parsed.text,
            cleaned_text="",
            processing_status="invalid",
            validation_errors=["Cleaned text is empty after normalization."],
            preprocessing_version=PREPROCESSING_VERSION,
            timestamp=parsed.timestamp,
            source=(parsed.metadata or {}).get("source"),
            location=parsed.location,
            modalities_available=parsed.modalities_available,
            metadata=parsed.metadata or {},
        )

    return PreprocessedReport(
        report_id=parsed.report_id,
        original_text=parsed.text,
        cleaned_text=cleaned,
        processing_status="valid",
        validation_errors=[],
        preprocessing_version=PREPROCESSING_VERSION,
        timestamp=parsed.timestamp,
        source=(parsed.metadata or {}).get("source"),
        location=parsed.location,
        modalities_available=parsed.modalities_available,
        metadata=parsed.metadata or {},
    )
