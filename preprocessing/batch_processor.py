"""
Batch preprocessing orchestrator for AuraStream Module 2.
Processes multiple reports independently so one invalid record never crashes the batch.
"""

import time
from typing import Any, List

from preprocessing.processor import preprocess_report
from preprocessing.schemas import (
    BatchPreprocessingResponse,
    BatchPreprocessingStats,
    PreprocessedReport,
)


def preprocess_batch(raw_reports: List[Any]) -> BatchPreprocessingResponse:
    """
    Preprocess a list of disaster reports in order, isolating per-record failures.
    """
    start_time = time.perf_counter()
    processed_records: List[PreprocessedReport] = []
    failed_records: List[PreprocessedReport] = []

    for item in raw_reports:
        result = preprocess_report(item)
        if result.processing_status == "valid":
            processed_records.append(result)
        else:
            failed_records.append(result)

    duration = round(time.perf_counter() - start_time, 6)
    stats = BatchPreprocessingStats(
        total_records=len(raw_reports),
        succeeded=len(processed_records),
        failed=len(failed_records),
        empty_or_invalid=len(failed_records),
        processing_duration_seconds=duration,
    )

    return BatchPreprocessingResponse(
        processed_records=processed_records,
        failed_records=failed_records,
        stats=stats,
    )
