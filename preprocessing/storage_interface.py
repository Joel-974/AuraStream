"""
Storage integration interface for AuraStream Module 2 -> Module 4 (PostgreSQL).
Uses environment variables for database configuration (never hardcoded credentials)
and provides an in-memory repository for unit testing without a live database.
"""

import os
from typing import Dict, Optional, Protocol

from preprocessing.schemas import PreprocessedReport


def get_database_url() -> Optional[str]:
    """Read PostgreSQL connection string from environment variables."""
    return os.getenv("DATABASE_URL")


class PreprocessingStorageInterface(Protocol):
    """Protocol for persisting preprocessed reports."""

    def save_preprocessed_report(self, report: PreprocessedReport) -> bool:
        ...

    def get_preprocessed_report(self, report_id: str) -> Optional[PreprocessedReport]:
        ...


class InMemoryPreprocessingStore:
    """Idempotent in-memory store for testing and offline development."""

    def __init__(self):
        self._records: Dict[str, PreprocessedReport] = {}

    def save_preprocessed_report(self, report: PreprocessedReport) -> bool:
        if report.report_id in self._records:
            return False
        self._records[report.report_id] = report
        return True

    def get_preprocessed_report(self, report_id: str) -> Optional[PreprocessedReport]:
        return self._records.get(report_id)
