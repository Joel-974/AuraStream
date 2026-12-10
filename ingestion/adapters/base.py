"""
ingestion/adapters/base.py

Abstract ChannelAdapter — every platform adapter must implement this.
Adding a new channel = add one new file here; zero changes to API/DB/worker.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from shared.schemas import RawReport


class ChannelAdapter(ABC):
    """
    Contract for all ingest channel adapters.

    Implement `source` (a unique string label, e.g. "telegram" or "x")
    and `to_raw_report()` which converts the raw platform payload dict
    into a validated RawReport.

    Platform-specific fields that don't fit RawReport go into raw_payload.
    """

    @property
    @abstractmethod
    def source(self) -> str:
        """Unique lowercase label, e.g. 'telegram', 'x', 'whatsapp'."""
        ...

    @abstractmethod
    def to_raw_report(self, platform_payload: dict[str, Any]) -> RawReport:
        """
        Convert a raw platform payload into a RawReport.

        Must:
          - Hash the sender ID (SHA-256) before storing as user_hash.
          - Detect modality from the payload.
          - Set source = self.source.
          - Put the full original payload in raw_payload (as-is, for auditability).
          - Never raise on missing optional fields — use None.
        """
        ...
