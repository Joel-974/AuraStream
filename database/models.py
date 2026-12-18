"""
SQLAlchemy 2 async ORM models for AuraStream persistence.

Aligns with integrate/all-modules UUID/PostGIS schema (`ingestion/models.py`)
while preserving `ReportMedia` (`report_media` table) with UUID keys
referencing `raw_reports.id`.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, backref, mapped_column, relationship

from ingestion.db import Base
from ingestion.models import (
    ClassificationResultRecord,
    CollectorState,
    DecisionRecord,
    DispatchRoute,
    EmergencyResource,
    ExtractedDetails,
    Geography,
    Incident,
    OutboxEvent,
    RawReport,
    geography_point,
)

# Use JSONB on PostgreSQL and JSON on other database backends.
JSON_VARIANT = JSON().with_variant(JSONB(), "postgresql")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class ReportMedia(Base):
    """Persisted multimedia attachment metadata and storage reference for a raw report."""

    __tablename__ = "report_media"
    __table_args__ = (
        CheckConstraint(
            "media_type IN ('image', 'audio', 'video')",
            name="ck_report_media_media_type",
        ),
        Index("ix_report_media_report_id", "report_id"),
        Index("ix_report_media_media_type", "media_type"),
        Index("ix_report_media_checksum_sha256", "checksum_sha256"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )

    report_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("raw_reports.id", ondelete="CASCADE"),
        nullable=False,
    )

    media_type: Mapped[str] = mapped_column(String(20), nullable=False)
    mime_type: Mapped[str] = mapped_column(String(128), nullable=False)
    original_filename: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    storage_backend: Mapped[str] = mapped_column(
        String(50), nullable=False, default="local"
    )
    storage_uri: Mapped[str] = mapped_column(Text, nullable=False)
    file_size_bytes: Mapped[Optional[int]] = mapped_column(BigInteger, nullable=True)
    checksum_sha256: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    duration_seconds: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    width: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    height: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    extracted_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    media_metadata: Mapped[Dict[str, Any]] = mapped_column(
        JSON_VARIANT, nullable=False, default=dict
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        server_default=func.now(),
    )

    report: Mapped[RawReport] = relationship(
        RawReport,
        backref=backref("media_attachments", cascade="all, delete-orphan"),
    )


__all__ = [
    "Base",
    "ClassificationResultRecord",
    "CollectorState",
    "DecisionRecord",
    "DispatchRoute",
    "EmergencyResource",
    "ExtractedDetails",
    "Geography",
    "Incident",
    "JSON_VARIANT",
    "OutboxEvent",
    "RawReport",
    "ReportMedia",
    "geography_point",
]
