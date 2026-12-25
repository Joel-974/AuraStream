"""Standalone SQLAlchemy 2 ORM model for authenticity_assessments."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, ForeignKey, Index, String
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column

from ingestion.db import Base


class AuthenticityAssessmentRecord(Base):
    """Persisted standalone authenticity/consistency assessment metadata (no image binaries)."""

    __tablename__ = "authenticity_assessments"
    __table_args__ = (
        Index("ix_authenticity_assessments_report_id", "report_id"),
        Index("ix_authenticity_assessments_outcome", "outcome"),
        Index("ix_authenticity_assessments_created_at", "created_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    report_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("raw_reports.id", ondelete="SET NULL"),
        nullable=True,
    )
    external_report_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    outcome: Mapped[str] = mapped_column(String(32), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    uncertainty: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    modality_availability: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    evidence_metadata: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    limitations: Mapped[list] = mapped_column(JSONB, nullable=False, default=list)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )
