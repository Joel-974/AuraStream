
"""
SQLAlchemy ORM models for AuraStream persistence.
Maps disaster reports, classifications, decisions, and incidents.
"""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


# Use JSONB on PostgreSQL and JSON on other database backends.
JSON_VARIANT = JSON().with_variant(JSONB(), "postgresql")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Base declarative class for AuraStream database models."""


class Incident(Base):
    """Persisted disaster incident containing multiple reports."""

    __tablename__ = "incidents"

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True, autoincrement=True
    )

    incident_id: Mapped[str] = mapped_column(
        String(255), unique=True, nullable=False, index=True
    )

    status: Mapped[str] = mapped_column(
        String(50), nullable=False, default="active"
    )

    merged_into: Mapped[Optional[int]] = mapped_column(
        Integer,
        ForeignKey("incidents.id"),
        nullable=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        server_default=func.now(),
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        onupdate=_utcnow,
    )

    reports: Mapped[List["DisasterReport"]] = relationship(
        back_populates="incident"
    )


class DisasterReport(Base):
    """Persisted incoming disaster report and optional location metadata."""

    __tablename__ = "disaster_reports"

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True, autoincrement=True
    )

    report_id: Mapped[str] = mapped_column(
        String(255), unique=True, nullable=False, index=True
    )

    text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    report_timestamp: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    latitude: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    longitude: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    address: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    modalities_available: Mapped[List[str]] = mapped_column(
        JSON_VARIANT, nullable=False, default=lambda: ["text"]
    )

    report_metadata: Mapped[Dict[str, Any]] = mapped_column(
        "metadata", JSON_VARIANT, nullable=False, default=dict
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        server_default=func.now(),
    )

    # Existing Semester 1 relationships.
    classifications: Mapped[List["ClassificationResultRecord"]] = relationship(
        back_populates="report", cascade="all, delete-orphan"
    )

    decisions: Mapped[List["DecisionRecord"]] = relationship(
        back_populates="report", cascade="all, delete-orphan"
    )

    # Multimedia attachment relationship.
    media_attachments: Mapped[List["ReportMedia"]] = relationship(
        back_populates="report", cascade="all, delete-orphan"
    )

    # New Module 6 incident relationship.
    incident_id: Mapped[Optional[int]] = mapped_column(
        Integer,
        ForeignKey("incidents.id"),
        nullable=True,
        index=True,
    )

    incident: Mapped[Optional["Incident"]] = relationship(
        back_populates="reports"
    )


class ClassificationResultRecord(Base):
    """Persisted ML classification prediction for a disaster report."""

    __tablename__ = "classification_results"

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True, autoincrement=True
    )

    report_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("disaster_reports.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    status: Mapped[str] = mapped_column(
        String(50), nullable=False, index=True
    )

    predicted_label: Mapped[Optional[str]] = mapped_column(
        String(128), nullable=True, index=True
    )

    confidence: Mapped[float] = mapped_column(
        Float, nullable=False, default=0.0
    )

    class_probabilities: Mapped[Dict[str, float]] = mapped_column(
        JSON_VARIANT, nullable=False, default=dict
    )

    model_version: Mapped[str] = mapped_column(
        String(128), nullable=False, default="unknown"
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        server_default=func.now(),
    )

    report: Mapped["DisasterReport"] = relationship(
        back_populates="classifications"
    )

    decision: Mapped[Optional["DecisionRecord"]] = relationship(
        back_populates="classification",
        uselist=False,
        cascade="all, delete-orphan",
    )


class DecisionRecord(Base):
    """Persisted triage decision produced by the Decision Engine."""

    __tablename__ = "decisions"

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True, autoincrement=True
    )

    report_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("disaster_reports.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    classification_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("classification_results.id", ondelete="CASCADE"),
        unique=True,
        nullable=False,
    )

    suggested_priority: Mapped[str] = mapped_column(
        String(50), nullable=False, index=True
    )

    human_review_required: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, index=True
    )

    reason_codes: Mapped[List[str]] = mapped_column(
        JSON_VARIANT, nullable=False, default=list
    )

    explanation: Mapped[str] = mapped_column(
        Text, nullable=False, default=""
    )

    decided_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        server_default=func.now(),
    )

    report: Mapped["DisasterReport"] = relationship(
        back_populates="decisions"
    )

    classification: Mapped["ClassificationResultRecord"] = relationship(
        back_populates="decision"
    )


class ReportMedia(Base):
    """Persisted multimedia attachment metadata and storage reference for a disaster report."""

    __tablename__ = "report_media"
    __table_args__ = (
        CheckConstraint(
            "media_type IN ('image', 'audio', 'video')",
            name="ck_report_media_media_type",
        ),
    )

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True, autoincrement=True
    )

    report_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("disaster_reports.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    media_type: Mapped[str] = mapped_column(
        String(20), nullable=False, index=True
    )

    mime_type: Mapped[str] = mapped_column(
        String(128), nullable=False
    )

    original_filename: Mapped[Optional[str]] = mapped_column(
        String(255), nullable=True
    )

    storage_backend: Mapped[str] = mapped_column(
        String(50), nullable=False, default="local"
    )

    storage_uri: Mapped[str] = mapped_column(
        Text, nullable=False
    )

    file_size_bytes: Mapped[Optional[int]] = mapped_column(
        BigInteger, nullable=True
    )

    checksum_sha256: Mapped[Optional[str]] = mapped_column(
        String(64), nullable=True, index=True
    )

    duration_seconds: Mapped[Optional[float]] = mapped_column(
        Float, nullable=True
    )

    width: Mapped[Optional[int]] = mapped_column(
        Integer, nullable=True
    )

    height: Mapped[Optional[int]] = mapped_column(
        Integer, nullable=True
    )

    extracted_text: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True
    )

    media_metadata: Mapped[Dict[str, Any]] = mapped_column(
        JSON_VARIANT, nullable=False, default=dict
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        server_default=func.now(),
    )

    report: Mapped["DisasterReport"] = relationship(
        back_populates="media_attachments"
    )
