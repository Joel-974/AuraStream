"""
ingestion/models.py — SQLAlchemy 2 ORM models.

Mirrors shared/schemas.py but expressed as mapped_column() tables.
All three tables created in Phase 1:
  - raw_reports       (ingest layer writes here)
  - events_outbox     (written atomically with raw_reports, consumed by worker)
  - extracted_details (worker writes here after LLM/STT/VLM)
"""
from __future__ import annotations

import uuid
from datetime import date, datetime

from sqlalchemy import (
    BigInteger,
    Boolean,
    Date,
    DateTime,
    Enum,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from ingestion.db import Base
from shared.schemas import IncidentType, Modality, ReportStatus


class RawReport(Base):
    __tablename__ = "raw_reports"
    __table_args__ = (
        UniqueConstraint("source", "source_chat_id", "source_msg_id",
                         name="uq_raw_reports_source_chat_msg"),
    )

    id:             Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    source:         Mapped[str]       = mapped_column(String(64),  nullable=False)
    source_chat_id: Mapped[str]       = mapped_column(String(128), nullable=False)
    source_msg_id:  Mapped[str]       = mapped_column(String(128), nullable=False)
    user_hash:      Mapped[str]       = mapped_column(String(64),  nullable=False)
    received_at:    Mapped[datetime]  = mapped_column(DateTime(timezone=True), nullable=False)
    modality:       Mapped[str]       = mapped_column(
                                            Enum("text", "image", "audio", "location",
                                                 name="modality_enum"),
                                            nullable=False)
    text:           Mapped[str | None]  = mapped_column(Text,        nullable=True)
    media_path:     Mapped[str | None]  = mapped_column(Text,        nullable=True)
    lat:            Mapped[float | None] = mapped_column(nullable=True)
    lon:            Mapped[float | None] = mapped_column(nullable=True)
    lang:           Mapped[str | None]  = mapped_column(String(16),  nullable=True)
    author_hash:    Mapped[str | None]  = mapped_column(String(64),  nullable=True)
    source_url:     Mapped[str | None]  = mapped_column(Text,        nullable=True)
    event_time:     Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    channel_meta:   Mapped[dict | None] = mapped_column(JSONB,       nullable=True)
    raw_payload:    Mapped[dict]        = mapped_column(JSONB,        nullable=False)
    status:         Mapped[str]         = mapped_column(
                                            Enum("received", "processing", "done", "failed",
                                                 name="report_status_enum"),
                                            nullable=False,
                                            default="received")

    extractions: Mapped[list["ExtractedDetails"]] = relationship(
        back_populates="report", cascade="all, delete-orphan"
    )
    outbox_events: Mapped[list["OutboxEvent"]] = relationship(
        back_populates="report", cascade="all, delete-orphan"
    )


class OutboxEvent(Base):
    """
    Postgres outbox pattern.
    Written in the same transaction as RawReport insert.
    Worker consumes with SELECT FOR UPDATE SKIP LOCKED.
    """
    __tablename__ = "events_outbox"

    id:         Mapped[uuid.UUID]   = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    report_id:  Mapped[uuid.UUID]   = mapped_column(
                                        UUID(as_uuid=True),
                                        ForeignKey("raw_reports.id", ondelete="CASCADE"),
                                        nullable=False)
    topic:      Mapped[str]         = mapped_column(String(128), nullable=False, default="reports.raw")
    payload:    Mapped[dict]        = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime]    = mapped_column(DateTime(timezone=True), nullable=False,
                                        default=datetime.utcnow)
    locked_at:  Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    attempts:   Mapped[int]         = mapped_column(Integer, nullable=False, default=0)
    status:     Mapped[str]         = mapped_column(String(16), nullable=False, default="pending")
    # pending | done | failed

    report: Mapped["RawReport"] = relationship(back_populates="outbox_events")


class ExtractedDetails(Base):
    __tablename__ = "extracted_details"

    id:              Mapped[uuid.UUID]    = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    report_id:       Mapped[uuid.UUID]    = mapped_column(
                                             UUID(as_uuid=True),
                                             ForeignKey("raw_reports.id", ondelete="CASCADE"),
                                             nullable=False)
    is_report:       Mapped[bool]         = mapped_column(Boolean, nullable=False)
    incident_type:   Mapped[str]          = mapped_column(
                                             Enum("flood","fire","landslide","accident",
                                                  "building_collapse","medical","other","none",
                                                  name="incident_type_enum"),
                                             nullable=False, default="none")
    location_text:   Mapped[str | None]   = mapped_column(Text,        nullable=True)
    people_affected: Mapped[int | None]   = mapped_column(Integer,     nullable=True)
    urgency_cues:    Mapped[list]         = mapped_column(JSONB,        nullable=False, default=list)
    language:        Mapped[str | None]   = mapped_column(String(16),   nullable=True)
    transcript:      Mapped[str | None]   = mapped_column(Text,         nullable=True)
    image_caption:   Mapped[str | None]   = mapped_column(Text,         nullable=True)
    model:           Mapped[str]          = mapped_column(String(128),  nullable=False, default="")
    prompt_version:  Mapped[str]          = mapped_column(String(32),   nullable=False, default="")
    created_at:      Mapped[datetime]     = mapped_column(DateTime(timezone=True), nullable=False,
                                             default=datetime.utcnow)

    report: Mapped["RawReport"] = relationship(back_populates="extractions")


class CollectorState(Base):
    """
    Persistent cursor and daily budget state for pull-based collectors (e.g. X poller).
    """
    __tablename__ = "collector_state"

    collector_name: Mapped[str]             = mapped_column(String(64), primary_key=True)
    cursor:         Mapped[str | None]      = mapped_column(String(256), nullable=True)
    last_run_at:    Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    budget_date:    Mapped[date | None]     = mapped_column(Date, nullable=True)
    items_today:    Mapped[int]             = mapped_column(Integer, nullable=False, default=0)
    total_items:    Mapped[int]             = mapped_column(Integer, nullable=False, default=0)
    meta:           Mapped[dict | None]     = mapped_column(JSONB, nullable=True)
    updated_at:     Mapped[datetime]        = mapped_column(
        DateTime(timezone=True), nullable=False, default=datetime.utcnow
    )
