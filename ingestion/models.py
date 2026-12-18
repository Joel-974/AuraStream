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
from datetime import date, datetime, timezone
from typing import Any

from sqlalchemy import (
    Boolean,
    Date,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.types import UserDefinedType

from ingestion.db import Base
from shared.schemas import (
    DispatchStatus,
    IncidentStatus,
    IncidentType,
    Modality,
    ReportStatus,
    ResourceType,
)


class Geography(UserDefinedType):
    """Lightweight PostGIS GEOGRAPHY column type compatible with postgis/postgis:16-3.4."""

    cache_ok = True

    def __init__(self, geometry_type: str = "POINT", srid: int = 4326) -> None:
        self.geometry_type = geometry_type
        self.srid = srid

    def get_col_spec(self, **kw: Any) -> str:
        return f"GEOGRAPHY({self.geometry_type}, {self.srid})"


def geography_point(lat: float, lon: float):
    """Build a PostGIS Geography(POINT, 4326) SQL expression for (lat, lon)."""
    return func.cast(
        func.ST_SetSRID(func.ST_MakePoint(lon, lat), 4326),
        Geography("POINT", srid=4326),
    )


class RawReport(Base):
    __tablename__ = "raw_reports"
    __table_args__ = (
        UniqueConstraint("source", "source_chat_id", "source_msg_id",
                         name="uq_raw_reports_source_chat_msg"),
        Index("ix_raw_reports_geom", "geom", postgresql_using="gist"),
        Index("ix_raw_reports_incident_id", "incident_id"),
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
    geom:           Mapped[Any | None]   = mapped_column(Geography("POINT", srid=4326), nullable=True)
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
    incident_id:    Mapped[uuid.UUID | None] = mapped_column(
                                            UUID(as_uuid=True),
                                            ForeignKey("incidents.id", ondelete="SET NULL"),
                                            nullable=True)

    extractions: Mapped[list["ExtractedDetails"]] = relationship(
        back_populates="report", cascade="all, delete-orphan"
    )
    outbox_events: Mapped[list["OutboxEvent"]] = relationship(
        back_populates="report", cascade="all, delete-orphan"
    )
    incident: Mapped["Incident | None"] = relationship(back_populates="reports")
    classification_results: Mapped[list["ClassificationResultRecord"]] = relationship(
        back_populates="report"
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


class EmergencyResource(Base):
    """Geospatial directory of emergency response resources across Kerala."""

    __tablename__ = "emergency_resources"
    __table_args__ = (
        UniqueConstraint("name", "district", name="uq_emergency_resources_name_district"),
        Index("ix_emergency_resources_geom", "geom", postgresql_using="gist"),
        Index("ix_emergency_resources_type_district", "resource_type", "district"),
        Index("ix_emergency_resources_active", "is_active"),
    )

    id:              Mapped[uuid.UUID]  = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name:            Mapped[str]        = mapped_column(String(255), nullable=False)
    resource_type:   Mapped[str]        = mapped_column(
                                            Enum(
                                                *(rt.value for rt in ResourceType),
                                                name="resource_type_enum",
                                            ),
                                            nullable=False,
                                        )
    district:        Mapped[str]        = mapped_column(String(128), nullable=False)
    lat:             Mapped[float]      = mapped_column(Float, nullable=False)
    lon:             Mapped[float]      = mapped_column(Float, nullable=False)
    geom:            Mapped[Any | None] = mapped_column(Geography("POINT", srid=4326), nullable=True)
    total_units:     Mapped[int]        = mapped_column(Integer, nullable=False, default=1)
    available_units: Mapped[int]        = mapped_column(Integer, nullable=False, default=1)
    contact_phone:   Mapped[str | None] = mapped_column(String(32), nullable=True)
    is_active:       Mapped[bool]       = mapped_column(Boolean, nullable=False, default=True)

    dispatch_routes: Mapped[list["DispatchRoute"]] = relationship(
        back_populates="resource", cascade="all, delete-orphan"
    )


class Incident(Base):
    """Consolidated/deduplicated disaster incident cluster."""

    __tablename__ = "incidents"
    __table_args__ = (
        Index("ix_incidents_geom", "geom", postgresql_using="gist"),
        Index("ix_incidents_status", "status"),
        Index("ix_incidents_last_updated_at", "last_updated_at"),
        Index("ix_incidents_incident_code", "incident_code", unique=True),
        Index("ix_incidents_merged_into", "merged_into"),
    )

    id:                  Mapped[uuid.UUID]  = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    incident_code:       Mapped[str | None] = mapped_column(String(32), nullable=True)
    incident_type:       Mapped[str]        = mapped_column(
                                                Enum(
                                                    *(it.value for it in IncidentType),
                                                    name="incident_type_enum",
                                                ),
                                                nullable=False,
                                            )
    status:              Mapped[str]        = mapped_column(String(32), nullable=False, default=IncidentStatus.open.value)
    merged_into:         Mapped[uuid.UUID | None] = mapped_column(
                                                UUID(as_uuid=True),
                                                ForeignKey("incidents.id", ondelete="SET NULL"),
                                                nullable=True,
                                            )
    severity_score:      Mapped[float]      = mapped_column(Float, nullable=False, default=0.0)
    district:            Mapped[str | None] = mapped_column(String(128), nullable=True)
    location_text:       Mapped[str | None] = mapped_column(Text, nullable=True)
    centroid_lat:        Mapped[float]      = mapped_column(Float, nullable=False)
    centroid_lon:        Mapped[float]      = mapped_column(Float, nullable=False)
    geom:                Mapped[Any | None] = mapped_column(Geography("POINT", srid=4326), nullable=True)
    report_count:        Mapped[int]        = mapped_column(Integer, nullable=False, default=1)
    people_affected_est: Mapped[int]        = mapped_column(Integer, nullable=False, default=0)
    first_seen_at:       Mapped[datetime]   = mapped_column(
                                                DateTime(timezone=True),
                                                nullable=False,
                                                default=lambda: datetime.now(timezone.utc),
                                            )
    last_updated_at:     Mapped[datetime]   = mapped_column(
                                                DateTime(timezone=True),
                                                nullable=False,
                                                default=lambda: datetime.now(timezone.utc),
                                            )

    reports: Mapped[list["RawReport"]] = relationship(back_populates="incident")
    dispatch_routes: Mapped[list["DispatchRoute"]] = relationship(
        back_populates="incident", cascade="all, delete-orphan"
    )
    decisions: Mapped[list["DecisionRecord"]] = relationship(back_populates="incident")


class DispatchRoute(Base):
    """Recommended or active road dispatch route connecting a resource to an incident."""

    __tablename__ = "dispatch_routes"
    __table_args__ = (
        Index("ix_dispatch_routes_incident_id", "incident_id"),
        Index("ix_dispatch_routes_resource_id", "resource_id"),
        Index("ix_dispatch_routes_status", "status"),
    )

    id:              Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    incident_id:     Mapped[uuid.UUID] = mapped_column(
                                           UUID(as_uuid=True),
                                           ForeignKey("incidents.id", ondelete="CASCADE"),
                                           nullable=False,
                                       )
    resource_id:     Mapped[uuid.UUID] = mapped_column(
                                           UUID(as_uuid=True),
                                           ForeignKey("emergency_resources.id", ondelete="CASCADE"),
                                           nullable=False,
                                       )
    distance_meters: Mapped[float]     = mapped_column(Float, nullable=False)
    eta_seconds:     Mapped[float]     = mapped_column(Float, nullable=False)
    route_geojson:   Mapped[dict]      = mapped_column(JSONB, nullable=False)
    status:          Mapped[str]       = mapped_column(String(32), nullable=False, default=DispatchStatus.recommended.value)
    created_at:      Mapped[datetime]  = mapped_column(
                                           DateTime(timezone=True),
                                           nullable=False,
                                           default=lambda: datetime.now(timezone.utc),
                                       )

    incident: Mapped["Incident"]          = relationship(back_populates="dispatch_routes")
    resource: Mapped["EmergencyResource"] = relationship(back_populates="dispatch_routes")


class ClassificationResultRecord(Base):
    """Persisted ML classification prediction linked to raw_reports or standalone API calls."""

    __tablename__ = "classification_results"
    __table_args__ = (
        Index("ix_classification_results_report_id", "report_id"),
        Index("ix_classification_results_external_report_id", "external_report_id"),
        Index("ix_classification_results_humanitarian_category", "humanitarian_category"),
    )

    id:                      Mapped[uuid.UUID]        = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    report_id:               Mapped[uuid.UUID | None] = mapped_column(
                                                            UUID(as_uuid=True),
                                                            ForeignKey("raw_reports.id", ondelete="SET NULL"),
                                                            nullable=True,
                                                        )
    external_report_id:      Mapped[str | None]       = mapped_column(String(255), nullable=True)
    is_informative:          Mapped[bool]             = mapped_column(Boolean, nullable=False, default=True)
    informative_confidence:  Mapped[float]            = mapped_column(Float, nullable=False, default=0.0)
    humanitarian_category:   Mapped[str | None]       = mapped_column(String(128), nullable=True)
    humanitarian_confidence: Mapped[float]            = mapped_column(Float, nullable=False, default=0.0)
    model_version:           Mapped[str | None]       = mapped_column(String(128), nullable=True)
    created_at:              Mapped[datetime]         = mapped_column(
                                                            DateTime(timezone=True),
                                                            nullable=False,
                                                            default=lambda: datetime.now(timezone.utc),
                                                        )

    report: Mapped["RawReport | None"] = relationship(back_populates="classification_results")
    decisions: Mapped[list["DecisionRecord"]] = relationship(
        back_populates="classification", cascade="all, delete-orphan"
    )


class DecisionRecord(Base):
    """Persisted triage decision produced by the Decision Engine."""

    __tablename__ = "decisions"
    __table_args__ = (
        Index("ix_decisions_classification_id", "classification_id"),
        Index("ix_decisions_incident_id", "incident_id"),
        Index("ix_decisions_suggested_priority", "suggested_priority"),
        Index("ix_decisions_human_review_required", "human_review_required"),
    )

    id:                    Mapped[uuid.UUID]        = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    classification_id:     Mapped[uuid.UUID]        = mapped_column(
                                                          UUID(as_uuid=True),
                                                          ForeignKey("classification_results.id", ondelete="CASCADE"),
                                                          nullable=False,
                                                      )
    incident_id:           Mapped[uuid.UUID | None] = mapped_column(
                                                          UUID(as_uuid=True),
                                                          ForeignKey("incidents.id", ondelete="SET NULL"),
                                                          nullable=True,
                                                      )
    suggested_priority:    Mapped[str]              = mapped_column(String(64), nullable=False)
    assigned_authority:    Mapped[str]              = mapped_column(String(128), nullable=False, default="operator_review")
    human_review_required: Mapped[bool]             = mapped_column(Boolean, nullable=False, default=True)
    reason_codes:          Mapped[list[str]]        = mapped_column(JSONB, nullable=False, default=list)
    created_at:            Mapped[datetime]         = mapped_column(
                                                          DateTime(timezone=True),
                                                          nullable=False,
                                                          default=lambda: datetime.now(timezone.utc),
                                                      )

    classification: Mapped["ClassificationResultRecord"] = relationship(back_populates="decisions")
    incident:       Mapped["Incident | None"]            = relationship(back_populates="decisions")


class FusionAssessmentRecord(Base):
    """Idempotent per-report unified four-modality fusion assessment."""

    __tablename__ = "fusion_assessments"
    __table_args__ = (
        Index("ix_fusion_assessments_report_id", "report_id", unique=True),
        Index("ix_fusion_assessments_incident_id", "incident_id"),
        Index("ix_fusion_assessments_fusion_status", "fusion_status"),
        Index("ix_fusion_assessments_requires_human_review", "requires_human_review"),
    )

    id:                       Mapped[uuid.UUID]        = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    report_id:                Mapped[uuid.UUID]        = mapped_column(
                                                             UUID(as_uuid=True),
                                                             ForeignKey("raw_reports.id", ondelete="CASCADE"),
                                                             nullable=False,
                                                             unique=True,
                                                         )
    incident_id:              Mapped[uuid.UUID | None] = mapped_column(
                                                             UUID(as_uuid=True),
                                                             ForeignKey("incidents.id", ondelete="SET NULL"),
                                                             nullable=True,
                                                         )
    is_report:                Mapped[bool]             = mapped_column(Boolean, nullable=False, default=False)
    incident_type:            Mapped[str]              = mapped_column(String(32), nullable=False, default="none")
    fusion_status:            Mapped[str]              = mapped_column(String(32), nullable=False, default="insufficient_evidence")
    fusion_strategy:          Mapped[str]              = mapped_column(String(64), nullable=False, default="late_fusion_discrete_v1")
    modality_agreement_ratio: Mapped[float | None]     = mapped_column(Float, nullable=True)
    requires_human_review:    Mapped[bool]             = mapped_column(Boolean, nullable=False, default=True)
    conflict_detected:        Mapped[bool]             = mapped_column(Boolean, nullable=False, default=False)
    location_conflict:        Mapped[bool]             = mapped_column(Boolean, nullable=False, default=False)
    assessment_payload:       Mapped[dict]             = mapped_column(JSONB, nullable=False, default=dict)
    created_at:               Mapped[datetime]         = mapped_column(
                                                             DateTime(timezone=True),
                                                             nullable=False,
                                                             default=lambda: datetime.now(timezone.utc),
                                                         )
    updated_at:               Mapped[datetime]         = mapped_column(
                                                             DateTime(timezone=True),
                                                             nullable=False,
                                                             default=lambda: datetime.now(timezone.utc),
                                                         )

    report:   Mapped["RawReport"]       = relationship()
    incident: Mapped["Incident | None"] = relationship()
