"""
AuraStream — shared Pydantic v2 schemas.
Single source of truth: API, bot, worker, adapters all import from here.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class Modality(str, Enum):
    text     = "text"
    image    = "image"
    audio    = "audio"
    location = "location"


class ReportStatus(str, Enum):
    received   = "received"
    processing = "processing"
    done       = "done"
    failed     = "failed"


class IncidentType(str, Enum):
    flood              = "flood"
    fire               = "fire"
    landslide          = "landslide"
    accident           = "accident"
    building_collapse  = "building_collapse"
    medical            = "medical"
    other              = "other"
    none               = "none"


class ResourceType(str, Enum):
    hospital     = "hospital"
    fire_station = "fire_station"
    police       = "police"
    ndrf_hub     = "ndrf_hub"


class IncidentStatus(str, Enum):
    open       = "open"
    dispatched = "dispatched"
    resolved   = "resolved"
    merged     = "merged"


class DispatchStatus(str, Enum):
    recommended = "recommended"
    dispatched  = "dispatched"
    arrived     = "arrived"


# ---------------------------------------------------------------------------
# RawReport — stored in raw_reports table
# ---------------------------------------------------------------------------

class RawReport(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id:             uuid.UUID     = Field(default_factory=uuid.uuid4)
    source:         str           = Field(..., description="Channel identifier, e.g. 'telegram' or 'x'")
    source_chat_id: str
    source_msg_id:  str
    user_hash:      str           = Field(..., description="SHA-256 of raw user/sender ID")
    received_at:    datetime      = Field(default_factory=datetime.utcnow)
    modality:       Modality
    text:           Optional[str] = None
    media_path:     Optional[str] = None
    lat:            Optional[float] = None
    lon:            Optional[float] = None
    lang:           Optional[str]  = None
    author_hash:    Optional[str]  = Field(default=None, description="SHA-256 of raw author/account/phone ID")
    source_url:     Optional[str]  = Field(default=None, description="Permalink or source URL if available")
    event_time:     Optional[datetime] = Field(default=None, description="Platform event timestamp if provided")
    channel_meta:   Optional[dict[str, Any]] = Field(default=None, description="Channel-specific structured metadata")
    raw_payload:    dict[str, Any] = Field(..., description="Full original platform payload as JSONB")
    status:         ReportStatus  = ReportStatus.received


# ---------------------------------------------------------------------------
# ExtractedDetails — written by worker after LLM/STT/VLM processing
# ---------------------------------------------------------------------------

class ExtractedDetails(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id:              uuid.UUID         = Field(default_factory=uuid.uuid4)
    report_id:       uuid.UUID
    is_report:       bool
    incident_type:   IncidentType      = IncidentType.none
    location_text:   Optional[str]     = None
    people_affected: Optional[int]     = None
    urgency_cues:    list[str]         = Field(default_factory=list)
    language:        Optional[str]     = None
    transcript:      Optional[str]     = None      # STT output
    image_caption:   Optional[str]     = None      # VLM output
    model:           str               = ""
    prompt_version:  str               = ""
    created_at:      datetime          = Field(default_factory=datetime.utcnow)


# ---------------------------------------------------------------------------
# OutboxEvent — internal; written atomically with RawReport
# ---------------------------------------------------------------------------

class OutboxEvent(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id:         uuid.UUID     = Field(default_factory=uuid.uuid4)
    topic:      str           = "reports.raw"
    payload:    dict[str, Any]
    created_at: datetime      = Field(default_factory=datetime.utcnow)
    locked_at:  Optional[datetime] = None
    attempts:   int           = 0
    status:     str           = "pending"   # pending | done | failed


# ---------------------------------------------------------------------------
# Geospatial Routing & Incident Management
# ---------------------------------------------------------------------------

class EmergencyResourceSchema(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id:              uuid.UUID     = Field(default_factory=uuid.uuid4)
    name:            str
    resource_type:   ResourceType
    district:        str
    lat:             float         = Field(..., ge=-90.0, le=90.0)
    lon:             float         = Field(..., ge=-180.0, le=180.0)
    total_units:     int           = Field(default=1, ge=0)
    available_units: int           = Field(default=1, ge=0)
    contact_phone:   Optional[str] = None
    is_active:       bool          = True


class IncidentSchema(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id:                  uuid.UUID      = Field(default_factory=uuid.uuid4)
    incident_code:       Optional[str]  = None
    incident_type:       IncidentType
    status:              IncidentStatus = IncidentStatus.open
    merged_into:         Optional[uuid.UUID] = None
    severity_score:      float          = Field(default=0.0, ge=0.0, le=10.0)
    district:            Optional[str]  = None
    location_text:       Optional[str]  = None
    centroid_lat:        float          = Field(..., ge=-90.0, le=90.0)
    centroid_lon:        float          = Field(..., ge=-180.0, le=180.0)
    report_count:        int            = Field(default=1, ge=1)
    people_affected_est: int            = Field(default=0, ge=0)
    first_seen_at:       datetime       = Field(default_factory=lambda: datetime.now(timezone.utc))
    last_updated_at:     datetime       = Field(default_factory=lambda: datetime.now(timezone.utc))


class DispatchRouteSchema(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id:              uuid.UUID      = Field(default_factory=uuid.uuid4)
    incident_id:     uuid.UUID
    resource_id:     uuid.UUID
    distance_meters: float          = Field(..., ge=0.0)
    eta_seconds:     float          = Field(..., ge=0.0)
    route_geojson:   dict[str, Any] = Field(..., description="GeoJSON LineString of the road path")
    status:          DispatchStatus = DispatchStatus.recommended
    created_at:      datetime       = Field(default_factory=lambda: datetime.now(timezone.utc))


class ReportExtractedEvent(BaseModel):
    """Outbox payload published to topic 'reports.extracted' after AI extraction."""

    model_config = ConfigDict(from_attributes=True)

    report_id:       uuid.UUID
    extracted_id:    uuid.UUID
    incident_type:   IncidentType
    location_text:   Optional[str]      = None
    people_affected: Optional[int]      = None
    urgency_cues:    list[str]          = Field(default_factory=list)
    lat:             Optional[float]    = None
    lon:             Optional[float]    = None
    received_at:           Optional[datetime] = None
    text:                  Optional[str]      = None
    transcript:            Optional[str]      = None
    image_caption:         Optional[str]      = None
    is_informative:        Optional[bool]     = None
    humanitarian_category: Optional[str]      = None
    suggested_priority:    Optional[str]      = None
    assigned_authority:    Optional[str]      = None
    human_review_required: bool               = False
    reason_codes:          list[str]          = Field(default_factory=list)
