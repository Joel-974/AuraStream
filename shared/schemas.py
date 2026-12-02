"""
AuraStream — shared Pydantic v2 schemas.
Single source of truth: API, bot, worker, adapters all import from here.
"""
from __future__ import annotations

import uuid
from datetime import datetime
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
