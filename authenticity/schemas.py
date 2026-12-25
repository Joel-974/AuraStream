"""Pydantic v2 schemas for the unified authenticity dataset and split audit."""

from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


VeracityLabel = Literal["true", "false", "unverified"]
RumourLabel = Literal["rumour", "non-rumour"]


class UnifiedAuthenticityRecord(BaseModel):
    """Provenance-preserving unified record across CrisisMMD v2.0 and PHEME 9-Event."""

    sample_id: str
    source_dataset: Literal["crisismmd", "pheme"]
    source_split_original: Optional[str] = None
    event_id: str
    source_post_id: Optional[str] = None
    image_id: Optional[str] = None
    author_or_outlet_id: Optional[str] = None

    text_raw: Optional[str] = None
    text_clean: Optional[str] = None
    image_path: Optional[str] = None
    image_exists: bool = False
    image_width: Optional[int] = None
    image_height: Optional[int] = None
    image_phash: Optional[str] = None
    text_hash: Optional[str] = None
    modalities_present: list[Literal["text", "image"]] = Field(default_factory=list)

    # Strictly separated label axes (never merged or fabricated)
    rumour_label: Optional[RumourLabel] = None
    veracity_label: Optional[VeracityLabel] = None
    consistency_label: Optional[str] = None  # None until verified OOC dataset is added
    disaster_aux: dict[str, Optional[str]] = Field(default_factory=dict)
    original_label_raw: dict[str, Any] = Field(default_factory=dict)
    is_synthetic: bool = False

    # Leakage-safe partitioning
    group_key: str = ""
    assigned_split: Literal["train", "val", "test"] = "train"


class SplitAuditReport(BaseModel):
    """Automated verification report confirming zero cross-split and event leakage."""

    total_records: int
    split_counts: dict[str, int]
    dataset_split_counts: dict[str, dict[str, int]]
    overlap_source_post_id: dict[str, int]
    overlap_text_hash: dict[str, int]
    overlap_image_phash: dict[str, int]
    overlap_event_id: dict[str, int]
    crisismmd_veracity_labels_non_null: int
    crisismmd_consistency_labels_non_null: int
    pheme_non_rumour_veracity_non_null: int
    leakage_free: bool
