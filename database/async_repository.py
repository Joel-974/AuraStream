"""
Async PostgreSQL repository for AuraStream classification results, triage decisions,
and multimedia report attachments (`report_media`).

Uses SQLAlchemy 2 AsyncSession from ingestion.db and models on ingestion.db.Base.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Sequence, Tuple

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import joinedload

from classification.schemas import (
    AuraStreamDecisionPayload,
    ClassificationResult,
    DecisionResult,
)
from database.models import ReportMedia
from ingestion.models import ClassificationResultRecord, DecisionRecord, RawReport

_AUTHORITY_BY_CATEGORY: dict[str, str] = {
    "injured_or_dead_people": "medical_and_rescue",
    "infrastructure_and_utility_damage": "public_works_and_fire",
    "missing_or_found_people": "ndrf_and_police",
    "rescue_volunteering_or_donation_effort": "relief_coordination",
    "affected_individuals": "relief_coordination",
    "vehicle_damage": "traffic_and_police",
    "other_relevant_information": "emergency_operations_center",
    "not_humanitarian": "none",
}


def _resolve_authority(category: Optional[str], priority: str) -> str:
    if priority in ("invalid", "requires_review"):
        return "operator_review"
    if category and category in _AUTHORITY_BY_CATEGORY:
        return _AUTHORITY_BY_CATEGORY[category]
    return "operator_review"


def _coerce_uuid(value: uuid.UUID | str | None) -> tuple[Optional[uuid.UUID], Optional[str]]:
    """Split a UUID vs non-UUID external report identifier cleanly."""
    if value is None:
        return None, None
    if isinstance(value, uuid.UUID):
        return value, None
    cleaned = str(value).strip()
    if not cleaned:
        return None, None
    try:
        return uuid.UUID(cleaned), None
    except ValueError:
        return None, cleaned


class AsyncDecisionRepository:
    """Async repository managing classification_results, decisions, and report_media."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get_report_by_id_or_external(
        self,
        report_id: uuid.UUID | str,
    ) -> Optional[RawReport]:
        """Fetch a RawReport by UUID primary key or external source_msg_id."""
        report_uuid, ext_id = _coerce_uuid(report_id)
        if report_uuid is not None:
            stmt = select(RawReport).where(RawReport.id == report_uuid)
        elif ext_id is not None:
            stmt = (
                select(RawReport)
                .where(RawReport.source_msg_id == ext_id)
                .order_by(RawReport.received_at.desc())
                .limit(1)
            )
        else:
            return None

        return (await self.session.execute(stmt)).scalar_one_or_none()

    async def save_classification_and_decision(
        self,
        *,
        payload: Optional[AuraStreamDecisionPayload] = None,
        classification: Optional[ClassificationResult] = None,
        decision: Optional[DecisionResult] = None,
        report_id: uuid.UUID | str | None = None,
        external_report_id: Optional[str] = None,
        incident_id: Optional[uuid.UUID] = None,
        is_informative: Optional[bool] = None,
        informative_confidence: Optional[float] = None,
        humanitarian_category: Optional[str] = None,
        humanitarian_confidence: Optional[float] = None,
        model_version: Optional[str] = None,
        suggested_priority: Optional[str] = None,
        assigned_authority: Optional[str] = None,
        human_review_required: Optional[bool] = None,
        reason_codes: Optional[Sequence[str]] = None,
        commit: bool = False,
    ) -> Tuple[ClassificationResultRecord, DecisionRecord]:
        """
        Persist a ClassificationResultRecord and linked DecisionRecord atomically.
        Supports either an AuraStreamDecisionPayload / ClassificationResult+DecisionResult
        or explicit scalar arguments.
        """
        cls_obj = payload.classification if payload is not None else classification
        dec_obj = payload.decision if payload is not None else decision

        resolved_report_uuid, inferred_ext_id = _coerce_uuid(report_id)
        resolved_ext_id = external_report_id
        if resolved_ext_id is None:
            if payload is not None and payload.report_id:
                resolved_ext_id = payload.report_id
            elif inferred_ext_id is not None:
                resolved_ext_id = inferred_ext_id

        resolved_category = (
            humanitarian_category
            if humanitarian_category is not None
            else (cls_obj.predicted_label if cls_obj is not None else None)
        )
        resolved_hum_conf = (
            float(humanitarian_confidence)
            if humanitarian_confidence is not None
            else (float(cls_obj.confidence) if cls_obj is not None else 0.0)
        )

        if is_informative is not None:
            resolved_informative = bool(is_informative)
        elif cls_obj is not None:
            resolved_informative = (
                cls_obj.status not in ("no_text", "error")
                and resolved_category != "not_humanitarian"
            )
        else:
            resolved_informative = True

        if informative_confidence is not None:
            resolved_inf_conf = float(informative_confidence)
        elif cls_obj is not None:
            not_hum_prob = float((cls_obj.class_probabilities or {}).get("not_humanitarian", 0.0))
            resolved_inf_conf = (
                not_hum_prob
                if not resolved_informative and not_hum_prob > 0.0
                else max(0.0, min(1.0, 1.0 - not_hum_prob if cls_obj.class_probabilities else resolved_hum_conf))
            )
        else:
            resolved_inf_conf = resolved_hum_conf

        resolved_model_ver = (
            model_version
            if model_version is not None
            else (cls_obj.model_version if cls_obj is not None else None)
        )
        resolved_priority = (
            suggested_priority
            if suggested_priority is not None
            else (dec_obj.suggested_priority if dec_obj is not None else "requires_review")
        )
        resolved_review = (
            bool(human_review_required)
            if human_review_required is not None
            else (bool(dec_obj.human_review_required) if dec_obj is not None else True)
        )
        resolved_reasons = (
            list(reason_codes)
            if reason_codes is not None
            else (list(dec_obj.reason_codes) if dec_obj is not None else [])
        )
        resolved_authority = (
            assigned_authority
            if assigned_authority is not None
            else _resolve_authority(resolved_category, resolved_priority)
        )

        now = datetime.now(timezone.utc)
        cls_record = ClassificationResultRecord(
            id=uuid.uuid4(),
            report_id=resolved_report_uuid,
            external_report_id=resolved_ext_id,
            is_informative=resolved_informative,
            informative_confidence=resolved_inf_conf,
            humanitarian_category=resolved_category,
            humanitarian_confidence=resolved_hum_conf,
            model_version=resolved_model_ver,
            created_at=now,
        )
        self.session.add(cls_record)
        await self.session.flush()

        dec_record = DecisionRecord(
            id=uuid.uuid4(),
            classification_id=cls_record.id,
            incident_id=incident_id,
            suggested_priority=resolved_priority,
            assigned_authority=resolved_authority,
            human_review_required=resolved_review,
            reason_codes=resolved_reasons,
            created_at=now,
        )
        self.session.add(dec_record)
        await self.session.flush()

        if commit:
            await self.session.commit()

        return cls_record, dec_record

    async def get_latest_decision_for_report(
        self,
        report_id: uuid.UUID | str,
    ) -> Optional[DecisionRecord]:
        """
        Fetch the most recent DecisionRecord for a report, matching either
        raw_reports UUID (classification_results.report_id) or external string ID.
        """
        report_uuid, ext_id = _coerce_uuid(report_id)
        stmt = (
            select(DecisionRecord)
            .join(
                ClassificationResultRecord,
                DecisionRecord.classification_id == ClassificationResultRecord.id,
            )
            .options(joinedload(DecisionRecord.classification))
            .order_by(DecisionRecord.created_at.desc())
            .limit(1)
        )
        if report_uuid is not None:
            stmt = stmt.where(ClassificationResultRecord.report_id == report_uuid)
        elif ext_id is not None:
            stmt = stmt.where(ClassificationResultRecord.external_report_id == ext_id)
        else:
            return None

        return (await self.session.execute(stmt)).scalar_one_or_none()

    async def list_decisions(
        self,
        *,
        priority: Optional[str] = None,
        human_review_required: Optional[bool] = None,
        incident_id: Optional[uuid.UUID] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[DecisionRecord]:
        """Query stored decisions ordered newest-first with optional filters."""
        stmt = (
            select(DecisionRecord)
            .options(joinedload(DecisionRecord.classification))
            .order_by(DecisionRecord.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        if priority is not None:
            stmt = stmt.where(DecisionRecord.suggested_priority == priority)
        if human_review_required is not None:
            stmt = stmt.where(DecisionRecord.human_review_required == human_review_required)
        if incident_id is not None:
            stmt = stmt.where(DecisionRecord.incident_id == incident_id)

        return list((await self.session.execute(stmt)).scalars().all())

    async def save_report_media(
        self,
        report_id: uuid.UUID | str,
        *,
        media_type: str,
        mime_type: str,
        storage_backend: str,
        storage_uri: str,
        original_filename: Optional[str] = None,
        file_size_bytes: Optional[int] = None,
        checksum_sha256: Optional[str] = None,
        duration_seconds: Optional[float] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        extracted_text: Optional[str] = None,
        media_metadata: Optional[Dict[str, Any]] = None,
        commit: bool = False,
    ) -> ReportMedia:
        """
        Persist multimedia attachment metadata linked to an existing RawReport.
        Raises LookupError if the target report does not exist.
        """
        report = await self.get_report_by_id_or_external(report_id)
        if report is None:
            raise LookupError(f"Disaster report '{report_id}' not found.")

        record = ReportMedia(
            id=uuid.uuid4(),
            report_id=report.id,
            media_type=media_type,
            mime_type=mime_type,
            original_filename=original_filename,
            storage_backend=storage_backend,
            storage_uri=storage_uri,
            file_size_bytes=file_size_bytes,
            checksum_sha256=checksum_sha256,
            duration_seconds=duration_seconds,
            width=width,
            height=height,
            extracted_text=extracted_text,
            media_metadata=dict(media_metadata or {}),
            created_at=datetime.now(timezone.utc),
        )
        self.session.add(record)
        await self.session.flush()
        if commit:
            await self.session.commit()
            await self.session.refresh(record)
        return record

    async def get_media_for_report(
        self,
        report_id: uuid.UUID | str,
    ) -> list[ReportMedia]:
        """Fetch all persisted ReportMedia records linked to a RawReport."""
        report = await self.get_report_by_id_or_external(report_id)
        if report is None:
            return []

        stmt = (
            select(ReportMedia)
            .where(ReportMedia.report_id == report.id)
            .order_by(ReportMedia.created_at.asc(), ReportMedia.id.asc())
        )
        return list((await self.session.execute(stmt)).scalars().all())
