"""
Async PostgreSQL repository for AuraStream classification results and triage decisions.
Uses SQLAlchemy 2 AsyncSession from ingestion.db and models on ingestion.db.Base.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Optional, Sequence, Tuple

from sqlalchemy import or_, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import joinedload

from classification.schemas import (
    AuraStreamDecisionPayload,
    ClassificationResult,
    DecisionResult,
)
from ingestion.models import (
    ClassificationResultRecord,
    DecisionRecord,
    ExtractedDetails,
    FusionAssessmentRecord,
    Incident,
    OutboxEvent,
    RawReport,
)

if TYPE_CHECKING:
    from fusion.schemas import UnifiedIncidentAssessment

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
    """Async repository managing classification_results and decisions."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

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

    async def upsert_fusion_assessment(
        self,
        *,
        report_id: uuid.UUID,
        assessment: "UnifiedIncidentAssessment",
        incident_id: Optional[uuid.UUID] = None,
        commit: bool = False,
    ) -> None:
        """
        Idempotently persist or update a UnifiedIncidentAssessment keyed by `report_id`.
        Uses PostgreSQL ON CONFLICT (report_id) DO UPDATE so retries never duplicate rows.
        """
        now = datetime.now(timezone.utc)
        payload = assessment.model_dump(mode="json")
        values = {
            "id": assessment.assessment_id,
            "report_id": report_id,
            "incident_id": incident_id,
            "is_report": bool(assessment.is_report),
            "incident_type": assessment.incident_type.value,
            "fusion_status": assessment.fusion_status.value,
            "fusion_strategy": assessment.fusion_strategy,
            "modality_agreement_ratio": assessment.modality_agreement_ratio,
            "requires_human_review": bool(assessment.requires_human_review),
            "conflict_detected": bool(assessment.conflict_detected),
            "location_conflict": bool(assessment.location_conflict),
            "assessment_payload": payload,
            "created_at": assessment.created_at or now,
            "updated_at": now,
        }
        update_set = {
            "is_report": values["is_report"],
            "incident_type": values["incident_type"],
            "fusion_status": values["fusion_status"],
            "fusion_strategy": values["fusion_strategy"],
            "modality_agreement_ratio": values["modality_agreement_ratio"],
            "requires_human_review": values["requires_human_review"],
            "conflict_detected": values["conflict_detected"],
            "location_conflict": values["location_conflict"],
            "assessment_payload": values["assessment_payload"],
            "updated_at": now,
        }
        if incident_id is not None:
            update_set["incident_id"] = incident_id

        stmt = (
            pg_insert(FusionAssessmentRecord)
            .values(**values)
            .on_conflict_do_update(
                index_elements=["report_id"],
                set_=update_set,
            )
        )
        await self.session.execute(stmt)
        if commit:
            await self.session.commit()

    async def get_fusion_assessment_by_report(
        self,
        report_id: uuid.UUID,
    ) -> Optional[FusionAssessmentRecord]:
        """Fetch persisted fusion assessment for a single report_id."""
        stmt = select(FusionAssessmentRecord).where(
            FusionAssessmentRecord.report_id == report_id
        )
        return (await self.session.execute(stmt)).scalar_one_or_none()

    async def get_fusion_assessments_by_incident(
        self,
        incident_id: uuid.UUID,
    ) -> list[FusionAssessmentRecord]:
        """
        Fetch persisted fusion assessments linked to an incident either directly
        (`fusion_assessments.incident_id`) or via `raw_reports.incident_id`.
        """
        stmt = (
            select(FusionAssessmentRecord)
            .join(RawReport, FusionAssessmentRecord.report_id == RawReport.id)
            .where(
                or_(
                    FusionAssessmentRecord.incident_id == incident_id,
                    RawReport.incident_id == incident_id,
                )
            )
            .order_by(FusionAssessmentRecord.updated_at.desc())
        )
        return list((await self.session.execute(stmt)).scalars().all())

    async def get_incident_record(
        self,
        incident_id: uuid.UUID,
    ) -> Optional[Incident]:
        """Fetch an Incident row by ID."""
        stmt = select(Incident).where(Incident.id == incident_id)
        return (await self.session.execute(stmt)).scalar_one_or_none()

    async def get_report_fusion_bundle(
        self,
        report_id: uuid.UUID,
    ) -> tuple[
        Optional[RawReport],
        list[ExtractedDetails],
        Optional[FusionAssessmentRecord],
        Optional[OutboxEvent],
    ]:
        """
        Fetch RawReport, ExtractedDetails rows, FusionAssessmentRecord, and latest
        OutboxEvent for a given report_id.
        """
        raw_row = (
            await self.session.execute(select(RawReport).where(RawReport.id == report_id))
        ).scalar_one_or_none()
        if raw_row is None:
            return None, [], None, None

        extractions = list(
            (
                await self.session.execute(
                    select(ExtractedDetails)
                    .where(ExtractedDetails.report_id == report_id)
                    .order_by(ExtractedDetails.created_at.desc())
                )
            ).scalars().all()
        )
        fusion_row = await self.get_fusion_assessment_by_report(report_id)
        latest_outbox = (
            await self.session.execute(
                select(OutboxEvent)
                .where(OutboxEvent.report_id == report_id)
                .order_by(OutboxEvent.created_at.desc())
                .limit(1)
            )
        ).scalar_one_or_none()
        return raw_row, extractions, fusion_row, latest_outbox
