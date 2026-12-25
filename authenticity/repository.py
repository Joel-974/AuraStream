"""Async repository for standalone authenticity_assessments persistence."""

from __future__ import annotations

import uuid
from typing import Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from authenticity.api_schemas import AuthenticityAssessmentResponse, ModalityAvailability, UncertaintyInfo
from authenticity.db_model import AuthenticityAssessmentRecord


def _split_report_id(report_id: Optional[str]) -> tuple[Optional[uuid.UUID], Optional[str]]:
    if not report_id:
        return None, None
    cleaned = report_id.strip()
    if not cleaned:
        return None, None
    try:
        return uuid.UUID(cleaned), None
    except ValueError:
        return None, cleaned


class AsyncAuthenticityRepository:
    """Async repository managing standalone authenticity_assessments rows."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def save_assessment(
        self,
        assessment: AuthenticityAssessmentResponse,
        *,
        commit: bool = True,
    ) -> AuthenticityAssessmentRecord:
        report_uuid, ext_id = _split_report_id(assessment.report_id)
        record = AuthenticityAssessmentRecord(
            id=assessment.assessment_id,
            report_id=report_uuid,
            external_report_id=ext_id,
            outcome=assessment.outcome,
            confidence=float(assessment.confidence),
            uncertainty=assessment.uncertainty.model_dump(),
            modality_availability=assessment.modality_availability.model_dump(),
            model_name=assessment.model_name,
            model_version=assessment.model_version,
            evidence_metadata=assessment.evidence_metadata,
            limitations=assessment.limitations,
            created_at=assessment.created_at,
        )
        self.session.add(record)
        await self.session.flush()
        if commit:
            await self.session.commit()
        return record

    async def get_assessment(self, assessment_id: uuid.UUID) -> Optional[AuthenticityAssessmentResponse]:
        stmt = select(AuthenticityAssessmentRecord).where(AuthenticityAssessmentRecord.id == assessment_id)
        row = (await self.session.execute(stmt)).scalar_one_or_none()
        if row is None:
            return None
        resolved_report = str(row.report_id) if row.report_id is not None else row.external_report_id
        return AuthenticityAssessmentResponse(
            assessment_id=row.id,
            report_id=resolved_report,
            outcome=row.outcome,  # type: ignore[arg-type]
            confidence=float(row.confidence),
            uncertainty=UncertaintyInfo(**(row.uncertainty or {})),
            modality_availability=ModalityAvailability(**(row.modality_availability or {})),
            model_name=row.model_name,
            model_version=row.model_version,
            evidence_metadata=row.evidence_metadata or {},
            limitations=list(row.limitations or []),
            persisted=True,
            created_at=row.created_at,
        )
