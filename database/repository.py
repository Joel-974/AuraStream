"""
Decision Repository for AuraStream.
Encapsulates persistence and queries for disaster reports, classification results, and decisions.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple
from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from classification.schemas import (
    AuraStreamDecisionPayload,
    ClassificationResult,
    DecisionResult,
    DisasterReportInput,
)
from database.models import (
    ClassificationResultRecord,
    DecisionRecord,
    DisasterReport,
    ReportMedia,
)


class DecisionRepository:
    """Repository managing PostgreSQL persistence for reports, predictions, and triage decisions."""

    def __init__(self, session: Session):
        self.session = session

    def save_report(self, report: DisasterReportInput, *, commit: bool = True) -> DisasterReport:
        """
        Persist a DisasterReportInput record.
        If a row with the same report_id already exists, update its fields and return it.
        """
        existing = self.get_report_by_report_id(report.report_id)
        latitude = report.location.latitude if report.location else None
        longitude = report.location.longitude if report.location else None
        address = report.location.address if report.location else None
        modalities = list(report.modalities_available or ["text"])
        metadata = dict(report.metadata or {})

        if existing is not None:
            existing.text = report.text
            existing.report_timestamp = report.timestamp
            existing.latitude = latitude
            existing.longitude = longitude
            existing.address = address
            existing.modalities_available = modalities
            existing.report_metadata = metadata
            record = existing
        else:
            record = DisasterReport(
                report_id=report.report_id,
                text=report.text,
                report_timestamp=report.timestamp,
                latitude=latitude,
                longitude=longitude,
                address=address,
                modalities_available=modalities,
                report_metadata=metadata,
            )
            self.session.add(record)

        self.session.flush()
        if commit:
            self.session.commit()
            self.session.refresh(record)
        return record

    def save_classification_result(
        self,
        report_pk: int,
        classification: ClassificationResult,
        *,
        commit: bool = True,
    ) -> ClassificationResultRecord:
        """Persist a ClassificationResult linked to a DisasterReport primary key."""
        record = ClassificationResultRecord(
            report_id=report_pk,
            status=classification.status,
            predicted_label=classification.predicted_label,
            confidence=classification.confidence,
            class_probabilities=dict(classification.class_probabilities),
            model_version=classification.model_version,
        )
        self.session.add(record)
        self.session.flush()
        if commit:
            self.session.commit()
            self.session.refresh(record)
        return record

    def save_decision(
        self,
        report_pk: int,
        classification_pk: int,
        decision: DecisionResult,
        *,
        decided_at: Optional[datetime] = None,
        commit: bool = True,
    ) -> DecisionRecord:
        """Persist a DecisionResult linked to both DisasterReport and ClassificationResultRecord."""
        kwargs = {
            "report_id": report_pk,
            "classification_id": classification_pk,
            "suggested_priority": decision.suggested_priority,
            "human_review_required": decision.human_review_required,
            "reason_codes": list(decision.reason_codes),
            "explanation": decision.explanation,
        }
        if decided_at is not None:
            kwargs["decided_at"] = decided_at

        record = DecisionRecord(**kwargs)
        self.session.add(record)
        self.session.flush()
        if commit:
            self.session.commit()
            self.session.refresh(record)
        return record

    def save_decision_payload(
        self,
        report: DisasterReportInput,
        payload: AuraStreamDecisionPayload,
        *,
        commit: bool = True,
    ) -> Tuple[DisasterReport, ClassificationResultRecord, DecisionRecord]:
        """
        Atomically persist a report, its classification result, and its decision
        from an AuraStreamDecisionPayload.
        """
        try:
            report_record = self.save_report(report, commit=False)
            classification_record = self.save_classification_result(
                report_record.id, payload.classification, commit=False
            )
            decision_record = self.save_decision(
                report_record.id,
                classification_record.id,
                payload.decision,
                decided_at=payload.timestamp,
                commit=False,
            )
            if commit:
                self.session.commit()
                self.session.refresh(report_record)
                self.session.refresh(classification_record)
                self.session.refresh(decision_record)
            return report_record, classification_record, decision_record
        except Exception:
            if commit:
                self.session.rollback()
            raise

    def save_batch_decision_payloads(
        self,
        items: Sequence[Tuple[DisasterReportInput, AuraStreamDecisionPayload]],
        *,
        commit: bool = True,
    ) -> List[Tuple[DisasterReport, ClassificationResultRecord, DecisionRecord]]:
        """Persist multiple report + decision payload pairs within a single transaction."""
        saved: List[Tuple[DisasterReport, ClassificationResultRecord, DecisionRecord]] = []
        try:
            for report, payload in items:
                saved.append(self.save_decision_payload(report, payload, commit=False))
            if commit:
                self.session.commit()
                for report_rec, cls_rec, dec_rec in saved:
                    self.session.refresh(report_rec)
                    self.session.refresh(cls_rec)
                    self.session.refresh(dec_rec)
            return saved
        except Exception:
            if commit:
                self.session.rollback()
            raise

    def get_report_by_report_id(self, report_id: str) -> Optional[DisasterReport]:
        """Fetch a persisted DisasterReport by its external string report_id."""
        stmt = select(DisasterReport).where(DisasterReport.report_id == report_id)
        return self.session.scalar(stmt)

    def get_latest_decision_for_report(self, report_id: str) -> Optional[DecisionRecord]:
        """Fetch the most recent DecisionRecord for a given external report_id."""
        stmt = (
            select(DecisionRecord)
            .join(DisasterReport, DecisionRecord.report_id == DisasterReport.id)
            .options(
                joinedload(DecisionRecord.report),
                joinedload(DecisionRecord.classification),
            )
            .where(DisasterReport.report_id == report_id)
            .order_by(DecisionRecord.decided_at.desc(), DecisionRecord.id.desc())
            .limit(1)
        )
        return self.session.scalar(stmt)

    def list_decisions(
        self,
        *,
        priority: Optional[str] = None,
        human_review_required: Optional[bool] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[DecisionRecord]:
        """Query stored decisions, optionally filtered by priority or human-review flag."""
        stmt = (
            select(DecisionRecord)
            .options(
                joinedload(DecisionRecord.report),
                joinedload(DecisionRecord.classification),
            )
            .order_by(DecisionRecord.decided_at.desc(), DecisionRecord.id.desc())
            .limit(limit)
            .offset(offset)
        )
        if priority is not None:
            stmt = stmt.where(DecisionRecord.suggested_priority == priority)
        if human_review_required is not None:
            stmt = stmt.where(DecisionRecord.human_review_required == human_review_required)
        return list(self.session.scalars(stmt).all())

    def save_report_media(
        self,
        report_id: str,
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
        commit: bool = True,
    ) -> ReportMedia:
        """
        Persist multimedia attachment metadata linked to an existing DisasterReport.
        Raises LookupError if the target report_id does not exist.
        """
        report = self.get_report_by_report_id(report_id)
        if report is None:
            raise LookupError(f"Disaster report '{report_id}' not found.")

        record = ReportMedia(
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
        )
        try:
            self.session.add(record)
            self.session.flush()
            if commit:
                self.session.commit()
                self.session.refresh(record)
            return record
        except Exception:
            if commit:
                self.session.rollback()
            raise

    def get_media_for_report(self, report_id: str) -> List[ReportMedia]:
        """Fetch all persisted ReportMedia records linked to an external report_id."""
        stmt = (
            select(ReportMedia)
            .join(DisasterReport, ReportMedia.report_id == DisasterReport.id)
            .where(DisasterReport.report_id == report_id)
            .order_by(ReportMedia.created_at.asc(), ReportMedia.id.asc())
        )
        return list(self.session.scalars(stmt).all())
