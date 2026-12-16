"""
fusion/engine.py — Multimodal Fusion Engine combining Text, Image, Audio, and Video.

Pipeline:
  1. Validate inputs and enforce strict per-report isolation (`CrossReportFusionError`).
  2. Aggregate video frame predictions into a deduplicated video prediction (if present).
  3. Partition available, missing, insufficient-evidence, and invalid modalities.
  4. Apply pluggable `FusionStrategy` (default: `LateFusionStrategy`).
  5. Reconcile location evidence and surface spatial/textual conflicts.
  6. Merge casualty counts (`max`, never `sum`), deduplicate urgency cues, and preserve
     verbatim per-modality evidence in a validated `UnifiedIncidentAssessment`.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

from fusion.conflicts import DEFAULT_LOCATION_CONFLICT_KM, reconcile_locations
from fusion.missing import partition_modality_availability
from fusion.normalizer import clean_urgency_cues
from fusion.schemas import (
    ModalityEvidenceRecord,
    ModalityName,
    ModalityPrediction,
    UnifiedIncidentAssessment,
    VideoAggregationResult,
    VideoPredictionInput,
)
from fusion.strategy import FusionStrategy, LateFusionStrategy
from fusion.validator import validate_modality_inputs
from fusion.video import DEFAULT_DEDUP_WINDOW_SECS, video_to_modality_prediction


class MultimodalFusionEngine:
    """
    Four-modality late fusion engine supporting Text, Image, Audio, and Video.
    """

    def __init__(
        self,
        *,
        strategy: Optional[FusionStrategy] = None,
        location_conflict_km: float = DEFAULT_LOCATION_CONFLICT_KM,
        video_dedup_window_secs: float = DEFAULT_DEDUP_WINDOW_SECS,
    ) -> None:
        self.strategy = strategy or LateFusionStrategy()
        self.location_conflict_km = location_conflict_km
        self.video_dedup_window_secs = video_dedup_window_secs

    def fuse(
        self,
        report_id: Any,
        inputs: Sequence[ModalityPrediction | VideoPredictionInput | Mapping[str, Any] | None],
    ) -> UnifiedIncidentAssessment:
        """
        Fuse available modality predictions for a single `report_id` into a
        validated `UnifiedIncidentAssessment`.
        """
        validated = validate_modality_inputs(report_id, inputs)

        predictions = dict(validated.modality_predictions)
        video_agg: Optional[VideoAggregationResult] = None

        if validated.video_input is not None:
            video_pred, video_agg = video_to_modality_prediction(
                validated.video_input,
                dedup_window_secs=self.video_dedup_window_secs,
            )
            predictions[ModalityName.video] = video_pred

        partition = partition_modality_availability(
            predictions,
            invalid_modalities=validated.invalid_modalities,
        )

        decision = self.strategy.fuse(
            active_predictions=partition.active_predictions,
            missing_modalities=partition.missing_modalities,
            invalid_modalities=partition.invalid_modalities,
            insufficient_modalities=partition.insufficient_modalities,
        )

        unified_location, loc_conflicts, reported_locations = reconcile_locations(
            partition.active_predictions,
            distance_threshold_km=self.location_conflict_km,
            intra_video_location_conflict=bool(
                video_agg.location_conflict_within_video if video_agg is not None else False
            ),
        )

        location_conflict = len(loc_conflicts) > 0
        requires_review = decision.requires_human_review or location_conflict

        reason_codes = list(decision.reason_codes)
        if location_conflict and "LOCATION_CONFLICT" not in reason_codes:
            reason_codes.append("LOCATION_CONFLICT")
        if video_agg is not None:
            for code in video_agg.reason_codes:
                if code not in reason_codes:
                    reason_codes.append(code)

        # Merge people_affected conservatively (MAX across positive/supporting modalities)
        relevant_preds = [
            partition.active_predictions[m]
            for m in (decision.supporting_modalities or list(partition.active_predictions.keys()))
            if m in partition.active_predictions and partition.active_predictions[m].is_report
        ]
        if not relevant_preds and decision.is_report:
            relevant_preds = [
                p for p in partition.active_predictions.values() if p.is_report
            ]

        people_counts = [
            p.people_affected for p in relevant_preds if p.people_affected is not None
        ]
        merged_people = max(people_counts) if people_counts else None

        merged_cues = (
            clean_urgency_cues([cue for p in relevant_preds for cue in p.urgency_cues])
            if decision.is_report
            else []
        )

        # Preserve verbatim source-specific evidence for all non-missing submitted modalities
        modality_evidence: dict[str, ModalityEvidenceRecord] = {}
        for mod, pred in predictions.items():
            modality_evidence[mod.value] = ModalityEvidenceRecord(
                modality=pred.modality,
                status=pred.status,
                source_id=pred.source_id,
                is_report=pred.is_report,
                incident_type=pred.incident_type,
                raw_category=pred.raw_category,
                confidence=pred.confidence,
                confidence_type=pred.confidence_type,
                confidence_is_calibrated=pred.confidence_is_calibrated,
                location=pred.location,
                people_affected=pred.people_affected,
                urgency_cues=pred.urgency_cues,
                evidence_text=pred.evidence_text,
                timestamp=pred.timestamp,
                model=pred.model,
                prompt_version=pred.prompt_version,
                metadata=pred.metadata,
            )

        explanation_parts = [decision.explanation]
        if location_conflict:
            explanation_parts.append(
                "Conflicting location information detected across modalities; operator verification required."
            )
        if validated.validation_warnings:
            explanation_parts.append(
                f"{len(validated.validation_warnings)} invalid modality input(s) quarantined."
            )

        return UnifiedIncidentAssessment(
            report_id=validated.report_id,
            is_report=decision.is_report,
            incident_type=decision.incident_type,
            fusion_status=decision.fusion_status,
            fusion_strategy=decision.fusion_strategy,
            calibrated_confidence=decision.calibrated_confidence,
            modality_agreement_ratio=decision.modality_agreement_ratio,
            requires_human_review=requires_review,
            location=unified_location,
            location_conflict=location_conflict,
            reported_locations=reported_locations,
            people_affected=merged_people,
            urgency_cues=merged_cues,
            available_modalities=partition.available_modalities,
            missing_modalities=partition.missing_modalities,
            invalid_modalities=partition.invalid_modalities,
            supporting_modalities=decision.supporting_modalities,
            dissenting_modalities=decision.dissenting_modalities,
            conflict_detected=bool(decision.category_conflicts) or location_conflict,
            category_conflicts=decision.category_conflicts,
            location_conflicts=loc_conflicts,
            candidate_categories=decision.candidate_categories,
            modality_evidence=modality_evidence,
            video_aggregation=video_agg,
            reason_codes=reason_codes,
            explanation=" ".join(part for part in explanation_parts if part),
            validation_warnings=validated.validation_warnings,
        )
