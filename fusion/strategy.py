"""
fusion/strategy.py — Extensible Late Fusion Strategy for Four-Modality Assessment.

Implements:
  - `FusionStrategy` abstract base class for future fusion extensions.
  - `LateFusionStrategy`: discrete consensus + evidence-completeness late fusion.

Important invariants:
  - Never treats missing modalities as negative votes.
  - Never fabricates calibrated confidence scores or combines uncalibrated scores as probabilities.
  - Flags conflicting or single-modality disaster predictions for human review.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

from fusion.conflicts import detect_category_conflict
from fusion.schemas import (
    FusionStatus,
    ModalityConflict,
    ModalityName,
    ModalityPrediction,
)
from shared.schemas import IncidentType


@dataclass
class StrategyDecision:
    is_report: bool
    incident_type: IncidentType
    fusion_status: FusionStatus
    fusion_strategy: str
    calibrated_confidence: Optional[float]
    modality_agreement_ratio: Optional[float]
    requires_human_review: bool
    supporting_modalities: list[ModalityName] = field(default_factory=list)
    dissenting_modalities: list[ModalityName] = field(default_factory=list)
    category_conflicts: list[ModalityConflict] = field(default_factory=list)
    candidate_categories: dict[str, list[str]] = field(default_factory=dict)
    reason_codes: list[str] = field(default_factory=list)
    explanation: str = ""


class FusionStrategy(ABC):
    """Abstract fusion strategy interface so alternative fusion methods can plug in cleanly."""

    strategy_name: str = "base"

    @abstractmethod
    def fuse(
        self,
        *,
        active_predictions: dict[ModalityName, ModalityPrediction],
        missing_modalities: list[ModalityName],
        invalid_modalities: list[ModalityName],
        insufficient_modalities: list[ModalityName],
    ) -> StrategyDecision:
        ...


def _has_substantive_evidence(pred: ModalityPrediction) -> bool:
    """Check whether a positive disaster prediction is backed by any factual evidence."""
    if pred.evidence_text and pred.evidence_text.strip():
        return True
    if pred.urgency_cues:
        return True
    if pred.people_affected is not None and pred.people_affected > 0:
        return True
    if pred.location is not None and pred.location.has_any_location():
        return True
    # Specific hazard categories from upstream model with video/image/audio source ID
    if pred.incident_type != IncidentType.other and pred.source_id:
        return True
    return pred.incident_type != IncidentType.other


def _evidence_completeness_score(preds: list[ModalityPrediction]) -> int:
    """
    Deterministic factual completeness count (NOT a probability) used only as a
    transparent tie-breaker when modality vote counts are tied.
    """
    score = 0
    for pred in preds:
        if pred.evidence_text and pred.evidence_text.strip():
            score += 1
        if pred.location is not None and pred.location.has_any_location():
            score += 1
        if pred.urgency_cues:
            score += 1
        if pred.people_affected is not None:
            score += 1
        if pred.incident_type != IncidentType.other:
            score += 1
    return score


class LateFusionStrategy(FusionStrategy):
    """
    Baseline late fusion using discrete category agreement and factual evidence checks.

    Assumptions:
      - Upstream AuraStream extractors (LLM/VLM/STT) do not emit calibrated class
        probabilities; therefore, fusion votes discretely over normalized `IncidentType`
        predictions and keeps `calibrated_confidence=None` unless genuinely calibrated
        probabilities exist (not assumed here).
      - Each available modality gets equal baseline weight (1 vote), avoiding arbitrary
        uncalibrated score weighting.
    """

    strategy_name: str = "late_fusion_discrete_v1"

    def fuse(
        self,
        *,
        active_predictions: dict[ModalityName, ModalityPrediction],
        missing_modalities: list[ModalityName],
        invalid_modalities: list[ModalityName],
        insufficient_modalities: list[ModalityName],
    ) -> StrategyDecision:
        reason_codes: list[str] = []

        if missing_modalities:
            reason_codes.append("MISSING_MODALITIES_EXCLUDED")
        if invalid_modalities:
            reason_codes.append("INVALID_MODALITIES_QUARANTINED")
        if insufficient_modalities:
            reason_codes.append("INSUFFICIENT_MODALITY_EVIDENCE_PRESENT")

        if not active_predictions:
            if len(missing_modalities) == 4 and not invalid_modalities and not insufficient_modalities:
                reason_codes.append("ALL_MODALITIES_MISSING")
                explanation = "All four modalities are missing; no incident can be assessed."
            else:
                reason_codes.append("NO_VALID_MODALITY_EVIDENCE")
                explanation = "No valid or sufficient modality evidence is available to establish an incident."
            return StrategyDecision(
                is_report=False,
                incident_type=IncidentType.none,
                fusion_status=FusionStatus.insufficient_evidence,
                fusion_strategy=self.strategy_name,
                calibrated_confidence=None,
                modality_agreement_ratio=None,
                requires_human_review=True,
                reason_codes=reason_codes,
                explanation=explanation,
            )

        # Filter out degenerate positive `other` claims lacking any supporting evidence
        substantive_preds: dict[ModalityName, ModalityPrediction] = {}
        for mod, pred in active_predictions.items():
            if pred.is_report and not _has_substantive_evidence(pred):
                substantive_preds[mod] = pred.model_copy(
                    update={"is_report": False, "incident_type": IncidentType.none, "urgency_cues": []}
                )
                if "DEGENERATE_EMPTY_INCIDENT_DOWNGRADED" not in reason_codes:
                    reason_codes.append("DEGENERATE_EMPTY_INCIDENT_DOWNGRADED")
            else:
                substantive_preds[mod] = pred

        by_cat: dict[IncidentType, list[ModalityName]] = defaultdict(list)
        for mod, pred in substantive_preds.items():
            by_cat[pred.incident_type].append(mod)

        candidate_categories = {
            cat.value: [m.value for m in mods] for cat, mods in by_cat.items()
        }
        total_active = len(substantive_preds)

        # Case 1: Only 1 active modality
        if total_active == 1:
            only_mod, only_pred = next(iter(substantive_preds.items()))
            if not only_pred.is_report or only_pred.incident_type == IncidentType.none:
                reason_codes.append("SINGLE_MODALITY_NON_INCIDENT")
                return StrategyDecision(
                    is_report=False,
                    incident_type=IncidentType.none,
                    fusion_status=FusionStatus.insufficient_evidence,
                    fusion_strategy=self.strategy_name,
                    calibrated_confidence=None,
                    modality_agreement_ratio=1.0,
                    requires_human_review=False,
                    supporting_modalities=[only_mod],
                    candidate_categories=candidate_categories,
                    reason_codes=reason_codes,
                    explanation=f"Single available modality ({only_mod.value}) reports no disaster incident.",
                )

            reason_codes.append("SINGLE_MODALITY_ONLY")
            return StrategyDecision(
                is_report=True,
                incident_type=only_pred.incident_type,
                fusion_status=FusionStatus.single_modality,
                fusion_strategy=self.strategy_name,
                calibrated_confidence=None,
                modality_agreement_ratio=1.0,
                requires_human_review=True,
                supporting_modalities=[only_mod],
                candidate_categories=candidate_categories,
                reason_codes=reason_codes,
                explanation=(
                    f"Single available modality ({only_mod.value}) indicates "
                    f"'{only_pred.incident_type.value}'; human review recommended due to lack of cross-modal corroboration."
                ),
            )

        # Case 2: Unanimous agreement among 2+ active modalities
        if len(by_cat) == 1:
            agreed_cat, mods = next(iter(by_cat.items()))
            if agreed_cat == IncidentType.none:
                reason_codes.append("UNANIMOUS_NON_INCIDENT")
                return StrategyDecision(
                    is_report=False,
                    incident_type=IncidentType.none,
                    fusion_status=FusionStatus.insufficient_evidence,
                    fusion_strategy=self.strategy_name,
                    calibrated_confidence=None,
                    modality_agreement_ratio=1.0,
                    requires_human_review=False,
                    supporting_modalities=mods,
                    candidate_categories=candidate_categories,
                    reason_codes=reason_codes,
                    explanation=f"All {total_active} active modalities agree there is no genuine incident.",
                )

            reason_codes.append("UNANIMOUS_MULTIMODAL_AGREEMENT")
            return StrategyDecision(
                is_report=True,
                incident_type=agreed_cat,
                fusion_status=FusionStatus.unanimous_agreement,
                fusion_strategy=self.strategy_name,
                calibrated_confidence=None,
                modality_agreement_ratio=1.0,
                requires_human_review=True,
                supporting_modalities=mods,
                candidate_categories=candidate_categories,
                reason_codes=reason_codes,
                explanation=f"All {total_active} active modalities agree on '{agreed_cat.value}'.",
            )

        # Case 3: Disagreement across 2+ active modalities
        sorted_cats = sorted(
            by_cat.items(),
            key=lambda kv: (
                len(kv[1]),
                1 if kv[0] != IncidentType.none else 0,
                _evidence_completeness_score([substantive_preds[m] for m in kv[1]]),
                1 if kv[0] != IncidentType.other else 0,
            ),
            reverse=True,
        )
        top_cat, top_mods = sorted_cats[0]
        second_cat, second_mods = sorted_cats[1]
        top_votes = len(top_mods)
        second_votes = len(second_mods)

        if top_votes > total_active / 2.0:
            resolution = "strict_majority"
            fusion_status = FusionStatus.majority_agreement
            selected_cat = top_cat
            supporting = top_mods
            dissenting = [m for m in substantive_preds if m not in top_mods]
            reason_codes.extend(["MODALITY_CONFLICT", "MAJORITY_CONSENSUS"])
            explanation = (
                f"Majority ({top_votes}/{total_active}) modalities indicate '{selected_cat.value}'; "
                f"dissenting modalities={[m.value for m in dissenting]}."
            )
        elif top_votes > second_votes:
            resolution = "plurality_with_conflict"
            fusion_status = FusionStatus.conflicted
            selected_cat = top_cat
            supporting = top_mods
            dissenting = [m for m in substantive_preds if m not in top_mods]
            reason_codes.extend(["MODALITY_CONFLICT", "PLURALITY_WITH_CONFLICT"])
            explanation = (
                f"Plurality ({top_votes}/{total_active}) modalities indicate '{selected_cat.value}' "
                f"amid multi-way disagreement; human review mandated."
            )
        else:
            # Exact vote tie among top categories
            tied_cats = [(cat, mods) for cat, mods in sorted_cats if len(mods) == top_votes]
            tied_non_none = [(cat, mods) for cat, mods in tied_cats if cat != IncidentType.none]

            if len(tied_cats) == 2 and len(tied_non_none) == 1:
                # 1 hazard vs `none` tie: escalate plausible hazard for human verification
                haz_cat, haz_mods = tied_non_none[0]
                resolution = "hazard_vs_none_tie_escalated"
                fusion_status = FusionStatus.conflicted
                selected_cat = haz_cat
                supporting = haz_mods
                dissenting = [m for m in substantive_preds if m not in haz_mods]
                reason_codes.extend(["MODALITY_CONFLICT", "HAZARD_VS_NONE_TIE_ESCALATED"])
                explanation = (
                    f"Tie between '{haz_cat.value}' and 'none'; escalated '{haz_cat.value}' "
                    f"for mandatory human review rather than dropping potential emergency."
                )
            else:
                # Multiple disaster categories tied on vote count
                scored = [
                    (
                        _evidence_completeness_score([substantive_preds[m] for m in mods]),
                        cat,
                        mods,
                    )
                    for cat, mods in tied_non_none
                ]
                scored.sort(key=lambda x: x[0], reverse=True)
                if len(scored) >= 2 and scored[0][0] > scored[1][0]:
                    _, selected_cat, supporting = scored[0]
                    resolution = "tie_broken_by_evidence_completeness"
                    fusion_status = FusionStatus.conflicted
                    dissenting = [m for m in substantive_preds if m not in supporting]
                    reason_codes.extend(["MODALITY_CONFLICT", "TIE_BROKEN_BY_EVIDENCE_COMPLETENESS"])
                    explanation = (
                        f"Vote tie ({top_votes} each) broken by factual evidence completeness -> "
                        f"'{selected_cat.value}'; human review mandated."
                    )
                else:
                    # Irreconcilable tie with identical vote count & completeness
                    selected_cat = IncidentType.other
                    supporting = [m for _, mods in tied_non_none for m in mods]
                    dissenting = [m for m in substantive_preds if m not in supporting]
                    resolution = "unresolved_tie"
                    fusion_status = FusionStatus.conflicted
                    reason_codes.extend(["MODALITY_CONFLICT", "UNRESOLVED_HAZARD_TIE"])
                    tied_names = [c.value for c, _ in tied_non_none]
                    explanation = (
                        f"Unresolved tie across {tied_names} ({top_votes} votes each with equal evidence); "
                        f"assigned 'other' with candidate categories preserved for human review."
                    )

        conflicts = detect_category_conflict(
            substantive_preds,
            selected_category=selected_cat,
            resolution=resolution,
        )
        is_report = selected_cat != IncidentType.none
        agreement_ratio = round(len(supporting) / total_active, 4) if total_active > 0 else None

        return StrategyDecision(
            is_report=is_report,
            incident_type=selected_cat,
            fusion_status=fusion_status,
            fusion_strategy=self.strategy_name,
            calibrated_confidence=None,
            modality_agreement_ratio=agreement_ratio,
            requires_human_review=True,
            supporting_modalities=supporting,
            dissenting_modalities=dissenting,
            category_conflicts=conflicts,
            candidate_categories=candidate_categories,
            reason_codes=reason_codes,
            explanation=explanation,
        )
