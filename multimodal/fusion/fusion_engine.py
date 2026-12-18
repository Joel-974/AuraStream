"""
Late-fusion engine combining predictions from available modalities.
Preserves individual modality outputs, handles missing modalities and conflicts,
and converts consolidated results for the existing DecisionEngine.
"""

from collections import defaultdict
from typing import Dict, List, Optional

from classification.schemas import ClassificationResult
from multimodal.fusion.fusion_config import DEFAULT_MODALITY_WEIGHTS
from multimodal.schemas import ModalityPrediction, MultimodalFusionResult


class MultimodalFusionEngine:
    """Configurable weighted late-fusion engine."""

    def __init__(self, weights: Optional[Dict[str, float]] = None):
        self.weights = weights or dict(DEFAULT_MODALITY_WEIGHTS)

    def fuse(self, modality_results: Dict[str, ModalityPrediction]) -> MultimodalFusionResult:
        active = {
            m: res
            for m, res in modality_results.items()
            if res.status in ("predicted", "low_confidence") and res.predicted_label
        }

        if not active:
            return MultimodalFusionResult(
                status="no_modalities",
                consolidated_label=None,
                consolidated_confidence=0.0,
                modalities_used=[],
                has_conflict=False,
                modality_results=modality_results,
                fusion_notes=["No valid modality predictions available for fusion."],
            )

        label_scores: Dict[str, float] = defaultdict(float)
        total_weight = 0.0
        predicted_labels = set()

        for mod, res in active.items():
            w = self.weights.get(mod, 0.25)
            total_weight += w
            predicted_labels.add(res.predicted_label)
            label_scores[res.predicted_label] += w * res.confidence

        if total_weight > 0:
            for lbl in label_scores:
                label_scores[lbl] /= total_weight

        top_label = max(label_scores, key=label_scores.get)
        top_conf = round(min(1.0, max(0.0, label_scores[top_label])), 4)
        has_conflict = len(predicted_labels) > 1

        notes: List[str] = []
        if has_conflict:
            notes.append(f"Conflicting predictions across modalities: {sorted(predicted_labels)}")
        if len(active) < len(modality_results):
            notes.append("Some modalities were unavailable or invalid and excluded from fusion.")

        status = "requires_review" if has_conflict else ("fused" if len(active) > 1 else "partial")

        return MultimodalFusionResult(
            status=status,
            consolidated_label=top_label,
            consolidated_confidence=top_conf,
            modalities_used=sorted(active.keys()),
            has_conflict=has_conflict,
            modality_results=modality_results,
            fusion_notes=notes,
        )

    @staticmethod
    def to_classification_result(fusion: MultimodalFusionResult) -> ClassificationResult:
        """Convert MultimodalFusionResult into ClassificationResult for DecisionEngine."""
        if fusion.status == "no_modalities" or not fusion.consolidated_label:
            return ClassificationResult(
                status="model_unavailable",
                predicted_label=None,
                confidence=0.0,
                model_version="multimodal-fusion-v1",
            )

        status = "low_confidence" if fusion.has_conflict else "predicted"
        return ClassificationResult(
            status=status,
            predicted_label=fusion.consolidated_label,
            confidence=fusion.consolidated_confidence,
            model_version="multimodal-fusion-v1",
        )
