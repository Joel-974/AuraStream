"""
fusion/missing.py — Missing-modality partitioning for Multimodal Fusion.

Core invariant:
  Missing modalities are NEVER treated as `IncidentType.none` or negative evidence.
  They are excluded from consensus voting and explicitly tracked in `missing_modalities`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from fusion.schemas import ModalityName, ModalityPrediction, ModalityStatus

ALL_MODALITIES: tuple[ModalityName, ...] = (
    ModalityName.text,
    ModalityName.image,
    ModalityName.audio,
    ModalityName.video,
)


@dataclass
class ModalityAvailabilityPartition:
    active_predictions: dict[ModalityName, ModalityPrediction] = field(default_factory=dict)
    available_modalities: list[ModalityName] = field(default_factory=list)
    missing_modalities: list[ModalityName] = field(default_factory=list)
    invalid_modalities: list[ModalityName] = field(default_factory=list)
    insufficient_modalities: list[ModalityName] = field(default_factory=list)


def partition_modality_availability(
    predictions: dict[ModalityName, ModalityPrediction],
    *,
    invalid_modalities: list[ModalityName] | None = None,
) -> ModalityAvailabilityPartition:
    """
    Partition all 4 AuraStream modalities into active, missing, invalid, and
    insufficient-evidence groups without treating missing modalities as negative votes.
    """
    invalid_set = set(invalid_modalities or [])
    partition = ModalityAvailabilityPartition(invalid_modalities=list(invalid_modalities or []))

    for modality in ALL_MODALITIES:
        if modality in invalid_set:
            continue

        pred = predictions.get(modality)
        if pred is None or pred.status == ModalityStatus.missing:
            partition.missing_modalities.append(modality)
            continue

        if pred.status == ModalityStatus.invalid:
            if modality not in partition.invalid_modalities:
                partition.invalid_modalities.append(modality)
            continue

        if pred.status == ModalityStatus.insufficient_evidence:
            partition.insufficient_modalities.append(modality)
            continue

        partition.available_modalities.append(modality)
        partition.active_predictions[modality] = pred

    return partition
