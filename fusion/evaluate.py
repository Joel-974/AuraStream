"""
fusion/evaluate.py — Four-Modality Fusion Evaluation Harness.

Evaluates all 15 modality combinations on an identical labeled test split:
  1-4:   Text only, Image only, Audio only, Video only
  5-10:  All 6 pairwise combinations
  11-14: All 4 three-modality combinations
  15:    All 4 modalities (Text + Image + Audio + Video)

Empirical status honesty rule:
  - Checks whether a genuine paired multimodal ground-truth dataset exists.
  - When no suitable labeled multimodal dataset is available, explicitly reports
    empirical evaluation as `BLOCKED` and NEVER fabricates real-world results.
  - Provides a clearly labeled synthetic fixture suite (`is_synthetic=True`)
    strictly for deterministic unit/harness verification.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from classification.metrics import compute_classification_metrics
from fusion.engine import MultimodalFusionEngine
from fusion.schemas import (
    ModalityName,
    ModalityPrediction,
    ModalityStatus,
    VideoFramePrediction,
    VideoPredictionInput,
)
from shared.schemas import IncidentType

ALL_15_MODALITY_SUBSETS: tuple[tuple[ModalityName, ...], ...] = (
    (ModalityName.text,),
    (ModalityName.image,),
    (ModalityName.audio,),
    (ModalityName.video,),
    (ModalityName.text, ModalityName.image),
    (ModalityName.text, ModalityName.audio),
    (ModalityName.text, ModalityName.video),
    (ModalityName.image, ModalityName.audio),
    (ModalityName.image, ModalityName.video),
    (ModalityName.audio, ModalityName.video),
    (ModalityName.text, ModalityName.image, ModalityName.audio),
    (ModalityName.text, ModalityName.image, ModalityName.video),
    (ModalityName.text, ModalityName.audio, ModalityName.video),
    (ModalityName.image, ModalityName.audio, ModalityName.video),
    (ModalityName.text, ModalityName.image, ModalityName.audio, ModalityName.video),
)


@dataclass(frozen=True)
class MultimodalEvalSample:
    report_id: str
    ground_truth: IncidentType
    modalities: dict[ModalityName, ModalityPrediction | VideoPredictionInput]
    split: str = "test"
    scenario_tag: str = "standard"


@dataclass
class EmpiricalDatasetCheck:
    status: str  # "READY" | "BLOCKED"
    dataset_path: Optional[str]
    reason: str
    available_modalities_found: list[str] = field(default_factory=list)


def check_empirical_multimodal_dataset(dataset_path: str | Path | None = None) -> EmpiricalDatasetCheck:
    """
    Verify whether a genuine labeled 4-modality dataset exists for empirical evaluation.
    Existing repository datasets (`data/sample.json`, `data/labels_template.json`,
    `data/sms_sample.json`, `data/calls/scripts.json`) are single-channel only and do
    not pair Text + Image + Audio + Video for the same ground-truth incident.
    """
    if dataset_path is not None:
        path = Path(dataset_path)
        if not path.is_file():
            return EmpiricalDatasetCheck(
                status="BLOCKED",
                dataset_path=str(path),
                reason=f"Specified multimodal evaluation dataset does not exist: {path}",
            )
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            return EmpiricalDatasetCheck(
                status="BLOCKED",
                dataset_path=str(path),
                reason=f"Failed to parse multimodal dataset JSON: {exc}",
            )
        if not isinstance(raw, list) or not raw:
            return EmpiricalDatasetCheck(
                status="BLOCKED",
                dataset_path=str(path),
                reason="Dataset is empty or not a JSON list of paired multimodal records.",
            )
        required_keys = {"ground_truth", "text", "image", "audio", "video"}
        paired = [r for r in raw if isinstance(r, dict) and required_keys.issubset(r.keys())]
        if not paired:
            return EmpiricalDatasetCheck(
                status="BLOCKED",
                dataset_path=str(path),
                reason=(
                    "Dataset lacks paired ground-truth records across all four modalities "
                    "(text, image, audio, video)."
                ),
            )
        return EmpiricalDatasetCheck(
            status="READY",
            dataset_path=str(path),
            reason=f"Found {len(paired)} paired 4-modality records.",
            available_modalities_found=["text", "image", "audio", "video"],
        )

    return EmpiricalDatasetCheck(
        status="BLOCKED",
        dataset_path=None,
        reason=(
            "No paired labeled 4-modality (Text + Image + Audio + Video) dataset exists in "
            "the repository. Existing datasets (`data/labels_template.json`, `data/sample.json`, "
            "`data/sms_sample.json`, `data/calls/scripts.json`) are single-channel only, and "
            "no real video inference pipeline or CrisisMMD image/video binary dataset is present."
        ),
        available_modalities_found=["text_single_channel_only", "audio_scripts_only"],
    )


def evaluate_subset(
    samples: Sequence[MultimodalEvalSample],
    subset: Sequence[ModalityName],
    *,
    engine: Optional[MultimodalFusionEngine] = None,
    is_synthetic: bool = True,
) -> dict[str, Any]:
    """
    Evaluate `engine` on a single modality subset over `samples`.
    """
    if not samples:
        raise ValueError("Cannot evaluate on empty sample list.")

    active_engine = engine or MultimodalFusionEngine()
    y_true: list[str] = []
    y_pred: list[str] = []
    latencies_ms: list[float] = []
    conflicts_count = 0
    false_positives = 0
    true_negatives = 0
    incorrect_agreements = 0
    duplicate_frames_suppressed = 0

    subset_set = set(subset)

    for sample in samples:
        inputs = [
            payload
            for mod, payload in sample.modalities.items()
            if mod in subset_set
        ]

        t0 = time.perf_counter()
        assessment = active_engine.fuse(sample.report_id, inputs)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        truth_val = sample.ground_truth.value
        pred_val = assessment.incident_type.value
        y_true.append(truth_val)
        y_pred.append(pred_val)

        if assessment.conflict_detected:
            conflicts_count += 1
        if sample.ground_truth == IncidentType.none:
            if assessment.is_report:
                false_positives += 1
            else:
                true_negatives += 1
        if (
            len(assessment.available_modalities) >= 2
            and not assessment.conflict_detected
            and pred_val != truth_val
        ):
            incorrect_agreements += 1
        if assessment.video_aggregation is not None:
            duplicate_frames_suppressed += assessment.video_aggregation.duplicate_frames_suppressed

    metrics = compute_classification_metrics(y_true, y_pred)
    neg_total = false_positives + true_negatives

    return {
        "configuration": "+".join(m.value for m in subset),
        "modalities": [m.value for m in subset],
        "is_synthetic": is_synthetic,
        "sample_count": len(samples),
        "accuracy": metrics["accuracy"],
        "macro_precision": metrics["macro_avg"]["precision"],
        "macro_recall": metrics["macro_avg"]["recall"],
        "macro_f1": metrics["macro_avg"]["f1-score"],
        "weighted_f1": metrics["weighted_avg"]["f1-score"],
        "classes": metrics["classes"],
        "confusion_matrix": metrics["confusion_matrix"],
        "per_class": metrics["per_class"],
        "diagnostics": {
            "conflicts_detected": conflicts_count,
            "false_positives_on_none": false_positives,
            "false_positive_rate_on_none": round(false_positives / neg_total, 4) if neg_total > 0 else 0.0,
            "incorrect_modality_agreements": incorrect_agreements,
            "duplicate_frames_suppressed": duplicate_frames_suppressed,
        },
        "latency_ms": {
            "mean": round(float(np.mean(latencies_ms)), 4),
            "p50": round(float(np.percentile(latencies_ms, 50)), 4),
            "p95": round(float(np.percentile(latencies_ms, 95)), 4),
        },
    }


def evaluate_all_15_configurations(
    samples: Sequence[MultimodalEvalSample],
    *,
    engine: Optional[MultimodalFusionEngine] = None,
    is_synthetic: bool = True,
    dataset_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Compare all 15 modality configurations on the identical `samples` split.
    Clearly reports empirical evaluation status (`BLOCKED` when no real paired dataset exists).
    """
    empirical_check = check_empirical_multimodal_dataset(dataset_path)
    results = [
        evaluate_subset(samples, subset, engine=engine, is_synthetic=is_synthetic)
        for subset in ALL_15_MODALITY_SUBSETS
    ]
    return {
        "empirical_evaluation_status": empirical_check.status,
        "empirical_block_reason": empirical_check.reason,
        "is_synthetic_benchmark": is_synthetic,
        "disclaimer": (
            "Synthetic benchmark verifies deterministic fusion mechanics and relative subset "
            "behavior only; it does NOT establish real-world empirical accuracy."
            if is_synthetic
            else "Empirical evaluation on paired labeled dataset."
        ),
        "split_size": len(samples),
        "configurations": results,
    }


def build_synthetic_benchmark_samples() -> list[MultimodalEvalSample]:
    """
    Deterministic synthetic 4-modality test cases covering all 8 IncidentType categories,
    single-modality errors, conflicts, false positives, and repeated video frames.
    Strictly for deterministic unit/harness verification — NOT real-world accuracy proof.
    """
    def _mp(
        rid: str,
        mod: ModalityName,
        cat: IncidentType,
        *,
        ev: str,
        loc: Optional[str] = "Aluva",
        people: Optional[int] = None,
        cues: Optional[list[str]] = None,
    ) -> ModalityPrediction:
        is_rep = cat != IncidentType.none
        return ModalityPrediction(
            report_id=rid,
            modality=mod,
            status=ModalityStatus.available,
            is_report=is_rep,
            incident_type=cat,
            evidence_text=ev,
            location={"location_text": loc} if (loc and is_rep) else None,
            people_affected=people if is_rep else None,
            urgency_cues=cues or ([] if not is_rep else [cat.value]),
        )

    def _vid(
        rid: str,
        cat: IncidentType,
        *,
        ev: str,
        n_dup_frames: int = 4,
        loc: Optional[str] = "Aluva",
    ) -> VideoPredictionInput:
        is_rep = cat != IncidentType.none
        frames = [
            VideoFramePrediction(
                frame_index=i,
                timestamp_secs=float(i) * 0.5,
                status="ok",
                is_report=is_rep,
                incident_type=cat.value,
                visual_evidence=ev,
                perceptual_hash=f"hash_{rid}_{cat.value}",
                urgency_cues=[cat.value] if is_rep else [],
            )
            for i in range(n_dup_frames)
        ]
        return VideoPredictionInput(
            report_id=rid,
            video_id=f"vid_{rid}",
            location={"location_text": loc} if (loc and is_rep) else None,
            frames=frames,
        )

    specs: list[tuple[str, IncidentType, IncidentType, IncidentType, IncidentType, IncidentType, str]] = [
        # Unanimous agreement across all 8 classes
        ("syn-01", IncidentType.flood, IncidentType.flood, IncidentType.flood, IncidentType.flood, IncidentType.flood, "Aluva market"),
        ("syn-02", IncidentType.fire, IncidentType.fire, IncidentType.fire, IncidentType.fire, IncidentType.fire, "Kalamassery"),
        ("syn-03", IncidentType.landslide, IncidentType.landslide, IncidentType.landslide, IncidentType.landslide, IncidentType.landslide, "Mundakkai"),
        ("syn-04", IncidentType.accident, IncidentType.accident, IncidentType.accident, IncidentType.accident, IncidentType.accident, "NH-66 Cherthala"),
        ("syn-05", IncidentType.building_collapse, IncidentType.building_collapse, IncidentType.building_collapse, IncidentType.building_collapse, IncidentType.building_collapse, "Harbor Lane"),
        ("syn-06", IncidentType.medical, IncidentType.medical, IncidentType.medical, IncidentType.medical, IncidentType.medical, "Kottayam"),
        ("syn-07", IncidentType.other, IncidentType.other, IncidentType.other, IncidentType.other, IncidentType.other, "Thrissur"),
        ("syn-08", IncidentType.none, IncidentType.none, IncidentType.none, IncidentType.none, IncidentType.none, ""),
        # 3 agree, 1 modality misclassifies (demonstrating fusion error correction over single noisy modality)
        ("syn-09", IncidentType.flood, IncidentType.other, IncidentType.flood, IncidentType.flood, IncidentType.flood, "Aluva"),
        ("syn-10", IncidentType.fire, IncidentType.fire, IncidentType.none, IncidentType.fire, IncidentType.fire, "Ernakulam"),
        ("syn-11", IncidentType.landslide, IncidentType.landslide, IncidentType.landslide, IncidentType.none, IncidentType.landslide, "Wayanad"),
        ("syn-12", IncidentType.accident, IncidentType.accident, IncidentType.accident, IncidentType.accident, IncidentType.other, "Kochi"),
        ("syn-13", IncidentType.none, IncidentType.other, IncidentType.none, IncidentType.none, IncidentType.none, ""),
        ("syn-14", IncidentType.medical, IncidentType.medical, IncidentType.none, IncidentType.medical, IncidentType.none, "Kollam"),
        # Incorrect agreement case (2 modalities agree incorrectly vs 2 correct)
        ("syn-15", IncidentType.building_collapse, IncidentType.accident, IncidentType.building_collapse, IncidentType.accident, IncidentType.building_collapse, "Calicut"),
        ("syn-16", IncidentType.flood, IncidentType.flood, IncidentType.flood, IncidentType.none, IncidentType.none, "Periyar"),
    ]

    samples: list[MultimodalEvalSample] = []
    for rid, truth, t_cat, i_cat, a_cat, v_cat, loc in specs:
        samples.append(
            MultimodalEvalSample(
                report_id=rid,
                ground_truth=truth,
                modalities={
                    ModalityName.text: _mp(rid, ModalityName.text, t_cat, ev=f"Text report: {t_cat.value}", loc=loc or None),
                    ModalityName.image: _mp(rid, ModalityName.image, i_cat, ev=f"Image caption: {i_cat.value}", loc=loc or None),
                    ModalityName.audio: _mp(rid, ModalityName.audio, a_cat, ev=f"Audio transcript: {a_cat.value}", loc=loc or None),
                    ModalityName.video: _vid(rid, v_cat, ev=f"Video visual: {v_cat.value}", loc=loc or None),
                },
            )
        )
    return samples


if __name__ == "__main__":
    report = evaluate_all_15_configurations(build_synthetic_benchmark_samples(), is_synthetic=True)
    print(f"EMPIRICAL_EVALUATION_STATUS: {report['empirical_evaluation_status']}")
    print(f"EMPIRICAL_BLOCK_REASON: {report['empirical_block_reason']}")
    print(f"SYNTHETIC_BENCHMARK_SPLIT_SIZE: {report['split_size']}")
    print(f"DISCLAIMER: {report['disclaimer']}")
    for cfg in report["configurations"]:
        d = cfg["diagnostics"]
        lat = cfg["latency_ms"]
        print(
            f"{cfg['configuration']:28s} | acc={cfg['accuracy']:.4f} | "
            f"macro_p={cfg['macro_precision']:.4f} | macro_r={cfg['macro_recall']:.4f} | "
            f"macro_f1={cfg['macro_f1']:.4f} | weighted_f1={cfg['weighted_f1']:.4f} | "
            f"fp_none={d['false_positives_on_none']} | conflicts={d['conflicts_detected']} | "
            f"dup_sup={d['duplicate_frames_suppressed']} | p50={lat['p50']:.4f}ms"
        )
