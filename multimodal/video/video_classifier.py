"""
Video disaster classification for AuraStream.
Aggregates frame-level predictions from ImageDisasterClassifier.
Note: Frame sampling does not provide full temporal video understanding.
"""

from collections import Counter
from typing import List, Optional

from multimodal.image.image_classifier import ImageDisasterClassifier
from multimodal.schemas import ModalityPrediction, VideoClassificationResult
from multimodal.video.video_processor import validate_video_bytes


class VideoDisasterClassifier:
    """Classifies video by sampling frames and aggregating image-level predictions."""

    def __init__(self, image_classifier: Optional[ImageDisasterClassifier] = None, frame_interval: int = 30):
        self.image_classifier = image_classifier or ImageDisasterClassifier()
        self.frame_interval = frame_interval

    def aggregate_frame_predictions(self, frame_preds: List[ModalityPrediction]) -> VideoClassificationResult:
        """Aggregate frame-level predictions into a single video-level result."""
        valid_preds = [p for p in frame_preds if p.status in ("predicted", "low_confidence") and p.predicted_label]
        if not valid_preds:
            return VideoClassificationResult(
                status="model_unavailable",
                predicted_label=None,
                confidence=0.0,
                frames_processed=len(frame_preds),
                frame_predictions=frame_preds,
                model_version="unavailable",
                notes="No valid frame-level predictions available (frame sampling only).",
            )

        counts = Counter(p.predicted_label for p in valid_preds)
        top_label = counts.most_common(1)[0][0]
        matching_confs = [p.confidence for p in valid_preds if p.predicted_label == top_label]
        avg_conf = round(sum(matching_confs) / len(matching_confs), 4)

        return VideoClassificationResult(
            status="predicted",
            predicted_label=top_label,
            confidence=avg_conf,
            frames_processed=len(frame_preds),
            frame_predictions=frame_preds,
            model_version="video-frame-agg-v1",
            notes="Aggregated from sampled frames (not full temporal modeling).",
        )

    def predict_bytes(self, data: bytes, filename: str = "video.mp4") -> VideoClassificationResult:
        prep = validate_video_bytes(data, filename=filename)
        if not prep.valid:
            return VideoClassificationResult(
                status="invalid_input",
                predicted_label=None,
                confidence=0.0,
                frames_processed=0,
                model_version="unavailable",
                notes=prep.error,
            )

        if not prep.frames:
            return VideoClassificationResult(
                status="model_unavailable",
                predicted_label=None,
                confidence=0.0,
                frames_processed=0,
                model_version="unavailable",
                notes="No frames extracted (OpenCV/video decoding not active or image weights unavailable).",
            )

        frame_preds = [
            self.image_classifier.predict_bytes(frame, filename=f"frame_{i}.jpg")
            for i, frame in enumerate(prep.frames)
        ]
        return self.aggregate_frame_predictions(frame_preds)
