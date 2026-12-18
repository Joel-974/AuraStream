"""
Multimodal orchestration service for AuraStream.
Coordinates text, image, audio, video classifiers, late fusion, and DecisionEngine.
"""

from typing import Dict, Optional

from classification.decision_engine import DecisionEngine
from classification.predict import DisasterClassifier
from classification.schemas import DisasterReportInput
from multimodal.audio.audio_classifier import AudioDisasterClassifier
from multimodal.fusion.fusion_engine import MultimodalFusionEngine
from multimodal.image.image_classifier import ImageDisasterClassifier
from multimodal.schemas import (
    AudioClassificationResult,
    ModalityPrediction,
    MultimodalDecisionResponse,
    VideoClassificationResult,
)
from multimodal.video.video_classifier import VideoDisasterClassifier
from preprocessing.feature_extractor import to_classifier_input
from preprocessing.processor import preprocess_report


class MultimodalService:
    """Orchestrates all four modalities and late fusion."""

    def __init__(self):
        self.text_classifier = DisasterClassifier(task="humanitarian")
        self.image_classifier = ImageDisasterClassifier()
        self.audio_classifier = AudioDisasterClassifier()
        self.video_classifier = VideoDisasterClassifier(image_classifier=self.image_classifier)
        self.fusion_engine = MultimodalFusionEngine()
        self.decision_engine = DecisionEngine()

    def classify_text(self, report_id: str, text: str) -> ModalityPrediction:
        pre = preprocess_report({"report_id": report_id, "text": text})
        if pre.processing_status == "valid":
            res = self.text_classifier.predict(to_classifier_input(pre))
        else:
            res = self.text_classifier.predict(DisasterReportInput(report_id=report_id, text=text))

        return ModalityPrediction(
            modality="text",
            status=res.status if res.status != "no_text" else "invalid_input",
            predicted_label=res.predicted_label,
            confidence=res.confidence,
            class_probabilities=res.class_probabilities,
            model_version=res.model_version,
        )

    def classify_image(self, data: bytes, filename: str = "image.jpg") -> ModalityPrediction:
        return self.image_classifier.predict_bytes(data, filename=filename)

    def classify_audio(self, data: bytes, filename: str = "audio.wav") -> AudioClassificationResult:
        return self.audio_classifier.predict_bytes(data, filename=filename)

    def classify_video(self, data: bytes, filename: str = "video.mp4") -> VideoClassificationResult:
        return self.video_classifier.predict_bytes(data, filename=filename)

    def classify_multimodal(
        self,
        report_id: str = "multimodal-001",
        text: Optional[str] = None,
        image_bytes: Optional[bytes] = None,
        image_filename: str = "image.jpg",
        audio_bytes: Optional[bytes] = None,
        audio_filename: str = "audio.wav",
        video_bytes: Optional[bytes] = None,
        video_filename: str = "video.mp4",
    ) -> MultimodalDecisionResponse:
        modality_results: Dict[str, ModalityPrediction] = {}

        if text is not None:
            modality_results["text"] = self.classify_text(report_id, text)
        if image_bytes is not None:
            modality_results["image"] = self.classify_image(image_bytes, image_filename)
        if audio_bytes is not None:
            modality_results["audio"] = self.classify_audio(audio_bytes, audio_filename)
        if video_bytes is not None:
            modality_results["video"] = self.classify_video(video_bytes, video_filename)

        fusion = self.fusion_engine.fuse(modality_results)
        clf_res = self.fusion_engine.to_classification_result(fusion)
        decision = self.decision_engine.evaluate(clf_res)

        return MultimodalDecisionResponse(
            report_id=report_id,
            fusion=fusion,
            decision=decision,
        )
