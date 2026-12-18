"""
Unit tests for Image, Audio, and Video modality modules.
"""

from multimodal.audio.audio_classifier import AudioDisasterClassifier
from multimodal.audio.audio_preprocessor import preprocess_audio_bytes
from multimodal.image.image_classifier import ImageDisasterClassifier
from multimodal.image.image_preprocessor import preprocess_image_bytes
from multimodal.schemas import ModalityPrediction
from multimodal.video.video_classifier import VideoDisasterClassifier
from multimodal.video.video_processor import validate_video_bytes

def test_image_validation_and_invalid_payload():
    bad_ext = preprocess_image_bytes(b"123", filename="bad.txt")
    assert bad_ext.valid is False

    empty = preprocess_image_bytes(b"", filename="ok.jpg")
    assert empty.valid is False

    clf = ImageDisasterClassifier()
    res = clf.predict_bytes(b"fake-jpg-bytes", filename="flood.jpg")
    assert res.modality == "image"
    assert res.status == "invalid_input"


def test_audio_validation_transcription_and_classifier_fallback():
    bad_ext = preprocess_audio_bytes(b"123", filename="bad.txt")
    assert bad_ext.valid is False

    clf = AudioDisasterClassifier()
    res = clf.predict_bytes(b"fake-wav-bytes", filename="siren.wav")
    assert res.modality == "audio"
    assert res.status == "model_unavailable"
    assert res.transcription_status == "unavailable"


def test_video_validation_and_frame_aggregation():
    bad_ext = validate_video_bytes(b"123", filename="bad.txt")
    assert bad_ext.valid is False

    v_clf = VideoDisasterClassifier()
    res = v_clf.predict_bytes(b"fake-mp4-bytes", filename="clip.mp4")
    assert res.modality == "video"
    assert res.status == "model_unavailable"

    # Test frame-level aggregation with synthetic ModalityPredictions
    agg = v_clf.aggregate_frame_predictions([
        ModalityPrediction(modality="image", status="predicted", predicted_label="infrastructure_and_utility_damage", confidence=0.8),
        ModalityPrediction(modality="image", status="predicted", predicted_label="infrastructure_and_utility_damage", confidence=0.6),
        ModalityPrediction(modality="image", status="predicted", predicted_label="not_humanitarian", confidence=0.5),
    ])
    assert agg.status == "predicted"
    assert agg.predicted_label == "infrastructure_and_utility_damage"
    assert agg.confidence == 0.7
    assert agg.frames_processed == 3
