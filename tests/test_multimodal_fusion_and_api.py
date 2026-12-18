"""
Unit and FastAPI integration tests for Multimodal Fusion and API endpoints.
"""

from fastapi.testclient import TestClient

from main import app
from multimodal.fusion.fusion_engine import MultimodalFusionEngine
from multimodal.schemas import ModalityPrediction

client = TestClient(app)


def test_fusion_all_modalities_agree():
    engine = MultimodalFusionEngine()
    res = engine.fuse({
        "text": ModalityPrediction(modality="text", status="predicted", predicted_label="infrastructure_and_utility_damage", confidence=0.8),
        "image": ModalityPrediction(modality="image", status="predicted", predicted_label="infrastructure_and_utility_damage", confidence=0.9),
    })
    assert res.status == "fused"
    assert res.consolidated_label == "infrastructure_and_utility_damage"
    assert res.has_conflict is False
    assert res.modalities_used == ["image", "text"]


def test_fusion_missing_and_unavailable_modalities():
    engine = MultimodalFusionEngine()
    res = engine.fuse({
        "text": ModalityPrediction(modality="text", status="predicted", predicted_label="injured_or_dead_people", confidence=0.85),
        "image": ModalityPrediction(modality="image", status="model_unavailable", confidence=0.0),
    })
    assert res.status == "partial"
    assert res.consolidated_label == "injured_or_dead_people"
    assert res.modalities_used == ["text"]


def test_fusion_conflicting_predictions_flags_review():
    engine = MultimodalFusionEngine()
    res = engine.fuse({
        "text": ModalityPrediction(modality="text", status="predicted", predicted_label="injured_or_dead_people", confidence=0.8),
        "image": ModalityPrediction(modality="image", status="predicted", predicted_label="not_humanitarian", confidence=0.7),
    })
    assert res.status == "requires_review"
    assert res.has_conflict is True
    clf_res = engine.to_classification_result(res)
    assert clf_res.status == "low_confidence"


def test_fastapi_multimodal_endpoints():
    import io
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(120, 80, 40)).save(buf, format="JPEG")
    valid_jpeg = buf.getvalue()

    # Image endpoint (ViT active)
    r_img = client.post("/api/v1/classify/image", files={"file": ("flood.jpg", valid_jpeg, "image/jpeg")})
    assert r_img.status_code == 200
    assert r_img.json()["status"] in ("predicted", "low_confidence")

    # Audio endpoint
    r_aud = client.post("/api/v1/classify/audio", files={"file": ("siren.wav", b"1234", "audio/wav")})
    assert r_aud.status_code == 200
    assert r_aud.json()["status"] == "model_unavailable"

    # Video endpoint
    r_vid = client.post("/api/v1/classify/video", files={"file": ("clip.mp4", b"1234", "video/mp4")})
    assert r_vid.status_code == 200
    assert r_vid.json()["status"] == "model_unavailable"

    # Multimodal endpoint with text + valid image
    r_mm = client.post(
        "/api/v1/classify/multimodal",
        data={"report_id": "mm-001", "text": "Bridge collapsed in flash flood"},
        files={"image": ("flood.jpg", valid_jpeg, "image/jpeg")},
    )
    assert r_mm.status_code == 200
    data = r_mm.json()
    assert data["report_id"] == "mm-001"
    assert "image" in data["fusion"]["modalities_used"]
    assert data["decision"]["suggested_priority"] in ("immediate", "high", "medium", "low", "requires_review")
