"""
Standalone inference service for AuraStream Authenticity Verification.
Runs calibrated DistilBERT + ResNet50 ConcatFusionClassifier with MC Dropout
uncertainty and explicit missing-modality handling. Never exposes local paths.
"""

from __future__ import annotations

import io
import json
import logging
import os
import threading
import uuid
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, UnidentifiedImageError
from torchvision import transforms
from transformers import AutoTokenizer

from authenticity.api_schemas import (
    AuthenticityAssessmentResponse,
    ModalityAvailability,
    UncertaintyInfo,
)
from authenticity.calibration import (
    assess_consistency_outcome,
    predictive_entropy,
    softmax_with_temperature,
)
from authenticity.cleaning import clean_disaster_text
from authenticity.config import MANIFESTS_DIR, MIN_IMAGE_HEIGHT, MIN_IMAGE_WIDTH, PROJECT_ROOT
from authenticity.multimodal_models import ConcatFusionClassifier

logger = logging.getLogger("aurastream.authenticity.service")

ALLOWED_IMAGE_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp"}
MAX_IMAGE_BYTES = int(os.environ.get("AUTH_MAX_IMAGE_BYTES", str(10 * 1024 * 1024)))

MODEL_NAME = "distilbert-resnet50-concat-consistency"
MODEL_VERSION = "mediaeval2016-concat-v1"
DEFAULT_CKPT_PATH = Path(
    os.environ.get(
        "AUTH_CHECKPOINT_PATH",
        str(PROJECT_ROOT / "models" / "authenticity" / "mediaeval2016_multimedia_concat" / "best_model.pt"),
    )
)
DEFAULT_EVAL_PATH = Path(
    os.environ.get(
        "AUTH_EVAL_MANIFEST_PATH",
        str(MANIFESTS_DIR / "eval_mediaeval2016_multimedia_concat.json"),
    )
)

_IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class InvalidUploadError(ValueError):
    """Raised when an uploaded image fails MIME, dimension, or decode validation."""


class OversizedUploadError(ValueError):
    """Raised when an uploaded image exceeds MAX_IMAGE_BYTES."""


class AuthenticityInferenceError(RuntimeError):
    """Raised when model inference fails unexpectedly (safe, path-free error)."""


class AuthenticityService:
    """Lazy-loading multimodal consistency & uncertainty assessment service."""

    def __init__(
        self,
        *,
        checkpoint_path: Path = DEFAULT_CKPT_PATH,
        eval_manifest_path: Path = DEFAULT_EVAL_PATH,
        mc_passes: int = 6,
    ) -> None:
        self.checkpoint_path = checkpoint_path
        self.eval_manifest_path = eval_manifest_path
        self.mc_passes = mc_passes
        self._model: Optional[ConcatFusionClassifier] = None
        self._tokenizer: Any = None
        self._temperature: float = 1.0
        self._load_attempted = False
        self._device = "cpu"
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()

    @property
    def is_model_available(self) -> bool:
        if not self._load_attempted:
            with self._load_lock:
                if not self._load_attempted:
                    self._try_load()
        return self._model is not None

    def _try_load(self) -> None:
        try:
            if not self.checkpoint_path.is_file():
                logger.warning("Authenticity checkpoint unavailable; running in inconclusive fallback mode.")
                return
            if self.eval_manifest_path.is_file():
                meta = json.loads(self.eval_manifest_path.read_text(encoding="utf-8"))
                self._temperature = float(meta.get("calibration_metrics", {}).get("temperature", 1.0))

            self._tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased", local_files_only=True)
            model = ConcatFusionClassifier(num_classes=2)
            state = torch.load(self.checkpoint_path, map_location=self._device, weights_only=True)
            model.load_state_dict(state)
            model.eval()
            self._model = model
        except Exception as exc:
            logger.warning("Failed to load authenticity model (%s); falling back gracefully.", exc)
            self._model = None
        finally:
            self._load_attempted = True

    @staticmethod
    def validate_and_decode_image(
        image_bytes: bytes,
        content_type: Optional[str],
    ) -> tuple[Image.Image, dict[str, Any]]:
        if len(image_bytes) == 0:
            raise InvalidUploadError("Uploaded image file is empty.")
        if len(image_bytes) > MAX_IMAGE_BYTES:
            raise OversizedUploadError(f"Image exceeds maximum allowed size of {MAX_IMAGE_BYTES} bytes.")

        if content_type:
            mime = content_type.split(";")[0].strip().lower()
            if mime not in ALLOWED_IMAGE_CONTENT_TYPES:
                raise InvalidUploadError(f"Unsupported image media type '{mime}'. Allowed: JPEG, PNG, WebP.")

        try:
            with Image.open(io.BytesIO(image_bytes)) as img:
                rgb = img.convert("RGB")
                w, h = rgb.size
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise InvalidUploadError("Uploaded file could not be decoded as a valid image.") from exc

        if w < MIN_IMAGE_WIDTH or h < MIN_IMAGE_HEIGHT:
            raise InvalidUploadError(
                f"Image resolution {w}x{h} is below minimum {MIN_IMAGE_WIDTH}x{MIN_IMAGE_HEIGHT}."
            )
        return rgb, {"width": w, "height": h}

    def assess(
        self,
        *,
        text: Optional[str] = None,
        image_bytes: Optional[bytes] = None,
        image_content_type: Optional[str] = None,
        report_id: Optional[str] = None,
    ) -> AuthenticityAssessmentResponse:
        text_provided = text is not None and len(text.strip()) > 0
        image_provided = image_bytes is not None

        cleaned_text = clean_disaster_text(text) if text_provided else ""
        text_valid = len(cleaned_text) > 0

        decoded_img: Optional[Image.Image] = None
        img_meta: dict[str, Any] = {}
        image_valid = False
        if image_bytes is not None:
            decoded_img, img_meta = self.validate_and_decode_image(image_bytes, image_content_type)
            image_valid = True

        modality_info = ModalityAvailability(
            text_provided=text_provided,
            image_provided=image_provided,
            text_valid=text_valid,
            image_valid=image_valid,
        )

        limitations = [
            "Model predictions reflect learned cross-modal patterns on MediaEval 2016 and do not constitute external fact-checking.",
            "A 'consistent' outcome indicates alignment between text and image cues only, not proof that a disaster report is factually true.",
        ]

        # Missing modality -> explicitly inconclusive
        if not text_valid or not image_valid:
            return AuthenticityAssessmentResponse(
                assessment_id=uuid.uuid4(),
                report_id=report_id,
                outcome="inconclusive",
                confidence=0.0,
                uncertainty=UncertaintyInfo(temperature_scaled=False, mc_passes=0),
                modality_availability=modality_info,
                model_name=MODEL_NAME,
                model_version=MODEL_VERSION,
                evidence_metadata={
                    "prediction_source": "modality_gate",
                    "external_fact_check": False,
                    "reason_codes": ["MISSING_MODALITY_INCONCLUSIVE"],
                    "image_dimensions": img_meta or None,
                },
                limitations=limitations + [
                    "Cross-modal consistency assessment requires both valid text and a valid image."
                ],
            )

        if not self.is_model_available or self._model is None or self._tokenizer is None:
            return AuthenticityAssessmentResponse(
                assessment_id=uuid.uuid4(),
                report_id=report_id,
                outcome="inconclusive",
                confidence=0.0,
                uncertainty=UncertaintyInfo(temperature_scaled=False, mc_passes=0),
                modality_availability=modality_info,
                model_name=MODEL_NAME,
                model_version=MODEL_VERSION,
                evidence_metadata={
                    "prediction_source": "model_unavailable_fallback",
                    "external_fact_check": False,
                    "reason_codes": ["MODEL_UNAVAILABLE_INCONCLUSIVE"],
                    "image_dimensions": img_meta,
                },
                limitations=limitations + ["Trained model weights are not currently loaded on this host."],
            )

        try:
            enc = self._tokenizer(
                [cleaned_text],
                truncation=True,
                padding="max_length",
                max_length=96,
                return_tensors="pt",
            )
            img_tensor = _IMAGE_TRANSFORM(decoded_img).unsqueeze(0)
            has_t = torch.tensor([1], dtype=torch.long)
            has_i = torch.tensor([1], dtype=torch.long)

            # Deterministic cosine similarity + MC Dropout uncertainty passes (serialized for thread-safety)
            with self._infer_lock:
                self._model.eval()
                with torch.no_grad():
                    _, cos_t = self._model(
                        enc["input_ids"], enc["attention_mask"], img_tensor, has_t, has_i
                    )
                    cos_sim = float(cos_t.item())

                    for m in self._model.modules():
                        if isinstance(m, nn.Dropout):
                            m.train()
                    pass_probs = []
                    for _ in range(self.mc_passes):
                        logits, _ = self._model(
                            enc["input_ids"], enc["attention_mask"], img_tensor, has_t, has_i
                        )
                        pass_probs.append(softmax_with_temperature(logits.cpu().numpy(), self._temperature))
                    self._model.eval()
        except Exception as exc:
            logger.error("Authenticity inference failed (%s)", type(exc).__name__)
            raise AuthenticityInferenceError("Authenticity model inference failed.") from exc

        stacked = np.stack(pass_probs, axis=0)
        mean_probs = np.mean(stacked, axis=0)
        epi_std = float(np.mean(np.std(stacked, axis=0)))
        ent = float(predictive_entropy(mean_probs)[0])
        p_consistent = float(mean_probs[0, 0])
        p_suspicious = float(mean_probs[0, 1])

        gated = assess_consistency_outcome(
            prob_consistent=p_consistent,
            prob_suspicious=p_suspicious,
            entropy=ent,
            epistemic_std=epi_std,
            cosine_similarity=cos_sim,
            has_text=True,
            has_image=True,
        )
        confidence = max(p_consistent, p_suspicious)

        return AuthenticityAssessmentResponse(
            assessment_id=uuid.uuid4(),
            report_id=report_id,
            outcome=gated["consistency_outcome"],
            confidence=round(confidence, 4),
            uncertainty=UncertaintyInfo(
                predictive_entropy=round(ent, 4),
                epistemic_std=round(epi_std, 4),
                temperature_scaled=True,
                mc_passes=self.mc_passes,
            ),
            modality_availability=modality_info,
            model_name=MODEL_NAME,
            model_version=MODEL_VERSION,
            evidence_metadata={
                "prediction_source": "model_inference",
                "external_fact_check": False,
                "prob_consistent": gated["prob_consistent"],
                "prob_suspicious": gated["prob_suspicious"],
                "cross_modal_cosine_similarity": gated["cosine_similarity"],
                "reason_codes": gated["reason_codes"],
                "image_dimensions": img_meta,
            },
            limitations=limitations,
        )
