
"""
Image disaster classification interface for AuraStream.

Primary model: Fine-tuned Vision Transformer (ViT).
Fallback model: Fine-tuned MobileNetV3-Small.

Uses the saved model-specific preprocessing pipeline and preserves
the existing ModalityPrediction API response.
"""

import io
from pathlib import Path
from typing import List, Optional

from classification.config import MODELS_DIR
from multimodal.image.image_dataset import (
    DAMAGE_LABELS,
    get_image_transforms,
)
from multimodal.image.image_preprocessor import (
    PreprocessedImage,
    preprocess_image_bytes,
)
from multimodal.schemas import ModalityPrediction


class ImageDisasterClassifier:
    """ViT-first image classifier with MobileNetV3 fallback."""

    def __init__(self, weights_path: Optional[Path] = None):
        self.weights_path = weights_path or (
            MODELS_DIR / "image_mobilenetv3_damage.pt"
        )

        self.vit_path = (
            MODELS_DIR
            / "vit_damage_model"
            / "final_huggingface_model"
        )

        self._model = None
        self._processor = None
        self._transform = None
        self._labels: List[str] = list(DAMAGE_LABELS)
        self._backend = None
        self._load_error = None

        self._load_weights()

    def _load_weights(self) -> None:
        """Load ViT first; use MobileNetV3 if ViT is unavailable."""

        # Primary model: ViT
        try:
            from transformers import (
                AutoImageProcessor,
                AutoModelForImageClassification,
            )

            if not self.vit_path.is_dir():
                raise FileNotFoundError(
                    f"ViT model directory not found: {self.vit_path}"
                )

            processor = AutoImageProcessor.from_pretrained(
                str(self.vit_path),
                local_files_only=True,
            )

            model = AutoModelForImageClassification.from_pretrained(
                str(self.vit_path),
                local_files_only=True,
            )

            config_labels = model.config.id2label
            labels = [
                config_labels[i]
                if i in config_labels
                else config_labels[str(i)]
                for i in range(len(DAMAGE_LABELS))
            ]

            if labels != DAMAGE_LABELS:
                raise ValueError(
                    f"ViT label mismatch. Expected {DAMAGE_LABELS}, "
                    f"received {labels}"
                )

            model.eval()

            self._model = model
            self._processor = processor
            self._labels = labels
            self._backend = "vit"

            print("Image classifier: ViT loaded successfully.")
            return

        except Exception as exc:
            self._load_error = str(exc)
            print(f"ViT unavailable: {exc}")
            print("Attempting MobileNetV3 fallback...")

        # Fallback model: MobileNetV3
        try:
            import torch
            from multimodal.image.train_image import (
                build_mobilenet_v3_small,
            )

            if not self.weights_path.exists():
                raise FileNotFoundError(
                    f"MobileNetV3 weights not found: {self.weights_path}"
                )

            ckpt = torch.load(
                self.weights_path,
                map_location="cpu",
                weights_only=False,
            )

            labels = ckpt.get("labels", DAMAGE_LABELS)

            model = build_mobilenet_v3_small(
                num_classes=len(labels),
                pretrained=False,
            )

            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()

            self._model = model
            self._labels = list(labels)
            self._transform = get_image_transforms(is_train=False)
            self._processor = None
            self._backend = "mobilenetv3"

            print("Image classifier: MobileNetV3 fallback loaded.")

        except Exception as exc:
            self._model = None
            self._backend = None
            self._load_error = (
                f"ViT error: {self._load_error}; "
                f"MobileNetV3 error: {exc}"
            )
            print(f"Both image models unavailable: {self._load_error}")

    @property
    def is_available(self) -> bool:
        return self._model is not None

    @property
    def active_model(self) -> Optional[str]:
        return self._backend

    def predict_bytes(
        self,
        data: bytes,
        filename: str = "image.jpg",
    ) -> ModalityPrediction:

        prep: PreprocessedImage = preprocess_image_bytes(
            data,
            filename=filename,
        )

        if not prep.valid:
            return ModalityPrediction(
                modality="image",
                status="invalid_input",
                predicted_label=None,
                confidence=0.0,
                model_version="unavailable",
                notes=prep.error,
            )

        if not self.is_available:
            return ModalityPrediction(
                modality="image",
                status="model_unavailable",
                predicted_label=None,
                confidence=0.0,
                model_version="unavailable",
                notes=self._load_error,
            )

        try:
            import torch
            from PIL import Image

            img = Image.open(io.BytesIO(data)).convert("RGB")

            with torch.no_grad():

                if self._backend == "vit":
                    inputs = self._processor(
                        images=img,
                        return_tensors="pt",
                    )

                    logits = self._model(**inputs).logits

                else:
                    tensor = self._transform(img).unsqueeze(0)
                    logits = self._model(tensor)

                probs = torch.softmax(logits, dim=-1)[0].tolist()

            prob_dict = {
                lbl: round(float(prob), 4)
                for lbl, prob in zip(self._labels, probs)
            }

            top_label = max(prob_dict, key=prob_dict.get)
            top_conf = prob_dict[top_label]

            status = (
                "predicted"
                if top_conf >= 0.40
                else "low_confidence"
            )

            model_version = (
                "image-vit-damage-v1"
                if self._backend == "vit"
                else "image-mobilenetv3-damage-v1"
            )

            return ModalityPrediction(
                modality="image",
                status=status,
                predicted_label=top_label,
                confidence=top_conf,
                class_probabilities=prob_dict,
                model_version=model_version,
            )

        except Exception as exc:
            return ModalityPrediction(
                modality="image",
                status="error",
                predicted_label=None,
                confidence=0.0,
                model_version=f"image-{self._backend}-damage-v1",
                notes=f"Image inference failed: {exc}",
            )
