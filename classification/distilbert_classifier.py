"""
DistilBERT Text Classifier for AuraStream (Humanitarian 8-class & Informative 2-class).
Loads fine-tuned Hugging Face DistilBERT weights when available; otherwise returns
an explicit 'model_unavailable' status without breaking the baseline pipeline.
"""

from pathlib import Path
from typing import Dict, Optional, Union

from classification.config import MODELS_DIR
from classification.schemas import ClassificationResult, DisasterReportInput
from preprocessing.text_cleaner import clean_text


class DistilBERTDisasterClassifier:
    """Inference wrapper for fine-tuned DistilBERT disaster text models."""

    def __init__(self, task: str = "humanitarian", model_dir: Optional[Path] = None):
        self.task = task
        self.model_dir = model_dir or (MODELS_DIR / f"distilbert_{task}" / "final_model")
        self._model = None
        self._tokenizer = None
        self._device = "cpu"
        self._load_error: Optional[str] = None
        self._load_model()

    def _load_model(self) -> None:
        if not self.model_dir.is_dir():
            self._model = None
            self._load_error = f"DistilBERT model directory not found: {self.model_dir}"
            return

        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
            self._model = AutoModelForSequenceClassification.from_pretrained(
                str(self.model_dir), local_files_only=True
            ).to(self._device)
            self._model.eval()
        except Exception as exc:
            self._model = None
            self._tokenizer = None
            self._load_error = str(exc)

    @property
    def is_available(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    def predict(self, input_data: Union[str, DisasterReportInput, Dict]) -> ClassificationResult:
        text = None
        if isinstance(input_data, str):
            text = input_data
        elif isinstance(input_data, DisasterReportInput):
            text = input_data.text
        elif isinstance(input_data, dict):
            text = input_data.get("text")

        cleaned_text = clean_text(text) if isinstance(text, str) else ""
        if not cleaned_text:
            return ClassificationResult(
                status="no_text",
                predicted_label=None,
                confidence=0.0,
                class_probabilities={},
                model_version=f"{self.task}-distilbert-v1" if self.is_available else "unavailable",
            )

        if not self.is_available:
            return ClassificationResult(
                status="model_unavailable",
                predicted_label=None,
                confidence=0.0,
                class_probabilities={},
                model_version="unavailable",
            )

        try:
            import torch

            inputs = self._tokenizer(
                cleaned_text,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=128,
            ).to(self._device)

            with torch.no_grad():
                logits = self._model(**inputs).logits
                probs = torch.softmax(logits, dim=-1)[0].cpu().tolist()

            id2label = self._model.config.id2label
            prob_dict = {}
            for idx, p in enumerate(probs):
                lbl = id2label.get(idx, id2label.get(str(idx), str(idx)))
                prob_dict[lbl] = round(float(p), 4)

            top_class = max(prob_dict, key=prob_dict.get)
            top_conf = prob_dict[top_class]
            status = "predicted" if top_conf >= 0.35 else "low_confidence"

            return ClassificationResult(
                status=status,
                predicted_label=top_class,
                confidence=top_conf,
                class_probabilities=prob_dict,
                model_version=f"{self.task}-distilbert-v1",
            )
        except Exception:
            return ClassificationResult(
                status="error",
                predicted_label=None,
                confidence=0.0,
                class_probabilities={},
                model_version=f"{self.task}-distilbert-v1",
            )
