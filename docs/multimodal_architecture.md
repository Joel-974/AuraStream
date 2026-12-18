# AuraStream Multimodal Architecture (Text, Image, Audio, Video)

## 1. Overview
AuraStream extends its Semester 1 text classification pipeline into a modular multimodal system using **late fusion**:
1. **Text** (`classification/` + `preprocessing/`): Trained TF-IDF + Naive Bayes baseline on CrisisMMD v2.0.
2. **Image** (`multimodal/image/`):
   * **Primary Model (ViT)**: Fine-tuned Vision Transformer (`models/vit_damage_model/final_huggingface_model`) for 3-class CrisisMMD v2.0 damage severity (`little_or_no_damage`, `mild_damage`, `severe_damage`).
   * **Fallback Model (MobileNetV3-Small)**: `models/image_mobilenetv3_damage.pt` (`train_image.py`, `notebooks/image_classifier_training.ipynb`).
   * **Preprocessing** (`image_preprocessor.py`): Validates JPEG/PNG/WEBP uploads up to 10 MB using Pillow.
   * **Held-Out Test Evaluation (`scripts/evaluate_vit_damage.py`, 529 CrisisMMD `damage/test.json` images)**:
     * Successful: `529 / 529` (`Failed: 0`), Evaluation time: `111.0s`
     * Accuracy: **`0.6692`** (`66.92%`)
     * Macro-F1: **`0.5880`**
     * Weighted-F1: **`0.6745`**
     * Confusion Matrix (`[little_or_no_damage, mild_damage, severe_damage]`): `[[37, 21, 13], [19, 61, 46], [16, 60, 256]]`
     * Saved artifacts: `reports/vit_damage_test_predictions.csv` and `reports/vit_damage_evaluation.json`.
3. **Audio** (`multimodal/audio/`): Separates `SpeechTranscriber` (Whisper-compatible) from `AudioDisasterClassifier` (sirens, distress, rainfall).
4. **Video** (`multimodal/video/`): Samples frames and aggregates `ImageDisasterClassifier` predictions into `VideoClassificationResult` (explicitly noting frame sampling is not full temporal modeling).
5. **Late Fusion** (`multimodal/fusion/`): `MultimodalFusionEngine` combines available modalities using configurable weights (`fusion_config.py`), flags conflicts for human review, and passes the consolidated `ClassificationResult` to `DecisionEngine`.

## 2. API Endpoints
* `POST /api/v1/classify/image`
* `POST /api/v1/classify/audio`
* `POST /api/v1/classify/video`
* `POST /api/v1/classify/multimodal`
