# AuraStream DistilBERT Text Classification

## 1. Overview
AuraStream upgrades its text classification module with **DistilBERT** (`distilbert-base-uncased`) for both CrisisMMD v2.0 tasks:
1. **Humanitarian** (8 classes)
2. **Informative** (2 classes)

The existing **TF-IDF + Multinomial Naive Bayes** baseline (`models/baseline_*.json`) is preserved as a fast CPU fallback.

## 2. Architecture & Backend Selection
* `classification/distilbert_classifier.py` (`DistilBERTDisasterClassifier`): Loads `models/distilbert_{task}/final_model` when present, applies `clean_text()` + `AutoTokenizer` (`max_length=128`, truncation/padding), and returns `ClassificationResult`.
* `classification/predict.py` (`DisasterClassifier`): Supports `backend="auto"` (default, or via `AURASTREAM_TEXT_BACKEND` env var), using DistilBERT if weights exist and falling back to Naive Bayes otherwise.

## 3. Training & Evaluation (Google Colab GPU)
* **Script**: `scripts/train_distilbert_text.py`
* **Notebook**: `notebooks/distilbert_text_training.ipynb`
* **Splits**: Reuses `get_dataset_splits(task)` (`train=13,608`, `dev=2,237`, `test=2,236/2,237`, zero leakage).
* **Config**: `distilbert-base-uncased`, `epochs=4`, `batch_size=16`, `lr=3e-5`, `EarlyStoppingCallback(patience=2)`, `RANDOM_SEED=42`.
* **Outputs**: `reports/distilbert_{task}_evaluation.json` and `reports/distilbert_{task}_test_predictions.csv` (with automatic comparison against `models/evaluation_{task}.json`).

## 4. Current Status
* Implementation, API integration, and unit tests are complete.
* Full DistilBERT GPU training has not been run yet (local machine is CPU-only); run `notebooks/distilbert_text_training.ipynb` on Google Colab GPU to generate the fine-tuned weights.
