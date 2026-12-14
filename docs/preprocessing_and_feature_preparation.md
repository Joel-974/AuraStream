# AuraStream Module 2: Preprocessing & Feature Preparation

## 1. Purpose
Module 2 cleans, normalizes, and validates incoming disaster reports (and CrisisMMD dataset records) before passing them to **Module 3 (Classification & Decision Engine)** and **Module 4 (Storage)**.

## 2. Architecture & Files
* `preprocessing/config.py` — Version, data directory (`AURASTREAM_DATA_DIR`), and supported CrisisMMD tasks.
* `preprocessing/schemas.py` — `PreprocessedReport`, `BatchPreprocessingStats`, `BatchPreprocessingResponse` (reusing `DisasterReportInput` and `LocationModel` from `classification/schemas.py`).
* `preprocessing/text_cleaner.py` — `clean_text()` normalizes Unicode, HTML entities, URLs, mentions, `#hashtags`, repeated punctuation, and whitespace while preserving numbers, negations, locations, and disaster keywords.
* `preprocessing/validator.py` — `validate_report()` checks required fields (`report_id`, `text`), timestamps, and coordinate bounds without rejecting valid records missing optional fields.
* `preprocessing/dataset_loader.py` — `load_local_crisismmd_split()` loads local CrisisMMD JSON files, validates columns, deduplicates, and cleans text.
* `preprocessing/feature_extractor.py` — `extract_tokens()` and `to_classifier_input()`. **Boundary**: Module 2 handles text cleaning; Module 3 (`classification/baseline_model.py`) owns `PureTfidfVectorizer`.
* `preprocessing/processor.py` — `preprocess_report()` for single-report processing.
* `preprocessing/batch_processor.py` — `preprocess_batch()` for order-preserving, fault-isolated batch processing.
* `preprocessing/storage_interface.py` — `PreprocessingStorageInterface` and `InMemoryPreprocessingStore` (reads `DATABASE_URL` from environment variables; no hardcoded credentials).
* `preprocessing/router.py` — FastAPI router mounted in `main.py` exposing `POST /api/v1/preprocess/report` and `POST /api/v1/preprocess/batch`.

## 3. Environment Variables
* `AURASTREAM_DATA_DIR` (optional): Override local CrisisMMD dataset directory.
* `DATABASE_URL` (optional): PostgreSQL connection string for Module 4 storage integration.

## 4. Running & Testing on Windows PowerShell
```powershell
cd D:\AuraStream
$env:PYTHONPATH = "D:\AuraStream"

# Run the FastAPI server
python -m uvicorn main:app --reload

# Run all tests (Module 2 + Module 3)
python -m pytest -v
```
