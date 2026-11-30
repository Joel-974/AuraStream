# AuraStream: PostgreSQL Persistence & Decision Repository Setup (Windows)

## 1. Architecture Overview

The `database/` module adds optional, dependency-injected PostgreSQL persistence to AuraStream while keeping `DecisionEngine` and `process_report` pure and unchanged:

- `database/config.py`: Reads connection settings from environment variables (`DATABASE_URL` or `AURASTREAM_DB_*`). No credentials are hardcoded.
- `database/models.py`: SQLAlchemy 2.0 ORM models for `disaster_reports`, `classification_results`, and `decisions`.
- `database/session.py`: Engine, session factory, `init_db()`, `check_db_connection()`, and FastAPI `get_db` dependency.
- `database/repository.py`: `DecisionRepository` for saving and querying reports, classifications, and triage decisions.
- `classification/ingestion_adapter.py`: Injects `DecisionRepository` into `/api/v1/classify-report` and `/api/v1/batch-classify` via `Depends(get_decision_repository)`. When no database is configured, endpoints still execute normally without persistence.

---

## 2. Database Schema

1. **`disaster_reports`** (`DisasterReport`)
   - `id` (PK), `report_id` (unique string), `text`, `report_timestamp`, `latitude`, `longitude`, `address`, `modalities_available` (`JSONB`), `metadata` (`JSONB`), `created_at`
2. **`classification_results`** (`ClassificationResultRecord`)
   - `id` (PK), `report_id` (FK -> `disaster_reports.id`), `status`, `predicted_label`, `confidence`, `class_probabilities` (`JSONB`), `model_version`, `created_at`
3. **`decisions`** (`DecisionRecord`)
   - `id` (PK), `report_id` (FK -> `disaster_reports.id`), `classification_id` (unique FK -> `classification_results.id`), `suggested_priority`, `human_review_required`, `reason_codes` (`JSONB`), `explanation`, `decided_at`

---

## 3. Windows Setup Instructions

### Step 1: Create and Activate a Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Step 2: Install and Start PostgreSQL on Windows

1. Install PostgreSQL for Windows (e.g., PostgreSQL 16+ via the official installer) and verify the PostgreSQL Windows service is running (`services.msc` -> `postgresql-x64-...`).
2. Open **SQL Shell (`psql`)** or PowerShell with `psql` on your `PATH`, connect as `postgres`, and create the AuraStream role and database:

```sql
CREATE USER aurastream_user WITH PASSWORD 'your_strong_password';
CREATE DATABASE aurastream OWNER aurastream_user;
GRANT ALL PRIVILEGES ON DATABASE aurastream TO aurastream_user;
```

### Step 3: Configure Environment Variables

Copy `.env.example` to `.env` (already ignored by `.gitignore`) or export variables in PowerShell before starting the server:

```powershell
$env:DATABASE_URL = "postgresql+psycopg://aurastream_user:your_strong_password@localhost:5432/aurastream"
```

Alternatively, set the individual variables:

```powershell
$env:AURASTREAM_DB_HOST = "localhost"
$env:AURASTREAM_DB_PORT = "5432"
$env:AURASTREAM_DB_NAME = "aurastream"
$env:AURASTREAM_DB_USER = "aurastream_user"
$env:AURASTREAM_DB_PASSWORD = "your_strong_password"
```

### Step 4: Initialize Tables and Start FastAPI

When running via `main.py`, the FastAPI `lifespan` hook automatically runs `init_db()` on startup if database environment variables are set. You can also initialize tables manually:

```powershell
python -c "from database.session import init_db; print('Initialized:', init_db())"
uvicorn main:app --reload
```

Check `GET http://127.0.0.1:8000/api/v1/health` and confirm `"database_status": "connected"`.

---

## 4. Running Tests

### Offline Tests (No PostgreSQL Required)

`tests/test_database.py` uses an in-memory SQLite SQLAlchemy session and FastAPI `dependency_overrides` by default, and `tests/test_api_integration.py` overrides `get_decision_repository` to `None`:

```powershell
python -m pytest -v
```

To run only the database test suite:

```powershell
python -m pytest tests/test_database.py -v
```

### Optional Live PostgreSQL Integration Test

To also run `test_live_postgres_integration` against your local PostgreSQL instance:

```powershell
$env:AURASTREAM_TEST_DATABASE_URL = "postgresql+psycopg://aurastream_user:your_strong_password@localhost:5432/aurastream"
python -m pytest tests/test_database.py -v
```
