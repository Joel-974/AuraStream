# AuraStream: Async PostgreSQL Persistence & Alembic Setup

## 1. Architecture Overview

The `database/` module integrates async PostgreSQL persistence (`AsyncSession`, UUID primary/foreign keys, PostGIS `raw_reports` and `incidents`) with `AsyncDecisionRepository`, `IncidentManager`, and `ReportMedia` (`report_media` table):

- `ingestion/db.py`: Canonical async SQLAlchemy 2 engine, `async_sessionmaker`, `get_session()`, `build_database_url()`, and shared `Base`.
- `ingestion/models.py`: Core UUID/PostGIS ORM models (`raw_reports`, `incidents`, `classification_results`, `decisions`, `events_outbox`, `extracted_details`, `emergency_resources`, `dispatch_routes`).
- `database/config.py`: Reads connection and repo-relative media storage settings from environment variables (`DATABASE_URL` or `AURASTREAM_DB_*`, `AURASTREAM_MEDIA_ROOT=media`).
- `database/models.py`: Re-exports core models and defines `ReportMedia` (`report_media`) with UUID primary/foreign keys referencing `raw_reports.id`.
- `database/session.py`: Async engine/session helpers (`create_db_engine`, `get_engine`, `get_session_factory`, `get_db`, `check_db_connection`, `reset_db_state`). Schema creation is handled solely by Alembic (`migrations/`), never `Base.metadata.create_all()`.
- `database/async_repository.py`: `AsyncDecisionRepository` for saving and querying classifications, decisions, and `report_media` attachments.
- `database/media_storage.py`: `LocalMediaStorage` storing validated images/audio/video under repo-relative `media/images`, `media/audio`, and `media/video`.
- `classification/ingestion_adapter.py`: Injects `AsyncDecisionRepository` into `/api/v1/classify-report`, `/api/v1/batch-classify`, and `/api/v1/reports/{report_id}/media`.

---

## 2. Database Schema & Migrations

Schema is managed by Alembic (`alembic.ini`, `migrations/versions/0001`–`0005`):

1. `0001_initial.py`: `raw_reports`, `events_outbox`, `extracted_details`
2. `0002_multichannel_groundwork.py`: `collector_state`, multi-channel metadata columns
3. `0003_geospatial_routing.py`: PostGIS `incidents`, `emergency_resources`, `dispatch_routes`
4. `0004_unified_persistence_and_fusion.py`: `incident_code`, `merged_into`, `classification_results`, `decisions`
5. `0005_report_media.py`: `report_media` table with UUID PK and FK to `raw_reports.id`

Run migrations:

```powershell
python -m alembic history
python -m alembic heads
python -m alembic upgrade head
```

---

## 3. Running Offline Tests

Unit tests use mocked async sessions / dependency overrides and do not require a running PostgreSQL server:

```powershell
python -m pytest -v
```
