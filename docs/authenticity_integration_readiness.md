# AuraStream Authenticity Verification — Integration Readiness Report

## 1. Architecture & Endpoint Summary
The **Authenticity Verification** module (`authenticity/`) is a standalone FastAPI + PyTorch service mounted cleanly into `main.py` and `ingestion/api/main.py` under `/api/v1/authenticity`, with zero coupling to incident severity scoring, disaster classification, incident fusion, or emergency dispatch.

- `GET /api/v1/authenticity/health` — Model readiness, version (`mediaeval2016-concat-v1`), supported modalities (`text`, `image`), persistence toggle, and DB config status.
- `POST /api/v1/authenticity/assess` — Multipart form (`text`, `image`, optional `report_id`) returning `consistent`, `suspicious`, or `inconclusive` with calibrated confidence, MC Dropout uncertainty (`predictive_entropy`, `epistemic_std`, `temperature_scaled`), `request_id` (`X-Request-ID`), and epistemic limitations.
- `GET /api/v1/authenticity/assessments/{assessment_id}` — Retrieves a persisted assessment UUID from `authenticity_assessments`.

---

## 2. Database Verification Results
- **Alembic Migration Graph (Verified):**
  - `<base> -> 0001 -> 0002 -> 0003 -> 0004 -> 0005 (head)` (`0005_authenticity_assessments.py`).
  - Single linear head; zero duplicate or conflicting revisions.
  - `authenticity_assessments` matches `raw_reports.id` (`UUID`, `ON DELETE SET NULL`), uses `JSONB` and `TIMESTAMPTZ`, stores no image binaries, and registers cleanly in `ingestion.db.Base.metadata.tables`.
- **Live PostgreSQL Execution (Blocked):**
  - `127.0.0.1:5432` returned `UNREACHABLE - timed out` and the `docker` CLI is not available in this environment.
  - Therefore, live `alembic upgrade head` / `downgrade` and live PostgreSQL `AsyncAuthenticityRepository` round-trip tests could **not** be executed against a running Postgres server.
  - Persistence-disabled mode (`AUTH_PERSISTENCE_ENABLED=false` → `persisted=false`, `GET` returns `503`), DB-outage graceful degradation (`200` with `persisted=false`), and per-request session isolation were verified via dependency overrides in automated tests.

---

## 3. Environment Configuration
| Variable | Default | Purpose |
|---|---|---|
| `AUTH_PERSISTENCE_ENABLED` | `true` | Enable/disable PostgreSQL persistence (`authenticity_assessments`). |
| `AUTH_MAX_IMAGE_BYTES` | `10485760` (10 MB) | Max uploaded image size (enforced with HTTP `413`). |
| `AUTH_CHECKPOINT_PATH` | `models/authenticity/mediaeval2016_multimedia_concat/best_model.pt` | Trained `ConcatFusionClassifier` checkpoint (gitignored). |
| `AUTH_EVAL_MANIFEST_PATH` | `authenticity/manifests/eval_mediaeval2016_multimedia_concat.json` | Temperature scaling metadata (`T=1.981`). |
| `AUTH_API_KEY` | *(unset)* | Optional shared API key (`X-API-Key` or `Authorization: Bearer`). |
| `AUTH_RATE_LIMIT_WINDOW_SECS` | `60` | Sliding-window duration for per-IP rate limiting. |
| `AUTH_RATE_LIMIT_MAX_REQUESTS` | `30` | Max `/assess` requests per IP per window (`429`). |
| `DATABASE_URL` | *(see `.env.example`)* | PostgreSQL + `asyncpg` connection string. |

---

## 4. Test Results
All non-live-DB automated suites passed after the final concurrency fix:
- `tests/test_authenticity_phase8.py`: **3 / 3 passed** (thread-safe single-instance lazy loading + MC Dropout serialization, 4-way concurrent async HTTP requests with isolated per-request sessions & `X-Request-ID`, DB-outage graceful degradation).
- `tests/test_authenticity_phase7.py`: **5 / 5 passed** (OpenAPI docs, missing/corrupted checkpoints, controlled `500` error, `AUTH_API_KEY` auth, `429` rate limiting).
- `tests/test_authenticity_phase6.py`: **8 / 8 passed** (health, text-only/image-only/missing `inconclusive`, text+image uncertainty, invalid/oversized uploads, persistence toggles).
- `tests/test_authenticity_phase3.py`–`phase5.py`: **9 / 9 passed**.
- `tests/test_api_integration.py` + `tests/test_schemas.py`: **10 / 10 passed**.

---

## 5. Performance & Concurrency Measurements (CPU)
Measured on `torch 2.16.0+cpu` (`distilbert-base-uncased` + `resnet50`, `mc_passes=6`):
- **Single-Request Warm Inference:** `p50 = 534.8 ms`, `mean = 538.5 ms`; cold load `1,244.3 ms`.
- **4-Way Concurrent Cold+Warm Test (`ThreadPoolExecutor(max_workers=4)`):**
  - `load_count = 1`, `unique_model_instances = 1` (double-checked locking verified).
  - Total wall-clock time (including cold load): `3,514.8 ms`; per-request mean: `2,678.5 ms`.
  - Memory: `839.6 MB` steady-state RSS, `1,167.7 MB` peak RSS (`~1.14 GiB`).

---

## 6. Known Limitations
1. **Live PostgreSQL Verification Pending:** Run `alembic upgrade head` and `tests/test_api.py` once Postgres is running in Docker/target host.
2. **Domain & Consistency Scope:** Trained on MediaEval 2016 (`130` unique images); borderline unseen disaster inputs are conservatively routed to `inconclusive`. A `consistent` outcome is **not** external factual verification.
3. **CPU Serialization:** `_infer_lock` serializes PyTorch MC Dropout passes to prevent `Dropout.training` state races; high-throughput deployments should run multiple worker processes or GPU inference.

---

## 7. Instructions for Safely Enabling the Module
1. Start PostgreSQL (`docker compose up -d db`) and run `python -m alembic upgrade head` to create `authenticity_assessments` (revision `0005`).
2. Mount `models/authenticity/` read-only into the API container and set `AUTH_API_KEY`, `AUTH_PERSISTENCE_ENABLED=true`, and `AUTH_MAX_IMAGE_BYTES=10485760` in `.env`.
3. Verify readiness with `GET /api/v1/authenticity/health` (`model_loaded=true`, `database_configured=true`).
4. Keep authenticity outputs advisory (`consistent` / `suspicious` / `inconclusive`) and **never** wire them directly into automated emergency dispatch or incident severity overrides.
