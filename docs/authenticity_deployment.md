# AuraStream Authenticity Verification — Deployment Configuration

## 1. Standalone API Endpoints
Mounted in both `main.py` and `ingestion/api/main.py` under `/api/v1/authenticity`:

- `GET /api/v1/authenticity/health` — Model availability, version, supported modalities (`text`, `image`), and persistence status.
- `POST /api/v1/authenticity/assess` — Multipart form (`text`, `image`, optional `report_id`) returning `consistent`, `suspicious`, or `inconclusive` with calibrated confidence, MC Dropout uncertainty, and limitations.
- `GET /api/v1/authenticity/assessments/{assessment_id}` — Retrieves a persisted assessment when PostgreSQL persistence is enabled.

> **Epistemic & Boundary Guarantees:** Consistency predictions reflect cross-modal alignment cues learned on MediaEval 2016 and are **not** external fact-checks. A `consistent` outcome never proves factual truth. This module is strictly isolated from incident severity scoring, disaster classification, and emergency dispatch.

---

## 2. Environment Variables

| Variable | Default | Description |
|---|---|---|
| `AUTH_PERSISTENCE_ENABLED` | `true` | Enables/disables PostgreSQL persistence (`authenticity_assessments`). When `false` or DB is unconfigured, `POST /assess` still succeeds with `persisted: false`. |
| `AUTH_MAX_IMAGE_BYTES` | `10485760` (10 MB) | Maximum uploaded image payload size in bytes. |
| `AUTH_CHECKPOINT_PATH` | `models/authenticity/mediaeval2016_multimedia_concat/best_model.pt` | Path to the trained `ConcatFusionClassifier` checkpoint (kept outside Git). |
| `AUTH_EVAL_MANIFEST_PATH` | `authenticity/manifests/eval_mediaeval2016_multimedia_concat.json` | Path to calibration temperature metadata. |
| `AUTH_API_KEY` | *(unset)* | Optional shared API key enforced via `X-API-Key` or `Authorization: Bearer <key>` when set. |
| `AUTH_RATE_LIMIT_WINDOW_SECS` | `60` | Sliding-window duration (seconds) for per-IP rate limiting. |
| `AUTH_RATE_LIMIT_MAX_REQUESTS` | `30` | Maximum `/assess` requests per IP within the window. |
| `DATABASE_URL` | *(see `.env.example`)* | PostgreSQL + asyncpg connection URL (e.g. `postgresql+asyncpg://aura:aura_secret@db:5432/aurastream`). |

---

## 3. Docker & Database Migration Notes

- **Model Checkpoints & Datasets:** Both `data/raw/`, `data/processed/`, and `models/authenticity/` are excluded from Git via `.gitignore`. Mount `./models/authenticity` as a read-only volume in production containers (`- ./models/authenticity:/app/models/authenticity:ro`).
- **Database Migration:** Apply revision `0005` (`authenticity_assessments` table) before enabling persistence in production:
  ```powershell
  python -m alembic upgrade head
  ```
- **Current Verification Note:** Live PostgreSQL migration (`0005`) and live DB repository integration tests remain unverified against a running Postgres server in this environment (Postgres on `127.0.0.1:5432` was unavailable during Phase 6.1/7).
