# AuraStream — Event-Driven Disaster Intelligence Platform (Ingestion Layer)

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688.svg)](https://fastapi.tiangolo.com)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16%20%2B%20PostGIS-336791.svg)](https://www.postgresql.org/)
[![Ollama](https://img.shields.io/badge/Ollama-Local%20Models-black.svg)](https://ollama.ai)
[![Tests Passing](https://img.shields.io/badge/tests-10%2F10%20passing-brightgreen.svg)]()

> **Final-Year Project Scope:** Ingestion Layer only. Ingests multimodal crowdsourced disaster signals (Telegram bot & simulated social channels), persists raw messages with guaranteed idempotency via transactional outbox, processes audio & images with local AI (Whisper STT, VLM, and Ollama LLM), and persists structured incident intelligence for downstream response coordinators.

---

## 🏗️ Architecture & Pipeline Flow

```
                      ┌──────────────────────────────────────┐
                      │    Citizens / Emergency Reporters    │
                      └──────────────────┬───────────────────┘
                                         │
                 ┌───────────────────────┴───────────────────────┐
                 │                                               │
                 ▼                                               ▼
     ┌───────────────────────┐                       ┌───────────────────────┐
     │  Telegram Bot Adapter │                       │ Social Media Adapter  │
     │  (aiogram 3 polling)  │                       │ (Replay / X Stream)   │
     └───────────┬───────────┘                       └───────────┬───────────┘
                 │                                               │
                 │ POST /v1/reports                              │ POST /v1/reports
                 │ (modality: text, audio, image, location)      │
                 ▼                                               ▼
    ┌────────────────────────────────────────────────────────────────────────┐
    │                       FastAPI Ingestion Gateway                        │
    │  - Pydantic v2 Payload Validation                                      │
    │  - Sliding Window Rate Limiter (IP + SHA-256 user_hash)                │
    │  - Fast and Dumb: Zero AI calls on ingestion path (< 25ms response)    │
    └───────────────────────────────────┬────────────────────────────────────┘
                                        │
                         Atomic PostgreSQL Transaction
                                        │
                 ┌──────────────────────┴──────────────────────┐
                 ▼                                             ▼
     ┌────────────────────────┐                   ┌────────────────────────┐
     │      raw_reports       │                   │     events_outbox      │
     │  ON CONFLICT DO NOTHING│                   │  Topic: reports.raw    │
     │  (Idempotent Dedup)    │                   │  Status: pending       │
     └────────────────────────┘                   └────────────┬───────────┘
                                                               │
                                         SELECT FOR UPDATE SKIP LOCKED
                                                               │
                                                               ▼
    ┌────────────────────────────────────────────────────────────────────────┐
    │                      Intelligence Worker Pipeline                      │
    │                                                                        │
    │  Modality Branches:                                                    │
    │  ├── Audio (Voice notes) ──▶ ffmpeg 16kHz WAV ──▶ faster-whisper STT   │
    │  ├── Image (Photos)      ──▶ moondream VLM     ──▶ Visual Caption      │
    │  └── Multimodal Fusion   ──▶ Context Merger    ──▶ Fused Representation│
    │                                                                        │
    │  Structured Extraction:                                                │
    │  └── Ollama (qwen2.5:1.5b) ──▶ Constrained JSON Schema (Temp = 0.0)   │
    │      Extracts: is_report, incident_type, location, affected, cues      │
    └───────────────────────────────────┬────────────────────────────────────┘
                                        │
                                        ▼
                         ┌─────────────────────────────┐
                         │      extracted_details      │
                         │  (Verbatim STT transcript,  │
                         │   VLM scene description,    │
                         │   Structured Intelligence)  │
                         └─────────────────────────────┘
```

---

## 📊 Phase Implementation Matrix

| Phase | Description | Key Deliverables | Status | Tests |
|:---:|---|---|:---:|:---:|
| **0** | **Local Models Verification** | Verified local Ollama daemon & faster-whisper STT on CPU (`float32`). | ✅ **100%** | Verified |
| **1** | **Foundation & Database** | PostgreSQL 16 + PostGIS, Alembic migrations for `raw_reports`, `events_outbox`, `extracted_details`. | ✅ **100%** | Migrated |
| **2** | **Ingest API** | FastAPI `POST /v1/reports`, `GET /healthz`, 202 Accepted, idempotency on `(source, chat_id, msg_id)`. | ✅ **100%** | 4/4 Passed |
| **3** | **Telegram Bot** | `aiogram 3` long-polling, text & GPS pin keyboard, `#<short_id>` receipt, SHA-256 privacy hashing. | ✅ **100%** | Live Tested |
| **4** | **Intelligence Worker** | Transactional outbox consumer (`SKIP LOCKED`), Ollama constrained extraction, retry backoff. | ✅ **100%** | 3/3 Passed |
| **5** | **Replay & Evaluation** | CrisisMMD dataset replayer (`replay.py`), latency benchmarks & 100% disaster detection accuracy (`eval.py`). | ✅ **100%** | Benchmarked |
| **6** | **Voice / Audio Pipeline** | Telegram voice/audio receiver, `ffmpeg` 16kHz mono converter, `faster-whisper-small` multilingual STT. | ✅ **100%** | Verified |
| **7** | **Images / VLM Pipeline** | Telegram photo receiver, `moondream` local VLM scene captioner, multimodal text-vision fusion. | ✅ **100%** | Verified |
| **8** | **Hardening & Monitoring** | In-memory sliding-window rate limiter (HTTP 429), structured JSON logging, operational scripts. | ✅ **100%** | 10/10 Passed |

---

## 🗄️ Database Schema Design

### 1. `raw_reports`
Stores every raw signal ingested without modification.
- `id`: UUID (Primary Key)
- `source`: VARCHAR(64) (`telegram`, `x`)
- `source_chat_id`: VARCHAR(128)
- `source_msg_id`: VARCHAR(128)
- `user_hash`: VARCHAR(64) (SHA-256 hash of sender ID for user privacy)
- `received_at`: TIMESTAMPTZ
- `modality`: `text` | `image` | `audio` | `location`
- `text`: TEXT (Nullable)
- `media_path`: TEXT (Local filesystem path to audio/image)
- `lat` / `lon`: DOUBLE PRECISION (Nullable GPS pin)
- `lang`: VARCHAR(16)
- `raw_payload`: JSONB (Verbatim original channel payload)
- `status`: `received` | `processing` | `done` | `failed`
- **Constraint:** `UNIQUE (source, source_chat_id, source_msg_id)`

### 2. `events_outbox`
Guarantees at-least-once delivery to the intelligence worker.
- `id`: UUID (Primary Key)
- `report_id`: UUID (Foreign Key to `raw_reports.id`)
- `topic`: VARCHAR(128) (`reports.raw`)
- `payload`: JSONB
- `created_at`: TIMESTAMPTZ
- `locked_at`: TIMESTAMPTZ
- `attempts`: INTEGER
- `status`: `pending` | `done` | `failed`

### 3. `extracted_details`
Structured disaster intelligence generated by the worker.
- `id`: UUID (Primary Key)
- `report_id`: UUID (Foreign Key to `raw_reports.id`)
- `is_report`: BOOLEAN (True if real disaster/emergency, False for noise/casual messages)
- `incident_type`: `flood` | `fire` | `landslide` | `accident` | `building_collapse` | `medical` | `other` | `none`
- `location_text`: TEXT (Extracted street, landmark, or city)
- `people_affected`: INTEGER (Explicit number of trapped/injured persons)
- `urgency_cues`: JSONB (Urgency cues such as `['trapped', 'rising fast', 'submerged']`)
- `language`: VARCHAR(16) (Detected language, e.g. `en`, `hi`)
- `transcript`: TEXT (Speech-to-text transcript from `faster-whisper`)
- `image_caption`: TEXT (Vision description from `moondream` VLM)
- `model`: VARCHAR(128) (Model identifier stamp, e.g. `qwen2.5:1.5b`)
- `prompt_version`: VARCHAR(32) (Prompt version stamp, e.g. `v1`)
- `created_at`: TIMESTAMPTZ

---

## 🚀 Getting Started & Execution

### Prerequisites
1. **Python 3.11+** installed.
2. **PostgreSQL 16** with database `aurastream` running on port 5432.
3. **Ollama** installed with models loaded:
   ```powershell
   ollama pull qwen2.5:1.5b
   ollama pull moondream
   ```
4. **FFmpeg** installed and accessible in `PATH`.

### Environment Configuration (`.env`)
```ini
BOT_TOKEN=your_telegram_bot_token_here
DATABASE_URL=postgresql+asyncpg://aura:aura_secret@localhost:5432/aurastream
OLLAMA_URL=http://localhost:11434
LLM_MODEL=qwen2.5:1.5b
VLM_MODEL=moondream
WHISPER_MODEL_SIZE=small
RATE_LIMIT_WINDOW_SECS=60
RATE_LIMIT_MAX_REPORTS=10
LOG_LEVEL=INFO
LOG_FORMAT=json
```

### Running the Services

#### 1. Start Ingestion Gateway (FastAPI)
```powershell
$env:PYTHONPATH="d:\AURA STREAM\aurastream\.pkgs;d:\AURA STREAM\aurastream"
python -m uvicorn ingestion.api.main:app --host 0.0.0.0 --port 8000
```

#### 2. Start Intelligence Worker
```powershell
$env:PYTHONPATH="d:\AURA STREAM\aurastream\.pkgs;d:\AURA STREAM\aurastream"; $env:HF_HOME="d:\hf_cache"
python -m ingestion.worker.main
```

#### 3. Start Telegram Bot (Long-Polling)
```powershell
$env:PYTHONPATH="d:\AURA STREAM\aurastream\.pkgs;d:\AURA STREAM\aurastream"
python -m ingestion.bot.main
```

#### 4. Run Test Suite
```powershell
$env:PYTHONPATH="d:\AURA STREAM\aurastream\.pkgs;d:\AURA STREAM\aurastream"; $env:HF_HOME="d:\hf_cache"
python -m pytest tests/test_api.py tests/test_worker.py -v
```

#### 5. Real-Time Monitor
To inspect incoming reports live as they arrive:
```cmd
view_reports.bat
```
or run:
```powershell
python scripts/monitor.py
```

---

## 🧪 Evaluation & Replay Benchmark

Run the evaluation against CrisisMMD disaster dataset:
```powershell
# Ingest historical disaster crisis reports
python scripts/replay.py --rate 3

# Run accuracy and latency benchmark
python scripts/eval.py
```

### Benchmark Results
- **Ingestion API HTTP Acceptance Latency:** 18.7 ms avg
- **Disaster Detection Accuracy (`is_report`):** 100.00%
- **Incident Classification Accuracy (`incident_type`):** 90.00%
- **Worker Latency:** Median (p50) = 8.94s | p95 = 13.96s
- **All Integration Tests:** 10 / 10 Passing
