# AuraStream — Multi-Channel Disaster Intelligence Ingestion Layer

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111+-009688.svg)](https://fastapi.tiangolo.com)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16%20%2B%20PostGIS-336791.svg)](https://www.postgresql.org/)
[![Ollama](https://img.shields.io/badge/Ollama-Local%20Models-black.svg)](https://ollama.ai)

> **Scope:** Pluggable multi-channel ingestion pipeline (`telegram`, `x`, `sms`, `call`, `instagram`) backed by an idempotent PostgreSQL transactional outbox (`raw_reports`, `events_outbox`, `extracted_details`, `collector_state`) and local AI workers (`faster-whisper` STT, `moondream` VLM, `qwen2.5:3b` constrained JSON extraction).

---

## Architecture: Push vs Pull Adapters

```mermaid
flowchart LR
    subgraph Pull["Pull Adapters & Collectors"]
        TG["Telegram Bot (aiogram 3 long-polling)"]
        XP["XPoller (X_DRY_RUN=true sample.json / X API v2)"]
        CS[("collector_state (cursor + MAX_POSTS_PER_DAY)")]
        XP <--> CS
    end

    subgraph Push["Push Webhooks (/webhooks/{source})"]
        SMS["/webhooks/sms (Twilio Form / Generic JSON)"]
        CALL["/webhooks/call (Callback + Direct Audio Upload)"]
        IG["/webhooks/instagram (Meta GET Challenge + X-Hub-Signature-256)"]
    end

    subgraph Gateway["FastAPI Ingestion Gateway (Fast & Dumb, Zero AI)"]
        SIG["Signature & Challenge Verification"]
        MD["Shared Media Downloader (httpx retries + size guard)"]
        AD["ChannelAdapter.to_raw_report() + SHA-256 ID Hashing"]
        RL["SlidingWindowRateLimiter (IP + user_hash)"]
        SIG --> MD --> AD --> RL
    end

    subgraph DB["PostgreSQL Transactional Outbox"]
        RAW[("raw_reports (ON CONFLICT DO NOTHING)")]
        OUT[("events_outbox (topic: reports.raw)")]
    end

    subgraph Worker["Async Intelligence Worker"]
        W["SELECT FOR UPDATE SKIP LOCKED"]
        STT["faster-whisper STT (WHISPER_LANGUAGE=en)"]
        VLM["Ollama moondream VLM"]
        LLM["Ollama qwen2.5:3b JSON Extractor (temp=0.0)"]
        EXT[("extracted_details")]
        W --> STT --> LLM --> EXT
        W --> VLM --> LLM
        W --> LLM
    end

    TG -->|"POST /v1/reports"| RL
    XP -->|"persist_raw_report()"| RAW
    SMS --> SIG
    CALL --> SIG
    IG --> SIG
    RL --> RAW
    RL --> OUT
    OUT --> W
```

---

## Channels & Adapter Contract

Every channel implements [`ChannelAdapter`](ingestion/adapters/base.py) (`source` + `to_raw_report(platform_payload) -> RawReport`) with zero changes to the outbox or worker:

| Source | Mode | Adapter / Entrypoint | Auth / Verification |
|---|---|---|---|
| `telegram` | Pull (live long-polling) | `ingestion/adapters/telegram.py` (`ingestion/bot/main.py`) | `BOT_TOKEN` in `.env` |
| `x` | Pull (dry-run default) | `ingestion/adapters/x.py` + `ingestion/collectors/x_poller.py` | `X_DRY_RUN=true` default; `X_BEARER_TOKEN` + `MAX_POSTS_PER_DAY` for live |
| `sms` | Push webhook | `ingestion/adapters/sms.py` (`POST /webhooks/sms`) | `X-Twilio-Signature` or `X-Webhook-Secret` |
| `call` | Push webhook (reuses STT) | `ingestion/adapters/call.py` (`POST /webhooks/call`) | `X-Twilio-Signature` or `X-Webhook-Secret` |
| `instagram` | Push webhook (simulated) | `ingestion/adapters/instagram.py` (`GET/POST /webhooks/instagram`) | Meta `hub.challenge` + `X-Hub-Signature-256` (ignores echoes/reads) |

---

## Getting Started & Run Steps

### Prerequisites
1. **Python 3.11+**
2. **PostgreSQL 16** running on port `5432` (or `docker compose up -d db`)
3. **Ollama** with local models pulled (`qwen2.5:3b` is the default extractor because on the 50-sample cross-channel eval it beat `qwen2.5:1.5b` on `is_report` 92% vs 70%, `incident_type` 68% vs 62%, and `location_text` fuzzy 82% vs 72%, at `p50` 3.96s vs 2.41s):
   ```powershell
   ollama pull qwen2.5:3b
   ollama pull moondream
   # Optional faster fallback selectable via LLM_MODEL=qwen2.5:1.5b
   ollama pull qwen2.5:1.5b
   ```
4. **FFmpeg** installed on `PATH` (for voice/call 16 kHz conversion).

### Environment Configuration (`.env`)
Copy `.env.example` to `.env` and fill in your values (never commit `.env`):
```ini
BOT_TOKEN=your_telegram_bot_token_here
DATABASE_URL=postgresql+asyncpg://aura:aura_secret@localhost:5432/aurastream
OLLAMA_URL=http://localhost:11434
LLM_MODEL=qwen2.5:3b
VLM_MODEL=moondream
WHISPER_MODEL_SIZE=small
WHISPER_LANGUAGE=en
X_DRY_RUN=true
MAX_POSTS_PER_DAY=500
RATE_LIMIT_WINDOW_SECS=60
RATE_LIMIT_MAX_REPORTS=10
```

### Database Migrations
```powershell
$env:DATABASE_URL="postgresql+asyncpg://aura:aura_secret@localhost:5432/aurastream"
python -m alembic upgrade head
```

### Running the Services
```powershell
# 1. FastAPI Ingestion Gateway (API + /webhooks/{source})
python -m uvicorn ingestion.api.main:app --host 0.0.0.0 --port 8000

# 2. Intelligence Worker
python -m ingestion.worker.main

# 3. Telegram Bot (optional live channel)
python -m ingestion.bot.main
```

### Running Channel Simulators & Full Demo
```powershell
# Fresh clone prerequisite: generate local synthetic call WAV clips in data/calls/ before demo/call replay
python scripts/make_call_clips.py

# Full 5-channel demo (Telegram + X + SMS + Call + Instagram -> extracted summary table)
python scripts/demo.py --in-process

# Individual simulators (against running API on :8000)
python scripts/replay.py --rate 3
python scripts/simulate_sms.py --mode mixed --rate 5
python scripts/simulate_call.py --dir data/calls --rate 1
python scripts/fake_instagram_webhook.py
```

### Evaluation & Tests
```powershell
# Cross-channel evaluation (compares qwen2.5:1.5b vs qwen2.5:3b by default)
python scripts/eval.py --file data/labels_template.json

# Full test suite (worker tests in tests/test_worker.py require Ollama running with qwen2.5:3b and moondream pulled)
python -m pytest tests -q
```
