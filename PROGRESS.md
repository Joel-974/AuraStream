# AuraStream Multi-Channel Ingestion Progress

> Branch: `feat/multichannel-ingestion`
> Companion modules untouched (`classification/`, `models/`, `main.py`, root `requirements.txt`).

---

## Schema Changes (Additive Only)

_Teammates depend on `shared/schemas.py` — every change will be listed here._

- **Phase 0:** None.
- **Phase 1 (`shared/schemas.py` -> `RawReport`, additive optional fields only):**
  - `author_hash: Optional[str] = None` (SHA-256 of raw author/account/phone ID)
  - `source_url: Optional[str] = None` (permalink or source URL if available)
  - `event_time: Optional[datetime] = None` (platform event timestamp if provided)
  - `channel_meta: Optional[dict[str, Any]] = None` (channel-specific structured metadata, stored as `JSONB`)
  - Corresponding DB migration `0002` adds these 4 nullable columns to `raw_reports` plus the `collector_state` table (`collector_name`, `cursor`, `last_run_at`, `budget_date`, `items_today`, `total_items`, `meta`, `updated_at`).
- **Phase 2:** None.
- **Phase 3:** None.
- **Phase 4:** None.
- **Phase 5:** None.
- **Phase 6:** None.
- **Phase 7:** None.

---

## Phase 0 — Audit

### What Already Exists
- **Adapters (`ingestion/adapters/`)**:
  - `base.py`: `ChannelAdapter` abstract base class (`source` property + `to_raw_report(platform_payload) -> RawReport`).
  - `telegram.py`: `TelegramAdapter` (`source="telegram"`) handling `text`, `location`, `image`, and `audio`/`voice` with SHA-256 `user_hash`.
  - `replay_x.py`: `ReplayXAdapter` (`source="x"`) converting CrisisMMD-style dicts from `data/sample.json` (10 tweets) into `RawReport` (`text` / `location` modalities).
- **Schemas & Database (`shared/schemas.py`, `ingestion/models.py`, `migrations/versions/0001_initial.py`)**:
  - `RawReport` (`id`, `source`, `source_chat_id`, `source_msg_id`, `user_hash`, `received_at`, `modality`, `text`, `media_path`, `lat`, `lon`, `lang`, `raw_payload`, `status`).
  - Tables: `raw_reports` (`UNIQUE(source, source_chat_id, source_msg_id)`), `events_outbox`, `extracted_details`.
- **Ingest API & Rate Limiter (`ingestion/api/`)**:
  - `routes.py`: `GET /healthz` and `POST /v1/reports` (Pydantic validation, sliding-window rate limit, idempotent `ON CONFLICT DO NOTHING`, atomic outbox write, HTTP 202).
  - `rate_limiter.py`: `SlidingWindowRateLimiter` keyed by `user:{user_hash}` and `ip:{client_ip}` (`RATE_LIMIT_WINDOW_SECS=60`, `RATE_LIMIT_MAX_REPORTS=10`), with `.reset()` for test isolation.
- **Worker Pipeline (`ingestion/worker/`)**:
  - `main.py`, `transcribe.py`, `vision.py`, `extract.py`: Outbox consumer (`SELECT FOR UPDATE SKIP LOCKED`), `ffmpeg`/PyAV 16kHz WAV conversion + `faster-whisper` STT for `audio`, `moondream` VLM for `image`, and Ollama structured JSON extraction (`temp=0.0`).
- **Scripts & Data**:
  - `scripts/eval.py`: Evaluates `extract_details` against `data/sample.json` (overall `is_report` accuracy, `incident_type` accuracy, mean/p50/p95 latency).
  - `scripts/replay.py`: Replays `data/sample.json` via `ReplayXAdapter` to `POST /v1/reports`.
  - `data/sample.json`: 10 sample tweets (under the 50-tweet target for Phase 2).
- **Tests (`tests/`)**:
  - `tests/test_api.py` (5 tests: `healthz`, valid ingest, duplicate idempotency, 422 validation, 429 rate limiting).
  - `tests/test_worker.py` (5 tests: `extract_details` disaster/non-disaster, full worker lifecycle for text/audio/image; note lines 132 & 191 hardcode `d:/AURA STREAM/aurastream/media/...` paths).
  - Classification & decision engine suite (`test_schemas.py`, `test_dataset.py`, `test_decision_engine.py`, `test_predict.py`, `test_api_integration.py` — 49 tests).

### What's Missing for Multi-Channel Scope
- **Phase 1 (Groundwork)**:
  - Optional `RawReport` fields (`author_hash`, `source_url`, `event_time`, `channel_meta` JSONB) + Alembic migration `0002`.
  - `/webhooks/{source}` router + signature verification helpers (Meta `X-Hub-Signature-256` & `hub.challenge`, Twilio `X-Twilio-Signature`, generic shared-secret header).
  - Shared `httpx` media downloader (retries, size limit, auth headers).
  - `collector_state` table + base pull collector with daily/run budget guard.
- **Phase 2 (X / Twitter)**:
  - Upgrade `replay_x.py` into `ingestion/adapters/x.py` + `ingestion/collectors/x_poller.py` (`X_DRY_RUN=true` default; disabled X API v2 recent search poller with `MAX_POSTS_PER_DAY` guard).
  - Expand `data/sample.json` from 10 to >= 50 CrisisMMD tweets (Gate 2).
- **Phase 3 (SMS)**:
  - `/webhooks/sms` accepting Twilio-style form posts and generic JSON (`{from, body, timestamp}`) + SMS adapter.
  - `scripts/simulate_sms.py` + `data/sms_sample.json` (~20 Kerala/Manglish/non-emergency messages).
- **Phase 4 (Calls)**:
  - `/webhooks/call` accepting provider callback (`caller`, `recording_url`, `duration`) and direct audio upload, reusing `transcribe.py`.
  - `scripts/simulate_call.py` + `data/calls/` audio samples (Gate 3).
- **Phase 5 (Instagram)**:
  - `ingestion/adapters/instagram.py` on `/webhooks/instagram` (GET `hub.challenge` + signed POST, ignoring echoes/read receipts) + `scripts/fake_instagram_webhook.py`.
- **Phase 6 (Cross-channel Eval)**:
  - `data/labels_template.json` (50 messages across sources, blank labels -> Gate 4) + extend `scripts/eval.py` with per-source accuracy, `is_report` precision/recall, p50/p95 latency.
- **Phase 7 (Demo + Docs)**:
  - End-to-end `scripts/demo.py` + `README.md` run steps and Mermaid push-vs-pull architecture diagram.

### Baseline Test Run (Phase 0)
- `pytest tests/test_schemas.py tests/test_dataset.py tests/test_decision_engine.py tests/test_predict.py tests/test_api_integration.py -v`: **49 passed**.
- `pytest tests/test_api.py -v`: **5 passed**.
- `pytest tests/test_worker.py -v`: **5 failed** (`404 Not Found` from `http://127.0.0.1:11434/api/generate` because `GET /api/tags` currently returns `{"models": []}` — Ollama daemon does not have `qwen2.5:1.5b` / `moondream` loaded in its active `OLLAMA_MODELS` directory).

---

DONE: `PROGRESS.md` created / verify with `PYTHONPATH="D:\AURA STREAM\aurastream\.pkgs;D:\Projects\AuraStream" python -m pytest tests/test_api.py -v` and `tests/test_schemas.py ...` / what's next: Phase 1 (Groundwork: additive `RawReport` fields, migration `0002`, webhook router + signature helpers, shared media downloader, `collector_state` + base collector).

---

## Phase 1 — Groundwork

DONE: `shared/schemas.py`, `ingestion/models.py`, `migrations/versions/0002_multichannel_groundwork.py`, `ingestion/api/routes.py`, `ingestion/api/main.py`, `ingestion/api/signatures.py`, `ingestion/api/webhooks.py`, `ingestion/media.py`, `ingestion/collectors/__init__.py`, `ingestion/collectors/base.py`, `tests/test_groundwork.py` / verify with `$env:PYTHONPATH="D:\AURA STREAM\aurastream\.pkgs;D:\Projects\AuraStream"; python -m alembic upgrade head; python -m pytest tests/test_groundwork.py tests/test_api.py tests/test_schemas.py tests/test_dataset.py tests/test_decision_engine.py tests/test_predict.py tests/test_api_integration.py -v` (64 passed) / what's next: Phase 2 (X adapter + dry-run poller + Gate 2 check on `data/sample.json` >= 50 tweets).

---

## Phase 2 — X Adapter (Dry-Run + Budgeted Poller)

DONE: `ingestion/adapters/x.py`, `ingestion/adapters/replay_x.py`, `ingestion/collectors/x_poller.py`, `tests/test_x_adapter.py`, `data/sample.json` (60 CrisisMMD tweets sampled from `data/raw/humanitarian/test.json`) / verify with `$env:PYTHONPATH="D:\AURA STREAM\aurastream\.pkgs;D:\Projects\AuraStream"; python -m pytest tests/test_x_adapter.py tests/test_groundwork.py tests/test_api.py -v` / what's next: Phase 3 (SMS webhook + `scripts/simulate_sms.py` + `data/sms_sample.json`).

---

## Phase 3 — SMS Channel

DONE: `ingestion/adapters/sms.py`, `ingestion/api/webhooks.py`, `data/sms_sample.json`, `scripts/simulate_sms.py`, `tests/test_sms_adapter.py` / verify with `$env:PYTHONPATH="D:\AURA STREAM\aurastream\.pkgs;D:\Projects\AuraStream"; python -m pytest tests/test_sms_adapter.py tests/test_x_adapter.py tests/test_groundwork.py tests/test_api.py -v` (26 passed) / what's next: Phase 4 (Voice/Call channel: `/webhooks/call`, `scripts/simulate_call.py`, and Gate 3 check on `data/calls/`).

---

## Phase 4 — Calls Channel

DONE: `ingestion/adapters/call.py`, `ingestion/api/webhooks.py`, `scripts/simulate_call.py`, `tests/test_call_adapter.py` / verify with `$env:PYTHONPATH="D:\AURA STREAM\aurastream\.pkgs;D:\Projects\AuraStream"; python -m pytest tests/test_call_adapter.py tests/test_sms_adapter.py tests/test_x_adapter.py tests/test_groundwork.py tests/test_api.py -v` (29 passed) / what's next: Phase 5 (Instagram simulated webhook).

> **GATE 3 — RESOLVED:** 6 phone-effect call audio clips generated locally via `scripts/make_call_clips.py` (`data/calls/*.wav`, uncommitted) with ground-truth manifest in `data/calls/scripts.json` (`3475cab`), and `WHISPER_LANGUAGE` default (`"en"`, `"auto"` allowed) added to `ingestion/worker/transcribe.py`.

---

## Phase 5 — Instagram Channel (Simulated)

DONE: `ingestion/adapters/instagram.py`, `ingestion/api/webhooks.py`, `scripts/fake_instagram_webhook.py`, `tests/test_instagram_adapter.py` / verify with `$env:PYTHONPATH="D:\AURA STREAM\aurastream\.pkgs;D:\Projects\AuraStream"; python -m pytest tests/test_instagram_adapter.py tests/test_call_adapter.py tests/test_sms_adapter.py tests/test_x_adapter.py tests/test_groundwork.py tests/test_api.py -v` / what's next: Phase 6 (Cross-channel eval) after model bake-off & prompt refinement.

---

## Pre-Phase 6 — Call Clip Generator, Whisper `WHISPER_LANGUAGE`, and Model Bake-off

- `ingestion/worker/transcribe.py`: Added `WHISPER_LANGUAGE` (default `"en"`, `"auto"` allowed for auto-detection).
- `scripts/make_call_clips.py` + `data/calls/scripts.json`: Added offline/phone-effect generator (`edge-tts` Indian English voices + `ffmpeg` 8 kHz 300–3400 Hz band-pass + pink noise) and 6-clip ground-truth manifest (no audio files committed).
- `ingestion/worker/extract.py`: Added per-label definitions, 4 fresh few-shot examples, `maxItems: 6` on `urgency_cues`, and `num_predict: 256` (eliminating JSON-array loop timeouts). Default `LLM_MODEL` kept at `qwen2.5:1.5b`.
- **Bake-off summary (`qwen2.5:1.5b` vs `qwen2.5:3b`, before → after prompt update):**
  - `qwen2.5:1.5b` calls (6): `incident_type` `66.67% → 83.33%`, `is_report` `100% → 100%`, p50 `5037.9ms → 4372.9ms`
  - `qwen2.5:1.5b` tweets (60): `incident_type` `16.67% → 25.00%`, `is_report` `60.00% → 80.00%`, p50 `5984.3ms → 3075.5ms`, errors `11 → 0`
  - `qwen2.5:3b` calls (6): `incident_type` `83.33% → 83.33%`, `is_report` `100% → 100%`, p50 `13689.3ms → 6902.0ms`
  - `qwen2.5:3b` tweets (60): `incident_type` `28.33% → 36.67%`, `is_report` `43.33% → 66.67%`, p50 `10504.4ms → 4968.1ms`, errors `3 → 0`

---

## Phase 6 — Cross-Channel Evaluation (Completed)

- **Hand-labeled 50-sample eval (`data/labels_template.json`):**
  - `qwen2.5:1.5b` (default): `is_report` Acc `68.00%` (Prec `62.79%`, Rec `100.00%`, F1 `77.14%`), `incident_type` Acc `62.00%`, `location_text` Fuzzy Acc `70.00%` (Non-empty `96.30%`), p50 `13199.8ms`, p95 `20078.3ms`.
  - `qwen2.5:3b`: `is_report` Acc `92.00%` (Prec `87.10%`, Rec `100.00%`, F1 `93.10%`), `incident_type` Acc `68.00%`, `location_text` Fuzzy Acc `80.00%` (Non-empty `96.30%`), p50 `14892.7ms`, p95 `20889.3ms`.
- DONE: `data/labels_template.json` (labeled), `tests/test_eval.py`, `scripts/eval.py` / verify with `$env:PYTHONPATH="D:\AURA STREAM\aurastream\.pkgs;D:\Projects\AuraStream"; python -m pytest tests/test_eval.py tests/test_instagram_adapter.py tests/test_call_adapter.py tests/test_sms_adapter.py tests/test_x_adapter.py tests/test_groundwork.py tests/test_api.py -v` and `python scripts/eval.py --file data/labels_template.json` / what's next: Phase 7 (`scripts/demo.py` + `README.md` Mermaid push-vs-pull architecture & run steps).

---

## Phase 7 — Demo + Docs

DONE: `scripts/demo.py`, `tests/test_demo.py`, `README.md` (Mermaid push-vs-pull architecture diagram + run steps) / verify with `$env:PYTHONPATH="D:\AURA STREAM\aurastream\.pkgs;D:\Projects\AuraStream"; python -m pytest tests/test_demo.py tests/test_eval.py tests/test_instagram_adapter.py tests/test_call_adapter.py tests/test_sms_adapter.py tests/test_x_adapter.py tests/test_groundwork.py tests/test_api.py tests/test_schemas.py tests/test_dataset.py tests/test_decision_engine.py tests/test_predict.py tests/test_api_integration.py -v` and `python scripts/demo.py --in-process` / what's next: Final push, `git log --oneline`, and GitHub compare URL.


---

## Default Model Switch (`qwen2.5:3b`)

- Switched single-source default in `ingestion/worker/extract.py` (`DEFAULT_LLM`) and `.env.example` (`LLM_MODEL`) from `qwen2.5:1.5b` to `qwen2.5:3b`, keeping `qwen2.5:1.5b` selectable via `LLM_MODEL` or `scripts/eval.py --model`.
- Rationale (`data/eval_run2.json`, 50 hand-labeled messages): `qwen2.5:3b` beat `qwen2.5:1.5b` on `is_report` (92% vs 70%), `incident_type` (68% vs 62%), and `location_text` fuzzy (82% vs 72%), at `p50` 3.96s vs 2.41s.
