# AuraStream — Authenticity Verification Module

## 1. Module Architecture
The **Authenticity Verification** module (`authenticity/`) is a standalone, research-oriented multimodal pipeline for assessing **cross-modal evidence consistency** and **uncertainty** on disaster-related social media reports. It is strictly decoupled from AuraStream's incident classification, spatiotemporal fusion, geospatial routing, and emergency dispatch workflows.

```mermaid
flowchart LR
    REQ["POST /api/v1/authenticity/assess (text?, image?, report_id?)"] --> GATE["Modality & Upload Validation"]
    GATE -->|"missing text or image"| INC["outcome = 'inconclusive'"]
    GATE -->|"both valid"| ENC["DistilBERT (768->256) + ResNet50 (2048->256)"]
    ENC --> FUS["ConcatFusionClassifier + Cosine Similarity"]
    FUS --> MC["Temperature Scaling (T=1.981) + MC Dropout (K=6)"]
    MC --> OUT["Outcome Gate: consistent | suspicious | inconclusive"]
    OUT -->|"AUTH_PERSISTENCE_ENABLED=true"| DB[("authenticity_assessments (Alembic 0005)")]
```

---

## 2. Dataset Sources and Licenses
| Dataset | Role | License & Terms | Local Footprint |
|---|---|---|---|
| **CrisisMMD v2.0** (`QCRI/CrisisMMD`) | Disaster-domain text & image auxiliary tasks (`informative`, `damage`, `humanitarian`) | `CC BY-NC-SA 4.0` (non-commercial academic research w/ attribution; Twitter/X terms) | `18,082` pairs (`18,051` kept after cross-event dedup; `17,984` valid images) |
| **PHEME 9-Event** (Figshare `6392078`) | Crisis rumour detection & rumour veracity (`true`, `false`, `unverified`) | `CC-BY 4.0` annotations/threads; raw tweet text subject to Twitter/X ownership | `6,425` threads (`4,023` non-rumour, `2,402` rumour) |
| **MediaEval 2016 VMU** (`MKLab-ITI/image-verification-corpus`) | Human-verified `real` vs `fake` multimedia use in social media posts | `Apache-2.0` | `1,103` kept tweet-image pairs (`130` unique images) |
| **NewsCLIPpings + VisualNews** | Out-of-context image-caption benchmark | Restricted non-commercial academic terms | **Deferred** (VisualNews `origin.tar` is `91 GB` > `40.8 GB` free disk) |

---

## 3. Label Separation (Scientific Validity)
- **No Universal Real/Fake Label:** CrisisMMD (`informative`, `humanitarian`, `damage`), PHEME (`rumour_label` vs `veracity_label`), and MediaEval 2016 (`real` vs `fake` multimedia use) are kept strictly separate.
- **CrisisMMD:** `veracity_label = None` and `consistency_label = None` across all `18,051` records. Co-occurring tweet image-text pairs are **never** treated as verified consistency ground truth.
- **PHEME:** `rumour_label` (`non-rumour` vs `rumour`) is separated from `veracity_label` (`true`, `false`, `unverified` — defined **only** on `rumour` threads; `non-rumour` has `veracity_label = None`).
- **Outcome Semantics:**
  - `consistent`: Cross-modal alignment / authentic multimedia-use cues detected; **never** proves factual truth.
  - `suspicious`: Potential cross-modal mismatch or misleading multimedia-use cues; **never** proves definitive fabrication.
  - `inconclusive`: Returned when a modality is missing, model weights are unavailable, or uncertainty/entropy exceeds threshold.

---

## 4. Training Methodology & Leakage Prevention
- **Leakage-Resistant Splitting (`authenticity/splitter.py`, `authenticity/mediaeval_loader.py`):**
  - Connected-component Union-Find grouping on `source_post_id`, normalized `text_hash` (mojibake-repaired via `ftfy`, `RT`/URL/`@mention`-stripped), and 64-bit `image_phash`.
  - **Event-Disjoint Partitioning:** Complete events held out for `val` and `test` (`31` cross-event duplicate rows quarantined in CrisisMMD), achieving `0` overlap across `post_id`, `text_hash`, `image_phash`, and `event_id` (`leakage_free: true`).
- **Backbones & Optimization (`seed=42`, CPU-compatible):**
  - Text: `distilbert-base-uncased` (bottom 4 layers frozen, `max_length=96`, `lr=3e-5` unimodal / `1e-4` multimodal).
  - Image: `resnet50` (`IMAGENET1K_V2`, stem–`layer3` frozen, `224x224`).
  - Class-weighted CrossEntropyLoss, `modality_dropout=0.15` for multimodal models, best checkpoint selected by validation Macro F1.

---

## 5. Evaluation Results (Event-Disjoint Held-Out Test Sets)

### Unimodal Baselines (Phase 4 & 5)
| Task | Backbone | Accuracy | Macro F1 | Confusion Matrix |
|---|---|---:|---:|---|
| `pheme_rumour` (`non-rumour`, `rumour`) | DistilBERT | `0.7380` | `0.7366` | `[[452, 199], [157, 551]]` |
| `pheme_veracity` (`true`, `false`, `unverified`) | DistilBERT | `0.3023` | `0.2979` | `[[89, 158, 176], [52, 81, 50], [21, 37, 44]]` |
| `crisismmd_informative_text` | DistilBERT | `0.7951` | `0.7931` | `[[832, 310], [179, 1065]]` |
| `crisismmd_damage_image` | ResNet50 | `0.6264` | `0.4553` | `[[5, 2, 3], [15, 25, 15], [14, 53, 141]]` |
| `crisismmd_informative_image` | ResNet50 | `0.7723` | `0.7720` | `[[960, 175], [366, 875]]` |
| `mediaeval2016_text` (`real`, `fake`) | DistilBERT | `0.5873` | `0.5831` | `[[46, 27], [51, 65]]` |
| `mediaeval2016_image` (`real`, `fake`) | ResNet50 | `0.5344` | `0.4579` | `[[15, 58], [30, 86]]` |

### Multimodal Fusion & Calibration (Phase 5)
| Task & Fusion | Accuracy | Macro F1 | AUROC | ECE (Before → After) | Missing-Modality Macro F1 (Drop Img / Drop Txt) |
|---|---:|---:|---:|---:|---|
| `crisismmd_informative` (`concat`) | **`0.8274`** | **`0.8265`** | **`0.9193`** | `0.0503 → 0.0223` | `0.7852` / `0.7747` |
| `crisismmd_informative` (`cross_attention`) | `0.8262` | `0.8255` | `0.9113` | `0.0362 → 0.0267` | — |
| `mediaeval2016` (`concat`) | **`0.5979`** | `0.5689` | **`0.6359`** | `0.1747 → 0.0886` | `0.5604` / `0.5771` |
| `mediaeval2016` (`cross_attention`) | `0.5238` | `0.4599` | `0.5769` | `0.2917 → 0.2292` | — |

---

## 6. Fusion Architecture & Uncertainty Handling
- **Feature Concatenation (`ConcatFusionClassifier`):** Projects DistilBERT (`768 -> 256`) and ResNet50 (`2048 -> 256`) with learnable missing-modality fallback embeddings (`missing_text_emb`, `missing_image_emb`), concatenates `[z_t; z_i]`, and classifies via MLP. Selected for serving because it outperformed `CrossModalAttentionClassifier` on small MediaEval 2016 data (`0.5689` vs `0.4599` Macro F1) and CrisisMMD (`0.8265` vs `0.8255`).
- **Calibration & Uncertainty (`authenticity/calibration.py`):** Post-hoc Temperature Scaling ($T=1.981$ on MediaEval 2016) + $K=6$ MC Dropout passes. On MediaEval 2016 `concat`, abstaining high-entropy/low-confidence cases to `inconclusive` (`167/189`) achieved **`86.36%` selective accuracy** on decided predictions (`11.6%` coverage).

---

## 7. API Endpoints, Database Schema & Deployment
- **Endpoints:** `GET /api/v1/authenticity/health`, `POST /api/v1/authenticity/assess`, `GET /api/v1/authenticity/assessments/{assessment_id}` (mounted in `main.py` and `ingestion/api/main.py`).
- **Security & Reliability:** Optional `AUTH_API_KEY` (`X-API-Key` / Bearer), per-IP `SlidingWindowRateLimiter`, MIME/size/resolution upload validation (`413`/`422`), `X-Request-ID` tracing, double-checked lazy-load lock (`_load_lock`), and serialized MC Dropout inference lock (`_infer_lock`).
- **Database Schema (`migrations/versions/0005_authenticity_assessments.py`):** Table `authenticity_assessments` (`id` UUID PK, nullable `report_id` FK to `raw_reports.id` `ON DELETE SET NULL`, `external_report_id`, `outcome`, `confidence`, `uncertainty` JSONB, `modality_availability` JSONB, `model_name`, `model_version`, `evidence_metadata` JSONB, `limitations` JSONB, `created_at` TIMESTAMPTZ). No image binaries stored.
- **Deployment Config:** See [docs/authenticity_deployment.md](authenticity_deployment.md) and [docs/authenticity_integration_readiness.md](authenticity_integration_readiness.md).

---

## 8. Known Limitations & Future Work
1. **Live PostgreSQL Verification Pending:** PostgreSQL (`127.0.0.1:5432`) was unavailable in this environment; `alembic upgrade head` (revision `0005`) and live `AsyncAuthenticityRepository` round-trip tests must be executed against a running Postgres instance before production enablement.
2. **Dataset Scale & Generalization:** `pheme_veracity` from source text alone (`0.2979` Macro F1) and `mediaeval2016` (`130` unique images) demonstrate that source-text/image cues alone are insufficient for high-coverage factual verification on unseen events.
3. **Future Work:** Acquire NewsCLIPpings + VisualNews (`91 GB`) on GPU/cloud storage, run `BERT + ViT-B/16` GPU ablations, and incorporate conversational thread/source provenance signals.
