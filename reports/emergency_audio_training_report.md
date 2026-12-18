# Emergency Speech Emotion Recognition (SER) — Training & Integration Report

**Branch:** `feat/emergency-audio-model` (based on `feat/fusion-fastapi` at `c656abc`)  
**Dataset:** Speech Emotion Recognition for Emergency Calls ([Kaggle](https://www.kaggle.com/datasets/anuvagoyal/speech-emotion-recognition-for-emergency-calls))  
**Raw Data Location (unmodified, gitignored):** `data/raw/emergency_calls/`

---

## 1. Dataset Summary & Limitations

- **Total Files:** `338` `.wav` files (`139.67 MB`, `18` speakers, `4` classes: `angry`, `drunk`, `painful`, `stressful`).
- **Natural vs. Synthetic:** `279` natural recordings across all 18 speakers + `59` synthetic pitch-shifted recordings from 4 speakers (`Speaker2`, `Speaker9`, `Speaker10`, `Speaker13`).
- **Key Limitations:**
  1. Small speaker pool (`18` speakers) and scripted text (only `4` fixed emergency sentences shared across emotions).
  2. Kaggle license metadata is `Unknown`.
  3. Classes represent **speaker paralinguistic/emotional state** (`angry`, `drunk`, `painful`, `stressful`), **not** disaster categories (`fire`, `flood`, `accident`, `medical`).

---

## 2. Speaker-Independent Split & Preprocessing

To prevent speaker and synthetic-copy leakage, all recordings from a given speaker stay in the same split, all speakers with synthetic copies stay in `train`, and `val`/`test` contain **strictly natural recordings from unseen speakers**:

| Split | Speakers | Natural | Synthetic | Train-Only Augmented | Total |
| --- | --- | ---: | ---: | ---: | ---: |
| **Train** | `Speaker1`–`Speaker11`, `Speaker13` (12) | 183 | 59 | 183 (noise + gain) | 425 |
| **Validation** | `Speaker12`, `Speaker14`, `Speaker15` (3) | 48 (`12`/class) | 0 | 0 | 48 |
| **Test** | `Speaker16`, `Speaker17`, `Speaker18` (3) | 48 (`12`/class) | 0 | 0 | 48 |

- **Audio Standardization (`ingestion/worker/audio_emotion_features.py`):** Reuses `ingestion.worker.transcribe.prepared_wav16k` to decode and resample to **16 kHz mono 16-bit PCM**, reject corrupted/empty/unsupported files, and detect silence.
- **Features:**
  - `extract_mfcc_summary`: 128-dim utterance vector (mean/std of 20 MFCCs, 20 Δ-MFCCs, 20 ΔΔ-MFCCs, plus log-energy, ZCR, spectral centroid, spectral rolloff).
  - `compute_log_mel_spectrogram` + `pad_or_crop_spectrogram`: `(64, 400)` CMVN-normalized Log-Mel spectrogram (`n_fft=512`, `win_length=400`, `hop_length=160`, `fmin=50 Hz`, `fmax=8000 Hz`).

---

## 3. Model Comparison & Selection

All three candidate architectures were trained on the same speaker-independent split (`training/train_emergency_audio_emotion.py`, seed `42`):

| Model | Best Hyperparameters | Val Acc | Val Macro-F1 | Test Acc (Natural) | Test Macro-F1 (Natural) | Inference (ms/clip) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **MFCC + SVM (RBF)** | `C=5.0, gamma='scale'` | 0.5833 | 0.5873 | 0.4583 | 0.4722 | 0.0700 |
| **MFCC + Random Forest** | `n_estimators=200, max_depth=14` | 0.5208 | 0.5193 | 0.4583 | 0.4678 | 1.6487 |
| **Log-Mel CNN (Selected)** | 3×Conv2d (`16→32→64`), `dropout=0.35`, `best_epoch=30/45` | **0.8125** | **0.7959** | **0.5417** | **0.5330** | 1.8369 |

- **Selection Rationale:** `logmel_cnn` achieved the highest validation macro-F1 (`0.7959` vs `0.5873` SVM and `0.5193` RF) and also generalized best on the held-out natural test set (`0.5330` macro-F1, `0.5417` accuracy).
- **6-Fold Speaker-Grouped CV (Natural-Only Eval, Non-Augmented):**
  - `logmel_cnn` (`30` epochs/fold, no fold peeking): mean accuracy `0.4838 ± 0.1395`, mean macro-F1 `0.4295 ± 0.1734` (fold F1s: `[0.5845, 0.6098, 0.1132, 0.3613, 0.3593, 0.5490]`; fold accs: `[0.6042, 0.6136, 0.2553, 0.4091, 0.3958, 0.6250]`).
  - `mfcc_svm`: mean accuracy `0.4722 ± 0.0894`, mean macro-F1 `0.4540 ± 0.0849` (fold F1s: `[0.3999, 0.6157, 0.3612, 0.5019, 0.4484, 0.3968]`).
  - `mfcc_random_forest`: mean accuracy `0.4368 ± 0.0429`, mean macro-F1 `0.4025 ± 0.0480` (fold F1s: `[0.4732, 0.4489, 0.3905, 0.3269, 0.4012, 0.3743]`).
  - *Observation:* While `logmel_cnn` achieved the highest held-out test macro-F1 (`0.5330`) and highest CV mean accuracy (`0.4838`), it exhibited higher fold-to-fold variance (`std_macro_f1 = 0.1734`, dropping to `0.1132` on Fold 3) than `mfcc_svm` (`std_macro_f1 = 0.0849`), highlighting sensitivity to small speaker-pool size (`18` speakers).

### Selected Model (`logmel_cnn`) Held-Out Natural Test Metrics

- **Accuracy:** `0.5417` | **Macro Precision:** `0.5767` | **Macro Recall:** `0.5417` | **Macro F1:** `0.5330` | **5-bin ECE:** `0.0724`
- **Training / Val Loss:** Final train loss `0.8297`, best validation loss `0.7179` (epoch 30).

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| `angry` | 0.8333 | 0.4167 | 0.5556 | 12 |
| `drunk` | 0.5833 | 0.5833 | 0.5833 | 12 |
| `painful` | 0.5263 | 0.8333 | 0.6452 | 12 |
| `stressful` | 0.3636 | 0.3333 | 0.3478 | 12 |

**Confusion Matrix (`[angry, drunk, painful, stressful]` rows=true, cols=pred):**
```text
[[ 5,  0,  0,  7],
 [ 0,  7,  5,  0],
 [ 0,  2, 10,  0],
 [ 1,  3,  4,  4]]
```

---

## 4. AuraStream Integration Architecture

```text
Audio Input (Modality.audio / extra_audio_path)
  ├──► Existing STT Pipeline (prepared_wav16k -> Faster-Whisper) ──► transcript + stt_confidence
  └──► Auxiliary SER Pipeline (audio_emotion.py -> logmel_cnn)    ──► emotion + uncalibrated probs
            │
            ▼
  classify_audio_report(..., emotion_result=...)
  (Disaster classification remains strictly transcript/caption-driven;
   emotions NEVER map to IncidentType or override non-disaster guards)
            │
            ▼
  fusion/adapters.py::from_audio_classification(...)
  - ModalityPrediction.confidence = stt_confidence (confidence_is_calibrated=False)
  - ModalityPrediction.metadata["acoustic_emotion"] = {
        status, predicted_emotion, uncalibrated_confidence,
        confidence_is_calibrated: False, probabilities, model_name, auxiliary_only: True
    }
```

---

## 5. Installation & Inference Instructions

1. Install dependencies in `.venv`:
   ```bash
   pip install -r requirements.txt
   ```
2. Train / regenerate model weights locally (saved to `models/emergency_audio_emotion/`):
   ```bash
   python training/train_emergency_audio_emotion.py
   ```
3. Run standalone inference:
   ```python
   from ingestion.worker.audio_emotion import predict_audio_emotion_safe

   result = predict_audio_emotion_safe("path/to/call.wav")
   # AudioEmotionResult(status='ok', predicted_emotion='painful', confidence=..., confidence_is_calibrated=False)
   ```
