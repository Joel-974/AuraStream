# Emergency Audio Dataset Inspection Report

**Dataset Name:** Speech Emotion Recognition for Emergency Calls  
**Source URL:** https://www.kaggle.com/datasets/anuvagoyal/speech-emotion-recognition-for-emergency-calls  
**Author / Owner:** Anuva Goyal (`currentVersionNumber: 1`)  
**Kaggle License Metadata:** `Unknown` (no explicit OSI or Creative Commons license declared on Kaggle; use strictly for research/evaluation within this project and document provenance)  
**Local Raw Path (unmodified):** `data/raw/emergency_calls/`  
**Archive SHA-256:** `7e6d96bd40d6ed2775a71bbf5829247171f78a4a810b38aff282cea3b83e8e12` (`117,387,527` bytes)

---

## 1. Executive Summary & Integrity Checks

- **Total Audio Files:** `338` `.wav` files (matches the reported 338 recordings)
- **Total Extracted Size:** `146,451,186` bytes (~`139.67 MB`)
- **Speakers:** `18` (`Speaker1` through `Speaker18`)
- **Target Emotion Classes (4):** `angry`, `drunk`, `painful`, `stressful`
- **Filename Schema:** `<Emotion>_<Sentence>_<Gender>_<Type>_<Speaker>.wav`
  - `0` non-conforming filenames
  - `0` directory-vs-filename speaker mismatches
  - `0` duplicate files (verified via SHA-256)
- **Audio Integrity:**
  - `0` corrupted or unreadable `.wav` files
  - `0` silent files (`RMS < -50 dBFS`)

---

## 2. Technical Audio Properties

| Property | Observed Values |
| --- | --- |
| Container / Codec | `.wav`, uncompressed PCM (`format_tag = 1`), 16-bit signed (`sampwidth = 2`) |
| Sample Rates | `48,000 Hz` (`183` files), `44,100 Hz` (`155` files) |
| Channels | Stereo `2 ch` (`201` files), Mono `1 ch` (`137` files) |
| Duration (seconds) | Min `1.771s`, Max `6.400s`, Mean `2.924s`, Median `2.790s`, Total `988.3s` (`16.47 min`) |
| Loudness (RMS dBFS) | Min `-40.63 dBFS`, Max `-11.65 dBFS`, Mean `-21.97 dBFS` |

> **Preprocessing Implication:** Because sample rates (`44.1 kHz` / `48 kHz`) and channel counts (`1` / `2`) vary across recordings, all audio must be standardized to **16 kHz mono 16-bit PCM** before feature extraction.

---

## 3. Class, Sentence, Gender & Natural/Synthetic Breakdown

### 3.1 Emotion Classes (4 Classes)

| Code | Emotion Label | Natural | Synthetic | Total | Share |
| --- | --- | ---: | ---: | ---: | ---: |
| `01` | `angry` | 71 | 16 | 87 | 25.7% |
| `02` | `drunk` | 67 | 11 | 78 | 23.1% |
| `03` | `painful` | 70 | 16 | 86 | 25.4% |
| `04` | `stressful` | 71 | 16 | 87 | 25.7% |
| **Total** | | **279** | **59** | **338** | **100.0%** |

> **Important Semantic Constraint:** These 4 labels represent **speaker emotional/paralinguistic state** (`angry`, `drunk`, `painful`, `stressful`), **not** disaster incident types (`fire`, `flood`, `accident`, `medical`).

### 3.2 Scripted Sentences

All recordings read one of four fixed emergency-call sentences (no separate ASR transcript files are included in the archive):

| Code | Sentence | Count |
| --- | --- | ---: |
| `01` | `"We need an ambulance as soon as possible."` | 83 |
| `02` | `"Someone has been lying dead on the street."` | 84 |
| `03` | `"A neighbor of mine is shot dead."` | 85 |
| `04` | `"This place is on fire. Please send help."` | 86 |

### 3.3 Gender & Recording Type

- **Natural (`01`):** `279` recordings across all `18` speakers.
- **Synthetic (`02`):** `59` pitch-shifted variations derived from `4` speakers (`Speaker2`: 16, `Speaker9`: 12, `Speaker10`: 15, `Speaker13`: 16).
- **Gender codes:** `01` Female (`159`), `02` Male (`120`), `00` Unspecified/Synthetic (`59`).

---

## 4. Per-Speaker Distribution (18 Speakers)

| Speaker | Total | Natural | Synthetic | `angry` (Nat/Syn) | `drunk` (Nat/Syn) | `painful` (Nat/Syn) | `stressful` (Nat/Syn) |
| --- | ---: | ---: | ---: | :---: | :---: | :---: | :---: |
| `Speaker1` | 16 | 16 | 0 | 4 / 0 | 4 / 0 | 4 / 0 | 4 / 0 |
| `Speaker2` | 32 | 16 | 16 | 4 / 4 | 4 / 4 | 4 / 4 | 4 / 4 |
| `Speaker3` | 16 | 16 | 0 | 4 / 0 | 4 / 0 | 4 / 0 | 4 / 0 |
| `Speaker4` | 16 | 16 | 0 | 4 / 0 | 4 / 0 | 4 / 0 | 4 / 0 |
| `Speaker5` | 16 | 16 | 0 | 4 / 0 | 4 / 0 | 4 / 0 | 4 / 0 |
| `Speaker6` | 16 | 16 | 0 | 4 / 0 | 4 / 0 | 4 / 0 | 4 / 0 |
| `Speaker7` | 16 | 16 | 0 | 4 / 0 | 4 / 0 | 4 / 0 | 4 / 0 |
| `Speaker8` | 16 | 16 | 0 | 4 / 0 | 4 / 0 | 4 / 0 | 4 / 0 |
| `Speaker9` | 24 | 12 | 12 | 4 / 4 | 0 / 0 | 4 / 4 | 4 / 4 |
| `Speaker10` | 30 | 15 | 15 | 4 / 4 | 3 / 3 | 4 / 4 | 4 / 4 |
| `Speaker11` | 12 | 12 | 0 | 3 / 0 | 4 / 0 | 2 / 0 | 3 / 0 |
| `Speaker12` | 16 | 16 | 0 | 4 / 0 | 4 / 0 | 4 / 0 | 4 / 0 |
| `Speaker13` | 32 | 16 | 16 | 4 / 4 | 4 / 4 | 4 / 4 | 4 / 4 |
| `Speaker14` | 16 | 16 | 0 | 4 / 0 | 4 / 0 | 4 / 0 | 4 / 0 |
| `Speaker15` | 16 | 16 | 0 | 4 / 0 | 4 / 0 | 4 / 0 | 4 / 0 |
| `Speaker16` | 16 | 16 | 0 | 4 / 0 | 4 / 0 | 4 / 0 | 4 / 0 |
| `Speaker17` | 16 | 16 | 0 | 4 / 0 | 4 / 0 | 4 / 0 | 4 / 0 |
| `Speaker18` | 16 | 16 | 0 | 4 / 0 | 4 / 0 | 4 / 0 | 4 / 0 |

*(Note: `Speaker13` has 4 natural + 4 synthetic for each of the 4 classes; `Speaker9` has no `drunk` recordings; `Speaker10` has 3 natural + 3 synthetic `drunk`; `Speaker11` has 12 natural recordings.)*

---

## 5. Proposed Speaker-Independent Train / Validation / Test Split

To prevent speaker and synthetic-copy data leakage:
1. **All recordings from a given speaker (natural and synthetic) are assigned to the same split.**
2. **All speakers with synthetic variations (`Speaker2`, `Speaker9`, `Speaker10`, `Speaker13`) are placed in `train`.**
3. **`validation` and `test` contain strictly natural recordings from completely unseen speakers**, with exact class balance (`12` samples per class in `val`, `12` samples per class in `test`).

| Split | Speakers | Natural Files | Synthetic Files | Total Files | Per-Class Counts (`angry`/`drunk`/`painful`/`stressful`) |
| --- | --- | ---: | ---: | ---: | --- |
| **Train** | `Speaker1`–`Speaker11`, `Speaker13` (12 speakers) | 183 | 59 | 242 | Nat: `47`/`43`/`46`/`47` (+ Syn: `16`/`11`/`16`/`16`) |
| **Validation** | `Speaker12`, `Speaker14`, `Speaker15` (3 speakers) | 48 | 0 | 48 | `12` / `12` / `12` / `12` |
| **Test** | `Speaker16`, `Speaker17`, `Speaker18` (3 speakers) | 48 | 0 | 48 | `12` / `12` / `12` / `12` |

### Limitations & Additional Validation Plan
- **Small Speaker Count (18 speakers total):** A 3-speaker held-out test set (`48` natural clips) can exhibit variance depending on which 3 speakers are held out.
- **Mitigation:** In addition to evaluating on the fixed speaker-independent `validation` and `test` splits above, we will run **6-fold speaker-grouped cross-validation (`GroupKFold` by `speaker_id`, evaluating on natural-only samples in each validation fold)** across all 18 speakers and report mean ± standard deviation macro-F1 and accuracy.
- **Scripted Text Limitation:** Because all 4 sentences are shared across emotions, the acoustic model learns prosodic/spectral emotion cues rather than lexical content; in production AuraStream, this complements (never replaces) Faster-Whisper + text/incident classification.
