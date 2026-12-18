"""
training/train_emergency_audio_emotion.py — Train, compare, and evaluate
Speech Emotion Recognition (SER) models on the Emergency Calls dataset.

Compares:
  1. MFCC + SVM (RBF kernel, balanced class weights)
  2. MFCC + Random Forest (balanced subsample weights)
  3. CNN + Log-Mel Spectrogram (PyTorch)

Follows strict speaker-independent train / val / test splits and additionally
computes 6-fold speaker-grouped cross-validation on natural-only evaluation folds.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ingestion.worker.audio_emotion import EmergencyEmotionCNN
from ingestion.worker.audio_emotion_dataset import (
    DEFAULT_SPLIT_SPEAKERS,
    EmergencyAudioSample,
    load_emergency_audio_dataset,
)
from ingestion.worker.audio_emotion_features import (
    EMOTION_LABELS,
    FEATURE_CONFIG,
    augment_waveform,
    compute_log_mel_spectrogram,
    extract_mfcc_summary,
    pad_or_crop_spectrogram,
    preprocess_to_waveform,
)

OUTPUT_DIR = REPO_ROOT / "models" / "emergency_audio_emotion"
SEED = 42


def _compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
) -> dict[str, Any]:
    labels = list(range(len(EMOTION_LABELS)))
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=list(EMOTION_LABELS),
        output_dict=True,
        zero_division=0,
    )
    per_class = {
        lbl: {
            "precision": round(float(report[lbl]["precision"]), 4),
            "recall": round(float(report[lbl]["recall"]), 4),
            "f1": round(float(report[lbl]["f1-score"]), 4),
            "support": int(report[lbl]["support"]),
        }
        for lbl in EMOTION_LABELS
    }
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    metrics: dict[str, Any] = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "per_class": per_class,
        "confusion_matrix": cm,
        "labels": list(EMOTION_LABELS),
    }
    if y_prob is not None:
        # 5-bin Expected Calibration Error
        confidences = np.max(y_prob, axis=1)
        correct = (y_pred == y_true).astype(np.float64)
        bins = np.linspace(0.0, 1.0, 6)
        ece = 0.0
        for b0, b1 in zip(bins[:-1], bins[1:]):
            mask = (confidences > b0) & (confidences <= b1) if b0 > 0 else (confidences >= b0) & (confidences <= b1)
            if np.any(mask):
                ece += (np.sum(mask) / len(y_true)) * abs(float(np.mean(correct[mask])) - float(np.mean(confidences[mask])))
        metrics["ece_5bin"] = round(float(ece), 4)
    return metrics


def _prepare_features(samples: list[EmergencyAudioSample]) -> dict[str, Any]:
    label_to_idx = {lbl: i for i, lbl in enumerate(EMOTION_LABELS)}
    rng = np.random.default_rng(SEED)

    data: dict[str, dict[str, list[Any]]] = {
        sp: {"mfcc": [], "spec": [], "y": [], "speaker": [], "is_syn": [], "is_aug": []}
        for sp in ("train", "val", "test")
    }

    for s in samples:
        wav, _, _ = preprocess_to_waveform(s.path, target_sr=FEATURE_CONFIG["sample_rate"])
        y_idx = label_to_idx[s.emotion]
        mfcc_vec = extract_mfcc_summary(wav, FEATURE_CONFIG)
        spec_mat = pad_or_crop_spectrogram(
            compute_log_mel_spectrogram(wav, FEATURE_CONFIG),
            max_frames=FEATURE_CONFIG["max_frames"],
        )

        bucket = data[s.split]
        bucket["mfcc"].append(mfcc_vec)
        bucket["spec"].append(spec_mat)
        bucket["y"].append(y_idx)
        bucket["speaker"].append(s.speaker_id)
        bucket["is_syn"].append(s.is_synthetic)
        bucket["is_aug"].append(False)

        # Apply controlled noise + volume augmentation strictly on natural training clips
        if s.split == "train" and not s.is_synthetic:
            aug_wav = augment_waveform(wav, rng=rng)
            aug_mfcc = extract_mfcc_summary(aug_wav, FEATURE_CONFIG)
            aug_spec = pad_or_crop_spectrogram(
                compute_log_mel_spectrogram(aug_wav, FEATURE_CONFIG),
                max_frames=FEATURE_CONFIG["max_frames"],
            )
            bucket["mfcc"].append(aug_mfcc)
            bucket["spec"].append(aug_spec)
            bucket["y"].append(y_idx)
            bucket["speaker"].append(s.speaker_id)
            bucket["is_syn"].append(False)
            bucket["is_aug"].append(True)

    out: dict[str, Any] = {}
    for sp, bucket in data.items():
        out[sp] = {
            "X_mfcc": np.stack(bucket["mfcc"]).astype(np.float32),
            "X_spec": np.stack(bucket["spec"])[:, None, :, :].astype(np.float32),
            "y": np.array(bucket["y"], dtype=np.int64),
            "speaker": np.array(bucket["speaker"]),
            "is_syn": np.array(bucket["is_syn"], dtype=bool),
            "is_aug": np.array(bucket["is_aug"], dtype=bool),
        }
    return out


def _train_svm(datasets: dict[str, Any]) -> tuple[Pipeline, dict[str, Any]]:
    X_tr, y_tr = datasets["train"]["X_mfcc"], datasets["train"]["y"]
    X_va, y_va = datasets["val"]["X_mfcc"], datasets["val"]["y"]
    X_te, y_te = datasets["test"]["X_mfcc"], datasets["test"]["y"]

    best_pipe: Pipeline | None = None
    best_params: dict[str, Any] = {}
    best_val_f1 = -1.0

    for c_val in (0.5, 1.0, 2.0, 5.0, 10.0):
        for gamma_val in ("scale", "auto", 0.01, 0.005):
            pipe = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "svc",
                        SVC(
                            C=c_val,
                            gamma=gamma_val,
                            kernel="rbf",
                            probability=True,
                            class_weight="balanced",
                            random_state=SEED,
                        ),
                    ),
                ]
            )
            pipe.fit(X_tr, y_tr)
            va_pred = pipe.predict(X_va)
            va_f1 = float(f1_score(y_va, va_pred, average="macro", zero_division=0))
            if va_f1 > best_val_f1:
                best_val_f1 = va_f1
                best_pipe = pipe
                best_params = {"C": c_val, "gamma": gamma_val, "kernel": "rbf"}

    assert best_pipe is not None
    t0 = time.perf_counter()
    te_pred = best_pipe.predict(X_te)
    te_prob = best_pipe.predict_proba(X_te)
    elapsed_ms = ((time.perf_counter() - t0) * 1000.0) / len(X_te)

    va_pred = best_pipe.predict(X_va)
    va_prob = best_pipe.predict_proba(X_va)

    return best_pipe, {
        "model_name": "mfcc_svm",
        "best_params": best_params,
        "val_metrics": _compute_metrics(y_va, va_pred, va_prob),
        "test_metrics": _compute_metrics(y_te, te_pred, te_prob),
        "inference_ms_per_sample": round(elapsed_ms, 4),
    }


def _train_rf(datasets: dict[str, Any]) -> tuple[RandomForestClassifier, dict[str, Any]]:
    X_tr, y_tr = datasets["train"]["X_mfcc"], datasets["train"]["y"]
    X_va, y_va = datasets["val"]["X_mfcc"], datasets["val"]["y"]
    X_te, y_te = datasets["test"]["X_mfcc"], datasets["test"]["y"]

    best_rf: RandomForestClassifier | None = None
    best_params: dict[str, Any] = {}
    best_val_f1 = -1.0

    for n_est in (200, 400):
        for max_depth in (None, 8, 14):
            rf = RandomForestClassifier(
                n_estimators=n_est,
                max_depth=max_depth,
                class_weight="balanced_subsample",
                random_state=SEED,
                n_jobs=-1,
            )
            rf.fit(X_tr, y_tr)
            va_pred = rf.predict(X_va)
            va_f1 = float(f1_score(y_va, va_pred, average="macro", zero_division=0))
            if va_f1 > best_val_f1:
                best_val_f1 = va_f1
                best_rf = rf
                best_params = {"n_estimators": n_est, "max_depth": max_depth}

    assert best_rf is not None
    t0 = time.perf_counter()
    te_pred = best_rf.predict(X_te)
    te_prob = best_rf.predict_proba(X_te)
    elapsed_ms = ((time.perf_counter() - t0) * 1000.0) / len(X_te)

    va_pred = best_rf.predict(X_va)
    va_prob = best_rf.predict_proba(X_va)

    return best_rf, {
        "model_name": "mfcc_random_forest",
        "best_params": best_params,
        "val_metrics": _compute_metrics(y_va, va_pred, va_prob),
        "test_metrics": _compute_metrics(y_te, te_pred, te_prob),
        "inference_ms_per_sample": round(elapsed_ms, 4),
    }


def _train_cnn(datasets: dict[str, Any]) -> tuple[EmergencyEmotionCNN, dict[str, Any]]:
    torch.manual_seed(SEED)
    device = torch.device("cpu")

    X_tr = torch.from_numpy(datasets["train"]["X_spec"])
    y_tr = torch.from_numpy(datasets["train"]["y"])
    X_va = torch.from_numpy(datasets["val"]["X_spec"])
    y_va = datasets["val"]["y"]
    X_te = torch.from_numpy(datasets["test"]["X_spec"])
    y_te = datasets["test"]["y"]

    train_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=16, shuffle=True)
    model = EmergencyEmotionCNN(num_classes=len(EMOTION_LABELS), dropout=0.35).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    best_state: dict[str, Any] | None = None
    best_val_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    history: list[dict[str, float]] = []

    epochs = 45
    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        for bx, by in train_loader:
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            tr_loss_sum += float(loss.item()) * bx.size(0)
        tr_loss = tr_loss_sum / len(X_tr)

        model.eval()
        with torch.no_grad():
            va_logits = model(X_va)
            va_loss = float(criterion(va_logits, torch.from_numpy(y_va)).item())
            va_pred = torch.argmax(va_logits, dim=1).numpy()
            va_f1 = float(f1_score(y_va, va_pred, average="macro", zero_division=0))

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(tr_loss, 4),
                "val_loss": round(va_loss, 4),
                "val_macro_f1": round(va_f1, 4),
            }
        )

        if (va_f1 > best_val_f1) or (va_f1 == best_val_f1 and va_loss < best_val_loss):
            best_val_f1 = va_f1
            best_val_loss = va_loss
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        va_logits = model(X_va)
        va_prob = torch.softmax(va_logits, dim=1).numpy()
        va_pred = np.argmax(va_prob, axis=1)

        t0 = time.perf_counter()
        te_logits = model(X_te)
        te_prob = torch.softmax(te_logits, dim=1).numpy()
        te_pred = np.argmax(te_prob, axis=1)
        elapsed_ms = ((time.perf_counter() - t0) * 1000.0) / len(X_te)

    return model, {
        "model_name": "logmel_cnn",
        "best_params": {"epochs": epochs, "best_epoch": best_epoch, "lr": 1e-3, "dropout": 0.35},
        "val_metrics": _compute_metrics(y_va, va_pred, va_prob),
        "test_metrics": _compute_metrics(y_te, te_pred, te_prob),
        "inference_ms_per_sample": round(elapsed_ms, 4),
        "final_train_loss": history[-1]["train_loss"],
        "best_val_loss": round(best_val_loss, 4),
        "history": history,
    }


def _run_speaker_group_cv(datasets: dict[str, Any], best_svm_params: dict[str, Any], best_rf_params: dict[str, Any]) -> dict[str, Any]:
    """
    6-fold speaker-grouped CV across all 18 speakers (excluding augmented copies;
    each validation fold evaluates strictly on natural recordings from unseen speakers).
    """
    X_all = np.concatenate(
        [
            datasets["train"]["X_mfcc"][~datasets["train"]["is_aug"]],
            datasets["val"]["X_mfcc"],
            datasets["test"]["X_mfcc"],
        ],
        axis=0,
    )
    y_all = np.concatenate(
        [
            datasets["train"]["y"][~datasets["train"]["is_aug"]],
            datasets["val"]["y"],
            datasets["test"]["y"],
        ],
        axis=0,
    )
    spk_all = np.concatenate(
        [
            datasets["train"]["speaker"][~datasets["train"]["is_aug"]],
            datasets["val"]["speaker"],
            datasets["test"]["speaker"],
        ],
        axis=0,
    )
    syn_all = np.concatenate(
        [
            datasets["train"]["is_syn"][~datasets["train"]["is_aug"]],
            datasets["val"]["is_syn"],
            datasets["test"]["is_syn"],
        ],
        axis=0,
    )

    gkf = GroupKFold(n_splits=6)
    cv_results: dict[str, dict[str, Any]] = {}
    for name, builder in [
        (
            "mfcc_svm",
            lambda: Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "svc",
                        SVC(
                            C=best_svm_params["C"],
                            gamma=best_svm_params["gamma"],
                            kernel="rbf",
                            probability=True,
                            class_weight="balanced",
                            random_state=SEED,
                        ),
                    ),
                ]
            ),
        ),
        (
            "mfcc_random_forest",
            lambda: RandomForestClassifier(
                n_estimators=best_rf_params["n_estimators"],
                max_depth=best_rf_params["max_depth"],
                class_weight="balanced_subsample",
                random_state=SEED,
                n_jobs=-1,
            ),
        ),
    ]:
        accs, f1s = [], []
        for tr_idx, va_idx in gkf.split(X_all, y_all, groups=spk_all):
            va_nat_idx = va_idx[~syn_all[va_idx]]
            clf = builder()
            clf.fit(X_all[tr_idx], y_all[tr_idx])
            preds = clf.predict(X_all[va_nat_idx])
            accs.append(float(accuracy_score(y_all[va_nat_idx], preds)))
            f1s.append(float(f1_score(y_all[va_nat_idx], preds, average="macro", zero_division=0)))
        cv_results[name] = {
            "n_splits": 6,
            "mean_accuracy": round(float(np.mean(accs)), 4),
            "std_accuracy": round(float(np.std(accs)), 4),
            "mean_macro_f1": round(float(np.mean(f1s)), 4),
            "std_macro_f1": round(float(np.std(f1s)), 4),
            "fold_macro_f1s": [round(x, 4) for x in f1s],
        }
    return cv_results


def _run_cnn_speaker_group_cv(
    datasets: dict[str, Any],
    *,
    epochs: int = 30,
) -> dict[str, Any]:
    """
    6-fold speaker-grouped CV for `logmel_cnn` across all 18 speakers
    (excluding augmented copies; each validation fold evaluates strictly
    on natural recordings from unseen speakers, trained for fixed `epochs`
    with zero peeking at the held-out fold).
    """
    X_spec_all = np.concatenate(
        [
            datasets["train"]["X_spec"][~datasets["train"]["is_aug"]],
            datasets["val"]["X_spec"],
            datasets["test"]["X_spec"],
        ],
        axis=0,
    )
    y_all = np.concatenate(
        [
            datasets["train"]["y"][~datasets["train"]["is_aug"]],
            datasets["val"]["y"],
            datasets["test"]["y"],
        ],
        axis=0,
    )
    spk_all = np.concatenate(
        [
            datasets["train"]["speaker"][~datasets["train"]["is_aug"]],
            datasets["val"]["speaker"],
            datasets["test"]["speaker"],
        ],
        axis=0,
    )
    syn_all = np.concatenate(
        [
            datasets["train"]["is_syn"][~datasets["train"]["is_aug"]],
            datasets["val"]["is_syn"],
            datasets["test"]["is_syn"],
        ],
        axis=0,
    )

    gkf = GroupKFold(n_splits=6)
    accs: list[float] = []
    f1s: list[float] = []
    fold_details: list[dict[str, Any]] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(gkf.split(X_spec_all, y_all, groups=spk_all), start=1):
        va_nat_idx = va_idx[~syn_all[va_idx]]
        # Verify speaker-level separation & zero synthetic samples in held-out fold
        assert not (set(spk_all[tr_idx]) & set(spk_all[va_nat_idx]))
        assert not np.any(syn_all[va_nat_idx])

        torch.manual_seed(SEED)
        model = EmergencyEmotionCNN(num_classes=len(EMOTION_LABELS), dropout=0.35)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()
        loader = DataLoader(
            TensorDataset(torch.from_numpy(X_spec_all[tr_idx]), torch.from_numpy(y_all[tr_idx])),
            batch_size=16,
            shuffle=True,
        )

        for _ in range(epochs):
            model.train()
            for bx, by in loader:
                optimizer.zero_grad()
                loss = criterion(model(bx), by)
                loss.backward()
                optimizer.step()

        model.eval()
        with torch.no_grad():
            logits = model(torch.from_numpy(X_spec_all[va_nat_idx]))
            preds = torch.argmax(logits, dim=1).numpy()

        acc = float(accuracy_score(y_all[va_nat_idx], preds))
        f1 = float(f1_score(y_all[va_nat_idx], preds, average="macro", zero_division=0))
        accs.append(acc)
        f1s.append(f1)
        fold_details.append(
            {
                "fold": fold_idx,
                "val_speakers": sorted(set(spk_all[va_nat_idx].tolist())),
                "val_natural_samples": int(len(va_nat_idx)),
                "accuracy": round(acc, 4),
                "macro_f1": round(f1, 4),
            }
        )

    return {
        "n_splits": 6,
        "epochs_per_fold": epochs,
        "mean_accuracy": round(float(np.mean(accs)), 4),
        "std_accuracy": round(float(np.std(accs)), 4),
        "mean_macro_f1": round(float(np.mean(f1s)), 4),
        "std_macro_f1": round(float(np.std(f1s)), 4),
        "fold_accuracies": [round(x, 4) for x in accs],
        "fold_macro_f1s": [round(x, 4) for x in f1s],
        "folds": fold_details,
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading emergency audio dataset...")
    samples = load_emergency_audio_dataset(REPO_ROOT / "data" / "raw" / "emergency_calls")
    print(f"Loaded {len(samples)} raw samples. Extracting features...")
    datasets = _prepare_features(samples)
    print(
        f"Prepared splits: train={len(datasets['train']['y'])} "
        f"(incl. {int(np.sum(datasets['train']['is_aug']))} train-only augmented), "
        f"val={len(datasets['val']['y'])}, test={len(datasets['test']['y'])}"
    )

    svm_model, svm_res = _train_svm(datasets)
    rf_model, rf_res = _train_rf(datasets)
    cnn_model, cnn_res = _train_cnn(datasets)

    candidates = [svm_res, rf_res, cnn_res]
    for c in candidates:
        print(
            f"[{c['model_name']}] val_macro_f1={c['val_metrics']['macro_f1']:.4f}, "
            f"val_acc={c['val_metrics']['accuracy']:.4f} | "
            f"test_macro_f1={c['test_metrics']['macro_f1']:.4f}, "
            f"test_acc={c['test_metrics']['accuracy']:.4f}"
        )

    best_res = max(candidates, key=lambda c: c["val_metrics"]["macro_f1"])
    selected_name = best_res["model_name"]
    print(f"\nSelected best model by validation macro-F1: {selected_name}")

    cv_results = _run_speaker_group_cv(datasets, svm_res["best_params"], rf_res["best_params"])
    cv_results["logmel_cnn"] = _run_cnn_speaker_group_cv(
        datasets, epochs=int(cnn_res["best_params"].get("best_epoch", 30))
    )
    print("6-fold Speaker-Grouped CV (natural-only eval):", json.dumps(cv_results, indent=2))

    # Save artifacts
    label_mapping = {
        "id_to_label": {str(i): lbl for i, lbl in enumerate(EMOTION_LABELS)},
        "label_to_id": {lbl: i for i, lbl in enumerate(EMOTION_LABELS)},
        "labels": list(EMOTION_LABELS),
    }
    (OUTPUT_DIR / "label_mapping.json").write_text(json.dumps(label_mapping, indent=2), encoding="utf-8")
    (OUTPUT_DIR / "preprocessing_config.json").write_text(json.dumps(FEATURE_CONFIG, indent=2), encoding="utf-8")

    model_artifact_path = ""
    if selected_name == "mfcc_svm":
        model_artifact_path = "model.joblib"
        joblib.dump(svm_model, OUTPUT_DIR / model_artifact_path)
    elif selected_name == "mfcc_random_forest":
        model_artifact_path = "model.joblib"
        joblib.dump(rf_model, OUTPUT_DIR / model_artifact_path)
    else:
        model_artifact_path = "cnn_model.pt"
        torch.save(
            {
                "state_dict": cnn_model.state_dict(),
                "num_classes": len(EMOTION_LABELS),
                "dropout": 0.35,
                "feature_config": FEATURE_CONFIG,
            },
            OUTPUT_DIR / model_artifact_path,
        )

    training_config = {
        "seed": SEED,
        "selected_model": selected_name,
        "artifact_file": model_artifact_path,
        "split_speakers": {k: list(v) for k, v in DEFAULT_SPLIT_SPEAKERS.items()},
        "split_counts": {
            "train_raw": int(np.sum(~datasets["train"]["is_aug"])),
            "train_augmented": int(np.sum(datasets["train"]["is_aug"])),
            "train_total": int(len(datasets["train"]["y"])),
            "val_natural": int(len(datasets["val"]["y"])),
            "test_natural": int(len(datasets["test"]["y"])),
        },
        "candidate_params": {
            c["model_name"]: c["best_params"] for c in candidates
        },
    }
    (OUTPUT_DIR / "training_config.json").write_text(json.dumps(training_config, indent=2), encoding="utf-8")

    eval_payload = {
        "selected_model": selected_name,
        "selection_criterion": "validation_macro_f1",
        "candidates": {
            c["model_name"]: {
                k: v for k, v in c.items() if k != "history"
            }
            for c in candidates
        },
        "cnn_training_history": cnn_res["history"],
        "speaker_grouped_cv": cv_results,
    }
    (OUTPUT_DIR / "evaluation_metrics.json").write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")
    print(f"Saved model and configs to {OUTPUT_DIR}")


def run_cnn_cv_only() -> None:
    """Compute 6-fold speaker-grouped CV for `logmel_cnn` without altering saved model weights."""
    eval_path = OUTPUT_DIR / "evaluation_metrics.json"
    if not eval_path.exists():
        raise FileNotFoundError(f"Expected existing evaluation metrics at {eval_path}")
    existing = json.loads(eval_path.read_text(encoding="utf-8"))
    samples = load_emergency_audio_dataset(REPO_ROOT / "data" / "raw" / "emergency_calls")
    datasets = _prepare_features(samples)
    cnn_cv = _run_cnn_speaker_group_cv(datasets, epochs=30)
    existing.setdefault("speaker_grouped_cv", {})["logmel_cnn"] = cnn_cv
    eval_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print("Updated speaker_grouped_cv.logmel_cnn:", json.dumps(cnn_cv, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train/evaluate emergency SER models.")
    parser.add_argument(
        "--cnn-cv-only",
        action="store_true",
        help="Run 6-fold speaker-grouped CV for logmel_cnn and append to evaluation_metrics.json without retraining.",
    )
    args = parser.parse_args()
    if args.cnn_cv_only:
        run_cnn_cv_only()
    else:
        main()
