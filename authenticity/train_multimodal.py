"""
Phase 5 Multimodal Training & Stage 3 Calibration/Uncertainty Evaluation:
  - Supports 'mediaeval2016_multimedia' (real vs fake) and 'crisismmd_informative_multimodal'
  - Compares feature concatenation vs cross-modal attention fusion
  - Includes modality dropout, post-hoc temperature scaling, ECE, AUROC, MC Dropout uncertainty,
    missing-modality degradation checks, and 3-way outcome gating (consistent/suspicious/inconclusive).
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from transformers import AutoTokenizer

from authenticity.calibration import (
    assess_consistency_outcome,
    compute_calibration_and_ranking,
    fit_temperature,
    predictive_entropy,
    softmax_with_temperature,
)
from authenticity.config import MANIFESTS_DIR, PROCESSED_AUTH_DIR, PROJECT_ROOT, RANDOM_SEED
from authenticity.mediaeval_loader import load_mediaeval2016
from authenticity.metrics import compute_classification_metrics, save_eval_report, set_reproducible_seed
from authenticity.multimodal_models import ConcatFusionClassifier, CrossModalAttentionClassifier

MODELS_AUTH_DIR = PROJECT_ROOT / "models" / "authenticity"

_EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

_TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class _MultimodalDataset(Dataset):
    def __init__(
        self,
        texts: list[str],
        image_paths: list[str],
        labels: list[int],
        tokenizer: Any,
        transform: Any,
        max_length: int = 96,
        modality_dropout: float = 0.0,
        force_drop: str | None = None,
    ) -> None:
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.modality_dropout = modality_dropout
        self.force_drop = force_drop

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        with Image.open(self.image_paths[idx]) as img:
            img_t = self.transform(img.convert("RGB"))

        has_text = 1
        has_image = 1
        if self.force_drop == "text":
            has_text = 0
        elif self.force_drop == "image":
            has_image = 0
        elif self.modality_dropout > 0.0:
            r = random.random()
            if r < self.modality_dropout * 0.5:
                has_text = 0
            elif r < self.modality_dropout:
                has_image = 0

        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "image": img_t,
            "has_text": torch.tensor(has_text, dtype=torch.long),
            "has_image": torch.tensor(has_image, dtype=torch.long),
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
        }


def _load_task_splits(task: str) -> tuple[dict[str, tuple[list[str], list[str], list[int]]], list[str]]:
    splits: dict[str, tuple[list[str], list[str], list[int]]] = {
        "train": ([], [], []),
        "val": ([], [], []),
        "test": ([], [], []),
    }
    if task == "mediaeval2016_multimedia":
        label_names = ["real", "fake"]
        label2id = {"real": 0, "fake": 1}
        recs, _ = load_mediaeval2016()
        for r in recs:
            splits[r.assigned_split][0].append(r.text_clean)
            splits[r.assigned_split][1].append(r.image_path)
            splits[r.assigned_split][2].append(label2id[r.label])
        return splits, label_names

    if task == "crisismmd_informative_multimodal":
        label_names = ["not_informative", "informative"]
        label2id = {"not_informative": 0, "informative": 1}
        rows = pq.read_table(PROCESSED_AUTH_DIR / "unified_authenticity.parquet").to_pylist()
        for r in rows:
            if r["source_dataset"] != "crisismmd" or not r.get("image_exists"):
                continue
            text = (r.get("text_clean") or "").strip()
            img_path = r.get("image_path")
            if not text or not img_path or not Path(img_path).is_file():
                continue
            aux = json.loads(r.get("disaster_aux_json") or "{}")
            lbl = aux.get("informative")
            if lbl not in label2id:
                continue
            sp = r["assigned_split"]
            splits[sp][0].append(text)
            splits[sp][1].append(img_path)
            splits[sp][2].append(label2id[lbl])
        return splits, label_names

    raise ValueError(f"Unsupported multimodal task: {task}")


@torch.no_grad()
def _collect_logits(
    model: nn.Module,
    loader: DataLoader,
    device: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    all_logits: list[np.ndarray] = []
    all_cos: list[np.ndarray] = []
    all_labels: list[int] = []
    for batch in loader:
        logits, cos_sim = model(
            batch["input_ids"].to(device),
            batch["attention_mask"].to(device),
            batch["image"].to(device),
            batch["has_text"].to(device),
            batch["has_image"].to(device),
        )
        all_logits.append(logits.cpu().numpy())
        all_cos.append(cos_sim.cpu().numpy())
        all_labels.extend(batch["label"].tolist())
    return np.concatenate(all_logits, axis=0), np.concatenate(all_cos, axis=0), np.asarray(all_labels, dtype=np.int64)


@torch.no_grad()
def _mc_dropout_probs(
    model: nn.Module,
    loader: DataLoader,
    device: str,
    temperature: float,
    passes: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Run K stochastic forward passes with dropout active to estimate epistemic std."""
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()

    pass_probs: list[np.ndarray] = []
    for _ in range(passes):
        logits_list: list[np.ndarray] = []
        for batch in loader:
            logits, _ = model(
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
                batch["image"].to(device),
                batch["has_text"].to(device),
                batch["has_image"].to(device),
            )
            logits_list.append(logits.cpu().numpy())
        pass_logits = np.concatenate(logits_list, axis=0)
        pass_probs.append(softmax_with_temperature(pass_logits, temperature))

    stacked = np.stack(pass_probs, axis=0)  # (K, N, C)
    mean_probs = np.mean(stacked, axis=0)
    epistemic_std = np.mean(np.std(stacked, axis=0), axis=-1)  # (N,)
    return mean_probs, epistemic_std


def train_multimodal(
    task: str,
    fusion_type: str = "concat",
    *,
    epochs: int = 2,
    batch_size: int = 32,
    lr: float = 1e-4,
    modality_dropout: float = 0.15,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    set_reproducible_seed(seed)
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    splits, label_names = _load_task_splits(task)
    tr_t, tr_i, tr_y = splits["train"]
    va_t, va_i, va_y = splits["val"]
    te_t, te_i, te_y = splits["test"]

    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    train_ds = _MultimodalDataset(tr_t, tr_i, tr_y, tokenizer, _TRAIN_TRANSFORM, modality_dropout=modality_dropout)
    val_ds = _MultimodalDataset(va_t, va_i, va_y, tokenizer, _EVAL_TRANSFORM)
    test_ds = _MultimodalDataset(te_t, te_i, te_y, tokenizer, _EVAL_TRANSFORM)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    if fusion_type == "concat":
        model: nn.Module = ConcatFusionClassifier(num_classes=len(label_names))
    elif fusion_type == "cross_attention":
        model = CrossModalAttentionClassifier(num_classes=len(label_names))
    else:
        raise ValueError(f"Unknown fusion_type: {fusion_type}")
    model = model.to(device)

    counts = collections.Counter(tr_y)
    total = len(tr_y)
    weights = torch.tensor(
        [total / (len(label_names) * max(1, counts[i])) for i in range(len(label_names))],
        dtype=torch.float32,
        device=device,
    )
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)

    run_name = f"{task}_{fusion_type}"
    out_dir = MODELS_AUTH_DIR / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "best_model.pt"

    best_val_f1 = -1.0
    history: list[dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            logits, _ = model(
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
                batch["image"].to(device),
                batch["has_text"].to(device),
                batch["has_image"].to(device),
            )
            loss = criterion(logits, batch["label"].to(device))
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())

        v_logits, _, v_true = _collect_logits(model, val_loader, device)
        v_pred = np.argmax(v_logits, axis=-1).tolist()
        v_metrics = compute_classification_metrics(v_true.tolist(), v_pred, label_names)
        history.append({
            "epoch": epoch,
            "train_loss": total_loss / max(1, len(train_loader)),
            "val_macro_f1": v_metrics["macro_f1"],
            "val_accuracy": v_metrics["accuracy"],
        })
        print(
            f"[{run_name}] epoch {epoch}/{epochs} loss={history[-1]['train_loss']:.4f} "
            f"val_acc={v_metrics['accuracy']:.4f} val_macro_f1={v_metrics['macro_f1']:.4f}"
        )
        if v_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = v_metrics["macro_f1"]
            torch.save(model.state_dict(), ckpt_path)

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    v_logits, _, v_true = _collect_logits(model, val_loader, device)
    t_logits, t_cos, t_true = _collect_logits(model, test_loader, device)
    temperature = fit_temperature(v_logits, v_true)

    t_pred = np.argmax(t_logits, axis=-1).tolist()
    test_metrics = compute_classification_metrics(t_true.tolist(), t_pred, label_names)
    cal_metrics = compute_calibration_and_ranking(t_logits, t_true, temperature)

    # Missing-modality robustness evaluation on test set
    no_img_loader = DataLoader(
        _MultimodalDataset(te_t, te_i, te_y, tokenizer, _EVAL_TRANSFORM, force_drop="image"),
        batch_size=batch_size,
        shuffle=False,
    )
    no_txt_loader = DataLoader(
        _MultimodalDataset(te_t, te_i, te_y, tokenizer, _EVAL_TRANSFORM, force_drop="text"),
        batch_size=batch_size,
        shuffle=False,
    )
    ni_logits, _, ni_true = _collect_logits(model, no_img_loader, device)
    nt_logits, _, nt_true = _collect_logits(model, no_txt_loader, device)
    missing_modality_eval = {
        "text_only_dropped_image": compute_classification_metrics(
            ni_true.tolist(), np.argmax(ni_logits, axis=-1).tolist(), label_names
        ),
        "image_only_dropped_text": compute_classification_metrics(
            nt_true.tolist(), np.argmax(nt_logits, axis=-1).tolist(), label_names
        ),
    }

    # MC Dropout uncertainty & selective 3-way outcome gating (for mediaeval2016_multimedia)
    uncertainty_summary: dict[str, Any] = {}
    if task == "mediaeval2016_multimedia":
        mc_probs, epi_std = _mc_dropout_probs(model, test_loader, device, temperature, passes=6)
        ent = predictive_entropy(mc_probs)
        outcomes = []
        decided_true = []
        decided_pred = []
        for idx in range(len(t_true)):
            res = assess_consistency_outcome(
                prob_consistent=float(mc_probs[idx, 0]),
                prob_suspicious=float(mc_probs[idx, 1]),
                entropy=float(ent[idx]),
                epistemic_std=float(epi_std[idx]),
                cosine_similarity=float(t_cos[idx]),
                has_text=True,
                has_image=True,
            )
            outcomes.append(res["consistency_outcome"])
            if res["consistency_outcome"] != "inconclusive":
                decided_true.append(int(t_true[idx]))
                decided_pred.append(0 if res["consistency_outcome"] == "consistent" else 1)

        out_counts = dict(collections.Counter(outcomes))
        sel_acc = float(np.mean(np.array(decided_true) == np.array(decided_pred))) if decided_true else None
        uncertainty_summary = {
            "mc_passes": 6,
            "mean_entropy": float(np.mean(ent)),
            "mean_epistemic_std": float(np.mean(epi_std)),
            "outcome_distribution": out_counts,
            "coverage": len(decided_true) / max(1, len(t_true)),
            "selective_accuracy_on_decided": sel_acc,
        }

    config_payload = {
        "task": task,
        "fusion_type": fusion_type,
        "text_backbone": "distilbert-base-uncased",
        "image_backbone": "resnet50 (IMAGENET1K_V2)",
        "device": device,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "modality_dropout": modality_dropout,
        "seed": seed,
        "label_names": label_names,
        "split_sizes": {"train": len(tr_y), "val": len(va_y), "test": len(te_y)},
    }
    (out_dir / "training_config.json").write_text(json.dumps(config_payload, indent=2), encoding="utf-8")

    eval_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "duration_seconds": round(time.time() - t0, 2),
        "config": config_payload,
        "history": history,
        "test_metrics": test_metrics,
        "calibration_metrics": cal_metrics,
        "missing_modality_eval": missing_modality_eval,
        "uncertainty_selective_eval": uncertainty_summary,
    }
    save_eval_report(MANIFESTS_DIR / f"eval_{run_name}.json", eval_payload)
    return eval_payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["mediaeval2016_multimedia", "crisismmd_informative_multimodal"], required=True)
    parser.add_argument("--fusion", choices=["concat", "cross_attention"], required=True)
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()
    res = train_multimodal(args.task, args.fusion, epochs=args.epochs)
    print(json.dumps({"test_metrics": res["test_metrics"], "calibration": res["calibration_metrics"], "uncertainty": res["uncertainty_selective_eval"]}, indent=2))
