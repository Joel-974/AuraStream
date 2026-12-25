"""
CPU-compatible DistilBERT text baselines for Phase 4:
  - pheme_rumour (2-class: non-rumour vs rumour)
  - pheme_veracity (3-class: true vs false vs unverified, rumour threads only)
  - crisismmd_informative_text (2-class: informative vs not_informative)
"""

from __future__ import annotations

import argparse
import collections
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from authenticity.config import MANIFESTS_DIR, PROCESSED_AUTH_DIR, PROJECT_ROOT, RANDOM_SEED
from authenticity.mediaeval_loader import load_mediaeval2016
from authenticity.metrics import compute_classification_metrics, save_eval_report, set_reproducible_seed

MODELS_AUTH_DIR = PROJECT_ROOT / "models" / "authenticity"

TASK_SPECS: dict[str, dict[str, Any]] = {
    "pheme_rumour": {
        "dataset": "pheme",
        "label_names": ["non-rumour", "rumour"],
    },
    "pheme_veracity": {
        "dataset": "pheme",
        "label_names": ["true", "false", "unverified"],
    },
    "crisismmd_informative_text": {
        "dataset": "crisismmd",
        "label_names": ["not_informative", "informative"],
    },
    "mediaeval2016_text": {
        "dataset": "mediaeval2016",
        "label_names": ["real", "fake"],
    },
}


class _TextDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], tokenizer: Any, max_length: int) -> None:
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": self.labels[idx],
        }


def _extract_task_splits(
    task: str,
    parquet_path: Path,
) -> tuple[dict[str, tuple[list[str], list[int]]], list[str]]:
    spec = TASK_SPECS[task]
    label_names: list[str] = spec["label_names"]
    label2id = {lbl: i for i, lbl in enumerate(label_names)}
    splits: dict[str, tuple[list[str], list[int]]] = {
        "train": ([], []),
        "val": ([], []),
        "test": ([], []),
    }

    if task == "mediaeval2016_text":
        recs, _ = load_mediaeval2016()
        for r in recs:
            splits[r.assigned_split][0].append(r.text_clean)
            splits[r.assigned_split][1].append(label2id[r.label])
        return splits, label_names

    rows = pq.read_table(parquet_path).to_pylist()

    for r in rows:
        if r["source_dataset"] != spec["dataset"]:
            continue
        text = (r.get("text_clean") or "").strip()
        if not text:
            continue

        if task == "pheme_rumour":
            lbl = r.get("rumour_label")
        elif task == "pheme_veracity":
            if r.get("rumour_label") != "rumour":
                continue
            lbl = r.get("veracity_label")
        elif task == "crisismmd_informative_text":
            aux = json.loads(r.get("disaster_aux_json") or "{}")
            lbl = aux.get("informative")
        else:
            raise ValueError(f"Unsupported task: {task}")

        if lbl not in label2id:
            continue
        sp = r["assigned_split"]
        if sp in splits:
            splits[sp][0].append(text)
            splits[sp][1].append(label2id[lbl])

    return splits, label_names


@torch.no_grad()
def _evaluate_model(model: nn.Module, loader: DataLoader, device: str) -> tuple[list[int], list[int]]:
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        preds = torch.argmax(logits, dim=-1).cpu().tolist()
        y_pred.extend(preds)
        y_true.extend(batch["labels"].tolist())
    return y_true, y_pred


def train_text_baseline(
    task: str,
    *,
    parquet_path: Path = PROCESSED_AUTH_DIR / "unified_authenticity.parquet",
    model_name: str = "distilbert-base-uncased",
    epochs: int = 2,
    batch_size: int = 32,
    max_length: int = 96,
    lr: float = 3e-5,
    freeze_layers: int = 4,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    set_reproducible_seed(seed)
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    splits, label_names = _extract_task_splits(task, parquet_path)
    train_texts, train_labels = splits["train"]
    val_texts, val_labels = splits["val"]
    test_texts, test_labels = splits["test"]

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    train_ds = _TextDataset(train_texts, train_labels, tokenizer, max_length)
    val_ds = _TextDataset(val_texts, val_labels, tokenizer, max_length)
    test_ds = _TextDataset(test_texts, test_labels, tokenizer, max_length)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(label_names),
        id2label={i: lbl for i, lbl in enumerate(label_names)},
        label2id={lbl: i for i, lbl in enumerate(label_names)},
    ).to(device)

    # Freeze lower transformer layers for CPU efficiency while adapting top layers + head
    if hasattr(model, "distilbert") and freeze_layers > 0:
        for param in model.distilbert.embeddings.parameters():
            param.requires_grad = False
        for layer in model.distilbert.transformer.layer[:freeze_layers]:
            for param in layer.parameters():
                param.requires_grad = False

    counts = collections.Counter(train_labels)
    total = len(train_labels)
    weights = torch.tensor(
        [total / (len(label_names) * max(1, counts[i])) for i in range(len(label_names))],
        dtype=torch.float32,
        device=device,
    )
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.01,
    )

    out_dir = MODELS_AUTH_DIR / task
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "best_model.pt"

    best_val_f1 = -1.0
    history: list[dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            logits = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            ).logits
            loss = criterion(logits, batch["labels"].to(device))
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())

        vy_true, vy_pred = _evaluate_model(model, val_loader, device)
        val_metrics = compute_classification_metrics(vy_true, vy_pred, label_names)
        history.append({
            "epoch": epoch,
            "train_loss": total_loss / max(1, len(train_loader)),
            "val_macro_f1": val_metrics["macro_f1"],
            "val_accuracy": val_metrics["accuracy"],
        })
        print(
            f"[{task}] epoch {epoch}/{epochs} loss={history[-1]['train_loss']:.4f} "
            f"val_acc={val_metrics['accuracy']:.4f} val_macro_f1={val_metrics['macro_f1']:.4f}"
        )
        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            torch.save(model.state_dict(), ckpt_path)

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    vy_true, vy_pred = _evaluate_model(model, val_loader, device)
    ty_true, ty_pred = _evaluate_model(model, test_loader, device)

    config_payload = {
        "task": task,
        "architecture": model_name,
        "modality": "text",
        "device": device,
        "epochs": epochs,
        "batch_size": batch_size,
        "max_length": max_length,
        "lr": lr,
        "freeze_layers": freeze_layers,
        "class_weights": weights.cpu().tolist(),
        "seed": seed,
        "label_names": label_names,
        "split_sizes": {"train": len(train_labels), "val": len(val_labels), "test": len(test_labels)},
        "train_label_counts": {label_names[k]: v for k, v in counts.items()},
    }
    (out_dir / "training_config.json").write_text(json.dumps(config_payload, indent=2), encoding="utf-8")

    eval_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "duration_seconds": round(time.time() - t0, 2),
        "config": config_payload,
        "history": history,
        "val_metrics": compute_classification_metrics(vy_true, vy_pred, label_names),
        "test_metrics": compute_classification_metrics(ty_true, ty_pred, label_names),
    }
    save_eval_report(MANIFESTS_DIR / f"eval_{task}.json", eval_payload)
    return eval_payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=list(TASK_SPECS.keys()), required=True)
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()
    res = train_text_baseline(args.task, epochs=args.epochs)
    print(json.dumps(res["test_metrics"], indent=2))
