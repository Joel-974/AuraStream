"""
CPU-compatible ResNet50 image baselines for Phase 4 (tasks with valid image supervision only):
  - crisismmd_informative_image (2-class: not_informative vs informative)
  - crisismmd_damage_image (3-class: little_or_no_damage vs mild_damage vs severe_damage)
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
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from authenticity.config import MANIFESTS_DIR, PROCESSED_AUTH_DIR, PROJECT_ROOT, RANDOM_SEED
from authenticity.mediaeval_loader import load_mediaeval2016
from authenticity.metrics import compute_classification_metrics, save_eval_report, set_reproducible_seed

MODELS_AUTH_DIR = PROJECT_ROOT / "models" / "authenticity"

IMAGE_TASK_SPECS: dict[str, dict[str, Any]] = {
    "crisismmd_informative_image": {
        "aux_key": "informative",
        "label_names": ["not_informative", "informative"],
    },
    "crisismmd_damage_image": {
        "aux_key": "damage",
        "label_names": ["little_or_no_damage", "mild_damage", "severe_damage"],
    },
    "mediaeval2016_image": {
        "aux_key": "mediaeval2016",
        "label_names": ["real", "fake"],
    },
}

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


class _ImageDataset(Dataset):
    def __init__(self, paths: list[str], labels: list[int], transform: Any) -> None:
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        with Image.open(self.paths[idx]) as img:
            tensor = self.transform(img.convert("RGB"))
        return tensor, self.labels[idx]


def _extract_image_splits(
    task: str,
    parquet_path: Path,
) -> tuple[dict[str, tuple[list[str], list[int]]], list[str]]:
    spec = IMAGE_TASK_SPECS[task]
    aux_key = spec["aux_key"]
    label_names: list[str] = spec["label_names"]
    label2id = {lbl: i for i, lbl in enumerate(label_names)}
    splits: dict[str, tuple[list[str], list[int]]] = {
        "train": ([], []),
        "val": ([], []),
        "test": ([], []),
    }

    if task == "mediaeval2016_image":
        recs, _ = load_mediaeval2016()
        for r in recs:
            splits[r.assigned_split][0].append(r.image_path)
            splits[r.assigned_split][1].append(label2id[r.label])
        return splits, label_names

    rows = pq.read_table(parquet_path).to_pylist()
    for r in rows:
        if r["source_dataset"] != "crisismmd" or not r.get("image_exists"):
            continue
        img_path = r.get("image_path")
        if not img_path or not Path(img_path).is_file():
            continue
        aux = json.loads(r.get("disaster_aux_json") or "{}")
        lbl = aux.get(aux_key)
        if lbl not in label2id:
            continue
        sp = r["assigned_split"]
        if sp in splits:
            splits[sp][0].append(img_path)
            splits[sp][1].append(label2id[lbl])

    return splits, label_names


@torch.no_grad()
def _evaluate_image_model(model: nn.Module, loader: DataLoader, device: str) -> tuple[list[int], list[int]]:
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    for imgs, labels in loader:
        logits = model(imgs.to(device))
        preds = torch.argmax(logits, dim=-1).cpu().tolist()
        y_pred.extend(preds)
        y_true.extend(labels.tolist())
    return y_true, y_pred


def train_image_baseline(
    task: str,
    *,
    parquet_path: Path = PROCESSED_AUTH_DIR / "unified_authenticity.parquet",
    epochs: int = 2,
    batch_size: int = 32,
    lr: float = 1e-4,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    set_reproducible_seed(seed)
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    splits, label_names = _extract_image_splits(task, parquet_path)
    train_paths, train_labels = splits["train"]
    val_paths, val_labels = splits["val"]
    test_paths, test_labels = splits["test"]

    train_ds = _ImageDataset(train_paths, train_labels, _TRAIN_TRANSFORM)
    val_ds = _ImageDataset(val_paths, val_labels, _EVAL_TRANSFORM)
    test_ds = _ImageDataset(test_paths, test_labels, _EVAL_TRANSFORM)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    # Freeze stem through layer3 for CPU tractability; fine-tune layer4 + fc
    for name, param in model.named_parameters():
        if not name.startswith(("layer4.", "fc.")):
            param.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, len(label_names))
    model = model.to(device)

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
        for imgs, labels in train_loader:
            optimizer.zero_grad()
            logits = model(imgs.to(device))
            loss = criterion(logits, labels.to(device))
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())

        vy_true, vy_pred = _evaluate_image_model(model, val_loader, device)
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
    vy_true, vy_pred = _evaluate_image_model(model, val_loader, device)
    ty_true, ty_pred = _evaluate_image_model(model, test_loader, device)

    config_payload = {
        "task": task,
        "architecture": "resnet50 (IMAGENET1K_V2, layer4+fc fine-tuned)",
        "modality": "image",
        "device": device,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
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
    parser.add_argument("--task", choices=list(IMAGE_TASK_SPECS.keys()), required=True)
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()
    res = train_image_baseline(args.task, epochs=args.epochs)
    print(json.dumps(res["test_metrics"], indent=2))
