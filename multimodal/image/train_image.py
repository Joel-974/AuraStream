"""
MobileNetV3-Small Transfer Learning Script for CrisisMMD Damage Classification.
Designed to run on Google Colab (GPU) with automatic CPU fallback.
"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

from classification.config import MODELS_DIR, RANDOM_SEED
from multimodal.image.image_dataset import (
    DAMAGE_LABELS,
    get_image_transforms,
    load_damage_records,
)


def build_mobilenet_v3_small(num_classes: int = len(DAMAGE_LABELS), pretrained: bool = True):
    """Construct MobileNetV3-Small with a custom classification head."""
    import torch.nn as nn
    from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

    weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = mobilenet_v3_small(weights=weights)
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, num_classes)
    return model


def train_and_evaluate(
    data_root: Path,
    output_path: Path = MODELS_DIR / "image_mobilenetv3_damage.pt",
    epochs: int = 5,
    batch_size: int = 32,
    lr: float = 1e-4,
) -> Dict:
    """Train MobileNetV3-Small on CrisisMMD damage splits and evaluate on held-out test."""
    import torch
    import torch.nn as nn
    from PIL import Image
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
    from torch.utils.data import DataLoader, Dataset

    torch.manual_seed(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training device: {device}")

    class CrisisImageDataset(Dataset):
        def __init__(self, records: List[Dict], label2id: Dict[str, int], transform):
            self.records = records
            self.label2id = label2id
            self.transform = transform

        def __len__(self):
            return len(self.records)

        def __getitem__(self, idx):
            rec = self.records[idx]
            img = Image.open(rec["image_path"]).convert("RGB")
            return self.transform(img), self.label2id[rec["label"]]

    label2id = {lbl: i for i, lbl in enumerate(DAMAGE_LABELS)}

    train_recs, _ = load_damage_records(data_root / "damage" / "train.json", data_root)
    dev_recs, _ = load_damage_records(data_root / "damage" / "dev.json", data_root)
    test_recs, _ = load_damage_records(data_root / "damage" / "test.json", data_root)

    train_loader = DataLoader(
        CrisisImageDataset(train_recs, label2id, get_image_transforms(is_train=True)),
        batch_size=batch_size,
        shuffle=True,
    )
    dev_loader = DataLoader(
        CrisisImageDataset(dev_recs, label2id, get_image_transforms(is_train=False)),
        batch_size=batch_size,
    )
    test_loader = DataLoader(
        CrisisImageDataset(test_recs, label2id, get_image_transforms(is_train=False)),
        batch_size=batch_size,
    )

    model = build_mobilenet_v3_small(num_classes=len(DAMAGE_LABELS), pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    best_val_f1 = -1.0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        for imgs, targets in train_loader:
            imgs, targets = imgs.to(device), targets.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), targets)
            loss.backward()
            optimizer.step()

        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for imgs, targets in dev_loader:
                logits = model(imgs.to(device))
                val_preds.extend(logits.argmax(dim=-1).cpu().tolist())
                val_targets.extend(targets.tolist())

        val_f1 = f1_score(val_targets, val_preds, average="macro", zero_division=0)
        print(f"Epoch {epoch}/{epochs} - Dev Macro-F1: {val_f1:.4f}")
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save({
                "model_state_dict": model.state_dict(),
                "labels": DAMAGE_LABELS,
                "architecture": "mobilenet_v3_small",
            }, output_path)

    # Evaluate best checkpoint on held-out test set
    ckpt = torch.load(output_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    test_preds, test_targets = [], []
    with torch.no_grad():
        for imgs, targets in test_loader:
            logits = model(imgs.to(device))
            test_preds.extend(logits.argmax(dim=-1).cpu().tolist())
            test_targets.extend(targets.tolist())

    metrics = {
        "architecture": "mobilenet_v3_small",
        "labels": DAMAGE_LABELS,
        "training_time_seconds": round(time.time() - start_time, 2),
        "test_accuracy": round(accuracy_score(test_targets, test_preds), 4),
        "test_macro_f1": round(f1_score(test_targets, test_preds, average="macro", zero_division=0), 4),
        "test_weighted_f1": round(f1_score(test_targets, test_preds, average="weighted", zero_division=0), 4),
        "confusion_matrix": confusion_matrix(test_targets, test_preds).tolist(),
        "classification_report": classification_report(
            test_targets, test_preds, target_names=DAMAGE_LABELS, output_dict=True, zero_division=0
        ),
    }

    meta_path = output_path.with_name(output_path.stem + "_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()
    train_and_evaluate(data_root=args.data_root, epochs=args.epochs, batch_size=args.batch_size)
