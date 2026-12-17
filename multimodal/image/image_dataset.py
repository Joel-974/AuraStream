"""
CrisisMMD Damage Image Dataset Loader and Preprocessing for AuraStream.
Uses the official CrisisMMD damage severity labels:
- little_or_no_damage
- mild_damage
- severe_damage
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple

DAMAGE_LABELS = [
    "little_or_no_damage",
    "mild_damage",
    "severe_damage",
]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMAGE_SIZE = 224


def load_damage_records(
    annotation_json: Path,
    image_root: Path,
) -> Tuple[List[Dict], Dict]:
    """
    Load CrisisMMD damage annotation JSON and verify that each image file exists.

    Returns:
        (valid_records, stats)
    """
    ann_path = Path(annotation_json)
    img_root = Path(image_root)

    if not ann_path.exists():
        raise FileNotFoundError(f"Annotation file not found: {ann_path}")

    with open(ann_path, "r", encoding="utf-8") as f:
        raw_records = json.load(f)

    valid_set = set(DAMAGE_LABELS)
    valid_records: List[Dict] = []
    missing_images = 0
    invalid_labels = 0

    for rec in raw_records:
        label = str(rec.get("label") or "").strip()
        rel_path = str(rec.get("image_path") or "").strip()

        if label not in valid_set:
            invalid_labels += 1
            continue

        full_img_path = img_root / rel_path
        if not rel_path or not full_img_path.exists():
            missing_images += 1
            continue

        valid_records.append({
            "image_path": str(full_img_path),
            "label": label,
            "tweet_id": str(rec.get("tweet_id", "")),
        })

    stats = {
        "total_raw": len(raw_records),
        "valid_records": len(valid_records),
        "missing_images": missing_images,
        "invalid_labels": invalid_labels,
    }
    return valid_records, stats


def get_image_transforms(is_train: bool = False):
    """Build torchvision transforms consistent with MobileNetV3-Small."""
    from torchvision import transforms

    if is_train:
        return transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
