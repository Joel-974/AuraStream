"""
Train and evaluate DistilBERT (`distilbert-base-uncased`) for AuraStream
humanitarian (8-class) and informative (2-class) text classification.
Reuses `get_dataset_splits` (zero data leakage) and compares against
the saved TF-IDF + Naive Bayes baseline evaluation reports.
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from classification.config import MODELS_DIR, RANDOM_SEED
from classification.dataset import get_dataset_splits


def train_and_evaluate_distilbert(
    task: str = "humanitarian",
    model_name: str = "distilbert-base-uncased",
    epochs: int = 4,
    batch_size: int = 16,
    lr: float = 3e-5,
) -> dict:
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        EarlyStoppingCallback,
        Trainer,
        TrainingArguments,
    )

    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    train_records, dev_records, test_records = get_dataset_splits(task=task)
    labels = sorted(list({r["label"] for r in train_records}))
    label2id = {lbl: i for i, lbl in enumerate(labels)}
    id2label = {i: lbl for i, lbl in enumerate(labels)}

    out_dir = MODELS_DIR / f"distilbert_{task}" / "final_model"
    out_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    class TextDataset(torch.utils.data.Dataset):
        def __init__(self, records):
            self.enc = tokenizer(
                [r["text"] for r in records],
                truncation=True,
                padding=False,
                max_length=128,
            )
            self.labels = [label2id[r["label"]] for r in records]

        def __getitem__(self, idx):
            item = {k: torch.tensor(v[idx]) for k, v in self.enc.items()}
            item["labels"] = torch.tensor(self.labels[idx])
            return item

        def __len__(self):
            return len(self.labels)

    train_ds = TextDataset(train_records)
    dev_ds = TextDataset(dev_records)
    test_ds = TextDataset(test_records)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
    )

    def compute_metrics(eval_pred):
        logits, y_true = eval_pred
        y_pred = np.argmax(logits, axis=-1)
        _, _, macro_f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="macro", zero_division=0
        )
        return {
            "accuracy": accuracy_score(y_true, y_pred),
            "macro_f1": macro_f1,
        }

    args = TrainingArguments(
        output_dir=str(MODELS_DIR / f"distilbert_{task}" / "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        learning_rate=lr,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        seed=RANDOM_SEED,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    t0 = time.time()
    trainer.train()
    train_time = round(time.time() - t0, 2)

    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    t1 = time.time()
    pred_out = trainer.predict(test_ds)
    inf_time = round(time.time() - t1, 2)

    y_true = [r["label"] for r in test_records]
    pred_ids = np.argmax(pred_out.predictions, axis=-1)
    y_pred = [id2label[int(i)] for i in pred_ids]

    acc = accuracy_score(y_true, y_pred)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    per_class = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)

    # Save CSV predictions
    csv_path = reports_dir / f"distilbert_{task}_test_predictions.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["tweet_id", "true_label", "predicted_label"])
        writer.writeheader()
        for rec, yp in zip(test_records, y_pred):
            writer.writerow({"tweet_id": rec.get("tweet_id", ""), "true_label": rec["label"], "predicted_label": yp})

    # Load baseline comparison if present
    baseline_path = MODELS_DIR / f"evaluation_{task}.json"
    baseline_metrics = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.exists() else None

    report = {
        "task": task,
        "model_name": model_name,
        "train_samples": len(train_records),
        "dev_samples": len(dev_records),
        "test_samples": len(test_records),
        "training_time_seconds": train_time,
        "inference_time_seconds": inf_time,
        "accuracy": round(float(acc), 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_precision": round(float(weighted_p), 4),
        "weighted_recall": round(float(weighted_r), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "labels": labels,
        "confusion_matrix": cm,
        "per_class_metrics": per_class,
        "baseline_comparison": {
            "baseline_accuracy": baseline_metrics.get("accuracy") if baseline_metrics else None,
            "baseline_macro_f1": baseline_metrics.get("macro_f1") if baseline_metrics else None,
            "baseline_weighted_f1": baseline_metrics.get("weighted_f1") if baseline_metrics else None,
        },
    }

    json_path = reports_dir / f"distilbert_{task}_evaluation.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["humanitarian", "informative", "both"], default="both")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    tasks = ["humanitarian", "informative"] if args.task == "both" else [args.task]
    for t in tasks:
        res = train_and_evaluate_distilbert(task=t, epochs=args.epochs, batch_size=args.batch_size)
        print(f"[{t}] Accuracy={res['accuracy']} Macro-F1={res['macro_f1']} Weighted-F1={res['weighted_f1']}")
