"""
scripts/eval.py — Evaluation and Benchmarking Suite.

Compares extracted details against ground-truth labels from data/sample.json
(or custom labels.json). Calculates:
  - is_report (disaster detection) accuracy
  - incident_type classification accuracy
  - p50 and p95 end-to-end processing latency
  - Confusion / classification summary

Usage:
  python scripts/eval.py [--file data/sample.json] [--model qwen2.5:1.5b]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

# Ensure Windows cp1252 consoles don't crash on emojis
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import numpy as np
from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingestion.worker.extract import extract_details


async def evaluate_dataset(file_path: Path, model_name: str | None = None) -> None:
    if not file_path.exists():
        print(f"[ERROR] Ground-truth file not found: {file_path}", file=sys.stderr)
        sys.exit(1)

    with open(file_path, "r", encoding="utf-8") as f:
        ground_truth = json.load(f)

    active_model = model_name or os.environ.get("LLM_MODEL", "qwen2.5:1.5b")

    print("=" * 80)
    print("  [AuraStream] Intelligence Evaluation Suite")
    print(f"  Benchmark File   : {file_path} ({len(ground_truth)} samples)")
    print(f"  Extraction Model : {active_model}")
    print("=" * 80 + "\n")

    latencies: list[float] = []
    is_report_correct = 0
    incident_type_correct = 0
    total = len(ground_truth)

    results: list[dict] = []

    for i, item in enumerate(ground_truth, 1):
        text = item["text"]
        true_is_report = item.get("is_report", True)
        true_label = item.get("label", item.get("incident_type", "none"))

        t0 = time.perf_counter()
        extracted, model_used, p_ver = await extract_details(text, model=active_model)
        latency_ms = (time.perf_counter() - t0) * 1000
        latencies.append(latency_ms)

        pred_is_report = extracted.is_report
        pred_label = extracted.incident_type.value

        rep_match = (pred_is_report == true_is_report)
        lbl_match = (pred_label == true_label)

        if rep_match:
            is_report_correct += 1
        if lbl_match:
            incident_type_correct += 1

        status_icon = "[PASS]" if (rep_match and lbl_match) else "[DIFF]"
        print(
            f"[{i:02d}/{total:02d}] {status_icon} Latency: {latency_ms:6.1f}ms | "
            f"Truth: [rep={true_is_report}, type={true_label:14}] | "
            f"Pred: [rep={pred_is_report}, type={pred_label:14}]"
        )
        if not (rep_match and lbl_match):
            print(f"       Text: \"{text[:65]}...\"")

        results.append({
            "text": text,
            "true_is_report": true_is_report,
            "pred_is_report": pred_is_report,
            "true_label": true_label,
            "pred_label": pred_label,
            "latency_ms": latency_ms,
        })

    # Metrics calculation
    is_report_acc = (is_report_correct / total) * 100.0
    incident_acc = (incident_type_correct / total) * 100.0
    p50_lat = float(np.percentile(latencies, 50))
    p95_lat = float(np.percentile(latencies, 95))
    mean_lat = float(np.mean(latencies))

    print("\n" + "=" * 80)
    print("  [Summary] Benchmark Evaluation Results")
    print("=" * 80)
    print(f"  Total Samples Evaluated        : {total}")
    print(f"  Disaster Detection Accuracy    : {is_report_acc:6.2f}% ({is_report_correct}/{total})")
    print(f"  Incident Classification Accuracy: {incident_acc:6.2f}% ({incident_type_correct}/{total})")
    print("-" * 80)
    print(f"  Average Extraction Latency     : {mean_lat:6.1f} ms")
    print(f"  p50 Latency (Median)           : {p50_lat:6.1f} ms")
    print(f"  p95 Latency (95th Percentile)  : {p95_lat:6.1f} ms")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description="Evaluate disaster extraction accuracy & latency")
    parser.add_argument("--file", type=str, default="data/sample.json", help="Path to ground-truth JSON")
    parser.add_argument("--model", type=str, default=None, help="Ollama model override")
    args = parser.parse_args()

    asyncio.run(evaluate_dataset(Path(args.file), model_name=args.model))


if __name__ == "__main__":
    main()
