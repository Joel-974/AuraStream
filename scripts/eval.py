"""
scripts/eval.py — Cross-Channel Intelligence Evaluation & Model Comparison Suite.

Compares extracted details against ground-truth labels (e.g. `data/labels_template.json`
or `data/sample.json`). Computes:
  - is_report accuracy, precision, recall, F1
  - incident_type accuracy
  - location_text fuzzy match accuracy (overall and non-empty ground-truth locations)
  - per-source breakdown (accuracy & p50/p95 latency)
  - side-by-side model comparison (defaults to comparing `qwen2.5:1.5b` vs `qwen2.5:3b`)

Usage:
  python scripts/eval.py --file data/labels_template.json
  python scripts/eval.py --file data/labels_template.json --model qwen2.5:1.5b
  python scripts/eval.py --file data/labels_template.json --models qwen2.5:1.5b qwen2.5:3b
"""
from __future__ import annotations

import argparse
import asyncio
import difflib
import json
import os
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingestion.worker.extract import extract_details

DEFAULT_COMPARE_MODELS = ("qwen2.5:1.5b", "qwen2.5:3b")


def normalize_location(loc: str | None) -> str:
    """Normalize location text for fuzzy comparison."""
    if not loc:
        return ""
    cleaned = re.sub(r"[^\w\s]", " ", str(loc).lower())
    return " ".join(cleaned.split())


def fuzzy_location_match(pred: str | None, truth: str | None) -> bool:
    """
    Fuzzy match extracted `location_text` against ground-truth `location_text`.
    - Both empty/null -> True.
    - One empty and the other non-empty -> False.
    - Substring containment, token Jaccard >= 0.5, or SequenceMatcher ratio >= 0.72 -> True.
    """
    norm_pred = normalize_location(pred)
    norm_truth = normalize_location(truth)

    if not norm_pred and not norm_truth:
        return True
    if not norm_pred or not norm_truth:
        return False
    if norm_truth in norm_pred or norm_pred in norm_truth:
        return True

    pred_tokens = set(norm_pred.split())
    truth_tokens = set(norm_truth.split())
    union = pred_tokens | truth_tokens
    if union and (len(pred_tokens & truth_tokens) / len(union)) >= 0.5:
        return True

    ratio = difflib.SequenceMatcher(None, norm_truth, norm_pred).ratio()
    return ratio >= 0.72


@dataclass
class SampleEval:
    source: str
    true_is_report: bool
    pred_is_report: bool
    true_incident_type: str
    pred_incident_type: str
    true_location: str | None
    pred_location: str | None
    location_match: bool
    latency_ms: float
    error: str | None = None


def compute_metrics(samples: list[SampleEval], model_name: str) -> dict[str, Any]:
    """Compute overall and per-source evaluation metrics."""
    n = len(samples)
    if n == 0:
        raise ValueError("Cannot compute metrics on empty sample list")

    tp = sum(1 for s in samples if s.true_is_report and s.pred_is_report)
    fp = sum(1 for s in samples if (not s.true_is_report) and s.pred_is_report)
    fn = sum(1 for s in samples if s.true_is_report and (not s.pred_is_report))

    precision = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else 0.0
    recall = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    is_report_correct = sum(1 for s in samples if s.pred_is_report == s.true_is_report)
    incident_correct = sum(1 for s in samples if s.pred_incident_type == s.true_incident_type)
    loc_correct = sum(1 for s in samples if s.location_match)

    non_empty_loc = [s for s in samples if normalize_location(s.true_location)]
    non_empty_loc_correct = sum(1 for s in non_empty_loc if s.location_match)

    lats = [s.latency_ms for s in samples]

    by_source: dict[str, list[SampleEval]] = defaultdict(list)
    for s in samples:
        by_source[s.source].append(s)

    per_source: dict[str, dict[str, Any]] = {}
    for src, grp in sorted(by_source.items()):
        gn = len(grp)
        g_lats = [s.latency_ms for s in grp]
        g_rep_ok = sum(1 for s in grp if s.pred_is_report == s.true_is_report)
        g_type_ok = sum(1 for s in grp if s.pred_incident_type == s.true_incident_type)
        g_loc_ok = sum(1 for s in grp if s.location_match)
        per_source[src] = {
            "n": gn,
            "is_report_acc": round(g_rep_ok / gn * 100.0, 2),
            "incident_type_acc": round(g_type_ok / gn * 100.0, 2),
            "location_fuzzy_acc": round(g_loc_ok / gn * 100.0, 2),
            "p50_ms": round(float(np.percentile(g_lats, 50)), 1),
            "p95_ms": round(float(np.percentile(g_lats, 95)), 1),
        }

    return {
        "model": model_name,
        "n": n,
        "errors": sum(1 for s in samples if s.error),
        "is_report_acc": round(is_report_correct / n * 100.0, 2),
        "is_report_correct": is_report_correct,
        "is_report_precision": round(precision, 2),
        "is_report_recall": round(recall, 2),
        "is_report_f1": round(f1, 2),
        "incident_type_acc": round(incident_correct / n * 100.0, 2),
        "incident_type_correct": incident_correct,
        "location_fuzzy_acc": round(loc_correct / n * 100.0, 2),
        "location_fuzzy_correct": loc_correct,
        "location_non_empty_acc": (
            round(non_empty_loc_correct / len(non_empty_loc) * 100.0, 2)
            if non_empty_loc
            else None
        ),
        "location_non_empty_n": len(non_empty_loc),
        "mean_ms": round(float(np.mean(lats)), 1),
        "p50_ms": round(float(np.percentile(lats, 50)), 1),
        "p95_ms": round(float(np.percentile(lats, 95)), 1),
        "per_source": per_source,
    }


def load_and_validate_records(file_path: Path) -> list[dict[str, Any]]:
    if not file_path.exists():
        raise FileNotFoundError(f"Ground-truth file not found: {file_path}")

    records = json.loads(file_path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError(f"Expected non-empty JSON array in {file_path}")

    unlabeled = []
    for idx, item in enumerate(records):
        is_rep = item.get("is_report")
        lbl = item.get("label", item.get("incident_type", ""))
        if is_rep is None or str(lbl).strip() == "":
            unlabeled.append(item.get("id") or f"index {idx}")

    if unlabeled:
        preview = ", ".join(str(x) for x in unlabeled[:5])
        raise ValueError(
            f"{len(unlabeled)} item(s) in {file_path} still have blank labels ({preview}...). "
            "Fill `is_report`, `incident_type`, and `location_text` using `data/labeling_guide.md` first."
        )
    return records


async def evaluate_model(
    records: list[dict[str, Any]],
    model_name: str,
    *,
    timeout: float = 120.0,
    verbose: bool = True,
) -> dict[str, Any]:
    samples: list[SampleEval] = []
    rows: list[dict[str, Any]] = []
    total = len(records)

    if verbose:
        print("=" * 88)
        print(f"  [AuraStream Eval] Model: {model_name} | Samples: {total}")
        print("=" * 88)

    async with httpx.AsyncClient(timeout=timeout) as client:
        # Warm up model once outside per-message latency numbers
        try:
            await extract_details("Warmup check.", model=model_name, client=client)
        except Exception:
            pass

        for i, item in enumerate(records, 1):
            text = item["text"]
            source = str(item.get("source") or "x")
            true_is_report = bool(item.get("is_report", True))
            true_label = str(item.get("label", item.get("incident_type", "none")))
            true_loc = item.get("location_text")

            t0 = time.perf_counter()
            err_msg: str | None = None
            try:
                extracted, _, _ = await extract_details(text, model=model_name, client=client)
                pred_is_report = extracted.is_report
                pred_label = extracted.incident_type.value
                pred_loc = extracted.location_text
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
                pred_is_report = False
                pred_label = "none"
                pred_loc = None
            latency_ms = (time.perf_counter() - t0) * 1000.0

            loc_ok = fuzzy_location_match(pred_loc, true_loc)
            samples.append(
                SampleEval(
                    source=source,
                    true_is_report=true_is_report,
                    pred_is_report=pred_is_report,
                    true_incident_type=true_label,
                    pred_incident_type=pred_label,
                    true_location=true_loc,
                    pred_location=pred_loc,
                    location_match=loc_ok,
                    latency_ms=latency_ms,
                    error=err_msg,
                )
            )
            rows.append(
                {
                    "index": i,
                    "source": source,
                    "text": text,
                    "gold": {
                        "is_report": true_is_report,
                        "incident_type": true_label,
                        "location_text": true_loc,
                    },
                    "pred": {
                        "is_report": pred_is_report,
                        "incident_type": pred_label,
                        "location_text": pred_loc,
                    },
                    "location_ok": loc_ok,
                    "latency_ms": round(latency_ms, 1),
                }
            )

            if verbose:
                ok_tag = "PASS" if (pred_is_report == true_is_report and pred_label == true_label) else "DIFF"
                if err_msg:
                    ok_tag = "ERR "
                print(
                    f"[{i:02d}/{total:02d}] [{ok_tag}] src={source:9} {latency_ms:6.1f}ms | "
                    f"rep={pred_is_report!s:5}(/{true_is_report!s:5}) | "
                    f"type={pred_label:17}(/{true_label:17}) | loc_ok={loc_ok}"
                )

    metrics = compute_metrics(samples, model_name)
    metrics["rows"] = rows
    if verbose:
        _print_model_summary(metrics)
    return metrics


def _print_model_summary(m: dict[str, Any]) -> None:
    print("\n" + "-" * 88)
    print(f"  Summary — {m['model']} (n={m['n']}, errors={m['errors']})")
    print("-" * 88)
    print(
        f"  is_report      : Acc={m['is_report_acc']:6.2f}% ({m['is_report_correct']}/{m['n']}) | "
        f"Prec={m['is_report_precision']:6.2f}% | Rec={m['is_report_recall']:6.2f}% | F1={m['is_report_f1']:6.2f}%"
    )
    print(
        f"  incident_type  : Acc={m['incident_type_acc']:6.2f}% ({m['incident_type_correct']}/{m['n']})"
    )
    non_empty_note = (
        f" | Non-empty={m['location_non_empty_acc']:.2f}% (n={m['location_non_empty_n']})"
        if m["location_non_empty_acc"] is not None
        else ""
    )
    print(
        f"  location_text  : Fuzzy Acc={m['location_fuzzy_acc']:6.2f}% "
        f"({m['location_fuzzy_correct']}/{m['n']}){non_empty_note}"
    )
    print(
        f"  Latency        : Mean={m['mean_ms']:6.1f}ms | p50={m['p50_ms']:6.1f}ms | p95={m['p95_ms']:6.1f}ms"
    )
    print("\n  Per-Source Breakdown:")
    print(f"  {'Source':10} {'N':>4} {'RepAcc':>8} {'TypeAcc':>8} {'LocAcc':>8} {'p50(ms)':>9} {'p95(ms)':>9}")
    for src, sm in m["per_source"].items():
        print(
            f"  {src:10} {sm['n']:>4} {sm['is_report_acc']:>7.2f}% {sm['incident_type_acc']:>7.2f}% "
            f"{sm['location_fuzzy_acc']:>7.2f}% {sm['p50_ms']:>9.1f} {sm['p95_ms']:>9.1f}"
        )
    print("=" * 88 + "\n")


def print_comparison_table(reports: list[dict[str, Any]]) -> None:
    if len(reports) < 2:
        return
    print("=" * 100)
    print("  Side-by-Side Model Comparison")
    print("=" * 100)
    print(
        f"  {'Model':16} {'RepAcc':>8} {'Prec':>8} {'Rec':>8} {'TypeAcc':>8} "
        f"{'LocFuzzy':>9} {'p50(ms)':>9} {'p95(ms)':>9}"
    )
    for r in reports:
        print(
            f"  {r['model']:16} {r['is_report_acc']:>7.2f}% {r['is_report_precision']:>7.2f}% "
            f"{r['is_report_recall']:>7.2f}% {r['incident_type_acc']:>7.2f}% "
            f"{r['location_fuzzy_acc']:>8.2f}% {r['p50_ms']:>9.1f} {r['p95_ms']:>9.1f}"
        )
    print("=" * 100)


async def evaluate_dataset(
    file_path: Path,
    models: list[str],
    *,
    output_path: Path | None = None,
) -> list[dict[str, Any]]:
    records = load_and_validate_records(file_path)
    reports: list[dict[str, Any]] = []
    for model_name in models:
        rep = await evaluate_model(records, model_name, verbose=True)
        reports.append(rep)

    print_comparison_table(reports)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(reports, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved evaluation report to {output_path}")
    return reports


def main() -> None:
    if sys.platform == "win32":
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Evaluate cross-channel disaster extraction accuracy & latency")
    parser.add_argument("--file", type=str, default="data/sample.json", help="Path to labeled ground-truth JSON")
    parser.add_argument("--model", type=str, default=None, help="Single Ollama model to evaluate")
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="List of Ollama models to compare (defaults to qwen2.5:1.5b and qwen2.5:3b when --model is omitted)",
    )
    parser.add_argument("--output", type=str, default=None, help="Optional JSON path to save full metrics")
    args = parser.parse_args()

    if args.models:
        models = list(args.models)
    elif args.model:
        models = [args.model]
    else:
        models = list(DEFAULT_COMPARE_MODELS)

    try:
        asyncio.run(
            evaluate_dataset(
                Path(args.file),
                models=models,
                output_path=Path(args.output) if args.output else None,
            )
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
