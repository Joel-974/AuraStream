"""
End-to-end Phase 3 dataset preparation and validation pipeline.
Loads CrisisMMD v2.0 + PHEME 9-Event, cleans, hashes, splits without leakage,
writes Parquet + manifests + split audit report.
"""

from __future__ import annotations

import collections
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from authenticity.config import MANIFESTS_DIR, PROCESSED_AUTH_DIR
from authenticity.loaders import load_crisismmd, load_pheme
from authenticity.schemas import SplitAuditReport, UnifiedAuthenticityRecord
from authenticity.splitter import audit_splits, split_grouped_records


def _records_to_parquet(records: list[UnifiedAuthenticityRecord], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in records:
        d = r.model_dump()
        d["disaster_aux_json"] = json.dumps(d.pop("disaster_aux"))
        d["original_label_raw_json"] = json.dumps(d.pop("original_label_raw"))
        rows.append(d)
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, out_path)


def _summarize_records(records: list[UnifiedAuthenticityRecord]) -> dict[str, Any]:
    by_ds = collections.Counter(r.source_dataset for r in records)
    veracity_dist = collections.Counter(r.veracity_label for r in records)
    rumour_dist = collections.Counter(r.rumour_label for r in records)
    cons_dist = collections.Counter(r.consistency_label for r in records)
    hum_dist = collections.Counter(r.disaster_aux.get("humanitarian") for r in records if r.source_dataset == "crisismmd")
    inf_dist = collections.Counter(r.disaster_aux.get("informative") for r in records if r.source_dataset == "crisismmd")
    img_ok = sum(1 for r in records if r.source_dataset == "crisismmd" and r.image_exists)
    img_missing = sum(1 for r in records if r.source_dataset == "crisismmd" and not r.image_exists)
    empty_clean_text = sum(1 for r in records if not r.text_clean)

    return {
        "total_records": len(records),
        "by_dataset": dict(by_ds),
        "crisismmd_images_valid": img_ok,
        "crisismmd_images_missing_or_invalid": img_missing,
        "empty_clean_text_count": empty_clean_text,
        "veracity_label_distribution": {str(k): v for k, v in veracity_dist.items()},
        "rumour_label_distribution": {str(k): v for k, v in rumour_dist.items()},
        "consistency_label_distribution": {str(k): v for k, v in cons_dist.items()},
        "crisismmd_informative_distribution": {str(k): v for k, v in inf_dist.items()},
        "crisismmd_humanitarian_distribution": {str(k): v for k, v in hum_dist.items()},
    }


def run_pipeline(
    *,
    output_dir: Path = PROCESSED_AUTH_DIR,
    manifests_dir: Path = MANIFESTS_DIR,
    verify_images: bool = True,
    event_disjoint: bool = True,
) -> tuple[list[UnifiedAuthenticityRecord], SplitAuditReport, dict[str, Any]]:
    crisismmd_records = load_crisismmd(verify_images=verify_images)
    pheme_records = load_pheme()
    all_records = crisismmd_records + pheme_records

    raw_total = len(all_records)
    kept_records = split_grouped_records(all_records, event_disjoint=event_disjoint)
    excluded_cross_event = raw_total - len(kept_records)
    audit = audit_splits(kept_records, require_event_disjoint=event_disjoint)
    if not audit.leakage_free:
        raise RuntimeError(f"Leakage detected in dataset splits: {audit.model_dump()}")

    output_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    parquet_path = output_dir / "unified_authenticity.parquet"
    _records_to_parquet(kept_records, parquet_path)

    summary = _summarize_records(kept_records)
    summary["excluded_cross_event_duplicates"] = excluded_cross_event
    prep_manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "output_parquet": str(parquet_path),
        "summary": summary,
        "split_audit": audit.model_dump(),
    }

    (output_dir / "prep_manifest.json").write_text(json.dumps(prep_manifest, indent=2), encoding="utf-8")
    (manifests_dir / "prep_manifest.json").write_text(json.dumps(prep_manifest, indent=2), encoding="utf-8")
    return kept_records, audit, prep_manifest


if __name__ == "__main__":
    _, audit_rep, manifest = run_pipeline(verify_images=True)
    print(json.dumps(manifest, indent=2))
