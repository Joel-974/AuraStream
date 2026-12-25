"""
MediaEval 2016 Verifying Multimedia Use (Apache-2.0) loader and event-disjoint splitter.
Provides genuine human-verified real/fake multimedia-use labels without fabricating
consistency labels from CrisisMMD.
"""

from __future__ import annotations

import collections
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from authenticity.cleaning import clean_disaster_text, compute_normalized_text_hash, repair_mojibake
from authenticity.config import MANIFESTS_DIR, RAW_DATA_DIR
from authenticity.hashing import inspect_image

MEDIAEVAL_DIR = RAW_DATA_DIR / "mediaeval2016"

# Event-disjoint split with balanced real & fake representation in val and test
MEDIAEVAL_VAL_EVENTS: set[str] = {"fuji", "immigrants", "convoy", "rio"}
MEDIAEVAL_TEST_EVENTS: set[str] = {"brussels", "protest", "refugees", "ankara", "pakistan"}


@dataclass
class MediaEvalRecord:
    sample_id: str
    event_id: str
    post_id: str
    image_id: str
    text_raw: str
    text_clean: str
    text_hash: str | None
    image_path: str
    image_phash: str | None
    label: str  # "real" | "fake"
    assigned_split: str  # "train" | "val" | "test"


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def load_mediaeval2016(base_dir: Path = MEDIAEVAL_DIR) -> tuple[list[MediaEvalRecord], dict[str, Any]]:
    """Load MediaEval 2016 testset posts + images and apply event-disjoint + hash-disjoint splits."""
    img_map = {p.stem: p for p in (base_dir / "images").rglob("*") if p.is_file()}
    gt_path = base_dir / "posts_groundtruth.txt"
    lines = gt_path.read_text(encoding="utf-8", errors="replace").splitlines()

    raw_records: list[MediaEvalRecord] = []
    phash_cache: dict[str, str | None] = {}

    for ln in lines[1:]:
        parts = ln.split("\t")
        if len(parts) < 7:
            continue
        post_id = parts[0].strip()
        raw_text = parts[1].strip()
        img_ids = [x.strip() for x in parts[4].split(",") if x.strip()]
        lbl = parts[6].strip().lower()
        if lbl not in ("real", "fake"):
            continue

        matched_iid = next((iid for iid in img_ids if iid in img_map), None)
        if matched_iid is None:
            continue

        img_path = img_map[matched_iid]
        if matched_iid not in phash_cache:
            audit = inspect_image(img_path)
            phash_cache[matched_iid] = audit.phash if (audit.exists and audit.valid) else None
        img_phash = phash_cache[matched_iid]
        if img_phash is None:
            continue

        repaired = repair_mojibake(raw_text)
        cleaned = clean_disaster_text(raw_text)
        if not cleaned:
            continue
        t_hash = compute_normalized_text_hash(raw_text)
        ev = matched_iid.split("_")[0].lower()

        raw_records.append(
            MediaEvalRecord(
                sample_id=f"mediaeval2016:{post_id}",
                event_id=ev,
                post_id=post_id,
                image_id=matched_iid,
                text_raw=repaired,
                text_clean=cleaned,
                text_hash=t_hash,
                image_path=str(img_path),
                image_phash=img_phash,
                label=lbl,
                assigned_split="train",
            )
        )

    # Connected-component grouping by post_id, text_hash, image_phash
    n = len(raw_records)
    uf = _UnionFind(n)
    seen_post: dict[str, int] = {}
    seen_text: dict[str, int] = {}
    seen_img: dict[str, int] = {}
    for idx, rec in enumerate(raw_records):
        if rec.post_id in seen_post:
            uf.union(idx, seen_post[rec.post_id])
        else:
            seen_post[rec.post_id] = idx
        if rec.text_hash:
            if rec.text_hash in seen_text:
                uf.union(idx, seen_text[rec.text_hash])
            else:
                seen_text[rec.text_hash] = idx
        if rec.image_phash:
            if rec.image_phash in seen_img:
                uf.union(idx, seen_img[rec.image_phash])
            else:
                seen_img[rec.image_phash] = idx

    groups: dict[int, list[MediaEvalRecord]] = collections.defaultdict(list)
    for idx, rec in enumerate(raw_records):
        groups[uf.find(idx)].append(rec)

    def _ev_split(ev: str) -> str:
        if ev in MEDIAEVAL_TEST_EVENTS:
            return "test"
        if ev in MEDIAEVAL_VAL_EVENTS:
            return "val"
        return "train"

    kept: list[MediaEvalRecord] = []
    excluded_cross_event = 0
    for grecs in groups.values():
        sp_set = {_ev_split(r.event_id) for r in grecs}
        if len(sp_set) == 1:
            sp = next(iter(sp_set))
            for r in grecs:
                r.assigned_split = sp
                kept.append(r)
        else:
            for r in grecs:
                if _ev_split(r.event_id) == "train":
                    r.assigned_split = "train"
                    kept.append(r)
                else:
                    excluded_cross_event += 1

    # Audit zero leakage
    by_sp_post: dict[str, set[str]] = collections.defaultdict(set)
    by_sp_text: dict[str, set[str]] = collections.defaultdict(set)
    by_sp_img: dict[str, set[str]] = collections.defaultdict(set)
    by_sp_ev: dict[str, set[str]] = collections.defaultdict(set)
    split_lbls: dict[str, dict[str, int]] = collections.defaultdict(lambda: collections.Counter())

    for r in kept:
        by_sp_post[r.assigned_split].add(r.post_id)
        if r.text_hash:
            by_sp_text[r.assigned_split].add(r.text_hash)
        if r.image_phash:
            by_sp_img[r.assigned_split].add(r.image_phash)
        by_sp_ev[r.assigned_split].add(r.event_id)
        split_lbls[r.assigned_split][r.label] += 1

    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "mediaeval2016_verifying_multimedia_use",
        "license": "Apache-2.0",
        "source": "https://github.com/MKLab-ITI/image-verification-corpus",
        "total_matched_raw": len(raw_records),
        "total_kept": len(kept),
        "excluded_cross_event_duplicates": excluded_cross_event,
        "split_label_counts": {k: dict(v) for k, v in split_lbls.items()},
        "overlap_post_id": {f"{a}-{b}": len(by_sp_post[a] & by_sp_post[b]) for a, b in pairs},
        "overlap_text_hash": {f"{a}-{b}": len(by_sp_text[a] & by_sp_text[b]) for a, b in pairs},
        "overlap_image_phash": {f"{a}-{b}": len(by_sp_img[a] & by_sp_img[b]) for a, b in pairs},
        "overlap_event_id": {f"{a}-{b}": len(by_sp_ev[a] & by_sp_ev[b]) for a, b in pairs},
    }
    manifest["leakage_free"] = (
        all(v == 0 for v in manifest["overlap_post_id"].values())
        and all(v == 0 for v in manifest["overlap_text_hash"].values())
        and all(v == 0 for v in manifest["overlap_image_phash"].values())
        and all(v == 0 for v in manifest["overlap_event_id"].values())
    )

    MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)
    (MANIFESTS_DIR / "mediaeval2016_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return kept, manifest
