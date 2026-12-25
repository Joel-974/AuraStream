"""Leakage-resistant grouping, event-disjoint splitting, and automated split auditing."""

from __future__ import annotations

import collections
import random
from typing import Iterable, Sequence

from authenticity.config import RANDOM_SEED
from authenticity.schemas import SplitAuditReport, UnifiedAuthenticityRecord

DEFAULT_VAL_EVENTS: set[str] = {
    "sydneysiege-all-rnr-threads",
    "california_wildfires",
}

DEFAULT_TEST_EVENTS: set[str] = {
    "ottawashooting-all-rnr-threads",
    "germanwings-crash-all-rnr-threads",
    "mexico_earthquake",
    "srilanka_floods",
}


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


def assign_leakage_safe_groups(records: Sequence[UnifiedAuthenticityRecord]) -> None:
    """
    Group records via connected components on shared:
      - source_post_id (multi-image tweets)
      - text_hash (retweets and normalized-text duplicates)
      - image_phash (exact or perceptually identical images)
    Mutates `group_key` in place.
    """
    n = len(records)
    if n == 0:
        return

    uf = _UnionFind(n)
    seen_post: dict[str, int] = {}
    seen_text: dict[str, int] = {}
    seen_img: dict[str, int] = {}

    for idx, rec in enumerate(records):
        if rec.source_post_id:
            key = f"{rec.source_dataset}:{rec.source_post_id}"
            if key in seen_post:
                uf.union(idx, seen_post[key])
            else:
                seen_post[key] = idx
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

    for idx, rec in enumerate(records):
        rec.group_key = f"grp_{uf.find(idx)}"


def split_grouped_records(
    records: Sequence[UnifiedAuthenticityRecord],
    *,
    val_events: set[str] | None = None,
    test_events: set[str] | None = None,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = RANDOM_SEED,
    event_disjoint: bool = True,
) -> list[UnifiedAuthenticityRecord]:
    """
    Assign `assigned_split` ('train', 'val', 'test') at the `group_key` level.
    When `event_disjoint=True` (default), entire events are held out into `val` and `test`.
    If a duplicate-hash connected component bridges multiple target splits across events,
    only the primary split's rows are retained (cross-event duplicates are excluded) so
    both hash-overlap and event-overlap are strictly zero.
    """
    assign_leakage_safe_groups(records)
    groups: dict[str, list[UnifiedAuthenticityRecord]] = collections.defaultdict(list)
    for rec in records:
        groups[rec.group_key].append(rec)

    if event_disjoint:
        v_events = DEFAULT_VAL_EVENTS if val_events is None else val_events
        t_events = DEFAULT_TEST_EVENTS if test_events is None else test_events

        def _event_split(ev: str) -> str:
            if ev in t_events:
                return "test"
            if ev in v_events:
                return "val"
            return "train"

        kept: list[UnifiedAuthenticityRecord] = []
        for grecs in groups.values():
            target_splits = {_event_split(r.event_id) for r in grecs}
            if len(target_splits) == 1:
                sp = next(iter(target_splits))
                for r in grecs:
                    r.assigned_split = sp  # type: ignore[assignment]
                    kept.append(r)
            else:
                # Keep only the train-split rows of cross-event duplicate groups;
                # drop val/test copies so val/test stay 100% event-disjoint & hash-disjoint.
                for r in grecs:
                    if _event_split(r.event_id) == "train":
                        r.assigned_split = "train"
                        kept.append(r)
        return kept

    rng = random.Random(seed)
    by_dataset: dict[str, list[str]] = collections.defaultdict(list)
    for gkey, grecs in groups.items():
        by_dataset[grecs[0].source_dataset].append(gkey)

    for ds, gkeys in by_dataset.items():
        gkeys.sort()
        rng.shuffle(gkeys)
        total_rows = sum(len(groups[gk]) for gk in gkeys)
        target_test = int(round(total_rows * test_ratio))
        target_val = int(round(total_rows * val_ratio))

        test_count = 0
        val_count = 0
        for gk in gkeys:
            grecs = groups[gk]
            if test_count < target_test:
                split = "test"
                test_count += len(grecs)
            elif val_count < target_val:
                split = "val"
                val_count += len(grecs)
            else:
                split = "train"
            for r in grecs:
                r.assigned_split = split  # type: ignore[assignment]
    return list(records)


def audit_splits(records: Iterable[UnifiedAuthenticityRecord], *, require_event_disjoint: bool = True) -> SplitAuditReport:
    """Verify zero cross-split leakage on post IDs, text hashes, image pHashes, and events."""
    recs = list(records)
    split_counts: dict[str, int] = collections.Counter(r.assigned_split for r in recs)
    ds_split_counts: dict[str, dict[str, int]] = collections.defaultdict(lambda: collections.Counter())

    post_ids: dict[str, set[str]] = collections.defaultdict(set)
    text_hashes: dict[str, set[str]] = collections.defaultdict(set)
    img_phashes: dict[str, set[str]] = collections.defaultdict(set)
    events_by_split: dict[str, set[str]] = collections.defaultdict(set)

    cmmd_veracity_non_null = 0
    cmmd_consistency_non_null = 0
    pheme_non_rumour_veracity_non_null = 0

    for r in recs:
        ds_split_counts[r.source_dataset][r.assigned_split] += 1
        events_by_split[r.assigned_split].add(f"{r.source_dataset}:{r.event_id}")
        if r.source_post_id:
            post_ids[r.assigned_split].add(f"{r.source_dataset}:{r.source_post_id}")
        if r.text_hash:
            text_hashes[r.assigned_split].add(r.text_hash)
        if r.image_phash:
            img_phashes[r.assigned_split].add(r.image_phash)
        if r.source_dataset == "crisismmd":
            if r.veracity_label is not None:
                cmmd_veracity_non_null += 1
            if r.consistency_label is not None:
                cmmd_consistency_non_null += 1
        if r.source_dataset == "pheme" and r.rumour_label == "non-rumour" and r.veracity_label is not None:
            pheme_non_rumour_veracity_non_null += 1

    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    ov_post = {f"{a}-{b}": len(post_ids[a] & post_ids[b]) for a, b in pairs}
    ov_text = {f"{a}-{b}": len(text_hashes[a] & text_hashes[b]) for a, b in pairs}
    ov_img = {f"{a}-{b}": len(img_phashes[a] & img_phashes[b]) for a, b in pairs}
    ov_ev = {f"{a}-{b}": len(events_by_split[a] & events_by_split[b]) for a, b in pairs}

    leakage_free = (
        all(v == 0 for v in ov_post.values())
        and all(v == 0 for v in ov_text.values())
        and all(v == 0 for v in ov_img.values())
        and (not require_event_disjoint or all(v == 0 for v in ov_ev.values()))
        and cmmd_veracity_non_null == 0
        and cmmd_consistency_non_null == 0
        and pheme_non_rumour_veracity_non_null == 0
    )

    return SplitAuditReport(
        total_records=len(recs),
        split_counts=dict(split_counts),
        dataset_split_counts={k: dict(v) for k, v in ds_split_counts.items()},
        overlap_source_post_id=ov_post,
        overlap_text_hash=ov_text,
        overlap_image_phash=ov_img,
        overlap_event_id=ov_ev,
        crisismmd_veracity_labels_non_null=cmmd_veracity_non_null,
        crisismmd_consistency_labels_non_null=cmmd_consistency_non_null,
        pheme_non_rumour_veracity_non_null=pheme_non_rumour_veracity_non_null,
        leakage_free=leakage_free,
    )
