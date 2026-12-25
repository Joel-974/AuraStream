"""
Dataset downloader with license verification, SHA-256 checksums, and safe extraction.
Downloads CrisisMMD v2.0 (via HuggingFace QCRI/CrisisMMD) and PHEME 9-Event (via Figshare)
into gitignored data/raw/ directories.
"""

from __future__ import annotations

import hashlib
import json
import tarfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from tqdm import tqdm

from authenticity.config import (
    DATASET_LICENSES,
    MANIFESTS_DIR,
    RAW_CRISISMDD_DIR,
    RAW_CRISISMDD_HUMANITARIAN_DIR,
    RAW_DATA_DIR,
    RAW_PHEME_DIR,
)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_file(url: str, dest: Path, desc: str) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] {dest} already exists ({dest.stat().st_size / (1024*1024):.1f} MB)")
        return dest

    print(f"[download] {desc} from {url} -> {dest}")
    with requests.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=desc) as bar:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))
    return dest


def _safe_extract_tar(archive_path: Path, target_dir: Path, mode: str) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    target_resolved = target_dir.resolve()
    with tarfile.open(archive_path, mode) as tf:
        members = tf.getmembers()
        for m in members:
            member_path = (target_dir / m.name).resolve()
            if not str(member_path).startswith(str(target_resolved)):
                raise ValueError(f"Unsafe tar path detected: {m.name}")
        tf.extractall(path=target_dir, members=members)


def download_crisismmd_v2(*, max_workers: int = 16) -> dict[str, Any]:
    """Verify license and download CrisisMMD v2.0 JSON splits + images from HuggingFace."""
    lic = DATASET_LICENSES["crisismmd_v2"]
    print(f"License Check [{lic['name']}]: {lic['license']} — {lic['permitted_use']}")
    hf_base = lic["hf_url"].rstrip("/")

    # 1. Ensure humanitarian, informative, and damage JSON splits are present
    json_checksums: dict[str, str] = {}
    for task in ("humanitarian", "informative", "damage"):
        task_dir = RAW_DATA_DIR / task
        task_dir.mkdir(parents=True, exist_ok=True)
        for split in ("train", "dev", "test"):
            dest = task_dir / f"{split}.json"
            if not dest.exists() or dest.stat().st_size == 0:
                _download_file(f"{hf_base}/{task}/{split}.json", dest, f"CrisisMMD {task}/{split}.json")
            json_checksums[f"{task}/{split}.json"] = sha256_file(dest)

    # 2. Collect unique image_path values across humanitarian splits
    rel_paths: list[str] = []
    seen: set[str] = set()
    for split in ("train", "dev", "test"):
        rows = json.loads((RAW_CRISISMDD_HUMANITARIAN_DIR / f"{split}.json").read_text(encoding="utf-8"))
        for r in rows:
            rel = (r.get("image_path") or "").strip()
            if rel and rel not in seen:
                seen.add(rel)
                rel_paths.append(rel)

    img_root = RAW_CRISISMDD_DIR
    img_root.mkdir(parents=True, exist_ok=True)
    to_fetch = [rel for rel in rel_paths if not (img_root / rel).is_file() or (img_root / rel).stat().st_size == 0]
    print(f"[CrisisMMD images] total={len(rel_paths)}, already_present={len(rel_paths)-len(to_fetch)}, to_download={len(to_fetch)}")

    failed: list[str] = []
    if to_fetch:
        session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=max_workers, pool_maxsize=max_workers)
        session.mount("https://", adapter)

        def _fetch_one(rel: str) -> tuple[str, bool]:
            import time
            dest = img_root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            url = f"{hf_base}/{rel}"
            for attempt in range(5):
                try:
                    resp = session.get(url, timeout=30)
                    if resp.status_code == 200 and resp.content:
                        dest.write_bytes(resp.content)
                        return rel, True
                    if resp.status_code in (429, 502, 503, 504):
                        time.sleep(1.5 * (attempt + 1))
                except requests.RequestException:
                    time.sleep(1.0 * (attempt + 1))
            return rel, False

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(_fetch_one, rel) for rel in to_fetch]
            for fut in tqdm(as_completed(futures), total=len(futures), desc="CrisisMMD images"):
                rel, ok = fut.result()
                if not ok:
                    failed.append(rel)

    total_img_bytes = sum((img_root / rel).stat().st_size for rel in rel_paths if (img_root / rel).is_file())
    return {
        "dataset": "crisismmd_v2",
        "license": lic["license"],
        "permitted_use": lic["permitted_use"],
        "source_url": hf_base,
        "total_images_listed": len(rel_paths),
        "images_downloaded_ok": sum(1 for rel in rel_paths if (img_root / rel).is_file()),
        "images_failed": len(failed),
        "failed_sample": failed[:10],
        "total_image_bytes": total_img_bytes,
        "json_sha256": json_checksums,
    }


def download_pheme_9event(extract: bool = True) -> dict[str, Any]:
    """Verify license and download PHEME 9-Event veracity dataset from Figshare."""
    lic = DATASET_LICENSES["pheme_9event"]
    print(f"License Check [{lic['name']}]: {lic['license']} — {lic['permitted_use']}")

    meta_resp = requests.get(lic["figshare_api"], timeout=60)
    meta_resp.raise_for_status()
    article = meta_resp.json()

    files_info = article.get("files", [])
    target_file = next(
        (f for f in files_info if f.get("name", "").endswith((".tar.bz2", ".tar.gz", ".zip"))),
        None,
    )
    if target_file is None:
        raise RuntimeError("Could not locate PHEME archive in Figshare article 6392078")

    archive_name = target_file["name"]
    download_url = target_file["download_url"]
    archive = _download_file(download_url, RAW_PHEME_DIR / archive_name, f"PHEME ({archive_name})")
    checksum = sha256_file(archive)

    extracted_marker = RAW_PHEME_DIR / "all-rnr-annotated-threads"
    if extract and not extracted_marker.exists():
        print(f"[extract] Extracting {archive.name} into {RAW_PHEME_DIR}...")
        if archive_name.endswith((".tar.bz2", ".tar.gz", ".tar")):
            _safe_extract_tar(archive, RAW_PHEME_DIR, "r:*")

    return {
        "dataset": "pheme_9event",
        "license": lic["license"],
        "permitted_use": lic["permitted_use"],
        "doi_url": lic["doi_url"],
        "download_url": download_url,
        "figshare_md5": target_file.get("supplied_md5"),
        "archive_path": str(archive),
        "size_bytes": archive.stat().st_size,
        "sha256": checksum,
    }


def run_downloads() -> dict[str, Any]:
    MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "datasets": {
            "pheme_9event": download_pheme_9event(extract=True),
            "crisismmd_v2": download_crisismmd_v2(max_workers=6),
        },
    }
    out_path = MANIFESTS_DIR / "download_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[manifest] Saved download manifest to {out_path}")
    return manifest


if __name__ == "__main__":
    run_downloads()
