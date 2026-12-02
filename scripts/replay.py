"""
scripts/replay.py — Disaster Intelligence Traffic Replayer.

Reads CrisisMMD-style disaster posts from data/sample.json, converts them
via ReplayXAdapter (source="x"), and streams them to the Ingest API (POST /v1/reports)
at a configurable rate.

Usage:
  python scripts/replay.py [--rate 2] [--api http://localhost:8000] [--file data/sample.json]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path

# Ensure Windows cp1252 consoles don't crash on emojis
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import httpx

# Ensure local imports work
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingestion.adapters.replay_x import ReplayXAdapter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("aurastream.replay")

adapter = ReplayXAdapter()


async def run_replay(
    file_path: Path,
    api_url: str,
    rate: float,
    repeat: int = 1,
) -> None:
    if not file_path.exists():
        logger.error(f"Sample data file not found: {file_path}")
        sys.exit(1)

    with open(file_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    delay = 1.0 / rate if rate > 0 else 0.0
    total_records = len(records) * repeat

    print("=" * 80)
    print(f"  [AuraStream] Disaster Replay Simulator")
    print(f"  Target API   : {api_url}/v1/reports")
    print(f"  Data Source  : {file_path} ({len(records)} records, repeat={repeat})")
    print(f"  Target Rate  : {rate:.1f} reports/sec (interval: {delay * 1000:.0f}ms)")
    print(f"  Channel      : X (Twitter) via ReplayXAdapter (source='x')")
    print("=" * 80 + "\n")

    latencies: list[float] = []
    accepted = 0
    duplicates = 0
    errors = 0

    async with httpx.AsyncClient(timeout=10.0) as client:
        start_time = time.perf_counter()

        for round_idx in range(repeat):
            for i, rec in enumerate(records, 1):
                raw_report = adapter.to_raw_report(rec)
                payload = raw_report.model_dump(mode="json")

                req_start = time.perf_counter()
                try:
                    resp = await client.post(f"{api_url}/v1/reports", json=payload)
                    req_latency = (time.perf_counter() - req_start) * 1000
                    latencies.append(req_latency)

                    if resp.status_code == 202:
                        data = resp.json()
                        short_id = str(data["report_id"])[:8]
                        is_dup = data.get("duplicate", False)
                        if is_dup:
                            duplicates += 1
                            tag = "[DUPLICATE]"
                        else:
                            accepted += 1
                            tag = "[ACCEPTED] "
                        print(
                            f"[{round_idx+1}/{repeat} #{i:02d}] {tag} "
                            f"ID: #{short_id} | Latency: {req_latency:5.1f}ms | "
                            f"Snippet: \"{raw_report.text[:45]}...\""
                        )
                    else:
                        errors += 1
                        print(f"[ERROR] HTTP {resp.status_code}: {resp.text}")

                except Exception as exc:
                    errors += 1
                    print(f"[FAIL] Request error: {exc}")

                if delay > 0:
                    await asyncio.sleep(delay)

        total_elapsed = time.perf_counter() - start_time

    # Summary report
    print("\n" + "=" * 80)
    print("  [Summary] Replay Simulation Results")
    print("=" * 80)
    print(f"  Total Sent        : {total_records}")
    print(f"  Accepted (New)    : {accepted}")
    print(f"  Duplicates        : {duplicates}")
    print(f"  Errors            : {errors}")
    print(f"  Total Duration    : {total_elapsed:.2f}s")
    if latencies:
        avg_lat = sum(latencies) / len(latencies)
        print(f"  Throughput        : {len(latencies) / total_elapsed:.1f} req/sec")
        print(f"  Avg Ingest Latency: {avg_lat:.2f} ms")
        print(f"  Min Ingest Latency: {min(latencies):.2f} ms")
        print(f"  Max Ingest Latency: {max(latencies):.2f} ms")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description="AuraStream Disaster Replay Simulator")
    parser.add_argument("--rate", type=float, default=2.0, help="Reports per second (default: 2.0)")
    parser.add_argument("--api", type=str, default="http://127.0.0.1:8000", help="API base URL")
    parser.add_argument("--file", type=str, default="data/sample.json", help="Path to sample JSON")
    parser.add_argument("--repeat", type=int, default=1, help="Number of times to loop through the dataset")
    args = parser.parse_args()

    asyncio.run(
        run_replay(
            file_path=Path(args.file),
            api_url=args.api.rstrip("/"),
            rate=args.rate,
            repeat=args.repeat,
        )
    )


if __name__ == "__main__":
    main()
