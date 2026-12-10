"""
scripts/monitor.py — Live console monitor for incoming disaster reports.

Polls the database every 1 second and prints new reports as they arrive in real-time.
"""
from __future__ import annotations

import asyncio
import os
import sys
from datetime import datetime, timezone

from dotenv import load_dotenv

load_dotenv()

# Ensure asyncpg URL
db_url = os.environ.get("DATABASE_URL", "postgresql+asyncpg://aura:aura_secret@localhost:5432/aurastream")
os.environ["DATABASE_URL"] = db_url

from sqlalchemy import select, text
from ingestion.db import get_session
from ingestion.models import RawReport


async def watch_reports():
    print("=" * 80)
    print("  🌊 AuraStream Live Monitor — Watching incoming disaster reports")
    print("  Press Ctrl+C to stop")
    print("=" * 80)

    seen_ids = set()

    # Pre-populate with existing IDs so we only alert on new ones
    async with get_session() as session:
        result = await session.execute(select(RawReport.id))
        for row in result.scalars():
            seen_ids.add(row)

    print(f"[*] Connected to database. Currently tracking {len(seen_ids)} existing reports.")
    print("[*] Waiting for new messages from Telegram...\n")

    while True:
        try:
            async with get_session() as session:
                result = await session.execute(
                    select(RawReport)
                    .where(RawReport.id.not_in(seen_ids))
                    .order_by(RawReport.received_at.asc())
                )
                new_reports = result.scalars().all()

                for report in new_reports:
                    seen_ids.add(report.id)
                    time_str = report.received_at.strftime("%H:%M:%S")
                    short_id = str(report.id)[:8]
                    
                    print(f"[{time_str}] 🚨 NEW REPORT #{short_id} | Modality: {report.modality.upper()} | Source: {report.source}")
                    if report.text:
                        print(f"          Message: \"{report.text}\"")
                    if report.lat is not None and report.lon is not None:
                        print(f"          Location: Lat {report.lat:.4f}, Lon {report.lon:.4f}")
                    print(f"          User Hash: {report.user_hash[:16]}... | Status: {report.status}")
                    print("-" * 80)

            await asyncio.sleep(1.0)
        except asyncio.CancelledError:
            break
        except Exception as exc:
            print(f"[!] Error: {exc}", file=sys.stderr)
            await asyncio.sleep(2.0)


if __name__ == "__main__":
    try:
        asyncio.run(watch_reports())
    except KeyboardInterrupt:
        print("\n[*] Monitor stopped.")
