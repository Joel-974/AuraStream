"""
scripts/demo_kerala.py — One-click Kerala Disaster Command Demo Runner.

1. Verifies PostgreSQL connectivity.
2. Runs `alembic upgrade head`.
3. Idempotently seeds Kerala emergency resources (`scripts.seed_kerala_resources`).
4. Replays `data/kerala_demo.json` (via POST /v1/reports if the API is running,
   or directly via ReplayXAdapter + PostgresEventBus if offline) with a
   configurable delay so live clustering & OSRM routes stream onto /dashboard.

Usage:
  python -m scripts.demo_kerala [--delay 2.0] [--api http://127.0.0.1:8000]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import httpx
from dotenv import load_dotenv
from sqlalchemy import select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")
sys.path.insert(0, str(ROOT_DIR))

os.environ.setdefault(
    "DATABASE_URL",
    "postgresql+asyncpg://aura:aura_secret@localhost:5432/aurastream",
)

from ingestion.adapters.replay_x import ReplayXAdapter
from ingestion.bus import event_bus
from ingestion.db import close_engine, get_session
from ingestion.models import RawReport as RawReportModel
from scripts.seed_kerala_resources import seed_kerala_resources


async def verify_db_connectivity() -> None:
    async with get_session() as session:
        await session.execute(text("SELECT 1"))
    print("[demo_kerala] Database connectivity OK.")


def run_alembic_upgrade() -> None:
    print("[demo_kerala] Running alembic upgrade head...")
    subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        cwd=str(ROOT_DIR),
        check=True,
    )
    print("[demo_kerala] Alembic migrations up to date.")


async def is_api_reachable(api_url: str) -> bool:
    try:
        async with httpx.AsyncClient(timeout=2.5) as client:
            resp = await client.get(f"{api_url}/healthz")
            return resp.status_code == 200
    except Exception:
        return False


async def replay_via_api(records: list[dict], api_url: str, delay: float) -> None:
    adapter = ReplayXAdapter()
    async with httpx.AsyncClient(timeout=10.0) as client:
        for idx, rec in enumerate(records, 1):
            raw_report = adapter.to_raw_report(rec)
            resp = await client.post(
                f"{api_url}/v1/reports",
                json=raw_report.model_dump(mode="json"),
            )
            if resp.status_code == 202:
                data = resp.json()
                tag = "DUPLICATE" if data.get("duplicate") else "ACCEPTED"
                print(
                    f"[{idx:02d}/{len(records):02d}] [{tag}] "
                    f"id={str(data['report_id'])[:8]} | {raw_report.text[:60]}"
                )
            else:
                print(
                    f"[{idx:02d}/{len(records):02d}] [HTTP {resp.status_code}] {resp.text}"
                )
            if delay > 0 and idx < len(records):
                await asyncio.sleep(delay)


async def replay_direct_db(records: list[dict], delay: float) -> None:
    adapter = ReplayXAdapter()
    for idx, rec in enumerate(records, 1):
        report = adapter.to_raw_report(rec)
        async with get_session() as session:
            stmt = (
                pg_insert(RawReportModel)
                .values(
                    id=report.id,
                    source=report.source,
                    source_chat_id=report.source_chat_id,
                    source_msg_id=report.source_msg_id,
                    user_hash=report.user_hash,
                    received_at=report.received_at,
                    modality=report.modality.value,
                    text=report.text,
                    media_path=report.media_path,
                    lat=report.lat,
                    lon=report.lon,
                    lang=report.lang,
                    raw_payload=report.raw_payload,
                    status=report.status.value,
                )
                .on_conflict_do_nothing(
                    index_elements=["source", "source_chat_id", "source_msg_id"]
                )
                .returning(RawReportModel.id)
            )
            inserted_id = (await session.execute(stmt)).scalar_one_or_none()
            if inserted_id is not None:
                await event_bus.publish(
                    topic="reports.raw",
                    payload=report.model_dump(mode="json"),
                    session=session,
                    report_id=inserted_id,
                )
                tag = "INSERTED"
                rep_id = inserted_id
            else:
                existing_id = (
                    await session.execute(
                        select(RawReportModel.id).where(
                            RawReportModel.source == report.source,
                            RawReportModel.source_chat_id == report.source_chat_id,
                            RawReportModel.source_msg_id == report.source_msg_id,
                        )
                    )
                ).scalar_one()
                tag = "DUPLICATE"
                rep_id = existing_id

        print(
            f"[{idx:02d}/{len(records):02d}] [{tag}] "
            f"id={str(rep_id)[:8]} | {report.text[:60]}"
        )
        if delay > 0 and idx < len(records):
            await asyncio.sleep(delay)


async def run_demo(
    *,
    demo_file: Path,
    api_url: str,
    delay: float,
    mode: str,
    skip_migrate: bool,
) -> None:
    if not demo_file.exists():
        raise FileNotFoundError(f"Demo dataset not found: {demo_file}")

    records = json.loads(demo_file.read_text(encoding="utf-8"))

    try:
        await verify_db_connectivity()
        if not skip_migrate:
            run_alembic_upgrade()

        inserted, total = await seed_kerala_resources()
        print(f"[demo_kerala] Seeded {inserted} new resource(s); total active DB resources: {total}")

        use_api = mode == "api" or (mode == "auto" and await is_api_reachable(api_url))
        if use_api:
            print(f"[demo_kerala] Streaming {len(records)} reports via API ({api_url}/v1/reports)...")
            await replay_via_api(records, api_url=api_url, delay=delay)
        else:
            print(f"[demo_kerala] API unreachable; inserting {len(records)} reports directly via PostgresEventBus...")
            await replay_direct_db(records, delay=delay)

        print(f"[demo_kerala] Demo replay complete. Open {api_url}/dashboard to inspect live incidents & routes.")
    finally:
        await close_engine()


def main() -> None:
    if sys.platform == "win32":
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Run AuraStream Kerala Geospatial Demo")
    parser.add_argument("--delay", type=float, default=2.0, help="Seconds between replayed reports (default: 2.0)")
    parser.add_argument("--api", type=str, default="http://127.0.0.1:8000", help="FastAPI base URL")
    parser.add_argument("--file", type=str, default=str(ROOT_DIR / "data" / "kerala_demo.json"), help="Demo JSON file")
    parser.add_argument("--mode", choices=["auto", "api", "direct"], default="auto", help="Replay mode")
    parser.add_argument("--skip-migrate", action="store_true", help="Skip alembic upgrade head")
    args = parser.parse_args()

    asyncio.run(
        run_demo(
            demo_file=Path(args.file),
            api_url=args.api.rstrip("/"),
            delay=args.delay,
            mode=args.mode,
            skip_migrate=args.skip_migrate,
        )
    )


if __name__ == "__main__":
    main()
