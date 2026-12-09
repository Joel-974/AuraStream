"""
scripts/demo.py — End-to-end Multi-Channel AuraStream Ingestion Demo.

Runs the full flow across all 5 channels:
  1. Telegram message (via TelegramAdapter -> POST /v1/reports)
  2. X post replay (via XAdapter / data/sample.json -> POST /v1/reports)
  3. SMS message (via /webhooks/sms)
  4. Voice Call audio upload (via /webhooks/call -> data/calls/*.wav)
  5. Instagram signed webhook (via /webhooks/instagram text + image)

Processes the queued outbox events via the Intelligence Worker (or polls an
external running worker) and prints a summary table of all sources with their
extracted fields.

Usage:
  python scripts/demo.py --in-process
  python scripts/demo.py --api http://127.0.0.1:8000 --no-run-worker
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()
os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://aura:aura_secret@localhost:5432/aurastream")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from httpx import ASGITransport, AsyncClient
from sqlalchemy import select

from ingestion.adapters.telegram import TelegramAdapter
from ingestion.adapters.x import XAdapter
from ingestion.api.main import app
from ingestion.api.rate_limiter import rate_limiter
from ingestion.db import get_session
from ingestion.models import ExtractedDetails, OutboxEvent, RawReport as RawReportModel
from ingestion.worker.main import process_event
from scripts.fake_instagram_webhook import (
    DEFAULT_APP_SECRET,
    _start_local_media_server,
    build_sample_payloads,
    sign_meta_payload,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


async def submit_demo_reports(
    client: AsyncClient,
    *,
    run_tag: str,
    api_base: str = "",
) -> list[uuid.UUID]:
    """Ingest 1–2 representative reports from each of the 5 channels."""
    report_ids: list[uuid.UUID] = []

    # 1. Telegram
    tg_adapter = TelegramAdapter()
    tg_update = {
        "update_id": 990001,
        "message": {
            "message_id": f"demo_tg_{run_tag}",
            "from": {"id": 910001, "first_name": "DemoCitizen"},
            "chat": {"id": 910001, "type": "private"},
            "date": int(time.time()),
            "text": "Flash flood water entering ground floor houses near Aluva market, 3 people trapped!",
        },
    }
    tg_report = tg_adapter.to_raw_report(tg_update)
    r_tg = await client.post(f"{api_base}/v1/reports", json=tg_report.model_dump(mode="json"))
    r_tg.raise_for_status()
    report_ids.append(uuid.UUID(r_tg.json()["report_id"]))
    print(f"[1/5 Telegram ] HTTP {r_tg.status_code} -> {r_tg.json()['report_id']}")

    # 2. X (dry-run sample)
    x_samples = json.loads((REPO_ROOT / "data" / "sample.json").read_text(encoding="utf-8"))
    x_item = dict(x_samples[0])
    x_item["tweet_id"] = f"demo_x_{run_tag}"
    x_report = XAdapter().to_raw_report(x_item)
    r_x = await client.post(f"{api_base}/v1/reports", json=x_report.model_dump(mode="json"))
    r_x.raise_for_status()
    report_ids.append(uuid.UUID(r_x.json()["report_id"]))
    print(f"[2/5 X        ] HTTP {r_x.status_code} -> {r_x.json()['report_id']}")

    # 3. SMS
    sms_samples = json.loads((REPO_ROOT / "data" / "sms_sample.json").read_text(encoding="utf-8"))
    sms_item = dict(sms_samples[2])  # Wayanad Manglish landslide sample
    sms_item["message_id"] = f"demo_sms_{run_tag}"
    r_sms = await client.post(f"{api_base}/webhooks/sms", json=sms_item)
    r_sms.raise_for_status()
    report_ids.append(uuid.UUID(r_sms.json()["report_id"]))
    print(f"[3/5 SMS      ] HTTP {r_sms.status_code} -> {r_sms.json()['report_id']}")

    # 4. Call (audio file from data/calls/ or fallback sample_flood_report.wav)
    calls_dir = REPO_ROOT / "data" / "calls"
    wav_candidates = sorted(calls_dir.glob("*.wav")) if calls_dir.exists() else []
    if not wav_candidates:
        fallback = REPO_ROOT / "media" / "audio" / "sample_flood_report.wav"
        if fallback.exists():
            wav_candidates = [fallback]

    if wav_candidates:
        wav_path = wav_candidates[0]
        r_call = await client.post(
            f"{api_base}/webhooks/call",
            data={
                "caller": "+919000000301",
                "call_id": f"demo_call_{run_tag}",
                "duration": "10.3",
            },
            files={"audio": (wav_path.name, wav_path.read_bytes(), "audio/wav")},
        )
        r_call.raise_for_status()
        report_ids.append(uuid.UUID(r_call.json()["report_id"]))
        print(f"[4/5 Call     ] HTTP {r_call.status_code} -> {r_call.json()['report_id']} ({wav_path.name})")
    else:
        print("[4/5 Call     ] SKIPPED (no .wav file in data/calls/)")

    # 5. Instagram (fake signed webhook: text + image + ignored echo)
    media_dir = REPO_ROOT / "media" / "images"
    server, port = _start_local_media_server(media_dir)
    app_secret = os.environ.get("INSTAGRAM_APP_SECRET") or os.environ.get("META_APP_SECRET") or DEFAULT_APP_SECRET
    try:
        image_url = f"http://127.0.0.1:{port}/sample_flood_car.jpg"
        ig_payloads = build_sample_payloads(image_url)
        for label, ig_payload in ig_payloads:
            # Make mids unique per demo run so every demo triggers fresh extraction
            for entry in ig_payload.get("entry", []):
                for msg_ev in entry.get("messaging", []):
                    if "message" in msg_ev and "mid" in msg_ev["message"]:
                        msg_ev["message"]["mid"] = f"{msg_ev['message']['mid']}_{run_tag}"
            raw_bytes = json.dumps(ig_payload, separators=(",", ":")).encode("utf-8")
            sig = sign_meta_payload(raw_bytes, app_secret)
            r_ig = await client.post(
                f"{api_base}/webhooks/instagram",
                content=raw_bytes,
                headers={"Content-Type": "application/json", "X-Hub-Signature-256": sig},
            )
            r_ig.raise_for_status()
            if r_ig.status_code == 202:
                rid = r_ig.json()["report_id"]
                report_ids.append(uuid.UUID(rid))
                print(f"[5/5 Instagram] HTTP {r_ig.status_code} ({label}) -> {rid}")
            else:
                print(f"[5/5 Instagram] HTTP {r_ig.status_code} ({label}) -> {r_ig.json()}")
    finally:
        server.shutdown()
        server.server_close()

    return report_ids


async def process_demo_reports_inline(report_ids: list[uuid.UUID]) -> None:
    """Process outbox events directly for the submitted demo report IDs."""
    for rid in report_ids:
        async with get_session() as session:
            ob = (
                await session.execute(select(OutboxEvent).where(OutboxEvent.report_id == rid))
            ).scalar_one_or_none()
            if ob is None:
                continue
            event = {
                "id": ob.id,
                "report_id": ob.report_id,
                "topic": ob.topic,
                "payload": ob.payload,
                "attempts": ob.attempts,
            }
        await process_event(event)


async def wait_for_extractions(report_ids: list[uuid.UUID], timeout_secs: float = 120.0) -> None:
    """Poll DB until all demo report_ids have extracted_details rows or timeout."""
    deadline = time.monotonic() + timeout_secs
    while time.monotonic() < deadline:
        async with get_session() as session:
            rows = (
                await session.execute(
                    select(ExtractedDetails.report_id).where(ExtractedDetails.report_id.in_(report_ids))
                )
            ).scalars().all()
        if len(set(rows)) >= len(report_ids):
            return
        await asyncio.sleep(1.0)


async def fetch_summary_rows(report_ids: list[uuid.UUID]) -> list[dict[str, Any]]:
    """Fetch joined RawReport + ExtractedDetails rows for display."""
    async with get_session() as session:
        stmt = (
            select(RawReportModel, ExtractedDetails)
            .outerjoin(ExtractedDetails, RawReportModel.id == ExtractedDetails.report_id)
            .where(RawReportModel.id.in_(report_ids))
            .order_by(RawReportModel.received_at.asc())
        )
        rows = (await session.execute(stmt)).all()

    summary: list[dict[str, Any]] = []
    for raw, ext in rows:
        preview = (
            (ext.transcript if ext and ext.transcript else None)
            or raw.text
            or (ext.image_caption if ext and ext.image_caption else None)
            or ""
        )
        summary.append(
            {
                "report_id": str(raw.id)[:8],
                "source": raw.source,
                "modality": raw.modality,
                "is_report": ext.is_report if ext else None,
                "incident_type": ext.incident_type if ext else "pending",
                "location_text": ext.location_text if ext else None,
                "people_affected": ext.people_affected if ext else None,
                "urgency_cues": (ext.urgency_cues or []) if ext else [],
                "preview": preview.replace("\n", " ")[:48],
            }
        )
    return summary


def print_summary_table(rows: list[dict[str, Any]]) -> None:
    print("\n" + "=" * 124)
    print("  AuraStream Multi-Channel Ingestion Demo — Extracted Intelligence Summary")
    print("=" * 124)
    print(
        f"  {'ID':8} {'Source':10} {'Modality':8} {'Rep':5} {'Type':17} "
        f"{'Location':22} {'Ppl':3} {'Preview'}"
    )
    print("-" * 124)
    for r in rows:
        rep_str = "-" if r["is_report"] is None else str(r["is_report"])
        loc_str = (r["location_text"] or "-")[:22]
        ppl_str = "-" if r["people_affected"] is None else str(r["people_affected"])
        print(
            f"  {r['report_id']:8} {r['source']:10} {r['modality']:8} {rep_str:5} "
            f"{str(r['incident_type']):17} {loc_str:22} {ppl_str:3} {r['preview']}"
        )
    print("=" * 124 + "\n")


async def run_demo(
    *,
    in_process: bool = True,
    api_url: str = "http://127.0.0.1:8000",
    run_worker_inline: bool = True,
    wait_secs: float = 120.0,
) -> list[dict[str, Any]]:
    run_tag = uuid.uuid4().hex[:8]
    rate_limiter.reset()

    if in_process:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://demo") as client:
            report_ids = await submit_demo_reports(client, run_tag=run_tag, api_base="")
    else:
        async with AsyncClient(timeout=20.0) as client:
            report_ids = await submit_demo_reports(
                client, run_tag=run_tag, api_base=api_url.rstrip("/")
            )

    if run_worker_inline:
        print("\nRunning intelligence worker extraction on demo reports...")
        await process_demo_reports_inline(report_ids)
    else:
        print(f"\nWaiting up to {wait_secs:.0f}s for external worker...")
        await wait_for_extractions(report_ids, timeout_secs=wait_secs)

    rows = await fetch_summary_rows(report_ids)
    print_summary_table(rows)
    return rows


def main() -> None:
    if sys.platform == "win32":
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Run full multi-channel AuraStream demo")
    parser.add_argument("--api", default="http://127.0.0.1:8000", help="Running API base URL (used with --live-api)")
    parser.add_argument("--in-process", action="store_true", help="Run against in-process ASGI app (default)")
    parser.add_argument("--live-api", action="store_true", help="Send requests to external --api instead of ASGI in-process")
    parser.add_argument("--no-run-worker", action="store_true", help="Wait for external worker instead of running inline")
    parser.add_argument("--wait-secs", type=float, default=120.0, help="Wait timeout when --no-run-worker is set")
    args = parser.parse_args()

    asyncio.run(
        run_demo(
            in_process=not args.live_api,
            api_url=args.api,
            run_worker_inline=not args.no_run_worker,
            wait_secs=args.wait_secs,
        )
    )


if __name__ == "__main__":
    main()
