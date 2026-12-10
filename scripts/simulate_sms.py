"""
scripts/simulate_sms.py — Replay simulated SMS messages into POST /webhooks/sms.

Supports both generic JSON (`{from, body, timestamp}`) and Twilio-style
`application/x-www-form-urlencoded` posts (`From`, `Body`, `MessageSid`).

Usage:
  python scripts/simulate_sms.py [--api http://127.0.0.1:8000] [--mode mixed|generic|twilio] [--rate 5]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

if sys.platform == "win32":
    import io

    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingestion.api.signatures import compute_twilio_signature


async def run_sms_simulation(
    file_path: Path,
    api_url: str,
    mode: str = "mixed",
    rate: float = 5.0,
    secret: str | None = None,
    twilio_token: str | None = None,
) -> None:
    if not file_path.is_file():
        print(f"[ERROR] SMS sample file not found: {file_path}", file=sys.stderr)
        sys.exit(1)

    records = json.loads(file_path.read_text(encoding="utf-8"))
    delay = 1.0 / rate if rate > 0 else 0.0
    endpoint = f"{api_url.rstrip('/')}/webhooks/sms"

    print("=" * 80)
    print("  [AuraStream] Simulated SMS Webhook Replay")
    print(f"  Endpoint : {endpoint}")
    print(f"  Dataset  : {file_path} ({len(records)} messages)")
    print(f"  Mode     : {mode}")
    print("=" * 80)

    accepted = 0
    duplicates = 0
    errors = 0
    latencies: list[float] = []

    async with httpx.AsyncClient(timeout=10.0) as client:
        for i, rec in enumerate(records, 1):
            use_twilio = (mode == "twilio") or (mode == "mixed" and i % 2 == 0)
            t0 = time.perf_counter()
            try:
                if use_twilio:
                    form_data = {
                        "MessageSid": rec["message_id"],
                        "From": rec["from"],
                        "To": "+919000000000",
                        "Body": rec["body"],
                        "FromState": "KL",
                        "FromCountry": "IN",
                    }
                    headers = {}
                    if twilio_token:
                        headers["X-Twilio-Signature"] = compute_twilio_signature(
                            endpoint, form_data, twilio_token
                        )
                    resp = await client.post(endpoint, data=form_data, headers=headers)
                else:
                    headers = {}
                    if secret:
                        headers["X-Webhook-Secret"] = secret
                    resp = await client.post(endpoint, json=rec, headers=headers)

                lat_ms = (time.perf_counter() - t0) * 1000
                latencies.append(lat_ms)

                if resp.status_code == 202:
                    data = resp.json()
                    short_id = str(data["report_id"])[:8]
                    if data.get("duplicate"):
                        duplicates += 1
                        tag = "DUP"
                    else:
                        accepted += 1
                        tag = "NEW"
                    fmt = "twilio" if use_twilio else "json"
                    print(f"[{i:02d}/{len(records):02d}] [{tag}|{fmt:6}] #{short_id} {lat_ms:5.1f}ms | {rec['body'][:48]}")
                else:
                    errors += 1
                    print(f"[{i:02d}/{len(records):02d}] [ERR {resp.status_code}] {resp.text}")
            except Exception as exc:
                errors += 1
                print(f"[{i:02d}/{len(records):02d}] [FAIL] {exc}")

            if delay > 0:
                await asyncio.sleep(delay)

    print("-" * 80)
    print(f"Summary: accepted={accepted}, duplicates={duplicates}, errors={errors}")
    if latencies:
        print(f"Avg HTTP latency: {sum(latencies)/len(latencies):.2f} ms")


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate SMS messages against /webhooks/sms")
    parser.add_argument("--api", default="http://127.0.0.1:8000", help="Base API URL")
    parser.add_argument("--file", default="data/sms_sample.json", help="Path to SMS sample JSON")
    parser.add_argument("--mode", choices=("mixed", "generic", "twilio"), default="mixed")
    parser.add_argument("--rate", type=float, default=5.0, help="Messages per second")
    parser.add_argument("--secret", default=None, help="Optional X-Webhook-Secret for JSON mode")
    parser.add_argument("--twilio-token", default=None, help="Optional TWILIO_AUTH_TOKEN for Twilio signature")
    args = parser.parse_args()

    asyncio.run(
        run_sms_simulation(
            file_path=Path(args.file),
            api_url=args.api,
            mode=args.mode,
            rate=args.rate,
            secret=args.secret,
            twilio_token=args.twilio_token,
        )
    )


if __name__ == "__main__":
    main()
