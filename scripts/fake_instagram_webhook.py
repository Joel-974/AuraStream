"""
scripts/fake_instagram_webhook.py — Send fake Meta-signed Instagram webhooks.

Exercises:
  1. GET  /webhooks/instagram (hub.mode=subscribe & hub.challenge handshake)
  2. POST /webhooks/instagram with X-Hub-Signature-256 (text + image + ignored echo/read)

Uses a temporary local HTTP server to serve `media/images/sample_flood_car.jpg`
so image attachment download works completely offline with no real Meta API calls.

Usage:
  python scripts/fake_instagram_webhook.py [--api http://127.0.0.1:8000]
"""
from __future__ import annotations

import argparse
import asyncio
import functools
import hashlib
import hmac
import json
import os
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx

DEFAULT_APP_SECRET = "demo_meta_app_secret"
DEFAULT_VERIFY_TOKEN = "demo_meta_verify_token"


def sign_meta_payload(raw_body: bytes, app_secret: str) -> str:
    digest = hmac.new(app_secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format, *args):  # pragma: no cover
        return


def _start_local_media_server(media_dir: Path) -> tuple[ThreadingHTTPServer, int]:
    handler = functools.partial(_QuietHandler, directory=str(media_dir))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port


def build_sample_payloads(image_url: str) -> list[tuple[str, dict]]:
    now_ms = int(time.time() * 1000)
    return [
        (
            "text_dm",
            {
                "object": "instagram",
                "entry": [
                    {
                        "id": "17841400000000001",
                        "time": now_ms,
                        "messaging": [
                            {
                                "sender": {"id": "90000000000001"},
                                "recipient": {"id": "17841400000000001"},
                                "timestamp": now_ms,
                                "message": {
                                    "mid": "ig_sim_text_001",
                                    "text": "Severe waterlogging near Ernakulam MG Road metro pillar 612, cars stuck!",
                                },
                            }
                        ],
                    }
                ],
            },
        ),
        (
            "image_dm",
            {
                "object": "instagram",
                "entry": [
                    {
                        "id": "17841400000000001",
                        "time": now_ms + 1000,
                        "messaging": [
                            {
                                "sender": {"id": "90000000000002"},
                                "recipient": {"id": "17841400000000001"},
                                "timestamp": now_ms + 1000,
                                "message": {
                                    "mid": "ig_sim_img_002",
                                    "text": "Flood water rising around parked cars in Kochi",
                                    "attachments": [
                                        {
                                            "type": "image",
                                            "payload": {"url": image_url},
                                        }
                                    ],
                                },
                            }
                        ],
                    }
                ],
            },
        ),
        (
            "echo_ignored",
            {
                "object": "instagram",
                "entry": [
                    {
                        "id": "17841400000000001",
                        "time": now_ms + 2000,
                        "messaging": [
                            {
                                "sender": {"id": "17841400000000001"},
                                "recipient": {"id": "90000000000001"},
                                "timestamp": now_ms + 2000,
                                "message": {
                                    "mid": "ig_sim_echo_003",
                                    "text": "Auto-reply: Stay safe!",
                                    "is_echo": True,
                                },
                            }
                        ],
                    }
                ],
            },
        ),
        (
            "read_receipt_ignored",
            {
                "object": "instagram",
                "entry": [
                    {
                        "id": "17841400000000001",
                        "time": now_ms + 3000,
                        "messaging": [
                            {
                                "sender": {"id": "90000000000001"},
                                "recipient": {"id": "17841400000000001"},
                                "timestamp": now_ms + 3000,
                                "read": {"watermark": now_ms + 1500},
                            }
                        ],
                    }
                ],
            },
        ),
    ]


async def run_fake_instagram(
    api_url: str,
    app_secret: str,
    verify_token: str,
    skip_verify: bool = False,
) -> None:
    endpoint = f"{api_url.rstrip('/')}/webhooks/instagram"
    media_dir = Path(__file__).resolve().parent.parent / "media" / "images"
    server, port = _start_local_media_server(media_dir)
    image_url = f"http://127.0.0.1:{port}/sample_flood_car.jpg"

    print("=" * 80)
    print("  [AuraStream] Fake Signed Instagram Webhook Simulator")
    print(f"  Endpoint : {endpoint}")
    print("=" * 80)

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            if not skip_verify:
                chal = "aurastream_ig_challenge_123"
                v_resp = await client.get(
                    endpoint,
                    params={
                        "hub.mode": "subscribe",
                        "hub.verify_token": verify_token,
                        "hub.challenge": chal,
                    },
                )
                print(f"[GET verify] HTTP {v_resp.status_code} | body={v_resp.text!r}")

            for label, payload in build_sample_payloads(image_url):
                raw_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
                sig = sign_meta_payload(raw_bytes, app_secret)
                resp = await client.post(
                    endpoint,
                    content=raw_bytes,
                    headers={
                        "Content-Type": "application/json",
                        "X-Hub-Signature-256": sig,
                    },
                )
                print(f"[POST {label:20}] HTTP {resp.status_code} | {resp.text}")
    finally:
        server.shutdown()
        server.server_close()


def main() -> None:
    if sys.platform == "win32":
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Send fake signed Instagram webhooks")
    parser.add_argument("--api", default="http://127.0.0.1:8000", help="Base API URL")
    parser.add_argument(
        "--secret",
        default=os.environ.get("INSTAGRAM_APP_SECRET") or os.environ.get("META_APP_SECRET") or DEFAULT_APP_SECRET,
        help="Meta App Secret for X-Hub-Signature-256",
    )
    parser.add_argument(
        "--verify-token",
        default=os.environ.get("INSTAGRAM_VERIFY_TOKEN") or os.environ.get("META_VERIFY_TOKEN") or DEFAULT_VERIFY_TOKEN,
        help="Verify token for GET hub.challenge",
    )
    parser.add_argument("--skip-verify", action="store_true", help="Skip GET hub.challenge step")
    args = parser.parse_args()

    asyncio.run(
        run_fake_instagram(
            api_url=args.api,
            app_secret=args.secret,
            verify_token=args.verify_token,
            skip_verify=args.skip_verify,
        )
    )


if __name__ == "__main__":
    main()
