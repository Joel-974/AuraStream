"""
ingestion/api/signatures.py — Webhook signature and challenge verification helpers.

Implements standard verification schemes:
  - Meta (Instagram/Facebook/WhatsApp): GET hub.challenge + POST X-Hub-Signature-256 (HMAC-SHA256)
  - Twilio: POST X-Twilio-Signature (HMAC-SHA1 over URL + sorted form params, base64)
  - Generic shared-secret header verification (constant-time compare)
"""
from __future__ import annotations

import base64
import hashlib
import hmac
from typing import Any, Mapping

from fastapi import Request


def verify_meta_signature(
    raw_body: bytes,
    signature_header: str | None,
    app_secret: str,
) -> bool:
    """
    Verify Meta `X-Hub-Signature-256` header (`sha256=<hex>`).
    Returns False if header or secret is missing or invalid.
    """
    if not signature_header or not app_secret:
        return False
    if not signature_header.startswith("sha256="):
        return False
    expected_hex = hmac.new(
        app_secret.encode("utf-8"),
        raw_body,
        hashlib.sha256,
    ).hexdigest()
    expected = f"sha256={expected_hex}"
    return hmac.compare_digest(expected, signature_header.strip())


def verify_meta_challenge(
    mode: str | None,
    verify_token: str | None,
    challenge: str | None,
    expected_token: str,
) -> str | None:
    """
    Verify Meta webhook subscription GET handshake (`hub.mode=subscribe`,
    `hub.verify_token`, `hub.challenge`).
    Returns the `challenge` string if valid, otherwise None.
    """
    if mode != "subscribe" or not expected_token or not verify_token or challenge is None:
        return None
    if hmac.compare_digest(verify_token, expected_token):
        return challenge
    return None


def compute_twilio_signature(
    url: str,
    params: Mapping[str, Any] | None,
    auth_token: str,
) -> str:
    """
    Compute Twilio `X-Twilio-Signature` per official Twilio spec:
      1. Start with the full request URL (scheme + host + path + query string).
      2. For application/x-www-form-urlencoded POST requests, sort params by key
         and append `key + value` for each pair.
      3. HMAC-SHA1 with `auth_token`, then base64-encode.
    """
    data = url
    if params:
        for key in sorted(params.keys()):
            val = params[key]
            if val is not None:
                data += f"{key}{val}"
    digest = hmac.new(
        auth_token.encode("utf-8"),
        data.encode("utf-8"),
        hashlib.sha1,
    ).digest()
    return base64.b64encode(digest).decode("utf-8")


def verify_twilio_signature(
    url: str,
    params: Mapping[str, Any] | None,
    signature_header: str | None,
    auth_token: str,
) -> bool:
    """Verify Twilio `X-Twilio-Signature` header using constant-time compare."""
    if not signature_header or not auth_token:
        return False
    expected = compute_twilio_signature(url, params, auth_token)
    return hmac.compare_digest(expected, signature_header.strip())


def verify_shared_secret(provided_secret: str | None, expected_secret: str) -> bool:
    """Verify a generic shared-secret header using constant-time comparison."""
    if not provided_secret or not expected_secret:
        return False
    return hmac.compare_digest(provided_secret.strip(), expected_secret)


def reconstruct_request_url(request: Request) -> str:
    """
    Reconstruct the external URL of an incoming FastAPI Request,
    respecting `X-Forwarded-Proto` and `X-Forwarded-Host` if behind a proxy.
    """
    proto = request.headers.get("x-forwarded-proto")
    host = request.headers.get("x-forwarded-host")
    if proto and host:
        path_qs = request.url.path
        if request.url.query:
            path_qs = f"{path_qs}?{request.url.query}"
        return f"{proto}://{host}{path_qs}"
    return str(request.url)
