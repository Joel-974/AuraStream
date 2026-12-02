"""
ingestion/api/webhooks.py — Pluggable `/webhooks/{source}` FastAPI router.

Supports push-based channels (SMS, Call callbacks, Instagram, custom webhooks)
with signature verification, rate limiting, idempotent raw_reports persistence,
and atomic outbox publishing.
"""
from __future__ import annotations

import inspect
import json
import logging
import os
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Literal, Optional
from urllib.parse import parse_qsl

from fastapi import APIRouter, HTTPException, Query, Request, status
from fastapi.responses import JSONResponse, PlainTextResponse

from ingestion.adapters.base import ChannelAdapter
from ingestion.adapters.sms import SmsAdapter
from ingestion.api.rate_limiter import check_rate_limit
from ingestion.api.routes import ReportResponse, persist_raw_report
from ingestion.api.signatures import (
    reconstruct_request_url,
    verify_meta_challenge,
    verify_meta_signature,
    verify_shared_secret,
    verify_twilio_signature,
)
from ingestion.db import get_session
from shared.schemas import RawReport

logger = logging.getLogger("aurastream.api.webhooks")
router = APIRouter(prefix="/webhooks", tags=["webhooks"])

SignatureScheme = Literal["meta", "twilio", "shared_secret", "twilio_or_shared_secret", "none"]

WebhookHandler = Callable[
    [Request, bytes, dict[str, Any]],
    RawReport | list[RawReport] | None | Awaitable[RawReport | list[RawReport] | None],
]


@dataclass
class WebhookSpec:
    """Registration descriptor for a push webhook channel."""

    source: str
    scheme: SignatureScheme = "shared_secret"
    secret_env: Optional[str] = None
    verify_token_env: Optional[str] = None
    secret_header: str = "X-Webhook-Secret"
    allow_unsigned_when_unconfigured: bool = True
    adapter: Optional[ChannelAdapter] = None
    handler: Optional[WebhookHandler] = None


_WEBHOOK_REGISTRY: dict[str, WebhookSpec] = {}


def register_webhook(spec: WebhookSpec) -> None:
    """Register or replace a webhook channel specification."""
    _WEBHOOK_REGISTRY[spec.source.lower()] = spec


def unregister_webhook(source: str) -> None:
    """Remove a registered webhook (primarily for test cleanup)."""
    _WEBHOOK_REGISTRY.pop(source.lower(), None)


def get_webhook(source: str) -> WebhookSpec | None:
    return _WEBHOOK_REGISTRY.get(source.lower())


def _get_secret(env_name: str | None) -> str:
    if not env_name:
        return ""
    return os.environ.get(env_name, "").strip()


async def _parse_request_payload(request: Request, raw_body: bytes) -> dict[str, Any]:
    """Parse JSON, form-urlencoded, or multipart body into a normalized dict."""
    content_type = (request.headers.get("content-type") or "").lower()
    if "application/x-www-form-urlencoded" in content_type:
        pairs = parse_qsl(raw_body.decode("utf-8"), keep_blank_values=True)
        return dict(pairs)
    if "multipart/form-data" in content_type:
        form = await request.form()
        return dict(form)
    if not raw_body.strip():
        return {}
    try:
        parsed = json.loads(raw_body.decode("utf-8"))
        if isinstance(parsed, dict):
            return parsed
        return {"payload": parsed}
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid webhook payload: {exc}",
        ) from exc


def _verify_request_signature(
    spec: WebhookSpec,
    request: Request,
    raw_body: bytes,
    parsed_payload: dict[str, Any],
) -> None:
    """Validate incoming webhook signature according to the channel's scheme."""
    if spec.scheme == "none":
        return

    secret = _get_secret(spec.secret_env)
    if not secret and spec.scheme != "twilio_or_shared_secret":
        if spec.allow_unsigned_when_unconfigured:
            return
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Webhook secret not configured for '{spec.source}'.",
        )

    if spec.scheme == "meta":
        sig = request.headers.get("X-Hub-Signature-256")
        if not verify_meta_signature(raw_body, sig, secret):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Invalid Meta X-Hub-Signature-256 signature.",
            )
    elif spec.scheme == "twilio":
        sig = request.headers.get("X-Twilio-Signature")
        content_type = (request.headers.get("content-type") or "").lower()
        params = parsed_payload if "application/x-www-form-urlencoded" in content_type else None
        url = reconstruct_request_url(request)
        if not verify_twilio_signature(url, params, sig, secret):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Invalid Twilio X-Twilio-Signature signature.",
            )
    elif spec.scheme == "shared_secret":
        provided = request.headers.get(spec.secret_header)
        if not verify_shared_secret(provided, secret):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=f"Invalid or missing {spec.secret_header} header.",
            )
    elif spec.scheme == "twilio_or_shared_secret":
        content_type = (request.headers.get("content-type") or "").lower()
        is_form = "application/x-www-form-urlencoded" in content_type
        if is_form or request.headers.get("X-Twilio-Signature"):
            twilio_token = _get_secret("TWILIO_AUTH_TOKEN")
            if twilio_token:
                sig = request.headers.get("X-Twilio-Signature")
                params = parsed_payload if is_form else None
                url = reconstruct_request_url(request)
                if not verify_twilio_signature(url, params, sig, twilio_token):
                    raise HTTPException(
                        status_code=status.HTTP_403_FORBIDDEN,
                        detail="Invalid Twilio X-Twilio-Signature signature.",
                    )
        else:
            sms_secret = _get_secret(spec.secret_env)
            if sms_secret:
                provided = request.headers.get(spec.secret_header)
                if not verify_shared_secret(provided, sms_secret):
                    raise HTTPException(
                        status_code=status.HTTP_401_UNAUTHORIZED,
                        detail=f"Invalid or missing {spec.secret_header} header.",
                    )


@router.get("/{source}")
async def verify_webhook(
    source: str,
    hub_mode: str | None = Query(default=None, alias="hub.mode"),
    hub_verify_token: str | None = Query(default=None, alias="hub.verify_token"),
    hub_challenge: str | None = Query(default=None, alias="hub.challenge"),
):
    """
    GET verification endpoint (Meta `hub.mode=subscribe` & `hub.challenge` handshake).
    """
    spec = get_webhook(source)
    if spec is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Unknown webhook source: {source}")

    expected_token = _get_secret(spec.verify_token_env) or _get_secret("META_VERIFY_TOKEN")
    challenge = verify_meta_challenge(hub_mode, hub_verify_token, hub_challenge, expected_token)
    if challenge is None:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Webhook verification failed.")
    return PlainTextResponse(content=challenge, status_code=status.HTTP_200_OK)


@router.post("/{source}", status_code=status.HTTP_202_ACCEPTED)
async def receive_webhook(source: str, request: Request):
    """
    Generic push webhook entrypoint for registered channels.
    Fast and dumb: verify signature, adapt to RawReport, rate-limit,
    persist idempotently + publish outbox event, return 202.
    """
    spec = get_webhook(source)
    if spec is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Unknown webhook source: {source}")

    raw_body = await request.body()
    parsed_payload = await _parse_request_payload(request, raw_body)
    _verify_request_signature(spec, request, raw_body, parsed_payload)

    if spec.handler is not None:
        result = spec.handler(request, raw_body, parsed_payload)
        if inspect.isawaitable(result):
            result = await result
    elif spec.adapter is not None:
        result = spec.adapter.to_raw_report(parsed_payload)
    else:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Webhook '{source}' has no adapter or handler configured.",
        )

    if result is None:
        return JSONResponse(status_code=status.HTTP_200_OK, content={"status": "ignored"})

    reports = result if isinstance(result, list) else [result]
    if not reports:
        return JSONResponse(status_code=status.HTTP_200_OK, content={"status": "ignored"})

    responses: list[ReportResponse] = []
    for report in reports:
        check_rate_limit(request, user_hash=report.user_hash)
        async with get_session() as session:
            resp = await persist_raw_report(report, session)
            responses.append(resp)

    if len(responses) == 1:
        return responses[0]
    return {
        "status": "accepted",
        "count": len(responses),
        "reports": [r.model_dump(mode="json") for r in responses],
    }


# ---------------------------------------------------------------------------
# Built-in channel registrations
# ---------------------------------------------------------------------------

register_webhook(
    WebhookSpec(
        source="sms",
        scheme="twilio_or_shared_secret",
        secret_env="SMS_WEBHOOK_SECRET",
        allow_unsigned_when_unconfigured=True,
        adapter=SmsAdapter(),
    )
)
