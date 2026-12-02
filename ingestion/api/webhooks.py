"""
ingestion/api/webhooks.py — Pluggable `/webhooks/{source}` FastAPI router.

Supports push-based channels (SMS, Call callbacks, Instagram, custom webhooks)
with signature verification, rate limiting, idempotent raw_reports persistence,
and atomic outbox publishing.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import logging
import os
import uuid
from dataclasses import dataclass
from email.parser import BytesParser
from email.policy import default as email_default_policy
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal, Optional
from urllib.parse import parse_qsl

from fastapi import APIRouter, HTTPException, Query, Request, status
from fastapi.responses import JSONResponse, PlainTextResponse

from ingestion.adapters.base import ChannelAdapter
from ingestion.adapters.call import CallAdapter
from ingestion.adapters.instagram import InstagramAdapter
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
from ingestion.media import MediaDownloadError, MediaTooLargeError, download_media
from shared.schemas import Modality, RawReport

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


def _parse_multipart_bytes(content_type: str, raw_body: bytes) -> dict[str, Any]:
    """
    Parse multipart/form-data using Python's stdlib MIME parser so file uploads
    work even when optional `python-multipart` is not installed.
    """
    header_bytes = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
    msg = BytesParser(policy=email_default_policy).parsebytes(header_bytes + raw_body)
    if not msg.is_multipart():
        raise ValueError("Body is not valid multipart/form-data")

    parsed: dict[str, Any] = {}
    for part in msg.iter_parts():
        field_name = part.get_param("name", header="content-disposition")
        if not field_name:
            continue
        filename = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        if filename is not None:
            parsed["_upload"] = {
                "field": field_name,
                "filename": filename,
                "content_type": part.get_content_type(),
                "bytes": payload,
            }
        else:
            charset = part.get_content_charset() or "utf-8"
            parsed[field_name] = payload.decode(charset, errors="replace")
    return parsed


async def _parse_request_payload(request: Request, raw_body: bytes) -> dict[str, Any]:
    """Parse JSON, form-urlencoded, multipart, or raw audio binary body into a dict."""
    content_type = (request.headers.get("content-type") or "").lower()
    if "application/x-www-form-urlencoded" in content_type:
        pairs = parse_qsl(raw_body.decode("utf-8"), keep_blank_values=True)
        return dict(pairs)
    if "multipart/form-data" in content_type:
        try:
            return _parse_multipart_bytes(request.headers.get("content-type") or "", raw_body)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid multipart payload: {exc}",
            ) from exc
    if content_type.startswith("audio/") or content_type == "application/octet-stream":
        return {
            "_upload": {
                "field": "audio",
                "filename": request.headers.get("x-filename") or "call_upload.wav",
                "content_type": content_type.split(";")[0].strip(),
                "bytes": raw_body,
            },
            "caller": request.headers.get("x-caller") or request.query_params.get("caller") or "unknown",
            "call_id": request.headers.get("x-call-id") or request.query_params.get("call_id"),
            "duration": request.headers.get("x-duration") or request.query_params.get("duration"),
        }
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
    if not secret and spec.scheme == "meta":
        secret = _get_secret("META_APP_SECRET")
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

_call_adapter = CallAdapter()
_instagram_adapter = InstagramAdapter()


def _media_audio_dir() -> Path:
    path = Path(os.environ.get("MEDIA_AUDIO_DIR", "media/audio"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def _media_images_dir() -> Path:
    path = Path(os.environ.get("MEDIA_IMAGES_DIR", "media/images"))
    path.mkdir(parents=True, exist_ok=True)
    return path


async def _handle_instagram_webhook(
    request: Request,
    raw_body: bytes,
    parsed_payload: dict[str, Any],
) -> list[RawReport]:
    """
    Handle `/webhooks/instagram`:
      - Parse Meta `entry[].messaging[]` events via `InstagramAdapter`.
      - Automatically ignores echoes (`is_echo=True`) and read/delivery receipts.
      - Downloads image/audio attachments via shared `download_media` when enabled.
    """
    reports = _instagram_adapter.parse_webhook_events(parsed_payload)
    if not reports:
        return []

    should_download = os.environ.get("INSTAGRAM_DOWNLOAD_MEDIA", "true").strip().lower() in (
        "1", "true", "yes", "on"
    )
    max_bytes = int(os.environ.get("INSTAGRAM_MAX_MEDIA_BYTES", str(20 * 1024 * 1024)))

    for rep in reports:
        if (
            should_download
            and rep.media_path
            and rep.media_path.startswith(("http://", "https://"))
            and rep.modality in (Modality.image, Modality.audio)
        ):
            dest_dir = _media_audio_dir() if rep.modality == Modality.audio else _media_images_dir()
            try:
                local_path = await download_media(
                    rep.media_path,
                    dest_dir,
                    max_bytes=max_bytes,
                )
                rep.media_path = str(local_path)
            except MediaTooLargeError as exc:
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail=str(exc),
                ) from exc
            except MediaDownloadError as exc:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail=str(exc),
                ) from exc

    return reports


async def _handle_call_webhook(
    request: Request,
    raw_body: bytes,
    parsed_payload: dict[str, Any],
) -> RawReport:
    """
    Handle `/webhooks/call` for both:
      1. Direct audio upload (multipart/form-data or raw audio/*)
      2. Provider callback (`recording_url` / `RecordingUrl`, `caller`, `duration`)
    """
    max_bytes = int(os.environ.get("CALL_MAX_AUDIO_BYTES", str(20 * 1024 * 1024)))
    audio_dir = _media_audio_dir()
    upload = parsed_payload.pop("_upload", None)

    if upload is not None:
        audio_bytes: bytes = upload["bytes"]
        if not audio_bytes:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded audio file is empty.")
        if len(audio_bytes) > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"Audio upload exceeds max size of {max_bytes} bytes.",
            )
        orig_name = Path(upload.get("filename") or "call_upload.wav").name
        ext = Path(orig_name).suffix or ".wav"
        digest = hashlib.sha256(audio_bytes).hexdigest()[:16]
        saved_path = audio_dir / f"call_{digest}_{uuid.uuid4().hex[:8]}{ext}"
        saved_path.write_bytes(audio_bytes)

        clean_payload = dict(parsed_payload)
        clean_payload.setdefault("call_id", f"call_up_{digest}")
        clean_payload["filename"] = orig_name
        clean_payload["media_path"] = str(saved_path)
        clean_payload["upload_mode"] = "direct_upload"
        return _call_adapter.to_raw_report(clean_payload)

    recording_url = parsed_payload.get("recording_url") or parsed_payload.get("RecordingUrl")
    if not recording_url and not parsed_payload.get("media_path"):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Call webhook requires either an uploaded audio file or 'recording_url'.",
        )

    clean_payload = dict(parsed_payload)
    if recording_url and not clean_payload.get("media_path"):
        sid = os.environ.get("TWILIO_ACCOUNT_SID", "").strip()
        tok = os.environ.get("TWILIO_AUTH_TOKEN", "").strip()
        auth = (sid, tok) if (sid and tok and "twilio.com" in str(recording_url).lower()) else None
        try:
            downloaded = await download_media(
                str(recording_url),
                audio_dir,
                auth=auth,
                max_bytes=max_bytes,
            )
        except MediaTooLargeError as exc:
            raise HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail=str(exc)) from exc
        except MediaDownloadError as exc:
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
        clean_payload["media_path"] = str(downloaded)

    return _call_adapter.to_raw_report(clean_payload)


register_webhook(
    WebhookSpec(
        source="sms",
        scheme="twilio_or_shared_secret",
        secret_env="SMS_WEBHOOK_SECRET",
        allow_unsigned_when_unconfigured=True,
        adapter=SmsAdapter(),
    )
)

register_webhook(
    WebhookSpec(
        source="call",
        scheme="twilio_or_shared_secret",
        secret_env="CALL_WEBHOOK_SECRET",
        allow_unsigned_when_unconfigured=True,
        adapter=_call_adapter,
        handler=_handle_call_webhook,
    )
)

register_webhook(
    WebhookSpec(
        source="instagram",
        scheme="meta",
        secret_env="INSTAGRAM_APP_SECRET",
        verify_token_env="INSTAGRAM_VERIFY_TOKEN",
        allow_unsigned_when_unconfigured=True,
        adapter=_instagram_adapter,
        handler=_handle_instagram_webhook,
    )
)
