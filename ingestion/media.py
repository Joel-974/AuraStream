"""
ingestion/media.py — Shared async media downloader for channel adapters & webhooks.

Features:
  - Async streaming via httpx
  - Retry with exponential backoff on transient transport/5xx/429 errors
  - Strict max_bytes limit (checks Content-Length and streamed byte count)
  - Optional HTTP headers and auth (Basic/Bearer/custom httpx.Auth)
"""
from __future__ import annotations

import asyncio
import logging
import mimetypes
import os
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

logger = logging.getLogger("aurastream.media")

DEFAULT_MAX_BYTES = 20 * 1024 * 1024  # 20 MB
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


class MediaDownloadError(RuntimeError):
    """Raised when downloading media fails permanently."""


class MediaTooLargeError(MediaDownloadError):
    """Raised when remote media exceeds the configured size limit."""


def _guess_extension(url: str, content_type: str | None) -> str:
    if content_type:
        mime = content_type.split(";")[0].strip().lower()
        overrides = {
            "audio/ogg": ".ogg",
            "audio/mpeg": ".mp3",
            "audio/wav": ".wav",
            "audio/x-wav": ".wav",
            "audio/mp4": ".m4a",
            "image/jpeg": ".jpg",
            "image/png": ".png",
            "image/webp": ".webp",
        }
        if mime in overrides:
            return overrides[mime]
        guessed = mimetypes.guess_extension(mime)
        if guessed:
            return guessed
    path = urlparse(url).path
    _, ext = os.path.splitext(path)
    return ext if ext else ".bin"


async def download_media(
    url: str,
    dest_dir: Path | str,
    *,
    filename: str | None = None,
    headers: dict[str, str] | None = None,
    auth: tuple[str, str] | httpx.Auth | None = None,
    max_bytes: int = DEFAULT_MAX_BYTES,
    max_retries: int = 3,
    backoff_base: float = 0.5,
    timeout: float = 15.0,
    client: httpx.AsyncClient | None = None,
) -> Path:
    """
    Download a media file from `url` into `dest_dir` safely.

    Enforces `max_bytes`, retries transient failures up to `max_retries` times,
    and writes atomically via a `.part` temporary file.
    """
    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive")
    if max_retries < 1:
        raise ValueError("max_retries must be >= 1")

    target_dir = Path(dest_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    owns_client = client is None
    if client is None:
        client = httpx.AsyncClient(timeout=timeout, follow_redirects=True)

    last_exc: Exception | None = None

    try:
        for attempt in range(max_retries):
            tmp_path = target_dir / f".download_{uuid.uuid4().hex}.part"
            try:
                async with client.stream("GET", url, headers=headers, auth=auth) as resp:
                    if resp.status_code in RETRYABLE_STATUS_CODES:
                        raise httpx.HTTPStatusError(
                            f"Retryable HTTP {resp.status_code} for {url}",
                            request=resp.request,
                            response=resp,
                        )
                    resp.raise_for_status()

                    cl_header = resp.headers.get("content-length")
                    if cl_header is not None:
                        try:
                            declared_size = int(cl_header)
                            if declared_size > max_bytes:
                                raise MediaTooLargeError(
                                    f"Content-Length {declared_size} exceeds limit {max_bytes} bytes"
                                )
                        except ValueError:
                            pass

                    total_bytes = 0
                    with open(tmp_path, "wb") as fh:
                        async for chunk in resp.aiter_bytes(chunk_size=65536):
                            if not chunk:
                                continue
                            total_bytes += len(chunk)
                            if total_bytes > max_bytes:
                                raise MediaTooLargeError(
                                    f"Downloaded stream exceeded limit of {max_bytes} bytes"
                                )
                            fh.write(chunk)

                    content_type = resp.headers.get("content-type")
                    final_name = filename or f"{uuid.uuid4().hex}{_guess_extension(url, content_type)}"
                    final_path = target_dir / final_name
                    tmp_path.replace(final_path)
                    logger.info(f"Downloaded media ({total_bytes} bytes) -> {final_path}")
                    return final_path

            except MediaTooLargeError:
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
                raise
            except httpx.HTTPStatusError as exc:
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
                last_exc = exc
                if exc.response.status_code not in RETRYABLE_STATUS_CODES:
                    raise MediaDownloadError(
                        f"HTTP {exc.response.status_code} downloading {url}"
                    ) from exc
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
                last_exc = exc
            except Exception as exc:
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
                raise MediaDownloadError(f"Unexpected error downloading {url}: {exc}") from exc

            if attempt < max_retries - 1:
                delay = backoff_base * (2 ** attempt)
                logger.warning(
                    f"Media download attempt {attempt + 1}/{max_retries} failed ({last_exc}); "
                    f"retrying in {delay:.2f}s..."
                )
                await asyncio.sleep(delay)

        raise MediaDownloadError(
            f"Failed to download {url} after {max_retries} attempts: {last_exc}"
        ) from last_exc
    finally:
        if owns_client:
            await client.aclose()
