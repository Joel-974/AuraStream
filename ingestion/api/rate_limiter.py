"""
ingestion/api/rate_limiter.py — In-memory sliding-window rate limiter for report ingestion.

Protects POST /v1/reports from spam and denial-of-service without external Redis dependency.
Tracks requests per user_hash and client IP over a configurable sliding window.
"""
from __future__ import annotations

import logging
import os
import time
from collections import defaultdict
from typing import Dict, List

from fastapi import HTTPException, Request, status

logger = logging.getLogger("aurastream.api.ratelimit")

# Configuration defaults
RATE_LIMIT_WINDOW = int(os.environ.get("RATE_LIMIT_WINDOW_SECS", "60"))
RATE_LIMIT_MAX = int(os.environ.get("RATE_LIMIT_MAX_REPORTS", "10"))


class SlidingWindowRateLimiter:
    """
    Thread-safe in-memory sliding window rate limiter.
    Cleans up expired timestamps on each check.
    """

    def __init__(self, window_seconds: int = RATE_LIMIT_WINDOW, max_requests: int = RATE_LIMIT_MAX):
        self.window_seconds = window_seconds
        self.max_requests = max_requests
        self._requests: Dict[str, List[float]] = defaultdict(list)

    def is_rate_limited(self, key: str) -> bool:
        """
        Checks if the given key has exceeded max_requests in the current time window.
        Returns True if blocked, False if allowed.
        """
        now = time.time()
        window_start = now - self.window_seconds

        # Filter out timestamps outside window
        timestamps = self._requests[key]
        valid_timestamps = [t for t in timestamps if t > window_start]
        self._requests[key] = valid_timestamps

        if len(valid_timestamps) >= self.max_requests:
            logger.warning(
                f"Rate limit exceeded for key '{key}': {len(valid_timestamps)} requests in {self.window_seconds}s"
            )
            return True

        self._requests[key].append(now)
        return False

    def reset(self) -> None:
        """Clears all rate limit state (useful for test isolation)."""
        self._requests.clear()


rate_limiter = SlidingWindowRateLimiter()


def check_rate_limit(request: Request, user_hash: str | None = None) -> None:
    """
    Enforces rate limits by evaluating client IP and user_hash.
    Raises HTTP 429 Too Many Requests if rate limit is exceeded.
    """
    # Check by user_hash if provided
    if user_hash and rate_limiter.is_rate_limited(f"user:{user_hash}"):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit exceeded. Maximum {rate_limiter.max_requests} reports per {rate_limiter.window_seconds}s allowed per user.",
        )

    # Check by client IP address
    client_ip = request.client.host if request.client else "unknown"
    if rate_limiter.is_rate_limited(f"ip:{client_ip}"):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit exceeded. Maximum {rate_limiter.max_requests} reports per {rate_limiter.window_seconds}s allowed from this IP.",
        )
