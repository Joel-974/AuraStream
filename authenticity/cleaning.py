"""Text cleaning, mojibake repair, and normalized hashing for duplicate detection."""

from __future__ import annotations

import hashlib
import re
from typing import Optional

import ftfy

from preprocessing.text_cleaner import clean_text

_RT_PREFIX_RE = re.compile(r"^(?:rt\s+@\w+:?\s*)+", re.IGNORECASE)
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_MENTION_RE = re.compile(r"@\w+")
_WS_RE = re.compile(r"\s+")


def repair_mojibake(text: Optional[str]) -> str:
    """Fix CP1252/UTF-8 mojibake and normalize Unicode without altering meaning."""
    if not text:
        return ""
    return ftfy.fix_text(str(text))


def clean_disaster_text(text: Optional[str], *, strip_rt: bool = True) -> str:
    """Repair mojibake, optionally strip RT prefix, and apply AuraStream clean_text."""
    repaired = repair_mojibake(text)
    if not repaired:
        return ""
    if strip_rt:
        repaired = _RT_PREFIX_RE.sub("", repaired).strip()
    return clean_text(repaired)


def compute_normalized_text_hash(text: Optional[str]) -> Optional[str]:
    """
    Compute SHA-256 over normalized text (mojibake-fixed, RT/URL/@mention-stripped,
    lowercased, whitespace-collapsed) to catch retweets and near-duplicates.
    """
    repaired = repair_mojibake(text)
    if not repaired:
        return None
    norm = _RT_PREFIX_RE.sub(" ", repaired)
    norm = _URL_RE.sub(" ", norm)
    norm = _MENTION_RE.sub(" ", norm)
    norm = _WS_RE.sub(" ", norm).strip().lower()
    if not norm:
        return None
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()
