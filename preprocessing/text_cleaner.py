"""
Disaster-aware text cleaning and normalization for AuraStream.
Preserves disaster keywords, numbers, casualty counts, negations, locations, and dates/times.
"""

import html
import re
import unicodedata
from typing import Any

_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_MENTION_PATTERN = re.compile(r"@\w+")
_HASHTAG_SYMBOL_PATTERN = re.compile(r"#(\w+)")
_REPEATED_PUNCT_PATTERN = re.compile(r"([!?.,])\1+")
_WHITESPACE_PATTERN = re.compile(r"\s+")


def clean_text(text: Any) -> str:
    """
    Clean and normalize disaster report text without removing critical context.

    Preserves:
    - Numbers, quantities, casualty counts, dates, and times
    - Negations ('not', 'no', 'never')
    - Location names and disaster keywords
    """
    if text is None or not isinstance(text, str):
        return ""

    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = html.unescape(cleaned)
    cleaned = _URL_PATTERN.sub(" ", cleaned)
    cleaned = _MENTION_PATTERN.sub(" ", cleaned)
    # Keep hashtag word content, remove '#' symbol
    cleaned = _HASHTAG_SYMBOL_PATTERN.sub(r"\1", cleaned)
    cleaned = _REPEATED_PUNCT_PATTERN.sub(r"\1", cleaned)
    cleaned = cleaned.lower()
    cleaned = _WHITESPACE_PATTERN.sub(" ", cleaned).strip()
    return cleaned
