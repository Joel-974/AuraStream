"""
ingestion/adapters/replay_x.py — Backwards-compatible alias for XAdapter.

Upgraded in Phase 2 to delegate to ingestion/adapters/x.py (`XAdapter`).
"""
from __future__ import annotations

from ingestion.adapters.x import XAdapter


class ReplayXAdapter(XAdapter):
    """Backwards-compatible alias for `XAdapter` (source='x')."""
    pass
