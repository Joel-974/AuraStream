"""
ingestion/collectors/base.py — Base pull-based collector with persistent cursor & daily budget guard.
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ingestion.api.routes import persist_raw_report
from ingestion.db import get_session
from ingestion.models import CollectorState
from shared.schemas import RawReport

logger = logging.getLogger("aurastream.collectors")


@dataclass
class CollectorRunResult:
    """Summary metrics from a single collector polling cycle."""

    collector_name: str
    fetched: int = 0
    accepted: int = 0
    duplicates: int = 0
    skipped_budget: bool = False
    remaining_budget: int = 0
    cursor: str | None = None


class BaseCollector(ABC):
    """
    Abstract pull-based collector backed by the `collector_state` table.

    Enforces a strict daily budget (`max_per_day`) across restarts and resets
    `items_today` automatically when UTC date rolls over.
    """

    def __init__(self, *, max_per_day: int = 500, max_per_run: int = 100) -> None:
        if max_per_day < 0:
            raise ValueError("max_per_day must be >= 0")
        if max_per_run < 1:
            raise ValueError("max_per_run must be >= 1")
        self.max_per_day = max_per_day
        self.max_per_run = max_per_run

    @property
    @abstractmethod
    def collector_name(self) -> str:
        """Unique key in `collector_state`, e.g. 'x_poller'."""
        ...

    @property
    @abstractmethod
    def source(self) -> str:
        """Channel source identifier, e.g. 'x'."""
        ...

    @abstractmethod
    async def fetch_items(
        self, cursor: str | None, limit: int
    ) -> tuple[list[dict[str, Any]], str | None]:
        """
        Fetch up to `limit` raw items starting after `cursor`.
        Returns (items, next_cursor).
        """
        ...

    @abstractmethod
    def adapt_item(self, item: dict[str, Any]) -> RawReport | None:
        """Convert a raw item dict to a RawReport (or None to skip)."""
        ...

    async def load_or_create_state(
        self, session: AsyncSession, *, today: date | None = None
    ) -> CollectorState:
        """Fetch existing `collector_state` row or initialize a new one, resetting daily count on date change."""
        today_utc = today or datetime.now(timezone.utc).date()
        res = await session.execute(
            select(CollectorState).where(CollectorState.collector_name == self.collector_name)
        )
        state = res.scalar_one_or_none()
        if state is None:
            state = CollectorState(
                collector_name=self.collector_name,
                cursor=None,
                last_run_at=None,
                budget_date=today_utc,
                items_today=0,
                total_items=0,
                meta={},
                updated_at=datetime.now(timezone.utc),
            )
            session.add(state)
            await session.flush()
        elif state.budget_date != today_utc:
            state.budget_date = today_utc
            state.items_today = 0
            state.updated_at = datetime.now(timezone.utc)
        return state

    def remaining_daily_budget(self, state: CollectorState) -> int:
        return max(0, self.max_per_day - state.items_today)

    async def run_once(self, *, today: date | None = None) -> CollectorRunResult:
        """
        Execute one bounded collection pass:
          1. Check daily budget in `collector_state`.
          2. If exhausted, return immediately without calling `fetch_items()`.
          3. Fetch up to `min(max_per_run, remaining_budget)`.
          4. Persist adapted reports idempotently + publish outbox events.
          5. Update cursor and budget counters in `collector_state`.
        """
        async with get_session() as session:
            state = await self.load_or_create_state(session, today=today)
            remaining = self.remaining_daily_budget(state)
            current_cursor = state.cursor

            if remaining <= 0:
                logger.warning(
                    f"Collector '{self.collector_name}' daily budget exhausted "
                    f"({state.items_today}/{self.max_per_day}). Skipping fetch."
                )
                return CollectorRunResult(
                    collector_name=self.collector_name,
                    skipped_budget=True,
                    remaining_budget=0,
                    cursor=current_cursor,
                )

            fetch_limit = min(self.max_per_run, remaining)

        raw_items, next_cursor = await self.fetch_items(current_cursor, fetch_limit)
        # Hard guard even if subclass returned more items than requested
        bounded_items = raw_items[:remaining]

        accepted = 0
        duplicates = 0
        now = datetime.now(timezone.utc)

        async with get_session() as session:
            state = await self.load_or_create_state(session, today=today)
            for item in bounded_items:
                report = self.adapt_item(item)
                if report is None:
                    continue
                resp = await persist_raw_report(report, session)
                if resp.duplicate:
                    duplicates += 1
                else:
                    accepted += 1

            consumed = len(bounded_items)
            state.items_today += consumed
            state.total_items += consumed
            if next_cursor is not None:
                state.cursor = next_cursor
            state.last_run_at = now
            state.updated_at = now

            remaining_after = self.remaining_daily_budget(state)
            saved_cursor = state.cursor

        return CollectorRunResult(
            collector_name=self.collector_name,
            fetched=len(bounded_items),
            accepted=accepted,
            duplicates=duplicates,
            skipped_budget=False,
            remaining_budget=remaining_after,
            cursor=saved_cursor,
        )
