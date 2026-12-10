"""
ingestion/bus.py — EventBus abstraction + PostgresEventBus implementation.

Interface hides the Postgres outbox behind publish/consume/ack/nack.
To swap in Kafka later: implement KafkaEventBus here, no other file changes.
"""
from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import insert, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession


# ---------------------------------------------------------------------------
# Abstract interface
# ---------------------------------------------------------------------------

class EventBus(ABC):
    """Abstract event bus. Topic for ingestion: 'reports.raw'."""

    @abstractmethod
    async def publish(
        self,
        topic: str,
        payload: dict[str, Any],
        *,
        session: AsyncSession,
        report_id: uuid.UUID,
    ) -> None:
        """
        Write an outbox event atomically within the caller's session/transaction.
        Call this BEFORE session.commit() in the same unit of work as the
        RawReport insert.
        """
        ...

    @abstractmethod
    async def consume(
        self,
        topic: str,
        *,
        session: AsyncSession,
        batch_size: int = 10,
    ) -> list[dict[str, Any]]:
        """
        Claim up to `batch_size` pending events with SELECT FOR UPDATE SKIP LOCKED.
        Returns list of event row dicts (includes 'id', 'payload', 'attempts').
        The caller owns the session/transaction — commit to persist the lock.
        """
        ...

    @abstractmethod
    async def ack(self, event_id: uuid.UUID, *, session: AsyncSession) -> None:
        """Mark an event as successfully processed (status='done')."""
        ...

    @abstractmethod
    async def nack(
        self,
        event_id: uuid.UUID,
        *,
        session: AsyncSession,
        error: str = "",
        max_attempts: int = 3,
    ) -> None:
        """
        Increment attempt counter.
        If attempts >= max_attempts, mark status='failed'.
        Otherwise reset locked_at=NULL so next poll can re-claim it.
        """
        ...


# ---------------------------------------------------------------------------
# Postgres implementation (outbox pattern)
# ---------------------------------------------------------------------------

class PostgresEventBus(EventBus):
    """
    Postgres outbox implementation.
    Events are rows in events_outbox, consumed by worker with SKIP LOCKED.
    """

    async def publish(
        self,
        topic: str,
        payload: dict[str, Any],
        *,
        session: AsyncSession,
        report_id: uuid.UUID,
    ) -> None:
        from ingestion.models import OutboxEvent

        stmt = insert(OutboxEvent).values(
            id=uuid.uuid4(),
            report_id=report_id,
            topic=topic,
            payload=payload,
            created_at=datetime.now(timezone.utc),
            status="pending",
        )
        await session.execute(stmt)

    async def consume(
        self,
        topic: str,
        *,
        session: AsyncSession,
        batch_size: int = 10,
    ) -> list[dict[str, Any]]:
        from ingestion.models import OutboxEvent
        from sqlalchemy import update

        result = await session.execute(
            text("""
                SELECT id, report_id, topic, payload, attempts
                FROM   events_outbox
                WHERE  topic   = :topic
                  AND  status  = 'pending'
                  AND  (locked_at IS NULL OR locked_at < NOW() - INTERVAL '5 minutes')
                ORDER  BY created_at ASC
                LIMIT  :batch_size
                FOR UPDATE SKIP LOCKED
            """),
            {"topic": topic, "batch_size": batch_size},
        )
        rows = result.mappings().all()

        # Stamp locked_at so other workers skip these rows
        if rows:
            ids = [r["id"] for r in rows]
            await session.execute(
                update(OutboxEvent)
                .where(OutboxEvent.id.in_(ids))
                .values(locked_at=datetime.now(timezone.utc))
            )

        return [dict(r) for r in rows]

    async def ack(self, event_id: uuid.UUID, *, session: AsyncSession) -> None:
        from ingestion.models import OutboxEvent
        from sqlalchemy import update

        await session.execute(
            update(OutboxEvent)
            .where(OutboxEvent.id == event_id)
            .values(status="done", locked_at=datetime.now(timezone.utc))
        )

    async def nack(
        self,
        event_id: uuid.UUID,
        *,
        session: AsyncSession,
        error: str = "",
        max_attempts: int = 3,
    ) -> None:
        from ingestion.models import OutboxEvent
        from sqlalchemy import select, update

        row = (await session.execute(
            select(OutboxEvent.attempts).where(OutboxEvent.id == event_id)
        )).scalar_one_or_none()
        if row is not None:
            new_attempts = row + 1
            is_failed = new_attempts >= max_attempts
            await session.execute(
                update(OutboxEvent)
                .where(OutboxEvent.id == event_id)
                .values(
                    attempts=new_attempts,
                    locked_at=datetime.now(timezone.utc) if is_failed else None,
                    status="failed" if is_failed else "pending",
                )
            )


# ---------------------------------------------------------------------------
# Default singleton — import this everywhere
# ---------------------------------------------------------------------------

event_bus: EventBus = PostgresEventBus()
