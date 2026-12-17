"""
ingestion/bus.py — EventBus abstraction + PostgresEventBus + KafkaEventBus.

Interface hides the underlying transport (Postgres outbox or Apache Kafka)
behind publish/consume/ack/nack.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import insert, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession

try:
    from aiokafka import AIOKafkaConsumer, AIOKafkaProducer
    from aiokafka.structs import OffsetAndMetadata, TopicPartition
except ImportError:  # pragma: no cover - optional when running Postgres-only tests
    AIOKafkaConsumer = None  # type: ignore[assignment,misc]
    AIOKafkaProducer = None  # type: ignore[assignment,misc]
    OffsetAndMetadata = None  # type: ignore[assignment,misc]
    TopicPartition = None  # type: ignore[assignment,misc]

logger = logging.getLogger("aurastream.bus")


# ---------------------------------------------------------------------------
# Abstract interface
# ---------------------------------------------------------------------------

class EventBus(ABC):
    """Abstract event bus. Topics: 'reports.raw', 'reports.extracted', 'incidents.routed'."""

    @abstractmethod
    async def publish(
        self,
        topic: str,
        payload: dict[str, Any],
        *,
        session: AsyncSession | None = None,
        report_id: uuid.UUID | None = None,
    ) -> None:
        """Publish an event to `topic`."""
        ...

    @abstractmethod
    async def consume(
        self,
        topic: str,
        *,
        session: AsyncSession | None = None,
        batch_size: int = 10,
    ) -> list[dict[str, Any]]:
        """
        Fetch up to `batch_size` pending events from `topic`.
        Returns list of event dicts containing 'id', 'report_id', 'topic', 'payload', 'attempts'.
        """
        ...

    @abstractmethod
    async def ack(
        self,
        event_id: uuid.UUID,
        *,
        session: AsyncSession | None = None,
    ) -> None:
        """Mark an event as successfully processed."""
        ...

    @abstractmethod
    async def nack(
        self,
        event_id: uuid.UUID,
        *,
        session: AsyncSession | None = None,
        error: str = "",
        max_attempts: int = 3,
    ) -> None:
        """Handle a failed event (retry or dead-letter)."""
        ...

    async def close(self) -> None:
        """Release any transport resources held by this EventBus."""
        return None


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
        session: AsyncSession | None = None,
        report_id: uuid.UUID | None = None,
    ) -> None:
        if session is None:
            raise ValueError("PostgresEventBus.publish requires an active AsyncSession.")
        if report_id is None:
            raise ValueError("PostgresEventBus.publish requires report_id.")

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
        session: AsyncSession | None = None,
        batch_size: int = 10,
    ) -> list[dict[str, Any]]:
        if session is None:
            raise ValueError("PostgresEventBus.consume requires an active AsyncSession.")

        from ingestion.models import OutboxEvent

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

    async def ack(
        self,
        event_id: uuid.UUID,
        *,
        session: AsyncSession | None = None,
    ) -> None:
        if session is None:
            raise ValueError("PostgresEventBus.ack requires an active AsyncSession.")

        from ingestion.models import OutboxEvent

        await session.execute(
            update(OutboxEvent)
            .where(OutboxEvent.id == event_id)
            .values(status="done", locked_at=datetime.now(timezone.utc))
        )

    async def nack(
        self,
        event_id: uuid.UUID,
        *,
        session: AsyncSession | None = None,
        error: str = "",
        max_attempts: int = 3,
    ) -> None:
        if session is None:
            raise ValueError("PostgresEventBus.nack requires an active AsyncSession.")

        from ingestion.models import OutboxEvent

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
# Apache Kafka implementation (KRaft via aiokafka)
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class _InflightRecord:
    topic: str
    tp: Any
    offset: int
    report_id: uuid.UUID
    payload: dict[str, Any]
    attempts: int


class KafkaEventBus(EventBus):
    """
    Apache Kafka event bus backed by aiokafka.

    Uses manual offset commits (enable_auto_commit=False), auto_offset_reset='earliest',
    and per-topic consumer groups so ack/nack semantics match PostgresEventBus.
    """

    def __init__(
        self,
        bootstrap_servers: str | None = None,
        group_id_prefix: str | None = None,
        poll_timeout_ms: int = 500,
    ) -> None:
        self._bootstrap_servers = (
            bootstrap_servers
            or os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "kafka:9092")
        )
        self._group_id_prefix = (
            group_id_prefix
            or os.environ.get("KAFKA_GROUP_ID_PREFIX", "aurastream")
        )
        self._poll_timeout_ms = poll_timeout_ms
        self._producer: AIOKafkaProducer | None = None
        self._consumers: dict[str, AIOKafkaConsumer] = {}
        self._inflight: dict[uuid.UUID, _InflightRecord] = {}
        self._lock = asyncio.Lock()

    async def _get_producer(self) -> AIOKafkaProducer:
        if self._producer is not None:
            return self._producer
        async with self._lock:
            if self._producer is None:
                if AIOKafkaProducer is None:
                    raise RuntimeError("aiokafka is not installed; cannot start KafkaEventBus producer.")
                producer = AIOKafkaProducer(bootstrap_servers=self._bootstrap_servers)
                await producer.start()
                self._producer = producer
                logger.info("Kafka producer connected to %s", self._bootstrap_servers)
        return self._producer

    async def _get_consumer(self, topic: str) -> AIOKafkaConsumer:
        consumer = self._consumers.get(topic)
        if consumer is not None:
            return consumer
        async with self._lock:
            consumer = self._consumers.get(topic)
            if consumer is None:
                if AIOKafkaConsumer is None:
                    raise RuntimeError("aiokafka is not installed; cannot start KafkaEventBus consumer.")
                group_id = f"{self._group_id_prefix}.{topic}"
                consumer = AIOKafkaConsumer(
                    topic,
                    bootstrap_servers=self._bootstrap_servers,
                    group_id=group_id,
                    enable_auto_commit=False,
                    auto_offset_reset="earliest",
                )
                await consumer.start()
                self._consumers[topic] = consumer
                logger.info(
                    "Kafka consumer started for topic='%s' (group_id='%s', bootstrap='%s')",
                    topic,
                    group_id,
                    self._bootstrap_servers,
                )
        return consumer

    async def _publish_envelope(
        self,
        *,
        topic: str,
        payload: dict[str, Any],
        report_id: uuid.UUID | None,
        attempts: int,
        error: str | None = None,
    ) -> None:
        event_id = uuid.uuid4()
        resolved_report_id = (
            str(report_id)
            if report_id is not None
            else str(payload.get("report_id") or payload.get("id") or event_id)
        )
        envelope: dict[str, Any] = {
            "id": str(event_id),
            "report_id": resolved_report_id,
            "topic": topic,
            "payload": payload,
            "attempts": attempts,
        }
        if error is not None:
            envelope["error"] = error
            envelope["failed_at"] = datetime.now(timezone.utc).isoformat()

        producer = await self._get_producer()
        value_bytes = json.dumps(envelope, default=str).encode("utf-8")
        key_bytes = resolved_report_id.encode("utf-8")
        await producer.send_and_wait(topic, value=value_bytes, key=key_bytes)

    async def _commit_offset(self, topic: str, tp: Any, offset: int) -> None:
        consumer = await self._get_consumer(topic)
        next_offset = offset + 1
        offset_meta = (
            OffsetAndMetadata(next_offset, "")
            if OffsetAndMetadata is not None
            else next_offset
        )
        await consumer.commit({tp: offset_meta})

    async def publish(
        self,
        topic: str,
        payload: dict[str, Any],
        *,
        session: AsyncSession | None = None,
        report_id: uuid.UUID | None = None,
    ) -> None:
        await self._publish_envelope(
            topic=topic,
            payload=payload,
            report_id=report_id,
            attempts=0,
        )

    async def consume(
        self,
        topic: str,
        *,
        session: AsyncSession | None = None,
        batch_size: int = 10,
    ) -> list[dict[str, Any]]:
        consumer = await self._get_consumer(topic)
        records_by_tp = await consumer.getmany(
            timeout_ms=self._poll_timeout_ms,
            max_records=batch_size,
        )
        events: list[dict[str, Any]] = []
        for tp, records in records_by_tp.items():
            for record in records:
                raw_value = record.value
                if isinstance(raw_value, (bytes, bytearray)):
                    envelope = json.loads(raw_value.decode("utf-8"))
                elif isinstance(raw_value, str):
                    envelope = json.loads(raw_value)
                else:
                    envelope = dict(raw_value)

                event_id = uuid.UUID(str(envelope.get("id") or uuid.uuid4()))
                rep_raw = envelope.get("report_id")
                report_id = uuid.UUID(str(rep_raw)) if rep_raw else event_id
                payload = envelope.get("payload")
                if payload is None:
                    payload = envelope
                attempts = int(envelope.get("attempts", envelope.get("attempt", 0)))

                record_tp = (
                    TopicPartition(record.topic, record.partition)
                    if TopicPartition is not None
                    else tp
                )
                self._inflight[event_id] = _InflightRecord(
                    topic=topic,
                    tp=record_tp,
                    offset=record.offset,
                    report_id=report_id,
                    payload=payload,
                    attempts=attempts,
                )
                events.append(
                    {
                        "id": event_id,
                        "report_id": report_id,
                        "topic": topic,
                        "payload": payload,
                        "attempts": attempts,
                    }
                )
        return events

    async def ack(
        self,
        event_id: uuid.UUID,
        *,
        session: AsyncSession | None = None,
    ) -> None:
        ev_uuid = uuid.UUID(str(event_id))
        rec = self._inflight.pop(ev_uuid, None)
        if rec is None:
            logger.warning("KafkaEventBus.ack called for untracked event_id=%s", ev_uuid)
            return
        await self._commit_offset(rec.topic, rec.tp, rec.offset)

    async def nack(
        self,
        event_id: uuid.UUID,
        *,
        session: AsyncSession | None = None,
        error: str = "",
        max_attempts: int = 3,
    ) -> None:
        ev_uuid = uuid.UUID(str(event_id))
        rec = self._inflight.pop(ev_uuid, None)
        if rec is None:
            logger.warning("KafkaEventBus.nack called for untracked event_id=%s", ev_uuid)
            return

        next_attempts = rec.attempts + 1
        is_dlq = next_attempts >= max_attempts
        target_topic = f"{rec.topic}.dlq" if is_dlq else rec.topic

        if is_dlq:
            logger.error(
                "Routing event %s (report %s) to DLQ '%s' after %d attempt(s): %s",
                ev_uuid,
                rec.report_id,
                target_topic,
                next_attempts,
                error,
            )
        else:
            logger.warning(
                "Re-publishing event %s (report %s) to '%s' (attempt %d/%d): %s",
                ev_uuid,
                rec.report_id,
                target_topic,
                next_attempts,
                max_attempts,
                error,
            )

        await self._publish_envelope(
            topic=target_topic,
            payload=rec.payload,
            report_id=rec.report_id,
            attempts=next_attempts,
            error=error if is_dlq else None,
        )
        await self._commit_offset(rec.topic, rec.tp, rec.offset)

    async def close(self) -> None:
        async with self._lock:
            for topic, consumer in list(self._consumers.items()):
                try:
                    await consumer.stop()
                except Exception:
                    logger.warning(
                        "Error stopping Kafka consumer for topic '%s'",
                        topic,
                        exc_info=True,
                    )
            self._consumers.clear()
            if self._producer is not None:
                try:
                    await self._producer.stop()
                except Exception:
                    logger.warning("Error stopping Kafka producer", exc_info=True)
                self._producer = None
            self._inflight.clear()


# ---------------------------------------------------------------------------
# Backend selection & default singleton — import this everywhere
# ---------------------------------------------------------------------------

def create_event_bus() -> EventBus:
    """Instantiate the configured EventBus backend ('kafka' or 'postgres')."""
    backend = os.environ.get("EVENT_BUS_BACKEND", "postgres").strip().lower()
    if backend == "kafka":
        return KafkaEventBus()
    return PostgresEventBus()


event_bus: EventBus = create_event_bus()
