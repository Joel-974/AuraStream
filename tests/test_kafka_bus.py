"""
tests/test_kafka_bus.py — Unit tests for KafkaEventBus and EVENT_BUS_BACKEND selection.
"""
from __future__ import annotations

import json
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from ingestion.bus import KafkaEventBus, PostgresEventBus, create_event_bus


def test_create_event_bus_backend_selection(monkeypatch):
    monkeypatch.setenv("EVENT_BUS_BACKEND", "postgres")
    assert isinstance(create_event_bus(), PostgresEventBus)

    monkeypatch.delenv("EVENT_BUS_BACKEND", raising=False)
    assert isinstance(create_event_bus(), PostgresEventBus)

    monkeypatch.setenv("EVENT_BUS_BACKEND", "kafka")
    monkeypatch.setenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:9092")
    bus = create_event_bus()
    assert isinstance(bus, KafkaEventBus)


@pytest.mark.asyncio
async def test_kafka_bus_publish_consume_ack_lifecycle():
    mock_producer = MagicMock()
    mock_producer.start = AsyncMock()
    mock_producer.stop = AsyncMock()
    mock_producer.send_and_wait = AsyncMock()

    mock_consumer = MagicMock()
    mock_consumer.start = AsyncMock()
    mock_consumer.stop = AsyncMock()
    mock_consumer.commit = AsyncMock()

    report_id = uuid.uuid4()
    payload = {"id": str(report_id), "text": "Flooding in Kollam", "modality": "text"}

    with (
        patch("ingestion.bus.AIOKafkaProducer", return_value=mock_producer),
        patch("ingestion.bus.AIOKafkaConsumer", return_value=mock_consumer) as consumer_cls,
        patch("ingestion.bus.TopicPartition", side_effect=lambda t, p: (t, p)),
        patch("ingestion.bus.OffsetAndMetadata", side_effect=lambda o, m: (o, m)),
    ):
        bus = KafkaEventBus(bootstrap_servers="kafka:9092", group_id_prefix="testgrp")

        # 1. Publish
        await bus.publish("reports.raw", payload, report_id=report_id)
        mock_producer.start.assert_awaited_once()
        mock_producer.send_and_wait.assert_awaited_once()
        args, kwargs = mock_producer.send_and_wait.call_args
        assert args[0] == "reports.raw"
        assert kwargs["key"] == str(report_id).encode("utf-8")
        sent_envelope = json.loads(kwargs["value"].decode("utf-8"))
        assert sent_envelope["report_id"] == str(report_id)
        assert sent_envelope["topic"] == "reports.raw"
        assert sent_envelope["payload"] == payload
        assert sent_envelope["attempts"] == 0

        # 2. Consume
        tp = ("reports.raw", 0)
        record = SimpleNamespace(
            topic="reports.raw",
            partition=0,
            offset=41,
            value=kwargs["value"],
        )
        mock_consumer.getmany = AsyncMock(return_value={tp: [record]})

        events = await bus.consume("reports.raw", batch_size=5)
        consumer_cls.assert_called_once_with(
            "reports.raw",
            bootstrap_servers="kafka:9092",
            group_id="testgrp.reports.raw",
            enable_auto_commit=False,
            auto_offset_reset="earliest",
        )
        mock_consumer.start.assert_awaited_once()
        assert len(events) == 1
        ev = events[0]
        assert ev["id"] == uuid.UUID(sent_envelope["id"])
        assert ev["report_id"] == report_id
        assert ev["topic"] == "reports.raw"
        assert ev["payload"] == payload
        assert ev["attempts"] == 0

        # 3. Ack
        await bus.ack(ev["id"])
        mock_consumer.commit.assert_awaited_once_with({tp: (42, "")})

        # 4. Close
        await bus.close()
        mock_consumer.stop.assert_awaited_once()
        mock_producer.stop.assert_awaited_once()


@pytest.mark.asyncio
async def test_kafka_bus_nack_retries_and_routes_to_dlq():
    mock_producer = MagicMock()
    mock_producer.start = AsyncMock()
    mock_producer.stop = AsyncMock()
    mock_producer.send_and_wait = AsyncMock()

    mock_consumer = MagicMock()
    mock_consumer.start = AsyncMock()
    mock_consumer.stop = AsyncMock()
    mock_consumer.commit = AsyncMock()

    report_id = uuid.uuid4()
    payload = {"id": str(report_id), "text": "Landslide in Idukki"}
    tp = ("reports.raw", 0)

    def _make_record(attempts: int, offset: int) -> SimpleNamespace:
        ev_id = uuid.uuid4()
        env = {
            "id": str(ev_id),
            "report_id": str(report_id),
            "topic": "reports.raw",
            "payload": payload,
            "attempts": attempts,
        }
        return SimpleNamespace(
            topic="reports.raw",
            partition=0,
            offset=offset,
            value=json.dumps(env).encode("utf-8"),
        )

    with (
        patch("ingestion.bus.AIOKafkaProducer", return_value=mock_producer),
        patch("ingestion.bus.AIOKafkaConsumer", return_value=mock_consumer),
        patch("ingestion.bus.TopicPartition", side_effect=lambda t, p: (t, p)),
        patch("ingestion.bus.OffsetAndMetadata", side_effect=lambda o, m: (o, m)),
    ):
        bus = KafkaEventBus(bootstrap_servers="kafka:9092")

        # Attempt 0 -> nack -> re-publish to reports.raw with attempts=1 and commit offset 1
        mock_consumer.getmany = AsyncMock(return_value={tp: [_make_record(0, 0)]})
        ev0 = (await bus.consume("reports.raw"))[0]
        await bus.nack(ev0["id"], error="transient error", max_attempts=3)

        args, kwargs = mock_producer.send_and_wait.call_args
        assert args[0] == "reports.raw"
        repub_env = json.loads(kwargs["value"].decode("utf-8"))
        assert repub_env["attempts"] == 1
        mock_consumer.commit.assert_awaited_with({tp: (1, "")})

        # Attempt 2 -> nack -> max_attempts=3 reached -> route to reports.raw.dlq and commit offset 3
        mock_consumer.getmany = AsyncMock(return_value={tp: [_make_record(2, 2)]})
        ev2 = (await bus.consume("reports.raw"))[0]
        await bus.nack(ev2["id"], error="fatal error", max_attempts=3)

        args, kwargs = mock_producer.send_and_wait.call_args
        assert args[0] == "reports.raw.dlq"
        dlq_env = json.loads(kwargs["value"].decode("utf-8"))
        assert dlq_env["attempts"] == 3
        assert dlq_env["error"] == "fatal error"
        mock_consumer.commit.assert_awaited_with({tp: (3, "")})

        await bus.close()
