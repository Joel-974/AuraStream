"""Live PostgreSQL integration test for async IncidentManager (explicit opt-in only)."""
from __future__ import annotations

import os
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import delete, select

from database.session import get_engine, get_session_factory, reset_db_state
from incident_fusion.incident_manager import IncidentManager
from ingestion.models import Incident, RawReport


@pytest.mark.skipif(
    not os.getenv("AURASTREAM_TEST_DATABASE_URL"),
    reason="Set AURASTREAM_TEST_DATABASE_URL to run live PostgreSQL integration test.",
)
@pytest.mark.asyncio
async def test_postgres_incident_fusion(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", os.environ["AURASTREAM_TEST_DATABASE_URL"])
    await reset_db_state()

    engine = get_engine()
    session_factory = get_session_factory()
    if engine is None or session_factory is None:
        pytest.skip("PostgreSQL async session factory is unavailable.")

    test_tag = uuid.uuid4().hex
    now = datetime.now(timezone.utc)
    r1 = RawReport(
        id=uuid.uuid4(),
        source="test",
        source_chat_id="test",
        source_msg_id=f"pg-fuse-1-{test_tag}",
        user_hash="u" * 64,
        received_at=now,
        modality="text",
        text=f"{test_tag} severe flooding near the city bridge",
        lat=9.9312,
        lon=76.2673,
        raw_payload={},
        status="received",
    )
    r2 = RawReport(
        id=uuid.uuid4(),
        source="test",
        source_chat_id="test",
        source_msg_id=f"pg-fuse-2-{test_tag}",
        user_hash="u" * 64,
        received_at=now + timedelta(minutes=30),
        modality="text",
        text=f"{test_tag} severe flooding near the city bridge area",
        lat=9.9322,
        lon=76.2673,
        raw_payload={},
        status="received",
    )

    try:
        async with session_factory() as session:
            session.add_all([r1, r2])
            await session.commit()

            manager = IncidentManager(session)
            inc1 = await manager.add_report(r1)
            inc2 = await manager.add_report(r2)
            assert inc1 == inc2
            assert len(await manager.get_incident(inc1)) == 2
    finally:
        async with session_factory() as session:
            await session.execute(delete(RawReport).where(RawReport.id.in_([r1.id, r2.id])))
            inc_rows = (
                await session.execute(select(Incident).where(Incident.incident_code.is_not(None)))
            ).scalars().all()
            for inc in inc_rows:
                if inc.report_count == 2 and abs(inc.centroid_lat - 9.9312) < 0.01:
                    await session.delete(inc)
            await session.commit()
        await reset_db_state()
