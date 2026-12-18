"""
Async unit tests for AsyncIncidentRepository using UUID RawReport and Incident models.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

from incident_fusion.incident_repository import AsyncIncidentRepository, IncidentRepository
from ingestion.models import Incident, RawReport
from shared.schemas import IncidentStatus, IncidentType


def _make_incident(code: str, *, status: str = IncidentStatus.open.value) -> Incident:
    now = datetime.now(timezone.utc)
    return Incident(
        id=uuid.uuid4(),
        incident_code=code,
        incident_type=IncidentType.flood.value,
        status=status,
        severity_score=5.0,
        centroid_lat=9.9312,
        centroid_lon=76.2673,
        report_count=0,
        people_affected_est=0,
        first_seen_at=now,
        last_updated_at=now,
    )


def _make_report(msg_id: str, *, incident_id: uuid.UUID | None = None) -> RawReport:
    return RawReport(
        id=uuid.uuid4(),
        source="telegram",
        source_chat_id="chat-1",
        source_msg_id=msg_id,
        user_hash="h" * 64,
        received_at=datetime.now(timezone.utc),
        modality="text",
        text="Flooding near the city bridge",
        lat=9.9312,
        lon=76.2673,
        raw_payload={},
        status="received",
        incident_id=incident_id,
    )


def _scalar_result(value):
    res = MagicMock()
    res.scalar_one_or_none.return_value = value
    return res


def _scalars_result(values):
    res = MagicMock()
    res.scalars.return_value.all.return_value = values
    return res


@pytest.mark.asyncio
async def test_create_incident():
    session = AsyncMock()
    session.add = MagicMock()
    repo = IncidentRepository()

    incident = await repo.create_incident(session, "INC-0001")

    assert incident.incident_code == "INC-0001"
    assert incident.status == IncidentStatus.open.value
    assert isinstance(incident.id, uuid.UUID)
    session.add.assert_called_once_with(incident)
    session.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_get_existing_and_unknown_incident():
    inc = _make_incident("INC-0001")
    session = AsyncMock()
    session.execute = AsyncMock(side_effect=[_scalar_result(inc), _scalar_result(None)])
    repo = AsyncIncidentRepository()

    assert await repo.get_incident(session, "INC-0001") is inc
    assert await repo.get_incident(session, "INC-9999") is None


@pytest.mark.asyncio
async def test_assign_report_and_prevent_reassignment():
    first = _make_incident("INC-0001")
    second = _make_incident("INC-0002")
    report = _make_report("R1")

    session = AsyncMock()
    session.execute = AsyncMock(
        side_effect=[
            _scalar_result(report),
            _scalar_result(first),
            _scalar_result(report),
            _scalar_result(second),
        ]
    )
    repo = AsyncIncidentRepository()

    assert await repo.assign_report(session, report.id, "INC-0001") is True
    assert report.incident_id == first.id
    assert first.report_count == 1

    # Already assigned to first -> cannot silently move to second
    assert await repo.assign_report(session, report.id, "INC-0002") is False
    assert report.incident_id == first.id


@pytest.mark.asyncio
async def test_get_incident_reports():
    inc = _make_incident("INC-0001")
    rep = _make_report("R1", incident_id=inc.id)
    session = AsyncMock()
    session.execute = AsyncMock(side_effect=[_scalar_result(inc), _scalars_result([rep])])
    repo = AsyncIncidentRepository()

    reports = await repo.get_incident_reports(session, "INC-0001")
    assert reports == [rep]


@pytest.mark.asyncio
async def test_merge_incidents_moves_reports_and_decisions():
    primary = _make_incident("INC-0001")
    secondary = _make_incident("INC-0002")
    rep = _make_report("R2", incident_id=secondary.id)

    session = AsyncMock()
    session.execute = AsyncMock(
        side_effect=[
            _scalar_result(primary),
            _scalar_result(secondary),
            _scalars_result([primary, secondary]),
            _scalars_result([rep]),
            MagicMock(),
        ]
    )
    repo = AsyncIncidentRepository()

    result = await repo.merge_incidents(session, "INC-0001", "INC-0002")

    assert result is True
    assert rep.incident_id == primary.id
    assert secondary.status == IncidentStatus.merged.value
    assert secondary.merged_into == primary.id
    session.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_merge_rejects_circular_and_corrupted_chains():
    primary = _make_incident("INC-0001")
    middle = _make_incident("INC-0002")
    secondary = _make_incident("INC-0003")

    # Cycle: primary -> middle -> secondary
    primary.merged_into = middle.id
    middle.merged_into = secondary.id

    session = AsyncMock()
    session.get = AsyncMock(side_effect=[middle])
    session.execute = AsyncMock(
        side_effect=[
            _scalar_result(primary),
            _scalar_result(secondary),
            _scalars_result([primary, secondary]),
        ]
    )
    repo = AsyncIncidentRepository()

    assert await repo.merge_incidents(session, "INC-0001", "INC-0003") is False
    assert secondary.status == IncidentStatus.open.value
    assert secondary.merged_into is None

    # Corrupted cycle: primary -> middle -> primary
    primary2 = _make_incident("INC-0010")
    middle2 = _make_incident("INC-0011")
    secondary2 = _make_incident("INC-0012")
    primary2.merged_into = middle2.id
    middle2.merged_into = primary2.id

    session2 = AsyncMock()
    session2.get = AsyncMock(side_effect=[middle2])
    session2.execute = AsyncMock(
        side_effect=[
            _scalar_result(primary2),
            _scalar_result(secondary2),
            _scalars_result([primary2, secondary2]),
        ]
    )
    assert await repo.merge_incidents(session2, "INC-0010", "INC-0012") is False
    assert secondary2.merged_into is None
