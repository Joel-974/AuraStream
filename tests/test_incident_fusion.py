"""
Tests for spatiotemporal utilities, duplicate detection, and async IncidentManager
using UUID/PostGIS RawReport and Incident models.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from classification.ingestion_adapter import get_async_decision_repository, router as api_router
from classification.schemas import DisasterReportInput, LocationModel
from database.async_repository import AsyncDecisionRepository
from incident_fusion.duplicate_detector import are_reports_duplicates
from incident_fusion.incident_manager import IncidentManager
from incident_fusion.spatiotemporal import (
    are_locations_nearby,
    are_reports_close_in_time,
    are_reports_spatiotemporally_related,
    calculate_distance_km,
    calculate_text_similarity,
    normalize_timestamp_utc,
)
from ingestion.models import ClassificationResultRecord, DecisionRecord, Incident, RawReport
from shared.schemas import IncidentStatus


class _ScalarSeq:
    def __init__(self, items: List[Any]):
        self._items = items

    def all(self):
        return list(self._items)

    def first(self):
        return self._items[0] if self._items else None


class _FakeResult:
    def __init__(self, items: List[Any]):
        self._items = items

    def scalars(self):
        return _ScalarSeq(self._items)

    def scalar_one_or_none(self):
        return self._items[0] if self._items else None


class FakeAsyncSession:
    """Lightweight in-memory AsyncSession simulator for IncidentManager unit tests."""

    def __init__(self):
        self.reports: Dict[uuid.UUID, RawReport] = {}
        self.incidents: Dict[uuid.UUID, Incident] = {}
        self.classifications: Dict[uuid.UUID, ClassificationResultRecord] = {}
        self.decisions: Dict[uuid.UUID, DecisionRecord] = {}
        self.bind = None

    def add(self, obj: Any) -> None:
        if isinstance(obj, RawReport):
            self.reports[obj.id] = obj
        elif isinstance(obj, Incident):
            self.incidents[obj.id] = obj
        elif isinstance(obj, ClassificationResultRecord):
            self.classifications[obj.id] = obj
        elif isinstance(obj, DecisionRecord):
            self.decisions[obj.id] = obj

    async def flush(self) -> None:
        return None

    async def commit(self) -> None:
        return None

    async def rollback(self) -> None:
        return None

    async def refresh(self, _obj: Any) -> None:
        return None

    async def get(self, model: Any, pk: uuid.UUID) -> Optional[Any]:
        if model is Incident:
            return self.incidents.get(pk)
        if model is RawReport:
            return self.reports.get(pk)
        return None

    async def execute(self, stmt: Any, _params: Any = None) -> _FakeResult:
        sql_str = str(stmt)
        params = stmt.compile().params if hasattr(stmt, "compile") else {}

        if "FROM raw_reports" in sql_str:
            rows = list(self.reports.values())
            for val in params.values():
                if isinstance(val, uuid.UUID):
                    matched = [r for r in rows if r.id == val or r.incident_id == val]
                    if "raw_reports.id =" in sql_str:
                        matched = [r for r in rows if r.id == val]
                    elif "raw_reports.incident_id =" in sql_str:
                        matched = [r for r in rows if r.incident_id == val]
                    return _FakeResult(matched)
                if isinstance(val, str):
                    matched = [r for r in rows if r.source_msg_id == val]
                    return _FakeResult(matched)
            return _FakeResult(rows)

        if "FROM incidents" in sql_str:
            rows = list(self.incidents.values())
            if "SELECT incidents.incident_code" in sql_str:
                return _FakeResult([i.incident_code for i in rows if i.incident_code is not None])
            if "incidents.status IN" in sql_str:
                return _FakeResult(
                    [
                        i
                        for i in rows
                        if i.status in (IncidentStatus.open.value, IncidentStatus.dispatched.value)
                        and i.merged_into is None
                    ]
                )
            for val in params.values():
                if isinstance(val, uuid.UUID):
                    return _FakeResult([i for i in rows if i.id == val])
                if isinstance(val, list):
                    return _FakeResult([i for i in rows if i.id in val])
                if isinstance(val, str):
                    return _FakeResult([i for i in rows if i.incident_code == val])
            return _FakeResult(rows)

        if "FROM decisions" in sql_str:
            rows = list(self.decisions.values())
            for val in params.values():
                if isinstance(val, uuid.UUID):
                    matched = [
                        d
                        for d in rows
                        if (cls := self.classifications.get(d.classification_id)) is not None
                        and cls.report_id == val
                    ]
                    return _FakeResult(matched)
                if isinstance(val, str):
                    matched = [
                        d
                        for d in rows
                        if (cls := self.classifications.get(d.classification_id)) is not None
                        and cls.external_report_id == val
                    ]
                    return _FakeResult(matched)
            return _FakeResult(rows)

        if "UPDATE decisions" in sql_str:
            inc_vals = list(params.values())
            if len(inc_vals) == 2:
                new_inc, old_inc = inc_vals[0], inc_vals[1]
                for d in self.decisions.values():
                    if d.incident_id == old_inc:
                        d.incident_id = new_inc
            return _FakeResult([])

        return _FakeResult([])


@pytest.fixture
def async_session():
    return FakeAsyncSession()


@pytest.fixture
def manager(async_session):
    return IncidentManager(async_session)


@pytest.fixture
def save_report(async_session):
    def _save(report: DisasterReportInput) -> RawReport:
        rec = RawReport(
            id=uuid.uuid4(),
            source="telegram",
            source_chat_id="chat-1",
            source_msg_id=report.report_id,
            user_hash="u" * 64,
            received_at=normalize_timestamp_utc(report.timestamp)
            if report.timestamp
            else datetime.now(timezone.utc),
            modality="text",
            text=report.text,
            lat=report.location.latitude if report.location else None,
            lon=report.location.longitude if report.location else None,
            raw_payload={},
            status="received",
        )
        async_session.add(rec)
        return rec

    return _save


# --------------------------------------------------
# Spatiotemporal & duplicate detection tests
# --------------------------------------------------

def test_calculate_distance():
    distance = calculate_distance_km(9.9312, 76.2673, 9.9412, 76.2673)
    assert 1.0 < distance < 1.2


def test_locations_nearby_and_far():
    assert are_locations_nearby(9.9312, 76.2673, 9.9412, 76.2673)
    assert not are_locations_nearby(9.9312, 76.2673, 10.5, 76.2673)
    with pytest.raises(ValueError):
        are_locations_nearby(9.9312, 76.2673, 9.9412, 76.2673, max_distance_km=-1)


def test_reports_close_in_time_and_spatiotemporal():
    ts = datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc)
    assert are_reports_close_in_time(ts, ts + timedelta(hours=1))
    assert not are_reports_close_in_time(ts, ts + timedelta(hours=3))
    assert are_reports_spatiotemporally_related(
        9.9312, 76.2673, ts,
        9.9412, 76.2673, ts + timedelta(hours=1),
    )
    assert not are_reports_spatiotemporally_related(
        9.9312, 76.2673, ts,
        10.5, 76.2673, ts + timedelta(hours=1),
    )


def test_text_similarity_and_duplicate_detection():
    assert calculate_text_similarity(
        "Flooding reported near the city bridge",
        "Flooding reported near the city bridge area",
    ) > 0.8
    assert calculate_text_similarity("Flooding near bridge", "Fire in forest") < 0.5
    assert calculate_text_similarity("", "Flooding near the bridge") == 0.0

    ts = datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc)
    r1 = DisasterReportInput(
        report_id="R1",
        text="Severe flooding reported near the city bridge",
        timestamp=ts,
        location=LocationModel(latitude=9.9312, longitude=76.2673),
    )
    r2 = DisasterReportInput(
        report_id="R2",
        text="Severe flooding reported near the city bridge area",
        timestamp=ts + timedelta(hours=1),
        location=LocationModel(latitude=9.9412, longitude=76.2673),
    )
    r3 = DisasterReportInput(
        report_id="R3",
        text="Forest fire reported in a nearby forest",
        timestamp=ts + timedelta(hours=1),
        location=LocationModel(latitude=9.9412, longitude=76.2673),
    )
    r_noloc = DisasterReportInput(
        report_id="R4",
        text="Severe flooding reported near the city bridge",
        timestamp=ts,
    )
    assert are_reports_duplicates(r1, r2)
    assert not are_reports_duplicates(r1, r3)
    assert not are_reports_duplicates(r1, r_noloc)


def test_calculate_distance_antipodal_clamping():
    for dist in (
        calculate_distance_km(0.0, 0.0, 0.0, 180.0),
        calculate_distance_km(90.0, 0.0, -90.0, 0.0),
        calculate_distance_km(37.7749, -122.4194, -37.7749, 57.5806),
    ):
        assert 20000.0 < dist < 20030.0


def test_naive_and_mixed_timezone_timestamps_normalized_to_utc():
    naive_ts = datetime(2026, 12, 9, 10, 0)
    utc_ts = datetime(2026, 12, 9, 11, 0, tzinfo=timezone.utc)
    ist_ts = datetime(2026, 12, 9, 16, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))

    assert normalize_timestamp_utc(naive_ts) == datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc)
    assert normalize_timestamp_utc(ist_ts) == datetime(2026, 12, 9, 10, 30, tzinfo=timezone.utc)
    with pytest.raises(ValueError):
        are_reports_close_in_time(naive_ts, utc_ts)
    assert are_reports_close_in_time(ist_ts, utc_ts, max_time_difference_hours=1.0)


# --------------------------------------------------
# Async IncidentManager tests
# --------------------------------------------------

@pytest.mark.asyncio
async def test_incident_manager_creates_and_groups_duplicates(manager, save_report):
    ts = datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc)
    r1 = DisasterReportInput(
        report_id="R1",
        text="Severe flooding near the city bridge",
        timestamp=ts,
        location=LocationModel(latitude=9.9312, longitude=76.2673),
    )
    r2 = DisasterReportInput(
        report_id="R2",
        text="Severe flooding near the city bridge area",
        timestamp=ts + timedelta(hours=1),
        location=LocationModel(latitude=9.9412, longitude=76.2673),
    )
    r3 = DisasterReportInput(
        report_id="R3",
        text="Forest fire reported in a nearby forest",
        timestamp=ts + timedelta(hours=1),
        location=LocationModel(latitude=9.9412, longitude=76.2673),
    )
    save_report(r1)
    save_report(r2)
    save_report(r3)

    inc1 = await manager.add_report(r1)
    inc2 = await manager.add_report(r2)
    inc3 = await manager.add_report(r3)

    assert inc1 == "INC-0001"
    assert inc2 == inc1
    assert inc3 == "INC-0002"
    assert len(await manager.get_incident(inc1)) == 2
    assert len(await manager.get_incident(inc3)) == 1

    # Idempotent on re-adding same report
    assert await manager.add_report(r1) == inc1
    assert len(await manager.get_incident(inc1)) == 2


@pytest.mark.asyncio
async def test_incident_manager_merge_and_unknown(manager, save_report):
    ts = datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc)
    r1 = DisasterReportInput(
        report_id="R1",
        text="Flooding near the city bridge",
        timestamp=ts,
        location=LocationModel(latitude=9.9312, longitude=76.2673),
    )
    r2 = DisasterReportInput(
        report_id="R2",
        text="Forest fire in the nearby forest",
        timestamp=ts,
        location=LocationModel(latitude=10.5, longitude=76.2673),
    )
    save_report(r1)
    save_report(r2)

    inc1 = await manager.add_report(r1)
    inc2 = await manager.add_report(r2)

    assert await manager.get_incident("INC-9999") == []
    assert await manager.merge_incidents(inc1, inc2) is True
    assert len(await manager.get_incident(inc1)) == 2
    assert await manager.get_incident(inc2) == []
    assert await manager.merge_incidents(inc1, "INC-9999") is False
    assert await manager.merge_incidents(inc1, inc1) is False


@pytest.mark.asyncio
async def test_add_report_raises_when_assignment_fails(manager, save_report, monkeypatch):
    r1 = DisasterReportInput(
        report_id="R-ORPHAN-1",
        text="Bridge collapsed after flash floods",
        timestamp=datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc),
        location=LocationModel(latitude=9.9312, longitude=76.2673),
    )
    save_report(r1)

    async def _fail_assign(*_args, **_kwargs):
        return False

    monkeypatch.setattr(manager.repository, "assign_report", _fail_assign)

    with pytest.raises(RuntimeError, match="Could not assign report"):
        await manager.add_report(r1)


def test_api_batch_links_persisted_raw_reports_and_decisions():
    session = FakeAsyncSession()
    ts = datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc)
    for msg_id, txt, lat in (
        ("BATCH-FUSE-1", "Severe flooding reported near the city bridge", 9.9312),
        ("BATCH-FUSE-2", "Severe flooding reported near the city bridge area", 9.9412),
    ):
        session.add(
            RawReport(
                id=uuid.uuid4(),
                source="telegram",
                source_chat_id="c1",
                source_msg_id=msg_id,
                user_hash="u" * 64,
                received_at=ts,
                modality="text",
                text=txt,
                lat=lat,
                lon=76.2673,
                raw_payload={},
                status="received",
            )
        )

    repo = AsyncDecisionRepository(session)
    test_app = FastAPI()
    test_app.include_router(api_router)
    test_app.dependency_overrides[get_async_decision_repository] = lambda: repo
    client = TestClient(test_app)

    batch_resp = client.post(
        "/api/v1/batch-classify",
        json=[
            {
                "report_id": "BATCH-FUSE-1",
                "text": "Severe flooding reported near the city bridge",
                "timestamp": "2026-12-09T10:00:00Z",
                "location": {"latitude": 9.9312, "longitude": 76.2673},
            },
            {
                "report_id": "BATCH-FUSE-2",
                "text": "Severe flooding reported near the city bridge area",
                "timestamp": "2026-12-09T10:30:00Z",
                "location": {"latitude": 9.9412, "longitude": 76.2673},
            },
        ],
    )
    assert batch_resp.status_code == 200
    assert len(session.incidents) == 1
    incident = next(iter(session.incidents.values()))
    assert all(r.incident_id == incident.id for r in session.reports.values())
    assert all(d.incident_id == incident.id for d in session.decisions.values())
    test_app.dependency_overrides.clear()
