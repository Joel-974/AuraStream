"""
tests/test_unified_persistence_and_fusion.py — Tests for unified persistence (Alembic 0004),
pure incident_fusion utilities, text-assisted clustering, and merge_incidents cycle detection.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

from classification.schemas import (
    AuraStreamDecisionPayload,
    ClassificationResult,
    DecisionResult,
    DisasterReportInput,
    LocationModel,
)
from database.async_repository import AsyncDecisionRepository
from geospatial.cluster import (
    EXTENDED_TEXT_RADIUS_METERS,
    TEXT_SIMILARITY_MERGE_THRESHOLD,
    cluster_or_create_incident,
    merge_incidents,
)
from geospatial.geocoder import haversine_meters
from incident_fusion import (
    are_locations_nearby,
    are_reports_close_in_time,
    are_reports_duplicates,
    are_reports_spatiotemporally_related,
    calculate_distance_km,
    calculate_text_similarity,
)
from ingestion.db import Base, build_database_url
from ingestion.models import (
    ClassificationResultRecord,
    DecisionRecord,
    DispatchRoute,
    ExtractedDetails,
    Incident,
    RawReport,
)
from shared.schemas import DispatchStatus, IncidentSchema, IncidentStatus, IncidentType


# ---------------------------------------------------------------------------
# 1. Pure incident_fusion utility tests
# ---------------------------------------------------------------------------

def test_spatiotemporal_and_text_similarity_pure_functions():
    t0 = datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc)

    dist = calculate_distance_km(9.9312, 76.2673, 9.9412, 76.2673)
    assert 1.0 < dist < 1.2
    assert are_locations_nearby(9.9312, 76.2673, 9.9412, 76.2673)
    assert not are_locations_nearby(9.9312, 76.2673, 10.5, 76.2673)

    assert are_reports_close_in_time(t0, t0 + timedelta(hours=1))
    assert not are_reports_close_in_time(t0, t0 + timedelta(hours=3))
    assert are_reports_spatiotemporally_related(
        9.9312, 76.2673, t0,
        9.9412, 76.2673, t0 + timedelta(minutes=45),
    )

    with pytest.raises(ValueError):
        are_reports_close_in_time(datetime(2026, 12, 9, 10, 0), t0)

    sim_high = calculate_text_similarity(
        "Severe flooding reported near Aluva bridge",
        "Severe flooding reported near Aluva bridge area",
    )
    sim_low = calculate_text_similarity(
        "Severe flooding reported near Aluva bridge",
        "Wildfire spotted in Wayanad forest",
    )
    assert sim_high > 0.8
    assert sim_low < 0.5


def test_are_reports_duplicates_supports_pydantic_and_dicts():
    t0 = datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc)
    r1 = DisasterReportInput(
        report_id="R1",
        text="Severe flooding reported near Aluva bridge",
        timestamp=t0,
        location=LocationModel(latitude=10.1004, longitude=76.3570),
    )
    r2_dict = {
        "lat": 10.1020,
        "lon": 76.3575,
        "received_at": t0 + timedelta(minutes=20),
        "text": "Severe flooding reported near Aluva bridge area",
    }
    r3_diff = {
        "lat": 10.1020,
        "lon": 76.3575,
        "received_at": t0 + timedelta(minutes=20),
        "text": "Transformer explosion on MG Road",
    }
    assert are_reports_duplicates(r1, r2_dict) is True
    assert are_reports_duplicates(r1, r3_diff) is False
    assert r1.timestamp is not None and r1.timestamp.tzinfo == timezone.utc


# ---------------------------------------------------------------------------
# 2. Database URL fallback & Alembic 0004 ORM schema tests
# ---------------------------------------------------------------------------

def test_build_database_url_fallback_and_driver_normalization(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("AURASTREAM_DB_HOST", "db.internal")
    monkeypatch.setenv("AURASTREAM_DB_PORT", "5433")
    monkeypatch.setenv("AURASTREAM_DB_NAME", "aurastream_test")
    monkeypatch.setenv("AURASTREAM_DB_USER", "aura_user")
    monkeypatch.setenv("AURASTREAM_DB_PASSWORD", "secret123")

    assert build_database_url(async_driver=True) == (
        "postgresql+asyncpg://aura_user:secret123@db.internal:5433/aurastream_test"
    )
    assert build_database_url(async_driver=False) == (
        "postgresql+psycopg2://aura_user:secret123@db.internal:5433/aurastream_test"
    )

    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@localhost:5432/db")
    assert build_database_url(async_driver=True) == "postgresql+asyncpg://u:p@localhost:5432/db"
    assert build_database_url(async_driver=False) == "postgresql+psycopg2://u:p@localhost:5432/db"


def test_unified_0004_orm_metadata_and_single_base():
    tables = Base.metadata.tables
    assert {"incidents", "classification_results", "decisions", "raw_reports"}.issubset(tables.keys())

    inc_cols = tables["incidents"].c
    assert "incident_code" in inc_cols and inc_cols["incident_code"].nullable is True
    assert "merged_into" in inc_cols and inc_cols["merged_into"].nullable is True

    cls_cols = tables["classification_results"].c
    assert {
        "id",
        "report_id",
        "external_report_id",
        "is_informative",
        "informative_confidence",
        "humanitarian_category",
        "humanitarian_confidence",
        "model_version",
        "created_at",
    }.issubset(cls_cols.keys())
    assert cls_cols["report_id"].nullable is True

    dec_cols = tables["decisions"].c
    assert {
        "id",
        "classification_id",
        "incident_id",
        "suggested_priority",
        "assigned_authority",
        "human_review_required",
        "reason_codes",
        "created_at",
    }.issubset(dec_cols.keys())
    assert dec_cols["incident_id"].nullable is True

    schema = IncidentSchema(
        incident_code="INC-0001",
        incident_type=IncidentType.flood,
        status=IncidentStatus.merged,
        merged_into=uuid.uuid4(),
        centroid_lat=10.1,
        centroid_lon=76.35,
    )
    assert schema.incident_code == "INC-0001"
    assert schema.status == IncidentStatus.merged


# ---------------------------------------------------------------------------
# 3. AsyncDecisionRepository tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_async_decision_repository_save_and_query():
    added_objects: list[object] = []

    mock_session = AsyncMock()
    mock_session.add = MagicMock(side_effect=lambda obj: added_objects.append(obj))

    repo = AsyncDecisionRepository(mock_session)
    payload = AuraStreamDecisionPayload(
        report_id="ext-rep-42",
        classification=ClassificationResult(
            status="predicted",
            predicted_label="injured_or_dead_people",
            confidence=0.91,
            class_probabilities={"injured_or_dead_people": 0.91, "not_humanitarian": 0.03},
            model_version="humanitarian-baseline-v1",
        ),
        decision=DecisionResult(
            suggested_priority="immediate",
            human_review_required=True,
            reason_codes=["CRITICAL_HUMANITARIAN_NEED", "HIGH_CONFIDENCE_CRITICAL"],
            explanation="Urgent casualties",
        ),
    )
    inc_id = uuid.uuid4()
    cls_rec, dec_rec = await repo.save_classification_and_decision(
        payload=payload,
        incident_id=inc_id,
    )

    assert isinstance(cls_rec, ClassificationResultRecord)
    assert isinstance(dec_rec, DecisionRecord)
    assert cls_rec.external_report_id == "ext-rep-42"
    assert cls_rec.report_id is None
    assert cls_rec.is_informative is True
    assert cls_rec.humanitarian_category == "injured_or_dead_people"
    assert cls_rec.humanitarian_confidence == pytest.approx(0.91)
    assert dec_rec.classification_id == cls_rec.id
    assert dec_rec.incident_id == inc_id
    assert dec_rec.suggested_priority == "immediate"
    assert dec_rec.assigned_authority == "medical_and_rescue"
    assert dec_rec.human_review_required is True
    assert len(added_objects) == 2
    assert mock_session.flush.await_count == 2

    # Query latest decision & list_decisions
    latest_res = MagicMock()
    latest_res.scalar_one_or_none.return_value = dec_rec
    list_res = MagicMock()
    list_res.scalars.return_value.all.return_value = [dec_rec]
    mock_session.execute.side_effect = [latest_res, list_res]

    fetched = await repo.get_latest_decision_for_report("ext-rep-42")
    assert fetched is dec_rec
    listed = await repo.list_decisions(priority="immediate", human_review_required=True)
    assert listed == [dec_rec]


# ---------------------------------------------------------------------------
# 4. Text-assisted clustering (750 m when similarity >= 0.65)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_text_assisted_clustering_merges_between_500m_and_750m():
    t0 = datetime(2026, 7, 30, 8, 0, tzinfo=timezone.utc)
    inc_id = uuid.uuid4()
    # Existing incident at Aluva
    existing_inc = Incident(
        id=inc_id,
        incident_type=IncidentType.flood.value,
        status=IncidentStatus.open.value,
        severity_score=6.5,
        district="Ernakulam",
        location_text="Aluva Market",
        centroid_lat=10.1004,
        centroid_lon=76.3570,
        report_count=1,
        people_affected_est=2,
        first_seen_at=t0,
        last_updated_at=t0,
    )
    existing_text = "Periyar flood water entering Aluva market shops and bus stand"

    # Incoming report is ~620 m north of existing_inc (> 500 m, <= 750 m)
    new_lat, new_lon = 10.1060, 76.3570
    dist_m = haversine_meters(existing_inc.centroid_lat, existing_inc.centroid_lon, new_lat, new_lon)
    assert 500.0 < dist_m <= EXTENDED_TEXT_RADIUS_METERS

    def _build_report(text: str) -> tuple[RawReport, ExtractedDetails]:
        rid = uuid.uuid4()
        rep = RawReport(
            id=rid,
            source="telegram",
            source_chat_id="c1",
            source_msg_id=f"m_{rid.hex[:6]}",
            user_hash="uh",
            received_at=t0 + timedelta(minutes=10),
            modality="text",
            text=text,
            lat=new_lat,
            lon=new_lon,
            raw_payload={"text": text},
            status="done",
        )
        ext = ExtractedDetails(
            id=uuid.uuid4(),
            report_id=rid,
            is_report=True,
            incident_type=IncidentType.flood.value,
            location_text="Aluva Market",
            people_affected=5,
            urgency_cues=["submerged"],
            model="qwen2.5:3b",
            prompt_version="v1",
            created_at=t0 + timedelta(minutes=10),
        )
        return rep, ext

    # Case A: Similar text (>= 0.65) -> merges into existing_inc
    rep_similar, ext_similar = _build_report(
        "Periyar flood water entering Aluva market shops and main bus stand"
    )
    assert calculate_text_similarity(rep_similar.text, existing_text) >= TEXT_SIMILARITY_MERGE_THRESHOLD

    session_a = AsyncMock()
    session_a.add = MagicMock()
    r1_primary = MagicMock()
    r1_primary.scalar_one_or_none.return_value = None
    r2_ext = MagicMock()
    r2_ext.scalars.return_value.all.return_value = [existing_inc]
    r3_texts = MagicMock()
    r3_texts.all.return_value = [(inc_id, existing_text)]
    session_a.execute.side_effect = [r1_primary, r2_ext, r3_texts]

    merged_inc, is_new = await cluster_or_create_incident(
        session_a, rep_similar, ext_similar, new_lat, new_lon, "Ernakulam"
    )
    assert is_new is False
    assert merged_inc.id == inc_id
    assert merged_inc.report_count == 2

    # Case B: Dissimilar text (< 0.65) at same 620 m distance -> splits into new incident
    rep_diff, ext_diff = _build_report("Electric pole fallen near railway overbridge")
    assert calculate_text_similarity(rep_diff.text, existing_text) < TEXT_SIMILARITY_MERGE_THRESHOLD

    session_b = AsyncMock()
    session_b.add = MagicMock()
    r1_b = MagicMock()
    r1_b.scalar_one_or_none.return_value = None
    r2_b = MagicMock()
    r2_b.scalars.return_value.all.return_value = [existing_inc]
    r3_b = MagicMock()
    r3_b.all.return_value = [(inc_id, existing_text)]
    session_b.execute.side_effect = [r1_b, r2_b, r3_b]

    split_inc, is_new_split = await cluster_or_create_incident(
        session_b, rep_diff, ext_diff, new_lat, new_lon, "Ernakulam"
    )
    assert is_new_split is True
    assert split_inc.id != inc_id


# ---------------------------------------------------------------------------
# 5. merge_incidents & cycle detection tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_merge_incidents_relinks_recalculates_and_blocks_cycles():
    t0 = datetime(2026, 7, 30, 9, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(minutes=15)

    target = Incident(
        id=uuid.uuid4(),
        incident_code="INC-0001",
        incident_type=IncidentType.flood.value,
        status=IncidentStatus.open.value,
        severity_score=6.8,
        district="Ernakulam",
        location_text="Aluva",
        centroid_lat=10.1000,
        centroid_lon=76.3500,
        report_count=2,
        people_affected_est=4,
        first_seen_at=t0,
        last_updated_at=t0,
    )
    source = Incident(
        id=uuid.uuid4(),
        incident_code="INC-0002",
        incident_type=IncidentType.flood.value,
        status=IncidentStatus.open.value,
        severity_score=7.4,
        district="Ernakulam",
        location_text="Aluva Bridge",
        centroid_lat=10.1060,
        centroid_lon=76.3560,
        report_count=1,
        people_affected_est=7,
        first_seen_at=t1,
        last_updated_at=t1,
    )

    shared_resource_id = uuid.uuid4()
    unique_resource_id = uuid.uuid4()

    rep_from_source = RawReport(
        id=uuid.uuid4(),
        source="x",
        source_chat_id="c1",
        source_msg_id="m1",
        user_hash="u1",
        received_at=t1,
        modality="text",
        text="Water rising at Aluva Bridge",
        raw_payload={},
        status="done",
        incident_id=source.id,
    )
    dup_route = DispatchRoute(
        id=uuid.uuid4(),
        incident_id=source.id,
        resource_id=shared_resource_id,
        distance_meters=1200.0,
        eta_seconds=120.0,
        route_geojson={"type": "LineString", "coordinates": []},
        status=DispatchStatus.recommended.value,
    )
    unique_route = DispatchRoute(
        id=uuid.uuid4(),
        incident_id=source.id,
        resource_id=unique_resource_id,
        distance_meters=2500.0,
        eta_seconds=240.0,
        route_geojson={"type": "LineString", "coordinates": []},
        status=DispatchStatus.recommended.value,
    )
    dec_from_source = DecisionRecord(
        id=uuid.uuid4(),
        classification_id=uuid.uuid4(),
        incident_id=source.id,
        suggested_priority="high",
        assigned_authority="operator_review",
        human_review_required=True,
        reason_codes=["CRITICAL_HUMANITARIAN_NEED"],
    )

    store = {target.id: target, source.id: source}

    mock_session = AsyncMock()
    mock_session.get = AsyncMock(side_effect=lambda _model, obj_id: store.get(obj_id))

    res_reports = MagicMock()
    res_reports.scalars.return_value.all.return_value = [rep_from_source]
    res_target_res_ids = MagicMock()
    res_target_res_ids.scalars.return_value.all.return_value = [shared_resource_id]
    res_source_routes = MagicMock()
    res_source_routes.scalars.return_value.all.return_value = [dup_route, unique_route]
    res_source_decisions = MagicMock()
    res_source_decisions.scalars.return_value.all.return_value = [dec_from_source]

    mock_session.execute.side_effect = [
        res_reports,
        res_target_res_ids,
        res_source_routes,
        res_source_decisions,
    ]

    merged_target = await merge_incidents(mock_session, source.id, target.id)
    assert merged_target is target
    assert target.report_count == 3
    assert target.people_affected_est == 7
    assert target.centroid_lat == pytest.approx((10.1000 * 2 + 10.1060) / 3)
    assert target.centroid_lon == pytest.approx((76.3500 * 2 + 76.3560) / 3)
    assert target.severity_score >= 7.4
    assert source.status == IncidentStatus.merged.value
    assert source.merged_into == target.id
    assert rep_from_source.incident_id == target.id
    assert unique_route.incident_id == target.id
    assert dec_from_source.incident_id == target.id
    mock_session.delete.assert_awaited_once_with(dup_route)

    # Self-merge rejected
    with pytest.raises(ValueError, match="itself"):
        await merge_incidents(mock_session, target.id, target.id)

    # Already-merged source rejected
    with pytest.raises(ValueError, match="already merged"):
        await merge_incidents(mock_session, source.id, target.id)

    # Ancestry cycle rejected (merging A into B when B.merged_into -> C -> A)
    inc_a = Incident(
        id=uuid.uuid4(),
        incident_type=IncidentType.flood.value,
        status=IncidentStatus.open.value,
        centroid_lat=10.0,
        centroid_lon=76.0,
    )
    inc_c = Incident(
        id=uuid.uuid4(),
        incident_type=IncidentType.flood.value,
        status=IncidentStatus.merged.value,
        merged_into=inc_a.id,
        centroid_lat=10.0,
        centroid_lon=76.0,
    )
    inc_b = Incident(
        id=uuid.uuid4(),
        incident_type=IncidentType.flood.value,
        status=IncidentStatus.open.value,
        merged_into=inc_c.id,
        centroid_lat=10.0,
        centroid_lon=76.0,
    )
    cycle_store = {inc_a.id: inc_a, inc_b.id: inc_b, inc_c.id: inc_c}
    cycle_session = AsyncMock()
    cycle_session.get = AsyncMock(side_effect=lambda _model, obj_id: cycle_store.get(obj_id))

    with pytest.raises(ValueError, match="cycle"):
        await merge_incidents(cycle_session, inc_a.id, inc_b.id)
