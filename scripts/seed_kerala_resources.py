"""
scripts/seed_kerala_resources.py — Idempotent Kerala emergency resource seeder.

Seeds 33 geographically accurate emergency resources across Kerala
(focusing on Thiruvananthapuram, Kottayam, Ernakulam, Idukki, and Wayanad)
into the `emergency_resources` table.

Usage:
  python -m scripts.seed_kerala_resources
  python -m scripts.seed_kerala_resources --refresh
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault(
    "DATABASE_URL",
    "postgresql+asyncpg://aura:aura_secret@localhost:5432/aurastream",
)

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert

from ingestion.db import close_engine, get_session
from ingestion.models import EmergencyResource, geography_point
from shared.schemas import EmergencyResourceSchema, ResourceType

KERALA_LAT_MIN, KERALA_LAT_MAX = 8.2, 12.8
KERALA_LON_MIN, KERALA_LON_MAX = 74.8, 77.4

KERALA_RESOURCES: list[dict] = [
    # ------------------------------------------------------------------
    # Thiruvananthapuram
    # ------------------------------------------------------------------
    {
        "name": "Govt Medical College & Hospital Thiruvananthapuram",
        "resource_type": ResourceType.hospital,
        "district": "Thiruvananthapuram",
        "lat": 8.5236,
        "lon": 76.9284,
        "total_units": 12,
        "available_units": 12,
        "contact_phone": "+91-471-2528300",
    },
    {
        "name": "General Hospital Thiruvananthapuram",
        "resource_type": ResourceType.hospital,
        "district": "Thiruvananthapuram",
        "lat": 8.5037,
        "lon": 76.9436,
        "total_units": 8,
        "available_units": 8,
        "contact_phone": "+91-471-2307874",
    },
    {
        "name": "Taluk Headquarters Hospital Neyyattinkara",
        "resource_type": ResourceType.hospital,
        "district": "Thiruvananthapuram",
        "lat": 8.4017,
        "lon": 77.0871,
        "total_units": 5,
        "available_units": 5,
        "contact_phone": "+91-471-2222274",
    },
    {
        "name": "Kerala Fire & Rescue Station Chenkalchoola",
        "resource_type": ResourceType.fire_station,
        "district": "Thiruvananthapuram",
        "lat": 8.4888,
        "lon": 76.9532,
        "total_units": 6,
        "available_units": 6,
        "contact_phone": "+91-471-2332101",
    },
    {
        "name": "Kerala Fire & Rescue Station Kazhakkoottam",
        "resource_type": ResourceType.fire_station,
        "district": "Thiruvananthapuram",
        "lat": 8.5686,
        "lon": 76.8732,
        "total_units": 4,
        "available_units": 4,
        "contact_phone": "+91-471-2412101",
    },
    {
        "name": "Thiruvananthapuram City Police Control Room",
        "resource_type": ResourceType.police,
        "district": "Thiruvananthapuram",
        "lat": 8.4979,
        "lon": 76.9602,
        "total_units": 10,
        "available_units": 10,
        "contact_phone": "+91-471-2331843",
    },
    {
        "name": "NDRF 4th Bn Regional Response Centre Thiruvananthapuram",
        "resource_type": ResourceType.ndrf_hub,
        "district": "Thiruvananthapuram",
        "lat": 8.5268,
        "lon": 76.9035,
        "total_units": 4,
        "available_units": 4,
        "contact_phone": "+91-471-2364424",
    },
    # ------------------------------------------------------------------
    # Kottayam
    # ------------------------------------------------------------------
    {
        "name": "Govt Medical College & Hospital Kottayam",
        "resource_type": ResourceType.hospital,
        "district": "Kottayam",
        "lat": 9.6177,
        "lon": 76.5173,
        "total_units": 10,
        "available_units": 10,
        "contact_phone": "+91-481-2597311",
    },
    {
        "name": "General Hospital Kottayam",
        "resource_type": ResourceType.hospital,
        "district": "Kottayam",
        "lat": 9.5892,
        "lon": 76.5256,
        "total_units": 6,
        "available_units": 6,
        "contact_phone": "+91-481-2563611",
    },
    {
        "name": "Taluk Headquarters Hospital Pala",
        "resource_type": ResourceType.hospital,
        "district": "Kottayam",
        "lat": 9.7115,
        "lon": 76.6838,
        "total_units": 4,
        "available_units": 4,
        "contact_phone": "+91-482-2212352",
    },
    {
        "name": "Kerala Fire & Rescue Station Kottayam",
        "resource_type": ResourceType.fire_station,
        "district": "Kottayam",
        "lat": 9.5968,
        "lon": 76.5293,
        "total_units": 5,
        "available_units": 5,
        "contact_phone": "+91-481-2567444",
    },
    {
        "name": "Kerala Fire & Rescue Station Pala",
        "resource_type": ResourceType.fire_station,
        "district": "Kottayam",
        "lat": 9.7102,
        "lon": 76.6814,
        "total_units": 3,
        "available_units": 3,
        "contact_phone": "+91-482-2212101",
    },
    {
        "name": "Kottayam District Police Control Room",
        "resource_type": ResourceType.police,
        "district": "Kottayam",
        "lat": 9.5855,
        "lon": 76.5305,
        "total_units": 8,
        "available_units": 8,
        "contact_phone": "+91-481-2564700",
    },
    # ------------------------------------------------------------------
    # Ernakulam
    # ------------------------------------------------------------------
    {
        "name": "General Hospital Ernakulam",
        "resource_type": ResourceType.hospital,
        "district": "Ernakulam",
        "lat": 9.9746,
        "lon": 76.2804,
        "total_units": 10,
        "available_units": 10,
        "contact_phone": "+91-484-2360002",
    },
    {
        "name": "Govt Medical College Hospital Ernakulam Kalamassery",
        "resource_type": ResourceType.hospital,
        "district": "Ernakulam",
        "lat": 10.0558,
        "lon": 76.3428,
        "total_units": 10,
        "available_units": 10,
        "contact_phone": "+91-484-2754000",
    },
    {
        "name": "Taluk Headquarters Hospital Aluva",
        "resource_type": ResourceType.hospital,
        "district": "Ernakulam",
        "lat": 10.1062,
        "lon": 76.3554,
        "total_units": 5,
        "available_units": 5,
        "contact_phone": "+91-484-2624040",
    },
    {
        "name": "Kerala Fire & Rescue Station Gandhi Nagar",
        "resource_type": ResourceType.fire_station,
        "district": "Ernakulam",
        "lat": 9.9718,
        "lon": 76.2981,
        "total_units": 6,
        "available_units": 6,
        "contact_phone": "+91-484-2205101",
    },
    {
        "name": "Kerala Fire & Rescue Station Aluva",
        "resource_type": ResourceType.fire_station,
        "district": "Ernakulam",
        "lat": 10.1076,
        "lon": 76.3516,
        "total_units": 4,
        "available_units": 4,
        "contact_phone": "+91-484-2624101",
    },
    {
        "name": "Kochi City Police Control Room",
        "resource_type": ResourceType.police,
        "district": "Ernakulam",
        "lat": 9.9803,
        "lon": 76.2768,
        "total_units": 10,
        "available_units": 10,
        "contact_phone": "+91-484-2359200",
    },
    {
        "name": "NDRF Regional Response Hub Kochi",
        "resource_type": ResourceType.ndrf_hub,
        "district": "Ernakulam",
        "lat": 9.9562,
        "lon": 76.2683,
        "total_units": 5,
        "available_units": 5,
        "contact_phone": "+91-484-2668100",
    },
    # ------------------------------------------------------------------
    # Idukki
    # ------------------------------------------------------------------
    {
        "name": "Idukki District Hospital Painavu",
        "resource_type": ResourceType.hospital,
        "district": "Idukki",
        "lat": 9.8495,
        "lon": 76.9472,
        "total_units": 6,
        "available_units": 6,
        "contact_phone": "+91-4862-232274",
    },
    {
        "name": "Taluk Headquarters Hospital Thodupuzha",
        "resource_type": ResourceType.hospital,
        "district": "Idukki",
        "lat": 9.8959,
        "lon": 76.7184,
        "total_units": 5,
        "available_units": 5,
        "contact_phone": "+91-4862-222630",
    },
    {
        "name": "General Hospital Munnar",
        "resource_type": ResourceType.hospital,
        "district": "Idukki",
        "lat": 10.0889,
        "lon": 77.0595,
        "total_units": 4,
        "available_units": 4,
        "contact_phone": "+91-4865-230270",
    },
    {
        "name": "Kerala Fire & Rescue Station Idukki",
        "resource_type": ResourceType.fire_station,
        "district": "Idukki",
        "lat": 9.8520,
        "lon": 76.9425,
        "total_units": 4,
        "available_units": 4,
        "contact_phone": "+91-4862-232101",
    },
    {
        "name": "Kerala Fire & Rescue Station Thodupuzha",
        "resource_type": ResourceType.fire_station,
        "district": "Idukki",
        "lat": 9.8942,
        "lon": 76.7155,
        "total_units": 4,
        "available_units": 4,
        "contact_phone": "+91-4862-222101",
    },
    {
        "name": "Kerala Fire & Rescue Station Munnar",
        "resource_type": ResourceType.fire_station,
        "district": "Idukki",
        "lat": 10.0856,
        "lon": 77.0622,
        "total_units": 3,
        "available_units": 3,
        "contact_phone": "+91-4865-230101",
    },
    {
        "name": "Idukki District Police Control Room",
        "resource_type": ResourceType.police,
        "district": "Idukki",
        "lat": 9.8472,
        "lon": 76.9448,
        "total_units": 7,
        "available_units": 7,
        "contact_phone": "+91-4862-233006",
    },
    # ------------------------------------------------------------------
    # Wayanad
    # ------------------------------------------------------------------
    {
        "name": "Wayanad District Hospital Mananthavady",
        "resource_type": ResourceType.hospital,
        "district": "Wayanad",
        "lat": 11.8014,
        "lon": 76.0044,
        "total_units": 7,
        "available_units": 7,
        "contact_phone": "+91-4935-240264",
    },
    {
        "name": "General Hospital Kalpetta",
        "resource_type": ResourceType.hospital,
        "district": "Wayanad",
        "lat": 11.6085,
        "lon": 76.0830,
        "total_units": 6,
        "available_units": 6,
        "contact_phone": "+91-4936-202654",
    },
    {
        "name": "Taluk Headquarters Hospital Sulthan Bathery",
        "resource_type": ResourceType.hospital,
        "district": "Wayanad",
        "lat": 11.6634,
        "lon": 76.2572,
        "total_units": 5,
        "available_units": 5,
        "contact_phone": "+91-4936-220264",
    },
    {
        "name": "Kerala Fire & Rescue Station Kalpetta",
        "resource_type": ResourceType.fire_station,
        "district": "Wayanad",
        "lat": 11.6104,
        "lon": 76.0852,
        "total_units": 4,
        "available_units": 4,
        "contact_phone": "+91-4936-202101",
    },
    {
        "name": "Kerala Fire & Rescue Station Mananthavady",
        "resource_type": ResourceType.fire_station,
        "district": "Wayanad",
        "lat": 11.8002,
        "lon": 76.0075,
        "total_units": 3,
        "available_units": 3,
        "contact_phone": "+91-4935-240101",
    },
    {
        "name": "Wayanad District Police Control Room",
        "resource_type": ResourceType.police,
        "district": "Wayanad",
        "lat": 11.6122,
        "lon": 76.0818,
        "total_units": 6,
        "available_units": 6,
        "contact_phone": "+91-4936-202522",
    },
    {
        "name": "NDRF Forward Staging Hub Wayanad",
        "resource_type": ResourceType.ndrf_hub,
        "district": "Wayanad",
        "lat": 11.5847,
        "lon": 76.1154,
        "total_units": 4,
        "available_units": 4,
        "contact_phone": "+91-4936-204112",
    },
]


def validate_kerala_resources(raw_records: list[dict] | None = None) -> list[EmergencyResourceSchema]:
    """Validate all seed records with Pydantic v2 and verify Kerala bounding box."""
    records = raw_records if raw_records is not None else KERALA_RESOURCES
    validated: list[EmergencyResourceSchema] = []
    for rec in records:
        schema = EmergencyResourceSchema(**rec)
        if not (KERALA_LAT_MIN <= schema.lat <= KERALA_LAT_MAX):
            raise ValueError(f"Latitude out of Kerala bounds for {schema.name}: {schema.lat}")
        if not (KERALA_LON_MIN <= schema.lon <= KERALA_LON_MAX):
            raise ValueError(f"Longitude out of Kerala bounds for {schema.name}: {schema.lon}")
        validated.append(schema)
    return validated


async def seed_kerala_resources(refresh: bool = False) -> tuple[int, int]:
    """
    Idempotently seed Kerala emergency resources into PostgreSQL.

    Returns (affected_rows, total_rows_in_db).
    """
    resources = validate_kerala_resources()
    affected = 0

    async with get_session() as session:
        for res in resources:
            values = {
                "id": res.id,
                "name": res.name,
                "resource_type": res.resource_type.value,
                "district": res.district,
                "lat": res.lat,
                "lon": res.lon,
                "geom": geography_point(res.lat, res.lon),
                "total_units": res.total_units,
                "available_units": res.available_units,
                "contact_phone": res.contact_phone,
                "is_active": res.is_active,
            }
            stmt = pg_insert(EmergencyResource).values(**values)
            if refresh:
                stmt = stmt.on_conflict_do_update(
                    constraint="uq_emergency_resources_name_district",
                    set_={
                        "resource_type": stmt.excluded.resource_type,
                        "lat": stmt.excluded.lat,
                        "lon": stmt.excluded.lon,
                        "geom": stmt.excluded.geom,
                        "total_units": stmt.excluded.total_units,
                        "available_units": stmt.excluded.available_units,
                        "contact_phone": stmt.excluded.contact_phone,
                        "is_active": stmt.excluded.is_active,
                    },
                )
            else:
                stmt = stmt.on_conflict_do_nothing(
                    constraint="uq_emergency_resources_name_district"
                )
            result = await session.execute(stmt.returning(EmergencyResource.id))
            if result.scalar_one_or_none() is not None:
                affected += 1

        total_in_db = (
            await session.execute(select(func.count()).select_from(EmergencyResource))
        ).scalar_one()

    return affected, int(total_in_db)


def main() -> None:
    if sys.platform == "win32":
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Seed Kerala emergency resources into PostGIS.")
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Update coordinates, units, and contact info for existing resources.",
    )
    args = parser.parse_args()

    async def _run() -> None:
        try:
            affected, total = await seed_kerala_resources(refresh=args.refresh)
            action = "Upserted" if args.refresh else "Inserted"
            print(f"[seed_kerala_resources] {action} {affected} resource(s); total in DB: {total}")
        finally:
            await close_engine()

    asyncio.run(_run())


if __name__ == "__main__":
    main()
