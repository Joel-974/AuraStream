"""
scripts/seed_kerala_resources.py — Idempotent Kerala emergency resource seeder.

Seeds 95+ geographically accurate emergency resources across all 14 districts
of Kerala (hospitals, fire & rescue stations, police stations, and NDRF/SDRF hubs)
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
    {
        "name": "Taluk Headquarters Hospital Attingal",
        "resource_type": ResourceType.hospital,
        "district": "Thiruvananthapuram",
        "lat": 8.6976,
        "lon": 76.8152,
        "total_units": 5,
        "available_units": 5,
        "contact_phone": "+91-470-2622274",
    },
    {
        "name": "Taluk Hospital Nedumangad",
        "resource_type": ResourceType.hospital,
        "district": "Thiruvananthapuram",
        "lat": 8.6028,
        "lon": 77.0012,
        "total_units": 4,
        "available_units": 4,
        "contact_phone": "+91-472-2812274",
    },
    {
        "name": "Kerala Fire & Rescue Station Attingal",
        "resource_type": ResourceType.fire_station,
        "district": "Thiruvananthapuram",
        "lat": 8.6951,
        "lon": 76.8178,
        "total_units": 3,
        "available_units": 3,
        "contact_phone": "+91-470-2622101",
    },
    {
        "name": "Neyyattinkara Police Station",
        "resource_type": ResourceType.police,
        "district": "Thiruvananthapuram",
        "lat": 8.4025,
        "lon": 77.0846,
        "total_units": 6,
        "available_units": 6,
        "contact_phone": "+91-471-2222200",
    },
    # ------------------------------------------------------------------
    # Kollam
    # ------------------------------------------------------------------
    {
        "name": "District Hospital Kollam",
        "resource_type": ResourceType.hospital,
        "district": "Kollam",
        "lat": 8.8879,
        "lon": 76.5916,
        "total_units": 8,
        "available_units": 8,
        "contact_phone": "+91-474-2742774",
    },
    {
        "name": "Govt Medical College Hospital Parippally",
        "resource_type": ResourceType.hospital,
        "district": "Kollam",
        "lat": 8.8143,
        "lon": 76.7574,
        "total_units": 10,
        "available_units": 10,
        "contact_phone": "+91-474-2572572",
    },
    {
        "name": "Taluk Headquarters Hospital Karunagappally",
        "resource_type": ResourceType.hospital,
        "district": "Kollam",
        "lat": 9.0554,
        "lon": 76.5357,
        "total_units": 5,
        "available_units": 5,
        "contact_phone": "+91-476-2620274",
    },
    {
        "name": "Taluk Headquarters Hospital Kottarakkara",
        "resource_type": ResourceType.hospital,
        "district": "Kollam",
        "lat": 9.0008,
        "lon": 76.7745,
        "total_units": 5,
        "available_units": 5,
        "contact_phone": "+91-474-2454274",
    },
    {
        "name": "Taluk Headquarters Hospital Punalur",
        "resource_type": ResourceType.hospital,
        "district": "Kollam",
        "lat": 9.0176,
        "lon": 76.9254,
        "total_units": 5,
        "available_units": 5,
        "contact_phone": "+91-475-2222274",
    },
    {
        "name": "Kerala Fire & Rescue Station Chinnakada Kollam",
        "resource_type": ResourceType.fire_station,
        "district": "Kollam",
        "lat": 8.8842,
        "lon": 76.5974,
        "total_units": 5,
        "available_units": 5,
        "contact_phone": "+91-474-2742101",
    },
    {
        "name": "Kerala Fire & Rescue Station Karunagappally",
        "resource_type": ResourceType.fire_station,
        "district": "Kollam",
        "lat": 9.0582,
        "lon": 76.5331,
        "total_units": 3,
        "available_units": 3,
        "contact_phone": "+91-476-2620101",
    },
    {
        "name": "Kerala Fire & Rescue Station Kottarakkara",
        "resource_type": ResourceType.fire_station,
        "district": "Kollam",
        "lat": 9.0029,
        "lon": 76.7768,
        "total_units": 3,
        "available_units": 3,
        "contact_phone": "+91-474-2454101",
    },
    {
        "name": "Kollam City Police Control Room",
        "resource_type": ResourceType.police,
        "district": "Kollam",
        "lat": 8.8913,
        "lon": 76.5844,
        "total_units": 8,
        "available_units": 8,
        "contact_phone": "+91-474-2764422",
    },
    {
        "name": "Karunagappally Police Station",
        "resource_type": ResourceType.police,
        "district": "Kollam",
        "lat": 9.0539,
        "lon": 76.5349,
        "total_units": 5,
        "available_units": 5,
        "contact_phone": "+91-476-2620220",
    },
    # ------------------------------------------------------------------
    # Pathanamthitta
    # ------------------------------------------------------------------
    {
        "name": "General Hospital Pathanamthitta",
        "resource_type": ResourceType.hospital,
        "district": "Pathanamthitta",
        "lat": 9.2648,
        "lon": 76.7870,
        "total_units": 7,
        "available_units": 7,
        "contact_phone": "+91-468-2222364",
    },
    {
        "name": "General Hospital Adoor",
        "resource_type": ResourceType.hospital,
        "district": "Pathanamthitta",
        "lat": 9.1528,
        "lon": 76.7318,
        "total_units": 5,
        "available_units": 5,
        "contact_phone": "+91-4734-224274",
    },
    {
        "name": "Taluk Headquarters Hospital Thiruvalla",
        "resource_type": ResourceType.hospital,
        "district": "Pathanamthitta",
        "lat": 9.3834,
        "lon": 76.5740,
        "total_units": 5,
        "available_units": 5,
        "contact_phone": "+91-469-2602274",
    },
    {
        "name": "Kerala Fire & Rescue Station Pathanamthitta",
        "resource_type": ResourceType.fire_station,
        "district": "Pathanamthitta",
        "lat": 9.2654,
        "lon": 76.7846,
        "total_units": 4,
        "available_units": 4,
        "contact_phone": "+91-468-2222101",
    },
    {
        "name": "Kerala Fire & Rescue Station Adoor",
        "resource_type": ResourceType.fire_station,
        "district": "Pathanamthitta",
        "lat": 9.1552,
        "lon": 76.7294,
        "total_units": 3,
        "available_units": 3,
        "contact_phone": "+91-4734-224101",
    },
    {
        "name": "Pathanamthitta District Police Control Room",
        "resource_type": ResourceType.police,
        "district": "Pathanamthitta",
        "lat": 9.2672,
        "lon": 76.7862,
        "total_units": 6,
        "available_units": 6,
        "contact_phone": "+91-468-2222226",
    },
    {
        "name": "SDRF South-Central Staging Hub Pathanamthitta",
        "resource_type": ResourceType.ndrf_hub,
        "district": "Pathanamthitta",
        "lat": 9.2810,
        "lon": 76.8140,
        "total_units": 3,
        "available_units": 3,
        "contact_phone": "+91-468-2321100",
    },
    # ------------------------------------------------------------------
    # Alappuzha
    # ------------------------------------------------------------------
    {
        "name": "Govt TD Medical College Hospital Vandanam Alappuzha",
        "resource_type": ResourceType.hospital,
        "district": "Alappuzha",
        "lat": 9.4184,
        "lon": 76.3422,
        "total_units": 10,
        "available_units": 10,
        "contact_phone": "+91-477-2282015",
    },
    {
        "name": "General Hospital Alappuzha",
        "resource_type": ResourceType.hospital,
        "district": "Alappuzha",
        "lat": 9.4932,
        "lon": 76.3347,
        "total_units": 7,
        "available_units": 7,
        "contact_phone": "+91-477-2253324",
    },
    {
        "name": "Taluk Headquarters Hospital Kayamkulam",
        "resource_type": ResourceType.hospital,
        "district": "Alappuzha",
        "lat": 9.1746,
        "lon": 76.5015,
        "total_units": 5,
        "available_units": 5,
        "contact_phone": "+91-479-2442274",
    },
    {
        "name": "District Hospital Chengannur",
        "resource_type": ResourceType.hospital,
        "district": "Alappuzha",
        "lat": 9.3154,
        "lon": 76.6122,
        "total_units": 5,
        "available_units": 5,
        "contact_phone": "+91-479-2452274",
    },
    {
        "name": "Kerala Fire & Rescue Station Alappuzha",
        "resource_type": ResourceType.fire_station,
        "district": "Alappuzha",
        "lat": 9.4981,
        "lon": 76.3388,
        "total_units": 4,
        "available_units": 4,
        "contact_phone": "+91-477-2251101",
    },
    {
        "name": "Kerala Fire & Rescue Station Kayamkulam",
        "resource_type": ResourceType.fire_station,
        "district": "Alappuzha",
        "lat": 9.1765,
        "lon": 76.5032,
        "total_units": 3,
        "available_units": 3,
        "contact_phone": "+91-479-2442101",
    },
    {
        "name": "Alappuzha District Police Control Room",
        "resource_type": ResourceType.police,
        "district": "Alappuzha",
        "lat": 9.4910,
        "lon": 76.3315,
        "total_units": 7,
        "available_units": 7,
        "contact_phone": "+91-477-2251166",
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
    {
        "name": "Taluk Headquarters Hospital Changanassery",
        "resource_type": ResourceType.hospital,
        "district": "Kottayam",
        "lat": 9.4426,
        "lon": 76.5382,
        "total_units": 5,
        "available_units": 5,
        "contact_phone": "+91-481-2420274",
    },
    {
        "name": "Kerala Fire & Rescue Station Changanassery",
        "resource_type": ResourceType.fire_station,
        "district": "Kottayam",
        "lat": 9.4441,
        "lon": 76.5415,
        "total_units": 3,
        "available_units": 3,
        "contact_phone": "+91-481-2420101",
    },
    {
        "name": "Changanassery Police Station",
        "resource_type": ResourceType.police,
        "district": "Kottayam",
        "lat": 9.4460,
        "lon": 76.5364,
        "total_units": 5,
        "available_units": 5,
        "contact_phone": "+91-481-2420200",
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
    {
        "name": "General Hospital Muvattupuzha",
        "resource_type": ResourceType.hospital,
        "district": "Ernakulam",
        "lat": 9.9889,
        "lon": 76.5784,
        "total_units": 6,
        "available_units": 6,
        "contact_phone": "+91-485-2832274",
    },
    {
        "name": "Taluk Headquarters Hospital Perumbavoor",
        "resource_type": ResourceType.hospital,
        "district": "Ernakulam",
        "lat": 10.1154,
        "lon": 76.4769,
        "total_units": 5,
        "available_units": 5,
        "contact_phone": "+91-484-2522274",
    },
    {
        "name": "Kerala Fire & Rescue Station Perumbavoor",
        "resource_type": ResourceType.fire_station,
        "district": "Ernakulam",
        "lat": 10.1128,
        "lon": 76.4742,
        "total_units": 4,
        "available_units": 4,
        "contact_phone": "+91-484-2522101",
    },
    {
        "name": "Kerala Fire & Rescue Station Muvattupuzha",
        "resource_type": ResourceType.fire_station,
        "district": "Ernakulam",
        "lat": 9.9862,
        "lon": 76.5761,
        "total_units": 3,
        "available_units": 3,
        "contact_phone": "+91-485-2832101",
    },
    {
        "name": "Aluva East Police Station",
        "resource_type": ResourceType.police,
        "district": "Ernakulam",
        "lat": 10.1052,
        "lon": 76.3532,
        "total_units": 6,
        "available_units": 6,
        "contact_phone": "+91-484-2624200",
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
    {
        "name": "Taluk Headquarters Hospital Adimali",
        "resource_type": ResourceType.hospital,
        "district": "Idukki",
        "lat": 10.0145,
        "lon": 76.9562,
        "total_units": 4,
        "available_units": 4,
        "contact_phone": "+91-4864-222274",
    },
    {
        "name": "Kerala Fire & Rescue Station Kattappana",
        "resource_type": ResourceType.fire_station,
        "district": "Idukki",
        "lat": 9.7544,
        "lon": 77.1146,
        "total_units": 3,
        "available_units": 3,
        "contact_phone": "+91-4868-272101",
    },
    {
        "name": "SDRF Mountain Rescue Hub Idukki",
        "resource_type": ResourceType.ndrf_hub,
        "district": "Idukki",
        "lat": 9.8512,
        "lon": 76.9491,
        "total_units": 3,
        "available_units": 3,
        "contact_phone": "+91-4862-233100",
    },
    # ------------------------------------------------------------------
    # Thrissur
    # ------------------------------------------------------------------
    {
        "name": "Govt Medical College Hospital Thrissur",
        "resource_type": ResourceType.hospital,
        "district": "Thrissur",
        "lat": 10.6148,
        "lon": 76.1972,
        "total_units": 12,
        "available_units": 12,
        "contact_phone": "+91-487-2200310",
    },
    {
        "name": "General Hospital Thrissur",
        "resource_type": ResourceType.hospital,
        "district": "Thrissur",
        "lat": 10.5256,
        "lon": 76.2116,
        "total_units": 8,
        "available_units": 8,
        "contact_phone": "+91-487-2426774",
    },
    {
        "name": "Taluk Headquarters Hospital Chalakudy",
        "resource_type": ResourceType.hospital,
        "district": "Thrissur",
        "lat": 10.3072,
        "lon": 76.3318,
        "total_units": 5,
        "available_units": 5,
        "contact_phone": "+91-480-2701274",
    },
    {
        "name": "General Hospital Irinjalakuda",
        "resource_type": ResourceType.hospital,
        "district": "Thrissur",
        "lat": 10.3446,
        "lon": 76.2112,
        "total_units": 5,
        "available_units": 5,
        "contact_phone": "+91-480-2825274",
    },
    {
        "name": "Kerala Fire & Rescue Station Thrissur",
        "resource_type": ResourceType.fire_station,
        "district": "Thrissur",
        "lat": 10.5231,
        "lon": 76.2164,
        "total_units": 5,
        "available_units": 5,
        "contact_phone": "+91-487-2422101",
    },
    {
        "name": "Kerala Fire & Rescue Station Chalakudy",
        "resource_type": ResourceType.fire_station,
        "district": "Thrissur",
        "lat": 10.3086,
        "lon": 76.3342,
        "total_units": 3,
        "available_units": 3,
        "contact_phone": "+91-480-2701101",
    },
    {
        "name": "Kerala Fire & Rescue Station Irinjalakuda",
        "resource_type": ResourceType.fire_station,
        "district": "Thrissur",
        "lat": 10.3462,
        "lon": 76.2136,
        "total_units": 3,
        "available_units": 3,
        "contact_phone": "+91-480-2825101",
    },
    {
        "name": "Thrissur City Police Control Room",
        "resource_type": ResourceType.police,
        "district": "Thrissur",
        "lat": 10.5284,
        "lon": 76.2145,
        "total_units": 9,
        "available_units": 9,
        "contact_phone": "+91-487-2424193",
    },
    {
        "name": "NDRF Central Kerala Staging Hub Thrissur",
        "resource_type": ResourceType.ndrf_hub,
        "district": "Thrissur",
        "lat": 10.5512,
        "lon": 76.2240,
        "total_units": 4,
        "available_units": 4,
        "contact_phone": "+91-487-2321100",
    },
    # ------------------------------------------------------------------
    # Palakkad
    # ------------------------------------------------------------------
    {
        "name": "District Hospital Palakkad",
        "resource_type": ResourceType.hospital,
        "district": "Palakkad",
        "lat": 10.7746,
        "lon": 76.6512,
        "total_units": 8,
        "available_units": 8,
        "contact_phone": "+91-491-2533274",
    },
    {
        "name": "Taluk Headquarters Hospital Ottapalam",
        "resource_type": ResourceType.hospital,
        "district": "Palakkad",
        "lat": 10.7712,
        "lon": 76.3778,
        "total_units": 5,
        "available_units": 5,
        "contact_phone": "+91-466-2244274",
    },
    {
        "name": "Taluk Hospital Mannarkkad",
        "resource_type": ResourceType.hospital,
        "district": "Palakkad",
        "lat": 10.9932,
        "lon": 76.4628,
        "total_units": 4,
        "available_units": 4,
        "contact_phone": "+91-4924-222274",
    },
    {
        "name": "Kerala Fire & Rescue Station Palakkad",
        "resource_type": ResourceType.fire_station,
        "district": "Palakkad",
        "lat": 10.7768,
        "lon": 76.6544,
        "total_units": 4,
        "available_units": 4,
        "contact_phone": "+91-491-2544101",
    },
    {
        "name": "Kerala Fire & Rescue Station Ottapalam",
        "resource_type": ResourceType.fire_station,
        "district": "Palakkad",
        "lat": 10.7734,
        "lon": 76.3792,
        "total_units": 3,
        "available_units": 3,
        "contact_phone": "+91-466-2244101",
    },
    {
        "name": "Palakkad District Police Control Room",
        "resource_type": ResourceType.police,
        "district": "Palakkad",
        "lat": 10.7728,
        "lon": 76.6566,
        "total_units": 7,
        "available_units": 7,
        "contact_phone": "+91-491-2522340",
    },
    # ------------------------------------------------------------------
    # Malappuram
    # ------------------------------------------------------------------
    {
        "name": "Govt Medical College Hospital Manjeri",
        "resource_type": ResourceType.hospital,
        "district": "Malappuram",
        "lat": 11.1194,
        "lon": 76.1228,
        "total_units": 10,
        "available_units": 10,
        "contact_phone": "+91-483-2766425",
    },
    {
        "name": "District Hospital Tirur",
        "resource_type": ResourceType.hospital,
        "district": "Malappuram",
        "lat": 10.9168,
        "lon": 75.9242,
        "total_units": 6,
        "available_units": 6,
        "contact_phone": "+91-494-2422274",
    },
    {
        "name": "District Hospital Perinthalmanna",
        "resource_type": ResourceType.hospital,
        "district": "Malappuram",
        "lat": 10.9765,
        "lon": 76.2256,
        "total_units": 6,
        "available_units": 6,
        "contact_phone": "+91-4933-227274",
    },
    {
        "name": "District Hospital Nilambur",
        "resource_type": ResourceType.hospital,
        "district": "Malappuram",
        "lat": 11.2784,
        "lon": 76.2268,
        "total_units": 5,
        "available_units": 5,
        "contact_phone": "+91-4931-220274",
    },
    {
        "name": "Kerala Fire & Rescue Station Malappuram",
        "resource_type": ResourceType.fire_station,
        "district": "Malappuram",
        "lat": 11.0510,
        "lon": 76.0711,
        "total_units": 4,
        "available_units": 4,
        "contact_phone": "+91-483-2734101",
    },
    {
        "name": "Kerala Fire & Rescue Station Perinthalmanna",
        "resource_type": ResourceType.fire_station,
        "district": "Malappuram",
        "lat": 10.9781,
        "lon": 76.2284,
        "total_units": 3,
        "available_units": 3,
        "contact_phone": "+91-4933-227101",
    },
    {
        "name": "Kerala Fire & Rescue Station Tirur",
        "resource_type": ResourceType.fire_station,
        "district": "Malappuram",
        "lat": 10.9145,
        "lon": 75.9218,
        "total_units": 3,
        "available_units": 3,
        "contact_phone": "+91-494-2422101",
    },
    {
        "name": "Malappuram District Police Control Room",
        "resource_type": ResourceType.police,
        "district": "Malappuram",
        "lat": 11.0468,
        "lon": 76.0738,
        "total_units": 8,
        "available_units": 8,
        "contact_phone": "+91-483-2734966",
    },
    # ------------------------------------------------------------------
    # Kozhikode
    # ------------------------------------------------------------------
    {
        "name": "Govt Medical College Hospital Kozhikode",
        "resource_type": ResourceType.hospital,
        "district": "Kozhikode",
        "lat": 11.2724,
        "lon": 75.8371,
        "total_units": 12,
        "available_units": 12,
        "contact_phone": "+91-495-2350216",
    },
    {
        "name": "General Hospital Kozhikode Beach",
        "resource_type": ResourceType.hospital,
        "district": "Kozhikode",
        "lat": 11.2554,
        "lon": 75.7746,
        "total_units": 8,
        "available_units": 8,
        "contact_phone": "+91-495-2365917",
    },
    {
        "name": "District Hospital Vadakara",
        "resource_type": ResourceType.hospital,
        "district": "Kozhikode",
        "lat": 11.6014,
        "lon": 75.5918,
        "total_units": 5,
        "available_units": 5,
        "contact_phone": "+91-496-2524274",
    },
    {
        "name": "Kerala Fire & Rescue Station Kozhikode Beach",
        "resource_type": ResourceType.fire_station,
        "district": "Kozhikode",
        "lat": 11.2572,
        "lon": 75.7731,
        "total_units": 5,
        "available_units": 5,
        "contact_phone": "+91-495-2365101",
    },
    {
        "name": "Kerala Fire & Rescue Station Vadakara",
        "resource_type": ResourceType.fire_station,
        "district": "Kozhikode",
        "lat": 11.6032,
        "lon": 75.5934,
        "total_units": 3,
        "available_units": 3,
        "contact_phone": "+91-496-2524101",
    },
    {
        "name": "Kozhikode City Police Control Room",
        "resource_type": ResourceType.police,
        "district": "Kozhikode",
        "lat": 11.2546,
        "lon": 75.7804,
        "total_units": 9,
        "available_units": 9,
        "contact_phone": "+91-495-2721831",
    },
    {
        "name": "NDRF North Kerala Regional Hub Kozhikode",
        "resource_type": ResourceType.ndrf_hub,
        "district": "Kozhikode",
        "lat": 11.2812,
        "lon": 75.8195,
        "total_units": 4,
        "available_units": 4,
        "contact_phone": "+91-495-2371100",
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
    {
        "name": "Kerala Fire & Rescue Station Sulthan Bathery",
        "resource_type": ResourceType.fire_station,
        "district": "Wayanad",
        "lat": 11.6648,
        "lon": 76.2586,
        "total_units": 3,
        "available_units": 3,
        "contact_phone": "+91-4936-220101",
    },
    {
        "name": "Sulthan Bathery Police Station",
        "resource_type": ResourceType.police,
        "district": "Wayanad",
        "lat": 11.6621,
        "lon": 76.2561,
        "total_units": 5,
        "available_units": 5,
        "contact_phone": "+91-4936-220200",
    },
    # ------------------------------------------------------------------
    # Kannur
    # ------------------------------------------------------------------
    {
        "name": "Govt Medical College Hospital Kannur Pariyaram",
        "resource_type": ResourceType.hospital,
        "district": "Kannur",
        "lat": 12.0631,
        "lon": 75.3167,
        "total_units": 10,
        "available_units": 10,
        "contact_phone": "+91-497-2808111",
    },
    {
        "name": "District Hospital Kannur",
        "resource_type": ResourceType.hospital,
        "district": "Kannur",
        "lat": 11.8689,
        "lon": 75.3568,
        "total_units": 7,
        "available_units": 7,
        "contact_phone": "+91-497-2731234",
    },
    {
        "name": "General Hospital Thalassery",
        "resource_type": ResourceType.hospital,
        "district": "Kannur",
        "lat": 11.7491,
        "lon": 75.4901,
        "total_units": 6,
        "available_units": 6,
        "contact_phone": "+91-490-2322274",
    },
    {
        "name": "Taluk Headquarters Hospital Taliparamba",
        "resource_type": ResourceType.hospital,
        "district": "Kannur",
        "lat": 12.0432,
        "lon": 75.3598,
        "total_units": 5,
        "available_units": 5,
        "contact_phone": "+91-460-2203274",
    },
    {
        "name": "Kerala Fire & Rescue Station Kannur",
        "resource_type": ResourceType.fire_station,
        "district": "Kannur",
        "lat": 11.8745,
        "lon": 75.3704,
        "total_units": 4,
        "available_units": 4,
        "contact_phone": "+91-497-2700101",
    },
    {
        "name": "Kerala Fire & Rescue Station Thalassery",
        "resource_type": ResourceType.fire_station,
        "district": "Kannur",
        "lat": 11.7512,
        "lon": 75.4926,
        "total_units": 3,
        "available_units": 3,
        "contact_phone": "+91-490-2322101",
    },
    {
        "name": "Kannur City Police Control Room",
        "resource_type": ResourceType.police,
        "district": "Kannur",
        "lat": 11.8726,
        "lon": 75.3672,
        "total_units": 8,
        "available_units": 8,
        "contact_phone": "+91-497-2763333",
    },
    {
        "name": "SDRF North Kerala Staging Hub Kannur",
        "resource_type": ResourceType.ndrf_hub,
        "district": "Kannur",
        "lat": 11.8942,
        "lon": 75.3895,
        "total_units": 3,
        "available_units": 3,
        "contact_phone": "+91-497-2704100",
    },
    # ------------------------------------------------------------------
    # Kasaragod
    # ------------------------------------------------------------------
    {
        "name": "General Hospital Kasaragod",
        "resource_type": ResourceType.hospital,
        "district": "Kasaragod",
        "lat": 12.4996,
        "lon": 74.9869,
        "total_units": 6,
        "available_units": 6,
        "contact_phone": "+91-4994-220274",
    },
    {
        "name": "District Hospital Kanhangad",
        "resource_type": ResourceType.hospital,
        "district": "Kasaragod",
        "lat": 12.3318,
        "lon": 75.0924,
        "total_units": 6,
        "available_units": 6,
        "contact_phone": "+91-467-2204274",
    },
    {
        "name": "Kerala Fire & Rescue Station Kasaragod",
        "resource_type": ResourceType.fire_station,
        "district": "Kasaragod",
        "lat": 12.5018,
        "lon": 74.9895,
        "total_units": 4,
        "available_units": 4,
        "contact_phone": "+91-4994-220101",
    },
    {
        "name": "Kerala Fire & Rescue Station Kanhangad",
        "resource_type": ResourceType.fire_station,
        "district": "Kasaragod",
        "lat": 12.3335,
        "lon": 75.0948,
        "total_units": 3,
        "available_units": 3,
        "contact_phone": "+91-467-2204101",
    },
    {
        "name": "Kasaragod District Police Control Room",
        "resource_type": ResourceType.police,
        "district": "Kasaragod",
        "lat": 12.4981,
        "lon": 74.9912,
        "total_units": 6,
        "available_units": 6,
        "contact_phone": "+91-4994-222960",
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
