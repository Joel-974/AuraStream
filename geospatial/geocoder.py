"""
geospatial/geocoder.py — Offline-first Kerala geocoder and bounding-box validator.

Resolves incoming (lat, lon, location_text) signals to canonical Kerala
(lat, lon, district) tuples using:
  1. Strict Kerala bounding-box validation + nearest-district centroid lookup.
  2. Case-insensitive matching against 75+ Kerala districts, towns,
     landslide/flood hotspots, and landmarks.
"""
from __future__ import annotations

import math
import re

KERALA_LAT_MIN = 8.15
KERALA_LAT_MAX = 12.85
KERALA_LON_MIN = 74.80
KERALA_LON_MAX = 77.45

EARTH_RADIUS_METERS = 6_371_000.0

# Centroids for all 14 districts of Kerala
KERALA_DISTRICT_CENTROIDS: dict[str, tuple[float, float]] = {
    "Thiruvananthapuram": (8.5241, 76.9366),
    "Kollam": (8.8932, 76.6141),
    "Pathanamthitta": (9.2648, 76.7870),
    "Alappuzha": (9.4981, 76.3388),
    "Kottayam": (9.5916, 76.5222),
    "Idukki": (9.8494, 76.9710),
    "Ernakulam": (9.9816, 76.2999),
    "Thrissur": (10.5276, 76.2144),
    "Palakkad": (10.7867, 76.6548),
    "Malappuram": (11.0510, 76.0711),
    "Kozhikode": (11.2588, 75.7804),
    "Wayanad": (11.6854, 76.1320),
    "Kannur": (11.8745, 75.3704),
    "Kasaragod": (12.4996, 74.9869),
}

# Comprehensive lookup of Kerala districts, towns, hotspots, and landmarks
# Format: normalized_name -> (lat, lon, district)
KERALA_PLACES: dict[str, tuple[float, float, str]] = {
    # --- Wayanad ---
    "meppadi": (11.5553, 76.1353, "Wayanad"),
    "chooralmala": (11.4904, 76.1436, "Wayanad"),
    "mundakkai": (11.4775, 76.1618, "Wayanad"),
    "vythiri": (11.5517, 76.0403, "Wayanad"),
    "sulthan bathery": (11.6634, 76.2572, "Wayanad"),
    "sultan bathery": (11.6634, 76.2572, "Wayanad"),
    "mananthavady": (11.8014, 76.0044, "Wayanad"),
    "kalpetta": (11.6085, 76.0830, "Wayanad"),
    "panamaram": (11.7378, 76.0772, "Wayanad"),
    "padinjarathara": (11.6626, 75.9562, "Wayanad"),
    "banasura": (11.6708, 75.9574, "Wayanad"),
    "wayanad": (11.6854, 76.1320, "Wayanad"),
    # --- Idukki ---
    "munnar": (10.0889, 77.0595, "Idukki"),
    "devikulam": (10.0643, 77.1055, "Idukki"),
    "adimali": (10.0110, 76.9565, "Idukki"),
    "cheruthoni": (9.8473, 76.9708, "Idukki"),
    "painavu": (9.8495, 76.9472, "Idukki"),
    "idukki": (9.8494, 76.9710, "Idukki"),
    "thodupuzha": (9.8959, 76.7184, "Idukki"),
    "kumily": (9.6054, 77.1636, "Idukki"),
    "kattappana": (9.7568, 77.1145, "Idukki"),
    "nedumkandam": (9.8390, 77.1575, "Idukki"),
    "peermade": (9.5754, 76.9873, "Idukki"),
    "vandiperiyar": (9.5742, 77.0908, "Idukki"),
    "vagamon": (9.6862, 76.9052, "Idukki"),
    "wagamon": (9.6862, 76.9052, "Idukki"),
    # --- Kottayam ---
    "pala": (9.7115, 76.6838, "Kottayam"),
    "kottayam": (9.5916, 76.5222, "Kottayam"),
    "changanassery": (9.4428, 76.5364, "Kottayam"),
    "erattupetta": (9.6857, 76.7745, "Kottayam"),
    "vaikom": (9.7484, 76.3951, "Kottayam"),
    "ettumanoor": (9.6704, 76.5608, "Kottayam"),
    "kanjirappally": (9.5562, 76.7872, "Kottayam"),
    "mundakayam": (9.5387, 76.8857, "Kottayam"),
    "poonjar": (9.6728, 76.8249, "Kottayam"),
    "kumarakom": (9.6175, 76.4301, "Kottayam"),
    # --- Ernakulam ---
    "aluva": (10.1004, 76.3570, "Ernakulam"),
    "kakkanad": (10.0159, 76.3419, "Ernakulam"),
    "fort kochi": (9.9658, 76.2421, "Ernakulam"),
    "kochi": (9.9312, 76.2673, "Ernakulam"),
    "edappally": (10.0261, 76.3125, "Ernakulam"),
    "perumbavoor": (10.1151, 76.4770, "Ernakulam"),
    "muvattupuzha": (9.9894, 76.5790, "Ernakulam"),
    "ernakulam": (9.9816, 76.2999, "Ernakulam"),
    "angamaly": (10.1960, 76.3860, "Ernakulam"),
    "kothamangalam": (10.0604, 76.6285, "Ernakulam"),
    "north paravur": (10.1446, 76.2273, "Ernakulam"),
    "kalamassery": (10.0558, 76.3428, "Ernakulam"),
    "thrippunithura": (9.9487, 76.3464, "Ernakulam"),
    "vypin": (10.0385, 76.2163, "Ernakulam"),
    # --- Thiruvananthapuram ---
    "thiruvananthapuram": (8.5241, 76.9366, "Thiruvananthapuram"),
    "trivandrum": (8.5241, 76.9366, "Thiruvananthapuram"),
    "kazhakkoottam": (8.5686, 76.8732, "Thiruvananthapuram"),
    "technopark": (8.5565, 76.8816, "Thiruvananthapuram"),
    "neyyattinkara": (8.4017, 77.0871, "Thiruvananthapuram"),
    "varkala": (8.7379, 76.7163, "Thiruvananthapuram"),
    "attingal": (8.6960, 76.8152, "Thiruvananthapuram"),
    "kovalam": (8.3988, 76.9820, "Thiruvananthapuram"),
    "nedumangad": (8.6028, 77.0014, "Thiruvananthapuram"),
    "vizhinjam": (8.3820, 76.9873, "Thiruvananthapuram"),
    "thampanoor": (8.4888, 76.9532, "Thiruvananthapuram"),
    "ponmudi": (8.7599, 77.1169, "Thiruvananthapuram"),
    # --- Kollam ---
    "kollam": (8.8932, 76.6141, "Kollam"),
    "karunagappally": (9.0566, 76.5356, "Kollam"),
    "punalur": (9.0185, 76.9277, "Kollam"),
    "kottarakkara": (9.0005, 76.7706, "Kollam"),
    "sasthamcotta": (9.0419, 76.6288, "Kollam"),
    # --- Alappuzha ---
    "alappuzha": (9.4981, 76.3388, "Alappuzha"),
    "alleppey": (9.4981, 76.3388, "Alappuzha"),
    "kuttanad": (9.4275, 76.4375, "Alappuzha"),
    "cherthala": (9.6844, 76.3364, "Alappuzha"),
    "kayamkulam": (9.1748, 76.5015, "Alappuzha"),
    "chengannur": (9.3183, 76.6146, "Alappuzha"),
    "mavelikkara": (9.2484, 76.5389, "Alappuzha"),
    "haripad": (9.2797, 76.4622, "Alappuzha"),
    # --- Pathanamthitta ---
    "pathanamthitta": (9.2648, 76.7870, "Pathanamthitta"),
    "ranni": (9.3863, 76.7854, "Pathanamthitta"),
    "thiruvalla": (9.3834, 76.5740, "Pathanamthitta"),
    "adoor": (9.1526, 76.7356, "Pathanamthitta"),
    "konni": (9.2286, 76.8492, "Pathanamthitta"),
    "pandalam": (9.2250, 76.6785, "Pathanamthitta"),
    "sabarimala": (9.4335, 77.0815, "Pathanamthitta"),
    # --- Thrissur ---
    "thrissur": (10.5276, 76.2144, "Thrissur"),
    "chalakudy": (10.3070, 76.3341, "Thrissur"),
    "athirappilly": (10.2851, 76.5698, "Thrissur"),
    "guruvayur": (10.5944, 76.0369, "Thrissur"),
    "irinjalakuda": (10.3435, 76.2111, "Thrissur"),
    "kodungallur": (10.2282, 76.1972, "Thrissur"),
    "kunnamkulam": (10.6500, 76.0695, "Thrissur"),
    # --- Palakkad ---
    "palakkad": (10.7867, 76.6548, "Palakkad"),
    "ottapalam": (10.7720, 76.3775, "Palakkad"),
    "shoranur": (10.7618, 76.2712, "Palakkad"),
    "mannarkkad": (10.9935, 76.4535, "Palakkad"),
    "attappadi": (11.0967, 76.6285, "Palakkad"),
    "malampuzha": (10.8313, 76.6836, "Palakkad"),
    # --- Malappuram ---
    "malappuram": (11.0510, 76.0711, "Malappuram"),
    "nilambur": (11.2794, 76.2252, "Malappuram"),
    "manjeri": (11.1202, 76.1199, "Malappuram"),
    "perinthalmanna": (10.9760, 76.2266, "Malappuram"),
    "tirur": (10.9167, 75.9245, "Malappuram"),
    "ponnani": (10.7677, 75.9259, "Malappuram"),
    # --- Kozhikode ---
    "kozhikode": (11.2588, 75.7804, "Kozhikode"),
    "calicut": (11.2588, 75.7804, "Kozhikode"),
    "vadakara": (11.6085, 75.5917, "Kozhikode"),
    "koyilandy": (11.4428, 75.6976, "Kozhikode"),
    "thamarassery": (11.4143, 75.9367, "Kozhikode"),
    "kodenchery": (11.4383, 76.0020, "Kozhikode"),
    # --- Kannur ---
    "kannur": (11.8745, 75.3704, "Kannur"),
    "thalassery": (11.7491, 75.4890, "Kannur"),
    "taliparamba": (12.0355, 75.3607, "Kannur"),
    "payyanur": (12.0994, 75.1938, "Kannur"),
    "iritty": (11.9845, 75.6725, "Kannur"),
    # --- Kasaragod ---
    "kasaragod": (12.4996, 74.9869, "Kasaragod"),
    "kanhangad": (12.3075, 75.0919, "Kasaragod"),
    "nileshwaram": (12.2571, 75.1341, "Kasaragod"),
    "bekal": (12.3924, 75.0334, "Kasaragod"),
}

_DISTRICT_KEYS = {d.lower() for d in KERALA_DISTRICT_CENTROIDS}

# Precompile patterns ordered by:
# 1) Specific towns/hotspots before broad district names
# 2) Longer place names before shorter substrings (e.g. "fort kochi" before "kochi")
_PLACE_PATTERNS: list[tuple[str, re.Pattern[str], tuple[float, float, str]]] = [
    (
        name,
        re.compile(rf"\b{re.escape(name)}\b"),
        coords,
    )
    for name, coords in sorted(
        KERALA_PLACES.items(),
        key=lambda item: (item[0] in _DISTRICT_KEYS, -len(item[0])),
    )
]


def is_within_kerala(lat: float, lon: float) -> bool:
    """Return True if (lat, lon) falls inside Kerala's bounding box."""
    return KERALA_LAT_MIN <= lat <= KERALA_LAT_MAX and KERALA_LON_MIN <= lon <= KERALA_LON_MAX


def haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in meters between two WGS84 coordinates."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)

    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return EARTH_RADIUS_METERS * c


def nearest_kerala_district(lat: float, lon: float) -> str:
    """Return the name of the Kerala district whose centroid is closest to (lat, lon)."""
    return min(
        KERALA_DISTRICT_CENTROIDS.items(),
        key=lambda item: haversine_meters(lat, lon, item[1][0], item[1][1]),
    )[0]


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.lower())).strip()


def resolve_kerala_location(
    lat: float | None,
    lon: float | None,
    location_text: str | None,
) -> tuple[float, float, str] | None:
    """
    Resolve a report's location to `(lat, lon, district)` inside Kerala.

    - If `lat` and `lon` are provided: validates Kerala bounding box and maps to
      nearest district centroid; returns `None` if outside Kerala.
    - Otherwise, if `location_text` is provided: matches case-insensitively against
      built-in Kerala towns, hotspots, landmarks, and district names.
    - Returns `None` if unresolvable.
    """
    if lat is not None and lon is not None:
        if not is_within_kerala(lat, lon):
            return None
        return (float(lat), float(lon), nearest_kerala_district(lat, lon))

    if not location_text or not location_text.strip():
        return None

    normalized = _normalize_text(location_text)
    if normalized in KERALA_PLACES:
        return KERALA_PLACES[normalized]

    for _, pattern, coords in _PLACE_PATTERNS:
        if pattern.search(normalized):
            return coords

    return None
