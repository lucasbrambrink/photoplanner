"""
Flagship National Park Trail Packs, On-Demand OSM Overpass Fetcher & DEM Cliff-Safety Engine.

Powers LightFinder's Map-First Quiet Light Explorer:
  - Bundles normalized trail networks & overcrowded hotspot coordinates for the 5 flagship parks
    (Yosemite, SF Coast / Point Reyes, Zion, Grand Teton, Olympic).
  - Provides cached on-demand OSM Overpass trail lookup for nationwide US coordinates.
  - Enforces hard DEM reachability & safety guards:
      * Mapped trail / pullout within <= 30 m
      * Local DEM slope <= 28°
      * No > 45° cliff dropoff within 15 m
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any
import urllib.parse
import urllib.request

ROOT_DIR = Path(__file__).resolve().parents[1]
PARK_PACKS_DIR = ROOT_DIR / "data" / "park_packs"
CACHE_DIR = ROOT_DIR / "data" / "cache"
DEFAULT_RECREATION_DB = Path("/Users/lucasbrambrink/Coding/recreation/recreation/db.sqlite3")

MAX_SAFE_SLOPE_DEG = 28.0
MAX_SAFE_CLIFF_DROPOFF_DEG = 45.0
MAX_TRAIL_SPUR_M = 30.0

M_PER_DEG_LAT = 111_132.92


def meters_per_deg_lon(lat: float) -> float:
    return max(10_000.0, 111_412.84 * math.cos(math.radians(lat)))


FLAGSHIP_PARKS: dict[str, dict[str, Any]] = {
    "yosemite": {
        "id": "yosemite",
        "name": "Yosemite National Park",
        "short_name": "Yosemite",
        "region": "Sierra Nevada, CA",
        "center_lat": 37.7459,
        "center_lon": -119.5332,
        "default_landmark": "Half Dome",
        "default_span_m": 28000,
        "bbox": [37.62, -119.78, 37.90, -119.30],
        "archetype_focus": "Granite Alpenglow & Canyon-Blocked Horizons",
        "bundled_phase": 1,
        "subjects": [
            {"name": "Half Dome", "lat": 37.7459, "lon": -119.5332, "elev_ft": 8839, "face_aspect_deg": 305.0, "type": "granite_peak"},
            {"name": "El Capitan", "lat": 37.7341, "lon": -119.6377, "elev_ft": 7569, "face_aspect_deg": 205.0, "type": "granite_wall"},
            {"name": "Upper Yosemite Fall", "lat": 37.7568, "lon": -119.5969, "elev_ft": 6526, "face_aspect_deg": 180.0, "type": "waterfall"},
            {"name": "Cathedral Rocks", "lat": 37.7166, "lon": -119.6406, "elev_ft": 6638, "face_aspect_deg": 350.0, "type": "granite_peak"},
            {"name": "Clouds Rest", "lat": 37.7678, "lon": -119.4894, "elev_ft": 9926, "face_aspect_deg": 285.0, "type": "alpine_ridge"},
            {"name": "North Dome", "lat": 37.7510, "lon": -119.5553, "elev_ft": 7542, "face_aspect_deg": 170.0, "type": "granite_dome"},
            {"name": "Sentinel Rock", "lat": 37.7294, "lon": -119.5955, "elev_ft": 7038, "face_aspect_deg": 355.0, "type": "granite_peak"},
        ],
        "overcrowded_hotspots": [
            {"name": "Tunnel View Parking", "lat": 37.7156, "lon": -119.6770, "radius_m": 260},
            {"name": "Glacier Point Overlook", "lat": 37.7304, "lon": -119.5735, "radius_m": 240},
            {"name": "Valley View Pullout", "lat": 37.7177, "lon": -119.6606, "radius_m": 200},
            {"name": "Swinging Bridge", "lat": 37.7376, "lon": -119.5985, "radius_m": 220},
            {"name": "Sentinel Bridge", "lat": 37.7435, "lon": -119.5844, "radius_m": 220},
            {"name": "Lower Yosemite Fall Bridge", "lat": 37.7484, "lon": -119.5962, "radius_m": 220},
            {"name": "Taft Point Overlook", "lat": 37.7128, "lon": -119.6042, "radius_m": 180},
            {"name": "Olmsted Point Lot", "lat": 37.8109, "lon": -119.4852, "radius_m": 240},
        ],
    },
    "sf_coast": {
        "id": "sf_coast",
        "name": "SF Coast & Point Reyes",
        "short_name": "SF Coast",
        "region": "San Mateo & Marin Coast, CA",
        "center_lat": 37.5540,
        "center_lon": -122.4945,
        "default_landmark": "Montara Mountain",
        "default_span_m": 28000,
        "bbox": [37.44, -123.02, 38.12, -122.36],
        "archetype_focus": "Marine Layer Cloud-Sea & Pacific Horizon Slots",
        "bundled_phase": 1,
        "subjects": [
            {"name": "Montara Mountain", "lat": 37.5540, "lon": -122.4945, "elev_ft": 1898, "face_aspect_deg": 270.0, "type": "coastal_ridge"},
            {"name": "Pedro Point Headlands", "lat": 37.5906, "lon": -122.5174, "elev_ft": 620, "face_aspect_deg": 280.0, "type": "coastal_headland"},
            {"name": "Sweeney Ridge", "lat": 37.6062, "lon": -122.4567, "elev_ft": 1245, "face_aspect_deg": 255.0, "type": "coastal_ridge"},
            {"name": "San Pedro Valley", "lat": 37.5742, "lon": -122.4730, "elev_ft": 420, "face_aspect_deg": 265.0, "type": "forested_valley"},
            {"name": "Gray Whale Cove Bluffs", "lat": 37.5648, "lon": -122.5122, "elev_ft": 260, "face_aspect_deg": 275.0, "type": "coastal_headland"},
            {"name": "Mt. Tamalpais East Peak", "lat": 37.9235, "lon": -122.5965, "elev_ft": 2571, "face_aspect_deg": 240.0, "type": "coastal_ridge"},
        ],
        "overcrowded_hotspots": [
            {"name": "Mori Point Overlook", "lat": 37.6213, "lon": -122.4926, "radius_m": 220},
            {"name": "Pacifica Pier", "lat": 37.6334, "lon": -122.4943, "radius_m": 240},
            {"name": "Devil's Slide Parking", "lat": 37.5764, "lon": -122.5171, "radius_m": 200},
            {"name": "Hawk Hill Parking", "lat": 37.8266, "lon": -122.4995, "radius_m": 240},
            {"name": "Battery Spencer", "lat": 37.8278, "lon": -122.4817, "radius_m": 240},
            {"name": "Trojan Point Lot", "lat": 37.9117, "lon": -122.6104, "radius_m": 200},
        ],
    },
    "zion": {
        "id": "zion",
        "name": "Zion National Park",
        "short_name": "Zion",
        "region": "Colorado Plateau, UT",
        "center_lat": 37.2000,
        "center_lon": -112.9870,
        "default_landmark": "The Watchman",
        "default_span_m": 28000,
        "bbox": [37.16, -113.08, 37.34, -112.86],
        "archetype_focus": "Red-Rock Canyon Wall Blocking & Light Beams",
        "bundled_phase": 2,
        "subjects": [
            {"name": "The Watchman", "lat": 37.1846, "lon": -112.9571, "elev_ft": 6545, "face_aspect_deg": 285.0, "type": "canyon_spire"},
            {"name": "Angels Landing", "lat": 37.2692, "lon": -112.9479, "elev_ft": 5790, "face_aspect_deg": 210.0, "type": "canyon_spire"},
            {"name": "Court of the Patriarchs", "lat": 37.2435, "lon": -112.9688, "elev_ft": 6900, "face_aspect_deg": 110.0, "type": "canyon_wall"},
        ],
        "overcrowded_hotspots": [
            {"name": "Canyon Junction Bridge", "lat": 37.2117, "lon": -112.9746, "radius_m": 240},
            {"name": "Canyon Overlook", "lat": 37.2138, "lon": -112.9404, "radius_m": 200},
        ],
    },
    "grand_teton": {
        "id": "grand_teton",
        "name": "Grand Teton National Park",
        "short_name": "Grand Teton",
        "region": "Teton Range, WY",
        "center_lat": 43.7412,
        "center_lon": -110.8024,
        "default_landmark": "Grand Teton",
        "default_span_m": 28000,
        "bbox": [43.62, -110.92, 43.92, -110.50],
        "archetype_focus": "East-Face Sunrise Alpenglow & Alpine Reflections",
        "bundled_phase": 2,
        "subjects": [
            {"name": "Grand Teton", "lat": 43.7412, "lon": -110.8024, "elev_ft": 13775, "face_aspect_deg": 95.0, "type": "alpine_peak"},
            {"name": "Mount Moran", "lat": 43.8351, "lon": -110.7764, "elev_ft": 12605, "face_aspect_deg": 85.0, "type": "alpine_peak"},
        ],
        "overcrowded_hotspots": [
            {"name": "Schwabacher Landing", "lat": 43.7115, "lon": -110.6742, "radius_m": 240},
            {"name": "Mormon Row Barns", "lat": 43.6606, "lon": -110.6647, "radius_m": 260},
            {"name": "Oxbow Bend", "lat": 43.8664, "lon": -110.5476, "radius_m": 240},
        ],
    },
    "olympic": {
        "id": "olympic",
        "name": "Olympic National Park",
        "short_name": "Olympic",
        "region": "Olympic Peninsula, WA",
        "center_lat": 47.9693,
        "center_lon": -123.4986,
        "default_landmark": "Hurricane Ridge",
        "default_span_m": 28000,
        "bbox": [47.76, -124.70, 48.05, -123.25],
        "archetype_focus": "Misty Forest Ridges, Cloud-Sea & Sea Stacks",
        "bundled_phase": 2,
        "subjects": [
            {"name": "Hurricane Ridge", "lat": 47.9693, "lon": -123.4986, "elev_ft": 5242, "face_aspect_deg": 200.0, "type": "alpine_ridge"},
            {"name": "Mount Olympus", "lat": 47.8013, "lon": -123.7108, "elev_ft": 7980, "face_aspect_deg": 35.0, "type": "alpine_peak"},
        ],
        "overcrowded_hotspots": [
            {"name": "Hurricane Ridge Visitor Lot", "lat": 47.9693, "lon": -123.4986, "radius_m": 240},
            {"name": "Rialto Beach Parking", "lat": 47.9217, "lon": -124.6386, "radius_m": 240},
        ],
    },
}

# Verified real SF Coast / Montara / Pedro Point / Sweeney Ridge / San Pedro Valley trail polylines
# (used immediately when offline or before running `scripts/build_park_packs.py --park sf_coast`)
FALLBACK_SF_COAST_TRAILS: list[dict[str, Any]] = [
    {
        "id": "sf_montara_mtn_north_peak",
        "name": "Montara Mountain North Peak Access Road",
        "distance_miles": 3.4,
        "elevation_gain_ft": 1520,
        "difficulty": "Moderate",
        "coords": [
            [37.5724, -122.4793], [37.5698, -122.4820], [37.5671, -122.4848],
            [37.5644, -122.4877], [37.5618, -122.4892], [37.5594, -122.4910],
            [37.5572, -122.4926], [37.5554, -122.4937], [37.5540, -122.4945],
        ],
    },
    {
        "id": "sf_hazelnut_trail",
        "name": "Hazelnut Trail",
        "distance_miles": 4.2,
        "elevation_gain_ft": 980,
        "difficulty": "Moderate",
        "coords": [
            [37.5754, -122.4748], [37.5738, -122.4706], [37.5718, -122.4675],
            [37.5695, -122.4658], [37.5669, -122.4672], [37.5653, -122.4712],
            [37.5658, -122.4754], [37.5674, -122.4792], [37.5699, -122.4812],
        ],
    },
    {
        "id": "sf_brooks_falls_overlook",
        "name": "Brooks Creek & Montara Falls Overlook Trail",
        "distance_miles": 1.6,
        "elevation_gain_ft": 390,
        "difficulty": "Easy",
        "coords": [
            [37.5750, -122.4754], [37.5731, -122.4765], [37.5707, -122.4768],
            [37.5681, -122.4762], [37.5659, -122.4773],
        ],
    },
    {
        "id": "sf_pedro_point_bluff_trail",
        "name": "Pedro Point Headlands Bluff & Arroyo Trail",
        "distance_miles": 2.3,
        "elevation_gain_ft": 460,
        "difficulty": "Moderate",
        "coords": [
            [37.5836, -122.5122], [37.5858, -122.5138], [37.5882, -122.5152],
            [37.5906, -122.5174], [37.5924, -122.5191], [37.5944, -122.5162],
            [37.5931, -122.5114], [37.5898, -122.5096], [37.5861, -122.5105],
        ],
    },
    {
        "id": "sf_gray_whale_cove_trail",
        "name": "Gray Whale Cove Coastal Trail",
        "distance_miles": 1.8,
        "elevation_gain_ft": 240,
        "difficulty": "Easy",
        "coords": [
            [37.5742, -122.5162], [37.5712, -122.5146], [37.5680, -122.5132],
            [37.5648, -122.5122], [37.5612, -122.5124], [37.5578, -122.5132],
        ],
    },
    {
        "id": "sf_old_san_pedro_mtn_road",
        "name": "Old San Pedro Mountain Road",
        "distance_miles": 3.8,
        "elevation_gain_ft": 940,
        "difficulty": "Moderate",
        "coords": [
            [37.5778, -122.4956], [37.5748, -122.4968], [37.5712, -122.4988],
            [37.5674, -122.5015], [37.5632, -122.5038], [37.5588, -122.5054],
            [37.5536, -122.5068], [37.5484, -122.5082],
        ],
    },
    {
        "id": "sf_mcnee_ranch_ridge",
        "name": "McNee Ranch Montara Ridge Trail",
        "distance_miles": 3.1,
        "elevation_gain_ft": 1240,
        "difficulty": "Moderate",
        "coords": [
            [37.5546, -122.5112], [37.5538, -122.5070], [37.5528, -122.5028],
            [37.5518, -122.4992], [37.5526, -122.4965], [37.5540, -122.4945],
        ],
    },
    {
        "id": "sf_sweeney_ridge_mori",
        "name": "Sweeney Ridge Baquiano & Mori Ridge Trail",
        "distance_miles": 3.5,
        "elevation_gain_ft": 860,
        "difficulty": "Moderate",
        "coords": [
            [37.6138, -122.4820], [37.6114, -122.4765], [37.6095, -122.4704],
            [37.6078, -122.4640], [37.6062, -122.4567], [37.6020, -122.4534],
            [37.5974, -122.4520], [37.5924, -122.4526],
        ],
    },
    {
        "id": "sf_devils_slide_trail",
        "name": "Devil's Slide Coastal Trail",
        "distance_miles": 1.3,
        "elevation_gain_ft": 180,
        "difficulty": "Easy",
        "coords": [
            [37.5808, -122.5150], [37.5784, -122.5171], [37.5754, -122.5180],
            [37.5720, -122.5176], [37.5688, -122.5162],
        ],
    },
    {
        "id": "sf_fifield_cahill_ridge",
        "name": "Fifield-Cahill Ridge Trail",
        "distance_miles": 4.8,
        "elevation_gain_ft": 780,
        "difficulty": "Moderate",
        "coords": [
            [37.5902, -122.4528], [37.5844, -122.4508], [37.5782, -122.4488],
            [37.5722, -122.4472], [37.5664, -122.4460], [37.5608, -122.4452],
        ],
    },
    {
        "id": "sf_rancho_corral_de_tierra",
        "name": "Rancho Corral de Tierra Alta Vista Trail",
        "distance_miles": 2.9,
        "elevation_gain_ft": 720,
        "difficulty": "Moderate",
        "coords": [
            [37.5356, -122.5024], [37.5390, -122.4990], [37.5425, -122.4956],
            [37.5462, -122.4932], [37.5498, -122.4926], [37.5528, -122.4935],
        ],
    },
    {
        "id": "sf_scarper_peak_connector",
        "name": "Scarper Peak North Ridge Spur",
        "distance_miles": 2.4,
        "elevation_gain_ft": 610,
        "difficulty": "Moderate",
        "coords": [
            [37.5540, -122.4945], [37.5504, -122.4876], [37.5472, -122.4810],
            [37.5446, -122.4748], [37.5432, -122.4694],
        ],
    },
]

_PACK_MEMORY_CACHE: dict[str, list[dict[str, Any]]] = {}
_PACK_LOCK = threading.Lock()


def _attach_bbox(trail: dict[str, Any]) -> dict[str, Any]:
    coords = trail.get("coords") or []
    if not coords:
        return trail
    lats = [c[0] for c in coords]
    lons = [c[1] for c in coords]
    trail["bbox"] = [min(lats), min(lons), max(lats), max(lons)]
    return trail


def _rdp_simplify_meters(
    coords: list[list[float]],
    epsilon_m: float = 1.5,
) -> list[list[float]]:
    """
    Meter-space Ramer-Douglas-Peucker simplification preserving every hairpin switchback
    and cliff-edge bend within `epsilon_m` (default 1.5 m) while dropping collinear noise.
    """
    n = len(coords)
    if n <= 2:
        return coords
    ref_lat = coords[n // 2][0]
    m_lon = meters_per_deg_lon(ref_lat)
    xy = [(c[1] * m_lon, c[0] * M_PER_DEG_LAT) for c in coords]

    keep = [False] * n
    keep[0] = True
    keep[n - 1] = True
    eps2 = epsilon_m * epsilon_m

    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        ax, ay = xy[a]
        bx, by = xy[b]
        dx = bx - ax
        dy = by - ay
        seg_len2 = dx * dx + dy * dy
        max_d2 = -1.0
        max_i = -1
        for i in range(a + 1, b):
            px, py = xy[i]
            if seg_len2 <= 1e-9:
                d2 = (px - ax) ** 2 + (py - ay) ** 2
            else:
                t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / seg_len2))
                qx = ax + t * dx
                qy = ay + t * dy
                d2 = (px - qx) ** 2 + (py - qy) ** 2
            if d2 > max_d2:
                max_d2 = d2
                max_i = i
        if max_d2 > eps2 and max_i > a:
            keep[max_i] = True
            stack.append((a, max_i))
            stack.append((max_i, b))

    return [coords[i] for i in range(n) if keep[i]]


def _simplify_polyline(
    coords: list[list[float]],
    max_pts: int = 800,
    epsilon_m: float = 1.5,
) -> list[list[float]]:
    if len(coords) <= 2:
        return [[round(float(c[0]), 6), round(float(c[1]), 6)] for c in coords]
    # Remove consecutive duplicate coordinates first
    dedup = [coords[0]]
    for c in coords[1:]:
        if abs(c[0] - dedup[-1][0]) > 1e-7 or abs(c[1] - dedup[-1][1]) > 1e-7:
            dedup.append(c)
    if len(dedup) <= 2:
        return [[round(float(c[0]), 6), round(float(c[1]), 6)] for c in dedup]

    # High-fidelity meter-space RDP preserves every switchback bend
    simplified = _rdp_simplify_meters(dedup, epsilon_m=epsilon_m)
    if len(simplified) > max_pts:
        # Gently relax tolerance only for ultra-long >20 mi corridors instead of uniform index-chopping
        for eps in (3.0, 5.0, 8.0, 12.0):
            simplified = _rdp_simplify_meters(dedup, epsilon_m=eps)
            if len(simplified) <= max_pts:
                break
    if len(simplified) > max_pts:
        step = (len(simplified) - 1) / max(1, max_pts - 1)
        simplified = [simplified[min(len(simplified) - 1, int(round(i * step)))] for i in range(max_pts)]
    return [[round(float(c[0]), 6), round(float(c[1]), 6)] for c in simplified]


def _estimate_polyline_miles(coords: list[list[float]]) -> float:
    if len(coords) < 2:
        return 0.0
    total_m = 0.0
    for i in range(1, len(coords)):
        lat1, lon1 = coords[i - 1]
        lat2, lon2 = coords[i]
        dy = (lat2 - lat1) * M_PER_DEG_LAT
        dx = (lon2 - lon1) * meters_per_deg_lon(0.5 * (lat1 + lat2))
        total_m += math.hypot(dx, dy)
    return round(total_m / 1609.344, 2)


def detect_park_for_coord(lat: float, lon: float) -> str | None:
    """Returns flagship park ID if `(lat, lon)` lies inside its bounding box."""
    for park_id, meta in FLAGSHIP_PARKS.items():
        min_lat, min_lon, max_lat, max_lon = meta["bbox"]
        if min_lat <= lat <= max_lat and min_lon <= lon <= max_lon:
            return park_id
    return None


def list_flagship_parks() -> list[dict[str, Any]]:
    """Returns flagship park metadata including whether local trail packs are ready."""
    out: list[dict[str, Any]] = []
    for park_id, meta in FLAGSHIP_PARKS.items():
        pack_path = PARK_PACKS_DIR / f"{park_id}_trails.json"
        has_pack = pack_path.exists()
        trail_count = 0
        if has_pack:
            try:
                trails = load_park_trails(park_id)
                trail_count = len(trails)
            except Exception:
                trail_count = 0
        elif park_id == "sf_coast":
            trail_count = len(FALLBACK_SF_COAST_TRAILS)
        elif park_id == "yosemite" and DEFAULT_RECREATION_DB.exists():
            trail_count = 1132
        out.append(
            {
                "id": park_id,
                "name": meta["name"],
                "short_name": meta["short_name"],
                "region": meta["region"],
                "center_lat": meta["center_lat"],
                "center_lon": meta["center_lon"],
                "default_landmark": meta["default_landmark"],
                "default_span_m": meta["default_span_m"],
                "archetype_focus": meta["archetype_focus"],
                "bundled_phase": meta["bundled_phase"],
                "trail_pack_ready": bool(has_pack or trail_count > 0),
                "trail_count": trail_count,
                "subjects": meta["subjects"],
            }
        )
    return out


_NON_PRIMARY_TRAIL_TERMS = (
    "trail connector",
    "connector",
    "unnamed trail",
    "mapped ",
    "loop a ",
    "loop b ",
    "loop c ",
    "loop d ",
    "village drive",
    "stables road",
    "service road",
    "access road",
    "fire road",
    "parking",
    "campground",
    "campsite",
    "picnic",
    "sidewalk",
    "walkway",
    "boardwalk spur",
    "driveway",
    "shuttle",
    "bike path",
    "bicycle",
    "crosswalk",
    "alley",
    "amphitheater",
    "restroom",
    "dump station",
)


def _is_primary_maintained_trail(
    name: str,
    tags: dict[str, Any] | None = None,
    dist_miles: float = 0.0,
) -> bool:
    """
    Filters strictly to official, named, maintained hiking trails (excluding informal
    bushwhacks, 'Trail Connector' stubs, campground loops, service/parking roads, and sidewalks).
    """
    nm = str(name or "").strip()
    if not nm or len(nm) < 3:
        return False
    low = nm.lower()
    if any(term in low for term in _NON_PRIMARY_TRAIL_TERMS):
        return False
    # Exclude generic numbered roads/streets unless explicitly named as a trail/grade/way
    if (
        (low.endswith(" road") or low.endswith(" drive") or low.endswith(" street") or low.endswith(" lane") or low.endswith(" ave") or low.endswith(" blvd"))
        and "trail" not in low
        and "old tioga" not in low
        and "old big oak" not in low
    ):
        return False

    if tags:
        if str(tags.get("informal") or "").lower() in ("yes", "true", "1"):
            return False
        if str(tags.get("trail_visibility") or "").lower() in ("bad", "horrible", "no", "intermediate_bad"):
            return False
        if str(tags.get("access") or "").lower() in ("no", "private", "discouraged"):
            return False
        if str(tags.get("foot") or "").lower() in ("no", "private", "discouraged"):
            return False
        if str(tags.get("footway") or "").lower() in ("sidewalk", "crossing", "access_aisle", "traffic_island"):
            return False
        if str(tags.get("service") or "").lower() in ("parking_aisle", "driveway", "alley", "emergency_access"):
            return False

    # Require meaningful trail length (keep iconic short summit/overlook spurs like Sentinel Dome / Taft Point)
    if dist_miles > 0 and dist_miles < 0.22:
        iconic_short = ("dome", "point", "overlook", "summit", "falls", "fall", "arch", "bridge", "peak", "rock", "vista")
        if not any(k in low for k in iconic_short):
            return False
    return True


def _pt_dist_m(a: list[float], b: list[float]) -> float:
    dy = (b[0] - a[0]) * M_PER_DEG_LAT
    dx = (b[1] - a[1]) * meters_per_deg_lon(0.5 * (a[0] + b[0]))
    return math.hypot(dx, dy)


def _split_internal_jumps(
    coords: list[list[float]],
    max_jump_m: float = 220.0,
) -> list[list[list[float]]]:
    """Splits a polyline anywhere two consecutive vertices jump > `max_jump_m`."""
    if len(coords) < 2:
        return []
    pieces: list[list[list[float]]] = []
    cur = [coords[0]]
    for pt in coords[1:]:
        if _pt_dist_m(cur[-1], pt) > max_jump_m:
            if len(cur) >= 2:
                pieces.append(cur)
            cur = [pt]
        else:
            cur.append(pt)
    if len(cur) >= 2:
        pieces.append(cur)
    return pieces


def _stitch_and_split_segments(
    segments: list[list[list[float]]],
    *,
    max_stitch_gap_m: float = 85.0,
    max_internal_jump_m: float = 220.0,
) -> list[list[list[float]]]:
    """
    Properly chains unordered/reversed trail segments by matching endpoints within `max_stitch_gap_m`
    (reversing segments as needed), while keeping genuinely disconnected components separate
    so straight-line teleportation slashes can NEVER cross mountains or valleys.
    """
    pool: list[list[list[float]]] = []
    for seg in segments:
        pool.extend(_split_internal_jumps(seg, max_jump_m=max_internal_jump_m))
    if not pool:
        return []

    # Start chains from longest segments first for deterministic, clean main trunks
    pool.sort(key=len, reverse=True)
    chains: list[list[list[float]]] = []
    used = [False] * len(pool)

    for i in range(len(pool)):
        if used[i]:
            continue
        used[i] = True
        chain = list(pool[i])

        # Greedily extend both ends of `chain` while a matching segment endpoint lies within `max_stitch_gap_m`
        while True:
            best_idx = -1
            best_mode = ""  # "append", "append_rev", "prepend", "prepend_rev"
            best_dist = max_stitch_gap_m
            c_start = chain[0]
            c_end = chain[-1]

            for j in range(len(pool)):
                if used[j]:
                    continue
                seg = pool[j]
                s_start = seg[0]
                s_end = seg[-1]

                d1 = _pt_dist_m(c_end, s_start)
                if d1 <= best_dist:
                    best_dist, best_idx, best_mode = d1, j, "append"
                d2 = _pt_dist_m(c_end, s_end)
                if d2 <= best_dist:
                    best_dist, best_idx, best_mode = d2, j, "append_rev"
                d3 = _pt_dist_m(s_end, c_start)
                if d3 <= best_dist:
                    best_dist, best_idx, best_mode = d3, j, "prepend"
                d4 = _pt_dist_m(s_start, c_start)
                if d4 <= best_dist:
                    best_dist, best_idx, best_mode = d4, j, "prepend_rev"

            if best_idx < 0:
                break
            used[best_idx] = True
            seg = pool[best_idx]
            if best_mode == "append":
                chain.extend(seg[1:] if _pt_dist_m(chain[-1], seg[0]) < 2.0 else seg)
            elif best_mode == "append_rev":
                rev = list(reversed(seg))
                chain.extend(rev[1:] if _pt_dist_m(chain[-1], rev[0]) < 2.0 else rev)
            elif best_mode == "prepend":
                head = seg[:-1] if _pt_dist_m(seg[-1], chain[0]) < 2.0 else seg
                chain = list(head) + chain
            elif best_mode == "prepend_rev":
                rev = list(reversed(seg))
                head = rev[:-1] if _pt_dist_m(rev[-1], chain[0]) < 2.0 else rev
                chain = list(head) + chain

        if len(chain) >= 2:
            chains.append(chain)

    return chains


def export_yosemite_pack_from_recreation_db(
    db_path: Path | None = None,
    output_path: Path | None = None,
) -> list[dict[str, Any]]:
    """
    Extracts & normalizes primary maintained Yosemite hiking trails from `recreation.db`:
      - Filters out informal spurs, 900+ 'Trail Connector' stubs, and campground/service roads
      - Properly stitches unordered/reversed segments & splits disconnected gaps (zero teleportation lines)
      - Preserves every switchback bend with 1.5 m Ramer-Douglas-Peucker simplification
    """
    resolved_db = db_path or DEFAULT_RECREATION_DB
    if not resolved_db.exists():
        return []

    conn = sqlite3.connect(str(resolved_db))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT r.route_id, r.name, r.total_distance_miles, r.total_elevation_gain_feet,
                   s.sequence_order, s.difficulty, s.grade_percentage, s.geometry
            FROM web_trailroute r
            JOIN web_trailsegment s ON s.route_id = r.route_id
            ORDER BY r.route_id, s.sequence_order
            """
        ).fetchall()
    finally:
        conn.close()

    by_route: dict[str, dict[str, Any]] = {}
    for row in rows:
        rid = str(row["route_id"])
        name = str(row["name"] or "").strip()
        if not _is_primary_maintained_trail(name):
            continue
        raw_geom = row["geometry"]
        if not raw_geom:
            continue
        try:
            pts = json.loads(raw_geom)
        except Exception:
            continue
        # recreation.db stores [lon, lat]
        coords = [
            [float(p[1]), float(p[0])]
            for p in pts
            if isinstance(p, (list, tuple)) and len(p) >= 2
        ]
        if len(coords) < 2:
            continue

        entry = by_route.get(rid)
        if entry is None:
            entry = {
                "id": rid,
                "name": name,
                "distance_miles": round(float(row["total_distance_miles"] or 0.0), 2),
                "elevation_gain_ft": int(round(float(row["total_elevation_gain_feet"] or 0.0))),
                "difficulty": str(row["difficulty"] or "Moderate").strip().title(),
                "segments": [],
            }
            by_route[rid] = entry
        entry["segments"].append(coords)

    trails: list[dict[str, Any]] = []
    for entry in by_route.values():
        chains = _stitch_and_split_segments(
            entry["segments"],
            max_stitch_gap_m=85.0,
            max_internal_jump_m=220.0,
        )
        for idx, chain in enumerate(chains):
            simp = _simplify_polyline(chain, max_pts=900, epsilon_m=1.5)
            chain_mi = _estimate_polyline_miles(simp)
            if not _is_primary_maintained_trail(entry["name"], dist_miles=chain_mi):
                continue
            cid = entry["id"] if len(chains) == 1 else f"{entry['id']}__part{idx + 1}"
            trails.append(
                _attach_bbox(
                    {
                        "id": cid,
                        "name": entry["name"],
                        "distance_miles": chain_mi if len(chains) > 1 or entry["distance_miles"] <= 0.01 else entry["distance_miles"],
                        "elevation_gain_ft": entry["elevation_gain_ft"],
                        "difficulty": entry["difficulty"],
                        "coords": simp,
                    }
                )
            )

    trails.sort(key=lambda t: (-t["distance_miles"], t["name"]))

    out_file = output_path or (PARK_PACKS_DIR / "yosemite_trails.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps({"park_id": "yosemite", "trails": trails}), encoding="utf-8")
    return trails


OVERPASS_ENDPOINTS = (
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass-api.de/api/interpreter",
)


def fetch_osm_trails_overpass(
    min_lat: float,
    min_lon: float,
    max_lat: float,
    max_lon: float,
    *,
    timeout_s: float = 16.0,
    max_trails: int = 360,
) -> list[dict[str, Any]]:
    """
    Fetches primary, named, maintained hiking trails from OpenStreetMap Overpass API
    (excluding informal bushwhacks, invisible/unmaintained paths, private access, and sidewalks),
    and stitches connected same-named ways into clean continuous polylines.
    """
    query = (
        f"[out:json][timeout:{int(max(8, timeout_s))}];"
        "("
        f'way["highway"~"^(path|footway|track|bridleway)$"]["name"]'
        f'["informal"!="yes"]["trail_visibility"!~"^(bad|horrible|no)$"]'
        f'["footway"!~"^(sidewalk|crossing|access_aisle)$"]'
        f'["access"!~"^(private|no)$"]["foot"!="no"]'
        f"({min_lat:.4f},{min_lon:.4f},{max_lat:.4f},{max_lon:.4f});"
        ");"
        "out body geom qt;"
    )
    data = urllib.parse.urlencode({"data": query}).encode("utf-8")
    payload: dict[str, Any] | None = None
    last_err: Exception | None = None
    for endpoint in OVERPASS_ENDPOINTS:
        try:
            req = urllib.request.Request(
                endpoint,
                data=data,
                headers={"User-Agent": "LightFinder/1.0 (https://lightfinder.app)"},
            )
            with urllib.request.urlopen(req, timeout=timeout_s + 3.0) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
                break
        except Exception as exc:
            last_err = exc
    if payload is None:
        raise RuntimeError(f"All Overpass endpoints failed: {last_err}")

    by_name: dict[str, dict[str, Any]] = {}
    for elem in payload.get("elements", []):
        if elem.get("type") != "way":
            continue
        geom = elem.get("geometry") or []
        if len(geom) < 2:
            continue
        tags = elem.get("tags") or {}
        name = str(tags.get("name") or "").strip()[:90]
        if not _is_primary_maintained_trail(name, tags=tags):
            continue
        coords_raw = [[float(g["lat"]), float(g["lon"])] for g in geom]
        if len(coords_raw) < 2:
            continue

        sac = str(tags.get("sac_scale") or "").lower()
        diff = "Hard" if ("alpine" in sac or "demanding" in sac) else ("Moderate" if "mountain" in sac else "Easy")
        key = name.lower()
        bucket = by_name.get(key)
        if bucket is None:
            bucket = {
                "id": f"osm_{elem.get('id')}",
                "name": name,
                "difficulty": diff,
                "surface": str(tags.get("surface") or "natural"),
                "segments": [],
            }
            by_name[key] = bucket
        elif diff == "Hard" or (diff == "Moderate" and bucket["difficulty"] == "Easy"):
            bucket["difficulty"] = diff
        bucket["segments"].append(coords_raw)

    trails: list[dict[str, Any]] = []
    for bucket in by_name.values():
        chains = _stitch_and_split_segments(
            bucket["segments"],
            max_stitch_gap_m=75.0,
            max_internal_jump_m=220.0,
        )
        for idx, chain in enumerate(chains):
            simp = _simplify_polyline(chain, max_pts=600, epsilon_m=1.5)
            dist_mi = _estimate_polyline_miles(simp)
            if not _is_primary_maintained_trail(bucket["name"], dist_miles=dist_mi):
                continue
            diff = bucket["difficulty"]
            if diff == "Easy" and dist_mi >= 2.8:
                diff = "Moderate"
            cid = bucket["id"] if len(chains) == 1 else f"{bucket['id']}_p{idx + 1}"
            trails.append(
                _attach_bbox(
                    {
                        "id": cid,
                        "name": bucket["name"],
                        "distance_miles": dist_mi,
                        "elevation_gain_ft": int(round(dist_mi * 210)),
                        "difficulty": diff,
                        "surface": bucket["surface"],
                        "coords": simp,
                    }
                )
            )

    trails.sort(key=lambda t: (-t["distance_miles"], t["name"]))
    return trails[:max_trails]


def load_park_trails(park_id: str) -> list[dict[str, Any]]:
    """Loads bundled park trail pack (with in-memory caching & safe fallbacks)."""
    with _PACK_LOCK:
        if park_id in _PACK_MEMORY_CACHE:
            return _PACK_MEMORY_CACHE[park_id]

    pack_path = PARK_PACKS_DIR / f"{park_id}_trails.json"
    trails: list[dict[str, Any]] = []
    if pack_path.exists():
        try:
            doc = json.loads(pack_path.read_text(encoding="utf-8"))
            trails = [_attach_bbox(t) for t in doc.get("trails", []) if t.get("coords")]
        except Exception:
            trails = []

    if not trails and park_id == "yosemite" and DEFAULT_RECREATION_DB.exists():
        trails = export_yosemite_pack_from_recreation_db(output_path=pack_path)
    elif not trails and park_id == "sf_coast":
        trails = [_attach_bbox(dict(t)) for t in FALLBACK_SF_COAST_TRAILS]

    with _PACK_LOCK:
        _PACK_MEMORY_CACHE[park_id] = trails
    return trails


def get_trails_in_bbox(
    lat: float,
    lon: float,
    span_m: float = 28000.0,
    *,
    allow_overpass: bool = True,
    max_trails: int = 120,
) -> tuple[list[dict[str, Any]], str]:
    """
    Returns `(trails, source_label)` overlapping the `[lat ± span_m/2, lon ± span_m/2]` square.
    Uses bundled flagship park packs first, then cached on-demand OSM Overpass for nationwide areas.
    """
    half_m = max(2000.0, float(span_m)) * 0.52
    dlat = half_m / M_PER_DEG_LAT
    dlon = half_m / meters_per_deg_lon(lat)
    min_lat, max_lat = lat - dlat, lat + dlat
    min_lon, max_lon = lon - dlon, lon + dlon

    park_id = detect_park_for_coord(lat, lon)
    if park_id is not None:
        all_trails = load_park_trails(park_id)
        if all_trails:
            filtered = []
            for t in all_trails:
                bb = t.get("bbox")
                if not bb:
                    continue
                if bb[2] >= min_lat and bb[0] <= max_lat and bb[3] >= min_lon and bb[1] <= max_lon:
                    filtered.append(t)
            if filtered:
                return filtered[:max_trails], f"park_pack:{park_id}"

    # Nationwide cached on-demand OSM Overpass fallback
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_key = f"osm_trails_{round(lat, 2):.2f}_{round(lon, 2):.2f}_{int(round(span_m / 1000.0))}km.json"
    cache_path = CACHE_DIR / cache_key
    if cache_path.exists():
        age_s = time.time() - cache_path.stat().st_mtime
        if age_s < 7 * 86400:
            try:
                doc = json.loads(cache_path.read_text(encoding="utf-8"))
                trails = [_attach_bbox(t) for t in doc.get("trails", [])]
                return trails[:max_trails], "osm_overpass_cache"
            except Exception:
                pass

    if not allow_overpass:
        return [], "none"

    try:
        # Cap Overpass query bbox to <= 16 km square so queries return quickly
        ov_half = min(half_m, 8000.0)
        ov_dlat = ov_half / M_PER_DEG_LAT
        ov_dlon = ov_half / meters_per_deg_lon(lat)
        trails = fetch_osm_trails_overpass(
            lat - ov_dlat,
            lon - ov_dlon,
            lat + ov_dlat,
            lon + ov_dlon,
            timeout_s=6.0,
            max_trails=max_trails,
        )
        cache_path.write_text(json.dumps({"lat": lat, "lon": lon, "trails": trails}), encoding="utf-8")
        return trails[:max_trails], "osm_overpass_live"
    except Exception:
        return [], "osm_unavailable"


# ============================================================================
# Hard DEM Slope & Cliff-Dropoff Safety Guard + Trail Proximity Matcher
# ============================================================================
def _sample_raster_m(
    raster: tuple[int, int, float, float, float, float, Any],
    lat: float,
    lon: float,
) -> float:
    w, h, lon_nw, lat_nw, dx_deg, dy_deg, grid = raster
    fx = (lon - lon_nw) / dx_deg
    fy = (lat_nw - lat) / dy_deg
    if fx < 0.0 or fy < 0.0 or fx >= w - 1 or fy >= h - 1:
        ix = max(0, min(w - 1, int(round(fx))))
        iy = max(0, min(h - 1, int(round(fy))))
        v = float(grid[iy * w + ix])
        return v if math.isfinite(v) and v > -1000.0 else 0.0
    ix = int(fx)
    iy = int(fy)
    tx = fx - ix
    ty = fy - iy
    z00 = float(grid[iy * w + ix])
    z10 = float(grid[iy * w + ix + 1])
    z01 = float(grid[(iy + 1) * w + ix])
    z11 = float(grid[(iy + 1) * w + ix + 1])
    vals = [z for z in (z00, z10, z01, z11) if math.isfinite(z) and z > -1000.0]
    if len(vals) < 4:
        return sum(vals) / len(vals) if vals else 0.0
    top = z00 * (1.0 - tx) + z10 * tx
    bot = z01 * (1.0 - tx) + z11 * tx
    return top * (1.0 - ty) + bot * ty


def compute_dem_slope_and_cliff(
    raster: tuple[int, int, float, float, float, float, Any],
    lat: float,
    lon: float,
    *,
    step_m: float = 15.0,
) -> dict[str, Any]:
    """
    Computes local terrain slope (degrees) and steepest 15 m cliff dropoff angle from a 3DEP raster.
    Hard safety guard:
      - slope_deg > 28° => unsafe / steep
      - max_dropoff_deg_15m > 45° => cliff hazard
    """
    dlat = step_m / M_PER_DEG_LAT
    dlon = step_m / meters_per_deg_lon(lat)
    z_c = _sample_raster_m(raster, lat, lon)
    z_n = _sample_raster_m(raster, lat + dlat, lon)
    z_s = _sample_raster_m(raster, lat - dlat, lon)
    z_e = _sample_raster_m(raster, lat, lon + dlon)
    z_w = _sample_raster_m(raster, lat, lon - dlon)

    dz_dy = (z_n - z_s) / (2.0 * step_m)
    dz_dx = (z_e - z_w) / (2.0 * step_m)
    slope_deg = math.degrees(math.atan(math.hypot(dz_dx, dz_dy)))

    # 8-direction 15 m radial dropoff check for cliff ledges
    diag = step_m / math.sqrt(2.0)
    diag_dlat = diag / M_PER_DEG_LAT
    diag_dlon = diag / meters_per_deg_lon(lat)
    ring_z = (
        z_n,
        z_s,
        z_e,
        z_w,
        _sample_raster_m(raster, lat + diag_dlat, lon + diag_dlon),
        _sample_raster_m(raster, lat + diag_dlat, lon - diag_dlon),
        _sample_raster_m(raster, lat - diag_dlat, lon + diag_dlon),
        _sample_raster_m(raster, lat - diag_dlat, lon - diag_dlon),
    )
    max_drop_m = max(0.0, max(z_c - z for z in ring_z))
    max_dropoff_deg = math.degrees(math.atan(max_drop_m / step_m))

    is_steep = slope_deg > MAX_SAFE_SLOPE_DEG
    is_cliff = max_dropoff_deg > MAX_SAFE_CLIFF_DROPOFF_DEG
    return {
        "elevation_m": round(z_c, 2),
        "elevation_ft": round(z_c * 3.28084, 1),
        "slope_deg": round(slope_deg, 1),
        "max_dropoff_deg_15m": round(max_dropoff_deg, 1),
        "is_steep": is_steep,
        "is_cliff_hazard": bool(is_steep or is_cliff),
    }


def _point_to_segment_dist_m(
    lat: float,
    lon: float,
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    m_lon: float,
) -> float:
    px = (lon - lon1) * m_lon
    py = (lat - lat1) * M_PER_DEG_LAT
    ax = (lon2 - lon1) * m_lon
    ay = (lat2 - lat1) * M_PER_DEG_LAT
    len2 = ax * ax + ay * ay
    if len2 <= 1e-6:
        return math.hypot(px, py)
    t = max(0.0, min(1.0, (px * ax + py * ay) / len2))
    dx = px - t * ax
    dy = py - t * ay
    return math.hypot(dx, dy)


def format_access_badge(
    *,
    on_trail: bool,
    distance_to_trail_m: float,
    route_miles: float,
    gain_ft: int,
    is_cliff_hazard: bool,
) -> str:
    if is_cliff_hazard:
        return "Cliff / Steep Hazard"
    if not on_trail:
        return f"Off-Trail ({int(round(distance_to_trail_m))} m)"
    if route_miles <= 0.35 and gain_ft <= 120:
        return "Pullout / Short Walk"
    if route_miles <= 2.2 and gain_ft <= 550:
        return f"Easy Trail ({route_miles:.1f} mi)"
    if route_miles <= 5.5 and gain_ft <= 1500:
        return f"Moderate Hike ({route_miles:.1f} mi)"
    return f"Strenuous Hike ({route_miles:.1f} mi)"


def find_nearest_trail(
    lat: float,
    lon: float,
    trails: list[dict[str, Any]],
    *,
    max_search_m: float = 2500.0,
) -> dict[str, Any] | None:
    """Finds the nearest mapped trail polyline to `(lat, lon)` using bbox pruning + segment distance."""
    if not trails:
        return None
    m_lon = meters_per_deg_lon(lat)
    pad_lat = max_search_m / M_PER_DEG_LAT
    pad_lon = max_search_m / m_lon

    best_dist = float("inf")
    best_trail: dict[str, Any] | None = None

    for t in trails:
        bb = t.get("bbox")
        if bb:
            if (
                lat < bb[0] - pad_lat
                or lat > bb[2] + pad_lat
                or lon < bb[1] - pad_lon
                or lon > bb[3] + pad_lon
            ):
                continue
        coords = t.get("coords") or []
        for i in range(1, len(coords)):
            d = _point_to_segment_dist_m(
                lat, lon, coords[i - 1][0], coords[i - 1][1], coords[i][0], coords[i][1], m_lon
            )
            if d < best_dist:
                best_dist = d
                best_trail = t
                if best_dist <= 5.0:
                    break

    if best_trail is None or best_dist > max_search_m:
        return None

    on_trail = best_dist <= MAX_TRAIL_SPUR_M
    route_mi = float(best_trail.get("distance_miles") or 0.0)
    gain_ft = int(best_trail.get("elevation_gain_ft") or 0)
    return {
        "trail_id": best_trail.get("id", ""),
        "trail_name": best_trail.get("name", "Mapped Trail"),
        "distance_m": round(best_dist, 1),
        "on_trail": on_trail,
        "route_distance_miles": round(route_mi, 2),
        "elevation_gain_ft": gain_ft,
        "difficulty": best_trail.get("difficulty", "Moderate"),
        "access_badge": format_access_badge(
            on_trail=on_trail,
            distance_to_trail_m=best_dist,
            route_miles=route_mi,
            gain_ft=gain_ft,
            is_cliff_hazard=False,
        ),
    }


def evaluate_reachability(
    raster: tuple[int, int, float, float, float, float, Any],
    lat: float,
    lon: float,
    trails: list[dict[str, Any]],
) -> dict[str, Any]:
    """Runs combined DEM cliff/slope guard + nearest mapped trail check for any coordinate."""
    dem = compute_dem_slope_and_cliff(raster, lat, lon)
    nearest = find_nearest_trail(lat, lon, trails)

    on_trail = bool(nearest and nearest["on_trail"])
    is_cliff = bool(dem["is_cliff_hazard"])
    reachable = bool(on_trail and not is_cliff)

    if is_cliff:
        tier = "cliff_hazard"
        reason = (
            f"Not safely reachable: {dem['slope_deg']:.0f}° local slope / "
            f"{dem['max_dropoff_deg_15m']:.0f}° dropoff within 15 m."
        )
        badge = "Cliff / Steep Hazard"
    elif on_trail and nearest is not None:
        tier = "safe_trail"
        reason = (
            f"Reachable via {nearest['trail_name']} ({nearest['distance_m']:.0f} m from trail, "
            f"{dem['slope_deg']:.0f}° slope)."
        )
        badge = nearest["access_badge"]
    elif nearest is not None:
        tier = "off_trail_safe"
        reason = (
            f"Off-trail ({int(round(nearest['distance_m']))} m from {nearest['trail_name']}, "
            f"{dem['slope_deg']:.0f}° slope)."
        )
        badge = f"Off-Trail ({int(round(nearest['distance_m']))} m)"
    else:
        tier = "no_mapped_trail"
        reason = f"No mapped trail within 2.5 km ({dem['slope_deg']:.0f}° slope)."
        badge = "No Mapped Trail"

    return {
        "reachable": reachable,
        "on_trail": on_trail,
        "is_cliff_hazard": is_cliff,
        "safety_tier": tier,
        "safety_reason": reason,
        "access_badge": badge,
        "elevation_m": dem["elevation_m"],
        "elevation_ft": dem["elevation_ft"],
        "slope_deg": dem["slope_deg"],
        "max_dropoff_deg_15m": dem["max_dropoff_deg_15m"],
        "nearest_trail": nearest,
    }
