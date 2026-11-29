"""
Tests for LightFinder Map-First Quiet Light Explorer:
  - DEM slope & 15m cliff-dropoff safety filter
  - Terrain-blocked 360° horizon sunrise/sunset deltas
  - Algorithmic Solitude / Crowd-Tier scoring & live fog-lid weather re-ranking
  - 1-tap crowd check-ins (`empty` | `moderate` | `packed`) in field reports
  - ASGI routes: `/api/parks`, `/api/spot-light`, `/api/park-explorer`
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import api_server
from planner import field_reports
from planner.quiet_light import (
    compute_terrain_blocked_solar_day,
    discover_quiet_viewpoints,
    inspect_spot_light,
)
from planner.trail_packs import (
    compute_dem_slope_and_cliff,
    evaluate_reachability,
    list_flagship_parks,
)
from tests.test_api_server import _call_asgi


def _make_synthetic_raster(
    center_lat: float,
    center_lon: float,
    elev_fn,
    *,
    size: int = 121,
    span_m: float = 12000.0,
):
    m_per_lat = 111_132.92
    m_per_lon = 111_412.84 * np.cos(np.radians(center_lat))
    half_lat = (span_m * 0.5) / m_per_lat
    half_lon = (span_m * 0.5) / m_per_lon
    lat_nw = center_lat + half_lat
    lon_nw = center_lon - half_lon
    dx_deg = (2.0 * half_lon) / (size - 1)
    dy_deg = (2.0 * half_lat) / (size - 1)
    grid = np.zeros((size, size), dtype=np.float32)
    for iy in range(size):
        la = lat_nw - iy * dy_deg
        for ix in range(size):
            lo = lon_nw + ix * dx_deg
            grid[iy, ix] = float(elev_fn(la, lo))
    return (size, size, lon_nw, lat_nw, dx_deg, dy_deg, grid.ravel())


class TestQuietLightEngine(unittest.TestCase):
    def setUp(self) -> None:
        api_server.RATE_LIMITER.reset()

    def test_dem_cliff_safety_rejects_steep_cliff_and_passes_gentle_trail(self) -> None:
        lat0, lon0 = 37.745, -119.55
        # Flat bench at 1200m
        flat_raster = _make_synthetic_raster(lat0, lon0, lambda la, lo: 1200.0, size=61, span_m=1200.0)
        safe = compute_dem_slope_and_cliff(flat_raster, lat0, lon0)
        self.assertFalse(safe["is_cliff_hazard"])
        self.assertLessEqual(safe["slope_deg"], 1.0)

        # Sheer 60° cliff drop right next to (lat0, lon0)
        def cliff_elev(la: float, lo: float) -> float:
            dx_m = (lo - lon0) * 88000.0
            return 1500.0 if dx_m <= 2.0 else 1500.0 - dx_m * 2.2

        cliff_raster = _make_synthetic_raster(lat0, lon0, cliff_elev, size=81, span_m=800.0)
        hazard = compute_dem_slope_and_cliff(cliff_raster, lat0, lon0)
        self.assertTrue(hazard["is_cliff_hazard"])
        self.assertGreater(hazard["max_dropoff_deg_15m"], 45.0)

    def test_terrain_blocked_canyon_delays_sunrise_and_advances_sunset(self) -> None:
        lat0, lon0 = 37.745, -119.55

        # Deep N-S canyon with 1,800m walls 1.5 km to the east and west
        def canyon_elev(la: float, lo: float) -> float:
            dx_m = abs((lo - lon0) * 88000.0)
            if dx_m >= 1200.0:
                return 1200.0 + min(1800.0, (dx_m - 1200.0) * 1.6)
            return 1200.0

        canyon_raster = _make_synthetic_raster(lat0, lon0, canyon_elev, size=91, span_m=10000.0)
        solar = compute_terrain_blocked_solar_day(canyon_raster, lat0, lon0, "2026-06-21")
        self.assertGreater(solar["sunrise_delay_min"], 20)
        self.assertGreater(solar["sunset_early_min"], 20)
        self.assertEqual(len(solar["horizon_profile"]), 72)

    def test_weather_fog_lid_reranks_ridge_above_valley_and_prefers_quiet_over_hotspot(self) -> None:
        lat0, lon0 = 37.5540, -122.4945

        # West-to-east gentle slope: south is high ridge (700m / ~2300ft), north is low valley (200m / ~656ft)
        def slope_elev(la: float, lo: float) -> float:
            dy_m = (la - lat0) * 111_132.92
            return max(120.0, min(750.0, 450.0 - dy_m * 0.08))

        raster = _make_synthetic_raster(lat0, lon0, slope_elev, size=81, span_m=10000.0)
        trails = [
            {
                "id": "high_quiet_ridge",
                "name": "Quiet High Ridge Trail",
                "distance_miles": 2.4,
                "elevation_gain_ft": 780,
                "difficulty": "Moderate",
                "coords": [[lat0 - 0.028, lon0], [lat0 - 0.030, lon0 + 0.004]],
                "bbox": [lat0 - 0.030, lon0, lat0 - 0.028, lon0 + 0.004],
            },
            {
                "id": "low_valley_trail",
                "name": "Low Foggy Valley Trail",
                "distance_miles": 2.2,
                "elevation_gain_ft": 250,
                "difficulty": "Easy",
                "coords": [[lat0 + 0.028, lon0], [lat0 + 0.030, lon0 + 0.004]],
                "bbox": [lat0 + 0.028, lon0, lat0 + 0.030, lon0 + 0.004],
            },
        ]
        foggy_weather = {
            "fog_top_p50_ft": 1500.0,
            "valley_inversion_fog_pct": 85.0,
            "cloud_low_pct": 75.0,
            "cloud_high_pct": 30.0,
            "calibrated_light_odds_pct": 72.0,
            "light_archetypes": [{"id": "cloud_sea", "label": "Cloud Sea", "probability_pct": 78.0}],
        }
        orig_db = field_reports.DEFAULT_FIELD_REPORTS_DB
        with tempfile.TemporaryDirectory() as td:
            field_reports.DEFAULT_FIELD_REPORTS_DB = Path(td) / "fr.sqlite3"
            try:
                vps = discover_quiet_viewpoints(
                    raster,
                    trails,
                    lat0,
                    lon0,
                    "2026-06-21",
                    park_id="sf_coast",
                    phase="sunset",
                    weather_report=foggy_weather,
                    crowd_filter="all",
                    max_miles=6.0,
                )
            finally:
                field_reports.DEFAULT_FIELD_REPORTS_DB = orig_db

        self.assertGreaterEqual(len(vps), 2)
        self.assertEqual(vps[0]["trail_name"], "Quiet High Ridge Trail")
        self.assertEqual(vps[0]["fog_status"], "above_fog")
        low_vp = next(v for v in vps if v["trail_name"] == "Low Foggy Valley Trail")
        self.assertEqual(low_vp["fog_status"], "in_fog")
        self.assertGreater(vps[0]["quiet_light_score"], low_vp["quiet_light_score"] + 15.0)

    def test_field_reports_crowd_level_and_spatial_feedback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "field_reports.sqlite3"
            field_reports.submit_field_report(
                spot_name="Quiet Ledge",
                lat=37.7450,
                lon=-119.5500,
                date="2026-06-21",
                outcome="epic",
                crowd_level="empty",
                db_path=db,
            )
            field_reports.submit_field_report(
                spot_name="Quiet Ledge",
                lat=37.7451,
                lon=-119.5501,
                date="2026-06-22",
                outcome="partial",
                crowd_level="empty",
                db_path=db,
            )
            summary = field_reports.summarize_field_reports(spot_name="Quiet Ledge", db_path=db)
            self.assertEqual(summary["crowd_counts"]["empty"], 2)
            self.assertEqual(summary["dominant_crowd_level"], "empty")

            fb = field_reports.get_crowd_feedback_near(37.7450, -119.5500, db_path=db)
            self.assertEqual(fb["total"], 2)
            self.assertGreater(fb["solitude_delta"], 0.0)

    def test_asgi_parks_spot_light_and_park_explorer_routes(self) -> None:
        st, _, body = _call_asgi("GET", "/api/parks")
        self.assertEqual(st, 200)
        parks = json.loads(body)["parks"]
        park_ids = {p["id"] for p in parks}
        self.assertEqual(park_ids, {"yosemite", "sf_coast", "zion", "grand_teton", "olympic"})

        lat0, lon0 = 37.5540, -122.4945
        flat_raster = _make_synthetic_raster(lat0, lon0, lambda la, lo: 550.0, size=61, span_m=12000.0)
        with (
            patch("server.fetch_or_load_full_3dep_raster", return_value=flat_raster),
            patch("api_server.fetch_7day_best_days", return_value=[]),
        ):
            st_s, _, body_s = _call_asgi(
                "GET", f"/api/spot-light?lat={lat0}&lon={lon0}&date=2026-06-21&phase=sunset"
            )
            self.assertEqual(st_s, 200)
            spot = json.loads(body_s)
            self.assertIn("sunrise", spot)
            self.assertIn("sunset", spot)
            self.assertIn("reachability", spot)
            self.assertIn("best_season", spot)

            st_e, _, body_e = _call_asgi(
                "GET", "/api/park-explorer?park=sf_coast&date=2026-06-21&phase=sunset&crowd=all&include_best_days=false"
            )
            self.assertEqual(st_e, 200)
            exp = json.loads(body_e)
            self.assertEqual(exp["park_id"], "sf_coast")
            self.assertGreater(exp["trail_count"], 0)
            self.assertGreater(len(exp["viewpoints"]), 0)


if __name__ == "__main__":
    unittest.main()
