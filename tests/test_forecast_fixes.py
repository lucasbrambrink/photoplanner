"""
Regression tests for forecasting pipeline fixes across:
- `corridor_solver.py` (METAR station distance, GOES-decoupled RAOB/METAR, broadened coastal zones,
  consistent calibrated hourly timeline, trust_badge keys)
- `terrain_coupling.py` (zero-fog dry-inversion guard, trailhead start_elev_ft & descent into fog,
  calibrated probability coherence)
- `regional_hunter.py` (Moody Storm-Break Shafts decoupled from forecast uncertainty, directional
  lake_mirror_reflection preserved, inland Smokies archetype, best_phases preference, seeing_score)
- `alert_engine.py` & `alert_delivery.py` (WATCH mirror/phenomenon & low-P50 guards, lead_window
  enforcement, per-spot & multi-phase deduplication, honest archetype alert wording)
- `rust_worker.py` (`PHOTOPLANNER_SRTM_MAX_TILES` fallback)
"""

from __future__ import annotations

import datetime as dt
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from planner.rust_worker import RustWorkerClient
from planner.weather import alert_delivery, alert_engine
from planner.weather.corridor_solver import (
    _blend_nowcast_into_station,
    _is_coastal_california,
    _is_coastal_marine_zone,
)
from planner.weather.regional_hunter import (
    REGIONAL_SPOT_CATALOG,
    classify_spot_phenomena_and_attribution,
)
from planner.weather.terrain_coupling import (
    compute_probabilistic_fog_bands,
    compute_trail_fog_breakout_mileposts,
)


class TestCorridorSolverAssimilationFixes(unittest.TestCase):
    def _base_sounding(self) -> dict:
        return {
            "temp_2m_c": 18.0,
            "rh_2m_pct": 55.0,
            "visibility_m": 24000.0,
            "lcl_asl_m": 1200.0,
            "inv_base_asl_m": 400.0,
            "inv_top_asl_m": 650.0,
            "inv_jump_k": 1.2,
            "cloud_low_pct": 20,
            "cloud_mid_pct": 10,
            "cloud_high_pct": 15,
            "wind_850_uv_ms": (5.0, 0.0),
            "wind_500_uv_ms": (10.0, 0.0),
            "wind_250_uv_ms": (25.0, 0.0),
            "rust_station": {
                "distance_km": 0.0,
                "lat": 37.92,
                "lon": -122.59,
                "surface_elevation_m": 100.0,
                "surface_temp_c": 18.0,
                "aod_550nm": 0.07,
                "cloud_bands": [],
            },
        }

    def test_metar_uses_true_station_distance_not_corridor_zero(self) -> None:
        snd = self._base_sounding()
        far_station = {
            "station_id": "KFAR",
            "distance_km": 82.0,
            "station_lat": 38.60,
            "station_lon": -122.59,
            "station_elevation_m": 100.0,
            "temp_c": 4.0,
            "rh_pct": 98.0,
            "visibility_m": 800.0,
            "aod_550nm_proxy": 0.45,
            "lcl_asl_m": 150.0,
            "low_cloud_fraction": 1.0,
            "cloud_layers": [{"base_asl_m": 150.0, "amount": "OVC"}],
        }
        blended = _blend_nowcast_into_station(
            snd,
            goes_data=None,
            station_obs=far_station,
            lead_minutes=30.0,
            w_nowcast=0.0,
            w_obs_fallback=0.85,
        )
        # Station 82 km away (>65 km gate) must NOT override temperature, RH, visibility, or AOD!
        self.assertAlmostEqual(blended["temp_2m_c"], 18.0, places=2)
        self.assertAlmostEqual(blended["rh_2m_pct"], 55.0, places=1)
        self.assertAlmostEqual(blended["visibility_m"], 24000.0, places=0)
        self.assertAlmostEqual(blended["rust_station"]["aod_550nm"], 0.07, places=3)

    def test_raob_and_metar_still_assimilate_when_goes_is_none(self) -> None:
        snd = self._base_sounding()
        near_station = {
            "station_id": "KSFO",
            "distance_km": 12.0,
            "station_lat": 37.82,
            "station_lon": -122.55,
            "station_elevation_m": 50.0,
            "temp_c": 11.0,
            "rh_pct": 92.0,
            "visibility_m": 4000.0,
            "low_cloud_fraction": 0.90,
            "cloud_layers": [{"base_asl_m": 250.0, "amount": "OVC"}],
        }
        raob = {
            "station_id": "KOAK",
            "station_lat": 37.74,
            "station_lon": -122.22,
            "offset_hours_from_target": 1.0,
            "inversion_strength_k": 7.5,
            "inversion_base_asl_m": 320.0,
            "inversion_top_asl_m": 580.0,
            "saturated_stratus_top_asl_m": 410.0,
        }
        blended = _blend_nowcast_into_station(
            snd,
            goes_data=None,
            station_obs=near_station,
            lead_minutes=45.0,
            w_nowcast=0.0,
            raob_obs=raob,
            is_coastal_loc=True,
            w_obs_fallback=0.80,
        )
        self.assertTrue(blended.get("raob_assimilated"))
        self.assertLess(blended["inv_top_asl_m"], 550.0)
        self.assertLess(blended["temp_2m_c"], 16.0)
        self.assertGreater(blended["cloud_low_pct"], 40)

    def test_coastal_marine_zone_covers_olympic_acadia_hawaii_without_inland_peaks(self) -> None:
        self.assertTrue(_is_coastal_marine_zone(37.92, -122.59))  # Mt. Tamalpais CA
        self.assertTrue(_is_coastal_marine_zone(47.71, -124.41))  # Ruby Beach, Olympic WA
        self.assertTrue(_is_coastal_marine_zone(44.35, -68.22))   # Acadia ME
        self.assertTrue(_is_coastal_marine_zone(20.71, -156.25))  # Haleakala HI
        self.assertTrue(_is_coastal_california(47.71, -124.41))   # Alias matches
        self.assertFalse(_is_coastal_marine_zone(37.74, -119.53)) # Half Dome, Yosemite
        self.assertFalse(_is_coastal_marine_zone(46.85, -121.76)) # Mt. Rainier (inland Cascade)
        self.assertFalse(_is_coastal_marine_zone(35.56, -83.50))  # Great Smoky Mountains NC


class TestTerrainCouplingFixes(unittest.TestCase):
    def test_dry_inversion_zero_fog_returns_no_fog_deck(self) -> None:
        res = compute_probabilistic_fog_bands(
            fog_top_ft=2500,
            fog_base_ft=1500,
            target_elev_ft=1000,
            inversion_delta_t_f=5.0,
            lead_hours=2.0,
            fog_pct=0.0,
        )
        self.assertEqual(res["breakout_verdict"], "NO_FOG_DECK")
        self.assertGreaterEqual(res["summit_above_fog_prob_pct"], 95.0)

    def test_trail_breakout_uses_start_elevation_and_detects_descent_into_fog(self) -> None:
        # Rim-to-valley descending trail: starts at 4,000 ft (1219 m), descends to 1,500 ft (457 m)
        trail = [[-122.50 + i * 0.005, 37.90, 1219.2 - i * 84.7] for i in range(10)]
        bands = {"fog_top_p10_ft": 2100, "fog_top_p50_ft": 2500, "fog_top_p90_ft": 2900}
        res = compute_trail_fog_breakout_mileposts(trail, bands)
        self.assertEqual(res["trail_start_elev_ft"], 4000)
        self.assertIn("4,000 ft", res["guidance"])
        self.assertNotIn("Trailhead (1,500 ft)", res["guidance"])
        self.assertIsNotNone(res["descent_into_fog_p50"])
        self.assertIn("descends into fog", res["guidance"])

    def test_72h_fog_lid_sigma_exceeds_old_680ft_cap(self) -> None:
        res = compute_probabilistic_fog_bands(
            fog_top_ft=1800,
            fog_base_ft=600,
            target_elev_ft=2500,
            inversion_delta_t_f=1.5,
            lead_hours=72.0,
            raob_assimilated=False,
            is_coastal=True,
        )
        self.assertGreater(res["fog_lid_sigma_ft"], 900)


class TestRegionalHunterAndAlertFixes(unittest.TestCase):
    def test_smokies_not_tagged_coastal_ridge(self) -> None:
        for sid in ("kuwohi_smokies", "craggy_pinnacle"):
            sp = next(s for s in REGIONAL_SPOT_CATALOG if s["id"] == sid)
            self.assertNotEqual(sp["archetype"], "coastal_ridge")

    def test_moody_storm_breaks_does_not_reward_clear_sky_72h_uncertainty(self) -> None:
        spot = next(s for s in REGIONAL_SPOT_CATALOG if s["id"] == "half_dome")
        uncertain_72h_doc = {
            "corridor_direction": "W",
            "alpenglow_score": 40,
            "canvas_score": 25,
            "cloud_low_pct": 5,
            "cloud_mid_pct": 5,
            "cloud_high_pct": 10,
            "fog_top_ft": 500,
            "sun_elevation_deg": 1.0,
            "wind_mph": 6,
            "wind_dir_deg": 270,
            "data_provenance": {"nowcast": {"epistemic_sigma_pct": 28.0}},
            "corridor_raycast": {
                "expected_transmittance_pct": 35.0,
                "transmittance_p10_pct": 15.0,
                "transmittance_p90_pct": 55.0,
                "dominant_blocker_label": "clear_corridor",
                "dominant_blocker_distance_km": 0.0,
                "terrain_horizon_deg": 0.0,
            },
            "calibrated_probabilities": {
                "transmittance_p10_pct": 10.0,
                "transmittance_p50_pct": 38.0,
                "transmittance_p90_pct": 72.0,
            },
        }
        res = classify_spot_phenomena_and_attribution(spot, uncertain_72h_doc, eval_phase="sunset")
        tags = [p["tag"] for p in res["phenomena"]]
        self.assertNotIn("Moody Storm-Break Shafts", tags)

    def test_directional_solver_mirror_index_is_preserved(self) -> None:
        lake_spot = next(s for s in REGIONAL_SPOT_CATALOG if s["id"] == "maroon_bells")
        doc = {
            "corridor_direction": "E",
            "alpenglow_score": 78,
            "canvas_score": 65,
            "cloud_low_pct": 10,
            "cloud_mid_pct": 10,
            "cloud_high_pct": 35,
            "sun_elevation_deg": 1.5,
            "wind_mph": 18,
            "wind_dir_deg": 90,
            "lake_mirror_reflection": {
                "mirror_index": 22,
                "wind_from_cardinal": "E",
                "grade": "Wind-Chopped Surface",
            },
            "corridor_raycast": {"expected_transmittance_pct": 65.0, "terrain_horizon_deg": 18.0},
            "calibrated_probabilities": {"transmittance_p10_pct": 50.0, "transmittance_p50_pct": 68.0, "transmittance_p90_pct": 85.0},
        }
        res = classify_spot_phenomena_and_attribution(lake_spot, doc, eval_phase="sunrise")
        self.assertEqual(res["metrics"]["mirror_index"], 22)
        self.assertNotIn("Alpine Mirror Reflection", [p["tag"] for p in res["phenomena"]])

    def test_watch_gate_does_not_bypass_failed_mirror_or_phenomenon_or_low_p50(self) -> None:
        lake_rule = {
            "id": "wl_lake",
            "name": "Maroon Mirror",
            "min_calibrated_p50_pct": 50.0,
            "min_mirror_index": 75.0,
            "min_opportunity_score": 65.0,
            "target_phenomena": ["Alpine Mirror Reflection"],
        }
        windy_spot = {
            "spot_id": "maroon_bells",
            "name": "Maroon Bells",
            "opportunity_score": 72,
            "primary_phenomenon": "Direct Alpine Alpenglow",
            "phenomena": [{"tag": "Direct Alpine Alpenglow", "score": 75}],
            "metrics": {
                "calibrated_p10_pct": 45.0,
                "calibrated_p50_pct": 65.0,
                "calibrated_p90_pct": 85.0,
                "mirror_index": 18.0,
            },
        }
        self.assertEqual(alert_engine.evaluate_alert_gate(lake_rule, windy_spot)["decision"], "SUPPRESS")

        # Low P50 (15%) with huge +72h P90 (60%) must SUPPRESS instead of WATCH fatigue
        beam_rule = {
            "id": "wl_beam",
            "name": "Beam Rule",
            "min_calibrated_p50_pct": 50.0,
            "min_opportunity_score": 60.0,
        }
        wide_uncertain = {
            "spot_id": "half_dome",
            "name": "Half Dome",
            "opportunity_score": 52,
            "primary_phenomenon": "Muted / Flat Light",
            "phenomena": [],
            "metrics": {
                "calibrated_p10_pct": 2.0,
                "calibrated_p50_pct": 15.0,
                "calibrated_p90_pct": 62.0,
            },
        }
        self.assertEqual(alert_engine.evaluate_alert_gate(beam_rule, wide_uncertain)["decision"], "SUPPRESS")

    def test_per_spot_and_both_phase_deduplication(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "wl.sqlite3"
            rule = alert_engine.create_watchlist_rule(
                name="Bay Both Phases",
                region="bay_area",
                phase="both",
                notify_email="test@example.com",
                db_path=db,
            )
            ev_sr_a = {
                "rule_id": rule["id"],
                "spot_id": "mt_tam_east",
                "spot_name": "Mt. Tam",
                "phase": "sunrise",
                "decision": "TRIGGER",
                "calibrated_p10_p50_p90": [55.0, 75.0, 90.0],
                "opportunity_score": 82,
            }
            ev_ss_a = {**ev_sr_a, "phase": "sunset"}
            ev_ss_b = {**ev_ss_a, "spot_id": "hawk_hill", "spot_name": "Hawk Hill"}

            with mock.patch.object(alert_delivery, "deliver_alert_for_evaluation", return_value={"delivered": True, "dry_run": False}):
                r1 = alert_delivery.dispatch_due_alerts(
                    date_str="2026-11-20",
                    dry_run=False,
                    db_path=db,
                    evaluator_fn=lambda _r, **_kw: [ev_sr_a, ev_ss_a, ev_ss_b],
                )
                self.assertEqual(r1["n_sent"], 3)
                # Second run same day must deduplicate ALL 3 (sunrise AND sunset AND both spots!)
                r2 = alert_delivery.dispatch_due_alerts(
                    date_str="2026-11-20",
                    dry_run=False,
                    db_path=db,
                    evaluator_fn=lambda _r, **_kw: [ev_sr_a, ev_ss_a, ev_ss_b],
                )
                self.assertEqual(r2["n_sent"], 0)
                self.assertEqual(r2["n_skipped_dedup"], 3)

    def test_lead_window_enforced_in_live_rule_evaluation(self) -> None:
        rule = {
            "id": "wl_3h",
            "name": "3h Nowcast Rule",
            "spot_id": "mt_tam_east",
            "phase": "sunset",
            "lead_window": "3h",
        }
        now_utc = dt.datetime(2026, 6, 15, 12, 0, tzinfo=dt.timezone.utc)
        # Sunset on 2026-06-18 is ~+80h away, way beyond 3h lead_window -> must SUPPRESS without calling solver!
        with mock.patch("planner.weather.alert_engine.solve_weather_and_corridor") as m_solve:
            evs = alert_engine.evaluate_watchlist_rule_live(
                rule, date_str="2026-06-18", replay_mode="auto", now_utc=now_utc
            )
            self.assertEqual(len(evs), 1)
            self.assertEqual(evs[0]["decision"], "SUPPRESS")
            self.assertIn("lead_window", evs[0]["reason"])
            m_solve.assert_not_called()

    def test_rust_worker_reads_srtm_max_tiles_fallback_env_var(self) -> None:
        with mock.patch.dict(os.environ, {"PHOTOPLANNER_SRTM_MAX_TILES": "17"}, clear=False):
            os.environ.pop("PHOTOPLANNER_MAX_SRTM_TILES", None)
            client = RustWorkerClient()
            self.assertEqual(client.max_srtm_tiles, 17)


if __name__ == "__main__":
    unittest.main()
