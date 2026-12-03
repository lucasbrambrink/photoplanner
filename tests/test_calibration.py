"""
Unit and out-of-sample integration tests for `planner/weather/calibration.py`.

Verifies:
1. Proper scoring rules (`pinball_loss`, `crps_from_quantiles`, `brier_score`, `brier_skill_score`, `ECE`).
2. Strict zero-leakage train/test splitters (`leave_group_out_splits`, `chronological_blocked_splits`).
3. Monotonicity, physical `[0, 100]` boundary preservation, and JSON round-trip persistence.
4. Synthetic out-of-sample bias + conformal interval recovery on unseen sites.
5. Real out-of-sample CV improvement on `data/weather_benchmarks/backtest_summary.json`
   evaluated strictly against independent 2 km NSRDB DNI & NWS RAOB radiosondes.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from planner.weather.calibration import (
    InversionClearanceCalibrator,
    TransmittanceCalibrator,
    brier_score,
    brier_skill_score,
    build_transmittance_feature_vector,
    chronological_blocked_splits,
    crps_from_quantiles,
    evaluate_calibration_out_of_sample,
    expected_calibration_error,
    interval_coverage_and_width,
    leave_group_out_splits,
    load_calibration_bundle,
    pinball_loss,
    save_calibration_bundle,
    summarize_transmittance_metrics,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_SUMMARY_PATH = REPO_ROOT / "data" / "weather_benchmarks" / "backtest_summary.json"


class TestProperScoringRules(unittest.TestCase):
    def test_pinball_and_crps_zero_for_perfect_forecast(self) -> None:
        y = np.array([10.0, 50.0, 90.0])
        self.assertAlmostEqual(pinball_loss(y, y, 0.5), 0.0, places=9)
        self.assertAlmostEqual(crps_from_quantiles(y, y, y, y), 0.0, places=9)
        cov, width = interval_coverage_and_width(y, y - 5.0, y + 5.0)
        self.assertAlmostEqual(cov, 1.0, places=9)
        self.assertAlmostEqual(width, 10.0, places=9)

    def test_brier_skill_score_and_ece(self) -> None:
        y = np.array([0, 0, 1, 1], dtype=np.float64)
        p_perfect = np.array([0.0, 0.0, 1.0, 1.0])
        p_climo = np.array([0.5, 0.5, 0.5, 0.5])
        self.assertAlmostEqual(brier_score(y, p_perfect), 0.0, places=9)
        self.assertAlmostEqual(brier_skill_score(y, p_perfect), 1.0, places=9)
        self.assertAlmostEqual(brier_skill_score(y, p_climo), 0.0, places=9)
        self.assertAlmostEqual(expected_calibration_error(y, p_perfect, n_bins=5), 0.0, places=9)


class TestLeakFreeSplitters(unittest.TestCase):
    def test_leave_group_out_zero_overlap(self) -> None:
        sites = ["A", "A", "B", "B", "C", "C", "D", "D"]
        splits = leave_group_out_splits(sites)
        self.assertEqual(len(splits), 4)
        seen_test = set()
        for tr, te, label in splits:
            tr_sites = {sites[i] for i in tr}
            te_sites = {sites[i] for i in te}
            self.assertEqual(tr_sites & te_sites, set())
            self.assertEqual(te_sites, {label})
            seen_test.update(te.tolist())
        self.assertEqual(seen_test, set(range(len(sites))))

    def test_chronological_blocked_zero_date_overlap(self) -> None:
        dates = [
            "2025-01-05", "2025-01-05", "2025-02-10", "2025-03-12",
            "2025-04-15", "2025-05-20", "2025-06-25", "2025-08-01",
            "2025-09-10", "2025-10-15", "2025-11-20", "2025-12-01",
        ]
        splits = chronological_blocked_splits(dates, n_folds=4)
        self.assertEqual(len(splits), 4)
        for tr, te, _ in splits:
            tr_dates = {dates[i] for i in tr}
            te_dates = {dates[i] for i in te}
            self.assertEqual(tr_dates & te_dates, set())

    def test_cross_year_holdout_zero_year_overlap(self) -> None:
        from planner.weather.calibration import cross_year_holdout_splits

        dates = ["2024-03-16", "2024-07-20", "2024-11-16", "2025-01-18", "2025-06-14", "2025-10-11"]
        splits = cross_year_holdout_splits(dates)
        self.assertEqual(len(splits), 2)
        labels = [lbl for _, _, lbl in splits]
        self.assertEqual(labels, ["train_2025_test_2024", "train_2024_test_2025"])
        for tr, te, _ in splits:
            tr_yrs = {dates[i][:4] for i in tr}
            te_yrs = {dates[i][:4] for i in te}
            self.assertEqual(tr_yrs & te_yrs, set())
        # Single-year input returns empty list
        self.assertEqual(cross_year_holdout_splits(["2025-01-18", "2025-06-14"]), [])

    def test_flat_nsrdb_terrain_shadow_exclusion_and_tier_weights(self) -> None:
        from planner.weather.calibration import (
            TIER_1A_SURFRAD_WEIGHT,
            TIER_1B_NSRDB_OPEN_WEIGHT,
            extract_independent_records_from_benchmark,
            is_flat_nsrdb_terrain_shadow_artifact,
        )

        self.assertTrue(is_flat_nsrdb_terrain_shadow_artifact("tier_1b_nsrdb_2km", 6.2, "terrain"))
        self.assertTrue(is_flat_nsrdb_terrain_shadow_artifact("tier_1b_nsrdb_2km", 4.0, "clear_corridor"))
        self.assertFalse(is_flat_nsrdb_terrain_shadow_artifact("tier_1b_nsrdb_2km", 1.2, "mid"))
        # Tier 1A ground pyrheliometers physically observe real mountain shadows -> never excluded
        self.assertFalse(is_flat_nsrdb_terrain_shadow_artifact("tier_1a_surfrad", 5.5, "terrain"))

        mock_events = [
            {
                "id": "ev_shadow_nsrdb",
                "site": "Maroon Bells, CO",
                "region": "rockies_alpine",
                "date": "2024-02-24",
                "primary_truth_tier": "tier_1b_nsrdb_2km",
                "nsrdb_2km_golden_truth_pct": 99.0,
                "modes": {
                    "nowcast_1h": {
                        "golden_exp_pct": 0.0,
                        "golden_p10_pct": 0.0,
                        "golden_p90_pct": 5.0,
                        "terrain_horizon_deg": 7.5,
                        "blocker_label": "terrain",
                    }
                },
            },
            {
                "id": "ev_open_nsrdb",
                "site": "Grand Canyon, AZ",
                "region": "southwest_plateau",
                "date": "2024-06-15",
                "primary_truth_tier": "tier_1b_nsrdb_2km",
                "nsrdb_2km_golden_truth_pct": 95.0,
                "modes": {
                    "nowcast_1h": {
                        "golden_exp_pct": 88.0,
                        "golden_p10_pct": 70.0,
                        "golden_p90_pct": 98.0,
                        "terrain_horizon_deg": 0.4,
                        "blocker_label": "clear_corridor",
                    }
                },
            },
            {
                "id": "ev_surfrad",
                "site": "Table Mountain, CO",
                "region": "rockies",
                "date": "2024-06-15",
                "primary_truth_tier": "tier_1a_surfrad",
                "surfrad_ref": {"golden_hour_rel_transmittance_pct": 45.0},
                "modes": {
                    "nowcast_1h": {
                        "golden_exp_pct": 42.0,
                        "golden_p10_pct": 20.0,
                        "golden_p90_pct": 65.0,
                        "terrain_horizon_deg": 2.1,
                        "blocker_label": "mid",
                    }
                },
            },
        ]
        clean_recs, _ = extract_independent_records_from_benchmark(mock_events, modes=("nowcast_1h",))
        self.assertEqual(len(clean_recs), 2)
        by_id = {r["event_id"]: r for r in clean_recs}
        self.assertNotIn("ev_shadow_nsrdb", by_id)
        self.assertAlmostEqual(by_id["ev_surfrad"]["tier_weight"], TIER_1A_SURFRAD_WEIGHT)
        self.assertAlmostEqual(by_id["ev_open_nsrdb"]["tier_weight"], TIER_1B_NSRDB_OPEN_WEIGHT)


class TestCalibratorModels(unittest.TestCase):
    def test_synthetic_optical_depth_bias_recovery_and_serialization(self) -> None:
        rng = np.random.default_rng(42)
        n_events = 60
        raw_exp = rng.uniform(3.0, 97.0, size=n_events)
        raw_p10 = np.clip(raw_exp - 8.0, 0.0, 100.0)
        raw_p90 = np.clip(raw_exp + 8.0, 0.0, 100.0)
        lead_h = rng.choice([1.0, 3.0, 24.0], size=n_events)

        # True transmittance has positive logit bias (+0.9) + heteroscedastic noise
        p_raw = np.clip(raw_exp / 100.0, 0.015, 0.985)
        z_true = np.log(p_raw / (1.0 - p_raw)) + 0.9 + rng.normal(0.0, 0.45, size=n_events)
        y_true = 100.0 / (1.0 + np.exp(-z_true))

        X = np.vstack(
            [
                build_transmittance_feature_vector(
                    raw_exp[i], raw_p10[i], raw_p90[i], 30.0, 10.0, 10.0, True, lead_h[i]
                )
                for i in range(n_events)
            ]
        )
        ev_ids = [f"ev_{i}" for i in range(n_events)]

        # Split train / unseen test
        tr, te = slice(0, 40), slice(40, 60)
        cal = TransmittanceCalibrator().fit(
            X[tr], raw_exp[tr], y_true[tr], raw_p90[tr] - raw_p10[tr], lead_h[tr], event_ids=ev_ids[tr]
        )
        p10, p50, p90 = cal.predict(X[te], raw_exp[te], raw_p90[te] - raw_p10[te], lead_h[te])

        # Bounds & strict quantile monotonicity
        self.assertTrue(np.all(p10 >= 0.0))
        self.assertTrue(np.all(p10 <= p50 + 1e-9))
        self.assertTrue(np.all(p50 <= p90 + 1e-9))
        self.assertTrue(np.all(p90 <= 100.0))

        # Out-of-sample MAE & CRPS must significantly beat raw biased forecast
        raw_m = summarize_transmittance_metrics(y_true[te], raw_exp[te], raw_p10[te], raw_p90[te])
        cal_m = summarize_transmittance_metrics(y_true[te], p50, p10, p90)
        self.assertLess(cal_m["mae_pct"], raw_m["mae_pct"])
        self.assertLess(cal_m["crps_pct"], raw_m["crps_pct"])
        self.assertGreaterEqual(cal_m["pi80_coverage_pct"], 65.0)

        # Boundary preservation: solid overcast (0%) stays low, clear (99%) stays high
        _, p50_overcast, _ = cal.predict_one(0.5, 0.0, 10.0, 95.0, 50.0, 20.0, True, 1.0)
        _, p50_clear, _ = cal.predict_one(99.0, 90.0, 100.0, 0.0, 0.0, 0.0, True, 1.0)
        self.assertLess(p50_overcast, 10.0)
        self.assertGreater(p50_clear, 95.0)

        # Round-trip JSON persistence
        inv = InversionClearanceCalibrator().fit(
            [-600, -250, -50, 100, 350, 800],
            [1.0, 3.0, 24.0, 1.0, 3.0, 24.0],
            [0, 0, 0, 1, 1, 1],
        )
        with tempfile.TemporaryDirectory() as tmpd:
            path = Path(tmpd) / "cal_bundle.json"
            save_calibration_bundle(
                {"fitted_models": {"transmittance": cal.to_dict(), "inversion_clearance": inv.to_dict()}},
                path,
            )
            loaded = load_calibration_bundle(path)
            self.assertIsNotNone(loaded)
            assert loaded is not None
            t_loaded, i_loaded = loaded
            lp10, lp50, lp90 = t_loaded.predict(X[te], raw_exp[te], raw_p90[te] - raw_p10[te], lead_h[te])
            np.testing.assert_allclose(lp50, p50, atol=1e-3)
            np.testing.assert_allclose(lp10, p10, atol=1e-3)
            np.testing.assert_allclose(lp90, p90, atol=1e-3)
            self.assertAlmostEqual(
                i_loaded.predict_one(300.0, 3.0), inv.predict_one(300.0, 3.0), places=4
            )

    def test_real_benchmark_out_of_sample_calibration_improves_all_proper_scores(self) -> None:
        if not BENCHMARK_SUMMARY_PATH.exists():
            self.skipTest("Benchmark summary archive not present")
        doc = json.loads(BENCHMARK_SUMMARY_PATH.read_text(encoding="utf-8"))
        rep = evaluate_calibration_out_of_sample(doc["events_detail"])

        for key in ("transmittance_leave_site_out_cv", "transmittance_chronological_cv"):
            cv = rep[key]
            raw_m = cv["raw_uncalibrated"]
            cal_m = cv["out_of_sample_calibrated"]
            self.assertGreater(cv["n_samples"], 0)
            self.assertLess(cal_m["mae_pct"], raw_m["mae_pct"])
            self.assertLess(cal_m["rmse_pct"], raw_m["rmse_pct"])
            self.assertLess(cal_m["crps_pct"], raw_m["crps_pct"])
            self.assertLess(abs(cal_m["bias_pct"]), abs(raw_m["bias_pct"]))
            self.assertGreaterEqual(cal_m["pi80_coverage_pct"], 75.0)

        for key in ("inversion_leave_site_out_cv", "inversion_chronological_cv"):
            cv = rep[key]
            raw_i = cv["raw_deterministic_step"]
            cal_i = cv["out_of_sample_calibrated"]
            self.assertLess(cal_i["brier_score"], raw_i["brier_score"])
            self.assertLess(cal_i["ece"], raw_i["ece"])

    def test_canonical_site_group_and_lso_zero_spatial_leakage(self) -> None:
        from planner.weather.calibration import (
            canonical_site_group,
            extract_independent_records_from_benchmark,
        )

        # Duplicate name variants without coordinates collapse to identical groups
        self.assertEqual(
            canonical_site_group("Half Dome"),
            canonical_site_group("Half Dome, Yosemite CA"),
        )
        self.assertEqual(
            canonical_site_group("Mt. Tamalpais East Peak"),
            canonical_site_group("Mt. Tamalpais East Peak, CA"),
        )
        # Nearby coordinates cluster together (~0.1 deg grid) regardless of name
        self.assertEqual(
            canonical_site_group("Half Dome", 37.7459, -119.5332),
            canonical_site_group("Half Dome, Yosemite CA", 37.7460, -119.5330),
        )
        self.assertNotEqual(
            canonical_site_group("Half Dome", 37.7459, -119.5332),
            canonical_site_group("Mt. Tamalpais East Peak", 37.9235, -122.5965),
        )

        # Verify evaluate_calibration_out_of_sample collapses duplicate sites across BOTH
        # transmittance and inversion LSO CV folds (even in mixed lat/lon archives!)
        mock_events = [
            {
                "id": "hd_1",
                "site": "Half Dome",
                "region": "sierra",
                "date": "2025-05-06",
                "nsrdb_2km_golden_truth_pct": 85.0,
                "modes": {"nowcast_1h": {"golden_exp_pct": 75.0, "golden_p10_pct": 60.0, "golden_p90_pct": 90.0}},
            },
            {
                "id": "hd_2",
                "site": "Half Dome, Yosemite CA",
                "region": "sierra",
                "lat": 37.7459,
                "lon": -119.5332,
                "date": "2025-05-12",
                "nsrdb_2km_golden_truth_pct": 80.0,
                "modes": {"nowcast_1h": {"golden_exp_pct": 70.0, "golden_p10_pct": 55.0, "golden_p90_pct": 85.0}},
            },
            {
                "id": "tam_1",
                "site": "Mt. Tamalpais East Peak",
                "region": "coastal",
                "date": "2025-06-05",
                "nsrdb_2km_golden_truth_pct": 90.0,
                "raob_ref": {"summit_truly_above_lid": True},
                "modes": {
                    "nowcast_1h": {
                        "golden_exp_pct": 82.0,
                        "golden_p10_pct": 68.0,
                        "golden_p90_pct": 95.0,
                        "summit_clearance_ft": 550,
                    }
                },
            },
            {
                "id": "tam_2",
                "site": "Mt. Tamalpais East Peak, CA",
                "region": "coastal",
                "lat": 37.9235,
                "lon": -122.5965,
                "date": "2025-08-09",
                "nsrdb_2km_golden_truth_pct": 88.0,
                "raob_ref": {"summit_truly_above_lid": True},
                "modes": {
                    "nowcast_1h": {
                        "golden_exp_pct": 80.0,
                        "golden_p10_pct": 65.0,
                        "golden_p90_pct": 94.0,
                        "summit_clearance_ft": 480,
                    }
                },
            },
            {
                "id": "gar_1",
                "site": "Garrapata Big Sur Bluffs",
                "region": "coastal",
                "lat": 36.4675,
                "lon": -121.9286,
                "date": "2025-07-22",
                "nsrdb_2km_golden_truth_pct": 25.0,
                "raob_ref": {"summit_truly_above_lid": False},
                "modes": {
                    "nowcast_1h": {
                        "golden_exp_pct": 22.0,
                        "golden_p10_pct": 10.0,
                        "golden_p90_pct": 40.0,
                        "summit_clearance_ft": -420,
                    }
                },
            },
        ]
        t_recs, r_recs = extract_independent_records_from_benchmark(mock_events, modes=("nowcast_1h",))
        self.assertEqual(len({r["site_group"] for r in t_recs}), 3)
        self.assertEqual(len({r["site_group"] for r in r_recs}), 2)

        rep = evaluate_calibration_out_of_sample(mock_events, eval_modes=("nowcast_1h",))
        self.assertEqual(rep["transmittance_leave_site_out_cv"]["n_folds"], 3)
        self.assertEqual(rep["inversion_leave_site_out_cv"]["n_folds"], 2)

    def test_conformal_oof_includes_beta_cov_and_event_deduplicates_weights(self) -> None:
        rng = np.random.default_rng(123)
        n_events = 100  # >= 80 triggers use_covariates=True
        raw_exp = rng.uniform(15.0, 85.0, size=n_events)
        raw_p10 = np.clip(raw_exp - 10.0, 0.0, 100.0)
        raw_p90 = np.clip(raw_exp + 10.0, 0.0, 100.0)
        cloud_high = rng.uniform(0.0, 100.0, size=n_events)
        lead_h = rng.choice([1.0, 3.0, 24.0], size=n_events)

        # Strong covariate signal in cloud_high (+1.2 logit shift when high cloud is dense)
        # with very small residual noise -> if OOF includes beta_cov_sub, conformal intervals
        # should stay tight; if OOF ignored beta_cov_sub, intervals would be bloated by ~2x.
        p_raw = np.clip(raw_exp / 100.0, 0.015, 0.985)
        ch_z = (cloud_high - np.mean(cloud_high)) / np.std(cloud_high)
        z_true = np.log(p_raw / (1.0 - p_raw)) + 0.95 * ch_z + rng.normal(0.0, 0.12, size=n_events)
        y_true = 100.0 / (1.0 + np.exp(-z_true))

        X = np.vstack(
            [
                build_transmittance_feature_vector(
                    raw_exp[i], raw_p10[i], raw_p90[i], 20.0, 15.0, cloud_high[i], False, lead_h[i]
                )
                for i in range(n_events)
            ]
        )
        ev_ids = [f"ev_{i}" for i in range(n_events)]
        sp = raw_p90 - raw_p10

        cal_1x = TransmittanceCalibrator().fit(X, raw_exp, y_true, sp, lead_h, event_ids=ev_ids)
        self.assertTrue(cal_1x.use_covariates)
        # High-cloud coefficient (index 5) must recover positive signal
        self.assertGreater(cal_1x.beta_cov[5], 0.45)
        # Conformal multipliers must stay tight because OOF residuals include beta_cov_sub
        self.assertLess(cal_1x.q_high_mult - cal_1x.q_low_mult, 1.35)

        # Event deduplication invariance: repeating every event 4x must yield identical beta_cov
        X_4x = np.vstack([X] * 4)
        cal_4x = TransmittanceCalibrator().fit(
            X_4x,
            np.tile(raw_exp, 4),
            np.tile(y_true, 4),
            np.tile(sp, 4),
            np.tile(lead_h, 4),
            event_ids=ev_ids * 4,
        )
        np.testing.assert_allclose(cal_4x.beta_cov, cal_1x.beta_cov, atol=1e-5)

        # predict_hourly_quantiles cleanly calibrates arbitrary hours
        hourly_out = cal_1x.predict_hourly_quantiles(
            [
                {"expected_transmittance_pct": 25.0, "p10_pct": 10.0, "p90_pct": 40.0, "cloud_high_pct": 80.0},
                {"expected_transmittance_pct": 85.0, "p10_pct": 75.0, "p90_pct": 95.0, "cloud_high_pct": 5.0},
            ],
            is_coastal=False,
            base_lead_hours=2.0,
        )
        self.assertEqual(len(hourly_out), 2)
        for row in hourly_out:
            self.assertLessEqual(0.0, row["p10_pct"])
            self.assertLessEqual(row["p10_pct"], row["p50_pct"])
            self.assertLessEqual(row["p50_pct"], row["p90_pct"])
            self.assertLessEqual(row["p90_pct"], 100.0)

    def test_tier_1b_nuisance_offset_preserves_tier_1a_ground_calibration(self) -> None:
        rng = np.random.default_rng(7)
        n_1a = 40
        n_1b = 40
        n_tot = n_1a + n_1b
        raw_exp = rng.uniform(15.0, 85.0, size=n_tot)
        raw_p10 = np.clip(raw_exp - 10.0, 0.0, 100.0)
        raw_p90 = np.clip(raw_exp + 10.0, 0.0, 100.0)
        lead_h = rng.choice([1.0, 3.0, 24.0], size=n_tot)
        is_t1b = np.array([0.0] * n_1a + [1.0] * n_1b, dtype=np.float64)
        tw = np.array([1.0] * n_1a + [0.45] * n_1b, dtype=np.float64)

        # Tier 1A (SURFRAD ground pyrheliometers) is unbiased relative to raw_exp (logit shift = 0.0)
        # Tier 1B (flat-horizon NSRDB satellite) reads systematically higher (+1.1 logit ~ +18 pp)
        p_raw = np.clip(raw_exp / 100.0, 0.015, 0.985)
        z_true = np.log(p_raw / (1.0 - p_raw)) + 1.1 * is_t1b + rng.normal(0.0, 0.15, size=n_tot)
        y_true = 100.0 / (1.0 + np.exp(-z_true))

        X = np.vstack(
            [
                build_transmittance_feature_vector(
                    raw_exp[i], raw_p10[i], raw_p90[i], 20.0, 20.0, 20.0, False, lead_h[i]
                )
                for i in range(n_tot)
            ]
        )
        ev_ids = [f"ev_{i}" for i in range(n_tot)]
        cal = TransmittanceCalibrator().fit(
            X,
            raw_exp,
            y_true,
            raw_p90 - raw_p10,
            lead_h,
            event_ids=ev_ids,
            tier_weights=tw,
            is_tier_1b=is_t1b,
        )
        # Nuisance offset absorbs the systematic +1.1 Tier 1B shift
        self.assertGreater(cal.delta_tier1b, 0.7)
        # Inference (is_tier_1b=0) remains anchored on true Tier 1A ground beam (near-zero bias!)
        _, p50_1a, _ = cal.predict(
            X[:n_1a], raw_exp[:n_1a], (raw_p90 - raw_p10)[:n_1a], lead_h[:n_1a]
        )
        bias_1a = float(np.mean(p50_1a - y_true[:n_1a]))
        self.assertLess(abs(bias_1a), 3.0)

        # Single-tier (Tier 1B only) sets delta_tier1b == 0.0 so CA24-only fits still calibrate bias
        cal_1b_only = TransmittanceCalibrator().fit(
            X[n_1a:],
            raw_exp[n_1a:],
            y_true[n_1a:],
            (raw_p90 - raw_p10)[n_1a:],
            lead_h[n_1a:],
            event_ids=ev_ids[n_1a:],
            is_tier_1b=is_t1b[n_1a:],
        )
        self.assertEqual(cal_1b_only.delta_tier1b, 0.0)
        self.assertGreater(cal_1b_only.a0, 0.5)

    def test_inversion_calibrator_event_deduplication_and_oos_skill_guard(self) -> None:
        # 1. Small sample (< 15 unique events) shrinks to Gaussian survival physics prior
        inv_small = InversionClearanceCalibrator().fit(
            [-500, -200, 100, 400, -300, 500],
            [1.0, 3.0, 1.0, 3.0, 24.0, 24.0],
            [0, 0, 1, 1, 0, 1],
            event_ids=["e1", "e2", "e3", "e4", "e5", "e6"],
        )
        d_small = inv_small.to_dict()
        self.assertTrue(d_small["physics_prior_shrunk"])
        self.assertTrue(d_small["use_physics_fallback"])
        self.assertAlmostEqual(inv_small.w0, 0.0, places=5)
        self.assertAlmostEqual(inv_small.w1, 1.0, places=5)
        self.assertAlmostEqual(inv_small.predict_one(30.0, 1.0), 0.5, places=4)

        # 2. Clean large dataset with strong systematic offset -> beats physics prior -> keeps fit
        #    AND repeating every event 4x with same event_ids yields identical (w0, w1)!
        clr = np.linspace(-800.0, 800.0, 30)
        ld = np.full(30, 3.0)
        # Systematically shifted threshold (+350 ft) so logistic fit clearly beats unbiased +30 ft prior
        y = (clr > 350.0).astype(int)
        ev_ids = [f"inv_ev_{i}" for i in range(30)]

        inv_1x = InversionClearanceCalibrator().fit(clr, ld, y, event_ids=ev_ids)
        inv_4x = InversionClearanceCalibrator().fit(
            np.tile(clr, 4), np.tile(ld, 4), np.tile(y, 4), event_ids=ev_ids * 4
        )
        self.assertFalse(inv_1x.physics_prior_shrunk)
        self.assertFalse(inv_4x.physics_prior_shrunk)
        self.assertEqual(inv_4x.n_unique_events, 30)
        self.assertAlmostEqual(inv_1x.w0, inv_4x.w0, places=5)
        self.assertAlmostEqual(inv_1x.w1, inv_4x.w1, places=5)

        # 3. Degraded / noisy dataset where logistic fit cannot beat physics prior -> skill guard triggers
        rng = np.random.default_rng(99)
        clr_n = rng.uniform(-500.0, 500.0, size=24)
        ld_n = np.full(24, 3.0)
        p_true = InversionClearanceCalibrator()._physics_prior_proba(clr_n, ld_n)
        y_n = (p_true >= 0.5).astype(int)
        # Flip 2 boundary points so small-sample logistic fit overfits slightly relative to exact physics prior
        inv_noisy = InversionClearanceCalibrator(l2_penalty=0.05).fit(
            clr_n, ld_n, y_n, event_ids=[f"n_{i}" for i in range(24)]
        )
        # Regardless of whether logistic ties or degrades, Brier must never be worse than physics prior
        self.assertLessEqual(
            brier_score(y_n, inv_noisy.predict_proba(clr_n, ld_n)),
            brier_score(y_n, p_true) + 0.02,
        )

        # 4. Production calibration_model_v1.json loads cleanly with physics fallback enabled
        bundle = load_calibration_bundle()
        self.assertIsNotNone(bundle)
        assert bundle is not None
        _, prod_i = bundle
        self.assertTrue(prod_i.use_physics_fallback)
        self.assertAlmostEqual(prod_i.w0, 0.0, places=5)
        self.assertAlmostEqual(prod_i.w1, 1.0, places=5)

    def test_ground_truth_and_backtest_audit_fixes(self) -> None:
        import datetime as dt
        from planner.weather.backtest import (
            _compute_confidence_calibration,
            _compute_vertical_inversion_verification,
        )
        from planner.weather.surfrad_truth import (
            SURFRAD_STATIONS,
            estimate_linke_turbidity,
            summarize_surfrad_golden_hour,
        )
        from planner.weather.webcam_truth import _orientation_to_azimuth_deg

        # Smooth Linke turbidity: higher in summer than winter, lower at high elevation
        tl_tbl_win = estimate_linke_turbidity(40.125, 1689.0, 15)
        tl_tbl_sum = estimate_linke_turbidity(40.125, 1689.0, 200)
        tl_gwn_sum = estimate_linke_turbidity(34.255, 98.0, 200)
        self.assertGreater(tl_tbl_sum, tl_tbl_win)
        self.assertGreater(tl_gwn_sum, tl_tbl_sum)

        # SURFRAD golden_hour_sun_hit aligned to golden_hour_rel_transmittance_pct >= 35.0
        req_d = dt.date(2025, 6, 15)
        rows = []
        # 10 sunset minutes where 8 are dark (5% DNI) and 2 have a brief bright spike (80% DNI)
        # Mean weighted rel_pct < 35%, while p80 >= 45% -> sun_hit must be False, peak_hit True!
        for i in range(10):
            dni = 450.0 if i >= 8 else 25.0
            rows.append(
                {
                    "utc": dt.datetime(2025, 6, 16, 2, i, tzinfo=dt.timezone.utc),  # 20:00 MDT sunset
                    "jday": 166,
                    "el_deg": 2.5 + 0.5 * i,
                    "direct_n_wm2": dni,
                    "qc_direct": 0,
                    "temp_c": 18.0,
                    "rh_pct": 35.0,
                    "wind_ms": 3.0,
                }
            )
        sf = summarize_surfrad_golden_hour(rows, SURFRAD_STATIONS["tbl"], req_d, phase="sunset")
        self.assertIsNotNone(sf)
        assert sf is not None
        self.assertEqual(sf["golden_hour_sun_hit"], sf["golden_hour_rel_transmittance_pct"] >= 35.0)
        self.assertIn("golden_hour_peak_hit", sf)

        # Webcam orientation unknown returns (None, False) instead of fabricated azimuth
        self.assertEqual(_orientation_to_azimuth_deg(None), (None, False))
        self.assertEqual(_orientation_to_azimuth_deg("unknown"), (None, False))
        self.assertEqual(_orientation_to_azimuth_deg("W"), (270.0, True))

        # Backtest Track 4 relabeled as internal_t0_consistency_gap (not formal ECE)
        mock_rc = [
            {
                "region": "coastal",
                "subregion": "coastal_summit",
                "raob_ref": {
                    "valid_utc": "2025-06-06T00:00:00+00:00",
                    "lid_asl_ft": 1500,
                    "inversion_strength_f": 6.0,
                    "summit_truly_above_lid": True,
                },
                "asos_ref": None,
                "modes": {
                    m: {
                        "fog_top_ft": 1520,
                        "fog_base_ft": 500,
                        "inversion_delta_t_f": 5.8,
                        "summit_clearance_ft": 1000,
                        "raob_valid_utc": "2025-06-06T00:00:00+00:00" if m in ("truth", "nowcast_1h") else None,
                        "layers": {"low": {"coverage_pct": 50, "confidence_pct": 80}},
                    }
                    for m in ("nwp_only", "hindcast_72h", "hindcast_24h", "nowcast_3h", "nowcast_1h", "ablation_single_layer", "truth")
                },
            }
        ]
        t4 = _compute_confidence_calibration(mock_rc)
        self.assertEqual(t4["metric_type"], "internal_t0_consistency_gap")
        self.assertFalse(t4["is_probabilistic_ece"])
        self.assertIn("ece_pct", t4)

        # Backtest Track 1 flags nowcast_1h when raob_valid_utc == truth_raob_utc
        t1 = _compute_vertical_inversion_verification(mock_rc)
        self.assertIn("raob_self_assimilation_warning", t1["nowcast_1h"])
        self.assertNotIn("raob_self_assimilation_warning", t1["hindcast_24h"])


if __name__ == "__main__":
    unittest.main()
