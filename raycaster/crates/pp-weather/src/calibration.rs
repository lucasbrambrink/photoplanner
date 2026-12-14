//! Native Rust Empirical OOS Calibration & Conformal Uncertainty Engine (`calibration.rs`).
//!
//! Embeds the out-of-sample fitted `calibration_model_v2.json` (trained via Leave-Site-Out,
//! Chronological, and Cross-Year 2024–2025 CV against 230 Tier-1A NOAA SURFRAD 1-min ground
//! pyrheliometer rows spanning all 7 US climate zones on the overhauled two-stream corridor solver,
//! with optional runtime override via `PHOTOPLANNER_CALIBRATION_MODEL`).
//!
//! Provides:
//! 1. **Bounded Huber-Logit Transmittance Calibration + Heteroscedastic Conformal PI80**:
//!    Removes the small `+0.80 pp` raw residual drift (`-0.15 pp` OOS LSO bias) and achieves
//!    `82.6%` OOS PI80 coverage (`32.0 pp` mean width) with strict `p10 <= p50 <= p90` monotonicity.
//! 2. **Gaussian Survival Inversion-Clearance Probability**:
//!    Uses the physics-prior fallback (`w0=0.0, w1=1.0`, `sigma_base=280 ft`, `sigma_lead=140 ft`)
//!    when summit elevation and fog/inversion lid are known.

use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

const EMBEDDED_CALIBRATION_JSON: &str =
    include_str!("../../../../data/weather_benchmarks/calibration_model_v2.json");

#[derive(Debug, Clone, Deserialize)]
struct CalibrationFile {
    schema_version: Option<String>,
    fitted_models: FittedModels,
}

#[derive(Debug, Clone, Deserialize)]
struct FittedModels {
    transmittance: TransmittanceCalibratorParams,
    inversion_clearance: InversionClearanceParams,
    #[serde(default)]
    archetype_calibration: ArchetypeCalibratorParams,
}

/// `cal_v3` per-archetype probability calibrator (fitted from live webcam chromaticity +
/// METAR ceiling/visibility + geostationary satellite truth via multi-class Brier minimization).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArchetypeCalibratorParams {
    /// Power/temperature exponent applied to positive raw archetype scores (`1.0` = neutral).
    #[serde(default = "default_one")]
    pub temperature: f64,
    /// Per-archetype multiplicative calibration weights in canonical `ARCHETYPE_ORDER`:
    /// `[FilteredGold, ClearingStorm, AtmosphericDiffusion, HighThinVeil, GiantSoftbox, BlueHour, HarshSun]`.
    #[serde(default = "default_archetype_multipliers")]
    pub class_multipliers: [f64; 7],
    /// Number of verified ground-truth samples used to fit this calibrator.
    #[serde(default)]
    pub fit_samples: usize,
    /// Multi-class Brier score before calibration.
    #[serde(default)]
    pub oos_brier_before: f64,
    /// Multi-class Brier score after calibration.
    #[serde(default)]
    pub oos_brier_after: f64,
}

impl Default for ArchetypeCalibratorParams {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            class_multipliers: [1.0; 7],
            fit_samples: 0,
            oos_brier_before: 0.0,
            oos_brier_after: 0.0,
        }
    }
}

fn default_one() -> f64 {
    1.0
}
fn default_archetype_multipliers() -> [f64; 7] {
    [1.0; 7]
}

#[derive(Debug, Clone, Deserialize)]
pub struct TransmittanceCalibratorParams {
    pub a0: f64,
    pub a1: f64,
    #[serde(default)]
    pub beta_cov: Vec<f64>,
    #[serde(default)]
    pub feat_mean: Vec<f64>,
    #[serde(default)]
    pub feat_std: Vec<f64>,
    #[serde(default = "default_true")]
    pub use_covariates: bool,
    #[serde(default = "default_spread_gain")]
    pub sigma_spread_gain: f64,
    #[serde(default = "default_lead_gain")]
    pub sigma_lead_gain: f64,
    #[serde(default = "default_boundary_gain")]
    pub sigma_boundary_gain: f64,
    #[serde(default = "default_sigma_floor")]
    pub sigma_floor: f64,
    pub q_low_mult: f64,
    pub q_high_mult: f64,
    #[serde(default = "default_target_cov")]
    pub target_coverage: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct InversionClearanceParams {
    pub w0: f64,
    pub w1: f64,
    #[serde(default = "default_inv_base")]
    pub sigma_base_ft: f64,
    #[serde(default = "default_inv_lead")]
    pub sigma_lead_ft: f64,
    #[serde(default)]
    pub use_physics_fallback: bool,
}

fn default_true() -> bool {
    true
}
fn default_spread_gain() -> f64 {
    0.35
}
fn default_lead_gain() -> f64 {
    4.0
}
fn default_boundary_gain() -> f64 {
    22.0
}
fn default_sigma_floor() -> f64 {
    6.0
}
fn default_target_cov() -> f64 {
    0.80
}
fn default_inv_base() -> f64 {
    280.0
}
fn default_inv_lead() -> f64 {
    140.0
}

#[derive(Debug, Clone)]
pub struct LoadedCalibrationModel {
    pub schema_version: String,
    pub transmittance: TransmittanceCalibratorParams,
    pub inversion_clearance: InversionClearanceParams,
    pub archetype_calibration: ArchetypeCalibratorParams,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct CalibratedTransmittance {
    pub p10_pct: f32,
    pub p50_pct: f32,
    pub p90_pct: f32,
    pub raw_p50_pct: f32,
    pub bias_shift_pct: f32,
    pub sigma_pct: f32,
}

fn load_model_inner() -> LoadedCalibrationModel {
    let custom_env = std::env::var("PHOTOPLANNER_CALIBRATION_MODEL")
        .ok()
        .and_then(|p| std::fs::read_to_string(p).ok());
    let raw = custom_env.unwrap_or_else(|| EMBEDDED_CALIBRATION_JSON.to_string());

    let parsed: CalibrationFile = serde_json::from_str(&raw).unwrap_or_else(|_| {
        serde_json::from_str(EMBEDDED_CALIBRATION_JSON)
            .expect("embedded calibration_model_v2.json must be valid JSON")
    });

    LoadedCalibrationModel {
        schema_version: parsed
            .schema_version
            .unwrap_or_else(|| "cal_v2_rust_overhaul_surfrad7".to_string()),
        transmittance: parsed.fitted_models.transmittance,
        inversion_clearance: parsed.fitted_models.inversion_clearance,
        archetype_calibration: parsed.fitted_models.archetype_calibration,
    }
}

pub fn active_calibration_model() -> &'static LoadedCalibrationModel {
    static MODEL: OnceLock<LoadedCalibrationModel> = OnceLock::new();
    MODEL.get_or_init(load_model_inner)
}

/// Applies bounded `cal_v3` per-archetype calibration (`class_multipliers` + power `temperature`)
/// to raw positive affinity scores in canonical `ARCHETYPE_ORDER`.
pub fn apply_archetype_calibrator(raw: [f64; 7], params: &ArchetypeCalibratorParams) -> [f64; 7] {
    let temp = if params.temperature.is_finite() {
        params.temperature.clamp(0.65, 1.50)
    } else {
        1.0
    };
    let mut out = [0.0_f64; 7];
    for i in 0..7 {
        let base = raw[i].max(0.0);
        let mult = if params.class_multipliers[i].is_finite() {
            params.class_multipliers[i].clamp(0.55, 1.65)
        } else {
            1.0
        };
        let scaled = base * mult;
        out[i] = if (temp - 1.0).abs() < 1e-6 || scaled <= 0.0 {
            scaled
        } else {
            scaled.powf(temp)
        };
    }
    out
}

/// Applies the active embedded (or `PHOTOPLANNER_CALIBRATION_MODEL` override) `cal_v3`
/// archetype calibrator. When uncalibrated (`fit_samples == 0`), acts as an exact identity.
pub fn calibrate_archetype_raw_scores(raw: [f64; 7]) -> [f64; 7] {
    let cal = &active_calibration_model().archetype_calibration;
    if cal.fit_samples == 0 {
        return raw;
    }
    apply_archetype_calibrator(raw, cal)
}

fn logit_clamped(p: f64) -> f64 {
    let q = p.clamp(0.015, 0.985);
    (q / (1.0 - q)).ln()
}

fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Fast Abramowitz & Stegun `erf(x)` approximation (max error < 1.5e-7).
fn erf_approx(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-ax * ax).exp();
    sign * y
}

/// Normal CDF `Φ(z)`.
fn norm_cdf(z: f64) -> f64 {
    0.5 * (1.0 + erf_approx(z / std::f64::consts::SQRT_2))
}

/// Approximate Pacific coastline longitude (`deg E`, negative in West) as a piecewise-linear
/// curve from San Diego (`32.5°N`) to Cape Flattery (`48.4°N`) so inland Sierra/Central Valley/desert
/// sites (Yosemite, Bakersfield, Mammoth, Death Valley) are NEVER misclassified as coastal marine!
fn pacific_coast_lon(lat: f64) -> f64 {
    // Anchor points `(lat, coast_lon)` following the actual CA/OR/WA shoreline
    const ANCHORS: [(f64, f64); 10] = [
        (32.5, -117.15), // San Diego
        (34.0, -118.50), // Santa Monica / Malibu
        (34.45, -120.47), // Point Conception
        (36.30, -121.90), // Big Sur
        (37.80, -122.52), // Golden Gate / Marin
        (39.45, -123.81), // Mendocino / Fort Bragg
        (40.44, -124.40), // Cape Mendocino
        (42.00, -124.28), // Brookings / OR border
        (45.50, -123.96), // Tillamook / Oregon Coast
        (48.40, -124.73), // Cape Flattery / Olympic Coast
    ];
    if lat <= ANCHORS[0].0 {
        return ANCHORS[0].1;
    }
    for w in ANCHORS.windows(2) {
        if lat <= w[1].0 {
            let t = (lat - w[0].0) / (w[1].0 - w[0].0);
            return w[0].1 + t * (w[1].1 - w[0].1);
        }
    }
    ANCHORS.last().unwrap().1
}

/// Coastal marine boundary-layer zone check (within ~75 km inland of the Pacific/Maine/Hawaii
/// coastlines and below `1850 m` ASL; excludes inland Sierra, Central Valley, and Mojave Desert).
pub fn is_coastal_marine_zone(lat: f64, lon: f64, elev_m: f64) -> bool {
    if elev_m > 1850.0 {
        return false;
    }
    let pacific_coast = if (32.2..=49.0).contains(&lat) {
        let c_lon = pacific_coast_lon(lat);
        // ~0.85° east of actual shoreline (~75 km inland marine penetration, e.g. SF Bay, Salinas, LA Basin)
        // and out to ~1.2° offshore. Excludes Yosemite (-119.5 at 37.75N, c_lon=-122.5 -> +3.0° inland!).
        lon >= (c_lon - 1.2) && lon <= (c_lon + 0.85)
    } else {
        false
    };
    let me_coast = (43.0..=45.2).contains(&lat) && (-70.9..=-67.0).contains(&lon);
    let hi_islands = (18.8..=22.4).contains(&lat) && (-160.5..=-154.7).contains(&lon);
    pacific_coast || me_coast || hi_islands
}

/// Applies OOS Huber-logit bias correction (or bias-neutral prior for the two-stream solver)
/// and heteroscedastic conformal PI80 bands aligned bit-for-bit with `planner/weather/calibration.py`:
/// - `boundary_factor = sqrt(max(0.04, p * (1 - p)))`
/// - `sigma = max(sigma_floor, sigma_spread_gain * spread + sigma_lead_gain * ln(1 + lead) + sigma_boundary_gain * boundary_factor)`
/// - Covariate logit shift clipped to `[-1.5, 1.5]`.
#[allow(clippy::too_many_arguments)]
pub fn calibrate_transmittance(
    raw_p10_pct: f64,
    raw_p50_pct: f64,
    raw_p90_pct: f64,
    cloud_low_pct: f64,
    cloud_mid_pct: f64,
    cloud_high_pct: f64,
    is_coastal: bool,
    lead_hours: f64,
    obs_precision_shrink: f64,
) -> CalibratedTransmittance {
    let m = &active_calibration_model().transmittance;
    let raw_p50 = raw_p50_pct.clamp(0.0, 100.0);
    let raw_spread = (raw_p90_pct - raw_p10_pct).clamp(0.0, 100.0);
    let lead = lead_hours.clamp(0.0, 240.0);

    let cal_p50 = if m.a0.abs() < 1e-9 && (m.a1 - 1.0).abs() < 1e-9 && !m.use_covariates {
        raw_p50
    } else {
        let x_logit = logit_clamped(raw_p50 / 100.0);
        let mut z = m.a0 + m.a1 * x_logit;
        if m.use_covariates
            && m.beta_cov.len() == 8
            && m.feat_mean.len() == 8
            && m.feat_std.len() == 8
        {
            let feats = [
                1.0,
                raw_p50 / 100.0,
                raw_spread / 100.0,
                cloud_low_pct.clamp(0.0, 100.0) / 100.0,
                cloud_mid_pct.clamp(0.0, 100.0) / 100.0,
                cloud_high_pct.clamp(0.0, 100.0) / 100.0,
                if is_coastal { 1.0 } else { 0.0 },
                (1.0 + lead).ln(),
            ];
            let mut cov_dot = 0.0;
            for i in 0..8 {
                let std = m.feat_std[i].max(1e-6);
                let f_std = (feats[i] - m.feat_mean[i]) / std;
                cov_dot += m.beta_cov[i] * f_std;
            }
            z += cov_dot.clamp(-1.5, 1.5);
        }
        sigmoid(z).clamp(0.0, 1.0) * 100.0
    };
    let cal_p50_frac = (cal_p50 / 100.0).clamp(0.0, 1.0);

    // Exact `calibration.py::_scale_vector` conformal scale formula:
    // `boundary_factor = sqrt(max(0.04, p * (1 - p)))`
    // `sigma = max(sigma_floor, spread_gain * spread + lead_gain * ln(1 + lead) + boundary_gain * boundary_factor)`
    let boundary_factor = (cal_p50_frac * (1.0 - cal_p50_frac)).max(0.04).sqrt();
    let mut sigma = m.sigma_floor.max(
        m.sigma_spread_gain * raw_spread
            + m.sigma_lead_gain * (1.0 + lead).ln()
            + m.sigma_boundary_gain * boundary_factor,
    );

    // Live satellite / METAR assimilation scales conformal width smoothly (applied ONCE here).
    sigma *= obs_precision_shrink.clamp(0.45, 1.45);

    let p10 = (cal_p50 + m.q_low_mult * sigma).clamp(0.0, cal_p50);
    let p90 = (cal_p50 + m.q_high_mult * sigma).clamp(cal_p50, 100.0);

    CalibratedTransmittance {
        p10_pct: p10 as f32,
        p50_pct: cal_p50 as f32,
        p90_pct: p90 as f32,
        raw_p50_pct: raw_p50 as f32,
        bias_shift_pct: (cal_p50 - raw_p50) as f32,
        sigma_pct: sigma as f32,
    }
}

/// Computes calibrated probability (`0..=100%`) that a summit (`summit_elev_m` ASL) stands
/// cleanly above a fog/marine-layer inversion lid (`lid_asl_m` ASL), aligned bit-for-bit with
/// `InversionClearanceCalibrator` in `planner/weather/calibration.py`:
/// `sigma_ft = max(120, sigma_base_ft + sigma_lead_ft * sqrt(lead_hours))`,
/// `P = Phi((margin_ft - 30.0) / sigma_ft)`.
pub fn calibrate_inversion_clearance_pct(
    summit_elev_m: f64,
    lid_asl_m: f64,
    lead_hours: f64,
    has_raob_anchor: bool,
) -> (f32, f32) {
    let m = &active_calibration_model().inversion_clearance;
    let margin_ft = (summit_elev_m - lid_asl_m) * 3.28084;
    let lead = lead_hours.clamp(0.0, 120.0);
    let mut sigma_ft = (m.sigma_base_ft + m.sigma_lead_ft * lead.sqrt()).clamp(120.0, 2200.0);
    if has_raob_anchor && lead <= 6.0 {
        sigma_ft = (sigma_ft * 0.65).max(120.0);
    }
    let z = ((margin_ft - 30.0) / sigma_ft.max(100.0)).clamp(-6.0, 6.0);
    let prob = if m.use_physics_fallback {
        norm_cdf(m.w0 + m.w1 * z)
    } else {
        sigmoid(m.w0 + m.w1 * (margin_ft / sigma_ft.max(100.0)).clamp(-6.0, 6.0))
    };
    ((prob * 100.0).clamp(0.0, 100.0) as f32, sigma_ft as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_embedded_calibration_model_loads_and_preserves_monotonicity() {
        let model = active_calibration_model();
        assert_eq!(model.schema_version, "cal_v2_rust_overhaul_surfrad7");
        // Empirically fitted v2 against overhauled two-stream solver is near-unbiased (`|a0| < 0.35`, `a1 ~ 1.0`)
        assert!(
            model.transmittance.a0.abs() < 0.35,
            "unexpected large intercept a0={}",
            model.transmittance.a0
        );
        assert!(
            (0.85..=1.15).contains(&model.transmittance.a1),
            "unexpected slope a1={}",
            model.transmittance.a1
        );
        assert!(!model.transmittance.use_covariates);
        assert!(model.inversion_clearance.use_physics_fallback);

        for raw in [0.0_f64, 10.0, 35.0, 50.0, 75.0, 95.0, 100.0] {
            for lead in [0.0, 6.0, 24.0, 72.0] {
                let cal = calibrate_transmittance(
                    (raw - 15.0).max(0.0),
                    raw,
                    (raw + 15.0).min(100.0),
                    25.0,
                    20.0,
                    30.0,
                    true,
                    lead,
                    1.0,
                );
                assert!(
                    cal.p10_pct <= cal.p50_pct && cal.p50_pct <= cal.p90_pct,
                    "monotonicity violated for raw={} lead={}: {:?}",
                    raw,
                    lead,
                    cal
                );
                assert!(cal.p10_pct >= 0.0 && cal.p90_pct <= 100.0);
            }
        }
    }

    #[test]
    fn test_calibration_v2_small_bias_shift_and_lead_widening() {
        let near = calibrate_transmittance(35.0, 50.0, 65.0, 20.0, 15.0, 20.0, false, 1.0, 1.0);
        let far = calibrate_transmittance(35.0, 50.0, 65.0, 20.0, 15.0, 20.0, false, 72.0, 1.0);
        // Empirically fitted v2 on overhauled physics shifts 50% by < 5 pp (vs +14 pp in legacy v1!)
        assert!(
            (near.p50_pct - 50.0).abs() < 5.0,
            "expected near-unbiased ~46..54%, got {}",
            near.p50_pct
        );
        // 72h conformal interval must be wider than 1h
        assert!((far.p90_pct - far.p10_pct) > (near.p90_pct - near.p10_pct));
    }

    #[test]
    fn test_coastal_marine_zone_excludes_inland_sierra_and_desert() {
        // Golden Gate / Big Sur / San Diego ARE coastal marine
        assert!(is_coastal_marine_zone(37.82, -122.48, 280.0));
        assert!(is_coastal_marine_zone(36.37, -121.90, 150.0));
        assert!(is_coastal_marine_zone(32.85, -117.25, 100.0));
        // Yosemite Valley, Mammoth Lakes, Bakersfield, Death Valley are NOT coastal marine!
        assert!(!is_coastal_marine_zone(37.7459, -119.5332, 1210.0));
        assert!(!is_coastal_marine_zone(35.37, -119.02, 120.0));
        assert!(!is_coastal_marine_zone(36.50, -117.08, -50.0));
    }

    #[test]
    fn test_inversion_clearance_physics_prior() {
        let (p_above, _) = calibrate_inversion_clearance_pct(800.0, 500.0, 2.0, true);
        let (p_below, _) = calibrate_inversion_clearance_pct(400.0, 700.0, 2.0, true);
        let (p_at, _) = calibrate_inversion_clearance_pct(600.0, 600.0, 2.0, false);
        assert!(p_above > 90.0, "expected >90% above lid, got {}", p_above);
        assert!(p_below < 10.0, "expected <10% below lid, got {}", p_below);
        // With -30 ft entrainment margin, right at lid is slightly under 50% (~47%)
        assert!((44.0..=50.5).contains(&p_at), "expected ~47% at lid, got {}", p_at);
    }
}
