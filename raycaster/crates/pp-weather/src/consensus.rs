//! Sophisticated Multi-Source BMA/EMOS Consensus & Innovation-Aware Kalman Assimilation (`consensus.rs`).
//!
//! Replaces unweighted averaging, `anchor`-doubling, one-sided NWS ratchets, and unconditional
//! observation spread-shrinking with a 4-stage meteorological consensus engine:
//! 1. **Lead-Time-, Regime-, and Variable-Specific BMA/EMOS Skill Weights** with initial-condition
//!    family correlation discounting (no single center dominates).
//! 2. **Symmetric, Innovation-Aware Kalman Assimilation** (`kalman_assimilate_scalar`): observations
//!    symmetrically brighten OR darken NWP, narrow uncertainty on agreement, and **widen** variance
//!    + flag `regime_shift_detected` when live obs violently contradicts NWP.
//! 3. **Sensor-Domain Isolation**:
//!    - GOES-18/19 → 2D horizon corridor optical depth & cloud-top height
//!    - METAR/ASOS → local `< 12,000 ft AGL` sky cover, visibility, active precip (`CLR` never clears >12k ft cirrus; never overwrites 100 km gate)
//!    - RAOB → marine/subsidence inversion lid & steering wind
//!    - NDFD → symmetric calibrated sky/precip bias anchor
//! 4. **Joint Member Evaluation + Embedded OOS Conformal Calibration** (`calibration_model_v1.json`),
//!    preserving physical correlations across variables and guaranteeing `p10 <= p50 <= p90`.

use crate::calibration::{calibrate_transmittance, is_coastal_marine_zone, CalibratedTransmittance};
use crate::providers::{ModelCorridorMember, ModelFamily};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ForecastRegime {
    CoastalMarine,
    AlpineMountain,
    InlandPlains,
    Tropical,
}

impl ForecastRegime {
    pub fn classify(lat: f64, lon: f64, elev_m: f64) -> Self {
        if lat.abs() <= 23.5 {
            Self::Tropical
        } else if is_coastal_marine_zone(lat, lon, elev_m) {
            Self::CoastalMarine
        } else if elev_m >= 1500.0 {
            Self::AlpineMountain
        } else {
            Self::InlandPlains
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VariableDomain {
    LowStratus,
    MidCloud,
    HighCirrus,
    Precip,
    InversionLid,
}

/// Result of a symmetric, innovation-aware Kalman / mixture update.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct KalmanUpdate {
    pub mean: f32,
    pub std_dev: f32,
    pub kalman_gain: f32,
    pub innovation_z: f32,
    pub regime_shift_detected: bool,
}

/// Precision-weighted Bayesian/Kalman scalar update with mixture innovation variance inflation:
///
/// `mu_post = (mu_nwp / var_nwp + y_obs / var_obs) / (1/var_nwp + 1/var_obs)`
/// `var_post = (1/var_nwp + 1/var_obs)^-1 + alpha * K * (1 - K) * (mu_nwp - y_obs)^2`
///
/// When `|y_obs - mu_nwp|` is small, uncertainty shrinks cleanly; when obs strongly contradicts NWP
/// (`innovation_z > 2.2`), uncertainty **widens** and `regime_shift_detected` fires instead of
/// reporting false high confidence.
pub fn kalman_assimilate_scalar(
    mu_nwp: f64,
    sigma_nwp: f64,
    y_obs: f64,
    sigma_obs: f64,
    lo: f64,
    hi: f64,
) -> KalmanUpdate {
    let s_nwp = sigma_nwp.max(1.5);
    let s_obs = sigma_obs.max(1.5);
    let var_nwp = s_nwp * s_nwp;
    let var_obs = s_obs * s_obs;

    let k = (var_nwp / (var_nwp + var_obs)).clamp(0.0, 0.90);
    let mu_post = (mu_nwp + k * (y_obs - mu_nwp)).clamp(lo, hi);

    let innov = y_obs - mu_nwp;
    let total_sigma = (var_nwp + var_obs).sqrt().max(1.0);
    let innov_z = (innov.abs() / total_sigma) as f32;

    // Standard Kalman variance + mixture-of-experts innovation inflation term (alpha = 0.65)
    let base_var = (1.0 - k) * var_nwp;
    let conflict_var = 0.65 * k * (1.0 - k) * innov * innov;
    let std_post = (base_var + conflict_var).sqrt().clamp(2.5, (hi - lo) * 0.5);

    KalmanUpdate {
        mean: mu_post as f32,
        std_dev: std_post as f32,
        kalman_gain: k as f32,
        innovation_z: innov_z,
        regime_shift_detected: innov_z >= 2.2 && innov.abs() >= 22.0,
    }
}

/// Empirical prior CRPS skill score (`lower = better`) for each model family by variable, lead time,
/// and terrain/climate regime. Grounded in published NWP/AI verification benchmarks (HRRR/NAM/HRDPS
/// dominate 0–24h boundary-layer stratus; ECMWF IFS+AIFS lead upper-level cirrus at 18–168h; NBM
/// anchors calibrated CONUS sky/PoP bias).
pub fn prior_crps_skill(
    family: ModelFamily,
    domain: VariableDomain,
    regime: ForecastRegime,
    lead_hours: f32,
) -> f64 {
    let h = lead_hours.clamp(0.0, 240.0) as f64;
    // Base skill error (arbitrary CRPS units; lower is better -> higher exp(-lambda * err) weight)
    let mut err = match (family, domain) {
        // Mesoscale 2.5–3 km models excel at 0–24h low stratus & terrain inversions
        (ModelFamily::NoaaHrrr, VariableDomain::LowStratus | VariableDomain::InversionLid) => {
            if h <= 18.0 { 7.5 + 0.14 * h } else { 11.5 + 0.25 * (h - 18.0) }
        }
        (ModelFamily::NoaaNamNest, VariableDomain::LowStratus | VariableDomain::InversionLid) => {
            8.5 + 0.12 * h.min(60.0)
        }
        (ModelFamily::EcccHrdps, VariableDomain::LowStratus | VariableDomain::InversionLid) => {
            8.2 + 0.13 * h.min(48.0)
        }
        (ModelFamily::DwdIconD2, VariableDomain::LowStratus | VariableDomain::InversionLid) => {
            7.7 + 0.13 * h.min(48.0)
        }
        (ModelFamily::MeteoFranceArome, VariableDomain::LowStratus | VariableDomain::InversionLid) => {
            7.4 + 0.14 * h.min(42.0)
        }
        (ModelFamily::JmaMsm, VariableDomain::LowStratus | VariableDomain::InversionLid) => {
            8.4 + 0.12 * h.min(39.0)
        }
        // NBM is NOAA's statistically calibrated multi-model blend (strong anchor for precip & sky)
        (ModelFamily::NoaaNbm, VariableDomain::Precip) => 7.2 + 0.05 * h,
        (ModelFamily::NoaaNbm, _) => 9.0 + 0.06 * h,
        // ECMWF IFS & AIFS lead synoptic mid/high cirrus & Day 2–10 forecasts globally
        (ModelFamily::EcmwfIfs, VariableDomain::HighCirrus | VariableDomain::MidCloud) => {
            7.8 + 0.045 * h
        }
        (ModelFamily::EcmwfAifs, VariableDomain::HighCirrus | VariableDomain::MidCloud) => {
            8.0 + 0.042 * h
        }
        (ModelFamily::EcmwfIfs, _) => 9.2 + 0.05 * h,
        (ModelFamily::EcmwfAifs, _) => 9.6 + 0.048 * h,
        // DWD ICON, ECCC GEM Global & MET Norway strong mid-range global cross-checks
        (ModelFamily::DwdIcon, _) => 9.8 + 0.055 * h,
        (ModelFamily::EcccGemGlobal, _) => 10.1 + 0.058 * h,
        (ModelFamily::MetNorway, _) => 10.2 + 0.06 * h,
        // NOAA GFS & GEFS
        (ModelFamily::NoaaGfs, _) => 10.4 + 0.062 * h,
        (ModelFamily::NoaaGefs, _) => 9.9 + 0.052 * h,
        // Mesoscale upper-level cirrus decays faster past 24h than global IFS/AIFS
        (ModelFamily::NoaaHrrr, _) => 9.4 + 0.16 * h,
        (ModelFamily::NoaaNamNest, _) => 10.0 + 0.14 * h,
        (ModelFamily::EcccHrdps, _) => 9.6 + 0.14 * h,
        (ModelFamily::DwdIconD2, _) => 9.2 + 0.13 * h,
        (ModelFamily::MeteoFranceArome, _) => 9.1 + 0.14 * h,
        (ModelFamily::JmaMsm, _) => 9.7 + 0.13 * h,
        (ModelFamily::OpenMeteoCommercial, _) => 10.5 + 0.065 * h,
    };

    // Regime modifiers: coastal marine layers & alpine ridges strongly reward <= 3 km grid spacing
    if matches!(regime, ForecastRegime::CoastalMarine | ForecastRegime::AlpineMountain)
        && matches!(domain, VariableDomain::LowStratus | VariableDomain::InversionLid)
    {
        if matches!(
            family,
            ModelFamily::NoaaHrrr
                | ModelFamily::NoaaNamNest
                | ModelFamily::EcccHrdps
                | ModelFamily::DwdIconD2
                | ModelFamily::MeteoFranceArome
                | ModelFamily::JmaMsm
                | ModelFamily::NoaaNbm
        ) {
            err *= 0.85;
        } else {
            err *= 1.18;
        }
    }
    err
}

/// Computes normalized, correlation-discounted BMA weights for `members` on a given variable domain.
/// Models sharing the same initial-condition family (`ic_group()`) split their correlation budget
/// via the equicorrelated effective-sample-size factor `1 / (1 + rho * (k - 1))` (`rho = 0.65`),
/// and NOAA NBM (which blends HRRR/NAM/GFS/IFS/GEM) is gently discounted (`0.82`) when >= 3 other
/// independent families are present so constituent models aren't double-counted.
pub fn compute_bma_weights(
    members: &[ModelCorridorMember],
    domain: VariableDomain,
    regime: ForecastRegime,
) -> Vec<f64> {
    if members.is_empty() {
        return Vec::new();
    }
    let mut group_counts: HashMap<&'static str, usize> = HashMap::new();
    for m in members {
        *group_counts.entry(m.family.ic_group()).or_insert(0) += 1;
    }
    let n_distinct_groups = group_counts.len();

    let lambda = 0.28_f64;
    let rho_ic = 0.65_f64;
    let raw_scores: Vec<f64> = members
        .iter()
        .map(|m| prior_crps_skill(m.family, domain, regime, m.lead_hours))
        .collect();
    let min_err = raw_scores
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);

    let mut weights: Vec<f64> = members
        .iter()
        .zip(raw_scores.iter())
        .map(|(m, &err)| {
            let base = (-lambda * (err - min_err)).exp();
            let k = *group_counts.get(m.family.ic_group()).unwrap_or(&1) as f64;
            let ic_discount = 1.0 / (1.0 + rho_ic * (k - 1.0).max(0.0));
            let super_member_discount =
                if m.family == ModelFamily::NoaaNbm && n_distinct_groups >= 4 {
                    0.82
                } else {
                    1.0
                };
            base * ic_discount * super_member_discount
        })
        .collect();

    let sum: f64 = weights.iter().sum();
    if sum > 1e-12 {
        for w in &mut weights {
            *w /= sum;
        }
    } else {
        let eq = 1.0 / members.len() as f64;
        weights.fill(eq);
    }
    weights
}

/// Symmetric midpoint-CDF weighted empirical quantile (`q in 0..=1`) over `(value, weight)` pairs.
/// Places each sample's empirical probability at its weight midpoint `(acc + 0.5 * w) / total_w`
/// and linearly interpolates between adjacent midpoints, eliminating the asymmetric step bias!
pub fn weighted_quantile(samples: &[(f64, f64)], q: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut pairs: Vec<(f64, f64)> = samples
        .iter()
        .copied()
        .filter(|(v, w)| v.is_finite() && w.is_finite() && *w > 0.0)
        .collect();
    if pairs.is_empty() {
        return 0.0;
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total_w: f64 = pairs.iter().map(|(_, w)| *w).sum();
    if total_w <= 1e-12 || pairs.len() == 1 {
        return pairs[0].0;
    }
    let target = q.clamp(0.0, 1.0) * total_w;
    let mut prev_mid = 0.0;
    let mut prev_v = pairs[0].0;
    let mut acc = 0.0;
    for (i, &(v, w)) in pairs.iter().enumerate() {
        let mid = acc + 0.5 * w;
        if i == 0 && target <= mid {
            return v;
        }
        if target <= mid {
            let span = (mid - prev_mid).max(1e-12);
            let t = ((target - prev_mid) / span).clamp(0.0, 1.0);
            return prev_v + t * (v - prev_v);
        }
        prev_mid = mid;
        prev_v = v;
        acc += w;
    }
    pairs.last().unwrap().0
}

fn weighted_mean_std(samples: &[(f64, f64)]) -> (f64, f64) {
    let mut wsum = 0.0;
    let mut msum = 0.0;
    for &(v, w) in samples {
        if v.is_finite() && w > 0.0 {
            wsum += w;
            msum += v * w;
        }
    }
    if wsum <= 1e-12 {
        return (0.0, 10.0);
    }
    let mean = msum / wsum;
    let mut vsum = 0.0;
    for &(v, w) in samples {
        if v.is_finite() && w > 0.0 {
            vsum += w * (v - mean) * (v - mean);
        }
    }
    (mean, (vsum / wsum).sqrt())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelWeightSummary {
    pub model_name: String,
    pub family: ModelFamily,
    pub weight_pct: f32,
    pub resolution_km: f32,
    pub member_transmittance_pct: f32,
}

/// Detected bimodal regime split across the multi-model ensemble (e.g., 58% open-horizon burn
/// vs. 42% marine/frontal cloud wall), surfaced so photographers see BOTH modes instead of a
/// misleading average in the middle!
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BimodalRegimeSplit {
    /// Probability weight (`%`, `25..75`) backing the open/favorable regime.
    pub high_regime_prob_pct: u8,
    /// Weighted mean horizon transmittance (`%`) in the favorable regime.
    pub high_regime_trans_pct: f32,
    /// Probability weight (`%`, `25..75`) backing the blocked/overcast regime.
    pub low_regime_prob_pct: u8,
    /// Weighted mean horizon transmittance (`%`) in the blocked regime.
    pub low_regime_trans_pct: f32,
    /// Concise plain-English summary (e.g. `"Split models: 58% open burn (~76%) vs 42% cloud wall (~22%)"`).
    pub headline: String,
}

/// Detects a genuine bimodal split in weighted member transmittances `(trans_pct, weight)`.
pub fn detect_bimodal_regime_split(trans_pairs: &[(f64, f64)]) -> Option<BimodalRegimeSplit> {
    if trans_pairs.len() < 3 {
        return None;
    }
    let total_w: f64 = trans_pairs.iter().map(|(_, w)| *w).sum();
    if total_w <= 1e-9 {
        return None;
    }
    // Split around the physical horizon-gate threshold (open >= 58% vs blocked <= 38%)
    let mut hi_w = 0.0;
    let mut hi_sum = 0.0;
    let mut lo_w = 0.0;
    let mut lo_sum = 0.0;
    for &(t, w) in trans_pairs {
        if t >= 58.0 {
            hi_w += w;
            hi_sum += t * w;
        } else if t <= 38.0 {
            lo_w += w;
            lo_sum += t * w;
        }
    }
    let hi_frac = hi_w / total_w;
    let lo_frac = lo_w / total_w;
    if hi_frac >= 0.25 && lo_frac >= 0.25 {
        let hi_mean = hi_sum / hi_w.max(1e-9);
        let lo_mean = lo_sum / lo_w.max(1e-9);
        if (hi_mean - lo_mean) >= 28.0 {
            // Normalize displayed split probabilities to sum to 100% across the two competing modes
            let mode_sum = hi_frac + lo_frac;
            let hi_pct = ((hi_frac / mode_sum) * 100.0).round().clamp(25.0, 75.0) as u8;
            let lo_pct = 100u8.saturating_sub(hi_pct);
            return Some(BimodalRegimeSplit {
                high_regime_prob_pct: hi_pct,
                high_regime_trans_pct: hi_mean as f32,
                low_regime_prob_pct: lo_pct,
                low_regime_trans_pct: lo_mean as f32,
                headline: format!(
                    "Split forecast: {}% open horizon (~{:.0}%) vs {}% cloud wall (~{:.0}%)",
                    hi_pct, hi_mean, lo_pct, lo_mean
                ),
            });
        }
    }
    None
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConsensusDiagnostics {
    pub regime: ForecastRegime,
    pub n_independent_families: usize,
    pub model_weights: Vec<ModelWeightSummary>,
    pub consensus_low_pct: f32,
    pub consensus_mid_pct: f32,
    pub consensus_high_pct: f32,
    pub consensus_precip_mm_hr: f32,
    pub calibrated_transmittance: CalibratedTransmittance,
    pub innovation_z: f32,
    pub regime_shift_detected: bool,
    #[serde(default)]
    pub bimodal_split: Option<BimodalRegimeSplit>,
    pub source_attributions: Vec<String>,
}

/// Evaluates all `ModelCorridorMember`s **jointly** (preserving per-member correlation between
/// low/mid/high clouds, horizon gate, and precipitation), computes BMA skill-weighted consensus,
/// assimilates optional live METAR & GOES observations symmetrically via innovation-aware Kalman
/// updating, detects bimodal regime splits, and applies embedded OOS conformal calibration.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_consensus_ensemble(
    members: &[ModelCorridorMember],
    lat: f64,
    lon: f64,
    elev_m: f64,
    lead_hours: f64,
    goes_obs_gate_trans_pct: Option<(f64, f64)>, // (obs_trans_pct, obs_sigma_pct)
    metar_obs_low_pct: Option<(f64, f64)>,       // (obs_low_pct, obs_sigma_pct) — local <12k ft only!
    raob_present: bool,
) -> Option<ConsensusDiagnostics> {
    if members.is_empty() {
        return None;
    }
    let regime = ForecastRegime::classify(lat, lon, elev_m);
    let w_low = compute_bma_weights(members, VariableDomain::LowStratus, regime);
    let w_mid = compute_bma_weights(members, VariableDomain::MidCloud, regime);
    let w_high = compute_bma_weights(members, VariableDomain::HighCirrus, regime);
    let w_prec = compute_bma_weights(members, VariableDomain::Precip, regime);

    let low_pairs: Vec<(f64, f64)> = members
        .iter()
        .zip(w_low.iter())
        .map(|(m, &w)| (m.cloud_low_pct as f64, w))
        .collect();
    let mid_pairs: Vec<(f64, f64)> = members
        .iter()
        .zip(w_mid.iter())
        .map(|(m, &w)| (m.cloud_mid_pct as f64, w))
        .collect();
    let high_pairs: Vec<(f64, f64)> = members
        .iter()
        .zip(w_high.iter())
        .map(|(m, &w)| (m.cloud_high_pct as f64, w))
        .collect();
    let prec_pairs: Vec<(f64, f64)> = members
        .iter()
        .zip(w_prec.iter())
        .map(|(m, &w)| (m.precip_mm_hr as f64, w))
        .collect();

    let (mu_low_nwp, sigma_low_ens) = weighted_mean_std(&low_pairs);
    let (mu_mid, _) = weighted_mean_std(&mid_pairs);
    let (mu_high, _) = weighted_mean_std(&high_pairs);
    let (mu_prec, _) = weighted_mean_std(&prec_pairs);

    // Stage 1: Assimilate live METAR local low-cloud FIRST so the local low-cloud innovation
    // propagates cleanly into per-member local transmittance without touching >12k ft cirrus or 100 km gates!
    let mut mu_low = mu_low_nwp;
    let mut metar_low_delta = 0.0_f64;
    let mut max_innov_z = 0.0_f32;
    let mut regime_shift = false;
    let mut obs_shrink = 1.0_f64;
    let mut attributions: BTreeSet<String> = BTreeSet::new();

    if let Some((obs_low, obs_sigma)) = metar_obs_low_pct {
        let sigma_low_prior = sigma_low_ens.max(12.0);
        let upd = kalman_assimilate_scalar(
            mu_low_nwp,
            sigma_low_prior,
            obs_low,
            obs_sigma,
            0.0,
            100.0,
        );
        mu_low = upd.mean as f64;
        metar_low_delta = mu_low - mu_low_nwp;
        // Modest local precision gain (or inflation if METAR contradicts NWP)
        let local_ratio = (upd.std_dev as f64 / sigma_low_prior).clamp(0.75, 1.30);
        obs_shrink = (obs_shrink * (0.70 + 0.30 * local_ratio)).clamp(0.50, 1.45);
        max_innov_z = max_innov_z.max(upd.innovation_z);
        regime_shift |= upd.regime_shift_detected;
        attributions.insert("NOAA AWC METAR/ASOS (Public Domain)".to_string());
    }

    // Stage 2: Joint per-member horizon transmittance evaluation (no comonotonic worst-tail stacking!)
    let mut trans_pairs: Vec<(f64, f64)> = Vec::with_capacity(members.len());
    let mut weight_summaries: Vec<ModelWeightSummary> = Vec::with_capacity(members.len());
    let mut ic_groups: BTreeSet<&'static str> = BTreeSet::new();

    for (i, m) in members.iter().enumerate() {
        ic_groups.insert(m.family.ic_group());
        attributions.insert(m.family.attribution().to_string());

        let adj_local_low = (m.cloud_low_pct as f64 + metar_low_delta).clamp(0.0, 100.0);
        let g_tau = (m.gate_low_pct as f64 / 100.0) * 2.25
            + (m.gate_mid_pct as f64 / 100.0) * 1.15
            + (m.gate_high_pct as f64 / 100.0) * 0.26
            + (m.precip_mm_hr as f64 / (m.precip_mm_hr as f64 + 1.8)) * 2.2;
        let l_tau = (adj_local_low / 100.0) * 1.75
            + (m.cloud_mid_pct as f64 / 100.0) * 0.95
            + (m.cloud_high_pct as f64 / 100.0) * 0.22;
        let mem_trans_pct =
            ((0.64 * (-g_tau * 0.72).exp() + 0.36 * (-l_tau * 0.58).exp()) * 100.0)
                .clamp(1.0, 99.0);

        let w_comp = 0.45 * w_low[i] + 0.30 * w_mid[i] + 0.15 * w_high[i] + 0.10 * w_prec[i];
        trans_pairs.push((mem_trans_pct, w_comp));
        weight_summaries.push(ModelWeightSummary {
            model_name: m.model_name.clone(),
            family: m.family,
            weight_pct: (w_comp * 100.0) as f32,
            resolution_km: m.resolution_km,
            member_transmittance_pct: mem_trans_pct as f32,
        });
    }

    let bimodal_split = detect_bimodal_regime_split(&trans_pairs);
    let (_mu_trans, sigma_trans_ens) = weighted_mean_std(&trans_pairs);
    let mut raw_p10 = weighted_quantile(&trans_pairs, 0.10);
    let mut raw_p50 = weighted_quantile(&trans_pairs, 0.50);
    let mut raw_p90 = weighted_quantile(&trans_pairs, 0.90);

    // Ensure raw spread reflects at least internal ensemble spread when available
    let min_ens_half = members
        .iter()
        .filter_map(|m| m.internal_cloud_spread_pct)
        .fold(0.0_f64, |acc, s| acc.max(s as f64 * 0.45));
    if (raw_p90 - raw_p10) < 2.0 * min_ens_half {
        raw_p10 = (raw_p50 - min_ens_half).clamp(0.0, raw_p50);
        raw_p90 = (raw_p50 + min_ens_half).clamp(raw_p50, 100.0);
    }

    // Stage 3: Innovation-aware symmetric Kalman assimilation for live GOES horizon transmittance.
    // Shift the ensemble median cleanly (preserving skewness!) and pass `width_ratio` ONCE into
    // `obs_precision_shrink` (avoiding the previous double-shrinking of both `raw_p10/p90` AND `sigma`!).
    if let Some((obs_gate_trans, obs_sigma)) = goes_obs_gate_trans_pct {
        let sigma_prior = sigma_trans_ens.max((raw_p90 - raw_p10) * 0.39).max(10.0);
        let upd = kalman_assimilate_scalar(
            raw_p50,
            sigma_prior,
            obs_gate_trans,
            obs_sigma,
            0.0,
            100.0,
        );
        let shift = upd.mean as f64 - raw_p50;
        raw_p50 = upd.mean as f64;
        raw_p10 = (raw_p10 + shift).clamp(0.0, raw_p50);
        raw_p90 = (raw_p90 + shift).clamp(raw_p50, 100.0);
        let width_ratio = (upd.std_dev as f64 / sigma_prior.max(1.0)).clamp(0.50, 1.45);
        obs_shrink = (obs_shrink * width_ratio).clamp(0.45, 1.45);
        max_innov_z = max_innov_z.max(upd.innovation_z);
        regime_shift |= upd.regime_shift_detected;
        attributions.insert("NOAA GOES-18/19 NODD (Public Domain)".to_string());
    }

    if raob_present {
        attributions.insert("NOAA NWS RAOB Upper-Air (Public Domain)".to_string());
    }

    // Apply embedded OOS conformal calibration (single precision-shrink application!)
    let calibrated = calibrate_transmittance(
        raw_p10,
        raw_p50,
        raw_p90,
        mu_low,
        mu_mid,
        mu_high,
        matches!(regime, ForecastRegime::CoastalMarine),
        lead_hours,
        obs_shrink,
    );

    Some(ConsensusDiagnostics {
        regime,
        n_independent_families: ic_groups.len(),
        model_weights: weight_summaries,
        consensus_low_pct: mu_low as f32,
        consensus_mid_pct: mu_mid as f32,
        consensus_high_pct: mu_high as f32,
        consensus_precip_mm_hr: mu_prec as f32,
        calibrated_transmittance: calibrated,
        innovation_z: max_innov_z,
        regime_shift_detected: regime_shift,
        bimodal_split,
        source_attributions: attributions.into_iter().collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_member(family: ModelFamily, res: f32, lead: f32, low: f32, high: f32) -> ModelCorridorMember {
        ModelCorridorMember {
            family,
            model_name: family.label().to_string(),
            resolution_km: res,
            lead_hours: lead,
            cloud_low_pct: low,
            cloud_mid_pct: 15.0,
            cloud_high_pct: high,
            cloud_total_pct: low.max(high),
            gate_low_pct: low,
            gate_mid_pct: 15.0,
            gate_high_pct: high,
            precip_mm_hr: 0.0,
            precip_prob_pct: Some(10.0),
            snow_cm_hr: 0.0,
            temp_c: Some(14.0),
            dewpoint_c: Some(8.0),
            wind_kmh: Some(12.0),
            visibility_m: Some(16_000.0),
            ceiling_agl_m: None,
            inversion_top_asl_m: None,
            inversion_strength_k: None,
            aod_550: None,
            dust_ugm3: None,
            ozone_du: None,
            internal_cloud_spread_pct: None,
        }
    }

    #[test]
    fn test_bma_weights_shift_from_mesoscale_at_6h_to_ecmwf_at_72h() {
        let m_6h = vec![
            mk_member(ModelFamily::NoaaHrrr, 3.0, 6.0, 50.0, 20.0),
            mk_member(ModelFamily::EcmwfIfs, 25.0, 6.0, 20.0, 40.0),
        ];
        let w_low_6h = compute_bma_weights(&m_6h, VariableDomain::LowStratus, ForecastRegime::CoastalMarine);
        assert!(
            w_low_6h[0] > w_low_6h[1],
            "HRRR 3km must outweigh IFS 25km for coastal low stratus at 6h: {:?}",
            w_low_6h
        );

        let m_72h = vec![
            mk_member(ModelFamily::NoaaGfs, 25.0, 72.0, 20.0, 20.0),
            mk_member(ModelFamily::EcmwfIfs, 25.0, 72.0, 20.0, 50.0),
        ];
        let w_high_72h = compute_bma_weights(&m_72h, VariableDomain::HighCirrus, ForecastRegime::AlpineMountain);
        assert!(
            w_high_72h[1] > w_high_72h[0],
            "ECMWF IFS must outweigh GFS for 72h high cirrus: {:?}",
            w_high_72h
        );
    }

    #[test]
    fn test_kalman_narrows_on_agreement_and_widens_on_violent_conflict() {
        let agree = kalman_assimilate_scalar(50.0, 15.0, 52.0, 10.0, 0.0, 100.0);
        let conflict = kalman_assimilate_scalar(15.0, 12.0, 88.0, 10.0, 0.0, 100.0);
        assert!(agree.std_dev < 12.0, "agreement must narrow uncertainty, got {}", agree.std_dev);
        assert!(!agree.regime_shift_detected);
        assert!(
            conflict.std_dev > agree.std_dev * 1.8,
            "violent conflict must widen variance (conflict={} vs agree={})",
            conflict.std_dev,
            agree.std_dev
        );
        assert!(conflict.regime_shift_detected);
    }

    #[test]
    fn test_joint_consensus_calibrated_monotonicity_and_attributions() {
        let members = vec![
            mk_member(ModelFamily::NoaaHrrr, 3.0, 4.0, 20.0, 45.0),
            mk_member(ModelFamily::NoaaNamNest, 3.0, 4.0, 35.0, 40.0),
            mk_member(ModelFamily::EcmwfIfs, 25.0, 4.0, 15.0, 55.0),
            mk_member(ModelFamily::EcmwfAifs, 25.0, 4.0, 18.0, 50.0),
        ];
        let diag = evaluate_consensus_ensemble(
            &members,
            37.8,
            -122.5,
            250.0,
            4.0,
            Some((72.0, 10.0)),
            Some((22.0, 12.0)),
            true,
        )
        .expect("consensus diagnostics");
        assert_eq!(diag.n_independent_families, 3); // HRRR, NAM, ECMWF (IFS+AIFS share IC group)
        let cal = diag.calibrated_transmittance;
        assert!(cal.p10_pct <= cal.p50_pct && cal.p50_pct <= cal.p90_pct);
        assert!(diag.source_attributions.iter().any(|a| a.contains("ECMWF")));
        assert!(diag.source_attributions.iter().any(|a| a.contains("GOES")));
    }
}
