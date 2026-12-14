//! Lightweight Local Forecast-vs-Observation Verification Harness (`verify.rs`).
//!
//! Records deduplicated JSONL snapshots of predicted photographic weather (Burn Index, clouds,
//! visibility, fog ceiling, AOD) alongside live ground-truth METAR/ASOS observations so accuracy
//! residuals (`MAE` on visibility, cloud cover, and ceiling) can be measured and calibrated over time.

use crate::archetypes::{LightArchetypeId, ARCHETYPE_ORDER};
use crate::calibration::{apply_archetype_calibrator, ArchetypeCalibratorParams};
use crate::metar::MetarObservation;
use crate::open_meteo::HourlySurfacePoint;
use crate::verdict::ActionableVerdict;
use crate::webcams::SkyChromaticityMetrics;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

static VERIFY_FILE_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

fn verify_lock() -> &'static Mutex<()> {
    VERIFY_FILE_LOCK.get_or_init(|| Mutex::new(()))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ForecastVerificationEntry {
    pub logged_utc: String,
    pub dedup_key: String,
    pub location_name: String,
    pub lat: f64,
    pub lon: f64,
    pub target_elev_m: f64,
    pub forecast_date: String,
    pub local_hour: usize,
    #[serde(default)]
    pub lead_hours: f32,
    pub pred_quality_p50: u8,
    pub pred_cloud_total_pct: f32,
    pub pred_cloud_low_pct: f32,
    #[serde(default)]
    pub raw_model_cloud_pct: Option<f32>,
    #[serde(default)]
    pub pred_light_p10_pct: Option<f32>,
    #[serde(default)]
    pub pred_light_p50_pct: Option<f32>,
    #[serde(default)]
    pub pred_light_p90_pct: Option<f32>,
    pub pred_visibility_mi: f32,
    pub pred_aod_550: f32,
    pub obs_metar_station: Option<String>,
    pub obs_metar_dist_km: Option<f32>,
    #[serde(default)]
    pub obs_metar_time_utc: Option<String>,
    pub obs_metar_sky_pct: Option<f32>,
    pub obs_metar_ceiling_agl_ft: Option<u32>,
    pub obs_metar_vis_mi: Option<f32>,
    pub obs_metar_wx: Option<String>,
    /// True only when METAR is spatially eligible AND temporally coincident (`|lead_hours| <= 0.75 h`)
    #[serde(default)]
    pub coincident_metar: bool,
    /// True when METAR reported automated ASOS `CLR` (ceilometer ceiling cap <= 12,000 ft AGL) while high clouds exist
    #[serde(default)]
    pub obs_ceilometer_blind_clr: bool,
    /// Optional live GOES/Global IR observed horizon-gate transmittance (`%`) for satellite cross-verification
    #[serde(default)]
    pub obs_goes_gate_trans_pct: Option<f32>,
    /// Optional user field-report rating (`1..=5`) joined post-shoot for human ground-truth calibration
    #[serde(default)]
    pub field_report_rating: Option<u8>,
    /// Signed sky-cover error (`pred - obs`, percentage points) when coincident METAR is present
    pub err_sky_pct: Option<f32>,
    /// Signed visibility error (`pred - obs`, statute miles) when coincident METAR visibility is present
    pub err_vis_mi: Option<f32>,
    /// Predicted dominant photographic light archetype (`cal_v3` verification)
    #[serde(default)]
    pub pred_dominant_archetype: Option<LightArchetypeId>,
    /// Predicted 7-class archetype probability vector (`0..=100`, sum == 100) in canonical `ARCHETYPE_ORDER`
    #[serde(default)]
    pub pred_archetype_probs: Option<[u8; 7]>,
    /// Optional live webcam sky chromaticity metrics for optical ground truth
    #[serde(default)]
    pub obs_webcam_alpenglow_score: Option<f32>,
    #[serde(default)]
    pub obs_webcam_rb_warmth: Option<f32>,
    #[serde(default)]
    pub obs_webcam_sat_p85: Option<f32>,
    /// Multi-signal inferred observed light archetype (Webcam + METAR + Satellite + Solar El)
    #[serde(default)]
    pub inferred_truth_archetype: Option<LightArchetypeId>,
    /// Exact 7-class Brier score `sum_k (p_k - y_k)^2` in `[0.0..2.0]` (lower is better)
    #[serde(default)]
    pub archetype_brier_score: Option<f32>,
    /// True when `pred_dominant_archetype == inferred_truth_archetype`
    #[serde(default)]
    pub archetype_hit: Option<bool>,
}

#[derive(Debug, Clone, Default)]
pub struct VerificationSummary {
    pub sample_count: usize,
    pub metar_matched_count: usize,
    pub coincident_metar_count: usize,
    pub mae_sky_cover_pct: f32,
    pub me_sky_cover_pct: f32,
    pub rmse_sky_cover_pct: f32,
    pub mae_visibility_mi: f32,
    pub me_visibility_mi: f32,
    pub rmse_visibility_mi: f32,
    pub archetype_scored_count: usize,
    pub archetype_top1_accuracy_pct: f32,
    pub archetype_mean_brier: f32,
}

pub fn verification_log_path(cache_dir: &Path) -> PathBuf {
    cache_dir.join("verification_log.jsonl")
}

/// Reads at most the last `max_bytes` of a file cleanly on a UTF-8 line boundary so multibyte
/// characters (`🌅`, `°F`, etc.) never cause `read_to_string` to fail and break deduplication!
fn read_file_tail(path: &Path, max_bytes: u64) -> String {
    let Ok(mut f) = File::open(path) else {
        return String::new();
    };
    let Ok(meta) = f.metadata() else {
        return String::new();
    };
    let len = meta.len();
    let seeked = len > max_bytes;
    if seeked {
        let _ = f.seek(SeekFrom::Start(len - max_bytes));
    }
    let mut raw = Vec::new();
    if f.read_to_end(&mut raw).is_err() {
        return String::new();
    }
    let slice = if seeked {
        // Advance past the potentially truncated first line only when an interior newline exists
        // (ignoring the trailing EOF newline so a small tail read never returns empty!)
        let search_len = raw.len().saturating_sub(1);
        if let Some(pos) = raw[..search_len].iter().position(|&b| b == b'\n') {
            &raw[pos + 1..]
        } else {
            &raw[..]
        }
    } else {
        &raw[..]
    };
    String::from_utf8_lossy(slice).into_owned()
}

/// Appends one verification sample per `(location, date, local_hour)` with explicit lead time and
/// pre-fusion raw model cloud cover. METAR error residuals are ONLY recorded when the observation
/// is spatially eligible (`fusion_eligible`) AND temporally coincident (`|lead_hours| <= 0.75 h`),
/// and automated ASOS `CLR` (ceilometer-blind above 12,000 ft) is filtered out when high cirrus exists!
#[allow(clippy::too_many_arguments)]
pub fn append_verification_sample_with_lead(
    cache_dir: &Path,
    location_name: &str,
    lat: f64,
    lon: f64,
    target_elev_m: f64,
    forecast_date: &str,
    local_hour: usize,
    lead_hours: f32,
    raw_model_cloud_pct: Option<f32>,
    surface: &HourlySurfacePoint,
    verdict: &ActionableVerdict,
    metar: Option<&MetarObservation>,
    now_utc: DateTime<Utc>,
) -> bool {
    let dedup_key = format!(
        "{:.2}_{:.2}_{}_{:02}_{}",
        lat,
        lon,
        forecast_date,
        local_hour,
        now_utc.format("%Y%m%d%H")
    );
    let _guard = verify_lock().lock().unwrap_or_else(|e| e.into_inner());
    let path = verification_log_path(cache_dir);
    let tail = read_file_tail(&path, 32 * 1024);
    if tail.lines().rev().take(64).any(|l| l.contains(&dedup_key)) {
        return false;
    }

    let pred_vis_mi = (surface.visibility_m / 1609.34).clamp(0.1, 15.0) as f32;
    let coincident = metar.is_some_and(|m| {
        m.fusion_eligible && lead_hours.abs() <= 0.75 && m.obs_age_minutes <= 90
    });
    let obs_sky = metar.map(|m| m.sky_cover_pct);
    let obs_vis = metar.and_then(|m| m.visibility_mi);
    // Detect automated ASOS/AWOS `CLR` that is physically blind to clouds above 12,000 ft AGL
    let ceilometer_blind_clr = metar.is_some_and(|m| {
        m.ceilometer_max_agl_ft.is_some_and(|cap| cap <= 12_500)
            && m.sky_cover_pct <= 15.0
            && (surface.cloud_high_pct >= 25.0 || surface.cloud_mid_pct >= 35.0)
    });
    // Use pre-fusion raw model cloud cover when available so we verify the model instead of circularly verifying METAR against itself!
    let eval_cloud = raw_model_cloud_pct.unwrap_or(surface.cloud_total_pct as f32);
    let obs_goes_gate = verdict
        .probabilistic
        .satellite_delta
        .as_ref()
        .map(|sd| sd.gate_trans_sat_pct);

    let entry = ForecastVerificationEntry {
        logged_utc: now_utc.to_rfc3339(),
        dedup_key,
        location_name: location_name.to_string(),
        lat,
        lon,
        target_elev_m,
        forecast_date: forecast_date.to_string(),
        local_hour,
        lead_hours,
        pred_quality_p50: verdict.light_quality_score,
        pred_cloud_total_pct: surface.cloud_total_pct as f32,
        pred_cloud_low_pct: surface.cloud_low_pct as f32,
        raw_model_cloud_pct,
        pred_light_p10_pct: Some(verdict.light_p10_pct as f32),
        pred_light_p50_pct: Some(verdict.light_p50_pct as f32),
        pred_light_p90_pct: Some(verdict.light_p90_pct as f32),
        pred_visibility_mi: pred_vis_mi,
        pred_aod_550: verdict.visual_state.aod_550,
        obs_metar_station: metar.map(|m| m.station_id.clone()),
        obs_metar_dist_km: metar.map(|m| m.distance_km),
        obs_metar_time_utc: metar.map(|m| m.obs_time_utc.clone()),
        obs_metar_sky_pct: obs_sky,
        obs_metar_ceiling_agl_ft: metar.and_then(|m| m.ceiling_agl_ft),
        obs_metar_vis_mi: obs_vis,
        obs_metar_wx: metar.map(|m| m.wx_string.clone()),
        coincident_metar: coincident,
        obs_ceilometer_blind_clr: ceilometer_blind_clr,
        obs_goes_gate_trans_pct: obs_goes_gate,
        field_report_rating: None,
        err_sky_pct: if coincident && !ceilometer_blind_clr {
            obs_sky.map(|o| eval_cloud - o)
        } else {
            None
        },
        err_vis_mi: if coincident {
            obs_vis.map(|o| pred_vis_mi.min(10.0) - o.min(10.0))
        } else {
            None
        },
        pred_dominant_archetype: verdict.light_archetypes.as_ref().map(|a| a.dominant),
        pred_archetype_probs: verdict.light_archetypes.as_ref().map(|a| {
            let mut arr = [0u8; 7];
            for (idx, id) in ARCHETYPE_ORDER.iter().enumerate() {
                arr[idx] = a.prob_of(*id);
            }
            arr
        }),
        obs_webcam_alpenglow_score: None,
        obs_webcam_rb_warmth: None,
        obs_webcam_sat_p85: None,
        inferred_truth_archetype: {
            let sp = pp_solar::solar_position(lat, lon, now_utc);
            let truth = if coincident || obs_goes_gate.is_some() {
                infer_observed_archetype(
                    sp.apparent_elevation_deg as f32,
                    if coincident { metar } else { None },
                    None,
                    obs_goes_gate,
                    None,
                )
            } else {
                None
            };
            truth
        },
        archetype_brier_score: None,
        archetype_hit: None,
    };

    let mut entry = entry;
    if let (Some(probs), Some(truth)) = (entry.pred_archetype_probs, entry.inferred_truth_archetype) {
        entry.archetype_brier_score = Some(compute_archetype_brier_score(probs, truth));
        entry.archetype_hit = Some(entry.pred_dominant_archetype == Some(truth));
    }

    if fs::create_dir_all(cache_dir).is_err() {
        return false;
    }
    let Ok(line) = serde_json::to_string(&entry) else {
        return false;
    };
    let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&path) else {
        return false;
    };
    writeln!(f, "{}", line).is_ok()
}

/// Infers the empirical ground-truth `LightArchetypeId` strictly from live non-model observations:
/// webcam sky chromaticity (`rb_warmth`, `empirical_alpenglow_score`, `saturation_p85`), coincident
/// METAR ceiling/visibility/weather, geostationary satellite horizon-gate transmittance, and exact
/// solar elevation. Returns `None` when observations are insufficient or ambiguous.
pub fn infer_observed_archetype(
    solar_el_deg: f32,
    metar: Option<&MetarObservation>,
    webcam: Option<&SkyChromaticityMetrics>,
    sat_gate_trans_pct: Option<f32>,
    sat_overhead_opaque_pct: Option<f32>,
) -> Option<LightArchetypeId> {
    if solar_el_deg < -6.8 {
        return None;
    }
    // 1. Twilight Blue Hour when sun is below -1.2° and webcam isn't showing bright warm alpenglow
    if solar_el_deg < -1.2 {
        if let Some(wc) = webcam {
            if wc.empirical_alpenglow_score >= 52.0 && wc.rb_warmth >= 1.18 {
                return Some(LightArchetypeId::FilteredGold);
            }
        }
        return Some(LightArchetypeId::BlueHour);
    }

    // 2. Fog / Mist / Low-visibility Atmospheric Diffusion (METAR ground truth)
    if let Some(m) = metar {
        let low_vis = m.visibility_mi.is_some_and(|v| v <= 3.0);
        let low_ceil = m.ceiling_agl_ft.is_some_and(|c| c <= 1200);
        if m.is_fog_or_mist || (low_vis && !m.is_active_precip) || (low_ceil && m.visibility_mi.is_some_and(|v| v <= 5.0)) {
            return Some(LightArchetypeId::AtmosphericDiffusion);
        }
    }

    // 3. Optical Webcam Sky Chromaticity truth (highest signal for real photographic light!)
    if let Some(wc) = webcam {
        if wc.empirical_alpenglow_score >= 55.0 && wc.rb_warmth >= 1.18 && solar_el_deg <= 14.0 {
            let broken_storm = metar.is_some_and(|m| {
                m.is_thunderstorm
                    || m.is_active_precip
                    || (m.sky_cover_pct >= 45.0 && m.sky_cover_pct <= 82.0)
            }) || sat_overhead_opaque_pct.is_some_and(|o| (35.0..=78.0).contains(&o));
            return Some(if broken_storm {
                LightArchetypeId::ClearingStorm
            } else {
                LightArchetypeId::FilteredGold
            });
        }
        if wc.empirical_alpenglow_score < 20.0
            && wc.saturation_p85 < 0.18
            && metar.is_some_and(|m| m.sky_cover_pct >= 85.0)
        {
            return Some(LightArchetypeId::GiantSoftbox);
        }
    }

    // 4. METAR + Satellite physical regime classification
    if let Some(m) = metar {
        if m.sky_cover_pct >= 88.0 && sat_gate_trans_pct.is_none_or(|g| g <= 32.0) {
            return Some(LightArchetypeId::GiantSoftbox);
        }
        if (m.is_thunderstorm || m.is_active_precip || (40.0..=80.0).contains(&m.sky_cover_pct))
            && sat_gate_trans_pct.is_some_and(|g| g >= 42.0)
        {
            return Some(LightArchetypeId::ClearingStorm);
        }
        if m.sky_cover_pct <= 25.0 && m.visibility_mi.is_none_or(|v| v >= 8.0) {
            if solar_el_deg >= 18.0 {
                return Some(LightArchetypeId::HarshSun);
            }
            if solar_el_deg <= 11.0 && sat_gate_trans_pct.is_none_or(|g| g >= 55.0) {
                return Some(LightArchetypeId::FilteredGold);
            }
        }
    }

    // 5. Pure satellite-only fallback (international sites without nearby METAR!)
    if let (Some(gate), Some(ovh)) = (sat_gate_trans_pct, sat_overhead_opaque_pct) {
        if ovh >= 80.0 && gate <= 22.0 {
            return Some(LightArchetypeId::GiantSoftbox);
        }
        if (35.0..=78.0).contains(&ovh) && gate >= 45.0 && solar_el_deg >= 1.0 {
            return Some(LightArchetypeId::ClearingStorm);
        }
        if (20.0..=55.0).contains(&ovh) && (45.0..=80.0).contains(&gate) && solar_el_deg >= 8.0 {
            return Some(LightArchetypeId::HighThinVeil);
        }
        if ovh <= 25.0 && gate >= 65.0 && solar_el_deg <= 11.0 {
            return Some(LightArchetypeId::FilteredGold);
        }
        if ovh <= 20.0 && gate >= 75.0 && solar_el_deg >= 18.0 {
            return Some(LightArchetypeId::HarshSun);
        }
    }

    None
}

/// Exact 7-class Brier score `sum_{k=0..7} (p_k - y_k)^2` (`0.0` = perfect, `2.0` = worst).
pub fn compute_archetype_brier_score(probs_pct: [u8; 7], truth: LightArchetypeId) -> f32 {
    let mut sum = 0.0_f32;
    for (i, &id) in ARCHETYPE_ORDER.iter().enumerate() {
        let p = (probs_pct[i] as f32 / 100.0).clamp(0.0, 1.0);
        let y = if id == truth { 1.0_f32 } else { 0.0_f32 };
        let d = p - y;
        sum += d * d;
    }
    sum
}

/// Fits a bounded `cal_v3` `ArchetypeCalibratorParams` (temperature + per-class multipliers)
/// directly from verified `(pred_archetype_probs, inferred_truth_archetype)` samples via
/// regularized multi-class Brier minimization with small-sample shrinkage toward `1.0`.
pub fn fit_archetype_calibrator_from_entries(
    entries: &[ForecastVerificationEntry],
) -> ArchetypeCalibratorParams {
    let samples: Vec<([f64; 7], usize)> = entries
        .iter()
        .filter_map(|e| {
            let probs = e.pred_archetype_probs?;
            let truth = e.inferred_truth_archetype?;
            let t_idx = ARCHETYPE_ORDER.iter().position(|&id| id == truth)?;
            let mut p = [0.0_f64; 7];
            for i in 0..7 {
                p[i] = (probs[i] as f64 / 100.0).max(1e-4);
            }
            Some((p, t_idx))
        })
        .collect();

    if samples.len() < 8 {
        return ArchetypeCalibratorParams::default();
    }

    let eval_brier = |params: &ArchetypeCalibratorParams| -> f64 {
        let mut total = 0.0_f64;
        for (raw_p, t_idx) in &samples {
            let cal = apply_archetype_calibrator(*raw_p, params);
            let denom: f64 = cal.iter().sum::<f64>().max(1e-9);
            for (k, &v) in cal.iter().enumerate() {
                let pk = v / denom;
                let yk = if k == *t_idx { 1.0 } else { 0.0 };
                let d = pk - yk;
                total += d * d;
            }
        }
        // Mild L2 penalty toward identity so small-sample classes never drift wildly
        let reg = 0.008 * (params.temperature - 1.0).powi(2)
            + 0.006
                * params
                    .class_multipliers
                    .iter()
                    .map(|m| (m - 1.0).powi(2))
                    .sum::<f64>();
        (total / samples.len() as f64) + reg
    };

    let neutral = ArchetypeCalibratorParams::default();
    let brier_before = eval_brier(&neutral);
    let mut best = neutral;
    let mut best_loss = brier_before;

    // 1. Grid search temperature in [0.70 .. 1.45]
    for step in 0..=15 {
        let t = 0.70 + step as f64 * 0.05;
        let mut cand = best.clone();
        cand.temperature = t;
        let loss = eval_brier(&cand);
        if loss < best_loss {
            best_loss = loss;
            best = cand;
        }
    }

    // 2. Two passes of coordinate search on per-class multipliers [0.60 .. 1.60]
    for _pass in 0..2 {
        for cls in 0..7 {
            let mut best_m = best.class_multipliers[cls];
            for step in 0..=20 {
                let m = 0.60 + step as f64 * 0.05;
                let mut cand = best.clone();
                cand.class_multipliers[cls] = m;
                let loss = eval_brier(&cand);
                if loss < best_loss {
                    best_loss = loss;
                    best_m = m;
                }
            }
            best.class_multipliers[cls] = best_m;
        }
    }

    // 3. Empirical Bayes shrinkage toward neutral when sample count < 40
    let shrink = (samples.len() as f64 / 40.0).clamp(0.25, 1.0);
    best.temperature = 1.0 + (best.temperature - 1.0) * shrink;
    for m in &mut best.class_multipliers {
        *m = 1.0 + (*m - 1.0) * shrink;
    }

    // Compute unregularized Brier before/after for clean telemetry
    let pure_brier = |params: &ArchetypeCalibratorParams| -> f64 {
        let mut total = 0.0_f64;
        for (raw_p, t_idx) in &samples {
            let cal = apply_archetype_calibrator(*raw_p, params);
            let denom: f64 = cal.iter().sum::<f64>().max(1e-9);
            for (k, &v) in cal.iter().enumerate() {
                let pk = v / denom;
                let yk = if k == *t_idx { 1.0 } else { 0.0 };
                let d = pk - yk;
                total += d * d;
            }
        }
        total / samples.len() as f64
    };

    best.fit_samples = samples.len();
    best.oos_brier_before = pure_brier(&ArchetypeCalibratorParams::default());
    best.oos_brier_after = pure_brier(&best);
    best
}

/// Backward-compatible wrapper assuming a live (`lead_hours = 0.0`) snapshot.
#[allow(clippy::too_many_arguments)]
pub fn append_verification_sample(
    cache_dir: &Path,
    location_name: &str,
    lat: f64,
    lon: f64,
    target_elev_m: f64,
    forecast_date: &str,
    local_hour: usize,
    surface: &HourlySurfacePoint,
    verdict: &ActionableVerdict,
    metar: Option<&MetarObservation>,
    now_utc: DateTime<Utc>,
) -> bool {
    append_verification_sample_with_lead(
        cache_dir,
        location_name,
        lat,
        lon,
        target_elev_m,
        forecast_date,
        local_hour,
        0.0,
        None,
        surface,
        verdict,
        metar,
        now_utc,
    )
}

/// Summarizes stored verification residuals (ME bias, MAE, RMSE vs. coincident METAR observations)
/// and per-archetype top-1 accuracy / multi-class Brier score, excluding ceilometer-blind `CLR`.
pub fn summarize_verification_stats(cache_dir: &Path) -> VerificationSummary {
    let path = verification_log_path(cache_dir);
    let Ok(text) = fs::read_to_string(&path) else {
        return VerificationSummary::default();
    };
    let mut sum = VerificationSummary::default();
    let mut sky_abs = 0.0f32;
    let mut sky_signed = 0.0f32;
    let mut sky_sq = 0.0f32;
    let mut sky_n = 0usize;
    let mut vis_abs = 0.0f32;
    let mut vis_signed = 0.0f32;
    let mut vis_sq = 0.0f32;
    let mut vis_n = 0usize;
    let mut arch_brier_sum = 0.0f32;
    let mut arch_hits = 0usize;

    for line in text.lines() {
        let Ok(e) = serde_json::from_str::<ForecastVerificationEntry>(line) else {
            continue;
        };
        sum.sample_count += 1;
        if e.obs_metar_station.is_some() {
            sum.metar_matched_count += 1;
        }
        if e.coincident_metar {
            sum.coincident_metar_count += 1;
        }
        if !e.obs_ceilometer_blind_clr {
            if let Some(es) = e.err_sky_pct {
                sky_abs += es.abs();
                sky_signed += es;
                sky_sq += es * es;
                sky_n += 1;
            }
        }
        if let Some(ev) = e.err_vis_mi {
            vis_abs += ev.abs();
            vis_signed += ev;
            vis_sq += ev * ev;
            vis_n += 1;
        }
        if let Some(bs) = e.archetype_brier_score {
            sum.archetype_scored_count += 1;
            arch_brier_sum += bs;
            if e.archetype_hit == Some(true) {
                arch_hits += 1;
            }
        }
    }
    if sky_n > 0 {
        let n = sky_n as f32;
        sum.mae_sky_cover_pct = sky_abs / n;
        sum.me_sky_cover_pct = sky_signed / n;
        sum.rmse_sky_cover_pct = (sky_sq / n).sqrt();
    }
    if vis_n > 0 {
        let n = vis_n as f32;
        sum.mae_visibility_mi = vis_abs / n;
        sum.me_visibility_mi = vis_signed / n;
        sum.rmse_visibility_mi = (vis_sq / n).sqrt();
    }
    if sum.archetype_scored_count > 0 {
        let n = sum.archetype_scored_count as f32;
        sum.archetype_mean_brier = arch_brier_sum / n;
        sum.archetype_top1_accuracy_pct = (arch_hits as f32 / n) * 100.0;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::open_meteo::ModelConsensus;
    use crate::verdict::synthesize_verdict;

    #[test]
    fn test_verification_log_dedup_ceilometer_filter_and_utf8_tail() {
        let tmp = std::env::temp_dir().join(format!(
            "pp_verify_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);

        let pt = HourlySurfacePoint {
            time_iso: "2026-12-03T16:00".into(),
            temp_c: 12.0,
            dewpoint_c: 10.0,
            rh_pct: 85.0,
            cloud_total_pct: 60.0,
            cloud_low_pct: 55.0,
            cloud_mid_pct: 15.0,
            cloud_high_pct: 20.0,
            precip_prob_pct: 10.0,
            precip_mm_hr: 0.0,
            rain_mm_hr: 0.0,
            snowfall_cm_hr: 0.0,
            snow_depth_m: 0.0,
            weather_code: 2,
            wind_speed_kmh: 14.0,
            wind_gust_kmh: 22.0,
            wind_dir_deg: 280.0,
            visibility_m: 9656.0, // ~6.0 mi
            freezing_level_m: 2600.0,
            cape_jkg: 0.0,
            pbl_height_m: 700.0,
            aod_550: 0.14,
            pm2_5_ugm3: 8.0,
            us_aqi: 32,
            dust_ugm3: 0.0,
        };
        let verdict = synthesize_verdict(&pt, 35.0, None, None, &ModelConsensus::default(), None, None, None, None, None);
        let metar = MetarObservation {
            station_id: "KSFO".into(),
            station_name: "San Francisco".into(),
            distance_km: 18.0,
            station_elev_m: 4.0,
            elev_diff_m: 31.0,
            obs_time_utc: Utc::now().to_rfc3339(),
            obs_age_minutes: 10,
            clouds: vec![],
            ceiling_agl_ft: Some(900),
            ceiling_asl_m: Some(278.0),
            ceilometer_max_agl_ft: None,
            sky_cover_pct: 96.0,
            visibility_mi: Some(4.0),
            temp_c: Some(12.0),
            dewpoint_c: Some(11.0),
            wind_speed_kt: Some(10.0),
            wind_gust_kt: None,
            wx_string: "BR".into(),
            is_fog_or_mist: true,
            is_smoke_or_haze: false,
            is_active_precip: false,
            is_thunderstorm: false,
            precip_mm_hr_est: 0.0,
            raw_metar: "KSFO ...".into(),
            fusion_eligible: true,
        };
        let now = Utc::now();
        assert!(append_verification_sample(
            &tmp,
            "San Francisco 🌅",
            37.82,
            -122.48,
            35.0,
            "2026-12-03",
            16,
            &pt,
            &verdict,
            Some(&metar),
            now,
        ));
        // Duplicate call within same hour must be ignored
        assert!(!append_verification_sample(
            &tmp,
            "San Francisco 🌅",
            37.82,
            -122.48,
            35.0,
            "2026-12-03",
            16,
            &pt,
            &verdict,
            Some(&metar),
            now,
        ));
        // Automated ASOS `CLR` (ceilometer cap 12,000 ft) against 65% high cirrus MUST NOT pollute total-sky MAE!
        let mut pt_cirrus = pt.clone();
        pt_cirrus.cloud_total_pct = 65.0;
        pt_cirrus.cloud_low_pct = 5.0;
        pt_cirrus.cloud_high_pct = 65.0;
        let mut metar_auto_clr = metar.clone();
        metar_auto_clr.ceilometer_max_agl_ft = Some(12_000);
        metar_auto_clr.sky_cover_pct = 0.0;
        metar_auto_clr.ceiling_agl_ft = None;
        metar_auto_clr.visibility_mi = Some(10.0);
        assert!(append_verification_sample_with_lead(
            &tmp,
            "High Cirrus Test",
            37.90,
            -122.40,
            35.0,
            "2026-12-03",
            17,
            0.1,
            Some(65.0),
            &pt_cirrus,
            &verdict,
            Some(&metar_auto_clr),
            now,
        ));
        // Future forecast (+24h) MUST NOT score against current METAR
        assert!(append_verification_sample_with_lead(
            &tmp,
            "San Francisco",
            37.82,
            -122.48,
            35.0,
            "2026-12-04",
            16,
            24.0,
            Some(60.0),
            &pt,
            &verdict,
            Some(&metar),
            now,
        ));
        let stats = summarize_verification_stats(&tmp);
        assert_eq!(stats.sample_count, 3);
        assert_eq!(stats.coincident_metar_count, 2);
        // Only the non-ceilometer-blind KSFO OVC sample contributes to sky MAE (36 pp)!
        assert!((stats.mae_sky_cover_pct - 36.0).abs() < 0.5);

        // Verify UTF-8 mid-character tail seek never fails on multibyte characters
        let tail = read_file_tail(&verification_log_path(&tmp), 120);
        assert!(!tail.is_empty());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_archetype_truth_inference_brier_and_cal_v3_fit() {
        // 1. Live warm alpenglow webcam near sunset infers FilteredGold
        let warm_cam = SkyChromaticityMetrics {
            rb_warmth: 1.42,
            rg_crimson: 1.28,
            saturation_p85: 0.48,
            empirical_alpenglow_score: 78.0,
            sky_label: "Crimson Alpenglow".into(),
        };
        assert_eq!(
            infer_observed_archetype(3.5, None, Some(&warm_cam), Some(82.0), Some(15.0)),
            Some(LightArchetypeId::FilteredGold)
        );
        // Same warm webcam with broken storm cloud deck -> ClearingStorm
        assert_eq!(
            infer_observed_archetype(5.0, None, Some(&warm_cam), Some(65.0), Some(55.0)),
            Some(LightArchetypeId::ClearingStorm)
        );

        // 2. Flat grey overcast webcam + OVC METAR -> GiantSoftbox
        let grey_cam = SkyChromaticityMetrics {
            rb_warmth: 0.99,
            rg_crimson: 1.00,
            saturation_p85: 0.08,
            empirical_alpenglow_score: 8.0,
            sky_label: "Flat Overcast".into(),
        };
        let ovc_metar = MetarObservation {
            station_id: "KSEA".into(),
            station_name: "Seattle".into(),
            distance_km: 12.0,
            station_elev_m: 130.0,
            elev_diff_m: 50.0,
            obs_time_utc: Utc::now().to_rfc3339(),
            obs_age_minutes: 8,
            clouds: vec![],
            ceiling_agl_ft: Some(2800),
            ceiling_asl_m: Some(980.0),
            ceilometer_max_agl_ft: None,
            sky_cover_pct: 96.0,
            visibility_mi: Some(8.0),
            temp_c: Some(9.0),
            dewpoint_c: Some(7.0),
            wind_speed_kt: Some(6.0),
            wind_gust_kt: None,
            wx_string: String::new(),
            is_fog_or_mist: false,
            is_smoke_or_haze: false,
            is_active_precip: false,
            is_thunderstorm: false,
            precip_mm_hr_est: 0.0,
            raw_metar: "KSEA ...".into(),
            fusion_eligible: true,
        };
        assert_eq!(
            infer_observed_archetype(16.0, Some(&ovc_metar), Some(&grey_cam), Some(15.0), Some(92.0)),
            Some(LightArchetypeId::GiantSoftbox)
        );

        // 3. Dense fog METAR -> AtmosphericDiffusion
        let mut fog_metar = ovc_metar.clone();
        fog_metar.is_fog_or_mist = true;
        fog_metar.visibility_mi = Some(1.2);
        fog_metar.ceiling_agl_ft = Some(400);
        assert_eq!(
            infer_observed_archetype(6.0, Some(&fog_metar), None, Some(20.0), Some(80.0)),
            Some(LightArchetypeId::AtmosphericDiffusion)
        );

        // 4. Exact 7-class Brier score sanity
        let perfect = compute_archetype_brier_score([100, 0, 0, 0, 0, 0, 0], LightArchetypeId::FilteredGold);
        let wrong = compute_archetype_brier_score([100, 0, 0, 0, 0, 0, 0], LightArchetypeId::GiantSoftbox);
        assert!(perfect < 1e-6);
        assert!((wrong - 2.0).abs() < 1e-5);

        // 5. cal_v3 calibrator reduces multi-class Brier score on systematically under-confident biased data
        let mut entries = Vec::new();
        for i in 0..24 {
            let (probs, truth) = if i % 2 == 0 {
                // Model predicts only 45% FilteredGold / 45% HarshSun when truth is FilteredGold
                ([45, 3, 2, 2, 2, 1, 45], LightArchetypeId::FilteredGold)
            } else {
                // Model predicts 45% GiantSoftbox / 45% HarshSun when truth is GiantSoftbox
                ([2, 3, 2, 2, 45, 1, 45], LightArchetypeId::GiantSoftbox)
            };
            entries.push(ForecastVerificationEntry {
                logged_utc: "2026-12-14T00:00:00Z".into(),
                dedup_key: format!("k{i}"),
                location_name: "Test".into(),
                lat: 37.7,
                lon: -119.5,
                target_elev_m: 1500.0,
                forecast_date: "2026-12-14".into(),
                local_hour: 17,
                lead_hours: 0.0,
                pred_quality_p50: 70,
                pred_cloud_total_pct: 50.0,
                pred_cloud_low_pct: 20.0,
                raw_model_cloud_pct: None,
                pred_light_p10_pct: None,
                pred_light_p50_pct: None,
                pred_light_p90_pct: None,
                pred_visibility_mi: 10.0,
                pred_aod_550: 0.1,
                obs_metar_station: None,
                obs_metar_dist_km: None,
                obs_metar_time_utc: None,
                obs_metar_sky_pct: None,
                obs_metar_ceiling_agl_ft: None,
                obs_metar_vis_mi: None,
                obs_metar_wx: None,
                coincident_metar: false,
                obs_ceilometer_blind_clr: false,
                obs_goes_gate_trans_pct: None,
                field_report_rating: None,
                err_sky_pct: None,
                err_vis_mi: None,
                pred_dominant_archetype: Some(LightArchetypeId::FilteredGold),
                pred_archetype_probs: Some(probs),
                obs_webcam_alpenglow_score: None,
                obs_webcam_rb_warmth: None,
                obs_webcam_sat_p85: None,
                inferred_truth_archetype: Some(truth),
                archetype_brier_score: Some(compute_archetype_brier_score(probs, truth)),
                archetype_hit: Some(false),
            });
        }
        let fitted = fit_archetype_calibrator_from_entries(&entries);
        assert_eq!(fitted.fit_samples, 24);
        assert!(
            fitted.oos_brier_after < fitted.oos_brier_before - 0.04,
            "cal_v3 fit should strictly lower Brier score: before={:.4} after={:.4}",
            fitted.oos_brier_before,
            fitted.oos_brier_after
        );
        // HarshSun (index 6) was systematically over-predicted -> multiplier must shrink below 1.0!
        assert!(
            fitted.class_multipliers[6] < 0.90,
            "Over-predicted HarshSun multiplier should shrink < 0.90: {:?}",
            fitted.class_multipliers
        );
    }
}
