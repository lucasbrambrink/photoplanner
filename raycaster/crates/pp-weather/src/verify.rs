//! Lightweight Local Forecast-vs-Observation Verification Harness (`verify.rs`).
//!
//! Records deduplicated JSONL snapshots of predicted photographic weather (Burn Index, clouds,
//! visibility, fog ceiling, AOD) alongside live ground-truth METAR/ASOS observations so accuracy
//! residuals (`MAE` on visibility, cloud cover, and ceiling) can be measured and calibrated over time.

use crate::metar::MetarObservation;
use crate::open_meteo::HourlySurfacePoint;
use crate::verdict::ActionableVerdict;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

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
    pub pred_quality_p50: u8,
    pub pred_cloud_total_pct: f32,
    pub pred_cloud_low_pct: f32,
    pub pred_visibility_mi: f32,
    pub pred_aod_550: f32,
    pub obs_metar_station: Option<String>,
    pub obs_metar_dist_km: Option<f32>,
    pub obs_metar_sky_pct: Option<f32>,
    pub obs_metar_ceiling_agl_ft: Option<u32>,
    pub obs_metar_vis_mi: Option<f32>,
    pub obs_metar_wx: Option<String>,
    /// Signed sky-cover error (`pred - obs`, percentage points) when METAR is present
    pub err_sky_pct: Option<f32>,
    /// Signed visibility error (`pred - obs`, statute miles) when METAR visibility is present
    pub err_vis_mi: Option<f32>,
}

#[derive(Debug, Clone, Default)]
pub struct VerificationSummary {
    pub sample_count: usize,
    pub metar_matched_count: usize,
    pub mae_sky_cover_pct: f32,
    pub mae_visibility_mi: f32,
}

pub fn verification_log_path(cache_dir: &Path) -> PathBuf {
    cache_dir.join("verification_log.jsonl")
}

/// Appends one verification sample per `(location, date, local_hour)` to `verification_log.jsonl`.
/// Returns `true` if a new row was written, or `false` if already logged for this location/hour.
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
    let dedup_key = format!(
        "{:.2}_{:.2}_{}_{:02}_{}",
        lat,
        lon,
        forecast_date,
        local_hour,
        now_utc.format("%Y%m%d%H")
    );
    let path = verification_log_path(cache_dir);
    if let Ok(existing) = fs::read_to_string(&path) {
        if existing.lines().rev().take(64).any(|l| l.contains(&dedup_key)) {
            return false;
        }
    }

    let pred_vis_mi = (surface.visibility_m / 1609.34).clamp(0.1, 15.0) as f32;
    let obs_sky = metar.map(|m| m.sky_cover_pct);
    let obs_vis = metar.and_then(|m| m.visibility_mi);
    let entry = ForecastVerificationEntry {
        logged_utc: now_utc.to_rfc3339(),
        dedup_key,
        location_name: location_name.to_string(),
        lat,
        lon,
        target_elev_m,
        forecast_date: forecast_date.to_string(),
        local_hour,
        pred_quality_p50: verdict.light_quality_score,
        pred_cloud_total_pct: surface.cloud_total_pct as f32,
        pred_cloud_low_pct: surface.cloud_low_pct as f32,
        pred_visibility_mi: pred_vis_mi,
        pred_aod_550: verdict.visual_state.aod_550,
        obs_metar_station: metar.map(|m| m.station_id.clone()),
        obs_metar_dist_km: metar.map(|m| m.distance_km),
        obs_metar_sky_pct: obs_sky,
        obs_metar_ceiling_agl_ft: metar.and_then(|m| m.ceiling_agl_ft),
        obs_metar_vis_mi: obs_vis,
        obs_metar_wx: metar.map(|m| m.wx_string.clone()),
        err_sky_pct: obs_sky.map(|o| surface.cloud_total_pct as f32 - o),
        err_vis_mi: obs_vis.map(|o| pred_vis_mi.min(10.0) - o.min(10.0)),
    };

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

/// Summarizes stored verification residuals (mean absolute errors vs. live METAR observations).
pub fn summarize_verification_stats(cache_dir: &Path) -> VerificationSummary {
    let path = verification_log_path(cache_dir);
    let Ok(text) = fs::read_to_string(&path) else {
        return VerificationSummary::default();
    };
    let mut sum = VerificationSummary::default();
    let mut sky_abs = 0.0f32;
    let mut sky_n = 0usize;
    let mut vis_abs = 0.0f32;
    let mut vis_n = 0usize;

    for line in text.lines() {
        let Ok(e) = serde_json::from_str::<ForecastVerificationEntry>(line) else {
            continue;
        };
        sum.sample_count += 1;
        if e.obs_metar_station.is_some() {
            sum.metar_matched_count += 1;
        }
        if let Some(es) = e.err_sky_pct {
            sky_abs += es.abs();
            sky_n += 1;
        }
        if let Some(ev) = e.err_vis_mi {
            vis_abs += ev.abs();
            vis_n += 1;
        }
    }
    if sky_n > 0 {
        sum.mae_sky_cover_pct = sky_abs / sky_n as f32;
    }
    if vis_n > 0 {
        sum.mae_visibility_mi = vis_abs / vis_n as f32;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::open_meteo::ModelConsensus;
    use crate::verdict::synthesize_verdict;

    #[test]
    fn test_verification_log_dedup_and_residual_summary() {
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
            raw_metar: "KSFO ...".into(),
            fusion_eligible: true,
        };
        let now = Utc::now();
        assert!(append_verification_sample(
            &tmp,
            "San Francisco",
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
            "San Francisco",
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
        let stats = summarize_verification_stats(&tmp);
        assert_eq!(stats.sample_count, 1);
        assert_eq!(stats.metar_matched_count, 1);
        assert!((stats.mae_sky_cover_pct - 36.0).abs() < 0.5);
        assert!((stats.mae_visibility_mi - 2.0).abs() < 0.2);

        let _ = fs::remove_dir_all(&tmp);
    }
}
