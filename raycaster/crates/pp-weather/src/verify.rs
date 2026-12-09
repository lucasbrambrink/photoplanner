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
    /// Optional live GOES-18/19 observed horizon-gate transmittance (`%`) for satellite cross-verification
    #[serde(default)]
    pub obs_goes_gate_trans_pct: Option<f32>,
    /// Optional user field-report rating (`1..=5`) joined post-shoot for human ground-truth calibration
    #[serde(default)]
    pub field_report_rating: Option<u8>,
    /// Signed sky-cover error (`pred - obs`, percentage points) when coincident METAR is present
    pub err_sky_pct: Option<f32>,
    /// Signed visibility error (`pred - obs`, statute miles) when coincident METAR visibility is present
    pub err_vis_mi: Option<f32>,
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

/// Summarizes stored verification residuals (ME bias, MAE, RMSE vs. coincident METAR observations),
/// excluding ceilometer-blind automated `CLR` records from total-sky MAE.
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
}
