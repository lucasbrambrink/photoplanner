//! Fast pure-Rust Open-Meteo multi-station (13-gate backoff) & multi-model forecast fetcher.
//!
//! Fetches full surface precipitation/snow/wind/freezing-level/WMO-code + multi-layer cloud
//! profiles across 13 backoff distances (`0..365 km`) in a single batched HTTP request (~250ms).

use crate::cache;
use crate::troposphere::{score_day_light_window, DayLightWindow, LightPhase, LightWindowInputs};
use anyhow::{anyhow, Result};
use chrono::{NaiveDate, TimeZone, Utc};
use pp_raycast::{CloudLayerBand, CorridorStationProfile};
use pp_solar::solar_position;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// 16-station nonlinear backoff spacing along the solar azimuth (`0..365 km`),
/// explicitly sampling the critical near-field (`1, 2, 5, 10 km`) through horizon (`100+ km`) light gates!
pub const CORRIDOR_BACKOFF_KM: [f64; 16] = [
    0.0, 1.0, 2.0, 5.0, 10.0, 18.0, 30.0, 46.0, 66.0, 90.0, 100.0, 125.0, 160.0, 205.0, 265.0,
    365.0,
];

/// Standard tropospheric isobaric pressure levels (`925..250 hPa`, ~0.8 km .. 10.5 km ASL).
pub const TROPOSPHERIC_PRESSURE_HPA: [u16; 8] = [925, 850, 700, 600, 500, 400, 300, 250];

/// Real NWP isobaric tropospheric sounding slice at a single pressure level.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct TroposphericLevel {
    pub pressure_hpa: u16,
    pub altitude_asl_m: f32,
    pub temp_c: f32,
    pub rh_pct: f32,
    pub cloud_cover_pct: f32,
    pub wind_east_ms: f32,
    pub wind_north_ms: f32,
}

fn default_aod_550() -> f32 {
    0.09
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HourlySurfacePoint {
    pub time_iso: String,
    pub temp_c: f64,
    pub dewpoint_c: f64,
    pub rh_pct: f64,
    pub cloud_total_pct: f64,
    pub cloud_low_pct: f64,
    pub cloud_mid_pct: f64,
    pub cloud_high_pct: f64,
    pub precip_prob_pct: f64,
    pub precip_mm_hr: f64,
    pub rain_mm_hr: f64,
    pub snowfall_cm_hr: f64,
    /// Actual modeled snow depth on ground in meters (Open-Meteo `snow_depth` / HRRR `SNOD`).
    #[serde(default)]
    pub snow_depth_m: f64,
    pub weather_code: i32,
    pub wind_speed_kmh: f64,
    pub wind_gust_kmh: f64,
    pub wind_dir_deg: f64,
    pub visibility_m: f64,
    pub freezing_level_m: f64,
    pub cape_jkg: f64,
    pub pbl_height_m: f64,
    /// Column 550 nm Aerosol Optical Depth (populated from Open-Meteo Air Quality or HRRR AOTK).
    #[serde(default = "default_aod_550")]
    pub aod_550: f32,
    /// Surface fine particulate matter (`µg/m³`, wildfire smoke / haze).
    #[serde(default)]
    pub pm2_5_ugm3: f32,
    /// US EPA Air Quality Index (`0..500`).
    #[serde(default)]
    pub us_aqi: u16,
    /// Mineral / Saharan dust concentration (`µg/m³`) for aerosol discrimination.
    #[serde(default)]
    pub dust_ugm3: f32,
}

impl Default for HourlySurfacePoint {
    fn default() -> Self {
        Self {
            time_iso: String::new(),
            temp_c: 12.0,
            dewpoint_c: 4.0,
            rh_pct: 55.0,
            cloud_total_pct: 20.0,
            cloud_low_pct: 10.0,
            cloud_mid_pct: 10.0,
            cloud_high_pct: 15.0,
            precip_prob_pct: 0.0,
            precip_mm_hr: 0.0,
            rain_mm_hr: 0.0,
            snowfall_cm_hr: 0.0,
            snow_depth_m: 0.0,
            weather_code: 1,
            wind_speed_kmh: 8.0,
            wind_gust_kmh: 12.0,
            wind_dir_deg: 270.0,
            visibility_m: 24000.0,
            freezing_level_m: 2800.0,
            cape_jkg: 0.0,
            pbl_height_m: 1200.0,
            aod_550: default_aod_550(),
            pm2_5_ugm3: 5.0,
            us_aqi: 20,
            dust_ugm3: 0.0,
        }
    }
}

/// Per-hour multi-model ensemble snapshot across up to 4 independent NWP models
/// (HRRR/Best, ECMWF IFS, NOAA GFS, DWD ICON) for true continuous `p10 / p50 / p90` forecasting.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HourlyModelEnsemble {
    pub cloud_total_pcts: Vec<f64>,
    pub cloud_low_pcts: Vec<f64>,
    pub cloud_mid_pcts: Vec<f64>,
    pub cloud_high_pcts: Vec<f64>,
    pub precip_mm_vals: Vec<f64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ModelConsensus {
    pub model_names: Vec<String>,
    /// Cloud cover (%) at target hour across available NWP models (HRRR, IFS, GFS, ICON)
    pub cloud_total_pcts: Vec<f64>,
    #[serde(default)]
    pub cloud_low_pcts: Vec<f64>,
    #[serde(default)]
    pub cloud_mid_pcts: Vec<f64>,
    #[serde(default)]
    pub cloud_high_pcts: Vec<f64>,
    pub precip_mm_vals: Vec<f64>,
    pub spread_cloud_pct: f64,
    /// Full 24-hour multi-model ensemble snapshots so scrubbing time updates real `p10 / p50 / p90` spread!
    #[serde(default)]
    pub hourly_ensembles: Vec<HourlyModelEnsemble>,
}

impl ModelConsensus {
    /// Returns a consensus slice tailored to a specific local hour (`0..23`), falling back to `self`.
    pub fn for_hour(&self, hour_idx: usize) -> ModelConsensus {
        let Some(he) = self.hourly_ensembles.get(hour_idx) else {
            return self.clone();
        };
        if he.cloud_total_pcts.is_empty() {
            return self.clone();
        }
        let min_c = he.cloud_total_pcts.iter().copied().fold(f64::INFINITY, f64::min);
        let max_c = he.cloud_total_pcts.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        ModelConsensus {
            model_names: self.model_names.clone(),
            cloud_total_pcts: he.cloud_total_pcts.clone(),
            cloud_low_pcts: he.cloud_low_pcts.clone(),
            cloud_mid_pcts: he.cloud_mid_pcts.clone(),
            cloud_high_pcts: he.cloud_high_pcts.clone(),
            precip_mm_vals: he.precip_mm_vals.clone(),
            spread_cloud_pct: (max_c - min_c).max(0.0),
            hourly_ensembles: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DailyForecastDay {
    pub date_str: String,
    pub weather_code: i32,
    pub temp_max_c: f64,
    pub temp_min_c: f64,
    pub precip_prob_max_pct: f64,
    pub precip_sum_mm: f64,
    pub snowfall_sum_cm: f64,
    pub wind_gust_max_kmh: f64,
    pub sunrise_iso: String,
    pub sunset_iso: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenMeteoCorridorBundle {
    pub date_str: String,
    pub origin_lat: f64,
    pub origin_lon: f64,
    pub sun_azimuth_deg: f64,
    pub utc_offset_seconds: i32,
    pub target_hourly: Vec<HourlySurfacePoint>,
    /// 16 corridor stations (`0, 1, 2, 5, 10 .. 100 .. 365 km`) evaluated at `selected_hour_idx`
    pub corridor_stations: Vec<CorridorStationProfile>,
    /// Real 8-level tropospheric pressure sounding (`925..250 hPa`) for each local hour (`0..23`)
    #[serde(default)]
    pub tropospheric_hourly: Vec<Vec<TroposphericLevel>>,
    pub consensus: ModelConsensus,
    #[serde(default)]
    pub daily_outlook: Vec<DailyForecastDay>,
    /// Real 7-day Sunrise & Sunset light-tracing windows (`14 windows`) scored with `70 km` horizon light gates!
    #[serde(default)]
    pub seven_day_light_windows: Vec<DayLightWindow>,
    /// Per-hour (`0..23`) 1..365 km corridor horizon-gate transmittance (`0..100%`) computed directly
    /// from the 16-station Open-Meteo batch so scrubbing ANY hour retains corridor physics!
    #[serde(default)]
    pub hourly_gate_trans_pct: Vec<f32>,
    /// Per-hour (`0..23`) eastern sunrise 70 km horizon-gate transmittance (`0..100%`) for morning scrubbing.
    #[serde(default)]
    pub hourly_sunrise_gate_trans_pct: Vec<f32>,
    /// Per-hour (`0..23`) western sunset 70 km horizon-gate transmittance (`0..100%`) for evening scrubbing.
    #[serde(default)]
    pub hourly_sunset_gate_trans_pct: Vec<f32>,
    /// Optional primary blocking cloud-wall distance (`km`) per hour (`0..23`) when corridor is blocked.
    #[serde(default)]
    pub hourly_corridor_blocker_km: Vec<Option<f32>>,
}

pub(crate) fn open_meteo_base_url() -> Result<(String, String)> {
    if let Ok(key) = std::env::var("OPEN_METEO_API_KEY") {
        let k = key.trim();
        if !k.is_empty() {
            return Ok((
                "https://customer-api.open-meteo.com/v1/forecast".to_string(),
                format!("&apikey={}", k),
            ));
        }
    }
    if cache::is_commercial_mode() {
        return Err(anyhow!(
            "PHOTOPLANNER_COMMERCIAL_MODE=1 requires OPEN_METEO_API_KEY for Open-Meteo (falling back to direct NOAA/ECMWF/MET Norway)"
        ));
    }
    Ok((
        "https://api.open-meteo.com/v1/forecast".to_string(),
        String::new(),
    ))
}

/// Computes spherical `(lat, lon)` at `dist_km` along `az_deg` clockwise from True North,
/// properly wrapping longitude across the `±180°` antimeridian and clamping polar latitudes.
pub fn destination_latlon(lat: f64, lon: f64, az_deg: f64, dist_km: f64) -> (f64, f64) {
    crate::providers::destination_spherical(lat, lon, az_deg, dist_km)
}

fn arr_f64_opt(obj: &serde_json::Value, key: &str, idx: usize) -> Option<f64> {
    obj.get(key)?
        .as_array()?
        .get(idx)?
        .as_f64()
        .filter(|v| v.is_finite())
}

fn arr_f64(obj: &serde_json::Value, key: &str, idx: usize, default: f64) -> f64 {
    arr_f64_opt(obj, key, idx).unwrap_or(default)
}

fn arr_i32(obj: &serde_json::Value, key: &str, idx: usize, default: i32) -> i32 {
    obj.get(key)
        .and_then(|v| v.as_array())
        .and_then(|a| a.get(idx))
        .and_then(|v| v.as_i64())
        .map(|v| v as i32)
        .unwrap_or(default)
}

fn build_station_profile(
    dist_km: f64,
    az_deg: f64,
    lat: f64,
    lon: f64,
    sfc_elev_m: f64,
    hourly: &serde_json::Value,
    h_idx: usize,
) -> CorridorStationProfile {
    let temp_c = arr_f64(hourly, "temperature_2m", h_idx, 10.0);
    let dew_c = arr_f64(hourly, "dewpoint_2m", h_idx, 4.0);
    let rh_pct = arr_f64(hourly, "relative_humidity_2m", h_idx, 65.0);
    let low_cf = (arr_f64(hourly, "cloud_cover_low", h_idx, 0.0) / 100.0).clamp(0.0, 1.0);
    let mid_cf = (arr_f64(hourly, "cloud_cover_mid", h_idx, 0.0) / 100.0).clamp(0.0, 1.0);
    let high_cf = (arr_f64(hourly, "cloud_cover_high", h_idx, 0.0) / 100.0).clamp(0.0, 1.0);
    let pbl_agl_m = arr_f64(hourly, "boundary_layer_height", h_idx, 1100.0).clamp(180.0, 4000.0);
    let precip_mm = arr_f64(hourly, "precipitation", h_idx, 0.0).max(0.0);
    let snowfall_cm = arr_f64(hourly, "snowfall", h_idx, 0.0).max(0.0);
    let vis_m = arr_f64(hourly, "visibility", h_idx, 24000.0).clamp(100.0, 50000.0);
    let freezing_m = arr_f64(
        hourly,
        "freezing_level_height",
        h_idx,
        (sfc_elev_m + temp_c / 0.0065).clamp(0.0, 5500.0),
    );
    let is_precip = precip_mm >= 0.15 || snowfall_cm >= 0.08;

    // Espy LCL approximation for cloud base (tightened during active rain/snow nimbostratus)
    let spread_c = (temp_c - dew_c).max(if is_precip { 0.3 } else { 0.5 });
    let lcl_asl_m = if is_precip {
        (sfc_elev_m + (110.0 * spread_c).min(680.0)).clamp(sfc_elev_m + 50.0, sfc_elev_m + 950.0)
    } else {
        (sfc_elev_m + 125.0 * spread_c).clamp(sfc_elev_m + 60.0, sfc_elev_m + 2800.0)
    };
    let pbl_top_asl_m = (sfc_elev_m + pbl_agl_m).max(lcl_asl_m + 180.0);

    // Estimate marine/valley inversion when surface elevation is low and RH is high
    let is_fog_regime = (sfc_elev_m < 900.0 && low_cf >= 0.25 && spread_c < 4.5) || vis_m < 3500.0;
    let inv_strength_k = if is_fog_regime { 4.2 } else { 0.8 };

    let mut bands = Vec::new();
    let eff_low_cf = if is_precip { low_cf.max(0.65) } else { low_cf };
    if eff_low_cf > 0.03 {
        let base = if is_fog_regime {
            (sfc_elev_m + 45.0).max(40.0)
        } else {
            lcl_asl_m
        };
        let top = if is_fog_regime {
            (base + 320.0 + eff_low_cf * 240.0).min(sfc_elev_m + 1350.0)
        } else if is_precip {
            (base + 1800.0 + precip_mm.min(6.0) * 260.0).max(sfc_elev_m + 2200.0)
        } else {
            (base + 750.0 + eff_low_cf * 450.0).min((sfc_elev_m + 2600.0).max(3400.0))
        };
        let tau = (eff_low_cf * (6.2 + precip_mm * 3.2 + snowfall_cm * 2.5)).clamp(0.18, 32.0);
        let mid_z = 0.5 * (base + top);
        let ice_frac = if mid_z > freezing_m + 400.0 || snowfall_cm >= 0.1 {
            0.45
        } else {
            0.0
        };
        bands.push(CloudLayerBand {
            label: if is_fog_regime {
                "fog".to_string()
            } else if is_precip {
                "nimbostratus".to_string()
            } else {
                "low".to_string()
            },
            base_asl_m: base,
            top_asl_m: top.max(base + 140.0),
            cloud_fraction: eff_low_cf,
            optical_depth_vertical: tau,
            aspect_ratio_h_over_d: if is_fog_regime { 0.06 } else { 0.30 },
            characteristic_cell_km: if is_fog_regime { 10.0 } else { 4.5 },
            ice_fraction: ice_frac,
        });
    }
    let eff_mid_cf = if is_precip { mid_cf.max(0.70) } else { mid_cf };
    if eff_mid_cf > 0.03 {
        let base = if is_precip {
            (lcl_asl_m + 950.0).max(2400.0)
        } else {
            (sfc_elev_m + 1850.0).max(2900.0)
        }
        .min(6800.0);
        let top = (base + 2100.0 + precip_mm.min(5.0) * 240.0)
            .min(7600.0)
            .max(base + 600.0);
        bands.push(CloudLayerBand {
            label: "mid".to_string(),
            base_asl_m: base,
            top_asl_m: top,
            cloud_fraction: eff_mid_cf,
            optical_depth_vertical: (eff_mid_cf * (3.8 + precip_mm * 1.6)).clamp(0.14, 22.0),
            aspect_ratio_h_over_d: 0.18,
            characteristic_cell_km: 7.5,
            ice_fraction: if base > freezing_m { 0.55 } else { 0.32 },
        });
    }
    if high_cf > 0.03 {
        bands.push(CloudLayerBand {
            label: "high".to_string(),
            base_asl_m: 7400.0,
            top_asl_m: 11200.0,
            cloud_fraction: high_cf,
            optical_depth_vertical: (high_cf * 1.25).clamp(0.06, 4.8),
            aspect_ratio_h_over_d: 0.08,
            characteristic_cell_km: 13.5,
            ice_fraction: 0.95,
        });
    }

    // Approximate AOD from visibility ONLY in dry non-precipitating air (RH < 82%):
    // humid coastal mist or rain causes low visibility that must NOT masquerade as wildfire smoke AOD!
    let aod_550 = if rh_pct < 82.0 && !is_precip {
        (3.912 / (vis_m / 1000.0).max(2.0) * 0.45).clamp(0.04, 0.85)
    } else {
        0.10
    };

    CorridorStationProfile {
        distance_km: dist_km,
        azimuth_deg: Some(az_deg),
        lat,
        lon,
        surface_elevation_m: sfc_elev_m,
        surface_temp_c: temp_c,
        surface_pressure_hpa: 1013.25 * (-sfc_elev_m / 8400.0).exp(),
        lapse_rate_k_km: 6.5,
        inversion_base_asl_m: if is_fog_regime { sfc_elev_m + 60.0 } else { 0.0 },
        inversion_top_asl_m: if is_fog_regime { pbl_top_asl_m.min(sfc_elev_m + 900.0) } else { 0.0 },
        inversion_strength_k: inv_strength_k,
        boundary_layer_top_asl_m: pbl_top_asl_m,
        aod_550nm: aod_550,
        angstrom_exponent: 1.25,
        aerosol_ssa: 0.94,
        aerosol_scale_height_m: 1650.0,
        ozone_du: 300.0,
        cloud_bands: bands,
    }
}

fn std_alt_for_hpa(p: u16) -> f32 {
    match p {
        925 => 760.0,
        850 => 1460.0,
        700 => 3010.0,
        600 => 4200.0,
        500 => 5570.0,
        400 => 7180.0,
        300 => 9160.0,
        250 => 10360.0,
        _ => 3000.0,
    }
}

fn parse_tropospheric_hourly(
    plevel_json: Option<&serde_json::Value>,
    target_hourly: &[HourlySurfacePoint],
    origin_sfc_elev_m: f32,
) -> Vec<Vec<TroposphericLevel>> {
    let n_hours = target_hourly.len();
    let mut out = Vec::with_capacity(n_hours);
    let p_hourly = plevel_json.and_then(|j| j.get("hourly"));

    for (h, sfc) in target_hourly.iter().enumerate() {
        let mut levels = Vec::with_capacity(TROPOSPHERIC_PRESSURE_HPA.len());
        let to_rad_sfc = (sfc.wind_dir_deg + 180.0).to_radians();
        let sfc_u = ((sfc.wind_speed_kmh / 3.6) * to_rad_sfc.sin()) as f32;
        let sfc_v = ((sfc.wind_speed_kmh / 3.6) * to_rad_sfc.cos()) as f32;

        for &p in &TROPOSPHERIC_PRESSURE_HPA {
            let default_alt = std_alt_for_hpa(p);
            // Skip subterranean pressure levels (e.g. 925/850 hPa below a 2,700 m Sierra peak!)
            if default_alt < origin_sfc_elev_m + 35.0 {
                continue;
            }
            let default_temp =
                (sfc.temp_c as f32 - 0.0063 * (default_alt - origin_sfc_elev_m).max(0.0))
                    .clamp(-62.0, 32.0);
            let default_cc = if p >= 800 {
                sfc.cloud_low_pct as f32
            } else if p >= 500 {
                sfc.cloud_mid_pct as f32
            } else {
                sfc.cloud_high_pct as f32
            };
            let shear = ((default_alt - origin_sfc_elev_m).max(300.0) / 3500.0).clamp(0.8, 3.2);

            if let Some(ph) = p_hourly {
                let k_alt = format!("geopotential_height_{}hPa", p);
                let k_tmp = format!("temperature_{}hPa", p);
                let k_rh = format!("relative_humidity_{}hPa", p);
                let k_cc = format!("cloud_cover_{}hPa", p);
                let k_ws = format!("wind_speed_{}hPa", p);
                let k_wd = format!("wind_direction_{}hPa", p);

                let alt = arr_f64_opt(ph, &k_alt, h).unwrap_or(default_alt as f64) as f32;
                if alt < origin_sfc_elev_m + 35.0 {
                    continue;
                }
                let tmp = arr_f64_opt(ph, &k_tmp, h).unwrap_or(default_temp as f64) as f32;
                let rh = arr_f64_opt(ph, &k_rh, h).unwrap_or(sfc.rh_pct) as f32;
                let cc = arr_f64_opt(ph, &k_cc, h).unwrap_or(default_cc as f64) as f32;
                let ws_ms = (arr_f64_opt(ph, &k_ws, h)
                    .unwrap_or(sfc.wind_speed_kmh * shear as f64)
                    / 3.6) as f32;
                let wd_deg = arr_f64_opt(ph, &k_wd, h).unwrap_or(sfc.wind_dir_deg);
                let to_rad = (wd_deg + 180.0).to_radians();
                levels.push(TroposphericLevel {
                    pressure_hpa: p,
                    altitude_asl_m: alt.clamp(200.0, 12800.0),
                    temp_c: tmp.clamp(-70.0, 40.0),
                    rh_pct: rh.clamp(0.0, 100.0),
                    cloud_cover_pct: cc.clamp(0.0, 100.0),
                    wind_east_ms: ws_ms * to_rad.sin() as f32,
                    wind_north_ms: ws_ms * to_rad.cos() as f32,
                });
            } else {
                levels.push(TroposphericLevel {
                    pressure_hpa: p,
                    altitude_asl_m: default_alt,
                    temp_c: default_temp,
                    rh_pct: (sfc.rh_pct as f32 * if p >= 700 { 0.95 } else { 0.7 }).clamp(10.0, 100.0),
                    cloud_cover_pct: default_cc.clamp(0.0, 100.0),
                    wind_east_ms: sfc_u * shear,
                    wind_north_ms: sfc_v * shear,
                });
            }
        }
        out.push(levels);
    }
    out
}

/// Estimates the exact sunrise and sunset azimuths (`deg` clockwise from True North) for `(lat, lon, date_str)`
/// across the full 24-hour diurnal cycle (handling high-latitude / sub-Arctic early sunrises & late sunsets!).
fn estimate_sunrise_sunset_azimuths(lat: f64, lon: f64, date_str: &str) -> (f64, f64) {
    let naive = NaiveDate::parse_from_str(date_str, "%Y-%m-%d")
        .unwrap_or_else(|_| Utc::now().date_naive());
    let approx_off_h = (lon / 15.0).round() as i64;
    let base_utc = Utc.from_utc_datetime(&naive.and_hms_opt(0, 0, 0).unwrap());

    let mut sr_az = 95.0;
    let mut best_sr_diff = f64::INFINITY;
    let mut ss_az = 265.0;
    let mut best_ss_diff = f64::INFINITY;
    for q in 0..96 {
        let h_mins = q * 15;
        let dt = base_utc + chrono::Duration::minutes(h_mins - approx_off_h * 60);
        let sp = solar_position(lat, lon, dt);
        let sp_prev = solar_position(lat, lon, dt - chrono::Duration::minutes(15));
        let sp_next = solar_position(lat, lon, dt + chrono::Duration::minutes(15));
        let slope = sp_next.apparent_elevation_deg - sp_prev.apparent_elevation_deg;
        let diff = (sp.apparent_elevation_deg - 1.5).abs();
        if slope >= 0.0 && diff < best_sr_diff {
            best_sr_diff = diff;
            sr_az = sp.azimuth_deg;
        } else if slope < 0.0 && diff < best_ss_diff {
            best_ss_diff = diff;
            ss_az = sp.azimuth_deg;
        }
    }
    (sr_az, ss_az)
}

fn parse_iso_hour_f32(iso: &str, fallback: f32) -> f32 {
    if let Some(tpart) = iso.split('T').nth(1) {
        let hh = tpart.get(0..2).and_then(|s| s.parse::<f32>().ok());
        let mm = tpart.get(3..5).and_then(|s| s.parse::<f32>().ok());
        if let (Some(h), Some(m)) = (hh, mm) {
            return (h + m / 60.0).clamp(0.0, 23.95);
        }
    }
    fallback
}

fn format_day_label(date_str: &str, day_idx: usize) -> String {
    if day_idx == 0 {
        return "Today".to_string();
    }
    if day_idx == 1 {
        return "Tomorrow".to_string();
    }
    NaiveDate::parse_from_str(date_str, "%Y-%m-%d")
        .map(|d| d.format("%a %b %-d").to_string())
        .unwrap_or_else(|_| date_str.get(5..10).unwrap_or(date_str).to_string())
}

fn parse_seven_day_light_windows(
    daily_outlook: &[DailyForecastDay],
    origin_hourly: Option<&serde_json::Value>,
    sr_gate_hourly: Option<&serde_json::Value>,
    sr_tz_delta_h: isize,
    ss_gate_hourly: Option<&serde_json::Value>,
    ss_tz_delta_h: isize,
    target_elev_m: f32,
) -> Vec<DayLightWindow> {
    let Some(oh) = origin_hourly else {
        return Vec::new();
    };
    let n_hours = oh
        .get("time")
        .and_then(|v| v.as_array())
        .map(|a| a.len())
        .unwrap_or(0);
    if n_hours < 24 {
        return Vec::new();
    }

    let sample_blended = |obj: &serde_json::Value,
                          key: &str,
                          idx0: usize,
                          idx1: usize,
                          delta_h: isize,
                          def: f64|
     -> f32 {
        let obj_len = obj
            .get("time")
            .and_then(|v| v.as_array())
            .map(|a| a.len())
            .unwrap_or(n_hours)
            .max(1);
        let s0 = ((idx0 as isize + delta_h).clamp(0, obj_len as isize - 1)) as usize;
        let s1 = ((idx1 as isize + delta_h).clamp(0, obj_len as isize - 1)) as usize;
        let a = arr_f64(obj, key, s0, def);
        let b = arr_f64(obj, key, s1, def);
        (0.68 * a + 0.32 * b) as f32
    };

    let mut out = Vec::with_capacity(daily_outlook.len() * 2);
    for (day_idx, day) in daily_outlook.iter().enumerate() {
        let base_h = day_idx * 24;
        if base_h >= n_hours {
            break;
        }
        let day_lbl = format_day_label(&day.date_str, day_idx);

        let sr_h = parse_iso_hour_f32(&day.sunrise_iso, 6.75);
        let ss_h = parse_iso_hour_f32(&day.sunset_iso, 17.25);

        for (phase, event_h, gate_opt, tz_delta) in [
            (
                LightPhase::Sunrise,
                sr_h,
                sr_gate_hourly.or(origin_hourly),
                if sr_gate_hourly.is_some() { sr_tz_delta_h } else { 0 },
            ),
            (
                LightPhase::Sunset,
                ss_h,
                ss_gate_hourly.or(origin_hourly),
                if ss_gate_hourly.is_some() { ss_tz_delta_h } else { 0 },
            ),
        ] {
            // Wide polar-safe clamps (handles Alaska/Scandinavia 02:00 sunrise & 23:30 sunset!)
            let (peak_h, win_start, win_end) = match phase {
                LightPhase::Sunrise => (
                    (event_h + 0.15).clamp(0.5, 11.75),
                    (event_h - 0.25).clamp(0.0, 11.25),
                    (event_h + 0.55).clamp(1.0, 12.25),
                ),
                LightPhase::Sunset => (
                    (event_h - 0.30).clamp(12.25, 23.5),
                    (event_h - 0.65).clamp(11.75, 23.0),
                    (event_h + 0.20).clamp(12.75, 23.95),
                ),
            };
            let h_off = (peak_h.round() as usize).min(23);
            let h_adj = match phase {
                LightPhase::Sunrise => (h_off + 1).min(23),
                LightPhase::Sunset => h_off.saturating_sub(1),
            };
            let idx0 = (base_h + h_off).min(n_hours - 1);
            let idx1 = (base_h + h_adj).min(n_hours - 1);
            let prior_idx = idx0.saturating_sub(3);

            let gh = gate_opt.unwrap_or(oh);
            let inp = LightWindowInputs {
                peak_hour_local: (peak_h * 20.0).round() / 20.0,
                window_start_h: (win_start * 20.0).round() / 20.0,
                window_end_h: (win_end * 20.0).round() / 20.0,
                local_low_pct: sample_blended(oh, "cloud_cover_low", idx0, idx1, 0, 20.0),
                local_mid_pct: sample_blended(oh, "cloud_cover_mid", idx0, idx1, 0, 20.0),
                local_high_pct: sample_blended(oh, "cloud_cover_high", idx0, idx1, 0, 20.0),
                gate_low_pct: sample_blended(gh, "cloud_cover_low", idx0, idx1, tz_delta, 20.0),
                gate_mid_pct: sample_blended(gh, "cloud_cover_mid", idx0, idx1, tz_delta, 20.0),
                gate_high_pct: sample_blended(gh, "cloud_cover_high", idx0, idx1, tz_delta, 20.0),
                gate_precip_mm: sample_blended(gh, "precipitation", idx0, idx1, tz_delta, 0.0),
                precip_prob_pct: sample_blended(oh, "precipitation_probability", idx0, idx1, 0, 0.0),
                precip_mm_hr: sample_blended(oh, "precipitation", idx0, idx1, 0, 0.0),
                snowfall_cm_hr: sample_blended(oh, "snowfall", idx0, idx1, 0, 0.0),
                prior_3h_precip_prob_pct: arr_f64(oh, "precipitation_probability", prior_idx, 0.0)
                    as f32,
                prior_3h_precip_mm: arr_f64(oh, "precipitation", prior_idx, 0.0) as f32,
                temp_c: sample_blended(oh, "temperature_2m", idx0, idx1, 0, 8.0),
                wind_kmh: sample_blended(oh, "wind_speed_10m", idx0, idx1, 0, 10.0),
                visibility_m: sample_blended(oh, "visibility", idx0, idx1, 0, 24000.0),
                aod_550: 0.0,
                target_elev_m,
                ..Default::default()
            };
            out.push(score_day_light_window(&day.date_str, &day_lbl, phase, inp));
        }
    }
    out
}

/// Fetches the 16-station corridor (`0, 1, 2, 5, 10 .. 100 .. 365 km`), 8-level tropospheric
/// isobaric soundings (`925..250 hPa`), full surface precip/snow/wind/WMO-code hourly series,
/// 7-day sunrise/sunset `70 km` horizon light-gate windows, and multi-model consensus spread in parallel.
pub fn fetch_open_meteo_corridor(
    lat: f64,
    lon: f64,
    sun_az_deg: f64,
    date_str: &str,
    target_hour_local: usize,
    cache_dir: &Path,
) -> Result<OpenMeteoCorridorBundle> {
    fetch_open_meteo_corridor_at_elev(
        lat,
        lon,
        None,
        sun_az_deg,
        date_str,
        target_hour_local,
        cache_dir,
    )
}

/// Elevation-aware Open-Meteo corridor fetcher that applies topographic `-6.5 °C/km` lapse correction
/// when `target_elev_m` differs from Open-Meteo's grid elevation by `> 80 m`, aligns cross-timezone
/// corridor stations to exact matching UTC hours, and populates both Sunrise (E) & Sunset (W) gates.
pub fn fetch_open_meteo_corridor_at_elev(
    lat: f64,
    lon: f64,
    target_elev_m: Option<f64>,
    sun_az_deg: f64,
    date_str: &str,
    target_hour_local: usize,
    cache_dir: &Path,
) -> Result<OpenMeteoCorridorBundle> {
    if cache::validate_iso_date(date_str).is_none() {
        return Err(anyhow!("Invalid ISO date_str: {}", date_str));
    }
    let elev_tag = target_elev_m.map(|e| (e / 50.0).round() as i32).unwrap_or(-999);
    let key = format!(
        "om_v7_{:.2}_{:.2}_{}_{:.0}_{}_{}",
        lat, lon, elev_tag, sun_az_deg, date_str, target_hour_local
    );
    if let Some(cached) = cache::get_json::<OpenMeteoCorridorBundle>(cache_dir, &key, 1200) {
        return Ok(cached);
    }

    let coords: Vec<(f64, f64)> = CORRIDOR_BACKOFF_KM
        .iter()
        .map(|&d| destination_latlon(lat, lon, sun_az_deg, d))
        .collect();
    let lats_csv = coords
        .iter()
        .map(|(la, _)| format!("{:.4}", la))
        .collect::<Vec<_>>()
        .join(",");
    let lons_csv = coords
        .iter()
        .map(|(_, lo)| format!("{:.4}", lo))
        .collect::<Vec<_>>()
        .join(",");

    let (base, key_q) = open_meteo_base_url()?;
    let hourly_vars = [
        "temperature_2m",
        "dewpoint_2m",
        "relative_humidity_2m",
        "cloud_cover",
        "cloud_cover_low",
        "cloud_cover_mid",
        "cloud_cover_high",
        "precipitation_probability",
        "precipitation",
        "rain",
        "snowfall",
        "snow_depth",
        "weather_code",
        "wind_speed_10m",
        "wind_gusts_10m",
        "wind_direction_10m",
        "visibility",
        "freezing_level_height",
        "cape",
        "boundary_layer_height",
    ]
    .join(",");

    let corridor_url = format!(
        "{}?latitude={}&longitude={}&hourly={}&start_date={}&end_date={}&timezone=auto{}",
        base, lats_csv, lons_csv, hourly_vars, date_str, date_str, key_q
    );
    let single_url = format!(
        "{}?latitude={:.4}&longitude={:.4}&hourly={}&start_date={}&end_date={}&timezone=auto{}",
        base, lat, lon, hourly_vars, date_str, date_str, key_q
    );

    // Parallel real 8-level tropospheric pressure sounding at origin (925..250 hPa!)
    let mut plevel_vars = Vec::with_capacity(TROPOSPHERIC_PRESSURE_HPA.len() * 6);
    for &p in &TROPOSPHERIC_PRESSURE_HPA {
        plevel_vars.push(format!("temperature_{}hPa", p));
        plevel_vars.push(format!("relative_humidity_{}hPa", p));
        plevel_vars.push(format!("cloud_cover_{}hPa", p));
        plevel_vars.push(format!("geopotential_height_{}hPa", p));
        plevel_vars.push(format!("wind_speed_{}hPa", p));
        plevel_vars.push(format!("wind_direction_{}hPa", p));
    }
    let plevel_url = format!(
        "{}?latitude={:.4}&longitude={:.4}&hourly={}&models=gfs_seamless&start_date={}&end_date={}&timezone=auto{}",
        base,
        lat,
        lon,
        plevel_vars.join(","),
        date_str,
        date_str,
        key_q
    );

    // Parallel ORTHOGONAL ensemble query (ECMWF IFS, NOAA GFS, DWD ICON, ECCC GEM) +
    // automatic regional kilometer-scale convective models (ICON-D2 2.2km Alps/EU, AROME 1.3km France/Alps, JMA MSM 5km Japan)!
    let mut spread_models = vec!["ecmwf_ifs025", "gfs_seamless", "icon_seamless", "gem_seamless"];
    if (43.0..=56.0).contains(&lat) && (-4.0..=20.0).contains(&lon) {
        spread_models.push("icon_d2");
    }
    if (41.0..=51.5).contains(&lat) && (-5.5..=11.5).contains(&lon) {
        spread_models.push("meteofrance_arome_france_hd");
    }
    if (24.0..=46.5).contains(&lat) && (122.0..=149.0).contains(&lon) {
        spread_models.push("jma_msm");
    }
    let spread_url = format!(
        "{}?latitude={:.4}&longitude={:.4}&hourly=cloud_cover,cloud_cover_low,cloud_cover_mid,cloud_cover_high,precipitation&models={}&start_date={}&end_date={}&timezone=auto{}",
        base,
        lat,
        lon,
        spread_models.join(","),
        date_str,
        date_str,
        key_q
    );

    // Parallel 7-day 3-point batched daily + 168h sunrise/sunset 70 km horizon light-gate query!
    let (sr_az, ss_az) = estimate_sunrise_sunset_azimuths(lat, lon, date_str);
    let (sr_lat, sr_lon) = destination_latlon(lat, lon, sr_az, 70.0);
    let (ss_lat, ss_lon) = destination_latlon(lat, lon, ss_az, 70.0);
    let daily_vars = "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,precipitation_sum,snowfall_sum,wind_gusts_10m_max,sunrise,sunset";
    let weekly_hourly_vars = "cloud_cover_low,cloud_cover_mid,cloud_cover_high,precipitation_probability,precipitation,snowfall,temperature_2m,wind_speed_10m,visibility";
    let daily_3pt_url = format!(
        "{}?latitude={:.4},{:.4},{:.4}&longitude={:.4},{:.4},{:.4}&daily={}&hourly={}&forecast_days=7&timezone=auto{}",
        base, lat, sr_lat, ss_lat, lon, sr_lon, ss_lon, daily_vars, weekly_hourly_vars, key_q
    );
    let daily_fallback_url = format!(
        "{}?latitude={:.4}&longitude={:.4}&daily={}&hourly={}&forecast_days=7&timezone=auto{}",
        base, lat, lon, daily_vars, weekly_hourly_vars, key_q
    );

    let agent = cache::http_client();
    let get_json_bounded = |url: &str| -> std::result::Result<serde_json::Value, (Option<u16>, String)> {
        match agent.get(url).call() {
            Ok(resp) => {
                let bytes = cache::read_bounded(resp.into_reader(), 6 * 1024 * 1024)
                    .map_err(|e| (None, cache::redact_secrets(&e.to_string())))?;
                serde_json::from_slice(&bytes)
                    .map_err(|e| (None, cache::redact_secrets(&e.to_string())))
            }
            Err(ureq::Error::Status(code, resp)) => Err((
                Some(code),
                cache::redact_secrets(&format!("HTTP {} {}", code, resp.status_text())),
            )),
            Err(e) => Err((None, cache::redact_secrets(&e.to_string()))),
        }
    };

    // Run blocking HTTP calls on scoped OS threads instead of Rayon's global CPU work-stealing pool
    let (corr_res, plevel_res, spread_res, daily_res) = std::thread::scope(|s| {
        let h_corr = s.spawn(|| {
            match get_json_bounded(&corridor_url) {
                Ok(v) => Ok(v),
                // Do NOT amplify HTTP 429 rate-limits by immediately firing a second request!
                Err((Some(429), msg)) => Err(msg),
                Err(_) => get_json_bounded(&single_url).map_err(|(_, msg)| msg),
            }
        });
        let h_pl = s.spawn(|| get_json_bounded(&plevel_url).ok());
        let h_sp = s.spawn(|| get_json_bounded(&spread_url).ok());
        let h_dy = s.spawn(|| match get_json_bounded(&daily_3pt_url) {
            Ok(v) => Some(v),
            Err((Some(429), _)) => None,
            Err(_) => get_json_bounded(&daily_fallback_url).ok(),
        });
        (
            h_corr.join().unwrap_or_else(|_| Err("thread panic".to_string())),
            h_pl.join().ok().flatten(),
            h_sp.join().ok().flatten(),
            h_dy.join().ok().flatten(),
        )
    });

    let corr_json = corr_res.map_err(|e| {
        anyhow!(
            "Open-Meteo corridor fetch failed: {}",
            cache::redact_secrets(&e)
        )
    })?;
    let items: Vec<&serde_json::Value> = if let Some(arr) = corr_json.as_array() {
        arr.iter().collect()
    } else {
        vec![&corr_json]
    };
    if items.is_empty() {
        return Err(anyhow!("Empty Open-Meteo response"));
    }

    let origin_item = items[0];
    let utc_offset_seconds = origin_item
        .get("utc_offset_seconds")
        .and_then(|v| v.as_i64())
        .unwrap_or(0) as i32;
    let origin_dem_elev_m = origin_item
        .get("elevation")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    let lapse_dt_c = if let Some(telev) = target_elev_m {
        if telev.is_finite() && (telev - origin_dem_elev_m).abs() > 80.0 {
            -0.0065 * (telev - origin_dem_elev_m).clamp(-2800.0, 2800.0)
        } else {
            0.0
        }
    } else {
        0.0
    };
    let origin_hourly = origin_item
        .get("hourly")
        .ok_or_else(|| anyhow!("Missing hourly block in Open-Meteo response"))?;
    let times = origin_hourly
        .get("time")
        .and_then(|v| v.as_array())
        .ok_or_else(|| anyhow!("Missing hourly.time in Open-Meteo response"))?;

    let n_hours = times.len();
    let h_idx = target_hour_local.min(n_hours.saturating_sub(1));

    let mut target_hourly = Vec::with_capacity(n_hours);
    for (i, time_val) in times.iter().enumerate().take(n_hours) {
        let time_iso = time_val.as_str().unwrap_or("").to_string();
        let temp_c = arr_f64(origin_hourly, "temperature_2m", i, 10.0) + lapse_dt_c;
        let dewpoint_c = (arr_f64(origin_hourly, "dewpoint_2m", i, 3.0) + lapse_dt_c * 0.85)
            .min(temp_c);
        let rh_pct = arr_f64(origin_hourly, "relative_humidity_2m", i, 55.0);
        let eff_elev = target_elev_m.unwrap_or(origin_dem_elev_m);
        let freezing_est = (eff_elev + (temp_c / 0.0065)).clamp(0.0, 5500.0);
        target_hourly.push(HourlySurfacePoint {
            time_iso,
            temp_c,
            dewpoint_c,
            rh_pct,
            cloud_total_pct: arr_f64(origin_hourly, "cloud_cover", i, 0.0),
            cloud_low_pct: arr_f64(origin_hourly, "cloud_cover_low", i, 0.0),
            cloud_mid_pct: arr_f64(origin_hourly, "cloud_cover_mid", i, 0.0),
            cloud_high_pct: arr_f64(origin_hourly, "cloud_cover_high", i, 0.0),
            precip_prob_pct: arr_f64(origin_hourly, "precipitation_probability", i, 0.0),
            precip_mm_hr: arr_f64(origin_hourly, "precipitation", i, 0.0),
            rain_mm_hr: arr_f64(origin_hourly, "rain", i, 0.0),
            snowfall_cm_hr: arr_f64(origin_hourly, "snowfall", i, 0.0),
            snow_depth_m: arr_f64(origin_hourly, "snow_depth", i, 0.0).clamp(0.0, 12.0),
            weather_code: arr_i32(origin_hourly, "weather_code", i, 0),
            wind_speed_kmh: arr_f64(origin_hourly, "wind_speed_10m", i, 8.0),
            wind_gust_kmh: arr_f64(origin_hourly, "wind_gusts_10m", i, 12.0),
            wind_dir_deg: arr_f64(origin_hourly, "wind_direction_10m", i, 270.0),
            visibility_m: arr_f64(origin_hourly, "visibility", i, 24000.0),
            freezing_level_m: arr_f64(origin_hourly, "freezing_level_height", i, freezing_est),
            cape_jkg: arr_f64(origin_hourly, "cape", i, 0.0),
            pbl_height_m: arr_f64(origin_hourly, "boundary_layer_height", i, 1200.0),
            aod_550: default_aod_550(),
            pm2_5_ugm3: 5.0,
            us_aqi: 20,
            dust_ugm3: 0.0,
        });
    }

    let origin_sfc_elev_m = target_elev_m.unwrap_or(origin_dem_elev_m) as f32;
    let tropospheric_hourly =
        parse_tropospheric_hourly(plevel_res.as_ref(), &target_hourly, origin_sfc_elev_m);

    // Align multi-point corridor stations to exact matching UTC hour when a 0..365 km ray
    // crosses a timezone boundary (e.g., Sierra/Nevada/Arizona/Mountain border).
    let station_tz_delta_h = |item: &serde_json::Value| -> isize {
        let st_off = item
            .get("utc_offset_seconds")
            .and_then(|v| v.as_i64())
            .unwrap_or(utc_offset_seconds as i64) as i32;
        ((st_off - utc_offset_seconds) / 3600) as isize
    };

    let mut corridor_stations = Vec::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        let dist_km = CORRIDOR_BACKOFF_KM.get(idx).copied().unwrap_or(0.0);
        let (st_lat, st_lon) = coords.get(idx).copied().unwrap_or((lat, lon));
        let elev = if idx == 0 {
            target_elev_m.unwrap_or(origin_dem_elev_m)
        } else {
            item.get("elevation")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0)
        };
        let tz_delta = station_tz_delta_h(item);
        let st_h_idx = ((h_idx as isize + tz_delta).clamp(0, n_hours as isize - 1)) as usize;
        if let Some(h_obj) = item.get("hourly") {
            corridor_stations.push(build_station_profile(
                dist_km,
                sun_az_deg,
                st_lat,
                st_lon,
                elev,
                h_obj,
                st_h_idx,
            ));
        }
    }

    // Compute lightweight 24-hour 1..365 km horizon-gate transmittance & blocker wall distance
    // WITH curved-Earth ray altitude awareness (`z_ray = origin_elev + d^2 / (2 * R_eff)`)
    // AND exact cross-timezone UTC alignment!
    let mut hourly_gate_trans_pct = Vec::with_capacity(n_hours);
    let mut hourly_corridor_blocker_km = Vec::with_capacity(n_hours);
    let r_eff_m = 7_323_000.0_f64;
    for hr in 0..n_hours {
        let mut weighted_tau = 0.0f64;
        let mut total_w = 0.0f64;
        let mut max_wall_tau = 0.0f64;
        let mut best_blocker: Option<(f64, f64)> = None;
        for (idx, item) in items.iter().enumerate().skip(1) {
            let Some(h_obj) = item.get("hourly") else {
                continue;
            };
            let tz_delta = station_tz_delta_h(item);
            let st_hr = ((hr as isize + tz_delta).clamp(0, n_hours as isize - 1)) as usize;
            let dist_km = CORRIDOR_BACKOFF_KM.get(idx).copied().unwrap_or(0.0);
            let d_m = dist_km * 1000.0;
            // Approximate curved-Earth grazing ray height at distance `d_m` above MSL
            let z_ray_m = origin_sfc_elev_m as f64 + (d_m * d_m) / (2.0 * r_eff_m);
            let st_elev = item.get("elevation").and_then(|v| v.as_f64()).unwrap_or(0.0);
            // Weight each cloud layer by whether the curved-Earth ray actually intersects its altitude band
            let low_top = (st_elev + 2400.0).max(2400.0);
            let mid_top = 6500.0;
            let high_top = 12_500.0;
            let low_hit = if z_ray_m <= low_top {
                1.0
            } else {
                ((low_top + 600.0 - z_ray_m) / 600.0).clamp(0.0, 1.0)
            };
            let mid_hit = if z_ray_m <= mid_top {
                1.0
            } else {
                ((mid_top + 800.0 - z_ray_m) / 800.0).clamp(0.0, 1.0)
            };
            let high_hit = if z_ray_m <= high_top { 1.0 } else { 0.0 };

            let low = (arr_f64(h_obj, "cloud_cover_low", st_hr, 0.0) / 100.0).clamp(0.0, 1.0) * low_hit;
            let mid = (arr_f64(h_obj, "cloud_cover_mid", st_hr, 0.0) / 100.0).clamp(0.0, 1.0) * mid_hit;
            let high = (arr_f64(h_obj, "cloud_cover_high", st_hr, 0.0) / 100.0).clamp(0.0, 1.0) * high_hit;
            let precip = arr_f64(h_obj, "precipitation", st_hr, 0.0).max(0.0) * mid_hit.max(low_hit);
            let tau = (low * 1.15 + mid * 0.65 + high * 0.12 + (precip * 0.65).min(1.5))
                .clamp(0.0, 2.2);
            let w = if dist_km <= 5.0 {
                0.45
            } else if dist_km <= 125.0 {
                1.0
            } else if dist_km <= 205.0 {
                0.75
            } else {
                0.45
            };
            weighted_tau += tau * w;
            total_w += w;
            if (10.0..=160.0).contains(&dist_km) && tau > max_wall_tau {
                max_wall_tau = tau;
            }
            let wall_score = low * 0.80 + mid * 0.55 + (precip * 0.40).min(0.80);
            if wall_score >= 0.55 {
                let replace = match best_blocker {
                    None => true,
                    Some((prev_score, prev_dist)) => {
                        wall_score > prev_score + 0.12
                            || ((wall_score - prev_score).abs() <= 0.12 && dist_km < prev_dist)
                    }
                };
                if replace {
                    best_blocker = Some((wall_score, dist_km));
                }
            }
        }
        let trans_pct = if total_w > 1e-3 {
            let mean_tau = weighted_tau / total_w;
            let eff_tau = mean_tau * 0.55 + max_wall_tau * 0.45;
            (100.0 * (-1.35 * eff_tau).exp()).clamp(0.0, 100.0) as f32
        } else {
            let pt = target_hourly.get(hr);
            let l = pt.map(|p| p.cloud_low_pct / 100.0).unwrap_or(0.0);
            let m = pt.map(|p| p.cloud_mid_pct / 100.0).unwrap_or(0.0);
            (100.0 * (1.0 - (l * 0.75 + m * 0.45).clamp(0.0, 0.96))) as f32
        };
        hourly_gate_trans_pct.push(trans_pct);
        hourly_corridor_blocker_km.push(if trans_pct < 55.0 {
            best_blocker.map(|(_, d)| d as f32)
        } else {
            None
        });
    }

    // Parse 4-model ORTHOGONAL ensemble spread (ECMWF IFS, NOAA GFS, DWD ICON, ECCC GEM) —
    // using true linear interpolation across 3-hourly ECMWF steps instead of snapping to `hr-1`!
    let mut model_names = Vec::new();
    let mut cloud_total_pcts = Vec::new();
    let mut cloud_low_pcts = Vec::new();
    let mut cloud_mid_pcts = Vec::new();
    let mut cloud_high_pcts = Vec::new();
    let mut precip_mm_vals = Vec::new();
    let n_hours = target_hourly.len().max(24);
    let mut hourly_ensembles: Vec<HourlyModelEnsemble> =
        (0..n_hours).map(|_| HourlyModelEnsemble::default()).collect();

    if let Some(sp) = spread_res {
        if let Some(h_sp) = sp.get("hourly") {
            let interp_opt = |key: &str, hr: usize| -> Option<f64> {
                if let Some(v) = arr_f64_opt(h_sp, key, hr) {
                    return Some(v);
                }
                let mut prev: Option<(usize, f64)> = None;
                for d in 1usize..=3 {
                    if let Some(i) = hr.checked_sub(d) {
                        if let Some(v) = arr_f64_opt(h_sp, key, i) {
                            prev = Some((d, v));
                            break;
                        }
                    }
                }
                let mut next: Option<(usize, f64)> = None;
                for d in 1usize..=3 {
                    if let Some(v) = arr_f64_opt(h_sp, key, hr + d) {
                        next = Some((d, v));
                        break;
                    }
                }
                match (prev, next) {
                    (Some((dp, vp)), Some((dn, vn))) => {
                        let span = (dp + dn) as f64;
                        Some((vp * dn as f64 + vn * dp as f64) / span)
                    }
                    (Some((dp, vp)), None) if dp <= 2 => Some(vp),
                    (None, Some((dn, vn))) if dn <= 2 => Some(vn),
                    _ => None,
                }
            };

            for (suffix, label) in [
                ("ecmwf_ifs025", "ECMWF IFS"),
                ("gfs_seamless", "NOAA GFS"),
                ("icon_seamless", "DWD ICON"),
                ("gem_seamless", "ECCC GEM"),
                ("icon_d2", "DWD ICON-D2 2.2km"),
                ("meteofrance_arome_france_hd", "Météo-France AROME 1.3km"),
                ("jma_msm", "JMA MSM 5km"),
            ] {
                let ck = format!("cloud_cover_{}", suffix);
                let lk = format!("cloud_cover_low_{}", suffix);
                let mk = format!("cloud_cover_mid_{}", suffix);
                let hk = format!("cloud_cover_high_{}", suffix);
                let pk = format!("precipitation_{}", suffix);
                if let Some(c_sel) = interp_opt(&ck, h_idx) {
                    model_names.push(label.to_string());
                    let l_sel = interp_opt(&lk, h_idx).unwrap_or(c_sel * 0.45);
                    let m_sel = interp_opt(&mk, h_idx).unwrap_or(c_sel * 0.45);
                    let h_sel = interp_opt(&hk, h_idx).unwrap_or(c_sel * 0.45);
                    let p_sel = interp_opt(&pk, h_idx).unwrap_or(0.0);
                    cloud_total_pcts.push(c_sel);
                    cloud_low_pcts.push(l_sel);
                    cloud_mid_pcts.push(m_sel);
                    cloud_high_pcts.push(h_sel);
                    precip_mm_vals.push(p_sel);

                    for (hr, he) in hourly_ensembles.iter_mut().enumerate() {
                        if let Some(ch) = interp_opt(&ck, hr) {
                            he.cloud_total_pcts.push(ch);
                            he.cloud_low_pcts.push(interp_opt(&lk, hr).unwrap_or(ch * 0.45));
                            he.cloud_mid_pcts.push(interp_opt(&mk, hr).unwrap_or(ch * 0.45));
                            he.cloud_high_pcts.push(interp_opt(&hk, hr).unwrap_or(ch * 0.45));
                            he.precip_mm_vals.push(interp_opt(&pk, hr).unwrap_or(0.0));
                        }
                    }
                }
            }
        }
    }
    if cloud_total_pcts.is_empty() {
        let pt0 = target_hourly.get(h_idx);
        let c0 = pt0.map(|p| p.cloud_total_pct).unwrap_or(0.0);
        let l0 = pt0.map(|p| p.cloud_low_pct).unwrap_or(0.0);
        let m0 = pt0.map(|p| p.cloud_mid_pct).unwrap_or(0.0);
        let h0 = pt0.map(|p| p.cloud_high_pct).unwrap_or(0.0);
        let p0 = pt0.map(|p| p.precip_mm_hr).unwrap_or(0.0);
        model_names.push("Open-Meteo".to_string());
        cloud_total_pcts.push(c0);
        cloud_low_pcts.push(l0);
        cloud_mid_pcts.push(m0);
        cloud_high_pcts.push(h0);
        precip_mm_vals.push(p0);
        for (hr, he) in hourly_ensembles.iter_mut().enumerate() {
            if let Some(pt) = target_hourly.get(hr) {
                he.cloud_total_pcts.push(pt.cloud_total_pct);
                he.cloud_low_pcts.push(pt.cloud_low_pct);
                he.cloud_mid_pcts.push(pt.cloud_mid_pct);
                he.cloud_high_pcts.push(pt.cloud_high_pct);
                he.precip_mm_vals.push(pt.precip_mm_hr);
            }
        }
    }
    let min_c = cloud_total_pcts
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let max_c = cloud_total_pcts
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let spread_cloud_pct = (max_c - min_c).max(0.0);

    let mut daily_outlook = Vec::new();
    let mut seven_day_light_windows = Vec::new();
    let mut hourly_sunrise_gate_trans_pct = Vec::new();
    let mut hourly_sunset_gate_trans_pct = Vec::new();
    if let Some(dj) = daily_res {
        let d_items: Vec<&serde_json::Value> = if let Some(arr) = dj.as_array() {
            arr.iter().collect()
        } else {
            vec![&dj]
        };
        if let Some(d0) = d_items.first() {
            let d0_off = d0
                .get("utc_offset_seconds")
                .and_then(|v| v.as_i64())
                .unwrap_or(utc_offset_seconds as i64) as i32;
            let sr_tz_delta_h = d_items
                .get(1)
                .and_then(|v| v.get("utc_offset_seconds"))
                .and_then(|v| v.as_i64())
                .map(|off| ((off as i32 - d0_off) / 3600) as isize)
                .unwrap_or(0);
            let ss_tz_delta_h = d_items
                .get(2)
                .and_then(|v| v.get("utc_offset_seconds"))
                .and_then(|v| v.as_i64())
                .map(|off| ((off as i32 - d0_off) / 3600) as isize)
                .unwrap_or(0);

            if let Some(d_obj) = d0.get("daily") {
                if let Some(d_times) = d_obj.get("time").and_then(|v| v.as_array()) {
                    for (i, d_val) in d_times.iter().enumerate() {
                        let d_str = d_val.as_str().unwrap_or("").to_string();
                        let sunrise_iso = d_obj
                            .get("sunrise")
                            .and_then(|v| v.as_array())
                            .and_then(|a| a.get(i))
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        let sunset_iso = d_obj
                            .get("sunset")
                            .and_then(|v| v.as_array())
                            .and_then(|a| a.get(i))
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        daily_outlook.push(DailyForecastDay {
                            date_str: d_str,
                            weather_code: arr_i32(d_obj, "weather_code", i, 0),
                            temp_max_c: arr_f64(d_obj, "temperature_2m_max", i, 12.0),
                            temp_min_c: arr_f64(d_obj, "temperature_2m_min", i, 2.0),
                            precip_prob_max_pct: arr_f64(
                                d_obj,
                                "precipitation_probability_max",
                                i,
                                0.0,
                            ),
                            precip_sum_mm: arr_f64(d_obj, "precipitation_sum", i, 0.0),
                            snowfall_sum_cm: arr_f64(d_obj, "snowfall_sum", i, 0.0),
                            wind_gust_max_kmh: arr_f64(d_obj, "wind_gusts_10m_max", i, 15.0),
                            sunrise_iso,
                            sunset_iso,
                        });
                    }
                }
            }
            let sr_h_obj = d_items.get(1).and_then(|v| v.get("hourly"));
            let ss_h_obj = d_items.get(2).and_then(|v| v.get("hourly"));
            seven_day_light_windows = parse_seven_day_light_windows(
                &daily_outlook,
                d0.get("hourly"),
                sr_h_obj,
                sr_tz_delta_h,
                ss_h_obj,
                ss_tz_delta_h,
                origin_sfc_elev_m,
            );

            // Populate 24h directional sunrise (E) & sunset (W) 70 km gate transmittance for `date_str`
            // so scrubbing from morning to evening evaluates the TRUE solar-direction horizon!
            let extract_dir_gate =
                |h_opt: Option<&serde_json::Value>, tz_delta: isize| -> Vec<f32> {
                    let Some(gh) = h_opt else {
                        return Vec::new();
                    };
                    let Some(gtimes) = gh.get("time").and_then(|v| v.as_array()) else {
                        return Vec::new();
                    };
                    let Some(base_idx) = gtimes
                        .iter()
                        .position(|t| t.as_str().map(|s| s.starts_with(date_str)).unwrap_or(false))
                    else {
                        return Vec::new();
                    };
                    let gl = gtimes.len();
                    (0..n_hours)
                        .map(|hr| {
                            let idx = (((base_idx + hr) as isize + tz_delta)
                                .clamp(0, gl as isize - 1)) as usize;
                            let lo = (arr_f64(gh, "cloud_cover_low", idx, 0.0) / 100.0).clamp(0.0, 1.0);
                            let mi = (arr_f64(gh, "cloud_cover_mid", idx, 0.0) / 100.0).clamp(0.0, 1.0);
                            let hi = (arr_f64(gh, "cloud_cover_high", idx, 0.0) / 100.0).clamp(0.0, 1.0);
                            let pr = arr_f64(gh, "precipitation", idx, 0.0).max(0.0);
                            let tau = (lo * 1.15 + mi * 0.65 + hi * 0.12 + (pr * 0.65).min(1.5))
                                .clamp(0.0, 2.2);
                            (100.0 * (-1.35 * tau).exp()).clamp(0.0, 100.0) as f32
                        })
                        .collect()
                };
            hourly_sunrise_gate_trans_pct = extract_dir_gate(sr_h_obj, sr_tz_delta_h);
            hourly_sunset_gate_trans_pct = extract_dir_gate(ss_h_obj, ss_tz_delta_h);
        }
    }

    let bundle = OpenMeteoCorridorBundle {
        date_str: date_str.to_string(),
        origin_lat: lat,
        origin_lon: lon,
        sun_azimuth_deg: sun_az_deg,
        utc_offset_seconds,
        target_hourly,
        corridor_stations,
        tropospheric_hourly,
        consensus: ModelConsensus {
            model_names,
            cloud_total_pcts,
            cloud_low_pcts,
            cloud_mid_pcts,
            cloud_high_pcts,
            precip_mm_vals,
            spread_cloud_pct,
            hourly_ensembles,
        },
        daily_outlook,
        seven_day_light_windows,
        hourly_gate_trans_pct,
        hourly_sunrise_gate_trans_pct,
        hourly_sunset_gate_trans_pct,
        hourly_corridor_blocker_km,
    };
    cache::put_json(cache_dir, &key, &bundle);
    Ok(bundle)
}
