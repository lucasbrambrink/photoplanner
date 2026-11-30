//! Fast pure-Rust Open-Meteo multi-station (13-gate backoff) & multi-model forecast fetcher.
//!
//! Fetches full surface precipitation/snow/wind/freezing-level/WMO-code + multi-layer cloud
//! profiles across 13 backoff distances (`0..365 km`) in a single batched HTTP request (~250ms).

use crate::cache;
use anyhow::{anyhow, Result};
use pp_raycast::{CloudLayerBand, CorridorStationProfile};
use pp_terrain::{meters_per_deg_lon, METERS_PER_DEG_LAT};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::time::Duration;

/// 13-station nonlinear backoff spacing along the solar azimuth (`0..365 km`).
pub const CORRIDOR_BACKOFF_KM: [f64; 13] = [
    0.0, 10.0, 22.0, 38.0, 58.0, 82.0, 110.0, 142.0, 178.0, 218.0, 262.0, 310.0, 365.0,
];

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
    pub weather_code: i32,
    pub wind_speed_kmh: f64,
    pub wind_gust_kmh: f64,
    pub wind_dir_deg: f64,
    pub visibility_m: f64,
    pub freezing_level_m: f64,
    pub cape_jkg: f64,
    pub pbl_height_m: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConsensus {
    pub model_names: Vec<String>,
    /// Cloud cover (%) at target hour across available NWP models (HRRR, IFS, GFS)
    pub cloud_total_pcts: Vec<f64>,
    pub precip_mm_vals: Vec<f64>,
    pub spread_cloud_pct: f64,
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
    /// 13 corridor stations evaluated at `selected_hour_idx`
    pub corridor_stations: Vec<CorridorStationProfile>,
    pub consensus: ModelConsensus,
    #[serde(default)]
    pub daily_outlook: Vec<DailyForecastDay>,
}

fn http_agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(5))
        .timeout_read(Duration::from_secs(10))
        .build()
}

fn open_meteo_base_url() -> (String, String) {
    if let Ok(key) = std::env::var("OPEN_METEO_API_KEY") {
        let k = key.trim();
        if !k.is_empty() {
            return (
                "https://customer-api.open-meteo.com/v1/forecast".to_string(),
                format!("&apikey={}", k),
            );
        }
    }
    (
        "https://api.open-meteo.com/v1/forecast".to_string(),
        String::new(),
    )
}

/// Computes `(lat, lon)` at `dist_km` along `az_deg` clockwise from True North.
pub fn destination_latlon(lat: f64, lon: f64, az_deg: f64, dist_km: f64) -> (f64, f64) {
    let az = az_deg.to_radians();
    let d_m = dist_km * 1000.0;
    let dlat = (d_m * az.cos()) / METERS_PER_DEG_LAT;
    let mid_lat = (lat + 0.5 * dlat).clamp(-85.0, 85.0);
    let dlon = (d_m * az.sin()) / meters_per_deg_lon(mid_lat).max(100.0);
    (lat + dlat, lon + dlon)
}

fn arr_f64(obj: &serde_json::Value, key: &str, idx: usize, default: f64) -> f64 {
    obj.get(key)
        .and_then(|v| v.as_array())
        .and_then(|a| a.get(idx))
        .and_then(|v| v.as_f64())
        .unwrap_or(default)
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
    let low_cf = (arr_f64(hourly, "cloud_cover_low", h_idx, 0.0) / 100.0).clamp(0.0, 1.0);
    let mid_cf = (arr_f64(hourly, "cloud_cover_mid", h_idx, 0.0) / 100.0).clamp(0.0, 1.0);
    let high_cf = (arr_f64(hourly, "cloud_cover_high", h_idx, 0.0) / 100.0).clamp(0.0, 1.0);
    let pbl_agl_m = arr_f64(hourly, "boundary_layer_height", h_idx, 1100.0).clamp(180.0, 4000.0);
    let precip_mm = arr_f64(hourly, "precipitation", h_idx, 0.0).max(0.0);
    let vis_m = arr_f64(hourly, "visibility", h_idx, 24000.0).clamp(100.0, 50000.0);

    // Espy LCL approximation for cloud base
    let spread_c = (temp_c - dew_c).max(0.4);
    let lcl_asl_m = (sfc_elev_m + 125.0 * spread_c).clamp(sfc_elev_m + 60.0, sfc_elev_m + 2800.0);
    let pbl_top_asl_m = (sfc_elev_m + pbl_agl_m).max(lcl_asl_m + 180.0);

    // Estimate marine/valley inversion when surface elevation is low and RH is high
    let is_fog_regime = (sfc_elev_m < 900.0 && low_cf >= 0.25 && spread_c < 4.5) || vis_m < 3500.0;
    let inv_strength_k = if is_fog_regime { 4.2 } else { 0.8 };

    let mut bands = Vec::new();
    if low_cf > 0.03 {
        let base = if is_fog_regime {
            (sfc_elev_m + 45.0).max(40.0)
        } else {
            lcl_asl_m
        };
        let top = if is_fog_regime {
            (base + 320.0 + low_cf * 240.0).min(sfc_elev_m + 1350.0)
        } else {
            (base + 650.0 + precip_mm.min(6.0) * 140.0).min(3000.0)
        };
        let tau = (low_cf * (5.5 + precip_mm * 2.8)).clamp(0.15, 28.0);
        bands.push(CloudLayerBand {
            label: if is_fog_regime {
                "fog".to_string()
            } else {
                "low".to_string()
            },
            base_asl_m: base,
            top_asl_m: top.max(base + 120.0),
            cloud_fraction: low_cf,
            optical_depth_vertical: tau,
            aspect_ratio_h_over_d: if is_fog_regime { 0.06 } else { 0.30 },
            characteristic_cell_km: if is_fog_regime { 10.0 } else { 4.0 },
            ice_fraction: 0.0,
        });
    }
    if mid_cf > 0.03 {
        let base = (sfc_elev_m + 2200.0).max(2800.0);
        let top = (base + 1800.0 + precip_mm.min(5.0) * 200.0).min(6400.0);
        bands.push(CloudLayerBand {
            label: "mid".to_string(),
            base_asl_m: base,
            top_asl_m: top,
            cloud_fraction: mid_cf,
            optical_depth_vertical: (mid_cf * (3.2 + precip_mm * 1.4)).clamp(0.12, 18.0),
            aspect_ratio_h_over_d: 0.18,
            characteristic_cell_km: 7.5,
            ice_fraction: 0.35,
        });
    }
    if high_cf > 0.03 {
        bands.push(CloudLayerBand {
            label: "high".to_string(),
            base_asl_m: 7400.0,
            top_asl_m: 11200.0,
            cloud_fraction: high_cf,
            optical_depth_vertical: (high_cf * 1.15).clamp(0.06, 4.5),
            aspect_ratio_h_over_d: 0.08,
            characteristic_cell_km: 13.5,
            ice_fraction: 0.95,
        });
    }

    // Approximate AOD from visibility
    let aod_550 = (3.912 / (vis_m / 1000.0).max(1.5) * 0.45).clamp(0.04, 0.85);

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
        aerosol_scale_height_m: 1650.0,
        ozone_du: 300.0,
        cloud_bands: bands,
    }
}

/// Fetches the 13-station corridor + full surface precip/snow/wind/WMO-code hourly series
/// and multi-model consensus spread in parallel (~250–450 ms live, <2 ms cached).
pub fn fetch_open_meteo_corridor(
    lat: f64,
    lon: f64,
    sun_az_deg: f64,
    date_str: &str,
    target_hour_local: usize,
    cache_dir: &Path,
) -> Result<OpenMeteoCorridorBundle> {
    let key = format!(
        "om_v2_{:.2}_{:.2}_{:.0}_{}_{}",
        lat, lon, sun_az_deg, date_str, target_hour_local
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

    let (base, key_q) = open_meteo_base_url();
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

    // Parallel multi-model spread query at target point (best_match vs ecmwf_ifs025 vs gfs_seamless)
    let spread_url = format!(
        "{}?latitude={:.4}&longitude={:.4}&hourly=cloud_cover,precipitation&models=best_match,ecmwf_ifs025,gfs_seamless&start_date={}&end_date={}&timezone=auto{}",
        base, lat, lon, date_str, date_str, key_q
    );

    // Parallel 7-day daily forecast outlook
    let daily_url = format!(
        "{}?latitude={:.4}&longitude={:.4}&daily=weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,precipitation_sum,snowfall_sum,wind_gusts_10m_max,sunrise,sunset&forecast_days=7&timezone=auto{}",
        base, lat, lon, key_q
    );

    let agent = http_agent();
    let (corr_res, (spread_res, daily_res)) = rayon::join(
        || {
            agent
                .get(&corridor_url)
                .call()
                .map_err(|e| e.to_string())
                .and_then(|r| r.into_json::<serde_json::Value>().map_err(|e| e.to_string()))
                .or_else(|_| {
                    // Fallback to lightweight single-point query if 13-coord batch hits 429 or times out
                    agent
                        .get(&single_url)
                        .call()
                        .map_err(|e| e.to_string())
                        .and_then(|r| r.into_json::<serde_json::Value>().map_err(|e| e.to_string()))
                })
        },
        || {
            rayon::join(
                || agent.get(&spread_url).call().ok().and_then(|r| r.into_json::<serde_json::Value>().ok()),
                || agent.get(&daily_url).call().ok().and_then(|r| r.into_json::<serde_json::Value>().ok()),
            )
        },
    );

    let corr_json = corr_res.map_err(|e| anyhow!("Open-Meteo corridor fetch failed: {}", e))?;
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
        let temp_c = arr_f64(origin_hourly, "temperature_2m", i, 10.0);
        let dewpoint_c = arr_f64(origin_hourly, "dewpoint_2m", i, 3.0);
        let rh_pct = arr_f64(origin_hourly, "relative_humidity_2m", i, 55.0);
        let freezing_est = (origin_item.get("elevation").and_then(|v| v.as_f64()).unwrap_or(1000.0)
            + (temp_c / 0.0065))
            .clamp(0.0, 5500.0);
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
            weather_code: arr_i32(origin_hourly, "weather_code", i, 0),
            wind_speed_kmh: arr_f64(origin_hourly, "wind_speed_10m", i, 8.0),
            wind_gust_kmh: arr_f64(origin_hourly, "wind_gusts_10m", i, 12.0),
            wind_dir_deg: arr_f64(origin_hourly, "wind_direction_10m", i, 270.0),
            visibility_m: arr_f64(origin_hourly, "visibility", i, 24000.0),
            freezing_level_m: arr_f64(origin_hourly, "freezing_level_height", i, freezing_est),
            cape_jkg: arr_f64(origin_hourly, "cape", i, 0.0),
            pbl_height_m: arr_f64(origin_hourly, "boundary_layer_height", i, 1200.0),
        });
    }

    let mut corridor_stations = Vec::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        let dist_km = CORRIDOR_BACKOFF_KM.get(idx).copied().unwrap_or(0.0);
        let (st_lat, st_lon) = coords.get(idx).copied().unwrap_or((lat, lon));
        let elev = item
            .get("elevation")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        if let Some(h_obj) = item.get("hourly") {
            corridor_stations.push(build_station_profile(
                dist_km,
                sun_az_deg,
                st_lat,
                st_lon,
                elev,
                h_obj,
                h_idx,
            ));
        }
    }

    // Parse multi-model consensus spread
    let mut model_names = Vec::new();
    let mut cloud_total_pcts = Vec::new();
    let mut precip_mm_vals = Vec::new();
    if let Some(sp) = spread_res {
        if let Some(h_sp) = sp.get("hourly") {
            for (suffix, label) in [
                ("best_match", "HRRR/Best"),
                ("ecmwf_ifs025", "ECMWF IFS"),
                ("gfs_seamless", "NOAA GFS"),
            ] {
                let ck = format!("cloud_cover_{}", suffix);
                let pk = format!("precipitation_{}", suffix);
                if h_sp.get(&ck).is_some() {
                    model_names.push(label.to_string());
                    cloud_total_pcts.push(arr_f64(h_sp, &ck, h_idx, 0.0));
                    precip_mm_vals.push(arr_f64(h_sp, &pk, h_idx, 0.0));
                }
            }
        }
    }
    if cloud_total_pcts.is_empty() {
        let c0 = target_hourly.get(h_idx).map(|p| p.cloud_total_pct).unwrap_or(0.0);
        let p0 = target_hourly.get(h_idx).map(|p| p.precip_mm_hr).unwrap_or(0.0);
        model_names.push("Open-Meteo".to_string());
        cloud_total_pcts.push(c0);
        precip_mm_vals.push(p0);
    }
    let min_c = cloud_total_pcts.iter().copied().fold(f64::INFINITY, f64::min);
    let max_c = cloud_total_pcts.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let spread_cloud_pct = (max_c - min_c).max(0.0);

    let mut daily_outlook = Vec::new();
    if let Some(dj) = daily_res {
        if let Some(d_obj) = dj.get("daily") {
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
                        precip_prob_max_pct: arr_f64(d_obj, "precipitation_probability_max", i, 0.0),
                        precip_sum_mm: arr_f64(d_obj, "precipitation_sum", i, 0.0),
                        snowfall_sum_cm: arr_f64(d_obj, "snowfall_sum", i, 0.0),
                        wind_gust_max_kmh: arr_f64(d_obj, "wind_gusts_10m_max", i, 15.0),
                        sunrise_iso,
                        sunset_iso,
                    });
                }
            }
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
        consensus: ModelConsensus {
            model_names,
            cloud_total_pcts,
            precip_mm_vals,
            spread_cloud_pct,
        },
        daily_outlook,
    };
    cache::put_json(cache_dir, &key, &bundle);
    Ok(bundle)
}
