//! Commercial-Safe Air Quality, Wildfire Smoke & Aerosol Optical Depth (`air_quality.rs`).
//!
//! Sources (in commercial priority order):
//! 1. **Open-Meteo Commercial Air Quality API** (`customer-air-quality-api.open-meteo.com`, CC-BY-4.0)
//!    when `OPEN_METEO_API_KEY` is configured (or free endpoint in non-commercial dev mode).
//! 2. **NOAA GEFS-Aerosols** (`noaa-gefs-pds` `chem/` GOCART 550 nm AOD, US Public Domain) —
//!    automatic zero-API-key commercial fallback when `PHOTOPLANNER_COMMERCIAL_MODE=1` and no
//!    `OPEN_METEO_API_KEY` is set.
//!
//! Uses a **smooth continuous** crimson-boost / smoke-washout curve (zero cliff at AOD=0.52),
//! distinguishes coarse mineral dust from fine wildfire smoke, preserves hourly timestamps for
//! exact alignment, and refuses to fabricate clean defaults past CAMS's 5-day horizon.

use crate::cache;
use crate::providers::fetch_gefs_aerosol_aod;
use chrono::{TimeZone, Utc};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HourlyAirQuality {
    /// Local ISO-8601 timestamp (e.g. `"2026-12-03T17:00"`) for exact timestamp alignment.
    #[serde(default)]
    pub time_iso: String,
    /// Column 550 nm Aerosol Optical Depth (`0.04` crystal alpine -> `0.35` light smoke -> `1.2+` thick smoke)
    pub aod_550: f32,
    /// Surface fine particulate matter (`µg/m³`)
    pub pm2_5_ugm3: f32,
    /// Mineral dust concentration (`µg/m³`)
    pub dust_ugm3: f32,
    /// US EPA Air Quality Index (`0..500`)
    pub us_aqi: u16,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AirQualityBundle {
    pub hourly: Vec<HourlyAirQuality>,
    #[serde(default)]
    pub source: String,
}

impl AirQualityBundle {
    /// Finds the matching `HourlyAirQuality` by ISO hour prefix (e.g. `"2026-12-03T17"`)
    /// with fallback to `hour_idx` only when timestamps are absent.
    pub fn for_time_or_index(&self, iso_hour_prefix: Option<&str>, hour_idx: usize) -> Option<&HourlyAirQuality> {
        if let Some(prefix) = iso_hour_prefix {
            if prefix.len() >= 13 {
                if let Some(found) = self
                    .hourly
                    .iter()
                    .find(|h| h.time_iso.len() >= 13 && &h.time_iso[..13] == &prefix[..13])
                {
                    return Some(found);
                }
            }
        }
        self.hourly.get(hour_idx)
    }
}

/// Physical photographic smoke / aerosol optical depth regime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SmokeRegime {
    /// Crystal clean alpine / coastal air (`AOD < 0.22`, `PM2.5 < 12 µg/m³`).
    Clean,
    /// Light wildfire smoke / elevated aerosols (`AOD 0.22..0.52` or `PM2.5 12..35`) — enhances crimson sunsets!
    LightCrimsonBoost,
    /// Moderate haze (`AOD 0.52..0.75` or `PM2.5 35..55`) — softens distant ridge contrast.
    ModerateHaze,
    /// Thick wildfire smoke (`AOD >= 0.75` or `PM2.5 >= 55`) — washes out peaks and degrades air quality.
    HeavySmoke,
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl SmokeRegime {
    pub fn classify(aod_550: f32, pm2_5_ugm3: f32) -> Self {
        if aod_550 >= 0.75 || pm2_5_ugm3 >= 55.0 {
            Self::HeavySmoke
        } else if aod_550 >= 0.52 || pm2_5_ugm3 >= 35.0 {
            Self::ModerateHaze
        } else if aod_550 >= 0.22 || pm2_5_ugm3 >= 12.0 {
            Self::LightCrimsonBoost
        } else {
            Self::Clean
        }
    }

    /// Smooth, continuous photographic Burn-Index score delta (`+` for light fine-mode aerosols,
    /// `-` for peak-washing smoke) — eliminates the previous 16-point discontinuity cliff at AOD=0.52.
    pub fn burn_score_delta(self, aod_550: f32, pm2_5_ugm3: f32) -> i16 {
        Self::burn_score_delta_with_dust(aod_550, pm2_5_ugm3, 0.0)
    }

    /// Dust-aware continuous burn delta: coarse desert dust (`dust_ugm3 > 35`) scatters broadband
    /// grey-tan light rather than deep fine-mode Rayleigh/Mie crimson, dampening the crimson boost.
    pub fn burn_score_delta_with_dust(aod_550: f32, pm2_5_ugm3: f32, dust_ugm3: f32) -> i16 {
        // Effective optical loading combining column AOD and surface PM2.5 smoothly
        let eff_aod = aod_550.max(pm2_5_ugm3 / 72.0).clamp(0.0, 2.5);
        // Smooth bell for light crimson boost peaking around AOD ~0.34, tapering smoothly to 0 by 0.54
        let rise = smoothstep(0.16, 0.32, eff_aod);
        let fall = 1.0 - smoothstep(0.38, 0.56, eff_aod);
        let dust_damp = 1.0 - 0.65 * smoothstep(25.0, 95.0, dust_ugm3);
        let boost = 7.5 * rise * fall * dust_damp;

        // Smooth washout penalty starting gently at AOD 0.48, accelerating through moderate/heavy smoke
        let mod_pen = 16.0 * smoothstep(0.48, 0.78, eff_aod);
        let heavy_pen = 22.0 * smoothstep(0.75, 1.45, eff_aod);
        let pm_pen = 8.0 * smoothstep(50.0, 120.0, pm2_5_ugm3);

        (boost - mod_pen - heavy_pen - pm_pen).round() as i16
    }

    /// Clarity percentage (`0..100%`) for the "Why This Score?" 3-factor diagnostic bar.
    /// Scales horizontal visibility up to 60 km (realistic Western alpine air) rather than capping at 24 km.
    pub fn clarity_pct(aod_550: f32, pm2_5_ugm3: f32, visibility_m: f64) -> u8 {
        let aod_clear = (1.0 - ((aod_550 - 0.05) / 0.95).clamp(0.0, 1.0)) * 100.0;
        let pm_clear = (1.0 - ((pm2_5_ugm3 - 4.0) / 90.0).clamp(0.0, 1.0)) * 100.0;
        let vis_clear = ((visibility_m / 60_000.0).clamp(0.05, 1.0).powf(0.65) * 100.0) as f32;
        (aod_clear * 0.50 + pm_clear * 0.25 + vis_clear * 0.25)
            .clamp(5.0, 100.0)
            .round() as u8
    }

    pub fn short_badge(self, aod_550: f32, pm2_5_ugm3: f32, us_aqi: u16) -> Option<String> {
        match self {
            Self::Clean => None,
            Self::LightCrimsonBoost => Some(format!(
                "Crimson Haze · AOD {:.2} · PM2.5 {:.0}",
                aod_550, pm2_5_ugm3
            )),
            Self::ModerateHaze => Some(format!(
                "Moderate Haze · AOD {:.2} · AQI {}",
                aod_550, us_aqi
            )),
            Self::HeavySmoke => {
                // Distinguish aloft smoke plume (high column AOD, clean surface air) from surface smoke
                if aod_550 >= 0.75 && pm2_5_ugm3 < 20.0 {
                    Some(format!("Aloft Smoke Plume · AOD {:.2}", aod_550))
                } else {
                    Some(format!(
                        "Heavy Smoke · PM2.5 {:.0} · AQI {}",
                        pm2_5_ugm3, us_aqi
                    ))
                }
            }
        }
    }
}

fn arr_f32_opt(obj: &serde_json::Value, key: &str, idx: usize) -> Option<f32> {
    obj.get(key)?
        .as_array()?
        .get(idx)?
        .as_f64()
        .filter(|v| v.is_finite())
        .map(|v| v as f32)
}

pub fn parse_air_quality_json(json: &serde_json::Value) -> Option<AirQualityBundle> {
    let hourly = json.get("hourly")?;
    let times = hourly.get("time")?.as_array()?;
    let n = times.len();
    if n == 0 {
        return None;
    }
    let mut out = Vec::with_capacity(n);
    let mut valid_count = 0usize;
    let mut last_valid: Option<(f32, f32, f32, u16)> = None;
    for i in 0..n {
        let time_iso = times[i].as_str().unwrap_or("").to_string();
        let aod_opt = arr_f32_opt(hourly, "aerosol_optical_depth", i);
        let pm_opt = arr_f32_opt(hourly, "pm2_5", i);
        let dust_opt = arr_f32_opt(hourly, "dust", i);
        let aqi_opt = arr_f32_opt(hourly, "us_aqi", i);
        if aod_opt.is_some() || pm_opt.is_some() {
            valid_count += 1;
            let aod = aod_opt
                .or_else(|| last_valid.map(|v| v.0))
                .unwrap_or(0.09)
                .clamp(0.02, 2.5);
            let pm25 = pm_opt
                .or_else(|| last_valid.map(|v| v.1))
                .unwrap_or(5.0)
                .clamp(0.0, 600.0);
            let dust = dust_opt
                .or_else(|| last_valid.map(|v| v.2))
                .unwrap_or(0.0)
                .clamp(0.0, 600.0);
            let aqi = aqi_opt
                .map(|v| v.clamp(0.0, 500.0).round() as u16)
                .or_else(|| last_valid.map(|v| v.3))
                .unwrap_or(20);
            last_valid = Some((aod, pm25, dust, aqi));
            out.push(HourlyAirQuality {
                time_iso,
                aod_550: aod,
                pm2_5_ugm3: pm25,
                dust_ugm3: dust,
                us_aqi: aqi,
            });
        } else if let Some((aod, pm25, dust, aqi)) = last_valid {
            // Carry forward last valid CAMS observation across trailing partial-null hours
            // instead of resetting a smoke event to fake clean AOD=0.09!
            out.push(HourlyAirQuality {
                time_iso,
                aod_550: aod,
                pm2_5_ugm3: pm25,
                dust_ugm3: dust,
                us_aqi: aqi,
            });
        }
    }
    // Reject all-null arrays (beyond CAMS's ~5-day forecast horizon) instead of caching fake clean air!
    if valid_count == 0 {
        return None;
    }
    Some(AirQualityBundle {
        hourly: out,
        source: "Copernicus CAMS / Open-Meteo".to_string(),
    })
}

fn air_quality_endpoint() -> Option<(String, String)> {
    let api_key = std::env::var("OPEN_METEO_API_KEY").ok().unwrap_or_default();
    let trimmed = api_key.trim();
    if !trimmed.is_empty() {
        return Some((
            "https://customer-air-quality-api.open-meteo.com/v1/air-quality".to_string(),
            format!("&apikey={}", trimmed),
        ));
    }
    if cache::is_commercial_mode() {
        // Strict commercial compliance: never hit free CC-BY-NC Open-Meteo endpoint without a paid key.
        return None;
    }
    Some((
        "https://air-quality-api.open-meteo.com/v1/air-quality".to_string(),
        String::new(),
    ))
}

/// Fetches 24-hour Air Quality (`aerosol_optical_depth`, `pm2_5`, `dust`, `us_aqi`) for
/// `(lat, lon, date_str)` with commercial-license routing and automatic NOAA GEFS-Aerosols fallback.
pub fn fetch_air_quality(
    lat: f64,
    lon: f64,
    date_str: &str,
    cache_dir: &Path,
) -> Option<AirQualityBundle> {
    fetch_air_quality_for_target_utc(lat, lon, date_str, None, None, cache_dir)
}

/// Target-UTC and solar-corridor aware Air Quality fetcher so NOAA GEFS-Aerosols fallback queries
/// the actual golden-hour UTC timestamp (not hardcoded 18Z!) and samples corridor smoke AOD
/// without fabricating fake surface `PM2.5` that would hide aloft smoke plume badges.
pub fn fetch_air_quality_for_target_utc(
    lat: f64,
    lon: f64,
    date_str: &str,
    target_utc: Option<chrono::DateTime<Utc>>,
    sun_az_deg: Option<f64>,
    cache_dir: &Path,
) -> Option<AirQualityBundle> {
    let date = cache::validate_iso_date(date_str)?;
    let utc_tag = target_utc
        .map(|t| t.format("%Y%m%d%H").to_string())
        .unwrap_or_else(|| date_str.to_string());
    let key = format!("aq_v3_{:.2}_{:.2}_{}", lat, lon, utc_tag);
    if let Some(cached) = cache::get_json::<AirQualityBundle>(cache_dir, &key, 1800) {
        return Some(cached);
    }

    if let Some((base_url, key_qs)) = air_quality_endpoint() {
        let url = format!(
            "{}?latitude={:.4}&longitude={:.4}&hourly=aerosol_optical_depth,pm2_5,dust,us_aqi&start_date={}&end_date={}&timezone=auto{}",
            base_url, lat, lon, date_str, date_str, key_qs
        );
        if let Ok(resp) = cache::http_client().get(&url).call() {
            if let Ok(bytes) = cache::read_bounded(resp.into_reader(), 512 * 1024) {
                if let Ok(json) = serde_json::from_slice::<serde_json::Value>(&bytes) {
                    if let Some(bundle) = parse_air_quality_json(&json) {
                        cache::put_json(cache_dir, &key, &bundle);
                        return Some(bundle);
                    }
                }
            }
        }
    }

    // Commercial-safe public-domain fallback: NOAA GEFS-Aerosols (GOCART Total Aerosol 550 nm AOD)
    // Query target UTC directly (falling back to approximate local solar noon UTC from longitude, not hardcoded 18Z!).
    let query_utc = target_utc.unwrap_or_else(|| {
        let approx_noon_utc_h = (12.0 - lon / 15.0).rem_euclid(24.0).round() as u32 % 24;
        Utc.from_utc_datetime(
            &date
                .and_hms_opt(approx_noon_utc_h, 0, 0)
                .unwrap_or_else(|| date.and_hms_opt(12, 0, 0).unwrap()),
        )
    });
    let aod_opt = if let Some(az) = sun_az_deg {
        crate::providers::fetch_gefs_aerosol_corridor_aod(lat, lon, az, query_utc, cache_dir)
            .map(|(local, corr)| local.max(corr * 0.90))
    } else {
        fetch_gefs_aerosol_aod(lat, lon, query_utc, cache_dir)
    };
    if let Some(aod) = aod_opt {
        let clamped_aod = aod.clamp(0.02, 2.5);
        // Do NOT fabricate high surface PM2.5 (`aod * 22`) from column-integrated AOD —
        // aloft wildfire plumes have high column AOD with clean surface air, and fabricating
        // PM2.5 breaks `Aloft Smoke Plume` classification and double-penalizes `burn_score_delta`!
        let hourly = (0..24)
            .map(|h| HourlyAirQuality {
                time_iso: format!("{}T{:02}:00", date_str, h),
                aod_550: clamped_aod,
                pm2_5_ugm3: 0.0,
                dust_ugm3: 0.0,
                us_aqi: 0,
            })
            .collect();
        let bundle = AirQualityBundle {
            hourly,
            source: "NOAA GEFS-Aerosols GOCART (Public Domain)".to_string(),
        };
        cache::put_json(cache_dir, &key, &bundle);
        return Some(bundle);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_smoke_regime_crimson_boost_vs_heavy_smoke_washout() {
        assert_eq!(SmokeRegime::classify(0.08, 4.5), SmokeRegime::Clean);
        assert_eq!(SmokeRegime::Clean.burn_score_delta(0.08, 4.5), 0);

        let crimson = SmokeRegime::classify(0.34, 18.0);
        assert_eq!(crimson, SmokeRegime::LightCrimsonBoost);
        let boost = crimson.burn_score_delta(0.34, 18.0);
        assert!(boost >= 4 && boost <= 9, "expected crimson boost +4..+9, got {boost}");

        // Smoothness check across the old 0.520 cliff (previously jumped +8 -> -8 = 16 pts!)
        let d_before = SmokeRegime::burn_score_delta_with_dust(0.519, 15.0, 0.0);
        let d_after = SmokeRegime::burn_score_delta_with_dust(0.521, 15.0, 0.0);
        assert!(
            (d_before - d_after).abs() <= 2,
            "burn_score_delta must be continuous across AOD=0.520 (got {} vs {})",
            d_before,
            d_after
        );

        let heavy = SmokeRegime::classify(1.10, 88.0);
        assert_eq!(heavy, SmokeRegime::HeavySmoke);
        let pen = heavy.burn_score_delta(1.10, 88.0);
        assert!(pen <= -20, "expected strong heavy smoke penalty, got {pen}");
        assert!(heavy.short_badge(1.10, 88.0, 168).unwrap().contains("Heavy Smoke"));

        // Aloft smoke plume badge shouldn't contradict clean surface PM2.5
        let aloft_badge = SmokeRegime::HeavySmoke.short_badge(0.95, 6.0, 22).unwrap();
        assert!(aloft_badge.contains("Aloft Smoke Plume"), "got: {aloft_badge}");
    }

    #[test]
    fn test_all_null_past_cams_horizon_returns_none() {
        let j = serde_json::json!({
            "hourly": {
                "time": ["2026-12-15T00:00", "2026-12-15T01:00"],
                "aerosol_optical_depth": [null, null],
                "pm2_5": [null, null],
                "dust": [null, null],
                "us_aqi": [null, null]
            }
        });
        assert!(parse_air_quality_json(&j).is_none());
    }
}
