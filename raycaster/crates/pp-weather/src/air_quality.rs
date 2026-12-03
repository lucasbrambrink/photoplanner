//! Live Open-Meteo Air Quality, Wildfire Smoke & Aerosol Optical Depth (`air_quality.rs`).
//!
//! Fetches hourly 550 nm Aerosol Optical Depth (`aerosol_optical_depth`), surface `pm2_5`,
//! mineral `dust`, and `us_aqi` from `https://air-quality-api.open-meteo.com/v1/air-quality`
//! (free, zero API key) to accurately model BOTH light-smoke crimson sunset boosts and
//! heavy-smoke mountain visibility washouts.

use crate::cache;
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::time::Duration;

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct HourlyAirQuality {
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

    /// Photographic Burn-Index score delta (`+` for light crimson-boosting aerosols, `-` for peak-washing smoke).
    pub fn burn_score_delta(self, aod_550: f32, pm2_5_ugm3: f32) -> i16 {
        match self {
            Self::Clean => 0,
            Self::LightCrimsonBoost => {
                let t = ((aod_550 - 0.20) / 0.28)
                    .max((pm2_5_ugm3 - 10.0) / 24.0)
                    .clamp(0.0, 1.0);
                (3.0 + t * 5.0).round() as i16
            }
            Self::ModerateHaze => {
                let t = ((aod_550 - 0.50) / 0.25)
                    .max((pm2_5_ugm3 - 34.0) / 22.0)
                    .clamp(0.0, 1.0);
                -((7.0 + t * 9.0).round() as i16)
            }
            Self::HeavySmoke => {
                let t = ((aod_550 - 0.75) / 0.75)
                    .max((pm2_5_ugm3 - 55.0) / 80.0)
                    .clamp(0.0, 1.0);
                -((18.0 + t * 20.0).round() as i16)
            }
        }
    }

    /// Clarity percentage (`0..100%`) for the "Why This Score?" 3-factor diagnostic bar.
    pub fn clarity_pct(aod_550: f32, pm2_5_ugm3: f32, visibility_m: f64) -> u8 {
        let aod_clear = (1.0 - ((aod_550 - 0.06) / 0.90).clamp(0.0, 1.0)) * 100.0;
        let pm_clear = (1.0 - ((pm2_5_ugm3 - 4.0) / 90.0).clamp(0.0, 1.0)) * 100.0;
        let vis_clear = ((visibility_m / 24_000.0).clamp(0.05, 1.0) * 100.0) as f32;
        (aod_clear * 0.45 + pm_clear * 0.25 + vis_clear * 0.30)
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
            Self::HeavySmoke => Some(format!(
                "Heavy Smoke · PM2.5 {:.0} · AQI {}",
                pm2_5_ugm3, us_aqi
            )),
        }
    }
}

fn arr_f32(obj: &serde_json::Value, key: &str, idx: usize, def: f32) -> f32 {
    obj.get(key)
        .and_then(|v| v.as_array())
        .and_then(|a| a.get(idx))
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(def)
}

pub fn parse_air_quality_json(json: &serde_json::Value) -> Option<AirQualityBundle> {
    let hourly = json.get("hourly")?;
    let times = hourly.get("time")?.as_array()?;
    let n = times.len();
    if n == 0 {
        return None;
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let aod = arr_f32(hourly, "aerosol_optical_depth", i, 0.09).clamp(0.02, 2.5);
        let pm25 = arr_f32(hourly, "pm2_5", i, 5.0).clamp(0.0, 600.0);
        let dust = arr_f32(hourly, "dust", i, 0.0).clamp(0.0, 600.0);
        let aqi = arr_f32(hourly, "us_aqi", i, 20.0).clamp(0.0, 500.0).round() as u16;
        out.push(HourlyAirQuality {
            aod_550: aod,
            pm2_5_ugm3: pm25,
            dust_ugm3: dust,
            us_aqi: aqi,
        });
    }
    Some(AirQualityBundle { hourly: out })
}

/// Fetches 24-hour Open-Meteo Air Quality (`aerosol_optical_depth`, `pm2_5`, `dust`, `us_aqi`)
/// for `(lat, lon, date_str)` with a 30-min disk cache and strict 4s timeout.
pub fn fetch_air_quality(
    lat: f64,
    lon: f64,
    date_str: &str,
    cache_dir: &Path,
) -> Option<AirQualityBundle> {
    let key = format!("aq_v1_{:.2}_{:.2}_{}", lat, lon, date_str);
    if let Some(cached) = cache::get_json::<AirQualityBundle>(cache_dir, &key, 1800) {
        return Some(cached);
    }

    let url = format!(
        "https://air-quality-api.open-meteo.com/v1/air-quality?latitude={:.4}&longitude={:.4}&hourly=aerosol_optical_depth,pm2_5,dust,us_aqi&start_date={}&end_date={}&timezone=auto",
        lat, lon, date_str, date_str
    );

    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(3))
        .timeout_read(Duration::from_secs(4))
        .build();

    let json = agent
        .get(&url)
        .call()
        .ok()?
        .into_json::<serde_json::Value>()
        .ok()?;
    let bundle = parse_air_quality_json(&json)?;
    cache::put_json(cache_dir, &key, &bundle);
    Some(bundle)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_smoke_regime_crimson_boost_vs_heavy_smoke_washout() {
        assert_eq!(SmokeRegime::classify(0.08, 4.5), SmokeRegime::Clean);
        assert_eq!(SmokeRegime::Clean.burn_score_delta(0.08, 4.5), 0);

        let crimson = SmokeRegime::classify(0.36, 22.0);
        assert_eq!(crimson, SmokeRegime::LightCrimsonBoost);
        let boost = crimson.burn_score_delta(0.36, 22.0);
        assert!(boost >= 4 && boost <= 9, "expected crimson boost +4..+9, got {boost}");

        let heavy = SmokeRegime::classify(1.10, 88.0);
        assert_eq!(heavy, SmokeRegime::HeavySmoke);
        let pen = heavy.burn_score_delta(1.10, 88.0);
        assert!(pen <= -20, "expected strong heavy smoke penalty, got {pen}");
        assert!(heavy.short_badge(1.10, 88.0, 168).unwrap().contains("Heavy Smoke"));
    }
}
