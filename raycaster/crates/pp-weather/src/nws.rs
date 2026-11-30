//! NOAA National Weather Service (`api.weather.gov`) client for authoritative US plain-English
//! forecasts, PoP, rain/snow phrasing, and active weather alerts (Winter Storm, Wind, Flood, etc.).

use crate::cache;
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::time::Duration;

const NWS_USER_AGENT: &str = "PhotoPlannerDesktop/5.0 (outdoor-light-planner; github.com/lucasbrambrink/photoplanner)";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NwsAlert {
    pub event: String,
    pub severity: String,
    pub headline: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NwsPeriod {
    pub name: String,
    #[serde(default)]
    pub start_time_iso: String,
    pub is_daytime: bool,
    pub temperature_f: f64,
    pub wind_speed: String,
    pub wind_direction: String,
    pub precip_prob_pct: Option<f64>,
    pub short_forecast: String,
    pub detailed_forecast: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NwsHourlyPeriod {
    /// Local ISO-8601 timestamp from NWS, e.g. `"2026-11-30T16:00:00-08:00"`
    pub start_time_iso: String,
    pub is_daytime: bool,
    pub temperature_f: f64,
    pub precip_prob_pct: Option<f64>,
    pub wind_speed_mph: f64,
    pub wind_direction: String,
    pub short_forecast: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NwsForecastSummary {
    pub office: String,
    pub periods: Vec<NwsPeriod>,
    #[serde(default)]
    pub hourly_periods: Vec<NwsHourlyPeriod>,
    pub alerts: Vec<NwsAlert>,
}

fn parse_nws_wind_mph(s: &str) -> f64 {
    let nums: Vec<f64> = s
        .split(|c: char| !c.is_ascii_digit() && c != '.')
        .filter(|tok| !tok.is_empty())
        .filter_map(|tok| tok.parse::<f64>().ok())
        .collect();
    if nums.is_empty() {
        0.0
    } else {
        nums.iter().sum::<f64>() / nums.len() as f64
    }
}

fn http_agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(4))
        .timeout_read(Duration::from_secs(6))
        .build()
}

/// Fetches authoritative NOAA NWS forecast periods, hourly forecasts (`forecastHourly`),
/// and active hazardous weather alerts for US coordinates.
/// Returns `None` gracefully outside the US or on transient network failure.
pub fn fetch_nws_summary(lat: f64, lon: f64, cache_dir: &Path) -> Option<NwsForecastSummary> {
    // Only query NWS inside US bounding box (CONUS + AK + HI)
    if !(18.0..=72.0).contains(&lat) || !(-170.0..=-65.0).contains(&lon) {
        return None;
    }

    let key = format!("nws_v2_{:.2}_{:.2}", lat, lon);
    if let Some(cached) = cache::get_json::<NwsForecastSummary>(cache_dir, &key, 1800) {
        return Some(cached);
    }

    let agent = http_agent();
    let points_url = format!("https://api.weather.gov/points/{:.4},{:.4}", lat, lon);
    let points_json: serde_json::Value = agent
        .get(&points_url)
        .set("User-Agent", NWS_USER_AGENT)
        .set("Accept", "application/geo+json")
        .call()
        .ok()?
        .into_json()
        .ok()?;

    let props = points_json.get("properties")?;
    let forecast_url = props.get("forecast")?.as_str()?.to_string();
    let hourly_url = props
        .get("forecastHourly")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());
    let office = props
        .get("cwa")
        .and_then(|v| v.as_str())
        .unwrap_or("NWS")
        .to_string();

    // Fetch 12-hour forecast, hourly forecast, and active alerts concurrently
    let alerts_url = format!(
        "https://api.weather.gov/alerts/active?point={:.4},{:.4}",
        lat, lon
    );
    let ((fc_res, hr_res), al_res) = rayon::join(
        || {
            rayon::join(
                || {
                    agent
                        .get(&forecast_url)
                        .set("User-Agent", NWS_USER_AGENT)
                        .set("Accept", "application/geo+json")
                        .call()
                        .ok()
                        .and_then(|r| r.into_json::<serde_json::Value>().ok())
                },
                || {
                    hourly_url.as_ref().and_then(|u| {
                        agent
                            .get(u)
                            .set("User-Agent", NWS_USER_AGENT)
                            .set("Accept", "application/geo+json")
                            .call()
                            .ok()
                            .and_then(|r| r.into_json::<serde_json::Value>().ok())
                    })
                },
            )
        },
        || {
            agent
                .get(&alerts_url)
                .set("User-Agent", NWS_USER_AGENT)
                .set("Accept", "application/geo+json")
                .call()
                .ok()
                .and_then(|r| r.into_json::<serde_json::Value>().ok())
        },
    );

    let mut periods = Vec::new();
    if let Some(fc) = fc_res {
        if let Some(arr) = fc
            .get("properties")
            .and_then(|p| p.get("periods"))
            .and_then(|v| v.as_array())
        {
            for item in arr.iter().take(10) {
                let name = item
                    .get("name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let start_time_iso = item
                    .get("startTime")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let is_daytime = item
                    .get("isDaytime")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true);
                let temperature_f = item
                    .get("temperature")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(50.0);
                let wind_speed = item
                    .get("windSpeed")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let wind_direction = item
                    .get("windDirection")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let precip_prob_pct = item
                    .get("probabilityOfPrecipitation")
                    .and_then(|p| p.get("value"))
                    .and_then(|v| v.as_f64());
                let short_forecast = item
                    .get("shortForecast")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let detailed_forecast = item
                    .get("detailedForecast")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                periods.push(NwsPeriod {
                    name,
                    start_time_iso,
                    is_daytime,
                    temperature_f,
                    wind_speed,
                    wind_direction,
                    precip_prob_pct,
                    short_forecast,
                    detailed_forecast,
                });
            }
        }
    }

    let mut hourly_periods = Vec::new();
    if let Some(hr) = hr_res {
        if let Some(arr) = hr
            .get("properties")
            .and_then(|p| p.get("periods"))
            .and_then(|v| v.as_array())
        {
            for item in arr.iter().take(96) {
                let start_time_iso = item
                    .get("startTime")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                if start_time_iso.len() < 13 {
                    continue;
                }
                let is_daytime = item
                    .get("isDaytime")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true);
                let temperature_f = item
                    .get("temperature")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(50.0);
                let precip_prob_pct = item
                    .get("probabilityOfPrecipitation")
                    .and_then(|p| p.get("value"))
                    .and_then(|v| v.as_f64());
                let wind_str = item.get("windSpeed").and_then(|v| v.as_str()).unwrap_or("");
                let wind_direction = item
                    .get("windDirection")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let short_forecast = item
                    .get("shortForecast")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                hourly_periods.push(NwsHourlyPeriod {
                    start_time_iso,
                    is_daytime,
                    temperature_f,
                    precip_prob_pct,
                    wind_speed_mph: parse_nws_wind_mph(wind_str),
                    wind_direction,
                    short_forecast,
                });
            }
        }
    }

    let mut alerts = Vec::new();
    if let Some(al) = al_res {
        if let Some(feats) = al.get("features").and_then(|v| v.as_array()) {
            for feat in feats.iter().take(4) {
                if let Some(p) = feat.get("properties") {
                    let event = p
                        .get("event")
                        .and_then(|v| v.as_str())
                        .unwrap_or("Weather Advisory")
                        .to_string();
                    let severity = p
                        .get("severity")
                        .and_then(|v| v.as_str())
                        .unwrap_or("Moderate")
                        .to_string();
                    let headline = p
                        .get("headline")
                        .and_then(|v| v.as_str())
                        .unwrap_or(&event)
                        .to_string();
                    alerts.push(NwsAlert {
                        event,
                        severity,
                        headline,
                    });
                }
            }
        }
    }

    if periods.is_empty() && hourly_periods.is_empty() && alerts.is_empty() {
        return None;
    }

    let summary = NwsForecastSummary {
        office,
        periods,
        hourly_periods,
        alerts,
    };
    cache::put_json(cache_dir, &key, &summary);
    Some(summary)
}
