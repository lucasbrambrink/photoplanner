//! NOAA National Weather Service (`api.weather.gov`) client for authoritative US plain-English
//! forecasts, numeric NDFD `forecastGridData`, hourly forecasts (`forecastHourly`), and active
//! hazardous weather alerts (Winter Storm, Wind, Flood, etc.).
//!
//! US Federal Public Domain — 100% free and commercial-safe with an identified `User-Agent`.

use crate::cache;
use chrono::{DateTime, Duration as ChronoDuration, Utc};
use serde::{Deserialize, Serialize};
use std::path::Path;

const NWS_USER_AGENT: &str = "PhotoPlanner/5.2 (+https://lightfinder.app; weather@lightfinder.app)";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NwsAlert {
    pub event: String,
    pub severity: String,
    pub headline: String,
    #[serde(default)]
    pub onset_iso: String,
    #[serde(default)]
    pub expires_iso: String,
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
    #[serde(default)]
    pub wind_gust_mph: Option<f64>,
    pub wind_direction: String,
    pub short_forecast: String,
}

/// Numeric NDFD hourly forecast grid values from `properties.forecastGridData` — eliminates
/// brittle English substring guessing for sky cover, QPF, snowfall, and gusts!
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NwsGridHour {
    /// UTC ISO hour key (`"YYYY-MM-DDTHH"`)
    pub valid_utc_hour: String,
    pub sky_cover_pct: Option<f32>,
    pub pop_pct: Option<f32>,
    pub qpf_mm_hr: Option<f32>,
    pub snow_cm_hr: Option<f32>,
    pub wind_gust_kmh: Option<f32>,
    pub visibility_m: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NwsForecastSummary {
    pub office: String,
    pub periods: Vec<NwsPeriod>,
    #[serde(default)]
    pub hourly_periods: Vec<NwsHourlyPeriod>,
    #[serde(default)]
    pub grid_hourly: Vec<NwsGridHour>,
    pub alerts: Vec<NwsAlert>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedNwsPointMeta {
    office: String,
    forecast_url: String,
    hourly_url: Option<String>,
    grid_data_url: Option<String>,
}

/// Validates that NWS JSON-supplied follow-up URLs remain strictly on `https://api.weather.gov/`.
fn is_trusted_nws_url(url: &str) -> bool {
    url.starts_with("https://api.weather.gov/")
}

/// Accurate US territory check covering CONUS, Alaska (incl. Aleutians), Hawaii, Puerto Rico/USVI,
/// and Guam while skipping Canada and Mexico to avoid doomed 404 `/points` calls.
pub fn is_us_nws_territory(lat: f64, lon: f64) -> bool {
    let conus = (24.4..=49.4).contains(&lat) && (-125.0..=-66.8).contains(&lon);
    let alaska = (51.2..=71.5).contains(&lat) && ((-179.9..=-129.9).contains(&lon) || (172.0..=179.9).contains(&lon));
    let hawaii = (18.8..=22.4).contains(&lat) && (-160.5..=-154.7).contains(&lon);
    let pr_usvi = (17.6..=18.6).contains(&lat) && (-67.4..=-64.5).contains(&lon);
    let guam = (13.2..=15.3).contains(&lat) && (144.5..=146.0).contains(&lon);
    conus || alaska || hawaii || pr_usvi || guam
}

/// Parses NWS wind speed strings cleanly into `(sustained_mph, optional_gust_mph)`:
/// e.g. `"15 mph"` -> `(15, None)`, `"10 to 20 mph"` -> `(15, None)`,
/// `"15 mph with gusts to 35 mph"` -> `(15, Some(35))`.
pub fn parse_nws_wind_mph_and_gust(s: &str) -> (f64, Option<f64>) {
    let lower = s.to_ascii_lowercase();
    let (sust_part, gust_part) = if let Some((a, b)) = lower.split_once("gust") {
        (a, Some(b))
    } else {
        (lower.as_str(), None)
    };
    let extract_nums = |part: &str| -> Vec<f64> {
        part.split(|c: char| !c.is_ascii_digit() && c != '.')
            .filter(|tok| !tok.is_empty())
            .filter_map(|tok| tok.parse::<f64>().ok())
            .collect()
    };
    let s_nums = extract_nums(sust_part);
    let sustained = if s_nums.is_empty() {
        0.0
    } else {
        s_nums.iter().sum::<f64>() / s_nums.len() as f64
    };
    let gust = gust_part.and_then(|gp| extract_nums(gp).into_iter().next());
    (sustained, gust)
}

fn temp_to_f(val: f64, unit: Option<&str>) -> f64 {
    match unit.unwrap_or("F").trim().to_ascii_uppercase().as_str() {
        "C" => val * 9.0 / 5.0 + 32.0,
        _ => val,
    }
}

fn severity_rank(sev: &str) -> u8 {
    match sev.to_ascii_lowercase().as_str() {
        "extreme" => 4,
        "severe" => 3,
        "moderate" => 2,
        "minor" => 1,
        _ => 0,
    }
}

/// Parses an ISO-8601 duration suffix like `PT1H`, `PT6H`, `P1D`, `P3D` into hours (`1..=168`).
fn parse_iso_duration_hours(dur: &str) -> i64 {
    let mut hours = 0i64;
    let s = dur.trim_start_matches('P');
    let (date_part, time_part) = s.split_once('T').unwrap_or((s, ""));
    if let Some(d_idx) = date_part.find('D') {
        if let Ok(days) = date_part[..d_idx].parse::<i64>() {
            hours += days * 24;
        }
    }
    if let Some(h_idx) = time_part.find('H') {
        if let Ok(h) = time_part[..h_idx].parse::<i64>() {
            hours += h;
        }
    }
    hours.clamp(1, 168)
}

/// Maps NWS WMO `uom` strings to our canonical output units:
/// - `target = "mm"`: returns multiplier to millimeters
/// - `target = "cm"`: returns multiplier to centimeters
/// - `target = "kmh"`: returns multiplier to km/h
/// - `target = "m"`: returns multiplier to meters
fn nws_uom_scale(uom: Option<&str>, target: &str, default_scale: f32) -> f32 {
    let Some(u) = uom else {
        return default_scale;
    };
    let lower = u.to_ascii_lowercase();
    match target {
        "mm" => {
            if lower.ends_with(":mm") || lower.contains("millimet") {
                1.0
            } else if lower.ends_with(":cm") {
                10.0
            } else if lower.ends_with(":m") {
                1000.0
            } else if lower.contains("in") {
                25.4
            } else {
                default_scale
            }
        }
        "cm" => {
            if lower.ends_with(":mm") || lower.contains("millimet") {
                0.1
            } else if lower.ends_with(":cm") {
                1.0
            } else if lower.ends_with(":m") {
                100.0
            } else if lower.contains("in") {
                2.54
            } else {
                default_scale
            }
        }
        "kmh" => {
            if lower.contains("km_h") || lower.contains("km/h") {
                1.0
            } else if lower.contains("m_s") || lower.contains("m/s") {
                3.6
            } else if lower.contains("kt") || lower.contains("kn") {
                1.852
            } else if lower.contains("mi_h") || lower.contains("mph") {
                1.60934
            } else {
                default_scale
            }
        }
        "m" => {
            if lower.ends_with(":km") {
                1000.0
            } else if lower.ends_with(":m") {
                1.0
            } else if lower.contains("mi") {
                1609.34
            } else {
                default_scale
            }
        }
        _ => default_scale,
    }
}

/// Expands a numeric NWS `forecastGridData` layer (`properties.<field>.values[]`) into an hourly
/// UTC map `"YYYY-MM-DDTHH" -> value`, honoring the field's `uom` unit descriptor.
fn expand_grid_series(
    props: &serde_json::Value,
    field: &str,
    divide_by_duration: bool,
    target_unit: &str,
    default_scale: f32,
) -> std::collections::HashMap<String, f32> {
    let mut out = std::collections::HashMap::new();
    let Some(layer) = props.get(field) else {
        return out;
    };
    let uom = layer.get("uom").and_then(|u| u.as_str());
    let scale = nws_uom_scale(uom, target_unit, default_scale);
    let Some(values) = layer.get("values").and_then(|v| v.as_array()) else {
        return out;
    };
    for item in values {
        let Some(vt) = item.get("validTime").and_then(|v| v.as_str()) else {
            continue;
        };
        let Some(raw_val) = item.get("value").and_then(|v| v.as_f64()) else {
            continue;
        };
        let (ts_str, dur_str) = vt.split_once('/').unwrap_or((vt, "PT1H"));
        let Ok(dt) = DateTime::parse_from_rfc3339(ts_str) else {
            continue;
        };
        let start_utc = dt.with_timezone(&Utc);
        let dur_h = parse_iso_duration_hours(dur_str);
        let val = if divide_by_duration {
            (raw_val as f32 / dur_h as f32) * scale
        } else {
            (raw_val as f32) * scale
        };
        for h in 0..dur_h {
            let t = start_utc + ChronoDuration::hours(h);
            out.insert(t.format("%Y-%m-%dT%H").to_string(), val);
        }
    }
    out
}

pub fn parse_grid_data_hourly(json: &serde_json::Value) -> Vec<NwsGridHour> {
    let Some(props) = json.get("properties") else {
        return Vec::new();
    };
    let sky = expand_grid_series(props, "skyCover", false, "pct", 1.0);
    let pop = expand_grid_series(props, "probabilityOfPrecipitation", false, "pct", 1.0);
    let qpf = expand_grid_series(props, "quantitativePrecipitation", true, "mm", 1.0);
    let snow = expand_grid_series(props, "snowfallAmount", true, "cm", 0.1);
    let gust = expand_grid_series(props, "windGust", false, "kmh", 1.0);
    let vis = expand_grid_series(props, "visibility", false, "m", 1.0);

    let mut keys: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for k in sky.keys().chain(pop.keys()).chain(qpf.keys()).chain(snow.keys()) {
        keys.insert(k.clone());
    }
    keys.into_iter()
        .take(168)
        .map(|k| NwsGridHour {
            sky_cover_pct: sky.get(&k).copied().map(|v| v.clamp(0.0, 100.0)),
            pop_pct: pop.get(&k).copied().map(|v| v.clamp(0.0, 100.0)),
            qpf_mm_hr: qpf.get(&k).copied().map(|v| v.max(0.0)),
            snow_cm_hr: snow.get(&k).copied().map(|v| v.max(0.0)),
            wind_gust_kmh: gust.get(&k).copied().map(|v| v.max(0.0)),
            visibility_m: vis.get(&k).copied().map(|v| v.clamp(50.0, 50_000.0)),
            valid_utc_hour: k,
        })
        .collect()
}

/// Lightweight public-domain NWS active alerts fetch for regional spot hunting (`hunt.rs`).
pub fn fetch_nws_active_alerts(lat: f64, lon: f64, cache_dir: &Path) -> Vec<NwsAlert> {
    if !is_us_nws_territory(lat, lon) {
        return Vec::new();
    }
    let key = format!("nws_alerts_v1_{:.2}_{:.2}", lat, lon);
    if let Some(cached) = cache::get_json::<Vec<NwsAlert>>(cache_dir, &key, 900) {
        return cached;
    }
    let alerts_url = format!(
        "https://api.weather.gov/alerts/active?point={:.4},{:.4}",
        lat, lon
    );
    let Some(al) = fetch_nws_json_with_retry(&alerts_url) else {
        return Vec::new();
    };
    let mut alerts = Vec::new();
    if let Some(feats) = al.get("features").and_then(|v| v.as_array()) {
        for feat in feats {
            let Some(p) = feat.get("properties") else {
                continue;
            };
            let status = p.get("status").and_then(|v| v.as_str()).unwrap_or("Actual");
            if !status.eq_ignore_ascii_case("Actual") {
                continue;
            }
            alerts.push(NwsAlert {
                event: p
                    .get("event")
                    .and_then(|v| v.as_str())
                    .unwrap_or("Weather Advisory")
                    .to_string(),
                severity: p
                    .get("severity")
                    .and_then(|v| v.as_str())
                    .unwrap_or("Moderate")
                    .to_string(),
                headline: p
                    .get("headline")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                onset_iso: p
                    .get("onset")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                expires_iso: p
                    .get("expires")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
            });
        }
    }
    alerts.sort_by(|a, b| severity_rank(&b.severity).cmp(&severity_rank(&a.severity)));
    alerts.truncate(4);
    cache::put_json(cache_dir, &key, &alerts);
    alerts
}

fn fetch_nws_json_with_retry(url: &str) -> Option<serde_json::Value> {
    if !is_trusted_nws_url(url) {
        return None;
    }
    let agent = cache::http_client();
    for attempt in 0..2 {
        match agent
            .get(url)
            .set("User-Agent", NWS_USER_AGENT)
            .set("Accept", "application/geo+json")
            .call()
        {
            Ok(resp) => {
                let bytes = cache::read_bounded(resp.into_reader(), 4 * 1024 * 1024).ok()?;
                return serde_json::from_slice::<serde_json::Value>(&bytes).ok();
            }
            Err(ureq::Error::Status(code, _)) if (code == 500 || code == 503) && attempt == 0 => {
                std::thread::sleep(std::time::Duration::from_millis(250));
                continue;
            }
            Err(_) => return None,
        }
    }
    None
}

/// Fetches authoritative NOAA NWS forecast periods, hourly forecasts (`forecastHourly`),
/// numeric NDFD `forecastGridData`, and severity-sorted active hazardous alerts for US coordinates.
pub fn fetch_nws_summary(lat: f64, lon: f64, cache_dir: &Path) -> Option<NwsForecastSummary> {
    if !is_us_nws_territory(lat, lon) {
        return None;
    }

    let key = format!("nws_v3_{:.2}_{:.2}", lat, lon);
    if let Some(cached) = cache::get_json::<NwsForecastSummary>(cache_dir, &key, 1800) {
        return Some(cached);
    }

    // Cache static `/points/{lat},{lon}` grid office mapping for 7 days (eliminates an extra RTT!)
    let pt_key = format!("nws_pt_v1_{:.3}_{:.3}", lat, lon);
    let meta = if let Some(m) = cache::get_json::<CachedNwsPointMeta>(cache_dir, &pt_key, 604_800) {
        m
    } else {
        let points_url = format!("https://api.weather.gov/points/{:.4},{:.4}", lat, lon);
        let points_json = fetch_nws_json_with_retry(&points_url)?;
        let props = points_json.get("properties")?;
        let forecast_url = props.get("forecast")?.as_str()?.to_string();
        if !is_trusted_nws_url(&forecast_url) {
            return None;
        }
        let hourly_url = props
            .get("forecastHourly")
            .and_then(|v| v.as_str())
            .filter(|u| is_trusted_nws_url(u))
            .map(|s| s.to_string());
        let grid_data_url = props
            .get("forecastGridData")
            .and_then(|v| v.as_str())
            .filter(|u| is_trusted_nws_url(u))
            .map(|s| s.to_string());
        let office = props
            .get("cwa")
            .and_then(|v| v.as_str())
            .unwrap_or("NWS")
            .to_string();
        let m = CachedNwsPointMeta {
            office,
            forecast_url,
            hourly_url,
            grid_data_url,
        };
        cache::put_json(cache_dir, &pt_key, &m);
        m
    };

    let alerts_url = format!(
        "https://api.weather.gov/alerts/active?point={:.4},{:.4}",
        lat, lon
    );
    let (fc_res, hr_res, grid_res, al_res) = std::thread::scope(|s| {
        let h_fc = s.spawn(|| fetch_nws_json_with_retry(&meta.forecast_url));
        let h_hr = s.spawn(|| {
            meta.hourly_url
                .as_deref()
                .and_then(fetch_nws_json_with_retry)
        });
        let h_gr = s.spawn(|| {
            meta.grid_data_url
                .as_deref()
                .and_then(fetch_nws_json_with_retry)
        });
        let h_al = s.spawn(|| fetch_nws_json_with_retry(&alerts_url));
        (
            h_fc.join().ok().flatten(),
            h_hr.join().ok().flatten(),
            h_gr.join().ok().flatten(),
            h_al.join().ok().flatten(),
        )
    });

    let mut periods = Vec::new();
    if let Some(fc) = fc_res {
        if let Some(arr) = fc
            .get("properties")
            .and_then(|p| p.get("periods"))
            .and_then(|v| v.as_array())
        {
            for item in arr.iter().take(14) {
                let Some(temp_raw) = item.get("temperature").and_then(|v| v.as_f64()) else {
                    continue;
                };
                let temp_unit = item.get("temperatureUnit").and_then(|v| v.as_str());
                periods.push(NwsPeriod {
                    name: item.get("name").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                    start_time_iso: item
                        .get("startTime")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string(),
                    is_daytime: item.get("isDaytime").and_then(|v| v.as_bool()).unwrap_or(true),
                    temperature_f: temp_to_f(temp_raw, temp_unit),
                    wind_speed: item.get("windSpeed").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                    wind_direction: item
                        .get("windDirection")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string(),
                    precip_prob_pct: item
                        .get("probabilityOfPrecipitation")
                        .and_then(|p| p.get("value"))
                        .and_then(|v| v.as_f64()),
                    short_forecast: item
                        .get("shortForecast")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string(),
                    detailed_forecast: item
                        .get("detailedForecast")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string(),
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
            for item in arr.iter().take(156) {
                let start_time_iso = item
                    .get("startTime")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                if start_time_iso.len() < 13 {
                    continue;
                }
                let Some(temp_raw) = item.get("temperature").and_then(|v| v.as_f64()) else {
                    continue;
                };
                let temp_unit = item.get("temperatureUnit").and_then(|v| v.as_str());
                let wind_str = item.get("windSpeed").and_then(|v| v.as_str()).unwrap_or("");
                let (wind_speed_mph, wind_gust_mph) = parse_nws_wind_mph_and_gust(wind_str);
                hourly_periods.push(NwsHourlyPeriod {
                    start_time_iso,
                    is_daytime: item.get("isDaytime").and_then(|v| v.as_bool()).unwrap_or(true),
                    temperature_f: temp_to_f(temp_raw, temp_unit),
                    precip_prob_pct: item
                        .get("probabilityOfPrecipitation")
                        .and_then(|p| p.get("value"))
                        .and_then(|v| v.as_f64()),
                    wind_speed_mph,
                    wind_gust_mph,
                    wind_direction: item
                        .get("windDirection")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string(),
                    short_forecast: item
                        .get("shortForecast")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string(),
                });
            }
        }
    }

    let grid_hourly = grid_res
        .as_ref()
        .map(parse_grid_data_hourly)
        .unwrap_or_default();

    let mut alerts = Vec::new();
    if let Some(al) = al_res {
        if let Some(feats) = al.get("features").and_then(|v| v.as_array()) {
            for feat in feats {
                let Some(p) = feat.get("properties") else {
                    continue;
                };
                // Ignore non-actual ("Test", "Exercise", "Draft") alerts!
                let status = p.get("status").and_then(|v| v.as_str()).unwrap_or("Actual");
                if !status.eq_ignore_ascii_case("Actual") {
                    continue;
                }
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
                let onset_iso = p
                    .get("onset")
                    .or_else(|| p.get("effective"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let expires_iso = p
                    .get("expires")
                    .or_else(|| p.get("ends"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                alerts.push(NwsAlert {
                    event,
                    severity,
                    headline,
                    onset_iso,
                    expires_iso,
                });
            }
        }
    }
    // Sort alerts by severity descending so Extreme/Severe warnings are never dropped by minor advisories!
    alerts.sort_by(|a, b| severity_rank(&b.severity).cmp(&severity_rank(&a.severity)));
    alerts.truncate(6);

    if periods.is_empty() && hourly_periods.is_empty() && grid_hourly.is_empty() && alerts.is_empty() {
        return None;
    }

    let summary = NwsForecastSummary {
        office: meta.office,
        periods,
        hourly_periods,
        grid_hourly,
        alerts,
    };

    // Only cache for full 30m when hourly/grid data actually succeeded (avoid caching transient NWS 500s!)
    if !summary.hourly_periods.is_empty() || !summary.grid_hourly.is_empty() || meta.hourly_url.is_none() {
        cache::put_json(cache_dir, &key, &summary);
    }
    Some(summary)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_nws_wind_gust_territory_and_grid_parsing() {
        let (s, g) = parse_nws_wind_mph_and_gust("15 mph with gusts to 35 mph");
        assert!((s - 15.0).abs() < 1e-4);
        assert_eq!(g, Some(35.0));

        let (s2, g2) = parse_nws_wind_mph_and_gust("10 to 20 mph");
        assert!((s2 - 15.0).abs() < 1e-4);
        assert_eq!(g2, None);

        // Aleutians + Hawaii included; Canadian Rockies excluded
        assert!(is_us_nws_territory(52.0, -176.6));
        assert!(is_us_nws_territory(20.7, -156.3));
        assert!(!is_us_nws_territory(51.2, -115.6));

        let grid = serde_json::json!({
            "properties": {
                "skyCover": {"values": [{"validTime": "2026-12-03T18:00:00+00:00/PT2H", "value": 42.0}]},
                "quantitativePrecipitation": {"values": [{"validTime": "2026-12-03T18:00:00+00:00/PT6H", "value": 6.0}]}
            }
        });
        let hrs = parse_grid_data_hourly(&grid);
        assert_eq!(hrs[0].valid_utc_hour, "2026-12-03T18");
        assert_eq!(hrs[0].sky_cover_pct, Some(42.0));
        assert!((hrs[0].qpf_mm_hr.unwrap() - 1.0).abs() < 1e-4);
    }
}
