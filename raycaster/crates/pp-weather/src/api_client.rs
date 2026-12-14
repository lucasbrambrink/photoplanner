//! Optional Thin Rust Edge API Client (`PHOTOPLANNER_API_URL`) with automatic local fallback.
//!
//! When `PHOTOPLANNER_API_URL` is configured (e.g. `http://127.0.0.1:8787` or `https://api.lightfinder.app`),
//! desktop and future iOS/Android clients fetch pre-warmed HRRR forecasts, regional hunts, geocoding,
//! webcams, and community field reports in a single `<50 ms` HTTP call instead of hitting upstream
//! third-party endpoints directly.

use crate::{
    cache,
    field_card::FieldReportSummary,
    geocode::PlaceSearchResult,
    hunt::{HuntPhase, HuntRegion, HuntScope, RegionalHuntReport},
    webcams::WebcamCandidate,
    WeatherReport,
};
use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use std::time::Duration;

const UA: &str = "PhotoPlannerClient/5.2";

pub fn configured_api_base_url() -> Option<String> {
    std::env::var("PHOTOPLANNER_API_URL")
        .ok()
        .map(|s| s.trim().trim_end_matches('/').to_string())
        .filter(|s| !s.is_empty())
}

fn configured_api_key() -> Option<String> {
    std::env::var("PHOTOPLANNER_API_KEY")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn apply_auth(req: ureq::Request) -> ureq::Request {
    let req = req.set("User-Agent", UA);
    if let Some(key) = configured_api_key() {
        req.set("Authorization", &format!("Bearer {}", key))
    } else {
        req
    }
}

fn get_with_retry(url: &str) -> Result<ureq::Response> {
    for attempt in 0..2 {
        match apply_auth(cache::http_client().get(url)).call() {
            Ok(resp) => return Ok(resp),
            Err(ureq::Error::Status(code, _)) if matches!(code, 502 | 503 | 504) && attempt == 0 => {
                std::thread::sleep(Duration::from_millis(250));
            }
            Err(e) => {
                return Err(anyhow!(
                    "API call failed: {}",
                    cache::redact_secrets(&e.to_string())
                ));
            }
        }
    }
    Err(anyhow!("API call failed after retry"))
}

fn url_enc(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 2);
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else if b == b' ' {
            out.push('+');
        } else {
            out.push_str(&format!("%{:02X}", b));
        }
    }
    out
}

pub fn fetch_forecast_from_api(
    base_url: &str,
    lat: f64,
    lon: f64,
    elev_m: f64,
    date_str: &str,
    local_hour: usize,
) -> Result<WeatherReport> {
    let url = format!(
        "{}/v1/forecast?lat={:.5}&lon={:.5}&elev_m={:.1}&date={}&hour={}",
        base_url.trim_end_matches('/'),
        lat,
        lon,
        elev_m,
        url_enc(date_str),
        local_hour
    );
    let resp = get_with_retry(&url)?;
    let bytes = cache::read_bounded(resp.into_reader(), 12 * 1024 * 1024)?;
    let report: WeatherReport = serde_json::from_slice(&bytes)
        .map_err(|e| anyhow!("API forecast JSON decode failed: {}", e))?;
    Ok(report)
}

pub fn fetch_hunt_from_api(
    base_url: &str,
    lat: f64,
    lon: f64,
    scope: HuntScope,
    date_str: &str,
    phase: HuntPhase,
) -> Result<RegionalHuntReport> {
    fetch_hunt_from_api_for_archetype(base_url, lat, lon, scope, date_str, phase, None)
}

pub fn fetch_hunt_from_api_for_archetype(
    base_url: &str,
    lat: f64,
    lon: f64,
    scope: HuntScope,
    date_str: &str,
    phase: HuntPhase,
    target_archetype: Option<crate::archetypes::LightArchetypeId>,
) -> Result<RegionalHuntReport> {
    let scope_q = match scope {
        HuntScope::RadiusMiles(mi) => format!("radius:{}", mi),
        HuntScope::Region(r) => format!("region:{}", r.code()),
    };
    let phase_q = match phase {
        HuntPhase::Sunrise => "sunrise",
        HuntPhase::Sunset => "sunset",
    };
    let mut url = format!(
        "{}/v1/hunt?lat={:.5}&lon={:.5}&scope={}&date={}&phase={}",
        base_url.trim_end_matches('/'),
        lat,
        lon,
        url_enc(&scope_q),
        url_enc(date_str),
        phase_q
    );
    if let Some(arch) = target_archetype {
        url.push_str("&archetype=");
        url.push_str(arch.code());
    }
    let resp = get_with_retry(&url)?;
    let bytes = cache::read_bounded(resp.into_reader(), 4 * 1024 * 1024)?;
    let report: RegionalHuntReport = serde_json::from_slice(&bytes)
        .map_err(|e| anyhow!("API hunt JSON decode failed: {}", e))?;
    Ok(report)
}

pub fn parse_hunt_scope_param_strict(s: &str) -> Result<HuntScope> {
    let low = s.trim().to_lowercase();
    if let Some(rest) = low.strip_prefix("radius:") {
        let mi = rest
            .parse::<u32>()
            .map_err(|_| anyhow!("Invalid radius value '{}'", rest))?;
        return Ok(HuntScope::RadiusMiles(mi.clamp(25, 600)));
    }
    if let Some(rest) = low.strip_prefix("region:") {
        return match rest {
            "bay_area" => Ok(HuntScope::Region(HuntRegion::BayArea)),
            "sierra" => Ok(HuntScope::Region(HuntRegion::Sierra)),
            "tetons" => Ok(HuntScope::Region(HuntRegion::Tetons)),
            "cascades" => Ok(HuntScope::Region(HuntRegion::Cascades)),
            "southwest" => Ok(HuntScope::Region(HuntRegion::Southwest)),
            _ => Err(anyhow!("Unknown hunt region '{}'", rest)),
        };
    }
    Err(anyhow!("Invalid hunt scope '{}'", s))
}

pub fn parse_hunt_scope_param(s: &str) -> HuntScope {
    parse_hunt_scope_param_strict(s).unwrap_or(HuntScope::RadiusMiles(150))
}

pub fn fetch_geocode_from_api(base_url: &str, query: &str) -> Result<Vec<PlaceSearchResult>> {
    let url = format!(
        "{}/v1/geocode?q={}",
        base_url.trim_end_matches('/'),
        url_enc(query)
    );
    let resp = get_with_retry(&url)?;
    let bytes = cache::read_bounded(resp.into_reader(), 2 * 1024 * 1024)?;
    let list: Vec<PlaceSearchResult> = serde_json::from_slice(&bytes)
        .map_err(|e| anyhow!("API geocode JSON decode failed: {}", e))?;
    Ok(list)
}

pub fn fetch_webcams_from_api(
    base_url: &str,
    lat: f64,
    lon: f64,
) -> Result<Vec<WebcamCandidate>> {
    let url = format!(
        "{}/v1/webcams?lat={:.5}&lon={:.5}",
        base_url.trim_end_matches('/'),
        lat,
        lon
    );
    let resp = get_with_retry(&url)?;
    let bytes = cache::read_bounded(resp.into_reader(), 2 * 1024 * 1024)?;
    let list: Vec<WebcamCandidate> = serde_json::from_slice(&bytes)
        .map_err(|e| anyhow!("API webcams JSON decode failed: {}", e))?;
    Ok(list)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FieldReportPayload {
    pub spot_name: String,
    pub lat: f64,
    pub lon: f64,
    pub date_str: String,
    pub outcome: String,
    pub crowd: String,
}

pub fn submit_field_report_to_api(
    base_url: &str,
    payload: &FieldReportPayload,
) -> Result<FieldReportSummary> {
    let url = format!("{}/v1/field-reports", base_url.trim_end_matches('/'));
    let resp = apply_auth(cache::http_client().post(&url))
        .send_json(serde_json::to_value(payload)?)
        .map_err(|e| {
            anyhow!(
                "API field-report submit failed: {}",
                cache::redact_secrets(&e.to_string())
            )
        })?;
    let bytes = cache::read_bounded(resp.into_reader(), 1024 * 1024)?;
    let summary: FieldReportSummary = serde_json::from_slice(&bytes)
        .map_err(|e| anyhow!("API field-report JSON decode failed: {}", e))?;
    Ok(summary)
}

pub fn fetch_field_report_summary_from_api(
    base_url: &str,
    spot_name: &str,
) -> Result<FieldReportSummary> {
    let url = format!(
        "{}/v1/field-reports?spot={}",
        base_url.trim_end_matches('/'),
        url_enc(spot_name)
    );
    let resp = get_with_retry(&url)?;
    let bytes = cache::read_bounded(resp.into_reader(), 1024 * 1024)?;
    let summary: FieldReportSummary = serde_json::from_slice(&bytes)
        .map_err(|e| anyhow!("API field-report summary decode failed: {}", e))?;
    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_hunt_scope_param() {
        assert_eq!(parse_hunt_scope_param("radius:300"), HuntScope::RadiusMiles(300));
        assert_eq!(parse_hunt_scope_param("region:sierra"), HuntScope::Region(HuntRegion::Sierra));
        assert_eq!(parse_hunt_scope_param("region:tetons"), HuntScope::Region(HuntRegion::Tetons));
        assert!(parse_hunt_scope_param_strict("region:unknown_zone").is_err());
    }
}
