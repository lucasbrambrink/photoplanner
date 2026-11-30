//! Optional Thin Rust Edge API Client (`PHOTOPLANNER_API_URL`) with automatic local fallback.
//!
//! When `PHOTOPLANNER_API_URL` is configured (e.g. `http://127.0.0.1:8787` or `https://api.lightfinder.app`),
//! desktop and future iOS/Android clients fetch pre-warmed HRRR forecasts, regional hunts, geocoding,
//! webcams, and community field reports in a single `<50 ms` HTTP call instead of hitting upstream
//! third-party endpoints directly.

use crate::{
    field_card::FieldReportSummary,
    geocode::PlaceSearchResult,
    hunt::{HuntPhase, HuntRegion, HuntScope, RegionalHuntReport},
    webcams::WebcamCandidate,
    WeatherReport,
};
use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use std::time::Duration;

const UA: &str = "PhotoPlannerClient/5.1";

pub fn configured_api_base_url() -> Option<String> {
    std::env::var("PHOTOPLANNER_API_URL")
        .ok()
        .map(|s| s.trim().trim_end_matches('/').to_string())
        .filter(|s| !s.is_empty())
}

fn api_agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(3))
        .timeout_read(Duration::from_secs(12))
        .build()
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
    let resp = api_agent()
        .get(&url)
        .set("User-Agent", UA)
        .call()
        .map_err(|e| anyhow!("API forecast call failed: {}", e))?;
    let report: WeatherReport = resp
        .into_json()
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
    let scope_q = match scope {
        HuntScope::RadiusMiles(mi) => format!("radius:{}", mi),
        HuntScope::Region(r) => format!("region:{}", r.code()),
    };
    let phase_q = match phase {
        HuntPhase::Sunrise => "sunrise",
        HuntPhase::Sunset => "sunset",
    };
    let url = format!(
        "{}/v1/hunt?lat={:.5}&lon={:.5}&scope={}&date={}&phase={}",
        base_url.trim_end_matches('/'),
        lat,
        lon,
        url_enc(&scope_q),
        url_enc(date_str),
        phase_q
    );
    let resp = api_agent()
        .get(&url)
        .set("User-Agent", UA)
        .call()
        .map_err(|e| anyhow!("API hunt call failed: {}", e))?;
    let report: RegionalHuntReport = resp
        .into_json()
        .map_err(|e| anyhow!("API hunt JSON decode failed: {}", e))?;
    Ok(report)
}

pub fn parse_hunt_scope_param(s: &str) -> HuntScope {
    let low = s.trim().to_lowercase();
    if let Some(rest) = low.strip_prefix("radius:") {
        if let Ok(mi) = rest.parse::<u32>() {
            return HuntScope::RadiusMiles(mi.clamp(25, 600));
        }
    }
    if let Some(rest) = low.strip_prefix("region:") {
        return match rest {
            "bay_area" => HuntScope::Region(HuntRegion::BayArea),
            "sierra" => HuntScope::Region(HuntRegion::Sierra),
            "tetons" => HuntScope::Region(HuntRegion::Tetons),
            "cascades" => HuntScope::Region(HuntRegion::Cascades),
            "southwest" => HuntScope::Region(HuntRegion::Southwest),
            _ => HuntScope::RadiusMiles(150),
        };
    }
    HuntScope::RadiusMiles(150)
}

pub fn fetch_geocode_from_api(base_url: &str, query: &str) -> Result<Vec<PlaceSearchResult>> {
    let url = format!(
        "{}/v1/geocode?q={}",
        base_url.trim_end_matches('/'),
        url_enc(query)
    );
    let resp = api_agent()
        .get(&url)
        .set("User-Agent", UA)
        .call()
        .map_err(|e| anyhow!("API geocode call failed: {}", e))?;
    let list: Vec<PlaceSearchResult> = resp
        .into_json()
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
    let resp = api_agent()
        .get(&url)
        .set("User-Agent", UA)
        .call()
        .map_err(|e| anyhow!("API webcams call failed: {}", e))?;
    let list: Vec<WebcamCandidate> = resp
        .into_json()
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
    let resp = api_agent()
        .post(&url)
        .set("User-Agent", UA)
        .send_json(serde_json::to_value(payload)?)
        .map_err(|e| anyhow!("API field-report submit failed: {}", e))?;
    let summary: FieldReportSummary = resp
        .into_json()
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
    let resp = api_agent()
        .get(&url)
        .set("User-Agent", UA)
        .call()
        .map_err(|e| anyhow!("API field-report summary failed: {}", e))?;
    let summary: FieldReportSummary = resp
        .into_json()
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
    }
}
