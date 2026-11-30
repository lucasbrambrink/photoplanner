//! Zero-key, mobile-ready Place Name Geocoding (`geocoding-api.open-meteo.com/v1/search`)
//! with disk TTL caching for instant jump-to-peak / park / trailhead search.

use crate::cache;
use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::time::Duration;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlaceSearchResult {
    pub name: String,
    pub admin1: String,
    pub country: String,
    pub lat: f64,
    pub lon: f64,
    pub elevation_m: f64,
}

impl PlaceSearchResult {
    pub fn display_label(&self) -> String {
        let mut parts = vec![self.name.as_str()];
        if !self.admin1.is_empty() {
            parts.push(self.admin1.as_str());
        }
        if !self.country.is_empty() && self.country != "United States" {
            parts.push(self.country.as_str());
        }
        format!("{} ({:.0} ft)", parts.join(", "), self.elevation_m * 3.28084)
    }
}

fn url_encode_query(q: &str) -> String {
    let mut out = String::with_capacity(q.len() * 2);
    for b in q.bytes() {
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

/// Searches mountains, parks, cities, and trailheads worldwide with zero API key (~120 ms).
pub fn search_places(query: &str, cache_dir: &Path) -> Result<Vec<PlaceSearchResult>> {
    let trimmed = query.trim();
    if trimmed.len() < 2 {
        return Ok(Vec::new());
    }
    let key = format!(
        "geo_v1_{}",
        trimmed
            .to_lowercase()
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect::<String>()
    );
    if let Some(cached) = cache::get_json::<Vec<PlaceSearchResult>>(cache_dir, &key, 7 * 86_400) {
        return Ok(cached);
    }

    let url = format!(
        "https://geocoding-api.open-meteo.com/v1/search?name={}&count=8&language=en&format=json",
        url_encode_query(trimmed)
    );
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(4))
        .timeout_read(Duration::from_secs(6))
        .build();
    let json: serde_json::Value = agent
        .get(&url)
        .call()
        .map_err(|e| anyhow!("Place search failed: {}", e))?
        .into_json()
        .map_err(|e| anyhow!("Place search JSON error: {}", e))?;

    let mut results = Vec::new();
    if let Some(arr) = json.get("results").and_then(|v| v.as_array()) {
        for item in arr {
            let Some(name) = item.get("name").and_then(|v| v.as_str()) else {
                continue;
            };
            let Some(lat) = item.get("latitude").and_then(|v| v.as_f64()) else {
                continue;
            };
            let Some(lon) = item.get("longitude").and_then(|v| v.as_f64()) else {
                continue;
            };
            results.push(PlaceSearchResult {
                name: name.to_string(),
                admin1: item
                    .get("admin1")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                country: item
                    .get("country")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                lat,
                lon,
                elevation_m: item
                    .get("elevation")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0),
            });
        }
    }
    cache::put_json(cache_dir, &key, &results);
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_url_encode_query() {
        assert_eq!(url_encode_query("Half Dome, CA"), "Half+Dome%2C+CA");
    }
}
