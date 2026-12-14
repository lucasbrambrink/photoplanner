//! Zero-key, mobile-ready Multi-Source Place & Trailhead Geocoding:
//! - **OSM Photon (`photon.komoot.io`)**: real trailheads (`highway=trailhead`), trailhead parking lots,
//!   overlooks (`tourism=viewpoint`), parks, and peaks worldwide.
//! - **Open-Meteo Geocoding (`geocoding-api.open-meteo.com`)**: peaks, towns, and accurate DEM elevation.
//! Includes proximity biasing, kind filtering (`trailhead` / `peak` / `all`), spatial deduplication,
//! and 7-day disk TTL caching.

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
    /// Normalized POI category: `"trailhead"`, `"parking"`, `"overlook"`, `"peak"`, `"park"`, `"trail"`, `"place"`
    #[serde(default = "default_place_kind")]
    pub kind: String,
    /// Origin data source (e.g. `"OSM Photon"`, `"Open-Meteo"`, `"TrailBinder"`)
    #[serde(default = "default_place_source")]
    pub source: String,
}

fn default_place_kind() -> String {
    "place".to_string()
}

fn default_place_source() -> String {
    "Open-Meteo".to_string()
}

impl PlaceSearchResult {
    pub fn is_trailhead_like(&self) -> bool {
        matches!(self.kind.as_str(), "trailhead" | "parking" | "trail")
    }

    pub fn display_label(&self) -> String {
        let mut parts = vec![self.name.as_str()];
        if !self.admin1.is_empty() {
            parts.push(self.admin1.as_str());
        }
        if !self.country.is_empty() && self.country != "United States" {
            parts.push(self.country.as_str());
        }
        let tag = match self.kind.as_str() {
            "trailhead" => "[TH] ",
            "parking" => "[Parking] ",
            "overlook" => "[Overlook] ",
            "peak" => "[Peak] ",
            "trail" => "[Trail] ",
            _ => "",
        };
        if self.elevation_m.abs() > 1.0 {
            format!(
                "{}{} ({:.0} ft)",
                tag,
                parts.join(", "),
                self.elevation_m * 3.28084
            )
        } else {
            format!("{}{}", tag, parts.join(", "))
        }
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

fn classify_osm_place(osm_key: &str, osm_value: &str, name: &str) -> String {
    let low_name = name.to_lowercase();
    if osm_value == "trailhead"
        || low_name.contains("trailhead")
        || low_name.ends_with(" th")
        || low_name.contains("trail head")
    {
        return "trailhead".to_string();
    }
    if osm_key == "amenity" && osm_value == "parking" {
        return "parking".to_string();
    }
    if osm_value == "viewpoint"
        || low_name.contains("overlook")
        || low_name.contains("viewpoint")
        || low_name.contains("point")
    {
        return "overlook".to_string();
    }
    if matches!(osm_value, "peak" | "volcano" | "saddle" | "ridge" | "cliff")
        || low_name.contains("peak")
        || low_name.contains("mount ")
        || low_name.starts_with("mt ")
        || low_name.starts_with("mt.")
        || low_name.contains("dome")
    {
        return "peak".to_string();
    }
    if matches!(osm_value, "path" | "track" | "footway" | "bridleway")
        || low_name.contains("trail")
    {
        return "trail".to_string();
    }
    if matches!(osm_key, "leisure" | "boundary")
        || matches!(osm_value, "national_park" | "protected_area" | "nature_reserve")
    {
        return "park".to_string();
    }
    "place".to_string()
}

pub fn parse_photon_geojson(json: &serde_json::Value) -> Vec<PlaceSearchResult> {
    let Some(features) = json.get("features").and_then(|v| v.as_array()) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for feat in features {
        let Some(coords) = feat
            .get("geometry")
            .and_then(|g| g.get("coordinates"))
            .and_then(|c| c.as_array())
        else {
            continue;
        };
        if coords.len() < 2 {
            continue;
        }
        let (Some(lon), Some(lat)) = (coords[0].as_f64(), coords[1].as_f64()) else {
            continue;
        };
        let Some(props) = feat.get("properties") else {
            continue;
        };
        let name = props
            .get("name")
            .and_then(|v| v.as_str())
            .or_else(|| props.get("street").and_then(|v| v.as_str()))
            .unwrap_or("")
            .trim();
        if name.is_empty() {
            continue;
        }
        let admin1 = props
            .get("state")
            .and_then(|v| v.as_str())
            .or_else(|| props.get("county").and_then(|v| v.as_str()))
            .unwrap_or("")
            .trim()
            .to_string();
        let country = props
            .get("country")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        let osm_key = props.get("osm_key").and_then(|v| v.as_str()).unwrap_or("");
        let osm_val = props.get("osm_value").and_then(|v| v.as_str()).unwrap_or("");
        let kind = classify_osm_place(osm_key, osm_val, name);

        out.push(PlaceSearchResult {
            name: name.to_string(),
            admin1,
            country,
            lat,
            lon,
            elevation_m: 0.0,
            kind,
            source: "OSM Photon".to_string(),
        });
    }
    out
}

fn fetch_photon(
    query: &str,
    near_lat_lon: Option<(f64, f64)>,
    limit: usize,
) -> Result<Vec<PlaceSearchResult>> {
    let mut url = format!(
        "https://photon.komoot.io/api/?q={}&limit={}&lang=en",
        url_encode_query(query),
        limit.clamp(4, 15)
    );
    if let Some((lat, lon)) = near_lat_lon {
        url.push_str(&format!("&lat={:.4}&lon={:.4}", lat, lon));
    }
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(3))
        .timeout_read(Duration::from_secs(5))
        .build();
    let json: serde_json::Value = agent
        .get(&url)
        .set("User-Agent", "PhotoPlanner/0.5 (trailhead search)")
        .call()
        .map_err(|e| anyhow!("Photon search failed: {}", e))?
        .into_json()
        .map_err(|e| anyhow!("Photon JSON decode failed: {}", e))?;
    Ok(parse_photon_geojson(&json))
}

fn fetch_open_meteo(query: &str) -> Result<Vec<PlaceSearchResult>> {
    let url = format!(
        "https://geocoding-api.open-meteo.com/v1/search?name={}&count=8&language=en&format=json",
        url_encode_query(query)
    );
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(3))
        .timeout_read(Duration::from_secs(5))
        .build();
    let json: serde_json::Value = agent
        .get(&url)
        .call()
        .map_err(|e| anyhow!("Open-Meteo geocode failed: {}", e))?
        .into_json()
        .map_err(|e| anyhow!("Open-Meteo geocode JSON error: {}", e))?;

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
            let fcode = item
                .get("feature_code")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let kind = if matches!(fcode, "MT" | "PK" | "MTS" | "RDGE" | "VLC" | "PASS") {
                "peak".to_string()
            } else if matches!(fcode, "PRK" | "RESN" | "RESF") {
                "park".to_string()
            } else {
                classify_osm_place("", "", name)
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
                kind,
                source: "Open-Meteo".to_string(),
            });
        }
    }
    Ok(results)
}

fn approx_dist_m(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    let dlat = (lat2 - lat1) * 111_132.0;
    let dlon = (lon2 - lon1) * 111_320.0 * lat1.to_radians().cos().abs().max(0.1);
    dlat.hypot(dlon)
}

/// Deduplicates and ranks multi-source search candidates, strongly prioritizing real trailheads,
/// parking lots, and overlooks when the user queries for trailheads or filters by `kind_filter`.
pub fn merge_and_rank_places(
    candidates: Vec<PlaceSearchResult>,
    query: &str,
    kind_filter: Option<&str>,
    near_lat_lon: Option<(f64, f64)>,
) -> Vec<PlaceSearchResult> {
    let q_low = query.trim().to_lowercase();
    let wants_trailhead = kind_filter.is_some_and(|k| k.eq_ignore_ascii_case("trailhead"))
        || q_low.contains("trailhead")
        || q_low.contains("trail")
        || q_low.contains("parking")
        || q_low.ends_with(" th");
    let wants_peak = kind_filter.is_some_and(|k| k.eq_ignore_ascii_case("peak"));

    let mut deduped: Vec<PlaceSearchResult> = Vec::new();
    for item in candidates {
        if let Some(existing) = deduped.iter_mut().find(|e| {
            approx_dist_m(e.lat, e.lon, item.lat, item.lon) < 220.0
                && e.name.eq_ignore_ascii_case(&item.name)
        }) {
            // Merge elevation & richer kind if duplicate
            if existing.elevation_m.abs() < 1.0 && item.elevation_m.abs() > 1.0 {
                existing.elevation_m = item.elevation_m;
            }
            if existing.kind == "place" && item.kind != "place" {
                existing.kind = item.kind;
            }
            if existing.admin1.is_empty() && !item.admin1.is_empty() {
                existing.admin1 = item.admin1;
            }
            continue;
        }
        deduped.push(item);
    }

    if wants_trailhead {
        let filtered: Vec<PlaceSearchResult> = deduped
            .iter()
            .filter(|p| matches!(p.kind.as_str(), "trailhead" | "parking" | "trail" | "overlook"))
            .cloned()
            .collect();
        if !filtered.is_empty() && kind_filter.is_some_and(|k| k.eq_ignore_ascii_case("trailhead")) {
            deduped = filtered;
        }
    } else if wants_peak {
        let filtered: Vec<PlaceSearchResult> = deduped
            .iter()
            .filter(|p| matches!(p.kind.as_str(), "peak" | "overlook" | "park"))
            .cloned()
            .collect();
        if !filtered.is_empty() {
            deduped = filtered;
        }
    }

    let score_fn = |p: &PlaceSearchResult| -> i32 {
        let mut s = 0i32;
        let name_low = p.name.to_lowercase();
        if name_low == q_low {
            s += 40;
        } else if name_low.starts_with(&q_low) {
            s += 25;
        } else if name_low.contains(&q_low) {
            s += 14;
        }

        if wants_trailhead {
            s += match p.kind.as_str() {
                "trailhead" => 48,
                "parking" => 30,
                "trail" => 24,
                "overlook" => 18,
                _ => -10,
            };
        } else if wants_peak {
            s += match p.kind.as_str() {
                "peak" => 40,
                "overlook" => 25,
                "park" => 18,
                _ => 0,
            };
        } else {
            s += match p.kind.as_str() {
                "trailhead" => 24,
                "peak" => 22,
                "overlook" => 18,
                "park" => 14,
                "trail" => 12,
                "parking" => 10,
                _ => 0,
            };
        }

        if p.source == "TrailBinder" {
            s += 18;
        }
        if p.elevation_m > 100.0 {
            s += 4;
        }
        if let Some((nlat, nlon)) = near_lat_lon {
            let km = approx_dist_m(nlat, nlon, p.lat, p.lon) / 1000.0;
            if km < 25.0 {
                s += 28;
            } else if km < 120.0 {
                s += 16;
            } else if km < 350.0 {
                s += 6;
            }
        }
        s
    };

    deduped.sort_by(|a, b| score_fn(b).cmp(&score_fn(a)));
    deduped.truncate(12);
    deduped
}

/// Searches mountains, parks, cities, and real trailheads worldwide with zero API key.
pub fn search_places(query: &str, cache_dir: &Path) -> Result<Vec<PlaceSearchResult>> {
    search_places_filtered(query, None, None, cache_dir)
}

/// Multi-source search supporting optional `kind_filter` (`"trailhead"`, `"peak"`, `"all"`)
/// and optional `(lat, lon)` proximity bias.
pub fn search_places_filtered(
    query: &str,
    kind_filter: Option<&str>,
    near_lat_lon: Option<(f64, f64)>,
    cache_dir: &Path,
) -> Result<Vec<PlaceSearchResult>> {
    let trimmed = query.trim();
    if trimmed.len() < 2 {
        return Ok(Vec::new());
    }
    let kind_norm = kind_filter
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("all"));
    let near_key = near_lat_lon
        .map(|(la, lo)| format!("_{:.1}_{:.1}", la, lo))
        .unwrap_or_default();
    let key = format!(
        "geo_v2_{}_{}{}",
        kind_norm.unwrap_or("all").to_lowercase(),
        trimmed
            .to_lowercase()
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect::<String>(),
        near_key
    );
    if let Some(cached) = cache::get_json::<Vec<PlaceSearchResult>>(cache_dir, &key, 7 * 86_400) {
        return Ok(cached);
    }

    let mut all_candidates = Vec::new();
    let photon_query = if kind_norm.is_some_and(|k| k.eq_ignore_ascii_case("trailhead"))
        && !trimmed.to_lowercase().contains("trailhead")
        && !trimmed.to_lowercase().contains("trail")
    {
        format!("{} trailhead", trimmed)
    } else {
        trimmed.to_string()
    };

    if let Ok(mut ph) = fetch_photon(&photon_query, near_lat_lon, 10) {
        all_candidates.append(&mut ph);
    }
    // Also query raw string if we appended "trailhead" and got sparse hits
    if photon_query != trimmed && all_candidates.len() < 3 {
        if let Ok(mut ph_raw) = fetch_photon(trimmed, near_lat_lon, 8) {
            all_candidates.append(&mut ph_raw);
        }
    }
    if let Ok(mut om) = fetch_open_meteo(trimmed) {
        all_candidates.append(&mut om);
    }

    let ranked = merge_and_rank_places(all_candidates, trimmed, kind_norm, near_lat_lon);
    if !ranked.is_empty() {
        cache::put_json(cache_dir, &key, &ranked);
    }
    Ok(ranked)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_url_encode_query() {
        assert_eq!(url_encode_query("Half Dome, CA"), "Half+Dome%2C+CA");
    }

    #[test]
    fn test_photon_parsing_and_trailhead_ranking() {
        let sample = serde_json::json!({
            "features": [
                {
                    "geometry": { "coordinates": [-119.5586, 37.7327] },
                    "properties": {
                        "name": "Mist Trailhead",
                        "state": "California",
                        "country": "United States",
                        "osm_key": "highway",
                        "osm_value": "trailhead"
                    }
                },
                {
                    "geometry": { "coordinates": [-119.5731, 37.7281] },
                    "properties": {
                        "name": "Glacier Point Overlook",
                        "state": "California",
                        "country": "United States",
                        "osm_key": "tourism",
                        "osm_value": "viewpoint"
                    }
                },
                {
                    "geometry": { "coordinates": [-119.5580, 37.7325] },
                    "properties": {
                        "name": "Happy Isles Trailhead Parking",
                        "state": "California",
                        "country": "United States",
                        "osm_key": "amenity",
                        "osm_value": "parking"
                    }
                }
            ]
        });
        let parsed = parse_photon_geojson(&sample);
        assert_eq!(parsed.len(), 3);
        assert_eq!(parsed[0].kind, "trailhead");
        assert_eq!(parsed[1].kind, "overlook");
        assert_eq!(parsed[2].kind, "trailhead"); // name contains "Trailhead"

        let ranked = merge_and_rank_places(parsed, "Mist Trailhead", Some("trailhead"), None);
        assert_eq!(ranked[0].name, "Mist Trailhead");
        assert!(ranked[0].display_label().starts_with("[TH] "));
    }
}
