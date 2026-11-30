//! Zero-key, mobile-ready OpenStreetMap Overpass hiking trail fetcher with atomic disk caching.
//!
//! Used automatically when exploring custom US/global coordinates outside curated flagship park packs
//! or local TrailBinder `db.sqlite3` coverage.

use crate::{haversine_m, TrailRouteRecord};
use anyhow::{anyhow, Result};
use pp_terrain::{ElevationSurface, HybridTerrain};
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const OVERPASS_ENDPOINTS: [&str; 2] = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
];

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or(Duration::ZERO)
        .as_secs()
}

/// Fetches named hiking trails/footways/tracks within `radius_m` of `(lat, lon)` from OSM Overpass,
/// cached on disk for 14 days so repeat visits are instantaneous.
pub fn fetch_overpass_trails_near(
    lat: f64,
    lon: f64,
    radius_m: f64,
    terrain: Option<&HybridTerrain>,
    cache_dir: &Path,
) -> Result<Vec<TrailRouteRecord>> {
    let radius_clamped = radius_m.clamp(1_500.0, 12_000.0);
    let cache_key = format!("osm_trails_v1_{:.2}_{:.2}_{:.0}.json", lat, lon, radius_clamped);
    let cache_path = cache_dir.join(&cache_key);

    if let Ok(meta) = fs::metadata(&cache_path) {
        if let Ok(mod_t) = meta.modified() {
            let age_s = now_secs().saturating_sub(
                mod_t
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or(Duration::ZERO)
                    .as_secs(),
            );
            if age_s < 14 * 86_400 {
                if let Ok(bytes) = fs::read(&cache_path) {
                    if let Ok(routes) = serde_json::from_slice::<Vec<TrailRouteRecord>>(&bytes) {
                        return Ok(routes);
                    }
                }
            }
        }
    }

    let query = format!(
        "[out:json][timeout:12];(way[\"highway\"~\"path|footway|track\"][\"name\"](around:{:.0},{:.5},{:.5}););out geom 60;",
        radius_clamped, lat, lon
    );

    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(4))
        .timeout_read(Duration::from_secs(12))
        .build();

    let mut json_opt: Option<serde_json::Value> = None;
    let mut last_err = String::new();
    for ep in OVERPASS_ENDPOINTS {
        match agent
            .post(ep)
            .set("User-Agent", "PhotoPlannerDesktop/5.0 (OSM trail discovery)")
            .send_form(&[("data", query.as_str())])
        {
            Ok(resp) => match resp.into_json::<serde_json::Value>() {
                Ok(v) => {
                    json_opt = Some(v);
                    break;
                }
                Err(e) => last_err = e.to_string(),
            },
            Err(e) => last_err = e.to_string(),
        }
    }

    let json = json_opt.ok_or_else(|| anyhow!("Overpass trail fetch failed: {}", last_err))?;
    let routes = parse_overpass_elements(&json, terrain);

    let _ = fs::create_dir_all(cache_dir);
    if let Ok(serialized) = serde_json::to_vec(&routes) {
        let tmp = cache_dir.join(format!("{}.tmp.{}", cache_key, std::process::id()));
        if fs::write(&tmp, &serialized).is_ok() {
            let _ = fs::rename(&tmp, &cache_path);
        }
    }

    Ok(routes)
}

/// Parses Overpass JSON `elements` into merged, de-duplicated `TrailRouteRecord` entries.
pub fn parse_overpass_elements(
    json: &serde_json::Value,
    terrain: Option<&HybridTerrain>,
) -> Vec<TrailRouteRecord> {
    let Some(elements) = json.get("elements").and_then(|v| v.as_array()) else {
        return Vec::new();
    };

    // Group ways by trail name, keeping the longest contiguous polyline per named trail
    let mut by_name: HashMap<String, (i64, Vec<[f64; 2]>)> = HashMap::new();
    for el in elements {
        let id = el.get("id").and_then(|v| v.as_i64()).unwrap_or(0);
        let name = el
            .get("tags")
            .and_then(|t| t.get("name"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        if name.is_empty() {
            continue;
        }
        let Some(geom) = el.get("geometry").and_then(|v| v.as_array()) else {
            continue;
        };
        let mut pts: Vec<[f64; 2]> = Vec::with_capacity(geom.len());
        for g in geom {
            if let (Some(la), Some(lo)) = (
                g.get("lat").and_then(|v| v.as_f64()),
                g.get("lon").and_then(|v| v.as_f64()),
            ) {
                pts.push([lo, la]);
            }
        }
        if pts.len() < 3 {
            continue;
        }
        match by_name.get_mut(&name) {
            Some(entry) => {
                if pts.len() > entry.1.len() {
                    *entry = (id, pts);
                }
            }
            None => {
                by_name.insert(name, (id, pts));
            }
        }
    }

    let mut out = Vec::new();
    for (name, (id, pts)) in by_name {
        let mut dist_m = 0.0;
        let mut gain_m = 0.0;
        let mut prev_z = terrain.map(|t| t.elevation_m(pts[0][1], pts[0][0]));
        for win in pts.windows(2) {
            dist_m += haversine_m(win[0][1], win[0][0], win[1][1], win[1][0]);
            if let Some(t) = terrain {
                let z = t.elevation_m(win[1][1], win[1][0]);
                if let Some(pz) = prev_z {
                    if z > pz {
                        gain_m += z - pz;
                    }
                }
                prev_z = Some(z);
            }
        }
        let dist_mi = dist_m / 1609.344;
        if dist_mi < 0.25 {
            continue;
        }
        let th_lon = pts[0][0];
        let th_lat = pts[0][1];
        out.push(TrailRouteRecord {
            id: 900_000 + (id.abs() % 900_000),
            name: name.clone(),
            route_type: "OSM Trail".to_string(),
            trailhead_id: format!("OSM_{}", id),
            trailhead_name: format!("{} Trailhead", name),
            trailhead_lat: th_lat,
            trailhead_lon: th_lon,
            distance_miles: (dist_mi * 10.0).round() / 10.0,
            elevation_gain_feet: (gain_m * 3.28084).round(),
            geometry: pts,
            landmarks: Vec::new(),
        });
    }
    out.sort_by(|a, b| {
        b.distance_miles
            .partial_cmp(&a.distance_miles)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    out.truncate(14);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_overpass_elements_merges_and_filters() {
        let sample = serde_json::json!({
            "elements": [
                {
                    "id": 101,
                    "tags": { "name": "Ridge Crest Trail" },
                    "geometry": [
                        { "lat": 37.720, "lon": -119.580 },
                        { "lat": 37.725, "lon": -119.575 },
                        { "lat": 37.730, "lon": -119.570 }
                    ]
                },
                {
                    "id": 102,
                    "tags": { "name": "Short Stub" },
                    "geometry": [
                        { "lat": 37.720, "lon": -119.580 },
                        { "lat": 37.7201, "lon": -119.5801 },
                        { "lat": 37.7202, "lon": -119.5802 }
                    ]
                }
            ]
        });
        let routes = parse_overpass_elements(&sample, None);
        assert_eq!(routes.len(), 1);
        assert_eq!(routes[0].name, "Ridge Crest Trail");
        assert!(routes[0].distance_miles > 0.8);
    }
}
