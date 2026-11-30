//! Zero-key, mobile-ready OpenStreetMap Overpass hiking trail fetcher with multi-segment GIS
//! polyline stitching and atomic 14-day disk caching (used internationally or where USGS Layer 37
//! has sparse coverage).

use crate::usgs_trails::{
    compute_smoothed_elevation_gain_m, polyline_length_m, stitch_connected_chains,
};
use crate::TrailRouteRecord;
use anyhow::{anyhow, Result};
use pp_terrain::ElevationSurface;
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const OVERPASS_ENDPOINTS: [&str; 3] = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
];

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or(Duration::ZERO)
        .as_secs()
}

/// Fetches named hiking trails/footways/tracks within `radius_m` of `(lat, lon)` from OSM Overpass,
/// stitches split ways into continuous polylines, and caches on disk for 14 days.
pub fn fetch_overpass_trails_near(
    lat: f64,
    lon: f64,
    radius_m: f64,
    terrain: Option<&dyn ElevationSurface>,
    cache_dir: &Path,
) -> Result<Vec<TrailRouteRecord>> {
    let radius_clamped = radius_m.clamp(1_500.0, 12_000.0);
    let cache_key = format!("osm_trails_v2_{:.2}_{:.2}_{:.0}.json", lat, lon, radius_clamped);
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
        "[out:json][timeout:14];(way[\"highway\"~\"path|footway|track\"][\"name\"](around:{:.0},{:.5},{:.5}););out geom;",
        radius_clamped, lat, lon
    );

    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(4))
        .timeout_read(Duration::from_secs(14))
        .build();

    let mut json_opt: Option<serde_json::Value> = None;
    let mut last_err = String::new();
    for ep in OVERPASS_ENDPOINTS {
        match agent
            .post(ep)
            .set("User-Agent", "PhotoPlannerDesktop/5.1 (OSM trail discovery)")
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

/// Parses Overpass JSON `elements` into endpoint-stitched, de-duplicated `TrailRouteRecord` entries.
pub fn parse_overpass_elements(
    json: &serde_json::Value,
    terrain: Option<&dyn ElevationSurface>,
) -> Vec<TrailRouteRecord> {
    let Some(elements) = json.get("elements").and_then(|v| v.as_array()) else {
        return Vec::new();
    };

    let mut by_name: HashMap<String, (i64, Vec<Vec<[f64; 2]>>)> = HashMap::new();
    for el in elements {
        let id = el.get("id").and_then(|v| v.as_i64()).unwrap_or(0);
        let name = el
            .get("tags")
            .and_then(|t| t.get("name"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        if name.len() < 3 {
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
        if pts.len() < 2 {
            continue;
        }
        let entry = by_name.entry(name).or_insert_with(|| (id, Vec::new()));
        entry.1.push(pts);
    }

    let mut out = Vec::new();
    for (name, (id, segs)) in by_name {
        let chains = stitch_connected_chains(segs, 75.0);
        let Some(pts) = chains.into_iter().next() else {
            continue;
        };
        let dist_m = polyline_length_m(&pts);
        let dist_mi = dist_m / 1609.344;
        if dist_mi < 0.30 || pts.len() < 3 {
            continue;
        }
        let gain_ft = terrain
            .map(|t| (compute_smoothed_elevation_gain_m(&pts, t) * 3.28084).round())
            .unwrap_or(0.0);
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
            elevation_gain_feet: gain_ft,
            geometry: pts,
            landmarks: Vec::new(),
        });
    }
    out.sort_by(|a, b| {
        b.distance_miles
            .partial_cmp(&a.distance_miles)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    out.truncate(16);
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
                        { "lat": 37.725, "lon": -119.575 }
                    ]
                },
                {
                    "id": 103,
                    "tags": { "name": "Ridge Crest Trail" },
                    "geometry": [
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
        assert_eq!(routes[0].geometry.len(), 3);
        assert!(routes[0].distance_miles > 0.8);
    }
}
