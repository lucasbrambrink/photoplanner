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
            trailhead_verified: false,
            parking_lat: None,
            parking_lon: None,
            estimated_hike_minutes: None,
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

/// Fetches real road-accessible OpenStreetMap `highway=trailhead`, `information=trailhead`,
/// and scenic trailhead `amenity=parking` POIs within `radius_m` of `(lat, lon)`.
pub fn fetch_overpass_trailheads_near(
    lat: f64,
    lon: f64,
    radius_m: f64,
    terrain: Option<&dyn ElevationSurface>,
    cache_dir: &Path,
) -> Result<Vec<crate::TrailheadPoi>> {
    let radius_clamped = radius_m.clamp(1_500.0, 14_000.0);
    let cache_key = format!(
        "osm_trailheads_v1_{:.2}_{:.2}_{:.0}.json",
        lat, lon, radius_clamped
    );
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
                    if let Ok(pois) = serde_json::from_slice::<Vec<crate::TrailheadPoi>>(&bytes) {
                        return Ok(pois);
                    }
                }
            }
        }
    }

    let query = format!(
        "[out:json][timeout:12];(\
         node[\"highway\"=\"trailhead\"](around:{r:.0},{la:.5},{lo:.5});\
         node[\"information\"=\"trailhead\"](around:{r:.0},{la:.5},{lo:.5});\
         node[\"amenity\"=\"parking\"][\"name\"](around:{r:.0},{la:.5},{lo:.5});\
         way[\"amenity\"=\"parking\"][\"name\"](around:{r:.0},{la:.5},{lo:.5});\
         );out center;",
        r = radius_clamped,
        la = lat,
        lo = lon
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
            .set("User-Agent", "PhotoPlannerDesktop/5.2 (OSM trailhead discovery)")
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

    let json = json_opt.ok_or_else(|| anyhow!("Overpass trailhead fetch failed: {}", last_err))?;
    let pois = parse_overpass_trailheads(&json, terrain);

    let _ = fs::create_dir_all(cache_dir);
    if let Ok(serialized) = serde_json::to_vec(&pois) {
        let tmp = cache_dir.join(format!("{}.tmp.{}", cache_key, std::process::id()));
        if fs::write(&tmp, &serialized).is_ok() {
            let _ = fs::rename(&tmp, &cache_path);
        }
    }
    Ok(pois)
}

/// Parses Overpass trailhead & parking elements into deduplicated `TrailheadPoi` records.
pub fn parse_overpass_trailheads(
    json: &serde_json::Value,
    terrain: Option<&dyn ElevationSurface>,
) -> Vec<crate::TrailheadPoi> {
    let Some(elements) = json.get("elements").and_then(|v| v.as_array()) else {
        return Vec::new();
    };
    let mut out: Vec<crate::TrailheadPoi> = Vec::new();
    for el in elements {
        let id = el.get("id").and_then(|v| v.as_i64()).unwrap_or(0);
        let lat = el
            .get("lat")
            .and_then(|v| v.as_f64())
            .or_else(|| el.get("center").and_then(|c| c.get("lat")).and_then(|v| v.as_f64()));
        let lon = el
            .get("lon")
            .and_then(|v| v.as_f64())
            .or_else(|| el.get("center").and_then(|c| c.get("lon")).and_then(|v| v.as_f64()));
        let (Some(la), Some(lo)) = (lat, lon) else {
            continue;
        };
        let tags = el.get("tags");
        let is_th = tags
            .and_then(|t| t.get("highway"))
            .and_then(|v| v.as_str())
            .is_some_and(|v| v == "trailhead")
            || tags
                .and_then(|t| t.get("information"))
                .and_then(|v| v.as_str())
                .is_some_and(|v| v == "trailhead");
        let is_parking = tags
            .and_then(|t| t.get("amenity"))
            .and_then(|v| v.as_str())
            .is_some_and(|v| v == "parking");
        let raw_name = tags
            .and_then(|t| t.get("name"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        let name = if !raw_name.is_empty() {
            raw_name.to_string()
        } else if is_th {
            "OSM Trailhead".to_string()
        } else {
            continue;
        };
        if is_parking && !is_th {
            let low = name.to_lowercase();
            let looks_scenic = [
                "trail", "head", "overlook", "view", "summit", "lake", "creek", "falls",
                "pass", "park", "ridge", "point", "canyon", "dome", "meadow", "camp", "lot",
            ]
            .iter()
            .any(|kw| low.contains(kw));
            if !looks_scenic {
                continue;
            }
        }
        if out.iter().any(|existing| {
            crate::haversine_m(existing.lat, existing.lon, la, lo) < 60.0
                && existing.name.eq_ignore_ascii_case(&name)
        }) {
            continue;
        }
        let elev_m = terrain
            .map(|t| t.elevation_m(la, lo))
            .filter(|z| z.is_finite())
            .unwrap_or(0.0);
        out.push(crate::TrailheadPoi {
            id: format!("OSM_TH_{}", id),
            name,
            kind: if is_th {
                "trailhead".to_string()
            } else {
                "parking".to_string()
            },
            lat: la,
            lon: lo,
            elevation_m: elev_m,
            source: "OSM".to_string(),
            parking_available: is_parking || is_th,
            nearest_trail_name: None,
            nearest_trail_miles: None,
            nearest_trail_gain_ft: None,
            estimated_hike_minutes: None,
        });
    }
    out.truncate(60);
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

    #[test]
    fn test_parse_overpass_trailheads_extracts_th_and_scenic_parking() {
        let sample = serde_json::json!({
            "elements": [
                {
                    "id": 501,
                    "lat": 37.7327,
                    "lon": -119.5586,
                    "tags": { "highway": "trailhead", "name": "Mist Trailhead" }
                },
                {
                    "id": 502,
                    "center": { "lat": 37.7118, "lon": -119.5865 },
                    "tags": { "amenity": "parking", "name": "Sentinel Dome Trailhead Parking" }
                },
                {
                    "id": 503,
                    "lat": 37.7500,
                    "lon": -122.4200,
                    "tags": { "amenity": "parking", "name": "Target Superstore Garage" }
                }
            ]
        });
        let pois = parse_overpass_trailheads(&sample, None);
        assert_eq!(pois.len(), 2);
        assert_eq!(pois[0].name, "Mist Trailhead");
        assert_eq!(pois[0].kind, "trailhead");
        assert_eq!(pois[1].name, "Sentinel Dome Trailhead Parking");
        assert_eq!(pois[1].kind, "parking");
    }
}
