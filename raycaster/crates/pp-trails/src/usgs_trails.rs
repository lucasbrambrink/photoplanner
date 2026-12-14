//! Official Public-Domain US Government Trail Fetcher (**USGS The National Map Layer 37**:
//! unified NPS, USFS, BLM, and State Park hiking trails across all 50 states) + multi-segment
//! GIS polyline chain stitcher.
//!
//! Zero API key, atomic 14-day disk cache, real GPS switchback geometries (often 100–500 vertices
//! per trail), and real DEM-computed elevation gain with deadband smoothing.

use crate::{haversine_m, TrailRouteRecord};
use anyhow::{anyhow, Result};
use pp_terrain::{meters_per_deg_lon, ElevationSurface, METERS_PER_DEG_LAT};
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const USGS_TRAILS_URL: &str =
    "https://carto.nationalmap.gov/arcgis/rest/services/transportation/MapServer/37/query";
const UA: &str = "PhotoPlannerDesktop/5.1 (USGS National Map Trails)";

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or(Duration::ZERO)
        .as_secs()
}

/// Stitches unordered trail segments (`Vec<[lon, lat]>`) into clean, continuous connected chains
/// whenever segment endpoints fall within `max_gap_m` (default `75 m`).
/// Never bridges distant disconnected fragments with fake straight lines across canyons!
pub fn stitch_connected_chains(
    mut segments: Vec<Vec<[f64; 2]>>,
    max_gap_m: f64,
) -> Vec<Vec<[f64; 2]>> {
    segments.retain(|s| s.len() >= 2);
    if segments.is_empty() {
        return Vec::new();
    }

    let mut used = vec![false; segments.len()];
    let mut chains: Vec<Vec<[f64; 2]>> = Vec::new();

    for start_idx in 0..segments.len() {
        if used[start_idx] {
            continue;
        }
        used[start_idx] = true;
        let mut chain = segments[start_idx].clone();

        loop {
            let chain_start = chain[0];
            let chain_end = *chain.last().unwrap();

            let mut best_match: Option<(usize, f64, bool, bool)> = None;
            // (seg_idx, dist_m, attach_to_end, reverse_seg)
            for (i, seg) in segments.iter().enumerate() {
                if used[i] || seg.len() < 2 {
                    continue;
                }
                let s0 = seg[0];
                let s1 = *seg.last().unwrap();

                let candidates = [
                    (haversine_m(chain_end[1], chain_end[0], s0[1], s0[0]), true, false),
                    (haversine_m(chain_end[1], chain_end[0], s1[1], s1[0]), true, true),
                    (haversine_m(chain_start[1], chain_start[0], s1[1], s1[0]), false, false),
                    (haversine_m(chain_start[1], chain_start[0], s0[1], s0[0]), false, true),
                ];
                for (d, to_end, rev) in candidates {
                    if d <= max_gap_m
                        && best_match.is_none_or(|(_, best_d, _, _)| d < best_d)
                    {
                        best_match = Some((i, d, to_end, rev));
                    }
                }
            }

            let Some((idx, _, to_end, rev)) = best_match else {
                break;
            };
            used[idx] = true;
            let mut seg = segments[idx].clone();
            if rev {
                seg.reverse();
            }
            if to_end {
                // Avoid duplicate junction point
                let skip = usize::from(
                    haversine_m(chain_end[1], chain_end[0], seg[0][1], seg[0][0]) < 3.0,
                );
                chain.extend_from_slice(&seg[skip..]);
            } else {
                let drop_last = usize::from(
                    haversine_m(
                        seg.last().unwrap()[1],
                        seg.last().unwrap()[0],
                        chain_start[1],
                        chain_start[0],
                    ) < 3.0,
                );
                let prefix_len = seg.len().saturating_sub(drop_last);
                let mut combined = Vec::with_capacity(prefix_len + chain.len());
                combined.extend_from_slice(&seg[..prefix_len]);
                combined.extend_from_slice(&chain);
                chain = combined;
            }
        }

        chains.push(chain);
    }

    chains.sort_by(|a, b| {
        let la = polyline_length_m(a);
        let lb = polyline_length_m(b);
        lb.partial_cmp(&la).unwrap_or(std::cmp::Ordering::Equal)
    });
    chains
}

pub fn polyline_length_m(pts: &[[f64; 2]]) -> f64 {
    pts.windows(2)
        .map(|w| haversine_m(w[0][1], w[0][0], w[1][1], w[1][0]))
        .sum()
}

/// Computes realistic cumulative elevation gain (meters) along a GPS polyline using a 3.0 m
/// hysteresis deadband so minor DEM micro-noise doesn't artificially inflate climbing totals.
pub fn compute_smoothed_elevation_gain_m(
    pts: &[[f64; 2]],
    terrain: &dyn ElevationSurface,
) -> f64 {
    if pts.len() < 2 {
        return 0.0;
    }
    let mut gain_m = 0.0;
    let mut ref_z = terrain.elevation_m(pts[0][1], pts[0][0]);
    if !ref_z.is_finite() {
        return 0.0;
    }
    for p in &pts[1..] {
        let z = terrain.elevation_m(p[1], p[0]);
        if !z.is_finite() {
            continue;
        }
        let dz = z - ref_z;
        if dz >= 3.0 {
            gain_m += dz;
            ref_z = z;
        } else if dz <= -3.0 {
            ref_z = z;
        }
    }
    gain_m
}

fn is_utility_or_non_hiking_name(name: &str) -> bool {
    let low = name.to_lowercase();
    const BLOCKED: &[&str] = &[
        "parking",
        "walkway",
        "sidewalk",
        "campground",
        "corral",
        "stock trail",
        "service road",
        "driveway",
        "bike path",
        "boat dock",
        "picnic",
        "restroom",
        "amphitheater",
        "visitor center",
        "shuttle",
        "paved path",
        "footpath",
        "utility",
        "maintenance",
        "horse trail",
        "carriage",
        "loop road",
    ];
    BLOCKED.iter().any(|k| low.contains(k))
}

fn clean_trail_name(raw: &str) -> String {
    let trimmed = raw.trim();
    if let Some(base) = trimmed.strip_suffix(" Trl") {
        format!("{} Trail", base.trim())
    } else if let Some(base) = trimmed.strip_suffix(" Tr") {
        format!("{} Trail", base.trim())
    } else {
        trimmed.to_string()
    }
}

fn extract_coords_from_geometry(geom: &serde_json::Value) -> Vec<Vec<[f64; 2]>> {
    let gtype = geom.get("type").and_then(|v| v.as_str()).unwrap_or("");
    let Some(coords) = geom.get("coordinates").and_then(|v| v.as_array()) else {
        return Vec::new();
    };
    let parse_line = |arr: &[serde_json::Value]| -> Vec<[f64; 2]> {
        arr.iter()
            .filter_map(|pt| {
                let p = pt.as_array()?;
                let lon = p.first()?.as_f64()?;
                let lat = p.get(1)?.as_f64()?;
                if lat.is_finite() && lon.is_finite() {
                    Some([lon, lat])
                } else {
                    None
                }
            })
            .collect()
    };

    match gtype {
        "LineString" => {
            let line = parse_line(coords);
            if line.len() >= 2 {
                vec![line]
            } else {
                Vec::new()
            }
        }
        "MultiLineString" => coords
            .iter()
            .filter_map(|sub| sub.as_array())
            .map(|arr| parse_line(arr))
            .filter(|l| l.len() >= 2)
            .collect(),
        _ => Vec::new(),
    }
}

/// Fetches real USGS/OSM/TrailDB routes from a running `photoplanner-server` Edge API (`/v1/trails`).
pub fn fetch_trails_from_edge_api(
    base_url: &str,
    lat: f64,
    lon: f64,
    radius_km: f64,
) -> Option<Vec<TrailRouteRecord>> {
    let url = format!(
        "{}/v1/trails?lat={:.5}&lon={:.5}&radius_km={:.1}",
        base_url.trim_end_matches('/'),
        lat,
        lon,
        radius_km
    );
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(3))
        .timeout_read(Duration::from_secs(10))
        .build();
    let resp = agent.get(&url).set("User-Agent", UA).call().ok()?;
    let routes: Vec<TrailRouteRecord> = resp.into_json().ok()?;
    if routes.is_empty() {
        None
    } else {
        Some(routes)
    }
}

/// Fetches real, switchback-accurate official US hiking trails (NPS / USFS / BLM / State Parks)
/// from USGS The National Map Transportation Layer 37 within `radius_m` of `(lat, lon)`.
pub fn fetch_usgs_trails_near(
    lat: f64,
    lon: f64,
    radius_m: f64,
    terrain: Option<&dyn ElevationSurface>,
    cache_dir: &Path,
) -> Result<Vec<TrailRouteRecord>> {
    // USGS National Map covers all 50 US states + PR/territories
    if !(17.0..=72.0).contains(&lat) || !(-172.0..=-64.0).contains(&lon) {
        return Ok(Vec::new());
    }

    let rad = radius_m.clamp(2_000.0, 16_000.0);
    let cache_key = format!("usgs_trails_v3_{:.2}_{:.2}_{:.0}.json", lat, lon, rad);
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
                    if let Ok(mut routes) = serde_json::from_slice::<Vec<TrailRouteRecord>>(&bytes) {
                        // Refresh DEM elevation gain if cached without terrain and terrain is now available
                        if let Some(t) = terrain {
                            for r in &mut routes {
                                if r.elevation_gain_feet < 1.0 && r.geometry.len() >= 2 {
                                    let g_m = compute_smoothed_elevation_gain_m(&r.geometry, t);
                                    r.elevation_gain_feet = (g_m * 3.28084).round();
                                }
                            }
                        }
                        return Ok(routes);
                    }
                }
            }
        }
    }

    let dlat = rad / METERS_PER_DEG_LAT;
    let dlon = rad / meters_per_deg_lon(lat).max(100.0);
    let url = format!(
        "{}?geometry={:.5},{:.5},{:.5},{:.5}&geometryType=esriGeometryEnvelope&inSR=4326&spatialRel=esriSpatialRelIntersects&where=1%3D1&outFields=name,lengthmiles,primarytrailmaintainer,trailsurface,hikerpedestrian,trailtype,nationaltraildesignation&returnGeometry=true&outSR=4326&f=geojson&resultRecordCount=2000",
        USGS_TRAILS_URL,
        lon - dlon,
        lat - dlat,
        lon + dlon,
        lat + dlat
    );

    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(5))
        .timeout_read(Duration::from_secs(14))
        .build();

    let resp = agent
        .get(&url)
        .set("User-Agent", UA)
        .call()
        .map_err(|e| anyhow!("USGS National Map Trails request failed: {}", e))?;
    let json: serde_json::Value = resp
        .into_json()
        .map_err(|e| anyhow!("USGS Trails GeoJSON decode failed: {}", e))?;

    let routes = parse_usgs_trails_geojson(&json, lat, lon, terrain);

    let _ = fs::create_dir_all(cache_dir);
    if let Ok(serialized) = serde_json::to_vec(&routes) {
        let tmp = cache_dir.join(format!("{}.tmp.{}", cache_key, std::process::id()));
        if fs::write(&tmp, &serialized).is_ok() {
            let _ = fs::rename(&tmp, &cache_path);
        }
    }

    Ok(routes)
}

pub fn parse_usgs_trails_geojson(
    json: &serde_json::Value,
    center_lat: f64,
    center_lon: f64,
    terrain: Option<&dyn ElevationSurface>,
) -> Vec<TrailRouteRecord> {
    let Some(features) = json.get("features").and_then(|v| v.as_array()) else {
        return Vec::new();
    };

    struct GroupedTrail {
        display_name: String,
        agency: String,
        segments: Vec<Vec<[f64; 2]>>,
    }

    let mut groups: HashMap<String, GroupedTrail> = HashMap::new();
    let mut unnamed_segments: Vec<Vec<[f64; 2]>> = Vec::new();

    for feat in features {
        let Some(props) = feat.get("properties") else {
            continue;
        };
        if let Some(hiker) = props.get("hikerpedestrian").and_then(|v| v.as_str()) {
            if hiker.eq_ignore_ascii_case("no") || hiker.eq_ignore_ascii_case("n") {
                continue;
            }
        }
        let Some(geom) = feat.get("geometry") else {
            continue;
        };
        let segs = extract_coords_from_geometry(geom);
        if segs.is_empty() {
            continue;
        }

        let raw_name = props
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        if raw_name.len() < 3 {
            // Keep unnamed backcountry / spur trail segments so full park networks render cleanly
            unnamed_segments.extend(segs);
            continue;
        }
        if is_utility_or_non_hiking_name(raw_name) {
            continue;
        }

        let display_name = clean_trail_name(raw_name);
        let key = display_name.to_lowercase();
        let agency = props
            .get("primarytrailmaintainer")
            .and_then(|v| v.as_str())
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .unwrap_or("USGS")
            .to_string();

        let entry = groups.entry(key).or_insert_with(|| GroupedTrail {
            display_name,
            agency,
            segments: Vec::new(),
        });
        entry.segments.extend(segs);
    }

    let mut routes: Vec<(f64, TrailRouteRecord)> = Vec::new();
    let mut seq = 1i64;

    for (_, grp) in groups {
        let chains = stitch_connected_chains(grp.segments, 85.0);
        // Keep ALL meaningful stitched branches of each named trail (not just the single longest!)
        for (branch_idx, chain) in chains.into_iter().take(6).enumerate() {
            let dist_m = polyline_length_m(&chain);
            let dist_mi = dist_m / 1609.344;
            let min_mi = if branch_idx == 0 { 0.15 } else { 0.25 };
            if dist_mi < min_mi || chain.len() < 2 {
                continue;
            }

            let min_dist_to_center_m = chain
                .iter()
                .map(|p| haversine_m(center_lat, center_lon, p[1], p[0]))
                .fold(f64::INFINITY, f64::min);

            let gain_ft = terrain
                .map(|t| (compute_smoothed_elevation_gain_m(&chain, t) * 3.28084).round())
                .unwrap_or(0.0);

            let th = chain[0];
            let route_type = match grp.agency.as_str() {
                "NPS" | "USFS" | "BLM" | "FWS" => format!("USGS · {}", grp.agency),
                _ => "USGS Trail".to_string(),
            };
            let branch_name = if branch_idx == 0 {
                grp.display_name.clone()
            } else {
                format!("{} (Branch {})", grp.display_name, branch_idx + 1)
            };

            let rank_score = (dist_mi.min(10.0) * 14.0)
                - (min_dist_to_center_m / 450.0)
                - (branch_idx as f64 * 4.0);

            routes.push((
                rank_score,
                TrailRouteRecord {
                    id: 700_000 + seq,
                    name: branch_name,
                    route_type,
                    trailhead_id: format!("USGS_{}", seq),
                    trailhead_name: "Official Trailhead".to_string(),
                    trailhead_lat: th[1],
                    trailhead_lon: th[0],
                    distance_miles: (dist_mi * 10.0).round() / 10.0,
                    elevation_gain_feet: gain_ft,
                    geometry: chain,
                    landmarks: Vec::new(),
                    trailhead_verified: false,
                    parking_lat: None,
                    parking_lon: None,
                    estimated_hike_minutes: None,
                },
            ));
            seq += 1;
        }
    }

    // Stitch & include substantial unnamed spur/connector trails (up to 35 chains >= 0.25 mi)
    if !unnamed_segments.is_empty() {
        let unnamed_chains = stitch_connected_chains(unnamed_segments, 65.0);
        for (idx, chain) in unnamed_chains.into_iter().take(35).enumerate() {
            let dist_mi = polyline_length_m(&chain) / 1609.344;
            if dist_mi < 0.25 || chain.len() < 3 {
                continue;
            }
            let min_dist_to_center_m = chain
                .iter()
                .map(|p| haversine_m(center_lat, center_lon, p[1], p[0]))
                .fold(f64::INFINITY, f64::min);
            let gain_ft = terrain
                .map(|t| (compute_smoothed_elevation_gain_m(&chain, t) * 3.28084).round())
                .unwrap_or(0.0);
            let th = chain[0];
            let rank_score = (dist_mi.min(6.0) * 6.0) - (min_dist_to_center_m / 450.0) - 25.0;
            routes.push((
                rank_score,
                TrailRouteRecord {
                    id: 750_000 + seq,
                    name: format!("Backcountry Connector #{}", idx + 1),
                    route_type: "USGS Trail".to_string(),
                    trailhead_id: format!("USGS_CONN_{}", seq),
                    trailhead_name: "Trail Junction".to_string(),
                    trailhead_lat: th[1],
                    trailhead_lon: th[0],
                    distance_miles: (dist_mi * 10.0).round() / 10.0,
                    elevation_gain_feet: gain_ft,
                    geometry: chain,
                    landmarks: Vec::new(),
                    trailhead_verified: false,
                    parking_lat: None,
                    parking_lon: None,
                    estimated_hike_minutes: None,
                },
            ));
            seq += 1;
        }
    }

    routes.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    routes.into_iter().take(140).map(|(_, r)| r).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_stitch_connected_chains_merges_and_reverses_without_jumping() {
        // Segment A: west -> middle
        let seg_a = vec![[-119.5800, 37.7200], [-119.5750, 37.7220]];
        // Segment B: east -> middle (reversed!)
        let seg_b = vec![[-119.5700, 37.7240], [-119.5750, 37.7220]];
        // Segment C: far away across a canyon (should stay separate!)
        let seg_c = vec![[-119.5200, 37.7500], [-119.5150, 37.7520]];

        let chains = stitch_connected_chains(vec![seg_a, seg_b, seg_c], 75.0);
        assert_eq!(chains.len(), 2);
        assert_eq!(chains[0].len(), 3); // stitched A + rev(B) cleanly with deduped junction
        assert!((chains[0][0][0] - (-119.5800)).abs() < 1e-4);
        assert!((chains[0][2][0] - (-119.5700)).abs() < 1e-4);
    }

    #[test]
    fn test_parse_usgs_geojson_filters_utility_and_stitches() {
        let sample = serde_json::json!({
            "features": [
                {
                    "properties": {
                        "name": "Pohono Trl",
                        "primarytrailmaintainer": "NPS",
                        "hikerpedestrian": "Yes"
                    },
                    "geometry": {
                        "type": "LineString",
                        "coordinates": [
                            [-119.600, 37.710],
                            [-119.595, 37.713],
                            [-119.590, 37.716]
                        ]
                    }
                },
                {
                    "properties": {
                        "name": "Pohono Trail",
                        "primarytrailmaintainer": "NPS",
                        "hikerpedestrian": "Yes"
                    },
                    "geometry": {
                        "type": "LineString",
                        "coordinates": [
                            [-119.590, 37.716],
                            [-119.585, 37.719],
                            [-119.580, 37.722]
                        ]
                    }
                },
                {
                    "properties": {
                        "name": "Visitor Center Parking Walkways",
                        "primarytrailmaintainer": "NPS",
                        "hikerpedestrian": "Yes"
                    },
                    "geometry": {
                        "type": "LineString",
                        "coordinates": [
                            [-119.590, 37.745],
                            [-119.580, 37.746],
                            [-119.570, 37.747],
                            [-119.560, 37.748]
                        ]
                    }
                }
            ]
        });
        let routes = parse_usgs_trails_geojson(&sample, 37.72, -119.59, None);
        assert_eq!(routes.len(), 1);
        assert_eq!(routes[0].name, "Pohono Trail");
        assert_eq!(routes[0].route_type, "USGS · NPS");
        assert_eq!(routes[0].geometry.len(), 5);
        assert!(routes[0].distance_miles > 1.2);
    }
}
