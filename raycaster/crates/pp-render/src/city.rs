//! 3D City Features, Iconic Architectural Landmarks & Extruded OSM Skyline Builder (`pp-render`).
//!
//! Renders geodetically anchored 3D structures directly on top of the terrain DEM using the exact
//! same sun/shadow, direct-vs-diffuse cloud scattering, marine fog, and aerial perspective shaders:
//! - **Golden Gate Bridge** (exact WGS84 towers at 227 m ASL, stepped Art Deco portals, parabolic
//!   main suspension cables, suspender hangers, approach viaducts, and International Orange steel).
//! - **San Francisco Skyline Heroes** (Salesforce Tower, Transamerica Pyramid, Sutro Tower, Coit
//!   Tower, Bay Bridge western suspension span, Alcatraz, plus curated Downtown/SoMa cluster).
//! - **Automatic Real 3D OSM Buildings** (`fetch_osm_buildings_cached`) for ANY city via Overpass
//!   API with local disk caching, cleanly extruding real building footprints onto terrain elevation.

use crate::terrain_data::TerrainSceneData;
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::time::{Duration, SystemTime};

const METERS_PER_DEG_LAT: f64 = 111_132.92;

fn meters_per_deg_lon(lat_deg: f64) -> f64 {
    111_319.49 * lat_deg.to_radians().cos().abs().max(0.05)
}

/// GPU vertex for 3D architectural landmarks, bridges, and extruded city buildings.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct LandmarkVertex {
    /// World coordinates: `[east_m, elev_asl_m, -north_m]`
    pub pos: [f32; 3],
    /// Outward surface normal
    pub normal: [f32; 3],
    /// Linear RGB albedo + `a` = material hint (`0.0` matte concrete/stone, `0.45` painted steel, `0.95` reflective glass)
    pub color: [f32; 4],
}

/// Cached real-world building footprint fetched from OpenStreetMap Overpass.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OsmBuildingFootprint {
    /// Polygon ring in `(lat, lon)` degrees (counter-clockwise or clockwise; auto-oriented)
    pub ring: Vec<(f64, f64)>,
    /// Total building height in meters above ground
    pub height_m: f32,
    /// Optional style hint (`"glass"`, `"concrete"`, `"brick"`, `"tower"`)
    #[serde(default)]
    pub style: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedBuildingsFile {
    lat: f64,
    lon: f64,
    buildings: Vec<OsmBuildingFootprint>,
}

pub fn default_buildings_cache_dir() -> PathBuf {
    let base = std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
        .unwrap_or_else(|| PathBuf::from("/tmp"));
    base.join("photoplanner").join("buildings_cache")
}

/// Fetches major 3D building footprints (`height` or `building:levels >= 4`) within `radius_m`
/// of `(lat, lon)` from OSM Overpass with 14-day local disk caching. Non-fatal on network errors.
pub fn fetch_osm_buildings_cached(lat: f64, lon: f64, radius_m: f64) -> Vec<OsmBuildingFootprint> {
    let cache_dir = default_buildings_cache_dir();
    let _ = std::fs::create_dir_all(&cache_dir);
    let key = format!(
        "bldg_{:.2}_{:.2}_{:.0}.json",
        lat,
        lon,
        radius_m.clamp(1500.0, 14000.0)
    );
    let path = cache_dir.join(key);

    if let Ok(meta) = std::fs::metadata(&path) {
        if let Ok(mtime) = meta.modified() {
            if SystemTime::now()
                .duration_since(mtime)
                .unwrap_or(Duration::from_secs(0))
                < Duration::from_secs(14 * 86400)
            {
                if let Ok(raw) = std::fs::read_to_string(&path) {
                    if let Ok(parsed) = serde_json::from_str::<CachedBuildingsFile>(&raw) {
                        return parsed.buildings;
                    }
                }
            }
        }
    }

    let r = radius_m.clamp(2000.0, 10000.0);
    // Focus on visually prominent skyline buildings (>= 4 stories or explicit height) so payload stays fast & clean!
    let query = format!(
        "[out:json][timeout:14];(\
         way[\"building\"][\"height\"](around:{r:.0},{lat:.5},{lon:.5});\
         way[\"building\"][\"building:levels\"~\"^([4-9]|[1-9][0-9])$\"](around:{r:.0},{lat:.5},{lon:.5});\
         );out body geom 900;"
    );

    let endpoints = [
        "https://overpass-api.de/api/interpreter",
        "https://overpass.kumi.systems/api/interpreter",
    ];
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(6))
        .timeout_read(Duration::from_secs(14))
        .build();

    let mut buildings = Vec::new();
    let mut fetched_ok = false;

    for ep in endpoints {
        let resp = agent
            .post(ep)
            .set("User-Agent", "PhotoPlannerDesktop/0.4")
            .send_form(&[("data", query.as_str())]);
        let Ok(r_ok) = resp else {
            continue;
        };
        let Ok(body) = r_ok.into_string() else {
            continue;
        };
        let Ok(val) = serde_json::from_str::<serde_json::Value>(&body) else {
            continue;
        };
        if let Some(elems) = val.get("elements").and_then(|e| e.as_array()) {
            for el in elems {
                let Some(geom) = el.get("geometry").and_then(|g| g.as_array()) else {
                    continue;
                };
                if geom.len() < 3 || geom.len() > 48 {
                    continue;
                }
                let tags = el.get("tags");
                let height_m = parse_osm_height_m(tags);
                if height_m < 12.0 {
                    continue;
                }
                let mut ring = Vec::with_capacity(geom.len());
                for pt in geom {
                    if let (Some(la), Some(lo)) = (
                        pt.get("lat").and_then(|v| v.as_f64()),
                        pt.get("lon").and_then(|v| v.as_f64()),
                    ) {
                        ring.push((la, lo));
                    }
                }
                if ring.len() >= 3 {
                    // Remove closing duplicate if present
                    if ring.first() == ring.last() {
                        ring.pop();
                    }
                    if ring.len() >= 3 {
                        let mat = tags
                            .and_then(|t| t.get("building:material").or_else(|| t.get("building")))
                            .and_then(|v| v.as_str())
                            .unwrap_or("");
                        let style = if mat.contains("glass") || height_m >= 75.0 {
                            "glass"
                        } else if mat.contains("brick") {
                            "brick"
                        } else {
                            "concrete"
                        }
                        .to_string();
                        buildings.push(OsmBuildingFootprint {
                            ring,
                            height_m: height_m.clamp(12.0, 480.0),
                            style,
                        });
                    }
                }
            }
            fetched_ok = true;
            break;
        }
    }

    if fetched_ok {
        let cached = CachedBuildingsFile {
            lat,
            lon,
            buildings: buildings.clone(),
        };
        if let Ok(json) = serde_json::to_string(&cached) {
            let _ = std::fs::write(&path, json);
        }
    }

    buildings
}

fn parse_osm_height_m(tags: Option<&serde_json::Value>) -> f32 {
    let Some(t) = tags else {
        return 0.0;
    };
    if let Some(h_str) = t.get("height").and_then(|v| v.as_str()) {
        let s = h_str.trim().to_lowercase();
        let num_part: String = s
            .chars()
            .take_while(|c| c.is_ascii_digit() || *c == '.')
            .collect();
        if let Ok(val) = num_part.parse::<f32>() {
            if s.contains("ft") || s.contains('\'') {
                return val * 0.3048;
            }
            return val;
        }
    }
    if let Some(lv_str) = t.get("building:levels").and_then(|v| v.as_str()) {
        if let Ok(lv) = lv_str.trim().parse::<f32>() {
            return lv * 3.6;
        }
    }
    0.0
}

/// Builds the complete 3D architectural & city landmark mesh for the active terrain scene.
/// Includes precision hero landmarks (Golden Gate Bridge, SF skyline icons) whenever inside
/// the scene viewport, plus any extruded real OSM building footprints.
pub fn build_city_landmarks_mesh(
    scene: &TerrainSceneData,
    osm_buildings: &[OsmBuildingFootprint],
) -> Vec<LandmarkVertex> {
    let mut verts = Vec::with_capacity(8192);
    let m_per_lon = meters_per_deg_lon(scene.origin_lat);
    let half_span = scene.span_m as f32 * 0.485;

    let to_world_xz = |lat: f64, lon: f64| -> (f32, f32) {
        let e = ((lon - scene.origin_lon) * m_per_lon) as f32;
        let n = ((lat - scene.origin_lat) * METERS_PER_DEG_LAT) as f32;
        (e, n)
    };
    let in_bounds = |e: f32, n: f32| -> bool { e.abs() <= half_span && n.abs() <= half_span };

    // 1. Hero Landmark: Golden Gate Bridge (exact WGS84 geometry!)
    let (ggb_e, ggb_n) = to_world_xz(37.8199, -122.4783);
    if e_n_within(ggb_e, ggb_n, half_span + 1200.0) {
        append_golden_gate_bridge(&mut verts, scene, m_per_lon);
    }

    // 2. Hero Landmarks: San Francisco Skyline Icons & Bay Bridge
    let (sf_e, sf_n) = to_world_xz(37.7910, -122.4010);
    if e_n_within(sf_e, sf_n, half_span + 1500.0) {
        append_sf_skyline_heroes(&mut verts, scene, m_per_lon, half_span, osm_buildings.len() < 40);
    }

    // 3. Hero Landmark: Sutro Tower (atop Mt. Sutro, unmistakable SF sunset silhouette!)
    let (sutro_e, sutro_n) = to_world_xz(37.7552, -122.4528);
    if in_bounds(sutro_e, sutro_n) {
        let base_y = scene.sample_elev_m(sutro_e as f64, sutro_n as f64);
        append_sutro_tower(&mut verts, Vec3::new(sutro_e, base_y, -sutro_n));
    }

    // 4. Real Extruded OSM City Buildings (works in SF, Seattle, NYC, Denver, anywhere!)
    for (idx, b) in osm_buildings.iter().enumerate() {
        if b.ring.len() < 3 {
            continue;
        }
        let mut pts_xz: Vec<(f32, f32)> = Vec::with_capacity(b.ring.len());
        let mut cx = 0.0_f32;
        let mut cn = 0.0_f32;
        let mut inside_any = false;
        for &(la, lo) in &b.ring {
            let (e, n) = to_world_xz(la, lo);
            cx += e;
            cn += n;
            if in_bounds(e, n) {
                inside_any = true;
            }
            pts_xz.push((e, n));
        }
        if !inside_any {
            continue;
        }
        cx /= pts_xz.len() as f32;
        cn /= pts_xz.len() as f32;
        // Skip duplicate boxes right on top of hand-crafted hero spires (Salesforce / Transamerica)
        let d_sf = ((cx - sf_e).powi(2) + (cn - sf_n).powi(2)).sqrt();
        if d_sf < 1800.0 && b.height_m > 220.0 {
            let (st_e, st_n) = to_world_xz(37.7897, -122.3972);
            let (tp_e, tp_n) = to_world_xz(37.7952, -122.4028);
            if ((cx - st_e).powi(2) + (cn - st_n).powi(2)).sqrt() < 55.0
                || ((cx - tp_e).powi(2) + (cn - tp_n).powi(2)).sqrt() < 55.0
            {
                continue;
            }
        }

        let ground_y = scene.sample_elev_m(cx as f64, cn as f64) - 2.0;
        let top_y = ground_y + b.height_m + 2.0;
        let tint_j = ((idx * 37) % 11) as f32 / 11.0;
        let (wall_col, roof_col) = match b.style.as_str() {
            "glass" => (
                [0.24 + tint_j * 0.08, 0.30 + tint_j * 0.08, 0.38 + tint_j * 0.08, 0.92],
                [0.22, 0.25, 0.29, 0.20],
            ),
            "brick" => (
                [0.42 + tint_j * 0.07, 0.24 + tint_j * 0.05, 0.19 + tint_j * 0.04, 0.10],
                [0.26, 0.25, 0.24, 0.08],
            ),
            _ => (
                [0.44 + tint_j * 0.12, 0.43 + tint_j * 0.11, 0.41 + tint_j * 0.10, 0.24],
                [0.32, 0.33, 0.34, 0.10],
            ),
        };
        extrude_polygon(&mut verts, &pts_xz, ground_y, top_y, wall_col, roof_col);
    }

    verts
}

fn e_n_within(e: f32, n: f32, limit: f32) -> bool {
    e.abs() <= limit && n.abs() <= limit
}

/// Precision-crafted 3D Golden Gate Bridge in exact WGS84 coordinates.
/// International Orange steel towers (227 m ASL), Art Deco horizontal portals, parabolic
/// main suspension cables, vertical suspender hangers, stiffening truss, and asphalt deck!
fn append_golden_gate_bridge(
    verts: &mut Vec<LandmarkVertex>,
    scene: &TerrainSceneData,
    m_per_lon: f64,
) {
    let to_xz = |lat: f64, lon: f64| -> Vec3 {
        let e = ((lon - scene.origin_lon) * m_per_lon) as f32;
        let n = ((lat - scene.origin_lat) * METERS_PER_DEG_LAT) as f32;
        Vec3::new(e, 0.0, -n)
    };

    // Exact WGS84 tower & anchorage coordinates (main span = 1,280 m, side spans = 343 m)
    let p_south_tower = to_xz(37.8141, -122.4778);
    let p_north_tower = to_xz(37.8256, -122.4792);
    let span_vec = p_north_tower - p_south_tower;
    let main_span = span_vec.length().max(100.0);
    let fwd = span_vec / main_span; // South -> North along bridge centerline
    let right = Vec3::new(-fwd.z, 0.0, fwd.x).normalize(); // East transverse across bridge

    let side_span = 343.0_f32;
    let approach_s = 280.0_f32;
    let approach_n = 240.0_f32;

    // Linear RGB colors (tonemapped via ACES in landmarks.wgsl)
    let intl_orange = [0.64, 0.115, 0.045, 0.48]; // Signature International Orange steel
    let intl_orange_dark = [0.46, 0.082, 0.032, 0.45]; // Truss underside / shaded struts
    let asphalt = [0.095, 0.10, 0.11, 0.12]; // Roadway deck surface
    let concrete = [0.48, 0.47, 0.44, 0.08]; // Concrete piers & anchorages
    let cable_col = [0.68, 0.145, 0.058, 0.55]; // Main suspension cables (International Orange)

    let deck_y_mid = 69.0_f32;
    let deck_y_tower = 67.0_f32;
    let deck_y_anch = 63.0_f32;
    let deck_half_w = 13.8_f32; // 27.6 m total deck width
    let tower_top_y = 227.4_f32; // 746 ft ASL!
    let cable_half_w = 13.7_f32;

    // Helper: road deck elevation at longitudinal coordinate `s` where 0 = South Tower, main_span = North Tower
    let deck_y_at = |s: f32| -> f32 {
        if s >= 0.0 && s <= main_span {
            let u = (s / main_span) * 2.0 - 1.0; // -1..+1
            deck_y_mid - (deck_y_mid - deck_y_tower) * u * u
        } else if s < 0.0 {
            let t = (-s / side_span).clamp(0.0, 1.0);
            deck_y_tower + (deck_y_anch - deck_y_tower) * t
        } else {
            let t = ((s - main_span) / side_span).clamp(0.0, 1.0);
            deck_y_tower + (deck_y_anch - deck_y_tower) * t
        }
    };

    // Helper: parabolic main cable elevation at longitudinal coordinate `s`
    let cable_y_at = |s: f32| -> f32 {
        if s >= 0.0 && s <= main_span {
            let u = (s / main_span) * 2.0 - 1.0; // -1..+1
            let sag_low = deck_y_mid + 3.5;
            sag_low + (tower_top_y - sag_low) * u * u
        } else if s < 0.0 {
            let t = (-s / side_span).clamp(0.0, 1.0);
            // Parabolic backstay dipping gently toward anchorage
            tower_top_y * (1.0 - t).powf(1.45) + (deck_y_anch + 3.0) * (1.0 - (1.0 - t).powf(1.45))
        } else {
            let t = ((s - main_span) / side_span).clamp(0.0, 1.0);
            tower_top_y * (1.0 - t).powf(1.45) + (deck_y_anch + 3.0) * (1.0 - (1.0 - t).powf(1.45))
        }
    };

    // A. Concrete Pier Bases & Anchorages
    for &t_s in &[0.0_f32, main_span] {
        let base_c = p_south_tower + fwd * t_s;
        push_oriented_box(
            verts,
            base_c + Vec3::Y * 5.0,
            fwd,
            right,
            18.0,
            20.0,
            46.0,
            concrete,
        );
        // Stepped Art Deco Steel Towers (Twin legs + 4 horizontal portal struts above deck + 2 below!)
        let tiers: [(f32, f32, f32, f32); 4] = [
            (14.0, 74.0, 10.2, 10.6),
            (74.0, 128.0, 8.8, 9.2),
            (128.0, 178.0, 7.6, 8.0),
            (178.0, tower_top_y, 6.4, 6.8),
        ];
        for &(y0, y1, len_f, wid_r) in &tiers {
            let ym = 0.5 * (y0 + y1);
            let h = y1 - y0;
            for &side in &[-1.0_f32, 1.0_f32] {
                let leg_c = base_c + right * (side * cable_half_w) + Vec3::Y * ym;
                push_oriented_box(verts, leg_c, fwd, right, len_f, h, wid_r, intl_orange);
            }
        }
        // Horizontal Art Deco portal struts connecting the twin tower legs!
        for &(sy, sh, sf) in &[
            (28.0_f32, 5.2_f32, 6.5_f32),
            (54.0, 5.8, 7.0),
            (104.0, 7.2, 6.8),
            (144.0, 6.8, 6.2),
            (182.0, 6.4, 5.8),
            (217.0, 7.8, 6.0),
        ] {
            push_oriented_box(
                verts,
                base_c + Vec3::Y * sy,
                fwd,
                right,
                sf,
                sh,
                cable_half_w * 2.0 - 2.0,
                intl_orange,
            );
        }
        // Art Deco tower crown caps
        for &side in &[-1.0_f32, 1.0_f32] {
            let cap_c = base_c + right * (side * cable_half_w) + Vec3::Y * (tower_top_y + 2.2);
            push_oriented_box(verts, cap_c, fwd, right, 7.8, 4.4, 7.6, intl_orange);
        }
    }

    // Concrete Anchorages (South Fort Point & North Marin pylons)
    for &anch_s in &[-side_span, main_span + side_span] {
        let ac = p_south_tower + fwd * anch_s;
        let gy = scene.sample_elev_m(ac.x as f64, -ac.z as f64).min(deck_y_anch - 8.0);
        let top = deck_y_anch + 16.0;
        let h = (top - gy).max(20.0);
        push_oriented_box(
            verts,
            ac + Vec3::Y * (gy + h * 0.5),
            fwd,
            right,
            26.0,
            h,
            38.0,
            concrete,
        );
    }

    // B. Roadway Deck, International Orange Stiffening Truss, and Approach Viaducts
    let s_min = -side_span - approach_s;
    let s_max = main_span + side_span + approach_n;
    let deck_segs = 52;
    let ds_deck = (s_max - s_min) / deck_segs as f32;
    for i in 0..deck_segs {
        let s0 = s_min + i as f32 * ds_deck;
        let s1 = s0 + ds_deck;
        let sm = 0.5 * (s0 + s1);
        let ym = deck_y_at(sm);
        let c = p_south_tower + fwd * sm;
        // Stiffening steel truss beneath deck
        push_oriented_box(
            verts,
            c + Vec3::Y * (ym - 4.0),
            fwd,
            right,
            ds_deck + 1.0,
            7.4,
            deck_half_w * 2.0 - 1.2,
            intl_orange_dark,
        );
        // Dark asphalt road surface
        push_oriented_box(
            verts,
            c + Vec3::Y * (ym + 0.5),
            fwd,
            right,
            ds_deck + 1.0,
            1.6,
            deck_half_w * 2.0,
            asphalt,
        );
        // Bright International Orange exterior guardrail girders on both edges
        for &side in &[-1.0_f32, 1.0_f32] {
            push_oriented_box(
                verts,
                c + right * (side * (deck_half_w + 0.4)) + Vec3::Y * (ym + 1.6),
                fwd,
                right,
                ds_deck + 1.0,
                2.8,
                1.4,
                intl_orange,
            );
        }
    }

    // C. Twin Parabolic Main Suspension Cables + Vertical Suspender Hangers
    let cable_segs = 56;
    let s_c0 = -side_span;
    let s_c1 = main_span + side_span;
    let ds_c = (s_c1 - s_c0) / cable_segs as f32;
    for &side in &[-1.0_f32, 1.0_f32] {
        let lat_off = right * (side * cable_half_w);
        for i in 0..cable_segs {
            let s0 = s_c0 + i as f32 * ds_c;
            let s1 = s0 + ds_c;
            let p0 = p_south_tower + fwd * s0 + lat_off + Vec3::Y * cable_y_at(s0);
            let p1 = p_south_tower + fwd * s1 + lat_off + Vec3::Y * cable_y_at(s1);
            push_beam(verts, p0, p1, 1.55, cable_col);

            // Vertical suspender cable every segment (skipping right on tower legs)
            let sm = 0.5 * (s0 + s1);
            if sm.abs() > 26.0 && (sm - main_span).abs() > 26.0 {
                let yc = cable_y_at(sm);
                let yd = deck_y_at(sm);
                if yc > yd + 4.0 {
                    let top_p = p_south_tower + fwd * sm + lat_off + Vec3::Y * yc;
                    let bot_p = p_south_tower + fwd * sm + lat_off + Vec3::Y * yd;
                    push_beam(verts, bot_p, top_p, 0.52, intl_orange);
                }
            }
        }
    }

    // D. Fort Point Historic Steel Arch (97 m span carrying the south viaduct over Civil War-era Fort Point!)
    let arch_s0 = -side_span - 118.0;
    let arch_s1 = -side_span - 16.0;
    let arch_mid = 0.5 * (arch_s0 + arch_s1);
    let arch_half = 0.5 * (arch_s1 - arch_s0);
    let arch_segs = 14usize;
    let ds_arch = (arch_s1 - arch_s0) / arch_segs as f32;
    let arch_base_y = 6.0_f32;
    let arch_crown_y = deck_y_anch - 8.5;
    for &side in &[-1.0_f32, 1.0_f32] {
        let lat_off = right * (side * (deck_half_w - 1.2));
        for i in 0..arch_segs {
            let s0 = arch_s0 + i as f32 * ds_arch;
            let s1 = s0 + ds_arch;
            let u0 = ((s0 - arch_mid) / arch_half).clamp(-1.0, 1.0);
            let u1 = ((s1 - arch_mid) / arch_half).clamp(-1.0, 1.0);
            let y0 = arch_base_y + (arch_crown_y - arch_base_y) * (1.0 - u0 * u0);
            let y1 = arch_base_y + (arch_crown_y - arch_base_y) * (1.0 - u1 * u1);
            let p0 = p_south_tower + fwd * s0 + lat_off + Vec3::Y * y0;
            let p1 = p_south_tower + fwd * s1 + lat_off + Vec3::Y * y1;
            push_beam(verts, p0, p1, 1.45, intl_orange_dark);

            // Vertical spandrel struts connecting the steel arch up to the viaduct deck
            if i > 0 && i < arch_segs && i % 2 == 0 {
                let yd = deck_y_at(s0) - 4.0;
                if yd > y0 + 2.5 {
                    let p_top = p_south_tower + fwd * s0 + lat_off + Vec3::Y * yd;
                    push_beam(verts, p0, p_top, 0.85, intl_orange);
                }
            }
        }
    }
    // Historic brick Fort Point masonry bastion right beneath the steel arch
    let fort_c = p_south_tower + fwd * arch_mid + Vec3::Y * 11.0;
    let brick = [0.46, 0.24, 0.17, 0.14];
    push_oriented_box(verts, fort_c, fwd, right, 54.0, 18.0, 44.0, brick);
}

/// Iconic San Francisco Skyline landmarks (Salesforce Tower, Transamerica Pyramid, Coit Tower,
/// Alcatraz Island, Bay Bridge Western Span, plus curated Downtown skyline cluster if OSM isn't loaded yet).
fn append_sf_skyline_heroes(
    verts: &mut Vec<LandmarkVertex>,
    scene: &TerrainSceneData,
    m_per_lon: f64,
    half_span: f32,
    include_fallback_cluster: bool,
) {
    let to_world = |lat: f64, lon: f64| -> Option<Vec3> {
        let e = ((lon - scene.origin_lon) * m_per_lon) as f32;
        let n = ((lat - scene.origin_lat) * METERS_PER_DEG_LAT) as f32;
        if e.abs() > half_span || n.abs() > half_span {
            return None;
        }
        let y = scene.sample_elev_m(e as f64, n as f64);
        Some(Vec3::new(e, y, -n))
    };

    // 1. Salesforce Tower (326 m tapered silvery-blue glass obelisk)
    if let Some(p) = to_world(37.7897, -122.3972) {
        let glass = [0.34, 0.44, 0.56, 0.96];
        let crown = [0.58, 0.66, 0.76, 0.92];
        push_tapered_prism(verts, p - Vec3::Y * 3.0, 265.0, 31.0, 25.0, 12, glass);
        push_tapered_prism(verts, p + Vec3::Y * 262.0, 64.0, 25.0, 10.0, 12, crown);
    }

    // 2. Transamerica Pyramid (260 m iconic white quartz 4-sided pyramid + twin elevator wings!)
    if let Some(p) = to_world(37.7952, -122.4028) {
        let quartz = [0.74, 0.72, 0.68, 0.30];
        let spire = [0.82, 0.84, 0.88, 0.72];
        push_tapered_prism(verts, p - Vec3::Y * 3.0, 200.0, 28.0, 5.5, 4, quartz);
        push_tapered_prism(verts, p + Vec3::Y * 197.0, 63.0, 5.5, 0.6, 4, spire);
        // Signature East/West vertical elevator wings
        push_oriented_box(
            verts,
            p + Vec3::new(15.0, 74.0, 0.0),
            Vec3::Z,
            Vec3::X,
            12.0,
            148.0,
            11.0,
            quartz,
        );
        push_oriented_box(
            verts,
            p + Vec3::new(-15.0, 74.0, 0.0),
            Vec3::Z,
            Vec3::X,
            12.0,
            148.0,
            11.0,
            quartz,
        );
    }

    // 3. Coit Tower (64 m white Art Deco cylinder atop Telegraph Hill)
    if let Some(p) = to_world(37.8024, -122.4058) {
        let stucco = [0.76, 0.74, 0.69, 0.12];
        push_tapered_prism(verts, p - Vec3::Y * 2.0, 64.0, 10.5, 9.2, 10, stucco);
    }

    // 3b. Alcatraz Island Cellhouse, Water Tower, and Lighthouse (37.8270, -122.4230)
    if let Some(p) = to_world(37.8270, -122.4230) {
        let concrete_alcatraz = [0.64, 0.61, 0.56, 0.14];
        let lighthouse_white = [0.84, 0.82, 0.78, 0.22];
        let water_tank = [0.52, 0.54, 0.56, 0.35];
        let base_y = p.y.max(24.0);
        let island_c = Vec3::new(p.x, base_y, p.z);
        let fwd_alc = Vec3::new(-0.78, 0.0, -0.62).normalize();
        let right_alc = Vec3::new(-fwd_alc.z, 0.0, fwd_alc.x);
        // Main Cellhouse block along the island crest
        push_oriented_box(
            verts,
            island_c + Vec3::Y * 10.0,
            fwd_alc,
            right_alc,
            148.0,
            22.0,
            34.0,
            concrete_alcatraz,
        );
        // Iconic 26 m white octagonal Alcatraz Lighthouse south of cellhouse
        let lh_base = island_c - fwd_alc * 58.0 + right_alc * 16.0;
        push_tapered_prism(verts, lh_base, 28.0, 4.6, 3.2, 8, lighthouse_white);
        // Historic Water Tower on the northwest end
        let wt_base = island_c + fwd_alc * 64.0 - right_alc * 14.0;
        push_tapered_prism(verts, wt_base + Vec3::Y * 14.0, 14.0, 6.2, 6.2, 10, water_tank);
        push_beam(verts, wt_base, wt_base + Vec3::Y * 15.0, 2.2, water_tank);
    }

    // 4. Bay Bridge Western Suspension Towers & Deck (if inside viewport)
    if let (Some(p_sf), Some(p_ybi)) = (
        to_world(37.7893, -122.3880),
        to_world(37.8082, -122.3652),
    ) {
        let silver = [0.58, 0.61, 0.65, 0.55];
        let deck_c = [0.18, 0.19, 0.21, 0.20];
        let p0 = Vec3::new(p_sf.x, 0.0, p_sf.z);
        let p1 = Vec3::new(p_ybi.x, 0.0, p_ybi.z);
        let span_v = p1 - p0;
        let span_len = span_v.length().max(100.0);
        let fwd = span_v / span_len;
        let right = Vec3::new(-fwd.z, 0.0, fwd.x).normalize();

        // Continuous roadway deck
        push_oriented_box(
            verts,
            0.5 * (p0 + p1) + Vec3::Y * 62.0,
            fwd,
            right,
            span_len,
            9.0,
            24.0,
            deck_c,
        );
        // 4 iconic silver steel suspension towers + center anchorage
        for &frac in &[0.14_f32, 0.38, 0.62, 0.86] {
            let tc = p0 + fwd * (span_len * frac);
            for &side in &[-1.0_f32, 1.0_f32] {
                push_oriented_box(
                    verts,
                    tc + right * (side * 12.0) + Vec3::Y * 80.0,
                    fwd,
                    right,
                    7.5,
                    160.0,
                    7.0,
                    silver,
                );
            }
            push_oriented_box(verts, tc + Vec3::Y * 150.0, fwd, right, 6.0, 7.0, 24.0, silver);
            push_oriented_box(verts, tc + Vec3::Y * 108.0, fwd, right, 6.0, 6.0, 24.0, silver);
        }
    }

    // 5. Curated Downtown SF / Financial District / SoMa skyline cluster fallback (instant on frame 0!)
    if include_fallback_cluster {
        // (lat, lon, width_m, depth_m, height_m, is_glass)
        const SF_TOWERS: &[(f64, f64, f32, f32, f32, bool)] = &[
            (37.7924, -122.4038, 48.0, 42.0, 237.0, false), // 555 California St
            (37.7897, -122.3953, 38.0, 36.0, 245.0, true),  // 181 Fremont
            (37.7905, -122.3962, 42.0, 38.0, 197.0, true),  // Millennium Tower
            (37.7885, -122.3992, 44.0, 38.0, 185.0, true),  // One Rincon / SoMa
            (37.7859, -122.3921, 36.0, 34.0, 195.0, true),  // One Rincon Hill South
            (37.7866, -122.3915, 34.0, 34.0, 165.0, true),  // Harrison Tower
            (37.7945, -122.3992, 56.0, 32.0, 174.0, false), // Embarcadero 1
            (37.7948, -122.3980, 56.0, 32.0, 152.0, false), // Embarcadero 2
            (37.7950, -122.3969, 56.0, 32.0, 158.0, false), // Embarcadero 3
            (37.7952, -122.3958, 56.0, 32.0, 174.0, false), // Embarcadero 4
            (37.7918, -122.4015, 44.0, 40.0, 196.0, true),  // 345 California
            (37.7909, -122.4004, 42.0, 40.0, 183.0, true),  // 505 Montgomery / 101 Cal
            (37.7931, -122.3982, 44.0, 42.0, 183.0, true),  // 101 California
            (37.7907, -122.3990, 44.0, 38.0, 172.0, false), // 50 Fremont
            (37.7892, -122.3998, 46.0, 40.0, 168.0, true),  // 535 Mission
            (37.7878, -122.4018, 44.0, 42.0, 154.0, false), // St. Regis / Yerba Buena
            (37.7915, -122.3945, 48.0, 40.0, 162.0, true),  // One Market Plaza
            (37.7928, -122.4006, 42.0, 38.0, 164.0, false), // 333 Bush
            (37.7899, -122.4046, 46.0, 42.0, 148.0, false), // 100 Pine / Market
            (37.7938, -122.4024, 42.0, 38.0, 144.0, false), // Russ Building
            (37.7862, -122.4060, 50.0, 44.0, 132.0, false), // Hilton Union Square
            (37.7920, -122.4102, 44.0, 38.0, 96.0, false),  // Nob Hill Fairmont / Mark Hopkins
            (37.7990, -122.4095, 40.0, 36.0, 74.0, false),  // Russian Hill towers
            (37.8045, -122.4265, 46.0, 36.0, 62.0, false),  // Marina / Fort Mason
        ];
        for (i, &(la, lo, w, d, h, is_glass)) in SF_TOWERS.iter().enumerate() {
            if let Some(p) = to_world(la, lo) {
                let j = (i % 5) as f32 * 0.025;
                let col = if is_glass {
                    [0.26 + j, 0.34 + j, 0.44 + j, 0.92]
                } else {
                    [0.48 + j, 0.46 + j, 0.43 + j, 0.26]
                };
                push_oriented_box(
                    verts,
                    p + Vec3::Y * (h * 0.5 - 2.0),
                    Vec3::Z,
                    Vec3::X,
                    d,
                    h + 4.0,
                    w,
                    col,
                );
            }
        }
    }
}

/// Iconic 3-legged red-and-white Sutro Tower (298 m) atop Mt. Sutro!
fn append_sutro_tower(verts: &mut Vec<LandmarkVertex>, base: Vec3) {
    let red = [0.68, 0.12, 0.08, 0.42];
    let white = [0.84, 0.84, 0.82, 0.30];
    let h_waist = 185.0_f32;
    let h_top = 298.0_f32;

    for leg in 0..3 {
        let ang = (leg as f32) * (std::f32::consts::TAU / 3.0) + 0.35;
        let dir = Vec3::new(ang.cos(), 0.0, ang.sin());
        let p_bot = base + dir * 24.0;
        let p_mid = base + dir * 13.0 + Vec3::Y * h_waist;
        let p_top = base + dir * 18.0 + Vec3::Y * h_top;
        push_beam(verts, p_bot, p_mid, 2.2, white);
        push_beam(verts, p_mid, p_top, 1.9, red);
    }
    // Horizontal triangular cross-decks at waist & upper level
    for &(y_lvl, r_lvl, col) in &[(95.0_f32, 18.0_f32, white), (h_waist, 13.5, red), (242.0, 15.5, white)] {
        for leg in 0..3 {
            let a0 = (leg as f32) * (std::f32::consts::TAU / 3.0) + 0.35;
            let a1 = ((leg + 1) % 3) as f32 * (std::f32::consts::TAU / 3.0) + 0.35;
            let p0 = base + Vec3::new(a0.cos() * r_lvl, y_lvl, a0.sin() * r_lvl);
            let p1 = base + Vec3::new(a1.cos() * r_lvl, y_lvl, a1.sin() * r_lvl);
            push_beam(verts, p0, p1, 2.4, col);
        }
    }
}

/// Extrudes a 2D `(east, north)` polygon ring cleanly into vertical walls + roof cap.
fn extrude_polygon(
    verts: &mut Vec<LandmarkVertex>,
    ring_en: &[(f32, f32)],
    y_bot: f32,
    y_top: f32,
    wall_col: [f32; 4],
    roof_col: [f32; 4],
) {
    let n = ring_en.len();
    if n < 3 {
        return;
    }
    // Compute signed area in (x=east, z=-north) to orient outward normals consistently
    let mut area2 = 0.0_f32;
    let mut cx = 0.0_f32;
    let mut cz = 0.0_f32;
    for i in 0..n {
        let (e0, n0) = ring_en[i];
        let (e1, n1) = ring_en[(i + 1) % n];
        let (x0, z0) = (e0, -n0);
        let (x1, z1) = (e1, -n1);
        area2 += x0 * z1 - x1 * z0;
        cx += x0;
        cz += z0;
    }
    cx /= n as f32;
    cz /= n as f32;
    let flip = if area2 < 0.0 { -1.0 } else { 1.0 };

    // Vertical exterior walls
    for i in 0..n {
        let (e0, n0) = ring_en[i];
        let (e1, n1) = ring_en[(i + 1) % n];
        let p00 = Vec3::new(e0, y_bot, -n0);
        let p10 = Vec3::new(e1, y_bot, -n1);
        let p11 = Vec3::new(e1, y_top, -n1);
        let p01 = Vec3::new(e0, y_top, -n0);
        let edge = p10 - p00;
        if edge.length_squared() < 0.04 {
            continue;
        }
        let nrm = Vec3::new(edge.z * flip, 0.0, -edge.x * flip).normalize_or_zero();
        push_quad(verts, p00, p10, p11, p01, nrm, wall_col);
    }

    // Flat roof fan from centroid
    let roof_c = Vec3::new(cx, y_top, cz);
    let up = [0.0, 1.0, 0.0];
    for i in 0..n {
        let (e0, n0) = ring_en[i];
        let (e1, n1) = ring_en[(i + 1) % n];
        let p0 = Vec3::new(e0, y_top, -n0);
        let p1 = Vec3::new(e1, y_top, -n1);
        verts.push(LandmarkVertex { pos: roof_c.to_array(), normal: up, color: roof_col });
        verts.push(LandmarkVertex { pos: p0.to_array(), normal: up, color: roof_col });
        verts.push(LandmarkVertex { pos: p1.to_array(), normal: up, color: roof_col });
    }
}

/// Pushes an oriented 3D box centered at `center` with extents `(len_fwd, height_y, wid_right)`.
#[allow(clippy::too_many_arguments)]
fn push_oriented_box(
    verts: &mut Vec<LandmarkVertex>,
    center: Vec3,
    fwd: Vec3,
    right: Vec3,
    len_fwd: f32,
    height_y: f32,
    wid_right: f32,
    color: [f32; 4],
) {
    let hf = fwd * (len_fwd * 0.5);
    let hr = right * (wid_right * 0.5);
    let hy = Vec3::Y * (height_y * 0.5);

    let c000 = center - hf - hr - hy;
    let c100 = center + hf - hr - hy;
    let c110 = center + hf + hr - hy;
    let c010 = center - hf + hr - hy;

    let c001 = center - hf - hr + hy;
    let c101 = center + hf - hr + hy;
    let c111 = center + hf + hr + hy;
    let c011 = center - hf + hr + hy;

    push_quad(verts, c001, c101, c111, c011, Vec3::Y, color);
    push_quad(verts, c000, c010, c110, c100, -Vec3::Y, color);
    push_quad(verts, c100, c110, c111, c101, fwd, color);
    push_quad(verts, c010, c000, c001, c011, -fwd, color);
    push_quad(verts, c010, c011, c111, c110, right, color);
    push_quad(verts, c000, c100, c101, c001, -right, color);
}

/// Pushes a tapered N-sided vertical tower/pyramid prism from `base` upward by `height`.
fn push_tapered_prism(
    verts: &mut Vec<LandmarkVertex>,
    base: Vec3,
    height: f32,
    r_bot: f32,
    r_top: f32,
    sides: usize,
    color: [f32; 4],
) {
    let top_c = base + Vec3::Y * height;
    for i in 0..sides {
        let a0 = (i as f32 / sides as f32) * std::f32::consts::TAU + std::f32::consts::FRAC_PI_4;
        let a1 = ((i + 1) as f32 / sides as f32) * std::f32::consts::TAU + std::f32::consts::FRAC_PI_4;
        let b0 = base + Vec3::new(a0.cos() * r_bot, 0.0, a0.sin() * r_bot);
        let b1 = base + Vec3::new(a1.cos() * r_bot, 0.0, a1.sin() * r_bot);
        let t0 = top_c + Vec3::new(a0.cos() * r_top, 0.0, a0.sin() * r_top);
        let t1 = top_c + Vec3::new(a1.cos() * r_top, 0.0, a1.sin() * r_top);
        let nrm = (b1 - b0).cross(t0 - b0).normalize_or_zero();
        let out_n = if nrm.dot((b0 - base).normalize_or_zero()) < 0.0 {
            -nrm
        } else {
            nrm
        };
        push_quad(verts, b0, b1, t1, t0, out_n, color);
        if r_top > 0.5 {
            verts.push(LandmarkVertex { pos: top_c.to_array(), normal: [0.0, 1.0, 0.0], color });
            verts.push(LandmarkVertex { pos: t0.to_array(), normal: [0.0, 1.0, 0.0], color });
            verts.push(LandmarkVertex { pos: t1.to_array(), normal: [0.0, 1.0, 0.0], color });
        }
    }
}

/// Pushes a 4-sided 3D beam / suspension cable segment from `p0` to `p1` with half-thickness `radius`.
fn push_beam(
    verts: &mut Vec<LandmarkVertex>,
    p0: Vec3,
    p1: Vec3,
    radius: f32,
    color: [f32; 4],
) {
    let dir = p1 - p0;
    let len = dir.length();
    if len < 0.05 {
        return;
    }
    let axis = dir / len;
    let ref_up = if axis.y.abs() > 0.92 { Vec3::X } else { Vec3::Y };
    let u = axis.cross(ref_up).normalize() * radius;
    let v = axis.cross(u).normalize() * radius;

    let ring0 = [p0 - u - v, p0 + u - v, p0 + u + v, p0 - u + v];
    let ring1 = [p1 - u - v, p1 + u - v, p1 + u + v, p1 - u + v];
    let norms = [-v.normalize(), u.normalize(), v.normalize(), -u.normalize()];
    for i in 0..4 {
        let j = (i + 1) % 4;
        push_quad(verts, ring0[i], ring0[j], ring1[j], ring1[i], norms[i], color);
    }
}

fn push_quad(
    verts: &mut Vec<LandmarkVertex>,
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
    p3: Vec3,
    normal: Vec3,
    color: [f32; 4],
) {
    let n = normal.to_array();
    let v0 = LandmarkVertex { pos: p0.to_array(), normal: n, color };
    let v1 = LandmarkVertex { pos: p1.to_array(), normal: n, color };
    let v2 = LandmarkVertex { pos: p2.to_array(), normal: n, color };
    let v3 = LandmarkVertex { pos: p3.to_array(), normal: n, color };
    verts.extend_from_slice(&[v0, v1, v2, v0, v2, v3]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_golden_gate_bridge_builds_in_sf_and_omits_in_yosemite() {
        let dummy_img = crate::imagery::NestedImageryAtlases {
            near_rgba: vec![128; 16 * 4],
            near_res: 4,
            near_span_m: 4200.0,
            wide_rgba: vec![128; 16 * 4],
            wide_res: 4,
            wide_span_m: 28_000.0,
            has_live_imagery: false,
        };
        let sf_scene = TerrainSceneData {
            origin_lat: 37.8199,
            origin_lon: -122.4783,
            span_m: 28_000.0,
            height_res: 4,
            heights_m: vec![10.0; 16],
            detail_rgba: vec![128; 16 * 4],
            min_elev_m: 0.0,
            max_elev_m: 300.0,
            center_elev_m: 10.0,
            imagery: dummy_img,
            trees: Vec::new(),
        };
        let sf_verts = build_city_landmarks_mesh(&sf_scene, &[]);
        assert!(
            sf_verts.len() > 2000,
            "Expected Golden Gate Bridge + SF skyline geometry (>2000 verts), got {}",
            sf_verts.len()
        );
        // Verify Golden Gate Bridge reaches 227 m ASL!
        let max_y = sf_verts.iter().map(|v| v.pos[1]).fold(0.0_f32, f32::max);
        assert!(max_y >= 225.0, "Expected SF landmarks >= 225 m ASL, got {}", max_y);

        let yos_scene = TerrainSceneData {
            origin_lat: 37.7459,
            origin_lon: -119.5332,
            ..sf_scene
        };
        let yos_verts = build_city_landmarks_mesh(&yos_scene, &[]);
        assert!(
            yos_verts.is_empty(),
            "Expected 0 SF city landmarks in Yosemite, got {}",
            yos_verts.len()
        );
    }
}
