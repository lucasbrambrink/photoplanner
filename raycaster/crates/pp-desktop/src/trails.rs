//! Real Switchback-Accurate Photography Trails & Quiet Gems Engine (`pp-desktop/src/trails.rs`).
//!
//! Fetches real, multi-segment-stitched GPS hiking trails across all 50 US states & worldwide:
//! 1. Optional Edge API server (`PHOTOPLANNER_API_URL/v1/trails`)
//! 2. Local TrailBinder `db.sqlite3` (if installed)
//! 3. Official **USGS The National Map Trails (Layer 37 — NPS / USFS / BLM / State Parks)**
//! 4. Multi-way stitched **OpenStreetMap Overpass** fallback
//!
//! Enriches every trail with real DEM elevation gain, Tobler hiking duration, headlamp alerts,
//! continuous fog-breakout nudges, solar `LightCategory`, and `CrowdTier` solitude scoring.

use pp_terrain::ElevationSurface;
use pp_trails::{
    classify_crowd_tier, classify_light_category, discover_routes_for_location,
    generate_trail_nudges, open_default_recreation_db, scan_trail_corridor_breakouts,
    tobler_speed_m_per_min,
    usgs_trails::{compute_smoothed_elevation_gain_m, fetch_trails_from_edge_api},
    CrowdTier, LightCategory, TrailRouteRecord,
};
use std::path::PathBuf;

#[derive(Debug, Clone)]
pub struct PhotoTrail {
    pub name: String,
    pub distance_mi: f32,
    pub gain_ft: u32,
    pub best_light: String,
    pub vantage_lat: f64,
    pub vantage_lon: f64,
    pub light_category: LightCategory,
    pub crowd_tier: CrowdTier,
    pub hike_minutes: u32,
    pub headlamp_needed: bool,
    pub source_tag: String,
    pub nudges: Vec<String>,
    /// Real GPS polyline `[[lon, lat], ...]` draped onto the 3D terrain mesh
    pub coords: Vec<[f64; 2]>,
}

impl PhotoTrail {
    pub fn ribbon_color(&self) -> [f32; 4] {
        match self.light_category {
            LightCategory::Alpenglow => [0.98, 0.78, 0.18, 0.94], // Radiant Alpenglow Gold
            LightCategory::Split => [0.22, 0.84, 0.96, 0.92],     // Crisp Split-Light Cyan
            LightCategory::Backlit => [0.98, 0.48, 0.22, 0.90],   // Rim-Light Amber-Orange
            LightCategory::Shadowed => [0.54, 0.62, 0.84, 0.78],  // Cool Shadowed Slate
        }
    }

    pub fn light_label(&self) -> &'static str {
        match self.light_category {
            LightCategory::Alpenglow => "Alpenglow",
            LightCategory::Split => "Split",
            LightCategory::Backlit => "Backlit",
            LightCategory::Shadowed => "Shadow",
        }
    }

    pub fn crowd_label(&self) -> &'static str {
        match self.crowd_tier {
            CrowdTier::QuietGem => "Quiet Gem",
            CrowdTier::LowCrowd => "Low-Crowd",
            CrowdTier::Popular => "Popular",
        }
    }
}

pub fn default_trails_cache_dir() -> PathBuf {
    if let Ok(custom) = std::env::var("PHOTOPLANNER_CACHE_DIR") {
        return PathBuf::from(custom).join("trails");
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home).join(".cache/photoplanner/trails");
    }
    PathBuf::from("/tmp/photoplanner_trails")
}

fn estimate_tobler_minutes(distance_mi: f32, gain_ft: u32) -> u32 {
    let dist_m = (distance_mi as f64 * 1609.344).max(150.0);
    let gain_m = gain_ft as f64 * 0.3048;
    let avg_slope = (gain_m / dist_m).clamp(-0.3, 0.4);
    let speed = tobler_speed_m_per_min(avg_slope).max(20.0);
    ((dist_m / speed) * 0.55).round().max(10.0) as u32
}

fn source_tag_from_route_type(rt: &str) -> String {
    if rt.contains("NPS") {
        "NPS".to_string()
    } else if rt.contains("USFS") {
        "USFS".to_string()
    } else if rt.contains("BLM") {
        "BLM".to_string()
    } else if rt.contains("USGS") {
        "USGS".to_string()
    } else if rt.contains("OSM") {
        "OSM".to_string()
    } else {
        "TrailDB".to_string()
    }
}

/// Discovers real, switchback-accurate trails anywhere in the US (USGS National Map Layer 37:
/// NPS/USFS/BLM) or internationally (stitched OSM Overpass / local TrailDB), computes exact DEM
/// elevation gain & Tobler hike times, runs the fog-breakout scanner, and classifies Light & Crowd tiers.
pub fn discover_and_enrich_trails(
    target_lat: f64,
    target_lon: f64,
    sun_az_deg: f64,
    sun_el_deg: f64,
    fog_top_ft: Option<f64>,
    terrain: &dyn ElevationSurface,
    api_base_url: Option<&str>,
) -> Vec<PhotoTrail> {
    let cache_dir = default_trails_cache_dir();

    let raw_routes: Vec<TrailRouteRecord> = api_base_url
        .and_then(|u| fetch_trails_from_edge_api(u, target_lat, target_lon, 13.5))
        .unwrap_or_else(|| {
            open_default_recreation_db()
                .map(|db| {
                    discover_routes_for_location(
                        &db,
                        target_lat,
                        target_lon,
                        13.5,
                        Some(terrain),
                        &cache_dir,
                    )
                })
                .unwrap_or_default()
        });

    let mut trails = Vec::new();
    for mut rec in raw_routes {
        if rec.geometry.len() < 2 {
            continue;
        }
        // Ensure exact DEM elevation gain is computed from the active high-res surface
        if rec.elevation_gain_feet < 1.0 {
            let g_m = compute_smoothed_elevation_gain_m(&rec.geometry, terrain);
            rec.elevation_gain_feet = (g_m * 3.28084).round();
        }

        // Sample elevation along real GPS vertices to find the true highest scenic vantage!
        let mut elevs: Vec<f64> = Vec::with_capacity(rec.geometry.len());
        let mut best_pt = rec.geometry[rec.geometry.len() / 2];
        let mut best_z = f64::NEG_INFINITY;
        for pt in &rec.geometry {
            let z = terrain.elevation_m(pt[1], pt[0]);
            elevs.push(z);
            if z.is_finite() && z > best_z {
                best_z = z;
                best_pt = *pt;
            }
        }

        let dist = rec.distance_miles.max(0.15) as f32;
        let gain = rec.elevation_gain_feet.max(0.0) as u32;
        let mins = estimate_tobler_minutes(dist, gain);
        let light_cat = classify_light_category(
            best_pt[1],
            best_pt[0],
            target_lat,
            target_lon,
            sun_az_deg,
            sun_el_deg,
        );
        let crowd = classify_crowd_tier(dist as f64, gain as f64, dist < 1.8 && gain < 350);

        let best_light = match light_cat {
            LightCategory::Alpenglow => format!("Front-Lit Alpenglow · Peak {:.0} ft", best_z * 3.28084),
            LightCategory::Split => format!("Sculptural Side-Light · Peak {:.0} ft", best_z * 3.28084),
            LightCategory::Backlit => format!("Rim-Lit Backlight · Peak {:.0} ft", best_z * 3.28084),
            LightCategory::Shadowed => format!("Blue-Hour / Twilights · Peak {:.0} ft", best_z * 3.28084),
        };

        let nudges = if trails.len() < 32 {
            let base_elev = elevs.first().copied().unwrap_or(0.0);
            let scan = scan_trail_corridor_breakouts(
                &rec,
                &elevs,
                base_elev,
                fog_top_ft,
                fog_top_ft.map(|f| f + 450.0),
                None,
            );
            generate_trail_nudges(
                &scan.samples,
                &scan.breakout_zones,
                None,
                None,
                fog_top_ft,
                fog_top_ft.map(|f| f + 450.0),
            )
            .into_iter()
            .take(2)
            .map(|n| format!("{}: {}", n.headline, n.detail))
            .collect()
        } else {
            Vec::new()
        };

        trails.push(PhotoTrail {
            name: rec.name.clone(),
            distance_mi: (dist * 10.0).round() / 10.0,
            gain_ft: gain,
            best_light,
            vantage_lat: best_pt[1],
            vantage_lon: best_pt[0],
            light_category: light_cat,
            crowd_tier: crowd,
            hike_minutes: mins,
            headlamp_needed: mins >= 35,
            source_tag: source_tag_from_route_type(&rec.route_type),
            nudges,
            coords: rec.geometry,
        });
        if trails.len() >= 120 {
            break;
        }
    }

    // Sort Alpenglow & Quiet Gems near the top
    trails.sort_by_key(|t| {
        let light_rank = match t.light_category {
            LightCategory::Alpenglow => 0,
            LightCategory::Split => 1,
            LightCategory::Backlit => 2,
            LightCategory::Shadowed => 3,
        };
        let crowd_rank = match t.crowd_tier {
            CrowdTier::QuietGem => 0,
            CrowdTier::LowCrowd => 1,
            CrowdTier::Popular => 2,
        };
        (light_rank, crowd_rank)
    });

    trails
}

/// Re-classifies live light categories for already-loaded trails when the user scrubs solar time.
pub fn refresh_trail_light_categories(
    trails: &mut [PhotoTrail],
    target_lat: f64,
    target_lon: f64,
    sun_az_deg: f64,
    sun_el_deg: f64,
) {
    for tr in trails {
        tr.light_category = classify_light_category(
            tr.vantage_lat,
            tr.vantage_lon,
            target_lat,
            target_lon,
            sun_az_deg,
            sun_el_deg,
        );
    }
}
