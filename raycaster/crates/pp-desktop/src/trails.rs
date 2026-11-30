//! Curated + Live Discovered (`db.sqlite3` / OSM Overpass) Photography Trails & Quiet Gems Engine.
//!
//! Combines curated flagship park viewpoints with `pp-trails` (`RecreationDbHarness`, cached OSM
//! Overpass, Tobler hiking duration, continuous fog-breakout scanner, and Quiet-Gem solitude tiers).

use pp_terrain::{ElevationSurface, HybridTerrain};
use pp_trails::{
    classify_crowd_tier, classify_light_category, discover_routes_for_location,
    generate_trail_nudges, haversine_m, open_default_recreation_db, scan_trail_corridor_breakouts,
    tobler_speed_m_per_min, CrowdTier, LightCategory, TrailRouteRecord,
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
    /// Geographic polyline `[[lon, lat], ...]` draped onto the 3D terrain mesh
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

/// Immediate curated flagship routes (zero network, instant startup) for preset landmarks.
pub fn trails_for_landmark(slug: &str) -> Vec<PhotoTrail> {
    type RawTrailSpec<'a> = (&'a str, f32, u32, &'a str, f64, f64, bool, Vec<[f64; 2]>);
    let raw: Vec<RawTrailSpec<'_>> = match slug {
        "half-dome" | "el-capitan" => vec![
            (
                "Glacier Point & Sentinel Dome",
                2.2,
                450,
                "Sunset Alpenglow",
                37.7279,
                -119.5735,
                true,
                vec![
                    [-119.5844, 37.7124],
                    [-119.5838, 37.7180],
                    [-119.5840, 37.7232],
                    [-119.5790, 37.7260],
                    [-119.5735, 37.7279],
                ],
            ),
            (
                "Panorama Trail (Illilouette Ridge)",
                8.5,
                1400,
                "Late Afternoon Side-Light",
                37.7215,
                -119.5565,
                false,
                vec![
                    [-119.5735, 37.7279],
                    [-119.5660, 37.7230],
                    [-119.5595, 37.7190],
                    [-119.5565, 37.7215],
                    [-119.5490, 37.7265],
                    [-119.5435, 37.7285],
                ],
            ),
            (
                "Mist Trail -> Sub Dome Approach",
                14.2,
                4800,
                "Sunrise & First Light",
                37.7345,
                -119.5320,
                false,
                vec![
                    [-119.5580, 37.7320],
                    [-119.5495, 37.7295],
                    [-119.5415, 37.7285],
                    [-119.5345, 37.7325],
                    [-119.5285, 37.7385],
                    [-119.5315, 37.7438],
                    [-119.5332, 37.7459],
                ],
            ),
            (
                "Taft Point & Fissures Overlook",
                2.3,
                350,
                "Sunset Rim-Light",
                37.7131,
                -119.6042,
                true,
                vec![
                    [-119.5865, 37.7115],
                    [-119.5930, 37.7122],
                    [-119.5990, 37.7135],
                    [-119.6042, 37.7131],
                ],
            ),
        ],
        "mt-tam" => vec![
            (
                "East Peak Plankwalk & Fire Lookout",
                1.4,
                320,
                "Marine Fog Sunset",
                37.9289,
                -122.5778,
                true,
                vec![
                    [-122.5865, 37.9235],
                    [-122.5825, 37.9265],
                    [-122.5778, 37.9289],
                ],
            ),
            (
                "Trojan Point -> Ridgecrest Crest",
                3.6,
                680,
                "Pacific Sunset Above Fog Sea",
                37.9165,
                -122.6150,
                false,
                vec![
                    [-122.5965, 37.9235],
                    [-122.6050, 37.9205],
                    [-122.6150, 37.9165],
                    [-122.6265, 37.9110],
                ],
            ),
        ],
        "grand-teton" => vec![
            (
                "Delta Lake & Amphitheater Trail",
                7.4,
                2300,
                "Sunrise Alpenglow",
                43.7325,
                -110.7720,
                false,
                vec![
                    [-110.7395, 43.7330],
                    [-110.7510, 43.7305],
                    [-110.7625, 43.7315],
                    [-110.7720, 43.7325],
                ],
            ),
            (
                "Cascade Canyon Overlook",
                4.8,
                1100,
                "Morning Granite Relief",
                43.7660,
                -110.7680,
                false,
                vec![
                    [-110.7350, 43.7580],
                    [-110.7495, 43.7625],
                    [-110.7610, 43.7650],
                    [-110.7680, 43.7660],
                ],
            ),
        ],
        "mt-rainier" => vec![(
            "Skyline Loop (Panorama Point)",
            5.5,
            1700,
            "Alpenglow Sunset",
            46.8045,
            -121.7325,
            false,
            vec![
                [-121.7365, 46.7865],
                [-121.7345, 46.7945],
                [-121.7325, 46.8045],
                [-121.7240, 46.7985],
            ],
        )],
        "moab" => vec![(
            "Delicate Arch Slickrock Rim",
            3.0,
            480,
            "Sunset Sandstone Glow",
            38.7422,
            -109.5008,
            true,
            vec![
                [-109.5205, 38.7358],
                [-109.5120, 38.7392],
                [-109.5055, 38.7418],
                [-109.5008, 38.7422],
            ],
        )],
        _ => Vec::new(),
    };

    raw.into_iter()
        .map(
            |(name, dist, gain, light, vlat, vlon, popular_lot, coords)| {
                let mins = estimate_tobler_minutes(dist, gain);
                PhotoTrail {
                    name: name.to_string(),
                    distance_mi: dist,
                    gain_ft: gain,
                    best_light: light.to_string(),
                    vantage_lat: vlat,
                    vantage_lon: vlon,
                    light_category: LightCategory::Alpenglow,
                    crowd_tier: classify_crowd_tier(dist as f64, gain as f64, popular_lot),
                    hike_minutes: mins,
                    headlamp_needed: mins >= 30,
                    source_tag: "Curated".to_string(),
                    nudges: Vec::new(),
                    coords,
                }
            },
        )
        .collect()
}

/// Discovers trails from local `db.sqlite3` + built-in packs + cached OSM Overpass (for custom pins),
/// runs the `pp-trails` continuous fog-breakout & ridge scanner, and classifies Light & Crowd tiers.
pub fn discover_and_enrich_trails(
    slug: &str,
    target_lat: f64,
    target_lon: f64,
    sun_az_deg: f64,
    sun_el_deg: f64,
    fog_top_ft: Option<f64>,
    terrain: &HybridTerrain,
) -> Vec<PhotoTrail> {
    let mut trails = trails_for_landmark(slug);
    let cache_dir = default_trails_cache_dir();

    if let Ok(db) = open_default_recreation_db() {
        let extra = discover_routes_for_location(&db, target_lat, target_lon, 10.5, Some(terrain), &cache_dir);
        for rec in extra {
            if rec.geometry.len() < 2 {
                continue;
            }
            let dup = trails.iter().any(|t| {
                t.name.eq_ignore_ascii_case(&rec.name)
                    || haversine_m(t.vantage_lat, t.vantage_lon, rec.trailhead_lat, rec.trailhead_lon) < 250.0
            });
            if dup {
                continue;
            }
            // Pick highest-elevation point along the route as the natural scenic vantage
            let mut best_pt = rec.geometry[rec.geometry.len() / 2];
            let mut best_z = f64::NEG_INFINITY;
            for pt in &rec.geometry {
                let z = terrain.elevation_m(pt[1], pt[0]);
                if z > best_z {
                    best_z = z;
                    best_pt = *pt;
                }
            }
            let dist = rec.distance_miles.max(0.5) as f32;
            let gain = rec.elevation_gain_feet.max(0.0) as u32;
            let mins = estimate_tobler_minutes(dist, gain);
            trails.push(PhotoTrail {
                name: rec.name.clone(),
                distance_mi: (dist * 10.0).round() / 10.0,
                gain_ft: gain,
                best_light: if rec.route_type == "OSM Trail" {
                    "Discovered OSM Ridge Route".to_string()
                } else {
                    rec.route_type.clone()
                },
                vantage_lat: best_pt[1],
                vantage_lon: best_pt[0],
                light_category: LightCategory::Split,
                crowd_tier: classify_crowd_tier(dist as f64, gain as f64, false),
                hike_minutes: mins,
                headlamp_needed: mins >= 30,
                source_tag: if rec.route_type == "OSM Trail" {
                    "OSM".to_string()
                } else {
                    "TrailDB".to_string()
                },
                nudges: Vec::new(),
                coords: rec.geometry,
            });
            if trails.len() >= 12 {
                break;
            }
        }
    }

    // Re-classify LightCategory and run continuous corridor breakout scanner + 4-category nudges
    for tr in &mut trails {
        tr.light_category = classify_light_category(
            tr.vantage_lat,
            tr.vantage_lon,
            target_lat,
            target_lon,
            sun_az_deg,
            sun_el_deg,
        );
        if tr.coords.len() >= 2 {
            let elevs: Vec<f64> = tr
                .coords
                .iter()
                .map(|c| terrain.elevation_m(c[1], c[0]))
                .collect();
            let base_elev = elevs.first().copied().unwrap_or(0.0);
            let dummy_rec = TrailRouteRecord {
                id: 0,
                name: tr.name.clone(),
                route_type: "Out-and-Back".to_string(),
                trailhead_id: String::new(),
                trailhead_name: tr.name.clone(),
                trailhead_lat: tr.coords[0][1],
                trailhead_lon: tr.coords[0][0],
                distance_miles: tr.distance_mi as f64,
                elevation_gain_feet: tr.gain_ft as f64,
                geometry: tr.coords.clone(),
                landmarks: Vec::new(),
            };
            let scan = scan_trail_corridor_breakouts(
                &dummy_rec,
                &elevs,
                base_elev,
                fog_top_ft,
                fog_top_ft.map(|f| f + 450.0),
                None,
            );
            let nudges = generate_trail_nudges(
                &scan.samples,
                &scan.breakout_zones,
                None,
                None,
                fog_top_ft,
                fog_top_ft.map(|f| f + 450.0),
            );
            tr.nudges = nudges
                .into_iter()
                .take(2)
                .map(|n| format!("{}: {}", n.headline, n.detail))
                .collect();
        }
    }

    // Sort Quiet Gems & Alpenglow near the top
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
