//! Real Switchback-Accurate Photography Trails, Per-Vertex Visibility & Lighting-Spectrum Shading,
//! Smart Trail-Snapping, and Conditions-Aware Best-Time-of-Day Spot Inspector (`pp-desktop/src/trails.rs`).

use chrono::{NaiveDate, TimeZone, Utc};
use pp_render::{
    CanopyStatus, ColoredTrailInput, ParkCanopyPack, SubjectFaceLight, TerrainLightCutoff,
    TerrainSceneData,
};
use pp_solar::solar_position;
use pp_terrain::{meters_per_deg_lon, ElevationSurface, METERS_PER_DEG_LAT};
use pp_trails::{
    classify_crowd_tier, classify_light_category, discover_routes_for_location,
    generate_trail_nudges, haversine_m, open_default_recreation_db, scan_trail_corridor_breakouts,
    tobler_speed_m_per_min,
    usgs_trails::{compute_smoothed_elevation_gain_m, fetch_trails_from_edge_api},
    CrowdTier, LightCategory, TrailRouteRecord,
};
use pp_weather::{DayLightWindow, LightArchetypeId, LightPhase, WeatherReport, WeatherVisualState};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HikingPace {
    /// ~1.5 mph mountain pace (0.78× Tobler — heavy tripod/telephoto pack or unhurried pace)
    Slow,
    /// ~2.0 mph mountain pace (1.00× Tobler)
    Standard,
    /// ~2.6 mph mountain pace (1.28× Tobler — light fastpack)
    Fast,
}

impl HikingPace {
    pub fn label(self) -> &'static str {
        match self {
            Self::Slow => "Slow",
            Self::Standard => "Std",
            Self::Fast => "Fast",
        }
    }

    pub fn mph_hint(self) -> &'static str {
        match self {
            Self::Slow => "~1.5 mph",
            Self::Standard => "~2.0 mph",
            Self::Fast => "~2.6 mph",
        }
    }

    pub fn speed_multiplier(self) -> f64 {
        match self {
            Self::Slow => 0.78,
            Self::Standard => 1.0,
            Self::Fast => 1.28,
        }
    }
}

/// User-selected round-trip hike distance filter (e.g., `3–5 mi`) for conditions-ranked trail discovery.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HikeDistanceRange {
    pub min_mi: f32,
    pub max_mi: f32,
}

impl HikeDistanceRange {
    pub const ANY: Self = Self { min_mi: 0.0, max_mi: 50.0 };
    pub const SHORT_0_2: Self = Self { min_mi: 0.0, max_mi: 2.0 };
    pub const MID_3_5: Self = Self { min_mi: 3.0, max_mi: 5.0 };
    pub const LONG_5_10: Self = Self { min_mi: 5.0, max_mi: 10.0 };
    pub const EPIC_10_PLUS: Self = Self { min_mi: 10.0, max_mi: 50.0 };

    pub fn is_any(self) -> bool {
        self.min_mi <= 0.05 && self.max_mi >= 49.0
    }

    pub fn contains_round_trip(self, round_trip_mi: f32) -> bool {
        if self.is_any() {
            return true;
        }
        round_trip_mi >= (self.min_mi - 0.15).max(0.0) && round_trip_mi <= self.max_mi + 0.15
    }

    pub fn label(self) -> String {
        if self.is_any() {
            "Any Distance".to_string()
        } else if self.max_mi >= 49.0 {
            format!("{:.0}+ mi", self.min_mi)
        } else {
            format!("{:.0}–{:.0} mi", self.min_mi, self.max_mi)
        }
    }
}

/// Complete trailhead departure, return-to-car, and civil-twilight darkness headlamp logistics.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct HikeTransitPlan {
    pub outbound_min: u32,
    pub return_min: u32,
    pub depart_trailhead_h: f32,
    pub arrive_spot_h: f32,
    pub leave_spot_h: f32,
    pub back_at_trailhead_h: f32,
    pub outbound_in_dark: bool,
    pub return_in_dark: bool,
    pub dark_return_min: u32,
    pub headlamp_needed: bool,
    pub summary_line: String,
}

/// Computes pace-adjusted trailhead departure, return-to-trailhead clock time, and dark-return
/// headlamp warning relative to official sunrise/sunset civil twilight (`±27 min`).
pub fn compute_hike_transit_plan(
    distance_one_way_mi: f32,
    gain_ft: u32,
    window_start_h: f32,
    window_end_h: f32,
    official_sunrise_h: f32,
    official_sunset_h: f32,
    pace: HikingPace,
) -> HikeTransitPlan {
    let base_up_min = estimate_one_way_tobler_minutes(distance_one_way_mi, gain_ft) as f64;
    let mult = pace.speed_multiplier();
    let outbound_min = (base_up_min / mult).round().max(5.0) as u32;
    // Downhill return is typically ~24% faster than uphill with camera pack
    let return_min = ((base_up_min * 0.76) / mult).round().max(4.0) as u32;

    let setup_buf_h = 0.25_f32; // 15 min tripod setup before window
    let pack_buf_h = 0.17_f32; // 10 min pack-up after window
    let arrive_spot_h = (window_start_h - setup_buf_h).rem_euclid(24.0);
    let depart_trailhead_h = (arrive_spot_h - outbound_min as f32 / 60.0).rem_euclid(24.0);
    let leave_spot_h = (window_end_h + pack_buf_h).rem_euclid(24.0);
    let back_at_trailhead_h = (leave_spot_h + return_min as f32 / 60.0).rem_euclid(24.0);

    let civil_dawn_h = official_sunrise_h - 0.45;
    let civil_dusk_h = official_sunset_h + 0.45;

    let outbound_in_dark =
        depart_trailhead_h < civil_dawn_h || (window_start_h < 10.0 && depart_trailhead_h > 20.0);
    let return_wrapped_past_midnight = leave_spot_h > 16.0 && back_at_trailhead_h < 6.0;
    let return_unwrapped_h = if return_wrapped_past_midnight {
        back_at_trailhead_h + 24.0
    } else {
        back_at_trailhead_h
    };
    let return_in_dark = return_unwrapped_h > civil_dusk_h;
    let dark_return_min = if return_in_dark {
        let dark_start = leave_spot_h.max(civil_dusk_h);
        ((return_unwrapped_h - dark_start).max(0.0) * 60.0).round() as u32
    } else {
        0
    };
    let headlamp_needed = outbound_in_dark || return_in_dark;

    let summary_line = if return_in_dark && dark_return_min >= 5 {
        format!(
            "Leave TH {} ({}m up) · Back {} (+{}m dark · Headlamp!)",
            fmt_hhmm_short(depart_trailhead_h),
            outbound_min,
            fmt_hhmm_short(back_at_trailhead_h),
            dark_return_min
        )
    } else if outbound_in_dark {
        format!(
            "Leave TH {} in dark ({}m up · Headlamp!) · Back {}",
            fmt_hhmm_short(depart_trailhead_h),
            outbound_min,
            fmt_hhmm_short(back_at_trailhead_h)
        )
    } else {
        format!(
            "Leave TH {} ({}m up) · Back {} (daylight)",
            fmt_hhmm_short(depart_trailhead_h),
            outbound_min,
            fmt_hhmm_short(back_at_trailhead_h)
        )
    };

    HikeTransitPlan {
        outbound_min,
        return_min,
        depart_trailhead_h,
        arrive_spot_h,
        leave_spot_h,
        back_at_trailhead_h,
        outbound_in_dark,
        return_in_dark,
        dark_return_min,
        headlamp_needed,
        summary_line,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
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
    /// Per-vertex subject visibility `[0.0 ..= 1.0]` (0.0 = blocked -> fades to dull grey)
    pub vertex_visibility: Vec<f32>,
    /// Peak subject visibility anywhere along this trail `[0.0 ..= 1.0]`
    pub max_visibility: f32,
    /// Per-vertex 3-state canopy openness (Open / Partial Tree Window / Foliage-Occluded)
    #[serde(skip)]
    pub vertex_canopy: Vec<CanopyStatus>,
    /// Best canopy openness found along visible sections of this trail
    #[serde(skip)]
    pub best_canopy_status: CanopyStatus,
}

impl PhotoTrail {
    /// Representative swatch color for trail list badges (fades toward dull grey if view is blocked).
    pub fn ribbon_color(&self) -> [f32; 4] {
        let base = match self.light_category {
            LightCategory::Alpenglow => [1.00, 0.78, 0.14], // Radiant Alpenglow Gold
            LightCategory::Split => [0.10, 0.86, 0.94],     // Crisp Side-Lit Cyan-Teal
            LightCategory::Backlit => [0.88, 0.28, 0.94],   // Vibrant Backlit Magenta-Violet
            LightCategory::Shadowed => [0.40, 0.54, 0.88],  // Cool Twilight Slate-Indigo
        };
        let sat = if self.vertex_visibility.is_empty() {
            0.85
        } else {
            self.max_visibility.clamp(0.0, 1.0).powf(0.75)
        };
        let grey = [0.48_f32, 0.51, 0.56];
        [
            grey[0] + (base[0] - grey[0]) * sat,
            grey[1] + (base[1] - grey[1]) * sat,
            grey[2] + (base[2] - grey[2]) * sat,
            0.52 + 0.44 * sat,
        ]
    }

    pub fn light_label(&self) -> &'static str {
        match self.light_category {
            LightCategory::Alpenglow => "Front-Lit",
            LightCategory::Split => "Side-Lit",
            LightCategory::Backlit => "Backlit",
            LightCategory::Shadowed => "Twilight",
        }
    }

    pub fn crowd_label(&self) -> &'static str {
        match self.crowd_tier {
            CrowdTier::QuietGem => "Quiet Gem",
            CrowdTier::LowCrowd => "Low-Crowd",
            CrowdTier::Popular => "Popular",
        }
    }

    pub fn paced_hike_minutes(&self, pace: HikingPace) -> u32 {
        ((self.hike_minutes as f64) / pace.speed_multiplier())
            .round()
            .max(8.0) as u32
    }
}

/// Snapped trail context when a user clicks on or near a trail polyline in 3D/2D.
#[derive(Debug, Clone)]
pub struct SnappedTrailPoint {
    pub trail_name: String,
    pub lat: f64,
    pub lon: f64,
    pub elev_m: f32,
    pub distance_from_trailhead_mi: f32,
    pub gain_to_spot_ft: u32,
    pub hike_minutes_to_spot: u32,
}

/// A conditions-aware optimal photography window of the day for a clicked trail/terrain point.
#[derive(Debug, Clone)]
pub struct SpotBestTimeWindow {
    pub start_hour: f32,
    pub end_hour: f32,
    pub peak_hour: f32,
    pub score: u8,
    pub lighting_label: String,
    pub lighting_rgb: [u8; 3],
    pub conditions_note: String,
    pub subject_sunlit: bool,
    pub departure_hint: Option<String>,
    pub headlamp_needed: bool,
    pub transit_plan: Option<HikeTransitPlan>,
}

/// Instant 3D Line-of-Sight + Conditions-Aware Best-Time-of-Day inspection for any clicked point.
#[derive(Debug, Clone)]
pub struct SpotInspectionReport {
    pub lat: f64,
    pub lon: f64,
    pub elev_m: f32,
    #[allow(dead_code)]
    pub slope_deg: f32,
    pub target_name: String,
    pub trail_snap: Option<SnappedTrailPoint>,
    pub is_visible: bool,
    pub visibility_fraction: f32,
    pub distance_miles: f64,
    pub bearing_deg: f64,
    pub compass_dir: String,
    pub recommended_focal_mm: String,
    pub max_obstruction_ft: f64,
    pub obstruction_dist_miles: Option<f64>,
    /// 64-point terrain vs sightline profile `(dist_mi, terrain_ft, ray_ft)`
    pub profile_64: Vec<(f32, f32, f32)>,
    /// Top 1–3 conditions-aware best photography time windows for THIS exact spot
    pub best_windows: Vec<SpotBestTimeWindow>,
    pub overall_note: String,
    /// Hyper-local 3D terrain first-light / light-cutoff timer for the aimed target
    pub target_cutoff: Option<TerrainLightCutoff>,
    /// Hyper-local 3D terrain first-light / light-cutoff timer for the tripod vantage
    #[allow(dead_code)]
    pub tripod_cutoff: Option<TerrainLightCutoff>,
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

fn estimate_one_way_tobler_minutes(distance_mi: f32, gain_ft: u32) -> u32 {
    let dist_m = (distance_mi as f64 * 1609.344).max(80.0);
    let gain_m = gain_ft as f64 * 0.3048;
    let avg_slope = (gain_m / dist_m).clamp(-0.3, 0.45);
    let speed = tobler_speed_m_per_min(avg_slope).max(18.0);
    (dist_m / speed).round().max(4.0) as u32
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

fn compass_dir_8(deg: f64) -> &'static str {
    const DIRS: [&str; 8] = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
    DIRS[(((deg.rem_euclid(360.0)) + 22.5) / 45.0).floor() as usize % 8]
}

fn recommended_focal_for_distance_mi(dist_mi: f64) -> &'static str {
    if dist_mi < 0.7 {
        "16–24mm"
    } else if dist_mi < 1.8 {
        "24–35mm"
    } else if dist_mi < 3.8 {
        "50–85mm"
    } else if dist_mi < 7.5 {
        "100–200mm"
    } else {
        "200–400mm"
    }
}

fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let u = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * u,
        a[1] + (b[1] - a[1]) * u,
        a[2] + (b[2] - a[2]) * u,
    ]
}

/// Smooth continuous photography lighting spectrum based on solar-to-view angle `diff_deg ∈ [0..180]`:
/// - `0° .. 50°` (Looking into sun): **Vibrant Backlit Magenta-Violet -> Coral-Rose**
/// - `50° .. 125°` (Cross-light ~90°): **Electric Side-Lit Cyan-Teal**
/// - `125° .. 180°` (Sun behind photographer): **Radiant Front-Lit Warm Gold / Alpenglow**
/// - `sun_el_deg <= -1.5°`: **Twilight Slate-Indigo**
pub fn trail_lighting_spectrum_rgb(diff_deg: f32, sun_el_deg: f32) -> ([f32; 3], &'static str) {
    if sun_el_deg <= -1.5 {
        return ([0.38, 0.52, 0.88], "Twilight / Blue Hour");
    }

    let backlit_mag = [0.88_f32, 0.26, 0.94]; // 0° direct backlight / silhouette
    let rim_coral = [0.96_f32, 0.36, 0.62];   // 42° glowing rim light
    let sidelit_cyan = [0.10_f32, 0.86, 0.94]; // 90° sculptural side-light
    let front_gold = if sun_el_deg < 10.0 {
        [1.00_f32, 0.68, 0.12] // Warm golden-hour alpenglow
    } else {
        [1.00_f32, 0.82, 0.18] // Crisp front-lit gold
    };

    let d = diff_deg.clamp(0.0, 180.0);
    let rgb = if d < 42.0 {
        lerp3(backlit_mag, rim_coral, d / 42.0)
    } else if d < 90.0 {
        lerp3(rim_coral, sidelit_cyan, (d - 42.0) / 48.0)
    } else if d < 138.0 {
        lerp3(sidelit_cyan, front_gold, (d - 90.0) / 48.0)
    } else {
        front_gold
    };

    let label = if d >= 125.0 {
        if sun_el_deg < 10.0 {
            "Front-Lit Alpenglow"
        } else {
            "Front-Lit Sun"
        }
    } else if d >= 52.0 {
        "Side-Lit Relief"
    } else {
        "Backlit / Rim Light"
    };

    (rgb, label)
}

/// Computes per-vertex RGBA color & ribbon half-width encoding:
/// - **Hue** = lighting geometry at this exact spot & time of day (Gold = Front-Lit, Cyan = Side-Lit, Magenta = Backlit)
/// - **Saturation, Alpha & Width** = 3D subject visibility `[0.0 ..= 1.0]` (fades smoothly into dull grey when blocked!)
#[allow(dead_code, clippy::too_many_arguments)]
pub fn trail_vertex_color_and_width(
    vantage_lat: f64,
    vantage_lon: f64,
    target_lat: f64,
    target_lon: f64,
    sun_az_deg: f32,
    sun_el_deg: f32,
    visibility: f32,
    sky_transmittance: f32,
) -> ([f32; 4], f32) {
    trail_vertex_color_and_width_with_canopy(
        vantage_lat,
        vantage_lon,
        target_lat,
        target_lon,
        sun_az_deg,
        sun_el_deg,
        visibility,
        sky_transmittance,
        CanopyStatus::Open,
        0,
    )
}

/// 3-state canopy-aware trail ribbon shading:
/// - Terrain-blocked (`visibility < 0.15`): dull matte grey
/// - `CanopyStatus::Open` / `Unknown`: full vibrant lighting spectrum
/// - `CanopyStatus::Partial`: slightly muted lighting color with subtle dashed modulation ("scout ±40 ft")
/// - `CanopyStatus::Occluded`: distinct muted forest-green (separate from dull-grey terrain blocks)
#[allow(clippy::too_many_arguments)]
pub fn trail_vertex_color_and_width_with_canopy(
    vantage_lat: f64,
    vantage_lon: f64,
    target_lat: f64,
    target_lon: f64,
    sun_az_deg: f32,
    sun_el_deg: f32,
    visibility: f32,
    sky_transmittance: f32,
    canopy: CanopyStatus,
    vertex_idx: usize,
) -> ([f32; 4], f32) {
    let d_north = (target_lat - vantage_lat) * METERS_PER_DEG_LAT;
    let d_east = (target_lon - vantage_lon) * meters_per_deg_lon(vantage_lat).max(100.0);
    let view_az = d_east.atan2(d_north).to_degrees().rem_euclid(360.0) as f32;
    let mut diff = (sun_az_deg - view_az).rem_euclid(360.0);
    if diff > 180.0 {
        diff = 360.0 - diff;
    }

    let (hue_rgb, _) = trail_lighting_spectrum_rgb(diff, sun_el_deg);

    let vis = visibility.clamp(0.0, 1.0);
    let dull_grey = [0.46_f32, 0.49, 0.54];
    let forest_green = [0.18_f32, 0.42, 0.27];
    let weather_boost = 0.78 + 0.22 * sky_transmittance.clamp(0.15, 1.0);
    let sat = (vis.powf(0.72) * weather_boost).clamp(0.0, 1.0);

    // Terrain-blocked segments stay dull matte grey regardless of foliage
    if vis < 0.16 {
        let rgb = lerp3(dull_grey, hue_rgb, sat);
        let alpha = 0.44 + 0.52 * vis.powf(0.65);
        let half_width_m = 5.4 + 6.0 * vis;
        return ([rgb[0], rgb[1], rgb[2], alpha], half_width_m);
    }

    match canopy {
        CanopyStatus::Occluded => {
            // Distinct muted forest-green (clearly separate from dull-grey No-LOS terrain blocks)
            let rgb = lerp3(dull_grey, forest_green, (vis * 1.15).clamp(0.35, 1.0));
            let alpha = 0.62 + 0.14 * vis;
            let half_width_m = 6.2 + 1.8 * vis;
            ([rgb[0], rgb[1], rgb[2], alpha], half_width_m)
        }
        CanopyStatus::Partial => {
            // Slightly muted lighting spectrum + subtle dash modulation ("Tree Window — scout ±40 ft")
            let muted_hue = lerp3(hue_rgb, [0.74, 0.78, 0.72], 0.24);
            let rgb = lerp3(dull_grey, muted_hue, sat * 0.90);
            let dash_on = (vertex_idx / 2).is_multiple_of(2);
            let base_alpha = 0.44 + 0.48 * vis.powf(0.65);
            let alpha = if dash_on { base_alpha } else { base_alpha * 0.48 };
            let half_width_m = if dash_on {
                5.4 + 5.2 * vis
            } else {
                4.8 + 3.4 * vis
            };
            ([rgb[0], rgb[1], rgb[2], alpha], half_width_m)
        }
        CanopyStatus::Open | CanopyStatus::Unknown => {
            let rgb = lerp3(dull_grey, hue_rgb, sat);
            let alpha = 0.44 + 0.52 * vis.powf(0.65);
            let half_width_m = 5.4 + 6.0 * vis;
            ([rgb[0], rgb[1], rgb[2], alpha], half_width_m)
        }
    }
}

/// Evaluates real 3D subject visibility + pre-baked Tier 1 canopy openness along every vertex of
/// every loaded trail against `scene`, updating `vertex_visibility`, `vertex_canopy`, and best vantage.
pub fn compute_trail_visibilities(
    trails: &mut [PhotoTrail],
    scene: &TerrainSceneData,
    target_lat: f64,
    target_lon: f64,
) {
    let m_lon_origin = meters_per_deg_lon(scene.origin_lat).max(100.0);
    let target_elev_m = scene.sample_elev_m(
        (target_lon - scene.origin_lon) * m_lon_origin,
        (target_lat - scene.origin_lat) * METERS_PER_DEG_LAT,
    );
    let canopy_pack = ParkCanopyPack::load_for_coord(target_lat, target_lon);

    for tr in trails.iter_mut() {
        let n = tr.coords.len();
        if n == 0 {
            tr.vertex_visibility.clear();
            tr.vertex_canopy.clear();
            tr.max_visibility = 0.0;
            tr.best_canopy_status = CanopyStatus::Unknown;
            continue;
        }
        let mut vis = vec![0.0_f32; n];
        let mut can = vec![CanopyStatus::Unknown; n];
        let stride = if n > 140 { 3 } else if n > 60 { 2 } else { 1 };
        let mut i = 0;
        while i < n {
            let p = tr.coords[i];
            vis[i] = scene.subject_visibility_score(p[1], p[0], target_lat, target_lon);
            if let Some(ref pack) = canopy_pack {
                let z = scene.sample_elev_m(
                    (p[0] - scene.origin_lon) * m_lon_origin,
                    (p[1] - scene.origin_lat) * METERS_PER_DEG_LAT,
                );
                can[i] = pack.classify_vertex(p[1], p[0], z, target_lat, target_lon, target_elev_m);
            }
            i += stride;
        }
        if (n - 1) % stride != 0 {
            let p = tr.coords[n - 1];
            vis[n - 1] = scene.subject_visibility_score(p[1], p[0], target_lat, target_lon);
            if let Some(ref pack) = canopy_pack {
                let z = scene.sample_elev_m(
                    (p[0] - scene.origin_lon) * m_lon_origin,
                    (p[1] - scene.origin_lat) * METERS_PER_DEG_LAT,
                );
                can[n - 1] =
                    pack.classify_vertex(p[1], p[0], z, target_lat, target_lon, target_elev_m);
            }
        }
        // Smooth linear interpolation between strided sample points
        if stride > 1 {
            let mut anchor = 0;
            while anchor < n - 1 {
                let next = (anchor + stride).min(n - 1);
                let v0 = vis[anchor];
                let v1 = vis[next];
                let c0 = can[anchor];
                let c1 = can[next];
                let span = (next - anchor) as f32;
                for offset in 0..(next - anchor - 1) {
                    let t = (offset + 1) as f32 / span;
                    vis[anchor + 1 + offset] = v0 + (v1 - v0) * t;
                    can[anchor + 1 + offset] = if t < 0.5 { c0 } else { c1 };
                }
                anchor = next;
            }
        }

        // Track highest-visibility + best-canopy scenic vantage point along the trail
        let mut max_v = 0.0_f32;
        let mut best_score = -1.0_f32;
        let mut best_idx: Option<usize> = None;
        let mut best_can = CanopyStatus::Unknown;
        for (idx, &v) in vis.iter().enumerate() {
            if v > max_v {
                max_v = v;
            }
            let c_st = can[idx];
            let c_mult = match c_st {
                CanopyStatus::Open => 1.08,
                CanopyStatus::Unknown => 1.0,
                CanopyStatus::Partial => 0.92,
                CanopyStatus::Occluded => 0.62,
            };
            let sc = v * c_mult;
            if sc > best_score {
                best_score = sc;
                best_idx = Some(idx);
                best_can = c_st;
            }
        }
        if let Some(bi) = best_idx {
            if max_v > 0.15 {
                tr.vantage_lat = tr.coords[bi][1];
                tr.vantage_lon = tr.coords[bi][0];
            }
        }
        tr.max_visibility = max_v;
        tr.vertex_visibility = vis;
        tr.vertex_canopy = can;
        tr.best_canopy_status = best_can;
    }

    // Prioritize trails that actually have clear + canopy-open views of the subject near the top!
    trails.sort_by(|a, b| {
        let c_adj = |c: CanopyStatus| match c {
            CanopyStatus::Open => 1,
            CanopyStatus::Unknown | CanopyStatus::Partial => 0,
            CanopyStatus::Occluded => -2,
        };
        let vis_a = (a.max_visibility * 10.0).round() as i32 + c_adj(a.best_canopy_status);
        let vis_b = (b.max_visibility * 10.0).round() as i32 + c_adj(b.best_canopy_status);
        vis_b.cmp(&vis_a).then_with(|| {
            let lr = |c: LightCategory| match c {
                LightCategory::Alpenglow => 0,
                LightCategory::Split => 1,
                LightCategory::Backlit => 2,
                LightCategory::Shadowed => 3,
            };
            lr(a.light_category).cmp(&lr(b.light_category))
        })
    });
}

/// Builds per-vertex colored + visibility-saturated + canopy-aware ribbon inputs.
pub fn build_shaded_trail_inputs(
    trails: &[PhotoTrail],
    target_lat: f64,
    target_lon: f64,
    sun_az_deg: f32,
    sun_el_deg: f32,
    sky_transmittance: f32,
    selected_trail_name: Option<&str>,
) -> Vec<ColoredTrailInput> {
    trails
        .iter()
        .map(|tr| {
            let is_selected = selected_trail_name.is_some_and(|sel| sel == tr.name);
            let points = tr
                .coords
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    let vis = tr.vertex_visibility.get(i).copied().unwrap_or(0.65);
                    let canopy = tr
                        .vertex_canopy
                        .get(i)
                        .copied()
                        .unwrap_or(CanopyStatus::Unknown);
                    let (mut col, mut w) = trail_vertex_color_and_width_with_canopy(
                        p[1],
                        p[0],
                        target_lat,
                        target_lon,
                        sun_az_deg,
                        sun_el_deg,
                        vis,
                        sky_transmittance,
                        canopy,
                        i,
                    );
                    if is_selected {
                        // Luminous beacon highlight for the selected hike profile
                        col = [
                            (col[0] * 0.45 + 0.55).min(1.0),
                            (col[1] * 0.45 + 0.52).min(1.0),
                            (col[2] * 0.35 + 0.28).min(1.0),
                            0.99,
                        ];
                        w = (w * 1.75).max(16.0);
                    }
                    (*p, col, w)
                })
                .collect();
            ColoredTrailInput { points }
        })
        .collect()
}

/// Snaps a terrain click `(hit_lat, hit_lon)` onto the closest point on any trail polyline segment
/// within `max_snap_m`, computing cumulative trailhead distance, elevation gain, and Tobler hike time.
pub fn snap_click_to_nearest_trail(
    trails: &[PhotoTrail],
    hit_lat: f64,
    hit_lon: f64,
    max_snap_m: f64,
    scene: &TerrainSceneData,
) -> Option<SnappedTrailPoint> {
    let m_per_lon = meters_per_deg_lon(hit_lat).max(100.0);
    let mut best: Option<(f64, usize, usize, f64, f64, f64)> = None;
    // (dist_m, trail_idx, seg_idx, seg_t, snap_lat, snap_lon)

    for (ti, tr) in trails.iter().enumerate() {
        for (si, win) in tr.coords.windows(2).enumerate() {
            let ax = (win[0][0] - hit_lon) * m_per_lon;
            let ay = (win[0][1] - hit_lat) * METERS_PER_DEG_LAT;
            let bx = (win[1][0] - hit_lon) * m_per_lon;
            let by = (win[1][1] - hit_lat) * METERS_PER_DEG_LAT;

            let dx = bx - ax;
            let dy = by - ay;
            let len_sq = dx * dx + dy * dy;
            let t = if len_sq < 1e-6 {
                0.0
            } else {
                (-(ax * dx + ay * dy) / len_sq).clamp(0.0, 1.0)
            };
            let px = ax + dx * t;
            let py = ay + dy * t;
            let d = px.hypot(py);
            if d <= max_snap_m && best.is_none_or(|(bd, ..)| d < bd) {
                let s_lon = win[0][0] + (win[1][0] - win[0][0]) * t;
                let s_lat = win[0][1] + (win[1][1] - win[0][1]) * t;
                best = Some((d, ti, si, t, s_lat, s_lon));
            }
        }
    }

    let (_, ti, si, seg_t, snap_lat, snap_lon) = best?;
    let tr = &trails[ti];

    // Compute distance & cumulative elevation gain from trailhead up to the snapped segment point
    let origin_m_per_lon = meters_per_deg_lon(scene.origin_lat).max(100.0);
    let sample_z = |lat: f64, lon: f64| -> f32 {
        let e = (lon - scene.origin_lon) * origin_m_per_lon;
        let n = (lat - scene.origin_lat) * METERS_PER_DEG_LAT;
        scene.sample_elev_m(e, n)
    };

    let mut dist_m = 0.0_f64;
    let mut gain_m = 0.0_f32;
    let mut prev_z = sample_z(tr.coords[0][1], tr.coords[0][0]);
    for idx in 0..si {
        let a = tr.coords[idx];
        let b = tr.coords[idx + 1];
        dist_m += haversine_m(a[1], a[0], b[1], b[0]);
        let bz = sample_z(b[1], b[0]);
        if bz - prev_z >= 2.5 {
            gain_m += bz - prev_z;
            prev_z = bz;
        } else if bz - prev_z <= -2.5 {
            prev_z = bz;
        }
    }
    let a = tr.coords[si];
    dist_m += haversine_m(a[1], a[0], snap_lat, snap_lon) * if seg_t > 0.0 { 1.0 } else { 0.0 };
    let snap_z = sample_z(snap_lat, snap_lon);
    if snap_z > prev_z {
        gain_m += snap_z - prev_z;
    }

    let dist_mi = (dist_m / 1609.344) as f32;
    let gain_ft = (gain_m * 3.28084).round().max(0.0) as u32;
    let mins = estimate_one_way_tobler_minutes(dist_mi, gain_ft);

    Some(SnappedTrailPoint {
        trail_name: tr.name.clone(),
        lat: snap_lat,
        lon: snap_lon,
        elev_m: snap_z,
        distance_from_trailhead_mi: (dist_mi * 10.0).round() / 10.0,
        gain_to_spot_ft: gain_ft,
        hike_minutes_to_spot: mins,
    })
}

fn fmt_hhmm_short(hour: f32) -> String {
    let clamped = hour.rem_euclid(24.0);
    let mut hh = clamped.floor() as u32;
    let mut mm = ((clamped - clamped.floor()) * 60.0).round() as u32;
    if mm >= 60 {
        mm = 0;
        hh = (hh + 1) % 24;
    }
    format!("{:02}:{:02}", hh % 24, mm)
}

/// Instantaneous 3D Line-of-Sight + Conditions-Aware Best-Time-of-Day analyzer for any clicked
/// trail point (or freehand ridge point) using the active `TerrainSceneData` & live `WeatherReport`.
#[allow(clippy::too_many_arguments)]
pub fn inspect_clicked_spot(
    scene: &TerrainSceneData,
    spot_lat: f64,
    spot_lon: f64,
    spot_elev_m: f32,
    spot_slope_deg: f32,
    trail_snap: Option<SnappedTrailPoint>,
    target_lat: f64,
    target_lon: f64,
    target_name: &str,
    date_str: &str,
    current_local_hour: f32,
    pace: HikingPace,
    weather: Option<&WeatherReport>,
) -> SpotInspectionReport {
    let los = scene.raycast_point_to_point_los(spot_lat, spot_lon, target_lat, target_lon, 64);
    let view_az = los.bearing_deg as f32;
    let compass = compass_dir_8(los.bearing_deg).to_string();
    let focal = recommended_focal_for_distance_mi(los.distance_miles).to_string();

    let naive = NaiveDate::parse_from_str(date_str, "%Y-%m-%d")
        .unwrap_or_else(|_| Utc::now().date_naive());
    let utc_off_s = weather
        .map(|w| w.utc_offset_seconds)
        .unwrap_or_else(|| ((spot_lon / 15.0).round() as i32) * 3600);

    let target_cutoff = scene.compute_light_cutoff(
        target_lat,
        target_lon,
        date_str,
        Some(utc_off_s),
        current_local_hour,
    );
    let tripod_cutoff = scene.compute_light_cutoff(
        spot_lat,
        spot_lon,
        date_str,
        Some(utc_off_s),
        current_local_hour,
    );

    // Evaluate every 15-minute daylight + twilight slot across the date (04:30 .. 22:00)
    struct SlotEval {
        hour: f32,
        score: f32,
        lighting_label: &'static str,
        lighting_rgb: [u8; 3],
        conditions_note: String,
        subject_sunlit: bool,
        sun_el: f32,
    }

    let mut evals: Vec<SlotEval> = Vec::new();
    let mut sunrise_h: Option<f32> = None;
    let mut sunset_h: Option<f32> = None;

    let mut h = 4.5_f32;
    while h <= 22.0 {
        let secs = (h as f64 * 3600.0).round() as i64;
        let dt = Utc.from_utc_datetime(&naive.and_hms_opt(0, 0, 0).unwrap())
            + chrono::Duration::seconds(secs - utc_off_s as i64);
        let sp = solar_position(spot_lat, spot_lon, dt);
        let sun_az = sp.azimuth_deg as f32;
        let sun_el = sp.apparent_elevation_deg as f32;

        if sun_el > 0.0 {
            if sunrise_h.is_none() {
                sunrise_h = Some(h);
            }
            sunset_h = Some(h);
        }

        if sun_el >= -1.0 {
            let mut diff = (sun_az - view_az).rem_euclid(360.0);
            if diff > 180.0 {
                diff = 360.0 - diff;
            }
            let (rgb_f, geom_lbl) = trail_lighting_spectrum_rgb(diff, sun_el);
            let subject_sunlit = if sun_el > 0.2 {
                scene.is_point_sunlit(target_lat, target_lon, sun_az, sun_el)
            } else {
                false
            };

            // 1) Golden-hour / solar-angle quality (peaks around 1°..9° elevation!)
            let el_score = if (0.5..=9.0).contains(&sun_el) {
                100.0 - ((sun_el - 3.8).abs() * 4.5)
            } else if sun_el < 0.5 {
                55.0 + sun_el * 20.0 // pre-sunrise / post-sunset alpenglow
            } else if sun_el <= 22.0 {
                72.0 - (sun_el - 9.0) * 1.8
            } else {
                (48.0 - (sun_el - 22.0) * 0.5).max(22.0)
            };

            // 2) Subject lighting geometry bonus (Front-Lit Alpenglow & Side-Lit sculptural contrast shine!)
            let geom_bonus = if diff >= 125.0 {
                16.0
            } else if diff >= 60.0 {
                12.0
            } else if sun_el <= 8.0 {
                8.0 // Backlit silhouette / rim glow during golden hour
            } else {
                -6.0 // Harsh midday glare looking into sun
            };

            // 3) Real 3D mountain shadow check on the subject
            let shadow_mult = if subject_sunlit {
                1.0
            } else if sun_el <= 2.0 {
                0.78 // Soft alpenglow / civil twilight
            } else {
                0.52 // Subject buried in hard ridge shadow
            };

            // 4) Live weather conditions for this exact hour (cloud cover, NWS/OM rain/snow!)
            let (weather_mult, cond_note, wet_override_lbl) = if let Some(rep) = weather {
                let h_idx = (h.round() as usize).min(rep.hourly.len().saturating_sub(1));
                if let Some(pt) = rep.hourly.get(h_idx) {
                    let tf = (pt.temp_c * 1.8 + 32.0).round();
                    let pop = pt.precip_prob_pct;
                    let cloud = pt.cloud_total_pct;
                    let is_snow = pt.snowfall_cm_hr > 0.05 || (pt.temp_c <= 0.8 && pop >= 50.0);
                    let is_wet = pt.precip_mm_hr >= 0.2 || pop >= 55.0;

                    if is_wet {
                        let kind = if is_snow { "Snow/Mix" } else { "Rain" };
                        let mult = (0.58 - (pop - 50.0).max(0.0) * 0.004).clamp(0.32, 0.58);
                        (
                            mult,
                            format!("{:.0}% {} · {:.0}°F", pop, kind, tf),
                            Some(if is_snow {
                                "Storm Snow / Mist"
                            } else {
                                "Moody Rain Light"
                            }),
                        )
                    } else if cloud >= 85.0 {
                        (
                            0.62,
                            format!("{:.0}% Overcast · {:.0}°F", cloud, tf),
                            Some("Soft Overcast Scrim"),
                        )
                    } else if (20.0..=68.0).contains(&cloud) && sun_el <= 10.0 {
                        // Textured broken/high clouds at golden hour = prime sky fire!
                        (1.08, format!("{:.0}% Clouds · {:.0}°F", cloud, tf), None)
                    } else if cloud < 20.0 {
                        (1.0, format!("Clear {:.0}% · {:.0}°F", cloud, tf), None)
                    } else {
                        (0.84, format!("{:.0}% Clouds · {:.0}°F", cloud, tf), None)
                    }
                } else {
                    (0.90, "Forecast pending".to_string(), None)
                }
            } else {
                (0.90, "Solar geometry (weather loading)".to_string(), None)
            };

            let raw_score =
                ((el_score + geom_bonus) * shadow_mult * (weather_mult as f32)).clamp(5.0, 99.0);
            let final_lbl = wet_override_lbl.unwrap_or(geom_lbl);
            let lighting_rgb = [
                (rgb_f[0] * 255.0) as u8,
                (rgb_f[1] * 255.0) as u8,
                (rgb_f[2] * 255.0) as u8,
            ];

            evals.push(SlotEval {
                hour: h,
                score: raw_score,
                lighting_label: final_lbl,
                lighting_rgb,
                conditions_note: cond_note,
                subject_sunlit,
                sun_el,
            });
        }
        h += 0.25;
    }

    // Extract top 3 distinct time windows separated by at least 2.5 hours (e.g. Sunset, Sunrise, Midday)
    let mut windows: Vec<SpotBestTimeWindow> = Vec::new();
    let mut ranked_indices: Vec<usize> = (0..evals.len()).collect();
    ranked_indices.sort_by(|&a, &b| {
        evals[b]
            .score
            .partial_cmp(&evals[a].score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let sr_ref = sunrise_h.unwrap_or(7.0);
    let ss_ref = sunset_h.unwrap_or(17.0);

    for idx in ranked_indices {
        if windows.len() >= 3 {
            break;
        }
        let peak = &evals[idx];
        if windows
            .iter()
            .any(|w| (w.peak_hour - peak.hour).abs() < 2.25)
        {
            continue;
        }
        // Expand window ±30 min around peak where score stays within 12 pts
        let mut s_h = peak.hour;
        let mut e_h = peak.hour;
        for step in (0..idx).rev() {
            if peak.hour - evals[step].hour <= 0.75 && evals[step].score >= peak.score - 12.0 {
                s_h = evals[step].hour;
            } else {
                break;
            }
        }
        for eval in evals.iter().skip(idx + 1) {
            if eval.hour - peak.hour <= 0.75 && eval.score >= peak.score - 12.0 {
                e_h = eval.hour;
            } else {
                break;
            }
        }
        if (e_h - s_h) < 0.25 {
            s_h = (peak.hour - 0.25).max(4.5);
            e_h = (peak.hour + 0.25).min(22.0);
        }

        let (dep_hint, headlamp, transit_plan) = if let Some(ref snap) = trail_snap {
            let plan = compute_hike_transit_plan(
                snap.distance_from_trailhead_mi,
                snap.gain_to_spot_ft,
                s_h,
                e_h,
                target_cutoff.official_sunrise_h.unwrap_or(sr_ref),
                target_cutoff.official_sunset_h.unwrap_or(ss_ref),
                pace,
            );
            let hint = plan.summary_line.clone();
            let lamp = plan.headlamp_needed;
            (Some(hint), lamp, Some(plan))
        } else {
            (None, peak.sun_el < 1.5, None)
        };

        windows.push(SpotBestTimeWindow {
            start_hour: s_h,
            end_hour: e_h,
            peak_hour: peak.hour,
            score: peak.score.round() as u8,
            lighting_label: peak.lighting_label.to_string(),
            lighting_rgb: peak.lighting_rgb,
            conditions_note: peak.conditions_note.clone(),
            subject_sunlit: peak.subject_sunlit,
            departure_hint: dep_hint,
            headlamp_needed: headlamp,
            transit_plan,
        });
    }

    let overall_note = if !los.is_visible {
        format!(
            "Sightline to {} is blocked by terrain (+{:.0} ft) — try a vivid gold/cyan stretch nearby.",
            target_name, los.max_obstruction_ft
        )
    } else if let Some(top) = windows.first() {
        format!(
            "Best window: {}–{} ({} · {})",
            fmt_hhmm_short(top.start_hour),
            fmt_hhmm_short(top.end_hour),
            top.lighting_label,
            top.conditions_note
        )
    } else {
        format!("Clear view to {} ({:.1} mi)", target_name, los.distance_miles)
    };

    SpotInspectionReport {
        lat: spot_lat,
        lon: spot_lon,
        elev_m: spot_elev_m,
        slope_deg: spot_slope_deg,
        target_name: target_name.to_string(),
        trail_snap,
        is_visible: los.is_visible,
        visibility_fraction: los.visibility_fraction,
        distance_miles: los.distance_miles,
        bearing_deg: los.bearing_deg,
        compass_dir: compass,
        recommended_focal_mm: focal,
        max_obstruction_ft: los.max_obstruction_ft,
        obstruction_dist_miles: los.obstruction_dist_miles,
        profile_64: los.profile_64,
        best_windows: windows,
        overall_note,
        target_cutoff: Some(target_cutoff),
        tripod_cutoff: Some(tripod_cutoff),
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
        if rec.elevation_gain_feet < 1.0 {
            let g_m = compute_smoothed_elevation_gain_m(&rec.geometry, terrain);
            rec.elevation_gain_feet = (g_m * 3.28084).round();
        }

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
            LightCategory::Shadowed => format!("Blue-Hour / Twilight · Peak {:.0} ft", best_z * 3.28084),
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
            vertex_visibility: Vec::new(),
            max_visibility: 0.0,
            vertex_canopy: Vec::new(),
            best_canopy_status: CanopyStatus::Unknown,
        });
        if trails.len() >= 120 {
            break;
        }
    }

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

/// Curated "Hidden Gem" lesser-known photography vantage point paired with the exact best day(s)
/// and exact golden-hour time window from the 7-day tropospheric horizon-gate light forecast!
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct HiddenGemRecommendation {
    pub rank: u8,
    pub trail_name: String,
    pub spot_label: String,
    pub lat: f64,
    pub lon: f64,
    pub elev_m: f32,
    pub target_name: String,
    pub crowd_tier: CrowdTier,
    pub canopy_status: CanopyStatus,
    pub distance_from_trailhead_mi: f32,
    pub round_trip_mi: f32,
    pub gain_to_spot_ft: u32,
    pub hike_minutes_one_way: u32,
    pub headlamp_needed: bool,
    pub transit_plan: HikeTransitPlan,
    pub visibility_fraction: f32,
    pub distance_to_subject_mi: f64,
    pub recommended_focal_mm: String,
    pub focal_mm_numeric: f32,
    pub lighting_label: String,
    pub lighting_rgb: [u8; 3],
    pub best_date_str: String,
    pub best_day_label: String,
    pub best_phase: LightPhase,
    pub best_window_str: String,
    pub peak_hour: f32,
    pub leave_trailhead_str: String,
    pub overall_score: u8,
    pub light_forecast_score: u8,
    pub horizon_gate_open_pct: f32,
    pub phenomenon: String,
    pub why_hidden_gem: String,
    pub forecast_reason: String,
    /// Up to 2 runner-up days `(day_label, date_str, peak_time_str, light_score)` for the same phase
    pub alternate_days: Vec<(String, String, String, u8)>,
    /// Photographic light archetype this vantage was optimized to shoot
    pub matched_archetype: LightArchetypeId,
    /// Origin of this standing coordinate (`"Trail"` vs `"3D Ridge"`)
    pub vantage_source: &'static str,
    /// 3D DEM surface-normal raking sidelight score across visible subject facets (`0..=100%`)
    pub raking_light_pct: u8,
    /// Optional boundary-layer inversion fog-lid clearance badge (e.g., `"Above Fog Lid (+420 ft)"`)
    pub fog_clearance_note: Option<String>,
    /// Concise 1-line 3D light-matching rationale explaining why this tripod fits today's light
    pub light_match_reason: String,
}

fn is_generic_connector_name(name: &str) -> bool {
    let n = name.to_lowercase();
    n.contains("backcountry connector")
        || n.contains("unnamed")
        || n.starts_with("connector #")
        || n.starts_with("spur #")
        || n.starts_with("trail #")
}

fn is_famous_crowded_corridor(name: &str) -> bool {
    let n = name.to_lowercase();
    n.contains("valley loop")
        || n.contains("mist trail")
        || n.contains("tunnel view")
        || n.contains("lower yosemite")
        || n.contains("mirror lake")
        || n.contains("cook's meadow")
        || n.contains("bridalveil fall")
        || n.contains("glacier point road")
        || n.contains("jenny lake loop")
        || n.contains("angels landing")
        || n.contains("emerald pools")
        || n.contains("skyline trail")
}

fn recommend_focal_for_distance(dist_mi: f64) -> (&'static str, f32) {
    if dist_mi < 0.75 {
        ("16–24mm", 20.0)
    } else if dist_mi < 1.6 {
        ("24–35mm", 28.0)
    } else if dist_mi < 3.0 {
        ("35–50mm", 45.0)
    } else if dist_mi < 5.2 {
        ("70–105mm", 85.0)
    } else {
        ("135–200mm", 150.0)
    }
}

fn fallback_solar_window_for_phase(
    lat: f64,
    lon: f64,
    date_str: &str,
    utc_off_s: i32,
    phase: LightPhase,
) -> (f32, f32, f32, f32, f32) {
    let naive = NaiveDate::parse_from_str(date_str, "%Y-%m-%d")
        .unwrap_or_else(|_| Utc::now().date_naive());
    let base_utc = Utc.from_utc_datetime(&naive.and_hms_opt(0, 0, 0).unwrap());

    let (start_q, end_q) = match phase {
        LightPhase::Sunrise => (4 * 4, 10 * 4),
        LightPhase::Sunset => (14 * 4, 22 * 4),
    };
    let mut best_h = match phase {
        LightPhase::Sunrise => 7.0_f32,
        LightPhase::Sunset => 16.5_f32,
    };
    let mut best_az = match phase {
        LightPhase::Sunrise => 100.0_f32,
        LightPhase::Sunset => 260.0_f32,
    };
    let mut best_el = 3.0_f32;
    let mut best_diff = f64::INFINITY;
    for q in start_q..=end_q {
        let h = q as f32 * 0.25;
        let dt = base_utc + chrono::Duration::seconds((h as f64 * 3600.0) as i64 - utc_off_s as i64);
        let sp = solar_position(lat, lon, dt);
        let d = (sp.apparent_elevation_deg - 3.0).abs();
        if d < best_diff {
            best_diff = d;
            best_h = h;
            best_az = sp.azimuth_deg as f32;
            best_el = sp.apparent_elevation_deg as f32;
        }
    }
    let (w_s, w_e) = match phase {
        LightPhase::Sunrise => ((best_h - 0.35).max(4.0), (best_h + 0.45).min(11.0)),
        LightPhase::Sunset => ((best_h - 0.45).max(13.5), (best_h + 0.35).min(22.5)),
    };
    (best_h, w_s, w_e, best_az, best_el)
}

/// Scores how well a candidate 3D standing point matches a specific photographic `LightArchetypeId`
/// using true 3D DEM surface-normal raking light, frontlight flatness, inversion fog-lid clearance,
/// framing distance, and canopy openness.
#[allow(clippy::too_many_arguments)]
fn score_vantage_for_archetype(
    archetype: LightArchetypeId,
    face_light: &SubjectFaceLight,
    diff_deg: f32,
    dist_to_subj_mi: f64,
    vantage_elev_m: f32,
    target_elev_m: f32,
    fog_top_m: f32,
    fog_density: f32,
    canopy_st: CanopyStatus,
) -> (f32, Option<String>, String) {
    let raking_pct = (face_light.facing_raking_score * 100.0).round().clamp(0.0, 100.0) as u8;
    let lit_pct = (face_light.lit_face_fraction * 100.0).round().clamp(0.0, 100.0) as u8;

    // Boundary-layer inversion / cloud-sea clearance analysis
    let mut fog_note: Option<String> = None;
    let mut fog_bonus = 0.0_f32;
    if fog_density >= 0.14 && fog_top_m > 30.0 {
        let clearance_m = vantage_elev_m - fog_top_m;
        let clearance_ft = (clearance_m * 3.28084).round();
        if clearance_m >= 35.0 {
            fog_note = Some(format!("Above Fog Lid (+{:.0} ft)", clearance_ft));
            fog_bonus = match archetype {
                LightArchetypeId::AtmosphericDiffusion => 28.0,
                LightArchetypeId::FilteredGold | LightArchetypeId::ClearingStorm => 14.0,
                LightArchetypeId::BlueHour => 12.0,
                _ => 6.0,
            };
        } else if clearance_m <= -55.0 && fog_density >= 0.35 {
            fog_note = Some(format!("Inside Fog ({:.0} ft)", clearance_ft));
            fog_bonus = match archetype {
                LightArchetypeId::AtmosphericDiffusion => -18.0,
                LightArchetypeId::GiantSoftbox => -4.0,
                _ => -24.0,
            };
        } else {
            fog_note = Some("Fog Rim Layer".to_string());
            fog_bonus = if archetype == LightArchetypeId::AtmosphericDiffusion {
                10.0
            } else {
                -4.0
            };
        }
    }

    let side_angle_bonus = if (60.0..=125.0).contains(&diff_deg) {
        12.0_f32
    } else if diff_deg > 125.0 {
        7.0_f32
    } else {
        4.0_f32
    };

    let (arch_score, reason) = match archetype {
        LightArchetypeId::FilteredGold => {
            let raking_pts = face_light.facing_raking_score * 26.0;
            let lit_pts = face_light.lit_face_fraction * 10.0;
            let flat_pen = face_light.frontlit_flatness * 9.0;
            let dist_pts = if (0.75..=4.8).contains(&dist_to_subj_mi) {
                14.0
            } else if (0.40..=7.2).contains(&dist_to_subj_mi) {
                9.0
            } else {
                4.0
            };
            let sc = raking_pts + lit_pts + side_angle_bonus * 0.65 + dist_pts - flat_pen + fog_bonus;
            let r = if let Some(ref fn_txt) = fog_note {
                format!(
                    "{} ({}% 3D raking, {}% lit face) · {}",
                    face_light.light_angle_label, raking_pct, lit_pct, fn_txt
                )
            } else {
                format!(
                    "{} ({}% 3D raking across visible face, {}% sunlit)",
                    face_light.light_angle_label, raking_pct, lit_pct
                )
            };
            (sc, r)
        }
        LightArchetypeId::ClearingStorm => {
            let wide_vista = if (1.0..=6.2).contains(&dist_to_subj_mi) {
                16.0
            } else if dist_to_subj_mi >= 0.5 {
                9.0
            } else {
                3.0
            };
            let cross_drama = if (50.0..=135.0).contains(&diff_deg) {
                14.0
            } else {
                6.0
            };
            let elev_cmd = ((vantage_elev_m - target_elev_m + 500.0) / 800.0).clamp(0.0, 1.0) * 8.0;
            let sc = wide_vista
                + cross_drama
                + elev_cmd
                + face_light.facing_raking_score * 16.0
                + fog_bonus;
            let r = format!(
                "Commanding {:.1} mi storm-shaft overlook · {} ({}% 3D raking)",
                dist_to_subj_mi, face_light.light_angle_label, raking_pct
            );
            (sc, r)
        }
        LightArchetypeId::AtmosphericDiffusion => {
            let layered_dist = if (0.9..=6.5).contains(&dist_to_subj_mi) {
                16.0
            } else {
                8.0
            };
            let high_perch = ((vantage_elev_m - target_elev_m + 600.0) / 900.0).clamp(0.0, 1.0) * 10.0;
            let sc = layered_dist + high_perch + fog_bonus + face_light.facing_raking_score * 8.0;
            let r = if let Some(ref fn_txt) = fog_note {
                format!(
                    "{} · Layered aerial depth across {:.1} mi ridges",
                    fn_txt, dist_to_subj_mi
                )
            } else {
                format!(
                    "Elevated mist overlook · Graduated depth separation across {:.1} mi",
                    dist_to_subj_mi
                )
            };
            (sc, r)
        }
        LightArchetypeId::GiantSoftbox => {
            // Calm uniform overcast: prefer intimate close-range framing & textured walls/canyons
            // where blank grey sky can be excluded from the frame!
            let intimate_dist = if (0.20..=1.65).contains(&dist_to_subj_mi) {
                26.0
            } else if dist_to_subj_mi <= 2.8 {
                16.0
            } else {
                5.0
            };
            let texture_bonus = (face_light.mean_face_slope_deg / 30.0).clamp(0.0, 1.0) * 10.0;
            let sheltered_bonus = if vantage_elev_m <= target_elev_m { 7.0 } else { 2.0 };
            // Partial tree framing actually helps exclude flat overcast sky!
            let sky_exclude = match canopy_st {
                CanopyStatus::Partial => 5.0,
                CanopyStatus::Open => 2.0,
                _ => 0.0,
            };
            let sc = intimate_dist + texture_bonus + sheltered_bonus + sky_exclude + fog_bonus;
            let r = format!(
                "Intimate {:.1} mi softbox framing (exclude sky) · Even shadowless wrap on {:.0}° relief",
                dist_to_subj_mi, face_light.mean_face_slope_deg
            );
            (sc, r)
        }
        LightArchetypeId::HighThinVeil => {
            let bal_dist = if (0.55..=3.8).contains(&dist_to_subj_mi) {
                16.0
            } else {
                9.0
            };
            let sc = bal_dist
                + face_light.facing_raking_score * 16.0
                + face_light.lit_face_fraction * 8.0
                + fog_bonus;
            let r = format!(
                "Clean 1–2 stop cirrus scrim · {} ({}% 3D texture relief)",
                face_light.light_angle_label, raking_pct
            );
            (sc, r)
        }
        LightArchetypeId::BlueHour => {
            let skyline_elev = ((vantage_elev_m - target_elev_m + 550.0) / 850.0).clamp(0.0, 1.0) * 12.0;
            let horizon_silhouette = if diff_deg <= 95.0 { 16.0 } else { 9.0 };
            let dist_pts = if (0.8..=5.5).contains(&dist_to_subj_mi) { 12.0 } else { 7.0 };
            let sc = skyline_elev + horizon_silhouette + dist_pts + fog_bonus;
            let r = format!(
                "Clean twilight skyline silhouette ({:.1} mi) · Cobalt ambient ridge separation",
                dist_to_subj_mi
            );
            (sc, r)
        }
        LightArchetypeId::HarshSun => {
            let graphic_side = face_light.facing_raking_score * 22.0 + side_angle_bonus;
            let flat_pen = face_light.frontlit_flatness * 16.0;
            let close_shelter = if dist_to_subj_mi <= 2.2 { 8.0 } else { 4.0 };
            let sc = graphic_side + close_shelter - flat_pen + fog_bonus;
            let r = format!(
                "Graphic high-contrast side angle ({}% 3D shadow relief, avoids flat front glare)",
                raking_pct
            );
            (sc, r)
        }
    };

    (arch_score, fog_note, reason)
}

/// Automatically curates the **Top 3 Lesser-Known / Hidden Gem Photography Spots** around the active
/// target by combining 3D DEM surface-normal raking light, 3D LOS visibility, inversion fog-lid
/// clearance, solitude, and the 7-day light forecast.
#[allow(clippy::too_many_arguments)]
pub fn recommend_hidden_gem_spots(
    trails: &[PhotoTrail],
    scene: &TerrainSceneData,
    target_lat: f64,
    target_lon: f64,
    target_name: &str,
    date_str: &str,
    pace: HikingPace,
    dist_range: HikeDistanceRange,
    weather: Option<&WeatherReport>,
) -> Vec<HiddenGemRecommendation> {
    recommend_light_matched_vantages(
        trails,
        scene,
        target_lat,
        target_lon,
        target_name,
        date_str,
        pace,
        dist_range,
        weather,
        None,
        None,
    )
}

/// Full **3D "Where to Stand for This Light" Vantage Solver**:
/// Evaluates both real hiking trails AND (when trails are sparse or absent) scanned 3D DEM ridge
/// overlooks against the active (or user-selected) [`LightArchetypeId`], true 3D surface-normal
/// raking sidelight, and live boundary-layer fog-lid clearance!
#[allow(clippy::too_many_arguments)]
pub fn recommend_light_matched_vantages(
    trails: &[PhotoTrail],
    scene: &TerrainSceneData,
    target_lat: f64,
    target_lon: f64,
    target_name: &str,
    date_str: &str,
    pace: HikingPace,
    dist_range: HikeDistanceRange,
    weather: Option<&WeatherReport>,
    target_archetype_override: Option<LightArchetypeId>,
    active_visual: Option<&WeatherVisualState>,
) -> Vec<HiddenGemRecommendation> {
    let utc_off_s = weather
        .map(|w| w.utc_offset_seconds)
        .unwrap_or_else(|| ((target_lon / 15.0).round() as i32) * 3600);
    let m_per_lon = meters_per_deg_lon(scene.origin_lat).max(100.0);
    let target_elev_m = scene.sample_elev_m(
        (target_lon - scene.origin_lon) * m_per_lon,
        (target_lat - scene.origin_lat) * METERS_PER_DEG_LAT,
    );

    let (fog_top_m, fog_density) = active_visual
        .or_else(|| weather.map(|w| &w.verdict.visual_state))
        .map(|v| (v.fog_top_m, v.fog_density))
        .unwrap_or((0.0, 0.0));

    let forecast_dominant_arch = weather
        .and_then(|w| w.verdict.light_archetypes.as_ref())
        .map(|a| a.dominant);

    let sr_windows: Vec<DayLightWindow> = weather
        .map(|w| w.best_light_windows_for_phase(LightPhase::Sunrise))
        .unwrap_or_default();
    let ss_windows: Vec<DayLightWindow> = weather
        .map(|w| w.best_light_windows_for_phase(LightPhase::Sunset))
        .unwrap_or_default();

    let eval_solar_at = |d_str: &str, h_local: f32| -> (f32, f32) {
        let naive = NaiveDate::parse_from_str(d_str, "%Y-%m-%d")
            .unwrap_or_else(|_| Utc::now().date_naive());
        let dt = Utc.from_utc_datetime(&naive.and_hms_opt(0, 0, 0).unwrap())
            + chrono::Duration::seconds((h_local as f64 * 3600.0).round() as i64 - utc_off_s as i64);
        let sp = solar_position(target_lat, target_lon, dt);
        (sp.azimuth_deg as f32, sp.apparent_elevation_deg as f32)
    };

    // Pre-compute Sunrise & Sunset solar vectors + 3D subject illumination once
    let (sr_date, sr_day_lbl, sr_peak, sr_ws, sr_we, sr_az, sr_el, sr_fc_opt) =
        if let Some(best) = sr_windows.first() {
            let (az, el) = eval_solar_at(&best.date_str, best.peak_hour_local);
            (
                best.date_str.clone(),
                best.day_label.clone(),
                best.peak_hour_local,
                best.window_start_h,
                best.window_end_h,
                az,
                el.max(1.5),
                Some(best.clone()),
            )
        } else {
            let (pk, ws, we, az, el) =
                fallback_solar_window_for_phase(target_lat, target_lon, date_str, utc_off_s, LightPhase::Sunrise);
            (date_str.to_string(), "Today".to_string(), pk, ws, we, az, el.max(1.5), None)
        };

    let (ss_date, ss_day_lbl, ss_peak, ss_ws, ss_we, ss_az, ss_el, ss_fc_opt) =
        if let Some(best) = ss_windows.first() {
            let (az, el) = eval_solar_at(&best.date_str, best.peak_hour_local);
            (
                best.date_str.clone(),
                best.day_label.clone(),
                best.peak_hour_local,
                best.window_start_h,
                best.window_end_h,
                az,
                el.max(1.5),
                Some(best.clone()),
            )
        } else {
            let (pk, ws, we, az, el) =
                fallback_solar_window_for_phase(target_lat, target_lon, date_str, utc_off_s, LightPhase::Sunset);
            (date_str.to_string(), "Today".to_string(), pk, ws, we, az, el.max(1.5), None)
        };

    let sr_sunlit = scene.is_point_sunlit(target_lat, target_lon, sr_az, sr_el);
    let ss_sunlit = scene.is_point_sunlit(target_lat, target_lon, ss_az, ss_el);
    let official_sr_ref = sr_peak.clamp(4.5, 9.5);
    let official_ss_ref = (ss_peak + 0.35).clamp(15.5, 21.5);

    struct Candidate {
        rec: HiddenGemRecommendation,
        sort_score: f32,
        view_az_deg: f32,
    }

    let mut candidates: Vec<Candidate> = Vec::new();

    // Helper closure evaluating a single candidate standing point across Sunrise & Sunset
    let eval_point_best = |trail_name: &str,
                           vantage_source: &'static str,
                           crowd_tier: CrowdTier,
                           canopy_st: CanopyStatus,
                           lat: f64,
                           lon: f64,
                           z: f32,
                           vis: f32,
                           dist_to_subj_mi: f64,
                           mi_from_th: f32,
                           effective_rt_mi: f32,
                           gain_ft: u32,
                           gem_bonus: f32|
     -> Option<Candidate> {
        let dn = (target_lat - lat) * METERS_PER_DEG_LAT;
        let de = (target_lon - lon) * meters_per_deg_lon(0.5 * (lat + target_lat)).max(100.0);
        let view_az = (de.atan2(dn).to_degrees() as f32).rem_euclid(360.0);
        let elev_diff = (z - target_elev_m).abs();
        let relief_bonus = if elev_diff <= 750.0 { 6.0 } else { 3.0 };

        let mut best: Option<Candidate> = None;
        for (phase, d_str, d_lbl, peak_h, w_s, w_e, s_az, s_el, sunlit, fc_opt, phase_list) in [
            (
                LightPhase::Sunrise,
                &sr_date,
                &sr_day_lbl,
                sr_peak,
                sr_ws,
                sr_we,
                sr_az,
                sr_el,
                sr_sunlit,
                &sr_fc_opt,
                &sr_windows,
            ),
            (
                LightPhase::Sunset,
                &ss_date,
                &ss_day_lbl,
                ss_peak,
                ss_ws,
                ss_we,
                ss_az,
                ss_el,
                ss_sunlit,
                &ss_fc_opt,
                &ss_windows,
            ),
        ] {
            let active_arch = target_archetype_override
                .or(forecast_dominant_arch)
                .or_else(|| fc_opt.as_ref().and_then(|f| f.dominant_archetype))
                .unwrap_or(LightArchetypeId::FilteredGold);

            let mut diff = (s_az - view_az).rem_euclid(360.0);
            if diff > 180.0 {
                diff = 360.0 - diff;
            }
            let (rgb_f, geom_lbl) = trail_lighting_spectrum_rgb(diff, s_el);

            // True 3D DEM surface-normal raking sidelight on camera-facing subject facets!
            let face_light = scene.evaluate_subject_face_lighting(
                lat,
                lon,
                target_lat,
                target_lon,
                s_az,
                s_el,
            );
            let (arch_geom_score, fog_note, light_match_reason) = score_vantage_for_archetype(
                active_arch,
                &face_light,
                diff,
                dist_to_subj_mi,
                z,
                target_elev_m,
                fog_top_m,
                fog_density,
                canopy_st,
            );

            let sunlit_bonus = match active_arch {
                LightArchetypeId::GiantSoftbox
                | LightArchetypeId::BlueHour
                | LightArchetypeId::AtmosphericDiffusion => 4.0,
                _ => {
                    if sunlit || face_light.lit_face_fraction >= 0.45 {
                        9.0
                    } else {
                        1.5
                    }
                }
            };

            let fc_score = fc_opt
                .as_ref()
                .map(|f| f.light_score as f32)
                .or_else(|| weather.map(|w| w.verdict.light_quality_score as f32))
                .unwrap_or(55.0);

            // Under calm Giant Softbox or Atmospheric Diffusion, don't penalize overcast as a sunset bust
            let eff_fc_score = if matches!(
                active_arch,
                LightArchetypeId::GiantSoftbox | LightArchetypeId::AtmosphericDiffusion
            ) {
                let arch_prob = weather
                    .and_then(|w| w.verdict.light_archetypes.as_ref())
                    .map(|a| a.prob_of(active_arch) as f32)
                    .unwrap_or(72.0);
                fc_score.max(arch_prob.clamp(58.0, 92.0))
            } else {
                fc_score
            };

            let canopy_rank_adj = match (active_arch, canopy_st) {
                (LightArchetypeId::GiantSoftbox, CanopyStatus::Partial) => 4.0_f32,
                (_, CanopyStatus::Open) => 6.0_f32,
                (_, CanopyStatus::Partial) => -4.0_f32,
                (_, CanopyStatus::Occluded) => -18.0_f32,
                (_, CanopyStatus::Unknown) => 0.0_f32,
            };

            let raw = vis * 26.0
                + canopy_rank_adj
                + gem_bonus
                + relief_bonus
                + arch_geom_score
                + sunlit_bonus
                + eff_fc_score * 0.42;

            if best.as_ref().map(|b| raw > b.sort_score).unwrap_or(true) {
                let (focal_str, focal_num) = recommend_focal_for_distance(dist_to_subj_mi);
                let transit_plan = compute_hike_transit_plan(
                    mi_from_th,
                    gain_ft,
                    w_s,
                    w_e,
                    official_sr_ref,
                    official_ss_ref,
                    pace,
                );
                let hike_min = transit_plan.outbound_min;
                let headlamp = transit_plan.headlamp_needed;
                let leave_str = transit_plan.summary_line.clone();
                let alt_days: Vec<(String, String, String, u8)> = phase_list
                    .iter()
                    .skip(1)
                    .filter(|w| !w.is_bust)
                    .take(2)
                    .map(|w| {
                        (
                            w.day_label.clone(),
                            w.date_str.clone(),
                            fmt_hhmm_short(w.peak_hour_local),
                            w.light_score,
                        )
                    })
                    .collect();

                let crowd_desc = if vantage_source == "3D Ridge" {
                    "Off-trail 3D DEM vantage"
                } else {
                    match crowd_tier {
                        CrowdTier::QuietGem => "Lesser-known quiet trail",
                        CrowdTier::LowCrowd => "Low-crowd vantage",
                        CrowdTier::Popular => "Scenic trail vantage",
                    }
                };
                let canopy_note = match canopy_st {
                    CanopyStatus::Open => " · Open canopy",
                    CanopyStatus::Partial => " · Tree window (±40 ft)",
                    CanopyStatus::Occluded => " · Tree-screened",
                    CanopyStatus::Unknown => "",
                };
                let why_hidden_gem = format!(
                    "{} ({:.1} mi RT, +{} ft) · {:.0}% clear 3D sightline{} · {} across {:.1} mi",
                    crowd_desc,
                    effective_rt_mi,
                    gain_ft,
                    vis * 100.0,
                    canopy_note,
                    face_light.light_angle_label,
                    dist_to_subj_mi
                );
                let (phenom, fc_reason, gate_open) = if let Some(ref fc) = fc_opt {
                    (
                        fc.phenomenon.clone(),
                        fc.causal_reason.clone(),
                        fc.horizon_gate_open_pct,
                    )
                } else if let Some(rep) = weather {
                    (
                        format!(
                            "{} ({})",
                            rep.verdict.light_quality_grade.label(),
                            rep.verdict.headline
                        ),
                        rep.verdict.light_quality_summary.clone(),
                        (rep.verdict.visual_state.direct_transmittance * 100.0).round(),
                    )
                } else {
                    (
                        format!("{} {}", phase.label(), geom_lbl),
                        "Solar ephemeris & 3D DEM normal/LOS verified".to_string(),
                        75.0,
                    )
                };

                // Normalize overall photographic score (archetype-aware so Giant Softbox isn't falsely capped!)
                let norm_arch_geom = ((arch_geom_score + 10.0) / 56.0).clamp(0.0, 1.0);
                let mut display_raw = vis * 22.0
                    + norm_arch_geom * 30.0
                    + (eff_fc_score / 100.0) * 38.0
                    + canopy_rank_adj * 0.65
                    + if crowd_tier == CrowdTier::QuietGem {
                        8.0
                    } else if crowd_tier == CrowdTier::LowCrowd {
                        5.0
                    } else {
                        2.0
                    };
                if eff_fc_score < 32.0 {
                    display_raw = display_raw.min(eff_fc_score + 18.0);
                }
                let display_score = display_raw.clamp(15.0, 98.0).round() as u8;
                let spot_label = if vantage_source == "3D Ridge" {
                    format!("{:.1} mi away · {:.0} ft", dist_to_subj_mi, z * 3.28084)
                } else {
                    format!("{:.1} mi RT · {:.0} ft", effective_rt_mi, z * 3.28084)
                };

                best = Some(Candidate {
                    rec: HiddenGemRecommendation {
                        rank: 0,
                        trail_name: trail_name.to_string(),
                        spot_label,
                        lat,
                        lon,
                        elev_m: z,
                        target_name: target_name.to_string(),
                        crowd_tier,
                        canopy_status: canopy_st,
                        distance_from_trailhead_mi: (mi_from_th * 10.0).round() / 10.0,
                        round_trip_mi: (effective_rt_mi * 10.0).round() / 10.0,
                        gain_to_spot_ft: gain_ft,
                        hike_minutes_one_way: hike_min,
                        headlamp_needed: headlamp,
                        transit_plan,
                        visibility_fraction: vis,
                        distance_to_subject_mi: dist_to_subj_mi,
                        recommended_focal_mm: focal_str.to_string(),
                        focal_mm_numeric: focal_num,
                        lighting_label: face_light.light_angle_label.to_string(),
                        lighting_rgb: [
                            (rgb_f[0] * 255.0) as u8,
                            (rgb_f[1] * 255.0) as u8,
                            (rgb_f[2] * 255.0) as u8,
                        ],
                        best_date_str: d_str.clone(),
                        best_day_label: d_lbl.clone(),
                        best_phase: phase,
                        best_window_str: format!(
                            "{}–{}",
                            fmt_hhmm_short(w_s),
                            fmt_hhmm_short(w_e)
                        ),
                        peak_hour: peak_h,
                        leave_trailhead_str: leave_str,
                        overall_score: display_score,
                        light_forecast_score: eff_fc_score.round() as u8,
                        horizon_gate_open_pct: gate_open,
                        phenomenon: phenom,
                        why_hidden_gem,
                        forecast_reason: fc_reason,
                        alternate_days: alt_days,
                        matched_archetype: active_arch,
                        vantage_source,
                        raking_light_pct: (face_light.facing_raking_score * 100.0)
                            .round()
                            .clamp(0.0, 100.0) as u8,
                        fog_clearance_note: fog_note,
                        light_match_reason,
                    },
                    sort_score: raw,
                    view_az_deg: view_az,
                });
            }
        }
        best
    };

    // 1. Evaluate discovered hiking trails (coarse-to-fine: pick top 3 vertices per trail by LOS + framing,
    //    then run exact 7-point 3D DEM surface-normal lighting & archetype matching!)
    for tr in trails {
        if tr.coords.len() < 2 {
            continue;
        }
        let mut cum_m = 0.0_f64;
        let mut cum_gain_m = 0.0_f64;
        let mut prev_z: Option<f32> = None;

        let mut gem_bonus = match tr.crowd_tier {
            CrowdTier::QuietGem => 22.0_f32,
            CrowdTier::LowCrowd => 14.0_f32,
            CrowdTier::Popular => 1.0_f32,
        };
        if is_famous_crowded_corridor(&tr.name) {
            gem_bonus -= 11.0;
        }
        if is_generic_connector_name(&tr.name) {
            gem_bonus -= 15.0;
        }

        // Collect coarse-ranked vertices along this trail (so we evaluate 3D face normals on top 3 per trail)
        struct RawVert {
            coarse: f32,
            lat: f64,
            lon: f64,
            z: f32,
            vis: f32,
            dist_to_subj_mi: f64,
            mi_from_th: f32,
            effective_rt_mi: f32,
            gain_ft: u32,
            canopy_st: CanopyStatus,
        }
        let mut trail_verts: Vec<RawVert> = Vec::new();
        let active_arch_hint = target_archetype_override
            .or(forecast_dominant_arch)
            .unwrap_or(LightArchetypeId::FilteredGold);

        for (i, c) in tr.coords.iter().enumerate() {
            let lon = c[0];
            let lat = c[1];
            let east = (lon - scene.origin_lon) * m_per_lon;
            let north = (lat - scene.origin_lat) * METERS_PER_DEG_LAT;
            let z = scene.sample_elev_m(east, north);

            if i > 0 {
                let p = tr.coords[i - 1];
                cum_m += haversine_m(p[1], p[0], lat, lon);
                if let Some(pz) = prev_z {
                    if z > pz + 1.5 {
                        cum_gain_m += (z - pz) as f64;
                    }
                }
            }
            prev_z = Some(z);

            let vis = tr
                .vertex_visibility
                .get(i)
                .copied()
                .unwrap_or(tr.max_visibility);
            if vis < 0.42 {
                continue;
            }
            let dist_to_subj_m = haversine_m(lat, lon, target_lat, target_lon);
            let dist_to_subj_mi = dist_to_subj_m / 1609.344;
            if !(0.20..=11.0).contains(&dist_to_subj_mi) {
                continue;
            }
            let mi_from_th = (cum_m / 1609.344).max(0.1) as f32;
            let rt_mi = (mi_from_th * 2.0).max(0.2);
            let effective_rt_mi = if !dist_range.is_any() {
                if dist_range.contains_round_trip(rt_mi) {
                    rt_mi
                } else if dist_range.contains_round_trip(tr.distance_mi) && mi_from_th >= 0.35 {
                    tr.distance_mi
                } else {
                    continue;
                }
            } else {
                rt_mi
            };
            let canopy_st = tr
                .vertex_canopy
                .get(i)
                .copied()
                .unwrap_or(CanopyStatus::Unknown);
            let gain_ft = (cum_gain_m * 3.28084).round().max(0.0) as u32;

            // Coarse pre-rank favors clear LOS, archetype framing distance, and fog-lid breakout
            let dist_pref = if active_arch_hint == LightArchetypeId::GiantSoftbox {
                (2.5 - dist_to_subj_mi as f32).clamp(-4.0, 2.5) * 4.0
            } else if (0.75..=4.8).contains(&dist_to_subj_mi) {
                8.0
            } else {
                3.0
            };
            let fog_pref = if fog_density >= 0.14 && fog_top_m > 30.0 {
                if z >= fog_top_m + 35.0 { 12.0 } else { -8.0 }
            } else {
                0.0
            };
            let coarse = vis * 25.0 + dist_pref + fog_pref;
            trail_verts.push(RawVert {
                coarse,
                lat,
                lon,
                z,
                vis,
                dist_to_subj_mi,
                mi_from_th,
                effective_rt_mi,
                gain_ft,
                canopy_st,
            });
        }

        trail_verts.sort_by(|a, b| b.coarse.total_cmp(&a.coarse));
        let mut best_for_trail: Option<Candidate> = None;
        for rv in trail_verts.into_iter().take(3) {
            if let Some(cand) = eval_point_best(
                &tr.name,
                "Trail",
                tr.crowd_tier,
                rv.canopy_st,
                rv.lat,
                rv.lon,
                rv.z,
                rv.vis,
                rv.dist_to_subj_mi,
                rv.mi_from_th,
                rv.effective_rt_mi,
                rv.gain_ft,
                gem_bonus,
            ) {
                if best_for_trail
                    .as_ref()
                    .map(|b| cand.sort_score > b.sort_score)
                    .unwrap_or(true)
                {
                    best_for_trail = Some(cand);
                }
            }
        }
        if let Some(c) = best_for_trail {
            candidates.push(c);
        }
    }

    // 2. Global Backcountry / Zero-Trail 3D DEM Ridge Scanner:
    // Whenever discovered trails yield < 3 clear vantages (e.g. backcountry peaks, Dolomites off-trail,
    // Patagonia, Iceland, Safari plains, or while trails are still loading), scan the loaded 3D DEM!
    if candidates.len() < 3 && dist_range.is_any() {
        let scanned = scene.scan_terrain_vantages(target_lat, target_lon, 18);
        for sv in scanned {
            let approx_mi = (sv.dist_to_subject_mi as f32 * 0.5).clamp(0.2, 4.0);
            let approx_gain = ((sv.elev_m - scene.min_elev_m).max(0.0) * 0.35 * 3.28084).round() as u32;
            if let Some(cand) = eval_point_best(
                &sv.label,
                "3D Ridge",
                CrowdTier::QuietGem,
                CanopyStatus::Open,
                sv.lat,
                sv.lon,
                sv.elev_m,
                sv.visibility_fraction,
                sv.dist_to_subject_mi,
                approx_mi,
                approx_mi * 2.0,
                approx_gain,
                14.0,
            ) {
                candidates.push(cand);
            }
        }
    }

    candidates.sort_by(|a, b| {
        b.sort_score
            .partial_cmp(&a.sort_score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    // Greedily pick Top 3 (or Top 5 when a distance range like 3-5 mi is active) spatially distinct vantages!
    let target_count = if dist_range.is_any() { 3 } else { 5 };
    fn base_trail_name(s: &str) -> &str {
        s.split(" (").next().unwrap_or(s).trim()
    }
    let mut picked: Vec<Candidate> = Vec::with_capacity(target_count);
    for strict_diversity in [true, false] {
        for cand in &candidates {
            if picked.len() >= target_count {
                break;
            }
            let cand_base = base_trail_name(&cand.rec.trail_name);
            if picked
                .iter()
                .any(|p| base_trail_name(&p.rec.trail_name).eq_ignore_ascii_case(cand_base))
            {
                continue;
            }
            let min_dist_m = if strict_diversity { 450.0 } else { 180.0 };
            let too_close = picked
                .iter()
                .any(|p| haversine_m(p.rec.lat, p.rec.lon, cand.rec.lat, cand.rec.lon) < min_dist_m);
            if too_close {
                continue;
            }
            if strict_diversity {
                let same_angle = picked.iter().any(|p| {
                    let mut d = (p.view_az_deg - cand.view_az_deg).rem_euclid(360.0);
                    if d > 180.0 {
                        d = 360.0 - d;
                    }
                    d < 18.0
                });
                if same_angle && candidates.len() >= 6 {
                    continue;
                }
            }
            picked.push(Candidate {
                rec: cand.rec.clone(),
                sort_score: cand.sort_score,
                view_az_deg: cand.view_az_deg,
            });
        }
    }

    picked
        .into_iter()
        .enumerate()
        .map(|(idx, mut c)| {
            c.rec.rank = (idx + 1) as u8;
            c.rec
        })
        .collect()
}

/// One elevation + 3D visibility sample along a trail's mile-by-mile hike profile.
#[derive(Debug, Clone, Copy)]
pub struct TrailProfileSample {
    pub dist_mi: f32,
    pub elev_ft: f32,
    pub visibility: f32,
    pub lat: f64,
    pub lon: f64,
}

/// Complete mile-by-mile hike intelligence profile for a selected trail, overlaying live
/// Cloud Base (`LCL` / marine fog ceiling) and Freezing/Snow Line onto the elevation climb.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct TrailHikeProfile {
    pub trail_name: String,
    pub distance_mi: f32,
    pub gain_ft: u32,
    pub paced_minutes: u32,
    pub min_elev_ft: f32,
    pub max_elev_ft: f32,
    pub trailhead_lat: f64,
    pub trailhead_lon: f64,
    pub vantage_lat: f64,
    pub vantage_lon: f64,
    pub vantage_dist_mi: f32,
    pub cloud_base_ft: Option<f32>,
    pub freezing_level_ft: Option<f32>,
    /// `(milepost, elev_ft)` where the climb breaks out above the fog / LCL cloud ceiling.
    pub fog_breakout_mi: Option<(f32, f32)>,
    /// `(milepost, elev_ft)` where the climb rises above the forecast freezing / snow line.
    pub snow_entry_mi: Option<(f32, f32)>,
    /// First milepost along the hike where 3D line-of-sight to the subject reaches `>= 45%`.
    pub first_clear_view_mi: Option<f32>,
    pub samples: Vec<TrailProfileSample>,
}

/// Builds a mile-by-mile elevation, visibility, fog-breakout, and snow-line profile for `trail`.
pub fn build_trail_hike_profile(
    trail: &PhotoTrail,
    scene: &TerrainSceneData,
    cloud_base_m: Option<f32>,
    freezing_level_m: Option<f32>,
    pace: HikingPace,
) -> TrailHikeProfile {
    let m_per_lon = meters_per_deg_lon(scene.origin_lat).max(100.0);
    let mut raw: Vec<TrailProfileSample> = Vec::with_capacity(trail.coords.len().max(2));
    let mut cum_m = 0.0_f64;

    if trail.coords.is_empty() {
        let east = (trail.vantage_lon - scene.origin_lon) * m_per_lon;
        let north = (trail.vantage_lat - scene.origin_lat) * METERS_PER_DEG_LAT;
        let elev_ft = scene.sample_elev_m(east, north) * 3.28084;
        raw.push(TrailProfileSample {
            dist_mi: 0.0,
            elev_ft,
            visibility: trail.max_visibility,
            lat: trail.vantage_lat,
            lon: trail.vantage_lon,
        });
    } else {
        for (i, pt) in trail.coords.iter().enumerate() {
            if i > 0 {
                let prev = trail.coords[i - 1];
                let dx = (pt[0] - prev[0]) * m_per_lon;
                let dy = (pt[1] - prev[1]) * METERS_PER_DEG_LAT;
                cum_m += (dx * dx + dy * dy).sqrt();
            }
            let east = (pt[0] - scene.origin_lon) * m_per_lon;
            let north = (pt[1] - scene.origin_lat) * METERS_PER_DEG_LAT;
            let elev_ft = scene.sample_elev_m(east, north) * 3.28084;
            let vis = trail
                .vertex_visibility
                .get(i)
                .copied()
                .unwrap_or(trail.max_visibility);
            raw.push(TrailProfileSample {
                dist_mi: (cum_m / 1609.344) as f32,
                elev_ft,
                visibility: vis,
                lat: pt[1],
                lon: pt[0],
            });
        }
    }

    // Downsample cleanly to <= 96 vertices for crisp HUD plotting while keeping endpoints & peak visibility
    let samples = if raw.len() > 96 {
        let step = (raw.len() - 1) as f32 / 95.0;
        (0..96)
            .map(|k| raw[((k as f32 * step).round() as usize).min(raw.len() - 1)])
            .collect()
    } else {
        raw
    };

    let mut min_elev_ft = f32::INFINITY;
    let mut max_elev_ft = f32::NEG_INFINITY;
    let mut vantage_dist_mi = 0.0_f32;
    let mut best_vantage_d2 = f64::INFINITY;
    let mut first_clear_view_mi = None;

    for s in &samples {
        min_elev_ft = min_elev_ft.min(s.elev_ft);
        max_elev_ft = max_elev_ft.max(s.elev_ft);
        if first_clear_view_mi.is_none() && s.visibility >= 0.45 {
            first_clear_view_mi = Some(s.dist_mi);
        }
        let dlat = s.lat - trail.vantage_lat;
        let dlon = s.lon - trail.vantage_lon;
        let d2 = dlat * dlat + dlon * dlon;
        if d2 < best_vantage_d2 {
            best_vantage_d2 = d2;
            vantage_dist_mi = s.dist_mi;
        }
    }
    if !min_elev_ft.is_finite() {
        min_elev_ft = 0.0;
        max_elev_ft = 100.0;
    }

    let cloud_base_ft = cloud_base_m.map(|m| m * 3.28084);
    let freezing_level_ft = freezing_level_m.map(|m| m * 3.28084);

    // Detect Fog / Marine-Layer Breakout: trail starts below cloud_base_ft and climbs cleanly above it!
    let fog_breakout_mi = cloud_base_ft.and_then(|cb_ft| {
        let mut saw_below = false;
        for w in samples.windows(2) {
            if w[0].elev_ft < cb_ft {
                saw_below = true;
            }
            if saw_below && w[0].elev_ft < cb_ft && w[1].elev_ft >= cb_ft {
                let frac = ((cb_ft - w[0].elev_ft) / (w[1].elev_ft - w[0].elev_ft).max(1.0))
                    .clamp(0.0, 1.0);
                let mi = w[0].dist_mi + (w[1].dist_mi - w[0].dist_mi) * frac;
                return Some((mi, cb_ft));
            }
        }
        None
    });

    // Detect Freezing / Snow Line crossing: trail climbs into sub-freezing elevation!
    let snow_entry_mi = freezing_level_ft.and_then(|fz_ft| {
        if let Some(first) = samples.first() {
            if first.elev_ft >= fz_ft {
                return Some((0.0, first.elev_ft));
            }
        }
        for w in samples.windows(2) {
            if w[0].elev_ft < fz_ft && w[1].elev_ft >= fz_ft {
                let frac = ((fz_ft - w[0].elev_ft) / (w[1].elev_ft - w[0].elev_ft).max(1.0))
                    .clamp(0.0, 1.0);
                let mi = w[0].dist_mi + (w[1].dist_mi - w[0].dist_mi) * frac;
                return Some((mi, fz_ft));
            }
        }
        None
    });

    let (th_lat, th_lon) = samples
        .first()
        .map(|s| (s.lat, s.lon))
        .unwrap_or((trail.vantage_lat, trail.vantage_lon));

    TrailHikeProfile {
        trail_name: trail.name.clone(),
        distance_mi: trail.distance_mi,
        gain_ft: trail.gain_ft,
        paced_minutes: trail.paced_hike_minutes(pace),
        min_elev_ft,
        max_elev_ft,
        trailhead_lat: th_lat,
        trailhead_lon: th_lon,
        vantage_lat: trail.vantage_lat,
        vantage_lon: trail.vantage_lon,
        vantage_dist_mi,
        cloud_base_ft,
        freezing_level_ft,
        fog_breakout_mi,
        snow_entry_mi,
        first_clear_view_mi,
        samples,
    }
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

/// Generates a standard GPX 1.1 document for Apple Watch, Garmin, Gaia GPS, and AllTrails,
/// bundling the full trail track + named waypoints (`Trailhead`, `Cloud Breakout`, `Tripod Vantage`, `Target`).
pub fn build_trail_gpx_xml(
    trail: &PhotoTrail,
    profile: &TrailHikeProfile,
    target_lat: f64,
    target_lon: f64,
    target_name: &str,
    date_str: &str,
) -> String {
    let mut out = String::with_capacity(4096);
    let esc_name = xml_escape(&trail.name);
    let esc_tgt = xml_escape(target_name);
    out.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    out.push_str("<gpx version=\"1.1\" creator=\"PhotoPlanner Desktop\" xmlns=\"http://www.topografix.com/GPX/1/1\">\n");
    out.push_str("  <metadata>\n");
    out.push_str(&format!("    <name>{} — {}</name>\n", esc_name, esc_tgt));
    out.push_str(&format!(
        "    <desc>{:.1} mi · +{} ft · ~{} min · {} · Planned {}</desc>\n",
        trail.distance_mi,
        trail.gain_ft,
        profile.paced_minutes,
        xml_escape(&trail.best_light),
        xml_escape(date_str)
    ));
    out.push_str("  </metadata>\n");

    // Waypoint 1: Trailhead
    out.push_str(&format!(
        "  <wpt lat=\"{:.6}\" lon=\"{:.6}\">\n    <name>Trailhead: {}</name>\n    <sym>Trail Head</sym>\n  </wpt>\n",
        profile.trailhead_lat, profile.trailhead_lon, esc_name
    ));
    // Waypoint 2: Optional Fog / Cloud-Base Breakout
    if let Some((brk_mi, brk_ft)) = profile.fog_breakout_mi {
        if let Some(s) = profile
            .samples
            .iter()
            .min_by(|a, b| (a.dist_mi - brk_mi).abs().total_cmp(&(b.dist_mi - brk_mi).abs()))
        {
            out.push_str(&format!(
                "  <wpt lat=\"{:.6}\" lon=\"{:.6}\">\n    <ele>{:.1}</ele>\n    <name>Fog Breakout (Mi {:.1} · {:.0} ft)</name>\n    <sym>Scenic Area</sym>\n  </wpt>\n",
                s.lat,
                s.lon,
                brk_ft / 3.28084,
                brk_mi,
                brk_ft
            ));
        }
    }
    // Waypoint 3: Best Tripod Vantage
    out.push_str(&format!(
        "  <wpt lat=\"{:.6}\" lon=\"{:.6}\">\n    <name>Tripod Spot: {} (Mi {:.1})</name>\n    <sym>Scenic Area</sym>\n  </wpt>\n",
        profile.vantage_lat, profile.vantage_lon, esc_name, profile.vantage_dist_mi
    ));
    // Waypoint 4: Subject Target
    out.push_str(&format!(
        "  <wpt lat=\"{:.6}\" lon=\"{:.6}\">\n    <name>Subject: {}</name>\n    <sym>Summit</sym>\n  </wpt>\n",
        target_lat, target_lon, esc_tgt
    ));

    // Full elevation-tagged GPS track
    out.push_str("  <trk>\n");
    out.push_str(&format!("    <name>{}</name>\n", esc_name));
    out.push_str("    <trkseg>\n");
    for s in &profile.samples {
        out.push_str(&format!(
            "      <trkpt lat=\"{:.6}\" lon=\"{:.6}\"><ele>{:.1}</ele></trkpt>\n",
            s.lat,
            s.lon,
            s.elev_ft / 3.28084
        ));
    }
    out.push_str("    </trkseg>\n");
    out.push_str("  </trk>\n");
    out.push_str("</gpx>\n");
    out
}

/// Writes `<trail_slug>_<date>.gpx` to `~/Downloads` (or `/tmp` fallback) for instant AirDrop / Garmin import.
pub fn export_trail_gpx(
    trail: &PhotoTrail,
    profile: &TrailHikeProfile,
    target_lat: f64,
    target_lon: f64,
    target_name: &str,
    date_str: &str,
) -> std::io::Result<PathBuf> {
    let dir = std::env::var("HOME")
        .map(|h| PathBuf::from(h).join("Downloads"))
        .ok()
        .filter(|p| p.exists())
        .unwrap_or_else(|| PathBuf::from("/tmp"));
    let slug: String = trail
        .name
        .to_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .take(40)
        .collect();
    let filename = format!(
        "photoplanner_{}_{}.gpx",
        slug.trim_matches('_'),
        date_str.replace('-', "")
    );
    let path = dir.join(filename);
    let xml = build_trail_gpx_xml(trail, profile, target_lat, target_lon, target_name, date_str);
    std::fs::write(&path, xml)?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pp_render::NestedImageryAtlases;
    use pp_weather::{
        score_day_light_window, synthesize_verdict, HourlySurfacePoint, LightWindowInputs,
        ModelConsensus,
    };

    fn make_flat_test_scene(origin_lat: f64, origin_lon: f64) -> TerrainSceneData {
        let res = 32u32;
        let heights_m = vec![2000.0_f32; (res * res) as usize];
        let detail_rgba = vec![128u8; (res * res * 4) as usize];
        TerrainSceneData {
            origin_lat,
            origin_lon,
            span_m: 20_000.0,
            height_res: res,
            heights_m,
            detail_rgba,
            min_elev_m: 2000.0,
            max_elev_m: 2000.0,
            center_elev_m: 2000.0,
            imagery: NestedImageryAtlases {
                near_res: 2,
                near_span_m: 2000.0,
                near_rgba: vec![128u8; 16],
                wide_res: 2,
                wide_span_m: 20_000.0,
                wide_rgba: vec![128u8; 16],
                has_live_imagery: false,
            },
            trees: Vec::new(),
        }
    }

    #[test]
    fn test_trail_visibility_fades_blocked_points_to_dull_grey() {
        // Unobstructed front-lit point -> vivid warm gold & wide ribbon
        let (col_clear, w_clear) = trail_vertex_color_and_width(
            37.7281, -119.5738, 37.7459, -119.5332, 240.0, 4.0, 1.0, 0.9,
        );
        // Blocked point (visibility == 0.0) -> dull neutral grey & narrow low-alpha ribbon
        let (col_blocked, w_blocked) = trail_vertex_color_and_width(
            37.7281, -119.5738, 37.7459, -119.5332, 240.0, 4.0, 0.0, 0.9,
        );

        let chroma_clear =
            (col_clear[0] - col_clear[2]).abs().max((col_clear[0] - col_clear[1]).abs());
        let chroma_blocked =
            (col_blocked[0] - col_blocked[2]).abs().max((col_blocked[0] - col_blocked[1]).abs());
        assert!(chroma_clear > 0.65, "Clear front-lit trail should be vivid gold");
        assert!(chroma_blocked < 0.10, "Blocked trail must fade to dull neutral grey");
        assert!(col_clear[3] > col_blocked[3] + 0.35);
        assert!(w_clear > w_blocked + 4.0);
    }

    #[test]
    fn test_hidden_gem_recommender_prefers_quiet_visible_trails_and_best_forecast_day() {
        let target_lat = 37.7459;
        let target_lon = -119.5332;
        let scene = make_flat_test_scene(target_lat, target_lon);

        let make_trail = |name: &str, crowd: CrowdTier, lat: f64, lon: f64, vis: f32| PhotoTrail {
            name: name.to_string(),
            distance_mi: 3.4,
            gain_ft: 850,
            best_light: "Front-Lit".to_string(),
            vantage_lat: lat,
            vantage_lon: lon,
            light_category: LightCategory::Alpenglow,
            crowd_tier: crowd,
            hike_minutes: 65,
            headlamp_needed: true,
            source_tag: "USGS".to_string(),
            nudges: Vec::new(),
            coords: vec![[lon - 0.005, lat - 0.005], [lon, lat]],
            vertex_visibility: vec![vis, vis],
            max_visibility: vis,
            vertex_canopy: vec![CanopyStatus::Open, CanopyStatus::Open],
            best_canopy_status: CanopyStatus::Open,
        };

        let trails = vec![
            // Blocked trail -> must be excluded!
            make_trail("Blocked Creek Spur", CrowdTier::QuietGem, 37.730, -119.560, 0.15),
            // Famous crowded trail -> should rank BELOW quiet visible gems
            make_trail("Mist Trail", CrowdTier::Popular, 37.732, -119.555, 0.95),
            // 3 distinct quiet/low-crowd gems surrounding Half Dome from different angles
            make_trail("Pohono Rim Spur", CrowdTier::QuietGem, 37.728, -119.574, 0.96),
            make_trail("Snow Creek Overlook", CrowdTier::QuietGem, 37.766, -119.546, 0.92),
            make_trail("Panorama Bench", CrowdTier::LowCrowd, 37.724, -119.548, 0.90),
        ];

        let rainy_today = score_day_light_window(
            "2026-11-30",
            "Today",
            LightPhase::Sunset,
            LightWindowInputs {
                peak_hour_local: 16.3,
                window_start_h: 15.9,
                window_end_h: 16.8,
                local_low_pct: 95.0,
                local_mid_pct: 95.0,
                local_high_pct: 85.0,
                gate_low_pct: 92.0,
                gate_mid_pct: 90.0,
                gate_high_pct: 80.0,
                gate_precip_mm: 2.0,
                precip_prob_pct: 90.0,
                precip_mm_hr: 2.4,
                snowfall_cm_hr: 0.0,
                prior_3h_precip_prob_pct: 90.0,
                prior_3h_precip_mm: 2.0,
                temp_c: 5.0,
                wind_kmh: 14.0,
                visibility_m: 6000.0,
                ..Default::default()
            },
        );
        let epic_wed = score_day_light_window(
            "2026-12-02",
            "Wed Dec 2",
            LightPhase::Sunset,
            LightWindowInputs {
                peak_hour_local: 16.25,
                window_start_h: 15.85,
                window_end_h: 16.75,
                local_low_pct: 12.0,
                local_mid_pct: 32.0,
                local_high_pct: 48.0,
                gate_low_pct: 5.0,
                gate_mid_pct: 10.0,
                gate_high_pct: 20.0,
                gate_precip_mm: 0.0,
                precip_prob_pct: 10.0,
                precip_mm_hr: 0.0,
                snowfall_cm_hr: 0.0,
                prior_3h_precip_prob_pct: 55.0,
                prior_3h_precip_mm: 0.7,
                temp_c: 6.0,
                wind_kmh: 9.0,
                visibility_m: 30000.0,
                ..Default::default()
            },
        );
        let epic_thu_sr = score_day_light_window(
            "2026-12-03",
            "Thu Dec 3",
            LightPhase::Sunrise,
            LightWindowInputs {
                peak_hour_local: 7.05,
                window_start_h: 6.65,
                window_end_h: 7.45,
                local_low_pct: 10.0,
                local_mid_pct: 25.0,
                local_high_pct: 45.0,
                gate_low_pct: 6.0,
                gate_mid_pct: 10.0,
                gate_high_pct: 20.0,
                gate_precip_mm: 0.0,
                precip_prob_pct: 5.0,
                precip_mm_hr: 0.0,
                snowfall_cm_hr: 0.0,
                prior_3h_precip_prob_pct: 0.0,
                prior_3h_precip_mm: 0.0,
                temp_c: 1.0,
                wind_kmh: 8.0,
                visibility_m: 32000.0,
                ..Default::default()
            },
        );

        let surface = HourlySurfacePoint {
            time_iso: "2026-11-30T16:00".into(),
            temp_c: 5.0,
            dewpoint_c: 3.0,
            rh_pct: 85.0,
            cloud_total_pct: 95.0,
            cloud_low_pct: 90.0,
            cloud_mid_pct: 90.0,
            cloud_high_pct: 85.0,
            precip_prob_pct: 90.0,
            precip_mm_hr: 2.0,
            rain_mm_hr: 2.0,
            snowfall_cm_hr: 0.0,
            weather_code: 63,
            wind_speed_kmh: 12.0,
            wind_gust_kmh: 20.0,
            wind_dir_deg: 220.0,
            visibility_m: 8000.0,
            freezing_level_m: 2900.0,
            cape_jkg: 0.0,
            pbl_height_m: 1000.0,
            ..Default::default()
        };
        let consensus = ModelConsensus {
            model_names: vec!["HRRR".into()],
            cloud_total_pcts: vec![90.0],
            precip_mm_vals: vec![2.0],
            spread_cloud_pct: 5.0,
            ..Default::default()
        };
        let verdict = synthesize_verdict(&surface, 2690.0, None, None, &consensus, None, None, None, None, None);

        let rep = WeatherReport {
            lat: target_lat,
            lon: target_lon,
            target_elev_m: 2690.0,
            date_str: "2026-11-30".to_string(),
            local_hour: 16,
            utc_offset_seconds: -8 * 3600,
            sun_azimuth_deg: 240.0,
            sun_elevation_deg: 4.0,
            tier: 1,
            fetch_ms: 120,
            used_nested_grid: false,
            hrrr_cycle: None,
            hrrr_bracket_count: 0,
            surface,
            hourly: Vec::new(),
            daily_outlook: Vec::new(),
            seven_day_light_windows: vec![rainy_today, epic_wed, epic_thu_sr],
            consensus,
            nws: None,
            corridor_ray: None,
            sky_dome_fire: None,
            corridor_lut: None,
            corridor_stations: Vec::new(),
            tropospheric_hourly: Vec::new(),
            corridor_slab: None,
            goes_nowcast: None,
            metar: None,
            hrrr_surface: None,
            hrrr_valid_hour: None,
            hourly_gate_trans_pct: Vec::new(),
            hourly_sunrise_gate_trans_pct: Vec::new(),
            hourly_sunset_gate_trans_pct: Vec::new(),
            hourly_corridor_blocker_km: Vec::new(),
            raob: None,
            consensus_diagnostics: None,
            source_attributions: Vec::new(),
            terrain_horizon_ring_deg: Vec::new(),
            orographic_adjustment: None,
            verdict,
        };

        let gems = recommend_hidden_gem_spots(
            &trails,
            &scene,
            target_lat,
            target_lon,
            "Half Dome",
            "2026-11-30",
            HikingPace::Standard,
            HikeDistanceRange::ANY,
            Some(&rep),
        );
        assert_eq!(gems.len(), 3, "Should recommend 3 distinct hidden gems");
        assert!(
            gems.iter().all(|g| g.trail_name != "Blocked Creek Spur"),
            "Blocked trail must never be recommended"
        );
        assert!(
            gems.iter().all(|g| g.trail_name != "Mist Trail"),
            "Quiet/Low-crowd gems should outrank crowded Mist Trail"
        );
        // Every recommended gem must pick Wed Dec 2 or Thu Dec 3 — NEVER rainy Today (2026-11-30)!
        assert!(
            gems.iter().all(|g| g.best_date_str != "2026-11-30"),
            "Must pair hidden gems with clear/fire forecast days, not rainy Today: {:?}",
            gems.iter().map(|g| &g.best_date_str).collect::<Vec<_>>()
        );
        assert!(gems[0].overall_score >= 75);

        // Now verify 3-5 mile distance-range filter returns ONLY 3-5 mi matching trails!
        let mid_gems = recommend_hidden_gem_spots(
            &trails,
            &scene,
            target_lat,
            target_lon,
            "Half Dome",
            "2026-11-30",
            HikingPace::Standard,
            HikeDistanceRange::MID_3_5,
            Some(&rep),
        );
        assert!(
            !mid_gems.is_empty(),
            "Expected at least one 3-5 mi trail match"
        );
        assert!(
            mid_gems
                .iter()
                .all(|g| HikeDistanceRange::MID_3_5.contains_round_trip(g.round_trip_mi)),
            "All 3-5 mi recommendations must satisfy distance range: {:?}",
            mid_gems.iter().map(|g| (&g.trail_name, g.round_trip_mi)).collect::<Vec<_>>()
        );
    }

    #[test]
    fn test_hike_transit_plan_scales_with_pace_and_flags_dark_return() {
        // 2.0 mi one-way (4.0 mi RT) + 1,100 ft gain for sunset window 17:15-17:50 (official sunset 18:00)
        let slow = compute_hike_transit_plan(2.0, 1100, 17.25, 17.83, 6.5, 18.0, HikingPace::Slow);
        let std = compute_hike_transit_plan(2.0, 1100, 17.25, 17.83, 6.5, 18.0, HikingPace::Standard);
        let fast = compute_hike_transit_plan(2.0, 1100, 17.25, 17.83, 6.5, 18.0, HikingPace::Fast);

        assert!(
            slow.outbound_min > std.outbound_min && std.outbound_min > fast.outbound_min,
            "Expected Slow ({}) > Std ({}) > Fast ({}) outbound minutes",
            slow.outbound_min,
            std.outbound_min,
            fast.outbound_min
        );
        assert!(
            std.depart_trailhead_h < 17.0,
            "Departure should be well before 17:15 window, got {:.2}h",
            std.depart_trailhead_h
        );
        // Back at trailhead after 18:27 civil dusk => dark return + headlamp required!
        assert!(
            std.return_in_dark && std.headlamp_needed && std.dark_return_min >= 10,
            "Expected dark return headlamp warning: {:?}",
            std
        );
    }

    #[test]
    fn test_trail_hike_profile_detects_fog_breakout_snow_line_and_gpx_xml() {
        let mut scene = make_flat_test_scene(37.90, -122.60);
        // Build a climbing ramp from west (150m) to east (2750m)
        let res = scene.height_res as usize;
        for row in 0..res {
            for col in 0..res {
                let frac = col as f32 / (res - 1) as f32;
                scene.heights_m[row * res + col] = 150.0 + frac * 2600.0;
            }
        }
        let coords: Vec<[f64; 2]> = (0..12)
            .map(|i| {
                let f = i as f64 / 11.0;
                [-122.65 + f * 0.10, 37.90]
            })
            .collect();
        let trail = PhotoTrail {
            name: "Mt. Tam & Fog Ridge".to_string(),
            distance_mi: 4.2,
            gain_ft: 2400,
            best_light: "Sunset".to_string(),
            vantage_lat: 37.90,
            vantage_lon: -122.56,
            light_category: LightCategory::Alpenglow,
            crowd_tier: CrowdTier::QuietGem,
            hike_minutes: 95,
            headlamp_needed: true,
            source_tag: "TEST".to_string(),
            nudges: vec![],
            coords,
            vertex_visibility: vec![0.1, 0.2, 0.3, 0.6, 0.8, 0.9, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            max_visibility: 1.0,
            vertex_canopy: vec![CanopyStatus::Open; 12],
            best_canopy_status: CanopyStatus::Open,
        };
        let prof = build_trail_hike_profile(
            &trail,
            &scene,
            Some(950.0),  // Fog/LCL ceiling at ~3,117 ft
            Some(1950.0), // Freezing/Snow line at ~6,398 ft
            HikingPace::Standard,
        );
        assert!(
            prof.fog_breakout_mi.is_some(),
            "Expected fog breakout mile above 950m LCL: {:?}",
            prof.fog_breakout_mi
        );
        assert!(
            prof.snow_entry_mi.is_some(),
            "Expected snow entry mile above 1950m freezing line: {:?}",
            prof.snow_entry_mi
        );
        assert!(prof.first_clear_view_mi.is_some());

        let xml = build_trail_gpx_xml(&trail, &prof, 37.92, -122.55, "East Peak", "2026-12-02");
        assert!(xml.contains("<gpx version=\"1.1\""));
        assert!(xml.contains("Mt. Tam &amp; Fog Ridge"));
        assert!(xml.contains("Fog Breakout"));
        assert!(xml.contains("Tripod Spot"));
        assert!(xml.contains("<trkpt "));
    }

    #[test]
    fn test_three_state_canopy_trail_coloring() {
        let (open_rgba, open_w) = trail_vertex_color_and_width_with_canopy(
            37.73, -119.60, 37.745, -119.533, 250.0, 12.0, 1.0, 0.9, CanopyStatus::Open, 0,
        );
        let (part_hi, _) = trail_vertex_color_and_width_with_canopy(
            37.73, -119.60, 37.745, -119.533, 250.0, 12.0, 1.0, 0.9, CanopyStatus::Partial, 0,
        );
        let (part_lo, _) = trail_vertex_color_and_width_with_canopy(
            37.73, -119.60, 37.745, -119.533, 250.0, 12.0, 1.0, 0.9, CanopyStatus::Partial, 2,
        );
        let (occ_rgba, occ_w) = trail_vertex_color_and_width_with_canopy(
            37.73, -119.60, 37.745, -119.533, 250.0, 12.0, 1.0, 0.9, CanopyStatus::Occluded, 0,
        );
        let (blk_rgba, _) = trail_vertex_color_and_width_with_canopy(
            37.73, -119.60, 37.745, -119.533, 250.0, 12.0, 0.0, 0.9, CanopyStatus::Open, 0,
        );
        // Open should be brighter/wider than tree-occluded
        assert!(open_w > occ_w);
        // Partial alternates alpha between even/odd vertices for dashed look
        assert!(part_hi[3] > part_lo[3] + 0.15);
        // Foliage-occluded should be distinctly green-dominant (separate from neutral grey terrain block)
        assert!(occ_rgba[1] > occ_rgba[0] + 0.15 && occ_rgba[1] > occ_rgba[2] + 0.08);
        assert!((blk_rgba[1] - blk_rgba[0]).abs() < 0.08);
        assert!(open_rgba[3] > 0.85);
    }

    #[test]
    fn test_light_matched_vantages_adapts_to_fog_lid_softbox_and_zero_trail_dem() {
        let target_lat = 37.90;
        let target_lon = -122.58;
        let mut scene = make_flat_test_scene(target_lat, target_lon);
        // Sculpt terrain: low coastal valley to the west (150 m) and high ridge to the east (720 m)
        let res = scene.height_res as usize;
        for r in 0..res {
            for c in 0..res {
                let frac = c as f32 / (res - 1) as f32;
                scene.heights_m[r * res + c] = 150.0 + frac * 620.0;
            }
        }
        scene.min_elev_m = 150.0;
        scene.max_elev_m = 770.0;

        let mk_trail = |name: &str, lat: f64, lon: f64| PhotoTrail {
            name: name.to_string(),
            distance_mi: 2.0,
            gain_ft: 500,
            best_light: "Sunset".into(),
            vantage_lat: lat,
            vantage_lon: lon,
            light_category: LightCategory::Split,
            crowd_tier: CrowdTier::QuietGem,
            hike_minutes: 40,
            headlamp_needed: false,
            source_tag: "TEST".into(),
            nudges: vec![],
            coords: vec![[lon - 0.002, lat], [lon, lat]],
            vertex_visibility: vec![0.92, 0.95],
            max_visibility: 0.95,
            vertex_canopy: vec![CanopyStatus::Open, CanopyStatus::Open],
            best_canopy_status: CanopyStatus::Open,
        };

        // 1. AtmosphericDiffusion with a 420m fog lid: High Ridge (~620m) MUST beat Valley Floor (~250m)!
        let high_ridge = mk_trail("High Cloud-Sea Ridge", target_lat, target_lon + 0.032);
        let valley_floor = mk_trail("Low Fog-Buried Valley", target_lat, target_lon - 0.032);
        let fog_visual = WeatherVisualState {
            fog_top_m: 420.0,
            fog_density: 0.72,
            ..Default::default()
        };
        let mist_recs = recommend_light_matched_vantages(
            &[valley_floor.clone(), high_ridge.clone()],
            &scene,
            target_lat,
            target_lon,
            "Coastal Peak",
            "2026-06-21",
            HikingPace::Standard,
            HikeDistanceRange::ANY,
            None,
            Some(LightArchetypeId::AtmosphericDiffusion),
            Some(&fog_visual),
        );
        assert!(!mist_recs.is_empty());
        assert_eq!(
            mist_recs[0].trail_name, "High Cloud-Sea Ridge",
            "Above-fog-lid ridge must rank #1 over fog-buried valley: {mist_recs:?}"
        );
        assert!(
            mist_recs[0]
                .fog_clearance_note
                .as_deref()
                .is_some_and(|s| s.contains("Above Fog Lid")),
            "Expected Above Fog Lid badge, got {:?}",
            mist_recs[0].fog_clearance_note
        );

        // 2. GiantSoftbox: intimate closer trail (~0.8 mi) MUST outrank distant wide-sky trail (~4.8 mi)
        //    and score >= 62 (never falsely capped as a sunset bust)!
        let close_canyon = mk_trail("Intimate Canyon Wall", target_lat + 0.011, target_lon);
        let far_vista = mk_trail("Distant Wide Overlook", target_lat + 0.068, target_lon);
        let softbox_recs = recommend_light_matched_vantages(
            &[far_vista, close_canyon],
            &scene,
            target_lat,
            target_lon,
            "Coastal Peak",
            "2026-06-21",
            HikingPace::Standard,
            HikeDistanceRange::ANY,
            None,
            Some(LightArchetypeId::GiantSoftbox),
            None,
        );
        assert_eq!(
            softbox_recs[0].trail_name, "Intimate Canyon Wall",
            "GiantSoftbox must prefer intimate close-range framing: {softbox_recs:?}"
        );
        assert!(
            softbox_recs[0].overall_score >= 62,
            "GiantSoftbox intimate vantage should not be bust-capped, got {}",
            softbox_recs[0].overall_score
        );

        // 3. Zero-trail backcountry terrain automatically discovers 3D Ridge vantages!
        let dem_only = recommend_light_matched_vantages(
            &[],
            &scene,
            target_lat,
            target_lon,
            "Remote Peak",
            "2026-06-21",
            HikingPace::Standard,
            HikeDistanceRange::ANY,
            None,
            Some(LightArchetypeId::FilteredGold),
            None,
        );
        assert!(
            !dem_only.is_empty() && dem_only.iter().all(|r| r.vantage_source == "3D Ridge"),
            "Zero-trail backcountry should still find 3D Ridge vantages: {dem_only:?}"
        );
    }
}
