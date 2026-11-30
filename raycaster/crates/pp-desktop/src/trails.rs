//! Real Switchback-Accurate Photography Trails, Per-Vertex Visibility & Lighting-Spectrum Shading,
//! Smart Trail-Snapping, and Conditions-Aware Best-Time-of-Day Spot Inspector (`pp-desktop/src/trails.rs`).

use chrono::{NaiveDate, TimeZone, Utc};
use pp_render::{ColoredTrailInput, TerrainSceneData};
use pp_solar::solar_position;
use pp_terrain::{meters_per_deg_lon, ElevationSurface, METERS_PER_DEG_LAT};
use pp_trails::{
    classify_crowd_tier, classify_light_category, discover_routes_for_location,
    generate_trail_nudges, haversine_m, open_default_recreation_db, scan_trail_corridor_breakouts,
    tobler_speed_m_per_min,
    usgs_trails::{compute_smoothed_elevation_gain_m, fetch_trails_from_edge_api},
    CrowdTier, LightCategory, TrailRouteRecord,
};
use pp_weather::WeatherReport;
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
    /// Per-vertex subject visibility `[0.0 ..= 1.0]` (0.0 = blocked -> fades to dull grey)
    pub vertex_visibility: Vec<f32>,
    /// Peak subject visibility anywhere along this trail `[0.0 ..= 1.0]`
    pub max_visibility: f32,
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
#[allow(clippy::too_many_arguments)]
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
    let d_north = (target_lat - vantage_lat) * METERS_PER_DEG_LAT;
    let d_east = (target_lon - vantage_lon) * meters_per_deg_lon(vantage_lat).max(100.0);
    let view_az = d_east.atan2(d_north).to_degrees().rem_euclid(360.0) as f32;
    let mut diff = (sun_az_deg - view_az).rem_euclid(360.0);
    if diff > 180.0 {
        diff = 360.0 - diff;
    }

    let (hue_rgb, _) = trail_lighting_spectrum_rgb(diff, sun_el_deg);

    // Saturation & brightness driven by real 3D subject visibility:
    // visibility == 0.0 (blocked ridge) -> dull neutral grey (low alpha, narrow line)
    // visibility == 1.0 (full clear face) -> vivid saturated spectrum hue (bold ribbon)
    let vis = visibility.clamp(0.0, 1.0);
    let dull_grey = [0.46_f32, 0.49, 0.54];
    let weather_boost = 0.78 + 0.22 * sky_transmittance.clamp(0.15, 1.0);
    let sat = (vis.powf(0.72) * weather_boost).clamp(0.0, 1.0);

    let rgb = lerp3(dull_grey, hue_rgb, sat);
    let alpha = 0.44 + 0.52 * vis.powf(0.65);
    let half_width_m = 5.4 + 6.0 * vis;

    ([rgb[0], rgb[1], rgb[2], alpha], half_width_m)
}

/// Evaluates real 3D subject visibility along every vertex of every loaded trail against `scene`,
/// updating `vertex_visibility`, `max_visibility`, and each trail's best open scenic vantage point.
pub fn compute_trail_visibilities(
    trails: &mut [PhotoTrail],
    scene: &TerrainSceneData,
    target_lat: f64,
    target_lon: f64,
) {
    for tr in trails.iter_mut() {
        let n = tr.coords.len();
        if n == 0 {
            tr.vertex_visibility.clear();
            tr.max_visibility = 0.0;
            continue;
        }
        let mut vis = vec![0.0_f32; n];
        let stride = if n > 140 { 3 } else if n > 60 { 2 } else { 1 };
        let mut i = 0;
        while i < n {
            let p = tr.coords[i];
            vis[i] = scene.subject_visibility_score(p[1], p[0], target_lat, target_lon);
            i += stride;
        }
        if (n - 1) % stride != 0 {
            let p = tr.coords[n - 1];
            vis[n - 1] = scene.subject_visibility_score(p[1], p[0], target_lat, target_lon);
        }
        // Smooth linear interpolation between strided sample points
        if stride > 1 {
            let mut anchor = 0;
            while anchor < n - 1 {
                let next = (anchor + stride).min(n - 1);
                let v0 = vis[anchor];
                let v1 = vis[next];
                let span = (next - anchor) as f32;
                for (offset, slot) in vis[(anchor + 1)..next].iter_mut().enumerate() {
                    let t = (offset + 1) as f32 / span;
                    *slot = v0 + (v1 - v0) * t;
                }
                anchor = next;
            }
        }

        // Track highest-visibility scenic vantage point along the trail
        let mut max_v = 0.0_f32;
        let mut best_idx: Option<usize> = None;
        for (idx, &v) in vis.iter().enumerate() {
            if v > max_v {
                max_v = v;
                best_idx = Some(idx);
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
    }

    // Prioritize trails that actually have clear views of the subject near the top of the list!
    trails.sort_by(|a, b| {
        let vis_a = (a.max_visibility * 10.0).round() as i32;
        let vis_b = (b.max_visibility * 10.0).round() as i32;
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

/// Builds per-vertex colored + visibility-saturated ribbon inputs for `TerrainSceneData::build_colored_trail_ribbons`.
pub fn build_shaded_trail_inputs(
    trails: &[PhotoTrail],
    target_lat: f64,
    target_lon: f64,
    sun_az_deg: f32,
    sun_el_deg: f32,
    sky_transmittance: f32,
) -> Vec<ColoredTrailInput> {
    trails
        .iter()
        .map(|tr| {
            let points = tr
                .coords
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    let vis = tr.vertex_visibility.get(i).copied().unwrap_or(0.65);
                    let (col, w) = trail_vertex_color_and_width(
                        p[1],
                        p[0],
                        target_lat,
                        target_lon,
                        sun_az_deg,
                        sun_el_deg,
                        vis,
                        sky_transmittance,
                    );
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

        let (dep_hint, headlamp) = if let Some(ref snap) = trail_snap {
            let hike_h = snap.hike_minutes_to_spot as f32 / 60.0;
            let depart_h = (s_h - hike_h - 0.15).rem_euclid(24.0);
            let return_h = e_h + hike_h * 0.85;
            let need_lamp = depart_h < sr_ref - 0.25 || return_h > ss_ref + 0.35;
            (
                Some(format!(
                    "Leave TH {} ({}m hike)",
                    fmt_hhmm_short(depart_h),
                    snap.hike_minutes_to_spot
                )),
                need_lamp,
            )
        } else {
            (None, peak.sun_el < 1.5)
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
