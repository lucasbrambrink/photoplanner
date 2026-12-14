//! PhotoPlanner Native Desktop App (`wgpu` + `egui` + `pp-render` + `pp-weather` + `pp-trails` + `pp-atmosphere`).
//!
//! - Seamless US-Wide Tiled 3D Terrain Streaming (`AWS 10m Terrarium` + `USGS NAIP` + `1m 3DEP LiDAR` core)
//!   with zero-jump floating-origin panning, adaptive `28 / 52 / 88 km` LOD, and Offline Backcountry Packs.
//! - Optional Thin Rust Edge API backend (`PHOTOPLANNER_API_URL`) with instant `<50 ms` forecasts and
//!   seamless client-direct fallback.

mod geo_import;
mod hud;
mod icons;
mod landmarks;
mod trails;
mod trip_packs;

use anyhow::Result;
use chrono::{Duration as ChronoDuration, Local, NaiveDate, TimeZone, Utc};
use clap::Parser;
use glam::Vec3;
use hud::{
    draw_hud, draw_loading_checklist_overlay, estimate_exposure_for_aperture, ClickInspectMode,
    HudContext, HudDrawer, HudState, LoadingChecklistView, LoadingStageRow, LoadingStageState,
    SpotVizMode, WeatherOverride,
};
use landmarks::{find_preset, LandmarkPreset, PRESET_LANDMARKS};
use pp_atmosphere::{AtmosphereTelemetry, FluidAtmosphere, GRID_NX, GRID_NY, GRID_NZ};
use pp_render::{
    build_city_landmarks_mesh, build_composition_cone_mesh, build_composition_mini_3d,
    build_fluid_cloud_volume, build_fluid_cloud_volume_with_sounding,
    build_streamed_terrain_scene_data, compute_depth_of_field, default_srtm_cache_dir,
    download_offline_region_pack, evaluate_canopy_horizon_for_scene, fetch_osm_buildings_cached,
    list_offline_region_packs, open_terrain_for_location, render_headless_scene_and_pip,
    update_offline_pack_manifest, CameraMode, CanopyHorizonReport, CompositionCone,
    CompositionMini3D, CompositionTelemetry, FrameParams, OfflineRegionPackManifest,
    OsmBuildingFootprint, PhotoRenderer, SceneCamera, SubjectLightScript, SurfaceStyle, TerrainHit,
    TerrainLightCutoff, TerrainSceneData, TerrariumElevationSurface, TilePyramidCache,
    DEFAULT_TERRAIN_SPAN_M, PIP_HEIGHT, PIP_WIDTH,
};
use pp_solar::{
    best_milky_way_hour_for_date, compute_day_sky_arcs, find_composition_alignments,
    galactic_frame_world_axes, lunar_position, solar_position, CelestialAlignmentMatch,
    SkyArcPoint,
};
use pp_terrain::{meters_per_deg_lon, HybridTerrain, METERS_PER_DEG_LAT};
use pp_trails::{
    analyze_custom_tripod_point, open_default_recreation_db, CustomTripodAnalysisReport,
};
use pp_weather::{
    api_client::{
        configured_api_base_url, fetch_field_report_summary_from_api, fetch_forecast_from_api,
        fetch_geocode_from_api, fetch_hunt_from_api_for_archetype, fetch_webcams_from_api,
        submit_field_report_to_api, FieldReportPayload,
    },
    cache::default_cache_dir,
    calendar::{compute_astro_and_annual_calendar, AstroCalendarReport},
    field_card::{
        render_field_card_html, submit_local_field_report, summarize_local_field_reports,
        write_field_card_file, FieldCardTrailRow, FieldReportSummary,
    },
    geocode::{search_places, PlaceSearchResult},
    hunt::{run_regional_light_hunt_for_archetype, RegionalHuntReport},
    webcams::{
        fetch_live_webcam_frame, find_nearest_webcams, LoadedWebcamFrame, WebcamCandidate,
    },
    append_verification_sample_with_lead, compute_five_minute_light_curve_with_optics,
    ForecastQuantile, LightArchetypeId, LightPhase, PeakCurvePoint, TroposphericCorridorSlab,
    WeatherEngine, WeatherReport, WeatherVisualState,
};
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use trails::{
    build_shaded_trail_inputs, build_trail_hike_profile, compute_trail_visibilities,
    discover_and_enrich_trails, export_trail_gpx, inspect_clicked_spot, recommend_hidden_gem_spots,
    recommend_light_matched_vantages, refresh_trail_light_categories, snap_click_to_nearest_trail,
    HiddenGemRecommendation, HikeDistanceRange, HikingPace, PhotoTrail, SpotInspectionReport,
    TrailHikeProfile,
};
use trip_packs::{
    build_desktop_trip_matrix, export_shoot_ics_to_downloads, load_saved_shots, load_trip_bundle,
    load_trip_stops, prepare_field_shot_sheet_dir, save_saved_shots, save_trip_stops,
    write_field_shot_sheet_files, write_trip_bundle, FieldShotSheetPayload, OfflineTripBundle,
    SavedShot, TripMatrixSnapshot, TripStop,
};

#[derive(Parser, Debug)]
#[command(
    name = "photoplanner-desktop",
    about = "PhotoPlanner Native 3D Seamless US Terrain, Volumetric Cloud & Weather Desktop App"
)]
struct Cli {
    /// Headless screenshot mode: render one frame to this PNG path and exit
    #[arg(long)]
    screenshot: Option<PathBuf>,
    /// Optional 420x280 3:2 Camera POV PiP PNG output path (when used with --screenshot & --compose-demo)
    #[arg(long)]
    pip_out: Option<PathBuf>,
    /// Starting landmark preset slug (half-dome, el-capitan, mt-tam, san-francisco, grand-teton, mt-rainier, moab)
    #[arg(long, default_value = "half-dome")]
    landmark: String,
    /// Optional custom latitude (overrides --landmark for any US/global coordinate!)
    #[arg(long, allow_hyphen_values = true)]
    lat: Option<f64>,
    /// Optional custom longitude (overrides --landmark for any US/global coordinate!)
    #[arg(long, allow_hyphen_values = true)]
    lon: Option<f64>,
    /// Optional photoplanner:// deep link or Google/Apple Maps URL to open directly
    #[arg(long)]
    url: Option<String>,
    /// Terrain streaming viewport span in kilometers (default 28 km; try 52 or 80 for wide ranges)
    #[arg(long)]
    span_km: Option<f64>,
    /// Optional calendar date (YYYY-MM-DD, defaults to today) for solar/lunar/Milky Way ephemeris
    #[arg(long)]
    date: Option<String>,
    /// Local hour of day (0.0..23.95)
    #[arg(long)]
    hour: Option<f32>,
    /// Optional upward sky pitch offset in degrees (e.g. 22) for --viewfinder or --compose-demo astro framing
    #[arg(long, allow_hyphen_values = true)]
    sky_tilt: Option<f32>,
    /// Weather preset override (live, clear, rain, snow, fog)
    #[arg(long, default_value = "live")]
    weather: String,
    /// Surface style (photoreal, topo, relief)
    #[arg(long, default_value = "photoreal")]
    surface: String,
    /// Render from ground viewfinder (classic vantage) with 50mm lens
    #[arg(long)]
    viewfinder: bool,
    /// Render viewfinder directly from Top-3 Hidden Gem #1, #2, or #3 discovered on real trails!
    #[arg(long)]
    gem: Option<usize>,
    /// Draw 3D color-coded trail ribbons in screenshot
    #[arg(long)]
    show_trails: bool,
    /// Hide the 3D light-ray vector field & shadow boundaries (shown by default)
    #[arg(long)]
    no_light_rays: bool,
    /// Disable 3D volumetric fluid cloud raymarching (enabled by default)
    #[arg(long)]
    no_clouds: bool,
    /// Render nested 20/35/70mm open-ended composition light cones + visible ground footprint in screenshot
    #[arg(long)]
    compose_demo: bool,
    /// Primary focal length in mm (20..400) for --compose-demo or --tripod-lat/--aim-lat
    #[arg(long, default_value_t = 35.0)]
    focal_mm: f32,
    /// Optional explicit tripod latitude for headless composition cone render
    #[arg(long, allow_hyphen_values = true)]
    tripod_lat: Option<f64>,
    /// Optional explicit tripod longitude for headless composition cone render
    #[arg(long, allow_hyphen_values = true)]
    tripod_lon: Option<f64>,
    /// Optional explicit aim target latitude for headless composition cone render
    #[arg(long, allow_hyphen_values = true)]
    aim_lat: Option<f64>,
    /// Optional explicit aim target longitude for headless composition cone render
    #[arg(long, allow_hyphen_values = true)]
    aim_lon: Option<f64>,
    /// Light-ray vector field intensity multiplier (0.0..2.0)
    #[arg(long, default_value_t = 1.0)]
    ray_opacity: f32,
    /// Run live Tiled Terrain + Tier-1/Tier-2 HRRR S3 + GPU compute shadow benchmark and exit
    #[arg(long)]
    bench: bool,
    /// Screenshot width
    #[arg(long, default_value_t = 1280)]
    width: u32,
    /// Screenshot height
    #[arg(long, default_value_t = 720)]
    height: u32,
}

fn parse_weather_override(s: &str) -> WeatherOverride {
    match s.to_lowercase().as_str() {
        "clear" | "golden" => WeatherOverride::GoldenClear,
        "rain" | "rainstorm" => WeatherOverride::Rainstorm,
        "snow" | "snowstorm" => WeatherOverride::Snowstorm,
        "fog" | "coastal" => WeatherOverride::CoastalFog,
        _ => WeatherOverride::Live,
    }
}

fn parse_surface_style(s: &str) -> SurfaceStyle {
    match s.to_lowercase().as_str() {
        "topo" => SurfaceStyle::Topo,
        "relief" => SurfaceStyle::Relief,
        "light" | "lightmap" | "light_map" => SurfaceStyle::LightMap,
        _ => SurfaceStyle::Photoreal,
    }
}

fn desired_span_for_camera(distance_m: f32) -> f64 {
    if distance_m < 14_500.0 {
        DEFAULT_TERRAIN_SPAN_M // 28 km ultra-detailed close-up
    } else if distance_m < 34_000.0 {
        52_000.0 // 52 km regional mountain range
    } else {
        88_000.0 // 88 km wide continental range panorama
    }
}

fn approx_distance_km(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    let dn = (lat2 - lat1) * METERS_PER_DEG_LAT;
    let de = (lon2 - lon1) * meters_per_deg_lon(0.5 * (lat1 + lat2));
    dn.hypot(de) / 1000.0
}

fn compute_sun(
    lat: f64,
    lon: f64,
    date_str: &str,
    local_hour: f32,
    utc_offset_secs: Option<i32>,
) -> (f32, f32) {
    let naive = NaiveDate::parse_from_str(date_str, "%Y-%m-%d")
        .unwrap_or_else(|_| Utc::now().date_naive());
    let offset_s = utc_offset_secs.unwrap_or_else(|| ((lon / 15.0).round() as i32) * 3600);
    let secs = (local_hour as f64 * 3600.0).round() as i64;
    let dt = Utc.from_utc_datetime(&naive.and_hms_opt(0, 0, 0).unwrap())
        + chrono::Duration::seconds(secs - offset_s as i64);
    let sp = solar_position(lat, lon, dt);
    (sp.azimuth_deg as f32, sp.apparent_elevation_deg as f32)
}

fn compute_moon(
    lat: f64,
    lon: f64,
    date_str: &str,
    local_hour: f32,
    utc_offset_secs: Option<i32>,
) -> (f32, f32, f32, String) {
    let naive = NaiveDate::parse_from_str(date_str, "%Y-%m-%d")
        .unwrap_or_else(|_| Utc::now().date_naive());
    let offset_s = utc_offset_secs.unwrap_or_else(|| ((lon / 15.0).round() as i32) * 3600);
    let secs = (local_hour as f64 * 3600.0).round() as i64;
    let dt = Utc.from_utc_datetime(&naive.and_hms_opt(0, 0, 0).unwrap())
        + chrono::Duration::seconds(secs - offset_s as i64);
    let mp = lunar_position(lat, lon, dt);
    (
        mp.azimuth_deg as f32,
        mp.apparent_elevation_deg as f32,
        mp.illuminated_fraction as f32,
        mp.phase_name,
    )
}

/// Computes exact night-sky astronomical uniforms in right-handed world `(+X East, +Y Up, +Z South)`:
/// `(moon_dir_world, moon_illum_frac, gal_center_world, gal_east_world, gal_north_world)`.
fn compute_astro_frame(
    lat: f64,
    lon: f64,
    date_str: &str,
    local_hour: f32,
    utc_offset_secs: Option<i32>,
) -> ([f32; 3], f32, [f32; 3], [f32; 3], [f32; 3]) {
    let naive = NaiveDate::parse_from_str(date_str, "%Y-%m-%d")
        .unwrap_or_else(|_| Utc::now().date_naive());
    let offset_s = utc_offset_secs.unwrap_or_else(|| ((lon / 15.0).round() as i32) * 3600);
    let secs = (local_hour as f64 * 3600.0).round() as i64;
    let dt = Utc.from_utc_datetime(&naive.and_hms_opt(0, 0, 0).unwrap())
        + chrono::Duration::seconds(secs - offset_s as i64);
    let mp = lunar_position(lat, lon, dt);
    let az_r = (mp.azimuth_deg as f32).to_radians();
    let el_r = (mp.apparent_elevation_deg as f32).to_radians();
    let ce = el_r.cos();
    let moon_dir = [ce * az_r.sin(), el_r.sin(), -ce * az_r.cos()];
    let (gal_c, gal_e, gal_n) = galactic_frame_world_axes(lat, lon, dt);
    (
        moon_dir,
        (mp.illuminated_fraction as f32).clamp(0.0, 1.0),
        gal_c,
        gal_e,
        gal_n,
    )
}

/// Computes exact local golden-hour times `(sunrise_golden_h, sunset_golden_h)` for `(lat, lon, date_str)`:
/// - `sunrise_golden_h`: ~15 minutes AFTER local sunrise (`+0.25 h`)
/// - `sunset_golden_h`: ~21 minutes BEFORE local sunset (`-0.35 h`, prime ~3° golden hour!)
fn compute_solar_golden_hours(
    lat: f64,
    lon: f64,
    date_str: &str,
    utc_offset_secs: Option<i32>,
) -> (f32, f32) {
    let mut sunrise_h: Option<f32> = None;
    let mut prev_el = compute_sun(lat, lon, date_str, 3.0, utc_offset_secs).1;
    let mut h = 3.05_f32;
    while h <= 11.5 {
        let el = compute_sun(lat, lon, date_str, h, utc_offset_secs).1;
        if prev_el <= 0.0 && el > 0.0 {
            let frac = (-prev_el / (el - prev_el).max(1e-4)).clamp(0.0, 1.0);
            sunrise_h = Some((h - 0.05) + frac * 0.05);
            break;
        }
        prev_el = el;
        h += 0.05;
    }

    let mut sunset_h: Option<f32> = None;
    let mut prev_el_pm = compute_sun(lat, lon, date_str, 13.5, utc_offset_secs).1;
    let mut hp = 13.55_f32;
    while hp <= 23.0 {
        let el = compute_sun(lat, lon, date_str, hp, utc_offset_secs).1;
        if prev_el_pm >= 0.0 && el < 0.0 {
            let frac = (prev_el_pm / (prev_el_pm - el).max(1e-4)).clamp(0.0, 1.0);
            sunset_h = Some((hp - 0.05) + frac * 0.05);
            break;
        }
        prev_el_pm = el;
        hp += 0.05;
    }

    let sr_golden = sunrise_h
        .map(|s| ((s + 0.25) * 20.0).round() / 20.0)
        .unwrap_or(7.0)
        .clamp(4.0, 11.0);
    let ss_golden = sunset_h
        .map(|s| ((s - 0.35) * 20.0).round() / 20.0)
        .unwrap_or(17.0)
        .clamp(14.0, 22.0);
    (sr_golden, ss_golden)
}

#[allow(clippy::too_many_arguments)]
fn build_trails_geometry(
    scene: &TerrainSceneData,
    trails: &[PhotoTrail],
    target_lat: f64,
    target_lon: f64,
    sun_az_deg: f32,
    sun_el_deg: f32,
    sky_transmittance: f32,
    selected_trail_name: Option<&str>,
) -> Vec<pp_render::TrailVertex> {
    let inputs = build_shaded_trail_inputs(
        trails,
        target_lat,
        target_lon,
        sun_az_deg,
        sun_el_deg,
        sky_transmittance,
        selected_trail_name,
    );
    scene.build_colored_trail_ribbons(&inputs)
}

fn stand_camera_at_latlon(
    camera: &mut SceneCamera,
    scene: &TerrainSceneData,
    vantage_lat: f64,
    vantage_lon: f64,
    target_lat: f64,
    target_lon: f64,
    focal_mm: f32,
) {
    let m_per_lon = meters_per_deg_lon(scene.origin_lat).max(100.0);
    let east = (vantage_lon - scene.origin_lon) * m_per_lon;
    let north = (vantage_lat - scene.origin_lat) * METERS_PER_DEG_LAT;
    let ground_z = scene.sample_elev_m(east, north);

    let t_east = (target_lon - scene.origin_lon) * m_per_lon;
    let t_north = (target_lat - scene.origin_lat) * METERS_PER_DEG_LAT;
    let t_z = scene.sample_elev_m(t_east, t_north);

    // On steep cliffside switchbacks (like Four Mile Trail), check immediate foreground 25m & 50m
    // along the viewing ray and step slightly clear of the vertical rock lip so the frame is clean!
    let de = t_east - east;
    let dn = t_north - north;
    let dist_h = de.hypot(dn).max(1.0);
    let ux = de / dist_h;
    let un = dn / dist_h;
    let z_side_l = scene.sample_elev_m(east - un * 18.0, north + ux * 18.0);
    let z_side_r = scene.sample_elev_m(east + un * 18.0, north - ux * 18.0);
    let z_ahead = scene.sample_elev_m(east + ux * 22.0, north + un * 22.0);
    let steep_cliff = (z_side_l - ground_z).abs().max((z_side_r - ground_z).abs()) > 8.0;
    let step_fwd = if steep_cliff { 10.0 } else { 0.0 };
    let eye_e = east + ux * step_fwd;
    let eye_n = north + un * step_fwd;
    let eye_ground = scene.sample_elev_m(eye_e, eye_n);
    let eye_y = eye_ground
        .max(ground_z)
        .max(z_ahead - 2.0)
        + if steep_cliff { 4.5 } else { 2.4 };

    let eye = Vec3::new(eye_e as f32, eye_y, -eye_n as f32);
    let target = Vec3::new(t_east as f32, t_z - 35.0, -t_north as f32);

    let dir = (target - eye).normalize_or_zero();
    let az_deg = dir.x.atan2(-dir.z).to_degrees().rem_euclid(360.0);
    let pitch_deg = dir.y.clamp(-0.98, 0.98).asin().to_degrees();

    camera.set_mode(CameraMode::Viewfinder);
    camera.eye_pos = eye;
    camera.look_az_deg = az_deg;
    camera.look_pitch_deg = pitch_deg;
    camera.focal_length_mm = focal_mm;
}

/// Builds a true-eye-level ground `Viewfinder` camera for a `CompositionCone` (`+2.4 m` tripod height;
/// `+4.5 m` with a modest forward step on sheer cliff lips so near-plane rock never clips).
fn pov_camera_for_composition_cone(cone: &CompositionCone, scene: &TerrainSceneData) -> SceneCamera {
    let east = cone.origin_world.x as f64;
    let north = (-cone.origin_world.z) as f64;
    let ground_z = scene.sample_elev_m(east, north);

    let de = cone.target_world.x as f64 - east;
    let dn = (-cone.target_world.z) as f64 - north;
    let dist_h = de.hypot(dn).max(1.0);
    let ux = de / dist_h;
    let un = dn / dist_h;

    let z_side_l = scene.sample_elev_m(east - un * 18.0, north + ux * 18.0);
    let z_side_r = scene.sample_elev_m(east + un * 18.0, north - ux * 18.0);
    let z_ahead = scene.sample_elev_m(east + ux * 22.0, north + un * 22.0);
    let steep_cliff = (z_side_l - ground_z).abs().max((z_side_r - ground_z).abs()) > 8.0;
    let step_fwd = if steep_cliff { 10.0 } else { 0.0 };
    let eye_e = east + ux * step_fwd;
    let eye_n = north + un * step_fwd;
    let eye_ground = scene.sample_elev_m(eye_e, eye_n);
    // True tripod eye level (no longer hoisting +16–24 m to dodge fake procedural conifer crowns!)
    let eye_y = eye_ground
        .max(ground_z)
        .max(z_ahead - 2.0)
        + if steep_cliff { 4.5 } else { 2.4 };

    let eye = Vec3::new(eye_e as f32, eye_y, -eye_n as f32);
    SceneCamera::viewfinder_from_points(eye, cone.target_world, cone.focal_mm)
}

/// Ensures an upward-tilted `CameraMode::Orbit` eye (`pitch_deg < 6°`) never drops below local terrain
/// or foreground ridges, smoothly lifting `camera.target.y` so the user gazes UP over the peaks into the sky.
fn clamp_orbit_above_terrain(camera: &mut SceneCamera, scene: &TerrainSceneData) {
    if camera.mode != CameraMode::Orbit || camera.pitch_deg >= 6.0 {
        return;
    }
    let eye = camera.eye_position();
    let p_mid = eye.lerp(camera.target, 0.22);
    let g_eye = scene.sample_elev_m(eye.x as f64, (-eye.z) as f64) + 75.0;
    let g_mid = scene.sample_elev_m(p_mid.x as f64, (-p_mid.z) as f64) + 40.0;
    let min_eye_y = g_eye.max(g_mid);
    if eye.y < min_eye_y {
        camera.target.y += min_eye_y - eye.y;
    }
}

fn snap_camera_to_webcam(camera: &mut SceneCamera, scene: &TerrainSceneData, cam: &WebcamCandidate) {
    let m_per_lon = meters_per_deg_lon(scene.origin_lat).max(100.0);
    let east = ((cam.lon - scene.origin_lon) * m_per_lon)
        .clamp(-scene.span_m * 0.45, scene.span_m * 0.45);
    let north = ((cam.lat - scene.origin_lat) * METERS_PER_DEG_LAT)
        .clamp(-scene.span_m * 0.45, scene.span_m * 0.45);
    let ground_z = scene.sample_elev_m(east, north);
    let eye_y = if cam.elevation_m > 10.0 {
        (cam.elevation_m as f32).max(ground_z + 12.0)
    } else {
        ground_z + 18.0
    };

    camera.set_mode(CameraMode::Viewfinder);
    camera.eye_pos = Vec3::new(east as f32, eye_y, -north as f32);
    if let Some(az) = cam.azimuth_deg {
        camera.look_az_deg = (az as f32).rem_euclid(360.0);
    } else {
        let dir = (Vec3::new(0.0, scene.center_elev_m, 0.0) - camera.eye_pos).normalize_or_zero();
        camera.look_az_deg = dir.x.atan2(-dir.z).to_degrees().rem_euclid(360.0);
    }
    camera.look_pitch_deg = cam.pitch_deg.unwrap_or(-2.0).clamp(-45.0, 45.0) as f32;
    if let Some(fov) = cam.fov_deg {
        let hfov_rad = (fov.clamp(12.0, 110.0) as f32).to_radians();
        camera.focal_length_mm = (18.0 / (hfov_rad * 0.5).tan()).clamp(16.0, 200.0);
    } else {
        camera.focal_length_mm = 35.0;
    }
}

fn run_live_benchmark(cli: &Cli) -> Result<()> {
    let preset = find_preset(&cli.landmark);
    let lat = cli.lat.unwrap_or(preset.lat);
    let lon = cli.lon.unwrap_or(preset.lon);
    let span_m = cli
        .span_km
        .map(|k| k.clamp(10.0, 120.0) * 1000.0)
        .unwrap_or(DEFAULT_TERRAIN_SPAN_M);
    let date_str = Local::now().format("%Y-%m-%d").to_string();
    let (_, golden_ss) = compute_solar_golden_hours(lat, lon, &date_str, None);
    let local_hour = cli.hour.unwrap_or(golden_ss).round() as usize;

    let tile_cache = TilePyramidCache::default();
    let t_stream = Instant::now();
    let scene = build_streamed_terrain_scene_data(lat, lon, span_m, &tile_cache, None);
    let (ec, ic) = tile_cache.ram_tile_counts();
    println!(
        "[BENCH] Seamless XYZ Tile Stream ({:.0}km, {} | RAM {}/{} tiles, {} trees) in {:.2}s",
        span_m / 1000.0,
        tile_cache.config.source_label,
        ec,
        ic,
        scene.trees.len(),
        t_stream.elapsed().as_secs_f64()
    );

    let srtm_dir = default_srtm_cache_dir();
    let terrain = open_terrain_for_location(lat, lon, DEFAULT_TERRAIN_SPAN_M, &srtm_dir);

    let engine = WeatherEngine::default();
    let t_full = Instant::now();
    let (bench_terr_tx, bench_terr_rx) = mpsc::channel();
    let _ = bench_terr_tx.send(Some(Arc::new(terrain)));
    let rep2 = engine.fetch_full_parallel_for_terrain(
        lat,
        lon,
        scene.center_elev_m as f64,
        &date_str,
        local_hour,
        Some(bench_terr_rx),
    )?;
    let (_, exact_golden_ss) =
        compute_solar_golden_hours(lat, lon, &date_str, Some(rep2.utc_offset_seconds));
    let gh_h = exact_golden_ss.floor() as u32;
    let gh_m = ((exact_golden_ss - exact_golden_ss.floor()) * 60.0).round() as u32;
    println!(
        "[BENCH] Golden-Hour Sunset Default: {:02}:{:02} | Full Parallel Tier-{} Weather: {} ms | Verdict='{} {}' | Score={}/100 ({}) | Conf={:?} | Conditions='{}'",
        gh_h % 24,
        gh_m % 60,
        rep2.tier,
        t_full.elapsed().as_millis(),
        rep2.verdict.icon,
        rep2.verdict.headline,
        rep2.verdict.light_quality_score,
        rep2.verdict.light_quality_grade.label(),
        rep2.verdict.confidence,
        rep2.verdict.conditions_pill,
    );
    println!(
        "[BENCH] HRRR 3km S3: nested={} | cycle={:?} | lut={} | METAR={:?} | AOD={:.2} PM2.5={:.1} | Why: {} (Gate {}% Canvas {}% Clarity {}%)",
        rep2.used_nested_grid,
        rep2.hrrr_cycle,
        rep2.corridor_lut.is_some(),
        rep2.metar.as_ref().map(|m| m.compact_summary()),
        rep2.verdict.visual_state.aod_550,
        rep2.surface.pm2_5_ugm3,
        rep2.verdict.why_score.primary_driver,
        rep2.verdict.why_score.horizon_gate_pct,
        rep2.verdict.why_score.cloud_canvas_pct,
        rep2.verdict.why_score.clarity_pct,
    );

    println!("[BENCH] Top 7-Day Best Light Windows (70 km Horizon Gates + NWS Fusion):");
    for w in rep2.top_light_windows(5) {
        let hh = w.peak_hour_local.floor() as u32 % 24;
        let mm = ((w.peak_hour_local - w.peak_hour_local.floor()) * 60.0).round() as u32 % 60;
        println!(
            "  · {} ({}) {} {:02}:{:02} | {}/100 {} | {}",
            w.day_label,
            w.date_str,
            w.phase.label(),
            hh,
            mm,
            w.light_score,
            w.phenomenon,
            w.causal_reason
        );
    }
    let pf = &rep2.verdict.probabilistic;
    println!(
        "[BENCH] Probabilistic Forecast (p10/p50/p90): Quality {}/{}/{} | Agree {}% | Low Cld {:.0}/{:.0}/{:.0}% | High Cld {:.0}/{:.0}/{:.0}% | Gate {:.0}–{:.0}% | Driver: {}",
        pf.quality_p10,
        pf.quality_p50,
        pf.quality_p90,
        pf.model_agreement_pct,
        pf.cloud_low_p10_50_90[0],
        pf.cloud_low_p10_50_90[1],
        pf.cloud_low_p10_50_90[2],
        pf.cloud_high_p10_50_90[0],
        pf.cloud_high_p10_50_90[1],
        pf.cloud_high_p10_50_90[2],
        pf.gate_trans_p10_50_90[0],
        pf.gate_trans_p10_50_90[2],
        pf.uncertainty_driver
    );
    if let Some(ref g) = rep2.goes_nowcast {
        let delta_str = pf
            .satellite_delta
            .as_ref()
            .map(|d| format!("Score {} -> {} ({:+} vs models)", d.raw_model_p50_score, d.fused_p50_score, d.score_delta))
            .unwrap_or_else(|| "Outside 4.5h fusion window".to_string());
        let edge_str = g
            .cloud_edge_distance_km
            .map(|d| {
                let kind = if g.clearing_approaching == Some(true) { "Clearing" } else { "Cloud wall" };
                let eta = g.edge_eta_minutes.map(|m| format!(" ETA ~{}m", m)).unwrap_or_default();
                format!("{} {:.0}km{}", kind, d, eta)
            })
            .unwrap_or_else(|| "Uniform sky".to_string());
        println!(
            "[BENCH] {} Satellite Nowcast (age {}m, lead {:+.1}h, w={:.0}%): Gate {:.0}% | L/M/H {:.0}/{:.0}/{:.0}% | {} | Motion {:.0} mph ({}) | {}",
            g.satellite.short_name(),
            g.scan_age_minutes,
            g.lead_hours,
            g.fusion_weight * 100.0,
            g.gate_transmittance_pct,
            g.overhead_low_pct,
            g.overhead_mid_pct,
            g.overhead_high_pct,
            edge_str,
            g.motion.speed_mph,
            if g.motion.used_optical_flow { "optical-flow" } else { "steering-wind" },
            delta_str
        );
    } else {
        println!("[BENCH] GOES Satellite Nowcast: unavailable (offline, outside CONUS, or >18h lead)");
    }

    let t_cut = Instant::now();
    let cutoff = scene.compute_light_cutoff(
        lat,
        lon,
        &date_str,
        Some(rep2.utc_offset_seconds),
        17.0,
    );
    let cut_ms = t_cut.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[BENCH] 3D Terrain Light Cutoff ({:.2} ms): FirstLight={:?} (official={:?}, +{}m) | TrueCutoff={:?} (official={:?}, -{}m, ridge_az={:?}, ridge_mi={:?})",
        cut_ms,
        cutoff.true_first_light_h,
        cutoff.official_sunrise_h,
        cutoff.sunrise_delay_min,
        cutoff.true_cutoff_h,
        cutoff.official_sunset_h,
        cutoff.sunset_early_min,
        cutoff.sunset_ridge_az_deg,
        cutoff.sunset_ridge_dist_mi,
    );

    let surf = TerrariumElevationSurface::new(Arc::new(TilePyramidCache::default()), 12);
    let mut bench_trails = discover_and_enrich_trails(
        lat,
        lon,
        rep2.sun_azimuth_deg,
        rep2.sun_elevation_deg.max(2.0),
        None,
        &surf,
        configured_api_base_url().as_deref(),
    );
    compute_trail_visibilities(&mut bench_trails, &scene, lat, lon);
    let gems = recommend_hidden_gem_spots(
        &bench_trails,
        &scene,
        lat,
        lon,
        preset.name,
        &date_str,
        HikingPace::Standard,
        HikeDistanceRange::ANY,
        Some(&rep2),
    );
    let gems_3_5 = recommend_hidden_gem_spots(
        &bench_trails,
        &scene,
        lat,
        lon,
        preset.name,
        &date_str,
        HikingPace::Standard,
        HikeDistanceRange::MID_3_5,
        Some(&rep2),
    );
    println!(
        "[BENCH] Top {} Hidden Gem Photo Spots (from {} discovered trails; {} matches in 3–5 mi range):",
        gems.len(),
        bench_trails.len(),
        gems_3_5.len()
    );
    for g in &gems {
        println!(
            "  #{} {} ({}) | {}/100 | {} · {} {} | {} | {} | {}",
            g.rank,
            g.trail_name,
            g.spot_label,
            g.overall_score,
            g.best_day_label,
            g.best_phase.label(),
            g.best_window_str,
            g.recommended_focal_mm,
            g.transit_plan.summary_line,
            g.phenomenon
        );
        println!("     Why: {}", g.why_hidden_gem);
        println!("     Sky: {}", g.forecast_reason);
    }

    let tc = Instant::now();
    let (solver, tel) = build_fluid_cloud_volume(&scene, &rep2.verdict.visual_state, 240.0, 6.5);
    println!(
        "[BENCH] FluidAtmosphere 64x64x48 3D Cloud Spinup: {} ms | LCL={:.0}m | Fr={:.2} | L/M/H={:.0}/{:.0}/{:.0}%",
        tc.elapsed().as_millis(),
        tel.lcl_altitude_m,
        tel.froude_number,
        tel.low_cloud_coverage,
        tel.mid_cloud_coverage,
        tel.high_cirrus_coverage
    );

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .or_else(|_| {
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: true,
            ..Default::default()
        }))
    })
    .map_err(|e| anyhow::anyhow!("No adapter: {:?}", e))?;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("pp_bench_device"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::downlevel_defaults(),
        ..Default::default()
    }))?;

    let mut renderer = PhotoRenderer::new(&device, &queue, 1280, 720);
    renderer.upload_terrain_scene(&device, &queue, &scene);
    if let Some(ref lut) = rep2.corridor_lut {
        renderer.upload_corridor_lut(&device, &queue, lut);
    }
    renderer.upload_cloud_volume(
        &device,
        &queue,
        &solver.rgba_volume,
        GRID_NX as u32,
        GRID_NY as u32,
        GRID_NZ as u32,
        solver.params.domain_xy_m,
        solver.params.z_base_m,
        solver.params.z_top_m,
    );
    let mut cam = preset.default_camera(scene.center_elev_m);
    let params = FrameParams {
        sun_azimuth_deg: 240.0,
        sun_elevation_deg: 6.5,
        show_volumetric_clouds: !cli.no_clouds,
        weather: rep2.verdict.visual_state,
        ..Default::default()
    };

    let tf1 = Instant::now();
    renderer.render_frame(&device, &queue, &cam, &params);
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    let ms_first = tf1.elapsed().as_secs_f64() * 1000.0;

    let tf2 = Instant::now();
    for step in 0..4 {
        cam.yaw_deg += 5.0 * (step as f32 + 1.0);
        renderer.render_frame(&device, &queue, &cam, &params);
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
    }
    let ms_orbit_avg = (tf2.elapsed().as_secs_f64() * 1000.0) / 4.0;
    println!(
        "[BENCH] GPU Frame (1280x720, clouds={}): first_with_shadow_cs={:.1} ms | orbit_cached_O1={:.1} ms | shadow_dispatches={}",
        !cli.no_clouds, ms_first, ms_orbit_avg, renderer.shadow_dispatches
    );
    Ok(())
}

fn run_headless_screenshot(cli: &Cli, out_path: &std::path::Path) -> Result<()> {
    let preset = find_preset(&cli.landmark);
    let custom_coords = cli.lat.is_some() && cli.lon.is_some();
    let lat = cli.lat.unwrap_or(preset.lat);
    let lon = cli.lon.unwrap_or(preset.lon);
    let span_m = cli
        .span_km
        .map(|k| k.clamp(10.0, 120.0) * 1000.0)
        .unwrap_or(DEFAULT_TERRAIN_SPAN_M);
    let date_str = cli
        .date
        .clone()
        .unwrap_or_else(|| Local::now().format("%Y-%m-%d").to_string());
    let (_, golden_ss) = compute_solar_golden_hours(lat, lon, &date_str, None);
    let local_hour = cli.hour.unwrap_or(golden_ss);
    let (sun_az, sun_el) = compute_sun(lat, lon, &date_str, local_hour, None);
    let (moon_dir_world, moon_illum_frac, gal_center_world, gal_east_world, gal_north_world) =
        compute_astro_frame(lat, lon, &date_str, local_hour, None);

    let tile_cache = Arc::new(TilePyramidCache::default());
    let srtm_dir = default_srtm_cache_dir();
    let terrain_opt = if span_m <= 34_000.0 && !custom_coords {
        Some(open_terrain_for_location(lat, lon, DEFAULT_TERRAIN_SPAN_M, &srtm_dir))
    } else {
        None
    };
    let scene_data =
        build_streamed_terrain_scene_data(lat, lon, span_m, &tile_cache, terrain_opt.as_ref());

    let ov = parse_weather_override(&cli.weather);
    let mut corridor_lut = None;
    let base_visual = if ov == WeatherOverride::Live {
        let engine = WeatherEngine::default();
        if let Ok(rep1) = engine.fetch_tier1_fast(
            lat,
            lon,
            scene_data.center_elev_m as f64,
            &date_str,
            local_hour.round() as usize,
            terrain_opt.as_ref(),
        ) {
            corridor_lut = rep1.corridor_lut.clone();
            rep1.verdict.visual_state
        } else {
            WeatherVisualState::default()
        }
    } else {
        WeatherVisualState::default()
    };

    let visual = ov.visual_state_override(base_visual, scene_data.center_elev_m);
    let mut camera = preset.default_camera(scene_data.center_elev_m);
    if custom_coords {
        camera.yaw_deg = 210.0;
        camera.pitch_deg = 22.0;
        camera.distance_m = (span_m as f32 * 0.25).clamp(5_500.0, 26_000.0);
    } else if span_m > 36_000.0 {
        camera.distance_m = (span_m as f32 * 0.34).clamp(12_000.0, 34_000.0);
        camera.pitch_deg = 28.0;
    }

    let eval_el = if cli.hour.is_some() {
        sun_el
    } else if sun_el < 1.5 {
        6.5
    } else {
        sun_el
    };
    let mut discovered_trails = if cli.show_trails || cli.viewfinder || cli.gem.is_some() {
        let surf = TerrariumElevationSurface::new(Arc::clone(&tile_cache), 12);
        let api_url = configured_api_base_url();
        discover_and_enrich_trails(
            lat,
            lon,
            sun_az as f64,
            eval_el as f64,
            None,
            &surf,
            api_url.as_deref(),
        )
    } else {
        Vec::new()
    };
    if !discovered_trails.is_empty() {
        compute_trail_visibilities(&mut discovered_trails, &scene_data, lat, lon);
    }
    if let Some(gem_rank) = cli.gem {
        let gems = recommend_hidden_gem_spots(
            &discovered_trails,
            &scene_data,
            lat,
            lon,
            preset.name,
            &date_str,
            HikingPace::Standard,
            HikeDistanceRange::ANY,
            None,
        );
        let idx = gem_rank.saturating_sub(1);
        if let Some(gem) = gems.get(idx) {
            println!(
                "[GEM #{}] Framing {} from {} ({}) · Lens {:.0}mm · {} ({:.0}% LOS)",
                gem.rank,
                gem.target_name,
                gem.trail_name,
                gem.spot_label,
                gem.focal_mm_numeric,
                gem.lighting_label,
                gem.visibility_fraction * 100.0
            );
            stand_camera_at_latlon(
                &mut camera,
                &scene_data,
                gem.lat,
                gem.lon,
                lat,
                lon,
                gem.focal_mm_numeric,
            );
        }
    } else if cli.viewfinder {
        if let (Some(tl), Some(tlo), Some(al), Some(alo)) =
            (cli.tripod_lat, cli.tripod_lon, cli.aim_lat, cli.aim_lon)
        {
            stand_camera_at_latlon(
                &mut camera,
                &scene_data,
                tl,
                tlo,
                al,
                alo,
                cli.focal_mm.clamp(14.0, 200.0),
            );
        } else if let Some(first_t) = discovered_trails.first() {
            let vf_focal = if cli.sky_tilt.is_some() {
                cli.focal_mm.clamp(14.0, 200.0)
            } else {
                50.0
            };
            stand_camera_at_latlon(
                &mut camera,
                &scene_data,
                first_t.vantage_lat,
                first_t.vantage_lon,
                lat,
                lon,
                vf_focal,
            );
        }
    }
    if let Some(tilt) = cli.sky_tilt {
        if camera.mode == CameraMode::Viewfinder {
            camera.look_pitch_deg = (camera.look_pitch_deg + tilt).clamp(-75.0, 85.0);
        } else {
            camera.pitch_deg = (-tilt).clamp(-32.0, 84.0);
            clamp_orbit_above_terrain(&mut camera, &scene_data);
        }
    }

    let trail_verts = if cli.show_trails {
        build_trails_geometry(
            &scene_data,
            &discovered_trails,
            lat,
            lon,
            sun_az,
            eval_el,
            visual.direct_transmittance,
            None,
        )
    } else {
        Vec::new()
    };

    let mut composition_cone = None;
    let want_compose = cli.compose_demo
        || (cli.tripod_lat.is_some()
            && cli.tripod_lon.is_some()
            && cli.aim_lat.is_some()
            && cli.aim_lon.is_some());
    if want_compose {
        let (t_lat, t_lon, a_lat, a_lon) = if let (Some(tl), Some(tlo), Some(al), Some(alo)) =
            (cli.tripod_lat, cli.tripod_lon, cli.aim_lat, cli.aim_lon)
        {
            (tl, tlo, al, alo)
        } else if preset.slug == "san-francisco" {
            // Iconic SF Composition: Hawk Hill Trail vantage -> Golden Gate Bridge & Downtown SF skyline!
            (37.8271, -122.4995, 37.8178, -122.4782)
        } else if preset.slug == "half-dome" {
            // Iconic Yosemite Composition: Glacier Point / Panorama Ridge -> Half Dome & Clouds Rest!
            (37.7285, -119.5735, 37.7459, -119.5332)
        } else {
            (lat - 0.018, lon - 0.022, lat, lon)
        };
        let m_per_lon = meters_per_deg_lon(scene_data.origin_lat).max(100.0);
        let oe = ((t_lon - scene_data.origin_lon) * m_per_lon) as f32;
        let on = ((t_lat - scene_data.origin_lat) * METERS_PER_DEG_LAT) as f32;
        let oz = scene_data.sample_elev_m(oe as f64, on as f64);
        let ae = ((a_lon - scene_data.origin_lon) * m_per_lon) as f32;
        let an = ((a_lat - scene_data.origin_lat) * METERS_PER_DEG_LAT) as f32;
        let az_raw = scene_data.sample_elev_m(ae as f64, an as f64);
        let az = smart_aim_elev_m(a_lat, a_lon, az_raw);

        let mut cone = CompositionCone::from_points(
            Vec3::new(oe, oz, -on),
            Vec3::new(ae, az, -an),
            t_lat,
            t_lon,
            oz,
            a_lat,
            a_lon,
            az,
            cli.focal_mm,
            true,
            [20.0, 35.0, 70.0],
            1,
        );
        cone.set_focal_mm(cli.focal_mm);
        let tel = cone.compute_telemetry(&scene_data, sun_az, eval_el);
        println!(
            "[COMPOSE] {:.0}mm (nested {:.0}/{:.0}/{:.0}mm) | {:.2} mi · {:.0}° · {} · {:.0}% visible ground",
            cone.focal_mm,
            cone.nested_focals_mm[0],
            cone.nested_focals_mm[1],
            cone.nested_focals_mm[2],
            tel.distance_m / 1609.34,
            tel.bearing_deg,
            tel.light_label,
            tel.visible_ground_pct
        );
        if cli.viewfinder {
            stand_camera_at_latlon(
                &mut camera,
                &scene_data,
                t_lat,
                t_lon,
                a_lat,
                a_lon,
                cone.focal_mm,
            );
            if let Some(tilt) = cli.sky_tilt {
                camera.look_pitch_deg = (camera.look_pitch_deg + tilt).clamp(-75.0, 85.0);
            }
        }
        composition_cone = Some(cone);
    }

    let pip_cam = composition_cone.map(|c| {
        let mut pov = pov_camera_for_composition_cone(&c, &scene_data);
        if let Some(tilt) = cli.sky_tilt {
            pov.look_pitch_deg = (pov.look_pitch_deg + tilt).clamp(-75.0, 85.0);
        }
        let offset_s = ((c.origin_lon / 15.0).round() as i32) * 3600;
        let search_el = (pov.look_pitch_deg as f64).max(0.8);
        let matches = find_composition_alignments(
            c.origin_lat,
            c.origin_lon,
            &date_str,
            offset_s,
            pov.look_az_deg as f64,
            search_el,
            1.25,
            365,
            0.65,
            6,
        );
        if !matches.is_empty() {
            println!(
                "[ALIGNMENTS] {} upcoming Sun/Moon passes behind target (az={:.1}°, el={:+.1}°):",
                matches.len(),
                pov.look_az_deg,
                search_el
            );
            for m in &matches {
                println!(
                    "   {:?} | {} {} | {} ({:?}%) | err={:.2}°",
                    m.body, m.date_str, m.local_time_str, m.phase_label, m.illuminated_pct, m.angular_error_deg
                );
            }
        }
        pov
    });
    let pip_arg = pip_cam
        .as_ref()
        .zip(cli.pip_out.as_deref());

    let params = FrameParams {
        sun_azimuth_deg: sun_az,
        sun_elevation_deg: eval_el,
        time_sec: 1.5,
        surface_style: parse_surface_style(&cli.surface),
        shadow_depth: 1.24,
        show_trees: true,
        show_landmarks: true,
        show_precip: true,
        show_trails: cli.show_trails,
        show_light_rays: !cli.no_light_rays,
        light_ray_opacity: cli.ray_opacity,
        show_volumetric_clouds: !cli.no_clouds,
        composition_cone: if cli.viewfinder { None } else { composition_cone },
        sky_fire_rgb: [1.0, 0.44, 0.20],
        alpenglow_fire_boost: visual.sky_fire_intensity * 0.85,
        moon_dir_world,
        moon_illum_frac,
        gal_center_world,
        gal_east_world,
        gal_north_world,
        show_satellite_overlay: false,
        sat_advect_east_m: 0.0,
        sat_advect_north_m: 0.0,
        dominant_archetype_idx: 255,
        archetype_confidence: 0.0,
        weather: visual,
        ..Default::default()
    };

    render_headless_scene_and_pip(
        &scene_data,
        &camera,
        &params,
        &trail_verts,
        corridor_lut.as_ref(),
        cli.width,
        cli.height,
        out_path,
        pip_arg,
    )?;
    if let Some(pp) = cli.pip_out.as_ref() {
        if pip_arg.is_some() {
            println!(
                "[PIP] Rendered {}x{} 3:2 Camera POV -> {}",
                PIP_WIDTH,
                PIP_HEIGHT,
                pp.display()
            );
        }
    }
    let label = if custom_coords {
        format!("{:.4}, {:.4}", lat, lon)
    } else {
        preset.name.to_string()
    };
    println!(
        "Rendered {} ({}x{}, span={:.0}km, {} trees, trails={}, rays={}, clouds={}, sun={:.1}°/{:.1}°) -> {}",
        label,
        cli.width,
        cli.height,
        span_m / 1000.0,
        scene_data.trees.len(),
        trail_verts.len() / 6,
        !cli.no_light_rays,
        !cli.no_clouds,
        sun_az,
        eval_el,
        out_path.display()
    );
    Ok(())
}

enum BgMessage {
    FastTileSceneReady {
        req_id: u64,
        scene: Arc<TerrainSceneData>,
    },
    TerrainReady {
        req_id: u64,
        terrain: Arc<HybridTerrain>,
        scene: Arc<TerrainSceneData>,
    },
    StreamedPatchReady {
        req_id: u64,
        new_lat: f64,
        new_lon: f64,
        new_span_m: f64,
        scene: Arc<TerrainSceneData>,
    },
    WeatherReady {
        req_id: u64,
        report: Box<WeatherReport>,
        is_final: bool,
    },
    WeatherError {
        req_id: u64,
        message: String,
        is_final: bool,
    },
    TrailsReady {
        req_id: u64,
        trails: Vec<PhotoTrail>,
    },
    CloudVolumeReady {
        req_id: u64,
        solver: Arc<Mutex<FluidAtmosphere>>,
        rgba: Vec<u8>,
        domain_xy_m: f32,
        z_base_m: f32,
        z_top_m: f32,
        telemetry: AtmosphereTelemetry,
    },
    CloudStepReady {
        req_id: u64,
        rgba: Vec<u8>,
        domain_xy_m: f32,
        z_base_m: f32,
        z_top_m: f32,
        telemetry: AtmosphereTelemetry,
    },
    SightlineReady {
        req_id: u64,
        report: Option<Box<CustomTripodAnalysisReport>>,
    },
    CanopyHorizonReady {
        req_id: u64,
        report: Box<CanopyHorizonReport>,
    },
    PlaceSearchReady {
        req_id: u64,
        results: Result<Vec<PlaceSearchResult>, String>,
    },
    HuntReady {
        req_id: u64,
        report: Result<RegionalHuntReport, String>,
    },
    AstroCalendarReady {
        req_id: u64,
        report: Box<AstroCalendarReport>,
    },
    WebcamsListReady {
        req_id: u64,
        webcams: Vec<WebcamCandidate>,
    },
    WebcamFrameReady {
        req_id: u64,
        frame: Result<LoadedWebcamFrame, String>,
    },
    OfflinePackSaved {
        result: Result<OfflineRegionPackManifest, String>,
    },
    BuildingsReady {
        req_id: u64,
        buildings: Vec<OsmBuildingFootprint>,
    },
    TripMatrixReady {
        req_id: u64,
        raw: Vec<(TripStop, Vec<pp_weather::DayLightWindow>)>,
    },
}

/// When clicking an aim point right over the Golden Gate Bridge strait (sea level < 6 m),
/// gently elevates the aim onto the bridge deck/tower midsection (~108 m ASL) so light cones
/// frame the bridge naturally instead of pointing down at the water beneath it.
fn smart_aim_elev_m(lat: f64, lon: f64, raw_elev_m: f32) -> f32 {
    if raw_elev_m < 8.0 && (37.808..=37.832).contains(&lat) && (-122.484..=-122.473).contains(&lon) {
        return 108.0;
    }
    raw_elev_m
}

type CachedGoldenHours = (i64, i64, String, Option<i32>, (f32, f32));
type CachedSkyArcs = (i64, i64, String, i32, Vec<SkyArcPoint>, Vec<SkyArcPoint>);
type CloudSig = (u64, u8, u8, u8, u8, u8, u8);
type SlabSig = (u64, u8, u8, u8, u8, u8, i16);

/// Tracks real per-pipeline readiness timestamps across initial launch and location switches
/// so the frosted-glass Loading Checklist ticks each genuine data source green, holds briefly
/// at 6/6, fades out smoothly, and settles cleanly to 0% idle CPU/GPU.
#[derive(Debug, Clone)]
struct LocationLoadTracker {
    started_at: Instant,
    is_initial_launch: bool,
    dismissed_by_user: bool,
    completed_at: Option<Instant>,
    terrain_done_s: Option<f32>,
    trails_done_s: Option<f32>,
    weather_done_s: Option<f32>,
    cutoff_done_s: Option<f32>,
    clouds_done_s: Option<f32>,
    render_done_s: Option<f32>,
}

impl LocationLoadTracker {
    const HOLD_AT_COMPLETE_S: f32 = 0.28;
    const FADE_DURATION_S: f32 = 0.42;
    /// Offline/slow-network safety ceiling once terrain is uploaded so the user is never trapped
    /// waiting endlessly on a slow connection.
    const NETWORK_SAFETY_TIMEOUT_S: f32 = 15.0;

    fn new(now: Instant, is_initial_launch: bool) -> Self {
        Self {
            started_at: now,
            is_initial_launch,
            dismissed_by_user: false,
            completed_at: None,
            terrain_done_s: None,
            trails_done_s: None,
            weather_done_s: None,
            cutoff_done_s: None,
            clouds_done_s: None,
            render_done_s: None,
        }
    }

    fn reset(&mut self, now: Instant, is_initial_launch: bool) {
        *self = Self::new(now, is_initial_launch);
    }

    fn elapsed_s(&self, now: Instant) -> f32 {
        now.saturating_duration_since(self.started_at).as_secs_f32()
    }

    fn mark_terrain_done(&mut self, now: Instant) {
        if self.terrain_done_s.is_none() {
            self.terrain_done_s = Some(self.elapsed_s(now));
        }
    }

    fn mark_trails_done(&mut self, now: Instant) {
        if self.trails_done_s.is_none() {
            self.trails_done_s = Some(self.elapsed_s(now));
        }
    }

    fn mark_weather_done(&mut self, now: Instant) {
        if self.weather_done_s.is_none() {
            self.weather_done_s = Some(self.elapsed_s(now));
        }
    }

    fn mark_cutoff_done(&mut self, now: Instant) {
        if self.cutoff_done_s.is_none() {
            self.cutoff_done_s = Some(self.elapsed_s(now));
        }
    }

    fn mark_clouds_done(&mut self, now: Instant) {
        if self.clouds_done_s.is_none() {
            self.clouds_done_s = Some(self.elapsed_s(now));
        }
    }

    fn is_pre_render_ready(&self, now: Instant) -> bool {
        let all_data = self.terrain_done_s.is_some()
            && self.trails_done_s.is_some()
            && self.weather_done_s.is_some()
            && self.cutoff_done_s.is_some()
            && self.clouds_done_s.is_some();
        let timed_out_with_terrain =
            self.terrain_done_s.is_some() && self.elapsed_s(now) >= Self::NETWORK_SAFETY_TIMEOUT_S;
        all_data || timed_out_with_terrain
    }

    fn mark_render_done(&mut self, now: Instant) {
        if self.render_done_s.is_none() && self.is_pre_render_ready(now) {
            let t = self.elapsed_s(now);
            self.render_done_s = Some(t);
            self.completed_at = Some(now);
        }
    }

    fn opacity_at(&self, now: Instant) -> f32 {
        if self.dismissed_by_user {
            return 0.0;
        }
        match self.completed_at {
            None => 1.0,
            Some(done_t) => {
                let since = now.saturating_duration_since(done_t).as_secs_f32();
                if since <= Self::HOLD_AT_COMPLETE_S {
                    1.0
                } else {
                    let f = ((since - Self::HOLD_AT_COMPLETE_S) / Self::FADE_DURATION_S)
                        .clamp(0.0, 1.0);
                    // Smooth ease-out fade
                    let inv = 1.0 - f;
                    inv * inv
                }
            }
        }
    }

    fn is_visible_at(&self, now: Instant) -> bool {
        self.opacity_at(now) > 0.005
    }
}

struct PhotoPlannerApp {
    egui_ctx: egui::Context,
    renderer: PhotoRenderer,
    tex_id: Option<egui::TextureId>,
    pip_tex_id: Option<egui::TextureId>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    tile_cache: Arc<TilePyramidCache>,
    api_base_url: Option<String>,

    active_slug: String,
    active_name: String,
    active_region: String,
    lat: f64,
    lon: f64,
    weather_origin_lat: f64,
    weather_origin_lon: f64,
    scene_span_m: f64,
    date_str: String,
    local_hour: f32,
    user_scrubbed_time: bool,
    last_trail_recolor_hour: f32,
    cached_golden_hours: Option<CachedGoldenHours>,
    cached_sky_arcs: Option<CachedSkyArcs>,

    camera: SceneCamera,
    grab_anchor: Option<Vec3>,
    surface_style: SurfaceStyle,
    /// Separate Camera Viewfinder (Fullscreen & Live PiP) ground surface — defaults to clean Relief
    viewfinder_surface_style: SurfaceStyle,
    /// Whether to render procedural 3D instanced conifers inside Camera Viewfinder — OFF by default
    viewfinder_show_trees: bool,
    weather_override: WeatherOverride,
    forecast_quantile: ForecastQuantile,
    shadow_depth: f32,
    show_trees: bool,
    show_landmarks: bool,
    show_precip: bool,
    show_trails: bool,
    show_light_rays: bool,
    show_sky_arc: bool,
    light_ray_opacity: f32,
    show_volumetric_clouds: bool,
    show_satellite_overlay: bool,
    live_wind_evolution: bool,
    hud: HudState,

    start_instant: Instant,
    last_interaction: Instant,
    frozen_anim_time_sec: f32,
    render_gen: u64,
    last_render_fingerprint: Option<u64>,
    last_pip_fingerprint: Option<u64>,
    last_cloud_sig: Option<CloudSig>,
    last_slab_sig: Option<SlabSig>,
    req_seq: u64,
    stream_req_seq: u64,
    weather_req_seq: u64,
    cloud_req_seq: u64,
    sightline_req_seq: u64,
    canopy_req_seq: u64,
    place_req_seq: u64,
    hunt_req_seq: u64,
    astro_req_seq: u64,
    webcam_req_seq: u64,

    terrain_loading: bool,
    stream_in_flight: bool,
    weather_loading: bool,
    trails_loading: bool,
    clouds_loading: bool,
    load_tracker: LocationLoadTracker,
    cloud_step_in_flight: bool,
    last_cloud_step: Instant,
    sightline_loading: bool,
    canopy_loading: bool,
    place_loading: bool,
    hunt_loading: bool,
    astro_loading: bool,
    webcams_loading: bool,
    offline_pack_saving: bool,
    offline_pack_status: Option<String>,
    offline_packs: Vec<OfflineRegionPackManifest>,

    center_elev_m: f32,
    tree_count: usize,
    osm_buildings: Vec<OsmBuildingFootprint>,
    terrain_arc: Option<Arc<HybridTerrain>>,
    scene_arc: Option<Arc<TerrainSceneData>>,
    cloud_solver: Option<Arc<Mutex<FluidAtmosphere>>>,
    cloud_telemetry: Option<AtmosphereTelemetry>,
    active_corridor_slab: Option<TroposphericCorridorSlab>,

    trails: Vec<PhotoTrail>,
    hidden_gems: Vec<HiddenGemRecommendation>,
    hiking_pace: HikingPace,
    hike_distance_range: HikeDistanceRange,
    selected_trail_name: Option<String>,
    selected_trail_profile: Option<TrailHikeProfile>,
    gpx_export_status: Option<String>,
    timelapse_playing: bool,
    timelapse_speed_idx: u8,
    timelapse_range: (f32, f32),
    last_timelapse_tick: Instant,
    target_light_cutoff: Option<TerrainLightCutoff>,
    subject_light_script: Option<SubjectLightScript>,
    cached_cutoff_sig: Option<(u64, i64, i64, String)>,
    cached_horizon_ring: Option<(u64, i64, i64, Vec<f32>)>,
    cached_hourly_archetypes: Vec<(usize, LightArchetypeId, u8)>,
    cached_hourly_arch_sig: Option<(u64, u64, bool, i64, i64)>,
    saved_shots: Vec<SavedShot>,
    loaded_offline_pack_note: Option<String>,
    pending_shot_to_apply: Option<SavedShot>,
    clicked_hit: Option<TerrainHit>,
    custom_target: Option<(f64, f64, String)>,
    composition_cone: Option<CompositionCone>,
    composition_telemetry: Option<CompositionTelemetry>,
    composition_mini_3d: Option<CompositionMini3D>,
    composition_alignments: Vec<CelestialAlignmentMatch>,
    comp_focal_mm: f32,
    comp_show_nested: bool,
    comp_nested_focals: [f32; 3],
    comp_primary_idx: u8,
    sightline_report: Option<CustomTripodAnalysisReport>,
    canopy_horizon: Option<CanopyHorizonReport>,
    spot_inspection: Option<SpotInspectionReport>,

    weather_report: Option<WeatherReport>,
    use_satellite_nowcast: bool,
    goes_radar_texture: Option<egui::TextureHandle>,
    weather_error: Option<String>,

    place_results: Vec<PlaceSearchResult>,
    place_error: Option<String>,
    hunt_report: Option<RegionalHuntReport>,
    hunt_error: Option<String>,
    astro_report: Option<AstroCalendarReport>,
    webcams: Vec<WebcamCandidate>,
    selected_webcam_idx: usize,
    webcam_frame: Option<LoadedWebcamFrame>,
    webcam_texture: Option<egui::TextureHandle>,
    webcam_error: Option<String>,
    field_report_summary: Option<FieldReportSummary>,
    trip_stops: Vec<TripStop>,
    trip_raw_windows: Vec<(TripStop, Vec<pp_weather::DayLightWindow>)>,
    trip_matrix: Option<TripMatrixSnapshot>,
    trip_scanning: bool,
    trip_req_seq: u64,
    last_trip_watch_scan: Option<Instant>,

    bg_tx: mpsc::Sender<BgMessage>,
    bg_rx: Receiver<BgMessage>,
}

impl PhotoPlannerApp {
    fn new(cc: &eframe::CreationContext<'_>, start_preset: &'static LandmarkPreset) -> Self {
        let render_state = cc
            .wgpu_render_state
            .as_ref()
            .expect("eframe must be configured with wgpu backend");
        let device = render_state.device.clone();
        let queue = render_state.queue.clone();

        let renderer = PhotoRenderer::new(&device, &queue, 1280, 720);
        let (tex_id, pip_tex_id) = {
            let mut egui_r = render_state.renderer.write();
            let main_tid = egui_r.register_native_texture(
                &device,
                &renderer.color_view,
                wgpu::FilterMode::Linear,
            );
            let pip_tid = egui_r.register_native_texture(
                &device,
                renderer.pip_color_view(),
                wgpu::FilterMode::Linear,
            );
            (Some(main_tid), Some(pip_tid))
        };
        let (bg_tx, bg_rx) = mpsc::channel();
        let tile_cache = Arc::new(TilePyramidCache::default());
        let api_base_url = configured_api_base_url();
        let offline_packs = list_offline_region_packs(&tile_cache.config.cache_dir);
        let summary = api_base_url
            .as_deref()
            .and_then(|u| fetch_field_report_summary_from_api(u, start_preset.name).ok())
            .or_else(|| summarize_local_field_reports(&default_cache_dir(), start_preset.name).ok());

        let date_str = Local::now().format("%Y-%m-%d").to_string();
        let (golden_sr, golden_ss) =
            compute_solar_golden_hours(start_preset.lat, start_preset.lon, &date_str, None);
        let now = Instant::now();

        let mut app = Self {
            egui_ctx: cc.egui_ctx.clone(),
            renderer,
            tex_id,
            pip_tex_id,
            device,
            queue,
            tile_cache,
            api_base_url,
            active_slug: start_preset.slug.to_string(),
            active_name: start_preset.name.to_string(),
            active_region: start_preset.region.to_string(),
            lat: start_preset.lat,
            lon: start_preset.lon,
            weather_origin_lat: start_preset.lat,
            weather_origin_lon: start_preset.lon,
            scene_span_m: DEFAULT_TERRAIN_SPAN_M,
            date_str: date_str.clone(),
            local_hour: golden_ss,
            user_scrubbed_time: false,
            last_trail_recolor_hour: golden_ss,
            cached_golden_hours: Some((
                (start_preset.lat * 1000.0).round() as i64,
                (start_preset.lon * 1000.0).round() as i64,
                date_str,
                None,
                (golden_sr, golden_ss),
            )),
            cached_sky_arcs: None,
            camera: start_preset.default_camera(start_preset.elev_m as f32),
            grab_anchor: None,
            surface_style: SurfaceStyle::Photoreal,
            viewfinder_surface_style: SurfaceStyle::Relief,
            viewfinder_show_trees: false,
            weather_override: WeatherOverride::Live,
            forecast_quantile: ForecastQuantile::P50,
            shadow_depth: 1.24,
            show_trees: true,
            show_landmarks: true,
            show_precip: true,
            show_trails: true,
            show_light_rays: true,
            show_sky_arc: true,
            light_ray_opacity: 1.0,
            show_volumetric_clouds: true,
            show_satellite_overlay: false,
            live_wind_evolution: false,
            hud: HudState::default(),
            start_instant: now,
            last_interaction: now,
            frozen_anim_time_sec: 0.0,
            render_gen: 1,
            last_render_fingerprint: None,
            last_pip_fingerprint: None,
            last_cloud_sig: None,
            last_slab_sig: None,
            req_seq: 0,
            stream_req_seq: 0,
            weather_req_seq: 0,
            cloud_req_seq: 0,
            sightline_req_seq: 0,
            canopy_req_seq: 0,
            place_req_seq: 0,
            hunt_req_seq: 0,
            astro_req_seq: 0,
            webcam_req_seq: 0,
            terrain_loading: false,
            stream_in_flight: false,
            weather_loading: false,
            trails_loading: false,
            clouds_loading: false,
            load_tracker: LocationLoadTracker::new(now, true),
            cloud_step_in_flight: false,
            last_cloud_step: now,
            sightline_loading: false,
            canopy_loading: false,
            place_loading: false,
            hunt_loading: false,
            astro_loading: false,
            webcams_loading: false,
            offline_pack_saving: false,
            offline_pack_status: None,
            offline_packs,
            center_elev_m: start_preset.elev_m as f32,
            tree_count: 0,
            osm_buildings: Vec::new(),
            terrain_arc: None,
            scene_arc: None,
            cloud_solver: None,
            cloud_telemetry: None,
            active_corridor_slab: None,
            trails: Vec::new(),
            hidden_gems: Vec::new(),
            hiking_pace: HikingPace::Standard,
            hike_distance_range: HikeDistanceRange::ANY,
            selected_trail_name: None,
            selected_trail_profile: None,
            gpx_export_status: None,
            timelapse_playing: false,
            timelapse_speed_idx: 0,
            timelapse_range: (15.5, 18.0),
            last_timelapse_tick: now,
            target_light_cutoff: None,
            subject_light_script: None,
            cached_cutoff_sig: None,
            cached_horizon_ring: None,
            cached_hourly_archetypes: Vec::new(),
            cached_hourly_arch_sig: None,
            saved_shots: load_saved_shots(),
            loaded_offline_pack_note: None,
            pending_shot_to_apply: None,
            clicked_hit: None,
            custom_target: None,
            composition_cone: None,
            composition_telemetry: None,
            composition_mini_3d: None,
            composition_alignments: Vec::new(),
            comp_focal_mm: 35.0,
            comp_show_nested: true,
            comp_nested_focals: [20.0, 35.0, 70.0],
            comp_primary_idx: 1,
            sightline_report: None,
            canopy_horizon: None,
            spot_inspection: None,
            weather_report: None,
            use_satellite_nowcast: true,
            goes_radar_texture: None,
            weather_error: None,
            place_results: Vec::new(),
            place_error: None,
            hunt_report: None,
            hunt_error: None,
            astro_report: None,
            webcams: Vec::new(),
            selected_webcam_idx: 0,
            webcam_frame: None,
            webcam_texture: None,
            webcam_error: None,
            field_report_summary: summary,
            trip_stops: load_trip_stops(),
            trip_raw_windows: Vec::new(),
            trip_matrix: None,
            trip_scanning: false,
            trip_req_seq: 0,
            last_trip_watch_scan: None,
            bg_tx,
            bg_rx,
        };
        app.start_location_load(
            start_preset.lat,
            start_preset.lon,
            Some(start_preset),
            None,
            None,
        );
        app
    }

    fn ensure_day_sky_arcs_cached(&mut self, utc_offset_secs: Option<i32>) {
        let lat_k = (self.lat * 1000.0).round() as i64;
        let lon_k = (self.lon * 1000.0).round() as i64;
        let offset_s = utc_offset_secs.unwrap_or_else(|| ((self.lon / 15.0).round() as i32) * 3600);
        if let Some((cl, co, ref cd, coff, _, _)) = self.cached_sky_arcs {
            if cl == lat_k && co == lon_k && cd == &self.date_str && coff == offset_s {
                return;
            }
        }
        let (sun_arc, moon_arc) =
            compute_day_sky_arcs(self.lat, self.lon, &self.date_str, offset_s);
        self.cached_sky_arcs = Some((
            lat_k,
            lon_k,
            self.date_str.clone(),
            offset_s,
            sun_arc,
            moon_arc,
        ));
    }

    fn golden_hours_cached(&mut self, utc_offset_secs: Option<i32>) -> (f32, f32) {
        let lat_k = (self.lat * 1000.0).round() as i64;
        let lon_k = (self.lon * 1000.0).round() as i64;
        if let Some((cl, co, ref cd, coff, val)) = self.cached_golden_hours {
            if cl == lat_k && co == lon_k && cd == &self.date_str && coff == utc_offset_secs {
                return val;
            }
        }
        let val = compute_solar_golden_hours(self.lat, self.lon, &self.date_str, utc_offset_secs);
        self.cached_golden_hours = Some((lat_k, lon_k, self.date_str.clone(), utc_offset_secs, val));
        val
    }

    fn compute_frame_fingerprint(
        &self,
        target_w: u32,
        target_h: u32,
        params: &FrameParams,
    ) -> u64 {
        compute_scene_fingerprint(self.render_gen, target_w, target_h, &self.camera, params)
    }

    fn active_target_coords(&self) -> (f64, f64, String) {
        self.custom_target
            .clone()
            .unwrap_or_else(|| (self.lat, self.lon, self.active_name.clone()))
    }

    fn active_dof_params(&self) -> (bool, f32, f32, f32) {
        let focal_mm = if self.camera.mode == CameraMode::Viewfinder {
            self.camera.focal_length_mm
        } else if let Some(cone) = self.composition_cone {
            cone.focal_mm
        } else {
            self.camera.focal_length_mm
        };
        let focus_m = self
            .hud
            .focus_dist_m
            .or_else(|| self.composition_telemetry.as_ref().map(|t| t.distance_m))
            .unwrap_or_else(|| {
                compute_depth_of_field(
                    self.hud.sensor_format,
                    focal_mm,
                    self.hud.aperture_f,
                    200.0,
                    2.0,
                )
                .hyperfocal_m
            });
        let dof = compute_depth_of_field(
            self.hud.sensor_format,
            focal_mm,
            self.hud.aperture_f,
            focus_m,
            2.0,
        );
        (
            self.hud.show_dof_band,
            dof.near_sharp_m,
            dof.far_sharp_m,
            dof.focus_dist_m,
        )
    }

    fn current_sky_transmittance(&self) -> f32 {
        let base = self
            .weather_report
            .as_ref()
            .map(|r| {
                let h = (self.local_hour.round() as usize).min(23);
                r.verdict_for_hour_with_sat(h, self.use_satellite_nowcast)
                    .1
                    .visual_state_for_quantile(self.forecast_quantile)
            })
            .unwrap_or_default();
        self.weather_override
            .visual_state_override(base, self.center_elev_m)
            .direct_transmittance
    }

    /// Recomputes the **Where to Stand for This Light (3D Vantage Solver)** from discovered trails
    /// AND scanned 3D DEM ridge overlooks, coupled to 3D surface normals, inversion fog-lid clearance,
    /// active/selected Light Archetype, and the 7-day forecast (<3 ms).
    fn refresh_hidden_gems(&mut self) {
        let Some(ref scene) = self.scene_arc else {
            self.hidden_gems.clear();
            return;
        };
        let (t_lat, t_lon, t_name) = self.active_target_coords();
        let base_vis = self
            .weather_report
            .as_ref()
            .map(|r| {
                let h = (self.local_hour.round() as usize).min(23);
                r.verdict_for_hour_with_sat(h, self.use_satellite_nowcast)
                    .1
                    .visual_state_for_quantile(self.forecast_quantile)
            })
            .unwrap_or_default();
        let active_vis = self
            .weather_override
            .visual_state_override(base_vis, self.center_elev_m);
        let eff_arch_override = self.hud.vantage_archetype_override.or(match self.weather_override {
            WeatherOverride::Live => None,
            WeatherOverride::GoldenClear => Some(LightArchetypeId::FilteredGold),
            WeatherOverride::CoastalFog => Some(LightArchetypeId::AtmosphericDiffusion),
            WeatherOverride::Rainstorm | WeatherOverride::Snowstorm => {
                Some(LightArchetypeId::GiantSoftbox)
            }
        });
        self.hidden_gems = recommend_light_matched_vantages(
            &self.trails,
            scene,
            t_lat,
            t_lon,
            &t_name,
            &self.date_str,
            self.hiking_pace,
            self.hike_distance_range,
            self.weather_report.as_ref(),
            eff_arch_override,
            Some(&active_vis),
        );
        self.refresh_subject_light_script();
    }

    /// Recomputes the per-minute 3D `SubjectLightScript` for the active `(vantage -> subject)` pair.
    fn refresh_subject_light_script(&mut self) {
        let Some(ref scene) = self.scene_arc else {
            self.subject_light_script = None;
            return;
        };
        let (t_lat, t_lon, _) = self.active_target_coords();
        let (v_lat, v_lon) = if let Some(cone) = self.composition_cone {
            (cone.origin_lat, cone.origin_lon)
        } else if let Some(hit) = self.clicked_hit {
            (hit.lat, hit.lon)
        } else if let Some(gem) = self.hidden_gems.first() {
            (gem.lat, gem.lon)
        } else {
            (t_lat - 2_000.0 / METERS_PER_DEG_LAT, t_lon)
        };
        let utc_off = self.weather_report.as_ref().map(|r| r.utc_offset_seconds);
        let cirrus_likely = self.weather_report.as_ref().is_some_and(|r| {
            let v = &r.verdict;
            v.light_archetypes.as_ref().is_some_and(|la| {
                matches!(
                    la.dominant,
                    LightArchetypeId::FilteredGold
                        | LightArchetypeId::ClearingStorm
                        | LightArchetypeId::HighThinVeil
                )
            }) || r.hourly.iter().any(|h| h.cloud_high_pct >= 22.0)
        });
        self.subject_light_script = Some(scene.compute_subject_light_script(
            v_lat,
            v_lon,
            t_lat,
            t_lon,
            &self.date_str,
            utc_off,
            cirrus_likely,
        ));
    }

    /// Computes live semi-Lagrangian satellite cloud displacement `(east_m, north_m)` at `local_hour`
    /// so scrubbing the 24-hour timeline sweeps real GOES/Meteosat/Himawari-9 cloud shadows across 3D terrain!
    fn active_sat_advect_m(&self, local_hour: f32) -> (f32, f32) {
        if !self.use_satellite_nowcast || self.weather_override != WeatherOverride::Live {
            return (0.0, 0.0);
        }
        let Some(ref rep) = self.weather_report else {
            return (0.0, 0.0);
        };
        let Some(ref g) = rep.goes_nowcast else {
            return (0.0, 0.0);
        };
        let Ok(naive) = NaiveDate::parse_from_str(&self.date_str, "%Y-%m-%d") else {
            return g.advection_offset_m();
        };
        let base_utc = Utc.from_utc_datetime(&naive.and_hms_opt(0, 0, 0).unwrap());
        let valid_utc = base_utc
            + ChronoDuration::seconds((local_hour * 3600.0).round() as i64 - rep.utc_offset_seconds as i64);
        let dt_s = ((valid_utc.timestamp() - g.scan_unix_secs) as f32).clamp(-3600.0, 4.5 * 3600.0);
        let de = (g.motion.east_ms * dt_s).clamp(-160_000.0, 160_000.0);
        let dn = (g.motion.north_ms * dt_s).clamp(-160_000.0, 160_000.0);
        (de, dn)
    }

    /// Resolves the active photographic light archetype index (`0..=6` matching `terrain.wgsl`) and
    /// grading confidence `[0..1]`, honoring live Weather Override presets immediately.
    fn active_spectral_grade(&self, verdict: Option<&pp_weather::ActionableVerdict>) -> (u8, f32) {
        let to_idx = |a: LightArchetypeId| -> u8 {
            match a {
                LightArchetypeId::FilteredGold => 0,
                LightArchetypeId::ClearingStorm => 1,
                LightArchetypeId::AtmosphericDiffusion => 2,
                LightArchetypeId::HighThinVeil => 3,
                LightArchetypeId::GiantSoftbox => 4,
                LightArchetypeId::BlueHour => 5,
                LightArchetypeId::HarshSun => 6,
            }
        };
        match self.weather_override {
            WeatherOverride::GoldenClear => return (to_idx(LightArchetypeId::FilteredGold), 0.92),
            WeatherOverride::CoastalFog => {
                return (to_idx(LightArchetypeId::AtmosphericDiffusion), 0.92)
            }
            WeatherOverride::Rainstorm | WeatherOverride::Snowstorm => {
                return (to_idx(LightArchetypeId::GiantSoftbox), 0.90)
            }
            WeatherOverride::Live => {}
        }
        if let Some(v) = verdict.or_else(|| self.weather_report.as_ref().map(|r| &r.verdict)) {
            if let Some(ref la) = v.light_archetypes {
                return (
                    to_idx(la.dominant),
                    (la.dominant_prob_pct as f32 / 100.0).clamp(0.25, 1.0),
                );
            }
        }
        (255, 0.0)
    }

    /// Recomputes (when requested) per-vertex 3D subject visibility along every trail and uploads
    /// per-vertex spectrum-shaded & visibility-saturated ribbons to the GPU.
    fn rebuild_shaded_trails(&mut self, recompute_visibility: bool) {
        let Some(scene) = self.scene_arc.clone() else {
            return;
        };
        let (t_lat, t_lon, _) = self.active_target_coords();
        let utc_off = self.weather_report.as_ref().map(|r| r.utc_offset_seconds);
        let (sun_az, sun_el) = compute_sun(self.lat, self.lon, &self.date_str, self.local_hour, utc_off);
        if recompute_visibility {
            if !self.trails.is_empty() {
                compute_trail_visibilities(&mut self.trails, &scene, t_lat, t_lon);
            }
            self.refresh_hidden_gems();
        }
        refresh_trail_light_categories(&mut self.trails, t_lat, t_lon, sun_az as f64, sun_el as f64);
        let trans = self.current_sky_transmittance();
        let verts = build_trails_geometry(
            &scene,
            &self.trails,
            t_lat,
            t_lon,
            sun_az,
            sun_el,
            trans,
            self.selected_trail_name.as_deref(),
        );
        self.renderer.upload_trails(&self.device, &verts);
        self.render_gen = self.render_gen.wrapping_add(1);
    }

    /// Rebuilds the mile-by-mile elevation, Fog/LCL breakout, and Snow-line profile for `self.selected_trail_name`.
    fn refresh_selected_trail_profile(&mut self) {
        let (Some(ref name), Some(ref sc)) = (&self.selected_trail_name, &self.scene_arc) else {
            self.selected_trail_profile = None;
            return;
        };
        let Some(tr) = self.trails.iter().find(|t| &t.name == name) else {
            self.selected_trail_profile = None;
            return;
        };
        let cloud_base_m = self
            .cloud_telemetry
            .as_ref()
            .map(|t| t.lcl_altitude_m)
            .or_else(|| {
                self.weather_report
                    .as_ref()
                    .map(|r| r.verdict.visual_state.fog_top_m)
                    .filter(|&m| m > 30.0)
            });
        let freezing_level_m = self
            .cloud_telemetry
            .as_ref()
            .map(|t| t.freezing_level_m)
            .or_else(|| {
                self.weather_report
                    .as_ref()
                    .map(|r| r.verdict.visual_state.snow_line_m)
                    .filter(|&m| m > 50.0)
            });
        self.selected_trail_profile = Some(build_trail_hike_profile(
            tr,
            sc,
            cloud_base_m,
            freezing_level_m,
            self.hiking_pace,
        ));
    }

    /// Recomputes instant 64-pt Line of Sight + Conditions-Aware Best Time(s) of Day for `self.clicked_hit`.
    fn refresh_spot_inspection(&mut self, keep_trail_snap: Option<trails::SnappedTrailPoint>) {
        let (Some(hit), Some(ref sc)) = (self.clicked_hit, &self.scene_arc) else {
            self.spot_inspection = None;
            return;
        };
        let snap = keep_trail_snap.or_else(|| {
            self.spot_inspection
                .as_ref()
                .and_then(|r| r.trail_snap.clone())
        });
        let (t_lat, t_lon, t_name) = self.active_target_coords();
        let rep = inspect_clicked_spot(
            sc,
            hit.lat,
            hit.lon,
            hit.elev_m,
            hit.slope_deg,
            snap,
            t_lat,
            t_lon,
            &t_name,
            &self.date_str,
            self.local_hour,
            self.hiking_pace,
            self.weather_report.as_ref(),
        );
        self.spot_inspection = Some(rep);
    }

    /// Computes & caches 3D terrain True First Light, True Light Cutoff, and 360° DEM horizon ring
    /// for the active subject target, attaching the horizon ring onto `weather_report` and keeping
    /// the 24-hour light-archetype scrubber ribbon synced (0% idle overhead).
    fn ensure_target_light_cutoff_cached(&mut self, utc_off: Option<i32>) {
        let (t_lat, t_lon, _) = self.active_target_coords();
        let lat_q = (t_lat * 10000.0).round() as i64;
        let lon_q = (t_lon * 10000.0).round() as i64;

        let mut ring_attached_or_changed = false;
        if let Some(ref sc) = self.scene_arc {
            let sig = (self.req_seq, lat_q, lon_q, self.date_str.clone());
            if self.cached_cutoff_sig.as_ref() != Some(&sig) {
                let cutoff =
                    sc.compute_light_cutoff(t_lat, t_lon, &self.date_str, utc_off, self.local_hour);
                self.target_light_cutoff = Some(cutoff);
                self.cached_cutoff_sig = Some(sig);
                self.load_tracker.mark_cutoff_done(Instant::now());
            }

            let need_ring = match &self.cached_horizon_ring {
                Some((r_seq, r_lat, r_lon, _)) => {
                    *r_seq != self.req_seq || *r_lat != lat_q || *r_lon != lon_q
                }
                None => true,
            };
            if need_ring {
                let ring = sc.compute_horizon_ring_360(t_lat, t_lon);
                self.cached_horizon_ring = Some((self.req_seq, lat_q, lon_q, ring));
                ring_attached_or_changed = true;
            }
        } else {
            self.target_light_cutoff = None;
            self.cached_cutoff_sig = None;
            self.cached_horizon_ring = None;
        }

        if let Some(ref mut rep) = self.weather_report {
            if let Some((_, _, _, ref ring)) = self.cached_horizon_ring {
                if rep.terrain_horizon_ring_deg.len() < 360 || ring_attached_or_changed {
                    rep.attach_terrain_horizon_ring(ring.clone());
                    self.cached_hourly_arch_sig = None;
                }
            }
            let arch_sig = (
                self.weather_req_seq,
                rep.tier as u64,
                self.use_satellite_nowcast,
                lat_q,
                lon_q,
            );
            if self.cached_hourly_arch_sig != Some(arch_sig) {
                self.cached_hourly_archetypes =
                    rep.hourly_archetype_strip(self.use_satellite_nowcast);
                self.cached_hourly_arch_sig = Some(arch_sig);
            }
        } else if !self.cached_hourly_archetypes.is_empty() {
            self.cached_hourly_archetypes.clear();
            self.cached_hourly_arch_sig = None;
        }
    }

    /// Assembles the 6-stage Live Data Pipeline Checklist snapshot with real per-source telemetry.
    fn build_loading_checklist_view(&self, now: Instant) -> Option<LoadingChecklistView> {
        let opacity = self.load_tracker.opacity_at(now);
        if opacity <= 0.005 {
            return None;
        }
        let lt = &self.load_tracker;
        let timed_out = lt.terrain_done_s.is_some()
            && lt.elapsed_s(now) >= LocationLoadTracker::NETWORK_SAFETY_TIMEOUT_S;

        let fmt_t = |s: f32| -> String {
            if s < 0.05 {
                "<0.1s".to_string()
            } else {
                format!("{:.1}s", s)
            }
        };

        // 1. 3D Elevation DEM + Satellite Imagery + 3D Conifer Placement
        let s_terrain = if let Some(dt) = lt.terrain_done_s {
            let tree_k = self.tree_count as f32 / 1000.0;
            LoadingStageRow {
                title: "Streaming 3D Elevation & Satellite Imagery",
                subtitle: "AWS 10m Terrarium DEM · USGS NAIP · 3D conifers",
                state: LoadingStageState::Done,
                detail: format!(
                    "{:.0} km · {:.1}k trees · {}",
                    self.scene_span_m / 1000.0,
                    tree_k,
                    fmt_t(dt)
                ),
            }
        } else {
            LoadingStageRow {
                title: "Streaming 3D Elevation & Satellite Imagery",
                subtitle: "AWS 10m Terrarium DEM · USGS NAIP · 3D conifers",
                state: LoadingStageState::Active,
                detail: "streaming tiles...".to_string(),
            }
        };

        // 2. Official Hiking Trails + 3D DEM Sightlines
        let s_trails = if let Some(dt) = lt.trails_done_s {
            let trail_txt = if self.trails.is_empty() {
                format!("0 nearby · {}", fmt_t(dt))
            } else {
                format!("{} trails · 3D LOS · {}", self.trails.len(), fmt_t(dt))
            };
            LoadingStageRow {
                title: "Discovering Hiking Trails & 3D Sightlines",
                subtitle: "USGS / OSM switchbacks · DEM line-of-sight",
                state: LoadingStageState::Done,
                detail: trail_txt,
            }
        } else if timed_out {
            LoadingStageRow {
                title: "Discovering Hiking Trails & 3D Sightlines",
                subtitle: "USGS / OSM switchbacks · DEM line-of-sight",
                state: LoadingStageState::Done,
                detail: "continuing in bg".to_string(),
            }
        } else {
            LoadingStageRow {
                title: "Discovering Hiking Trails & 3D Sightlines",
                subtitle: "USGS / OSM switchbacks · DEM line-of-sight",
                state: LoadingStageState::Active,
                detail: "querying routes...".to_string(),
            }
        };

        // 3. Hyper-Local Weather + 3D Tropospheric Corridor + GOES-18 Satellite
        let s_weather = if let Some(dt) = lt.weather_done_s {
            let src = if let Some(ref rep) = self.weather_report {
                if rep.goes_nowcast.is_some() && rep.used_nested_grid {
                    "NWS + HRRR + GOES-18"
                } else if rep.goes_nowcast.is_some() {
                    "NWS + GOES-18"
                } else if rep.used_nested_grid {
                    "NWS + HRRR 3km"
                } else if rep.nws.is_some() {
                    "NWS + Open-Meteo"
                } else {
                    "Open-Meteo + Corridor"
                }
            } else {
                "Offline fallback"
            };
            LoadingStageRow {
                title: "Fusing Hyper-Local Weather & Troposphere",
                subtitle: "NWS · Open-Meteo · HRRR 3 km · GOES-18 satellite",
                state: LoadingStageState::Done,
                detail: format!("{} · {}", src, fmt_t(dt)),
            }
        } else if timed_out {
            LoadingStageRow {
                title: "Fusing Hyper-Local Weather & Troposphere",
                subtitle: "NWS · Open-Meteo · HRRR 3 km · GOES-18 satellite",
                state: LoadingStageState::Done,
                detail: "continuing in bg".to_string(),
            }
        } else {
            let detail = if self.weather_report.is_some() {
                "fusing HRRR 3 km & snowpack...".to_string()
            } else {
                "fetching corridor...".to_string()
            };
            LoadingStageRow {
                title: "Fusing Hyper-Local Weather & Troposphere",
                subtitle: "NWS · Open-Meteo · HRRR 3 km · GOES-18 · snowpack",
                state: LoadingStageState::Active,
                detail,
            }
        };

        // 4. 3D Ridge True Light Cutoff + Sun / Moon / Milky Way Ephemeris
        let s_cutoff = if let Some(_dt) = lt.cutoff_done_s {
            let cut_str = self
                .target_light_cutoff
                .as_ref()
                .and_then(|c| {
                    c.true_cutoff_h.map(|tl| {
                        let hh = tl.floor() as u32 % 24;
                        let mm = ((tl - tl.floor()) * 60.0).round() as u32 % 60;
                        if c.sunset_early_min >= 2 {
                            format!("Cutoff {:02}:{:02} (-{}m)", hh, mm, c.sunset_early_min)
                        } else {
                            format!("Cutoff {:02}:{:02} · <1ms", hh, mm)
                        }
                    })
                })
                .unwrap_or_else(|| "Sun/Moon/MW · <1ms".to_string());
            LoadingStageRow {
                title: "Raytracing 3D Ridge Cutoff & Ephemeris",
                subtitle: "True First/Last Light · Sun, Moon & Milky Way",
                state: LoadingStageState::Done,
                detail: cut_str,
            }
        } else if lt.terrain_done_s.is_some() {
            LoadingStageRow {
                title: "Raytracing 3D Ridge Cutoff & Ephemeris",
                subtitle: "True First/Last Light · Sun, Moon & Milky Way",
                state: LoadingStageState::Active,
                detail: "tracing horizon...".to_string(),
            }
        } else {
            LoadingStageRow {
                title: "Raytracing 3D Ridge Cutoff & Ephemeris",
                subtitle: "True First/Last Light · Sun, Moon & Milky Way",
                state: LoadingStageState::Pending,
                detail: "waiting on DEM".to_string(),
            }
        };

        // 5. 3D Volumetric Fluid Clouds & Valley Fog Sea
        let s_clouds = if let Some(dt) = lt.clouds_done_s {
            let cld_str = if !self.show_volumetric_clouds {
                "disabled".to_string()
            } else if let Some(ref tel) = self.cloud_telemetry {
                format!(
                    "LCL {:.0} ft · {}",
                    tel.lcl_altitude_m * 3.28084,
                    fmt_t(dt)
                )
            } else {
                format!("{}×{}×{} grid · {}", GRID_NX, GRID_NY, GRID_NZ, fmt_t(dt))
            };
            LoadingStageRow {
                title: "Synthesizing 3D Volumetric Clouds & Fog",
                subtitle: "LCL / Froude orographic atmospheric fluid solver",
                state: LoadingStageState::Done,
                detail: cld_str,
            }
        } else if lt.terrain_done_s.is_some() && lt.weather_done_s.is_some() {
            LoadingStageRow {
                title: "Synthesizing 3D Volumetric Clouds & Fog",
                subtitle: "LCL / Froude orographic atmospheric fluid solver",
                state: LoadingStageState::Active,
                detail: format!("{}×{}×{} voxel grid...", GRID_NX, GRID_NY, GRID_NZ),
            }
        } else {
            LoadingStageRow {
                title: "Synthesizing 3D Volumetric Clouds & Fog",
                subtitle: "LCL / Froude orographic atmospheric fluid solver",
                state: LoadingStageState::Pending,
                detail: if lt.terrain_done_s.is_some() {
                    "waiting on weather".to_string()
                } else {
                    "waiting on DEM".to_string()
                },
            }
        };

        // 6. Final 96-Step GPU Compute Shadow Map & 3D Scene Render
        let s_render = if lt.render_done_s.is_some() {
            LoadingStageRow {
                title: "Rendering 96-Step GPU Shadows & 3D Scene",
                subtitle: "wgpu raymarched clouds · terrain · sky dome",
                state: LoadingStageState::Done,
                detail: "Ready".to_string(),
            }
        } else if lt.is_pre_render_ready(now) {
            LoadingStageRow {
                title: "Rendering 96-Step GPU Shadows & 3D Scene",
                subtitle: "wgpu raymarched clouds · terrain · sky dome",
                state: LoadingStageState::Active,
                detail: "rendering frame...".to_string(),
            }
        } else {
            LoadingStageRow {
                title: "Rendering 96-Step GPU Shadows & 3D Scene",
                subtitle: "wgpu raymarched clouds · terrain · sky dome",
                state: LoadingStageState::Pending,
                detail: "queued".to_string(),
            }
        };

        let stages = vec![s_terrain, s_trails, s_weather, s_cutoff, s_clouds, s_render];
        let done_cnt = stages
            .iter()
            .filter(|s| s.state == LoadingStageState::Done)
            .count();
        let active_cnt = stages
            .iter()
            .filter(|s| s.state == LoadingStageState::Active)
            .count();
        let progress_frac = ((done_cnt as f32 + active_cnt as f32 * 0.25) / stages.len() as f32)
            .clamp(0.05, 1.0);

        Some(LoadingChecklistView {
            location_name: self.active_name.clone(),
            region_label: self.active_region.clone(),
            is_initial_launch: lt.is_initial_launch,
            elapsed_sec: lt.render_done_s.unwrap_or_else(|| lt.elapsed_s(now)),
            opacity,
            can_skip: lt.terrain_done_s.is_some(),
            progress_frac,
            stages,
        })
    }

    /// Restores a saved `O -> T` shot onto the currently loaded 3D terrain scene.
    fn apply_saved_shot_on_current_scene(&mut self, shot: &SavedShot) {
        let Some(sc) = self.scene_arc.clone() else {
            return;
        };
        let m_per_lon = meters_per_deg_lon(sc.origin_lat).max(100.0);
        let o_east = ((shot.origin_lon - sc.origin_lon) * m_per_lon) as f32;
        let o_north = ((shot.origin_lat - sc.origin_lat) * METERS_PER_DEG_LAT) as f32;
        let t_east = ((shot.target_lon - sc.origin_lon) * m_per_lon) as f32;
        let t_north = ((shot.target_lat - sc.origin_lat) * METERS_PER_DEG_LAT) as f32;
        let o_elev = sc.sample_elev_m(o_east as f64, o_north as f64);
        let t_elev = sc.sample_elev_m(t_east as f64, t_north as f64);
        let origin = TerrainHit {
            east_m: o_east,
            north_m: o_north,
            elev_m: o_elev,
            lat: shot.origin_lat,
            lon: shot.origin_lon,
            slope_deg: 8.0,
        };
        let target = TerrainHit {
            east_m: t_east,
            north_m: t_north,
            elev_m: t_elev,
            lat: shot.target_lat,
            lon: shot.target_lon,
            slope_deg: 8.0,
        };
        self.comp_focal_mm = shot.focal_mm;
        self.comp_show_nested = shot.show_nested;
        self.comp_nested_focals = shot.nested_focals_mm;
        self.comp_primary_idx = shot.primary_idx;
        self.clicked_hit = Some(origin);
        self.set_composition_from_hits(origin, target);
        let snap = snap_click_to_nearest_trail(&self.trails, origin.lat, origin.lon, 150.0, &sc);
        self.refresh_spot_inspection(snap);
        stand_camera_at_latlon(
            &mut self.camera,
            &sc,
            origin.lat,
            origin.lon,
            target.lat,
            target.lon,
            shot.focal_mm,
        );
    }

    /// Drops the virtual tripod + 3D `CompositionCone` onto a solved 3D vantage (`Trail` or `3D Ridge`),
    /// switches the date/time to its optimal light window, and enters eye-level Viewfinder POV aimed at the subject.
    fn stand_at_hidden_gem(&mut self, gem: &HiddenGemRecommendation) {
        self.local_hour = gem.peak_hour;
        self.user_scrubbed_time = true;
        let date_changed = gem.best_date_str != self.date_str;
        if date_changed {
            self.date_str = gem.best_date_str.clone();
            self.astro_report = None;
            self.start_weather_only_load();
        }
        if let Some(sc) = self.scene_arc.clone() {
            let (t_lat, t_lon, _) = self.active_target_coords();
            let m_per_lon = meters_per_deg_lon(sc.origin_lat).max(100.0);
            let o_east = ((gem.lon - sc.origin_lon) * m_per_lon) as f32;
            let o_north = ((gem.lat - sc.origin_lat) * METERS_PER_DEG_LAT) as f32;
            let o_elev = sc.sample_elev_m(o_east as f64, o_north as f64);
            let t_east = ((t_lon - sc.origin_lon) * m_per_lon) as f32;
            let t_north = ((t_lat - sc.origin_lat) * METERS_PER_DEG_LAT) as f32;
            let t_elev = sc.sample_elev_m(t_east as f64, t_north as f64);
            let (_, slope_deg) = sc.sample_normal_and_slope(o_east as f64, o_north as f64);

            let origin = TerrainHit {
                east_m: o_east,
                north_m: o_north,
                elev_m: o_elev,
                lat: gem.lat,
                lon: gem.lon,
                slope_deg,
            };
            let target = TerrainHit {
                east_m: t_east,
                north_m: t_north,
                elev_m: t_elev,
                lat: t_lat,
                lon: t_lon,
                slope_deg: 10.0,
            };
            self.comp_focal_mm = gem.focal_mm_numeric.clamp(14.0, 600.0);
            self.clicked_hit = Some(origin);
            self.set_composition_from_hits(origin, target);
            stand_camera_at_latlon(
                &mut self.camera,
                &sc,
                gem.lat,
                gem.lon,
                t_lat,
                t_lon,
                self.comp_focal_mm,
            );
            let snap = snap_click_to_nearest_trail(&self.trails, gem.lat, gem.lon, 150.0, &sc);
            self.refresh_spot_inspection(snap);
        }
        if !self.trails.is_empty() {
            self.last_trail_recolor_hour = gem.peak_hour;
            self.rebuild_shaded_trails(false);
        }
    }

    /// Creates a `CompositionCone` for a ranked 3D vantage and persists it into `SavedShots`.
    fn save_hidden_gem_as_shot(&mut self, gem: &HiddenGemRecommendation) {
        let Some(sc) = self.scene_arc.clone() else {
            return;
        };
        let (t_lat, t_lon, _) = self.active_target_coords();
        let m_per_lon = meters_per_deg_lon(sc.origin_lat).max(100.0);
        let o_east = ((gem.lon - sc.origin_lon) * m_per_lon) as f32;
        let o_north = ((gem.lat - sc.origin_lat) * METERS_PER_DEG_LAT) as f32;
        let o_elev = sc.sample_elev_m(o_east as f64, o_north as f64);
        let t_east = ((t_lon - sc.origin_lon) * m_per_lon) as f32;
        let t_north = ((t_lat - sc.origin_lat) * METERS_PER_DEG_LAT) as f32;
        let t_elev = sc.sample_elev_m(t_east as f64, t_north as f64);
        let (_, slope_deg) = sc.sample_normal_and_slope(o_east as f64, o_north as f64);

        let origin = TerrainHit {
            east_m: o_east,
            north_m: o_north,
            elev_m: o_elev,
            lat: gem.lat,
            lon: gem.lon,
            slope_deg,
        };
        let target = TerrainHit {
            east_m: t_east,
            north_m: t_north,
            elev_m: t_elev,
            lat: t_lat,
            lon: t_lon,
            slope_deg: 10.0,
        };
        self.comp_focal_mm = gem.focal_mm_numeric.clamp(14.0, 600.0);
        self.clicked_hit = Some(origin);
        self.set_composition_from_hits(origin, target);
        if let Some(cone) = self.composition_cone {
            let shot_name = format!(
                "#{} {} · {}",
                gem.rank,
                gem.trail_name,
                gem.matched_archetype.label()
            );
            let shot = SavedShot::from_cone(
                shot_name,
                self.active_name.clone(),
                gem.best_date_str.clone(),
                gem.peak_hour,
                &cone,
            );
            self.saved_shots.insert(0, shot);
            let _ = save_saved_shots(&self.saved_shots);
            self.hud.field_card_status = Some(format!(
                "Saved shot: {} ({:.0}mm)",
                gem.trail_name, self.comp_focal_mm
            ));
        }
    }

    /// Rebuilds & uploads 3D architectural landmarks (Golden Gate Bridge, SF skyline icons,
    /// and any cached/fetched real OSM buildings) onto the GPU.
    fn rebuild_city_landmarks(&mut self) {
        let Some(ref sc) = self.scene_arc else {
            return;
        };
        let verts = build_city_landmarks_mesh(sc, &self.osm_buildings);
        self.renderer.upload_landmarks(&self.device, &verts);
        self.render_gen = self.render_gen.wrapping_add(1);
    }

    /// Background OSM Overpass fetch for real 3D skyline buildings within 9 km (disk-cached!).
    fn start_buildings_fetch(&self, req_id: u64, lat: f64, lon: f64) {
        let tx = self.bg_tx.clone();
        let ctx_bg = self.egui_ctx.clone();
        std::thread::spawn(move || {
            let buildings = fetch_osm_buildings_cached(lat, lon, 9_000.0);
            if !buildings.is_empty() {
                let _ = tx.send(BgMessage::BuildingsReady { req_id, buildings });
                ctx_bg.request_repaint();
            }
        });
    }

    /// Builds & uploads open-ended 3D terrain-clipped nested light cones from Tripod `origin` -> Aim `target`.
    fn set_composition_from_hits(&mut self, origin: TerrainHit, target: TerrainHit) {
        let aim_elev = smart_aim_elev_m(target.lat, target.lon, target.elev_m);
        let cone = CompositionCone::from_points(
            Vec3::new(origin.east_m, origin.elev_m, -origin.north_m),
            Vec3::new(target.east_m, aim_elev, -target.north_m),
            origin.lat,
            origin.lon,
            origin.elev_m,
            target.lat,
            target.lon,
            aim_elev,
            self.comp_focal_mm,
            self.comp_show_nested,
            self.comp_nested_focals,
            self.comp_primary_idx,
        );
        self.composition_cone = Some(cone);
        self.hud.pov_yaw_offset_deg = 0.0;
        self.hud.pov_sky_tilt_deg = 0.0;
        self.hud.mini3d_user_orbited = false;
        self.hud.spot_viz_mode = SpotVizMode::CameraPov;
        self.last_pip_fingerprint = None;
        self.refresh_composition_cone_mesh();
        self.refresh_composition_alignments();
        self.refresh_subject_light_script();
    }

    /// Computes upcoming 365-day Sun & bright Moon (`>= 65%`) alignments behind the active composition aim point `T`.
    fn refresh_composition_alignments(&mut self) {
        let Some(cone) = self.composition_cone else {
            self.composition_alignments.clear();
            return;
        };
        let pov = SceneCamera::viewfinder_from_points(
            cone.origin_world,
            cone.target_world,
            cone.focal_mm,
        );
        let offset_s = self
            .weather_report
            .as_ref()
            .map(|r| r.utc_offset_seconds)
            .unwrap_or_else(|| ((cone.origin_lon / 15.0).round() as i32) * 3600);
        let search_el = (pov.look_pitch_deg as f64).max(0.8);
        self.composition_alignments = find_composition_alignments(
            cone.origin_lat,
            cone.origin_lon,
            &self.date_str,
            offset_s,
            pov.look_az_deg as f64,
            search_el,
            1.25,
            365,
            0.65,
            16,
        );
    }

    /// Re-raycasts the 3D terrain-clipped nested frustum cone mesh, live telemetry, and interactive 3D mini-diorama.
    fn refresh_composition_cone_mesh(&mut self) {
        let (Some(cone), Some(ref sc)) = (self.composition_cone, &self.scene_arc) else {
            self.composition_telemetry = None;
            self.composition_mini_3d = None;
            self.composition_alignments.clear();
            self.renderer.upload_composition_cone(&self.device, &[]);
            self.render_gen = self.render_gen.wrapping_add(1);
            return;
        };
        let verts = build_composition_cone_mesh(&cone, sc);
        self.renderer.upload_composition_cone(&self.device, &verts);
        let utc_off = self.weather_report.as_ref().map(|r| r.utc_offset_seconds);
        let (sun_az, sun_el) =
            compute_sun(self.lat, self.lon, &self.date_str, self.local_hour, utc_off);
        self.composition_telemetry = Some(cone.compute_telemetry(sc, sun_az, sun_el));
        self.composition_mini_3d = Some(build_composition_mini_3d(&cone, sc, sun_az, sun_el));
        self.render_gen = self.render_gen.wrapping_add(1);
    }

    /// Cleanly resets the active 2-point composition light cones, GPU footprint, and Camera POV aim offsets.
    fn clear_composition_cone(&mut self, clear_custom_target: bool) {
        self.composition_cone = None;
        self.composition_telemetry = None;
        self.composition_mini_3d = None;
        self.composition_alignments.clear();
        self.last_pip_fingerprint = None;
        self.hud.pov_sky_tilt_deg = 0.0;
        self.hud.pov_yaw_offset_deg = 0.0;
        self.renderer.upload_composition_cone(&self.device, &[]);
        if clear_custom_target && self.custom_target.is_some() {
            self.custom_target = None;
            if !self.trails.is_empty() {
                self.rebuild_shaded_trails(false);
            }
        }
        self.render_gen = self.render_gen.wrapping_add(1);
    }

    fn start_location_load(
        &mut self,
        lat: f64,
        lon: f64,
        preset: Option<&'static LandmarkPreset>,
        custom_name: Option<String>,
        custom_region: Option<String>,
    ) {
        self.req_seq += 1;
        self.load_tracker.reset(Instant::now(), self.req_seq == 1);
        self.stream_req_seq += 1;
        self.weather_req_seq += 1;
        self.cloud_req_seq += 1;
        self.sightline_req_seq += 1;
        self.astro_req_seq += 1;
        self.webcam_req_seq += 1;
        let req_id = self.req_seq;
        let w_req_id = self.weather_req_seq;
        self.lat = lat;
        self.lon = lon;
        self.weather_origin_lat = lat;
        self.weather_origin_lon = lon;
        self.scene_span_m = DEFAULT_TERRAIN_SPAN_M;
        self.stream_in_flight = false;
        self.clouds_loading = false;
        self.cloud_step_in_flight = false;
        self.sightline_loading = false;
        self.astro_loading = false;
        self.webcams_loading = false;
        self.clicked_hit = None;
        self.custom_target = None;
        self.composition_cone = None;
        self.composition_telemetry = None;
        self.composition_mini_3d = None;
        self.composition_alignments.clear();
        self.last_render_fingerprint = None;
        self.last_pip_fingerprint = None;
        self.hud.pov_sky_tilt_deg = 0.0;
        self.hud.pov_yaw_offset_deg = 0.0;
        self.osm_buildings.clear();
        self.renderer.upload_composition_cone(&self.device, &[]);
        self.start_buildings_fetch(req_id, lat, lon);
        self.sightline_report = None;
        self.canopy_horizon = None;
        self.canopy_loading = false;
        self.spot_inspection = None;
        self.grab_anchor = None;
        self.astro_report = None;
        self.webcams.clear();
        self.webcam_frame = None;
        self.webcam_texture = None;
        self.goes_radar_texture = None;
        self.renderer.clear_satellite_cloud_mask();
        self.webcam_error = None;
        self.cloud_solver = None;
        self.cloud_telemetry = None;
        self.active_corridor_slab = None;
        self.last_cloud_sig = None;
        self.last_slab_sig = None;
        self.cached_golden_hours = None;
        self.cached_sky_arcs = None;
        self.target_light_cutoff = None;
        self.cached_cutoff_sig = None;
        self.loaded_offline_pack_note = None;
        self.selected_trail_name = None;
        self.selected_trail_profile = None;
        self.gpx_export_status = None;
        self.timelapse_playing = false;
        self.hud.field_card_status = None;
        self.last_interaction = Instant::now();

        self.trails.clear();
        self.hidden_gems.clear();
        if !self.user_scrubbed_time {
            let (_, golden_ss) = self.golden_hours_cached(None);
            self.local_hour = golden_ss;
        }
        if let Some(p) = preset {
            self.active_slug = p.slug.to_string();
            self.active_name = p.name.to_string();
            self.active_region = p.region.to_string();
            self.camera = p.default_camera(p.elev_m as f32);
        } else {
            self.active_slug = "custom".to_string();
            self.active_name = custom_name.unwrap_or_else(|| format!("{:.3}, {:.3}", lat, lon));
            self.active_region = custom_region.unwrap_or_else(|| "US Tiled Terrain".to_string());
        }

        self.field_report_summary =
            summarize_local_field_reports(&default_cache_dir(), &self.active_name).ok();
        self.terrain_loading = true;
        self.weather_loading = true;
        self.trails_loading = true;
        self.weather_report = None;
        self.weather_error = None;

        let tx = self.bg_tx.clone();
        let ctx_t2 = self.egui_ctx.clone();
        let tile_cache = Arc::clone(&self.tile_cache);
        let api_url = self.api_base_url.clone();
        let date_str = self.date_str.clone();
        let local_hour = self.local_hour.round() as usize;
        let approx_elev = self.center_elev_m as f64;
        let (sun_az, sun_el) = compute_sun(lat, lon, &date_str, self.local_hour, None);

        // Thread 0: Instant XYZ Tile Pyramid Stream (~250-600ms anywhere in the US!)
        let tx_fast = self.bg_tx.clone();
        let ctx_fast = self.egui_ctx.clone();
        let tc_fast = Arc::clone(&tile_cache);
        std::thread::spawn(move || {
            let scene = Arc::new(build_streamed_terrain_scene_data(
                lat,
                lon,
                DEFAULT_TERRAIN_SPAN_M,
                &tc_fast,
                None,
            ));
            let _ = tx_fast.send(BgMessage::FastTileSceneReady { req_id, scene });
            ctx_fast.request_repaint();
        });

        // Thread 0b: Real Switchback-Accurate Official Trails (Edge API / TrailDB / USGS Layer 37 / OSM)
        let tx_tr = self.bg_tx.clone();
        let ctx_tr = self.egui_ctx.clone();
        let tc_tr = Arc::clone(&tile_cache);
        let api_tr = api_url.clone();
        std::thread::spawn(move || {
            let surf = TerrariumElevationSurface::new(tc_tr, 12);
            let enriched = discover_and_enrich_trails(
                lat,
                lon,
                sun_az as f64,
                sun_el.max(1.5) as f64,
                None,
                &surf,
                api_tr.as_deref(),
            );
            let _ = tx_tr.send(BgMessage::TrailsReady {
                req_id,
                trails: enriched,
            });
            ctx_tr.request_repaint();
        });

        // Channel handing `Arc<HybridTerrain>` from Thread 2 to Thread 1 as soon as DEM opens,
        // so ALL 6 network weather sources (Open-Meteo, NWS, METAR, AQ, GOES, single-hour HRRR S3)
        // run concurrently with Terrain DEM loading — cutting full-data load from ~20s to ~3–5s!
        let (terr_tx, terr_rx) = mpsc::channel::<Option<Arc<HybridTerrain>>>();

        // Thread 1: Unified Parallel Full Weather + HRRR 3km S3 + GOES + METAR + Air Quality
        let tx_w = self.bg_tx.clone();
        let ctx_w = self.egui_ctx.clone();
        let date_w = date_str.clone();
        let api_w = api_url.clone();
        std::thread::spawn(move || {
            if let Some(ref base) = api_w {
                if let Ok(rep) =
                    fetch_forecast_from_api(base, lat, lon, approx_elev, &date_w, local_hour)
                {
                    let got_t2 = rep.tier >= 2;
                    let _ = tx_w.send(BgMessage::WeatherReady {
                        req_id: w_req_id,
                        report: Box::new(rep),
                        is_final: got_t2,
                    });
                    ctx_w.request_repaint();
                    if got_t2 {
                        return;
                    }
                    // API served instant Tier-1 on cold miss while upgrading Tier-2 HRRR in background;
                    // poll once after 3s to receive the Tier-2 Corridor LUT + HRRR upgrade cleanly.
                    std::thread::sleep(std::time::Duration::from_secs(3));
                    if let Ok(rep2) =
                        fetch_forecast_from_api(base, lat, lon, approx_elev, &date_w, local_hour)
                    {
                        let _ = tx_w.send(BgMessage::WeatherReady {
                            req_id: w_req_id,
                            report: Box::new(rep2),
                            is_final: true,
                        });
                        ctx_w.request_repaint();
                        return;
                    }
                }
            }
            let engine = WeatherEngine::default();
            match engine.fetch_full_parallel_for_terrain(
                lat,
                lon,
                approx_elev,
                &date_w,
                local_hour,
                Some(terr_rx),
            ) {
                Ok(rep_full) => {
                    let _ = tx_w.send(BgMessage::WeatherReady {
                        req_id: w_req_id,
                        report: Box::new(rep_full),
                        is_final: true,
                    });
                }
                Err(e) => {
                    let _ = tx_w.send(BgMessage::WeatherError {
                        req_id: w_req_id,
                        message: e.to_string(),
                        is_final: true,
                    });
                }
            }
            ctx_w.request_repaint();
        });

        // Thread 2: Stream AWS Terrarium 10m + ESRI/USGS imagery IN PARALLEL with SRTM + 3DEP 1m LiDAR
        // so fast Terrarium/ESRI tiles NEVER wait behind slow 16 MB USGS 3DEP GeoTIFF downloads!
        std::thread::spawn(move || {
            let (terrain, scene) = std::thread::scope(|s| {
                let h_terr = s.spawn(|| {
                    let srtm_dir = default_srtm_cache_dir();
                    let t = Arc::new(open_terrain_for_location(
                        lat,
                        lon,
                        DEFAULT_TERRAIN_SPAN_M,
                        &srtm_dir,
                    ));
                    // Hand terrain to Weather thread immediately so `pp-raycast` LUT runs concurrently!
                    let _ = terr_tx.send(Some(Arc::clone(&t)));
                    t
                });
                let h_scene = s.spawn(|| {
                    Arc::new(build_streamed_terrain_scene_data(
                        lat,
                        lon,
                        DEFAULT_TERRAIN_SPAN_M,
                        &tile_cache,
                        None,
                    ))
                });
                (h_terr.join().unwrap(), h_scene.join().unwrap())
            });
            let _ = tx.send(BgMessage::TerrainReady {
                req_id,
                terrain,
                scene,
            });
            ctx_t2.request_repaint();
        });
    }

    /// Triggers a zero-jump floating-origin background tile stream centered at `(new_lat, new_lon)`
    /// with adaptive `new_span_m` (`28 / 52 / 88 km`) for seamless US-wide roaming!
    fn start_floating_origin_stream(&mut self, new_lat: f64, new_lon: f64, new_span_m: f64) {
        self.stream_req_seq += 1;
        let s_id = self.stream_req_seq;
        self.stream_in_flight = true;
        let tile_cache = Arc::clone(&self.tile_cache);
        let tx = self.bg_tx.clone();
        let ctx_s = self.egui_ctx.clone();
        std::thread::spawn(move || {
            let scene = Arc::new(build_streamed_terrain_scene_data(
                new_lat,
                new_lon,
                new_span_m,
                &tile_cache,
                None,
            ));
            let _ = tx.send(BgMessage::StreamedPatchReady {
                req_id: s_id,
                new_lat,
                new_lon,
                new_span_m,
                scene,
            });
            ctx_s.request_repaint();
        });
    }

    fn start_weather_only_load(&mut self) {
        self.weather_req_seq += 1;
        let w_req_id = self.weather_req_seq;
        self.weather_loading = true;
        self.weather_error = None;
        self.weather_origin_lat = self.lat;
        self.weather_origin_lon = self.lon;

        let tx = self.bg_tx.clone();
        let ctx_w = self.egui_ctx.clone();
        let api_url = self.api_base_url.clone();
        let lat = self.lat;
        let lon = self.lon;
        let elev = self.center_elev_m as f64;
        let date_str = self.date_str.clone();
        let local_hour = self.local_hour.round() as usize;
        let terrain_opt = self.terrain_arc.clone();

        std::thread::spawn(move || {
            if let Some(ref base) = api_url {
                if let Ok(rep) = fetch_forecast_from_api(base, lat, lon, elev, &date_str, local_hour)
                {
                    let got_t2 = rep.tier >= 2;
                    let _ = tx.send(BgMessage::WeatherReady {
                        req_id: w_req_id,
                        report: Box::new(rep),
                        is_final: got_t2,
                    });
                    ctx_w.request_repaint();
                    if got_t2 {
                        return;
                    }
                    // API served instant Tier-1 on cold miss while upgrading Tier-2 HRRR in background;
                    // poll once after 3s to receive the Tier-2 Corridor LUT + HRRR upgrade cleanly.
                    std::thread::sleep(std::time::Duration::from_secs(3));
                    if let Ok(rep2) =
                        fetch_forecast_from_api(base, lat, lon, elev, &date_str, local_hour)
                    {
                        let _ = tx.send(BgMessage::WeatherReady {
                            req_id: w_req_id,
                            report: Box::new(rep2),
                            is_final: true,
                        });
                        ctx_w.request_repaint();
                        return;
                    }
                }
            }
            let engine = WeatherEngine::default();
            let (terr_tx, terr_rx) = mpsc::channel();
            let _ = terr_tx.send(terrain_opt);
            match engine.fetch_full_parallel_for_terrain(
                lat,
                lon,
                elev,
                &date_str,
                local_hour,
                Some(terr_rx),
            ) {
                Ok(rep_full) => {
                    let _ = tx.send(BgMessage::WeatherReady {
                        req_id: w_req_id,
                        report: Box::new(rep_full),
                        is_final: true,
                    });
                }
                Err(e) => {
                    let _ = tx.send(BgMessage::WeatherError {
                        req_id: w_req_id,
                        message: e.to_string(),
                        is_final: true,
                    });
                }
            }
            ctx_w.request_repaint();
        });
    }

    /// Instantly (<0.3ms) rebuilds and uploads the `64 × 32` curved-Earth `TroposphericCorridorSlab`
    /// (`1, 2, 5, 10, 25, 50, 100 km -> horizon` cloud layers & radiative light gates) whenever live
    /// weather, weather override preset (`Snowstorm`/`Rainstorm`/`CoastalFog`/`GoldenClear`),
    /// scrubbed hour, or solar elevation changes — and triggers a fresh 3D fluid cloud core in the background!
    fn sync_tropospheric_atmosphere(
        &mut self,
        weather: WeatherVisualState,
        sun_az: f32,
        sun_el: f32,
    ) {
        let ov_id = match self.weather_override {
            WeatherOverride::Live => if self.use_satellite_nowcast { 0u8 } else { 10u8 },
            WeatherOverride::GoldenClear => 1u8,
            WeatherOverride::Rainstorm => 2u8,
            WeatherOverride::Snowstorm => 3u8,
            WeatherOverride::CoastalFog => 4u8,
        };
        let precip_q = (weather.rain_intensity.max(weather.snow_intensity) * 10.0).round() as u8;
        let fog_q = (weather.fog_density * 10.0).round() as u8;
        let cl_q = (weather.cloud_low * 10.0).round() as u8;
        let cm_q = (weather.cloud_mid * 10.0).round() as u8;
        let ch_q = (weather.cloud_high * 10.0).round() as u8;
        let el_q = (sun_el * 2.0).round() as i16;
        let slab_sig: SlabSig = (
            self.weather_req_seq
                .wrapping_mul(31)
                .wrapping_add(self.req_seq),
            ov_id,
            cl_q,
            cm_q,
            precip_q,
            fog_q,
            el_q,
        );

        if self.last_slab_sig != Some(slab_sig) {
            self.last_slab_sig = Some(slab_sig);
            let h_idx = (self.local_hour.round() as usize).min(23);
            let slab = if self.weather_override == WeatherOverride::Live {
                if let Some(ref rep) = self.weather_report {
                    let tropo = rep.tropospheric_levels_for_hour(h_idx);
                    let goes_h = if self.use_satellite_nowcast {
                        rep.goes_for_hour(h_idx)
                    } else {
                        None
                    };
                    TroposphericCorridorSlab::from_forecast_with_goes(
                        &rep.corridor_stations,
                        tropo,
                        &weather,
                        self.center_elev_m,
                        sun_el,
                        goes_h.as_ref(),
                    )
                } else {
                    TroposphericCorridorSlab::from_visual_state(
                        &weather,
                        self.center_elev_m,
                        sun_el,
                    )
                }
            } else {
                TroposphericCorridorSlab::from_visual_state(&weather, self.center_elev_m, sun_el)
            };
            self.renderer
                .upload_corridor_slab(&self.device, &self.queue, &slab);
            self.active_corridor_slab = Some(slab);
            self.render_gen = self.render_gen.wrapping_add(1);
        }

        // Automatically trigger a background 3D FluidAtmosphere rebuild whenever clouds/precip/override change
        // (waits for final Tier-2 weather/snowpack during initial location load so clouds are built once cleanly).
        if self.show_volumetric_clouds
            && self.scene_arc.is_some()
            && (self.load_tracker.weather_done_s.is_some() || self.load_tracker.dismissed_by_user)
        {
            let cloud_sig: CloudSig = (self.req_seq, ov_id, cl_q, cm_q, ch_q, precip_q, fog_q);
            if self.last_cloud_sig != Some(cloud_sig) {
                self.start_cloud_volume_build(weather, sun_az, sun_el, false);
            }
        }
    }

    fn start_cloud_volume_build(
        &mut self,
        weather: WeatherVisualState,
        sun_az: f32,
        sun_el: f32,
        force: bool,
    ) {
        let Some(scene) = self.scene_arc.clone() else {
            return;
        };
        let ov_id = match self.weather_override {
            WeatherOverride::Live => 0u8,
            WeatherOverride::GoldenClear => 1u8,
            WeatherOverride::Rainstorm => 2u8,
            WeatherOverride::Snowstorm => 3u8,
            WeatherOverride::CoastalFog => 4u8,
        };
        let sig: CloudSig = (
            self.req_seq,
            ov_id,
            (weather.cloud_low * 10.0).round() as u8,
            (weather.cloud_mid * 10.0).round() as u8,
            (weather.cloud_high * 10.0).round() as u8,
            (weather.rain_intensity.max(weather.snow_intensity) * 10.0).round() as u8,
            (weather.fog_density * 10.0).round() as u8,
        );
        if !force && self.last_cloud_sig == Some(sig) {
            return;
        }
        self.last_cloud_sig = Some(sig);
        self.cloud_req_seq += 1;
        let cid = self.cloud_req_seq;
        self.clouds_loading = true;
        let h_idx = (self.local_hour.round() as usize).min(23);
        let sounding = if self.weather_override == WeatherOverride::Live {
            self.weather_report
                .as_ref()
                .map(|r| r.tropospheric_levels_for_hour(h_idx).to_vec())
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let tx = self.bg_tx.clone();
        let ctx_c = self.egui_ctx.clone();
        std::thread::spawn(move || {
            let (solver, telemetry) = build_fluid_cloud_volume_with_sounding(
                &scene,
                &weather,
                &sounding,
                sun_az,
                sun_el.max(1.5),
            );
            let rgba = solver.rgba_volume.clone();
            let domain_xy_m = solver.params.domain_xy_m;
            let z_base_m = solver.params.z_base_m;
            let z_top_m = solver.params.z_top_m;
            let _ = tx.send(BgMessage::CloudVolumeReady {
                req_id: cid,
                solver: Arc::new(Mutex::new(solver)),
                rgba,
                domain_xy_m,
                z_base_m,
                z_top_m,
                telemetry,
            });
            ctx_c.request_repaint();
        });
    }

    fn start_cloud_wind_step(&mut self) {
        let Some(solver_arc) = self.cloud_solver.clone() else {
            return;
        };
        if self.cloud_step_in_flight {
            return;
        }
        self.cloud_step_in_flight = true;
        self.last_cloud_step = Instant::now();
        let cid = self.cloud_req_seq;
        let tx = self.bg_tx.clone();
        let ctx_c = self.egui_ctx.clone();
        std::thread::spawn(move || {
            if let Ok(mut guard) = solver_arc.lock() {
                guard.step(0.45);
                guard.pack_rgba_volume();
                let telemetry = guard.compute_telemetry();
                let rgba = guard.rgba_volume.clone();
                let domain_xy_m = guard.params.domain_xy_m;
                let z_base_m = guard.params.z_base_m;
                let z_top_m = guard.params.z_top_m;
                let _ = tx.send(BgMessage::CloudStepReady {
                    req_id: cid,
                    rgba,
                    domain_xy_m,
                    z_base_m,
                    z_top_m,
                    telemetry,
                });
                ctx_c.request_repaint();
            }
        });
    }

    fn start_canopy_horizon_analysis(&mut self, tripod_lat: f64, tripod_lon: f64) {
        let Some(scene) = self.scene_arc.clone() else {
            return;
        };
        self.canopy_req_seq += 1;
        let cid = self.canopy_req_seq;
        self.canopy_loading = true;
        self.canopy_horizon = None;
        let (tgt_lat, tgt_lon, tgt_name) = self
            .custom_target
            .clone()
            .unwrap_or_else(|| (self.lat, self.lon, self.active_name.clone()));
        let m_lon = meters_per_deg_lon(scene.origin_lat).max(100.0);
        let tgt_elev_m = scene.sample_elev_m(
            (tgt_lon - scene.origin_lon) * m_lon,
            (tgt_lat - scene.origin_lat) * METERS_PER_DEG_LAT,
        );
        let tx = self.bg_tx.clone();
        let ctx_c = self.egui_ctx.clone();
        std::thread::spawn(move || {
            let report = evaluate_canopy_horizon_for_scene(
                tripod_lat,
                tripod_lon,
                &scene,
                tgt_lat,
                tgt_lon,
                tgt_elev_m,
                Some(&tgt_name),
            );
            let _ = tx.send(BgMessage::CanopyHorizonReady {
                req_id: cid,
                report: Box::new(report),
            });
            ctx_c.request_repaint();
        });
    }

    fn start_sightline_analysis(&mut self, tripod_lat: f64, tripod_lon: f64) {
        self.start_canopy_horizon_analysis(tripod_lat, tripod_lon);
        let Some(terrain) = self.terrain_arc.clone() else {
            return;
        };
        self.sightline_req_seq += 1;
        let sid = self.sightline_req_seq;
        self.sightline_loading = true;
        let (tgt_lat, tgt_lon, tgt_name) = self
            .custom_target
            .clone()
            .unwrap_or_else(|| (self.lat, self.lon, self.active_name.clone()));
        let date = NaiveDate::parse_from_str(&self.date_str, "%Y-%m-%d")
            .unwrap_or_else(|_| Local::now().date_naive());
        let tx = self.bg_tx.clone();
        let ctx_sl = self.egui_ctx.clone();
        std::thread::spawn(move || {
            let report = open_default_recreation_db()
                .ok()
                .and_then(|db| {
                    analyze_custom_tripod_point(
                        &db,
                        &terrain,
                        tripod_lat,
                        tripod_lon,
                        tgt_lat,
                        tgt_lon,
                        &tgt_name,
                        date,
                    )
                    .ok()
                })
                .map(Box::new);
            let _ = tx.send(BgMessage::SightlineReady {
                req_id: sid,
                report,
            });
            ctx_sl.request_repaint();
        });
    }

    fn start_place_search(&mut self, query: String) {
        self.place_req_seq += 1;
        let pid = self.place_req_seq;
        self.place_loading = true;
        self.place_error = None;
        let api_url = self.api_base_url.clone();
        let tx = self.bg_tx.clone();
        let ctx_bg = self.egui_ctx.clone();
        std::thread::spawn(move || {
            let res = api_url
                .as_deref()
                .and_then(|u| fetch_geocode_from_api(u, &query).ok())
                .map(Ok)
                .unwrap_or_else(|| {
                    search_places(&query, &default_cache_dir()).map_err(|e| e.to_string())
                });
            let _ = tx.send(BgMessage::PlaceSearchReady {
                req_id: pid,
                results: res,
            });
            ctx_bg.request_repaint();
        });
    }

    fn start_regional_hunt(&mut self) {
        self.hunt_req_seq += 1;
        let hid = self.hunt_req_seq;
        self.hunt_loading = true;
        self.hunt_error = None;
        let api_url = self.api_base_url.clone();
        let lat = self.lat;
        let lon = self.lon;
        let scope = self.hud.hunt_scope;
        let phase = self.hud.hunt_phase;
        let target_archetype = self.hud.hunt_target_archetype;
        let date_str = self.date_str.clone();
        let tx = self.bg_tx.clone();
        let ctx_bg = self.egui_ctx.clone();
        std::thread::spawn(move || {
            let res = api_url
                .as_deref()
                .and_then(|u| {
                    fetch_hunt_from_api_for_archetype(
                        u,
                        lat,
                        lon,
                        scope,
                        &date_str,
                        phase,
                        target_archetype,
                    )
                    .ok()
                })
                .map(Ok)
                .unwrap_or_else(|| {
                    run_regional_light_hunt_for_archetype(
                        lat,
                        lon,
                        scope,
                        &date_str,
                        phase,
                        target_archetype,
                        &default_cache_dir(),
                    )
                    .map_err(|e| e.to_string())
                });
            let _ = tx.send(BgMessage::HuntReady {
                req_id: hid,
                report: res,
            });
            ctx_bg.request_repaint();
        });
    }

    fn rebuild_trip_matrix_view(&mut self) {
        if self.trip_raw_windows.is_empty() {
            self.trip_matrix = None;
        } else {
            self.trip_matrix = Some(build_desktop_trip_matrix(
                &self.trip_raw_windows,
                self.hud.trip_target_archetype,
                self.hud.trip_alert_threshold,
            ));
        }
    }

    fn start_trip_matrix_scan(&mut self) {
        self.trip_req_seq += 1;
        let tid = self.trip_req_seq;
        if self.trip_stops.is_empty() {
            self.trip_scanning = false;
            self.trip_raw_windows.clear();
            self.trip_matrix = None;
            return;
        }
        self.trip_scanning = true;
        let stops: Vec<TripStop> = self.trip_stops.iter().take(12).cloned().collect();
        let today_str = Local::now().format("%Y-%m-%d").to_string();
        let tx = self.bg_tx.clone();
        let ctx_bg = self.egui_ctx.clone();
        std::thread::spawn(move || {
            let results: Vec<(TripStop, Vec<pp_weather::DayLightWindow>)> = std::thread::scope(|s| {
                let handles: Vec<_> = stops
                    .into_iter()
                    .map(|stop| {
                        let day_ref = &today_str;
                        s.spawn(move || {
                            let engine = WeatherEngine::default();
                            let wins = engine
                                .fetch_tier1_fast(stop.lat, stop.lon, stop.elev_m, day_ref, 17, None)
                                .map(|r| r.seven_day_light_windows)
                                .unwrap_or_default();
                            (stop, wins)
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .filter_map(|h| h.join().ok())
                    .collect()
            });
            let _ = tx.send(BgMessage::TripMatrixReady {
                req_id: tid,
                raw: results,
            });
            ctx_bg.request_repaint();
        });
    }

    fn import_geo_data(&mut self, data: geo_import::ImportedGeoData, src_label: &str) {
        let mut added_stops = 0usize;
        let first_stop = data.stops.first().cloned();
        for stop in data.stops {
            if self.trip_stops.len() >= 12 {
                break;
            }
            let dup = self.trip_stops.iter().any(|s| {
                (s.lat - stop.lat).abs() < 0.01 && (s.lon - stop.lon).abs() < 0.01
            });
            if !dup {
                self.trip_stops.push(stop);
                added_stops += 1;
            }
        }
        let mut added_tracks = 0usize;
        for (tname, pts) in data.tracks {
            if pts.len() >= 2 && !self.trails.iter().any(|t| t.name == tname) {
                let mut tr = geo_import::imported_track_to_photo_trail(tname, pts);
                if let Some(ref sc) = self.scene_arc {
                    compute_trail_visibilities(std::slice::from_mut(&mut tr), sc, self.lat, self.lon);
                }
                self.trails.insert(0, tr);
                added_tracks += 1;
            }
        }
        if added_stops > 0 {
            let _ = save_trip_stops(&self.trip_stops);
            self.start_trip_matrix_scan();
        }
        if added_tracks > 0 {
            self.show_trails = true;
            self.rebuild_shaded_trails(false);
        }
        if let Some(st) = first_stop {
            if approx_distance_km(self.lat, self.lon, st.lat, st.lon) > 15.0 {
                self.start_location_load(st.lat, st.lon, None, Some(st.name), Some(st.region));
            }
        }
        self.hud.trip_import_status = Some(format!(
            "Imported {} ({} stop{}, {} track{})",
            src_label,
            added_stops,
            if added_stops == 1 { "" } else { "s" },
            added_tracks,
            if added_tracks == 1 { "" } else { "s" },
        ));
    }

    fn start_astro_calendar(&mut self) {
        let Some(terrain) = self.terrain_arc.clone() else {
            return;
        };
        self.astro_req_seq += 1;
        let aid = self.astro_req_seq;
        self.astro_loading = true;
        let name = self.active_name.clone();
        let lat = self.lat;
        let lon = self.lon;
        let date_str = self.date_str.clone();
        let tx = self.bg_tx.clone();
        let ctx_bg = self.egui_ctx.clone();
        std::thread::spawn(move || {
            let rep = compute_astro_and_annual_calendar(&terrain, &name, lat, lon, &date_str);
            let _ = tx.send(BgMessage::AstroCalendarReady {
                req_id: aid,
                report: Box::new(rep),
            });
            ctx_bg.request_repaint();
        });
    }

    fn start_webcams_discovery(&mut self) {
        self.webcam_req_seq += 1;
        let wid = self.webcam_req_seq;
        self.webcams_loading = true;
        self.webcam_error = None;
        let api_url = self.api_base_url.clone();
        let lat = self.lat;
        let lon = self.lon;
        let tx = self.bg_tx.clone();
        let ctx_bg = self.egui_ctx.clone();
        std::thread::spawn(move || {
            let cams = api_url
                .as_deref()
                .and_then(|u| fetch_webcams_from_api(u, lat, lon).ok())
                .unwrap_or_else(|| find_nearest_webcams(lat, lon, 90.0, 6, &default_cache_dir()));
            let first = cams.first().cloned();
            let _ = tx.send(BgMessage::WebcamsListReady {
                req_id: wid,
                webcams: cams,
            });
            ctx_bg.request_repaint();
            if let Some(cam) = first {
                let res = fetch_live_webcam_frame(&cam).map_err(|e| e.to_string());
                let _ = tx.send(BgMessage::WebcamFrameReady {
                    req_id: wid,
                    frame: res,
                });
                ctx_bg.request_repaint();
            }
        });
    }

    fn start_webcam_frame_fetch(&mut self, idx: usize) {
        let Some(cam) = self.webcams.get(idx).cloned() else {
            return;
        };
        self.selected_webcam_idx = idx;
        self.webcam_req_seq += 1;
        let wid = self.webcam_req_seq;
        self.webcams_loading = true;
        self.webcam_error = None;
        let tx = self.bg_tx.clone();
        let ctx_bg = self.egui_ctx.clone();
        std::thread::spawn(move || {
            let res = fetch_live_webcam_frame(&cam).map_err(|e| e.to_string());
            let _ = tx.send(BgMessage::WebcamFrameReady {
                req_id: wid,
                frame: res,
            });
            ctx_bg.request_repaint();
        });
    }

    fn start_offline_pack_download(&mut self) {
        self.offline_pack_saving = true;
        self.offline_pack_status = Some("Packaging 25 km DEM + trails + forecast…".to_string());
        let tile_cache = Arc::clone(&self.tile_cache);
        let name = self.active_name.clone();
        let region = self.active_region.clone();
        let lat = self.lat;
        let lon = self.lon;
        let trails_snap = self.trails.clone();
        let weather_snap = self.weather_report.clone();
        let nearby_shots: Vec<SavedShot> = self
            .saved_shots
            .iter()
            .filter(|s| approx_distance_km(lat, lon, s.target_lat, s.target_lon) <= 35.0)
            .cloned()
            .collect();
        let tx = self.bg_tx.clone();
        let ctx_bg = self.egui_ctx.clone();
        std::thread::spawn(move || {
            let res = download_offline_region_pack(&tile_cache, &name, lat, lon, 25.0)
                .map(|mut manifest| {
                    let forecast_utc = weather_snap.as_ref().map(|_| Utc::now().to_rfc3339());
                    manifest.trail_count = trails_snap.len();
                    manifest.saved_shot_count = nearby_shots.len();
                    manifest.forecast_cached_utc = forecast_utc;
                    let bundle = OfflineTripBundle {
                        pack_id: manifest.id.clone(),
                        location_name: name.clone(),
                        region: region.clone(),
                        lat,
                        lon,
                        created_utc: Utc::now().to_rfc3339(),
                        trails: trails_snap,
                        weather_snapshot: weather_snap,
                        saved_shots: nearby_shots,
                    };
                    if let Ok(bundle_bytes) =
                        write_trip_bundle(&tile_cache.config.cache_dir, &bundle)
                    {
                        manifest.bytes_on_disk = manifest.bytes_on_disk.saturating_add(bundle_bytes);
                    }
                    let _ = update_offline_pack_manifest(&tile_cache.config.cache_dir, &manifest);
                    manifest
                })
                .map_err(|e| e.to_string());
            let _ = tx.send(BgMessage::OfflinePackSaved { result: res });
            ctx_bg.request_repaint();
        });
    }

    fn poll_background(&mut self, ctx: &egui::Context) -> bool {
        let mut msgs = Vec::new();
        while let Ok(m) = self.bg_rx.try_recv() {
            msgs.push(m);
        }
        let mut need_cloud_build = false;
        for msg in msgs {
            match msg {
                BgMessage::FastTileSceneReady { req_id, scene } if req_id == self.req_seq => {
                    self.center_elev_m = scene.center_elev_m;
                    self.tree_count = scene.trees.len();
                    self.camera.target.y = scene.center_elev_m - 120.0;
                    self.renderer
                        .upload_terrain_scene(&self.device, &self.queue, &scene);
                    self.render_gen = self.render_gen.wrapping_add(1);
                    self.scene_arc = Some(scene);
                    self.cached_cutoff_sig = None;
                    self.rebuild_city_landmarks();
                    self.rebuild_shaded_trails(true);
                    if let Some(shot) = self.pending_shot_to_apply.take() {
                        self.apply_saved_shot_on_current_scene(&shot);
                    }
                    self.terrain_loading = false;
                    self.load_tracker.mark_terrain_done(Instant::now());
                    if self.load_tracker.weather_done_s.is_some()
                        || self.load_tracker.dismissed_by_user
                    {
                        need_cloud_build = true;
                    }
                }
                BgMessage::TerrainReady {
                    req_id,
                    terrain,
                    scene,
                } if req_id == self.req_seq => {
                    // Only overwrite GPU scene if the user hasn't already panned far away via streaming!
                    let drifted = approx_distance_km(
                        self.lat,
                        self.lon,
                        scene.origin_lat,
                        scene.origin_lon,
                    );
                    if drifted < 2.5 {
                        self.center_elev_m = scene.center_elev_m;
                        self.tree_count = scene.trees.len();
                        self.renderer
                            .upload_terrain_scene(&self.device, &self.queue, &scene);
                        self.render_gen = self.render_gen.wrapping_add(1);
                        self.scene_arc = Some(scene);
                        self.cached_cutoff_sig = None;
                        self.rebuild_city_landmarks();
                        self.rebuild_shaded_trails(true);
                        if let Some(shot) = self.pending_shot_to_apply.take() {
                            self.apply_saved_shot_on_current_scene(&shot);
                        } else if self.composition_cone.is_some() {
                            self.refresh_composition_cone_mesh();
                        }
                    }
                    self.terrain_arc = Some(terrain);
                    self.terrain_loading = false;
                    self.load_tracker.mark_terrain_done(Instant::now());
                    if self.load_tracker.weather_done_s.is_some()
                        || self.load_tracker.dismissed_by_user
                    {
                        need_cloud_build = true;
                    }
                }
                BgMessage::StreamedPatchReady {
                    req_id,
                    new_lat,
                    new_lon,
                    new_span_m,
                    scene,
                } if req_id == self.stream_req_seq => {
                    let old_lat = self.lat;
                    let old_lon = self.lon;
                    let m_per_lon = meters_per_deg_lon(old_lat).max(100.0);
                    let delta_east = ((new_lon - old_lon) * m_per_lon) as f32;
                    let delta_north = ((new_lat - old_lat) * METERS_PER_DEG_LAT) as f32;

                    // Atomically rebase camera, grab anchor, active composition cone, and GPU terrain -> ZERO jump!
                    self.camera.shift_origin(delta_east, delta_north);
                    if let Some(ref mut anchor) = self.grab_anchor {
                        anchor.x -= delta_east;
                        anchor.z += delta_north;
                    }
                    if let Some(ref mut hit) = self.clicked_hit {
                        hit.east_m -= delta_east;
                        hit.north_m -= delta_north;
                    }
                    if let Some(ref mut cone) = self.composition_cone {
                        cone.origin_world.x -= delta_east;
                        cone.origin_world.z += delta_north;
                        cone.target_world.x -= delta_east;
                        cone.target_world.z += delta_north;
                    }
                    self.lat = new_lat;
                    self.lon = new_lon;
                    self.scene_span_m = new_span_m;
                    self.center_elev_m = scene.center_elev_m;
                    self.tree_count = scene.trees.len();
                    self.renderer
                        .upload_terrain_scene(&self.device, &self.queue, &scene);
                    self.render_gen = self.render_gen.wrapping_add(1);
                    self.scene_arc = Some(scene);
                    self.rebuild_city_landmarks();
                    self.rebuild_shaded_trails(true);
                    if self.composition_cone.is_some() {
                        self.refresh_composition_cone_mesh();
                    }
                    self.stream_in_flight = false;
                }
                BgMessage::BuildingsReady { req_id, buildings } if req_id == self.req_seq => {
                    self.osm_buildings = buildings;
                    self.rebuild_city_landmarks();
                }
                BgMessage::TrailsReady { req_id, trails } if req_id == self.req_seq => {
                    self.trails_loading = false;
                    self.load_tracker.mark_trails_done(Instant::now());
                    if !trails.is_empty() {
                        self.trails = trails;
                        self.rebuild_shaded_trails(true);
                    }
                }
                BgMessage::WeatherReady {
                    req_id,
                    report,
                    is_final,
                } if req_id == self.weather_req_seq => {
                    if let Some(ref lut) = report.corridor_lut {
                        self.renderer
                            .upload_corridor_lut(&self.device, &self.queue, lut);
                        self.render_gen = self.render_gen.wrapping_add(1);
                    }
                    let final_weather = is_final || report.tier >= 2;
                    if final_weather {
                        self.weather_loading = false;
                        self.load_tracker.mark_weather_done(Instant::now());
                        let now_utc = Utc::now();
                        let lead_hours =
                            chrono::NaiveDate::parse_from_str(&report.date_str, "%Y-%m-%d")
                                .ok()
                                .and_then(|d| d.and_hms_opt(report.local_hour.min(23) as u32, 0, 0))
                                .map(|ndt| {
                                    let valid_utc =
                                        chrono::TimeZone::from_utc_datetime(&Utc, &ndt)
                                            - chrono::Duration::seconds(
                                                report.utc_offset_seconds as i64,
                                            );
                                    (valid_utc - now_utc).num_minutes() as f32 / 60.0
                                })
                                .unwrap_or(0.0);
                        let raw_model_cloud_pct = if !report.consensus.cloud_total_pcts.is_empty() {
                            Some(
                                (report.consensus.cloud_total_pcts.iter().sum::<f64>()
                                    / report.consensus.cloud_total_pcts.len() as f64)
                                    as f32,
                            )
                        } else {
                            Some(report.surface.cloud_total_pct as f32)
                        };
                        let _ = append_verification_sample_with_lead(
                            &default_cache_dir(),
                            &self.active_name,
                            report.lat,
                            report.lon,
                            report.target_elev_m,
                            &report.date_str,
                            report.local_hour,
                            lead_hours,
                            raw_model_cloud_pct,
                            &report.surface,
                            &report.verdict,
                            report.metar.as_ref(),
                            now_utc,
                        );
                    }
                    if !self.user_scrubbed_time {
                        let (_, exact_golden_ss) =
                            self.golden_hours_cached(Some(report.utc_offset_seconds));
                        self.local_hour = exact_golden_ss;
                    }
                    self.weather_error = None;
                    if let Some(ref g) = report.goes_nowcast {
                        let d = g.radar_dim as usize;
                        if d > 0 && g.radar_rgba.len() == d * d * 4 {
                            let img = egui::ColorImage::from_rgba_unmultiplied([d, d], &g.radar_rgba);
                            self.goes_radar_texture = Some(ctx.load_texture(
                                "pp_goes_corridor_radar",
                                img,
                                egui::TextureOptions::LINEAR,
                            ));
                        }
                        if let Some((gdim, half_km, mask_rgba)) = g.gpu_cloud_mask_rgba8() {
                            self.renderer.upload_satellite_cloud_mask(
                                &self.device,
                                &self.queue,
                                gdim,
                                half_km,
                                &mask_rgba,
                            );
                        } else {
                            self.renderer.clear_satellite_cloud_mask();
                        }
                    } else {
                        self.goes_radar_texture = None;
                        self.renderer.clear_satellite_cloud_mask();
                    }
                    self.weather_report = Some(*report);
                    self.last_slab_sig = None;
                    self.render_gen = self.render_gen.wrapping_add(1);
                    if !self.trails.is_empty() {
                        self.rebuild_shaded_trails(false);
                    }
                    self.refresh_hidden_gems();
                    if self.clicked_hit.is_some() {
                        self.refresh_spot_inspection(None);
                    }
                    if final_weather && self.scene_arc.is_some() {
                        if self.show_volumetric_clouds {
                            self.load_tracker.clouds_done_s = None;
                        }
                        need_cloud_build = true;
                    }
                }
                BgMessage::WeatherError {
                    req_id,
                    message,
                    is_final,
                } if req_id == self.weather_req_seq => {
                    if is_final {
                        self.weather_loading = false;
                        self.load_tracker.mark_weather_done(Instant::now());
                        if self.scene_arc.is_some() {
                            need_cloud_build = true;
                        }
                    }
                    if self.weather_report.is_none() {
                        self.weather_error = Some(message);
                    }
                }
                BgMessage::CloudVolumeReady {
                    req_id,
                    solver,
                    rgba,
                    domain_xy_m,
                    z_base_m,
                    z_top_m,
                    telemetry,
                } if req_id == self.cloud_req_seq => {
                    self.renderer.upload_cloud_volume(
                        &self.device,
                        &self.queue,
                        &rgba,
                        GRID_NX as u32,
                        GRID_NY as u32,
                        GRID_NZ as u32,
                        domain_xy_m,
                        z_base_m,
                        z_top_m,
                    );
                    self.render_gen = self.render_gen.wrapping_add(1);
                    self.cloud_solver = Some(solver);
                    self.cloud_telemetry = Some(telemetry);
                    self.clouds_loading = false;
                    if self.load_tracker.weather_done_s.is_some()
                        || self.load_tracker.dismissed_by_user
                    {
                        self.load_tracker.mark_clouds_done(Instant::now());
                    }
                    self.cloud_step_in_flight = false;
                }
                BgMessage::CloudStepReady {
                    req_id,
                    rgba,
                    domain_xy_m,
                    z_base_m,
                    z_top_m,
                    telemetry,
                } if req_id == self.cloud_req_seq => {
                    self.renderer.upload_cloud_volume(
                        &self.device,
                        &self.queue,
                        &rgba,
                        GRID_NX as u32,
                        GRID_NY as u32,
                        GRID_NZ as u32,
                        domain_xy_m,
                        z_base_m,
                        z_top_m,
                    );
                    self.render_gen = self.render_gen.wrapping_add(1);
                    self.cloud_telemetry = Some(telemetry);
                    self.cloud_step_in_flight = false;
                }
                BgMessage::SightlineReady { req_id, report }
                    if req_id == self.sightline_req_seq =>
                {
                    self.sightline_loading = false;
                    if let Some(r) = report {
                        self.sightline_report = Some(*r);
                    }
                }
                BgMessage::CanopyHorizonReady { req_id, report }
                    if req_id == self.canopy_req_seq =>
                {
                    self.canopy_loading = false;
                    self.canopy_horizon = Some(*report);
                }
                BgMessage::PlaceSearchReady { req_id, results } if req_id == self.place_req_seq => {
                    self.place_loading = false;
                    match results {
                        Ok(list) => {
                            if list.is_empty() {
                                self.place_error = Some("No matching places found.".to_string());
                            } else {
                                self.place_error = None;
                            }
                            self.place_results = list;
                        }
                        Err(e) => {
                            self.place_error = Some(e);
                        }
                    }
                }
                BgMessage::HuntReady { req_id, report } if req_id == self.hunt_req_seq => {
                    self.hunt_loading = false;
                    match report {
                        Ok(rep) => {
                            self.hunt_error = None;
                            self.hunt_report = Some(rep);
                        }
                        Err(e) => {
                            self.hunt_error = Some(e);
                        }
                    }
                }
                BgMessage::TripMatrixReady { req_id, raw } if req_id == self.trip_req_seq => {
                    self.trip_scanning = false;
                    self.last_trip_watch_scan = Some(Instant::now());
                    self.trip_raw_windows = raw;
                    self.rebuild_trip_matrix_view();
                    if self.hud.trip_watch_enabled {
                        if let Some(ref mat) = self.trip_matrix {
                            let today_s = Local::now().format("%Y-%m-%d").to_string();
                            let fired = geo_import::dispatch_trip_watch_alerts(mat, &today_s);
                            if !fired.is_empty() {
                                self.hud.trip_watch_status = Some(format!(
                                    "Light Watch Alert ({} new in 48h): {}",
                                    fired.len(),
                                    fired[0]
                                ));
                            }
                        }
                    }
                }
                BgMessage::AstroCalendarReady { req_id, report }
                    if req_id == self.astro_req_seq =>
                {
                    self.astro_loading = false;
                    self.astro_report = Some(*report);
                }
                BgMessage::WebcamsListReady { req_id, webcams }
                    if req_id == self.webcam_req_seq =>
                {
                    self.selected_webcam_idx = 0;
                    if webcams.is_empty() {
                        self.webcams_loading = false;
                    }
                    self.webcams = webcams;
                }
                BgMessage::WebcamFrameReady { req_id, frame } if req_id == self.webcam_req_seq => {
                    self.webcams_loading = false;
                    match frame {
                        Ok(f) => {
                            let img = egui::ColorImage::from_rgba_unmultiplied(
                                [f.width as usize, f.height as usize],
                                &f.rgba,
                            );
                            let handle = ctx.load_texture(
                                "pp_live_webcam",
                                img,
                                egui::TextureOptions::LINEAR,
                            );
                            self.webcam_texture = Some(handle);
                            self.webcam_frame = Some(f);
                            self.webcam_error = None;
                        }
                        Err(e) => {
                            self.webcam_error = Some(e);
                        }
                    }
                }
                BgMessage::OfflinePackSaved { result } => {
                    self.offline_pack_saving = false;
                    match result {
                        Ok(m) => {
                            let mb = m.bytes_on_disk as f64 / (1024.0 * 1024.0);
                            self.offline_pack_status = Some(format!(
                                "Saved {} tiles · {} trails · {} shots ({:.1} MB)",
                                m.tile_count, m.trail_count, m.saved_shot_count, mb
                            ));
                            self.offline_packs =
                                list_offline_region_packs(&self.tile_cache.config.cache_dir);
                        }
                        Err(e) => {
                            self.offline_pack_status = Some(format!("Pack err: {}", e));
                        }
                    }
                }
                _ => {}
            }
        }
        need_cloud_build
    }
}

impl eframe::App for PhotoPlannerApp {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();

        // Detect active user interaction (clicks, drags, scrolls, zooms, key presses) so ambient
        // animations (like falling rain/snow) pause cleanly after 8s of inactivity -> 0% idle CPU/GPU.
        let user_interacted = ctx.input(|i| {
            i.pointer.any_pressed()
                || i.pointer.any_released()
                || i.pointer.any_down()
                || i.smooth_scroll_delta.length_sq() > 0.01
                || (i.zoom_delta() - 1.0).abs() > 0.001
                || !i.keys_down.is_empty()
                || i.events.iter().any(|e| {
                    matches!(
                        e,
                        egui::Event::Key { pressed: true, .. }
                            | egui::Event::Text(_)
                            | egui::Event::PointerButton { .. }
                            | egui::Event::MouseWheel { .. }
                            | egui::Event::Zoom(_)
                    )
                })
        });
        if user_interacted {
            self.last_interaction = Instant::now();
        }
        let window_focused = ctx.input(|i| i.viewport().focused).unwrap_or(true);

        // Smooth Golden-Window Shadow-Sweep Time-Lapse (0% idle CPU/GPU when paused!)
        if self.timelapse_playing {
            let now_t = Instant::now();
            let dt = (now_t - self.last_timelapse_tick)
                .as_secs_f32()
                .clamp(0.0, 0.25);
            self.last_timelapse_tick = now_t;
            let hrs_per_sec = match self.timelapse_speed_idx {
                1 => 0.60, // 2x (36 min/sec)
                2 => 1.20, // 4x (72 min/sec)
                _ => 0.30, // 1x (18 min/sec)
            };
            let (lo, hi) = self.timelapse_range;
            let span = (hi - lo).max(0.25);
            let mut next_h = self.local_hour + dt * hrs_per_sec;
            if next_h > hi || next_h < lo - 0.05 {
                next_h = lo + (next_h - lo).rem_euclid(span);
            }
            self.local_hour = next_h.clamp(0.0, 23.95);
            self.user_scrubbed_time = true;
            self.last_interaction = now_t;
            if (self.local_hour - self.last_trail_recolor_hour).abs() >= 0.12 && !self.trails.is_empty() {
                self.last_trail_recolor_hour = self.local_hour;
                self.rebuild_shaded_trails(false);
            }
            ctx.request_repaint_after(std::time::Duration::from_millis(33));
        }

        let need_cloud_build = self.poll_background(&ctx);

        // Evaluate active visual state after poll_background so live weather/snowpack applies immediately,
        // then sync the curved-Earth 1..100 km tropospheric slab & 3D fluid cloud volume!
        let utc_off = self.weather_report.as_ref().map(|r| r.utc_offset_seconds);
        let (sun_az, sun_el) =
            compute_sun(self.lat, self.lon, &self.date_str, self.local_hour, utc_off);
        let scrubbed_verdict = self
            .weather_report
            .as_ref()
            .map(|r| {
                r.verdict_for_hour_with_sat(
                    self.local_hour.round() as usize,
                    self.use_satellite_nowcast,
                )
                .1
            });
        let active_goes_nowcast = self
            .weather_report
            .as_ref()
            .and_then(|r| r.goes_for_hour(self.local_hour.round() as usize));
        let base_visual = scrubbed_verdict
            .as_ref()
            .map(|v| v.visual_state_for_quantile(self.forecast_quantile))
            .unwrap_or_default();
        let active_visual = self
            .weather_override
            .visual_state_override(base_visual, self.center_elev_m);
        self.sync_tropospheric_atmosphere(active_visual, sun_az, sun_el);
        if need_cloud_build && self.show_volumetric_clouds {
            self.start_cloud_volume_build(active_visual, sun_az, sun_el, false);
        }

        // Seamless Floating-Origin US-Wide Tile Streaming trigger (infinite pan + adaptive zoom LOD!)
        if !self.terrain_loading
            && !self.stream_in_flight
            && self.scene_arc.is_some()
            && matches!(self.camera.mode, CameraMode::Orbit | CameraMode::Map2D)
        {
            let pan_offset_m = self.camera.target.x.hypot(self.camera.target.z);
            let target_span = desired_span_for_camera(self.camera.distance_m);
            let pan_threshold = (self.scene_span_m as f32 * 0.24).max(4_500.0);
            let span_changed = (target_span - self.scene_span_m).abs() > 14_000.0;

            if pan_offset_m > pan_threshold || span_changed {
                let focus_lat = (self.lat + (-self.camera.target.z as f64) / METERS_PER_DEG_LAT)
                    .clamp(-80.0, 80.0);
                let focus_lon = (self.lon
                    + (self.camera.target.x as f64) / meters_per_deg_lon(self.lat).max(100.0))
                    .clamp(-179.9, 179.9);
                self.start_floating_origin_stream(focus_lat, focus_lon, target_span);
            }
        }

        // Live 3D Fluid Wind Advection stepping (~1.5 Hz on worker thread when toggled on & focused)
        if window_focused
            && self.show_volumetric_clouds
            && self.live_wind_evolution
            && self.cloud_solver.is_some()
            && !self.cloud_step_in_flight
            && self.last_cloud_step.elapsed().as_millis() >= 650
        {
            self.start_cloud_wind_step();
        }

        // Re-color 3D trail ribbons & update composition mini-3D sun shading smoothly as user scrubs solar time
        if (self.local_hour - self.last_trail_recolor_hour).abs() >= 0.12
            && (!self.trails.is_empty() || self.composition_cone.is_some())
        {
            self.last_trail_recolor_hour = self.local_hour;
            if !self.trails.is_empty() {
                self.rebuild_shaded_trails(false);
            }
            if let (Some(cone), Some(ref sc)) = (self.composition_cone, &self.scene_arc) {
                self.composition_telemetry = Some(cone.compute_telemetry(sc, sun_az, sun_el));
                self.composition_mini_3d = Some(build_composition_mini_3d(&cone, sc, sun_az, sun_el));
            }
        }

        // Keyboard map navigation (WASD / Arrows pan, Q/E rotate, R resets view)
        if !ctx.egui_wants_keyboard_input() {
            let dt = ctx.input(|i| i.stable_dt.clamp(0.004, 0.05));
            let pan_px = 420.0 * dt;
            let rot_px = 260.0 * dt;
            let (mut dx, mut dy, mut rot, mut reset, mut clear_cone) =
                (0.0f32, 0.0f32, 0.0f32, false, false);
            ctx.input(|i| {
                if i.key_down(egui::Key::W) || i.key_down(egui::Key::ArrowUp) {
                    dy += pan_px;
                }
                if i.key_down(egui::Key::S) || i.key_down(egui::Key::ArrowDown) {
                    dy -= pan_px;
                }
                if i.key_down(egui::Key::A) || i.key_down(egui::Key::ArrowLeft) {
                    dx += pan_px;
                }
                if i.key_down(egui::Key::D) || i.key_down(egui::Key::ArrowRight) {
                    dx -= pan_px;
                }
                if i.key_down(egui::Key::Q) {
                    rot -= rot_px;
                }
                if i.key_down(egui::Key::E) {
                    rot += rot_px;
                }
                if i.key_pressed(egui::Key::R) {
                    reset = true;
                }
                if i.key_pressed(egui::Key::Escape) && self.composition_cone.is_some() {
                    clear_cone = true;
                }
            });
            if clear_cone {
                self.clear_composition_cone(true);
                ctx.request_repaint();
            }
            if dx != 0.0 || dy != 0.0 {
                self.camera.pan_drag(dx, dy);
                ctx.request_repaint();
            }
            if rot != 0.0 {
                self.camera.orbit_drag(rot, 0.0);
                ctx.request_repaint();
            }
            if reset {
                let p = find_preset(&self.active_slug);
                self.camera = p.default_camera(self.center_elev_m);
                self.grab_anchor = None;
                ctx.request_repaint();
            }
        }

        // Clamp camera safely above terrain surface
        if let Some(ref sc) = self.scene_arc {
            let eye = self.camera.eye_position();
            let g_elev = sc.sample_elev_m(eye.x as f64, (-eye.z) as f64);
            self.camera.clamp_above_terrain(g_elev);
        }

        // Gate ambient precipitation shader clock so idle or unfocused windows stay completely still
        let has_precip = self.show_precip
            && (active_visual.rain_intensity > 0.03 || active_visual.snow_intensity > 0.03);
        let precip_anim_active = has_precip
            && window_focused
            && self.last_interaction.elapsed() < std::time::Duration::from_secs(8);
        if precip_anim_active {
            // Quantize to 20 Hz (50ms) so rain/snow stays fluid without burning 60-120 FPS GPU!
            self.frozen_anim_time_sec =
                (self.start_instant.elapsed().as_secs_f32() * 20.0).floor() / 20.0;
        } else if self.live_wind_evolution && window_focused && self.show_volumetric_clouds {
            self.frozen_anim_time_sec =
                (self.start_instant.elapsed().as_secs_f32() * 2.0).floor() / 2.0;
        }

        // Full-bleed edge-to-edge 3D wgpu viewport
        let mut viewport_target_size = (256u32, 256u32);
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(egui::Color32::from_rgb(6, 10, 19)))
            .show(ui, |ui| {
                let avail = ui.available_size();
                let ppp = ctx.pixels_per_point();
                let target_w = ((avail.x * ppp).round() as u32).clamp(256, 3840);
                let target_h = ((avail.y * ppp).round() as u32).clamp(256, 2160);
                viewport_target_size = (target_w, target_h);

                if self.renderer.resize(&self.device, target_w, target_h) {
                    self.render_gen = self.render_gen.wrapping_add(1);
                    if let (Some(rs), Some(tid)) = (frame.wgpu_render_state(), self.tex_id) {
                        let mut egui_r = rs.renderer.write();
                        egui_r.update_egui_texture_from_wgpu_texture(
                            &self.device,
                            &self.renderer.color_view,
                            wgpu::FilterMode::Linear,
                            tid,
                        );
                    }
                }

                let visible_comp_cone = if self.camera.mode == CameraMode::Viewfinder {
                    None
                } else {
                    self.composition_cone
                };
                let (sky_fire_rgb, alpenglow_fire_boost) = self
                    .weather_report
                    .as_ref()
                    .and_then(|r| r.sky_dome_fire.as_ref())
                    .filter(|_| self.weather_override == WeatherOverride::Live)
                    .map(|sdf| {
                        let use_alp = sun_el < 1.5;
                        let best_sec = sdf.sectors.iter().max_by(|a, b| {
                            let sa = if use_alp {
                                a.alpenglow_fire_score
                            } else {
                                a.primary_fire_score
                            };
                            let sb = if use_alp {
                                b.alpenglow_fire_score
                            } else {
                                b.primary_fire_score
                            };
                            sa.total_cmp(&sb)
                        });
                        let rgb = best_sec
                            .map(|s| {
                                if use_alp {
                                    s.alpenglow_rgb
                                } else {
                                    s.primary_rgb
                                }
                            })
                            .unwrap_or([1.0, 0.44, 0.20]);
                        let sc = if use_alp {
                            sdf.alpenglow_best_score
                        } else {
                            sdf.best_fire_score
                        };
                        let boost = ((sc as f32 - 35.0) / 55.0).clamp(0.0, 1.0);
                        (
                            [
                                (0.65 + rgb[0] * 0.45).clamp(0.3, 1.2),
                                (0.18 + rgb[1] * 0.55).clamp(0.15, 0.95),
                                (0.12 + rgb[2] * 0.45).clamp(0.10, 0.75),
                            ],
                            boost.max(active_visual.sky_fire_intensity * 0.65),
                        )
                    })
                    .unwrap_or(([1.0, 0.44, 0.20], active_visual.sky_fire_intensity * 0.72));
                // Orbit upward-tilt ground-clearance guard: allow tilting smoothly UP into the night sky
                // (`pitch_deg < 6°`) without the camera eye ever clipping underground or into foreground ridges!
                if let Some(ref sc) = self.scene_arc {
                    clamp_orbit_above_terrain(&mut self.camera, sc);
                }
                let (
                    moon_dir_world,
                    moon_illum_frac,
                    gal_center_world,
                    gal_east_world,
                    gal_north_world,
                ) = compute_astro_frame(
                    self.lat,
                    self.lon,
                    &self.date_str,
                    self.local_hour,
                    utc_off,
                );
                self.camera.sensor_format = self.hud.sensor_format;
                let in_vf = self.camera.mode == CameraMode::Viewfinder;
                let (sat_advect_east_m, sat_advect_north_m) =
                    self.active_sat_advect_m(self.local_hour);
                let (dominant_archetype_idx, archetype_confidence) =
                    self.active_spectral_grade(scrubbed_verdict.as_ref());
                let (show_dof_band, dof_near_m, dof_far_m, dof_focus_m) = self.active_dof_params();
                let params = FrameParams {
                    sun_azimuth_deg: sun_az,
                    sun_elevation_deg: sun_el,
                    time_sec: self.frozen_anim_time_sec,
                    surface_style: if in_vf {
                        self.viewfinder_surface_style
                    } else {
                        self.surface_style
                    },
                    shadow_depth: self.shadow_depth,
                    show_trees: if in_vf {
                        self.viewfinder_show_trees
                    } else {
                        self.show_trees
                    },
                    show_landmarks: self.show_landmarks,
                    show_precip: self.show_precip,
                    show_trails: self.show_trails,
                    show_light_rays: self.show_light_rays,
                    light_ray_opacity: self.light_ray_opacity,
                    show_volumetric_clouds: self.show_volumetric_clouds,
                    composition_cone: visible_comp_cone,
                    sky_fire_rgb,
                    alpenglow_fire_boost,
                    moon_dir_world,
                    moon_illum_frac,
                    gal_center_world,
                    gal_east_world,
                    gal_north_world,
                    show_satellite_overlay: self.show_satellite_overlay,
                    sat_advect_east_m,
                    sat_advect_north_m,
                    dominant_archetype_idx,
                    archetype_confidence,
                    show_dof_band,
                    dof_near_m,
                    dof_far_m,
                    dof_focus_m,
                    weather: active_visual,
                };
                let now_r = Instant::now();
                if !self.show_volumetric_clouds {
                    self.load_tracker.mark_clouds_done(now_r);
                }
                // Wait for ALL data (DEM + trails + final Tier-2 weather/snowpack + light cutoff + 3D clouds)
                // before rendering the 3D scene so snow & clouds are present on frame #1 with zero pop-in!
                let ready_to_render_scene =
                    self.load_tracker.is_pre_render_ready(now_r) || self.load_tracker.dismissed_by_user;
                // Skip full 3D wgpu pass (terrain + 31k trees + 50k trail verts + volumetric cloud raymarch)
                // whenever nothing affecting the 3D scene changed (e.g. HUD hovers, tooltips, idle, spinners)!
                let fp = self.compute_frame_fingerprint(target_w, target_h, &params);
                if ready_to_render_scene && self.last_render_fingerprint != Some(fp) {
                    self.renderer
                        .render_frame(&self.device, &self.queue, &self.camera, &params);
                    self.last_render_fingerprint = Some(fp);
                }
                if ready_to_render_scene && self.last_render_fingerprint == Some(fp) {
                    self.load_tracker.mark_render_done(now_r);
                }

                // Zero-copy 420x280 (3:2 DSLR) Live Camera POV Picture-in-Picture pass:
                // uses clean viewfinder surface & hides fake procedural 3D trees by default!
                if let Some(cone) = self.composition_cone {
                    if self.hud.spot_viz_mode == SpotVizMode::CameraPov {
                        let mut pov_cam = if let Some(ref sc) = self.scene_arc {
                            pov_camera_for_composition_cone(&cone, sc)
                        } else {
                            SceneCamera::viewfinder_from_points(
                                cone.origin_world,
                                cone.target_world,
                                cone.focal_mm,
                            )
                        };
                        pov_cam.sensor_format = self.hud.sensor_format;
                        pov_cam.look_az_deg =
                            (pov_cam.look_az_deg + self.hud.pov_yaw_offset_deg).rem_euclid(360.0);
                        pov_cam.look_pitch_deg =
                            (pov_cam.look_pitch_deg + self.hud.pov_sky_tilt_deg).clamp(-75.0, 85.0);
                        let mut pip_params = params.clone();
                        pip_params.surface_style = self.viewfinder_surface_style;
                        pip_params.show_trees = self.viewfinder_show_trees;
                        pip_params.composition_cone = None;
                        pip_params.show_trails = false;
                        pip_params.show_light_rays = false;
                        let pip_fp = compute_scene_fingerprint(
                            self.render_gen,
                            PIP_WIDTH,
                            PIP_HEIGHT,
                            &pov_cam,
                            &pip_params,
                        );
                        if self.last_pip_fingerprint != Some(pip_fp) {
                            self.renderer.render_pip_pov(
                                &self.device,
                                &self.queue,
                                &pov_cam,
                                &pip_params,
                            );
                            self.last_pip_fingerprint = Some(pip_fp);
                        }
                    }
                }

                if let Some(tid) = self.tex_id {
                    let resp = ui.add(
                        egui::Image::new(egui::load::SizedTexture::new(tid, avail))
                            .sense(egui::Sense::click_and_drag()),
                    );
                    let rect = resp.rect;
                    let aspect = rect.width() / rect.height().max(1.0);
                    let mods = ctx.input(|i| i.modifiers);
                    let orbit_mod = mods.shift || mods.alt || mods.ctrl || mods.command;
                    let is_map_or_orbit =
                        matches!(self.camera.mode, CameraMode::Orbit | CameraMode::Map2D);

                    if resp.dragged_by(egui::PointerButton::Primary) {
                        ctx.set_cursor_icon(if orbit_mod || !is_map_or_orbit {
                            egui::CursorIcon::Move
                        } else {
                            egui::CursorIcon::Grabbing
                        });
                    } else if resp.hovered() && is_map_or_orbit {
                        ctx.set_cursor_icon(egui::CursorIcon::Grab);
                    }

                    // Primary click: place Tripod Origin on trail/terrain (or set Target if Target mode toggled)
                    if resp.clicked() {
                        if let (Some(pos), Some(sc)) =
                            (resp.interact_pointer_pos(), self.scene_arc.clone())
                        {
                            let uv_x =
                                ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0);
                            let uv_y =
                                ((pos.y - rect.top()) / rect.height().max(1.0)).clamp(0.0, 1.0);
                            let (orig, dir) = self.camera.screen_ray(uv_x, uv_y, aspect);
                            if let Some(mut hit) = sc.raycast_world(orig, dir) {
                                match self.hud.click_mode {
                                    ClickInspectMode::Tripod => {
                                        let snap_r =
                                            (self.camera.distance_m as f64 * 0.045).clamp(75.0, 320.0);
                                        let trail_snap = if self.show_trails {
                                            snap_click_to_nearest_trail(
                                                &self.trails,
                                                hit.lat,
                                                hit.lon,
                                                snap_r,
                                                &sc,
                                            )
                                        } else {
                                            None
                                        };
                                        if let Some(ref sn) = trail_snap {
                                            let m_per_lon =
                                                meters_per_deg_lon(sc.origin_lat).max(100.0);
                                            hit.lat = sn.lat;
                                            hit.lon = sn.lon;
                                            hit.elev_m = sn.elev_m;
                                            hit.east_m = ((sn.lon - sc.origin_lon) * m_per_lon) as f32;
                                            hit.north_m =
                                                ((sn.lat - sc.origin_lat) * METERS_PER_DEG_LAT) as f32;
                                        }
                                        // 1-finger click on a new map point cleanly exits & resets any active 2-point light cones!
                                        if self.composition_cone.is_some() {
                                            self.clear_composition_cone(true);
                                        }
                                        self.clicked_hit = Some(hit);
                                        self.refresh_spot_inspection(trail_snap);
                                        self.start_sightline_analysis(hit.lat, hit.lon);
                                    }
                                    ClickInspectMode::Target => {
                                        let lbl = format!("{:.0} ft Aim", hit.elev_m * 3.28084);
                                        self.custom_target = Some((hit.lat, hit.lon, lbl));
                                        self.hud.click_mode = ClickInspectMode::Tripod;
                                        self.rebuild_shaded_trails(true);
                                        if let Some(prev) = self.clicked_hit {
                                            self.set_composition_from_hits(prev, hit);
                                            self.refresh_spot_inspection(None);
                                            self.start_sightline_analysis(prev.lat, prev.lon);
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // 2-Finger Click / Right-Click anywhere on terrain -> open-ended Composition Aim Point!
                    // Casts 3D terrain-clipped nested focal-length light cones (20–400mm) + visible ground footprint!
                    if resp.secondary_clicked() {
                        if let (Some(pos), Some(sc)) =
                            (resp.interact_pointer_pos(), self.scene_arc.clone())
                        {
                            let uv_x =
                                ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0);
                            let uv_y =
                                ((pos.y - rect.top()) / rect.height().max(1.0)).clamp(0.0, 1.0);
                            let (orig, dir) = self.camera.screen_ray(uv_x, uv_y, aspect);
                            if let Some(aim_hit) = sc.raycast_world(orig, dir) {
                                let lbl = format!("{:.0} ft Aim", aim_hit.elev_m * 3.28084);
                                self.custom_target = Some((aim_hit.lat, aim_hit.lon, lbl));
                                if let Some(tripod) = self.clicked_hit {
                                    self.set_composition_from_hits(tripod, aim_hit);
                                    self.refresh_spot_inspection(None);
                                    self.start_sightline_analysis(tripod.lat, tripod.lon);
                                } else {
                                    // If user right-clicked before dropping a tripod, anchor tripod to the
                                    // camera's current ground-projected vantage or wait cleanly for their left-click
                                    let eye = self.camera.eye_position();
                                    let ez = sc.sample_elev_m(eye.x as f64, -eye.z as f64);
                                    let m_per_lon = meters_per_deg_lon(sc.origin_lat).max(100.0);
                                    let auto_tripod = TerrainHit {
                                        east_m: eye.x,
                                        elev_m: ez,
                                        north_m: -eye.z,
                                        lat: sc.origin_lat + (-eye.z as f64) / METERS_PER_DEG_LAT,
                                        lon: sc.origin_lon + (eye.x as f64) / m_per_lon,
                                        slope_deg: 0.0,
                                    };
                                    self.clicked_hit = Some(auto_tripod);
                                    self.set_composition_from_hits(auto_tripod, aim_hit);
                                }
                            }
                        }
                    }

                    // Project Top-3 3D Light-Matched Vantage Pins (#1, #2, #3) & clicked spot sightline onto 3D viewport!
                    let mut clicked_vantage_pin: Option<HiddenGemRecommendation> = None;
                    if let Some(ref sc) = self.scene_arc {
                        let vp = self.camera.view_proj(aspect);
                        let project_latlon = |la: f64, lo: f64, lift_m: f32| -> Option<egui::Pos2> {
                            let m_per_lon = meters_per_deg_lon(sc.origin_lat).max(100.0);
                            let e = ((lo - sc.origin_lon) * m_per_lon) as f32;
                            let n = ((la - sc.origin_lat) * METERS_PER_DEG_LAT) as f32;
                            let y = sc.sample_elev_m(e as f64, n as f64) + lift_m;
                            let clip = vp * glam::Vec4::new(e, y, -n, 1.0);
                            if clip.w <= 0.1 {
                                return None;
                            }
                            let ndc = clip.truncate() / clip.w;
                            if ndc.x.abs() > 1.2 || ndc.y.abs() > 1.2 {
                                return None;
                            }
                            Some(egui::Pos2::new(
                                rect.left() + (ndc.x * 0.5 + 0.5) * rect.width(),
                                rect.top() + (0.5 - ndc.y * 0.5) * rect.height(),
                            ))
                        };
                        let painter = ui.painter_at(rect);

                        // Interactive archetype-colored #1 / #2 / #3 3D Vantage Pins (works even with 0 trails!)
                        if is_map_or_orbit && !self.hidden_gems.is_empty() {
                            for gem in self.hidden_gems.iter().take(3) {
                                if let Some(p_gem) = project_latlon(gem.lat, gem.lon, 32.0) {
                                    let [ar, ag, ab] = gem.matched_archetype.rgb_accent();
                                    let accent = egui::Color32::from_rgb(ar, ag, ab);
                                    let tag = if gem
                                        .fog_clearance_note
                                        .as_deref()
                                        .is_some_and(|n| n.contains("Above"))
                                    {
                                        " · Above Fog".to_string()
                                    } else if gem.vantage_source == "3D Ridge" {
                                        " · 3D Ridge".to_string()
                                    } else if gem.raking_light_pct >= 50 {
                                        format!(" · {}% Rake", gem.raking_light_pct)
                                    } else {
                                        String::new()
                                    };
                                    let lbl = format!(
                                        "#{} {}{} ({})",
                                        gem.rank, gem.trail_name, tag, gem.overall_score
                                    );
                                    let galley = painter.layout_no_wrap(
                                        lbl,
                                        egui::FontId::proportional(10.0),
                                        egui::Color32::from_rgb(248, 250, 252),
                                    );
                                    let bpos = egui::Pos2::new(p_gem.x + 14.0, p_gem.y - 7.5);
                                    let brect = egui::Rect::from_min_size(
                                        egui::Pos2::new(bpos.x - 4.5, bpos.y - 2.0),
                                        egui::Vec2::new(galley.size().x + 9.0, galley.size().y + 4.0),
                                    );
                                    let pin_rect = egui::Rect::from_center_size(
                                        p_gem,
                                        egui::Vec2::splat(24.0),
                                    )
                                    .union(brect);
                                    let pin_resp = ui
                                        .interact(
                                            pin_rect,
                                            ui.scope_id().with(("vantage_pin_3d", gem.rank)),
                                            egui::Sense::click(),
                                        )
                                        .on_hover_cursor(egui::CursorIcon::PointingHand)
                                        .on_hover_text(format!(
                                            "Click to Stand Here ({}, {})\n{}",
                                            gem.matched_archetype.label(),
                                            gem.recommended_focal_mm,
                                            gem.light_match_reason
                                        ));
                                    let hovered = pin_resp.hovered();
                                    if pin_resp.clicked() {
                                        clicked_vantage_pin = Some(gem.clone());
                                    }

                                    // Subtle vertical stem down to terrain anchor
                                    if let Some(p_ground) = project_latlon(gem.lat, gem.lon, 2.0) {
                                        painter.line_segment(
                                            [p_ground, p_gem],
                                            egui::Stroke::new(
                                                if hovered { 1.8 } else { 1.2 },
                                                egui::Color32::from_rgba_unmultiplied(ar, ag, ab, 170),
                                            ),
                                        );
                                    }
                                    let badge_bg = if hovered {
                                        egui::Color32::from_rgba_unmultiplied(ar, ag, ab, 230)
                                    } else {
                                        egui::Color32::from_rgba_unmultiplied(15, 23, 42, 230)
                                    };
                                    let num_col = if hovered {
                                        egui::Color32::from_rgb(15, 23, 42)
                                    } else {
                                        accent
                                    };
                                    painter.circle_filled(
                                        p_gem,
                                        if hovered { 14.5 } else { 13.0 },
                                        egui::Color32::from_rgba_unmultiplied(
                                            ar,
                                            ag,
                                            ab,
                                            if hovered { 85 } else { 38 },
                                        ),
                                    );
                                    painter.circle_filled(p_gem, 10.5, badge_bg);
                                    painter.circle_stroke(
                                        p_gem,
                                        10.5,
                                        egui::Stroke::new(if hovered { 2.0 } else { 1.6 }, accent),
                                    );
                                    painter.text(
                                        p_gem,
                                        egui::Align2::CENTER_CENTER,
                                        format!("{}", gem.rank),
                                        egui::FontId::proportional(10.5),
                                        num_col,
                                    );
                                    painter.rect(
                                        brect,
                                        egui::CornerRadius::same(5),
                                        egui::Color32::from_rgba_unmultiplied(
                                            11,
                                            17,
                                            29,
                                            if hovered { 235 } else { 205 },
                                        ),
                                        egui::Stroke::new(
                                            if hovered { 1.25 } else { 0.85 },
                                            egui::Color32::from_rgba_unmultiplied(
                                                ar,
                                                ag,
                                                ab,
                                                if hovered { 230 } else { 155 },
                                            ),
                                        ),
                                        egui::StrokeKind::Inside,
                                    );
                                    painter.galley(bpos, galley, egui::Color32::WHITE);
                                }
                            }
                        }

                        if let Some(ref spot) = self.spot_inspection {
                            let (t_lat, t_lon, _) = self.active_target_coords();
                            let col = if spot.is_visible {
                                egui::Color32::from_rgb(52, 211, 153)
                            } else {
                                egui::Color32::from_rgb(248, 113, 113)
                            };
                            if let Some(p_spot) = project_latlon(spot.lat, spot.lon, 22.0) {
                                if let Some(p_tgt) = project_latlon(t_lat, t_lon, 25.0) {
                                    painter.line_segment(
                                        [p_spot, p_tgt],
                                        egui::Stroke::new(
                                            1.6,
                                            egui::Color32::from_rgba_unmultiplied(
                                                col.r(),
                                                col.g(),
                                                col.b(),
                                                175,
                                            ),
                                        ),
                                    );
                                    painter.circle_stroke(
                                        p_tgt,
                                        6.0,
                                        egui::Stroke::new(1.5, egui::Color32::from_rgb(253, 224, 71)),
                                    );
                                }
                                painter.circle_filled(p_spot, 5.5, col);
                                painter.circle_stroke(
                                    p_spot,
                                    9.5,
                                    egui::Stroke::new(1.8, egui::Color32::WHITE),
                                );
                                let tag = spot
                                    .trail_snap
                                    .as_ref()
                                    .map(|s| format!("{} (mi {:.1})", s.trail_name, s.distance_from_trailhead_mi))
                                    .unwrap_or_else(|| format!("{:.0} ft Spot", spot.elev_m * 3.28084));
                                let galley = painter.layout_no_wrap(
                                    tag,
                                    egui::FontId::proportional(11.0),
                                    egui::Color32::WHITE,
                                );
                                let box_pos = egui::Pos2::new(p_spot.x + 12.0, p_spot.y - 11.0);
                                let box_rect = egui::Rect::from_min_size(
                                    egui::Pos2::new(box_pos.x - 5.0, box_pos.y - 2.0),
                                    egui::Vec2::new(galley.size().x + 10.0, galley.size().y + 4.0),
                                );
                                painter.rect(
                                    box_rect,
                                    egui::CornerRadius::same(6),
                                    egui::Color32::from_rgba_unmultiplied(11, 17, 29, 215),
                                    egui::Stroke::new(1.0, col),
                                    egui::StrokeKind::Inside,
                                );
                                painter.galley(box_pos, galley, egui::Color32::WHITE);
                            }
                        }
                    }
                    if let Some(gem) = clicked_vantage_pin {
                        self.stand_at_hidden_gem(&gem);
                    }

                    // True 1-to-1 ground-locked grab-and-hold navigation (Orbit & 2D Map!)
                    if resp.drag_started_by(egui::PointerButton::Primary)
                        && !orbit_mod
                        && is_map_or_orbit
                    {
                        if let Some(pos) = resp.interact_pointer_pos() {
                            let uv_x =
                                ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0);
                            let uv_y =
                                ((pos.y - rect.top()) / rect.height().max(1.0)).clamp(0.0, 1.0);
                            let (orig, dir) = self.camera.screen_ray(uv_x, uv_y, aspect);
                            let anchor = self
                                .scene_arc
                                .as_ref()
                                .and_then(|sc| sc.raycast_world(orig, dir))
                                .map(|h| Vec3::new(h.east_m, h.elev_m, -h.north_m))
                                .or_else(|| {
                                    SceneCamera::intersect_horizontal_plane(
                                        orig,
                                        dir,
                                        self.camera.target.y,
                                    )
                                });
                            self.grab_anchor = anchor;
                        }
                    }

                    if resp.dragged_by(egui::PointerButton::Primary) {
                        let d = resp.drag_delta();
                        if orbit_mod || !is_map_or_orbit {
                            self.grab_anchor = None;
                            self.camera.orbit_drag(d.x, d.y);
                        } else {
                            let mut panned = false;
                            if let (Some(anchor), Some(pos)) =
                                (self.grab_anchor, resp.interact_pointer_pos())
                            {
                                let uv_x =
                                    ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0);
                                let uv_y =
                                    ((pos.y - rect.top()) / rect.height().max(1.0)).clamp(0.0, 1.0);
                                panned = self.camera.grab_pan_to_ray(anchor, uv_x, uv_y, aspect);
                            }
                            if !panned {
                                self.camera.pan_drag(d.x, d.y);
                            }
                        }
                    }

                    if resp.drag_stopped() {
                        self.grab_anchor = None;
                    }

                    if resp.dragged_by(egui::PointerButton::Secondary)
                        || resp.dragged_by(egui::PointerButton::Middle)
                    {
                        let d = resp.drag_delta();
                        self.camera.orbit_drag(d.x, d.y);
                    }

                    if resp.hovered() {
                        let (scroll, pinch) =
                            ctx.input(|i| (i.smooth_scroll_delta.y, i.zoom_delta()));
                        let zoom_delta = if (pinch - 1.0).abs() > 0.002 {
                            (pinch - 1.0) * 520.0
                        } else if scroll.abs() > 0.1 {
                            scroll
                        } else {
                            0.0
                        };
                        if zoom_delta.abs() > 0.05 {
                            if let Some(pos) = resp.hover_pos() {
                                let uv_x = ((pos.x - rect.left()) / rect.width().max(1.0))
                                    .clamp(0.0, 1.0);
                                let uv_y = ((pos.y - rect.top()) / rect.height().max(1.0))
                                    .clamp(0.0, 1.0);
                                let ground_anchor =
                                    if matches!(self.camera.mode, CameraMode::Orbit | CameraMode::Map2D)
                                    {
                                        let (orig, dir) = self.camera.screen_ray(uv_x, uv_y, aspect);
                                        self.scene_arc
                                            .as_ref()
                                            .and_then(|sc| sc.raycast_world(orig, dir))
                                            .map(|h| Vec3::new(h.east_m, h.elev_m, -h.north_m))
                                    } else {
                                        None
                                    };
                                self.camera.zoom_at_cursor(
                                    zoom_delta,
                                    uv_x,
                                    uv_y,
                                    aspect,
                                    ground_anchor,
                                );
                            } else {
                                self.camera.zoom(zoom_delta);
                            }
                        }
                    }
                }
            });

        // Unified Single-Panel Translucent Glass HUD
        let (sunrise_golden_h, sunset_golden_h) = self.golden_hours_cached(utc_off);
        self.ensure_day_sky_arcs_cached(utc_off);
        self.ensure_target_light_cutoff_cached(utc_off);
        let (sun_arc_slice, moon_arc_slice): (&[SkyArcPoint], &[SkyArcPoint]) = self
            .cached_sky_arcs
            .as_ref()
            .map(|c| (c.4.as_slice(), c.5.as_slice()))
            .unwrap_or((&[], &[]));
        let (moon_az, moon_el, moon_illum, moon_phase_name) =
            compute_moon(self.lat, self.lon, &self.date_str, self.local_hour, utc_off);
        let custom_tgt_name = self.custom_target.as_ref().map(|t| t.2.as_str());
        let drifted_km = approx_distance_km(
            self.lat,
            self.lon,
            self.weather_origin_lat,
            self.weather_origin_lon,
        ) as f32;
        let cached_tiles = self.tile_cache.ram_tile_counts();
        let api_label = self
            .api_base_url
            .as_deref()
            .unwrap_or("Direct Client (set PHOTOPLANNER_API_URL for Edge Server)");
        let prev_local_hour = self.local_hour;

        // Compute 5-minute Golden & Alpenglow peak curve (-45m..+45m around Sunrise or Sunset)
        let peak_curve_phase = if self.local_hour < 12.0 {
            LightPhase::Sunrise
        } else {
            LightPhase::Sunset
        };
        let peak_curve: Vec<PeakCurvePoint> = if let Some(v) = scrubbed_verdict
            .as_ref()
            .or_else(|| self.weather_report.as_ref().map(|r| &r.verdict))
        {
            let (official_h, true_terrain_h) = match peak_curve_phase {
                LightPhase::Sunrise => (
                    self.target_light_cutoff
                        .as_ref()
                        .and_then(|c| c.official_sunrise_h)
                        .unwrap_or(sunrise_golden_h),
                    self.target_light_cutoff
                        .as_ref()
                        .and_then(|c| c.true_first_light_h),
                ),
                LightPhase::Sunset => (
                    self.target_light_cutoff
                        .as_ref()
                        .and_then(|c| c.official_sunset_h)
                        .unwrap_or(sunset_golden_h),
                    self.target_light_cutoff
                        .as_ref()
                        .and_then(|c| c.true_cutoff_h),
                ),
            };
            let pf = &v.probabilistic;
            let curve_utc_off = self
                .weather_report
                .as_ref()
                .map(|r| r.utc_offset_seconds)
                .unwrap_or_else(|| ((self.lon / 15.0).round() as i32) * 3600);
            let mid_cloud_alt_m = (v.visual_state.cloud_base_m + 1800.0).clamp(3800.0, 6200.0);
            let high_cloud_alt_m = v.visual_state.cloud_top_m.max(9200.0).clamp(8000.0, 12_000.0);
            compute_five_minute_light_curve_with_optics(
                peak_curve_phase,
                official_h,
                true_terrain_h,
                v.why_score.horizon_gate_pct as f32,
                pf.cloud_low_p10_50_90[1],
                pf.cloud_mid_p10_50_90[1],
                pf.cloud_high_p10_50_90[1],
                pf.precip_mm_p10_50_90[1],
                v.visual_state.aod_550,
                self.center_elev_m,
                mid_cloud_alt_m,
                high_cloud_alt_m,
                Some((self.lat, self.lon, self.date_str.as_str(), curve_utc_off)),
            )
        } else {
            Vec::new()
        };

        let mut hc = HudContext {
            active_name: &self.active_name,
            active_region: &self.active_region,
            date_str: &self.date_str,
            lat: self.lat,
            lon: self.lon,
            local_hour: &mut self.local_hour,
            sunrise_golden_hour: sunrise_golden_h,
            sunset_golden_hour: sunset_golden_h,
            peak_curve_phase,
            peak_curve: &peak_curve,
            sun_az_deg: sun_az,
            sun_el_deg: sun_el,
            surface_style: &mut self.surface_style,
            viewfinder_surface_style: &mut self.viewfinder_surface_style,
            viewfinder_show_trees: &mut self.viewfinder_show_trees,
            weather_override: &mut self.weather_override,
            forecast_quantile: self.forecast_quantile,
            use_satellite_nowcast: self.use_satellite_nowcast,
            active_goes_nowcast: active_goes_nowcast.as_ref(),
            goes_radar_texture: self.goes_radar_texture.as_ref(),
            shadow_depth: &mut self.shadow_depth,
            show_trees: &mut self.show_trees,
            show_landmarks: &mut self.show_landmarks,
            osm_buildings_count: self.osm_buildings.len(),
            show_precip: &mut self.show_precip,
            show_trails: &mut self.show_trails,
            show_light_rays: &mut self.show_light_rays,
            show_sky_arc: &mut self.show_sky_arc,
            light_ray_opacity: &mut self.light_ray_opacity,
            show_volumetric_clouds: &mut self.show_volumetric_clouds,
            show_satellite_overlay: &mut self.show_satellite_overlay,
            live_wind_evolution: &mut self.live_wind_evolution,
            camera: &mut self.camera,
            weather: self.weather_report.as_ref(),
            weather_error: self.weather_error.as_deref(),
            scrubbed_verdict: scrubbed_verdict.as_ref(),
            active_visual,
            corridor_slab: self.active_corridor_slab.as_ref(),
            trails: &self.trails,
            hidden_gems: &self.hidden_gems,
            trails_loading: self.trails_loading,
            hiking_pace: self.hiking_pace,
            hike_distance_range: self.hike_distance_range,
            selected_trail_profile: self.selected_trail_profile.as_ref(),
            gpx_export_status: self.gpx_export_status.as_deref(),
            timelapse_playing: self.timelapse_playing,
            timelapse_speed_label: match self.timelapse_speed_idx {
                1 => "2×",
                2 => "4×",
                _ => "1×",
            },
            target_light_cutoff: self.target_light_cutoff.as_ref(),
            subject_light_script: self.subject_light_script.as_ref(),
            saved_shots: &self.saved_shots,
            loaded_offline_pack_note: self.loaded_offline_pack_note.as_deref(),
            clicked_hit: self.clicked_hit,
            composition_cone: self.composition_cone.as_ref(),
            composition_telemetry: self.composition_telemetry.as_ref(),
            composition_mini_3d: self.composition_mini_3d.as_ref(),
            pip_tex_id: self.pip_tex_id,
            sun_arc: sun_arc_slice,
            moon_arc: moon_arc_slice,
            moon_az_deg: moon_az,
            moon_el_deg: moon_el,
            moon_illum_frac: moon_illum,
            moon_phase_name: &moon_phase_name,
            composition_alignments: &self.composition_alignments,
            spot_inspection: self.spot_inspection.as_ref(),
            sightline_report: self.sightline_report.as_ref(),
            sightline_loading: self.sightline_loading,
            canopy_horizon: self.canopy_horizon.as_ref(),
            canopy_loading: self.canopy_loading,
            custom_target_name: custom_tgt_name,
            weather_loading: self.weather_loading,
            terrain_loading: self.terrain_loading,
            tree_count: self.tree_count,
            cloud_telemetry: self.cloud_telemetry.as_ref(),
            clouds_loading: self.clouds_loading,
            place_results: &self.place_results,
            place_loading: self.place_loading,
            place_error: self.place_error.as_deref(),
            hunt_report: self.hunt_report.as_ref(),
            hunt_loading: self.hunt_loading,
            hunt_error: self.hunt_error.as_deref(),
            astro_report: self.astro_report.as_ref(),
            astro_loading: self.astro_loading,
            webcams: &self.webcams,
            selected_webcam_idx: self.selected_webcam_idx,
            webcam_frame: self.webcam_frame.as_ref(),
            webcam_texture: self.webcam_texture.as_ref(),
            webcams_loading: self.webcams_loading,
            webcam_error: self.webcam_error.as_deref(),
            field_report_summary: self.field_report_summary.as_ref(),
            scene_span_km: (self.scene_span_m / 1000.0) as f32,
            stream_in_flight: self.stream_in_flight,
            weather_drifted_km: drifted_km,
            tile_source_label: &self.tile_cache.config.source_label,
            cached_tiles,
            api_backend_label: api_label,
            offline_packs: &self.offline_packs,
            offline_pack_saving: self.offline_pack_saving,
            offline_pack_status: self.offline_pack_status.as_deref(),
            hourly_archetypes: &self.cached_hourly_archetypes,
            trip_stops: &self.trip_stops,
            trip_matrix: self.trip_matrix.as_ref(),
            trip_scanning: self.trip_scanning,
        };
        let prev_pov_pan_tilt = (self.hud.pov_yaw_offset_deg, self.hud.pov_sky_tilt_deg);
        // Native macOS keyboard-first shortcuts (Cmd+K palette, Space timelapse, [ / ] ±10m, Cmd+S save, Cmd+E shot sheet)
        let wants_kb = ctx.egui_wants_keyboard_input();
        let (cmd_k, key_space, key_prev_10m, key_next_10m, cmd_s, cmd_e, dropped_files) =
            ctx.input(|i| {
                let ck = i.modifiers.command && i.key_pressed(egui::Key::K);
                let sp = !wants_kb && i.key_pressed(egui::Key::Space);
                let p10 = !wants_kb && i.key_pressed(egui::Key::OpenBracket);
                let n10 = !wants_kb && i.key_pressed(egui::Key::CloseBracket);
                let cs = !wants_kb && i.modifiers.command && i.key_pressed(egui::Key::S);
                let ce = !wants_kb && i.modifiers.command && i.key_pressed(egui::Key::E);
                (ck, sp, p10, n10, cs, ce, i.raw.dropped_files.clone())
            });
        if cmd_k {
            self.hud.show_command_palette = !self.hud.show_command_palette;
            if self.hud.show_command_palette {
                self.hud.command_query.clear();
            }
        }
        let mut actions = draw_hud(&ctx, &mut self.hud, &mut hc);
        if key_space {
            actions.toggle_timelapse = true;
        }
        if key_prev_10m {
            self.local_hour = (self.local_hour - (10.0 / 60.0)).rem_euclid(24.0);
            self.user_scrubbed_time = true;
            self.timelapse_playing = false;
        }
        if key_next_10m {
            self.local_hour = (self.local_hour + (10.0 / 60.0)).rem_euclid(24.0);
            self.user_scrubbed_time = true;
            self.timelapse_playing = false;
        }
        if cmd_s {
            if self.composition_cone.is_some() {
                actions.save_current_shot = Some(format!(
                    "{} ({:.0}mm)",
                    self.active_name, self.camera.focal_length_mm
                ));
            } else {
                self.hud.active_drawer = Some(HudDrawer::Shots);
            }
        }
        if cmd_e {
            actions.export_shot_sheet = true;
        }
        for df in dropped_files {
            let path = df.path();
            if path.as_os_str().is_empty() {
                continue;
            }
            let fname = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("file")
                .to_string();
            match geo_import::import_geo_file(path) {
                Ok(data) if !data.stops.is_empty() || !data.tracks.is_empty() => {
                    self.import_geo_data(data, &fname);
                    self.hud.active_drawer = Some(HudDrawer::Trip);
                }
                Ok(_) => {
                    self.hud.trip_import_status =
                        Some(format!("No GPX/KML waypoints found in {}", fname));
                }
                Err(e) => {
                    self.hud.trip_import_status =
                        Some(format!("Import error ({}): {}", fname, e));
                }
            }
        }
        // Background Trip Watch: silently re-scan trip stops every 30 min when enabled
        if self.hud.trip_watch_enabled && !self.trip_stops.is_empty() && !self.trip_scanning {
            let due = match self.last_trip_watch_scan {
                None => self.start_instant.elapsed().as_secs() >= 15,
                Some(t) => t.elapsed().as_secs() >= 1800,
            };
            if due {
                self.start_trip_matrix_scan();
            }
        }
        if (self.hud.pov_yaw_offset_deg - prev_pov_pan_tilt.0).abs() > 1e-3
            || (self.hud.pov_sky_tilt_deg - prev_pov_pan_tilt.1).abs() > 1e-3
        {
            if let Some(ref mut cone) = self.composition_cone {
                cone.yaw_offset_deg = self.hud.pov_yaw_offset_deg;
                cone.pitch_offset_deg = self.hud.pov_sky_tilt_deg;
                self.refresh_composition_cone_mesh();
            }
            ctx.request_repaint();
        }
        if (self.local_hour - prev_local_hour).abs() > 1e-3 {
            self.user_scrubbed_time = true;
            self.timelapse_playing = false;
        }
        if let Some(load_view) = self.build_loading_checklist_view(Instant::now()) {
            if draw_loading_checklist_overlay(&ctx, &load_view) {
                self.load_tracker.dismissed_by_user = true;
                ctx.request_repaint();
            }
        }

        // Dispatch user actions cleanly
        if let Some(preset) = actions.switch_preset {
            self.user_scrubbed_time = false;
            self.start_location_load(preset.lat, preset.lon, Some(preset), None, None);
        } else if let Some((la, lo, maybe_name)) = actions.switch_custom {
            self.user_scrubbed_time = false;
            self.start_location_load(la, lo, None, maybe_name, None);
        } else if let Some((name, region, la, lo, target_h)) = actions.jump_to_hunt_spot {
            self.local_hour = target_h as f32;
            self.user_scrubbed_time = true;
            self.start_location_load(la, lo, None, Some(name), Some(region));
        } else if actions.sync_weather_here {
            self.start_location_load(self.lat, self.lon, None, None, Some("Panned Area".to_string()));
        } else if let Some(gem) = actions.preview_hidden_gem {
            self.stand_at_hidden_gem(&gem);
        } else if let Some(gem) = actions.save_hidden_gem_shot {
            self.save_hidden_gem_as_shot(&gem);
        } else if let Some((new_date, target_h)) = actions.jump_date_hour {
            self.local_hour = target_h;
            self.user_scrubbed_time = true;
            if new_date != self.date_str {
                self.date_str = new_date;
                self.astro_report = None;
                self.refresh_spot_inspection(None);
                self.start_weather_only_load();
            } else if !self.trails.is_empty() {
                self.last_trail_recolor_hour = target_h;
                self.rebuild_shaded_trails(false);
            }
        } else if let Some(new_date) = actions.switch_date {
            if new_date != self.date_str {
                self.date_str = new_date;
                if !self.user_scrubbed_time {
                    let (_, gs) = self.golden_hours_cached(utc_off);
                    self.local_hour = gs;
                }
                self.astro_report = None;
                self.refresh_spot_inspection(None);
                self.start_weather_only_load();
            }
        } else if actions.step_day != 0 {
            if let Ok(cur_d) = NaiveDate::parse_from_str(&self.date_str, "%Y-%m-%d") {
                let today = Local::now().date_naive();
                let next_d = (cur_d + ChronoDuration::days(actions.step_day as i64))
                    .clamp(today - ChronoDuration::days(1), today + ChronoDuration::days(6));
                let next_s = next_d.format("%Y-%m-%d").to_string();
                if next_s != self.date_str {
                    self.date_str = next_s;
                    if !self.user_scrubbed_time {
                        let (_, gs) = self.golden_hours_cached(utc_off);
                        self.local_hour = gs;
                    }
                    self.astro_report = None;
                    self.refresh_spot_inspection(None);
                    self.start_weather_only_load();
                }
            }
        } else if actions.refresh_weather {
            self.start_weather_only_load();
        }

        if let Some(jh) = actions.jump_hour {
            self.local_hour = jh;
            self.user_scrubbed_time = true;
            if !self.trails.is_empty() {
                self.last_trail_recolor_hour = jh;
                self.rebuild_shaded_trails(false);
            }
        }
        if actions.jump_milky_way {
            let off_s = utc_off.unwrap_or_else(|| ((self.lon / 15.0).round() as i32) * 3600);
            let (mw_hr, mw_az, mw_el) =
                best_milky_way_hour_for_date(self.lat, self.lon, &self.date_str, off_s);
            self.local_hour = mw_hr;
            self.user_scrubbed_time = true;
            self.timelapse_playing = false;
            if self.camera.mode == CameraMode::Viewfinder {
                self.camera.look_az_deg = mw_az;
                self.camera.look_pitch_deg = (mw_el * 0.65).clamp(12.0, 48.0);
                self.camera.focal_length_mm = self.camera.focal_length_mm.min(20.0);
            } else {
                self.camera.set_mode(CameraMode::Orbit);
                self.camera.yaw_deg = (-mw_az).rem_euclid(360.0);
                self.camera.pitch_deg = -14.0;
                if let Some(ref mut cone) = self.composition_cone {
                    self.hud.pov_sky_tilt_deg = 22.0;
                    self.hud.spot_viz_mode = SpotVizMode::CameraPov;
                    cone.pitch_offset_deg = 22.0;
                    self.refresh_composition_cone_mesh();
                }
            }
            if !self.trails.is_empty() {
                self.last_trail_recolor_hour = mw_hr;
                self.rebuild_shaded_trails(false);
            }
        }
        if let Some(hit) = actions.stand_at_hit {
            if let Some(ref sc) = self.scene_arc {
                let (t_lat, t_lon) = self
                    .custom_target
                    .as_ref()
                    .map(|t| (t.0, t.1))
                    .unwrap_or((self.lat, self.lon));
                stand_camera_at_latlon(&mut self.camera, sc, hit.lat, hit.lon, t_lat, t_lon, 35.0);
            }
        }
        if let Some((vlat, vlon)) = actions.jump_to_trail_vantage {
            if let Some(ref sc) = self.scene_arc {
                let (t_lat, t_lon, _) = self.active_target_coords();
                stand_camera_at_latlon(&mut self.camera, sc, vlat, vlon, t_lat, t_lon, 50.0);
            }
            self.start_canopy_horizon_analysis(vlat, vlon);
        }
        if actions.clear_clicked_hit {
            self.clicked_hit = None;
            self.sightline_report = None;
            self.canopy_horizon = None;
            self.canopy_loading = false;
            self.spot_inspection = None;
        }
        if let Some(q) = actions.run_place_search {
            self.start_place_search(q);
        }
        if actions.run_hunt {
            self.start_regional_hunt();
        }
        if actions.add_current_to_trip {
            let exists = self
                .trip_stops
                .iter()
                .any(|s| (s.lat - self.lat).abs() < 0.01 && (s.lon - self.lon).abs() < 0.01);
            if !exists && self.trip_stops.len() < 12 {
                let elev = self
                    .scene_arc
                    .as_ref()
                    .map(|s| s.center_elev_m as f64)
                    .unwrap_or(self.center_elev_m as f64);
                self.trip_stops.push(TripStop::new(
                    self.active_name.clone(),
                    self.active_region.clone(),
                    self.lat,
                    self.lon,
                    elev,
                ));
                let _ = save_trip_stops(&self.trip_stops);
                self.start_trip_matrix_scan();
            }
        }
        if actions.import_shots_to_trip {
            let mut added = false;
            for shot in &self.saved_shots {
                if self.trip_stops.len() >= 12 {
                    break;
                }
                let dup = self.trip_stops.iter().any(|s| {
                    s.name.eq_ignore_ascii_case(&shot.location_name)
                        || ((s.lat - shot.target_lat).abs() < 0.02
                            && (s.lon - shot.target_lon).abs() < 0.02)
                });
                if !dup {
                    self.trip_stops.push(TripStop::new(
                        shot.location_name.clone(),
                        "Saved Shot".to_string(),
                        shot.target_lat,
                        shot.target_lon,
                        shot.target_elev_m as f64,
                    ));
                    added = true;
                }
            }
            if added {
                let _ = save_trip_stops(&self.trip_stops);
                self.start_trip_matrix_scan();
            }
        }
        if actions.seed_classic_trip {
            let classics = [
                ("Half Dome", "Yosemite, CA", 37.7459, -119.5332, 2694.0),
                ("Marin Headlands", "San Francisco, CA", 37.8266, -122.4995, 281.0),
                ("Grand Teton", "Jackson Hole, WY", 43.7412, -110.8024, 2100.0),
            ];
            for (nm, reg, la, lo, el) in classics {
                if !self
                    .trip_stops
                    .iter()
                    .any(|s| (s.lat - la).abs() < 0.02 && (s.lon - lo).abs() < 0.02)
                {
                    self.trip_stops.push(TripStop::new(
                        nm.to_string(),
                        reg.to_string(),
                        la,
                        lo,
                        el,
                    ));
                }
            }
            let _ = save_trip_stops(&self.trip_stops);
            self.start_trip_matrix_scan();
        }
        if let Some(rm_id) = actions.remove_trip_stop_id {
            self.trip_stops.retain(|s| s.id != rm_id);
            self.trip_raw_windows.retain(|(s, _)| s.id != rm_id);
            let _ = save_trip_stops(&self.trip_stops);
            self.rebuild_trip_matrix_view();
        }
        if actions.run_trip_matrix_scan {
            self.start_trip_matrix_scan();
        }
        if actions.refresh_trip_matrix_filter {
            self.rebuild_trip_matrix_view();
        }
        if let Some((stop_name, la, lo, dstr, pk_h)) = actions.jump_to_trip_window {
            self.date_str = dstr;
            self.local_hour = pk_h;
            self.user_scrubbed_time = true;
            self.astro_report = None;
            self.hud.active_drawer = Some(HudDrawer::Brief);
            self.start_location_load(
                la,
                lo,
                None,
                Some(stop_name),
                Some("Trip Stop".to_string()),
            );
        }
        if let Some(ev) = actions.export_ics_shoot {
            match export_shoot_ics_to_downloads(&ev) {
                Ok(path) => {
                    let fname = path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("shoot.ics");
                    let msg = format!("Calendar (.ics) saved: {}", fname);
                    self.hud.ics_export_status = Some(msg.clone());
                    self.hud.field_card_status = Some(msg);
                }
                Err(e) => {
                    let msg = format!("Calendar export err: {}", e);
                    self.hud.ics_export_status = Some(msg.clone());
                    self.hud.field_card_status = Some(msg);
                }
            }
        }
        if let Some(raw_geo) = actions.import_geo_text {
            if let Some((la, lo, maybe_name)) = geo_import::parse_geo_url_or_coords(&raw_geo) {
                let nm = maybe_name.unwrap_or_else(|| format!("Pin {:.3}, {:.3}", la, lo));
                let data = geo_import::ImportedGeoData {
                    stops: vec![TripStop::new(nm.clone(), "URL Import".to_string(), la, lo, 1000.0)],
                    tracks: Vec::new(),
                };
                self.import_geo_data(data, &nm);
            } else {
                let p = std::path::PathBuf::from(raw_geo.trim().trim_matches('"'));
                if p.exists() {
                    let fname = p
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("file")
                        .to_string();
                    match geo_import::import_geo_file(&p) {
                        Ok(data) => self.import_geo_data(data, &fname),
                        Err(e) => {
                            self.hud.trip_import_status = Some(format!("Import error: {}", e));
                        }
                    }
                } else {
                    self.hud.trip_import_status = Some(
                        "Unrecognized Maps URL / coordinates — try Google/Apple Maps link or lat, lon"
                            .to_string(),
                    );
                }
            }
        }
        if actions.test_trip_notification {
            let sub = format!("{} · Light Watch Ready", self.active_name);
            let body = "macOS Notification Center alerts active for 48h high-score light windows.";
            geo_import::fire_macos_notification("PhotoPlanner Light Watch", &sub, body);
            self.hud.trip_watch_status = Some(format!("Sent macOS test alert ({})", self.active_name));
        }
        if actions.request_astro_calendar {
            self.start_astro_calendar();
        }
        if actions.request_webcams {
            self.start_webcams_discovery();
        }
        if let Some(idx) = actions.select_webcam_idx {
            self.start_webcam_frame_fetch(idx);
        }
        if let Some(cam) = actions.snap_camera_to_webcam {
            if let Some(ref sc) = self.scene_arc {
                snap_camera_to_webcam(&mut self.camera, sc, &cam);
            }
        }
        if actions.rebuild_clouds {
            let next_vis = self
                .weather_override
                .visual_state_override(base_visual, self.center_elev_m);
            self.start_cloud_volume_build(next_vis, sun_az, sun_el, true);
            self.refresh_hidden_gems();
        }
        if actions.save_offline_pack {
            self.start_offline_pack_download();
        }
        if actions.export_field_card {
            let rows: Vec<FieldCardTrailRow> = self
                .trails
                .iter()
                .map(|t| FieldCardTrailRow {
                    name: t.name.clone(),
                    distance_mi: t.distance_mi,
                    gain_ft: t.gain_ft,
                    hike_minutes: t.hike_minutes,
                    light_label: t.light_label().to_string(),
                    crowd_label: t.crowd_label().to_string(),
                    headlamp_needed: t.headlamp_needed,
                })
                .collect();
            let html = render_field_card_html(
                &self.active_name,
                &self.active_region,
                self.lat,
                self.lon,
                self.center_elev_m,
                &self.date_str,
                self.camera.focal_length_mm,
                self.weather_report.as_ref(),
                &rows,
            );
            match write_field_card_file(&self.active_slug, &self.date_str, &html) {
                Ok(path) => {
                    self.hud.field_card_status = Some(format!(
                        "Saved {}",
                        path.file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or("field-card.html")
                    ));
                    #[cfg(target_os = "macos")]
                    let _ = std::process::Command::new("open").arg(&path).spawn();
                    #[cfg(target_os = "linux")]
                    let _ = std::process::Command::new("xdg-open").arg(&path).spawn();
                }
                Err(e) => {
                    self.hud.field_card_status = Some(format!("Export err: {}", e));
                }
            }
        }
        if actions.export_shot_sheet {
            let (t_lat, t_lon, t_name) = self.active_target_coords();
            let (tripod_lat, tripod_lon, tripod_elev, focal_mm) =
                if let Some(cone) = self.composition_cone {
                    (cone.origin_lat, cone.origin_lon, cone.origin_elev_m, cone.focal_mm)
                } else {
                    (self.lat, self.lon, self.center_elev_m, self.camera.focal_length_mm)
                };
            let focus_m = self
                .hud
                .focus_dist_m
                .or_else(|| self.composition_telemetry.as_ref().map(|t| t.distance_m))
                .unwrap_or(200.0);
            let dof = compute_depth_of_field(
                self.hud.sensor_format,
                focal_mm,
                self.hud.aperture_f,
                focus_m,
                2.0,
            );
            let (_, shutter_str, iso) = estimate_exposure_for_aperture(
                sun_el,
                active_visual.direct_transmittance,
                active_visual.storm_darkening,
                self.hud.aperture_f,
                self.hud.nd_filter_stops,
            );
            let (arch_lbl, score, verdict_summary) = if let Some(ref v) = scrubbed_verdict {
                (
                    v.light_archetypes
                        .as_ref()
                        .map(|a| a.dominant.label().to_string())
                        .unwrap_or_else(|| v.headline.clone()),
                    v.light_quality_score,
                    v.headline.clone(),
                )
            } else {
                ("Light Plan".to_string(), 75, "3D terrain & light plan".to_string())
            };
            let mut script_lines: Vec<String> = Vec::new();
            if let Some(ref sls) = self.subject_light_script {
                script_lines.push(sls.summary.clone());
                for m in sls.moments.iter().take(6) {
                    let hh = (m.local_hour.floor() as u32) % 24;
                    let mm = ((m.local_hour - m.local_hour.floor()) * 60.0).round() as u32 % 60;
                    script_lines.push(format!(
                        "{:02}:{:02} — {} (Sun {:+.1}° · {}% lit) · {}",
                        hh, mm, m.label, m.solar_el_deg, m.lit_face_pct, m.detail
                    ));
                }
            }
            let hh = (self.local_hour.floor() as u32) % 24;
            let mm = ((self.local_hour - self.local_hour.floor()) * 60.0).round() as u32 % 60;
            match prepare_field_shot_sheet_dir(&self.active_slug, &self.date_str) {
                Ok(dir) => {
                    let png_path = dir.join("viewfinder.png");
                    let png_ok = if self.camera.mode != CameraMode::Viewfinder
                        && self.composition_cone.is_some()
                    {
                        self.renderer
                            .save_pip_frame_png(&self.device, &self.queue, &png_path)
                            .is_ok()
                    } else {
                        self.renderer
                            .save_current_frame_png(&self.device, &self.queue, &png_path)
                            .is_ok()
                    };
                    let gpx_string: Option<String> = self
                        .selected_trail_name
                        .as_deref()
                        .and_then(|nm| self.trails.iter().find(|t| t.name == nm))
                        .zip(self.selected_trail_profile.as_ref())
                        .map(|(tr, prof)| {
                            trails::build_trail_gpx_xml(tr, prof, t_lat, t_lon, &t_name, &self.date_str)
                        });
                    let gpx_opt = gpx_string.as_deref();
                    let payload = FieldShotSheetPayload {
                        title: t_name,
                        region: self.active_region.clone(),
                        date_str: self.date_str.clone(),
                        local_time_str: format!("{:02}:{:02}", hh, mm),
                        local_hour: self.local_hour,
                        tripod_lat,
                        tripod_lon,
                        tripod_elev_m: tripod_elev,
                        target_lat: t_lat,
                        target_lon: t_lon,
                        sensor_label: self.hud.sensor_format.label().to_string(),
                        focal_mm,
                        eq_focal_mm: dof.eq_focal_mm,
                        aspect_label: self.hud.aspect_crop.label().to_string(),
                        aperture_f: self.hud.aperture_f,
                        shutter_str,
                        iso,
                        nd_stops: self.hud.nd_filter_stops,
                        hyperfocal_m: dof.hyperfocal_m,
                        near_sharp_m: dof.near_sharp_m,
                        far_sharp_m: dof.far_sharp_m,
                        focus_stack_shots: dof.focus_stack_shots,
                        sun_az_deg: sun_az,
                        sun_el_deg: sun_el,
                        archetype_label: arch_lbl,
                        light_score: score,
                        verdict_summary,
                        script_lines,
                        has_viewfinder_png: png_ok,
                        has_gpx: gpx_opt.is_some(),
                    };
                    match write_field_shot_sheet_files(&dir, &payload, gpx_opt) {
                        Ok(_) => {
                            let folder = dir
                                .file_name()
                                .and_then(|n| n.to_str())
                                .unwrap_or("shot_sheet");
                            let msg = format!("Shot Sheet saved: {}/", folder);
                            self.hud.shot_sheet_status = Some(msg.clone());
                            self.hud.field_card_status = Some(msg);
                        }
                        Err(e) => {
                            self.hud.shot_sheet_status = Some(format!("Shot Sheet err: {}", e));
                        }
                    }
                }
                Err(e) => {
                    self.hud.shot_sheet_status = Some(format!("Shot Sheet err: {}", e));
                }
            }
        }
        if let Some((outcome, crowd)) = actions.submit_field_report {
            let payload = FieldReportPayload {
                spot_name: self.active_name.clone(),
                lat: self.lat,
                lon: self.lon,
                date_str: self.date_str.clone(),
                outcome: outcome.to_string(),
                crowd: crowd.to_string(),
            };
            let res = self
                .api_base_url
                .as_deref()
                .and_then(|u| submit_field_report_to_api(u, &payload).ok())
                .or_else(|| {
                    submit_local_field_report(
                        &default_cache_dir(),
                        &self.active_name,
                        self.lat,
                        self.lon,
                        &self.date_str,
                        outcome,
                        crowd,
                    )
                    .ok()
                });
            if let Some(sum) = res {
                self.field_report_summary = Some(sum);
            }
        }

        // Open-Ended Composition Light Cone HUD Actions (14–400 mm single cone OR 3-cone triplet!)
        if let Some(f_mm) = actions.set_composition_focal_mm {
            if let Some(ref mut cone) = self.composition_cone {
                cone.set_focal_mm(f_mm);
                cone.show_nested = false;
                self.comp_focal_mm = cone.focal_mm;
                self.comp_show_nested = false;
                self.comp_nested_focals = cone.nested_focals_mm;
                self.comp_primary_idx = cone.primary_idx;
                self.refresh_composition_cone_mesh();
            }
        }
        if let Some(nested) = actions.set_composition_nested {
            self.comp_show_nested = nested;
            if let Some(ref mut cone) = self.composition_cone {
                cone.show_nested = nested;
                self.refresh_composition_cone_mesh();
            }
        }
        if let Some(preset) = actions.apply_lens_trio {
            if let Some(ref mut cone) = self.composition_cone {
                cone.apply_trio_preset(preset);
                self.comp_focal_mm = cone.focal_mm;
                self.comp_show_nested = cone.show_nested;
                self.comp_nested_focals = cone.nested_focals_mm;
                self.comp_primary_idx = cone.primary_idx;
                self.refresh_composition_cone_mesh();
            }
        }
        if let Some(slot) = actions.select_triplet_slot {
            if let Some(ref mut cone) = self.composition_cone {
                let idx = (slot as usize).min(2);
                cone.show_nested = true;
                cone.primary_idx = idx as u8;
                cone.focal_mm = cone.nested_focals_mm[idx];
                self.comp_focal_mm = cone.focal_mm;
                self.comp_show_nested = true;
                self.comp_primary_idx = cone.primary_idx;
                self.refresh_composition_cone_mesh();
            }
        }
        if actions.preview_composition_shot {
            if let (Some(cone), Some(ref sc)) = (self.composition_cone, &self.scene_arc) {
                stand_camera_at_latlon(
                    &mut self.camera,
                    sc,
                    cone.origin_lat,
                    cone.origin_lon,
                    cone.target_lat,
                    cone.target_lon,
                    cone.focal_mm,
                );
                self.camera.look_az_deg =
                    (self.camera.look_az_deg + self.hud.pov_yaw_offset_deg).rem_euclid(360.0);
                self.camera.look_pitch_deg =
                    (self.camera.look_pitch_deg + self.hud.pov_sky_tilt_deg).clamp(-75.0, 85.0);
                let needs_canopy = match &self.canopy_horizon {
                    None => !self.canopy_loading,
                    Some(rep) => {
                        (rep.lat - cone.origin_lat).abs() > 0.00018
                            || (rep.lon - cone.origin_lon).abs() > 0.00018
                    }
                };
                if needs_canopy {
                    self.start_canopy_horizon_analysis(cone.origin_lat, cone.origin_lon);
                }
            }
        }
        if actions.clear_composition_cone {
            self.clear_composition_cone(false);
        }
        if let Some(q) = actions.set_forecast_quantile {
            self.forecast_quantile = q;
            self.weather_override = WeatherOverride::Live;
            self.render_gen = self.render_gen.wrapping_add(1);
        }
        if let Some(use_sat) = actions.toggle_satellite_nowcast {
            self.use_satellite_nowcast = use_sat;
            self.weather_override = WeatherOverride::Live;
            self.last_slab_sig = None;
            self.render_gen = self.render_gen.wrapping_add(1);
            if !self.trails.is_empty() {
                self.rebuild_shaded_trails(false);
            }
        }
        if let Some(pace) = actions.set_hiking_pace {
            self.hiking_pace = pace;
            self.refresh_hidden_gems();
            if self.clicked_hit.is_some() {
                self.refresh_spot_inspection(None);
            }
        }
        if let Some(range) = actions.set_hike_distance_range {
            self.hike_distance_range = range;
            self.refresh_hidden_gems();
        }
        if actions.refresh_vantages {
            self.refresh_hidden_gems();
        }
        if let Some(shot_name) = actions.save_current_shot {
            if let Some(cone) = self.composition_cone {
                let shot = SavedShot::from_cone(
                    shot_name,
                    self.active_name.clone(),
                    self.date_str.clone(),
                    self.local_hour,
                    &cone,
                );
                self.saved_shots.insert(0, shot);
                let _ = save_saved_shots(&self.saved_shots);
            }
        }
        if let Some(del_id) = actions.delete_saved_shot {
            self.saved_shots.retain(|s| s.id != del_id);
            let _ = save_saved_shots(&self.saved_shots);
        }
        if let Some(shot) = actions.load_saved_shot {
            self.local_hour = shot.local_hour;
            self.user_scrubbed_time = true;
            let date_changed = shot.date_str != self.date_str;
            if date_changed {
                self.date_str = shot.date_str.clone();
                self.astro_report = None;
            }
            let dist_km = approx_distance_km(self.lat, self.lon, shot.target_lat, shot.target_lon);
            if dist_km <= 8.0 && self.scene_arc.is_some() {
                self.apply_saved_shot_on_current_scene(&shot);
                if date_changed {
                    self.start_weather_only_load();
                }
            } else {
                let loc_name = shot.location_name.clone();
                let t_lat = shot.target_lat;
                let t_lon = shot.target_lon;
                self.pending_shot_to_apply = Some(shot);
                self.start_location_load(t_lat, t_lon, None, Some(loc_name), None);
            }
        }
        if let Some(pk) = actions.load_offline_pack {
            self.user_scrubbed_time = false;
            self.start_location_load(
                pk.center_lat,
                pk.center_lon,
                None,
                Some(pk.name.clone()),
                Some("Offline Pack".to_string()),
            );
            if let Some(bundle) = load_trip_bundle(&self.tile_cache.config.cache_dir, &pk.id) {
                let n_trails = bundle.trails.len();
                let has_fc = bundle.weather_snapshot.is_some();
                if !bundle.trails.is_empty() {
                    self.trails = bundle.trails;
                    self.trails_loading = false;
                }
                if let Some(rep) = bundle.weather_snapshot {
                    if let Some(ref lut) = rep.corridor_lut {
                        self.renderer.upload_corridor_lut(&self.device, &self.queue, lut);
                    }
                    self.weather_report = Some(rep);
                    self.weather_error = None;
                    self.last_slab_sig = None;
                }
                for shot in bundle.saved_shots {
                    if !self.saved_shots.iter().any(|s| s.id == shot.id) {
                        self.saved_shots.push(shot);
                    }
                }
                self.loaded_offline_pack_note = Some(format!(
                    "OFFLINE PACK · {} ({} trails{})",
                    pk.name,
                    n_trails,
                    if has_fc { " · 3d forecast cached" } else { "" }
                ));
                self.render_gen = self.render_gen.wrapping_add(1);
            } else {
                self.loaded_offline_pack_note = Some(format!(
                    "OFFLINE PACK · {} ({} DEM tiles cached)",
                    pk.name, pk.tile_count
                ));
            }
        }
        if actions.set_hiking_pace.is_some() && self.selected_trail_name.is_some() {
            self.refresh_selected_trail_profile();
        }
        if let Some(tr_name) = actions.select_trail {
            self.selected_trail_name = Some(tr_name);
            self.gpx_export_status = None;
            self.refresh_selected_trail_profile();
            self.rebuild_shaded_trails(false);
        }
        if actions.clear_selected_trail {
            self.selected_trail_name = None;
            self.selected_trail_profile = None;
            self.gpx_export_status = None;
            self.rebuild_shaded_trails(false);
        }
        if let Some(tr_name) = actions.export_trail_gpx {
            if let (Some(tr), Some(prof)) = (
                self.trails.iter().find(|t| t.name == tr_name),
                self.selected_trail_profile.as_ref(),
            ) {
                let (t_lat, t_lon, t_name) = self.active_target_coords();
                match export_trail_gpx(tr, prof, t_lat, t_lon, &t_name, &self.date_str) {
                    Ok(path) => {
                        self.gpx_export_status = Some(format!(
                            "Exported {}",
                            path.file_name()
                                .and_then(|n| n.to_str())
                                .unwrap_or("route.gpx")
                        ));
                    }
                    Err(e) => {
                        self.gpx_export_status = Some(format!("GPX err: {}", e));
                    }
                }
            }
        }
        if actions.jump_hour.is_some() {
            self.timelapse_playing = false;
        }
        if actions.toggle_timelapse {
            if self.timelapse_playing {
                self.timelapse_playing = false;
            } else {
                // Pick Morning or Evening Golden Window based on current local hour!
                let is_morning = self.local_hour < 12.0;
                let (lo, hi) = if is_morning {
                    let sr = self
                        .target_light_cutoff
                        .as_ref()
                        .and_then(|c| c.official_sunrise_h)
                        .unwrap_or((sunrise_golden_h - 0.35).max(4.5));
                    let fl = self
                        .target_light_cutoff
                        .as_ref()
                        .and_then(|c| c.true_first_light_h)
                        .unwrap_or(sunrise_golden_h);
                    ((sr - 0.45).max(0.0), (fl + 0.90).min(12.0))
                } else {
                    let co = self
                        .target_light_cutoff
                        .as_ref()
                        .and_then(|c| c.true_cutoff_h)
                        .unwrap_or(sunset_golden_h);
                    let ss = self
                        .target_light_cutoff
                        .as_ref()
                        .and_then(|c| c.official_sunset_h)
                        .unwrap_or((sunset_golden_h + 0.35).min(22.0));
                    ((co - 0.95).max(12.0), (ss + 0.55).min(23.9))
                };
                self.timelapse_range = (lo, hi.max(lo + 0.5));
                if self.local_hour < self.timelapse_range.0
                    || self.local_hour > self.timelapse_range.1
                {
                    self.local_hour = self.timelapse_range.0;
                }
                self.last_timelapse_tick = Instant::now();
                self.timelapse_playing = true;
                ctx.request_repaint();
            }
        }
        if actions.cycle_timelapse_speed {
            self.timelapse_speed_idx = (self.timelapse_speed_idx + 1) % 3;
        }

        // Check if input or HUD controls mutated 3D scene state AFTER render_frame ran on this frame.
        let post_utc_off = self.weather_report.as_ref().map(|r| r.utc_offset_seconds);
        let (post_sun_az, post_sun_el) = compute_sun(
            self.lat,
            self.lon,
            &self.date_str,
            self.local_hour,
            post_utc_off,
        );
        let post_base_vis = self
            .weather_report
            .as_ref()
            .map(|r| {
                r.verdict_for_hour_with_sat(
                    self.local_hour.round() as usize,
                    self.use_satellite_nowcast,
                )
                .1
                .visual_state_for_quantile(self.forecast_quantile)
            })
            .unwrap_or_default();
        let post_active_vis = self
            .weather_override
            .visual_state_override(post_base_vis, self.center_elev_m);
        let post_comp_cone = if self.camera.mode == CameraMode::Viewfinder {
            None
        } else {
            self.composition_cone
        };
        let (
            post_moon_dir,
            post_moon_illum,
            post_gal_center,
            post_gal_east,
            post_gal_north,
        ) = compute_astro_frame(
            self.lat,
            self.lon,
            &self.date_str,
            self.local_hour,
            post_utc_off,
        );
        self.camera.sensor_format = self.hud.sensor_format;
        let post_in_vf = self.camera.mode == CameraMode::Viewfinder;
        let (post_sat_e, post_sat_n) = self.active_sat_advect_m(self.local_hour);
        let (post_arch_idx, post_arch_conf) =
            self.active_spectral_grade(scrubbed_verdict.as_ref());
        let (post_show_dof, post_dof_near, post_dof_far, post_dof_focus) = self.active_dof_params();
        let post_params = FrameParams {
            sun_azimuth_deg: post_sun_az,
            sun_elevation_deg: post_sun_el,
            time_sec: self.frozen_anim_time_sec,
            surface_style: if post_in_vf {
                self.viewfinder_surface_style
            } else {
                self.surface_style
            },
            shadow_depth: self.shadow_depth,
            show_trees: if post_in_vf {
                self.viewfinder_show_trees
            } else {
                self.show_trees
            },
            show_landmarks: self.show_landmarks,
            show_precip: self.show_precip,
            show_trails: self.show_trails,
            show_light_rays: self.show_light_rays,
            light_ray_opacity: self.light_ray_opacity,
            show_volumetric_clouds: self.show_volumetric_clouds,
            composition_cone: post_comp_cone,
            sky_fire_rgb: [1.0, 0.44, 0.20],
            alpenglow_fire_boost: post_active_vis.sky_fire_intensity * 0.72,
            moon_dir_world: post_moon_dir,
            moon_illum_frac: post_moon_illum,
            gal_center_world: post_gal_center,
            gal_east_world: post_gal_east,
            gal_north_world: post_gal_north,
            show_satellite_overlay: self.show_satellite_overlay,
            sat_advect_east_m: post_sat_e,
            sat_advect_north_m: post_sat_n,
            dominant_archetype_idx: post_arch_idx,
            archetype_confidence: post_arch_conf,
            show_dof_band: post_show_dof,
            dof_near_m: post_dof_near,
            dof_far_m: post_dof_far,
            dof_focus_m: post_dof_focus,
            weather: post_active_vis,
        };
        let post_fp = self.compute_frame_fingerprint(
            viewport_target_size.0,
            viewport_target_size.1,
            &post_params,
        );

        let any_loading = self.terrain_loading
            || self.stream_in_flight
            || self.weather_loading
            || self.trails_loading
            || self.clouds_loading
            || self.sightline_loading
            || self.canopy_loading
            || self.place_loading
            || self.hunt_loading
            || self.astro_loading
            || self.webcams_loading
            || self.offline_pack_saving
            || self.trip_scanning;

        let now_sched = Instant::now();
        let loading_overlay_visible = self.load_tracker.is_visible_at(now_sched);

        if self.last_render_fingerprint != Some(post_fp) {
            // Render the updated camera/sun/toggle state on the very next frame (0 lag), then settle!
            ctx.request_repaint();
        } else if loading_overlay_visible {
            // Smooth 60 FPS fade-out once complete or 30 FPS spinner while pipelines run, then 0% idle!
            let ms = if self.load_tracker.completed_at.is_some() {
                16
            } else {
                33
            };
            ctx.request_repaint_after(std::time::Duration::from_millis(ms));
        } else if any_loading {
            // Workers call ctx.request_repaint() the instant they finish; cap fallback poll at 10 Hz.
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        } else if precip_anim_active {
            // Smooth 20 FPS falling rain/snow for 8s after user interaction, then pauses cleanly to 0% idle!
            ctx.request_repaint_after(std::time::Duration::from_millis(50));
        } else if self.live_wind_evolution && window_focused && self.show_volumetric_clouds {
            ctx.request_repaint_after(std::time::Duration::from_millis(650));
        }
        // Otherwise: do NOT call request_repaint -> true 0% idle CPU & GPU!
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    if cli.bench {
        return run_live_benchmark(&cli);
    }
    if let Some(ref out_path) = cli.screenshot {
        return run_headless_screenshot(&cli, out_path);
    }

    let start_preset = find_preset(&cli.landmark);
    let initial_override: Option<(f64, f64, Option<String>)> = cli
        .url
        .as_deref()
        .and_then(geo_import::parse_geo_url_or_coords)
        .or_else(|| cli.lat.zip(cli.lon).map(|(la, lo)| (la, lo, None)));
    let _ = PRESET_LANDMARKS;
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("LightFinder Desktop — Seamless US 3D Terrain & Atmospheric Engine")
            .with_inner_size([1440.0, 900.0])
            .with_min_inner_size([960.0, 620.0]),
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };

    eframe::run_native(
        "LightFinder Desktop",
        options,
        Box::new(move |cc| {
            let mut app = PhotoPlannerApp::new(cc, start_preset);
            if let Some((la, lo, maybe_name)) = initial_override {
                app.start_location_load(la, lo, None, maybe_name, Some("Deep Link".to_string()));
            }
            Ok(Box::new(app))
        }),
    )
    .map_err(|e| anyhow::anyhow!("eframe error: {}", e))
}

fn compute_scene_fingerprint(
    render_gen: u64,
    target_w: u32,
    target_h: u32,
    camera: &SceneCamera,
    params: &FrameParams,
) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    render_gen.hash(&mut h);
    target_w.hash(&mut h);
    target_h.hash(&mut h);
    (camera.mode as u8).hash(&mut h);
    camera.target.x.to_bits().hash(&mut h);
    camera.target.y.to_bits().hash(&mut h);
    camera.target.z.to_bits().hash(&mut h);
    camera.yaw_deg.to_bits().hash(&mut h);
    camera.pitch_deg.to_bits().hash(&mut h);
    camera.distance_m.to_bits().hash(&mut h);
    camera.eye_pos.x.to_bits().hash(&mut h);
    camera.eye_pos.y.to_bits().hash(&mut h);
    camera.eye_pos.z.to_bits().hash(&mut h);
    camera.look_az_deg.to_bits().hash(&mut h);
    camera.look_pitch_deg.to_bits().hash(&mut h);
    camera.focal_length_mm.to_bits().hash(&mut h);
    camera.sensor_format.hash(&mut h);
    params.sun_azimuth_deg.to_bits().hash(&mut h);
    params.sun_elevation_deg.to_bits().hash(&mut h);
    params.time_sec.to_bits().hash(&mut h);
    (params.surface_style as u8).hash(&mut h);
    params.shadow_depth.to_bits().hash(&mut h);
    params.show_trees.hash(&mut h);
    params.show_landmarks.hash(&mut h);
    params.show_precip.hash(&mut h);
    params.show_trails.hash(&mut h);
    params.show_light_rays.hash(&mut h);
    params.light_ray_opacity.to_bits().hash(&mut h);
    params.show_volumetric_clouds.hash(&mut h);
    params.show_satellite_overlay.hash(&mut h);
    params.sat_advect_east_m.to_bits().hash(&mut h);
    params.sat_advect_north_m.to_bits().hash(&mut h);
    params.dominant_archetype_idx.hash(&mut h);
    params.archetype_confidence.to_bits().hash(&mut h);
    params.show_dof_band.hash(&mut h);
    params.dof_near_m.to_bits().hash(&mut h);
    params.dof_far_m.to_bits().hash(&mut h);
    params.dof_focus_m.to_bits().hash(&mut h);
    if let Some(c) = params.composition_cone {
        1u8.hash(&mut h);
        c.origin_world.x.to_bits().hash(&mut h);
        c.origin_world.y.to_bits().hash(&mut h);
        c.origin_world.z.to_bits().hash(&mut h);
        c.target_world.x.to_bits().hash(&mut h);
        c.target_world.y.to_bits().hash(&mut h);
        c.target_world.z.to_bits().hash(&mut h);
        c.focal_mm.to_bits().hash(&mut h);
        c.show_nested.hash(&mut h);
        c.primary_idx.hash(&mut h);
        c.yaw_offset_deg.to_bits().hash(&mut h);
        c.pitch_offset_deg.to_bits().hash(&mut h);
        for f in c.nested_focals_mm {
            f.to_bits().hash(&mut h);
        }
    } else {
        0u8.hash(&mut h);
    }
    let w = &params.weather;
    w.rain_intensity.to_bits().hash(&mut h);
    w.snow_intensity.to_bits().hash(&mut h);
    w.surface_wetness.to_bits().hash(&mut h);
    w.snow_cover_factor.to_bits().hash(&mut h);
    w.cloud_low.to_bits().hash(&mut h);
    w.cloud_mid.to_bits().hash(&mut h);
    w.cloud_high.to_bits().hash(&mut h);
    w.cloud_base_m.to_bits().hash(&mut h);
    w.cloud_top_m.to_bits().hash(&mut h);
    w.fog_density.to_bits().hash(&mut h);
    w.storm_darkening.to_bits().hash(&mut h);
    w.direct_transmittance.to_bits().hash(&mut h);
    for v in params.moon_dir_world {
        v.to_bits().hash(&mut h);
    }
    params.moon_illum_frac.to_bits().hash(&mut h);
    for v in params.gal_center_world {
        v.to_bits().hash(&mut h);
    }
    h.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compute_solar_golden_hours_yosemite_winter_and_summer() {
        // Half Dome on Nov 30 (PST = UTC-8): sunset is ~16:43, so golden hour (-21 min) should be ~16:22!
        let (sr_win, ss_win) =
            compute_solar_golden_hours(37.7459, -119.5332, "2026-11-30", Some(-8 * 3600));
        assert!(
            (6.9..=7.5).contains(&sr_win),
            "Expected winter sunrise golden hour ~07:10, got {:.2}",
            sr_win
        );
        assert!(
            (16.2..=16.6).contains(&ss_win),
            "Expected winter sunset golden hour ~16:22 (21 min before 16:43 sunset), got {:.2}",
            ss_win
        );
        let (_, el_win) =
            compute_sun(37.7459, -119.5332, "2026-11-30", ss_win, Some(-8 * 3600));
        assert!(
            (1.5..=6.0).contains(&el_win),
            "Expected golden-hour sun elevation 1.5°..6.0°, got {:.2}°",
            el_win
        );

        // Half Dome on Jun 21 (PDT = UTC-7): sunset is ~20:23, golden hour ~20:02!
        let (_, ss_sum) =
            compute_solar_golden_hours(37.7459, -119.5332, "2026-06-21", Some(-7 * 3600));
        assert!(
            (19.7..=20.2).contains(&ss_sum),
            "Expected summer sunset golden hour ~20:00, got {:.2}",
            ss_sum
        );
    }

    #[test]
    fn test_compute_scene_fingerprint_idle_stability_and_invalidation() {
        let cam = SceneCamera::default();
        let params = FrameParams::default();
        let base = compute_scene_fingerprint(1, 2880, 1800, &cam, &params);
        // Identical idle state produces identical fingerprint -> 3D wgpu pass is skipped!
        assert_eq!(base, compute_scene_fingerprint(1, 2880, 1800, &cam, &params));

        // GPU upload generation bump invalidates
        assert_ne!(base, compute_scene_fingerprint(2, 2880, 1800, &cam, &params));

        // Viewport resize invalidates
        assert_ne!(base, compute_scene_fingerprint(1, 1440, 900, &cam, &params));

        // Camera change invalidates
        let mut cam2 = cam.clone();
        cam2.yaw_deg += 0.25;
        assert_ne!(base, compute_scene_fingerprint(1, 2880, 1800, &cam2, &params));

        // Sun / toggle / weather / animation clock changes invalidate
        let mut p_sun = params.clone();
        p_sun.sun_elevation_deg += 0.1;
        assert_ne!(base, compute_scene_fingerprint(1, 2880, 1800, &cam, &p_sun));

        let mut p_trails = params.clone();
        p_trails.show_trails = !p_trails.show_trails;
        assert_ne!(
            base,
            compute_scene_fingerprint(1, 2880, 1800, &cam, &p_trails)
        );

        let mut p_rain = params;
        p_rain.weather.rain_intensity = 0.8;
        assert_ne!(
            base,
            compute_scene_fingerprint(1, 2880, 1800, &cam, &p_rain)
        );
    }

    #[test]
    fn test_location_load_tracker_progression_and_fade_to_idle() {
        let t0 = Instant::now();
        let mut lt = LocationLoadTracker::new(t0, true);
        assert!(lt.is_visible_at(t0));
        assert!(!lt.is_pre_render_ready(t0));

        // Render cannot finish before data pipelines are ready
        lt.mark_render_done(t0 + std::time::Duration::from_millis(100));
        assert!(lt.completed_at.is_none());

        // Complete all 5 data pipelines
        let t1 = t0 + std::time::Duration::from_millis(600);
        lt.mark_terrain_done(t1);
        lt.mark_trails_done(t1 + std::time::Duration::from_millis(200));
        lt.mark_weather_done(t1 + std::time::Duration::from_millis(350));
        lt.mark_cutoff_done(t1 + std::time::Duration::from_millis(360));
        lt.mark_clouds_done(t1 + std::time::Duration::from_millis(450));
        let t_ready = t1 + std::time::Duration::from_millis(500);
        assert!(lt.is_pre_render_ready(t_ready));

        // Final GPU render stage completes -> holds full opacity briefly, then smoothly fades to 0% idle
        lt.mark_render_done(t_ready);
        assert!(lt.completed_at.is_some());
        assert_eq!(
            lt.opacity_at(t_ready + std::time::Duration::from_millis(150)),
            1.0
        );
        let mid_fade = lt.opacity_at(t_ready + std::time::Duration::from_millis(480));
        assert!(
            mid_fade > 0.05 && mid_fade < 0.95,
            "Expected smooth mid-fade opacity, got {mid_fade}"
        );
        let t_after = t_ready + std::time::Duration::from_millis(900);
        assert!(
            !lt.is_visible_at(t_after),
            "Overlay must disappear completely after fade-out to preserve 0% idle"
        );

        // Safety timeout: keep waiting at 10s so full Tier-2 weather + snowpack + clouds load
        // before rendering; unlock safety ceiling if a network call stalls > 15s.
        let mut lt_slow = LocationLoadTracker::new(t0, false);
        lt_slow.mark_terrain_done(t0 + std::time::Duration::from_secs(1));
        assert!(!lt_slow.is_pre_render_ready(t0 + std::time::Duration::from_secs(10)));
        assert!(lt_slow.is_pre_render_ready(t0 + std::time::Duration::from_secs(16)));
    }
}
