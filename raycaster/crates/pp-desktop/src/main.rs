//! PhotoPlanner Native Desktop App (`wgpu` + `egui` + `pp-render` + `pp-weather` + `pp-trails` + `pp-atmosphere`).
//!
//! - Runs natively on **macOS (Metal)**, **Linux (Vulkan)**, and **Windows (DX12)**.
//! - Supports headless visual QA (`--screenshot <path>`) AND live Tier-1/Tier-2 weather + GPU
//!   shadow-cache & volumetric cloud benchmarking (`--bench`).

mod hud;
mod landmarks;
mod trails;

use anyhow::Result;
use chrono::{Duration as ChronoDuration, Local, NaiveDate, TimeZone, Utc};
use clap::Parser;
use glam::Vec3;
use hud::{draw_hud, ClickInspectMode, HudContext, HudState, WeatherOverride};
use landmarks::{find_preset, LandmarkPreset, PRESET_LANDMARKS};
use pp_atmosphere::{AtmosphereTelemetry, FluidAtmosphere, GRID_NX, GRID_NY, GRID_NZ};
use pp_render::{
    build_fluid_cloud_volume, build_terrain_scene_data, default_imagery_cache_dir,
    default_srtm_cache_dir, open_terrain_for_location, render_headless_png, CameraMode,
    FrameParams, PhotoRenderer, SceneCamera, SurfaceStyle, TerrainHit, TerrainSceneData,
    DEFAULT_TERRAIN_SPAN_M,
};
use pp_solar::solar_position;
use pp_terrain::{meters_per_deg_lon, HybridTerrain, METERS_PER_DEG_LAT};
use pp_trails::{
    analyze_custom_tripod_point, open_default_recreation_db, CustomTripodAnalysisReport,
};
use pp_weather::{
    cache::default_cache_dir,
    calendar::{compute_astro_and_annual_calendar, AstroCalendarReport},
    field_card::{
        render_field_card_html, submit_local_field_report, summarize_local_field_reports,
        write_field_card_file, FieldCardTrailRow, FieldReportSummary,
    },
    geocode::{search_places, PlaceSearchResult},
    hunt::{run_regional_light_hunt, RegionalHuntReport},
    webcams::{
        fetch_live_webcam_frame, find_nearest_webcams, LoadedWebcamFrame, WebcamCandidate,
    },
    WeatherEngine, WeatherReport, WeatherVisualState,
};
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use trails::{
    discover_and_enrich_trails, refresh_trail_light_categories, trails_for_landmark, PhotoTrail,
};

#[derive(Parser, Debug)]
#[command(
    name = "photoplanner-desktop",
    about = "PhotoPlanner Native 3D Photorealistic Light, Volumetric Cloud & Weather Desktop App"
)]
struct Cli {
    /// Headless screenshot mode: render one frame to this PNG path and exit
    #[arg(long)]
    screenshot: Option<PathBuf>,
    /// Starting landmark preset slug (half-dome, el-capitan, mt-tam, grand-teton, mt-rainier, moab)
    #[arg(long, default_value = "half-dome")]
    landmark: String,
    /// Local hour of day (5.0..21.0)
    #[arg(long)]
    hour: Option<f32>,
    /// Weather preset override (live, clear, rain, snow, fog)
    #[arg(long, default_value = "live")]
    weather: String,
    /// Surface style (photoreal, topo, relief)
    #[arg(long, default_value = "photoreal")]
    surface: String,
    /// Render from ground viewfinder (Glacier Point / classic vantage) with 50mm lens
    #[arg(long)]
    viewfinder: bool,
    /// Draw 3D color-coded trail ribbons in screenshot
    #[arg(long)]
    show_trails: bool,
    /// Hide the 3D light-ray vector field & shadow boundaries (shown by default)
    #[arg(long)]
    no_light_rays: bool,
    /// Disable 3D volumetric fluid cloud raymarching (enabled by default)
    #[arg(long)]
    no_clouds: bool,
    /// Light-ray vector field intensity multiplier (0.0..2.0)
    #[arg(long, default_value_t = 1.0)]
    ray_opacity: f32,
    /// Run live Tier-1 + Tier-2 HRRR S3 weather + GPU compute shadow benchmark and exit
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
        _ => SurfaceStyle::Photoreal,
    }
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

fn build_trails_geometry(
    scene: &TerrainSceneData,
    trails: &[PhotoTrail],
) -> Vec<pp_render::TrailVertex> {
    let inputs: Vec<(Vec<[f64; 2]>, [f32; 4], f32)> = trails
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let width = if i == 0 { 16.0 } else { 13.0 };
            (t.coords.clone(), t.ribbon_color(), width)
        })
        .collect();
    scene.build_trail_ribbons(&inputs)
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
    let eye = Vec3::new(east as f32, ground_z + 18.0, -north as f32);

    let t_east = (target_lon - scene.origin_lon) * m_per_lon;
    let t_north = (target_lat - scene.origin_lat) * METERS_PER_DEG_LAT;
    let t_z = scene.sample_elev_m(t_east, t_north);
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

fn snap_camera_to_webcam(camera: &mut SceneCamera, scene: &TerrainSceneData, cam: &WebcamCandidate) {
    let m_per_lon = meters_per_deg_lon(scene.origin_lat).max(100.0);
    let east = ((cam.lon - scene.origin_lon) * m_per_lon).clamp(-scene.span_m * 0.45, scene.span_m * 0.45);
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
    let date_str = Utc::now().format("%Y-%m-%d").to_string();
    let local_hour = cli.hour.unwrap_or(preset.default_sunset_hour).round() as usize;

    let t_terr = Instant::now();
    let srtm_dir = default_srtm_cache_dir();
    let img_dir = default_imagery_cache_dir();
    let terrain = open_terrain_for_location(preset.lat, preset.lon, DEFAULT_TERRAIN_SPAN_M, &srtm_dir);
    let scene = build_terrain_scene_data(preset.lat, preset.lon, DEFAULT_TERRAIN_SPAN_M, &terrain, &img_dir);
    println!(
        "[BENCH] Terrain + 1m 3DEP + z15 Imagery + {} trees loaded in {:.2}s",
        scene.trees.len(),
        t_terr.elapsed().as_secs_f64()
    );

    let engine = WeatherEngine::default();
    let t1 = Instant::now();
    let rep1 = engine.fetch_tier1_fast(
        preset.lat,
        preset.lon,
        scene.center_elev_m as f64,
        &date_str,
        local_hour,
        Some(&terrain),
    )?;
    println!(
        "[BENCH] Tier-1 Weather (NWS + Open-Meteo 13-gate + in-process raycast): {} ms | Verdict='{} {}' | Conf={:?} | Conditions='{}' | Hazards={}",
        t1.elapsed().as_millis(),
        rep1.verdict.icon,
        rep1.verdict.headline,
        rep1.verdict.confidence,
        rep1.verdict.conditions_pill,
        rep1.verdict.hazards.len()
    );

    let t2 = Instant::now();
    let rep2 = engine.upgrade_to_tier2_hrrr(rep1, &terrain);
    println!(
        "[BENCH] Tier-2 HRRR 3km S3 (wrfsfc+wrfprs 3h bracket + Nested 2D Grid + LUT): {} ms | nested={} | bracket_hrs={} | cycle={:?} | lut={}",
        t2.elapsed().as_millis(),
        rep2.used_nested_grid,
        rep2.hrrr_bracket_count,
        rep2.hrrr_cycle,
        rep2.corridor_lut.is_some()
    );

    // Benchmark FluidAtmosphere 3D cloud spinup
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

    // Benchmark instant zero-network hourly scrub
    let t_scrub = Instant::now();
    for h in 6..=20 {
        let _ = rep2.verdict_for_hour(h);
    }
    println!(
        "[BENCH] 15-hour instant timeline scrub: {:.2} ms total ({:.3} ms/hr)",
        t_scrub.elapsed().as_secs_f64() * 1000.0,
        (t_scrub.elapsed().as_secs_f64() * 1000.0) / 15.0
    );

    // Benchmark GPU compute shadow map caching + half-res 3D volumetric clouds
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
    let local_hour = cli.hour.unwrap_or(preset.default_sunset_hour);
    let date_str = Utc::now().format("%Y-%m-%d").to_string();
    let (sun_az, sun_el) = compute_sun(preset.lat, preset.lon, &date_str, local_hour, None);

    let srtm_dir = default_srtm_cache_dir();
    let img_dir = default_imagery_cache_dir();
    let terrain = open_terrain_for_location(preset.lat, preset.lon, DEFAULT_TERRAIN_SPAN_M, &srtm_dir);
    let scene_data = build_terrain_scene_data(
        preset.lat,
        preset.lon,
        DEFAULT_TERRAIN_SPAN_M,
        &terrain,
        &img_dir,
    );

    let ov = parse_weather_override(&cli.weather);
    let mut corridor_lut = None;
    let base_visual = if ov == WeatherOverride::Live {
        let engine = WeatherEngine::default();
        if let Ok(rep1) = engine.fetch_tier1_fast(
            preset.lat,
            preset.lon,
            scene_data.center_elev_m as f64,
            &date_str,
            local_hour.round() as usize,
            Some(&terrain),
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
    let eval_el = if sun_el < 1.5 { 6.5 } else { sun_el };

    let mut preset_trails = trails_for_landmark(preset.slug);
    refresh_trail_light_categories(
        &mut preset_trails,
        preset.lat,
        preset.lon,
        sun_az as f64,
        eval_el as f64,
    );
    if cli.viewfinder {
        if let Some(first_t) = preset_trails.first() {
            stand_camera_at_latlon(
                &mut camera,
                &scene_data,
                first_t.vantage_lat,
                first_t.vantage_lon,
                preset.lat,
                preset.lon,
                50.0,
            );
        }
    }

    let trail_verts = if cli.show_trails {
        build_trails_geometry(&scene_data, &preset_trails)
    } else {
        Vec::new()
    };

    let params = FrameParams {
        sun_azimuth_deg: sun_az,
        sun_elevation_deg: eval_el,
        time_sec: 1.5,
        surface_style: parse_surface_style(&cli.surface),
        shadow_depth: 1.24,
        show_trees: true,
        show_precip: true,
        show_trails: cli.show_trails,
        show_light_rays: !cli.no_light_rays,
        light_ray_opacity: cli.ray_opacity,
        show_volumetric_clouds: !cli.no_clouds,
        weather: visual,
    };

    render_headless_png(
        &scene_data,
        &camera,
        &params,
        &trail_verts,
        corridor_lut.as_ref(),
        cli.width,
        cli.height,
        out_path,
    )?;
    println!(
        "Rendered {} ({}x{}, {} trees, trails={}, rays={}, clouds={}, vf={}, sun={:.1}°/{:.1}°) -> {}",
        preset.name,
        cli.width,
        cli.height,
        scene_data.trees.len(),
        trail_verts.len() / 6,
        !cli.no_light_rays,
        !cli.no_clouds,
        cli.viewfinder,
        sun_az,
        eval_el,
        out_path.display()
    );
    Ok(())
}

enum BgMessage {
    TerrainReady {
        req_id: u64,
        terrain: Arc<HybridTerrain>,
        scene: Arc<TerrainSceneData>,
    },
    WeatherReady {
        req_id: u64,
        report: Box<WeatherReport>,
    },
    WeatherError {
        req_id: u64,
        message: String,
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
        report: Box<CustomTripodAnalysisReport>,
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
}

struct PhotoPlannerApp {
    renderer: PhotoRenderer,
    tex_id: Option<egui::TextureId>,
    device: wgpu::Device,
    queue: wgpu::Queue,

    active_slug: String,
    active_name: String,
    active_region: String,
    lat: f64,
    lon: f64,
    date_str: String,
    local_hour: f32,
    last_trail_recolor_hour: f32,

    camera: SceneCamera,
    grab_anchor: Option<Vec3>,
    surface_style: SurfaceStyle,
    weather_override: WeatherOverride,
    shadow_depth: f32,
    show_trees: bool,
    show_precip: bool,
    show_trails: bool,
    show_light_rays: bool,
    light_ray_opacity: f32,
    show_volumetric_clouds: bool,
    live_wind_evolution: bool,
    hud: HudState,

    start_instant: Instant,
    req_seq: u64,
    weather_req_seq: u64,
    cloud_req_seq: u64,
    sightline_req_seq: u64,
    place_req_seq: u64,
    hunt_req_seq: u64,
    astro_req_seq: u64,
    webcam_req_seq: u64,

    terrain_loading: bool,
    weather_loading: bool,
    trails_loading: bool,
    clouds_loading: bool,
    cloud_step_in_flight: bool,
    last_cloud_step: Instant,
    sightline_loading: bool,
    place_loading: bool,
    hunt_loading: bool,
    astro_loading: bool,
    webcams_loading: bool,

    center_elev_m: f32,
    tree_count: usize,
    terrain_arc: Option<Arc<HybridTerrain>>,
    scene_arc: Option<Arc<TerrainSceneData>>,
    cloud_solver: Option<Arc<Mutex<FluidAtmosphere>>>,
    cloud_telemetry: Option<AtmosphereTelemetry>,

    trails: Vec<PhotoTrail>,
    clicked_hit: Option<TerrainHit>,
    custom_target: Option<(f64, f64, String)>,
    sightline_report: Option<CustomTripodAnalysisReport>,

    weather_report: Option<WeatherReport>,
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
        let tex_id = {
            let mut egui_r = render_state.renderer.write();
            Some(egui_r.register_native_texture(
                &device,
                &renderer.color_view,
                wgpu::FilterMode::Linear,
            ))
        };
        let (bg_tx, bg_rx) = mpsc::channel();
        let summary = summarize_local_field_reports(&default_cache_dir(), start_preset.name).ok();

        let mut app = Self {
            renderer,
            tex_id,
            device,
            queue,
            active_slug: start_preset.slug.to_string(),
            active_name: start_preset.name.to_string(),
            active_region: start_preset.region.to_string(),
            lat: start_preset.lat,
            lon: start_preset.lon,
            date_str: Local::now().format("%Y-%m-%d").to_string(),
            local_hour: start_preset.default_sunset_hour,
            last_trail_recolor_hour: start_preset.default_sunset_hour,
            camera: start_preset.default_camera(start_preset.elev_m as f32),
            grab_anchor: None,
            surface_style: SurfaceStyle::Photoreal,
            weather_override: WeatherOverride::Live,
            shadow_depth: 1.24,
            show_trees: true,
            show_precip: true,
            show_trails: true,
            show_light_rays: true,
            light_ray_opacity: 1.0,
            show_volumetric_clouds: true,
            live_wind_evolution: false,
            hud: HudState::default(),
            start_instant: Instant::now(),
            req_seq: 0,
            weather_req_seq: 0,
            cloud_req_seq: 0,
            sightline_req_seq: 0,
            place_req_seq: 0,
            hunt_req_seq: 0,
            astro_req_seq: 0,
            webcam_req_seq: 0,
            terrain_loading: false,
            weather_loading: false,
            trails_loading: false,
            clouds_loading: false,
            cloud_step_in_flight: false,
            last_cloud_step: Instant::now(),
            sightline_loading: false,
            place_loading: false,
            hunt_loading: false,
            astro_loading: false,
            webcams_loading: false,
            center_elev_m: start_preset.elev_m as f32,
            tree_count: 0,
            terrain_arc: None,
            scene_arc: None,
            cloud_solver: None,
            cloud_telemetry: None,
            trails: trails_for_landmark(start_preset.slug),
            clicked_hit: None,
            custom_target: None,
            sightline_report: None,
            weather_report: None,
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

    fn start_location_load(
        &mut self,
        lat: f64,
        lon: f64,
        preset: Option<&'static LandmarkPreset>,
        custom_name: Option<String>,
        custom_region: Option<String>,
    ) {
        self.req_seq += 1;
        self.weather_req_seq += 1;
        let req_id = self.req_seq;
        let w_req_id = self.weather_req_seq;
        self.lat = lat;
        self.lon = lon;
        self.clicked_hit = None;
        self.custom_target = None;
        self.sightline_report = None;
        self.grab_anchor = None;
        self.astro_report = None;
        self.webcams.clear();
        self.webcam_frame = None;
        self.webcam_texture = None;
        self.webcam_error = None;
        self.cloud_solver = None;
        self.cloud_telemetry = None;
        self.hud.field_card_status = None;

        if let Some(p) = preset {
            self.active_slug = p.slug.to_string();
            self.active_name = p.name.to_string();
            self.active_region = p.region.to_string();
            self.local_hour = p.default_sunset_hour;
            self.camera = p.default_camera(p.elev_m as f32);
            self.trails = trails_for_landmark(p.slug);
        } else {
            self.active_slug = "custom".to_string();
            self.active_name = custom_name.unwrap_or_else(|| format!("{:.3}, {:.3}", lat, lon));
            self.active_region = custom_region.unwrap_or_else(|| "Custom Location".to_string());
            self.trails = Vec::new();
        }

        self.field_report_summary =
            summarize_local_field_reports(&default_cache_dir(), &self.active_name).ok();
        self.terrain_loading = true;
        self.weather_loading = true;
        self.trails_loading = true;
        self.weather_report = None;
        self.weather_error = None;

        let tx = self.bg_tx.clone();
        let date_str = self.date_str.clone();
        let local_hour = self.local_hour.round() as usize;
        let approx_elev = self.center_elev_m as f64;
        let slug = self.active_slug.clone();
        let (sun_az, sun_el) = compute_sun(lat, lon, &date_str, self.local_hour, None);

        // Thread 1: Fast Tier-1 Weather (<400ms) immediately
        let tx_w = self.bg_tx.clone();
        let date_w = date_str.clone();
        std::thread::spawn(move || {
            let engine = WeatherEngine::default();
            match engine.fetch_tier1_fast(lat, lon, approx_elev, &date_w, local_hour, None) {
                Ok(rep1) => {
                    let _ = tx_w.send(BgMessage::WeatherReady {
                        req_id: w_req_id,
                        report: Box::new(rep1),
                    });
                }
                Err(e) => {
                    let _ = tx_w.send(BgMessage::WeatherError {
                        req_id: w_req_id,
                        message: e.to_string(),
                    });
                }
            }
        });

        // Thread 2: 1m 3DEP LiDAR + SRTM + z15 Imagery + 35k Trees -> Trails + Tier-2 HRRR 3h Bracket + LUT
        std::thread::spawn(move || {
            let srtm_dir = default_srtm_cache_dir();
            let img_dir = default_imagery_cache_dir();
            let terrain = Arc::new(open_terrain_for_location(
                lat,
                lon,
                DEFAULT_TERRAIN_SPAN_M,
                &srtm_dir,
            ));
            let scene = Arc::new(build_terrain_scene_data(
                lat,
                lon,
                DEFAULT_TERRAIN_SPAN_M,
                &terrain,
                &img_dir,
            ));
            let elev = scene.center_elev_m as f64;
            let _ = tx.send(BgMessage::TerrainReady {
                req_id,
                terrain: Arc::clone(&terrain),
                scene: Arc::clone(&scene),
            });

            // Thread 2b: Discover & enrich trails (local TrailDB + curated + cached OSM Overpass)
            let tx_tr = tx.clone();
            let terr_tr = Arc::clone(&terrain);
            std::thread::spawn(move || {
                let enriched = discover_and_enrich_trails(
                    &slug,
                    lat,
                    lon,
                    sun_az as f64,
                    sun_el.max(1.5) as f64,
                    None,
                    &terr_tr,
                );
                let _ = tx_tr.send(BgMessage::TrailsReady {
                    req_id,
                    trails: enriched,
                });
            });

            let engine = WeatherEngine::default();
            match engine.fetch_tier1_fast(lat, lon, elev, &date_str, local_hour, Some(&terrain)) {
                Ok(rep1) => {
                    let _ = tx.send(BgMessage::WeatherReady {
                        req_id: w_req_id,
                        report: Box::new(rep1.clone()),
                    });
                    let rep2 = engine.upgrade_to_tier2_hrrr(rep1, &terrain);
                    let _ = tx.send(BgMessage::WeatherReady {
                        req_id: w_req_id,
                        report: Box::new(rep2),
                    });
                }
                Err(e) => {
                    let _ = tx.send(BgMessage::WeatherError {
                        req_id: w_req_id,
                        message: e.to_string(),
                    });
                }
            }
        });
    }

    fn start_weather_only_load(&mut self) {
        self.weather_req_seq += 1;
        let w_req_id = self.weather_req_seq;
        self.weather_loading = true;
        self.weather_error = None;

        let tx = self.bg_tx.clone();
        let lat = self.lat;
        let lon = self.lon;
        let elev = self.center_elev_m as f64;
        let date_str = self.date_str.clone();
        let local_hour = self.local_hour.round() as usize;
        let terrain_opt = self.terrain_arc.clone();

        std::thread::spawn(move || {
            let engine = WeatherEngine::default();
            match engine.fetch_tier1_fast(
                lat,
                lon,
                elev,
                &date_str,
                local_hour,
                terrain_opt.as_deref(),
            ) {
                Ok(rep1) => {
                    let _ = tx.send(BgMessage::WeatherReady {
                        req_id: w_req_id,
                        report: Box::new(rep1.clone()),
                    });
                    if let Some(terr) = terrain_opt {
                        let rep2 = engine.upgrade_to_tier2_hrrr(rep1, &terr);
                        let _ = tx.send(BgMessage::WeatherReady {
                            req_id: w_req_id,
                            report: Box::new(rep2),
                        });
                    }
                }
                Err(e) => {
                    let _ = tx.send(BgMessage::WeatherError {
                        req_id: w_req_id,
                        message: e.to_string(),
                    });
                }
            }
        });
    }

    fn start_cloud_volume_build(&mut self, weather: WeatherVisualState, sun_az: f32, sun_el: f32) {
        let Some(scene) = self.scene_arc.clone() else {
            return;
        };
        self.cloud_req_seq += 1;
        let cid = self.cloud_req_seq;
        self.clouds_loading = true;
        let tx = self.bg_tx.clone();
        std::thread::spawn(move || {
            let (solver, telemetry) =
                build_fluid_cloud_volume(&scene, &weather, sun_az, sun_el.max(1.5));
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
            }
        });
    }

    fn start_sightline_analysis(&mut self, tripod_lat: f64, tripod_lon: f64) {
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
        std::thread::spawn(move || {
            if let Ok(db) = open_default_recreation_db() {
                if let Ok(report) = analyze_custom_tripod_point(
                    &db,
                    &terrain,
                    tripod_lat,
                    tripod_lon,
                    tgt_lat,
                    tgt_lon,
                    &tgt_name,
                    date,
                ) {
                    let _ = tx.send(BgMessage::SightlineReady {
                        req_id: sid,
                        report: Box::new(report),
                    });
                }
            }
        });
    }

    fn start_place_search(&mut self, query: String) {
        self.place_req_seq += 1;
        let pid = self.place_req_seq;
        self.place_loading = true;
        self.place_error = None;
        let tx = self.bg_tx.clone();
        std::thread::spawn(move || {
            let res = search_places(&query, &default_cache_dir()).map_err(|e| e.to_string());
            let _ = tx.send(BgMessage::PlaceSearchReady {
                req_id: pid,
                results: res,
            });
        });
    }

    fn start_regional_hunt(&mut self) {
        self.hunt_req_seq += 1;
        let hid = self.hunt_req_seq;
        self.hunt_loading = true;
        self.hunt_error = None;
        let lat = self.lat;
        let lon = self.lon;
        let scope = self.hud.hunt_scope;
        let phase = self.hud.hunt_phase;
        let date_str = self.date_str.clone();
        let tx = self.bg_tx.clone();
        std::thread::spawn(move || {
            let res = run_regional_light_hunt(
                lat,
                lon,
                scope,
                &date_str,
                phase,
                &default_cache_dir(),
            )
            .map_err(|e| e.to_string());
            let _ = tx.send(BgMessage::HuntReady {
                req_id: hid,
                report: res,
            });
        });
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
        std::thread::spawn(move || {
            let rep = compute_astro_and_annual_calendar(&terrain, &name, lat, lon, &date_str);
            let _ = tx.send(BgMessage::AstroCalendarReady {
                req_id: aid,
                report: Box::new(rep),
            });
        });
    }

    fn start_webcams_discovery(&mut self) {
        self.webcam_req_seq += 1;
        let wid = self.webcam_req_seq;
        self.webcams_loading = true;
        self.webcam_error = None;
        let lat = self.lat;
        let lon = self.lon;
        let tx = self.bg_tx.clone();
        std::thread::spawn(move || {
            let cams = find_nearest_webcams(lat, lon, 90.0, 6, &default_cache_dir());
            let first = cams.first().cloned();
            let _ = tx.send(BgMessage::WebcamsListReady {
                req_id: wid,
                webcams: cams,
            });
            if let Some(cam) = first {
                let res = fetch_live_webcam_frame(&cam).map_err(|e| e.to_string());
                let _ = tx.send(BgMessage::WebcamFrameReady {
                    req_id: wid,
                    frame: res,
                });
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
        std::thread::spawn(move || {
            let res = fetch_live_webcam_frame(&cam).map_err(|e| e.to_string());
            let _ = tx.send(BgMessage::WebcamFrameReady {
                req_id: wid,
                frame: res,
            });
        });
    }

    fn poll_background(&mut self, ctx: &egui::Context, active_visual: WeatherVisualState, sun_az: f32, sun_el: f32) {
        let mut msgs = Vec::new();
        while let Ok(m) = self.bg_rx.try_recv() {
            msgs.push(m);
        }
        let mut need_cloud_build = false;
        for msg in msgs {
            match msg {
                BgMessage::TerrainReady {
                    req_id,
                    terrain,
                    scene,
                } if req_id == self.req_seq => {
                    self.center_elev_m = scene.center_elev_m;
                    self.tree_count = scene.trees.len();
                    self.camera.target.y = scene.center_elev_m - 120.0;
                    self.renderer
                        .upload_terrain_scene(&self.device, &self.queue, &scene);
                    let trail_verts = build_trails_geometry(&scene, &self.trails);
                    self.renderer.upload_trails(&self.device, &trail_verts);
                    self.terrain_arc = Some(terrain);
                    self.scene_arc = Some(scene);
                    self.terrain_loading = false;
                    need_cloud_build = true;
                }
                BgMessage::TrailsReady { req_id, trails } if req_id == self.req_seq => {
                    self.trails_loading = false;
                    if !trails.is_empty() {
                        self.trails = trails;
                        if let Some(ref sc) = self.scene_arc {
                            let trail_verts = build_trails_geometry(sc, &self.trails);
                            self.renderer.upload_trails(&self.device, &trail_verts);
                        }
                    }
                }
                BgMessage::WeatherReady { req_id, report } if req_id == self.weather_req_seq => {
                    if let Some(ref lut) = report.corridor_lut {
                        self.renderer
                            .upload_corridor_lut(&self.device, &self.queue, lut);
                    }
                    if report.tier >= 2 || self.terrain_arc.is_none() {
                        self.weather_loading = false;
                    }
                    let was_none = self.weather_report.is_none();
                    let upgraded = report.tier >= 2;
                    self.weather_error = None;
                    self.weather_report = Some(*report);
                    if (was_none || upgraded) && self.scene_arc.is_some() {
                        need_cloud_build = true;
                    }
                }
                BgMessage::WeatherError { req_id, message } if req_id == self.weather_req_seq => {
                    self.weather_loading = false;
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
                    self.cloud_solver = Some(solver);
                    self.cloud_telemetry = Some(telemetry);
                    self.clouds_loading = false;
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
                    self.cloud_telemetry = Some(telemetry);
                    self.cloud_step_in_flight = false;
                }
                BgMessage::SightlineReady { req_id, report }
                    if req_id == self.sightline_req_seq =>
                {
                    self.sightline_loading = false;
                    self.sightline_report = Some(*report);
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
                _ => {}
            }
        }
        if need_cloud_build && self.show_volumetric_clouds {
            self.start_cloud_volume_build(active_visual, sun_az, sun_el);
        }
    }
}

impl eframe::App for PhotoPlannerApp {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();

        let utc_off = self.weather_report.as_ref().map(|r| r.utc_offset_seconds);
        let (sun_az, sun_el) =
            compute_sun(self.lat, self.lon, &self.date_str, self.local_hour, utc_off);

        let scrubbed_verdict = self
            .weather_report
            .as_ref()
            .map(|r| r.verdict_for_hour(self.local_hour.round() as usize).1);
        let base_visual = scrubbed_verdict
            .as_ref()
            .map(|v| v.visual_state)
            .unwrap_or_default();
        let active_visual = self
            .weather_override
            .visual_state_override(base_visual, self.center_elev_m);

        self.poll_background(&ctx, active_visual, sun_az, sun_el);

        // Live 3D Fluid Wind Advection stepping (~1.5 Hz on worker thread when toggled on)
        if self.show_volumetric_clouds
            && self.live_wind_evolution
            && self.cloud_solver.is_some()
            && !self.cloud_step_in_flight
            && self.last_cloud_step.elapsed().as_millis() >= 650
        {
            self.start_cloud_wind_step();
        }

        // Re-color 3D trail ribbons live when user scrubs solar hour significantly
        if (self.local_hour - self.last_trail_recolor_hour).abs() >= 0.35 && !self.trails.is_empty()
        {
            self.last_trail_recolor_hour = self.local_hour;
            refresh_trail_light_categories(
                &mut self.trails,
                self.lat,
                self.lon,
                sun_az as f64,
                sun_el as f64,
            );
            if let Some(ref sc) = self.scene_arc {
                let verts = build_trails_geometry(sc, &self.trails);
                self.renderer.upload_trails(&self.device, &verts);
            }
        }

        // Keyboard map navigation (WASD / Arrows pan, Q/E rotate, R resets view)
        if !ctx.egui_wants_keyboard_input() {
            let dt = ctx.input(|i| i.stable_dt.clamp(0.004, 0.05));
            let pan_px = 420.0 * dt;
            let rot_px = 260.0 * dt;
            let (mut dx, mut dy, mut rot, mut reset) = (0.0f32, 0.0f32, 0.0f32, false);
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
            });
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

        // Full-bleed edge-to-edge 3D wgpu viewport
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(egui::Color32::from_rgb(6, 10, 19)))
            .show(ui, |ui| {
                let avail = ui.available_size();
                let ppp = ctx.pixels_per_point();
                let target_w = ((avail.x * ppp).round() as u32).clamp(256, 3840);
                let target_h = ((avail.y * ppp).round() as u32).clamp(256, 2160);

                if self.renderer.resize(&self.device, target_w, target_h) {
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

                let params = FrameParams {
                    sun_azimuth_deg: sun_az,
                    sun_elevation_deg: sun_el,
                    time_sec: self.start_instant.elapsed().as_secs_f32(),
                    surface_style: self.surface_style,
                    shadow_depth: self.shadow_depth,
                    show_trees: self.show_trees,
                    show_precip: self.show_precip,
                    show_trails: self.show_trails,
                    show_light_rays: self.show_light_rays,
                    light_ray_opacity: self.light_ray_opacity,
                    show_volumetric_clouds: self.show_volumetric_clouds,
                    weather: active_visual,
                };
                self.renderer
                    .render_frame(&self.device, &self.queue, &self.camera, &params);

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

                    // Click-to-inspect terrain point (Tripod LOS sightline OR Custom Target)
                    if resp.clicked() {
                        if let (Some(pos), Some(ref sc)) =
                            (resp.interact_pointer_pos(), &self.scene_arc)
                        {
                            let uv_x =
                                ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0);
                            let uv_y =
                                ((pos.y - rect.top()) / rect.height().max(1.0)).clamp(0.0, 1.0);
                            let (orig, dir) = self.camera.screen_ray(uv_x, uv_y, aspect);
                            if let Some(hit) = sc.raycast_world(orig, dir) {
                                match self.hud.click_mode {
                                    ClickInspectMode::Tripod => {
                                        self.clicked_hit = Some(hit);
                                        self.start_sightline_analysis(hit.lat, hit.lon);
                                    }
                                    ClickInspectMode::Target => {
                                        let lbl = format!("{:.0} ft Peak", hit.elev_m * 3.28084);
                                        self.custom_target = Some((hit.lat, hit.lon, lbl));
                                        self.hud.click_mode = ClickInspectMode::Tripod;
                                        if let Some(prev) = self.clicked_hit {
                                            self.start_sightline_analysis(prev.lat, prev.lon);
                                        }
                                    }
                                }
                            }
                        }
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
                        if scroll.abs() > 0.1 {
                            self.camera.zoom(scroll);
                        }
                        if (pinch - 1.0).abs() > 0.002 {
                            self.camera.zoom((pinch - 1.0) * 520.0);
                        }
                    }
                }
            });

        // Floating Translucent Icon-Driven HUD + Unified Right-Hand Inspector Drawer
        let custom_tgt_name = self.custom_target.as_ref().map(|t| t.2.as_str());
        let mut hc = HudContext {
            active_name: &self.active_name,
            active_region: &self.active_region,
            date_str: &self.date_str,
            lat: self.lat,
            lon: self.lon,
            local_hour: &mut self.local_hour,
            sun_az_deg: sun_az,
            sun_el_deg: sun_el,
            surface_style: &mut self.surface_style,
            weather_override: &mut self.weather_override,
            shadow_depth: &mut self.shadow_depth,
            show_trees: &mut self.show_trees,
            show_precip: &mut self.show_precip,
            show_trails: &mut self.show_trails,
            show_light_rays: &mut self.show_light_rays,
            light_ray_opacity: &mut self.light_ray_opacity,
            show_volumetric_clouds: &mut self.show_volumetric_clouds,
            live_wind_evolution: &mut self.live_wind_evolution,
            camera: &mut self.camera,
            weather: self.weather_report.as_ref(),
            weather_error: self.weather_error.as_deref(),
            scrubbed_verdict: scrubbed_verdict.as_ref(),
            trails: &self.trails,
            trails_loading: self.trails_loading,
            clicked_hit: self.clicked_hit,
            sightline_report: self.sightline_report.as_ref(),
            sightline_loading: self.sightline_loading,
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
        };
        let actions = draw_hud(&ctx, &mut self.hud, &mut hc);

        // Dispatch user actions cleanly
        if let Some(preset) = actions.switch_preset {
            self.start_location_load(preset.lat, preset.lon, Some(preset), None, None);
        } else if let Some((la, lo, maybe_name)) = actions.switch_custom {
            self.start_location_load(la, lo, None, maybe_name, None);
        } else if let Some((name, region, la, lo, target_h)) = actions.jump_to_hunt_spot {
            self.local_hour = target_h as f32;
            self.start_location_load(la, lo, None, Some(name), Some(region));
        } else if let Some(new_date) = actions.switch_date {
            if new_date != self.date_str {
                self.date_str = new_date;
                self.astro_report = None;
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
                    self.astro_report = None;
                    self.start_weather_only_load();
                }
            }
        } else if actions.refresh_weather {
            self.start_weather_only_load();
        }

        if let Some(jh) = actions.jump_hour {
            self.local_hour = jh;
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
                stand_camera_at_latlon(
                    &mut self.camera,
                    sc,
                    vlat,
                    vlon,
                    self.lat,
                    self.lon,
                    50.0,
                );
            }
        }
        if actions.clear_clicked_hit {
            self.clicked_hit = None;
            self.sightline_report = None;
        }
        if let Some(q) = actions.run_place_search {
            self.start_place_search(q);
        }
        if actions.run_hunt {
            self.start_regional_hunt();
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
            self.start_cloud_volume_build(next_vis, sun_az, sun_el);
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
        if let Some((outcome, crowd)) = actions.submit_field_report {
            if let Ok(sum) = submit_local_field_report(
                &default_cache_dir(),
                &self.active_name,
                self.lat,
                self.lon,
                &self.date_str,
                outcome,
                crowd,
            ) {
                self.field_report_summary = Some(sum);
            }
        }

        if active_visual.rain_intensity > 0.02
            || active_visual.snow_intensity > 0.02
            || active_visual.fog_density > 0.02
            || self.live_wind_evolution
            || self.terrain_loading
            || self.weather_loading
            || self.trails_loading
            || self.clouds_loading
            || self.sightline_loading
            || self.place_loading
            || self.hunt_loading
            || self.astro_loading
            || self.webcams_loading
        {
            ctx.request_repaint();
        }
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
    let _ = PRESET_LANDMARKS;
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("LightFinder Desktop — Native 3D Topographic & Atmospheric Engine")
            .with_inner_size([1440.0, 900.0])
            .with_min_inner_size([960.0, 620.0]),
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };

    eframe::run_native(
        "LightFinder Desktop",
        options,
        Box::new(move |cc| Ok(Box::new(PhotoPlannerApp::new(cc, start_preset)))),
    )
    .map_err(|e| anyhow::anyhow!("eframe error: {}", e))
}
