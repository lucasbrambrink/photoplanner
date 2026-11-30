//! PhotoPlanner Native Desktop App (`wgpu` + `egui` + `pp-render` + `pp-weather` + `pp-terrain`).
//!
//! - Runs natively on **macOS (Metal)**, **Linux (Vulkan)**, and **Windows (DX12)**.
//! - Supports headless visual QA (`--screenshot <path>`) AND live Tier-1/Tier-2 weather + GPU
//!   shadow-cache performance benchmarking (`--bench`).

mod hud;
mod landmarks;
mod trails;

use anyhow::Result;
use chrono::{Duration as ChronoDuration, Local, NaiveDate, TimeZone, Utc};
use clap::Parser;
use glam::Vec3;
use hud::{draw_hud, HudState, WeatherOverride};
use landmarks::{find_preset, LandmarkPreset, PRESET_LANDMARKS};
use pp_render::{
    build_terrain_scene_data, default_imagery_cache_dir, default_srtm_cache_dir,
    open_terrain_for_location, render_headless_png, CameraMode, FrameParams, PhotoRenderer,
    SceneCamera, SurfaceStyle, TerrainHit, TerrainSceneData, DEFAULT_TERRAIN_SPAN_M,
};
use pp_solar::solar_position;
use pp_terrain::{meters_per_deg_lon, HybridTerrain, METERS_PER_DEG_LAT};
use pp_weather::{WeatherEngine, WeatherReport, WeatherVisualState};
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::time::Instant;
use trails::{trails_for_landmark, PhotoTrail};

#[derive(Parser, Debug)]
#[command(name = "photoplanner-desktop", about = "PhotoPlanner Native 3D Photorealistic Light & Weather Desktop App")]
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
    /// Render from ground viewfinder (Glacier Point / classic vantage) with 35mm lens
    #[arg(long)]
    viewfinder: bool,
    /// Draw 3D trail ribbons in screenshot
    #[arg(long)]
    show_trails: bool,
    /// Hide the 3D light-ray vector field & shadow boundaries (shown by default)
    #[arg(long)]
    no_light_rays: bool,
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

fn compute_sun(lat: f64, lon: f64, date_str: &str, local_hour: f32, utc_offset_secs: Option<i32>) -> (f32, f32) {
    let naive = NaiveDate::parse_from_str(date_str, "%Y-%m-%d")
        .unwrap_or_else(|_| Utc::now().date_naive());
    let offset_s = utc_offset_secs.unwrap_or_else(|| ((lon / 15.0).round() as i32) * 3600);
    let secs = (local_hour as f64 * 3600.0).round() as i64;
    let dt = Utc.from_utc_datetime(&naive.and_hms_opt(0, 0, 0).unwrap())
        + chrono::Duration::seconds(secs - offset_s as i64);
    let sp = solar_position(lat, lon, dt);
    (sp.azimuth_deg as f32, sp.apparent_elevation_deg as f32)
}

fn build_trails_geometry(scene: &TerrainSceneData, trails: &[PhotoTrail]) -> Vec<pp_render::TrailVertex> {
    let inputs: Vec<(Vec<[f64; 2]>, [f32; 4], f32)> = trails
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let col = if i == 0 {
                [1.0, 0.78, 0.22, 0.92] // Primary iconic trail: bright warm gold
            } else {
                [0.35, 0.85, 0.96, 0.76] // Secondary trails: crisp sky cyan
            };
            (t.coords.clone(), col, 14.0)
        })
        .collect();
    scene.build_trail_ribbons(&inputs)
}

fn stand_camera_at_latlon(
    camera: &mut SceneCamera,
    scene: &TerrainSceneData,
    vantage_lat: f64,
    vantage_lon: f64,
    focal_mm: f32,
) {
    let m_per_lon = meters_per_deg_lon(scene.origin_lat).max(100.0);
    let east = (vantage_lon - scene.origin_lon) * m_per_lon;
    let north = (vantage_lat - scene.origin_lat) * METERS_PER_DEG_LAT;
    let ground_z = scene.sample_elev_m(east, north);
    let eye = Vec3::new(east as f32, ground_z + 18.0, -north as f32);
    let target = Vec3::new(0.0, scene.center_elev_m - 60.0, 0.0);
    let dir = (target - eye).normalize();
    let az_deg = dir.x.atan2(-dir.z).to_degrees().rem_euclid(360.0);
    let pitch_deg = dir.y.clamp(-0.98, 0.98).asin().to_degrees();

    camera.mode = CameraMode::Viewfinder;
    camera.eye_pos = eye;
    camera.look_az_deg = az_deg;
    camera.look_pitch_deg = pitch_deg;
    camera.focal_length_mm = focal_mm;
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

    // Benchmark GPU compute shadow map caching (Frame 1 = compute + render, Frames 2..5 = O(1) orbit!)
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
    let mut cam = preset.default_camera(scene.center_elev_m);
    let params = FrameParams {
        sun_azimuth_deg: 240.0,
        sun_elevation_deg: 6.5,
        weather: rep2.verdict.visual_state,
        ..Default::default()
    };

    let tf1 = Instant::now();
    renderer.render_frame(&device, &queue, &cam, &params);
    let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
    let ms_first = tf1.elapsed().as_secs_f64() * 1000.0;

    let tf2 = Instant::now();
    for step in 0..4 {
        cam.yaw_deg += 5.0 * (step as f32 + 1.0);
        renderer.render_frame(&device, &queue, &cam, &params);
        let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
    }
    let ms_orbit_avg = (tf2.elapsed().as_secs_f64() * 1000.0) / 4.0;
    println!(
        "[BENCH] GPU Frame (1280x720): first_with_shadow_cs={:.1} ms | orbit_cached_O1={:.1} ms | shadow_dispatches={}",
        ms_first, ms_orbit_avg, renderer.shadow_dispatches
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
    let preset_trails = trails_for_landmark(preset.slug);
    if cli.viewfinder {
        if let Some(first_t) = preset_trails.first() {
            stand_camera_at_latlon(&mut camera, &scene_data, first_t.vantage_lat, first_t.vantage_lon, 50.0);
        }
    }

    let trail_verts = if cli.show_trails {
        build_trails_geometry(&scene_data, &preset_trails)
    } else {
        Vec::new()
    };

    let eval_el = if sun_el < 1.5 { 6.5 } else { sun_el };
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
        "Rendered {} ({}x{}, {} trees, trails={}, rays={}, vf={}, sun={:.1}°/{:.1}°) -> {}",
        preset.name,
        cli.width,
        cli.height,
        scene_data.trees.len(),
        trail_verts.len() / 6,
        !cli.no_light_rays,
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
    hud: HudState,

    start_instant: Instant,
    req_seq: u64,
    weather_req_seq: u64,
    terrain_loading: bool,
    weather_loading: bool,
    center_elev_m: f32,
    tree_count: usize,
    terrain_arc: Option<Arc<HybridTerrain>>,
    scene_arc: Option<Arc<TerrainSceneData>>,
    trails: Vec<PhotoTrail>,
    clicked_hit: Option<TerrainHit>,
    weather_report: Option<WeatherReport>,
    weather_error: Option<String>,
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
            hud: HudState::default(),
            start_instant: Instant::now(),
            req_seq: 0,
            weather_req_seq: 0,
            terrain_loading: false,
            weather_loading: false,
            center_elev_m: start_preset.elev_m as f32,
            tree_count: 0,
            terrain_arc: None,
            scene_arc: None,
            trails: trails_for_landmark(start_preset.slug),
            clicked_hit: None,
            weather_report: None,
            weather_error: None,
            bg_tx,
            bg_rx,
        };
        app.start_location_load(start_preset.lat, start_preset.lon, Some(start_preset));
        app
    }

    fn start_location_load(&mut self, lat: f64, lon: f64, preset: Option<&'static LandmarkPreset>) {
        self.req_seq += 1;
        self.weather_req_seq += 1;
        let req_id = self.req_seq;
        let w_req_id = self.weather_req_seq;
        self.lat = lat;
        self.lon = lon;
        self.clicked_hit = None;
        self.grab_anchor = None;
        if let Some(p) = preset {
            self.active_slug = p.slug.to_string();
            self.active_name = p.name.to_string();
            self.active_region = p.region.to_string();
            self.local_hour = p.default_sunset_hour;
            self.camera = p.default_camera(p.elev_m as f32);
            self.trails = trails_for_landmark(p.slug);
        } else {
            self.active_slug = "custom".to_string();
            self.active_name = format!("{:.3}, {:.3}", lat, lon);
            self.active_region = "Custom Coordinates".to_string();
            self.trails = Vec::new();
        }
        self.terrain_loading = true;
        self.weather_loading = true;
        self.weather_report = None;
        self.weather_error = None;

        let tx = self.bg_tx.clone();
        let date_str = self.date_str.clone();
        let local_hour = self.local_hour.round() as usize;
        let approx_elev = self.center_elev_m as f64;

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

        // Thread 2: 1m 3DEP LiDAR + SRTM + z15 Imagery + 35k Trees -> Tier-2 HRRR 3h Bracket + LUT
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

    /// Reloads ONLY weather for a new date (reuses already-loaded 1m LiDAR terrain & 35k trees instantly!)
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
            match engine.fetch_tier1_fast(lat, lon, elev, &date_str, local_hour, terrain_opt.as_deref()) {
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

    fn poll_background(&mut self) {
        let mut msgs = Vec::new();
        while let Ok(m) = self.bg_rx.try_recv() {
            msgs.push(m);
        }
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
                }
                BgMessage::WeatherReady { req_id, report } if req_id == self.weather_req_seq => {
                    if let Some(ref lut) = report.corridor_lut {
                        self.renderer
                            .upload_corridor_lut(&self.device, &self.queue, lut);
                    }
                    if report.tier >= 2 || self.terrain_arc.is_none() {
                        self.weather_loading = false;
                    }
                    self.weather_error = None;
                    self.weather_report = Some(*report);
                }
                BgMessage::WeatherError { req_id, message } if req_id == self.weather_req_seq => {
                    self.weather_loading = false;
                    if self.weather_report.is_none() {
                        self.weather_error = Some(message);
                    }
                }
                _ => {}
            }
        }
    }
}

impl eframe::App for PhotoPlannerApp {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.poll_background();

        // Keyboard map navigation (WASD / Arrows pan, Q/E rotate, R resets view) when no text input is focused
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

        let utc_off = self.weather_report.as_ref().map(|r| r.utc_offset_seconds);
        let (sun_az, sun_el) = compute_sun(self.lat, self.lon, &self.date_str, self.local_hour, utc_off);

        // Instant zero-network hourly scrub for the HUD & 3D weather shaders!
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

        // Clamp camera safely above terrain surface so orbit/viewfinder never clips underground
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

                    // Hand grab cursor on the 3D map
                    if resp.dragged_by(egui::PointerButton::Primary) {
                        ctx.set_cursor_icon(if orbit_mod || self.camera.mode == CameraMode::Viewfinder {
                            egui::CursorIcon::Move
                        } else {
                            egui::CursorIcon::Grabbing
                        });
                    } else if resp.hovered() && self.camera.mode == CameraMode::Orbit {
                        ctx.set_cursor_icon(egui::CursorIcon::Grab);
                    }

                    // Click-to-inspect terrain point (short click without drag)
                    if resp.clicked() {
                        if let (Some(pos), Some(ref sc)) = (resp.interact_pointer_pos(), &self.scene_arc) {
                            let uv_x = ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0);
                            let uv_y = ((pos.y - rect.top()) / rect.height().max(1.0)).clamp(0.0, 1.0);
                            let (orig, dir) = self.camera.screen_ray(uv_x, uv_y, aspect);
                            self.clicked_hit = sc.raycast_world(orig, dir);
                        }
                    }

                    // Grab-and-hold navigation: lock 3D terrain point under cursor on primary press!
                    if resp.drag_started_by(egui::PointerButton::Primary)
                        && !orbit_mod
                        && self.camera.mode == CameraMode::Orbit
                    {
                        if let Some(pos) = resp.interact_pointer_pos() {
                            let uv_x = ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0);
                            let uv_y = ((pos.y - rect.top()) / rect.height().max(1.0)).clamp(0.0, 1.0);
                            let (orig, dir) = self.camera.screen_ray(uv_x, uv_y, aspect);
                            let anchor = self
                                .scene_arc
                                .as_ref()
                                .and_then(|sc| sc.raycast_world(orig, dir))
                                .map(|h| Vec3::new(h.east_m, h.elev_m, -h.north_m))
                                .or_else(|| {
                                    SceneCamera::intersect_horizontal_plane(orig, dir, self.camera.target.y)
                                });
                            self.grab_anchor = anchor;
                        }
                    }

                    if resp.dragged_by(egui::PointerButton::Primary) {
                        let d = resp.drag_delta();
                        if orbit_mod || self.camera.mode == CameraMode::Viewfinder {
                            self.grab_anchor = None;
                            self.camera.orbit_drag(d.x, d.y);
                        } else {
                            let mut panned = false;
                            if let (Some(anchor), Some(pos)) = (self.grab_anchor, resp.interact_pointer_pos()) {
                                let uv_x = ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0);
                                let uv_y = ((pos.y - rect.top()) / rect.height().max(1.0)).clamp(0.0, 1.0);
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

                    // Right-drag or Middle-drag smoothly orbits & tilts the 3D camera
                    if resp.dragged_by(egui::PointerButton::Secondary)
                        || resp.dragged_by(egui::PointerButton::Middle)
                    {
                        let d = resp.drag_delta();
                        self.camera.orbit_drag(d.x, d.y);
                    }

                    // Smooth scroll-wheel / trackpad zoom & native macOS pinch-to-zoom
                    if resp.hovered() {
                        let (scroll, pinch) = ctx.input(|i| (i.smooth_scroll_delta.y, i.zoom_delta()));
                        if scroll.abs() > 0.1 {
                            self.camera.zoom(scroll);
                        }
                        if (pinch - 1.0).abs() > 0.002 {
                            self.camera.zoom((pinch - 1.0) * 520.0);
                        }
                    }
                }
            });

        // Floating Translucent Icon-Driven HUD
        let actions = draw_hud(
            &ctx,
            &mut self.hud,
            &self.active_name,
            &self.active_region,
            &self.date_str,
            self.lat,
            self.lon,
            &mut self.local_hour,
            sun_az,
            sun_el,
            &mut self.surface_style,
            &mut self.weather_override,
            &mut self.shadow_depth,
            &mut self.show_trees,
            &mut self.show_precip,
            &mut self.show_trails,
            &mut self.show_light_rays,
            &mut self.light_ray_opacity,
            &mut self.camera,
            self.weather_report.as_ref(),
            self.weather_error.as_deref(),
            scrubbed_verdict.as_ref(),
            &self.trails,
            self.clicked_hit,
            self.weather_loading,
            self.terrain_loading,
            self.tree_count,
        );

        if let Some(preset) = actions.switch_preset {
            self.start_location_load(preset.lat, preset.lon, Some(preset));
        } else if let Some((la, lo)) = actions.switch_custom {
            self.start_location_load(la, lo, None);
        } else if let Some(new_date) = actions.switch_date {
            if new_date != self.date_str {
                self.date_str = new_date;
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
                stand_camera_at_latlon(&mut self.camera, sc, hit.lat, hit.lon, 35.0);
            }
        }
        if let Some((vlat, vlon)) = actions.jump_to_trail_vantage {
            if let Some(ref sc) = self.scene_arc {
                stand_camera_at_latlon(&mut self.camera, sc, vlat, vlon, 50.0);
            }
        }
        if actions.clear_clicked_hit {
            self.clicked_hit = None;
        }

        if active_visual.rain_intensity > 0.02
            || active_visual.snow_intensity > 0.02
            || active_visual.fog_density > 0.02
            || self.terrain_loading
            || self.weather_loading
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
