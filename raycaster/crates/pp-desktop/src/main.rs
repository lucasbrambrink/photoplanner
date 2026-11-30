//! PhotoPlanner Native Desktop App (`wgpu` + `egui` + `pp-render` + `pp-weather` + `pp-terrain`).
//!
//! - Runs natively on **macOS (Metal)**, **Linux (Vulkan)**, and **Windows (DX12)**.
//! - Supports headless visual QA rendering via `--screenshot <path> --landmark half-dome --weather rain`.

mod hud;
mod landmarks;

use anyhow::Result;
use chrono::{NaiveDate, TimeZone, Utc};
use clap::Parser;
use hud::{draw_hud, HudState, WeatherOverride};
use landmarks::{find_preset, LandmarkPreset, PRESET_LANDMARKS};
use pp_render::{
    build_terrain_scene_data, default_imagery_cache_dir, default_srtm_cache_dir,
    open_terrain_for_location, render_headless_png, FrameParams, PhotoRenderer, SceneCamera,
    SurfaceStyle, TerrainSceneData, DEFAULT_TERRAIN_SPAN_M,
};
use pp_solar::solar_position;
use pp_terrain::HybridTerrain;
use pp_weather::{WeatherEngine, WeatherReport, WeatherVisualState};
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::time::Instant;

#[derive(Parser, Debug)]
#[command(name = "photoplanner-desktop", about = "PhotoPlanner Native 3D Photorealistic Light & Weather Desktop App")]
struct Cli {
    /// Headless screenshot mode: render one 1280x720 frame to this PNG path and exit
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

fn compute_sun(lat: f64, lon: f64, date_str: &str, local_hour: f32) -> (f32, f32) {
    let naive = NaiveDate::parse_from_str(date_str, "%Y-%m-%d")
        .unwrap_or_else(|_| Utc::now().date_naive());
    let approx_offset_h = (lon / 15.0).round() as i64;
    let secs = (local_hour as f64 * 3600.0).round() as i64;
    let dt = Utc.from_utc_datetime(&naive.and_hms_opt(0, 0, 0).unwrap())
        + chrono::Duration::seconds(secs - approx_offset_h * 3600);
    let sp = solar_position(lat, lon, dt);
    (sp.azimuth_deg as f32, sp.apparent_elevation_deg as f32)
}

fn run_headless_screenshot(cli: &Cli, out_path: &PathBuf) -> Result<()> {
    let preset = find_preset(&cli.landmark);
    let local_hour = cli.hour.unwrap_or(preset.default_sunset_hour);
    let date_str = Utc::now().format("%Y-%m-%d").to_string();
    let (sun_az, sun_el) = compute_sun(preset.lat, preset.lon, &date_str, local_hour);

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
    let base_visual = if ov == WeatherOverride::Live {
        let engine = WeatherEngine::default();
        engine
            .fetch_tier1_fast(
                preset.lat,
                preset.lon,
                scene_data.center_elev_m as f64,
                &date_str,
                local_hour.round() as usize,
                Some(&terrain),
            )
            .map(|r| r.verdict.visual_state)
            .unwrap_or_default()
    } else {
        WeatherVisualState::default()
    };

    let visual = ov.visual_state_override(base_visual, scene_data.center_elev_m);
    let camera = preset.default_camera(scene_data.center_elev_m);
    // Use dramatic low-angle golden hour sun if live date's sun is below horizon in winter
    let eval_el = if sun_el < 1.5 { 6.5 } else { sun_el };
    let params = FrameParams {
        sun_azimuth_deg: sun_az,
        sun_elevation_deg: eval_el,
        time_sec: 1.5,
        surface_style: parse_surface_style(&cli.surface),
        shadow_depth: 1.24,
        show_trees: true,
        show_precip: true,
        weather: visual,
    };

    render_headless_png(&scene_data, &camera, &params, cli.width, cli.height, out_path)?;
    println!(
        "Rendered {} ({}x{}, {} trees, imagery={}, sun={:.1}°/{:.1}°) -> {}",
        preset.name,
        cli.width,
        cli.height,
        scene_data.trees.len(),
        scene_data.imagery.has_live_imagery,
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
        scene: TerrainSceneData,
    },
    WeatherReady {
        req_id: u64,
        report: WeatherReport,
    },
}

struct PhotoPlannerApp {
    renderer: PhotoRenderer,
    tex_id: Option<egui::TextureId>,
    device: wgpu::Device,
    queue: wgpu::Queue,

    active_name: String,
    active_region: String,
    lat: f64,
    lon: f64,
    date_str: String,
    local_hour: f32,

    camera: SceneCamera,
    surface_style: SurfaceStyle,
    weather_override: WeatherOverride,
    shadow_depth: f32,
    show_trees: bool,
    show_precip: bool,
    hud: HudState,

    start_instant: Instant,
    req_seq: u64,
    terrain_loading: bool,
    weather_loading: bool,
    center_elev_m: f32,
    tree_count: usize,
    terrain_arc: Option<Arc<HybridTerrain>>,
    weather_report: Option<WeatherReport>,
    bg_rx: Option<Receiver<BgMessage>>,
}

impl PhotoPlannerApp {
    fn new(cc: &eframe::CreationContext<'_>, start_preset: &'static LandmarkPreset) -> Self {
        let render_state = cc
            .wgpu_render_state
            .as_ref()
            .expect("eframe must be configured with wgpu backend");
        let device = render_state.device.clone();
        let queue = render_state.queue.clone();

        let renderer = PhotoRenderer::new(&device, 1280, 720);
        let tex_id = {
            let mut egui_r = render_state.renderer.write();
            Some(egui_r.register_native_texture(
                &device,
                &renderer.color_view,
                wgpu::FilterMode::Linear,
            ))
        };

        let mut app = Self {
            renderer,
            tex_id,
            device,
            queue,
            active_name: start_preset.name.to_string(),
            active_region: start_preset.region.to_string(),
            lat: start_preset.lat,
            lon: start_preset.lon,
            date_str: Utc::now().format("%Y-%m-%d").to_string(),
            local_hour: start_preset.default_sunset_hour,
            camera: start_preset.default_camera(start_preset.elev_m as f32),
            surface_style: SurfaceStyle::Photoreal,
            weather_override: WeatherOverride::Live,
            shadow_depth: 1.24,
            show_trees: true,
            show_precip: true,
            hud: HudState::default(),
            start_instant: Instant::now(),
            req_seq: 0,
            terrain_loading: false,
            weather_loading: false,
            center_elev_m: start_preset.elev_m as f32,
            tree_count: 0,
            terrain_arc: None,
            weather_report: None,
            bg_rx: None,
        };
        app.start_location_load(start_preset.lat, start_preset.lon, Some(start_preset));
        app
    }

    fn start_location_load(&mut self, lat: f64, lon: f64, preset: Option<&'static LandmarkPreset>) {
        self.req_seq += 1;
        let req_id = self.req_seq;
        self.lat = lat;
        self.lon = lon;
        if let Some(p) = preset {
            self.active_name = p.name.to_string();
            self.active_region = p.region.to_string();
            self.local_hour = p.default_sunset_hour;
            self.camera = p.default_camera(p.elev_m as f32);
        } else {
            self.active_name = format!("{:.3}, {:.3}", lat, lon);
            self.active_region = "Custom Coordinates".to_string();
        }
        self.terrain_loading = true;
        self.weather_loading = true;
        self.weather_report = None;

        let (tx, rx) = mpsc::channel();
        self.bg_rx = Some(rx);

        let date_str = self.date_str.clone();
        let local_hour = self.local_hour.round() as usize;
        let approx_elev = self.center_elev_m as f64;

        // Thread 1: Fast Tier-1 Weather (<400ms) immediately while terrain tiles load!
        let tx_w = tx.clone();
        let date_w = date_str.clone();
        std::thread::spawn(move || {
            let engine = WeatherEngine::default();
            if let Ok(rep1) = engine.fetch_tier1_fast(lat, lon, approx_elev, &date_w, local_hour, None) {
                let _ = tx_w.send(BgMessage::WeatherReady { req_id, report: rep1 });
            }
        });

        // Thread 2: High-res DEM + Nested Satellite Imagery + 42k 3D Trees -> then Tier-2 HRRR 3km Corridor!
        std::thread::spawn(move || {
            let srtm_dir = default_srtm_cache_dir();
            let img_dir = default_imagery_cache_dir();
            let terrain = Arc::new(open_terrain_for_location(
                lat,
                lon,
                DEFAULT_TERRAIN_SPAN_M,
                &srtm_dir,
            ));
            let scene = build_terrain_scene_data(
                lat,
                lon,
                DEFAULT_TERRAIN_SPAN_M,
                &terrain,
                &img_dir,
            );
            let elev = scene.center_elev_m as f64;
            let _ = tx.send(BgMessage::TerrainReady {
                req_id,
                terrain: Arc::clone(&terrain),
                scene,
            });

            // Upgrade to full in-process pp-raycast + Tier 2 HRRR 3km Nested 2D Grid
            let engine = WeatherEngine::default();
            if let Ok(rep1) = engine.fetch_tier1_fast(lat, lon, elev, &date_str, local_hour, Some(&terrain)) {
                let _ = tx.send(BgMessage::WeatherReady {
                    req_id,
                    report: rep1.clone(),
                });
                let rep2 = engine.upgrade_to_tier2_hrrr(rep1, &terrain);
                let _ = tx.send(BgMessage::WeatherReady {
                    req_id,
                    report: rep2,
                });
            }
        });
    }

    fn poll_background(&mut self, frame: &eframe::Frame) {
        let mut msgs = Vec::new();
        if let Some(ref rx) = self.bg_rx {
            while let Ok(m) = rx.try_recv() {
                msgs.push(m);
            }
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
                    self.terrain_arc = Some(terrain);
                    self.terrain_loading = false;
                }
                BgMessage::WeatherReady { req_id, report } if req_id == self.req_seq => {
                    if report.tier >= 2 {
                        self.weather_loading = false;
                    }
                    self.weather_report = Some(report);
                }
                _ => {}
            }
        }
        let _ = frame;
    }
}

impl eframe::App for PhotoPlannerApp {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.poll_background(frame);

        let (sun_az, sun_el) = compute_sun(self.lat, self.lon, &self.date_str, self.local_hour);
        let base_visual = self
            .weather_report
            .as_ref()
            .map(|r| r.verdict.visual_state)
            .unwrap_or_default();
        let active_visual = self
            .weather_override
            .visual_state_override(base_visual, self.center_elev_m);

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
                    weather: active_visual,
                };
                self.renderer
                    .render_frame(&self.device, &self.queue, &self.camera, &params);

                if let Some(tid) = self.tex_id {
                    let resp = ui.add(
                        egui::Image::new(egui::load::SizedTexture::new(tid, avail))
                            .sense(egui::Sense::click_and_drag()),
                    );
                    if resp.dragged_by(egui::PointerButton::Primary) {
                        let d = resp.drag_delta();
                        self.camera.orbit_drag(d.x, d.y);
                    }
                    if resp.dragged_by(egui::PointerButton::Secondary)
                        || resp.dragged_by(egui::PointerButton::Middle)
                    {
                        let d = resp.drag_delta();
                        self.camera.pan_drag(d.x, d.y);
                    }
                    if resp.hovered() {
                        let scroll = ctx.input(|i| i.smooth_scroll_delta.y);
                        if scroll.abs() > 0.1 {
                            self.camera.zoom(scroll);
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
            &mut self.camera,
            self.weather_report.as_ref(),
            self.weather_loading,
            self.terrain_loading,
            self.tree_count,
        );

        if let Some(preset) = actions.switch_preset {
            self.start_location_load(preset.lat, preset.lon, Some(preset));
        } else if let Some((la, lo)) = actions.switch_custom {
            self.start_location_load(la, lo, None);
        } else if actions.refresh_weather {
            self.start_location_load(self.lat, self.lon, None);
        }
        if let Some(jh) = actions.jump_hour {
            self.local_hour = jh;
        }

        // Smooth continuous animation when rain/snow/clouds or loading are active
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
