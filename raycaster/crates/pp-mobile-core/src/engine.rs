//! Platform-agnostic LightFinder Mobile 3D Engine (`MobileEngine`).
//!
//! Owns `PhotoRenderer`, `SceneCamera`, touch gesture physics, timeline/ephemeris math,
//! background terrain/weather/cloud/trail loaders, and dirty-checked rendering for
//! both iOS (`CAMetalLayer` + SwiftUI) and Android (`ANativeWindow` + Jetpack Compose).

use crate::presets::{builtin_presets, find_preset_by_slug, MobileLandmarkPreset};
use crate::state::{
    MobileCameraMode, MobileDayLightWindow, MobileEngineConfig, MobileForecastSummary,
    MobileHazardBadge, MobilePipelineStatus, MobilePlaceResult, MobileQuantile, MobileSpotPick,
    MobileStateSnapshot, MobileSurfaceStyle, MobileWeatherOverride,
};
use crate::surface::MobileGpuContext;
use anyhow::Result;
use chrono::{Duration as ChronoDuration, NaiveDate, TimeZone, Utc};
use glam::Vec3;
use pp_atmosphere::{GRID_NX, GRID_NY, GRID_NZ};
use pp_render::{
    build_city_landmarks_mesh, build_fast_elevation_scene_data,
    build_fluid_cloud_volume_with_sounding, build_streamed_terrain_scene_data,
    fetch_osm_buildings_cached, open_terrain_for_location, CameraMode, FrameParams, PhotoRenderer,
    SceneCamera, SurfaceStyle, TerrainSceneData, TilePyramidCache, TileSourceConfig,
    DEFAULT_TERRAIN_SPAN_M,
};
use pp_solar::{
    best_milky_way_hour_for_date, galactic_frame_world_axes, lunar_position, solar_position,
};
use pp_terrain::{meters_per_deg_lon, METERS_PER_DEG_LAT};
use pp_trails::{discover_routes_for_location, open_default_recreation_db};
use pp_weather::{
    api_client::{fetch_forecast_from_api, fetch_geocode_from_api},
    geocode::search_places,
    ActionableVerdict, ForecastQuantile, HazardSeverity, LightPhase, SunsetQualityGrade,
    WeatherEngine, WeatherReport, WeatherVisualState,
};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::time::Instant;

enum BackgroundMsg {
    TerrainReady {
        gen: u64,
        scene: Arc<TerrainSceneData>,
        landmarks: Vec<pp_render::LandmarkVertex>,
        is_upgrade: bool,
    },
    WeatherTier1 {
        gen: u64,
        report: WeatherReport,
    },
    WeatherTier2 {
        gen: u64,
        report: WeatherReport,
    },
    CloudsReady {
        gen: u64,
        rgba: Vec<u8>,
        domain_m: f32,
        z_base_m: f32,
        z_top_m: f32,
    },
    TrailsReady {
        gen: u64,
        verts: Vec<pp_render::TrailVertex>,
        count: usize,
    },
    LoadStatus {
        gen: u64,
        label: String,
    },
}

pub struct MobileEngine {
    gpu: MobileGpuContext,
    renderer: PhotoRenderer,
    camera: SceneCamera,

    config: MobileEngineConfig,
    cache_dir: PathBuf,
    tile_cache: Arc<TilePyramidCache>,

    // Active location & scene state
    location_slug: String,
    location_name: String,
    location_region: String,
    lat: f64,
    lon: f64,
    center_elev_m: f32,
    span_m: f64,

    // Time & ephemeris
    date_str: String,
    local_hour: f32,
    sunrise_golden_hour: f32,
    sunset_golden_hour: f32,
    best_astro_hour: f32,
    time_sec: f32,
    timelapse_playing: bool,

    // Visual toggles & weather state
    surface_style: MobileSurfaceStyle,
    weather_override: MobileWeatherOverride,
    quantile: MobileQuantile,
    show_volumetric_clouds: bool,
    show_light_rays: bool,
    show_trails: bool,
    show_trees: bool,
    show_precip: bool,

    // Loaded domain objects
    terrain_scene: Option<Arc<TerrainSceneData>>,
    weather_report: Option<WeatherReport>,
    picked_spot: Option<MobileSpotPick>,

    // Gesture & render dirty tracking
    grab_anchor: Option<Vec3>,
    dirty: bool,
    generation: u64,
    pipeline: MobilePipelineStatus,
    rx: Receiver<BackgroundMsg>,
    tx: mpsc::Sender<BackgroundMsg>,
}

impl MobileEngine {
    /// Creates a headless engine (no native window surface) for automated tests & PNG QA.
    pub fn new_headless(config: MobileEngineConfig) -> Result<Self> {
        let gpu = MobileGpuContext::new_headless()?;
        Self::from_gpu(gpu, config)
    }

    /// Creates a live engine attached to an iOS/macOS `CAMetalLayer *`.
    ///
    /// # Safety
    /// `metal_layer_ptr` must be a valid `CAMetalLayer *` that outlives this engine.
    pub unsafe fn new_metal_layer(
        metal_layer_ptr: *mut std::ffi::c_void,
        config: MobileEngineConfig,
    ) -> Result<Self> {
        let gpu = MobileGpuContext::new_metal_layer(metal_layer_ptr, config.width, config.height)?;
        Self::from_gpu(gpu, config)
    }

    /// Creates a live engine attached to an Android `ANativeWindow *` (Vulkan).
    ///
    /// # Safety
    /// `android_window_ptr` must be a valid `ANativeWindow *` that outlives this engine.
    pub unsafe fn new_android_window(
        android_window_ptr: *mut std::ffi::c_void,
        config: MobileEngineConfig,
    ) -> Result<Self> {
        let gpu =
            MobileGpuContext::new_android_window(android_window_ptr, config.width, config.height)?;
        Self::from_gpu(gpu, config)
    }

    fn from_gpu(gpu: MobileGpuContext, config: MobileEngineConfig) -> Result<Self> {
        let width = config.width.max(64);
        let height = config.height.max(64);
        let renderer = PhotoRenderer::new(&gpu.device, &gpu.queue, width, height);

        let cache_dir = resolve_cache_dir(&config.cache_dir);
        let _ = std::fs::create_dir_all(&cache_dir);
        // Ensure all shared desktop crates (3DEP, SRTM, tiles, trails, weather) write inside
        // the writable iOS/Android app sandbox cache instead of relative paths.
        std::env::set_var("PHOTOPLANNER_CACHE_DIR", &cache_dir);

        let mut tile_cfg = TileSourceConfig::default();
        tile_cfg.cache_dir = cache_dir.join("tiles");
        if let Some(ref api) = config.api_base_url {
            let trimmed = api.trim().trim_end_matches('/');
            if !trimmed.is_empty() {
                tile_cfg.elevation_url_template =
                    format!("{}/v1/tiles/elevation/{{z}}/{{x}}/{{y}}", trimmed);
                tile_cfg.imagery_url_template =
                    format!("{}/v1/tiles/imagery/{{z}}/{{x}}/{{y}}", trimmed);
                tile_cfg.source_label = format!("LightFinder Edge ({})", trimmed);
            }
        }
        let tile_cache = Arc::new(TilePyramidCache::new(tile_cfg));

        let preset = find_preset_by_slug(&config.initial_slug);
        let date_str = Utc::now().format("%Y-%m-%d").to_string();
        let (sr_h, ss_h) = compute_solar_golden_hours(preset.lat, preset.lon, &date_str, None);
        let astro_h = best_milky_way_hour_for_date(
            preset.lat,
            preset.lon,
            &date_str,
            approx_utc_offset_secs(preset.lon),
        )
        .0;

        let aspect = width as f32 / height.max(1) as f32;
        let mut camera = preset.default_camera(preset.elev_m as f32);
        camera.distance_m = (camera.distance_m * portrait_distance_scale(aspect)).clamp(1200.0, 26_000.0);
        let initial_hour = if preset.slug == "grand-teton" {
            sr_h
        } else {
            ss_h
        };
        let span_m = if config.span_km > 4.0 {
            (config.span_km * 1000.0).clamp(8_000.0, 88_000.0)
        } else {
            DEFAULT_TERRAIN_SPAN_M
        };

        let (tx, rx) = mpsc::channel();
        let mut engine = Self {
            gpu,
            renderer,
            camera,
            config,
            cache_dir,
            tile_cache,
            location_slug: preset.slug.clone(),
            location_name: preset.name.clone(),
            location_region: preset.region.clone(),
            lat: preset.lat,
            lon: preset.lon,
            center_elev_m: preset.elev_m as f32,
            span_m,
            date_str,
            local_hour: initial_hour,
            sunrise_golden_hour: sr_h,
            sunset_golden_hour: ss_h,
            best_astro_hour: astro_h,
            time_sec: 0.0,
            timelapse_playing: false,
            surface_style: MobileSurfaceStyle::Photoreal,
            weather_override: MobileWeatherOverride::Live,
            quantile: MobileQuantile::P50,
            show_volumetric_clouds: true,
            show_light_rays: true,
            show_trails: true,
            show_trees: true,
            show_precip: true,
            terrain_scene: None,
            weather_report: None,
            picked_spot: None,
            grab_anchor: None,
            dirty: true,
            generation: 1,
            pipeline: MobilePipelineStatus {
                terrain_ready: false,
                weather_tier: 0,
                clouds_ready: false,
                trails_count: 0,
                status_label: format!("Loading {}…", preset.name),
                is_loading: true,
            },
            rx,
            tx,
        };

        if engine.config.enable_network {
            engine.spawn_location_pipeline();
        } else {
            engine.pipeline.is_loading = false;
            engine.pipeline.status_label = "Offline Ready".into();
        }

        Ok(engine)
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        let w = width.max(64);
        let h = height.max(64);
        let r_changed = self.renderer.resize(&self.gpu.device, w, h);
        let s_changed = self.gpu.resize_surface(w, h);
        if r_changed || s_changed {
            self.dirty = true;
        }
    }

    pub fn viewport_size(&self) -> (u32, u32) {
        (self.renderer.width, self.renderer.height)
    }

    fn viewport_aspect(&self) -> f32 {
        self.renderer.width as f32 / self.renderer.height.max(1) as f32
    }

    // -------------------------------------------------------------------------
    // Location, Presets & Place Search
    // -------------------------------------------------------------------------

    pub fn select_preset(&mut self, slug: &str) {
        let preset = find_preset_by_slug(slug);
        self.apply_new_location(
            preset.slug.clone(),
            preset.name.clone(),
            preset.region.clone(),
            preset.lat,
            preset.lon,
            preset.elev_m,
            Some(&preset),
        );
    }

    pub fn select_location(
        &mut self,
        name: String,
        region: String,
        lat: f64,
        lon: f64,
        elev_m: f64,
    ) {
        let slug = name
            .to_lowercase()
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
            .collect::<String>();
        self.apply_new_location(slug, name, region, lat, lon, elev_m, None);
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_new_location(
        &mut self,
        slug: String,
        name: String,
        region: String,
        lat: f64,
        lon: f64,
        elev_m: f64,
        preset: Option<&MobileLandmarkPreset>,
    ) {
        self.generation = self.generation.wrapping_add(1);
        self.location_slug = slug;
        self.location_name = name.clone();
        self.location_region = region;
        self.lat = lat.clamp(-85.0, 85.0);
        self.lon = lon.clamp(-180.0, 180.0);
        self.center_elev_m = elev_m as f32;
        self.picked_spot = None;
        self.grab_anchor = None;
        self.weather_report = None;
        self.terrain_scene = None;

        let (sr_h, ss_h) = compute_solar_golden_hours(self.lat, self.lon, &self.date_str, None);
        self.sunrise_golden_hour = sr_h;
        self.sunset_golden_hour = ss_h;
        self.best_astro_hour = best_milky_way_hour_for_date(
            self.lat,
            self.lon,
            &self.date_str,
            approx_utc_offset_secs(self.lon),
        )
        .0;

        let aspect = self.viewport_aspect();
        let p_scale = portrait_distance_scale(aspect);
        if let Some(p) = preset {
            self.camera = p.default_camera(self.center_elev_m);
            self.camera.distance_m = (self.camera.distance_m * p_scale).clamp(1200.0, 26_000.0);
            self.local_hour = if p.slug == "grand-teton" { sr_h } else { ss_h };
        } else {
            self.camera = SceneCamera::default();
            self.camera.mode = CameraMode::Orbit;
            self.camera.target = Vec3::new(0.0, self.center_elev_m - 80.0, 0.0);
            self.camera.yaw_deg = 210.0;
            self.camera.pitch_deg = 18.0;
            self.camera.distance_m = (5200.0 * p_scale).clamp(1200.0, 26_000.0);
            self.camera.eye_pos = Vec3::new(-2400.0, self.center_elev_m + 60.0, 2000.0);
            self.local_hour = ss_h;
        }

        self.pipeline = MobilePipelineStatus {
            terrain_ready: false,
            weather_tier: 0,
            clouds_ready: false,
            trails_count: 0,
            status_label: format!("Streaming {}…", name),
            is_loading: self.config.enable_network,
        };
        self.dirty = true;

        if self.config.enable_network {
            self.spawn_location_pipeline();
        }
    }

    pub fn search_places(&self, query: &str) -> Vec<MobilePlaceResult> {
        let q = query.trim();
        if q.len() < 2 {
            return Vec::new();
        }
        let raw = if let Some(ref api) = self.config.api_base_url {
            fetch_geocode_from_api(api, q)
                .ok()
                .unwrap_or_else(|| search_places(q, &self.cache_dir).unwrap_or_default())
        } else {
            search_places(q, &self.cache_dir).unwrap_or_default()
        };
        raw.into_iter()
            .map(|r| {
                let mut parts = Vec::new();
                if !r.admin1.is_empty() {
                    parts.push(r.admin1);
                }
                if !r.country.is_empty() && r.country != "United States" {
                    parts.push(r.country);
                }
                MobilePlaceResult {
                    name: r.name,
                    subtitle: parts.join(", "),
                    lat: r.lat,
                    lon: r.lon,
                    elev_m: r.elevation_m,
                }
            })
            .collect()
    }

    // -------------------------------------------------------------------------
    // Touch Gestures & Camera Physics (Shared by iOS UIKit & Android Compose)
    // -------------------------------------------------------------------------

    pub fn begin_pan(&mut self, uv_x: f32, uv_y: f32) {
        self.grab_anchor = None;
        if !matches!(self.camera.mode, CameraMode::Orbit | CameraMode::Map2D) {
            return;
        }
        let (orig, dir) = self.camera.screen_ray(uv_x, uv_y, self.viewport_aspect());
        if let Some(ref scene) = self.terrain_scene {
            if let Some(hit) = scene.raycast_world(orig, dir) {
                self.grab_anchor = Some(Vec3::new(hit.east_m, hit.elev_m, -hit.north_m));
                return;
            }
        }
        if let Some(pt) = SceneCamera::intersect_horizontal_plane(orig, dir, self.camera.target.y) {
            self.grab_anchor = Some(pt);
        }
    }

    pub fn update_pan(&mut self, uv_x: f32, uv_y: f32, dx_px: f32, dy_px: f32) {
        match self.camera.mode {
            CameraMode::Orbit | CameraMode::Map2D => {
                if let Some(anchor) = self.grab_anchor {
                    if self
                        .camera
                        .grab_pan_to_ray(anchor, uv_x, uv_y, self.viewport_aspect())
                    {
                        self.dirty = true;
                        return;
                    }
                }
                self.camera.pan_drag(dx_px, dy_px);
                self.dirty = true;
            }
            CameraMode::Viewfinder => {
                // In Lens Viewfinder, 1-finger drag pans look azimuth & upward/downward pitch naturally
                self.camera.orbit_drag(-dx_px * 0.75, -dy_px * 0.75);
                self.dirty = true;
            }
        }
    }

    pub fn end_pan(&mut self) {
        self.grab_anchor = None;
    }

    /// Multiplicative pinch zoom centered at screen center `(0.5, 0.5)`.
    pub fn apply_pinch_zoom(&mut self, scale_delta: f32) {
        self.apply_pinch_zoom_at(scale_delta, 0.5, 0.5);
    }

    /// Cursor / pinch-center anchored multiplicative zoom (`scale_delta > 1.0` zooms in, `< 1.0` zooms out).
    /// Locks the 3D terrain point under `(uv_x, uv_y)` directly beneath the cursor/fingers while zooming.
    pub fn apply_pinch_zoom_at(&mut self, scale_delta: f32, uv_x: f32, uv_y: f32) {
        if !scale_delta.is_finite() || scale_delta <= 0.05 {
            return;
        }
        let u = uv_x.clamp(0.0, 1.0);
        let v = uv_y.clamp(0.0, 1.0);
        match self.camera.mode {
            CameraMode::Orbit | CameraMode::Map2D => {
                let aspect = self.viewport_aspect();
                let anchor = self.raycast_or_plane_anchor(u, v, aspect);
                let clamped_scale = scale_delta.clamp(0.35, 2.8);
                let next = (self.camera.distance_m / clamped_scale).clamp(450.0, 58_000.0);
                if (next - self.camera.distance_m).abs() > 0.25 {
                    self.camera.distance_m = next;
                    if let Some(pt) = anchor {
                        let _ = self.camera.grab_pan_to_ray(pt, u, v, aspect);
                    }
                    self.clamp_camera_above_terrain();
                    self.dirty = true;
                }
            }
            CameraMode::Viewfinder => {
                let next = (self.camera.focal_length_mm * scale_delta).clamp(14.0, 200.0);
                if (next - self.camera.focal_length_mm).abs() > 0.05 {
                    self.camera.focal_length_mm = next;
                    self.dirty = true;
                }
            }
        }
    }

    fn raycast_or_plane_anchor(&self, uv_x: f32, uv_y: f32, aspect: f32) -> Option<Vec3> {
        let (orig, dir) = self.camera.screen_ray(uv_x, uv_y, aspect);
        if let Some(ref scene) = self.terrain_scene {
            if let Some(hit) = scene.raycast_world(orig, dir) {
                return Some(Vec3::new(hit.east_m, hit.elev_m, -hit.north_m));
            }
        }
        SceneCamera::intersect_horizontal_plane(orig, dir, self.camera.target.y)
    }

    fn clamp_camera_above_terrain(&mut self) {
        if let Some(ref scene) = self.terrain_scene {
            let eye = self.camera.eye_position();
            let ground = scene.sample_elev_m(eye.x as f64, -eye.z as f64);
            self.camera.clamp_above_terrain(ground);
        }
    }

    /// Two-finger gesture: clockwise twist rotates scene clockwise (`yaw -= rotation_delta_deg`),
    /// vertical drag tilts 3D pitch, horizontal drag orbits azimuth smoothly.
    pub fn apply_two_finger_orbit(&mut self, dx_px: f32, dy_px: f32, rotation_delta_deg: f32) {
        match self.camera.mode {
            CameraMode::Orbit => {
                if rotation_delta_deg.abs() > 0.001 {
                    self.camera.yaw_deg =
                        (self.camera.yaw_deg - rotation_delta_deg).rem_euclid(360.0);
                }
                if dx_px.abs() > 0.01 {
                    self.camera.yaw_deg =
                        (self.camera.yaw_deg - dx_px * 0.35).rem_euclid(360.0);
                }
                if dy_px.abs() > 0.01 {
                    self.camera.pitch_deg =
                        (self.camera.pitch_deg + dy_px * 0.30).clamp(-22.0, 84.0);
                }
                self.clamp_camera_above_terrain();
                self.dirty = true;
            }
            CameraMode::Map2D => {
                if rotation_delta_deg.abs() > 0.001 {
                    self.camera.yaw_deg =
                        (self.camera.yaw_deg - rotation_delta_deg).rem_euclid(360.0);
                    self.dirty = true;
                } else if dx_px.abs() > 0.01 {
                    self.camera.yaw_deg =
                        (self.camera.yaw_deg - dx_px * 0.32).rem_euclid(360.0);
                    self.dirty = true;
                }
            }
            CameraMode::Viewfinder => {
                self.camera.orbit_drag(-dx_px * 0.5, -dy_px * 0.5);
                self.dirty = true;
            }
        }
    }

    /// Tap on the 3D viewport: raycasts terrain to inspect elevation/sunlight & optionally drop tripod.
    pub fn tap_screen(&mut self, uv_x: f32, uv_y: f32, enter_viewfinder: bool) -> Option<MobileSpotPick> {
        let scene = self.terrain_scene.as_ref()?.clone();
        let (orig, dir) = self.camera.screen_ray(uv_x, uv_y, self.viewport_aspect());
        let hit = scene.raycast_world(orig, dir)?;

        let (sun_az, sun_el) = self.current_sun_angles();
        let is_sunlit = scene.is_point_sunlit(hit.lat, hit.lon, sun_az, sun_el);
        let dist_m = hit.east_m.hypot(hit.north_m);
        // Bearing from picked point toward center subject (0, 0)
        let to_east = -hit.east_m;
        let to_north = -hit.north_m;
        let bearing_deg = to_east.atan2(to_north).to_degrees().rem_euclid(360.0);

        let pick = MobileSpotPick {
            lat: hit.lat,
            lon: hit.lon,
            elev_m: hit.elev_m,
            elev_ft: hit.elev_m * 3.28084,
            slope_deg: hit.slope_deg,
            distance_to_subject_km: dist_m / 1000.0,
            bearing_to_subject_deg: bearing_deg,
            is_sunlit,
            label: format!(
                "{:.0} ft · {:.1} km from {}",
                hit.elev_m * 3.28084,
                dist_m / 1000.0,
                self.location_name
            ),
        };
        self.picked_spot = Some(pick.clone());

        if enter_viewfinder {
            self.stand_tripod_at(hit.east_m, hit.north_m, hit.elev_m);
        }
        self.dirty = true;
        Some(pick)
    }

    pub fn double_tap_screen(&mut self, uv_x: f32, uv_y: f32) {
        match self.camera.mode {
            CameraMode::Orbit | CameraMode::Map2D => {
                if let Some(ref scene) = self.terrain_scene {
                    let (orig, dir) = self.camera.screen_ray(uv_x, uv_y, self.viewport_aspect());
                    if let Some(hit) = scene.raycast_world(orig, dir) {
                        self.camera.target = Vec3::new(hit.east_m, hit.elev_m, -hit.north_m);
                    }
                }
                self.camera.distance_m = (self.camera.distance_m * 0.62).clamp(600.0, 48_000.0);
                self.dirty = true;
            }
            CameraMode::Viewfinder => {
                self.camera.focal_length_mm = 35.0;
                self.dirty = true;
            }
        }
    }

    /// Places the virtual tripod 1.7 m above the currently picked spot and enters Lens Viewfinder mode.
    pub fn place_tripod_at_picked_spot(&mut self) -> bool {
        let Some(pick) = self.picked_spot.clone() else {
            return false;
        };
        let m_per_lon = meters_per_deg_lon(self.lat);
        let east_m = ((pick.lon - self.lon) * m_per_lon) as f32;
        let north_m = ((pick.lat - self.lat) * METERS_PER_DEG_LAT) as f32;
        self.stand_tripod_at(east_m, north_m, pick.elev_m);
        true
    }

    fn stand_tripod_at(&mut self, east_m: f32, north_m: f32, elev_m: f32) {
        let eye = Vec3::new(east_m, elev_m + 1.7, -north_m);
        let subject = Vec3::new(0.0, self.center_elev_m, 0.0);
        let delta = subject - eye;
        let horiz = delta.x.hypot(-delta.z).max(1.0);
        let az = delta.x.atan2(-delta.z).to_degrees().rem_euclid(360.0);
        let pitch = delta.y.atan2(horiz).to_degrees().clamp(-35.0, 65.0);

        self.camera.eye_pos = eye;
        self.camera.look_az_deg = az;
        self.camera.look_pitch_deg = pitch;
        self.camera.set_mode(CameraMode::Viewfinder);
        self.dirty = true;
    }

    /// Live device compass/gyroscope input (iOS CoreMotion / Android SensorManager) for Lens mode.
    pub fn set_device_attitude(&mut self, heading_deg: f32, pitch_deg: f32) {
        if self.camera.mode == CameraMode::Viewfinder {
            self.camera.look_az_deg = heading_deg.rem_euclid(360.0);
            self.camera.look_pitch_deg = pitch_deg.clamp(-75.0, 85.0);
            self.dirty = true;
        }
    }

    pub fn clear_picked_spot(&mut self) {
        self.picked_spot = None;
        self.dirty = true;
    }

    // -------------------------------------------------------------------------
    // Camera, Lens, Time, & Visual Controls
    // -------------------------------------------------------------------------

    pub fn set_camera_mode(&mut self, mode: MobileCameraMode) {
        let next: CameraMode = mode.into();
        if next == CameraMode::Viewfinder && self.camera.mode != CameraMode::Viewfinder {
            // If user hasn't picked a custom tripod yet, place tripod at current camera eye clamped above terrain
            let cur_eye = self.camera.eye_position();
            let mut ground_y = self.center_elev_m - 120.0;
            if let Some(ref scene) = self.terrain_scene {
                ground_y = scene.sample_elev_m(cur_eye.x as f64, -cur_eye.z as f64);
            }
            let east_m = cur_eye.x.clamp(-9_500.0, 9_500.0);
            let north_m = (-cur_eye.z).clamp(-9_500.0, 9_500.0);
            if self.picked_spot.is_none() {
                self.stand_tripod_at(east_m, north_m, ground_y);
                return;
            }
        }
        self.camera.set_mode(next);
        self.dirty = true;
    }

    pub fn reset_north_up(&mut self) {
        self.camera.reset_north_up();
        self.dirty = true;
    }

    pub fn set_focal_length_mm(&mut self, mm: f32) {
        let clamped = mm.clamp(14.0, 200.0);
        if (clamped - self.camera.focal_length_mm).abs() > 0.01 {
            self.camera.focal_length_mm = clamped;
            self.dirty = true;
        }
    }

    pub fn set_local_hour(&mut self, hour: f32) {
        let clamped = hour.clamp(0.0, 23.95);
        if (clamped - self.local_hour).abs() > 0.001 {
            self.local_hour = clamped;
            self.dirty = true;
        }
    }

    pub fn set_date(&mut self, date_str: &str) {
        if NaiveDate::parse_from_str(date_str, "%Y-%m-%d").is_ok() && date_str != self.date_str {
            self.date_str = date_str.to_string();
            let utc_off = self.weather_report.as_ref().map(|r| r.utc_offset_seconds);
            let (sr_h, ss_h) = compute_solar_golden_hours(self.lat, self.lon, &self.date_str, utc_off);
            self.sunrise_golden_hour = sr_h;
            self.sunset_golden_hour = ss_h;
            self.best_astro_hour = best_milky_way_hour_for_date(
                self.lat,
                self.lon,
                &self.date_str,
                utc_off.unwrap_or_else(|| approx_utc_offset_secs(self.lon)),
            )
            .0;
            self.dirty = true;
            if self.config.enable_network {
                self.spawn_weather_refresh();
            }
        }
    }

    pub fn step_date(&mut self, delta_days: i32) {
        let base = NaiveDate::parse_from_str(&self.date_str, "%Y-%m-%d")
            .unwrap_or_else(|_| Utc::now().date_naive());
        let next = base + ChronoDuration::days(delta_days as i64);
        self.set_date(&next.format("%Y-%m-%d").to_string());
    }

    pub fn jump_to_sunrise_golden(&mut self) {
        self.timelapse_playing = false;
        self.local_hour = self.sunrise_golden_hour;
        self.dirty = true;
    }

    pub fn jump_to_sunset_golden(&mut self) {
        self.timelapse_playing = false;
        self.local_hour = self.sunset_golden_hour;
        self.dirty = true;
    }

    pub fn jump_to_best_astro(&mut self) {
        self.timelapse_playing = false;
        self.local_hour = self.best_astro_hour;
        self.dirty = true;
    }

    pub fn set_timelapse_playing(&mut self, playing: bool) {
        self.timelapse_playing = playing;
        self.dirty = true;
    }

    pub fn set_surface_style(&mut self, style: MobileSurfaceStyle) {
        if self.surface_style != style {
            self.surface_style = style;
            self.dirty = true;
        }
    }

    pub fn set_weather_override(&mut self, ov: MobileWeatherOverride) {
        if self.weather_override != ov {
            self.weather_override = ov;
            self.dirty = true;
            self.spawn_cloud_rebuild();
        }
    }

    pub fn set_quantile(&mut self, q: MobileQuantile) {
        if self.quantile != q {
            self.quantile = q;
            self.dirty = true;
            self.spawn_cloud_rebuild();
        }
    }

    pub fn set_layer_toggles(
        &mut self,
        show_clouds: bool,
        show_light_rays: bool,
        show_trails: bool,
        show_trees: bool,
        show_precip: bool,
    ) {
        self.show_volumetric_clouds = show_clouds;
        self.show_light_rays = show_light_rays;
        self.show_trails = show_trails;
        self.show_trees = show_trees;
        self.show_precip = show_precip;
        self.dirty = true;
    }

    // -------------------------------------------------------------------------
    // Frame Tick, Background Sync & Dirty-Checked GPU Render
    // -------------------------------------------------------------------------

    /// Drains background terrain/weather/cloud/trail completions and advances timelapse if playing.
    /// Returns `true` if UI state changed (so SwiftUI/Compose can refresh its HUD bindings).
    pub fn tick(&mut self, dt_secs: f32) -> bool {
        let mut state_changed = self.poll_background_jobs();

        let clamped_dt = dt_secs.clamp(0.0, 0.25);
        if self.timelapse_playing {
            self.local_hour = (self.local_hour + clamped_dt * 1.15) % 24.0;
            self.time_sec += clamped_dt;
            self.dirty = true;
            state_changed = true;
        } else if self.needs_weather_animation() {
            self.time_sec += clamped_dt;
            self.dirty = true;
        }

        state_changed
    }

    fn needs_weather_animation(&self) -> bool {
        if !self.show_precip {
            return false;
        }
        let vis = self.active_visual_state();
        vis.rain_intensity > 0.05 || vis.snow_intensity > 0.05
    }

    /// Renders and presents to the native Metal/Vulkan surface ONLY when scene state is dirty.
    /// Returns `true` if a GPU frame was rendered and presented.
    pub fn render_if_needed(&mut self) -> Result<bool> {
        if !self.dirty {
            return Ok(false);
        }
        let params = self.build_frame_params();
        self.renderer
            .render_frame(&self.gpu.device, &self.gpu.queue, &self.camera, &params);
        let presented = self.gpu.present(&self.renderer.color_view)?;
        if presented {
            self.dirty = false;
        }
        Ok(presented)
    }

    /// Forces a single offscreen frame render and saves PNG to `out_path` (used by automated QA).
    pub fn render_to_png(&mut self, out_path: &Path) -> Result<()> {
        let params = self.build_frame_params();
        self.renderer
            .render_frame(&self.gpu.device, &self.gpu.queue, &self.camera, &params);
        self.renderer
            .save_current_frame_png(&self.gpu.device, &self.gpu.queue, out_path)?;
        self.dirty = false;
        Ok(())
    }

    fn poll_background_jobs(&mut self) -> bool {
        let mut changed = false;
        while let Ok(msg) = self.rx.try_recv() {
            match msg {
                BackgroundMsg::TerrainReady {
                    gen,
                    scene,
                    landmarks,
                    is_upgrade,
                } if gen == self.generation => {
                    let was_ready = self.pipeline.terrain_ready;
                    self.center_elev_m = scene.center_elev_m;
                    if !was_ready && self.camera.mode == CameraMode::Orbit {
                        self.camera.target.y = scene.center_elev_m - 120.0;
                    }
                    self.renderer
                        .upload_terrain_scene(&self.gpu.device, &self.gpu.queue, &scene);
                    if !landmarks.is_empty() {
                        self.renderer.upload_landmarks(&self.gpu.device, &landmarks);
                    }
                    self.terrain_scene = Some(scene.clone());
                    self.clamp_camera_above_terrain();
                    self.pipeline.terrain_ready = true;
                    self.refresh_pipeline_status();
                    if !was_ready || !is_upgrade {
                        self.spawn_cloud_rebuild();
                        self.spawn_trails_load(scene);
                    }
                    self.dirty = true;
                    changed = true;
                }
                BackgroundMsg::WeatherTier1 { gen, report } if gen == self.generation => {
                    self.apply_weather_report(report, 1);
                    changed = true;
                }
                BackgroundMsg::WeatherTier2 { gen, report } if gen == self.generation => {
                    self.apply_weather_report(report, 2);
                    changed = true;
                }
                BackgroundMsg::CloudsReady {
                    gen,
                    rgba,
                    domain_m,
                    z_base_m,
                    z_top_m,
                } if gen == self.generation => {
                    self.renderer.upload_cloud_volume(
                        &self.gpu.device,
                        &self.gpu.queue,
                        &rgba,
                        GRID_NX as u32,
                        GRID_NY as u32,
                        GRID_NZ as u32,
                        domain_m,
                        z_base_m,
                        z_top_m,
                    );
                    self.pipeline.clouds_ready = true;
                    self.refresh_pipeline_status();
                    self.dirty = true;
                    changed = true;
                }
                BackgroundMsg::TrailsReady { gen, verts, count } if gen == self.generation => {
                    if !verts.is_empty() {
                        self.renderer.upload_trails(&self.gpu.device, &verts);
                    }
                    self.pipeline.trails_count = count;
                    self.refresh_pipeline_status();
                    self.dirty = true;
                    changed = true;
                }
                BackgroundMsg::LoadStatus { gen, label } if gen == self.generation => {
                    self.pipeline.status_label = label;
                    changed = true;
                }
                _ => {}
            }
        }
        changed
    }

    fn apply_weather_report(&mut self, report: WeatherReport, tier: u8) {
        if let Some(ref lut) = report.corridor_lut {
            self.renderer
                .upload_corridor_lut(&self.gpu.device, &self.gpu.queue, lut);
        }
        if let Some(ref slab) = report.corridor_slab {
            self.renderer
                .upload_corridor_slab(&self.gpu.device, &self.gpu.queue, slab);
        }
        let (sr_h, ss_h) = compute_solar_golden_hours(
            self.lat,
            self.lon,
            &self.date_str,
            Some(report.utc_offset_seconds),
        );
        self.sunrise_golden_hour = sr_h;
        self.sunset_golden_hour = ss_h;
        self.best_astro_hour = best_milky_way_hour_for_date(
            self.lat,
            self.lon,
            &self.date_str,
            report.utc_offset_seconds,
        )
        .0;

        self.weather_report = Some(report);
        self.pipeline.weather_tier = self.pipeline.weather_tier.max(tier);
        self.refresh_pipeline_status();
        self.spawn_cloud_rebuild();
        self.dirty = true;
    }

    fn refresh_pipeline_status(&mut self) {
        if !self.pipeline.terrain_ready {
            self.pipeline.is_loading = true;
            self.pipeline.status_label = format!("Streaming 3D terrain for {}…", self.location_name);
        } else if self.pipeline.weather_tier == 0 {
            self.pipeline.is_loading = true;
            self.pipeline.status_label = "Fetching NWS + Open-Meteo corridor…".into();
        } else if !self.pipeline.clouds_ready {
            self.pipeline.is_loading = true;
            self.pipeline.status_label = "Synthesizing 3D volumetric clouds…".into();
        } else if self.pipeline.weather_tier < 2 {
            self.pipeline.is_loading = false;
            self.pipeline.status_label = "Live (Upgrading HRRR 3 km…)".into();
        } else {
            self.pipeline.is_loading = false;
            self.pipeline.status_label = "Live HRRR 3 km + GOES".into();
        }
    }

    // -------------------------------------------------------------------------
    // Background Worker Spawners
    // -------------------------------------------------------------------------

    fn spawn_location_pipeline(&self) {
        let gen = self.generation;
        let lat = self.lat;
        let lon = self.lon;
        let span_m = self.span_m;
        let tile_cache = Arc::clone(&self.tile_cache);
        let srtm_dir = self.cache_dir.join("srtm");
        let tx = self.tx.clone();

        // 2-Stage Progressive 3D Terrain Streaming:
        // Stage 1 (<1s): Fast z11 AWS Terrarium elevation only -> renders full 3D mountains,
        //   compute shadows, trees & light rays immediately without waiting on satellite imagery.
        // Stage 2 (background): Upgrades to z12 elevation + HD USGS NAIP / ESRI satellite orthoimagery.
        spawn_mobile_worker("lf-terrain", move || {
            let t0 = Instant::now();
            let _ = tx.send(BackgroundMsg::LoadStatus {
                gen,
                label: "Streaming 3D elevation…".into(),
            });

            if let Some(fast_scene) =
                build_fast_elevation_scene_data(lat, lon, span_m, &tile_cache)
            {
                eprintln!(
                    "[pp-mobile-core] Stage-1 fast 3D elevation ready in {} ms (elev {:.0}..{:.0} m)",
                    t0.elapsed().as_millis(),
                    fast_scene.min_elev_m,
                    fast_scene.max_elev_m
                );
                let fast_arc = Arc::new(fast_scene);
                let _ = tx.send(BackgroundMsg::TerrainReady {
                    gen,
                    scene: fast_arc,
                    landmarks: Vec::new(),
                    is_upgrade: false,
                });
            }

            // Stage 2: Full HD satellite imagery + z12 elevation (+ SRTM fallback if offline)
            let t1 = Instant::now();
            let mut scene =
                build_streamed_terrain_scene_data(lat, lon, span_m, &tile_cache, None);
            if (scene.max_elev_m - scene.min_elev_m).abs() < 1.0 {
                let terrain = open_terrain_for_location(lat, lon, span_m, &srtm_dir);
                scene = build_streamed_terrain_scene_data(
                    lat,
                    lon,
                    span_m,
                    &tile_cache,
                    Some(&terrain),
                );
            }
            eprintln!(
                "[pp-mobile-core] Stage-2 HD terrain ready in {} ms (live_imagery={}, elev {:.0}..{:.0} m)",
                t1.elapsed().as_millis(),
                scene.imagery.has_live_imagery,
                scene.min_elev_m,
                scene.max_elev_m
            );
            let scene = Arc::new(scene);
            let buildings = if (lat - 37.78).abs() < 0.25 && (lon + 122.45).abs() < 0.25 {
                fetch_osm_buildings_cached(lat, lon, 7_500.0)
            } else {
                Vec::new()
            };
            let landmarks = build_city_landmarks_mesh(&scene, &buildings);
            let _ = tx.send(BackgroundMsg::TerrainReady {
                gen,
                scene,
                landmarks,
                is_upgrade: true,
            });
        });

        self.spawn_weather_refresh();
    }

    fn spawn_weather_refresh(&self) {
        let gen = self.generation;
        let lat = self.lat;
        let lon = self.lon;
        let elev = self.center_elev_m as f64;
        let date_str = self.date_str.clone();
        let hour = (self.local_hour.floor() as usize).min(23);
        let cache_dir = self.cache_dir.clone();
        let srtm_dir = self.cache_dir.join("srtm");
        let span_m = self.span_m;
        let api_base = self.config.api_base_url.clone();
        let tx = self.tx.clone();

        spawn_mobile_worker("lf-weather", move || {
            if let Some(ref api) = api_base {
                if let Ok(rep) = fetch_forecast_from_api(api, lat, lon, elev, &date_str, hour) {
                    let tier = rep.tier.max(1);
                    let msg = if tier >= 2 {
                        BackgroundMsg::WeatherTier2 { gen, report: rep }
                    } else {
                        BackgroundMsg::WeatherTier1 { gen, report: rep }
                    };
                    let _ = tx.send(msg);
                    if tier >= 2 {
                        return;
                    }
                }
            }

            let engine = WeatherEngine::new(cache_dir);
            // Fetch fast Tier-1 forecast immediately (~250ms) before opening SRTM for Tier-2 HRRR
            if let Ok(rep1) = engine.fetch_tier1_fast(lat, lon, elev, &date_str, hour, None) {
                let _ = tx.send(BackgroundMsg::WeatherTier1 {
                    gen,
                    report: rep1.clone(),
                });
                let terrain = open_terrain_for_location(lat, lon, span_m, &srtm_dir);
                let rep2 = engine.upgrade_to_tier2_hrrr(rep1, &terrain);
                let _ = tx.send(BackgroundMsg::WeatherTier2 { gen, report: rep2 });
            }
        });
    }

    fn spawn_cloud_rebuild(&self) {
        let Some(scene) = self.terrain_scene.clone() else {
            return;
        };
        let gen = self.generation;
        let vis = self.active_visual_state();
        let (sun_az, sun_el) = self.current_sun_angles();
        let hour = (self.local_hour.floor() as usize).min(23);
        let sounding = self
            .weather_report
            .as_ref()
            .map(|r| r.tropospheric_levels_for_hour(hour).to_vec())
            .unwrap_or_default();
        let tx = self.tx.clone();

        spawn_mobile_worker("lf-clouds", move || {
            let (solver, _tel) = build_fluid_cloud_volume_with_sounding(
                &scene,
                &vis,
                &sounding,
                sun_az,
                sun_el,
            );
            let _ = tx.send(BackgroundMsg::CloudsReady {
                gen,
                rgba: solver.rgba_volume,
                domain_m: solver.params.domain_xy_m,
                z_base_m: solver.params.z_base_m,
                z_top_m: solver.params.z_top_m,
            });
        });
    }

    fn spawn_trails_load(&self, scene: Arc<TerrainSceneData>) {
        let gen = self.generation;
        let lat = self.lat;
        let lon = self.lon;
        let trails_dir = self.cache_dir.join("trails");
        let _ = std::fs::create_dir_all(&trails_dir);
        let tx = self.tx.clone();

        spawn_mobile_worker("lf-trails", move || {
            let Ok(db) = open_default_recreation_db() else {
                return;
            };
            let routes = discover_routes_for_location(&db, lat, lon, 9.5, None, &trails_dir);
            let count = routes.len();
            let ribbon_inputs: Vec<(Vec<[f64; 2]>, [f32; 4], f32)> = routes
                .into_iter()
                .take(48)
                .filter(|r| r.geometry.len() >= 2)
                .map(|r| (r.geometry, [0.98, 0.76, 0.28, 0.92], 14.0))
                .collect();
            let verts = scene.build_trail_ribbons(&ribbon_inputs);
            let _ = tx.send(BackgroundMsg::TrailsReady { gen, verts, count });
        });
    }

    // -------------------------------------------------------------------------
    // Ephemeris, FrameParams & Snapshot Serialization
    // -------------------------------------------------------------------------

    fn current_utc_offset(&self) -> Option<i32> {
        self.weather_report.as_ref().map(|r| r.utc_offset_seconds)
    }

    fn current_sun_angles(&self) -> (f32, f32) {
        compute_sun(
            self.lat,
            self.lon,
            &self.date_str,
            self.local_hour,
            self.current_utc_offset(),
        )
    }

    fn active_hourly_verdict(&self) -> Option<(pp_weather::HourlySurfacePoint, ActionableVerdict)> {
        let rep = self.weather_report.as_ref()?;
        let hour = (self.local_hour.floor() as usize).min(23);
        Some(rep.verdict_for_hour_with_sat(hour, true))
    }

    fn active_visual_state(&self) -> WeatherVisualState {
        let base = if let Some((_, v)) = self.active_hourly_verdict() {
            let q: ForecastQuantile = self.quantile.into();
            v.visual_state_for_quantile(q)
        } else {
            WeatherVisualState::default()
        };
        self.weather_override.apply(base, self.center_elev_m)
    }

    fn build_frame_params(&self) -> FrameParams {
        let (sun_az, sun_el) = self.current_sun_angles();
        let (moon_dir, moon_illum, gal_c, gal_e, gal_n) = compute_astro_frame(
            self.lat,
            self.lon,
            &self.date_str,
            self.local_hour,
            self.current_utc_offset(),
        );
        let vis = self.active_visual_state();

        let (sky_fire_rgb, alpenglow_fire_boost) = self
            .weather_report
            .as_ref()
            .and_then(|r| r.sky_dome_fire.as_ref())
            .map(|sf| {
                let best_sector = sf.sectors.iter().max_by(|a, b| {
                    a.primary_fire_score
                        .partial_cmp(&b.primary_fire_score)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                let rgb = best_sector
                    .map(|s| s.primary_rgb)
                    .unwrap_or([1.0, 0.44, 0.20]);
                let boost = ((sf.best_fire_score.max(sf.alpenglow_best_score) / 100.0) as f32)
                    .clamp(0.0, 1.0);
                (rgb, boost)
            })
            .unwrap_or(([1.0, 0.44, 0.20], vis.sky_fire_intensity));

        FrameParams {
            sun_azimuth_deg: sun_az,
            sun_elevation_deg: sun_el,
            time_sec: self.time_sec,
            surface_style: SurfaceStyle::from(self.surface_style),
            shadow_depth: 1.24,
            show_trees: self.show_trees,
            show_landmarks: true,
            show_precip: self.show_precip,
            show_trails: self.show_trails,
            show_light_rays: self.show_light_rays,
            light_ray_opacity: 1.0,
            show_volumetric_clouds: self.show_volumetric_clouds,
            composition_cone: None,
            sky_fire_rgb,
            alpenglow_fire_boost,
            moon_dir_world: moon_dir,
            moon_illum_frac: moon_illum,
            gal_center_world: gal_c,
            gal_east_world: gal_e,
            gal_north_world: gal_n,
            weather: vis,
        }
    }

    pub fn snapshot(&self) -> MobileStateSnapshot {
        let (sun_az, sun_el) = self.current_sun_angles();
        let (moon_az, moon_el, moon_illum, moon_phase) = compute_moon(
            self.lat,
            self.lon,
            &self.date_str,
            self.local_hour,
            self.current_utc_offset(),
        );
        let vfov_rad = self.camera.vertical_fov_rad();
        let vfov_deg = vfov_rad.to_degrees();
        let hfov_deg = (2.0 * ((0.5 * vfov_rad).tan() * self.viewport_aspect()).atan()).to_degrees();

        let forecast = self.build_forecast_summary();

        MobileStateSnapshot {
            location_slug: self.location_slug.clone(),
            location_name: self.location_name.clone(),
            location_region: self.location_region.clone(),
            lat: self.lat,
            lon: self.lon,
            center_elev_m: self.center_elev_m,
            date_str: self.date_str.clone(),
            local_hour: self.local_hour,
            sunrise_golden_hour: self.sunrise_golden_hour,
            sunset_golden_hour: self.sunset_golden_hour,
            best_astro_hour: self.best_astro_hour,
            sun_azimuth_deg: sun_az,
            sun_elevation_deg: sun_el,
            moon_azimuth_deg: moon_az,
            moon_elevation_deg: moon_el,
            moon_illum_pct: (moon_illum * 100.0).clamp(0.0, 100.0),
            moon_phase_name: moon_phase,
            camera_mode: self.camera.mode.into(),
            compass_heading_deg: self.camera.compass_heading_deg(),
            camera_pitch_deg: match self.camera.mode {
                CameraMode::Viewfinder => self.camera.look_pitch_deg,
                _ => self.camera.pitch_deg,
            },
            camera_distance_m: self.camera.distance_m,
            focal_length_mm: self.camera.focal_length_mm,
            horizontal_fov_deg: hfov_deg,
            vertical_fov_deg: vfov_deg,
            surface_style: self.surface_style,
            weather_override: self.weather_override,
            quantile: self.quantile,
            show_volumetric_clouds: self.show_volumetric_clouds,
            show_light_rays: self.show_light_rays,
            show_trails: self.show_trails,
            show_trees: self.show_trees,
            show_precip: self.show_precip,
            is_timelapse_playing: self.timelapse_playing,
            pipeline: self.pipeline.clone(),
            forecast,
            picked_spot: self.picked_spot.clone(),
            presets: builtin_presets(),
        }
    }

    fn build_forecast_summary(&self) -> MobileForecastSummary {
        let Some(ref rep) = self.weather_report else {
            return MobileForecastSummary::default();
        };
        let Some((surf, verdict)) = self.active_hourly_verdict() else {
            return MobileForecastSummary::default();
        };
        let prob = &verdict.probabilistic;
        let vis = self.active_visual_state();

        let hazards = verdict
            .hazards
            .iter()
            .map(|h| MobileHazardBadge {
                icon: h.icon.clone(),
                label: h.short_label.clone(),
                detail: h.detail.clone(),
                severity: match h.severity {
                    HazardSeverity::Warning => "warning",
                    HazardSeverity::Advisory => "advisory",
                    HazardSeverity::Info => "info",
                }
                .into(),
            })
            .collect();

        let seven_day_windows = rep
            .seven_day_light_windows
            .iter()
            .map(|w| {
                let cloud_pct = w.local_low_pct.max(w.local_mid_pct).max(w.local_high_pct);
                MobileDayLightWindow {
                    date: w.date_str.clone(),
                    phase: match w.phase {
                        LightPhase::Sunrise => "Sunrise",
                        LightPhase::Sunset => "Sunset",
                    }
                    .into(),
                    local_hour: w.peak_hour_local,
                    quality_score: w.light_score,
                    grade: grade_from_score(w.light_score).into(),
                    summary: w.phenomenon.clone(),
                    cloud_pct,
                    gate_trans_pct: w.horizon_gate_open_pct,
                }
            })
            .collect();

        MobileForecastSummary {
            available: true,
            headline: verdict.headline.clone(),
            brief_line: verdict.brief_line.clone(),
            conditions_pill: verdict.conditions_pill.clone(),
            confidence: verdict.confidence.short_label().into(),
            quality_score: verdict.light_quality_score,
            quality_grade: grade_label(verdict.light_quality_grade).into(),
            quality_summary: verdict.light_quality_summary.clone(),
            p10_score: prob.quality_p10,
            p50_score: prob.quality_p50,
            p90_score: prob.quality_p90,
            cloud_low_pct: surf.cloud_low_pct as f32,
            cloud_mid_pct: surf.cloud_mid_pct as f32,
            cloud_high_pct: surf.cloud_high_pct as f32,
            temp_f: (surf.temp_c * 9.0 / 5.0 + 32.0) as f32,
            wind_mph: (surf.wind_speed_kmh * 0.621_371) as f32,
            precip_mm: surf.precip_mm_hr as f32,
            direct_transmittance_pct: (vis.direct_transmittance * 100.0).clamp(0.0, 100.0),
            sky_fire_pct: (vis.sky_fire_intensity * 100.0).clamp(0.0, 100.0),
            model_agreement_pct: prob.model_agreement_pct,
            uncertainty_driver: prob.uncertainty_driver.clone(),
            swing_warning: verdict.swing_warning.clone(),
            satellite_callout: prob.satellite_delta.as_ref().map(|s| s.callout.clone()),
            hazards,
            seven_day_windows,
        }
    }
}

fn grade_label(g: SunsetQualityGrade) -> &'static str {
    match g {
        SunsetQualityGrade::Spectacular => "Spectacular",
        SunsetQualityGrade::Great => "Great",
        SunsetQualityGrade::Good => "Good",
        SunsetQualityGrade::Fair => "Fair",
        SunsetQualityGrade::Dud => "Dud",
    }
}

fn grade_from_score(score: u8) -> &'static str {
    match score {
        80..=100 => "Spectacular",
        65..=79 => "Great",
        48..=64 => "Good",
        30..=47 => "Fair",
        _ => "Dud",
    }
}

fn resolve_cache_dir(custom: &str) -> PathBuf {
    let trimmed = custom.trim();
    if !trimmed.is_empty() {
        return PathBuf::from(trimmed);
    }
    if let Ok(env_dir) = std::env::var("PHOTOPLANNER_CACHE_DIR") {
        if !env_dir.trim().is_empty() {
            return PathBuf::from(env_dir);
        }
    }
    std::env::temp_dir().join("lightfinder_mobile_cache")
}

fn approx_utc_offset_secs(lon: f64) -> i32 {
    ((lon / 15.0).round() as i32) * 3600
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
    let offset_s = utc_offset_secs.unwrap_or_else(|| approx_utc_offset_secs(lon));
    let secs = (local_hour as f64 * 3600.0).round() as i64;
    let dt = Utc.from_utc_datetime(&naive.and_hms_opt(0, 0, 0).unwrap())
        + ChronoDuration::seconds(secs - offset_s as i64);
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
    let offset_s = utc_offset_secs.unwrap_or_else(|| approx_utc_offset_secs(lon));
    let secs = (local_hour as f64 * 3600.0).round() as i64;
    let dt = Utc.from_utc_datetime(&naive.and_hms_opt(0, 0, 0).unwrap())
        + ChronoDuration::seconds(secs - offset_s as i64);
    let mp = lunar_position(lat, lon, dt);
    (
        mp.azimuth_deg as f32,
        mp.apparent_elevation_deg as f32,
        mp.illuminated_fraction as f32,
        mp.phase_name,
    )
}

fn compute_astro_frame(
    lat: f64,
    lon: f64,
    date_str: &str,
    local_hour: f32,
    utc_offset_secs: Option<i32>,
) -> ([f32; 3], f32, [f32; 3], [f32; 3], [f32; 3]) {
    let naive = NaiveDate::parse_from_str(date_str, "%Y-%m-%d")
        .unwrap_or_else(|_| Utc::now().date_naive());
    let offset_s = utc_offset_secs.unwrap_or_else(|| approx_utc_offset_secs(lon));
    let secs = (local_hour as f64 * 3600.0).round() as i64;
    let dt = Utc.from_utc_datetime(&naive.and_hms_opt(0, 0, 0).unwrap())
        + ChronoDuration::seconds(secs - offset_s as i64);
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

/// Compensates for narrow vertical phone aspect ratios (`~9:19.5`) so landmark presets
/// frame the full mountain silhouette instead of cropping tight like a telephoto lens.
fn portrait_distance_scale(aspect: f32) -> f32 {
    if aspect < 1.0 {
        (1.0 / aspect.max(0.38)).sqrt().clamp(1.0, 1.85)
    } else {
        1.0
    }
}

/// Spawns a background worker with a 4 MB stack (iOS defaults secondary threads to 512 KB,
/// which can overflow during parallel PNG/JPEG/GRIB2 decoding or Rayon joins).
fn spawn_mobile_worker<F>(name: &str, f: F)
where
    F: FnOnce() + Send + 'static,
{
    let worker_name = name.to_string();
    let res = std::thread::Builder::new()
        .name(worker_name.clone())
        .stack_size(4 * 1024 * 1024)
        .spawn(move || {
            if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
                let msg = payload
                    .downcast_ref::<&str>()
                    .copied()
                    .or_else(|| payload.downcast_ref::<String>().map(|s| s.as_str()))
                    .unwrap_or("unknown panic");
                eprintln!("[pp-mobile-core] worker '{}' panicked: {}", worker_name, msg);
            }
        });
    if let Err(e) = res {
        eprintln!("[pp-mobile-core] failed to spawn worker '{}': {}", name, e);
    }
}


