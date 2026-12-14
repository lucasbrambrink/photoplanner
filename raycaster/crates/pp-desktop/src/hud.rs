//! Sleek, Compact Icon-Driven Floating Glass HUD for PhotoPlanner Desktop (`egui`).
//!
//! Layout keeps 85%+ of the 3D viewport full-bleed:
//! - Compact top floating bar: Presets, Place Search (`🔍`), Custom Lat/Lon (`📍`), Date Stepper,
//!   Time Slider, `2D | 3D | Lens` mode switcher, `☀ Rays` / `☁ Clouds`, Surface Style, Weather Sim.
//! - Top-right clickable Compass Rose Pill (`N` north-up reset).
//! - Top-left Click-to-Inspect Spot Card with 64-point 3D Sightline Elevation Profile & Tripod/Target toggle.
//! - Bottom-left compact Verdict + Confidence + Conditions Pill + Hazards + 2h Strip + Drawer Launchers.
//! - Single collapsible right-hand tabbed inspector drawer:
//!   `Brief · Trails · Hunt · Astro · Cams · Ray · Scene`.

use crate::icons::{
    draw_icon, hazard_icon_from_label, icon_pill_button, weather_icon_from_verdict,
    weather_icon_from_wmo, UiIcon,
};
use crate::landmarks::{LandmarkPreset, PRESET_LANDMARKS};
use crate::trails::{
    compute_hike_transit_plan, HiddenGemRecommendation, HikeDistanceRange, HikingPace, PhotoTrail,
    SpotInspectionReport, TrailHikeProfile,
};
use crate::trip_packs::{CalendarShootExport, SavedShot, TripMatrixSnapshot, TripStop};
use egui::{Align2, Color32, CornerRadius, Frame, Margin, Pos2, Rect, Stroke, Vec2};
use pp_atmosphere::AtmosphereTelemetry;
use pp_raycast::{CorridorCrossSectionSample, SkyDomeFireReport};
use pp_render::{
    canopy::interp_ring_deg, compute_depth_of_field, AspectCrop, CameraMode, CanopyHorizonReport,
    CanopyStatus, CompositionCone, CompositionGuide, CompositionMini3D, CompositionTelemetry,
    LensTrioPreset, OfflineRegionPackManifest, SceneCamera, SensorFormat, SubjectLightScript,
    SurfaceStyle, TerrainHit, TerrainLightCutoff, NESTED_CONE_COLORS_RGB,
};
use pp_solar::{CelestialAlignmentMatch, CelestialBody, SkyArcPoint};
use pp_trails::{CrowdTier, CustomTripodAnalysisReport, LightCategory};
use pp_weather::{
    calendar::AstroCalendarReport,
    field_card::FieldReportSummary,
    geocode::PlaceSearchResult,
    hunt::{HuntPhase, HuntRegion, HuntScope, RegionalHuntReport},
    webcams::{LoadedWebcamFrame, WebcamCandidate},
    ActionableVerdict, ConfidenceTier, ForecastQuantile, GoesNowcastReport, HazardSeverity,
    LightArchetypeId, LightPhase, LightPhaseMode, PeakCurvePoint, PeakMomentKind, PrecipKind,
    SunsetQualityGrade, TroposphericCorridorSlab, WeatherReport, WeatherVisualState,
    GOES_HALF_SPAN_KM,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeatherOverride {
    Live,
    GoldenClear,
    Rainstorm,
    Snowstorm,
    CoastalFog,
}

impl WeatherOverride {
    pub fn label(self) -> &'static str {
        match self {
            Self::Live => "Live",
            Self::GoldenClear => "Clear",
            Self::Rainstorm => "Rain",
            Self::Snowstorm => "Snow",
            Self::CoastalFog => "Fog",
        }
    }

    pub fn visual_state_override(
        self,
        base: WeatherVisualState,
        target_elev_m: f32,
    ) -> WeatherVisualState {
        match self {
            Self::Live => base,
            Self::GoldenClear => WeatherVisualState {
                precip_kind: PrecipKind::None,
                rain_intensity: 0.0,
                snow_intensity: 0.0,
                surface_wetness: 0.0,
                snow_line_m: (target_elev_m + 650.0).max(3100.0),
                snow_cover_factor: 0.20,
                cloud_low: 0.22,
                cloud_mid: 0.34,
                cloud_high: 0.44,
                cloud_base_m: (target_elev_m + 1500.0).clamp(3400.0, 4800.0),
                cloud_top_m: (target_elev_m + 3400.0).clamp(5400.0, 7200.0),
                fog_density: 0.0,
                direct_transmittance: 0.90,
                storm_darkening: 0.0,
                sun_beam_rgb: [1.0, 0.64, 0.24],
                sky_fire_intensity: 0.85,
                ..base
            },
            Self::Rainstorm => WeatherVisualState {
                precip_kind: PrecipKind::Rain,
                rain_intensity: 0.85,
                snow_intensity: 0.0,
                surface_wetness: 0.96,
                snow_line_m: target_elev_m + 900.0,
                snow_cover_factor: 0.05,
                cloud_low: 0.92,
                cloud_mid: 0.90,
                cloud_high: 0.72,
                cloud_base_m: (target_elev_m + 450.0).clamp(1100.0, 4000.0),
                cloud_top_m: (target_elev_m + 3600.0).clamp(4600.0, 8200.0),
                fog_base_m: (target_elev_m - 1400.0).max(0.0),
                fog_top_m: (target_elev_m - 680.0).max(120.0),
                fog_density: 0.22,
                wind_east_ms: 8.5,
                wind_north_ms: 3.2,
                aod_550: 0.14,
                direct_transmittance: 0.04,
                storm_darkening: 0.86,
                sun_beam_rgb: [0.58, 0.65, 0.76],
                sky_fire_intensity: 0.0,
            },
            Self::Snowstorm => WeatherVisualState {
                precip_kind: PrecipKind::Snow,
                rain_intensity: 0.0,
                snow_intensity: 0.88,
                surface_wetness: 0.12,
                snow_line_m: (target_elev_m - 1200.0).max(300.0),
                snow_cover_factor: 0.95,
                cloud_low: 0.94,
                cloud_mid: 0.92,
                cloud_high: 0.80,
                cloud_base_m: (target_elev_m + 420.0).clamp(1100.0, 4000.0),
                cloud_top_m: (target_elev_m + 3800.0).clamp(4800.0, 8400.0),
                fog_base_m: (target_elev_m - 1100.0).max(0.0),
                fog_top_m: (target_elev_m - 420.0).max(150.0),
                fog_density: 0.24,
                wind_east_ms: 6.0,
                wind_north_ms: -2.5,
                aod_550: 0.16,
                direct_transmittance: 0.03,
                storm_darkening: 0.84,
                sun_beam_rgb: [0.66, 0.72, 0.82],
                sky_fire_intensity: 0.0,
            },
            Self::CoastalFog => WeatherVisualState {
                precip_kind: PrecipKind::None,
                rain_intensity: 0.0,
                snow_intensity: 0.0,
                surface_wetness: 0.15,
                snow_line_m: 3800.0,
                snow_cover_factor: 0.0,
                cloud_low: 0.12,
                cloud_mid: 0.10,
                cloud_high: 0.34,
                cloud_base_m: 30.0,
                cloud_top_m: (target_elev_m * 0.60).clamp(240.0, 1450.0),
                fog_base_m: 0.0,
                fog_top_m: (target_elev_m * 0.60).clamp(240.0, 1450.0),
                fog_density: 0.88,
                wind_east_ms: 5.0,
                wind_north_ms: 1.5,
                aod_550: 0.10,
                direct_transmittance: 0.82,
                storm_darkening: 0.05,
                sun_beam_rgb: [1.0, 0.56, 0.20],
                sky_fire_intensity: 0.76,
            },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HudDrawer {
    Brief,
    Trails,
    Shots,
    Hunt,
    Trip,
    Astro,
    Webcams,
    RayLab,
    CameraScene,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClickInspectMode {
    Tripod,
    Target,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrailLightFilter {
    All,
    Alpenglow,
    Split,
    Backlit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrailCrowdFilter {
    All,
    QuietGems,
    LowCrowd,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpotVizMode {
    /// Live GPU-rendered 3:2 DSLR Camera Viewfinder Picture-in-Picture from `O -> T`
    CameraPov,
    /// Interactive freely-rotatable 3D terrain & light-cone miniature diorama
    Mini3DCone,
    /// 64-point 2D sightline elevation cross-section profile
    Profile2D,
}

#[derive(Debug)]
pub struct HudState {
    pub panel_collapsed: bool,
    pub active_drawer: Option<HudDrawer>,
    /// Photographer-First default (`false`): shows 5 core tabs (`Brief · Trails · Shots · Hunt · Cams`);
    /// toggling `Pro` reveals specialist tabs (`Astro · Ray · Scene`).
    pub advanced_pro_mode: bool,
    /// Inline ND filter stop density (`0`, `3`, `6`, `10` stops) on the Camera POV exposure bar.
    pub nd_filter_stops: u8,
    /// Active camera sensor format (FF / MF44 / APS-C / APS-C 1.6 / M4/3)
    pub sensor_format: SensorFormat,
    /// Active framing aspect ratio crop overlay (`3:2`, `4:5`, `16:9`, `65:24`, `1:1`)
    pub aspect_crop: AspectCrop,
    /// Active composition guide inside Viewfinder & PiP (`Thirds`, `Phi`, `Spiral`, `Level`, `Off`)
    pub comp_guide: CompositionGuide,
    /// Active lens aperture f-stop (`f/1.4..f/22`, default `f/8.0`)
    pub aperture_f: f32,
    /// Optional explicit focus distance in meters (`None` = hyperfocal / target distance)
    pub focus_dist_m: Option<f32>,
    /// Render 3D GPU Depth-of-Field sharp-zone overlay on terrain
    pub show_dof_band: bool,
    pub shot_sheet_status: Option<String>,
    /// Pitch offset (`-65°..=+85°`) applied to the Camera POV PiP for free vertical / sky framing.
    pub pov_sky_tilt_deg: f32,
    /// Horizontal azimuth pan offset (`-180°..=+180°`) applied to the Camera POV PiP for full 360° ball-head panning.
    pub pov_yaw_offset_deg: f32,
    /// Show translucent CHM foreground canopy horizon band in Camera Viewfinder & PiP (1-click toggle)
    pub show_canopy_band: bool,
    pub shot_name_draft: String,
    pub show_custom_coords: bool,
    pub custom_lat_str: String,
    pub custom_lon_str: String,
    pub show_place_search: bool,
    pub place_query: String,
    pub click_mode: ClickInspectMode,
    pub trail_light_filter: TrailLightFilter,
    pub trail_crowd_filter: TrailCrowdFilter,
    pub hunt_phase: HuntPhase,
    pub hunt_scope: HuntScope,
    /// Optional photographic light-archetype target filter for Regional Hunt (`None` = Any)
    pub hunt_target_archetype: Option<LightArchetypeId>,
    /// Optional photographic light-archetype override for the 3D Vantage Solver (`None` = Auto from forecast)
    pub vantage_archetype_override: Option<LightArchetypeId>,
    pub trip_target_archetype: Option<LightArchetypeId>,
    pub trip_alert_threshold: u8,
    pub ics_export_status: Option<String>,
    pub show_command_palette: bool,
    pub command_query: String,
    pub trip_watch_enabled: bool,
    pub trip_import_input: String,
    pub trip_import_status: Option<String>,
    pub trip_watch_status: Option<String>,
    pub field_report_outcome: &'static str,
    pub field_report_crowd: &'static str,
    pub field_card_status: Option<String>,
    /// Active visualization tab inside the Spot / Composition HUD card.
    pub spot_viz_mode: SpotVizMode,
    pub mini3d_yaw_deg: f32,
    pub mini3d_pitch_deg: f32,
    pub mini3d_zoom: f32,
    pub mini3d_user_orbited: bool,
}

impl Default for HudState {
    fn default() -> Self {
        Self {
            panel_collapsed: false,
            active_drawer: Some(HudDrawer::Brief),
            advanced_pro_mode: false,
            nd_filter_stops: 0,
            sensor_format: SensorFormat::FullFrame,
            aspect_crop: AspectCrop::Native3x2,
            comp_guide: CompositionGuide::RuleOfThirds,
            aperture_f: 8.0,
            focus_dist_m: None,
            show_dof_band: false,
            shot_sheet_status: None,
            pov_sky_tilt_deg: 0.0,
            pov_yaw_offset_deg: 0.0,
            show_canopy_band: true,
            shot_name_draft: String::new(),
            show_custom_coords: false,
            custom_lat_str: String::new(),
            custom_lon_str: String::new(),
            show_place_search: false,
            place_query: String::new(),
            click_mode: ClickInspectMode::Tripod,
            trail_light_filter: TrailLightFilter::All,
            trail_crowd_filter: TrailCrowdFilter::All,
            hunt_phase: HuntPhase::Sunset,
            hunt_scope: HuntScope::RadiusMiles(150),
            hunt_target_archetype: None,
            vantage_archetype_override: None,
            trip_target_archetype: None,
            trip_alert_threshold: 72,
            ics_export_status: None,
            show_command_palette: false,
            command_query: String::new(),
            trip_watch_enabled: true,
            trip_import_input: String::new(),
            trip_import_status: None,
            trip_watch_status: None,
            field_report_outcome: "epic",
            field_report_crowd: "empty",
            field_card_status: None,
            spot_viz_mode: SpotVizMode::CameraPov,
            mini3d_yaw_deg: 38.0,
            mini3d_pitch_deg: 32.0,
            mini3d_zoom: 1.0,
            mini3d_user_orbited: false,
        }
    }
}

#[derive(Default)]
pub struct HudActions {
    pub switch_preset: Option<&'static LandmarkPreset>,
    pub switch_custom: Option<(f64, f64, Option<String>)>,
    pub switch_date: Option<String>,
    pub jump_date_hour: Option<(String, f32)>,
    pub preview_hidden_gem: Option<HiddenGemRecommendation>,
    pub save_hidden_gem_shot: Option<HiddenGemRecommendation>,
    pub step_day: i32,
    pub refresh_weather: bool,
    pub jump_hour: Option<f32>,
    pub jump_milky_way: bool,
    pub stand_at_hit: Option<TerrainHit>,
    pub jump_to_trail_vantage: Option<(f64, f64)>,
    pub clear_clicked_hit: bool,
    pub run_place_search: Option<String>,
    pub run_hunt: bool,
    pub jump_to_hunt_spot: Option<(String, String, f64, f64, usize)>,
    pub request_astro_calendar: bool,
    pub request_webcams: bool,
    pub select_webcam_idx: Option<usize>,
    pub snap_camera_to_webcam: Option<WebcamCandidate>,
    pub export_field_card: bool,
    pub export_shot_sheet: bool,
    pub submit_field_report: Option<(&'static str, &'static str)>,
    pub rebuild_clouds: bool,
    pub save_offline_pack: bool,
    pub load_offline_pack: Option<OfflineRegionPackManifest>,
    pub sync_weather_here: bool,
    pub set_composition_focal_mm: Option<f32>,
    pub set_composition_nested: Option<bool>,
    pub apply_lens_trio: Option<LensTrioPreset>,
    pub select_triplet_slot: Option<u8>,
    pub preview_composition_shot: bool,
    pub clear_composition_cone: bool,
    pub set_forecast_quantile: Option<ForecastQuantile>,
    pub toggle_satellite_nowcast: Option<bool>,
    pub set_hiking_pace: Option<HikingPace>,
    pub set_hike_distance_range: Option<HikeDistanceRange>,
    pub refresh_vantages: bool,
    pub save_current_shot: Option<String>,
    pub load_saved_shot: Option<SavedShot>,
    pub delete_saved_shot: Option<String>,
    pub select_trail: Option<String>,
    pub clear_selected_trail: bool,
    pub export_trail_gpx: Option<String>,
    pub toggle_timelapse: bool,
    pub cycle_timelapse_speed: bool,
    pub add_current_to_trip: bool,
    pub import_shots_to_trip: bool,
    pub seed_classic_trip: bool,
    pub remove_trip_stop_id: Option<String>,
    pub run_trip_matrix_scan: bool,
    pub refresh_trip_matrix_filter: bool,
    pub jump_to_trip_window: Option<(String, f64, f64, String, f32)>,
    pub export_ics_shoot: Option<CalendarShootExport>,
    pub import_geo_text: Option<String>,
    pub test_trip_notification: bool,
}

pub struct HudContext<'a> {
    pub active_name: &'a str,
    pub active_region: &'a str,
    pub date_str: &'a str,
    pub lat: f64,
    pub lon: f64,
    pub local_hour: &'a mut f32,
    pub sunrise_golden_hour: f32,
    pub sunset_golden_hour: f32,
    pub peak_curve_phase: LightPhase,
    pub peak_curve: &'a [PeakCurvePoint],
    pub sun_az_deg: f32,
    pub sun_el_deg: f32,
    pub surface_style: &'a mut SurfaceStyle,
    pub viewfinder_surface_style: &'a mut SurfaceStyle,
    pub viewfinder_show_trees: &'a mut bool,
    pub weather_override: &'a mut WeatherOverride,
    pub forecast_quantile: ForecastQuantile,
    pub use_satellite_nowcast: bool,
    pub active_goes_nowcast: Option<&'a GoesNowcastReport>,
    pub goes_radar_texture: Option<&'a egui::TextureHandle>,
    pub shadow_depth: &'a mut f32,
    pub show_trees: &'a mut bool,
    pub show_landmarks: &'a mut bool,
    pub osm_buildings_count: usize,
    pub show_precip: &'a mut bool,
    pub show_trails: &'a mut bool,
    pub show_light_rays: &'a mut bool,
    pub show_sky_arc: &'a mut bool,
    pub light_ray_opacity: &'a mut f32,
    pub show_volumetric_clouds: &'a mut bool,
    pub show_satellite_overlay: &'a mut bool,
    pub live_wind_evolution: &'a mut bool,
    pub camera: &'a mut SceneCamera,
    pub weather: Option<&'a WeatherReport>,
    pub weather_error: Option<&'a str>,
    pub scrubbed_verdict: Option<&'a ActionableVerdict>,
    pub active_visual: WeatherVisualState,
    pub corridor_slab: Option<&'a TroposphericCorridorSlab>,
    pub trails: &'a [PhotoTrail],
    pub hidden_gems: &'a [HiddenGemRecommendation],
    pub trails_loading: bool,
    pub hiking_pace: HikingPace,
    pub hike_distance_range: HikeDistanceRange,
    pub selected_trail_profile: Option<&'a TrailHikeProfile>,
    pub gpx_export_status: Option<&'a str>,
    pub timelapse_playing: bool,
    pub timelapse_speed_label: &'a str,
    pub target_light_cutoff: Option<&'a TerrainLightCutoff>,
    pub subject_light_script: Option<&'a SubjectLightScript>,
    pub saved_shots: &'a [SavedShot],
    pub trip_stops: &'a [TripStop],
    pub trip_matrix: Option<&'a TripMatrixSnapshot>,
    pub trip_scanning: bool,
    pub loaded_offline_pack_note: Option<&'a str>,
    pub clicked_hit: Option<TerrainHit>,
    pub composition_cone: Option<&'a CompositionCone>,
    pub composition_telemetry: Option<&'a CompositionTelemetry>,
    pub composition_mini_3d: Option<&'a CompositionMini3D>,
    pub pip_tex_id: Option<egui::TextureId>,
    pub sun_arc: &'a [SkyArcPoint],
    pub moon_arc: &'a [SkyArcPoint],
    pub moon_az_deg: f32,
    pub moon_el_deg: f32,
    pub moon_illum_frac: f32,
    pub moon_phase_name: &'a str,
    pub composition_alignments: &'a [CelestialAlignmentMatch],
    pub spot_inspection: Option<&'a SpotInspectionReport>,
    pub sightline_report: Option<&'a CustomTripodAnalysisReport>,
    pub sightline_loading: bool,
    pub canopy_horizon: Option<&'a CanopyHorizonReport>,
    pub canopy_loading: bool,
    pub custom_target_name: Option<&'a str>,
    pub weather_loading: bool,
    pub terrain_loading: bool,
    pub tree_count: usize,
    pub cloud_telemetry: Option<&'a AtmosphereTelemetry>,
    pub clouds_loading: bool,
    pub place_results: &'a [PlaceSearchResult],
    pub place_loading: bool,
    pub place_error: Option<&'a str>,
    pub hunt_report: Option<&'a RegionalHuntReport>,
    pub hunt_loading: bool,
    pub hunt_error: Option<&'a str>,
    pub astro_report: Option<&'a AstroCalendarReport>,
    pub astro_loading: bool,
    pub webcams: &'a [WebcamCandidate],
    pub selected_webcam_idx: usize,
    pub webcam_frame: Option<&'a LoadedWebcamFrame>,
    pub webcam_texture: Option<&'a egui::TextureHandle>,
    pub webcams_loading: bool,
    pub webcam_error: Option<&'a str>,
    pub field_report_summary: Option<&'a FieldReportSummary>,
    pub scene_span_km: f32,
    pub stream_in_flight: bool,
    pub weather_drifted_km: f32,
    pub tile_source_label: &'a str,
    pub cached_tiles: (usize, usize),
    pub api_backend_label: &'a str,
    pub offline_packs: &'a [OfflineRegionPackManifest],
    pub offline_pack_saving: bool,
    pub offline_pack_status: Option<&'a str>,
    /// Cached 24-hour dominant photographic light-archetype strip `(hour, id, pct)` for timeline ribbon
    pub hourly_archetypes: &'a [(usize, LightArchetypeId, u8)],
}

fn glass_frame() -> Frame {
    Frame::NONE
        .fill(Color32::from_rgba_unmultiplied(11, 17, 29, 224))
        .stroke(Stroke::new(
            1.0,
            Color32::from_rgba_unmultiplied(148, 163, 184, 54),
        ))
        .corner_radius(CornerRadius::same(11))
        .inner_margin(Margin::symmetric(10, 7))
}

fn pill_button(ui: &mut egui::Ui, label: &str, active: bool) -> egui::Response {
    let fill = if active {
        Color32::from_rgba_unmultiplied(245, 158, 11, 56)
    } else {
        Color32::from_rgba_unmultiplied(30, 41, 59, 175)
    };
    let stroke = if active {
        Stroke::new(1.0, Color32::from_rgb(251, 191, 36))
    } else {
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(148, 163, 184, 48))
    };
    let text_col = if active {
        Color32::from_rgb(254, 243, 199)
    } else {
        Color32::from_rgb(226, 232, 240)
    };
    ui.add(
        egui::Button::new(egui::RichText::new(label).size(11.5).color(text_col))
            .fill(fill)
            .stroke(stroke)
            .corner_radius(CornerRadius::same(8)),
    )
}

fn compass_cardinal(deg: f32) -> &'static str {
    let d = deg.rem_euclid(360.0);
    match ((d + 22.5) / 45.0) as usize % 8 {
        0 => "N",
        1 => "NE",
        2 => "E",
        3 => "SE",
        4 => "S",
        5 => "SW",
        6 => "W",
        _ => "NW",
    }
}

/// Converts celestial horizontal `(azimuth_deg, elevation_deg)` to scene ENU unit direction
/// (`+X = East`, `+Y = Up`, `-Z = North`), matching `PhotoRenderer` and `SceneCamera`.
fn celestial_unit_dir(az_deg: f64, el_deg: f64) -> glam::Vec3 {
    let az = (az_deg as f32).to_radians();
    let el = (el_deg as f32).to_radians();
    glam::Vec3::new(el.cos() * az.sin(), el.sin(), -el.cos() * az.cos())
}

/// Projects a celestial `(azimuth_deg, elevation_deg)` point onto an arbitrary screen `rect`
/// using `camera` on a `65,000 m` celestial sphere centered at `camera.eye_position()`.
fn project_celestial_to_rect(
    camera: &SceneCamera,
    rect: Rect,
    az_deg: f64,
    el_deg: f64,
) -> Option<Pos2> {
    let aspect = rect.width() / rect.height().max(1.0);
    let world_pt = camera.eye_position() + celestial_unit_dir(az_deg, el_deg) * 65_000.0;
    let (u, v, _) = camera.project_world_to_uv(world_pt, aspect)?;
    if !(-0.25..=1.25).contains(&u) || !(-0.25..=1.25).contains(&v) {
        return None;
    }
    Some(Pos2::new(
        rect.left() + u * rect.width(),
        rect.top() + v * rect.height(),
    ))
}

/// Draws a phase-aware Moon disc at `center` with `radius` and illumination fraction `[0..1]`.
fn draw_moon_disc(painter: &egui::Painter, center: Pos2, radius: f32, illum_frac: f32) {
    let dark = Color32::from_rgba_unmultiplied(30, 41, 59, 220);
    let lit = Color32::from_rgba_unmultiplied(233, 213, 255, 240);
    let glow = Color32::from_rgba_unmultiplied(196, 181, 253, (48.0 + 75.0 * illum_frac) as u8);
    painter.circle_filled(center, radius + 3.5, glow);
    painter.circle_filled(center, radius, dark);
    // Approximate illuminated crescent/gibbous fraction via clipped crescent offset
    if illum_frac >= 0.90 {
        painter.circle_filled(center, radius, lit);
    } else if illum_frac >= 0.12 {
        let lit_r = radius * (0.45 + 0.55 * illum_frac);
        let shift = (1.0 - illum_frac) * radius * 0.42;
        painter.circle_filled(Pos2::new(center.x + shift, center.y), lit_r, lit);
    }
    painter.circle_stroke(center, radius, Stroke::new(1.1, Color32::from_rgb(245, 243, 255)));
}

/// Projects today's 49-point Sun (gold) & Moon (silver-lavender) celestial trajectories onto the
/// 3D viewport (both 3D Orbit and Ground Lens Viewfinder), with glowing live discs and clickable
/// hourly/horizon time ticks that jump solar time immediately!
fn draw_sky_arc_overlay(
    ctx: &egui::Context,
    hc: &HudContext<'_>,
    actions: &mut HudActions,
) {
    if !*hc.show_sky_arc || hc.camera.mode == CameraMode::Map2D {
        return;
    }
    if hc.sun_arc.len() < 2 && hc.moon_arc.len() < 2 {
        return;
    }
    let screen = ctx.content_rect();
    if screen.width() < 200.0 || screen.height() < 150.0 {
        return;
    }
    let painter = ctx.layer_painter(egui::LayerId::new(
        egui::Order::Middle,
        egui::Id::unique("pp_sky_arc_overlay"),
    ));
    let max_seg_px = screen.width() * 0.55;

    // 1. Draw Moon trajectory arc (silver-lavender)
    let moon_glow = Stroke::new(4.2, Color32::from_rgba_unmultiplied(196, 181, 253, 30));
    let moon_core = Stroke::new(1.45, Color32::from_rgba_unmultiplied(216, 180, 254, 145));
    for w in hc.moon_arc.windows(2) {
        if w[0].elevation_deg < -1.5 && w[1].elevation_deg < -1.5 {
            continue;
        }
        if let (Some(p0), Some(p1)) = (
            project_celestial_to_rect(hc.camera, screen, w[0].azimuth_deg, w[0].elevation_deg),
            project_celestial_to_rect(hc.camera, screen, w[1].azimuth_deg, w[1].elevation_deg),
        ) {
            if p0.distance(p1) <= max_seg_px {
                painter.line_segment([p0, p1], moon_glow);
                painter.line_segment([p0, p1], moon_core);
            }
        }
    }

    // 2. Draw Sun trajectory arc (warm gold)
    let sun_glow = Stroke::new(5.2, Color32::from_rgba_unmultiplied(251, 191, 36, 40));
    let sun_core = Stroke::new(2.0, Color32::from_rgba_unmultiplied(253, 224, 71, 190));
    for w in hc.sun_arc.windows(2) {
        if w[0].elevation_deg < -1.5 && w[1].elevation_deg < -1.5 {
            continue;
        }
        if let (Some(p0), Some(p1)) = (
            project_celestial_to_rect(hc.camera, screen, w[0].azimuth_deg, w[0].elevation_deg),
            project_celestial_to_rect(hc.camera, screen, w[1].azimuth_deg, w[1].elevation_deg),
        ) {
            if p0.distance(p1) <= max_seg_px {
                painter.line_segment([p0, p1], sun_glow);
                painter.line_segment([p0, p1], sun_core);
            }
        }
    }

    // 3. Collect clickable time ticks (Sunrise, Sunset, even solar hours above +3°, Moonrise/set)
    let mut ticks: Vec<(Pos2, f32, String, String, bool)> = Vec::new();
    let safe_margin = Rect::from_min_max(
        Pos2::new(screen.left() + 408.0, screen.top() + 36.0),
        Pos2::new(screen.right() - 56.0, screen.bottom() - 48.0),
    );

    // Horizon crossings for Sun (Sunrise / Sunset)
    for w in hc.sun_arc.windows(2) {
        let rising = w[0].elevation_deg <= 0.0 && w[1].elevation_deg > 0.0;
        let setting = w[0].elevation_deg >= 0.0 && w[1].elevation_deg < 0.0;
        if rising || setting {
            let frac = ((-w[0].elevation_deg) / (w[1].elevation_deg - w[0].elevation_deg))
                .clamp(0.0, 1.0);
            let hr = w[0].local_hour + (w[1].local_hour - w[0].local_hour) * frac as f32;
            let daz = ((w[1].azimuth_deg - w[0].azimuth_deg + 540.0).rem_euclid(360.0)) - 180.0;
            let az = (w[0].azimuth_deg + daz * frac).rem_euclid(360.0);
            if let Some(pos) = project_celestial_to_rect(hc.camera, screen, az, 0.2) {
                if safe_margin.contains(pos) {
                    let lbl = if rising {
                        format!("SR {}", fmt_hour_hhmm(hr))
                    } else {
                        format!("SS {}", fmt_hour_hhmm(hr))
                    };
                    let tip = if rising {
                        format!("Click to jump to Sunrise ({}, Az {:.0}°)", fmt_hour_hhmm(hr), az)
                    } else {
                        format!("Click to jump to Sunset ({}, Az {:.0}°)", fmt_hour_hhmm(hr), az)
                    };
                    ticks.push((pos, hr, lbl, tip, true));
                }
            }
        }
    }

    // Even solar hours (e.g. 08:00, 10:00, 12:00, 14:00, 16:00, 18:00)
    for pt in hc.sun_arc {
        let is_even_hr = (pt.local_hour - pt.local_hour.round()).abs() < 0.01
            && (pt.local_hour.round() as i32) % 2 == 0;
        if is_even_hr && pt.elevation_deg > 3.5 {
            if let Some(pos) =
                project_celestial_to_rect(hc.camera, screen, pt.azimuth_deg, pt.elevation_deg)
            {
                if safe_margin.contains(pos)
                    && ticks.iter().all(|(p, _, _, _, _)| p.distance(pos) > 54.0)
                {
                    ticks.push((
                        pos,
                        pt.local_hour,
                        fmt_hour_hhmm(pt.local_hour),
                        format!(
                            "Click to jump to {} (Sun {:.0}° az / {:.1}° el)",
                            fmt_hour_hhmm(pt.local_hour),
                            pt.azimuth_deg,
                            pt.elevation_deg
                        ),
                        true,
                    ));
                }
            }
        }
    }

    // Moonrise / Moonset horizon ticks
    for w in hc.moon_arc.windows(2) {
        let rising = w[0].elevation_deg <= 0.0 && w[1].elevation_deg > 0.0;
        let setting = w[0].elevation_deg >= 0.0 && w[1].elevation_deg < 0.0;
        if rising || setting {
            let frac = ((-w[0].elevation_deg) / (w[1].elevation_deg - w[0].elevation_deg))
                .clamp(0.0, 1.0);
            let hr = w[0].local_hour + (w[1].local_hour - w[0].local_hour) * frac as f32;
            let daz = ((w[1].azimuth_deg - w[0].azimuth_deg + 540.0).rem_euclid(360.0)) - 180.0;
            let az = (w[0].azimuth_deg + daz * frac).rem_euclid(360.0);
            if let Some(pos) = project_celestial_to_rect(hc.camera, screen, az, 0.2) {
                if safe_margin.contains(pos)
                    && ticks.iter().all(|(p, _, _, _, _)| p.distance(pos) > 50.0)
                {
                    let lbl = if rising {
                        format!("MR {}", fmt_hour_hhmm(hr))
                    } else {
                        format!("MS {}", fmt_hour_hhmm(hr))
                    };
                    let tip = if rising {
                        format!(
                            "Click to jump to Moonrise ({}, {:.0}% {})",
                            fmt_hour_hhmm(hr),
                            w[1].illuminated_fraction * 100.0,
                            hc.moon_phase_name
                        )
                    } else {
                        format!(
                            "Click to jump to Moonset ({}, {:.0}% {})",
                            fmt_hour_hhmm(hr),
                            w[0].illuminated_fraction * 100.0,
                            hc.moon_phase_name
                        )
                    };
                    ticks.push((pos, hr, lbl, tip, false));
                }
            }
        }
    }

    // Render interactive clickable time tick pills on the sky!
    for (idx, (pos, hr, lbl, tip, is_sun)) in ticks.into_iter().take(10).enumerate() {
        let dot_col = if is_sun {
            Color32::from_rgb(253, 224, 71)
        } else {
            Color32::from_rgb(216, 180, 254)
        };
        painter.circle_filled(pos, 3.3, dot_col);
        egui::Area::new(egui::Id::unique(("pp_sky_tick", idx)))
            .order(egui::Order::Middle)
            .fixed_pos(Pos2::new(pos.x + 6.0, pos.y - 9.0))
            .show(ctx, |ui| {
                let btn = egui::Button::new(
                    egui::RichText::new(lbl)
                        .monospace()
                        .size(9.5)
                        .color(if is_sun {
                            Color32::from_rgb(254, 249, 195)
                        } else {
                            Color32::from_rgb(243, 232, 255)
                        }),
                )
                .fill(Color32::from_rgba_unmultiplied(11, 17, 29, 175))
                .stroke(Stroke::new(0.8, dot_col.gamma_multiply(0.75)))
                .corner_radius(CornerRadius::same(6));
                if ui.add(btn).on_hover_text(tip).clicked() {
                    actions.jump_hour = Some(hr);
                }
            });
    }

    // 4. Current live Sun & Moon discs on the 3D sky
    if hc.sun_el_deg > -1.5 {
        if let Some(sp) = project_celestial_to_rect(
            hc.camera,
            screen,
            hc.sun_az_deg as f64,
            hc.sun_el_deg as f64,
        ) {
            painter.circle_filled(sp, 14.0, Color32::from_rgba_unmultiplied(251, 191, 36, 48));
            painter.circle_filled(sp, 7.5, Color32::from_rgb(253, 224, 71));
            painter.circle_filled(sp, 4.2, Color32::from_rgb(255, 254, 240));
            painter.text(
                Pos2::new(sp.x, sp.y - 16.0),
                Align2::CENTER_BOTTOM,
                format!("SUN {:+.1}°", hc.sun_el_deg),
                egui::FontId::monospace(9.5),
                Color32::from_rgb(254, 240, 138),
            );
        }
    }
    if hc.moon_el_deg > -1.5 {
        if let Some(mp) = project_celestial_to_rect(
            hc.camera,
            screen,
            hc.moon_az_deg as f64,
            hc.moon_el_deg as f64,
        ) {
            draw_moon_disc(&painter, mp, 6.8, hc.moon_illum_frac);
            painter.text(
                Pos2::new(mp.x, mp.y - 14.0),
                Align2::CENTER_BOTTOM,
                format!("MOON {:.0}%", hc.moon_illum_frac * 100.0),
                egui::FontId::monospace(9.2),
                Color32::from_rgb(233, 213, 255),
            );
        }
    }
}

fn canopy_status_colors(status: CanopyStatus) -> (Color32, Color32, Color32) {
    // Returns (fg_text, badge_bg, band_border)
    match status {
        CanopyStatus::Open => (
            Color32::from_rgb(110, 231, 183),
            Color32::from_rgba_unmultiplied(6, 78, 59, 210),
            Color32::from_rgba_unmultiplied(52, 211, 153, 185),
        ),
        CanopyStatus::Partial => (
            Color32::from_rgb(253, 224, 71),
            Color32::from_rgba_unmultiplied(113, 63, 18, 215),
            Color32::from_rgba_unmultiplied(251, 191, 36, 195),
        ),
        CanopyStatus::Occluded => (
            Color32::from_rgb(134, 239, 172),
            Color32::from_rgba_unmultiplied(20, 83, 45, 225),
            Color32::from_rgba_unmultiplied(74, 222, 128, 200),
        ),
        CanopyStatus::Unknown => (
            Color32::from_rgb(148, 163, 184),
            Color32::from_rgba_unmultiplied(30, 41, 59, 195),
            Color32::from_rgba_unmultiplied(148, 163, 184, 140),
        ),
    }
}

/// Projects an `(azimuth_deg, elevation_deg)` ray onto `rect` for horizon-band strips,
/// clamping vertical projection inside `[rect.top(), rect.bottom()]` so towering nearby
/// trees fill upward to the top frame edge instead of disappearing when above the FOV.
fn project_horizon_point(
    camera: &SceneCamera,
    rect: Rect,
    az_deg: f64,
    el_deg: f64,
) -> Option<(f32, f32, bool)> {
    let aspect = rect.width() / rect.height().max(1.0);
    let el_clamped = el_deg.clamp(
        camera.look_pitch_deg as f64 - 72.0,
        camera.look_pitch_deg as f64 + 72.0,
    );
    let world_pt = camera.eye_position() + celestial_unit_dir(az_deg, el_clamped) * 65_000.0;
    let (u, v, _) = camera.project_world_to_uv(world_pt, aspect)?;
    if !(-0.35..=1.35).contains(&u) {
        return None;
    }
    let x = rect.left() + u * rect.width();
    let raw_y = rect.top() + v * rect.height();
    let in_y = raw_y >= rect.top() - 2.0 && raw_y <= rect.bottom() + 2.0;
    let y = raw_y.clamp(rect.top(), rect.bottom());
    Some((x, y, in_y))
}

/// Draws a subtle, translucent CHM/LiDAR **Canopy Horizon Band** across a camera viewfinder `rect`
/// using an indexed `egui::Mesh` triangle strip (zero concave-polygon artifacts), plus:
///   - upper treeline contour stroke
///   - dashed warm-amber "±40 ft trailside gap" contour wherever the 12 m buffer clears by >= 3°.
fn draw_canopy_horizon_band(
    painter: &egui::Painter,
    rect: Rect,
    cam: &SceneCamera,
    report: &CanopyHorizonReport,
) {
    if report.ring_center_deg.is_empty() {
        return;
    }
    let clipped = painter.with_clip_rect(rect);
    let f_mm = cam.focal_length_mm.clamp(14.0, 400.0);
    let aspect = (rect.width() / rect.height().max(1.0)).clamp(0.4, 3.5);
    // Vertical sensor height is 24mm on full-frame; derive matching half-HFOV with small margin
    let half_vfov_rad = (12.0_f32 / f_mm).atan();
    let half_hfov_deg = ((half_vfov_rad.tan() * aspect).atan().to_degrees() + 6.0).clamp(10.0, 80.0);

    let steps: usize = 56;
    let mut center_pts: Vec<(f32, f32, bool, f32)> = Vec::with_capacity(steps + 1);
    let mut gap_pts: Vec<Option<(Pos2, bool)>> = Vec::with_capacity(steps + 1);

    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let az = (cam.look_az_deg - half_hfov_deg + t * (2.0 * half_hfov_deg)).rem_euclid(360.0);
        let el_c = interp_ring_deg(&report.ring_center_deg, az);
        if let Some((x, y, in_y)) = project_horizon_point(cam, rect, az as f64, el_c as f64) {
            center_pts.push((x, y, in_y, el_c));
            if !report.ring_best_12m_deg.is_empty() {
                let el_b = interp_ring_deg(&report.ring_best_12m_deg, az);
                if el_b <= el_c - 3.0 {
                    if let Some((bx, by, bin_y)) =
                        project_horizon_point(cam, rect, az as f64, el_b as f64)
                    {
                        gap_pts.push(Some((Pos2::new(bx, by), bin_y)));
                    } else {
                        gap_pts.push(None);
                    }
                } else {
                    gap_pts.push(None);
                }
            } else {
                gap_pts.push(None);
            }
        }
    }

    if center_pts.len() < 2 {
        return;
    }

    // Translucent forest-green canopy band fill using indexed Mesh triangles
    let (top_col, bot_col, edge_col) = match report.status {
        CanopyStatus::Occluded => (
            Color32::from_rgba_unmultiplied(22, 101, 52, 92),
            Color32::from_rgba_unmultiplied(15, 58, 34, 138),
            Color32::from_rgba_unmultiplied(110, 231, 183, 185),
        ),
        CanopyStatus::Partial => (
            Color32::from_rgba_unmultiplied(22, 101, 52, 74),
            Color32::from_rgba_unmultiplied(15, 58, 34, 118),
            Color32::from_rgba_unmultiplied(134, 239, 172, 175),
        ),
        _ => (
            Color32::from_rgba_unmultiplied(22, 101, 52, 56),
            Color32::from_rgba_unmultiplied(15, 58, 34, 96),
            Color32::from_rgba_unmultiplied(110, 231, 183, 145),
        ),
    };

    let mut mesh = egui::Mesh::default();
    let uv = egui::epaint::WHITE_UV;
    let bot_y = rect.bottom();
    for pair in center_pts.windows(2) {
        let (x0, y0, _, _) = pair[0];
        let (x1, y1, _, _) = pair[1];
        if (x1 - x0).abs() > rect.width() * 0.45 {
            continue;
        }
        if (bot_y - y0) < 0.5 && (bot_y - y1) < 0.5 {
            continue;
        }
        let base = mesh.vertices.len() as u32;
        mesh.vertices.push(egui::epaint::Vertex {
            pos: Pos2::new(x0, y0),
            uv,
            color: top_col,
        });
        mesh.vertices.push(egui::epaint::Vertex {
            pos: Pos2::new(x1, y1),
            uv,
            color: top_col,
        });
        mesh.vertices.push(egui::epaint::Vertex {
            pos: Pos2::new(x1, bot_y),
            uv,
            color: bot_col,
        });
        mesh.vertices.push(egui::epaint::Vertex {
            pos: Pos2::new(x0, bot_y),
            uv,
            color: bot_col,
        });
        mesh.add_triangle(base, base + 1, base + 2);
        mesh.add_triangle(base, base + 2, base + 3);
    }
    if !mesh.indices.is_empty() {
        clipped.add(egui::Shape::mesh(mesh));
    }

    // Crisp upper canopy treeline contour line
    let edge_stroke = Stroke::new(1.35, edge_col);
    for pair in center_pts.windows(2) {
        let (x0, y0, in0, _) = pair[0];
        let (x1, y1, in1, _) = pair[1];
        if (in0 || in1) && (x1 - x0).abs() <= rect.width() * 0.45 {
            clipped.line_segment([Pos2::new(x0, y0), Pos2::new(x1, y1)], edge_stroke);
        }
    }

    // Dashed warm-amber contour wherever a 12 m (±40 ft) trailside gap opens lower than centerline
    let gap_stroke = Stroke::new(1.35, Color32::from_rgba_unmultiplied(253, 224, 71, 210));
    for (idx, pair) in gap_pts.windows(2).enumerate() {
        if idx % 2 == 1 {
            continue; // clean dashed rhythm
        }
        if let (Some((p0, in0)), Some((p1, in1))) = (pair[0], pair[1]) {
            if (in0 || in1) && (p1.x - p0.x).abs() <= rect.width() * 0.45 {
                clipped.line_segment([p0, p1], gap_stroke);
            }
        }
    }
}

/// Draws photographer framing guides (Rule of Thirds + Lens Focal Length + Compass Azimuth +
/// Draws physical aspect-ratio matte crop masks (`3:2`, `4:5`, `16:9`, `65:24`, `1:1`) and
/// composition guides (`Rule of Thirds`, `Golden Ratio Phi`, `Golden Spiral`, `Horizon Level`)
/// inside either the Fullscreen Viewfinder or Live 3:2 PiP viewfinder.
fn draw_pro_framing_overlay(
    painter: &egui::Painter,
    outer: Rect,
    aspect: AspectCrop,
    guide: CompositionGuide,
    pitch_deg: f32,
    is_fullscreen: bool,
) -> Rect {
    let target_ratio = aspect.ratio();
    let cur_ratio = (outer.width() / outer.height().max(1.0)).max(0.1);
    let active = if (cur_ratio - target_ratio).abs() < 0.025
        || (is_fullscreen && aspect == AspectCrop::Native3x2)
    {
        outer
    } else if cur_ratio > target_ratio {
        let new_w = outer.height() * target_ratio;
        let pad = (outer.width() - new_w) * 0.5;
        Rect::from_min_max(
            Pos2::new(outer.left() + pad, outer.top()),
            Pos2::new(outer.right() - pad, outer.bottom()),
        )
    } else {
        let new_h = outer.width() / target_ratio;
        let pad = (outer.height() - new_h) * 0.5;
        Rect::from_min_max(
            Pos2::new(outer.left(), outer.top() + pad),
            Pos2::new(outer.right(), outer.bottom() - pad),
        )
    };

    // Draw dark translucent letterbox / pillarbox matte masks outside the cropped frame
    let matte = Color32::from_rgba_unmultiplied(4, 7, 15, if is_fullscreen { 165 } else { 188 });
    if active.left() > outer.left() + 1.0 {
        painter.rect_filled(
            Rect::from_min_max(outer.min, Pos2::new(active.left(), outer.bottom())),
            CornerRadius::ZERO,
            matte,
        );
        painter.rect_filled(
            Rect::from_min_max(Pos2::new(active.right(), outer.top()), outer.max),
            CornerRadius::ZERO,
            matte,
        );
    }
    if active.top() > outer.top() + 1.0 {
        painter.rect_filled(
            Rect::from_min_max(outer.min, Pos2::new(outer.right(), active.top())),
            CornerRadius::ZERO,
            matte,
        );
        painter.rect_filled(
            Rect::from_min_max(Pos2::new(outer.left(), active.bottom()), outer.max),
            CornerRadius::ZERO,
            matte,
        );
    }
    if active != outer {
        painter.rect_stroke(
            active,
            CornerRadius::ZERO,
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(248, 250, 252, 145)),
            egui::StrokeKind::Inside,
        );
    }

    let stroke = Stroke::new(
        if is_fullscreen { 0.8 } else { 0.65 },
        Color32::from_rgba_unmultiplied(248, 250, 252, if is_fullscreen { 62 } else { 52 }),
    );
    let top_inset: f32 = if is_fullscreen { 62.0 } else { 4.0 };
    let bot_inset: f32 = if is_fullscreen { 116.0 } else { 4.0 };
    let side_inset: f32 = if is_fullscreen { 28.0 } else { 4.0 };
    let g_rect = Rect::from_min_max(
        Pos2::new(active.left() + side_inset.min(active.width() * 0.08), active.top() + top_inset.min(active.height() * 0.12)),
        Pos2::new(active.right() - side_inset.min(active.width() * 0.08), active.bottom() - bot_inset.min(active.height() * 0.16)),
    );

    match guide {
        CompositionGuide::RuleOfThirds => {
            for frac in [1.0 / 3.0, 2.0 / 3.0] {
                let x = g_rect.left() + g_rect.width() * frac;
                let y = g_rect.top() + g_rect.height() * frac;
                painter.line_segment([Pos2::new(x, g_rect.top()), Pos2::new(x, g_rect.bottom())], stroke);
                painter.line_segment([Pos2::new(g_rect.left(), y), Pos2::new(g_rect.right(), y)], stroke);
            }
        }
        CompositionGuide::GoldenRatio => {
            for frac in [0.381966_f32, 0.618034_f32] {
                let x = g_rect.left() + g_rect.width() * frac;
                let y = g_rect.top() + g_rect.height() * frac;
                painter.line_segment([Pos2::new(x, g_rect.top()), Pos2::new(x, g_rect.bottom())], stroke);
                painter.line_segment([Pos2::new(g_rect.left(), y), Pos2::new(g_rect.right(), y)], stroke);
            }
        }
        CompositionGuide::GoldenSpiral => {
            // Golden rectangle subdivisions + smooth logarithmic Fibonacci spiral toward right-lower focus eye
            let x_phi = g_rect.left() + g_rect.width() * 0.618034;
            let y_phi = g_rect.top() + g_rect.height() * 0.618034;
            painter.line_segment([Pos2::new(x_phi, g_rect.top()), Pos2::new(x_phi, g_rect.bottom())], stroke);
            painter.line_segment([Pos2::new(x_phi, y_phi), Pos2::new(g_rect.right(), y_phi)], stroke);
            let eye = Pos2::new(
                g_rect.left() + g_rect.width() * 0.724,
                g_rect.top() + g_rect.height() * 0.724,
            );
            let max_rx = g_rect.width() * 0.72;
            let max_ry = g_rect.height() * 0.72;
            let sp_stroke = Stroke::new(
                if is_fullscreen { 1.15 } else { 0.9 },
                Color32::from_rgba_unmultiplied(253, 224, 71, 130),
            );
            let steps = 48usize;
            let mut prev: Option<Pos2> = None;
            for i in 0..=steps {
                let t = i as f32 / steps as f32;
                let theta = t * std::f32::consts::PI * 2.75;
                let decay = (-0.306349 * theta).exp();
                let px = eye.x - max_rx * decay * theta.cos();
                let py = eye.y - max_ry * decay * theta.sin();
                let pt = Pos2::new(px.clamp(g_rect.left(), g_rect.right()), py.clamp(g_rect.top(), g_rect.bottom()));
                if let Some(p0) = prev {
                    painter.line_segment([p0, pt], sp_stroke);
                }
                prev = Some(pt);
            }
        }
        CompositionGuide::CrosshairLevel => {
            let c = active.center();
            let lvl_col = if pitch_deg.abs() <= 1.2 {
                Color32::from_rgba_unmultiplied(52, 211, 153, 200)
            } else {
                Color32::from_rgba_unmultiplied(251, 191, 36, 175)
            };
            let lvl_s = Stroke::new(1.2, lvl_col);
            let span = (active.width() * 0.24).clamp(24.0, 120.0);
            let gap = 12.0;
            painter.line_segment([Pos2::new(c.x - span, c.y), Pos2::new(c.x - gap, c.y)], lvl_s);
            painter.line_segment([Pos2::new(c.x + gap, c.y), Pos2::new(c.x + span, c.y)], lvl_s);
            // Pitch tick indicator shifted vertically from true level
            let pitch_dy = (pitch_deg * 1.6).clamp(-active.height() * 0.25, active.height() * 0.25);
            painter.line_segment(
                [Pos2::new(c.x - 16.0, c.y + pitch_dy), Pos2::new(c.x + 16.0, c.y + pitch_dy)],
                Stroke::new(1.0, Color32::from_rgba_unmultiplied(248, 250, 252, 130)),
            );
        }
        CompositionGuide::Off => {}
    }

    let c = active.center();
    let ret_len = if is_fullscreen { 10.0 } else { 7.0 };
    let ret_stroke = Stroke::new(
        if is_fullscreen { 1.1 } else { 0.95 },
        Color32::from_rgba_unmultiplied(253, 224, 71, 150),
    );
    painter.line_segment([Pos2::new(c.x - ret_len, c.y), Pos2::new(c.x + ret_len, c.y)], ret_stroke);
    painter.line_segment([Pos2::new(c.x, c.y - ret_len), Pos2::new(c.x, c.y + ret_len)], ret_stroke);
    active
}

/// Draws the subtle photographic viewfinder HUD (aspect matte, composition guide, reticle, optical telemetry,
/// translucent CHM Canopy Horizon Band + quick Pro Viewfinder controls) directly over the 3D scene
/// when Ground Viewfinder mode is active.
pub fn draw_viewfinder_overlay(
    ctx: &egui::Context,
    hud: &mut HudState,
    hc: &mut HudContext<'_>,
    actions: &mut HudActions,
) {
    let camera = &*hc.camera;
    if camera.mode != CameraMode::Viewfinder {
        return;
    }
    let screen = ctx.content_rect();
    let painter = ctx.layer_painter(egui::LayerId::new(
        egui::Order::Foreground,
        egui::Id::unique("pp_viewfinder_overlay"),
    ));

    // 1. Subtle CHM/LiDAR Canopy Horizon Band (behind framing grid so thirds & reticle stay crisp)
    if hud.show_canopy_band {
        if let Some(rep) = hc.canopy_horizon {
            draw_canopy_horizon_band(&painter, screen, camera, rep);
        }
    }

    // 1b. Pro Aspect Crop Matte + Composition Guide (Rule of Thirds / Phi / Golden Spiral / Level)
    draw_pro_framing_overlay(
        &painter,
        screen,
        hud.aspect_crop,
        hud.comp_guide,
        camera.look_pitch_deg,
        true,
    );

    let fov_h = camera.horizontal_fov_deg();
    let eq_fl = hud.sensor_format.eq_focal_mm(camera.focal_length_mm);
    let focus_m = hud
        .focus_dist_m
        .or_else(|| hc.composition_telemetry.map(|t| t.distance_m))
        .unwrap_or_else(|| {
            compute_depth_of_field(hud.sensor_format, camera.focal_length_mm, hud.aperture_f, 100.0, 2.0)
                .hyperfocal_m
        });
    let dof = compute_depth_of_field(
        hud.sensor_format,
        camera.focal_length_mm,
        hud.aperture_f,
        focus_m,
        2.0,
    );
    let far_lbl = if dof.is_infinity_sharp {
        "∞".to_string()
    } else {
        format!("{:.0}m", dof.far_sharp_m)
    };
    let stack_tag = if dof.focus_stack_shots > 1 {
        format!("  |  STACK {}×", dof.focus_stack_shots)
    } else {
        String::new()
    };
    painter.text(
        Pos2::new(screen.right() - 18.0, screen.top() + 108.0),
        Align2::RIGHT_TOP,
        format!(
            "{} {:.0}mm (eq {:.0}mm) f/{:.1}  |  {}  |  HFOV {:.0}°  |  DOF {:.1}m→{} (HF {:.1}m){}  |  AZ {:.0}°  PITCH {:+.1}°",
            hud.sensor_format.short_label(),
            camera.focal_length_mm,
            eq_fl,
            hud.aperture_f,
            hud.aspect_crop.label(),
            fov_h,
            dof.near_sharp_m,
            far_lbl,
            dof.hyperfocal_m,
            stack_tag,
            camera.look_az_deg,
            camera.look_pitch_deg,
        ),
        egui::FontId::monospace(11.0),
        Color32::from_rgba_unmultiplied(254, 240, 138, 228),
    );

    // 2. Floating Bottom-Center Canopy Status & Quick Pro Viewfinder Controls Pill
    egui::Area::new(egui::Id::unique("pp_vf_canopy_pill"))
        .anchor(Align2::CENTER_BOTTOM, Vec2::new(0.0, -76.0))
        .order(egui::Order::Foreground)
        .show(ctx, |ui| {
            Frame::NONE
                .fill(Color32::from_rgba_unmultiplied(9, 15, 29, 224))
                .stroke(Stroke::new(
                    0.9,
                    Color32::from_rgba_unmultiplied(148, 163, 184, 78),
                ))
                .corner_radius(CornerRadius::same(9))
                .inner_margin(Margin::symmetric(10, 5))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        if let Some(rep) = hc.canopy_horizon {
                            let (fg, bg, border) = canopy_status_colors(rep.status);
                            Frame::NONE
                                .fill(bg)
                                .stroke(Stroke::new(0.8, border))
                                .corner_radius(CornerRadius::same(5))
                                .inner_margin(Margin::symmetric(6, 2))
                                .show(ui, |ui| {
                                    ui.label(
                                        egui::RichText::new(&rep.label)
                                            .strong()
                                            .size(10.0)
                                            .color(fg),
                                    );
                                });
                        } else if hc.canopy_loading {
                            ui.spinner();
                        }

                        if pill_button(ui, hud.sensor_format.short_label(), hud.sensor_format != SensorFormat::FullFrame)
                            .on_hover_text(format!("Sensor: {} (click to cycle FF / MF44 / APS-C / M4/3)", hud.sensor_format.label()))
                            .clicked()
                        {
                            hud.sensor_format = hud.sensor_format.next();
                        }
                        if pill_button(ui, hud.aspect_crop.label(), hud.aspect_crop != AspectCrop::Native3x2)
                            .on_hover_text("Cycle aspect-ratio crop matte (3:2 / 4:5 / 16:9 / 65:24 XPan / 1:1)")
                            .clicked()
                        {
                            hud.aspect_crop = hud.aspect_crop.next();
                        }
                        if pill_button(ui, hud.comp_guide.label(), hud.comp_guide != CompositionGuide::Off)
                            .on_hover_text("Cycle composition guide (Rule of Thirds / Phi / Golden Spiral / Horizon Level / Off)")
                            .clicked()
                        {
                            hud.comp_guide = hud.comp_guide.next();
                        }
                        let ap_lbl = format!("f/{:.1}", hud.aperture_f);
                        if pill_button(ui, &ap_lbl, hud.aperture_f != 8.0)
                            .on_hover_text("Cycle lens aperture (f/2.8 · f/5.6 · f/8 · f/11 · f/16)")
                            .clicked()
                        {
                            hud.aperture_f = match hud.aperture_f.round() as i32 {
                                0..=3 => 5.6,
                                4..=6 => 8.0,
                                7..=9 => 11.0,
                                10..=13 => 16.0,
                                _ => 2.8,
                            };
                        }
                        if pill_button(ui, "DoF 3D", hud.show_dof_band)
                            .on_hover_text("Shade exact Near→Far Depth-of-Field sharp zone and gold focus plane directly on the 3D terrain")
                            .clicked()
                        {
                            hud.show_dof_band = !hud.show_dof_band;
                        }

                        ui.separator();
                        let band_lbl = if hud.show_canopy_band { "Canopy" } else { "Canopy: Off" };
                        if pill_button(ui, band_lbl, hud.show_canopy_band)
                            .on_hover_text("Toggle translucent 1 m CHM/LiDAR canopy horizon band")
                            .clicked()
                        {
                            hud.show_canopy_band = !hud.show_canopy_band;
                        }
                        let is_relief = *hc.viewfinder_surface_style == SurfaceStyle::Relief;
                        if pill_button(ui, if is_relief { "Relief" } else { "Sat" }, !is_relief)
                            .on_hover_text("Switch Viewfinder surface between clean Relief and Satellite imagery")
                            .clicked()
                        {
                            *hc.viewfinder_surface_style = if is_relief {
                                SurfaceStyle::Photoreal
                            } else {
                                SurfaceStyle::Relief
                            };
                        }
                        if pill_button(ui, "Shot Sheet", false)
                            .on_hover_text("Export complete Field Shot-Sheet folder (Viewfinder PNG + HTML Light Script + DoF/Exposure card + .ics + .gpx)")
                            .clicked()
                        {
                            actions.export_shot_sheet = true;
                        }
                    });
                });
        });
}

fn strip_non_ascii_prefix(s: &str) -> &str {
    s.trim_start_matches(|c: char| !c.is_ascii_alphanumeric() && c != '-' && c != '+')
        .trim()
}

fn fmt_hour_hhmm(h: f32) -> String {
    let clamped = h.rem_euclid(24.0);
    let mut hh = clamped.floor() as u32;
    let mut mm = ((clamped - clamped.floor()) * 60.0).round() as u32;
    if mm >= 60 {
        mm = 0;
        hh = (hh + 1) % 24;
    }
    format!("{:02}:{:02}", hh % 24, mm)
}

pub fn draw_hud(ctx: &egui::Context, hud: &mut HudState, hc: &mut HudContext<'_>) -> HudActions {
    let mut actions = HudActions::default();

    draw_viewfinder_overlay(ctx, hud, hc, &mut actions);
    draw_sky_arc_overlay(ctx, hc, &mut actions);
    draw_command_palette(ctx, hud, hc, &mut actions);

    let active_v = hc.scrubbed_verdict.or_else(|| hc.weather.map(|r| &r.verdict));
    let screen_h = ctx.content_rect().height().max(520.0);

    // 1. SINGLE UNIFIED COLLAPSIBLE LEFT GLASS PANEL
    egui::Area::new(egui::Id::unique("pp_unified_panel"))
        .anchor(Align2::LEFT_TOP, Vec2::new(12.0, 12.0))
        .show(ctx, |ui| {
            glass_frame().show(ui, |ui| {
                if hud.panel_collapsed {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        if pill_button(ui, ">", true)
                            .on_hover_text("Expand LightFinder control panel")
                            .clicked()
                        {
                            hud.panel_collapsed = false;
                        }
                        draw_icon(ui, UiIcon::Mountain, 15.0);
                        ui.label(
                            egui::RichText::new(format!(
                                "{} · {}",
                                hc.active_name,
                                fmt_hour_hhmm(*hc.local_hour)
                            ))
                            .strong()
                            .size(12.0)
                            .color(Color32::from_rgb(254, 249, 195)),
                        );
                        if let Some(v) = active_v {
                            draw_icon(ui, weather_icon_from_verdict(v), 14.0);
                            ui.label(
                                egui::RichText::new(&v.headline)
                                    .size(11.5)
                                    .color(Color32::from_rgb(226, 232, 240)),
                            );
                        }
                    });
                    return;
                }

                ui.set_width(382.0);
                ui.spacing_mut().item_spacing.y = 5.0;

                // ROW 1: Brand + Location Selector + Search + Coords + Collapse
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.5;
                    draw_icon(ui, UiIcon::Mountain, 15.0);
                    ui.label(
                        egui::RichText::new("LightFinder")
                            .strong()
                            .size(13.0)
                            .color(Color32::from_rgb(253, 224, 71)),
                    );

                    egui::ComboBox::from_id_salt("landmark_combo")
                        .selected_text(hc.active_name)
                        .width(138.0)
                        .show_ui(ui, |ui| {
                            for preset in PRESET_LANDMARKS {
                                let sel = preset.name == hc.active_name;
                                if ui
                                    .selectable_label(
                                        sel,
                                        format!("{} ({})", preset.name, preset.region),
                                    )
                                    .clicked()
                                {
                                    actions.switch_preset = Some(preset);
                                }
                            }
                        });

                    if icon_pill_button(ui, UiIcon::Search, "", hud.show_place_search)
                        .on_hover_text("Search any mountain, park, or trailhead by name")
                        .clicked()
                    {
                        hud.show_place_search = !hud.show_place_search;
                        if hud.show_place_search {
                            hud.show_custom_coords = false;
                        }
                    }

                    if icon_pill_button(ui, UiIcon::Pin, "", hud.show_custom_coords)
                        .on_hover_text("Jump to custom Lat / Lon")
                        .clicked()
                    {
                        hud.show_custom_coords = !hud.show_custom_coords;
                        if hud.show_custom_coords {
                            hud.show_place_search = false;
                            if hud.custom_lat_str.is_empty() {
                                hud.custom_lat_str = format!("{:.4}", hc.lat);
                                hud.custom_lon_str = format!("{:.4}", hc.lon);
                            }
                        }
                    }

                    if pill_button(ui, "⌘K", hud.show_command_palette)
                        .on_hover_text("Spotlight Command Palette (⌘K): jump to presets, trip stops, shots, trails, or paste Google/Apple Maps links")
                        .clicked()
                    {
                        hud.show_command_palette = !hud.show_command_palette;
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if pill_button(ui, "<", false)
                            .on_hover_text("Collapse panel for full-screen 3D view")
                            .clicked()
                        {
                            hud.panel_collapsed = true;
                        }
                        if hc.terrain_loading || hc.weather_loading || hc.clouds_loading {
                            ui.spinner();
                        }
                    });
                });

                // Inline Place Search Drawer
                if hud.show_place_search {
                    ui.horizontal(|ui| {
                        let resp = ui.add(
                            egui::TextEdit::singleline(&mut hud.place_query)
                                .hint_text("Search Mt Whitney, Zion, Rainier...")
                                .desired_width(250.0),
                        );
                        let enter_hit =
                            resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                        if pill_button(ui, "Go", true).clicked() || enter_hit {
                            let q = hud.place_query.trim().to_string();
                            if q.len() >= 2 {
                                actions.run_place_search = Some(q);
                            }
                        }
                        if hc.place_loading {
                            ui.spinner();
                        }
                        if ui.small_button("x").clicked() {
                            hud.show_place_search = false;
                        }
                    });
                    if let Some(err) = hc.place_error {
                        ui.horizontal(|ui| {
                            draw_icon(ui, UiIcon::Warning, 13.0);
                            ui.label(
                                egui::RichText::new(err)
                                    .size(10.5)
                                    .color(Color32::from_rgb(252, 165, 165)),
                            );
                        });
                    }
                    if !hc.place_results.is_empty() {
                        ui.horizontal_wrapped(|ui| {
                            for p in hc.place_results.iter().take(6) {
                                if pill_button(ui, &p.display_label(), false).clicked() {
                                    actions.switch_custom =
                                        Some((p.lat, p.lon, Some(p.name.clone())));
                                    hud.show_place_search = false;
                                }
                            }
                        });
                    }
                }

                // Inline Custom Lat/Lon Drawer
                if hud.show_custom_coords {
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("Lat:").size(11.0).color(Color32::LIGHT_GRAY));
                        ui.add(
                            egui::TextEdit::singleline(&mut hud.custom_lat_str).desired_width(78.0),
                        );
                        ui.label(egui::RichText::new("Lon:").size(11.0).color(Color32::LIGHT_GRAY));
                        ui.add(
                            egui::TextEdit::singleline(&mut hud.custom_lon_str).desired_width(86.0),
                        );
                        if pill_button(ui, "Go", true).clicked() {
                            if let (Ok(la), Ok(lo)) = (
                                hud.custom_lat_str.trim().parse::<f64>(),
                                hud.custom_lon_str.trim().parse::<f64>(),
                            ) {
                                actions.switch_custom =
                                    Some((la.clamp(-80.0, 80.0), lo.clamp(-180.0, 180.0), None));
                                hud.show_custom_coords = false;
                            }
                        }
                    });
                }

                // ROW 2: Date Stepper + Live Time Readout + Sunrise / Sunset / Milky Way / Timelapse
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    if pill_button(ui, "<", false)
                        .on_hover_text("Previous day forecast")
                        .clicked()
                    {
                        actions.step_day = -1;
                    }
                    ui.label(
                        egui::RichText::new(hc.date_str)
                            .monospace()
                            .size(10.8)
                            .color(Color32::from_rgb(226, 232, 240)),
                    );
                    if pill_button(ui, ">", false)
                        .on_hover_text("Next day forecast")
                        .clicked()
                    {
                        actions.step_day = 1;
                    }
                    ui.add_space(2.0);
                    ui.label(
                        egui::RichText::new(fmt_hour_hhmm(*hc.local_hour))
                            .monospace()
                            .strong()
                            .size(12.0)
                            .color(Color32::from_rgb(254, 249, 195)),
                    );

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        if hc.timelapse_playing
                            && pill_button(ui, hc.timelapse_speed_label, true)
                                .on_hover_text("Cycle shadow-sweep time-lapse speed (1× / 2× / 4×)")
                                .clicked()
                        {
                            actions.cycle_timelapse_speed = true;
                        }
                        let play_lbl = if hc.timelapse_playing {
                            "⏸"
                        } else {
                            "▶ Golden"
                        };
                        if pill_button(ui, play_lbl, hc.timelapse_playing)
                            .on_hover_text(
                                "Animate 3D terrain shadows, clouds & Camera POV smoothly across the golden window",
                            )
                            .clicked()
                        {
                            actions.toggle_timelapse = true;
                        }
                        if icon_pill_button(ui, UiIcon::Moon, "", hc.sun_el_deg < -10.0)
                            .on_hover_text(
                                "Jump to tonight's best dark-sky Milky Way hour & tilt up into the night sky",
                            )
                            .clicked()
                        {
                            actions.jump_milky_way = true;
                        }
                        let ss_tip = format!(
                            "Jump to Sunset Golden Hour ({}, ~21 min before sunset)",
                            fmt_hour_hhmm(hc.sunset_golden_hour)
                        );
                        if icon_pill_button(
                            ui,
                            UiIcon::Sunset,
                            "",
                            (*hc.local_hour - hc.sunset_golden_hour).abs() < 0.25,
                        )
                        .on_hover_text(ss_tip)
                        .clicked()
                        {
                            actions.jump_hour = Some(hc.sunset_golden_hour);
                        }
                        let sr_tip = format!(
                            "Jump to Sunrise Golden Hour ({})",
                            fmt_hour_hhmm(hc.sunrise_golden_hour)
                        );
                        if icon_pill_button(
                            ui,
                            UiIcon::Sunrise,
                            "",
                            (*hc.local_hour - hc.sunrise_golden_hour).abs() < 0.25,
                        )
                        .on_hover_text(sr_tip)
                        .clicked()
                        {
                            actions.jump_hour = Some(hc.sunrise_golden_hour);
                        }
                    });
                });

                // ROW 2b: Unified 24h Light-Indicator Time Scrubber (Burn-Index + True Light Cutoff)
                {
                    let bar_w = ui.available_width().clamp(240.0, 465.0);
                    let (hit_rect, resp) = ui.allocate_exact_size(
                        Vec2::new(bar_w, 22.0),
                        egui::Sense::click_and_drag(),
                    );
                    let track_rect = hit_rect.shrink2(Vec2::new(4.0, 4.0));
                    let p = ui.painter_at(hit_rect);
                    let x_of = |hr: f32| -> f32 {
                        track_rect.left() + (hr.clamp(0.0, 24.0) / 24.0) * track_rect.width()
                    };

                    // Track base background
                    p.rect_filled(
                        track_rect,
                        CornerRadius::same(4),
                        Color32::from_rgba_unmultiplied(15, 23, 42, 230),
                    );
                    let sr_off = hc
                        .target_light_cutoff
                        .and_then(|c| c.official_sunrise_h)
                        .unwrap_or((hc.sunrise_golden_hour - 0.35).max(4.5));
                    let ss_off = hc
                        .target_light_cutoff
                        .and_then(|c| c.official_sunset_h)
                        .unwrap_or((hc.sunset_golden_hour + 0.35).min(21.5));
                    let seg_w = track_rect.width() / 48.0;
                    for slot in 0..48 {
                        let hr = (slot as f32 + 0.5) * 0.5;
                        let col = if hr < sr_off - 0.55 || hr > ss_off + 0.55 {
                            Color32::from_rgba_unmultiplied(15, 23, 52, 220)
                        } else if hr < sr_off || hr > ss_off {
                            Color32::from_rgba_unmultiplied(45, 76, 148, 205)
                        } else {
                            let near_gold =
                                ((hr - sr_off).abs() < 1.1) || ((hr - ss_off).abs() < 1.1);
                            if near_gold {
                                let sc = hc
                                    .weather
                                    .map(|r| {
                                        r.verdict_for_hour(hr.round().clamp(0.0, 23.0) as usize)
                                            .1
                                            .light_quality_score
                                    })
                                    .unwrap_or(65);
                                if sc >= 75 {
                                    Color32::from_rgba_unmultiplied(245, 158, 11, 230)
                                } else if sc >= 55 {
                                    Color32::from_rgba_unmultiplied(251, 191, 36, 200)
                                } else {
                                    Color32::from_rgba_unmultiplied(148, 163, 184, 160)
                                }
                            } else {
                                Color32::from_rgba_unmultiplied(56, 116, 178, 148)
                            }
                        };
                        let r = Rect::from_min_size(
                            Pos2::new(
                                track_rect.left() + slot as f32 * seg_w,
                                track_rect.top() + 1.0,
                            ),
                            Vec2::new(seg_w + 0.5, track_rect.height() - 2.0),
                        );
                        let rounding = if slot == 0 {
                            CornerRadius {
                                nw: 3,
                                sw: 3,
                                ne: 0,
                                se: 0,
                            }
                        } else if slot == 47 {
                            CornerRadius {
                                nw: 0,
                                sw: 0,
                                ne: 3,
                                se: 3,
                            }
                        } else {
                            CornerRadius::ZERO
                        };
                        p.rect_filled(r, rounding, col);
                    }

                    // Highlight ridge-lost sunlight minutes & True First Light / True Cutoff markers
                    if let Some(c) = hc.target_light_cutoff {
                        if let (Some(o_sr), Some(t_sr)) =
                            (c.official_sunrise_h, c.true_first_light_h)
                        {
                            if t_sr > o_sr + 0.03 {
                                let lost = Rect::from_min_max(
                                    Pos2::new(x_of(o_sr), track_rect.top() + 1.0),
                                    Pos2::new(x_of(t_sr), track_rect.bottom() - 1.0),
                                );
                                p.rect_filled(
                                    lost,
                                    CornerRadius::ZERO,
                                    Color32::from_rgba_unmultiplied(15, 23, 42, 165),
                                );
                            }
                            let x = x_of(t_sr);
                            p.line_segment(
                                [
                                    Pos2::new(x, track_rect.top() - 1.0),
                                    Pos2::new(x, track_rect.bottom() + 1.0),
                                ],
                                Stroke::new(1.8, Color32::from_rgb(253, 224, 71)),
                            );
                        }
                        if let (Some(o_ss), Some(t_ss)) = (c.official_sunset_h, c.true_cutoff_h) {
                            if o_ss > t_ss + 0.03 {
                                let lost = Rect::from_min_max(
                                    Pos2::new(x_of(t_ss), track_rect.top() + 1.0),
                                    Pos2::new(x_of(o_ss), track_rect.bottom() - 1.0),
                                );
                                p.rect_filled(
                                    lost,
                                    CornerRadius::ZERO,
                                    Color32::from_rgba_unmultiplied(15, 23, 42, 165),
                                );
                            }
                            let x = x_of(t_ss);
                            p.line_segment(
                                [
                                    Pos2::new(x, track_rect.top() - 1.0),
                                    Pos2::new(x, track_rect.bottom() + 1.0),
                                ],
                                Stroke::new(1.8, Color32::from_rgb(251, 146, 60)),
                            );
                        }
                    }

                    // 24-Hour Photographic Light-Type Color Ribbon along top edge of scrubber track
                    if !hc.hourly_archetypes.is_empty() {
                        let ribbon_h = 3.5;
                        for &(hr, arch_id, _pct) in hc.hourly_archetypes {
                            let x0 = x_of(hr as f32);
                            let x1 = x_of((hr + 1).min(24) as f32);
                            let [r, g, b] = arch_id.rgb_accent();
                            let seg = Rect::from_min_max(
                                Pos2::new(x0, track_rect.top()),
                                Pos2::new(x1, track_rect.top() + ribbon_h),
                            );
                            p.rect_filled(
                                seg,
                                CornerRadius::ZERO,
                                Color32::from_rgba_unmultiplied(r, g, b, 225),
                            );
                        }
                    }

                    // Subtle 6a / 12p / 6p scale reference ticks & faint labels inside track
                    for (tick_h, lbl) in [(6.0, "6a"), (12.0, "12p"), (18.0, "6p")] {
                        let tx = x_of(tick_h);
                        p.line_segment(
                            [
                                Pos2::new(tx, track_rect.bottom() - 3.0),
                                Pos2::new(tx, track_rect.bottom()),
                            ],
                            Stroke::new(0.8, Color32::from_rgba_unmultiplied(248, 250, 252, 110)),
                        );
                        p.text(
                            Pos2::new(tx, track_rect.center().y),
                            egui::Align2::CENTER_CENTER,
                            lbl,
                            egui::FontId::monospace(8.0),
                            Color32::from_rgba_unmultiplied(248, 250, 252, 140),
                        );
                    }

                    // Track crisp border
                    let border_col = if resp.hovered() || resp.dragged() {
                        Color32::from_rgba_unmultiplied(253, 224, 71, 130)
                    } else {
                        Color32::from_rgba_unmultiplied(148, 163, 184, 85)
                    };
                    p.rect_stroke(
                        track_rect,
                        CornerRadius::same(4),
                        Stroke::new(0.8, border_col),
                        egui::StrokeKind::Inside,
                    );

                    // Faint hover hairline preview when hovering over track
                    let hover_hr = resp.hover_pos().map(|pos| {
                        let frac = ((pos.x - track_rect.left()) / track_rect.width().max(1.0))
                            .clamp(0.0, 1.0);
                        ((frac * 24.0 * 20.0).round() / 20.0).clamp(0.0, 23.95)
                    });
                    if let Some(hh) = hover_hr {
                        if !resp.dragged() {
                            let hx = x_of(hh);
                            p.line_segment(
                                [
                                    Pos2::new(hx, track_rect.top()),
                                    Pos2::new(hx, track_rect.bottom()),
                                ],
                                Stroke::new(
                                    1.2,
                                    Color32::from_rgba_unmultiplied(255, 255, 255, 135),
                                ),
                            );
                        }
                    }

                    // Tactile draggable thumb handle at current local_hour
                    let px = x_of(*hc.local_hour);
                    let active = resp.hovered() || resp.dragged();
                    if active {
                        let glow_rect = Rect::from_center_size(
                            Pos2::new(px, track_rect.center().y),
                            Vec2::new(11.0, 20.0),
                        );
                        p.rect_filled(
                            glow_rect,
                            CornerRadius::same(5),
                            Color32::from_rgba_unmultiplied(254, 240, 138, 65),
                        );
                    }
                    let thumb_rect = Rect::from_center_size(
                        Pos2::new(px, track_rect.center().y),
                        Vec2::new(7.5, 18.0),
                    );
                    p.rect_filled(
                        thumb_rect,
                        CornerRadius::same(3),
                        if active {
                            Color32::from_rgb(254, 249, 195)
                        } else {
                            Color32::WHITE
                        },
                    );
                    p.rect_stroke(
                        thumb_rect,
                        CornerRadius::same(3),
                        Stroke::new(1.3, Color32::from_rgb(15, 23, 42)),
                        egui::StrokeKind::Outside,
                    );
                    p.line_segment(
                        [
                            Pos2::new(px, thumb_rect.top() + 4.5),
                            Pos2::new(px, thumb_rect.bottom() - 4.5),
                        ],
                        Stroke::new(1.0, Color32::from_rgba_unmultiplied(15, 23, 42, 165)),
                    );

                    // Cursor feedback & smooth scrubbing
                    if resp.dragged() {
                        ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
                        if let Some(pos) = resp.interact_pointer_pos() {
                            let frac = ((pos.x - track_rect.left()) / track_rect.width().max(1.0))
                                .clamp(0.0, 1.0);
                            *hc.local_hour =
                                ((frac * 24.0 * 20.0).round() / 20.0).clamp(0.0, 23.95);
                        }
                    } else if resp.drag_stopped() {
                        actions.jump_hour = Some(*hc.local_hour);
                    } else if resp.clicked() {
                        if let Some(pos) = resp.interact_pointer_pos() {
                            let frac = ((pos.x - track_rect.left()) / track_rect.width().max(1.0))
                                .clamp(0.0, 1.0);
                            let new_h = ((frac * 24.0 * 20.0).round() / 20.0).clamp(0.0, 23.95);
                            actions.jump_hour = Some(new_h);
                        }
                    } else if resp.hovered() {
                        ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
                    }

                    let tip = if let Some(hh) = hover_hr {
                        format!(
                            "Scrub to {} · 24h Burn-Index & 3D Light Cutoff\nGold = First Light · Orange = True Cutoff · Dark = ridge-lost sun",
                            fmt_hour_hhmm(hh)
                        )
                    } else {
                        "24h Burn-Index & 3D Terrain Light Cutoff scrubber (Gold = First Light · Orange = True Cutoff · Dark = ridge-lost sun)\nClick or drag to scrub time".to_string()
                    };
                    resp.on_hover_text(tip);
                }

                // ROW 3: Camera Mode + Layer Toggles + Surface Style
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 3.0;
                    for (mode, lbl, tip) in [
                        (CameraMode::Map2D, "2D", "Top-down north-up 2D map"),
                        (CameraMode::Orbit, "3D", "3D free-orbit terrain"),
                        (CameraMode::Viewfinder, "Lens", "Ground tripod viewfinder"),
                    ] {
                        if pill_button(ui, lbl, hc.camera.mode == mode)
                            .on_hover_text(tip)
                            .clicked()
                        {
                            hc.camera.set_mode(mode);
                        }
                    }
                    ui.separator();
                    if icon_pill_button(ui, UiIcon::SunRays, "", *hc.show_light_rays)
                        .on_hover_text("Toggle 3D Light-Ray Vector Field & Shadow Boundaries")
                        .clicked()
                    {
                        *hc.show_light_rays = !*hc.show_light_rays;
                    }
                    if icon_pill_button(ui, UiIcon::Cloud, "", *hc.show_volumetric_clouds)
                        .on_hover_text("Toggle 3D Volumetric Fluid Clouds")
                        .clicked()
                    {
                        *hc.show_volumetric_clouds = !*hc.show_volumetric_clouds;
                    }
                    if icon_pill_button(ui, UiIcon::Trail, "", *hc.show_trails)
                        .on_hover_text("Toggle 3D Lighting-Spectrum Trail Ribbons")
                        .clicked()
                    {
                        *hc.show_trails = !*hc.show_trails;
                    }
                    if pill_button(ui, "Arc", *hc.show_sky_arc)
                        .on_hover_text("Toggle 3D Sun & Moon Sky Trajectory Arcs with clickable time ticks")
                        .clicked()
                    {
                        *hc.show_sky_arc = !*hc.show_sky_arc;
                    }
                    if hc.active_goes_nowcast.is_some() {
                        if pill_button(ui, "IR", *hc.show_satellite_overlay)
                            .on_hover_text(
                                "Drape live geostationary satellite cloud-top radar (GOES / Meteosat / Himawari-9) & clearing edges onto the 3D/2D terrain",
                            )
                            .clicked()
                        {
                            *hc.show_satellite_overlay = !*hc.show_satellite_overlay;
                        }
                    }
                    ui.separator();
                    for (st, lbl) in [
                        (SurfaceStyle::Photoreal, "Sat"),
                        (SurfaceStyle::Topo, "Topo"),
                        (SurfaceStyle::Relief, "Relief"),
                        (SurfaceStyle::LightMap, "Light"),
                    ] {
                        let resp = pill_button(ui, lbl, *hc.surface_style == st);
                        let resp = if st == SurfaceStyle::LightMap {
                            resp.on_hover_text(
                                "3D Photographic Light Quality Map: Gold=Raking · Rose=Alpenglow · Cyan=Mist · Slate=Softbox · Indigo=Ridge Shadow",
                            )
                        } else {
                            resp
                        };
                        if resp.clicked() {
                            *hc.surface_style = st;
                        }
                    }
                });

                if *hc.surface_style == SurfaceStyle::LightMap {
                    ui.add_space(2.0);
                    Frame::NONE
                        .fill(Color32::from_rgba_unmultiplied(15, 23, 42, 205))
                        .stroke(Stroke::new(
                            0.7,
                            Color32::from_rgba_unmultiplied(245, 158, 11, 95),
                        ))
                        .corner_radius(CornerRadius::same(6))
                        .inner_margin(Margin::symmetric(6, 3))
                        .show(ui, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = Vec2::new(6.0, 2.0);
                                for (col, lbl) in [
                                    (Color32::from_rgb(251, 191, 36), "Raking Gold"),
                                    (Color32::from_rgb(251, 113, 133), "Alpenglow"),
                                    (Color32::from_rgb(56, 189, 248), "Mist/Breakout"),
                                    (Color32::from_rgb(148, 163, 184), "Softbox"),
                                    (Color32::from_rgb(99, 102, 241), "Ridge Shadow"),
                                    (Color32::from_rgb(186, 230, 253), "Harsh Sun"),
                                ] {
                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing.x = 3.0;
                                        let (dot_r, _) = ui.allocate_exact_size(
                                            Vec2::new(7.0, 7.0),
                                            egui::Sense::hover(),
                                        );
                                        ui.painter()
                                            .circle_filled(dot_r.center(), 3.3, col);
                                        ui.label(
                                            egui::RichText::new(lbl)
                                                .size(8.8)
                                                .color(Color32::from_rgb(226, 232, 240)),
                                        );
                                    });
                                }
                            });
                        });
                }

                ui.separator();

                // HERO WEATHER VERDICT + CONDITIONS + SIM OVERRIDE
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 5.0;
                    if let Some(v) = active_v {
                        draw_icon(ui, weather_icon_from_verdict(v), 17.0);
                        ui.label(
                            egui::RichText::new(&v.headline)
                                .strong()
                                .size(14.0)
                                .color(Color32::from_rgb(254, 249, 195)),
                        );
                        let conf_col = match v.confidence {
                            ConfidenceTier::High => Color32::from_rgb(52, 211, 153),
                            ConfidenceTier::Medium => Color32::from_rgb(251, 191, 36),
                            ConfidenceTier::Low => Color32::from_rgb(248, 113, 113),
                        };
                        Frame::NONE
                            .fill(Color32::from_rgba_unmultiplied(
                                conf_col.r(),
                                conf_col.g(),
                                conf_col.b(),
                                30,
                            ))
                            .stroke(Stroke::new(0.8, conf_col))
                            .corner_radius(CornerRadius::same(6))
                            .inner_margin(Margin::symmetric(5, 1))
                            .show(ui, |ui| {
                                ui.label(
                                    egui::RichText::new(v.confidence.short_label())
                                        .size(10.0)
                                        .color(conf_col),
                                );
                            });
                    } else if let Some(err) = hc.weather_error {
                        draw_icon(ui, UiIcon::Warning, 14.0);
                        ui.label(
                            egui::RichText::new(err)
                                .size(11.0)
                                .color(Color32::from_rgb(252, 165, 165)),
                        );
                    } else if hc.weather_loading {
                        ui.spinner();
                        ui.label(
                            egui::RichText::new("Fetching NOAA NWS + HRRR...")
                                .size(11.5)
                                .color(Color32::from_rgb(203, 213, 225)),
                        );
                    } else {
                        ui.label(
                            egui::RichText::new("Weather unavailable (click refresh)")
                                .size(11.0)
                                .color(Color32::from_rgb(148, 163, 184)),
                        );
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if icon_pill_button(ui, UiIcon::Refresh, "", false)
                            .on_hover_text("Refresh live weather forecast")
                            .clicked()
                        {
                            actions.refresh_weather = true;
                        }
                        let sim_label = match *hc.weather_override {
                            WeatherOverride::Live => "Live".to_string(),
                            other => other.label().to_string(),
                        };
                        egui::ComboBox::from_id_salt("weather_sim_combo")
                            .selected_text(sim_label)
                            .width(72.0)
                            .show_ui(ui, |ui| {
                                for ov in [
                                    WeatherOverride::Live,
                                    WeatherOverride::GoldenClear,
                                    WeatherOverride::Rainstorm,
                                    WeatherOverride::Snowstorm,
                                    WeatherOverride::CoastalFog,
                                ] {
                                    let label = if ov == WeatherOverride::Live {
                                        "Live Forecast"
                                    } else {
                                        ov.label()
                                    };
                                    if ui
                                        .selectable_label(*hc.weather_override == ov, label)
                                        .clicked()
                                    {
                                        *hc.weather_override = ov;
                                        actions.rebuild_clouds = true;
                                    }
                                }
                            });
                    });
                });

                let header_used_h = (ui.cursor().top() - 12.0).clamp(88.0, 260.0);
                let target_body_h = ((screen_h * 0.75) - header_used_h)
                    .clamp(280.0, (screen_h - header_used_h - 36.0).max(280.0));
                egui::ScrollArea::vertical()
                    .id_salt("pp_left_panel_scroll")
                    .min_scrolled_height(target_body_h)
                    .max_height(target_body_h)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                if let Some(v) = active_v {
                    ui.horizontal(|ui| {
                        let cond_clean = strip_non_ascii_prefix(&v.conditions_pill);
                        ui.label(
                            egui::RichText::new(cond_clean)
                                .size(11.5)
                                .color(Color32::from_rgb(226, 232, 240)),
                        )
                        .on_hover_text(hc.active_region);
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let tier_str = hc
                                .weather
                                .map(|r| {
                                    if r.used_nested_grid {
                                        format!("NWS+HRRR · {}k trees", hc.tree_count / 1000)
                                    } else if r.nws.is_some() {
                                        format!("NWS+OM · {}ms", r.fetch_ms)
                                    } else {
                                        format!("Tier 1 · {}ms", r.fetch_ms)
                                    }
                                })
                                .unwrap_or_else(|| {
                                    format!("Sun {:.0}°/{:.1}°", hc.sun_az_deg, hc.sun_el_deg)
                                });
                            ui.label(
                                egui::RichText::new(tier_str)
                                    .size(9.8)
                                    .color(Color32::from_rgb(148, 163, 184)),
                            );
                        });
                    });

                    // Inclement Weather Hazard Badges & Boom-or-Bust Warning
                    if !v.hazards.is_empty() || v.swing_warning.is_some() {
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = Vec2::new(4.0, 3.0);
                            for hz in &v.hazards {
                                let (bg, fg) = match hz.severity {
                                    HazardSeverity::Warning => (
                                        Color32::from_rgba_unmultiplied(239, 68, 68, 48),
                                        Color32::from_rgb(254, 202, 202),
                                    ),
                                    HazardSeverity::Advisory => (
                                        Color32::from_rgba_unmultiplied(56, 189, 248, 42),
                                        Color32::from_rgb(186, 230, 253),
                                    ),
                                    HazardSeverity::Info => (
                                        Color32::from_rgba_unmultiplied(148, 163, 184, 34),
                                        Color32::from_rgb(226, 232, 240),
                                    ),
                                };
                                Frame::NONE
                                    .fill(bg)
                                    .stroke(Stroke::new(0.8, fg.gamma_multiply(0.75)))
                                    .corner_radius(CornerRadius::same(7))
                                    .inner_margin(Margin::symmetric(5, 2))
                                    .show(ui, |ui| {
                                        ui.horizontal(|ui| {
                                            ui.spacing_mut().item_spacing.x = 3.5;
                                            draw_icon(
                                                ui,
                                                hazard_icon_from_label(&hz.short_label),
                                                12.0,
                                            );
                                            ui.label(
                                                egui::RichText::new(&hz.short_label)
                                                    .size(10.5)
                                                    .strong()
                                                    .color(fg),
                                            )
                                            .on_hover_text(&hz.detail);
                                        });
                                    });
                            }
                            if let Some(ref sw) = v.swing_warning {
                                Frame::NONE
                                    .fill(Color32::from_rgba_unmultiplied(245, 158, 11, 36))
                                    .stroke(Stroke::new(0.8, Color32::from_rgb(251, 191, 36)))
                                    .corner_radius(CornerRadius::same(7))
                                    .inner_margin(Margin::symmetric(5, 2))
                                    .show(ui, |ui| {
                                        ui.label(
                                            egui::RichText::new("+/- Boom-or-bust")
                                                .size(10.5)
                                                .color(Color32::from_rgb(254, 240, 138)),
                                        )
                                        .on_hover_text(sw);
                                    });
                            }
                        });
                    }
                }

                // UNIFIED COMPOSITION CONE + CAMERA POV + SPOT CARD (no duplicate stacked cards!)
                if let Some(hit) = hc.clicked_hit {
                    draw_clicked_spot_card(ui, hud, hc, hit, &mut actions);
                } else if let Some(cone) = hc.composition_cone.copied() {
                    draw_composition_card(ui, hud, hc, &cone, &mut actions);
                }

                ui.separator();

                // OFFLINE TRIP PACK STATUS PILL (shown whenever running from a loaded offline Trip Pack)
                if let Some(note) = hc.loaded_offline_pack_note {
                    Frame::NONE
                        .fill(Color32::from_rgba_unmultiplied(16, 185, 129, 32))
                        .stroke(Stroke::new(0.8, Color32::from_rgb(52, 211, 153)))
                        .corner_radius(CornerRadius::same(6))
                        .inner_margin(Margin::symmetric(6, 2))
                        .show(ui, |ui| {
                            ui.label(
                                egui::RichText::new(note)
                                    .size(9.8)
                                    .strong()
                                    .color(Color32::from_rgb(167, 243, 208)),
                            );
                        });
                }

                // UNIFIED PHOTOGRAPHER-FIRST TAB BAR (5 Core Tabs + Pro toggle for deep diagnostics)
                let active_tab = hud.active_drawer.unwrap_or(HudDrawer::Brief);
                if matches!(
                    active_tab,
                    HudDrawer::Astro | HudDrawer::RayLab | HudDrawer::CameraScene
                ) {
                    hud.advanced_pro_mode = true;
                }
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 3.0;
                    let trails_lbl = if hc.trails.is_empty() {
                        "Trails".to_string()
                    } else {
                        format!("Trails {}", hc.trails.len())
                    };
                    let shots_lbl = if hc.saved_shots.is_empty() {
                        "Shots".to_string()
                    } else {
                        format!("Shots {}", hc.saved_shots.len())
                    };
                    let trip_lbl = if hc.trip_stops.is_empty() {
                        "Trip".to_string()
                    } else {
                        format!("Trip {}", hc.trip_stops.len())
                    };
                    for (d, lbl) in [
                        (HudDrawer::Brief, "Brief".to_string()),
                        (HudDrawer::Trails, trails_lbl),
                        (HudDrawer::Trip, trip_lbl),
                        (HudDrawer::Shots, shots_lbl),
                        (HudDrawer::Hunt, "Hunt".to_string()),
                        (HudDrawer::Webcams, "Cams".to_string()),
                    ] {
                        if pill_button(ui, &lbl, active_tab == d).clicked() {
                            hud.active_drawer = Some(d);
                            if d == HudDrawer::Hunt
                                && hc.hunt_report.is_none()
                                && !hc.hunt_loading
                            {
                                actions.run_hunt = true;
                            }
                            if d == HudDrawer::Trip
                                && hc.trip_matrix.is_none()
                                && !hc.trip_stops.is_empty()
                                && !hc.trip_scanning
                            {
                                actions.run_trip_matrix_scan = true;
                            }
                            if d == HudDrawer::Webcams
                                && hc.webcams.is_empty()
                                && !hc.webcams_loading
                            {
                                actions.request_webcams = true;
                            }
                        }
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if pill_button(ui, "Pro", hud.advanced_pro_mode)
                            .on_hover_text("Toggle specialist tabs (Astro · Ray Lab · Scene)")
                            .clicked()
                        {
                            hud.advanced_pro_mode = !hud.advanced_pro_mode;
                            if !hud.advanced_pro_mode
                                && matches!(
                                    active_tab,
                                    HudDrawer::Astro | HudDrawer::RayLab | HudDrawer::CameraScene
                                )
                            {
                                hud.active_drawer = Some(HudDrawer::Brief);
                            }
                        }
                    });
                });
                if hud.advanced_pro_mode {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 3.5;
                        ui.label(
                            egui::RichText::new("PRO:")
                                .strong()
                                .size(9.2)
                                .color(Color32::from_rgb(148, 163, 184)),
                        );
                        for (d, lbl) in [
                            (HudDrawer::Astro, "Astro Calendar"),
                            (HudDrawer::RayLab, "Ray Lab"),
                            (HudDrawer::CameraScene, "Scene & Tiles"),
                        ] {
                            if pill_button(ui, lbl, active_tab == d).clicked() {
                                hud.active_drawer = Some(d);
                                if d == HudDrawer::Astro
                                    && hc.astro_report.is_none()
                                    && !hc.astro_loading
                                {
                                    actions.request_astro_calendar = true;
                                }
                            }
                        }
                    });
                }
                ui.add_space(2.0);

                match hud.active_drawer.unwrap_or(HudDrawer::Brief) {
                    HudDrawer::Brief => draw_brief_tab(ui, hud, hc, active_v, &mut actions),
                    HudDrawer::Trails => draw_trails_tab(ui, hud, hc, &mut actions),
                    HudDrawer::Trip => draw_trip_tab(ui, hud, hc, &mut actions),
                    HudDrawer::Shots => draw_shots_and_packs_tab(ui, hud, hc, &mut actions),
                    HudDrawer::Hunt => draw_hunt_tab(ui, hud, hc, &mut actions),
                    HudDrawer::Astro => draw_astro_tab(ui, hc, &mut actions),
                    HudDrawer::Webcams => draw_webcams_tab(ui, hc, &mut actions),
                    HudDrawer::RayLab => draw_raylab_tab(ui, hc),
                    HudDrawer::CameraScene => draw_scene_tab(ui, hc, &mut actions),
                }
                });
            });
        });

    // 2. TINY UNOBTRUSIVE COMPASS + STREAM STATUS PILL (Top-Right corner of 3D viewport)
    egui::Area::new(egui::Id::unique("pp_compass_pill"))
        .anchor(Align2::RIGHT_TOP, Vec2::new(-12.0, 12.0))
        .show(ctx, |ui| {
            let hdg = hc.camera.compass_heading_deg();
            let lbl = format!("{} {:.0}°", compass_cardinal(hdg), hdg);
            glass_frame().inner_margin(Margin::symmetric(8, 5)).show(ui, |ui| {
                ui.horizontal(|ui| {
                    if hc.weather_drifted_km >= 10.0
                        && icon_pill_button(
                            ui,
                            UiIcon::Target,
                            &format!("Forecast Here ({:.0}km)", hc.weather_drifted_km),
                            true,
                        )
                        .on_hover_text(
                            "Fetch live NOAA NWS, HRRR 3 km & USGS trails for this panned location",
                        )
                        .clicked()
                    {
                        actions.sync_weather_here = true;
                    }
                    if hc.stream_in_flight {
                        ui.spinner();
                    }
                    if icon_pill_button(ui, UiIcon::Compass, &lbl, hdg < 2.0 || hdg > 358.0)
                        .on_hover_text("Click to reset camera North-Up")
                        .clicked()
                    {
                        hc.camera.reset_north_up();
                    }
                });
            });
        });

    actions
}

/// Compact, mutually-exclusive Lens & Triplet controls rendered right beneath the Camera POV preview:
/// - Selecting any single focal length (`14..400mm`) or dragging the slider renders ONLY that 1 cone.
/// - Selecting any Triplet (`20/35/70`, `35/70/135`, `70/200/400`) renders all 3 color-coded nested cones.
fn draw_lens_controls_inline(
    ui: &mut egui::Ui,
    cone: &CompositionCone,
    telemetry: Option<&CompositionTelemetry>,
    actions: &mut HudActions,
) {
    ui.add_space(3.0);
    // Continuous Focal Length Slider (14mm - 400mm) + active cone-count pill
    ui.horizontal(|ui| {
        let mut f_mm = cone.focal_mm;
        let resp = ui.add(
            egui::Slider::new(&mut f_mm, 14.0..=400.0)
                .logarithmic(true)
                .fixed_decimals(0)
                .suffix(" mm"),
        );
        if resp.changed() {
            actions.set_composition_focal_mm = Some(f_mm);
        }
        let mode_lbl = if cone.show_nested {
            "3-Cone Trio"
        } else {
            "Single Cone"
        };
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(
                egui::RichText::new(mode_lbl)
                    .size(9.4)
                    .strong()
                    .color(if cone.show_nested {
                        Color32::from_rgb(125, 211, 252)
                    } else {
                        Color32::from_rgb(253, 224, 71)
                    }),
            );
        });
    });

    // Single-cone focal length chips (clicking ANY renders ONLY that single cone!)
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(3.0, 3.0);
        for fl in [14.0_f32, 20.0, 35.0, 50.0, 70.0, 135.0, 200.0, 400.0] {
            let active = !cone.show_nested && (cone.focal_mm - fl).abs() <= 2.0;
            if pill_button(ui, &format!("{:.0}", fl), active)
                .on_hover_text(format!("Render only the {:.0}mm single light cone", fl))
                .clicked()
            {
                actions.set_composition_focal_mm = Some(fl);
            }
        }
    });

    // Triplet presets (clicking ANY renders all 3 nested cones simultaneously!)
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        ui.label(
            egui::RichText::new("Trio:")
                .size(9.2)
                .color(Color32::from_rgb(148, 163, 184)),
        );
        for preset in [
            LensTrioPreset::Wide20_35_70,
            LensTrioPreset::Mid35_70_135,
            LensTrioPreset::Tele70_200_400,
        ] {
            let p_f = preset.focals_mm();
            let active = cone.show_nested
                && (cone.nested_focals_mm[0] - p_f[0]).abs() < 2.0
                && (cone.nested_focals_mm[1] - p_f[1]).abs() < 2.0
                && (cone.nested_focals_mm[2] - p_f[2]).abs() < 2.0;
            if pill_button(ui, preset.label(), active)
                .on_hover_text("Render all 3 nested focal-length cones simultaneously")
                .clicked()
            {
                actions.apply_lens_trio = Some(preset);
            }
        }
    });

    if cone.show_nested {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 8.0;
            for (i, &f) in cone.nested_focals_mm.iter().enumerate() {
                let rgb = NESTED_CONE_COLORS_RGB[i];
                let col = Color32::from_rgb(
                    (rgb[0] * 255.0) as u8,
                    (rgb[1] * 255.0) as u8,
                    (rgb[2] * 255.0) as u8,
                );
                let is_p = i as u8 == cone.primary_idx;
                let lbl = if is_p {
                    format!("● {:.0}mm*", f)
                } else {
                    format!("● {:.0}mm", f)
                };
                let mut rt = egui::RichText::new(lbl).size(9.6).color(col);
                if is_p {
                    rt = rt.strong();
                }
                if ui
                    .add(egui::Label::new(rt).sense(egui::Sense::click()))
                    .on_hover_text("Preview this lens inside the active 3-cone triplet")
                    .clicked()
                {
                    actions.select_triplet_slot = Some(i as u8);
                }
            }
        });
    }

    if let Some(tel) = telemetry {
        let dist_mi = tel.distance_m / 1609.34;
        let frame_w_str = if tel.frame_width_at_target_m >= 1600.0 {
            format!("{:.2} mi", tel.frame_width_at_target_m / 1609.34)
        } else {
            format!("{:.0} m", tel.frame_width_at_target_m)
        };
        ui.label(
            egui::RichText::new(format!(
                "{:.2} mi · {} {:.0}° · Frame {} ({:.0}° HFOV) · {:.0}% ground · {}",
                dist_mi,
                compass_cardinal(tel.bearing_deg),
                tel.bearing_deg,
                frame_w_str,
                tel.hfov_deg,
                tel.visible_ground_pct,
                tel.light_label,
            ))
            .size(9.4)
            .color(Color32::from_rgb(186, 204, 224)),
        );
    }
}

fn draw_composition_card(
    ui: &mut egui::Ui,
    hud: &mut HudState,
    hc: &mut HudContext<'_>,
    cone: &CompositionCone,
    actions: &mut HudActions,
) {
    Frame::NONE
        .fill(Color32::from_rgba_unmultiplied(18, 28, 46, 212))
        .stroke(Stroke::new(
            1.0,
            Color32::from_rgba_unmultiplied(56, 189, 248, 130),
        ))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(8, 6))
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 4.0;
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 5.0;
                draw_icon(ui, UiIcon::Camera, 13.0);
                ui.label(
                    egui::RichText::new(format!("COMPOSITION · {:.0}mm", cone.focal_mm))
                        .strong()
                        .size(11.0)
                        .color(Color32::from_rgb(125, 211, 252)),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .small_button("x")
                        .on_hover_text("Clear composition cone")
                        .clicked()
                    {
                        actions.clear_composition_cone = true;
                    }
                    if pill_button(ui, "Save", false)
                        .on_hover_text("Save this tripod -> target shot & lens to your Shots tab & Offline Packs")
                        .clicked()
                    {
                        let default_name = if hud.shot_name_draft.trim().is_empty() {
                            format!("{:.0}mm Shot", cone.focal_mm)
                        } else {
                            hud.shot_name_draft.trim().to_string()
                        };
                        actions.save_current_shot = Some(default_name);
                    }
                    if pill_button(ui, "Fullscreen", true)
                        .on_hover_text("Jump main 3D viewport into this exact camera lens")
                        .clicked()
                    {
                        actions.preview_composition_shot = true;
                    }
                });
            });

            if let Some(mini) = hc.composition_mini_3d {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 3.5;
                    if pill_button(ui, "Camera POV", hud.spot_viz_mode == SpotVizMode::CameraPov)
                        .clicked()
                    {
                        hud.spot_viz_mode = SpotVizMode::CameraPov;
                    }
                    if pill_button(ui, "3D Cone", hud.spot_viz_mode == SpotVizMode::Mini3DCone)
                        .clicked()
                    {
                        hud.spot_viz_mode = SpotVizMode::Mini3DCone;
                    }
                });
                if hud.spot_viz_mode == SpotVizMode::Mini3DCone {
                    draw_interactive_mini_3d_cone(ui, hud, mini);
                } else {
                    draw_camera_pov_pip(ui, hud, hc, cone, actions);
                }
            } else {
                draw_camera_pov_pip(ui, hud, hc, cone, actions);
            }

            draw_lens_controls_inline(ui, cone, hc.composition_telemetry, actions);
            draw_alignment_finder_section(ui, hc, actions);
        });
    ui.add_space(3.0);
}

fn draw_clicked_spot_card(
    ui: &mut egui::Ui,
    hud: &mut HudState,
    hc: &mut HudContext<'_>,
    hit: TerrainHit,
    actions: &mut HudActions,
) {
    Frame::NONE
        .fill(Color32::from_rgba_unmultiplied(24, 34, 52, 195))
        .stroke(Stroke::new(
            0.9,
            Color32::from_rgba_unmultiplied(253, 224, 71, 105),
        ))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(8, 6))
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 3.5;
            // Header row: Trail snap name (if snapped to trail!) or elevation + actions
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                if let Some(spot) = hc.spot_inspection {
                    if let Some(ref snap) = spot.trail_snap {
                        draw_icon(ui, UiIcon::Trail, 13.0);
                        ui.label(
                            egui::RichText::new(&snap.trail_name)
                                .strong()
                                .size(11.5)
                                .color(Color32::from_rgb(254, 240, 138)),
                        );
                    } else {
                        draw_icon(ui, UiIcon::Pin, 13.0);
                        ui.label(
                            egui::RichText::new(format!(
                                "{:.0} ft · Slope {:.0}°",
                                hit.elev_m * 3.28084,
                                hit.slope_deg
                            ))
                            .strong()
                            .size(11.5)
                            .color(Color32::from_rgb(254, 240, 138)),
                        );
                    }
                } else {
                    draw_icon(ui, UiIcon::Pin, 13.0);
                    ui.label(
                        egui::RichText::new(format!("{:.0} ft Spot", hit.elev_m * 3.28084))
                            .strong()
                            .size(11.5)
                            .color(Color32::from_rgb(254, 240, 138)),
                    );
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .small_button("x")
                        .on_hover_text("Clear tripod spot & composition light cone")
                        .clicked()
                    {
                        actions.clear_clicked_hit = true;
                        actions.clear_composition_cone = true;
                    }
                    if pill_button(ui, "Target", hud.click_mode == ClickInspectMode::Target)
                        .on_hover_text("Next map click sets a new subject peak")
                        .clicked()
                    {
                        hud.click_mode = ClickInspectMode::Target;
                    }
                    if pill_button(ui, "Tripod", hud.click_mode == ClickInspectMode::Tripod)
                        .on_hover_text("Next map click inspects a trail/tripod vantage")
                        .clicked()
                    {
                        hud.click_mode = ClickInspectMode::Tripod;
                    }
                    if let Some(cone) = hc.composition_cone {
                        if pill_button(ui, "Save", false)
                            .on_hover_text("Save this tripod -> target shot & lens to your Shots tab & Offline Packs")
                            .clicked()
                        {
                            let default_name = if hud.shot_name_draft.trim().is_empty() {
                                format!("{:.0}mm Shot", cone.focal_mm)
                            } else {
                                hud.shot_name_draft.trim().to_string()
                            };
                            actions.save_current_shot = Some(default_name);
                        }
                    } else if icon_pill_button(ui, UiIcon::Camera, "Stand", true)
                        .on_hover_text("Jump 3D viewfinder camera to eye-level at this spot")
                        .clicked()
                    {
                        actions.stand_at_hit = Some(hit);
                    }
                });
            });

            // Trail hike sub-metrics + Personal Hiking Pace selector when clicked on a trail
            if let Some(spot) = hc.spot_inspection {
                if let Some(ref snap) = spot.trail_snap {
                    let rt_mi = (snap.distance_from_trailhead_mi * 2.0).max(0.2);
                    let paced_up = ((snap.hike_minutes_to_spot as f64)
                        / hc.hiking_pace.speed_multiplier())
                        .round()
                        .max(5.0) as u32;
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 3.0;
                        ui.label(
                            egui::RichText::new(format!(
                                "{:.1} mi RT · +{} ft · {}m up",
                                rt_mi, snap.gain_to_spot_ft, paced_up
                            ))
                            .size(9.8)
                            .color(Color32::from_rgb(186, 230, 253)),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            for pace in [HikingPace::Fast, HikingPace::Standard, HikingPace::Slow] {
                                if pill_button(ui, pace.label(), hc.hiking_pace == pace)
                                    .on_hover_text(format!("Hiking pace {}", pace.mph_hint()))
                                    .clicked()
                                {
                                    actions.set_hiking_pace = Some(pace);
                                }
                            }
                        });
                    });
                }
            }

            if hc.composition_cone.is_none() {
                ui.label(
                    egui::RichText::new(
                        "2-finger click terrain to aim 3D lens cones · 1-finger click map (or Esc) to reset",
                    )
                    .size(9.5)
                    .color(Color32::from_rgb(125, 211, 252)),
                );
            }

            if let Some(tgt) = hc.custom_target_name {
                ui.horizontal(|ui| {
                    draw_icon(ui, UiIcon::Target, 11.5);
                    ui.label(
                        egui::RichText::new(format!("Subject: {}", tgt))
                            .size(10.0)
                            .color(Color32::from_rgb(125, 211, 252)),
                    );
                });
            }

            // Instant 3D Line-of-Sight status & 64-pt profile plot
            if let Some(spot) = hc.spot_inspection {
                let (is_vis, status_txt, status_col) = if let Some(rep) = hc.sightline_report {
                    let los = &rep.sightline;
                    if los.is_visible {
                        (
                            true,
                            format!(
                                "Clear View ({:.0}%) to {} · {:.1} mi · {:.0}° {} · {}",
                                (spot.visibility_fraction * 100.0).max(50.0),
                                rep.target_name,
                                los.distance_to_landmark_miles,
                                los.bearing_to_landmark_deg,
                                los.compass_direction,
                                los.recommended_focal_length_mm
                            ),
                            Color32::from_rgb(52, 211, 153),
                        )
                    } else {
                        let dist_txt = rep
                            .obstruction_distance_miles
                            .map(|d| format!(" at {:.1} mi", d))
                            .unwrap_or_default();
                        (
                            false,
                            format!(
                                "Blocked (+{:.0} ft ridge{}) to {}",
                                rep.max_obstruction_above_ray_ft, dist_txt, rep.target_name
                            ),
                            Color32::from_rgb(248, 113, 113),
                        )
                    }
                } else if spot.is_visible {
                    (
                        true,
                        format!(
                            "Clear View ({:.0}%) to {} · {:.1} mi · {:.0}° {} · {}",
                            spot.visibility_fraction * 100.0,
                            spot.target_name,
                            spot.distance_miles,
                            spot.bearing_deg,
                            spot.compass_dir,
                            spot.recommended_focal_mm
                        ),
                        Color32::from_rgb(52, 211, 153),
                    )
                } else {
                    let dist_txt = spot
                        .obstruction_dist_miles
                        .map(|d| format!(" at {:.1} mi", d))
                        .unwrap_or_default();
                    (
                        false,
                        format!(
                            "Blocked (+{:.0} ft ridge{}) to {}",
                            spot.max_obstruction_ft, dist_txt, spot.target_name
                        ),
                        Color32::from_rgb(248, 113, 113),
                    )
                };

                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    draw_icon(
                        ui,
                        if is_vis { UiIcon::Eye } else { UiIcon::EyeBlocked },
                        13.0,
                    );
                    ui.label(
                        egui::RichText::new(status_txt)
                            .size(10.5)
                            .strong()
                            .color(status_col),
                    );
                });

                // Hyper-Local 3D Terrain True First Light & True Light Cutoff Timer!
                if let Some(ref cutoff) = spot.target_cutoff {
                    draw_light_cutoff_strip(ui, cutoff, &spot.target_name, actions);
                }

                if let (Some(cone), Some(mini)) = (hc.composition_cone, hc.composition_mini_3d) {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 3.5;
                        if pill_button(ui, "Camera POV", hud.spot_viz_mode == SpotVizMode::CameraPov)
                            .on_hover_text(
                                "Live GPU 3:2 DSLR Camera Viewfinder from tripod O toward target T",
                            )
                            .clicked()
                        {
                            hud.spot_viz_mode = SpotVizMode::CameraPov;
                        }
                        if pill_button(ui, "3D Cone", hud.spot_viz_mode == SpotVizMode::Mini3DCone)
                            .on_hover_text("Interactive rotatable 3D light-cone terrain diorama")
                            .clicked()
                        {
                            hud.spot_viz_mode = SpotVizMode::Mini3DCone;
                        }
                        if pill_button(ui, "2D Profile", hud.spot_viz_mode == SpotVizMode::Profile2D)
                            .on_hover_text("64-point 2D sightline elevation profile")
                            .clicked()
                        {
                            hud.spot_viz_mode = SpotVizMode::Profile2D;
                        }
                        if hud.spot_viz_mode == SpotVizMode::CameraPov {
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui
                                        .small_button("Fullscreen")
                                        .on_hover_text("Jump main 3D viewport into this exact camera lens")
                                        .clicked()
                                    {
                                        actions.preview_composition_shot = true;
                                    }
                                },
                            );
                        } else if hud.spot_viz_mode == SpotVizMode::Mini3DCone {
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    let aim_dx = mini.target_norm[0] - mini.origin_norm[0];
                                    let aim_dz = mini.target_norm[2] - mini.origin_norm[2];
                                    let aim_bearing = aim_dx.atan2(-aim_dz).to_degrees();
                                    if ui
                                        .small_button("POV")
                                        .on_hover_text("Look over tripod shoulder through light cone")
                                        .clicked()
                                    {
                                        hud.mini3d_yaw_deg = (aim_bearing + 180.0).rem_euclid(360.0);
                                        hud.mini3d_pitch_deg = 17.0;
                                        hud.mini3d_zoom = 1.18;
                                        hud.mini3d_user_orbited = true;
                                    }
                                    if ui
                                        .small_button("Side")
                                        .on_hover_text("Side elevation view of light cone vs ridges")
                                        .clicked()
                                    {
                                        hud.mini3d_yaw_deg = (aim_bearing + 90.0).rem_euclid(360.0);
                                        hud.mini3d_pitch_deg = 16.0;
                                        hud.mini3d_zoom = 1.05;
                                        hud.mini3d_user_orbited = true;
                                    }
                                    if ui
                                        .small_button("Top")
                                        .on_hover_text("Top-down footprint map view")
                                        .clicked()
                                    {
                                        hud.mini3d_yaw_deg = 0.0;
                                        hud.mini3d_pitch_deg = 84.0;
                                        hud.mini3d_zoom = 0.96;
                                        hud.mini3d_user_orbited = true;
                                    }
                                    if ui
                                        .small_button("3/4")
                                        .on_hover_text("Reset to 3/4 sculptural orbit angle")
                                        .clicked()
                                    {
                                        hud.mini3d_yaw_deg = mini.default_yaw_deg;
                                        hud.mini3d_pitch_deg = 32.0;
                                        hud.mini3d_zoom = 1.0;
                                        hud.mini3d_user_orbited = true;
                                    }
                                },
                            );
                        }
                    });
                    match hud.spot_viz_mode {
                        SpotVizMode::CameraPov => {
                            draw_camera_pov_pip(ui, hud, hc, cone, actions);
                        }
                        SpotVizMode::Mini3DCone => {
                            draw_interactive_mini_3d_cone(ui, hud, mini);
                        }
                        SpotVizMode::Profile2D => {
                            if let Some(rep) = hc.sightline_report {
                                draw_sightline_profile_plot(ui, rep);
                            } else {
                                draw_fast_sightline_profile_plot(ui, &spot.profile_64, spot.is_visible);
                            }
                        }
                    }
                    // Tight unified Lens & Triplet Controls directly beneath the Camera POV / 3D Cone!
                    draw_lens_controls_inline(ui, cone, hc.composition_telemetry, actions);
                    // Reverse Sun & Moon Alignment Finder (365-day O -> T calendar chips)
                    draw_alignment_finder_section(ui, hc, actions);
                } else if let Some(rep) = hc.sightline_report {
                    draw_sightline_profile_plot(ui, rep);
                } else {
                    draw_fast_sightline_profile_plot(ui, &spot.profile_64, spot.is_visible);
                }

                // BEST TIME(S) OF DAY AT THIS EXACT SPOT (Conditions-Aware!)
                if !spot.best_windows.is_empty() {
                    ui.add_space(2.0);
                    ui.horizontal(|ui| {
                        draw_icon(ui, UiIcon::Clock, 11.5);
                        ui.label(
                            egui::RichText::new(
                                "BEST TIMES TODAY (click to preview light & shadows)",
                            )
                            .strong()
                            .size(9.5)
                            .color(Color32::from_rgb(148, 163, 184)),
                        );
                    });
                    for w in &spot.best_windows {
                        let sw_col = Color32::from_rgb(
                            w.lighting_rgb[0],
                            w.lighting_rgb[1],
                            w.lighting_rgb[2],
                        );
                        let is_now = (*hc.local_hour - w.peak_hour).abs() <= 0.45;
                        let bg = if is_now {
                            Color32::from_rgba_unmultiplied(245, 158, 11, 34)
                        } else {
                            Color32::from_rgba_unmultiplied(15, 23, 42, 165)
                        };
                        let stroke = if is_now {
                            Stroke::new(0.9, Color32::from_rgb(251, 191, 36))
                        } else {
                            Stroke::new(0.7, Color32::from_rgba_unmultiplied(148, 163, 184, 42))
                        };
                        let row_resp = Frame::NONE
                            .fill(bg)
                            .stroke(stroke)
                            .corner_radius(CornerRadius::same(6))
                            .inner_margin(Margin::symmetric(6, 3))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 5.0;
                                    // Spectrum color dot
                                    let (dr, _) = ui.allocate_exact_size(
                                        Vec2::splat(8.0),
                                        egui::Sense::hover(),
                                    );
                                    ui.painter().circle_filled(dr.center(), 4.0, sw_col);

                                    ui.label(
                                        egui::RichText::new(format!(
                                            "{}–{}",
                                            fmt_hour_hhmm(w.start_hour),
                                            fmt_hour_hhmm(w.end_hour)
                                        ))
                                        .monospace()
                                        .strong()
                                        .size(10.5)
                                        .color(Color32::from_rgb(248, 250, 252)),
                                    );
                                    ui.label(
                                        egui::RichText::new(&w.lighting_label)
                                            .size(10.2)
                                            .color(sw_col),
                                    );
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            let sc_col = if w.score >= 70 {
                                                Color32::from_rgb(52, 211, 153)
                                            } else if w.score >= 45 {
                                                Color32::from_rgb(251, 191, 36)
                                            } else {
                                                Color32::from_rgb(148, 163, 184)
                                            };
                                            ui.label(
                                                egui::RichText::new(format!("{}/100", w.score))
                                                    .strong()
                                                    .size(10.2)
                                                    .color(sc_col),
                                            );
                                        },
                                    );
                                });
                                let sun_tag = if w.subject_sunlit {
                                    "Subject sunlit"
                                } else {
                                    "Indirect/shadow"
                                };
                                ui.label(
                                    egui::RichText::new(format!(
                                        "{} · {}",
                                        w.conditions_note, sun_tag
                                    ))
                                    .size(9.6)
                                    .color(Color32::from_rgb(148, 163, 184)),
                                );
                                let transit_line = w
                                    .transit_plan
                                    .as_ref()
                                    .map(|tp| tp.summary_line.as_str())
                                    .or(w.departure_hint.as_deref());
                                if let Some(dep) = transit_line {
                                    let needs_lamp = w
                                        .transit_plan
                                        .as_ref()
                                        .map(|tp| tp.headlamp_needed)
                                        .unwrap_or(w.headlamp_needed);
                                    let dep_col = if needs_lamp {
                                        Color32::from_rgb(251, 191, 36)
                                    } else {
                                        Color32::from_rgb(125, 211, 252)
                                    };
                                    ui.label(
                                        egui::RichText::new(dep)
                                            .size(9.3)
                                            .color(dep_col),
                                    );
                                }
                            })
                            .response
                            .interact(egui::Sense::click())
                            .on_hover_text("Click to jump 3D lighting to this optimal window");
                        if row_resp.clicked() {
                            actions.jump_hour = Some(w.peak_hour);
                        }
                    }
                } else {
                    ui.label(
                        egui::RichText::new(&spot.overall_note)
                            .size(10.0)
                            .color(Color32::from_rgb(148, 163, 184)),
                    );
                }
            } else if hc.sightline_loading {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(
                        egui::RichText::new("Raycasting 3D sightline...")
                            .size(10.5)
                            .color(Color32::LIGHT_GRAY),
                    );
                });
            }
        });
}

/// Renders clickable hyper-local 3D terrain **True First Light** & **True Light Cutoff** pills
/// compared against official flat-horizon sunrise/sunset (showing ridge azimuth & distance).
fn draw_light_cutoff_strip(
    ui: &mut egui::Ui,
    cutoff: &TerrainLightCutoff,
    target_label: &str,
    actions: &mut HudActions,
) {
    if cutoff.true_first_light_h.is_none() && cutoff.true_cutoff_h.is_none() {
        return;
    }
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(4.0, 2.5);
        if let Some(fl_h) = cutoff.true_first_light_h {
            let delta = if cutoff.sunrise_delay_min >= 2 {
                format!(" (+{}m)", cutoff.sunrise_delay_min)
            } else {
                String::new()
            };
            let lbl = format!("First Light {}{}", fmt_hour_hhmm(fl_h), delta);
            let off_s = cutoff
                .official_sunrise_h
                .map(fmt_hour_hhmm)
                .unwrap_or_else(|| "—".to_string());
            let ridge_s = match (cutoff.sunrise_ridge_az_deg, cutoff.sunrise_ridge_dist_mi) {
                (Some(az), Some(mi)) if cutoff.sunrise_delay_min >= 2 => {
                    format!(" · delayed by {} ridge ({:.1} mi)", compass_cardinal(az), mi)
                }
                _ => " · unobstructed eastern horizon".to_string(),
            };
            let tip = format!(
                "True 3D terrain first direct sunlight on {} (official flat sunrise {}){}\nClick to jump to First Light!",
                target_label, off_s, ridge_s
            );
            let btn = egui::Button::new(
                egui::RichText::new(lbl)
                    .monospace()
                    .size(9.2)
                    .color(Color32::from_rgb(254, 240, 138)),
            )
            .fill(Color32::from_rgba_unmultiplied(245, 158, 11, 28))
            .stroke(Stroke::new(0.75, Color32::from_rgba_unmultiplied(251, 191, 36, 150)))
            .corner_radius(CornerRadius::same(6));
            if ui.add(btn).on_hover_text(tip).clicked() {
                actions.jump_hour = Some((fl_h + 0.04).min(23.5));
            }
        }
        if let Some(co_h) = cutoff.true_cutoff_h {
            let delta = if cutoff.sunset_early_min >= 2 {
                format!(" (-{}m)", cutoff.sunset_early_min)
            } else {
                String::new()
            };
            let lbl = format!("True Cutoff {}{}", fmt_hour_hhmm(co_h), delta);
            let off_s = cutoff
                .official_sunset_h
                .map(fmt_hour_hhmm)
                .unwrap_or_else(|| "—".to_string());
            let ridge_s = match (cutoff.sunset_ridge_az_deg, cutoff.sunset_ridge_dist_mi) {
                (Some(az), Some(mi)) if cutoff.sunset_early_min >= 2 => {
                    format!(
                        " · loses direct sun {}m early behind {} ridge ({:.1} mi)",
                        cutoff.sunset_early_min,
                        compass_cardinal(az),
                        mi
                    )
                }
                _ => " · clear western horizon".to_string(),
            };
            let tip = format!(
                "True 3D terrain last direct sunlight on {} (official flat sunset {}){}\nClick to jump 5 min before cutoff!",
                target_label, off_s, ridge_s
            );
            let col = if cutoff.sunset_early_min >= 10 {
                Color32::from_rgb(251, 146, 60)
            } else {
                Color32::from_rgb(253, 186, 116)
            };
            let btn = egui::Button::new(
                egui::RichText::new(lbl)
                    .monospace()
                    .size(9.2)
                    .color(Color32::from_rgb(255, 237, 213)),
            )
            .fill(Color32::from_rgba_unmultiplied(234, 88, 12, 34))
            .stroke(Stroke::new(0.8, col))
            .corner_radius(CornerRadius::same(6));
            if ui.add(btn).on_hover_text(tip).clicked() {
                actions.jump_hour = Some((co_h - 0.08).max(0.0));
            }
        }
    });
}

/// Formats `"YYYY-MM-DD"` as a compact `"Nov 19"` calendar label for alignment chips.
fn fmt_short_date(date_str: &str) -> String {
    let mut parts = date_str.split('-');
    let _y = parts.next();
    let m: usize = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
    let d: u32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
    const MONTHS: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    if (1..=12).contains(&m) && d > 0 {
        format!("{} {}", MONTHS[m - 1], d)
    } else {
        date_str.to_string()
    }
}

/// Estimates golden-hour/daylight/twilight `EV100` and recommended shutter + ISO for any aperture
/// `aperture_f` (`f/1.4..f/22`) and optional inline ND filter stops (`0 | 3 | 6 | 10`).
pub fn estimate_exposure_for_aperture(
    sun_el_deg: f32,
    direct_transmittance: f32,
    storm_darkening: f32,
    aperture_f: f32,
    nd_stops: u8,
) -> (f32, String, u32) {
    let base_ev = if sun_el_deg >= 18.0 {
        14.7
    } else if sun_el_deg >= 6.0 {
        12.3 + (sun_el_deg - 6.0) / 12.0 * 2.4
    } else if sun_el_deg >= 0.0 {
        9.8 + (sun_el_deg / 6.0) * 2.5
    } else if sun_el_deg >= -6.0 {
        4.2 + ((sun_el_deg + 6.0) / 6.0) * 5.6
    } else if sun_el_deg >= -12.0 {
        -1.2 + ((sun_el_deg + 12.0) / 6.0) * 5.4
    } else {
        -2.0
    };
    let att = (0.18 + 0.82 * direct_transmittance.clamp(0.0, 1.0))
        * (1.0 - 0.52 * storm_darkening.clamp(0.0, 1.0));
    let ev100 = (base_ev + att.max(0.06).log2()).clamp(-3.0, 16.0);
    let iso: u32 = if ev100 < 2.5 {
        1600
    } else if ev100 < 6.8 {
        400
    } else {
        100
    };
    let ev_iso = ev100 + (iso as f32 / 100.0).log2();
    let ap = aperture_f.clamp(1.2, 32.0);
    let base_shutter_s = (ap * ap) / 2.0_f32.powf(ev_iso);
    let shutter_s = base_shutter_s * 2.0_f32.powi(nd_stops.min(16) as i32);
    let shutter_str = if shutter_s < 0.35 {
        let denom = (1.0 / shutter_s).max(1.0);
        const STOPS: [f32; 13] = [
            4.0, 8.0, 15.0, 30.0, 60.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0,
            16000.0,
        ];
        let snapped = STOPS
            .iter()
            .copied()
            .min_by(|a, b| (a - denom).abs().partial_cmp(&(b - denom).abs()).unwrap())
            .unwrap_or(125.0);
        format!("1/{:.0}s", snapped)
    } else if shutter_s < 9.5 {
        format!("{:.1}s", shutter_s)
    } else if shutter_s < 115.0 {
        format!("{:.0}s", shutter_s)
    } else {
        let mins = (shutter_s / 60.0).min(30.0);
        format!("{:.1}m", mins)
    };
    (ev100, shutter_str, iso)
}

#[cfg(test)]
fn estimate_exposure_readout(
    sun_el_deg: f32,
    direct_transmittance: f32,
    storm_darkening: f32,
    nd_stops: u8,
) -> (f32, String, u32) {
    estimate_exposure_for_aperture(
        sun_el_deg,
        direct_transmittance,
        storm_darkening,
        8.0,
        nd_stops,
    )
}

/// Live Zero-Copy GPU 3:2 DSLR Camera Viewfinder Picture-in-Picture (`420 × 280` offscreen target)
/// with Aspect Crop Matte, Composition Guides, Leica-style nested focal-length crop frames,
/// projected Sun/Moon sky arc, and inline Sensor + DoF/Hyperfocal + ND + Shot-Sheet telemetry.
fn draw_camera_pov_pip(
    ui: &mut egui::Ui,
    hud: &mut HudState,
    hc: &mut HudContext<'_>,
    cone: &CompositionCone,
    actions: &mut HudActions,
) {
    let w = ui.available_width().clamp(250.0, 358.0);
    let h = (w * 2.0 / 3.0).round();
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, h), egui::Sense::click_and_drag());
    if resp.dragged() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::Move);
        let d = resp.drag_delta();
        // Focal-length-aware ball-head sensitivity: crisp wide pan at 14mm, fine micro-framing at 200mm
        let sens = (11.0 / cone.focal_mm.clamp(14.0, 400.0)).clamp(0.05, 0.42);
        if d.x.abs() > 0.01 {
            let raw_yaw = hud.pov_yaw_offset_deg + d.x * sens;
            hud.pov_yaw_offset_deg = ((raw_yaw + 180.0).rem_euclid(360.0)) - 180.0;
        }
        if d.y.abs() > 0.01 {
            hud.pov_sky_tilt_deg = (hud.pov_sky_tilt_deg - d.y * sens).clamp(-65.0, 85.0);
        }
    } else if resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
    }
    if resp.double_clicked() {
        actions.preview_composition_shot = true;
    }
    resp.on_hover_text(
        "Live GPU 3:2 Camera Viewfinder · Drag in any direction to pan & tilt on tripod · Double-click for Fullscreen Lens",
    );

    let p = ui.painter_at(rect);
    p.rect_filled(
        rect,
        CornerRadius::same(7),
        Color32::from_rgba_unmultiplied(9, 15, 29, 248),
    );

    if let Some(tid) = hc.pip_tex_id {
        p.image(
            tid,
            rect,
            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
            Color32::WHITE,
        );
    } else {
        p.text(
            rect.center(),
            Align2::CENTER_CENTER,
            "Rendering Camera POV...",
            egui::FontId::proportional(11.0),
            Color32::from_rgb(148, 163, 184),
        );
    }

    // Build matching PiP camera (with active 360° Pan, Sky Tilt & SensorFormat)
    let mut pov_cam =
        SceneCamera::viewfinder_from_points(cone.origin_world, cone.target_world, cone.focal_mm);
    pov_cam.sensor_format = hud.sensor_format;
    pov_cam.look_az_deg = (pov_cam.look_az_deg + hud.pov_yaw_offset_deg).rem_euclid(360.0);
    pov_cam.look_pitch_deg = (pov_cam.look_pitch_deg + hud.pov_sky_tilt_deg).clamp(-75.0, 85.0);

    // 0. Translucent 1 m CHM/LiDAR Canopy Horizon Band (behind framing guides & sky arcs!)
    if hud.show_canopy_band {
        if let Some(rep) = hc.canopy_horizon {
            draw_canopy_horizon_band(&p, rect, &pov_cam, rep);
        }
    }

    // 1. Pro Aspect Ratio Crop Matte + Composition Guide (Rule of Thirds / Phi / Golden Spiral / Level)
    let _active_frame = draw_pro_framing_overlay(
        &p,
        rect,
        hud.aspect_crop,
        hud.comp_guide,
        pov_cam.look_pitch_deg,
        false,
    );
    let c = rect.center();

    // 2. Leica-style nested focal-length inner crop frames (exact pinhole ratio f_active / f_inner)
    if cone.show_nested {
        for slot in 0..3 {
            let f_inner = cone.nested_focals_mm[slot];
            if f_inner > cone.focal_mm + 1.5 {
                let scale = (cone.focal_mm / f_inner).clamp(0.08, 0.96);
                let crop_size = Vec2::new(rect.width() * scale, rect.height() * scale);
                let crop_rect = Rect::from_center_size(c, crop_size);
                let rgb = NESTED_CONE_COLORS_RGB[slot];
                let col = Color32::from_rgba_unmultiplied(
                    (rgb[0] * 255.0) as u8,
                    (rgb[1] * 255.0) as u8,
                    (rgb[2] * 255.0) as u8,
                    195,
                );
                p.rect_stroke(
                    crop_rect,
                    CornerRadius::same(2),
                    Stroke::new(1.1, col),
                    egui::StrokeKind::Inside,
                );
                p.text(
                    Pos2::new(crop_rect.left() + 3.0, crop_rect.top() + 2.0),
                    Align2::LEFT_TOP,
                    format!("{:.0}mm", f_inner),
                    egui::FontId::monospace(8.5),
                    col,
                );
            }
        }
    }

    // 3. Projected Sun & Moon Sky Arc inside the PiP Camera Viewfinder (matching active Pan & Tilt)!
    let max_pip_seg = rect.width() * 0.6;
    if hc.moon_arc.len() >= 2 {
        let m_stroke = Stroke::new(1.2, Color32::from_rgba_unmultiplied(216, 180, 254, 155));
        for w_pts in hc.moon_arc.windows(2) {
            if w_pts[0].elevation_deg < -1.0 && w_pts[1].elevation_deg < -1.0 {
                continue;
            }
            if let (Some(p0), Some(p1)) = (
                project_celestial_to_rect(&pov_cam, rect, w_pts[0].azimuth_deg, w_pts[0].elevation_deg),
                project_celestial_to_rect(&pov_cam, rect, w_pts[1].azimuth_deg, w_pts[1].elevation_deg),
            ) {
                if p0.distance(p1) <= max_pip_seg {
                    p.line_segment([p0, p1], m_stroke);
                }
            }
        }
    }
    if hc.sun_arc.len() >= 2 {
        let s_stroke = Stroke::new(1.5, Color32::from_rgba_unmultiplied(253, 224, 71, 185));
        for w_pts in hc.sun_arc.windows(2) {
            if w_pts[0].elevation_deg < -1.0 && w_pts[1].elevation_deg < -1.0 {
                continue;
            }
            if let (Some(p0), Some(p1)) = (
                project_celestial_to_rect(&pov_cam, rect, w_pts[0].azimuth_deg, w_pts[0].elevation_deg),
                project_celestial_to_rect(&pov_cam, rect, w_pts[1].azimuth_deg, w_pts[1].elevation_deg),
            ) {
                if p0.distance(p1) <= max_pip_seg {
                    p.line_segment([p0, p1], s_stroke);
                }
            }
        }
    }
    if hc.sun_el_deg > -1.2 {
        if let Some(sp) = project_celestial_to_rect(
            &pov_cam,
            rect,
            hc.sun_az_deg as f64,
            hc.sun_el_deg as f64,
        ) {
            if rect.contains(sp) {
                p.circle_filled(sp, 8.0, Color32::from_rgba_unmultiplied(251, 191, 36, 60));
                p.circle_filled(sp, 4.2, Color32::from_rgb(253, 224, 71));
                p.circle_filled(sp, 2.2, Color32::WHITE);
            }
        }
    }
    if hc.moon_el_deg > -1.2 {
        if let Some(mp) = project_celestial_to_rect(
            &pov_cam,
            rect,
            hc.moon_az_deg as f64,
            hc.moon_el_deg as f64,
        ) {
            if rect.contains(mp) {
                draw_moon_disc(&p, mp, 4.4, hc.moon_illum_frac);
            }
        }
    }

    // 4. Crisp top-left lens + sensor badge + bottom-left Canopy Status badge + outer glass stroke
    let offset_tag = if hud.pov_yaw_offset_deg.abs() >= 0.5 || hud.pov_sky_tilt_deg.abs() >= 0.5 {
        format!(
            " · Δ{:+.0}°/{:+.0}°",
            hud.pov_yaw_offset_deg, hud.pov_sky_tilt_deg
        )
    } else {
        String::new()
    };
    let top_tag = format!(
        "{} {:.0}mm ({}) · {:.0}° {} · {:+.1}°{}",
        hud.sensor_format.short_label(),
        cone.focal_mm,
        hud.aspect_crop.label(),
        pov_cam.look_az_deg,
        compass_cardinal(pov_cam.look_az_deg),
        pov_cam.look_pitch_deg,
        offset_tag
    );
    let galley = p.layout_no_wrap(
        top_tag,
        egui::FontId::monospace(9.1),
        Color32::from_rgb(254, 249, 195),
    );
    let tag_rect = Rect::from_min_size(
        Pos2::new(rect.left() + 6.0, rect.top() + 5.0),
        Vec2::new(galley.size().x + 8.0, galley.size().y + 3.0),
    );
    p.rect_filled(
        tag_rect,
        CornerRadius::same(4),
        Color32::from_rgba_unmultiplied(9, 15, 29, 185),
    );
    p.galley(
        Pos2::new(tag_rect.left() + 4.0, tag_rect.top() + 1.5),
        galley,
        Color32::WHITE,
    );

    // Bottom-left honest Canopy Sightline status badge inside the 3:2 PiP
    let canopy_badge_opt: Option<(String, Color32, Color32, Color32)> =
        if let Some(rep) = hc.canopy_horizon {
            let (fg, bg, border) = canopy_status_colors(rep.status);
            let txt = match rep.status {
                CanopyStatus::Open => format!("Open View ({:.0}m canopy)", rep.overhead_canopy_m),
                CanopyStatus::Partial => "Tree Window (±40 ft)".to_string(),
                CanopyStatus::Occluded => {
                    format!("Tree-Blocked (~{:.0}m)", rep.foreground_max_canopy_m)
                }
                CanopyStatus::Unknown => "Canopy Unchecked".to_string(),
            };
            Some((txt, fg, bg, border))
        } else if hc.canopy_loading {
            Some((
                "Checking canopy...".to_string(),
                Color32::from_rgb(186, 230, 253),
                Color32::from_rgba_unmultiplied(15, 23, 42, 195),
                Color32::from_rgba_unmultiplied(125, 211, 252, 120),
            ))
        } else {
            None
        };
    if let Some((b_txt, b_fg, b_bg, b_border)) = canopy_badge_opt {
        let c_galley = p.layout_no_wrap(b_txt, egui::FontId::proportional(9.2), b_fg);
        let c_h = c_galley.size().y + 3.5;
        let c_rect = Rect::from_min_size(
            Pos2::new(rect.left() + 6.0, rect.bottom() - c_h - 5.0),
            Vec2::new(c_galley.size().x + 9.0, c_h),
        );
        p.rect_filled(c_rect, CornerRadius::same(4), b_bg);
        p.rect_stroke(
            c_rect,
            CornerRadius::same(4),
            Stroke::new(0.75, b_border),
            egui::StrokeKind::Inside,
        );
        p.galley(
            Pos2::new(c_rect.left() + 4.5, c_rect.top() + 1.7),
            c_galley,
            Color32::WHITE,
        );
    }

    p.rect_stroke(
        rect,
        CornerRadius::same(7),
        Stroke::new(0.9, Color32::from_rgba_unmultiplied(251, 191, 36, 105)),
        egui::StrokeKind::Inside,
    );

    // 5. Compact Exposure (auto-switches to NPF / 500-Rule Astro Exposure at night!) + DoF / Focus-Stack Strip
    let f_mm = cone.focal_mm.clamp(14.0, 400.0);
    let focus_m = hud
        .focus_dist_m
        .or_else(|| hc.composition_telemetry.map(|t| t.distance_m))
        .unwrap_or(200.0);
    let dof = compute_depth_of_field(hud.sensor_format, f_mm, hud.aperture_f, focus_m, 2.0);
    let far_lbl = if dof.is_infinity_sharp {
        "∞".to_string()
    } else {
        format!("{:.0}m", dof.far_sharp_m)
    };
    if hc.sun_el_deg < -6.0 {
        let npf_s = ((35.0 * 2.0 + 30.0 * 4.35) / f_mm).clamp(0.5, 30.0);
        let rule500_s = (500.0 / f_mm).clamp(1.0, 30.0);
        let astro_iso = if hc.moon_el_deg > 8.0 && hc.moon_illum_frac > 0.35 {
            1600
        } else {
            3200
        };
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            ui.label(
                egui::RichText::new(format!(
                    "Astro f/2.0 · {:.0}s (NPF) / {:.0}s (500) · ISO {} · eq {:.0}mm",
                    npf_s, rule500_s, astro_iso, dof.eq_focal_mm
                ))
                .monospace()
                .size(9.0)
                .color(Color32::from_rgb(196, 181, 253)),
            );
        });
    } else {
        let (ev100, shutter_s, iso) = estimate_exposure_for_aperture(
            hc.sun_el_deg,
            hc.active_visual.direct_transmittance,
            hc.active_visual.storm_darkening,
            hud.aperture_f,
            hud.nd_filter_stops,
        );
        let nd_tag = if hud.nd_filter_stops > 0 {
            format!(" (ND{})", hud.nd_filter_stops)
        } else {
            String::new()
        };
        let stack_tag = if dof.focus_stack_shots > 1 {
            format!(" · Stack {}×", dof.focus_stack_shots)
        } else {
            String::new()
        };
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            ui.label(
                egui::RichText::new(format!(
                    "f/{:.1} · {}{} · ISO {} · EV {:.1} · {:.1}m→{} (HF {:.1}m){}",
                    hud.aperture_f, shutter_s, nd_tag, iso, ev100, dof.near_sharp_m, far_lbl, dof.hyperfocal_m, stack_tag
                ))
                .monospace()
                .size(8.8)
                .color(if hud.nd_filter_stops > 0 {
                    Color32::from_rgb(125, 211, 252)
                } else {
                    Color32::from_rgb(186, 204, 224)
                }),
            );
        });
    }

    // Pro Optical Bar: Sensor · Aspect Crop · Guide · Aperture · 3D DoF · Shot Sheet
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(3.0, 3.0);
        if pill_button(ui, hud.sensor_format.short_label(), hud.sensor_format != SensorFormat::FullFrame)
            .on_hover_text(format!("Sensor: {} (click to cycle)", hud.sensor_format.label()))
            .clicked()
        {
            hud.sensor_format = hud.sensor_format.next();
        }
        if pill_button(ui, hud.aspect_crop.label(), hud.aspect_crop != AspectCrop::Native3x2)
            .on_hover_text("Cycle aspect-ratio crop matte (3:2 / 4:5 / 16:9 / 65:24 XPan / 1:1)")
            .clicked()
        {
            hud.aspect_crop = hud.aspect_crop.next();
        }
        if pill_button(ui, hud.comp_guide.label(), hud.comp_guide != CompositionGuide::Off)
            .on_hover_text("Cycle composition guide (Thirds / Phi / Golden Spiral / Level / Off)")
            .clicked()
        {
            hud.comp_guide = hud.comp_guide.next();
        }
        let ap_lbl = format!("f/{:.1}", hud.aperture_f);
        if pill_button(ui, &ap_lbl, hud.aperture_f != 8.0)
            .on_hover_text("Cycle aperture f-stop (f/2.8 · f/5.6 · f/8 · f/11 · f/16)")
            .clicked()
        {
            hud.aperture_f = match hud.aperture_f.round() as i32 {
                0..=3 => 5.6,
                4..=6 => 8.0,
                7..=9 => 11.0,
                10..=13 => 16.0,
                _ => 2.8,
            };
        }
        if pill_button(ui, "DoF 3D", hud.show_dof_band)
            .on_hover_text("Shade exact Near→Far Depth-of-Field sharp zone directly on 3D terrain")
            .clicked()
        {
            hud.show_dof_band = !hud.show_dof_band;
        }
        if pill_button(ui, "Shot Sheet", false)
            .on_hover_text("Export complete Field Shot-Sheet folder (Viewfinder PNG + HTML Light Script + DoF/Exposure + .ics + .gpx)")
            .clicked()
        {
            actions.export_shot_sheet = true;
        }
    });
    if let Some(ref st) = hud.shot_sheet_status {
        ui.label(
            egui::RichText::new(st)
                .size(8.8)
                .color(Color32::from_rgb(134, 239, 172)),
        );
    }

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 3.0;
        ui.label(
            egui::RichText::new("ND:")
                .size(9.2)
                .color(Color32::from_rgb(148, 163, 184)),
        );
        for (stops, lbl, tip) in [
            (0u8, "Off", "No ND filter (native exposure)"),
            (3, "3-stop", "ND8 (8× shutter — silky streams)"),
            (6, "6-stop", "ND64 (64× shutter — smooth ocean/clouds)"),
            (10, "10-stop", "ND1000 (1024× shutter — glassy water & streaked clouds)"),
        ] {
            if pill_button(ui, lbl, hud.nd_filter_stops == stops)
                .on_hover_text(tip)
                .clicked()
            {
                hud.nd_filter_stops = stops;
            }
        }
        if hud.pov_yaw_offset_deg.abs() >= 0.5 || hud.pov_sky_tilt_deg.abs() >= 0.5 {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if pill_button(ui, "Reset Aim", false)
                    .on_hover_text("Re-center Camera POV directly onto Target T")
                    .clicked()
                {
                    hud.pov_yaw_offset_deg = 0.0;
                    hud.pov_sky_tilt_deg = 0.0;
                }
            });
        }
    });
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        let band_lbl = if hud.show_canopy_band {
            "Canopy: Band"
        } else {
            "Canopy: Off"
        };
        if pill_button(ui, band_lbl, hud.show_canopy_band)
            .on_hover_text(
                "Toggle translucent 1 m CHM/LiDAR canopy horizon band (dashed gold = ±40 ft gap)",
            )
            .clicked()
        {
            hud.show_canopy_band = !hud.show_canopy_band;
        }
        let is_relief = *hc.viewfinder_surface_style == SurfaceStyle::Relief;
        let surf_lbl = if is_relief {
            "Lens: Relief"
        } else {
            "Lens: Sat"
        };
        if pill_button(ui, surf_lbl, !is_relief)
            .on_hover_text("Toggle Camera Viewfinder terrain surface (clean Relief vs Satellite)")
            .clicked()
        {
            *hc.viewfinder_surface_style = if is_relief {
                SurfaceStyle::Photoreal
            } else {
                SurfaceStyle::Relief
            };
        }
        if let Some(rep) = hc.canopy_horizon {
            ui.label(
                egui::RichText::new(&rep.source)
                    .size(8.8)
                    .color(Color32::from_rgb(148, 163, 184)),
            )
            .on_hover_text(&rep.detail);
        }
    });
}

/// Renders clickable 365-day Sun & bright Moon (`>= 65%`) alignment chips directly behind the
/// aimed composition target `T`, jumping both calendar date and exact minute on click!
fn draw_alignment_finder_section(
    ui: &mut egui::Ui,
    hc: &HudContext<'_>,
    actions: &mut HudActions,
) {
    ui.add_space(3.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.5;
        draw_icon(ui, UiIcon::Midday, 11.5);
        ui.label(
            egui::RichText::new("SUN & MOON ALIGNMENTS BEHIND TARGET (365d)")
                .strong()
                .size(9.3)
                .color(Color32::from_rgb(148, 163, 184)),
        );
    });

    if hc.composition_alignments.is_empty() {
        ui.label(
            egui::RichText::new(
                "No Sun/Moon passes within ±1.25° of this bearing & pitch (try aiming nearer horizon).",
            )
            .size(9.5)
            .color(Color32::from_rgb(120, 134, 154)),
        );
        return;
    }

    // Prioritize showing a balanced mix (up to 2 Sun + 4 Moon, max 6 total) in chronological order
    let mut picked: Vec<&CelestialAlignmentMatch> = Vec::new();
    let mut sun_n = 0usize;
    let mut moon_n = 0usize;
    for m in hc.composition_alignments {
        match m.body {
            CelestialBody::Sun if sun_n < 2 => {
                sun_n += 1;
                picked.push(m);
            }
            CelestialBody::Moon if moon_n < 4 => {
                moon_n += 1;
                picked.push(m);
            }
            _ => {}
        }
        if picked.len() >= 6 {
            break;
        }
    }

    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(4.0, 3.5);
        for m in picked {
            let is_sun = m.body == CelestialBody::Sun;
            let (bg, stroke_col, txt_col) = if is_sun {
                (
                    Color32::from_rgba_unmultiplied(245, 158, 11, 36),
                    Color32::from_rgb(251, 191, 36),
                    Color32::from_rgb(254, 243, 199),
                )
            } else {
                (
                    Color32::from_rgba_unmultiplied(139, 92, 246, 36),
                    Color32::from_rgb(196, 181, 253),
                    Color32::from_rgb(243, 232, 255),
                )
            };
            let is_active =
                m.date_str == hc.date_str && (m.local_hour - *hc.local_hour).abs() < 0.08;
            let chip_lbl = if is_sun {
                format!(
                    "Sun · {} · {}",
                    fmt_short_date(&m.date_str),
                    m.local_time_str
                )
            } else {
                format!(
                    "Moon {:.0}% · {} · {}",
                    m.illuminated_pct.unwrap_or(100.0),
                    fmt_short_date(&m.date_str),
                    m.local_time_str
                )
            };
            let tip = if is_sun {
                format!(
                    "{} on {} at {} (Az {:.1}° · El {:+.1}° · Δ {:.2}°)\nClick to jump date & time straight to alignment!",
                    m.phase_label,
                    m.date_str,
                    m.local_time_str,
                    m.body_az_deg,
                    m.body_el_deg,
                    m.angular_error_deg
                )
            } else {
                format!(
                    "{} ({:.0}% lit) on {} at {} (Az {:.1}° · El {:+.1}° · Δ {:.2}°)\nClick to jump date & time straight to alignment!",
                    m.phase_label,
                    m.illuminated_pct.unwrap_or(100.0),
                    m.date_str,
                    m.local_time_str,
                    m.body_az_deg,
                    m.body_el_deg,
                    m.angular_error_deg
                )
            };
            let btn = egui::Button::new(egui::RichText::new(chip_lbl).size(9.8).color(txt_col))
                .fill(if is_active {
                    stroke_col.gamma_multiply(0.35)
                } else {
                    bg
                })
                .stroke(Stroke::new(if is_active { 1.3 } else { 0.8 }, stroke_col))
                .corner_radius(CornerRadius::same(7));
            if ui.add(btn).on_hover_text(tip).clicked() {
                actions.jump_date_hour = Some((m.date_str.clone(), m.local_hour));
            }
        }
    });
}

/// Interactive freely-rotatable 3D miniature terrain & terrain-clipped light-cone diorama
/// embedded directly inside the HUD card (drag to orbit 360°/tilt, scroll to zoom, zero idle CPU).
fn draw_interactive_mini_3d_cone(
    ui: &mut egui::Ui,
    hud: &mut HudState,
    mini: &CompositionMini3D,
) {
    if !hud.mini3d_user_orbited {
        hud.mini3d_yaw_deg = mini.default_yaw_deg;
    }

    let desired = Vec2::new(ui.available_width().clamp(250.0, 358.0), 184.0);
    let (rect, resp) = ui.allocate_exact_size(desired, egui::Sense::click_and_drag());

    // Handle direct 3D drag orbit, scroll zoom, and double-click reset right inside the card!
    if resp.dragged() {
        let d = resp.drag_delta();
        hud.mini3d_yaw_deg = (hud.mini3d_yaw_deg - d.x * 0.72).rem_euclid(360.0);
        hud.mini3d_pitch_deg = (hud.mini3d_pitch_deg + d.y * 0.55).clamp(8.0, 86.0);
        hud.mini3d_user_orbited = true;
    }
    if resp.hovered() {
        let (scroll_y, pinch, mod_zoom) = ui.input(|i| {
            (
                i.smooth_scroll_delta.y,
                i.zoom_delta(),
                i.modifiers.command || i.modifiers.ctrl || i.modifiers.alt,
            )
        });
        if (pinch - 1.0).abs() > 0.002 {
            hud.mini3d_zoom = (hud.mini3d_zoom * pinch).clamp(0.62, 2.25);
        } else if mod_zoom && scroll_y.abs() > 0.5 {
            hud.mini3d_zoom = (hud.mini3d_zoom * (1.0 + scroll_y * 0.0022)).clamp(0.62, 2.25);
        }
    }
    if resp.double_clicked() {
        hud.mini3d_yaw_deg = mini.default_yaw_deg;
        hud.mini3d_pitch_deg = 32.0;
        hud.mini3d_zoom = 1.0;
        hud.mini3d_user_orbited = false;
    }

    let p = ui.painter_at(rect);
    p.rect_filled(
        rect,
        CornerRadius::same(7),
        Color32::from_rgba_unmultiplied(9, 15, 29, 242),
    );
    p.rect_stroke(
        rect,
        CornerRadius::same(7),
        Stroke::new(0.8, Color32::from_rgba_unmultiplied(56, 189, 248, 82)),
        egui::StrokeKind::Inside,
    );

    // 3D Camera Basis orbiting the diorama center `(0, 0.22, 0)`
    let yaw = hud.mini3d_yaw_deg.to_radians();
    let pitch = hud.mini3d_pitch_deg.to_radians();
    let pivot = [0.0_f32, 0.20, 0.0];
    let cam_dist = 2.88 / hud.mini3d_zoom.clamp(0.62, 2.25);
    let cam_dir = [
        pitch.cos() * yaw.sin(),
        pitch.sin(),
        pitch.cos() * yaw.cos(),
    ];
    let cam_pos = [
        pivot[0] + cam_dir[0] * cam_dist,
        pivot[1] + cam_dir[1] * cam_dist,
        pivot[2] + cam_dir[2] * cam_dist,
    ];
    let cam_fwd = [-cam_dir[0], -cam_dir[1], -cam_dir[2]];
    let cross3 = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let dot3 = |a: [f32; 3], b: [f32; 3]| -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] };
    let norm3 = |a: [f32; 3]| -> [f32; 3] {
        let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt().max(1e-5);
        [a[0] / l, a[1] / l, a[2] / l]
    };

    let raw_right = cross3(cam_fwd, [0.0, 1.0, 0.0]);
    let cam_right = norm3(raw_right);
    let cam_up = norm3(cross3(cam_right, cam_fwd));
    let focal_px = rect.height() * 1.26;
    let center_px = Pos2::new(rect.center().x, rect.center().y + 6.0);

    let project = |pt: [f32; 3]| -> Option<(Pos2, f32)> {
        let rel = [pt[0] - cam_pos[0], pt[1] - cam_pos[1], pt[2] - cam_pos[2]];
        let vz = dot3(rel, cam_fwd);
        if vz <= 0.14 {
            return None;
        }
        let vx = dot3(rel, cam_right);
        let vy = dot3(rel, cam_up);
        Some((
            Pos2::new(
                center_px.x + (vx / vz) * focal_px,
                center_px.y - (vy / vz) * focal_px,
            ),
            vz,
        ))
    };

    // Pre-project all 28×28 terrain grid vertices once (`784` points)
    let proj_grid: Vec<Option<(Pos2, f32)>> = mini.grid_pts.iter().map(|&pt| project(pt)).collect();

    // Helpers to append raw GPU triangles & zero-miter 2-point line quads (100% immune to acute miter spikes!)
    let push_tri = |mesh: &mut egui::Mesh, a: Pos2, b: Pos2, c: Pos2, color: Color32| {
        let base = mesh.vertices.len() as u32;
        let uv = egui::epaint::WHITE_UV;
        mesh.vertices.push(egui::epaint::Vertex { pos: a, uv, color });
        mesh.vertices.push(egui::epaint::Vertex { pos: b, uv, color });
        mesh.vertices.push(egui::epaint::Vertex { pos: c, uv, color });
        mesh.add_triangle(base, base + 1, base + 2);
    };
    let push_seg_quad = |mesh: &mut egui::Mesh, a: Pos2, b: Pos2, half_w: f32, color: Color32| {
        let d = b - a;
        let len = d.length();
        if len < 0.25 {
            return;
        }
        let n = Vec2::new(-d.y / len, d.x / len) * half_w;
        push_tri(mesh, a - n, b - n, b + n, color);
        push_tri(mesh, a - n, b + n, a + n, color);
    };

    // 1. Subtle 3D Topographic Base Plinth Skirts on front-facing edges of the diorama cube
    let g = mini.grid_res;
    let base_y = -0.06_f32;
    let plinth_col = Color32::from_rgba_unmultiplied(18, 27, 45, 225);
    let plinth_edge_col = Color32::from_rgba_unmultiplied(71, 85, 105, 120);
    let mut terrain_mesh = egui::Mesh::default();
    let mut draw_skirt = |indices: &[usize]| {
        for pair in indices.windows(2) {
            let a = mini.grid_pts[pair[0]];
            let b = mini.grid_pts[pair[1]];
            if let (Some((pa, _)), Some((pb, _)), Some((pc, _)), Some((pd, _))) = (
                project(a),
                project(b),
                project([b[0], base_y, b[2]]),
                project([a[0], base_y, a[2]]),
            ) {
                push_tri(&mut terrain_mesh, pa, pb, pc, plinth_col);
                push_tri(&mut terrain_mesh, pa, pc, pd, plinth_col);
                push_seg_quad(&mut terrain_mesh, pc, pd, 0.35, plinth_edge_col);
            }
        }
    };
    if cam_pos[2] > 0.0 {
        let south_edge: Vec<usize> = (0..g).map(|c| (g - 1) * g + c).collect();
        draw_skirt(&south_edge);
    } else {
        let north_edge: Vec<usize> = (0..g).collect();
        draw_skirt(&north_edge);
    }
    if cam_pos[0] > 0.0 {
        let east_edge: Vec<usize> = (0..g).map(|r| r * g + (g - 1)).collect();
        draw_skirt(&east_edge);
    } else {
        let west_edge: Vec<usize> = (0..g).map(|r| r * g).collect();
        draw_skirt(&west_edge);
    }

    // 2. Painter's-algorithm Z-sorted 3D Terrain Mesh with Visible Light-Cone Ground Paint!
    let mut order: Vec<(usize, f32)> = mini
        .cells
        .iter()
        .enumerate()
        .filter_map(|(i, c)| {
            let rel = [
                c.center[0] - cam_pos[0],
                c.center[1] - cam_pos[1],
                c.center[2] - cam_pos[2],
            ];
            let vz = dot3(rel, cam_fwd);
            (vz > 0.14).then_some((i, vz))
        })
        .collect();
    order.sort_by(|a, b| b.1.total_cmp(&a.1));

    let wire_col = Color32::from_rgba_unmultiplied(15, 23, 42, 54);
    for (ci, _) in order {
        let cell = mini.cells[ci];
        let (Some((p0, _)), Some((p1, _)), Some((p2, _)), Some((p3, _))) = (
            proj_grid[cell.idx[0] as usize],
            proj_grid[cell.idx[1] as usize],
            proj_grid[cell.idx[2] as usize],
            proj_grid[cell.idx[3] as usize],
        ) else {
            continue;
        };

        let s = cell.shade;
        let fill = if cell.cone_band >= 0 {
            let rgb = NESTED_CONE_COLORS_RGB[(cell.cone_band as usize).min(2)];
            let boost = 0.42 + 0.58 * s;
            let base_mix = if cell.is_water { 0.72 } else { 0.84 };
            let r = (rgb[0] * base_mix + 0.14 * (1.0 - base_mix)) * boost;
            let g_c = (rgb[1] * base_mix + 0.18 * (1.0 - base_mix)) * boost;
            let b = (rgb[2] * base_mix + 0.24 * (1.0 - base_mix)) * boost;
            Color32::from_rgb(
                (r.clamp(0.0, 1.0) * 255.0) as u8,
                (g_c.clamp(0.0, 1.0) * 255.0) as u8,
                (b.clamp(0.0, 1.0) * 255.0) as u8,
            )
        } else if cell.occluded_in_cone {
            // Subtle muted dark-violet shadow showing terrain hidden behind a foreground ridge!
            let boost = 0.45 + 0.55 * s;
            Color32::from_rgb(
                (72.0 * boost) as u8,
                (52.0 * boost) as u8,
                (76.0 * boost) as u8,
            )
        } else if cell.is_water {
            let w_b = 0.65 + 0.35 * s;
            Color32::from_rgb(
                (17.0 * w_b) as u8,
                (54.0 * w_b) as u8,
                (86.0 * w_b) as u8,
            )
        } else {
            // Sculpted alpine hypsometric relief (valley pine-slate -> granite crest)
            let t = cell.elev_t;
            let r = (34.0 + 96.0 * t) * s;
            let g_c = (58.0 + 82.0 * t) * s;
            let b = (68.0 + 78.0 * t) * s;
            Color32::from_rgb(
                r.clamp(12.0, 235.0) as u8,
                g_c.clamp(16.0, 238.0) as u8,
                b.clamp(22.0, 245.0) as u8,
            )
        };

        // Split quad cleanly into 2 raw GPU triangles + Z-occluded zero-miter topographic grid edges
        push_tri(&mut terrain_mesh, p0, p1, p2, fill);
        push_tri(&mut terrain_mesh, p0, p2, p3, fill);
        push_seg_quad(&mut terrain_mesh, p0, p1, 0.28, wire_col);
        push_seg_quad(&mut terrain_mesh, p0, p3, 0.28, wire_col);
    }
    if !terrain_mesh.is_empty() {
        p.add(egui::Shape::mesh(terrain_mesh));
    }

    // 3. Miniature Golden Gate Bridge wireframe (International Orange) when in SF diorama!
    if !mini.bridge_lines.is_empty() {
        let gg_stroke = Stroke::new(1.7, Color32::from_rgb(242, 95, 56));
        for &(a, b) in &mini.bridge_lines {
            if let (Some((pa, _)), Some((pb, _))) = (project(a), project(b)) {
                p.line_segment([pa, pb], gg_stroke);
            }
        }
    }

    // 4. Translucent Terrain-Clipped 3D Light-Cone Walls, 4 Corner Rays & Ground-Strike Outline!
    if let Some((po, _)) = project(mini.origin_norm) {
        let mut cone_mesh = egui::Mesh::default();
        let mut cone_rim_segs: Vec<([Pos2; 2], Stroke)> = Vec::new();
        let mut cone_corner_segs: Vec<([Pos2; 2], Stroke)> = Vec::new();
        for cone in &mini.cones {
            let rgb = NESTED_CONE_COLORS_RGB[(cone.slot_idx as usize).min(2)];
            let r8 = (rgb[0] * 255.0) as u8;
            let g8 = (rgb[1] * 255.0) as u8;
            let b8 = (rgb[2] * 255.0) as u8;
            let wall_fill = Color32::from_rgba_unmultiplied(
                r8,
                g8,
                b8,
                if cone.is_primary { 34 } else { 17 },
            );
            let rim_stroke = Stroke::new(
                if cone.is_primary { 1.6 } else { 1.0 },
                Color32::from_rgba_unmultiplied(r8, g8, b8, if cone.is_primary { 225 } else { 145 }),
            );
            let corner_stroke = Stroke::new(
                if cone.is_primary { 1.35 } else { 0.85 },
                Color32::from_rgba_unmultiplied(r8, g8, b8, if cone.is_primary { 205 } else { 125 }),
            );

            let n = cone.perim_pts.len();
            let proj_perim: Vec<Option<(Pos2, f32)>> =
                cone.perim_pts.iter().map(|&pt| project(pt)).collect();

            // Translucent terrain-clipped frustum wall fans (raw triangles -> zero acute feather spikes!)
            for i in 0..n {
                let j = (i + 1) % n;
                let a3 = cone.perim_pts[i];
                let b3 = cone.perim_pts[j];
                let seg_d = ((a3[0] - b3[0]).powi(2)
                    + (a3[1] - b3[1]).powi(2)
                    + (a3[2] - b3[2]).powi(2))
                .sqrt();
                if seg_d > 0.65 {
                    continue;
                }
                if let (Some((pa, _)), Some((pb, _))) = (proj_perim[i], proj_perim[j]) {
                    push_tri(&mut cone_mesh, po, pa, pb, wall_fill);
                    if cone.perim_hit[i] || cone.perim_hit[j] || cone.is_primary {
                        cone_rim_segs.push(([pa, pb], rim_stroke));
                    }
                }
            }

            // 4 crisp corner rays stopping cleanly on the terrain surface
            for &ci in &cone.corner_idx {
                if let Some((pc, _)) = proj_perim.get(ci).copied().flatten() {
                    cone_corner_segs.push(([po, pc], corner_stroke));
                }
            }
        }
        if !cone_mesh.is_empty() {
            p.add(egui::Shape::mesh(cone_mesh));
        }
        for (seg, st) in cone_rim_segs {
            p.line_segment(seg, st);
        }
        for (seg, st) in cone_corner_segs {
            p.line_segment(seg, st);
        }

        // 5. Center Sightline (`O -> aim_hit`), Tripod Pin (`O`), and Target Crosshair (`T`)
        if let Some((pg, _)) = project(mini.origin_ground_norm) {
            p.line_segment([pg, po], Stroke::new(1.8, Color32::from_rgb(52, 211, 153)));
        }
        if let Some((phit, _)) = project(mini.aim_hit_norm) {
            let aim_col = if mini.target_los_clear {
                Color32::from_rgba_unmultiplied(254, 240, 138, 225)
            } else {
                Color32::from_rgba_unmultiplied(248, 113, 113, 230)
            };
            p.line_segment([po, phit], Stroke::new(1.3, aim_col));
        }
        p.circle_filled(po, 4.2, Color32::from_rgb(52, 211, 153));
        p.circle_stroke(po, 4.2, Stroke::new(1.1, Color32::WHITE));
        p.text(
            po + Vec2::new(6.0, -7.0),
            Align2::LEFT_CENTER,
            "O",
            egui::FontId::proportional(9.5),
            Color32::from_rgb(167, 243, 208),
        );
    }

    if let Some((pt, _)) = project(mini.target_norm) {
        p.circle_stroke(pt, 5.2, Stroke::new(1.3, Color32::from_rgb(253, 224, 71)));
        p.circle_filled(pt, 2.2, Color32::from_rgb(253, 224, 71));
    }

    // 6. Live Rotating North (`N`) + Sun Direction Mini-Compass Badge (Top-Left of diorama)
    let badge_c = Pos2::new(rect.left() + 22.0, rect.top() + 20.0);
    p.circle_filled(badge_c, 13.0, Color32::from_rgba_unmultiplied(15, 23, 42, 195));
    p.circle_stroke(
        badge_c,
        13.0,
        Stroke::new(0.8, Color32::from_rgba_unmultiplied(148, 163, 184, 95)),
    );
    // Project horizontal North `(0, 0, -1)` into camera screen plane
    let n_sx = dot3([0.0, 0.0, -1.0], cam_right);
    let n_sy = -dot3([0.0, 0.0, -1.0], cam_up);
    let n_len = (n_sx * n_sx + n_sy * n_sy).sqrt().max(1e-3);
    let n_tip = badge_c + Vec2::new(n_sx / n_len * 9.5, n_sy / n_len * 9.5);
    p.line_segment([badge_c, n_tip], Stroke::new(1.5, Color32::from_rgb(248, 113, 113)));
    p.text(
        badge_c + Vec2::new(n_sx / n_len * 11.5, n_sy / n_len * 11.5),
        Align2::CENTER_CENTER,
        "N",
        egui::FontId::proportional(8.0),
        Color32::from_rgb(254, 202, 202),
    );
    // Project live Sun direction vector into compass ring
    let s_sx = dot3(mini.sun_dir_norm, cam_right);
    let s_sy = -dot3(mini.sun_dir_norm, cam_up);
    let s_len = (s_sx * s_sx + s_sy * s_sy).sqrt().max(1e-3);
    let s_tip = badge_c + Vec2::new(s_sx / s_len * 9.5, s_sy / s_len * 9.5);
    p.line_segment([badge_c, s_tip], Stroke::new(1.3, Color32::from_rgb(251, 191, 36)));
    p.circle_filled(s_tip, 2.5, Color32::from_rgb(253, 224, 71));

    // 7. Compact Overlay Telemetry (Top-Right & Bottom Strip)
    let span_mi = mini.diorama_span_m / 1609.34;
    let relief_ft = (mini.max_elev_m - mini.min_elev_m) * 3.28084;
    p.text(
        Pos2::new(rect.right() - 7.0, rect.top() + 7.0),
        Align2::RIGHT_TOP,
        format!("{:.1} mi box · {:.0} ft relief", span_mi, relief_ft),
        egui::FontId::proportional(9.0),
        Color32::from_rgb(186, 204, 224),
    );
    p.text(
        Pos2::new(rect.left() + 7.0, rect.bottom() - 5.0),
        Align2::LEFT_BOTTOM,
        format!(
            "Drag to rotate 3D · Pinch/⌘-scroll zoom · {:.0}% cone visible",
            mini.visible_cone_cells_pct
        ),
        egui::FontId::proportional(8.8),
        Color32::from_rgb(148, 163, 184),
    );
    if !mini.bridge_lines.is_empty() {
        p.text(
            Pos2::new(rect.right() - 7.0, rect.bottom() - 5.0),
            Align2::RIGHT_BOTTOM,
            "GGB",
            egui::FontId::proportional(8.8),
            Color32::from_rgb(242, 95, 56),
        );
    }
}

fn draw_fast_sightline_profile_plot(
    ui: &mut egui::Ui,
    profile_64: &[(f32, f32, f32)],
    is_visible: bool,
) {
    if profile_64.len() < 2 {
        return;
    }
    let desired = Vec2::new(ui.available_width().clamp(240.0, 355.0), 66.0);
    let (rect, _) = ui.allocate_exact_size(desired, egui::Sense::hover());
    let p = ui.painter_at(rect);
    p.rect_filled(
        rect,
        CornerRadius::same(6),
        Color32::from_rgba_unmultiplied(15, 23, 42, 220),
    );

    let min_ft = profile_64
        .iter()
        .flat_map(|s| [s.1, s.2])
        .fold(f32::INFINITY, f32::min)
        - 120.0;
    let max_ft = profile_64
        .iter()
        .flat_map(|s| [s.1, s.2])
        .fold(f32::NEG_INFINITY, f32::max)
        + 120.0;
    let span_ft = (max_ft - min_ft).max(100.0);
    let max_d = profile_64.last().map(|s| s.0).unwrap_or(1.0).max(0.05);

    let to_pt = |d: f32, ft: f32| -> Pos2 {
        let nx = (d / max_d).clamp(0.0, 1.0);
        let ny = ((ft - min_ft) / span_ft).clamp(0.0, 1.0);
        Pos2::new(
            rect.left() + 4.0 + nx * (rect.width() - 8.0),
            rect.bottom() - 4.0 - ny * (rect.height() - 12.0),
        )
    };

    let terr_pts: Vec<Pos2> = profile_64.iter().map(|s| to_pt(s.0, s.1)).collect();
    let ray_pts: Vec<Pos2> = profile_64.iter().map(|s| to_pt(s.0, s.2)).collect();
    for w in terr_pts.windows(2) {
        p.line_segment([w[0], w[1]], Stroke::new(1.5, Color32::from_rgb(148, 163, 184)));
    }
    let ray_col = if is_visible {
        Color32::from_rgb(52, 211, 153)
    } else {
        Color32::from_rgb(248, 113, 113)
    };
    for w in ray_pts.windows(2) {
        p.line_segment([w[0], w[1]], Stroke::new(1.6, ray_col));
    }
}

struct DayPartSlot {
    phase_icon: UiIcon,
    phase_name: &'static str,
    hour_idx: usize,
    jump_hour: f32,
    time_label: String,
    weather_icon: UiIcon,
    temp_f: f64,
    cloud_pct: f64,
    precip_icon: UiIcon,
    precip_prob_pct: f64,
    wind_mph: f64,
    headline: String,
}

fn build_four_part_forecast(
    rep: &WeatherReport,
    date_str: &str,
    sunrise_golden_h: f32,
    sunset_golden_h: f32,
) -> [DayPartSlot; 4] {
    let today_d = rep
        .daily_outlook
        .iter()
        .find(|d| d.date_str == date_str)
        .or_else(|| rep.daily_outlook.first());

    let parse_hhmm = |iso: &str, fallback_h: usize| -> (usize, String) {
        if let Some(tpart) = iso.split('T').nth(1) {
            let h = tpart
                .get(0..2)
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(fallback_h);
            return (h.min(23), tpart.chars().take(5).collect());
        }
        (fallback_h, format!("{:02}:00", fallback_h))
    };

    let (sr_h, sr_lbl) = today_d
        .map(|d| parse_hhmm(&d.sunrise_iso, sunrise_golden_h.round() as usize))
        .unwrap_or((sunrise_golden_h.round() as usize, fmt_hour_hhmm(sunrise_golden_h)));
    let (ss_h, ss_lbl) = today_d
        .map(|d| parse_hhmm(&d.sunset_iso, sunset_golden_h.round() as usize))
        .unwrap_or((sunset_golden_h.round() as usize, fmt_hour_hhmm(sunset_golden_h)));
    let midday_h = ((sr_h + ss_h) / 2).clamp(11, 14);
    let night_h = (ss_h + 4).clamp(21, 23);

    let make_slot = |phase_icon: UiIcon,
                     phase_name: &'static str,
                     h_idx: usize,
                     jump_hour: f32,
                     time_label: String,
                     is_night: bool|
     -> DayPartSlot {
        let (pt, hv) = rep.verdict_for_hour(h_idx);
        let weather_icon = if hv.visual_state.precip_kind != PrecipKind::None {
            weather_icon_from_verdict(&hv)
        } else {
            weather_icon_from_wmo(pt.weather_code, is_night)
        };
        let is_snow = pt.snowfall_cm_hr > 0.05 || (pt.temp_c <= 0.5 && pt.precip_prob_pct >= 25.0);
        let precip_icon = if is_snow { UiIcon::WeatherFreeze } else { UiIcon::Drop };
        let headline = if is_night {
            if pt.cloud_total_pct < 25.0 && pt.precip_prob_pct < 20.0 {
                "Clear Starry Sky".to_string()
            } else if pt.precip_prob_pct >= 45.0 {
                hv.headline.clone()
            } else {
                format!("{}% Cloud Deck", pt.cloud_total_pct.round())
            }
        } else {
            hv.headline.clone()
        };
        DayPartSlot {
            phase_icon,
            phase_name,
            hour_idx: h_idx,
            jump_hour,
            time_label,
            weather_icon,
            temp_f: pt.temp_c * 1.8 + 32.0,
            cloud_pct: pt.cloud_total_pct,
            precip_icon,
            precip_prob_pct: pt.precip_prob_pct,
            wind_mph: pt.wind_speed_kmh * 0.621371,
            headline,
        }
    };

    [
        make_slot(UiIcon::Moon, "Night", night_h, night_h as f32, format!("{:02}:00", night_h), true),
        make_slot(UiIcon::Sunrise, "Sunrise", sr_h, sunrise_golden_h, sr_lbl, false),
        make_slot(UiIcon::Midday, "Midday", midday_h, midday_h as f32, format!("{:02}:00", midday_h), false),
        make_slot(UiIcon::Sunset, "Sunset", ss_h, sunset_golden_h, ss_lbl, false),
    ]
}

fn format_clock_hhmm(local_hour: f32) -> String {
    let total_min = (local_hour.clamp(0.0, 23.99) * 60.0).round() as u32;
    format!("{:02}:{:02}", (total_min / 60) % 24, total_min % 60)
}

fn draw_five_minute_peak_curve_card(
    ui: &mut egui::Ui,
    phase: LightPhase,
    curve: &[PeakCurvePoint],
    current_hour: f32,
    actions: &mut HudActions,
) {
    let Some(peak) = curve.iter().max_by_key(|p| p.score) else {
        return;
    };
    let phase_lbl = match phase {
        LightPhase::Sunrise => "SUNRISE 5M PEAK CURVE",
        LightPhase::Sunset => "SUNSET 5M PEAK CURVE",
    };
    let peak_kind_lbl = if peak.milestone != PeakMomentKind::None {
        peak.milestone.short_label()
    } else if peak.sky_fire_pct > peak.terrain_light_pct {
        "Alpenglow"
    } else {
        "Golden"
    };

    Frame::NONE
        .fill(Color32::from_rgba_unmultiplied(15, 23, 42, 165))
        .stroke(Stroke::new(0.75, Color32::from_rgba_unmultiplied(148, 163, 184, 70)))
        .corner_radius(CornerRadius::same(7))
        .inner_margin(Margin::symmetric(8, 5))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(phase_lbl)
                        .strong()
                        .size(9.1)
                        .color(Color32::from_rgb(186, 204, 224)),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let pk_col = if peak.score >= 76 {
                        Color32::from_rgb(251, 146, 60)
                    } else if peak.score >= 55 {
                        Color32::from_rgb(251, 191, 36)
                    } else {
                        Color32::from_rgb(148, 163, 184)
                    };
                    ui.label(
                        egui::RichText::new(format!(
                            "Peak {} · {} ({})",
                            format_clock_hhmm(peak.local_hour),
                            peak.score,
                            peak_kind_lbl
                        ))
                        .strong()
                        .size(9.2)
                        .color(pk_col),
                    );
                });
            });

            ui.add_space(2.0);
            let w = ui.available_width().clamp(210.0, 344.0);
            let h = 42.0;
            let (rect, resp) =
                ui.allocate_exact_size(Vec2::new(w, h), egui::Sense::click_and_drag());
            let p = ui.painter_at(rect);

            // Subtle dark chart backdrop + horizontal 50% guide
            p.rect_filled(
                rect,
                CornerRadius::same(4),
                Color32::from_rgba_unmultiplied(9, 14, 26, 200),
            );
            let mid_y = rect.bottom() - rect.height() * 0.5;
            p.line_segment(
                [Pos2::new(rect.left() + 2.0, mid_y), Pos2::new(rect.right() - 2.0, mid_y)],
                Stroke::new(0.5, Color32::from_rgba_unmultiplied(148, 163, 184, 38)),
            );

            let n = curve.len().max(1);
            let pad_x = 4.0;
            let usable_w = (rect.width() - pad_x * 2.0).max(20.0);
            let step_w = usable_w / n as f32;
            let bar_w = (step_w - 2.0).max(3.0);

            for (i, pt) in curve.iter().enumerate() {
                let x0 = rect.left() + pad_x + i as f32 * step_w + 1.0;
                let frac = (pt.score as f32 / 100.0).clamp(0.04, 1.0);
                let bh = (rect.height() - 10.0) * frac;
                let y0 = rect.bottom() - 2.0 - bh;

                // Blend gold (direct terrain) vs crimson-coral (sky-fire / alpenglow)
                let fire_w = if pt.sky_fire_pct + pt.terrain_light_pct > 0 {
                    pt.sky_fire_pct as f32 / (pt.sky_fire_pct + pt.terrain_light_pct) as f32
                } else {
                    0.0
                };
                let bar_col = if pt.score < 28 {
                    Color32::from_rgba_unmultiplied(100, 116, 139, 175)
                } else {
                    let r = (251.0 * (1.0 - fire_w) + 244.0 * fire_w) as u8;
                    let g = (191.0 * (1.0 - fire_w) + 92.0 * fire_w) as u8;
                    let b = (36.0 * (1.0 - fire_w) + 128.0 * fire_w) as u8;
                    Color32::from_rgba_unmultiplied(r, g, b, 215)
                };

                let bar_rect = Rect::from_min_max(
                    Pos2::new(x0, y0),
                    Pos2::new(x0 + bar_w, rect.bottom() - 2.0),
                );
                p.rect_filled(bar_rect, CornerRadius::same(2), bar_col);

                // Milestone diamond/dot markers above the peak bar
                if pt.milestone != PeakMomentKind::None {
                    let m_col = match pt.milestone {
                        PeakMomentKind::AlpenglowPeak | PeakMomentKind::SkyFirePeak => {
                            Color32::from_rgb(251, 113, 133)
                        }
                        PeakMomentKind::GoldenPeak => Color32::from_rgb(253, 224, 71),
                        PeakMomentKind::TrueFirstLight | PeakMomentKind::TrueRidgeCutoff => {
                            Color32::from_rgb(56, 189, 248)
                        }
                        PeakMomentKind::None => Color32::TRANSPARENT,
                    };
                    p.circle_filled(
                        Pos2::new(x0 + bar_w * 0.5, (y0 - 3.5).max(rect.top() + 3.5)),
                        2.6,
                        m_col,
                    );
                }
            }

            // Vertical cursor for current scrubbed local_hour (when inside curve range)
            if let (Some(first), Some(last)) = (curve.first(), curve.last()) {
                let span_h = (last.local_hour - first.local_hour).max(0.01);
                if current_hour >= first.local_hour - 0.04 && current_hour <= last.local_hour + 0.04
                {
                    let t = ((current_hour - first.local_hour) / span_h).clamp(0.0, 1.0);
                    let cx = rect.left() + pad_x + t * usable_w;
                    p.line_segment(
                        [Pos2::new(cx, rect.top() + 1.0), Pos2::new(cx, rect.bottom() - 1.0)],
                        Stroke::new(1.4, Color32::WHITE),
                    );
                }
            }

            // Hover tooltip + click/drag to jump to exact 5-minute timestamp!
            if let Some(pos) = resp.hover_pos() {
                let idx = (((pos.x - rect.left() - pad_x) / step_w).floor() as isize)
                    .clamp(0, (n - 1) as isize) as usize;
                let pt = &curve[idx];
                if resp.clicked() || resp.dragged() {
                    actions.jump_hour = Some(pt.local_hour);
                }
                let off_str = if pt.offset_min >= 0 {
                    format!("+{}m", pt.offset_min)
                } else {
                    format!("{}m", pt.offset_min)
                };
                let ms_str = if pt.milestone != PeakMomentKind::None {
                    format!(" · {}", pt.milestone.short_label())
                } else {
                    String::new()
                };
                resp.on_hover_text(format!(
                    "{} ({}) · Score {}/100{}\nSun el {:+.1}° · Terrain {}% · Sky-Fire {}%\nClick to jump 3D scene to this moment",
                    format_clock_hhmm(pt.local_hour),
                    off_str,
                    pt.score,
                    ms_str,
                    pt.sun_el_deg,
                    pt.terrain_light_pct,
                    pt.sky_fire_pct,
                ));
            }

            // Axis legend (`-45m`, official event `0m`, `+45m`)
            if let (Some(first), Some(mid), Some(last)) =
                (curve.first(), curve.get(n / 2), curve.last())
            {
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(format_clock_hhmm(first.local_hour))
                            .size(8.4)
                            .color(Color32::from_rgb(148, 163, 184)),
                    );
                    ui.with_layout(egui::Layout::centered_and_justified(egui::Direction::LeftToRight), |ui| {
                        ui.label(
                            egui::RichText::new(format!(
                                "{} (0m) · gold=terrain · rose=alpenglow",
                                format_clock_hhmm(mid.local_hour)
                            ))
                            .size(8.3)
                            .color(Color32::from_rgb(148, 163, 184)),
                        );
                    });
                    ui.label(
                        egui::RichText::new(format_clock_hhmm(last.local_hour))
                            .size(8.4)
                            .color(Color32::from_rgb(148, 163, 184)),
                    );
                });
            }
        });
}

fn draw_brief_tab(
    ui: &mut egui::Ui,
    hud: &mut HudState,
    hc: &HudContext<'_>,
    active_v: Option<&ActionableVerdict>,
    actions: &mut HudActions,
) {
    if let (Some(rep), Some(v)) = (hc.weather, active_v) {
        ui.vertical(|ui| {
            // Explicit Sunset/Sunrise Quality Verdict + Direct vs Cloud-Scattered Diffuse Ratio!
            let (grade_bg, grade_fg) = match v.light_quality_grade {
                SunsetQualityGrade::Spectacular => (
                    Color32::from_rgba_unmultiplied(245, 158, 11, 46),
                    Color32::from_rgb(253, 224, 71),
                ),
                SunsetQualityGrade::Great => (
                    Color32::from_rgba_unmultiplied(16, 185, 129, 38),
                    Color32::from_rgb(52, 211, 153),
                ),
                SunsetQualityGrade::Good => (
                    Color32::from_rgba_unmultiplied(56, 189, 248, 34),
                    Color32::from_rgb(125, 211, 252),
                ),
                SunsetQualityGrade::Fair => (
                    Color32::from_rgba_unmultiplied(148, 163, 184, 30),
                    Color32::from_rgb(226, 232, 240),
                ),
                SunsetQualityGrade::Dud => (
                    Color32::from_rgba_unmultiplied(100, 116, 139, 36),
                    Color32::from_rgb(248, 113, 113),
                ),
            };
            let direct_pct = (100.0 - v.diffuse_fraction_pct).clamp(0.0, 100.0);
            let shadow_style = if v.diffuse_fraction_pct >= 82.0 {
                "Shadowless Diffuse"
            } else if v.diffuse_fraction_pct >= 52.0 {
                "Soft Filtered Shadows"
            } else {
                "Crisp Directional Shadows"
            };
            let subject_name = hc.custom_target_name.unwrap_or(hc.active_name);
            let burn_call_sentence = {
                let cutoff_clause = hc.target_light_cutoff.and_then(|c| {
                    if let (Some(co_h), Some(az)) = (c.true_cutoff_h, c.sunset_ridge_az_deg) {
                        if c.sunset_early_min >= 5 {
                            return Some(format!(
                                " Direct sun cuts off at {} ({}m early behind {} ridge).",
                                fmt_hour_hhmm(co_h),
                                c.sunset_early_min,
                                compass_cardinal(az)
                            ));
                        }
                    }
                    None
                });
                let base = if !v.light_quality_summary.is_empty() {
                    format!("{}: {}", subject_name, v.light_quality_summary)
                } else {
                    format!(
                        "{}: {} light ({:.0}% direct / {:.0}% cloud-diffuse · {}).",
                        subject_name,
                        v.light_quality_grade.label(),
                        direct_pct,
                        v.diffuse_fraction_pct,
                        shadow_style
                    )
                };
                match cutoff_clause {
                    Some(cl) => format!("{}{}", base, cl),
                    None => base,
                }
            };
            Frame::NONE
                .fill(grade_bg)
                .stroke(Stroke::new(0.9, grade_fg.gamma_multiply(0.75)))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::symmetric(8, 6))
                .show(ui, |ui| {
                    let (phase_title, phase_accent) = match v.light_phase_mode {
                        LightPhaseMode::SunriseGolden => ("SUNRISE BURN", grade_fg),
                        LightPhaseMode::SunsetGolden => ("SUNSET BURN", grade_fg),
                        LightPhaseMode::DaytimeLight => (
                            "DAYTIME LIGHT",
                            Color32::from_rgb(125, 211, 252),
                        ),
                        LightPhaseMode::NightAstro => (
                            "ASTRO SKY",
                            Color32::from_rgb(165, 180, 252),
                        ),
                    };
                    let is_astro = v.light_phase_mode == LightPhaseMode::NightAstro;
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        ui.label(
                            egui::RichText::new(format!(
                                "{}: {}/100 · {}",
                                phase_title,
                                v.light_quality_score,
                                v.light_quality_grade.label().to_uppercase(),
                            ))
                            .strong()
                            .size(11.4)
                            .color(phase_accent),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let right_tag = if is_astro {
                                "Night / Astro"
                            } else {
                                shadow_style
                            };
                            ui.label(
                                egui::RichText::new(right_tag)
                                    .size(9.3)
                                    .color(Color32::from_rgb(186, 204, 224)),
                            );
                        });
                    });
                    ui.label(
                        egui::RichText::new(burn_call_sentence)
                            .size(10.2)
                            .color(Color32::from_rgb(241, 245, 249)),
                    );
                    if !is_astro {
                        if let Some(cutoff) = hc.target_light_cutoff {
                            ui.add_space(2.5);
                            draw_light_cutoff_strip(ui, cutoff, subject_name, actions);
                        }
                    }
                    ui.label(
                        egui::RichText::new(if is_astro {
                            format!(
                                "Night Transparency · Cloud Cover {:.0}% · Clarity {}%",
                                100.0 - v.why_score.horizon_gate_pct as f32,
                                v.why_score.clarity_pct
                            )
                        } else {
                            format!(
                                "{:.0}% Direct / {:.0}% Cloud-Diffuse",
                                direct_pct, v.diffuse_fraction_pct
                            )
                        })
                        .size(9.3)
                        .color(Color32::from_rgb(148, 163, 184)),
                    );

                    // Explainable 3-Factor "Why This Score?" Bar (Gate · Canvas · Clarity) + Per-Model Votes
                    let why = &v.why_score;
                    ui.add_space(3.0);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        let draw_factor = |ui: &mut egui::Ui, label: &str, pct: u8, col: Color32| {
                            ui.vertical(|ui| {
                                ui.spacing_mut().item_spacing.y = 1.5;
                                ui.label(
                                    egui::RichText::new(format!("{} {}%", label, pct))
                                        .strong()
                                        .size(8.9)
                                        .color(col),
                                );
                                let (r, _) = ui.allocate_exact_size(
                                    Vec2::new(72.0, 4.5),
                                    egui::Sense::hover(),
                                );
                                let p = ui.painter_at(r);
                                p.rect_filled(
                                    r,
                                    CornerRadius::same(2),
                                    Color32::from_rgba_unmultiplied(15, 23, 42, 190),
                                );
                                let fill_w = (r.width() * (pct.min(100) as f32 / 100.0)).max(2.0);
                                p.rect_filled(
                                    Rect::from_min_size(r.min, Vec2::new(fill_w, r.height())),
                                    CornerRadius::same(2),
                                    col,
                                );
                            });
                        };
                        let gate_col = if why.horizon_gate_pct >= 60 {
                            Color32::from_rgb(251, 191, 36)
                        } else if why.horizon_gate_pct >= 35 {
                            Color32::from_rgb(125, 211, 252)
                        } else {
                            Color32::from_rgb(148, 163, 184)
                        };
                        let canvas_col = if why.cloud_canvas_pct >= 55 {
                            Color32::from_rgb(251, 113, 133)
                        } else if why.cloud_canvas_pct >= 28 {
                            Color32::from_rgb(253, 186, 116)
                        } else {
                            Color32::from_rgb(148, 163, 184)
                        };
                        let clarity_col = if why.clarity_pct >= 72 {
                            Color32::from_rgb(52, 211, 153)
                        } else if why.clarity_pct >= 45 {
                            Color32::from_rgb(251, 191, 36)
                        } else {
                            Color32::from_rgb(248, 113, 113)
                        };
                        let (l1, l2) = if is_astro {
                            ("Sky Open", "Seeing")
                        } else {
                            ("Gate", "Canvas")
                        };
                        draw_factor(ui, l1, why.horizon_gate_pct, gate_col);
                        draw_factor(ui, l2, why.cloud_canvas_pct, canvas_col);
                        draw_factor(ui, "Clarity", why.clarity_pct, clarity_col);
                    });
                    // Directional Sunrise (E) vs Sunset (W) corridor gate comparison when they diverge
                    let scrub_h = (*hc.local_hour).floor().clamp(0.0, 23.0) as usize;
                    if let (Some(&sr_g), Some(&ss_g)) = (
                        rep.hourly_sunrise_gate_trans_pct.get(scrub_h),
                        rep.hourly_sunset_gate_trans_pct.get(scrub_h),
                    ) {
                        if (sr_g - ss_g).abs() >= 6.0 {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 6.0;
                                let dir_col = |g: f32| {
                                    if g >= 60.0 {
                                        Color32::from_rgb(52, 211, 153)
                                    } else if g >= 35.0 {
                                        Color32::from_rgb(251, 191, 36)
                                    } else {
                                        Color32::from_rgb(248, 113, 113)
                                    }
                                };
                                ui.label(
                                    egui::RichText::new("Horizons:")
                                        .size(8.8)
                                        .color(Color32::from_rgb(148, 163, 184)),
                                );
                                ui.label(
                                    egui::RichText::new(format!("E Sunrise {:.0}%", sr_g))
                                        .strong()
                                        .size(8.9)
                                        .color(dir_col(sr_g)),
                                );
                                ui.label(
                                    egui::RichText::new("·")
                                        .size(8.8)
                                        .color(Color32::from_rgb(100, 116, 139)),
                                );
                                ui.label(
                                    egui::RichText::new(format!("W Sunset {:.0}%", ss_g))
                                        .strong()
                                        .size(8.9)
                                        .color(dir_col(ss_g)),
                                );
                            });
                        }
                    }
                    if !why.primary_driver.is_empty() {
                        ui.label(
                            egui::RichText::new(&why.primary_driver)
                                .size(9.4)
                                .color(Color32::from_rgb(226, 232, 240)),
                        );
                    }
                    if !why.model_votes.is_empty() {
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = Vec2::new(4.0, 2.0);
                            ui.label(
                                egui::RichText::new("Models:")
                                    .size(8.8)
                                    .color(Color32::from_rgb(148, 163, 184)),
                            );
                            for (m_name, m_score) in &why.model_votes {
                                let m_col = if *m_score >= 74 {
                                    Color32::from_rgb(251, 191, 36)
                                } else if *m_score >= 55 {
                                    Color32::from_rgb(125, 211, 252)
                                } else if *m_score >= 35 {
                                    Color32::from_rgb(203, 213, 225)
                                } else {
                                    Color32::from_rgb(148, 163, 184)
                                };
                                Frame::NONE
                                    .fill(Color32::from_rgba_unmultiplied(15, 23, 42, 160))
                                    .stroke(Stroke::new(0.6, m_col.gamma_multiply(0.55)))
                                    .corner_radius(CornerRadius::same(4))
                                    .inner_margin(Margin::symmetric(4, 1))
                                    .show(ui, |ui| {
                                        ui.label(
                                            egui::RichText::new(format!("{} {}", m_name, m_score))
                                                .strong()
                                                .size(8.6)
                                                .color(m_col),
                                        );
                                    });
                            }
                        });
                    }

                    // Photographic Light Archetype Card (Dominant regime + Top-3 breakdown + Field Guide)
                    if let Some(ref arch) = v.light_archetypes {
                        let [ar, ag, ab] = arch.dominant.rgb_accent();
                        let dom_col = Color32::from_rgb(ar, ag, ab);
                        let fg = arch.dominant.field_guide();
                        ui.add_space(3.5);
                        Frame::NONE
                            .fill(Color32::from_rgba_unmultiplied(15, 23, 42, 185))
                            .stroke(Stroke::new(0.8, dom_col.gamma_multiply(0.75)))
                            .corner_radius(CornerRadius::same(6))
                            .inner_margin(Margin::symmetric(6, 4))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 5.0;
                                    Frame::NONE
                                        .fill(Color32::from_rgba_unmultiplied(ar, ag, ab, 40))
                                        .stroke(Stroke::new(0.7, dom_col))
                                        .corner_radius(CornerRadius::same(4))
                                        .inner_margin(Margin::symmetric(5, 1))
                                        .show(ui, |ui| {
                                            ui.label(
                                                egui::RichText::new(format!(
                                                    "{} {}%",
                                                    arch.dominant.label(),
                                                    arch.dominant_prob_pct
                                                ))
                                                .strong()
                                                .size(9.3)
                                                .color(dom_col),
                                            );
                                        });
                                    ui.label(
                                        egui::RichText::new(arch.dominant.subtitle())
                                            .size(8.9)
                                            .color(Color32::from_rgb(203, 213, 225)),
                                    );
                                });
                                // Top-3 stacked probability bar
                                let top3 = arch.top_n(3);
                                let total_w = ui.available_width().clamp(180.0, 330.0);
                                let (bar_r, _) = ui.allocate_exact_size(
                                    Vec2::new(total_w, 5.0),
                                    egui::Sense::hover(),
                                );
                                let p = ui.painter_at(bar_r);
                                p.rect_filled(
                                    bar_r,
                                    CornerRadius::same(2),
                                    Color32::from_rgba_unmultiplied(30, 41, 59, 200),
                                );
                                let mut cursor_x = bar_r.left();
                                for entry in top3 {
                                    if entry.prob_pct == 0 {
                                        continue;
                                    }
                                    let seg_w =
                                        (entry.prob_pct as f32 / 100.0) * bar_r.width();
                                    let [r, g, b] = entry.id.rgb_accent();
                                    let seg_r = Rect::from_min_max(
                                        Pos2::new(cursor_x, bar_r.top()),
                                        Pos2::new((cursor_x + seg_w).min(bar_r.right()), bar_r.bottom()),
                                    );
                                    p.rect_filled(
                                        seg_r,
                                        CornerRadius::same(2),
                                        Color32::from_rgb(r, g, b),
                                    );
                                    cursor_x += seg_w;
                                }
                                ui.horizontal_wrapped(|ui| {
                                    ui.spacing_mut().item_spacing = Vec2::new(6.0, 1.0);
                                    for entry in top3 {
                                        if entry.prob_pct < 5 {
                                            continue;
                                        }
                                        let [r, g, b] = entry.id.rgb_accent();
                                        ui.label(
                                            egui::RichText::new(format!(
                                                "{} {}%",
                                                entry.id.short_label(),
                                                entry.prob_pct
                                            ))
                                            .size(8.4)
                                            .color(Color32::from_rgb(r, g, b)),
                                        );
                                    }
                                    ui.label(
                                        egui::RichText::new(format!(
                                            "· {} · {}",
                                            fg.shadow_edge, fg.contrast
                                        ))
                                        .size(8.3)
                                        .color(Color32::from_rgb(148, 163, 184)),
                                    );
                                });
                                ui.label(
                                    egui::RichText::new(&arch.field_tip)
                                        .size(8.6)
                                        .color(if arch.in_terrain_shadow {
                                            Color32::from_rgb(165, 180, 252)
                                        } else {
                                            Color32::from_rgb(226, 232, 240)
                                        }),
                                );
                            });
                    }

                    // Continuous Multi-Model Probabilistic Distribution (`p10 — p50* — p90`)
                    let pf = &v.probabilistic;
                    ui.add_space(3.0);
                    let bar_w = ui.available_width().clamp(210.0, 344.0);
                    let (bar_rect, _) =
                        ui.allocate_exact_size(Vec2::new(bar_w, 16.0), egui::Sense::hover());
                    let bp = ui.painter_at(bar_rect);
                    let track_y = bar_rect.center().y;
                    let x_of = |score: u8| -> f32 {
                        bar_rect.left()
                            + 6.0
                            + (score.min(100) as f32 / 100.0) * (bar_rect.width() - 12.0)
                    };
                    // Background 0-100 scale rail
                    bp.line_segment(
                        [
                            Pos2::new(bar_rect.left() + 6.0, track_y),
                            Pos2::new(bar_rect.right() - 6.0, track_y),
                        ],
                        Stroke::new(4.0, Color32::from_rgba_unmultiplied(15, 23, 42, 190)),
                    );
                    // Glowing p10..p90 uncertainty interval span
                    let x10 = x_of(pf.quality_p10);
                    let x50 = x_of(pf.quality_p50);
                    let x90 = x_of(pf.quality_p90);
                    bp.line_segment(
                        [Pos2::new(x10, track_y), Pos2::new(x90, track_y)],
                        Stroke::new(5.5, grade_fg.gamma_multiply(0.55)),
                    );
                    // Endpoints (p10 & p90) + bright diamond at Best Estimate (p50)
                    bp.circle_filled(
                        Pos2::new(x10, track_y),
                        3.5,
                        Color32::from_rgb(148, 163, 184),
                    );
                    bp.circle_filled(
                        Pos2::new(x90, track_y),
                        3.5,
                        Color32::from_rgb(52, 211, 153),
                    );
                    let d = 5.2;
                    bp.add(egui::Shape::convex_polygon(
                        vec![
                            Pos2::new(x50, track_y - d),
                            Pos2::new(x50 + d, track_y),
                            Pos2::new(x50, track_y + d),
                            Pos2::new(x50 - d, track_y),
                        ],
                        Color32::from_rgb(253, 224, 71),
                        Stroke::new(1.0, Color32::from_rgb(15, 23, 42)),
                    ));
                    // Active preview marker ring when viewing p10 or p90 in 3D
                    let active_x = match hc.forecast_quantile {
                        ForecastQuantile::P10 => x10,
                        ForecastQuantile::P50 => x50,
                        ForecastQuantile::P90 => x90,
                    };
                    bp.circle_stroke(
                        Pos2::new(active_x, track_y),
                        6.8,
                        Stroke::new(1.2, Color32::WHITE),
                    );

                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        let is_live = *hc.weather_override == WeatherOverride::Live;
                        for (q, lbl, tip) in [
                            (
                                ForecastQuantile::P10,
                                format!("p10 {}", pf.quality_p10),
                                "Preview conservative p10 ensemble outcome in 3D (denser clouds / heavier precip)",
                            ),
                            (
                                ForecastQuantile::P50,
                                format!("p50* {}", pf.quality_p50),
                                "Best Estimate continuous physical forecast synthesized across all models",
                            ),
                            (
                                ForecastQuantile::P90,
                                format!("p90 {}", pf.quality_p90),
                                "Preview optimistic p90 ensemble outcome in 3D (clearer horizon gate / lighter low deck)",
                            ),
                        ] {
                            let active = is_live && hc.forecast_quantile == q;
                            if pill_button(ui, &lbl, active).on_hover_text(tip).clicked() {
                                actions.set_forecast_quantile = Some(q);
                            }
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let src_line = if !rep.source_attributions.is_empty() {
                                format!("Multi-source BMA ({} feeds)", rep.source_attributions.len())
                            } else {
                                "Multi-model NWP consensus".to_string()
                            };
                            ui.label(
                                egui::RichText::new(format!("{}% agree", pf.model_agreement_pct))
                                    .size(9.4)
                                    .color(Color32::from_rgb(186, 204, 224)),
                            )
                            .on_hover_text(format!(
                                "{}\nLow cld p10/p50/p90: {:.0}/{:.0}/{:.0}%\nHigh cld p10/p50/p90: {:.0}/{:.0}/{:.0}%\nHorizon gate: {:.0}–{:.0}%",
                                src_line,
                                pf.cloud_low_p10_50_90[0],
                                pf.cloud_low_p10_50_90[1],
                                pf.cloud_low_p10_50_90[2],
                                pf.cloud_high_p10_50_90[0],
                                pf.cloud_high_p10_50_90[1],
                                pf.cloud_high_p10_50_90[2],
                                pf.gate_trans_p10_50_90[0],
                                pf.gate_trans_p10_50_90[2],
                            ));
                        });
                    });
                    ui.label(
                        egui::RichText::new(format!(
                            "Ensemble: {} · Cld {:.0}/{:.0}/{:.0}%",
                            pf.uncertainty_driver,
                            pf.cloud_low_p10_50_90[1],
                            pf.cloud_mid_p10_50_90[1],
                            pf.cloud_high_p10_50_90[1],
                        ))
                        .size(9.3)
                        .color(Color32::from_rgb(148, 163, 184)),
                    );

                    // Bimodal Boom-or-Bust Regime Split Bar (surfaces bifurcated model consensus)
                    if let Some(ref split) = v.bimodal_split {
                        ui.add_space(3.0);
                        Frame::NONE
                            .fill(Color32::from_rgba_unmultiplied(15, 23, 42, 170))
                            .stroke(Stroke::new(
                                0.8,
                                Color32::from_rgba_unmultiplied(251, 191, 36, 150),
                            ))
                            .corner_radius(CornerRadius::same(6))
                            .inner_margin(Margin::symmetric(6, 4))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 5.0;
                                    ui.label(
                                        egui::RichText::new("BIMODAL SPLIT")
                                            .strong()
                                            .size(8.6)
                                            .color(Color32::from_rgb(251, 191, 36)),
                                    );
                                    ui.label(
                                        egui::RichText::new(format!(
                                            "{}% Open ({:.0}%) vs {}% Blocked ({:.0}%)",
                                            split.high_regime_prob_pct,
                                            split.high_regime_trans_pct,
                                            split.low_regime_prob_pct,
                                            split.low_regime_trans_pct,
                                        ))
                                        .strong()
                                        .size(8.8)
                                        .color(Color32::from_rgb(241, 245, 249)),
                                    );
                                });
                                let sw = ui.available_width().clamp(190.0, 326.0);
                                let (sr, _) = ui.allocate_exact_size(
                                    Vec2::new(sw, 5.5),
                                    egui::Sense::hover(),
                                );
                                let sp_p = ui.painter_at(sr);
                                let hi_frac =
                                    (split.high_regime_prob_pct as f32 / 100.0).clamp(0.1, 0.9);
                                let hi_w = (sr.width() * hi_frac).max(4.0);
                                sp_p.rect_filled(
                                    Rect::from_min_size(sr.min, Vec2::new(hi_w, sr.height())),
                                    CornerRadius::same(2),
                                    Color32::from_rgb(251, 191, 36),
                                );
                                sp_p.rect_filled(
                                    Rect::from_min_size(
                                        Pos2::new(sr.min.x + hi_w + 1.5, sr.min.y),
                                        Vec2::new((sr.width() - hi_w - 1.5).max(2.0), sr.height()),
                                    ),
                                    CornerRadius::same(2),
                                    Color32::from_rgb(148, 163, 184),
                                );
                                if !split.headline.is_empty() {
                                    ui.label(
                                        egui::RichText::new(&split.headline)
                                            .size(8.7)
                                            .color(Color32::from_rgb(203, 213, 225)),
                                    );
                                }
                            });
                    }

                    // Live Ground Truth Strip: NOAA METAR/ASOS Airport Sensor + Wildfire Smoke/AQI
                    if rep.metar.is_some() || why.smoke_badge.is_some() {
                        ui.add_space(2.5);
                        if let Some(ref m) = rep.metar {
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = Vec2::new(5.0, 2.0);
                                let dot_col = if pf.metar_delta.is_some() {
                                    Color32::from_rgb(52, 211, 153)
                                } else {
                                    Color32::from_rgb(148, 163, 184)
                                };
                                let (dr, _) =
                                    ui.allocate_exact_size(Vec2::splat(7.0), egui::Sense::hover());
                                ui.painter().circle_filled(dr.center(), 3.2, dot_col);
                                ui.label(
                                    egui::RichText::new(format!(
                                        "METAR {} ({:.0} km)",
                                        m.compact_summary(),
                                        m.distance_km
                                    ))
                                    .strong()
                                    .size(9.1)
                                    .color(Color32::from_rgb(209, 250, 229)),
                                )
                                .on_hover_text(format!(
                                    "{} ({:.0} m ASL, Δelev {:.0} m)\nRaw: {}",
                                    m.station_name, m.station_elev_m, m.elev_diff_m, m.raw_metar
                                ));
                                if let Some(ref md) = pf.metar_delta {
                                    let (tag, col) = if md.score_delta >= 3 {
                                        (
                                            format!("{:+} pts", md.score_delta),
                                            Color32::from_rgb(52, 211, 153),
                                        )
                                    } else if md.score_delta <= -3 {
                                        (
                                            format!("{:+} pts", md.score_delta),
                                            Color32::from_rgb(248, 113, 113),
                                        )
                                    } else {
                                        ("Fused".to_string(), Color32::from_rgb(125, 211, 252))
                                    };
                                    ui.label(egui::RichText::new(tag).strong().size(8.9).color(col));
                                } else if !m.fusion_eligible {
                                    ui.label(
                                        egui::RichText::new("(ref)")
                                            .size(8.6)
                                            .color(Color32::from_rgb(148, 163, 184)),
                                    );
                                }
                            });
                        }
                        if let Some(ref sb) = why.smoke_badge {
                            let is_heavy = sb.contains("Heavy");
                            let (bg, fg) = if is_heavy {
                                (
                                    Color32::from_rgba_unmultiplied(127, 29, 29, 180),
                                    Color32::from_rgb(254, 202, 202),
                                )
                            } else {
                                (
                                    Color32::from_rgba_unmultiplied(120, 53, 15, 165),
                                    Color32::from_rgb(253, 230, 138),
                                )
                            };
                            Frame::NONE
                                .fill(bg)
                                .stroke(Stroke::new(0.7, fg.gamma_multiply(0.6)))
                                .corner_radius(CornerRadius::same(4))
                                .inner_margin(Margin::symmetric(5, 2))
                                .show(ui, |ui| {
                                    ui.label(egui::RichText::new(sb).strong().size(8.9).color(fg));
                                });
                        }
                    }

                    // Live NOAA GOES-18 (West) / GOES-19 (East) Satellite Nowcast Strip + A/B Toggle
                    if let Some(goes) = hc.active_goes_nowcast {
                        ui.add_space(2.5);
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 5.0;
                            let live_dot_col = if hc.use_satellite_nowcast && goes.fusion_weight > 0.02 {
                                Color32::from_rgb(34, 211, 238)
                            } else {
                                Color32::from_rgb(148, 163, 184)
                            };
                            let (dr, _) =
                                ui.allocate_exact_size(Vec2::splat(7.5), egui::Sense::hover());
                            ui.painter().circle_filled(dr.center(), 3.4, live_dot_col);
                            ui.label(
                                egui::RichText::new(format!(
                                    "{} LIVE · {}m ago",
                                    goes.satellite.short_name(),
                                    goes.scan_age_minutes
                                ))
                                .strong()
                                .size(9.5)
                                .color(live_dot_col),
                            );

                            if let Some(ref sd) = pf.satellite_delta {
                                let (d_txt, d_col) = if sd.score_delta >= 3 {
                                    (
                                        format!("+{} vs models", sd.score_delta),
                                        Color32::from_rgb(52, 211, 153),
                                    )
                                } else if sd.score_delta <= -3 {
                                    (
                                        format!("{} vs models", sd.score_delta),
                                        Color32::from_rgb(248, 113, 113),
                                    )
                                } else {
                                    (
                                        "Confirms models".to_string(),
                                        Color32::from_rgb(125, 211, 252),
                                    )
                                };
                                ui.label(egui::RichText::new(d_txt).strong().size(9.4).color(d_col));
                            } else if goes.fusion_weight <= 0.02 {
                                ui.label(
                                    egui::RichText::new(format!("({:+.1}h >4.5h NWP)", goes.lead_hours))
                                        .size(9.0)
                                        .color(Color32::from_rgb(148, 163, 184)),
                                );
                            }

                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                let toggle_lbl = if hc.use_satellite_nowcast {
                                    "Sat ON"
                                } else {
                                    "Models"
                                };
                                if pill_button(ui, toggle_lbl, hc.use_satellite_nowcast)
                                    .on_hover_text(
                                        "Toggle live GOES-18/19 satellite nowcast fusion vs raw 4-model NWP forecast",
                                    )
                                    .clicked()
                                {
                                    actions.toggle_satellite_nowcast = Some(!hc.use_satellite_nowcast);
                                }
                            });
                        });
                        ui.label(
                            egui::RichText::new(&goes.summary_line)
                                .size(9.3)
                                .color(Color32::from_rgb(186, 230, 253)),
                        );
                    }
                });

            // Clickable 5-Minute Golden & Alpenglow Peak Curve (`-45m .. +45m` around Sunrise/Sunset)
            if hc.peak_curve.len() >= 5 {
                ui.add_space(4.0);
                draw_five_minute_peak_curve_card(
                    ui,
                    hc.peak_curve_phase,
                    hc.peak_curve,
                    *hc.local_hour,
                    actions,
                );
            }
            ui.add_space(4.0);

            ui.label(
                egui::RichText::new(&v.brief_line)
                    .size(11.0)
                    .color(Color32::from_rgb(203, 213, 225)),
            );
            if let Some(ref sw) = v.swing_warning {
                ui.add_space(3.0);
                ui.label(
                    egui::RichText::new(format!("+/- {}", sw))
                        .size(11.0)
                        .color(Color32::from_rgb(253, 224, 71)),
                );
            }

            // 4-Section Day Forecast Cards (Night · Sunrise · Midday · Sunset)
            if rep.hourly.len() >= 22 {
                ui.add_space(5.0);
                ui.label(
                    egui::RichText::new("DAY FORECAST (click any card to preview light)")
                        .strong()
                        .size(10.0)
                        .color(Color32::from_rgb(148, 163, 184)),
                );
                ui.add_space(3.0);
                let slots = build_four_part_forecast(
                    rep,
                    hc.date_str,
                    hc.sunrise_golden_hour,
                    hc.sunset_golden_hour,
                );
                let cur_h = hc.local_hour.round() as usize;

                for pair in slots.chunks(2) {
                    ui.columns(2, |cols| {
                        for (col_idx, slot) in pair.iter().enumerate() {
                            let is_active =
                                (cur_h as isize - slot.hour_idx as isize).abs() <= 2;
                            let stroke = if is_active {
                                Stroke::new(1.0, Color32::from_rgb(251, 191, 36))
                            } else {
                                Stroke::new(
                                    0.8,
                                    Color32::from_rgba_unmultiplied(148, 163, 184, 48),
                                )
                            };
                            let fill = if is_active {
                                Color32::from_rgba_unmultiplied(245, 158, 11, 28)
                            } else {
                                Color32::from_rgba_unmultiplied(30, 41, 59, 155)
                            };
                            let card_resp = Frame::NONE
                                .fill(fill)
                                .stroke(stroke)
                                .corner_radius(CornerRadius::same(8))
                                .inner_margin(Margin::symmetric(8, 6))
                                .show(&mut cols[col_idx], |ui| {
                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing.x = 4.0;
                                        draw_icon(ui, slot.phase_icon, 13.0);
                                        ui.label(
                                            egui::RichText::new(slot.phase_name)
                                                .strong()
                                                .size(11.5)
                                                .color(Color32::from_rgb(253, 224, 71)),
                                        );
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                if pill_button(ui, &slot.time_label, is_active)
                                                    .clicked()
                                                {
                                                    actions.jump_hour = Some(slot.jump_hour);
                                                }
                                            },
                                        );
                                    });
                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing.x = 3.5;
                                        draw_icon(ui, slot.weather_icon, 13.0);
                                        ui.label(
                                            egui::RichText::new(format!(
                                                "{:.0}°F · {:.0}% cld",
                                                slot.temp_f, slot.cloud_pct
                                            ))
                                            .size(10.5)
                                            .color(Color32::from_rgb(226, 232, 240)),
                                        );
                                        draw_icon(ui, slot.precip_icon, 10.5);
                                        ui.label(
                                            egui::RichText::new(format!(
                                                "{:.0}%",
                                                slot.precip_prob_pct
                                            ))
                                            .size(10.5)
                                            .color(Color32::from_rgb(186, 230, 253)),
                                        );
                                    });
                                    ui.label(
                                        egui::RichText::new(format!(
                                            "{} · {:.0} mph",
                                            slot.headline, slot.wind_mph
                                        ))
                                        .size(10.0)
                                        .color(Color32::from_rgb(148, 163, 184)),
                                    );
                                })
                                .response
                                .interact(egui::Sense::click());
                            if card_resp.clicked() {
                                actions.jump_hour = Some(slot.jump_hour);
                            }
                        }
                    });
                    ui.add_space(4.0);
                }
            }

            // Tropospheric Cloud Layers & 1 km -> 100 km Horizon Light-Casting Gates
            if let Some(slab) = hc.corridor_slab {
                if !slab.gates.is_empty() {
                    ui.add_space(5.0);
                    Frame::NONE
                        .fill(Color32::from_rgba_unmultiplied(15, 23, 42, 185))
                        .stroke(Stroke::new(
                            1.0,
                            Color32::from_rgba_unmultiplied(148, 163, 184, 42),
                        ))
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(Margin::symmetric(8, 6))
                        .show(ui, |ui| {
                            let base_ft = (hc.active_visual.cloud_base_m * 3.28084).round() as i32;
                            let freeze_ft =
                                (hc.active_visual.snow_line_m * 3.28084).round() as i32;
                            ui.horizontal(|ui| {
                                ui.label(
                                    egui::RichText::new("TROPOSPHERE & LIGHT GATES (1→100 km)")
                                        .strong()
                                        .size(9.5)
                                        .color(Color32::from_rgb(148, 163, 184)),
                                );
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        ui.label(
                                            egui::RichText::new(format!(
                                                "Base {}ft · Frz {}ft",
                                                base_ft, freeze_ft
                                            ))
                                            .size(9.5)
                                            .color(Color32::from_rgb(186, 230, 253)),
                                        );
                                    },
                                );
                            });
                            ui.add_space(3.0);
                            ui.columns(slab.gates.len(), |cols| {
                                for (idx, g) in slab.gates.iter().enumerate() {
                                    let surv_pct = (g.cumulative_survival * 100.0).round() as i32;
                                    let bar_col = if g.cumulative_survival >= 0.55 {
                                        Color32::from_rgb(251, 191, 36)
                                    } else if g.cumulative_survival >= 0.28 {
                                        Color32::from_rgb(245, 158, 11)
                                    } else {
                                        Color32::from_rgb(100, 116, 139)
                                    };
                                    let lbl = if g.distance_km >= 100.0 {
                                        "100k".to_string()
                                    } else {
                                        format!("{}k", g.distance_km.round() as i32)
                                    };
                                    let resp = cols[idx]
                                        .vertical_centered(|ui| {
                                            let (rect, r) = ui.allocate_exact_size(
                                                Vec2::new(ui.available_width().min(36.0), 22.0),
                                                egui::Sense::hover(),
                                            );
                                            let p = ui.painter();
                                            p.rect_filled(
                                                rect,
                                                CornerRadius::same(3),
                                                Color32::from_rgba_unmultiplied(30, 41, 59, 210),
                                            );
                                            let fill_h =
                                                (rect.height() * g.cumulative_survival.clamp(0.06, 1.0))
                                                    .max(2.0);
                                            let fill_rect = Rect::from_min_max(
                                                Pos2::new(rect.left(), rect.bottom() - fill_h),
                                                rect.max,
                                            );
                                            p.rect_filled(fill_rect, CornerRadius::same(3), bar_col);
                                            ui.label(
                                                egui::RichText::new(&lbl)
                                                    .size(9.0)
                                                    .color(Color32::from_rgb(203, 213, 225)),
                                            );
                                            ui.label(
                                                egui::RichText::new(format!("{}%", surv_pct))
                                                    .size(8.5)
                                                    .color(bar_col),
                                            );
                                            r
                                        })
                                        .inner;
                                    resp.on_hover_text(format!(
                                        "{:.0} km gate · Ray alt {:.0} ft ASL\nLow {:.0}% · Mid {:.0}% · High {:.0}%\nGate pass {:.0}% · Net beam {:.0}%",
                                        g.distance_km,
                                        g.ray_altitude_asl_m * 3.28084,
                                        g.low_cloud_pct,
                                        g.mid_cloud_pct,
                                        g.high_cloud_pct,
                                        g.gate_transmittance * 100.0,
                                        g.cumulative_survival * 100.0,
                                    ));
                                }
                            });
                        });
                }
            }

            // LIVE GOES-18 / GOES-19 SATELLITE CORRIDOR RADAR (±180 km Offshore Cloud Edge Map)
            if let Some(goes) = hc.active_goes_nowcast {
                ui.add_space(5.0);
                draw_goes_corridor_radar(ui, goes, hc.goes_radar_texture, hc.sun_az_deg, true);
            }

            // PER-MINUTE 3D SUBJECT LIGHT SCRIPT + AUTO-DEPARTURE PLANNER
            if let Some(script) = hc.subject_light_script {
                ui.add_space(6.5);
                draw_subject_light_script_card(ui, script, hc, actions);
            }

            // WHERE TO STAND FOR THIS LIGHT (3D Vantage Solver: Trails + DEM Ridges!)
            if !hc.hidden_gems.is_empty() {
                ui.add_space(7.0);
                draw_hidden_gems_section(ui, hud, hc.hidden_gems, actions);
            } else if hc.trails_loading {
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(
                        egui::RichText::new("Scanning lesser-known trails for Top 3 Hidden Gems...")
                            .size(10.5)
                            .color(Color32::from_rgb(148, 163, 184)),
                    );
                });
            }

            // BEST LIGHT WINDOWS OVER THE NEXT 7 DAYS (70 km Horizon-Gate Light Tracing!)
            let top_windows = rep.top_light_windows(4);
            if !top_windows.is_empty() {
                ui.add_space(7.0);
                ui.label(
                    egui::RichText::new("BEST LIGHT WINDOWS — NEXT 7 DAYS (click to jump)")
                        .strong()
                        .size(10.0)
                        .color(Color32::from_rgb(253, 224, 71)),
                );
                ui.add_space(2.5);
                for w in &top_windows {
                    let phase_ic = match w.phase {
                        LightPhase::Sunrise => UiIcon::Sunrise,
                        LightPhase::Sunset => UiIcon::Sunset,
                    };
                    let sc_col = if w.light_score >= 78 {
                        Color32::from_rgb(52, 211, 153)
                    } else if w.light_score >= 55 {
                        Color32::from_rgb(251, 191, 36)
                    } else {
                        Color32::from_rgb(148, 163, 184)
                    };
                    let active = w.date_str == hc.date_str
                        && (*hc.local_hour - w.peak_hour_local).abs() < 0.75;
                    let fill = if active {
                        Color32::from_rgba_unmultiplied(245, 158, 11, 30)
                    } else {
                        Color32::from_rgba_unmultiplied(15, 23, 42, 185)
                    };
                    let stroke = if active {
                        Stroke::new(1.0, Color32::from_rgb(251, 191, 36))
                    } else {
                        Stroke::new(0.8, Color32::from_rgba_unmultiplied(148, 163, 184, 42))
                    };
                    let row = Frame::NONE
                        .fill(fill)
                        .stroke(stroke)
                        .corner_radius(CornerRadius::same(7))
                        .inner_margin(Margin::symmetric(7, 4))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 4.5;
                                draw_icon(ui, phase_ic, 12.0);
                                ui.label(
                                    egui::RichText::new(format!(
                                        "{} · {} {}",
                                        w.day_label,
                                        w.phase.label(),
                                        fmt_hour_hhmm(w.peak_hour_local)
                                    ))
                                    .strong()
                                    .size(10.8)
                                    .color(Color32::from_rgb(248, 250, 252)),
                                );
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        ui.label(
                                            egui::RichText::new(format!("{}/100", w.light_score))
                                                .strong()
                                                .size(10.5)
                                                .color(sc_col),
                                        );
                                        if let Some(dom_arch) = w.dominant_archetype {
                                            let [ar, ag, ab] = dom_arch.rgb_accent();
                                            let a_col = Color32::from_rgb(ar, ag, ab);
                                            Frame::NONE
                                                .fill(Color32::from_rgba_unmultiplied(ar, ag, ab, 28))
                                                .stroke(Stroke::new(0.6, a_col.gamma_multiply(0.65)))
                                                .corner_radius(CornerRadius::same(4))
                                                .inner_margin(Margin::symmetric(4, 1))
                                                .show(ui, |ui| {
                                                    ui.label(
                                                        egui::RichText::new(format!(
                                                            "{} {}%",
                                                            dom_arch.short_label(),
                                                            w.dominant_archetype_pct
                                                        ))
                                                        .strong()
                                                        .size(8.6)
                                                        .color(a_col),
                                                    );
                                                });
                                        }
                                        ui.label(
                                            egui::RichText::new(&w.phenomenon)
                                                .size(9.8)
                                                .color(Color32::from_rgb(254, 240, 138)),
                                        );
                                    },
                                );
                            });
                            ui.label(
                                egui::RichText::new(&w.causal_reason)
                                    .size(9.5)
                                    .color(Color32::from_rgb(148, 163, 184)),
                            );
                        })
                        .response
                        .interact(egui::Sense::click())
                        .on_hover_text(format!(
                            "Click to jump 3D lighting & weather to {} at {}",
                            w.date_str,
                            fmt_hour_hhmm(w.peak_hour_local)
                        ));
                    if row.clicked() {
                        actions.jump_date_hour = Some((w.date_str.clone(), w.peak_hour_local));
                    }
                    ui.add_space(2.5);
                }
            }

            // Clickable 7-Day Multi-Day Forecast Strip
            if !rep.daily_outlook.is_empty() {
                ui.add_space(6.0);
                ui.label(
                    egui::RichText::new("7-DAY OUTLOOK (click any day)")
                        .strong()
                        .size(10.0)
                        .color(Color32::from_rgb(148, 163, 184)),
                );
                ui.add_space(2.0);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
                    for day in &rep.daily_outlook {
                        let ic = weather_icon_from_wmo(day.weather_code, false);
                        let short_d = day.date_str.get(5..10).unwrap_or(&day.date_str);
                        let hi_f = (day.temp_max_c * 1.8 + 32.0).round() as i32;
                        let lo_f = (day.temp_min_c * 1.8 + 32.0).round() as i32;
                        let active = day.date_str == hc.date_str;
                        let best_w = rep.best_window_for_date(&day.date_str);
                        let light_tag = if let Some(bw) = best_w {
                            format!(" · {}", bw.light_score)
                        } else if day.precip_prob_max_pct >= 25.0 {
                            format!(" {:.0}%", day.precip_prob_max_pct)
                        } else {
                            String::new()
                        };
                        let chip = format!("{} {}/{}°{}", short_d, hi_f, lo_f, light_tag);
                        let hover = if let Some(bw) = best_w {
                            format!(
                                "{} · High {}°F / Low {}°F · Precip {:.0}%\nBest light: {} {} ({}/100 — {})\n{}",
                                day.date_str,
                                hi_f,
                                lo_f,
                                day.precip_prob_max_pct,
                                bw.phase.label(),
                                fmt_hour_hhmm(bw.peak_hour_local),
                                bw.light_score,
                                bw.phenomenon,
                                bw.causal_reason,
                            )
                        } else {
                            format!(
                                "{} · High {}°F / Low {}°F · Precip {:.0}% ({:.1} mm) · Gust {:.0} mph",
                                day.date_str,
                                hi_f,
                                lo_f,
                                day.precip_prob_max_pct,
                                day.precip_sum_mm,
                                day.wind_gust_max_kmh * 0.621371
                            )
                        };
                        if icon_pill_button(ui, ic, &chip, active)
                            .on_hover_text(hover)
                            .clicked()
                        {
                            actions.switch_date = Some(day.date_str.clone());
                        }
                    }
                });
            }

            // Official NOAA NWS Multi-Period Narrative Forecast
            if let Some(ref nws) = rep.nws {
                if !nws.periods.is_empty() {
                    ui.add_space(7.0);
                    ui.label(
                        egui::RichText::new(format!("NOAA NWS FORECAST ({})", nws.office))
                            .strong()
                            .size(10.0)
                            .color(Color32::from_rgb(125, 211, 252)),
                    );
                    for p in nws.periods.iter().take(3) {
                        let pop_s = p
                            .precip_prob_pct
                            .map(|v| format!(" · {:.0}% precip", v))
                            .unwrap_or_default();
                        ui.label(
                            egui::RichText::new(format!(
                                "{}: {:.0}°F · {}{}",
                                p.name, p.temperature_f, p.short_forecast, pop_s
                            ))
                            .size(11.0)
                            .color(Color32::from_rgb(226, 232, 240)),
                        )
                        .on_hover_text(&p.detailed_forecast);
                    }
                }
            }

            if let Some(ref cyc) = rep.hrrr_cycle {
                ui.add_space(5.0);
                ui.label(
                    egui::RichText::new(format!(
                        "Source: {} ({}-hr bracket · Nested 2D 3 km Grid)",
                        cyc,
                        rep.hrrr_bracket_count.max(1)
                    ))
                    .size(10.5)
                    .color(Color32::from_rgb(148, 163, 184)),
                );
            }

            ui.add_space(6.0);
            ui.collapsing("Forecast Spread & Models (P10 / P50 / P90)", |ui| {
                ui.label(
                    egui::RichText::new(format!(
                        "Direct Light Odds:  P10 {:.0}%  ·  Expected {:.0}%  ·  P90 {:.0}%",
                        v.light_p10_pct, v.light_p50_pct, v.light_p90_pct
                    ))
                    .size(11.5)
                    .color(Color32::from_rgb(226, 232, 240)),
                );
                for (m, c) in rep
                    .consensus
                    .model_names
                    .iter()
                    .zip(rep.consensus.cloud_total_pcts.iter())
                {
                    ui.label(
                        egui::RichText::new(format!("  • {}: {:.0}% cloud", m, c))
                            .size(11.0)
                            .color(Color32::from_rgb(148, 163, 184)),
                    );
                }
            });

            // Offline Backcountry Field Card Export & Local Field Report Check-In
            ui.add_space(7.0);
            ui.separator();
            ui.horizontal(|ui| {
                if icon_pill_button(ui, UiIcon::Document, "Export Offline Field Card", true)
                    .clicked()
                {
                    actions.export_field_card = true;
                }
                if let Some(ref msg) = hud.field_card_status {
                    ui.label(
                        egui::RichText::new(msg)
                            .size(10.0)
                            .color(Color32::from_rgb(52, 211, 153)),
                    );
                }
            });

            ui.add_space(5.0);
            ui.collapsing("Log Ground-Truth Field Report (Local SQLite)", |ui| {
                if let Some(sum) = hc.field_report_summary {
                    ui.label(
                        egui::RichText::new(format!(
                            "History ({} logs): Epic {} · Partial {} · Bust {} · {}",
                            sum.total_reports,
                            sum.epic_count,
                            sum.partial_count,
                            sum.bust_count,
                            sum.dominant_crowd
                        ))
                        .size(10.5)
                        .color(Color32::from_rgb(186, 230, 253)),
                    );
                }
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("Light:").size(11.0).color(Color32::LIGHT_GRAY));
                    for (val, lbl) in [("epic", "Epic"), ("partial", "Partial"), ("bust", "Bust")] {
                        if pill_button(ui, lbl, hud.field_report_outcome == val).clicked() {
                            hud.field_report_outcome = val;
                        }
                    }
                });
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("Crowd:").size(11.0).color(Color32::LIGHT_GRAY));
                    for (val, lbl) in [
                        ("empty", "Empty"),
                        ("moderate", "Moderate"),
                        ("packed", "Packed"),
                    ] {
                        if pill_button(ui, lbl, hud.field_report_crowd == val).clicked() {
                            hud.field_report_crowd = val;
                        }
                    }
                    if pill_button(ui, "Save", true).clicked() {
                        actions.submit_field_report =
                            Some((hud.field_report_outcome, hud.field_report_crowd));
                    }
                });
            });
        });
    } else if let Some(err) = hc.weather_error {
        ui.horizontal(|ui| {
            draw_icon(ui, UiIcon::Warning, 14.0);
            ui.label(
                egui::RichText::new(format!("Forecast fetch error:\n{}", err))
                    .size(11.5)
                    .color(Color32::from_rgb(252, 165, 165)),
            );
        });
        ui.add_space(6.0);
        if icon_pill_button(ui, UiIcon::Refresh, "Retry Forecast", true).clicked() {
            actions.refresh_weather = true;
        }
    } else {
        ui.label("Loading live NOAA NWS + 7-day & 3 km HRRR forecast...");
    }
}

fn draw_subject_light_script_card(
    ui: &mut egui::Ui,
    script: &SubjectLightScript,
    hc: &HudContext<'_>,
    actions: &mut HudActions,
) {
    Frame::NONE
        .fill(Color32::from_rgba_unmultiplied(15, 23, 42, 210))
        .stroke(Stroke::new(
            0.9,
            Color32::from_rgba_unmultiplied(251, 191, 36, 115),
        ))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(8, 6))
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 3.0;
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.5;
                draw_icon(ui, UiIcon::Sunrise, 12.0);
                ui.label(
                    egui::RichText::new("3D SUBJECT LIGHT SCRIPT (PER-MINUTE)")
                        .strong()
                        .size(9.8)
                        .color(Color32::from_rgb(253, 224, 71)),
                );
            });
            ui.label(
                egui::RichText::new(&script.summary)
                    .size(9.6)
                    .color(Color32::from_rgb(226, 232, 240)),
            );

            // Clickable chronological beats (Blue Hr -> First Light -> AM/PM Rake -> Ridge Cutoff -> Alpenglow)
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(4.0, 3.0);
                for m in &script.moments {
                    let accent = Color32::from_rgb(m.rgb[0], m.rgb[1], m.rgb[2]);
                    let active = (*hc.local_hour - m.local_hour).abs() < 0.14;
                    let fill = if active {
                        Color32::from_rgba_unmultiplied(m.rgb[0], m.rgb[1], m.rgb[2], 68)
                    } else {
                        Color32::from_rgba_unmultiplied(30, 41, 59, 200)
                    };
                    let btn = egui::Button::new(
                        egui::RichText::new(format!("{} {}", m.label, fmt_hour_hhmm(m.local_hour)))
                            .strong()
                            .size(9.0)
                            .color(if active {
                                Color32::WHITE
                            } else {
                                accent
                            }),
                    )
                    .fill(fill)
                    .stroke(Stroke::new(
                        if active { 1.1 } else { 0.7 },
                        accent.gamma_multiply(if active { 1.0 } else { 0.72 }),
                    ))
                    .corner_radius(CornerRadius::same(5));
                    if ui
                        .add(btn)
                        .on_hover_text(format!(
                            "Click to jump to {} (Sun {:.1}°)\n{}",
                            fmt_hour_hhmm(m.local_hour),
                            m.solar_el_deg,
                            m.detail
                        ))
                        .clicked()
                    {
                        actions.jump_hour = Some(m.local_hour);
                    }
                }
            });

            // Auto-Departure Planner coupled directly to real 3D subject-face timing + top vantage hike!
            if let Some(gem) = hc.hidden_gems.first() {
                if gem.vantage_source == "Trail" && gem.distance_from_trailhead_mi >= 0.08 {
                    let is_am = gem.best_phase == LightPhase::Sunrise;
                    let (win_start, win_end, beat_name) = if is_am {
                        let fl = script.first_light_h.unwrap_or(gem.peak_hour);
                        let end = script
                            .morning_raking_peak_h
                            .map(|p| (p + 0.30).max(fl + 0.45))
                            .unwrap_or(fl + 0.55);
                        (fl, end, "First Light")
                    } else {
                        let start = script
                            .afternoon_raking_peak_h
                            .unwrap_or((gem.peak_hour - 0.35).max(12.5));
                        let end = script
                            .post_cutoff_alpenglow_h
                            .or(script.last_direct_light_h)
                            .unwrap_or(gem.peak_hour + 0.25);
                        (start, end.max(start + 0.30), "PM Rake")
                    };
                    let off_sr = hc
                        .target_light_cutoff
                        .and_then(|c| c.official_sunrise_h)
                        .unwrap_or(6.2);
                    let off_ss = hc
                        .target_light_cutoff
                        .and_then(|c| c.official_sunset_h)
                        .unwrap_or(19.0);
                    let transit = compute_hike_transit_plan(
                        gem.distance_from_trailhead_mi,
                        gem.gain_to_spot_ft,
                        win_start,
                        win_end,
                        off_sr,
                        off_ss,
                        hc.hiking_pace,
                    );
                    let dep_col = if transit.headlamp_needed {
                        Color32::from_rgb(251, 191, 36)
                    } else {
                        Color32::from_rgb(110, 231, 183)
                    };
                    ui.label(
                        egui::RichText::new(format!(
                            "Auto-Depart ({}): {} · On tripod 15m before {} ({})",
                            gem.trail_name,
                            transit.summary_line,
                            beat_name,
                            fmt_hour_hhmm(win_start)
                        ))
                        .size(9.1)
                        .color(dep_col),
                    );
                }
            }
        });
}

fn draw_hidden_gems_section(
    ui: &mut egui::Ui,
    hud: &mut HudState,
    gems: &[HiddenGemRecommendation],
    actions: &mut HudActions,
) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.5;
        draw_icon(ui, UiIcon::Sparkle, 12.5);
        ui.label(
            egui::RichText::new("WHERE TO STAND FOR THIS LIGHT (3D VANTAGE SOLVER)")
                .strong()
                .size(10.0)
                .color(Color32::from_rgb(253, 224, 71)),
        );
    });
    ui.add_space(2.5);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(3.5, 2.0);
        for (opt, lbl) in [
            (None, "Auto"),
            (Some(LightArchetypeId::FilteredGold), "Gold"),
            (Some(LightArchetypeId::ClearingStorm), "Storm"),
            (Some(LightArchetypeId::GiantSoftbox), "Softbox"),
            (Some(LightArchetypeId::AtmosphericDiffusion), "Mist"),
            (Some(LightArchetypeId::BlueHour), "Blue Hr"),
        ] {
            let active = hud.vantage_archetype_override == opt;
            if pill_button(ui, lbl, active)
                .on_hover_text(
                    opt.map(|a| {
                        format!(
                            "Re-solve 3D terrain & trails for {} ({})",
                            a.label(),
                            a.subtitle()
                        )
                    })
                    .unwrap_or_else(|| {
                        "Match standing spots to the live forecasted light archetype".into()
                    }),
                )
                .clicked()
            {
                hud.vantage_archetype_override = opt;
                actions.refresh_vantages = true;
            }
        }
    });
    ui.add_space(3.0);

    for gem in gems.iter().take(3) {
        let light_col = Color32::from_rgb(
            gem.lighting_rgb[0],
            gem.lighting_rgb[1],
            gem.lighting_rgb[2],
        );
        let [ar, ag, ab] = gem.matched_archetype.rgb_accent();
        let arch_col = Color32::from_rgb(ar, ag, ab);
        let phase_ic = match gem.best_phase {
            LightPhase::Sunrise => UiIcon::Sunrise,
            LightPhase::Sunset => UiIcon::Sunset,
        };
        let crowd_badge = if gem.vantage_source == "3D Ridge" {
            ("3D Ridge", Color32::from_rgb(165, 180, 252))
        } else {
            match gem.crowd_tier {
                CrowdTier::QuietGem => ("Quiet Gem", Color32::from_rgb(52, 211, 153)),
                CrowdTier::LowCrowd => ("Low Crowd", Color32::from_rgb(56, 189, 248)),
                CrowdTier::Popular => ("Scenic", Color32::from_rgb(203, 213, 225)),
            }
        };
        let sc_col = if gem.overall_score >= 82 {
            Color32::from_rgb(52, 211, 153)
        } else if gem.overall_score >= 65 {
            Color32::from_rgb(251, 191, 36)
        } else {
            Color32::from_rgb(203, 213, 225)
        };

        Frame::NONE
            .fill(Color32::from_rgba_unmultiplied(18, 28, 46, 205))
            .stroke(Stroke::new(
                0.9,
                arch_col.gamma_multiply(0.55),
            ))
            .corner_radius(CornerRadius::same(8))
            .inner_margin(Margin::symmetric(8, 6))
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 2.5;
                // Row 1: #Rank badge + Trail/Ridge Name + Overall Score + Preview Shot button
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 5.0;
                    Frame::NONE
                        .fill(Color32::from_rgba_unmultiplied(245, 158, 11, 52))
                        .stroke(Stroke::new(0.8, Color32::from_rgb(251, 191, 36)))
                        .corner_radius(CornerRadius::same(5))
                        .inner_margin(Margin::symmetric(4, 1))
                        .show(ui, |ui| {
                            ui.label(
                                egui::RichText::new(format!("#{}", gem.rank))
                                    .strong()
                                    .size(10.0)
                                    .color(Color32::from_rgb(254, 240, 138)),
                            );
                        });
                    ui.label(
                        egui::RichText::new(&gem.trail_name)
                            .strong()
                            .size(11.5)
                            .color(Color32::from_rgb(248, 250, 252)),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if pill_button(ui, "Stand Here", true)
                            .on_hover_text(format!(
                                "Drop tripod + 3D Composition Cone & Viewfinder at {} ({}, {}) aimed at {} ({})",
                                gem.trail_name,
                                gem.best_date_str,
                                fmt_hour_hhmm(gem.peak_hour),
                                gem.target_name,
                                gem.recommended_focal_mm
                            ))
                            .clicked()
                        {
                            actions.preview_hidden_gem = Some(gem.clone());
                        }
                        if pill_button(ui, "Save", false)
                            .on_hover_text(format!(
                                "Save {} -> {} ({}, {}) to Saved Shots & drop Composition Cone",
                                gem.trail_name,
                                gem.target_name,
                                gem.matched_archetype.label(),
                                gem.recommended_focal_mm
                            ))
                            .clicked()
                        {
                            actions.save_hidden_gem_shot = Some(gem.clone());
                        }
                        if pill_button(ui, "Cal", false)
                            .on_hover_text(
                                "Export shoot invite (.ics) with GPS, focal length & 45m alarm directly to Apple Calendar",
                            )
                            .clicked()
                        {
                            actions.export_ics_shoot = Some(CalendarShootExport {
                                title: format!("{} -> {}", gem.trail_name, gem.target_name),
                                lat: gem.lat,
                                lon: gem.lon,
                                date_str: gem.best_date_str.clone(),
                                local_hour: gem.peak_hour,
                                archetype_label: gem.matched_archetype.label().to_string(),
                                focal_mm: gem.focal_mm_numeric.round().clamp(14.0, 600.0) as u16,
                                note: gem.light_match_reason.clone(),
                            });
                        }
                        ui.label(
                            egui::RichText::new(format!("{}/100", gem.overall_score))
                                .strong()
                                .size(10.5)
                                .color(sc_col),
                        );
                    });
                });

                // Row 1b: Matched Light Archetype + 3D Raking % + Fog Lid Clearance badges
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(4.5, 2.0);
                    Frame::NONE
                        .fill(Color32::from_rgba_unmultiplied(ar, ag, ab, 32))
                        .stroke(Stroke::new(0.6, arch_col.gamma_multiply(0.75)))
                        .corner_radius(CornerRadius::same(4))
                        .inner_margin(Margin::symmetric(4, 1))
                        .show(ui, |ui| {
                            ui.label(
                                egui::RichText::new(gem.matched_archetype.label())
                                    .strong()
                                    .size(8.6)
                                    .color(arch_col),
                            );
                        });
                    if gem.raking_light_pct >= 18
                        && !matches!(
                            gem.matched_archetype,
                            LightArchetypeId::GiantSoftbox | LightArchetypeId::BlueHour
                        )
                    {
                        let rk_col = if gem.raking_light_pct >= 58 {
                            Color32::from_rgb(251, 191, 36)
                        } else {
                            Color32::from_rgb(203, 213, 225)
                        };
                        Frame::NONE
                            .fill(Color32::from_rgba_unmultiplied(15, 23, 42, 180))
                            .stroke(Stroke::new(0.6, rk_col.gamma_multiply(0.6)))
                            .corner_radius(CornerRadius::same(4))
                            .inner_margin(Margin::symmetric(4, 1))
                            .show(ui, |ui| {
                                ui.label(
                                    egui::RichText::new(format!(
                                        "3D Raking {}%",
                                        gem.raking_light_pct
                                    ))
                                    .strong()
                                    .size(8.6)
                                    .color(rk_col),
                                );
                            });
                    }
                    if let Some(ref fog_txt) = gem.fog_clearance_note {
                        let is_above = fog_txt.starts_with("Above");
                        let f_col = if is_above {
                            Color32::from_rgb(56, 189, 248)
                        } else {
                            Color32::from_rgb(251, 191, 36)
                        };
                        Frame::NONE
                            .fill(Color32::from_rgba_unmultiplied(
                                f_col.r(),
                                f_col.g(),
                                f_col.b(),
                                28,
                            ))
                            .stroke(Stroke::new(0.6, f_col.gamma_multiply(0.7)))
                            .corner_radius(CornerRadius::same(4))
                            .inner_margin(Margin::symmetric(4, 1))
                            .show(ui, |ui| {
                                ui.label(
                                    egui::RichText::new(fog_txt)
                                        .strong()
                                        .size(8.6)
                                        .color(f_col),
                                );
                            });
                    }
                });

                // Row 2: EXACT BEST DAY + EXACT TIME WINDOW + Phenomenon
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    draw_icon(ui, phase_ic, 12.0);
                    ui.label(
                        egui::RichText::new(format!(
                            "{} · {} {} · {}",
                            gem.best_day_label,
                            gem.best_phase.label(),
                            gem.best_window_str,
                            gem.phenomenon
                        ))
                        .strong()
                        .size(10.5)
                        .color(Color32::from_rgb(254, 240, 138)),
                    );
                });

                // Row 3: Spot specs (Solitude/Source + Canopy Sightline + Distance + Lens)
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(5.0, 2.0);
                    ui.label(
                        egui::RichText::new(crowd_badge.0)
                            .strong()
                            .size(9.8)
                            .color(crowd_badge.1),
                    );
                    if gem.canopy_status.is_known() {
                        let (c_fg, _, _) = canopy_status_colors(gem.canopy_status);
                        ui.label(
                            egui::RichText::new(format!("· {}", gem.canopy_status.short_badge()))
                                .strong()
                                .size(9.6)
                                .color(c_fg),
                        )
                        .on_hover_text(
                            "Estimated 1 m CHM/LiDAR foliage sightline toward subject (±40 ft trailside window)",
                        );
                    }
                    ui.label(
                        egui::RichText::new(format!(
                            "· {} · {}",
                            gem.spot_label, gem.recommended_focal_mm
                        ))
                        .size(9.8)
                        .color(Color32::from_rgb(203, 213, 225)),
                    );
                });

                // Row 3b: Full Trailhead Departure, Return Clock Time & Headlamp Status
                if gem.vantage_source != "3D Ridge" {
                    let transit_col = if gem.transit_plan.headlamp_needed {
                        Color32::from_rgb(251, 191, 36)
                    } else {
                        Color32::from_rgb(125, 211, 252)
                    };
                    ui.label(
                        egui::RichText::new(&gem.transit_plan.summary_line)
                            .size(9.5)
                            .color(transit_col),
                    );
                }

                // Row 4: 3D Light Match Rationale + LOS
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(4.0, 1.5);
                    let (dr, _) = ui.allocate_exact_size(Vec2::splat(7.5), egui::Sense::hover());
                    ui.painter().circle_filled(dr.center(), 3.6, light_col);
                    ui.label(
                        egui::RichText::new(format!(
                            "{} · {:.0}% LOS",
                            gem.light_match_reason,
                            gem.visibility_fraction * 100.0
                        ))
                        .size(9.4)
                        .color(Color32::from_rgb(226, 232, 240)),
                    );
                });

                // Row 5: Alternate Good Days (clickable chips!)
                if !gem.alternate_days.is_empty() {
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(4.0, 2.0);
                        ui.label(
                            egui::RichText::new("Backup days:")
                                .size(9.3)
                                .color(Color32::from_rgb(148, 163, 184)),
                        );
                        for (alt_lbl, alt_date, alt_time, alt_sc) in &gem.alternate_days {
                            let chip = format!("{} {} ({})", alt_lbl, alt_time, alt_sc);
                            if pill_button(ui, &chip, false)
                                .on_hover_text(format!(
                                    "Preview this hidden gem on {} at {}",
                                    alt_date, alt_time
                                ))
                                .clicked()
                            {
                                let mut alt_gem = gem.clone();
                                alt_gem.best_date_str = alt_date.clone();
                                alt_gem.best_day_label = alt_lbl.clone();
                                actions.preview_hidden_gem = Some(alt_gem);
                            }
                        }
                    });
                }
            });
        ui.add_space(3.5);
    }
}

fn draw_trail_spectrum_legend(ui: &mut egui::Ui) {
    Frame::NONE
        .fill(Color32::from_rgba_unmultiplied(15, 23, 42, 185))
        .stroke(Stroke::new(
            0.7,
            Color32::from_rgba_unmultiplied(148, 163, 184, 42),
        ))
        .corner_radius(CornerRadius::same(7))
        .inner_margin(Margin::symmetric(8, 5))
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 3.0;
            // Hue Spectrum Bar (Lighting Angle)
            let w = ui.available_width().clamp(240.0, 348.0);
            let (rect, _) = ui.allocate_exact_size(Vec2::new(w, 8.0), egui::Sense::hover());
            let p = ui.painter_at(rect);
            let stops = [
                Color32::from_rgb(224, 66, 240),  // Backlit Magenta
                Color32::from_rgb(245, 92, 158),  // Rim Rose
                Color32::from_rgb(26, 219, 240),  // Side-Lit Cyan
                Color32::from_rgb(255, 199, 36),  // Front-Lit Gold
            ];
            let segs = 24;
            let sw = rect.width() / segs as f32;
            for i in 0..segs {
                let u = i as f32 / (segs - 1) as f32 * (stops.len() - 1) as f32;
                let idx = (u.floor() as usize).min(stops.len() - 2);
                let frac = u - idx as f32;
                let a = stops[idx];
                let b = stops[idx + 1];
                let col = Color32::from_rgb(
                    (a.r() as f32 + (b.r() as f32 - a.r() as f32) * frac) as u8,
                    (a.g() as f32 + (b.g() as f32 - a.g() as f32) * frac) as u8,
                    (a.b() as f32 + (b.b() as f32 - a.b() as f32) * frac) as u8,
                );
                let r = Rect::from_min_size(
                    Pos2::new(rect.left() + i as f32 * sw, rect.top()),
                    Vec2::new(sw + 0.6, rect.height()),
                );
                p.rect_filled(r, CornerRadius::ZERO, col);
            }
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new("Backlit")
                        .size(9.5)
                        .color(Color32::from_rgb(232, 121, 249)),
                );
                ui.add_space(56.0);
                ui.label(
                    egui::RichText::new("Side-Lit")
                        .size(9.5)
                        .color(Color32::from_rgb(34, 211, 238)),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        egui::RichText::new("Front-Lit / Alpenglow")
                            .size(9.5)
                            .color(Color32::from_rgb(253, 224, 71)),
                    );
                });
            });

            // Saturation Bar (Subject Visibility: Vivid = Full View -> Dull Grey = Blocked)
            let (srect, _) = ui.allocate_exact_size(Vec2::new(w, 6.0), egui::Sense::hover());
            let sp = ui.painter_at(srect);
            let s_sw = srect.width() / segs as f32;
            for i in 0..segs {
                let sat = i as f32 / (segs - 1) as f32;
                let col = Color32::from_rgb(
                    (117.0 + (255.0 - 117.0) * sat) as u8,
                    (125.0 + (199.0 - 125.0) * sat) as u8,
                    (138.0 + (36.0 - 138.0) * sat) as u8,
                );
                let r = Rect::from_min_size(
                    Pos2::new(srect.left() + i as f32 * s_sw, srect.top()),
                    Vec2::new(s_sw + 0.6, srect.height()),
                );
                sp.rect_filled(r, CornerRadius::ZERO, col);
            }
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new("Grey = Terrain Blocked")
                        .size(9.1)
                        .color(Color32::from_rgb(148, 163, 184)),
                );
                ui.label(
                    egui::RichText::new("· Green = Trees")
                        .size(9.1)
                        .color(Color32::from_rgb(74, 222, 128)),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        egui::RichText::new("Vivid = Open (Dashed = ±40ft Window)")
                            .size(9.1)
                            .color(Color32::from_rgb(254, 240, 138)),
                    );
                });
            });
            ui.label(
                egui::RichText::new("Tip: Click any point on a trail for Line of Sight & Best Times")
                    .size(9.3)
                    .color(Color32::from_rgb(125, 211, 252)),
            );
        });
}

fn draw_trail_hike_profile_card(
    ui: &mut egui::Ui,
    prof: &TrailHikeProfile,
    gpx_status: Option<&str>,
    actions: &mut HudActions,
) {
    Frame::NONE
        .fill(Color32::from_rgba_unmultiplied(15, 23, 42, 225))
        .stroke(Stroke::new(
            1.0,
            Color32::from_rgba_unmultiplied(253, 224, 71, 155),
        ))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(8, 6))
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 3.0;
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(&prof.trail_name)
                        .strong()
                        .size(11.2)
                        .color(Color32::from_rgb(254, 240, 138)),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if pill_button(ui, "×", false)
                        .on_hover_text("Close trail profile")
                        .clicked()
                    {
                        actions.clear_selected_trail = true;
                    }
                    if icon_pill_button(ui, UiIcon::Document, ".gpx", true)
                        .on_hover_text(
                            "Export GPX 1.1 route + Trailhead, Fog Breakout & Tripod waypoints to ~/Downloads (Apple Watch / Garmin / Gaia)",
                        )
                        .clicked()
                    {
                        actions.export_trail_gpx = Some(prof.trail_name.clone());
                    }
                    if icon_pill_button(ui, UiIcon::Camera, "Stand", false)
                        .on_hover_text("Jump 3D Viewfinder to this trail's best vantage")
                        .clicked()
                    {
                        actions.jump_to_trail_vantage = Some((prof.vantage_lat, prof.vantage_lon));
                    }
                });
            });

            ui.label(
                egui::RichText::new(format!(
                    "{:.1} mi · +{} ft · ~{}m · {:.0}–{:.0} ft",
                    prof.distance_mi,
                    prof.gain_ft,
                    prof.paced_minutes,
                    prof.min_elev_ft,
                    prof.max_elev_ft
                ))
                .size(9.6)
                .color(Color32::from_rgb(186, 204, 224)),
            );

            // Mile-by-mile elevation chart with live Fog/Cloud-Base (LCL) & Freezing/Snow lines
            if prof.samples.len() >= 2 {
                let w = ui.available_width().clamp(240.0, 344.0);
                let (rect, _) = ui.allocate_exact_size(Vec2::new(w, 86.0), egui::Sense::hover());
                let p = ui.painter_at(rect);
                p.rect_filled(rect, 6.0, Color32::from_rgba_unmultiplied(9, 15, 29, 235));

                let max_d = prof
                    .samples
                    .last()
                    .map(|s| s.dist_mi)
                    .unwrap_or(1.0)
                    .max(0.1);
                let mut z_lo = prof.min_elev_ft;
                let mut z_hi = prof.max_elev_ft;
                if let Some(cb) = prof.cloud_base_ft {
                    if cb > z_lo - 1200.0 && cb < z_hi + 1200.0 {
                        z_lo = z_lo.min(cb - 120.0);
                        z_hi = z_hi.max(cb + 120.0);
                    }
                }
                if let Some(fz) = prof.freezing_level_ft {
                    if fz > z_lo - 1200.0 && fz < z_hi + 1200.0 {
                        z_lo = z_lo.min(fz - 120.0);
                        z_hi = z_hi.max(fz + 120.0);
                    }
                }
                let z_span = (z_hi - z_lo).max(180.0);
                let pad = 6.0;
                let x_of = |mi: f32| {
                    rect.left() + pad + (mi / max_d).clamp(0.0, 1.0) * (rect.width() - pad * 2.0)
                };
                let y_of = |ft: f32| {
                    rect.bottom()
                        - pad
                        - ((ft - z_lo) / z_span).clamp(0.0, 1.0) * (rect.height() - pad * 2.0)
                };

                // Shaded fog band below LCL cloud base
                if let Some(cb) = prof.cloud_base_ft {
                    if cb > z_lo && cb < z_hi + 600.0 {
                        let y_cb = y_of(cb);
                        let fog_r = Rect::from_min_max(
                            Pos2::new(rect.left() + 1.0, y_cb),
                            Pos2::new(rect.right() - 1.0, rect.bottom() - 1.0),
                        );
                        p.rect_filled(
                            fog_r,
                            CornerRadius::ZERO,
                            Color32::from_rgba_unmultiplied(45, 212, 191, 28),
                        );
                        p.line_segment(
                            [
                                Pos2::new(rect.left() + pad, y_cb),
                                Pos2::new(rect.right() - pad, y_cb),
                            ],
                            Stroke::new(1.1, Color32::from_rgb(45, 212, 191)),
                        );
                        p.text(
                            Pos2::new(rect.left() + pad + 2.0, (y_cb - 6.0).max(rect.top() + 7.0)),
                            Align2::LEFT_CENTER,
                            format!("Fog/LCL {:.0}ft", cb),
                            egui::FontId::proportional(8.4),
                            Color32::from_rgb(94, 234, 212),
                        );
                    }
                }

                // Freezing / Snow line band above freezing_level_ft
                if let Some(fz) = prof.freezing_level_ft {
                    if fz > z_lo - 400.0 && fz < z_hi + 400.0 {
                        let y_fz = y_of(fz);
                        p.line_segment(
                            [
                                Pos2::new(rect.left() + pad, y_fz),
                                Pos2::new(rect.right() - pad, y_fz),
                            ],
                            Stroke::new(1.1, Color32::from_rgb(125, 211, 252)),
                        );
                        p.text(
                            Pos2::new(rect.right() - pad - 2.0, (y_fz - 6.0).max(rect.top() + 7.0)),
                            Align2::RIGHT_CENTER,
                            format!("Snow {:.0}ft", fz),
                            egui::FontId::proportional(8.4),
                            Color32::from_rgb(186, 230, 253),
                        );
                    }
                }

                // Vertical visibility-colored fill bars + crisp ridge profile polyline
                let mut pts = Vec::with_capacity(prof.samples.len());
                for s in &prof.samples {
                    let pt = Pos2::new(x_of(s.dist_mi), y_of(s.elev_ft));
                    pts.push(pt);
                    let bar_col = if s.visibility >= 0.45 {
                        Color32::from_rgba_unmultiplied(52, 211, 153, 85)
                    } else {
                        Color32::from_rgba_unmultiplied(100, 116, 139, 75)
                    };
                    p.line_segment(
                        [pt, Pos2::new(pt.x, rect.bottom() - pad)],
                        Stroke::new(2.8, bar_col),
                    );
                }
                p.add(egui::Shape::line(
                    pts,
                    Stroke::new(1.8, Color32::from_rgb(254, 240, 138)),
                ));

                // Vantage diamond marker
                if let Some(vs) = prof.samples.iter().min_by(|a, b| {
                    (a.dist_mi - prof.vantage_dist_mi)
                        .abs()
                        .total_cmp(&(b.dist_mi - prof.vantage_dist_mi).abs())
                }) {
                    let vp = Pos2::new(x_of(vs.dist_mi), y_of(vs.elev_ft));
                    p.circle_filled(vp, 4.0, Color32::from_rgb(251, 191, 36));
                    p.circle_stroke(vp, 4.0, Stroke::new(1.0, Color32::from_rgb(15, 23, 42)));
                }
            }

            // Plain-English Fog Breakout, Snow-Line & Visibility Callouts
            if let Some((mi, ft)) = prof.fog_breakout_mi {
                ui.label(
                    egui::RichText::new(format!(
                        "Break out above fog/LCL at Mi {:.1} ({:.0} ft) — cloud-sea view!",
                        mi, ft
                    ))
                    .strong()
                    .size(9.5)
                    .color(Color32::from_rgb(52, 211, 153)),
                );
            }
            if let Some((mi, ft)) = prof.snow_entry_mi {
                ui.label(
                    egui::RichText::new(format!(
                        "Snow / freezing line at Mi {:.1} ({:.0} ft) — pack traction/layers",
                        mi, ft
                    ))
                    .size(9.4)
                    .color(Color32::from_rgb(125, 211, 252)),
                );
            }
            if let Some(mi) = prof.first_clear_view_mi {
                ui.label(
                    egui::RichText::new(format!(
                        "Subject opens into 3D view at Mi {:.1} · Best tripod at Mi {:.1}",
                        mi, prof.vantage_dist_mi
                    ))
                    .size(9.3)
                    .color(Color32::from_rgb(203, 213, 225)),
                );
            }
            if let Some(st) = gpx_status {
                ui.label(
                    egui::RichText::new(st)
                        .size(9.4)
                        .color(Color32::from_rgb(52, 211, 153)),
                );
            }
        });
}

fn draw_trails_tab(
    ui: &mut egui::Ui,
    hud: &mut HudState,
    hc: &mut HudContext<'_>,
    actions: &mut HudActions,
) {
    ui.horizontal(|ui| {
        ui.checkbox(hc.show_trails, "3D Viewpoint & Light-Shaded Trails");
        if hc.trails_loading {
            ui.spinner();
        }
    });

    if let Some(prof) = hc.selected_trail_profile {
        draw_trail_hike_profile_card(ui, prof, hc.gpx_export_status, actions);
        ui.add_space(3.0);
    }

    // HIKE EFFORT & CONDITIONS FINDER (Distance Range + Personal Pace)
    Frame::NONE
        .fill(Color32::from_rgba_unmultiplied(15, 23, 42, 195))
        .stroke(Stroke::new(
            0.85,
            if !hc.hike_distance_range.is_any() {
                Color32::from_rgba_unmultiplied(52, 211, 153, 130)
            } else {
                Color32::from_rgba_unmultiplied(148, 163, 184, 52)
            },
        ))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(8, 6))
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 3.5;
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new("HIKE DISTANCE & CONDITIONS FINDER")
                        .strong()
                        .size(9.5)
                        .color(Color32::from_rgb(125, 211, 252)),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        egui::RichText::new(hc.hike_distance_range.label())
                            .monospace()
                            .strong()
                            .size(9.4)
                            .color(Color32::from_rgb(52, 211, 153)),
                    );
                });
            });
            // Distance preset pills
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(3.5, 2.5);
                for (preset, lbl) in [
                    (HikeDistanceRange::ANY, "Any"),
                    (HikeDistanceRange::SHORT_0_2, "0–2 mi"),
                    (HikeDistanceRange::MID_3_5, "3–5 mi"),
                    (HikeDistanceRange::LONG_5_10, "5–10 mi"),
                    (HikeDistanceRange::EPIC_10_PLUS, "10+ mi"),
                ] {
                    let active = (hc.hike_distance_range.min_mi - preset.min_mi).abs() < 0.05
                        && (hc.hike_distance_range.max_mi - preset.max_mi).abs() < 0.05;
                    if pill_button(ui, lbl, active)
                        .on_hover_text(
                            "Rank the best matching round-trip hikes by live/forecast light & 3D visibility",
                        )
                        .clicked()
                    {
                        actions.set_hike_distance_range = Some(preset);
                    }
                }
            });
            // Custom min-max mi + Hiking Pace row
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(4.0, 2.0);
                let mut min_mi = hc.hike_distance_range.min_mi;
                let mut max_mi = hc.hike_distance_range.max_mi.min(30.0);
                ui.label(
                    egui::RichText::new("Custom:")
                        .size(9.3)
                        .color(Color32::from_rgb(148, 163, 184)),
                );
                let r1 = ui.add(
                    egui::DragValue::new(&mut min_mi)
                        .speed(0.25)
                        .range(0.0..=29.0)
                        .suffix(" mi"),
                );
                ui.label(
                    egui::RichText::new("to")
                        .size(9.3)
                        .color(Color32::from_rgb(148, 163, 184)),
                );
                let r2 = ui.add(
                    egui::DragValue::new(&mut max_mi)
                        .speed(0.25)
                        .range(0.5..=30.0)
                        .suffix(" mi"),
                );
                if r1.changed() || r2.changed() {
                    let lo = min_mi.clamp(0.0, 29.5);
                    let hi = max_mi.max(lo + 0.5).min(50.0);
                    actions.set_hike_distance_range = Some(HikeDistanceRange {
                        min_mi: lo,
                        max_mi: hi,
                    });
                }
            });
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 3.5;
                ui.label(
                    egui::RichText::new("Pace:")
                        .size(9.3)
                        .color(Color32::from_rgb(148, 163, 184)),
                );
                for pace in [HikingPace::Slow, HikingPace::Standard, HikingPace::Fast] {
                    if pill_button(ui, pace.label(), hc.hiking_pace == pace)
                        .on_hover_text(format!(
                            "{} ({}) — recalculates Leave TH, Back at TH & Headlamp warnings",
                            pace.label(),
                            pace.mph_hint()
                        ))
                        .clicked()
                    {
                        actions.set_hiking_pace = Some(pace);
                    }
                }
            });
        });
    ui.add_space(3.0);

    // Conditions-Ranked Recommendations (auto-expanded when a mile range like 3-5 mi is active!)
    if !hc.hike_distance_range.is_any() {
        let heading = format!(
            "BEST {} HIKES FOR CONDITIONS ({})",
            hc.hike_distance_range.label().to_uppercase(),
            hc.hidden_gems.len()
        );
        ui.label(
            egui::RichText::new(heading)
                .strong()
                .size(10.0)
                .color(Color32::from_rgb(253, 224, 71)),
        );
        if hc.hidden_gems.is_empty() {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    egui::RichText::new(format!(
                        "No discovered trails in {} here yet.",
                        hc.hike_distance_range.label()
                    ))
                    .size(10.2)
                    .color(Color32::from_rgb(148, 163, 184)),
                );
                if pill_button(ui, "Show Any Distance", false).clicked() {
                    actions.set_hike_distance_range = Some(HikeDistanceRange::ANY);
                }
            });
        } else {
            ui.vertical(|ui| {
                draw_hidden_gems_section(ui, hud, hc.hidden_gems, actions);
            });
        }
        ui.add_space(3.0);
    } else if !hc.hidden_gems.is_empty() {
        ui.collapsing("Where to Stand for This Light (3D Vantage Solver)", |ui| {
            draw_hidden_gems_section(ui, hud, hc.hidden_gems, actions);
        });
        ui.add_space(2.0);
    }

    draw_trail_spectrum_legend(ui);
    ui.add_space(3.0);

    // Light Category filter pills
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(4.0, 3.0);
        for (f, lbl) in [
            (TrailLightFilter::All, "All Light"),
            (TrailLightFilter::Alpenglow, "Front-Lit"),
            (TrailLightFilter::Split, "Side-Lit"),
            (TrailLightFilter::Backlit, "Backlit"),
        ] {
            if pill_button(ui, lbl, hud.trail_light_filter == f).clicked() {
                hud.trail_light_filter = f;
            }
        }
    });

    // Crowd Tier filter pills
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(4.0, 3.0);
        for (f, lbl) in [
            (TrailCrowdFilter::All, "All Crowds"),
            (TrailCrowdFilter::QuietGems, "Quiet Gems"),
            (TrailCrowdFilter::LowCrowd, "Low-Crowd"),
        ] {
            if pill_button(ui, lbl, hud.trail_crowd_filter == f).clicked() {
                hud.trail_crowd_filter = f;
            }
        }
    });

    ui.add_space(4.0);
    let mut filtered: Vec<&PhotoTrail> = hc
        .trails
        .iter()
        .filter(|tr| hc.hike_distance_range.contains_round_trip(tr.distance_mi))
        .filter(|tr| match hud.trail_light_filter {
            TrailLightFilter::All => true,
            TrailLightFilter::Alpenglow => tr.light_category == LightCategory::Alpenglow,
            TrailLightFilter::Split => tr.light_category == LightCategory::Split,
            TrailLightFilter::Backlit => tr.light_category == LightCategory::Backlit,
        })
        .filter(|tr| match hud.trail_crowd_filter {
            TrailCrowdFilter::All => true,
            TrailCrowdFilter::QuietGems => tr.crowd_tier == CrowdTier::QuietGem,
            TrailCrowdFilter::LowCrowd => {
                matches!(tr.crowd_tier, CrowdTier::QuietGem | CrowdTier::LowCrowd)
            }
        })
        .collect();

    // Sort matching trails by live/forecast conditions suitability: 3D visibility * lighting bonus
    filtered.sort_by(|a, b| {
        let light_w = |cat: LightCategory| match cat {
            LightCategory::Alpenglow => 1.0_f32,
            LightCategory::Split => 0.88,
            LightCategory::Backlit => 0.72,
            LightCategory::Shadowed => 0.45,
        };
        let sa = (0.35 + 0.65 * a.max_visibility) * light_w(a.light_category);
        let sb = (0.35 + 0.65 * b.max_visibility) * light_w(b.light_category);
        sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
    });

    if filtered.is_empty() {
        ui.label(
            egui::RichText::new(if hc.trails_loading {
                "Discovering official USGS & park trails..."
            } else {
                "No trails match this distance/light filter — try 'Any' or click any ridge to stand there!"
            })
            .size(11.0)
            .color(Color32::LIGHT_GRAY),
        );
    } else {
        ui.vertical(|ui| {
                for tr in filtered {
                    let rc = tr.ribbon_color();
                    let dot_col = Color32::from_rgb(
                        (rc[0] * 255.0) as u8,
                        (rc[1] * 255.0) as u8,
                        (rc[2] * 255.0) as u8,
                    );
                    let vis_pct = (tr.max_visibility * 100.0).round() as u32;
                    let paced_min = tr.paced_hike_minutes(hc.hiking_pace);
                    let is_sel = hc
                        .selected_trail_profile
                        .is_some_and(|p| p.trail_name == tr.name);
                    Frame::NONE
                        .fill(Color32::from_rgba_unmultiplied(30, 41, 59, 150))
                        .stroke(Stroke::new(
                            if is_sel { 1.2 } else { 0.8 },
                            if is_sel {
                                Color32::from_rgb(253, 224, 71)
                            } else {
                                Color32::from_rgba_unmultiplied(148, 163, 184, 42)
                            },
                        ))
                        .corner_radius(CornerRadius::same(7))
                        .inner_margin(Margin::symmetric(8, 6))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                let (dr, _) =
                                    ui.allocate_exact_size(Vec2::splat(10.0), egui::Sense::hover());
                                ui.painter().circle_filled(dr.center(), 4.5, dot_col);
                                ui.vertical(|ui| {
                                    ui.label(
                                        egui::RichText::new(&tr.name)
                                            .strong()
                                            .size(11.5)
                                            .color(Color32::from_rgb(248, 250, 252)),
                                    );
                                    let lamp = if tr.headlamp_needed { " · Headlamp" } else { "" };
                                    let vis_s = if tr.vertex_visibility.is_empty() {
                                        String::new()
                                    } else if vis_pct >= 20 {
                                        format!(" · View {}%", vis_pct)
                                    } else {
                                        " · Blocked".to_string()
                                    };
                                    ui.label(
                                        egui::RichText::new(format!(
                                            "{:.1} mi · +{} ft · ~{}m ({}){}{} · [{}]",
                                            tr.distance_mi,
                                            tr.gain_ft,
                                            paced_min,
                                            hc.hiking_pace.label(),
                                            vis_s,
                                            lamp,
                                            tr.source_tag
                                        ))
                                        .size(10.0)
                                        .color(Color32::from_rgb(148, 163, 184)),
                                    );
                                    ui.label(
                                        egui::RichText::new(format!(
                                            "{} · {} · {}",
                                            tr.light_label(),
                                            tr.crowd_label(),
                                            tr.best_light
                                        ))
                                        .size(10.2)
                                        .color(dot_col),
                                    );
                                    for n in &tr.nudges {
                                        ui.label(
                                            egui::RichText::new(format!("Tip: {}", n))
                                                .size(9.8)
                                                .color(Color32::from_rgb(253, 224, 71)),
                                        );
                                    }
                                });
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if icon_pill_button(ui, UiIcon::Camera, "View", false)
                                            .clicked()
                                        {
                                            actions.jump_to_trail_vantage =
                                                Some((tr.vantage_lat, tr.vantage_lon));
                                        }
                                        if pill_button(ui, "Profile", is_sel)
                                            .on_hover_text(
                                                "Show mile-by-mile elevation, Fog/Snow line, 3D highlight & .gpx export",
                                            )
                                            .clicked()
                                        {
                                            actions.select_trail = Some(tr.name.clone());
                                        }
                                    },
                                );
                            });
                        });
                    ui.add_space(4.0);
                }
            });
    }
}

fn draw_shots_and_packs_tab(
    ui: &mut egui::Ui,
    hud: &mut HudState,
    hc: &HudContext<'_>,
    actions: &mut HudActions,
) {
    ui.vertical(|ui| {
            // Section 1: Saved O -> T Photo Compositions
            ui.label(
                egui::RichText::new("SAVED SHOTS (O → T COMPOSITIONS)")
                    .strong()
                    .size(10.0)
                    .color(Color32::from_rgb(125, 211, 252)),
            );
            ui.add_space(2.5);
            if let Some(cone) = hc.composition_cone {
                Frame::NONE
                    .fill(Color32::from_rgba_unmultiplied(15, 23, 42, 195))
                    .stroke(Stroke::new(
                        0.85,
                        Color32::from_rgba_unmultiplied(56, 189, 248, 120),
                    ))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(Margin::symmetric(8, 6))
                    .show(ui, |ui| {
                        ui.label(
                            egui::RichText::new(format!(
                                "Active Shot: {} · {:.0}mm · {} {}",
                                hc.active_name,
                                cone.focal_mm,
                                hc.date_str,
                                fmt_hour_hhmm(*hc.local_hour)
                            ))
                            .size(10.0)
                            .color(Color32::from_rgb(226, 232, 240)),
                        );
                        ui.add_space(3.0);
                        ui.horizontal(|ui| {
                            let resp = ui.add(
                                egui::TextEdit::singleline(&mut hud.shot_name_draft)
                                    .desired_width(210.0)
                                    .hint_text("Name shot (e.g. Half Dome Alpenglow)"),
                            );
                            let enter =
                                resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                            if icon_pill_button(ui, UiIcon::Pin, "Save Shot", true).clicked()
                                || enter
                            {
                                let name = if hud.shot_name_draft.trim().is_empty() {
                                    format!(
                                        "{} {:.0}mm {}",
                                        hc.active_name,
                                        cone.focal_mm,
                                        fmt_hour_hhmm(*hc.local_hour)
                                    )
                                } else {
                                    hud.shot_name_draft.trim().to_string()
                                };
                                actions.save_current_shot = Some(name);
                                hud.shot_name_draft.clear();
                            }
                        });
                    });
            } else {
                ui.label(
                    egui::RichText::new(
                        "Click any two spots in Compose mode (O → T) to pin a shot, then save it here for instant offline recall.",
                    )
                    .size(10.0)
                    .color(Color32::from_rgb(148, 163, 184)),
                );
            }

            ui.add_space(5.0);
            if hc.saved_shots.is_empty() {
                ui.label(
                    egui::RichText::new("No saved shots yet.")
                        .size(10.5)
                        .color(Color32::from_rgb(148, 163, 184)),
                );
            } else {
                for shot in hc.saved_shots {
                    Frame::NONE
                        .fill(Color32::from_rgba_unmultiplied(30, 41, 59, 160))
                        .stroke(Stroke::new(
                            0.8,
                            Color32::from_rgba_unmultiplied(148, 163, 184, 48),
                        ))
                        .corner_radius(CornerRadius::same(7))
                        .inner_margin(Margin::symmetric(8, 5))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.vertical(|ui| {
                                    ui.label(
                                        egui::RichText::new(&shot.name)
                                            .strong()
                                            .size(11.0)
                                            .color(Color32::from_rgb(248, 250, 252)),
                                    );
                                    ui.label(
                                        egui::RichText::new(format!(
                                            "{} · {} {} · {:.0}mm",
                                            shot.location_name,
                                            shot.date_str,
                                            fmt_hour_hhmm(shot.local_hour),
                                            shot.focal_mm
                                        ))
                                        .size(9.6)
                                        .color(Color32::from_rgb(148, 163, 184)),
                                    );
                                });
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if pill_button(ui, "×", false)
                                            .on_hover_text("Delete saved shot")
                                            .clicked()
                                        {
                                            actions.delete_saved_shot = Some(shot.id.clone());
                                        }
                                        if icon_pill_button(ui, UiIcon::Camera, "Load", true)
                                            .on_hover_text(
                                                "Jump to this location, date, time & exact O → T camera framing",
                                            )
                                            .clicked()
                                        {
                                            actions.load_saved_shot = Some(shot.clone());
                                        }
                                    },
                                );
                            });
                        });
                    ui.add_space(3.0);
                }
            }

            // Section 2: Self-Contained Offline Trip Packs
            ui.add_space(8.0);
            ui.separator();
            ui.add_space(4.0);
            ui.label(
                egui::RichText::new("OFFLINE TRIP PACKS (ZERO-SIGNAL READY)")
                    .strong()
                    .size(10.0)
                    .color(Color32::from_rgb(52, 211, 153)),
            );
            ui.label(
                egui::RichText::new(
                    "Packages 25 km 3D DEM + imagery tiles, discovered trails, latest 3-day weather forecast & your saved shots for backcountry airplane mode.",
                )
                .size(9.6)
                .color(Color32::from_rgb(148, 163, 184)),
            );
            ui.add_space(3.0);
            ui.horizontal(|ui| {
                if icon_pill_button(
                    ui,
                    UiIcon::Document,
                    "Save Offline Trip Pack",
                    !hc.offline_pack_saving,
                )
                .clicked()
                    && !hc.offline_pack_saving
                {
                    actions.save_offline_pack = true;
                }
                if hc.offline_pack_saving {
                    ui.spinner();
                }
            });
            if let Some(st) = hc.offline_pack_status {
                ui.label(
                    egui::RichText::new(st)
                        .size(9.8)
                        .color(Color32::from_rgb(52, 211, 153)),
                );
            }
            ui.add_space(4.0);
            if hc.offline_packs.is_empty() {
                ui.label(
                    egui::RichText::new("No offline trip packs downloaded yet.")
                        .size(10.2)
                        .color(Color32::from_rgb(148, 163, 184)),
                );
            } else {
                for pk in hc.offline_packs {
                    let mb = pk.bytes_on_disk as f64 / (1024.0 * 1024.0);
                    let fc_tag = if pk.forecast_cached_utc.is_some() {
                        " · 3d Forecast"
                    } else {
                        ""
                    };
                    Frame::NONE
                        .fill(Color32::from_rgba_unmultiplied(15, 23, 42, 195))
                        .stroke(Stroke::new(
                            0.8,
                            Color32::from_rgba_unmultiplied(52, 211, 153, 75),
                        ))
                        .corner_radius(CornerRadius::same(7))
                        .inner_margin(Margin::symmetric(8, 5))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.vertical(|ui| {
                                    ui.label(
                                        egui::RichText::new(&pk.name)
                                            .strong()
                                            .size(11.0)
                                            .color(Color32::from_rgb(248, 250, 252)),
                                    );
                                    ui.label(
                                        egui::RichText::new(format!(
                                            "{:.1} MB · {} tiles · {} trails · {} shots{}",
                                            mb,
                                            pk.tile_count,
                                            pk.trail_count,
                                            pk.saved_shot_count,
                                            fc_tag
                                        ))
                                        .size(9.4)
                                        .color(Color32::from_rgb(167, 243, 208)),
                                    );
                                });
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if icon_pill_button(ui, UiIcon::Mountain, "Open Offline", true)
                                            .on_hover_text(
                                                "Restore cached DEM, trails, forecast & shots without internet",
                                            )
                                            .clicked()
                                        {
                                            actions.load_offline_pack = Some(pk.clone());
                                        }
                                    },
                                );
                            });
                        });
                    ui.add_space(3.0);
                }
            }
        });
}

fn draw_hunt_tab(
    ui: &mut egui::Ui,
    hud: &mut HudState,
    hc: &HudContext<'_>,
    actions: &mut HudActions,
) {
    ui.horizontal(|ui| {
        for phase in [HuntPhase::Sunrise, HuntPhase::Sunset] {
            let (ic, lbl) = match phase {
                HuntPhase::Sunrise => (UiIcon::Sunrise, "Sunrise"),
                HuntPhase::Sunset => (UiIcon::Sunset, "Sunset"),
            };
            if icon_pill_button(ui, ic, lbl, hud.hunt_phase == phase).clicked() {
                hud.hunt_phase = phase;
                actions.run_hunt = true;
            }
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if icon_pill_button(ui, UiIcon::Search, "Hunt Now", true).clicked() {
                actions.run_hunt = true;
            }
            if hc.hunt_loading {
                ui.spinner();
            }
        });
    });

    ui.add_space(3.0);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(4.0, 3.0);
        for miles in [75u32, 150, 300] {
            let sc = HuntScope::RadiusMiles(miles);
            if pill_button(ui, &format!("{} mi", miles), hud.hunt_scope == sc).clicked() {
                hud.hunt_scope = sc;
                actions.run_hunt = true;
            }
        }
        for reg in [
            HuntRegion::BayArea,
            HuntRegion::Sierra,
            HuntRegion::Tetons,
            HuntRegion::Cascades,
            HuntRegion::Southwest,
        ] {
            let sc = HuntScope::Region(reg);
            let short = match reg {
                HuntRegion::BayArea => "Bay Area",
                HuntRegion::Sierra => "Sierra",
                HuntRegion::Tetons => "Tetons",
                HuntRegion::Cascades => "Cascades",
                HuntRegion::Southwest => "Southwest",
            };
            if pill_button(ui, short, hud.hunt_scope == sc).clicked() {
                hud.hunt_scope = sc;
                actions.run_hunt = true;
            }
        }
    });

    ui.add_space(3.0);
    // Hike Effort Filter synced with Trails tab (`Any | 0–2 | 3–5 | 5–10 | 10+ mi`)
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(3.5, 2.5);
        ui.label(
            egui::RichText::new("Hike:")
                .size(9.4)
                .color(Color32::from_rgb(148, 163, 184)),
        );
        for (preset, lbl) in [
            (HikeDistanceRange::ANY, "Any"),
            (HikeDistanceRange::SHORT_0_2, "0–2 mi"),
            (HikeDistanceRange::MID_3_5, "3–5 mi"),
            (HikeDistanceRange::LONG_5_10, "5–10 mi"),
            (HikeDistanceRange::EPIC_10_PLUS, "10+ mi"),
        ] {
            let active = (hc.hike_distance_range.min_mi - preset.min_mi).abs() < 0.05
                && (hc.hike_distance_range.max_mi - preset.max_mi).abs() < 0.05;
            if pill_button(ui, lbl, active)
                .on_hover_text("Filter regional hunt destinations by signature photo hike length")
                .clicked()
            {
                actions.set_hike_distance_range = Some(preset);
            }
        }
    });

    ui.add_space(3.0);
    // Target Light Archetype Filter (`Any | Gold | Storm | Softbox | Mist | Scrim`)
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(3.5, 2.5);
        ui.label(
            egui::RichText::new("Light:")
                .size(9.4)
                .color(Color32::from_rgb(148, 163, 184)),
        );
        for (arch_opt, lbl) in [
            (None, "Any"),
            (Some(LightArchetypeId::FilteredGold), "Gold"),
            (Some(LightArchetypeId::ClearingStorm), "Storm"),
            (Some(LightArchetypeId::GiantSoftbox), "Softbox"),
            (Some(LightArchetypeId::AtmosphericDiffusion), "Mist"),
            (Some(LightArchetypeId::HighThinVeil), "Scrim"),
        ] {
            let active = hud.hunt_target_archetype == arch_opt;
            if pill_button(ui, lbl, active)
                .on_hover_text(
                    arch_opt
                        .map(|a| format!("Rank destinations for {} ({})", a.label(), a.subtitle()))
                        .unwrap_or_else(|| "Rank destinations by overall golden-hour score".into()),
                )
                .clicked()
            {
                hud.hunt_target_archetype = arch_opt;
                actions.run_hunt = true;
            }
        }
    });

    ui.add_space(4.0);
    if let Some(err) = hc.hunt_error {
        ui.horizontal(|ui| {
            draw_icon(ui, UiIcon::Warning, 13.0);
            ui.label(
                egui::RichText::new(err)
                    .size(11.0)
                    .color(Color32::from_rgb(252, 165, 165)),
            );
        });
    }

    if let Some(rep) = hc.hunt_report {
        let matched: Vec<_> = rep
            .spots
            .iter()
            .filter(|s| {
                hc.hike_distance_range.is_any()
                    || s.signature_hike_rt_mi <= 0.05
                    || hc
                        .hike_distance_range
                        .contains_round_trip(s.signature_hike_rt_mi)
            })
            .collect();
        let arch_hdr = rep
            .target_archetype
            .map(|a| format!(" · Hunting {}", a.label()))
            .unwrap_or_default();
        ui.label(
            egui::RichText::new(format!(
                "{} · {}{} ({} · {} matches · {} ms)",
                rep.scope_label,
                rep.phase.label(),
                arch_hdr,
                rep.date_str,
                matched.len(),
                rep.fetch_ms
            ))
            .size(10.5)
            .color(Color32::from_rgb(148, 163, 184)),
        );
        ui.add_space(4.0);
        if matched.is_empty() {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    egui::RichText::new(format!(
                        "No hunt spots match {} in this region.",
                        hc.hike_distance_range.label()
                    ))
                    .size(10.5)
                    .color(Color32::from_rgb(148, 163, 184)),
                );
                if pill_button(ui, "Show Any Hike", false).clicked() {
                    actions.set_hike_distance_range = Some(HikeDistanceRange::ANY);
                }
            });
        } else {
            ui.vertical(|ui| {
                for (idx, spot) in matched.iter().enumerate() {
                    let score_col = if spot.score >= 74.0 {
                        Color32::from_rgb(52, 211, 153)
                    } else if spot.score >= 52.0 {
                        Color32::from_rgb(251, 191, 36)
                    } else {
                        Color32::from_rgb(248, 113, 113)
                    };
                    Frame::NONE
                        .fill(Color32::from_rgba_unmultiplied(30, 41, 59, 150))
                        .stroke(Stroke::new(0.8, score_col.gamma_multiply(0.55)))
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(Margin::symmetric(8, 6))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(
                                    egui::RichText::new(format!("#{} {}", idx + 1, spot.name))
                                        .strong()
                                        .size(11.8)
                                        .color(Color32::from_rgb(248, 250, 252)),
                                );
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if pill_button(ui, "Jump", false).clicked() {
                                            actions.jump_to_hunt_spot = Some((
                                                spot.name.clone(),
                                                spot.state.clone(),
                                                spot.lat,
                                                spot.lon,
                                                spot.target_hour_local,
                                            ));
                                        }
                                        ui.label(
                                            egui::RichText::new(format!("{:.0}", spot.score))
                                                .strong()
                                                .size(13.5)
                                                .color(score_col),
                                        );
                                    },
                                );
                            });
                            ui.label(
                                egui::RichText::new(format!(
                                    "{} · {:.0}°F · {:.0}% cld · {:.0}% precip · {:.0} mph · {:.0} mi away",
                                    spot.phenomenon,
                                    spot.temp_f,
                                    spot.cloud_pct,
                                    spot.precip_prob_pct,
                                    spot.wind_mph,
                                    spot.distance_miles
                                ))
                                .size(10.3)
                                .color(score_col),
                            );
                            if spot.dominant_archetype.is_some()
                                || spot.corridor_gate_open_pct > 0.0
                                || spot.aod_550 >= 0.22
                                || spot.active_alert.is_some()
                            {
                                ui.horizontal_wrapped(|ui| {
                                    ui.spacing_mut().item_spacing = Vec2::new(5.0, 2.0);
                                    if let Some(badge_arch) = rep
                                        .target_archetype
                                        .or(spot.dominant_archetype)
                                    {
                                        let badge_pct = spot
                                            .archetype_scores
                                            .iter()
                                            .find(|(id, _)| *id == badge_arch)
                                            .map(|(_, p)| *p)
                                            .unwrap_or(spot.dominant_archetype_pct);
                                        let [ar, ag, ab] = badge_arch.rgb_accent();
                                        let a_col = Color32::from_rgb(ar, ag, ab);
                                        Frame::NONE
                                            .fill(Color32::from_rgba_unmultiplied(ar, ag, ab, 34))
                                            .stroke(Stroke::new(0.6, a_col.gamma_multiply(0.7)))
                                            .corner_radius(CornerRadius::same(4))
                                            .inner_margin(Margin::symmetric(5, 1))
                                            .show(ui, |ui| {
                                                ui.label(
                                                    egui::RichText::new(format!(
                                                        "{} {}%",
                                                        badge_arch.label(),
                                                        badge_pct
                                                    ))
                                                    .strong()
                                                    .size(8.8)
                                                    .color(a_col),
                                                );
                                            });
                                    }
                                    if spot.corridor_gate_open_pct > 0.0 {
                                        let g_col = if spot.corridor_gate_open_pct >= 62.0 {
                                            Color32::from_rgb(52, 211, 153)
                                        } else if spot.corridor_gate_open_pct >= 35.0 {
                                            Color32::from_rgb(251, 191, 36)
                                        } else {
                                            Color32::from_rgb(148, 163, 184)
                                        };
                                        Frame::NONE
                                            .fill(Color32::from_rgba_unmultiplied(15, 23, 42, 175))
                                            .stroke(Stroke::new(0.6, g_col.gamma_multiply(0.6)))
                                            .corner_radius(CornerRadius::same(4))
                                            .inner_margin(Margin::symmetric(5, 1))
                                            .show(ui, |ui| {
                                                ui.label(
                                                    egui::RichText::new(format!(
                                                        "Gate {:.0}%",
                                                        spot.corridor_gate_open_pct
                                                    ))
                                                    .strong()
                                                    .size(8.8)
                                                    .color(g_col),
                                                );
                                            });
                                    }
                                    if spot.aod_550 >= 0.22 {
                                        let is_heavy = spot.aod_550 >= 0.55;
                                        let (bg, fg, lbl) = if is_heavy {
                                            (
                                                Color32::from_rgba_unmultiplied(185, 28, 28, 110),
                                                Color32::from_rgb(254, 202, 202),
                                                format!("Heavy Smoke AOD {:.2}", spot.aod_550),
                                            )
                                        } else {
                                            (
                                                Color32::from_rgba_unmultiplied(180, 83, 9, 100),
                                                Color32::from_rgb(253, 230, 138),
                                                format!("Smoke/Haze AOD {:.2}", spot.aod_550),
                                            )
                                        };
                                        Frame::NONE
                                            .fill(bg)
                                            .stroke(Stroke::new(0.6, fg.gamma_multiply(0.6)))
                                            .corner_radius(CornerRadius::same(4))
                                            .inner_margin(Margin::symmetric(5, 1))
                                            .show(ui, |ui| {
                                                ui.label(
                                                    egui::RichText::new(lbl)
                                                        .strong()
                                                        .size(8.8)
                                                        .color(fg),
                                                );
                                            });
                                    }
                                    if let Some(ref alert) = spot.active_alert {
                                        Frame::NONE
                                            .fill(Color32::from_rgba_unmultiplied(185, 28, 28, 125))
                                            .stroke(Stroke::new(
                                                0.7,
                                                Color32::from_rgb(248, 113, 113),
                                            ))
                                            .corner_radius(CornerRadius::same(4))
                                            .inner_margin(Margin::symmetric(5, 1))
                                            .show(ui, |ui| {
                                                ui.label(
                                                    egui::RichText::new(format!("NWS: {}", alert))
                                                        .strong()
                                                        .size(8.8)
                                                        .color(Color32::from_rgb(254, 226, 226)),
                                                );
                                            });
                                    }
                                });
                            }
                            if !spot.signature_hike_name.is_empty()
                                && spot.signature_hike_rt_mi > 0.05
                            {
                                ui.label(
                                    egui::RichText::new(format!(
                                        "Hike: {} · {:.1} mi RT · +{} ft",
                                        spot.signature_hike_name,
                                        spot.signature_hike_rt_mi,
                                        spot.signature_gain_ft
                                    ))
                                    .size(9.8)
                                    .color(Color32::from_rgb(125, 211, 252)),
                                );
                            }
                            ui.label(
                                egui::RichText::new(&spot.causal_note)
                                    .size(10.2)
                                    .color(Color32::from_rgb(203, 213, 225)),
                            );
                        });
                    ui.add_space(4.0);
                }
            });
        }
    } else if !hc.hunt_loading {
        ui.label(
            egui::RichText::new("Click 'Hunt Now' to rank the best sunrise/sunset spots nearby in one batched forecast pass.")
                .size(11.5)
                .color(Color32::LIGHT_GRAY),
        );
    }
}

fn draw_astro_tab(ui: &mut egui::Ui, hc: &HudContext<'_>, actions: &mut HudActions) {
    ui.horizontal(|ui| {
        draw_icon(ui, UiIcon::Moon, 14.0);
        ui.label(
            egui::RichText::new("Tonight's Astro & Annual Solar Calendar")
                .strong()
                .size(12.0)
                .color(Color32::from_rgb(248, 250, 252)),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if icon_pill_button(ui, UiIcon::Refresh, "Recompute", false).clicked() {
                actions.request_astro_calendar = true;
            }
            if pill_button(ui, "Preview Sky", hc.sun_el_deg < -10.0)
                .on_hover_text("Jump to tonight's peak dark-sky Milky Way hour and tilt up into the night sky")
                .clicked()
            {
                actions.jump_milky_way = true;
            }
            if hc.astro_loading {
                ui.spinner();
            }
        });
    });

    ui.add_space(4.0);
    if let Some(rep) = hc.astro_report {
        let a = &rep.astro_night;
        ui.vertical(|ui| {
            Frame::NONE
                .fill(Color32::from_rgba_unmultiplied(30, 41, 59, 155))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::symmetric(8, 7))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        draw_icon(ui, UiIcon::Moon, 14.0);
                        ui.label(
                            egui::RichText::new(format!(
                                "{} ({:.0}% illuminated)",
                                a.moon_phase_name, a.moon_illumination_pct
                            ))
                            .strong()
                            .size(12.0)
                            .color(Color32::from_rgb(254, 240, 138)),
                        );
                    });
                    ui.label(
                        egui::RichText::new(format!(
                            "Astro Dark: {} - {}",
                            a.astronomical_dusk_local, a.astronomical_dawn_local
                        ))
                        .size(11.0)
                        .color(Color32::from_rgb(226, 232, 240)),
                    );
                    let mr = a.terrain_moonrise_local.as_deref().unwrap_or("--");
                    let ms = a.terrain_moonset_local.as_deref().unwrap_or("--");
                    let lead = a
                        .terrain_moonset_lead_minutes
                        .map(|m| format!(" ({}m early behind ridge)", m))
                        .unwrap_or_default();
                    ui.label(
                        egui::RichText::new(format!("3D Ridge Moonrise {} · Moonset {}{}", mr, ms, lead))
                            .size(10.5)
                            .color(Color32::from_rgb(186, 230, 253)),
                    );
                    if let Some(ref dark_win) = a.shadowed_dark_sky_window_local {
                        ui.label(
                            egui::RichText::new(format!(
                                "True Dark Sky: {} ({} min)",
                                dark_win, a.shadowed_dark_sky_duration_minutes
                            ))
                            .size(11.0)
                            .color(Color32::from_rgb(52, 211, 153)),
                        );
                    }
                    let mw = if a.galactic_core_visible {
                        format!(
                            "Galactic Core Visible: {}",
                            a.galactic_core_window_local.as_deref().unwrap_or("Tonight")
                        )
                    } else {
                        "Galactic Core below horizon tonight".to_string()
                    };
                    ui.label(
                        egui::RichText::new(mw)
                            .size(11.0)
                            .color(Color32::from_rgb(196, 181, 253)),
                    );
                });

            ui.add_space(7.0);
            ui.label(
                egui::RichText::new(format!(
                    "ANNUAL SOLAR NOTCH ALIGNMENTS ({} · {} terrain notches — click date to preview)",
                    rep.year, rep.notches_detected
                ))
                .strong()
                .size(10.0)
                .color(Color32::from_rgb(148, 163, 184)),
            );
            ui.add_space(3.0);

            if rep.annual_alignments.is_empty() {
                ui.label(
                    egui::RichText::new("No deep horizon notches detected from center pin — open terrain horizon!")
                        .size(11.0)
                        .color(Color32::LIGHT_GRAY),
                );
            } else {
                for entry in rep.annual_alignments.iter().take(24) {
                    let lbl = format!(
                        "{} · {} {} · Az {:.0}° / El {:.1}°",
                        entry.date_str,
                        entry.phase,
                        entry.peak_local_time,
                        entry.sun_azimuth_deg,
                        entry.sun_elevation_deg
                    );
                    let active = entry.date_str == hc.date_str;
                    if pill_button(ui, &lbl, active).clicked() {
                        actions.switch_date = Some(entry.date_str.clone());
                    }
                }
            }
        });
    } else if hc.astro_loading {
        ui.label("Scanning 360° 3D DEM horizon profile & lunar ephemeris...");
    } else {
        ui.label("Click Recompute to scan horizon notches and tonight's Milky Way windows.");
    }
}

fn draw_webcams_tab(ui: &mut egui::Ui, hc: &HudContext<'_>, actions: &mut HudActions) {
    ui.horizontal(|ui| {
        draw_icon(ui, UiIcon::Camera, 14.0);
        ui.label(
            egui::RichText::new("Live Mountain Webcams (ALERTCA & PhenoCam)")
                .strong()
                .size(11.5)
                .color(Color32::from_rgb(248, 250, 252)),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if icon_pill_button(ui, UiIcon::Refresh, "", false).clicked() {
                actions.request_webcams = true;
            }
            if hc.webcams_loading {
                ui.spinner();
            }
        });
    });

    if let Some(err) = hc.webcam_error {
        ui.horizontal(|ui| {
            draw_icon(ui, UiIcon::Warning, 13.0);
            ui.label(
                egui::RichText::new(err)
                    .size(11.0)
                    .color(Color32::from_rgb(252, 165, 165)),
            );
        });
    }

    if !hc.webcams.is_empty() {
        ui.add_space(3.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(4.0, 3.0);
            for (idx, cam) in hc.webcams.iter().enumerate() {
                let short_name: String = cam.name.chars().take(20).collect();
                let lbl = format!("{} ({:.0}km)", short_name, cam.distance_km);
                if pill_button(ui, &lbl, idx == hc.selected_webcam_idx).clicked() {
                    actions.select_webcam_idx = Some(idx);
                }
            }
        });
    }

    ui.add_space(5.0);
    if let (Some(frame), Some(tex)) = (hc.webcam_frame, hc.webcam_texture) {
        let w = 352.0_f32;
        let aspect = frame.width as f32 / frame.height.max(1) as f32;
        let h = (w / aspect).clamp(140.0, 240.0);
        ui.image(egui::load::SizedTexture::new(tex.id(), Vec2::new(w, h)));
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new(format!(
                    "{} · {} ({:.0} ft)",
                    frame.camera.source,
                    frame.camera.name,
                    frame.camera.elevation_m * 3.28084
                ))
                .strong()
                .size(11.0)
                .color(Color32::from_rgb(248, 250, 252)),
            );
        });
        ui.label(
            egui::RichText::new(format!(
                "Empirical Sky: {} · Alpenglow {:.0}/100 · R/B {:.2}",
                frame.metrics.sky_label,
                frame.metrics.empirical_alpenglow_score,
                frame.metrics.rb_warmth
            ))
            .size(11.0)
            .color(Color32::from_rgb(253, 224, 71)),
        );
        ui.add_space(4.0);
        if icon_pill_button(ui, UiIcon::Camera, "Snap 3D Camera to Webcam Pose", true).clicked() {
            actions.snap_camera_to_webcam = Some(frame.camera.clone());
        }
    } else if hc.webcams_loading {
        ui.label("Fetching nearest live mountain webcam feed...");
    } else if hc.webcams.is_empty() {
        ui.label(
            egui::RichText::new("No ALERTCalifornia or PhenoCam feeds found within 90 km of this coordinate.")
                .size(11.0)
                .color(Color32::LIGHT_GRAY),
        );
    }
}

/// Renders the live NOAA GOES-18 / GOES-19 Satellite Corridor Radar (`±180 km` around target)
/// with 50/100/150 km range circles, golden 0->140 km solar horizon corridor ray, cloud motion
/// velocity arrow, and detected offshore cloud/clearing edge marker!
fn draw_goes_corridor_radar(
    ui: &mut egui::Ui,
    goes: &GoesNowcastReport,
    radar_tex: Option<&egui::TextureHandle>,
    sun_az_deg: f32,
    compact: bool,
) {
    Frame::NONE
        .fill(Color32::from_rgba_unmultiplied(15, 23, 42, 195))
        .stroke(Stroke::new(
            0.9,
            Color32::from_rgba_unmultiplied(34, 211, 238, 86),
        ))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(8, 6))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(format!(
                        "{} CORRIDOR RADAR (±{:.0} km)",
                        goes.satellite.short_name(),
                        GOES_HALF_SPAN_KM
                    ))
                    .strong()
                    .size(9.5)
                    .color(Color32::from_rgb(34, 211, 238)),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        egui::RichText::new(format!(
                            "Gate {:.0}% · w={:.0}%",
                            goes.gate_transmittance_pct,
                            goes.fusion_weight * 100.0
                        ))
                        .size(9.2)
                        .color(Color32::from_rgb(253, 224, 71)),
                    );
                });
            });
            ui.add_space(3.0);

            let map_px = if compact { 124.0 } else { 188.0 };
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                let (rect, _) = ui.allocate_exact_size(Vec2::splat(map_px), egui::Sense::hover());
                let p = ui.painter_at(rect);

                // 1. Live GOES-18/19 IR+Visible Cloud Texture Background
                if let Some(tex) = radar_tex {
                    p.image(
                        tex.id(),
                        rect,
                        Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(1.0, 1.0)),
                        Color32::WHITE,
                    );
                } else {
                    p.rect_filled(
                        rect,
                        CornerRadius::same(6),
                        Color32::from_rgb(11, 20, 36),
                    );
                }
                p.rect_stroke(
                    rect,
                    CornerRadius::same(6),
                    Stroke::new(0.8, Color32::from_rgba_unmultiplied(56, 189, 248, 110)),
                    egui::StrokeKind::Inside,
                );

                let c = rect.center();
                let km_to_px = (rect.width() * 0.5) / GOES_HALF_SPAN_KM;

                // 2. Range Circles (50 km, 100 km, 150 km) + Cardinal Letters
                for &r_km in &[50.0_f32, 100.0, 150.0] {
                    p.circle_stroke(
                        c,
                        r_km * km_to_px,
                        Stroke::new(0.65, Color32::from_rgba_unmultiplied(148, 163, 184, 72)),
                    );
                }
                p.text(
                    Pos2::new(c.x, rect.top() + 3.0),
                    Align2::CENTER_TOP,
                    "N",
                    egui::FontId::proportional(8.0),
                    Color32::from_rgba_unmultiplied(248, 250, 252, 170),
                );
                p.text(
                    Pos2::new(rect.left() + 3.0, c.y),
                    Align2::LEFT_CENTER,
                    "W",
                    egui::FontId::proportional(8.0),
                    Color32::from_rgba_unmultiplied(248, 250, 252, 150),
                );

                // 3. Golden 0 -> 140 km Solar Horizon Corridor Ray + 50/100 km Ticks
                let az_rad = sun_az_deg.to_radians();
                let dir_x = az_rad.sin();
                let dir_y = -az_rad.cos(); // North is Up (-y)
                let ray_end = c + Vec2::new(dir_x, dir_y) * (145.0 * km_to_px);
                p.line_segment(
                    [c, ray_end],
                    Stroke::new(1.7, Color32::from_rgba_unmultiplied(251, 191, 36, 225)),
                );
                for &tk in &[50.0_f32, 100.0] {
                    let tp = c + Vec2::new(dir_x, dir_y) * (tk * km_to_px);
                    p.circle_filled(tp, 2.0, Color32::from_rgb(253, 224, 71));
                }

                // 4. Detected Offshore Cloud / Clearing Edge Marker along Solar Ray
                if let Some(edge_km) = goes.cloud_edge_distance_km {
                    let ep = c + Vec2::new(dir_x, dir_y) * (edge_km.min(165.0) * km_to_px);
                    let edge_col = if goes.clearing_approaching == Some(true) {
                        Color32::from_rgb(52, 211, 153)
                    } else {
                        Color32::from_rgb(248, 113, 113)
                    };
                    p.circle_stroke(ep, 4.8, Stroke::new(1.4, edge_col));
                    p.circle_filled(ep, 2.0, edge_col);
                }

                // 5. Cloud-Motion Velocity Arrow (Top-Right corner of radar box)
                let m_spd = goes.motion.east_ms.hypot(goes.motion.north_ms);
                if m_spd > 0.4 {
                    let ac = Pos2::new(rect.right() - 16.0, rect.top() + 16.0);
                    let vx = goes.motion.east_ms / m_spd;
                    let vy = -goes.motion.north_ms / m_spd;
                    let tip = ac + Vec2::new(vx * 9.5, vy * 9.5);
                    p.circle_filled(ac, 11.0, Color32::from_rgba_unmultiplied(15, 23, 42, 180));
                    p.line_segment([ac, tip], Stroke::new(1.5, Color32::from_rgb(56, 189, 248)));
                    p.circle_filled(tip, 2.1, Color32::from_rgb(125, 211, 252));
                }

                // 6. Photographer Location Pin at Center
                p.circle_filled(c, 3.2, Color32::WHITE);
                p.circle_stroke(c, 3.2, Stroke::new(1.0, Color32::from_rgb(15, 23, 42)));

                // Right-side Live Satellite Metrics & Legend
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 3.0;
                    ui.label(
                        egui::RichText::new(format!(
                            "Overhead L/M/H:\n{:.0}% / {:.0}% / {:.0}%",
                            goes.overhead_low_pct, goes.overhead_mid_pct, goes.overhead_high_pct
                        ))
                        .size(9.8)
                        .color(Color32::from_rgb(226, 232, 240)),
                    );
                    let flow_src = if goes.motion.used_optical_flow {
                        "Optical Flow"
                    } else {
                        "Steering Wind"
                    };
                    ui.label(
                        egui::RichText::new(format!(
                            "Drift: {:.0} mph ({})\nFrom {:.0}° ({})",
                            goes.motion.speed_mph,
                            flow_src,
                            goes.motion.direction_from_deg,
                            compass_cardinal(goes.motion.direction_from_deg),
                        ))
                        .size(9.4)
                        .color(Color32::from_rgb(148, 163, 184)),
                    );
                    if let Some(edge_km) = goes.cloud_edge_distance_km {
                        let kind = if goes.clearing_approaching == Some(true) {
                            "Clearing edge"
                        } else {
                            "Cloud wall"
                        };
                        let eta_s = goes
                            .edge_eta_minutes
                            .map(|m| format!(" (~{}m)", m))
                            .unwrap_or_default();
                        ui.label(
                            egui::RichText::new(format!("{}: {:.0} km{}", kind, edge_km, eta_s))
                                .strong()
                                .size(9.4)
                                .color(if goes.clearing_approaching == Some(true) {
                                    Color32::from_rgb(52, 211, 153)
                                } else {
                                    Color32::from_rgb(248, 113, 113)
                                }),
                        );
                    }
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 5.0;
                        ui.label(
                            egui::RichText::new("● Low")
                                .size(8.6)
                                .color(Color32::from_rgb(129, 175, 204)),
                        );
                        ui.label(
                            egui::RichText::new("● Mid")
                                .size(8.6)
                                .color(Color32::from_rgb(175, 204, 244)),
                        );
                        ui.label(
                            egui::RichText::new("● Cirrus")
                                .size(8.6)
                                .color(Color32::from_rgb(232, 162, 235)),
                        );
                    });
                });
            });
        });
}

fn draw_raylab_tab(ui: &mut egui::Ui, hc: &HudContext<'_>) {
    ui.vertical(|ui| {
        if let Some(goes) = hc.active_goes_nowcast {
            draw_goes_corridor_radar(ui, goes, hc.goes_radar_texture, hc.sun_az_deg, false);
            ui.add_space(8.0);
        }
        ui.horizontal(|ui| {
            draw_icon(ui, UiIcon::SunRays, 14.0);
            ui.label(
                egui::RichText::new("0–380 km Solar Ray Cross-Section")
                    .strong()
                    .size(12.0)
                    .color(Color32::from_rgb(248, 250, 252)),
            );
        });
        if let Some(cs) = hc
            .weather
            .and_then(|r| r.corridor_ray.as_ref())
            .map(|c| &c.cross_section)
        {
            draw_cross_section_plot(ui, cs);
        } else {
            ui.label("Loading 0–380 km corridor raymarch...");
        }

        ui.add_space(10.0);
        ui.separator();
        ui.horizontal(|ui| {
            draw_icon(ui, UiIcon::WeatherFire, 14.0);
            ui.label(
                egui::RichText::new("Directional Sky-Dome Fire Compass")
                    .strong()
                    .size(12.0)
                    .color(Color32::from_rgb(248, 250, 252)),
            );
        });
        if let Some(sdf) = hc.weather.and_then(|r| r.sky_dome_fire.as_ref()) {
            draw_sky_dome_compass(ui, sdf, hc.sun_az_deg);
        } else {
            ui.label("Loading directional sky-dome fire...");
        }
    });
}

fn draw_scene_tab(ui: &mut egui::Ui, hc: &mut HudContext<'_>, actions: &mut HudActions) {
    ui.horizontal(|ui| {
        if pill_button(ui, "2D Map", hc.camera.mode == CameraMode::Map2D).clicked() {
            hc.camera.set_mode(CameraMode::Map2D);
        }
        if pill_button(ui, "3D Orbit", hc.camera.mode == CameraMode::Orbit).clicked() {
            hc.camera.set_mode(CameraMode::Orbit);
        }
        if pill_button(ui, "Viewfinder", hc.camera.mode == CameraMode::Viewfinder).clicked() {
            hc.camera.set_mode(CameraMode::Viewfinder);
        }
    });
    if hc.camera.mode == CameraMode::Viewfinder {
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            for fl in [14.0, 20.0, 24.0, 35.0, 50.0, 85.0, 135.0, 200.0] {
                if pill_button(
                    ui,
                    &format!("{:.0}mm", fl),
                    (hc.camera.focal_length_mm - fl).abs() < 2.0,
                )
                .clicked()
                {
                    hc.camera.focal_length_mm = fl;
                }
            }
        });
        ui.add(
            egui::Slider::new(&mut hc.camera.look_pitch_deg, -65.0..=85.0)
                .suffix("°")
                .text("Sky Pitch (tilt up to zenith)"),
        );
    } else if hc.camera.mode == CameraMode::Orbit {
        ui.add_space(3.0);
        ui.add(
            egui::Slider::new(&mut hc.camera.pitch_deg, -32.0..=84.0)
                .suffix("°")
                .text("Orbit Tilt (negative = look up into sky)"),
        );
    }

    ui.add_space(6.0);
    ui.separator();
    ui.checkbox(hc.show_volumetric_clouds, "3D Volumetric Fluid Clouds (Half-Res GPU)");
    if *hc.show_volumetric_clouds {
        ui.horizontal(|ui| {
            ui.checkbox(hc.live_wind_evolution, "Live Wind Advection");
            if icon_pill_button(ui, UiIcon::Refresh, "Reseed", false).clicked() {
                actions.rebuild_clouds = true;
            }
        });
        if let Some(tel) = hc.cloud_telemetry {
            ui.label(
                egui::RichText::new(format!(
                    "LCL {:.0} ft · Freeze {:.0} ft · Fr {:.2} · Cloud L/M/H {:.0}/{:.0}/{:.0}%",
                    tel.lcl_altitude_m * 3.28084,
                    tel.freezing_level_m * 3.28084,
                    tel.froude_number,
                    tel.low_cloud_coverage,
                    tel.mid_cloud_coverage,
                    tel.high_cirrus_coverage
                ))
                .size(10.5)
                .color(Color32::from_rgb(186, 230, 253)),
            );
        }
    }

    ui.add_space(4.0);
    ui.checkbox(hc.show_light_rays, "3D Light-Ray Vector Field & Shadow Boundaries");
    if *hc.show_light_rays {
        ui.add(egui::Slider::new(hc.light_ray_opacity, 0.25..=1.8).text("Light Ray Intensity"));
    }
    ui.add(egui::Slider::new(hc.shadow_depth, 0.7..=1.55).text("Shadow Darkness"));
    let landmark_lbl = if hc.osm_buildings_count > 0 {
        format!(
            "3D City Landmarks & Bridges ({} OSM bldgs)",
            hc.osm_buildings_count
        )
    } else {
        "3D City Landmarks & Bridges (Golden Gate / Skyline)".to_string()
    };
    ui.checkbox(hc.show_landmarks, landmark_lbl);
    ui.checkbox(hc.show_trees, "3D Instanced Conifer Forests (3D Map)");
    ui.checkbox(
        hc.viewfinder_show_trees,
        "Procedural 3D Conifers in Viewfinder (off by default)",
    );
    ui.checkbox(hc.show_trails, "3D Viewpoint & Light-Shaded Trails");
    ui.checkbox(hc.show_precip, "3D Rain & Snow Precipitation");

    ui.add_space(6.0);
    ui.separator();
    ui.label(
        egui::RichText::new("US-WIDE TILE STREAMING & OFFLINE PACKS")
            .strong()
            .size(10.0)
            .color(Color32::from_rgb(148, 163, 184)),
    );
    ui.label(
        egui::RichText::new(format!(
            "Tiles: {} · Span {:.0} km · RAM {}/{} tiles",
            hc.tile_source_label, hc.scene_span_km, hc.cached_tiles.0, hc.cached_tiles.1
        ))
        .size(10.5)
        .color(Color32::from_rgb(186, 230, 253)),
    );
    ui.label(
        egui::RichText::new(format!("API: {}", hc.api_backend_label))
            .size(10.0)
            .color(Color32::from_rgb(148, 163, 184)),
    );
    ui.horizontal(|ui| {
        if icon_pill_button(
            ui,
            UiIcon::Document,
            "Save Offline Pack (25 km)",
            !hc.offline_pack_saving,
        )
        .clicked()
            && !hc.offline_pack_saving
        {
            actions.save_offline_pack = true;
        }
        if hc.offline_pack_saving {
            ui.spinner();
        }
        if let Some(st) = hc.offline_pack_status {
            ui.label(
                egui::RichText::new(st)
                    .size(10.0)
                    .color(Color32::from_rgb(52, 211, 153)),
            );
        }
    });
    if !hc.offline_packs.is_empty() {
        ui.add_space(3.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(4.0, 3.0);
            for pk in hc.offline_packs.iter().take(6) {
                let mb = pk.bytes_on_disk as f64 / (1024.0 * 1024.0);
                let lbl = format!("{} ({:.1}MB)", pk.name, mb);
                if icon_pill_button(ui, UiIcon::Mountain, &lbl, false)
                    .on_hover_text(format!(
                        "{} tiles · {} trails · {} shots cached offline ({:.0} km radius)",
                        pk.tile_count, pk.trail_count, pk.saved_shot_count, pk.radius_km
                    ))
                    .clicked()
                {
                    actions.load_offline_pack = Some(pk.clone());
                }
            }
        });
    }

    ui.add_space(4.0);
    ui.label(
        egui::RichText::new(
            "Grab & Drag: Infinite Pan · Right/Shift-Drag: Orbit · Scroll/Pinch: Zoom · Click: Inspect LOS",
        )
        .size(10.0)
        .color(Color32::from_rgb(148, 163, 184)),
    );
}

fn draw_sightline_profile_plot(ui: &mut egui::Ui, rep: &CustomTripodAnalysisReport) {
    let samples = &rep.sightline_profile;
    if samples.len() < 2 {
        return;
    }
    let desired = Vec2::new(320.0, 92.0);
    let (rect, _) = ui.allocate_exact_size(desired, egui::Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 6.0, Color32::from_rgba_unmultiplied(15, 23, 42, 220));

    let max_d = samples.last().map(|s| s.distance_m).unwrap_or(1000.0).max(50.0) as f32;
    let mut min_z = f32::INFINITY;
    let mut max_z = f32::NEG_INFINITY;
    for s in samples {
        min_z = min_z
            .min(s.terrain_elevation_m as f32)
            .min(s.sightline_elevation_m as f32);
        max_z = max_z
            .max(s.terrain_elevation_m as f32)
            .max(s.sightline_elevation_m as f32);
    }
    let z_span = (max_z - min_z).max(80.0);
    let pad = 7.0;
    let x_of = |d: f32| rect.left() + pad + (d / max_d).clamp(0.0, 1.0) * (rect.width() - pad * 2.0);
    let y_of = |z: f32| {
        rect.bottom() - pad - ((z - min_z) / z_span).clamp(0.0, 1.0) * (rect.height() - pad * 2.0)
    };

    // Terrain profile polyline + subtle vertical fill bars
    let terr_pts: Vec<Pos2> = samples
        .iter()
        .map(|s| Pos2::new(x_of(s.distance_m as f32), y_of(s.terrain_elevation_m as f32)))
        .collect();
    for p in &terr_pts {
        painter.line_segment(
            [*p, Pos2::new(p.x, rect.bottom() - pad)],
            Stroke::new(3.5, Color32::from_rgba_unmultiplied(71, 85, 105, 130)),
        );
    }
    painter.add(egui::Shape::line(
        terr_pts,
        Stroke::new(1.6, Color32::from_rgb(148, 163, 184)),
    ));

    // Sightline ray
    let ray_col = if rep.sightline.is_visible {
        Color32::from_rgb(52, 211, 153)
    } else {
        Color32::from_rgb(248, 113, 113)
    };
    let ray_pts: Vec<Pos2> = samples
        .iter()
        .map(|s| Pos2::new(x_of(s.distance_m as f32), y_of(s.sightline_elevation_m as f32)))
        .collect();
    painter.add(egui::Shape::line(ray_pts, Stroke::new(2.0, ray_col)));
}

fn draw_cross_section_plot(ui: &mut egui::Ui, samples: &[CorridorCrossSectionSample]) {
    let desired = Vec2::new(350.0, 128.0);
    let (rect, _) = ui.allocate_exact_size(desired, egui::Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 6.0, Color32::from_rgba_unmultiplied(15, 23, 42, 220));

    if samples.len() < 2 {
        return;
    }
    let max_d = samples.last().map(|s| s.distance_km).unwrap_or(380.0).max(180.0) as f32;
    let max_alt = 12_500.0_f32;
    let pad = 8.0;
    let x_of =
        |d_km: f32| rect.right() - pad - (d_km / max_d).clamp(0.0, 1.0) * (rect.width() - pad * 2.0);
    let y_of = |z_m: f32| {
        rect.bottom() - pad - (z_m / max_alt).clamp(0.0, 1.0) * (rect.height() - pad * 2.0)
    };

    let col_w = ((rect.width() - pad * 2.0) / samples.len().max(1) as f32).max(4.0);
    for s in samples {
        let cx = x_of(s.distance_km as f32);
        if s.high_cf > 0.05 {
            let r = Rect::from_min_max(
                Pos2::new(cx - col_w * 0.5, y_of(11_200.0)),
                Pos2::new(cx + col_w * 0.5, y_of(6_200.0)),
            );
            painter.rect_filled(
                r,
                0.0,
                Color32::from_rgba_unmultiplied(251, 191, 36, (s.high_cf * 150.0) as u8),
            );
        }
        if s.mid_cf > 0.05 {
            let r = Rect::from_min_max(
                Pos2::new(cx - col_w * 0.5, y_of(5_800.0)),
                Pos2::new(cx + col_w * 0.5, y_of(2_600.0)),
            );
            painter.rect_filled(
                r,
                0.0,
                Color32::from_rgba_unmultiplied(148, 163, 184, (s.mid_cf * 170.0) as u8),
            );
        }
        if s.bl_cf > 0.05 {
            let r = Rect::from_min_max(
                Pos2::new(cx - col_w * 0.5, y_of(s.bl_top_asl_m as f32)),
                Pos2::new(cx + col_w * 0.5, y_of(s.terrain_asl_m as f32)),
            );
            painter.rect_filled(
                r,
                0.0,
                Color32::from_rgba_unmultiplied(45, 212, 191, (s.bl_cf * 195.0) as u8),
            );
        }
    }

    let terr_pts: Vec<Pos2> = samples
        .iter()
        .map(|s| Pos2::new(x_of(s.distance_km as f32), y_of(s.terrain_asl_m as f32)))
        .collect();
    painter.add(egui::Shape::line(
        terr_pts,
        Stroke::new(1.6, Color32::from_rgb(100, 116, 139)),
    ));

    for win in samples.windows(2) {
        let a = &win[0];
        let b = &win[1];
        let c = Color32::from_rgb(
            ((b.beam_rgb[0] * 255.0 + 45.0).clamp(80.0, 255.0)) as u8,
            ((b.beam_rgb[1] * 235.0 + 20.0).clamp(50.0, 245.0)) as u8,
            ((b.beam_rgb[2] * 220.0).clamp(30.0, 220.0)) as u8,
        );
        painter.line_segment(
            [
                Pos2::new(x_of(a.distance_km as f32), y_of(a.ray_altitude_asl_m as f32)),
                Pos2::new(x_of(b.distance_km as f32), y_of(b.ray_altitude_asl_m as f32)),
            ],
            Stroke::new(2.3, c),
        );
    }

    ui.label(
        egui::RichText::new(
            "380 km Horizon (Left) -> 0 km Target (Right) · Teal=Fog · Grey=Mid · Gold=Cirrus",
        )
        .size(10.0)
        .color(Color32::from_rgb(148, 163, 184)),
    );
}

fn draw_sky_dome_compass(ui: &mut egui::Ui, sdf: &SkyDomeFireReport, sun_az_deg: f32) {
    ui.label(
        egui::RichText::new(format!(
            "Peak Burn: {} ({:.0}/100) · Alpenglow ({:.1}°): {} ({:.0}/100)",
            sdf.best_direction,
            sdf.best_fire_score,
            sdf.alpenglow_eval_el_deg,
            sdf.alpenglow_best_direction,
            sdf.alpenglow_best_score
        ))
        .size(11.0)
        .color(Color32::from_rgb(254, 215, 170)),
    );
    let desired = Vec2::new(350.0, 128.0);
    let (rect, _) = ui.allocate_exact_size(desired, egui::Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 6.0, Color32::from_rgba_unmultiplied(15, 23, 42, 220));

    let centers = [
        (Pos2::new(rect.left() + 88.0, rect.center().y + 5.0), false, "Golden Hour"),
        (Pos2::new(rect.right() - 88.0, rect.center().y + 5.0), true, "Alpenglow (-1.8°)"),
    ];
    for (center, is_alp, title) in centers {
        painter.text(
            Pos2::new(center.x, rect.top() + 9.0),
            Align2::CENTER_CENTER,
            title,
            egui::FontId::proportional(10.5),
            Color32::from_rgb(203, 213, 225),
        );
        painter.circle_stroke(
            center,
            44.0,
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(148, 163, 184, 70)),
        );
        painter.circle_stroke(
            center,
            24.0,
            Stroke::new(0.8, Color32::from_rgba_unmultiplied(148, 163, 184, 45)),
        );

        for sec in &sdf.sectors {
            let score = if is_alp {
                sec.alpenglow_fire_score
            } else {
                sec.primary_fire_score
            };
            let rgb = if is_alp {
                sec.alpenglow_rgb
            } else {
                sec.primary_rgb
            };
            let r_px = if sec.ring_km < 1.0 {
                0.0
            } else if sec.ring_km < 50.0 {
                16.0
            } else {
                34.0
            };
            let rad = ((sec.azimuth_deg as f32) - 90.0).to_radians();
            let p = Pos2::new(center.x + r_px * rad.cos(), center.y + r_px * rad.sin());
            let s = (score as f32 / 100.0).clamp(0.0, 1.0);
            let col = if s < 0.08 {
                Color32::from_rgba_unmultiplied(51, 65, 85, 130)
            } else {
                Color32::from_rgba_unmultiplied(
                    (170.0 + rgb[0] * 85.0).clamp(0.0, 255.0) as u8,
                    (48.0 + rgb[1] * 145.0).clamp(0.0, 255.0) as u8,
                    (32.0 + rgb[2] * 95.0).clamp(0.0, 255.0) as u8,
                    (75.0 + s * 175.0) as u8,
                )
            };
            painter.circle_filled(p, if sec.ring_km < 1.0 { 9.5 } else { 7.5 }, col);
        }
        let srad = (sun_az_deg - 90.0).to_radians();
        painter.circle_filled(
            Pos2::new(center.x + 44.0 * srad.cos(), center.y + 44.0 * srad.sin()),
            3.5,
            Color32::from_rgb(253, 224, 71),
        );
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadingStageState {
    Pending,
    Active,
    Done,
}

#[derive(Debug, Clone)]
pub struct LoadingStageRow {
    pub title: &'static str,
    pub subtitle: &'static str,
    pub state: LoadingStageState,
    pub detail: String,
}

#[derive(Debug, Clone)]
pub struct LoadingChecklistView {
    pub location_name: String,
    pub region_label: String,
    pub is_initial_launch: bool,
    pub elapsed_sec: f32,
    pub opacity: f32,
    pub can_skip: bool,
    pub progress_frac: f32,
    pub stages: Vec<LoadingStageRow>,
}

/// Renders a sleek, frosted-glass Live Data Pipeline Checklist overlay during initial launch
/// and location switches so users see each real terrain, trail, meteorology, cloud, and GPU
/// stage tick green with live telemetry. Returns `true` if the user clicked "Enter now".
pub fn draw_loading_checklist_overlay(
    ctx: &egui::Context,
    view: &LoadingChecklistView,
) -> bool {
    let alpha = view.opacity.clamp(0.0, 1.0);
    if alpha <= 0.005 {
        return false;
    }
    let mut skipped = false;
    let screen = ctx.content_rect();
    let t = ctx.input(|i| i.time) as f32;

    let fade = |c: Color32, scale: f32| -> Color32 {
        Color32::from_rgba_unmultiplied(
            c.r(),
            c.g(),
            c.b(),
            ((c.a() as f32) * alpha * scale).round().clamp(0.0, 255.0) as u8,
        )
    };

    // Full-viewport backdrop scrim + subtle atmospheric twilight/gold radial accents
    egui::Area::new(egui::Id::unique("pp_loading_backdrop"))
        .order(egui::Order::Foreground)
        .fixed_pos(screen.min)
        .interactable(true)
        .show(ctx, |ui| {
            let (rect, _resp) = ui.allocate_exact_size(screen.size(), egui::Sense::hover());
            let p = ui.painter_at(rect);
            let scrim_a = 255u8;
            p.rect_filled(
                rect,
                CornerRadius::ZERO,
                fade(Color32::from_rgba_unmultiplied(7, 11, 22, scrim_a), 1.0),
            );
            // Subtle atmospheric glow behind the mission card (warm golden sunset + twilight indigo)
            let c = rect.center();
            p.circle_filled(
                Pos2::new(c.x - 140.0, c.y - 120.0),
                240.0,
                fade(Color32::from_rgba_unmultiplied(245, 158, 11, 18), 1.0),
            );
            p.circle_filled(
                Pos2::new(c.x + 160.0, c.y + 110.0),
                260.0,
                fade(Color32::from_rgba_unmultiplied(56, 189, 248, 16), 1.0),
            );
        });

    let card_w = (screen.width() - 48.0).clamp(360.0, 488.0);
    egui::Area::new(egui::Id::unique("pp_loading_checklist_card"))
        .order(egui::Order::Tooltip)
        .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
        .interactable(true)
        .show(ctx, |ui| {
            Frame::NONE
                .fill(fade(Color32::from_rgba_unmultiplied(11, 18, 34, 244), 1.0))
                .stroke(Stroke::new(
                    1.0,
                    fade(Color32::from_rgba_unmultiplied(251, 191, 36, 95), 1.0),
                ))
                .corner_radius(CornerRadius::same(14))
                .inner_margin(Margin::symmetric(20, 18))
                .show(ui, |ui| {
                    ui.set_width(card_w);

                    // Header: brand emblem + location title + elapsed timer
                    ui.horizontal(|ui| {
                        let (emblem_rect, _) =
                            ui.allocate_exact_size(Vec2::splat(30.0), egui::Sense::hover());
                        let ep = ui.painter_at(emblem_rect);
                        let ec = emblem_rect.center();
                        ep.circle_filled(
                            ec,
                            14.5,
                            fade(Color32::from_rgba_unmultiplied(245, 158, 11, 36), 1.0),
                        );
                        ep.circle_stroke(
                            ec,
                            14.5,
                            Stroke::new(1.1, fade(Color32::from_rgba_unmultiplied(251, 191, 36, 170), 1.0)),
                        );
                        // Crisp minimal alpine peak + glowing sun emblem
                        ep.circle_filled(
                            Pos2::new(ec.x + 4.5, ec.y - 4.5),
                            3.2,
                            fade(Color32::from_rgb(253, 224, 71), 1.0),
                        );
                        ep.add(egui::Shape::convex_polygon(
                            vec![
                                Pos2::new(ec.x - 8.5, ec.y + 6.5),
                                Pos2::new(ec.x - 1.5, ec.y - 4.5),
                                Pos2::new(ec.x + 6.5, ec.y + 6.5),
                            ],
                            fade(Color32::from_rgb(226, 232, 240), 0.92),
                            Stroke::NONE,
                        ));

                        ui.add_space(4.0);
                        ui.vertical(|ui| {
                            ui.spacing_mut().item_spacing.y = 1.5;
                            let heading = if view.is_initial_launch {
                                format!("Preparing {}", view.location_name)
                            } else {
                                format!("Switching to {}", view.location_name)
                            };
                            ui.label(
                                egui::RichText::new(heading)
                                    .strong()
                                    .size(16.0)
                                    .color(fade(Color32::from_rgb(248, 250, 252), 1.0)),
                            );
                            ui.label(
                                egui::RichText::new(format!(
                                    "{} · Multi-source terrain & meteorology pipeline",
                                    view.region_label
                                ))
                                .size(11.0)
                                .color(fade(Color32::from_rgb(148, 163, 184), 1.0)),
                            );
                        });

                        ui.with_layout(egui::Layout::right_to_left(egui::Align::TOP), |ui| {
                            ui.label(
                                egui::RichText::new(format!("{:.1}s", view.elapsed_sec))
                                    .monospace()
                                    .size(11.5)
                                    .color(fade(Color32::from_rgb(253, 224, 71), 0.92)),
                            );
                        });
                    });

                    ui.add_space(12.0);

                    // Luminous thin progress bar
                    let (bar_rect, _) = ui.allocate_exact_size(
                        Vec2::new(ui.available_width(), 4.5),
                        egui::Sense::hover(),
                    );
                    let bp = ui.painter_at(bar_rect);
                    bp.rect_filled(
                        bar_rect,
                        CornerRadius::same(3),
                        fade(Color32::from_rgba_unmultiplied(30, 41, 59, 220), 1.0),
                    );
                    let fill_frac = view.progress_frac.clamp(0.04, 1.0);
                    let fill_rect = Rect::from_min_size(
                        bar_rect.min,
                        Vec2::new(bar_rect.width() * fill_frac, bar_rect.height()),
                    );
                    let bar_col = if fill_frac >= 0.99 {
                        Color32::from_rgb(52, 211, 153)
                    } else {
                        Color32::from_rgb(251, 191, 36)
                    };
                    bp.rect_filled(fill_rect, CornerRadius::same(3), fade(bar_col, 1.0));

                    ui.add_space(12.0);

                    // Live 6-stage pipeline checklist
                    for row in &view.stages {
                        let row_bg = match row.state {
                            LoadingStageState::Active => {
                                fade(Color32::from_rgba_unmultiplied(30, 41, 59, 130), 1.0)
                            }
                            LoadingStageState::Done => {
                                fade(Color32::from_rgba_unmultiplied(16, 185, 129, 18), 1.0)
                            }
                            LoadingStageState::Pending => Color32::TRANSPARENT,
                        };
                        Frame::NONE
                            .fill(row_bg)
                            .corner_radius(CornerRadius::same(8))
                            .inner_margin(Margin::symmetric(8, 6))
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.horizontal(|ui| {
                                    // Vector status indicator: emerald check, animated gold arc spinner, or muted ring
                                    let (ic_rect, _) = ui.allocate_exact_size(
                                        Vec2::splat(18.0),
                                        egui::Sense::hover(),
                                    );
                                    let ip = ui.painter_at(ic_rect);
                                    let ic = ic_rect.center();
                                    match row.state {
                                        LoadingStageState::Done => {
                                            ip.circle_filled(
                                                ic,
                                                7.8,
                                                fade(Color32::from_rgba_unmultiplied(16, 185, 129, 44), 1.0),
                                            );
                                            ip.circle_stroke(
                                                ic,
                                                7.8,
                                                Stroke::new(
                                                    1.2,
                                                    fade(Color32::from_rgb(52, 211, 153), 1.0),
                                                ),
                                            );
                                            let chk = Stroke::new(
                                                1.7,
                                                fade(Color32::from_rgb(110, 231, 183), 1.0),
                                            );
                                            ip.line_segment(
                                                [
                                                    Pos2::new(ic.x - 3.6, ic.y + 0.2),
                                                    Pos2::new(ic.x - 1.0, ic.y + 3.0),
                                                ],
                                                chk,
                                            );
                                            ip.line_segment(
                                                [
                                                    Pos2::new(ic.x - 1.0, ic.y + 3.0),
                                                    Pos2::new(ic.x + 3.8, ic.y - 2.6),
                                                ],
                                                chk,
                                            );
                                        }
                                        LoadingStageState::Active => {
                                            ip.circle_stroke(
                                                ic,
                                                7.5,
                                                Stroke::new(
                                                    1.2,
                                                    fade(Color32::from_rgba_unmultiplied(148, 163, 184, 55), 1.0),
                                                ),
                                            );
                                            let base_a = t * 5.2;
                                            let segs = 10;
                                            let arc_span = 2.1_f32;
                                            let pts: Vec<Pos2> = (0..=segs)
                                                .map(|k| {
                                                    let a = base_a + (k as f32 / segs as f32) * arc_span;
                                                    Pos2::new(ic.x + 7.5 * a.cos(), ic.y + 7.5 * a.sin())
                                                })
                                                .collect();
                                            ip.add(egui::Shape::line(
                                                pts,
                                                Stroke::new(
                                                    1.9,
                                                    fade(Color32::from_rgb(251, 191, 36), 1.0),
                                                ),
                                            ));
                                        }
                                        LoadingStageState::Pending => {
                                            ip.circle_stroke(
                                                ic,
                                                6.8,
                                                Stroke::new(
                                                    1.1,
                                                    fade(Color32::from_rgba_unmultiplied(100, 116, 139, 110), 1.0),
                                                ),
                                            );
                                        }
                                    }

                                    ui.add_space(4.0);
                                    let title_col = match row.state {
                                        LoadingStageState::Done => {
                                            fade(Color32::from_rgb(226, 232, 240), 1.0)
                                        }
                                        LoadingStageState::Active => {
                                            fade(Color32::from_rgb(254, 249, 195), 1.0)
                                        }
                                        LoadingStageState::Pending => {
                                            fade(Color32::from_rgb(100, 116, 139), 1.0)
                                        }
                                    };
                                    ui.vertical(|ui| {
                                        ui.spacing_mut().item_spacing.y = 0.5;
                                        ui.label(
                                            egui::RichText::new(row.title)
                                                .strong()
                                                .size(12.2)
                                                .color(title_col),
                                        );
                                        ui.label(
                                            egui::RichText::new(row.subtitle)
                                                .size(10.0)
                                                .color(fade(Color32::from_rgb(148, 163, 184), 0.85)),
                                        );
                                    });

                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            let det_col = match row.state {
                                                LoadingStageState::Done => {
                                                    fade(Color32::from_rgb(110, 231, 183), 1.0)
                                                }
                                                LoadingStageState::Active => {
                                                    fade(Color32::from_rgb(253, 224, 71), 0.92)
                                                }
                                                LoadingStageState::Pending => {
                                                    fade(Color32::from_rgb(100, 116, 139), 0.78)
                                                }
                                            };
                                            ui.label(
                                                egui::RichText::new(&row.detail)
                                                    .monospace()
                                                    .size(10.2)
                                                    .color(det_col),
                                            );
                                        },
                                    );
                                });
                            });
                        ui.add_space(2.0);
                    }

                    ui.add_space(8.0);
                    ui.horizontal(|ui| {
                        let done_cnt = view
                            .stages
                            .iter()
                            .filter(|s| s.state == LoadingStageState::Done)
                            .count();
                        ui.label(
                            egui::RichText::new(format!(
                                "{}/{} live datasets fused · cached locally for offline use",
                                done_cnt,
                                view.stages.len()
                            ))
                            .size(10.2)
                            .color(fade(Color32::from_rgb(148, 163, 184), 0.9)),
                        );
                        if view.can_skip && alpha > 0.35 {
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if pill_button(ui, "Enter now →", false)
                                        .on_hover_text(
                                            "Jump straight into the 3D scene while remaining datasets finish in the background",
                                        )
                                        .clicked()
                                    {
                                        skipped = true;
                                    }
                                },
                            );
                        }
                    });
                });
        });

    skipped
}

fn draw_trip_tab(
    ui: &mut egui::Ui,
    hud: &mut HudState,
    hc: &HudContext<'_>,
    actions: &mut HudActions,
) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 5.0;
        draw_icon(ui, UiIcon::Sparkle, 12.5);
        ui.label(
            egui::RichText::new("MULTI-SPOT 7-DAY TRIP PLANNER & ALERTS")
                .strong()
                .size(10.5)
                .color(Color32::from_rgb(253, 224, 71)),
        );
    });
    ui.label(
        egui::RichText::new(
            "Compare 7-day sunrise & sunset light archetypes across all your trip stops and export top windows to Apple Calendar (.ics).",
        )
        .size(9.4)
        .color(Color32::from_rgb(148, 163, 184)),
    );
    ui.add_space(4.0);

    // 1. Stop Management Action Bar
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(4.0, 3.0);
        if pill_button(ui, "+ Current Spot", false)
            .on_hover_text(format!(
                "Add {} ({:.3}, {:.3}) to your Trip Planner",
                hc.active_name, hc.lat, hc.lon
            ))
            .clicked()
        {
            actions.add_current_to_trip = true;
        }
        if !hc.saved_shots.is_empty()
            && pill_button(ui, "+ From Shots", false)
                .on_hover_text("Import unique locations from your Saved Shots")
                .clicked()
        {
            actions.import_shots_to_trip = true;
        }
        if hc.trip_stops.is_empty()
            && pill_button(ui, "+ Classic West Trio", false)
                .on_hover_text("Seed Yosemite (Half Dome), Marin Headlands (SF), and Grand Teton")
                .clicked()
        {
            actions.seed_classic_trip = true;
        }
        if !hc.trip_stops.is_empty() {
            if hc.trip_scanning {
                ui.spinner();
                ui.label(
                    egui::RichText::new("Scanning 7-day models...")
                        .size(9.5)
                        .color(Color32::from_rgb(56, 189, 248)),
                );
            } else if pill_button(ui, "Scan 7-Day Matrix", true)
                .on_hover_text("Fetch 7-day multi-model light windows concurrently for every stop")
                .clicked()
            {
                actions.run_trip_matrix_scan = true;
            }
        }
        let watch_lbl = if hud.trip_watch_enabled {
            "Watch: ON"
        } else {
            "Watch: Off"
        };
        if pill_button(ui, watch_lbl, hud.trip_watch_enabled)
            .on_hover_text("Auto-scan trip stops every 30 min & send macOS Notification Center alerts for 48h high-score light windows")
            .clicked()
        {
            hud.trip_watch_enabled = !hud.trip_watch_enabled;
        }
        if pill_button(ui, "Test Alert", false)
            .on_hover_text("Send a sample macOS Notification Center alert right now")
            .clicked()
        {
            actions.test_trip_notification = true;
        }
    });

    // 1b. Quick Import Bar: Paste Google Maps / Apple Maps / photoplanner:// URL or Drop .gpx / .kml onto window
    ui.add_space(3.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        let resp = ui.add(
            egui::TextEdit::singleline(&mut hud.trip_import_input)
                .desired_width(210.0)
                .hint_text("Paste Maps URL / lat,lon (or drop .gpx/.kml)"),
        );
        let submit = (resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)))
            || pill_button(ui, "+ Import", false)
                .on_hover_text("Import Google Maps / Apple Maps / photoplanner:// URL or lat,lon into Trip Planner")
                .clicked();
        if submit && !hud.trip_import_input.trim().is_empty() {
            actions.import_geo_text = Some(hud.trip_import_input.trim().to_string());
            hud.trip_import_input.clear();
        }
    });
    if let Some(ref st) = hud.trip_import_status {
        ui.label(
            egui::RichText::new(st)
                .size(9.0)
                .color(Color32::from_rgb(125, 211, 252)),
        );
    }
    if let Some(ref st) = hud.trip_watch_status {
        ui.label(
            egui::RichText::new(st)
                .size(9.0)
                .color(Color32::from_rgb(253, 224, 71)),
        );
    }

    if let Some(ref st) = hud.ics_export_status {
        ui.add_space(3.0);
        ui.label(
            egui::RichText::new(st)
                .size(9.3)
                .color(Color32::from_rgb(52, 211, 153)),
        );
    }

    // 2. Active Stops Chips
    if !hc.trip_stops.is_empty() {
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(4.0, 3.0);
            for stop in hc.trip_stops {
                Frame::NONE
                    .fill(Color32::from_rgba_unmultiplied(30, 41, 59, 210))
                    .stroke(Stroke::new(
                        0.7,
                        Color32::from_rgba_unmultiplied(148, 163, 184, 110),
                    ))
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(Margin::symmetric(6, 2))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 4.0;
                            ui.label(
                                egui::RichText::new(&stop.name)
                                    .strong()
                                    .size(9.5)
                                    .color(Color32::from_rgb(241, 245, 249)),
                            );
                            if ui
                                .add(
                                    egui::Button::new(
                                        egui::RichText::new("×")
                                            .size(9.5)
                                            .color(Color32::from_rgb(248, 113, 113)),
                                    )
                                    .frame(false),
                                )
                                .on_hover_text("Remove stop from trip")
                                .clicked()
                            {
                                actions.remove_trip_stop_id = Some(stop.id.clone());
                            }
                        });
                    });
            }
        });
    } else {
        ui.add_space(6.0);
        ui.label(
            egui::RichText::new(
                "No trip stops yet. Click '+ Current Spot' or '+ Classic West Trio' to compare 7-day light windows across multiple locations.",
            )
            .size(9.8)
            .color(Color32::from_rgb(148, 163, 184)),
        );
        return;
    }

    // 3. Target Light Archetype Filter + Alert Threshold
    ui.add_space(5.0);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(3.5, 2.5);
        ui.label(
            egui::RichText::new("Target Light:")
                .strong()
                .size(9.2)
                .color(Color32::from_rgb(148, 163, 184)),
        );
        for (opt, lbl) in [
            (None, "Any"),
            (Some(LightArchetypeId::FilteredGold), "Gold"),
            (Some(LightArchetypeId::ClearingStorm), "Storm"),
            (Some(LightArchetypeId::GiantSoftbox), "Softbox"),
            (Some(LightArchetypeId::AtmosphericDiffusion), "Mist"),
            (Some(LightArchetypeId::HighThinVeil), "Scrim"),
        ] {
            let active = hud.trip_target_archetype == opt;
            if pill_button(ui, lbl, active).clicked() {
                hud.trip_target_archetype = opt;
                actions.refresh_trip_matrix_filter = true;
            }
        }
    });
    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new("Alert Threshold:")
                .size(9.2)
                .color(Color32::from_rgb(148, 163, 184)),
        );
        let prev = hud.trip_alert_threshold;
        ui.add(
            egui::Slider::new(&mut hud.trip_alert_threshold, 55..=92)
                .suffix("/100")
                .show_value(true),
        );
        if hud.trip_alert_threshold != prev {
            actions.refresh_trip_matrix_filter = true;
        }
    });

    // 4. Matrix Results & Proactive Alerts
    let Some(mat) = hc.trip_matrix else {
        ui.add_space(6.0);
        ui.label(
            egui::RichText::new("Click 'Scan 7-Day Matrix' to evaluate sunrise & sunset light across all stops.")
                .size(9.8)
                .color(Color32::from_rgb(148, 163, 184)),
        );
        return;
    };

    ui.add_space(5.0);
    // Compact Color-Coded 7-Day × Stop Matrix Grid
    if !mat.dates.is_empty() && !mat.stop_names.is_empty() {
        Frame::NONE
            .fill(Color32::from_rgba_unmultiplied(15, 23, 42, 200))
            .stroke(Stroke::new(0.8, Color32::from_rgba_unmultiplied(56, 189, 248, 95)))
            .corner_radius(CornerRadius::same(7))
            .inner_margin(Margin::symmetric(6, 5))
            .show(ui, |ui| {
                ui.label(
                    egui::RichText::new(format!(
                        "7-DAY LIGHT MATRIX ({} stops · {} alerts) — click any cell to jump",
                        mat.stops_scanned, mat.alert_count
                    ))
                    .strong()
                    .size(9.2)
                    .color(Color32::from_rgb(125, 211, 252)),
                );
                ui.add_space(3.0);
                egui::Grid::new("pp_trip_matrix_grid")
                    .spacing(Vec2::new(3.0, 3.0))
                    .show(ui, |ui| {
                        ui.label(
                            egui::RichText::new("Stop")
                                .strong()
                                .size(8.8)
                                .color(Color32::from_rgb(148, 163, 184)),
                        );
                        for (_, dlbl) in mat.dates.iter().take(5) {
                            let short_d: String = dlbl.chars().take(6).collect();
                            ui.label(
                                egui::RichText::new(short_d)
                                    .strong()
                                    .size(8.5)
                                    .color(Color32::from_rgb(203, 213, 225)),
                            );
                        }
                        ui.end_row();

                        for sname in &mat.stop_names {
                            let short_name: String = sname.chars().take(13).collect();
                            ui.label(
                                egui::RichText::new(short_name)
                                    .strong()
                                    .size(8.8)
                                    .color(Color32::from_rgb(241, 245, 249)),
                            );
                            for (dstr, _) in mat.dates.iter().take(5) {
                                let am = mat.cell_scores.get(&(sname.clone(), dstr.clone(), false));
                                let pm = mat.cell_scores.get(&(sname.clone(), dstr.clone(), true));
                                // Pick the stronger phase for the compact cell chip
                                let best = match (am, pm) {
                                    (Some(a), Some(p)) => {
                                        if p.0 >= a.0 {
                                            Some((p, "PM"))
                                        } else {
                                            Some((a, "AM"))
                                        }
                                    }
                                    (Some(a), None) => Some((a, "AM")),
                                    (None, Some(p)) => Some((p, "PM")),
                                    (None, None) => None,
                                };
                                if let Some(((sc, arch_opt, pk_h, la, lo), tag)) = best {
                                    let bg = if *sc >= 82 {
                                        Color32::from_rgba_unmultiplied(16, 185, 129, 85)
                                    } else if *sc >= hud.trip_alert_threshold {
                                        Color32::from_rgba_unmultiplied(245, 158, 11, 75)
                                    } else {
                                        Color32::from_rgba_unmultiplied(30, 41, 59, 180)
                                    };
                                    let border = arch_opt
                                        .map(|a| {
                                            let [r, g, b] = a.rgb_accent();
                                            Color32::from_rgb(r, g, b)
                                        })
                                        .unwrap_or(Color32::from_rgb(100, 116, 139));
                                    let btn = egui::Button::new(
                                        egui::RichText::new(format!("{sc} {tag}"))
                                            .strong()
                                            .size(8.4)
                                            .color(Color32::WHITE),
                                    )
                                    .fill(bg)
                                    .stroke(Stroke::new(0.75, border))
                                    .corner_radius(CornerRadius::same(4));
                                    if ui
                                        .add(btn)
                                        .on_hover_text(format!(
                                            "{sname} · {dstr} {tag}\nScore: {sc}/100 · {}\nClick to jump in 3D",
                                            arch_opt.map(|a| a.label()).unwrap_or("Light Window")
                                        ))
                                        .clicked()
                                    {
                                        actions.jump_to_trip_window = Some((
                                            sname.clone(),
                                            *la,
                                            *lo,
                                            dstr.clone(),
                                            *pk_h,
                                        ));
                                    }
                                } else {
                                    ui.label(
                                        egui::RichText::new("—")
                                            .size(8.5)
                                            .color(Color32::from_rgb(100, 116, 139)),
                                    );
                                }
                            }
                            ui.end_row();
                        }
                    });
            });
    }

    // 5. Top Ranked Shoot Windows & Alerts (with Jump + 1-Click Apple Calendar .ics!)
    ui.add_space(6.0);
    ui.label(
        egui::RichText::new("TOP SHOOT WINDOWS ACROSS YOUR TRIP")
            .strong()
            .size(9.8)
            .color(Color32::from_rgb(253, 224, 71)),
    );
    ui.add_space(2.5);
    for row in mat.ranked_windows.iter().take(8) {
        let [ar, ag, ab] = row
            .dominant_archetype
            .map(|a| a.rgb_accent())
            .unwrap_or([251, 191, 36]);
        let arch_col = Color32::from_rgb(ar, ag, ab);
        let phase_str = match row.phase {
            LightPhase::Sunrise => "Sunrise",
            LightPhase::Sunset => "Sunset",
        };
        Frame::NONE
            .fill(Color32::from_rgba_unmultiplied(18, 28, 46, 210))
            .stroke(Stroke::new(
                if row.high_priority { 1.1 } else { 0.75 },
                if row.is_alert {
                    arch_col.gamma_multiply(0.85)
                } else {
                    Color32::from_rgba_unmultiplied(100, 116, 139, 90)
                },
            ))
            .corner_radius(CornerRadius::same(7))
            .inner_margin(Margin::symmetric(7, 5))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.5;
                    if row.is_alert {
                        let tag = if row.high_priority { "ALERT" } else { "MATCH" };
                        let tcol = if row.high_priority {
                            Color32::from_rgb(52, 211, 153)
                        } else {
                            Color32::from_rgb(251, 191, 36)
                        };
                        ui.label(egui::RichText::new(tag).strong().size(8.4).color(tcol));
                    }
                    ui.label(
                        egui::RichText::new(&row.stop_name)
                            .strong()
                            .size(10.5)
                            .color(Color32::from_rgb(248, 250, 252)),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if pill_button(ui, "Jump", true)
                            .on_hover_text(format!(
                                "Load {} on {} at {} in 3D",
                                row.stop_name,
                                row.date_str,
                                fmt_hour_hhmm(row.peak_hour_local)
                            ))
                            .clicked()
                        {
                            actions.jump_to_trip_window = Some((
                                row.stop_name.clone(),
                                row.lat,
                                row.lon,
                                row.date_str.clone(),
                                row.peak_hour_local,
                            ));
                        }
                        if pill_button(ui, "Cal", false)
                            .on_hover_text(
                                "Export shoot invite (.ics) with GPS & 45m alarm to Apple Calendar",
                            )
                            .clicked()
                        {
                            actions.export_ics_shoot = Some(CalendarShootExport {
                                title: format!("{} ({})", row.stop_name, phase_str),
                                lat: row.lat,
                                lon: row.lon,
                                date_str: row.date_str.clone(),
                                local_hour: row.peak_hour_local,
                                archetype_label: row
                                    .dominant_archetype
                                    .map(|a| a.label().to_string())
                                    .unwrap_or_else(|| "Prime Light".to_string()),
                                focal_mm: 50,
                                note: format!(
                                    "{}/100 · {}",
                                    row.light_score, row.phenomenon
                                ),
                            });
                        }
                        ui.label(
                            egui::RichText::new(format!("{}/100", row.light_score))
                                .strong()
                                .size(10.0)
                                .color(if row.light_score >= 80 {
                                    Color32::from_rgb(52, 211, 153)
                                } else {
                                    Color32::from_rgb(251, 191, 36)
                                }),
                        );
                    });
                });
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(5.0, 2.0);
                    ui.label(
                        egui::RichText::new(format!(
                            "{} {} ({})",
                            row.day_label,
                            phase_str,
                            fmt_hour_hhmm(row.peak_hour_local)
                        ))
                        .size(9.0)
                        .color(Color32::from_rgb(203, 213, 225)),
                    );
                    if let Some(a) = row.dominant_archetype {
                        ui.label(
                            egui::RichText::new(format!(
                                "{} {}%",
                                a.label(),
                                row.dominant_archetype_pct
                            ))
                            .strong()
                            .size(8.8)
                            .color(arch_col),
                        );
                    }
                    ui.label(
                        egui::RichText::new(&row.phenomenon)
                            .size(8.8)
                            .color(Color32::from_rgb(148, 163, 184)),
                    );
                });
            });
        ui.add_space(2.5);
    }
}

/// Spotlight-style `⌘K` Command Palette searching Presets, Trip Stops, Saved Shots, Trails,
/// Quick Actions, and pasted Google Maps / Apple Maps / `photoplanner://` URLs.
fn draw_command_palette(
    ctx: &egui::Context,
    hud: &mut HudState,
    hc: &mut HudContext<'_>,
    actions: &mut HudActions,
) {
    if !hud.show_command_palette {
        return;
    }
    if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        hud.show_command_palette = false;
        return;
    }

    egui::Area::new(egui::Id::unique("pp_cmd_palette_modal"))
        .anchor(Align2::CENTER_TOP, Vec2::new(0.0, 92.0))
        .order(egui::Order::Foreground)
        .show(ctx, |ui| {
            Frame::NONE
                .fill(Color32::from_rgba_unmultiplied(10, 16, 30, 246))
                .stroke(Stroke::new(
                    1.2,
                    Color32::from_rgba_unmultiplied(251, 191, 36, 150),
                ))
                .corner_radius(CornerRadius::same(12))
                .inner_margin(Margin::same(12))
                .show(ui, |ui| {
                    ui.set_width(470.0);
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new("⌘K")
                                .strong()
                                .monospace()
                                .size(12.0)
                                .color(Color32::from_rgb(253, 224, 71)),
                        );
                        let resp = ui.add(
                            egui::TextEdit::singleline(&mut hud.command_query)
                                .desired_width(370.0)
                                .hint_text("Jump to landmark, trip stop, shot, command, or paste Maps URL..."),
                        );
                        resp.request_focus();
                        if pill_button(ui, "Esc", false).clicked() {
                            hud.show_command_palette = false;
                        }
                    });
                    ui.add_space(6.0);
                    let q = hud.command_query.trim().to_lowercase();
                    let enter = ui.input(|i| i.key_pressed(egui::Key::Enter));
                    let mut ran_enter = false;

                    // Direct Maps URL / photoplanner:// / lat,lon detection!
                    if let Some((la, lo, maybe_name)) =
                        crate::geo_import::parse_geo_url_or_coords(hud.command_query.trim())
                    {
                        let lbl = format!(
                            "Jump to {} ({:.4}, {:.4})",
                            maybe_name.as_deref().unwrap_or("Coordinates"),
                            la,
                            lo
                        );
                        if ui.button(egui::RichText::new(lbl).strong().color(Color32::from_rgb(125, 211, 252))).clicked()
                            || (enter && !ran_enter)
                        {
                            actions.switch_custom = Some((la, lo, maybe_name));
                            hud.show_command_palette = false;
                            hud.command_query.clear();
                            ran_enter = true;
                        }
                    }

                    egui::ScrollArea::vertical()
                        .max_height(310.0)
                        .show(ui, |ui| {
                            // 1. Quick Actions
                            let quick_actions: [(&str, &str, u8); 7] = [
                                ("Toggle Ground Viewfinder Lens", "Mode", 0),
                                ("Toggle 3D Depth-of-Field Sharp-Zone Overlay", "Lens", 1),
                                ("Toggle Satellite IR Cloud-Top Terrain Overlay", "3D", 2),
                                ("Export Field Shot-Sheet (PNG + HTML + .ics)", "Export", 3),
                                ("Open Multi-Spot 7-Day Trip Planner & Scan", "Trip", 4),
                                ("Play / Pause Golden-Hour Timelapse (Space)", "Time", 5),
                                ("Jump to Peak Milky Way Alignment", "Astro", 6),
                            ];
                            for (title, tag, code) in quick_actions {
                                if !q.is_empty()
                                    && !title.to_lowercase().contains(&q)
                                    && !tag.to_lowercase().contains(&q)
                                {
                                    continue;
                                }
                                let clicked = ui
                                    .horizontal(|ui| {
                                        ui.label(
                                            egui::RichText::new(format!("[{tag}]"))
                                                .monospace()
                                                .size(9.5)
                                                .color(Color32::from_rgb(251, 191, 36)),
                                        );
                                        ui.button(title).clicked()
                                    })
                                    .inner;
                                if clicked || (enter && !q.is_empty() && !ran_enter) {
                                    match code {
                                        0 => {
                                            let next = if hc.camera.mode == CameraMode::Viewfinder {
                                                CameraMode::Orbit
                                            } else {
                                                CameraMode::Viewfinder
                                            };
                                            hc.camera.set_mode(next);
                                        }
                                        1 => hud.show_dof_band = !hud.show_dof_band,
                                        2 => *hc.show_satellite_overlay = !*hc.show_satellite_overlay,
                                        3 => actions.export_shot_sheet = true,
                                        4 => {
                                            hud.active_drawer = Some(HudDrawer::Trip);
                                            actions.run_trip_matrix_scan = true;
                                        }
                                        5 => actions.toggle_timelapse = true,
                                        6 => actions.jump_milky_way = true,
                                        _ => {}
                                    }
                                    hud.show_command_palette = false;
                                    hud.command_query.clear();
                                    ran_enter = true;
                                }
                            }

                            // 2. Presets
                            for preset in PRESET_LANDMARKS {
                                if !q.is_empty()
                                    && !preset.name.to_lowercase().contains(&q)
                                    && !preset.region.to_lowercase().contains(&q)
                                {
                                    continue;
                                }
                                let clicked = ui
                                    .horizontal(|ui| {
                                        ui.label(
                                            egui::RichText::new("[Spot]")
                                                .monospace()
                                                .size(9.5)
                                                .color(Color32::from_rgb(56, 189, 248)),
                                        );
                                        ui.button(format!("{} — {}", preset.name, preset.region))
                                            .clicked()
                                    })
                                    .inner;
                                if clicked || (enter && !q.is_empty() && !ran_enter) {
                                    actions.switch_preset = Some(preset);
                                    hud.show_command_palette = false;
                                    hud.command_query.clear();
                                    ran_enter = true;
                                }
                            }

                            // 3. Trip Stops
                            for stop in hc.trip_stops {
                                if !q.is_empty() && !stop.name.to_lowercase().contains(&q) {
                                    continue;
                                }
                                let clicked = ui
                                    .horizontal(|ui| {
                                        ui.label(
                                            egui::RichText::new("[Trip]")
                                                .monospace()
                                                .size(9.5)
                                                .color(Color32::from_rgb(52, 211, 153)),
                                        );
                                        ui.button(format!("{} ({})", stop.name, stop.region))
                                            .clicked()
                                    })
                                    .inner;
                                if clicked || (enter && !q.is_empty() && !ran_enter) {
                                    actions.switch_custom =
                                        Some((stop.lat, stop.lon, Some(stop.name.clone())));
                                    hud.show_command_palette = false;
                                    hud.command_query.clear();
                                    ran_enter = true;
                                }
                            }

                            // 4. Saved Shots
                            for shot in hc.saved_shots {
                                if !q.is_empty()
                                    && !shot.name.to_lowercase().contains(&q)
                                    && !shot.location_name.to_lowercase().contains(&q)
                                {
                                    continue;
                                }
                                let clicked = ui
                                    .horizontal(|ui| {
                                        ui.label(
                                            egui::RichText::new("[Shot]")
                                                .monospace()
                                                .size(9.5)
                                                .color(Color32::from_rgb(192, 132, 252)),
                                        );
                                        ui.button(format!(
                                            "{} ({:.0}mm · {})",
                                            shot.name, shot.focal_mm, shot.location_name
                                        ))
                                        .clicked()
                                    })
                                    .inner;
                                if clicked || (enter && !q.is_empty() && !ran_enter) {
                                    actions.load_saved_shot = Some(shot.clone());
                                    hud.show_command_palette = false;
                                    hud.command_query.clear();
                                    ran_enter = true;
                                }
                            }

                            // 5. Discovered Trails
                            for tr in hc.trails.iter().take(12) {
                                if !q.is_empty() && !tr.name.to_lowercase().contains(&q) {
                                    continue;
                                }
                                let clicked = ui
                                    .horizontal(|ui| {
                                        ui.label(
                                            egui::RichText::new("[Trail]")
                                                .monospace()
                                                .size(9.5)
                                                .color(Color32::from_rgb(244, 114, 182)),
                                        );
                                        ui.button(format!(
                                            "{} ({:.1} mi · {})",
                                            tr.name,
                                            tr.distance_mi,
                                            tr.light_label()
                                        ))
                                        .clicked()
                                    })
                                    .inner;
                                if clicked || (enter && !q.is_empty() && !ran_enter) {
                                    actions.jump_to_trail_vantage =
                                        Some((tr.vantage_lat, tr.vantage_lon));
                                    hud.show_command_palette = false;
                                    hud.command_query.clear();
                                    ran_enter = true;
                                }
                            }
                        });
                    ui.add_space(4.0);
                    ui.label(
                        egui::RichText::new(
                            "Shortcuts: ⌘K Palette · Space Timelapse · [ / ] ±10 min · ⌘S Save Shot · ⌘E Shot Sheet · Drop .gpx/.kml",
                        )
                        .size(8.7)
                        .color(Color32::from_rgb(148, 163, 184)),
                    );
                });
        });
}

#[cfg(test)]
mod tests {
    use super::estimate_exposure_readout;

    #[test]
    fn test_nd_filter_exposure_scales_shutter_by_powers_of_two() {
        // Golden hour (sun_el = 6.0 deg, clear sky): base EV100 = 12.3, ISO 100, f/8 => 1/80s (~1/60s)
        let (ev0, s0, iso0) = estimate_exposure_readout(6.0, 1.0, 0.0, 0);
        let (ev3, s3, iso3) = estimate_exposure_readout(6.0, 1.0, 0.0, 3);
        let (ev6, s6, iso6) = estimate_exposure_readout(6.0, 1.0, 0.0, 6);
        let (ev10, s10, iso10) = estimate_exposure_readout(6.0, 1.0, 0.0, 10);

        assert!((ev0 - ev3).abs() < 1e-4 && (ev0 - ev6).abs() < 1e-4 && (ev0 - ev10).abs() < 1e-4);
        assert_eq!(iso0, 100);
        assert_eq!(iso3, 100);
        assert_eq!(iso6, 100);
        assert_eq!(iso10, 100);
        assert_eq!(s0, "1/60s", "Base golden-hour f/8 shutter should be 1/60s");
        assert_eq!(s3, "1/8s", "3-stop ND8 should lengthen shutter 8x to 1/8s");
        assert!(
            s6.ends_with('s') && !s6.starts_with("1/"),
            "6-stop ND64 should be ~0.8s, got {s6}"
        );
        assert!(
            s10.ends_with('s') && !s10.starts_with("1/"),
            "10-stop ND1000 should be ~13s, got {s10}"
        );
        let secs10: f32 = s10.trim_end_matches('s').parse().expect("numeric seconds");
        assert!(
            (11.0..=15.0).contains(&secs10),
            "10-stop ND1000 at EV12.3 f/8 should be ~13s, got {secs10}s"
        );
    }
}

