//! Serializable mobile HUD state snapshots & configuration enums shared across SwiftUI & Android.

use crate::presets::MobileLandmarkPreset;
use pp_render::{CameraMode, SurfaceStyle};
use pp_weather::{ForecastQuantile, PrecipKind, WeatherVisualState};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u32)]
pub enum MobileCameraMode {
    Orbit3D = 0,
    Map2D = 1,
    LensViewfinder = 2,
}

impl From<u32> for MobileCameraMode {
    fn from(v: u32) -> Self {
        match v {
            1 => Self::Map2D,
            2 => Self::LensViewfinder,
            _ => Self::Orbit3D,
        }
    }
}

impl From<MobileCameraMode> for CameraMode {
    fn from(m: MobileCameraMode) -> Self {
        match m {
            MobileCameraMode::Orbit3D => CameraMode::Orbit,
            MobileCameraMode::Map2D => CameraMode::Map2D,
            MobileCameraMode::LensViewfinder => CameraMode::Viewfinder,
        }
    }
}

impl From<CameraMode> for MobileCameraMode {
    fn from(m: CameraMode) -> Self {
        match m {
            CameraMode::Orbit => MobileCameraMode::Orbit3D,
            CameraMode::Map2D => MobileCameraMode::Map2D,
            CameraMode::Viewfinder => MobileCameraMode::LensViewfinder,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u32)]
pub enum MobileSurfaceStyle {
    Photoreal = 0,
    Topo = 1,
    Relief = 2,
}

impl From<u32> for MobileSurfaceStyle {
    fn from(v: u32) -> Self {
        match v {
            1 => Self::Topo,
            2 => Self::Relief,
            _ => Self::Photoreal,
        }
    }
}

impl From<MobileSurfaceStyle> for SurfaceStyle {
    fn from(s: MobileSurfaceStyle) -> Self {
        match s {
            MobileSurfaceStyle::Photoreal => SurfaceStyle::Photoreal,
            MobileSurfaceStyle::Topo => SurfaceStyle::Topo,
            MobileSurfaceStyle::Relief => SurfaceStyle::Relief,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u32)]
pub enum MobileWeatherOverride {
    Live = 0,
    Clear = 1,
    Rain = 2,
    Snow = 3,
    Fog = 4,
}

impl From<u32> for MobileWeatherOverride {
    fn from(v: u32) -> Self {
        match v {
            1 => Self::Clear,
            2 => Self::Rain,
            3 => Self::Snow,
            4 => Self::Fog,
            _ => Self::Live,
        }
    }
}

impl MobileWeatherOverride {
    pub fn apply(self, base: WeatherVisualState, target_elev_m: f32) -> WeatherVisualState {
        match self {
            Self::Live => base,
            Self::Clear => WeatherVisualState {
                precip_kind: PrecipKind::None,
                rain_intensity: 0.0,
                snow_intensity: 0.0,
                surface_wetness: 0.0,
                snow_line_m: (target_elev_m + 650.0).max(3100.0),
                snow_cover_factor: 0.20,
                cloud_low: 0.20,
                cloud_mid: 0.34,
                cloud_high: 0.46,
                cloud_base_m: (target_elev_m + 1500.0).clamp(3400.0, 4800.0),
                cloud_top_m: (target_elev_m + 3400.0).clamp(5400.0, 7200.0),
                fog_density: 0.0,
                direct_transmittance: 0.90,
                storm_darkening: 0.0,
                sun_beam_rgb: [1.0, 0.64, 0.24],
                sky_fire_intensity: 0.85,
                ..base
            },
            Self::Rain => WeatherVisualState {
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
            Self::Snow => WeatherVisualState {
                precip_kind: PrecipKind::Snow,
                rain_intensity: 0.0,
                snow_intensity: 0.88,
                surface_wetness: 0.12,
                snow_line_m: (target_elev_m - 1200.0).max(300.0),
                snow_cover_factor: 0.95,
                cloud_low: 0.94,
                cloud_mid: 0.92,
                cloud_high: 0.76,
                cloud_base_m: (target_elev_m + 320.0).clamp(900.0, 3800.0),
                cloud_top_m: (target_elev_m + 3400.0).clamp(4400.0, 8000.0),
                fog_base_m: (target_elev_m - 900.0).max(0.0),
                fog_top_m: (target_elev_m - 250.0).max(150.0),
                fog_density: 0.26,
                wind_east_ms: 6.2,
                wind_north_ms: -2.4,
                aod_550: 0.12,
                direct_transmittance: 0.05,
                storm_darkening: 0.82,
                sun_beam_rgb: [0.68, 0.75, 0.86],
                sky_fire_intensity: 0.0,
            },
            Self::Fog => WeatherVisualState {
                precip_kind: PrecipKind::None,
                rain_intensity: 0.0,
                snow_intensity: 0.0,
                surface_wetness: 0.30,
                snow_line_m: (target_elev_m + 800.0).max(3100.0),
                snow_cover_factor: 0.10,
                cloud_low: 0.42,
                cloud_mid: 0.18,
                cloud_high: 0.25,
                cloud_base_m: (target_elev_m + 1400.0).clamp(2400.0, 4800.0),
                cloud_top_m: (target_elev_m + 3000.0).clamp(4200.0, 6800.0),
                fog_base_m: (target_elev_m - 1200.0).max(0.0),
                fog_top_m: (target_elev_m - 140.0).max(180.0),
                fog_density: 0.92,
                wind_east_ms: 2.2,
                wind_north_ms: 0.8,
                aod_550: 0.10,
                direct_transmittance: 0.86,
                storm_darkening: 0.0,
                sun_beam_rgb: [1.0, 0.66, 0.28],
                sky_fire_intensity: 0.68,
            },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u32)]
pub enum MobileQuantile {
    P10 = 0,
    P50 = 1,
    P90 = 2,
}

impl From<u32> for MobileQuantile {
    fn from(v: u32) -> Self {
        match v {
            0 => Self::P10,
            2 => Self::P90,
            _ => Self::P50,
        }
    }
}

impl From<MobileQuantile> for ForecastQuantile {
    fn from(q: MobileQuantile) -> Self {
        match q {
            MobileQuantile::P10 => ForecastQuantile::P10,
            MobileQuantile::P50 => ForecastQuantile::P50,
            MobileQuantile::P90 => ForecastQuantile::P90,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MobileEngineConfig {
    pub initial_slug: String,
    pub cache_dir: String,
    pub api_base_url: Option<String>,
    pub width: u32,
    pub height: u32,
    pub span_km: f64,
    /// When false, engine skips network fetches (useful for instant unit tests & offline launch).
    pub enable_network: bool,
}

impl Default for MobileEngineConfig {
    fn default() -> Self {
        Self {
            initial_slug: "half-dome".into(),
            cache_dir: String::new(),
            api_base_url: None,
            width: 1170,
            height: 2532,
            span_km: 28.0,
            enable_network: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MobilePipelineStatus {
    pub terrain_ready: bool,
    pub weather_tier: u8,
    pub clouds_ready: bool,
    pub trails_count: usize,
    pub status_label: String,
    pub is_loading: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MobileDayLightWindow {
    pub date: String,
    pub phase: String,
    pub local_hour: f32,
    pub quality_score: u8,
    pub grade: String,
    pub summary: String,
    pub cloud_pct: f32,
    pub gate_trans_pct: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MobileHazardBadge {
    pub icon: String,
    pub label: String,
    pub detail: String,
    pub severity: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MobileForecastSummary {
    pub available: bool,
    pub headline: String,
    pub brief_line: String,
    pub conditions_pill: String,
    pub confidence: String,
    pub quality_score: u8,
    pub quality_grade: String,
    pub quality_summary: String,
    pub p10_score: u8,
    pub p50_score: u8,
    pub p90_score: u8,
    pub cloud_low_pct: f32,
    pub cloud_mid_pct: f32,
    pub cloud_high_pct: f32,
    pub temp_f: f32,
    pub wind_mph: f32,
    pub precip_mm: f32,
    pub direct_transmittance_pct: f32,
    pub sky_fire_pct: f32,
    pub model_agreement_pct: f32,
    pub uncertainty_driver: String,
    pub swing_warning: Option<String>,
    pub satellite_callout: Option<String>,
    pub hazards: Vec<MobileHazardBadge>,
    pub seven_day_windows: Vec<MobileDayLightWindow>,
}

impl Default for MobileForecastSummary {
    fn default() -> Self {
        Self {
            available: false,
            headline: "Loading live forecast…".into(),
            brief_line: "Fetching NWS + Open-Meteo + HRRR 3 km corridor.".into(),
            conditions_pill: "Syncing atmosphere…".into(),
            confidence: "Pending".into(),
            quality_score: 0,
            quality_grade: "Pending".into(),
            quality_summary: String::new(),
            p10_score: 0,
            p50_score: 0,
            p90_score: 0,
            cloud_low_pct: 0.0,
            cloud_mid_pct: 0.0,
            cloud_high_pct: 0.0,
            temp_f: 55.0,
            wind_mph: 5.0,
            precip_mm: 0.0,
            direct_transmittance_pct: 78.0,
            sky_fire_pct: 0.0,
            model_agreement_pct: 0.0,
            uncertainty_driver: String::new(),
            swing_warning: None,
            satellite_callout: None,
            hazards: Vec::new(),
            seven_day_windows: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MobileSpotPick {
    pub lat: f64,
    pub lon: f64,
    pub elev_m: f32,
    pub elev_ft: f32,
    pub slope_deg: f32,
    pub distance_to_subject_km: f32,
    pub bearing_to_subject_deg: f32,
    pub is_sunlit: bool,
    pub label: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MobilePlaceResult {
    pub name: String,
    pub subtitle: String,
    pub lat: f64,
    pub lon: f64,
    pub elev_m: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MobileStateSnapshot {
    pub location_slug: String,
    pub location_name: String,
    pub location_region: String,
    pub lat: f64,
    pub lon: f64,
    pub center_elev_m: f32,
    pub date_str: String,
    pub local_hour: f32,
    pub sunrise_golden_hour: f32,
    pub sunset_golden_hour: f32,
    pub best_astro_hour: f32,
    pub sun_azimuth_deg: f32,
    pub sun_elevation_deg: f32,
    pub moon_azimuth_deg: f32,
    pub moon_elevation_deg: f32,
    pub moon_illum_pct: f32,
    pub moon_phase_name: String,
    pub camera_mode: MobileCameraMode,
    pub compass_heading_deg: f32,
    pub camera_pitch_deg: f32,
    pub camera_distance_m: f32,
    pub focal_length_mm: f32,
    pub horizontal_fov_deg: f32,
    pub vertical_fov_deg: f32,
    pub surface_style: MobileSurfaceStyle,
    pub weather_override: MobileWeatherOverride,
    pub quantile: MobileQuantile,
    pub show_volumetric_clouds: bool,
    pub show_light_rays: bool,
    pub show_trails: bool,
    pub show_trees: bool,
    pub show_precip: bool,
    pub is_timelapse_playing: bool,
    pub pipeline: MobilePipelineStatus,
    pub forecast: MobileForecastSummary,
    pub picked_spot: Option<MobileSpotPick>,
    pub presets: Vec<MobileLandmarkPreset>,
}
