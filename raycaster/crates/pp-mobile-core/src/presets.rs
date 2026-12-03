//! Curated LightFinder landmark presets shared across iOS & Android mobile clients.

use glam::Vec3;
use pp_render::{CameraMode, SceneCamera};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MobileLandmarkPreset {
    pub slug: String,
    pub name: String,
    pub region: String,
    pub lat: f64,
    pub lon: f64,
    pub elev_m: f64,
    pub default_yaw_deg: f32,
    pub default_pitch_deg: f32,
    pub default_dist_m: f32,
    pub default_hour: f32,
    pub default_lens_mm: f32,
}

pub fn builtin_presets() -> Vec<MobileLandmarkPreset> {
    vec![
        MobileLandmarkPreset {
            slug: "half-dome".into(),
            name: "Half Dome".into(),
            region: "Yosemite Valley, CA".into(),
            lat: 37.7459,
            lon: -119.5332,
            elev_m: 2693.0,
            default_yaw_deg: 232.0,
            default_pitch_deg: 17.0,
            default_dist_m: 4400.0,
            default_hour: 17.6,
            default_lens_mm: 50.0,
        },
        MobileLandmarkPreset {
            slug: "el-capitan".into(),
            name: "El Capitan".into(),
            region: "Yosemite Valley, CA".into(),
            lat: 37.7341,
            lon: -119.6377,
            elev_m: 2307.0,
            default_yaw_deg: 196.0,
            default_pitch_deg: 15.0,
            default_dist_m: 3800.0,
            default_hour: 17.5,
            default_lens_mm: 35.0,
        },
        MobileLandmarkPreset {
            slug: "mt-tam".into(),
            name: "Mt. Tamalpais".into(),
            region: "Marin Coast, CA".into(),
            lat: 37.9235,
            lon: -122.5965,
            elev_m: 784.0,
            default_yaw_deg: 155.0,
            default_pitch_deg: 14.0,
            default_dist_m: 5800.0,
            default_hour: 17.7,
            default_lens_mm: 35.0,
        },
        MobileLandmarkPreset {
            slug: "san-francisco".into(),
            name: "San Francisco".into(),
            region: "Golden Gate / Marin Headlands, CA".into(),
            lat: 37.8199,
            lon: -122.4783,
            elev_m: 227.0,
            default_yaw_deg: 140.0,
            default_pitch_deg: 16.0,
            default_dist_m: 5600.0,
            default_hour: 17.5,
            default_lens_mm: 35.0,
        },
        MobileLandmarkPreset {
            slug: "grand-teton".into(),
            name: "Grand Teton".into(),
            region: "Teton Range, WY".into(),
            lat: 43.7412,
            lon: -110.8024,
            elev_m: 4199.0,
            default_yaw_deg: 112.0,
            default_pitch_deg: 15.0,
            default_dist_m: 6200.0,
            default_hour: 7.4,
            default_lens_mm: 50.0,
        },
        MobileLandmarkPreset {
            slug: "mt-rainier".into(),
            name: "Mt. Rainier".into(),
            region: "Cascade Range, WA".into(),
            lat: 46.8523,
            lon: -121.7603,
            elev_m: 4392.0,
            default_yaw_deg: 175.0,
            default_pitch_deg: 16.0,
            default_dist_m: 9800.0,
            default_hour: 17.4,
            default_lens_mm: 70.0,
        },
        MobileLandmarkPreset {
            slug: "moab".into(),
            name: "Delicate Arch".into(),
            region: "Arches / Moab, UT".into(),
            lat: 38.7436,
            lon: -109.4993,
            elev_m: 1465.0,
            default_yaw_deg: 215.0,
            default_pitch_deg: 18.0,
            default_dist_m: 4600.0,
            default_hour: 17.5,
            default_lens_mm: 24.0,
        },
    ]
}

pub fn find_preset_by_slug(slug: &str) -> MobileLandmarkPreset {
    let presets = builtin_presets();
    presets
        .iter()
        .find(|p| p.slug.eq_ignore_ascii_case(slug))
        .cloned()
        .unwrap_or_else(|| presets[0].clone())
}

impl MobileLandmarkPreset {
    pub fn default_camera(&self, center_elev_m: f32) -> SceneCamera {
        let mut cam = SceneCamera::default();
        cam.mode = CameraMode::Orbit;
        cam.target = Vec3::new(0.0, center_elev_m - 120.0, 0.0);
        cam.yaw_deg = self.default_yaw_deg;
        cam.pitch_deg = self.default_pitch_deg;
        cam.distance_m = self.default_dist_m;
        cam.focal_length_mm = self.default_lens_mm;
        cam.eye_pos = Vec3::new(-2800.0, center_elev_m - 260.0, 2400.0);
        cam.look_az_deg = 50.0;
        cam.look_pitch_deg = 5.0;
        cam
    }
}
