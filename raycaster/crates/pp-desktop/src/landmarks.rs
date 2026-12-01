//! Curated iconic outdoor photography landmarks with camera framing defaults.

use pp_render::{CameraMode, SceneCamera};
use glam::Vec3;

#[derive(Debug, Clone)]
pub struct LandmarkPreset {
    pub slug: &'static str,
    pub name: &'static str,
    pub region: &'static str,
    pub lat: f64,
    pub lon: f64,
    pub elev_m: f64,
    pub default_yaw_deg: f32,
    pub default_pitch_deg: f32,
    pub default_dist_m: f32,
    #[allow(dead_code)]
    pub default_sunset_hour: f32,
}

pub const PRESET_LANDMARKS: &[LandmarkPreset] = &[
    LandmarkPreset {
        slug: "half-dome",
        name: "Half Dome",
        region: "Yosemite Valley, CA",
        lat: 37.7459,
        lon: -119.5332,
        elev_m: 2693.0,
        default_yaw_deg: 232.0,
        default_pitch_deg: 17.0,
        default_dist_m: 4400.0,
        default_sunset_hour: 17.6,
    },
    LandmarkPreset {
        slug: "el-capitan",
        name: "El Capitan",
        region: "Yosemite Valley, CA",
        lat: 37.7341,
        lon: -119.6377,
        elev_m: 2307.0,
        default_yaw_deg: 196.0,
        default_pitch_deg: 15.0,
        default_dist_m: 3800.0,
        default_sunset_hour: 17.5,
    },
    LandmarkPreset {
        slug: "mt-tam",
        name: "Mt. Tamalpais",
        region: "Marin Coast, CA",
        lat: 37.9235,
        lon: -122.5965,
        elev_m: 784.0,
        default_yaw_deg: 155.0,
        default_pitch_deg: 14.0,
        default_dist_m: 5800.0,
        default_sunset_hour: 17.7,
    },
    LandmarkPreset {
        slug: "san-francisco",
        name: "San Francisco",
        region: "Golden Gate / Twin Peaks, CA",
        lat: 37.8199,
        lon: -122.4783,
        elev_m: 227.0,
        default_yaw_deg: 140.0,
        default_pitch_deg: 16.0,
        default_dist_m: 5600.0,
        default_sunset_hour: 17.5,
    },
    LandmarkPreset {
        slug: "grand-teton",
        name: "Grand Teton",
        region: "Teton Range, WY",
        lat: 43.7412,
        lon: -110.8024,
        elev_m: 4199.0,
        default_yaw_deg: 112.0,
        default_pitch_deg: 15.0,
        default_dist_m: 6200.0,
        default_sunset_hour: 7.4, // Iconic Teton sunrise glow on East face
    },
    LandmarkPreset {
        slug: "mt-rainier",
        name: "Mt. Rainier",
        region: "Cascade Range, WA",
        lat: 46.8523,
        lon: -121.7603,
        elev_m: 4392.0,
        default_yaw_deg: 175.0,
        default_pitch_deg: 16.0,
        default_dist_m: 9800.0,
        default_sunset_hour: 17.4,
    },
    LandmarkPreset {
        slug: "moab",
        name: "Delicate Arch",
        region: "Arches / Moab, UT",
        lat: 38.7436,
        lon: -109.4993,
        elev_m: 1465.0,
        default_yaw_deg: 215.0,
        default_pitch_deg: 18.0,
        default_dist_m: 4600.0,
        default_sunset_hour: 17.5,
    },
];

impl LandmarkPreset {
    pub fn default_camera(&self, center_elev_m: f32) -> SceneCamera {
        let mut cam = SceneCamera::default();
        cam.mode = CameraMode::Orbit;
        cam.target = Vec3::new(0.0, center_elev_m - 120.0, 0.0);
        cam.yaw_deg = self.default_yaw_deg;
        cam.pitch_deg = self.default_pitch_deg;
        cam.distance_m = self.default_dist_m;
        cam.focal_length_mm = 35.0;
        cam.eye_pos = Vec3::new(-2800.0, center_elev_m - 260.0, 2400.0);
        cam.look_az_deg = 50.0;
        cam.look_pitch_deg = 5.0;
        cam
    }
}

pub fn find_preset(slug: &str) -> &'static LandmarkPreset {
    PRESET_LANDMARKS
        .iter()
        .find(|p| p.slug.eq_ignore_ascii_case(slug))
        .unwrap_or(&PRESET_LANDMARKS[0])
}
