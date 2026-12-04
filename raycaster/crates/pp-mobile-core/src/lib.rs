//! `pp-mobile-core` — Shared Cross-Platform Rust 3D Engine Core for LightFinder Mobile.
//!
//! Powers:
//! - **iOS (SwiftUI + Metal)**: Native `CAMetalLayer` bound directly to `wgpu` (`PhotoRenderer`)
//! - **Android (Jetpack Compose + Vulkan)**: Native `ANativeWindow` bound directly to `wgpu`
//! - **Headless / CI**: Full offscreen 3D rendering & state machine unit tests on Linux/macOS

pub mod engine;
pub mod ffi;
pub mod presets;
pub mod state;
pub mod surface;

pub use engine::MobileEngine;
pub use presets::{builtin_presets, find_preset_by_slug, MobileLandmarkPreset};
pub use state::{
    MobileCameraMode, MobileDayLightWindow, MobileEngineConfig, MobileForecastSummary,
    MobileHazardBadge, MobilePipelineStatus, MobilePlaceResult, MobileQuantile, MobileSpotPick,
    MobileStateSnapshot, MobileSurfaceStyle, MobileWeatherOverride,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::{CStr, CString};

    #[test]
    fn test_presets_have_valid_coordinates() {
        let presets = builtin_presets();
        assert!(presets.len() >= 7);
        for p in &presets {
            assert!((-90.0..=90.0).contains(&p.lat));
            assert!((-180.0..=180.0).contains(&p.lon));
            assert!(p.default_lens_mm >= 14.0 && p.default_lens_mm <= 200.0);
        }
        assert_eq!(find_preset_by_slug("grand-teton").name, "Grand Teton");
        assert_eq!(find_preset_by_slug("unknown-slug").slug, "half-dome");
    }

    #[test]
    fn test_headless_engine_lifecycle_gestures_and_ffi() {
        let slug = CString::new("half-dome").unwrap();
        let cache = CString::new(
            std::env::temp_dir()
                .join("lf_mobile_test_cache")
                .to_string_lossy()
                .to_string(),
        )
        .unwrap();

        unsafe {
            let handle = ffi::lf_engine_create_headless(
                390,
                844,
                slug.as_ptr(),
                cache.as_ptr(),
                false,
            );
            assert!(
                !handle.is_null(),
                "Headless MobileEngine should initialize cleanly via FFI"
            );

            // Initial snapshot check
            let snap_ptr = ffi::lf_engine_snapshot_json(handle);
            assert!(!snap_ptr.is_null());
            let snap_str = CStr::from_ptr(snap_ptr).to_str().unwrap().to_string();
            ffi::lf_string_free(snap_ptr);

            let snap: MobileStateSnapshot = serde_json::from_str(&snap_str).unwrap();
            assert_eq!(snap.location_slug, "half-dome");
            assert_eq!(snap.camera_mode, MobileCameraMode::Orbit3D);
            assert!(snap.presets.len() >= 7);

            // First render should draw (dirty=true), second render with no changes should skip (dirty=false)
            assert!(ffi::lf_engine_render_if_needed(handle));
            assert!(!ffi::lf_engine_render_if_needed(handle));

            // Pinch zoom at off-center cursor & two-finger orbit mark scene dirty
            let prev_dist = snap.camera_distance_m;
            let prev_heading = snap.compass_heading_deg;
            ffi::lf_engine_pinch_zoom_at(handle, 1.4, 0.72, 0.35);
            ffi::lf_engine_two_finger_orbit(handle, 0.0, -12.0, 15.0);
            assert!(ffi::lf_engine_render_if_needed(handle));

            let snap2_ptr = ffi::lf_engine_snapshot_json(handle);
            let snap2: MobileStateSnapshot =
                serde_json::from_str(CStr::from_ptr(snap2_ptr).to_str().unwrap()).unwrap();
            ffi::lf_string_free(snap2_ptr);
            assert!(snap2.camera_distance_m < prev_dist);
            // Clockwise 2-finger twist (+15 deg) decreases yaw_deg, which increases compass_heading_deg by +15 deg
            let expected_heading = (prev_heading + 15.0).rem_euclid(360.0);
            assert!(
                (snap2.compass_heading_deg - expected_heading).abs() < 0.25,
                "Expected heading ~{}, got {}",
                expected_heading,
                snap2.compass_heading_deg
            );

            // Last error should be empty after clean initialization
            let err_ptr = ffi::lf_engine_last_error();
            assert!(!err_ptr.is_null());
            let err_str = CStr::from_ptr(err_ptr).to_str().unwrap().to_string();
            ffi::lf_string_free(err_ptr);
            assert!(err_str.is_empty(), "Unexpected FFI error: {}", err_str);

            // Switch to Lens Viewfinder & verify focal length + FOV calculation
            ffi::lf_engine_set_camera_mode(handle, MobileCameraMode::LensViewfinder as u32);
            ffi::lf_engine_set_focal_length_mm(handle, 24.0);
            ffi::lf_engine_set_device_attitude(handle, 82.5, 11.0);
            ffi::lf_engine_jump_astro(handle);
            assert!(ffi::lf_engine_render_if_needed(handle));

            let snap3_ptr = ffi::lf_engine_snapshot_json(handle);
            let snap3: MobileStateSnapshot =
                serde_json::from_str(CStr::from_ptr(snap3_ptr).to_str().unwrap()).unwrap();
            ffi::lf_string_free(snap3_ptr);
            assert_eq!(snap3.camera_mode, MobileCameraMode::LensViewfinder);
            assert!((snap3.focal_length_mm - 24.0).abs() < 0.01);
            assert!((snap3.compass_heading_deg - 82.5).abs() < 0.1);
            assert!((snap3.camera_pitch_deg - 11.0).abs() < 0.1);
            // 24mm full-frame vertical FOV = 2 * atan(12 / 24) ≈ 53.13°
            assert!((snap3.vertical_fov_deg - 53.13).abs() < 0.3);

            // Weather override & surface style switches
            ffi::lf_engine_set_weather_override(handle, MobileWeatherOverride::Fog as u32);
            ffi::lf_engine_set_surface_style(handle, MobileSurfaceStyle::Topo as u32);
            ffi::lf_engine_set_quantile(handle, MobileQuantile::P90 as u32);
            assert!(ffi::lf_engine_render_if_needed(handle));

            // Timelapse tick advances local hour and marks dirty
            ffi::lf_engine_set_timelapse(handle, true);
            assert!(ffi::lf_engine_tick(handle, 0.2));
            assert!(ffi::lf_engine_render_if_needed(handle));

            ffi::lf_engine_destroy(handle);
        }
    }
}
