//! Panic-safe C-ABI FFI surface for LightFinder Mobile (iOS SwiftUI & Android JNI/NDK).
//!
//! All `lf_*` functions catch Rust panics before crossing the FFI boundary.
//! Any `*mut c_char` returned by `lf_engine_*_json` MUST be freed with `lf_string_free`.

use crate::engine::MobileEngine;
use crate::state::{
    MobileCameraMode, MobileEngineConfig, MobileQuantile, MobileSurfaceStyle,
    MobileWeatherOverride,
};
use std::ffi::{c_char, c_void, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Mutex;

static LAST_ERROR: Mutex<String> = Mutex::new(String::new());

fn set_last_error(msg: impl Into<String>) {
    let s = msg.into();
    eprintln!("[pp-mobile-core] {}", s);
    if let Ok(mut guard) = LAST_ERROR.lock() {
        *guard = s;
    }
}

pub struct LfEngineHandle {
    inner: MobileEngine,
}

fn cstr_to_string(ptr: *const c_char) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .ok()
        .map(|s| s.to_string())
}

fn string_to_c_ptr(s: String) -> *mut c_char {
    match CString::new(s) {
        Ok(cs) => cs.into_raw(),
        Err(_) => CString::new("{}").unwrap().into_raw(),
    }
}

fn build_config(
    initial_slug: *const c_char,
    cache_dir: *const c_char,
    api_base_url: *const c_char,
    width: u32,
    height: u32,
    enable_network: bool,
) -> MobileEngineConfig {
    let mut cfg = MobileEngineConfig::default();
    if let Some(s) = cstr_to_string(initial_slug).filter(|s| !s.trim().is_empty()) {
        cfg.initial_slug = s;
    }
    if let Some(c) = cstr_to_string(cache_dir) {
        cfg.cache_dir = c;
    }
    cfg.api_base_url = cstr_to_string(api_base_url).filter(|s| !s.trim().is_empty());
    cfg.width = width.max(64);
    cfg.height = height.max(64);
    cfg.enable_network = enable_network;
    cfg
}

/// Returns the last error message from `lf_engine_*` creation/render calls (empty if none).
/// Caller must free with `lf_string_free`.
#[no_mangle]
pub unsafe extern "C" fn lf_engine_last_error() -> *mut c_char {
    let msg = LAST_ERROR
        .lock()
        .map(|g| g.clone())
        .unwrap_or_default();
    string_to_c_ptr(msg)
}

/// Creates a LightFinder engine attached to an iOS/macOS `CAMetalLayer *`.
/// Returns null on error (inspect `lf_engine_last_error()`).
#[no_mangle]
pub unsafe extern "C" fn lf_engine_create_metal(
    metal_layer_ptr: *mut c_void,
    width: u32,
    height: u32,
    initial_slug: *const c_char,
    cache_dir: *const c_char,
    api_base_url: *const c_char,
) -> *mut LfEngineHandle {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let cfg = build_config(initial_slug, cache_dir, api_base_url, width, height, true);
        MobileEngine::new_metal_layer(metal_layer_ptr, cfg)
    }));
    match res {
        Ok(Ok(engine)) => Box::into_raw(Box::new(LfEngineHandle { inner: engine })),
        Ok(Err(e)) => {
            set_last_error(format!("lf_engine_create_metal failed: {:#}", e));
            std::ptr::null_mut()
        }
        Err(_) => {
            set_last_error("lf_engine_create_metal panicked inside Rust");
            std::ptr::null_mut()
        }
    }
}

/// Creates a LightFinder engine attached to an Android `ANativeWindow *` (Vulkan).
/// Returns null on error (inspect `lf_engine_last_error()`).
#[no_mangle]
pub unsafe extern "C" fn lf_engine_create_android_window(
    android_window_ptr: *mut c_void,
    width: u32,
    height: u32,
    initial_slug: *const c_char,
    cache_dir: *const c_char,
    api_base_url: *const c_char,
) -> *mut LfEngineHandle {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let cfg = build_config(initial_slug, cache_dir, api_base_url, width, height, true);
        MobileEngine::new_android_window(android_window_ptr, cfg)
    }));
    match res {
        Ok(Ok(engine)) => Box::into_raw(Box::new(LfEngineHandle { inner: engine })),
        Ok(Err(e)) => {
            set_last_error(format!("lf_engine_create_android_window failed: {:#}", e));
            std::ptr::null_mut()
        }
        Err(_) => {
            set_last_error("lf_engine_create_android_window panicked inside Rust");
            std::ptr::null_mut()
        }
    }
}

/// Creates a headless LightFinder engine (for tests, previews, and offscreen PNG renders).
#[no_mangle]
pub unsafe extern "C" fn lf_engine_create_headless(
    width: u32,
    height: u32,
    initial_slug: *const c_char,
    cache_dir: *const c_char,
    enable_network: bool,
) -> *mut LfEngineHandle {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let cfg = build_config(
            initial_slug,
            cache_dir,
            std::ptr::null(),
            width,
            height,
            enable_network,
        );
        MobileEngine::new_headless(cfg)
    }));
    match res {
        Ok(Ok(engine)) => Box::into_raw(Box::new(LfEngineHandle { inner: engine })),
        Ok(Err(e)) => {
            set_last_error(format!("lf_engine_create_headless failed: {:#}", e));
            std::ptr::null_mut()
        }
        Err(_) => {
            set_last_error("lf_engine_create_headless panicked inside Rust");
            std::ptr::null_mut()
        }
    }
}

/// Destroys a LightFinder engine handle. Safe to call with null.
#[no_mangle]
pub unsafe extern "C" fn lf_engine_destroy(handle: *mut LfEngineHandle) {
    if !handle.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            drop(Box::from_raw(handle));
        }));
    }
}

/// Frees any UTF-8 C string returned by `lf_engine_*_json`. Safe to call with null.
#[no_mangle]
pub unsafe extern "C" fn lf_string_free(ptr: *mut c_char) {
    if !ptr.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            drop(CString::from_raw(ptr));
        }));
    }
}

#[no_mangle]
pub unsafe extern "C" fn lf_engine_resize(handle: *mut LfEngineHandle, width: u32, height: u32) {
    let Some(h) = handle.as_mut() else { return };
    let _ = catch_unwind(AssertUnwindSafe(|| {
        h.inner.resize(width, height);
    }));
}

/// Advances async terrain/weather/cloud jobs & timelapse. Returns `true` if HUD state changed.
#[no_mangle]
pub unsafe extern "C" fn lf_engine_tick(handle: *mut LfEngineHandle, dt_secs: f32) -> bool {
    let Some(h) = handle.as_mut() else {
        return false;
    };
    catch_unwind(AssertUnwindSafe(|| h.inner.tick(dt_secs))).unwrap_or(false)
}

/// Renders & presents a GPU frame ONLY if scene state is dirty. Returns `true` if a frame rendered.
#[no_mangle]
pub unsafe extern "C" fn lf_engine_render_if_needed(handle: *mut LfEngineHandle) -> bool {
    let Some(h) = handle.as_mut() else {
        return false;
    };
    catch_unwind(AssertUnwindSafe(|| {
        h.inner.render_if_needed().unwrap_or(false)
    }))
    .unwrap_or(false)
}

/// Returns a newly allocated UTF-8 JSON snapshot (`MobileStateSnapshot`). Free with `lf_string_free`.
#[no_mangle]
pub unsafe extern "C" fn lf_engine_snapshot_json(handle: *mut LfEngineHandle) -> *mut c_char {
    let Some(h) = handle.as_ref() else {
        return std::ptr::null_mut();
    };
    let json = catch_unwind(AssertUnwindSafe(|| {
        serde_json::to_string(&h.inner.snapshot()).unwrap_or_else(|_| "{}".into())
    }))
    .unwrap_or_else(|_| "{}".into());
    string_to_c_ptr(json)
}

/// Searches places via geocoding and returns a UTF-8 JSON array of `MobilePlaceResult`.
#[no_mangle]
pub unsafe extern "C" fn lf_engine_search_places_json(
    handle: *mut LfEngineHandle,
    query: *const c_char,
) -> *mut c_char {
    let Some(h) = handle.as_ref() else {
        return std::ptr::null_mut();
    };
    let q = cstr_to_string(query).unwrap_or_default();
    let json = catch_unwind(AssertUnwindSafe(|| {
        let results = h.inner.search_places(&q);
        serde_json::to_string(&results).unwrap_or_else(|_| "[]".into())
    }))
    .unwrap_or_else(|_| "[]".into());
    string_to_c_ptr(json)
}

// -----------------------------------------------------------------------------
// Touch Gestures
// -----------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn lf_engine_pan_begin(
    handle: *mut LfEngineHandle,
    uv_x: f32,
    uv_y: f32,
) {
    let Some(h) = handle.as_mut() else { return };
    let _ = catch_unwind(AssertUnwindSafe(|| h.inner.begin_pan(uv_x, uv_y)));
}

#[no_mangle]
pub unsafe extern "C" fn lf_engine_pan_move(
    handle: *mut LfEngineHandle,
    uv_x: f32,
    uv_y: f32,
    dx_px: f32,
    dy_px: f32,
) {
    let Some(h) = handle.as_mut() else { return };
    let _ = catch_unwind(AssertUnwindSafe(|| {
        h.inner.update_pan(uv_x, uv_y, dx_px, dy_px);
    }));
}

#[no_mangle]
pub unsafe extern "C" fn lf_engine_pan_end(handle: *mut LfEngineHandle) {
    let Some(h) = handle.as_mut() else { return };
    let _ = catch_unwind(AssertUnwindSafe(|| h.inner.end_pan()));
}

#[no_mangle]
pub unsafe extern "C" fn lf_engine_pinch_zoom(handle: *mut LfEngineHandle, scale_delta: f32) {
    let Some(h) = handle.as_mut() else { return };
    let _ = catch_unwind(AssertUnwindSafe(|| h.inner.apply_pinch_zoom(scale_delta)));
}

#[no_mangle]
pub unsafe extern "C" fn lf_engine_pinch_zoom_at(
    handle: *mut LfEngineHandle,
    scale_delta: f32,
    uv_x: f32,
    uv_y: f32,
) {
    let Some(h) = handle.as_mut() else { return };
    let _ = catch_unwind(AssertUnwindSafe(|| {
        h.inner.apply_pinch_zoom_at(scale_delta, uv_x, uv_y);
    }));
}

#[no_mangle]
pub unsafe extern "C" fn lf_engine_two_finger_orbit(
    handle: *mut LfEngineHandle,
    dx_px: f32,
    dy_px: f32,
    rotation_delta_deg: f32,
) {
    let Some(h) = handle.as_mut() else { return };
    let _ = catch_unwind(AssertUnwindSafe(|| {
        h.inner
            .apply_two_finger_orbit(dx_px, dy_px, rotation_delta_deg);
    }));
}

#[no_mangle]
pub unsafe extern "C" fn lf_engine_tap(
    handle: *mut LfEngineHandle,
    uv_x: f32,
    uv_y: f32,
    enter_viewfinder: bool,
) -> bool {
    let Some(h) = handle.as_mut() else {
        return false;
    };
    catch_unwind(AssertUnwindSafe(|| {
        h.inner.tap_screen(uv_x, uv_y, enter_viewfinder).is_some()
    }))
    .unwrap_or(false)
}

#[no_mangle]
pub unsafe extern "C" fn lf_engine_double_tap(
    handle: *mut LfEngineHandle,
    uv_x: f32,
    uv_y: f32,
) {
    let Some(h) = handle.as_mut() else { return };
    let _ = catch_unwind(AssertUnwindSafe(|| h.inner.double_tap_screen(uv_x, uv_y)));
}

#[no_mangle]
pub unsafe extern "C" fn lf_engine_place_tripod_at_picked_spot(
    handle: *mut LfEngineHandle,
) -> bool {
    let Some(h) = handle.as_mut() else {
        return false;
    };
    catch_unwind(AssertUnwindSafe(|| h.inner.place_tripod_at_picked_spot())).unwrap_or(false)
}

#[no_mangle]
pub unsafe extern "C" fn lf_engine_clear_picked_spot(handle: *mut LfEngineHandle) {
    let Some(h) = handle.as_mut() else { return };
    let _ = catch_unwind(AssertUnwindSafe(|| h.inner.clear_picked_spot()));
}

#[no_mangle]
pub unsafe extern "C" fn lf_engine_set_device_attitude(
    handle: *mut LfEngineHandle,
    heading_deg: f32,
    pitch_deg: f32,
) {
    let Some(h) = handle.as_mut() else { return };
    let _ = catch_unwind(AssertUnwindSafe(|| {
        h.inner.set_device_attitude(heading_deg, pitch_deg);
    }));
}

// -----------------------------------------------------------------------------
// Location, Camera, Time, Lens, Weather & Scene Controls
// -----------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn lf_engine_select_preset(
    handle: *mut LfEngineHandle,
    slug: *const c_char,
) {
    let Some(h) = handle.as_mut() else { return };
    if let Some(s) = cstr_to_string(slug) {
        let _ = catch_unwind(AssertUnwindSafe(|| h.inner.select_preset(&s)));
    }
}

#[no_mangle]
pub unsafe extern "C" fn lf_engine_select_location(
    handle: *mut LfEngineHandle,
    name: *const c_char,
    region: *const c_char,
    lat: f64,
    lon: f64,
    elev_m: f64,
) {
    let Some(h) = handle.as_mut() else { return };
    let name_s = cstr_to_string(name).unwrap_or_else(|| "Custom Spot".into());
    let region_s = cstr_to_string(region).unwrap_or_default();
    let _ = catch_unwind(AssertUnwindSafe(|| {
        h.inner.select_location(name_s, region_s, lat, lon, elev_m);
    }));
}

#[no_mangle]
pub unsafe extern "C" fn lf_engine_set_camera_mode(handle: *mut LfEngineHandle, mode: u32) {
    let Some(h) = handle.as_mut() else { return };
    let _ = catch_unwind(AssertUnwindSafe(|| {
        h.inner.set_camera_mode(MobileCameraMode::from(mode));
    }));
}

#[no_mangle]
pub unsafe extern "C" fn lf_engine_reset_north_up(handle: *mut LfEngineHandle) {
    let Some(h) = handle.as_mut() else { return };
    let _ = catch_unwind(AssertUnwindSafe(|| h.inner.reset_north_up()));
}

#[no_mangle]
pub unsafe extern "C" fn lf_engine_set_focal_length_mm(handle: *mut LfEngineHandle, mm: f32) {
    let Some(h) = handle.as_mut() else { return };
    let _ = catch_unwind(AssertUnwindSafe(|| h.inner.set_focal_length_mm(mm)));
}

#[no_mangle]
pub unsafe extern "C" fn lf_engine_set_local_hour(handle: *mut LfEngineHandle, hour: f32) {
    let Some(h) = handle.as_mut() else { return };
    let _ = catch_unwind(AssertUnwindSafe(|| h.inner.set_local_hour(hour)));
}

#[no_mangle]
pub unsafe extern "C" fn lf_engine_set_date(handle: *mut LfEngineHandle, date_str: *const c_char) {
    let Some(h) = handle.as_mut() else { return };
    if let Some(d) = cstr_to_string(date_str) {
        let _ = catch_unwind(AssertUnwindSafe(|| h.inner.set_date(&d)));
    }
}

#[no_mangle]
pub unsafe extern "C" fn lf_engine_step_date(handle: *mut LfEngineHandle, delta_days: i32) {
    let Some(h) = handle.as_mut() else { return };
    let _ = catch_unwind(AssertUnwindSafe(|| h.inner.step_date(delta_days)));
}

#[no_mangle]
pub unsafe extern "C" fn lf_engine_jump_sunrise(handle: *mut LfEngineHandle) {
    let Some(h) = handle.as_mut() else { return };
    let _ = catch_unwind(AssertUnwindSafe(|| h.inner.jump_to_sunrise_golden()));
}

#[no_mangle]
pub unsafe extern "C" fn lf_engine_jump_sunset(handle: *mut LfEngineHandle) {
    let Some(h) = handle.as_mut() else { return };
    let _ = catch_unwind(AssertUnwindSafe(|| h.inner.jump_to_sunset_golden()));
}

#[no_mangle]
pub unsafe extern "C" fn lf_engine_jump_astro(handle: *mut LfEngineHandle) {
    let Some(h) = handle.as_mut() else { return };
    let _ = catch_unwind(AssertUnwindSafe(|| h.inner.jump_to_best_astro()));
}

#[no_mangle]
pub unsafe extern "C" fn lf_engine_set_timelapse(handle: *mut LfEngineHandle, playing: bool) {
    let Some(h) = handle.as_mut() else { return };
    let _ = catch_unwind(AssertUnwindSafe(|| h.inner.set_timelapse_playing(playing)));
}

#[no_mangle]
pub unsafe extern "C" fn lf_engine_set_surface_style(handle: *mut LfEngineHandle, style: u32) {
    let Some(h) = handle.as_mut() else { return };
    let _ = catch_unwind(AssertUnwindSafe(|| {
        h.inner.set_surface_style(MobileSurfaceStyle::from(style));
    }));
}

#[no_mangle]
pub unsafe extern "C" fn lf_engine_set_weather_override(
    handle: *mut LfEngineHandle,
    override_code: u32,
) {
    let Some(h) = handle.as_mut() else { return };
    let _ = catch_unwind(AssertUnwindSafe(|| {
        h.inner
            .set_weather_override(MobileWeatherOverride::from(override_code));
    }));
}

#[no_mangle]
pub unsafe extern "C" fn lf_engine_set_quantile(handle: *mut LfEngineHandle, quantile_code: u32) {
    let Some(h) = handle.as_mut() else { return };
    let _ = catch_unwind(AssertUnwindSafe(|| {
        h.inner.set_quantile(MobileQuantile::from(quantile_code));
    }));
}

#[no_mangle]
pub unsafe extern "C" fn lf_engine_set_layers(
    handle: *mut LfEngineHandle,
    show_clouds: bool,
    show_light_rays: bool,
    show_trails: bool,
    show_trees: bool,
    show_precip: bool,
) {
    let Some(h) = handle.as_mut() else { return };
    let _ = catch_unwind(AssertUnwindSafe(|| {
        h.inner.set_layer_toggles(
            show_clouds,
            show_light_rays,
            show_trails,
            show_trees,
            show_precip,
        );
    }));
}
