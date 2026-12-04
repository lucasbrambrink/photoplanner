#ifndef LIGHTFINDER_MOBILE_H
#define LIGHTFINDER_MOBILE_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Opaque handle to a cross-platform Rust LightFinder MobileEngine. */
typedef struct LfEngineHandle LfEngineHandle;

/* Camera modes */
#define LF_CAMERA_ORBIT_3D        0u
#define LF_CAMERA_MAP_2D          1u
#define LF_CAMERA_LENS_VIEWFINDER 2u

/* Surface styles */
#define LF_SURFACE_PHOTOREAL      0u
#define LF_SURFACE_TOPO           1u
#define LF_SURFACE_RELIEF         2u

/* Weather simulation overrides */
#define LF_WEATHER_LIVE           0u
#define LF_WEATHER_CLEAR          1u
#define LF_WEATHER_RAIN           2u
#define LF_WEATHER_SNOW           3u
#define LF_WEATHER_FOG            4u

/* Probabilistic forecast quantiles */
#define LF_QUANTILE_P10           0u
#define LF_QUANTILE_P50           1u
#define LF_QUANTILE_P90           2u

/* Lifecycle */
LfEngineHandle *lf_engine_create_metal(
    void *metal_layer_ptr,
    uint32_t width,
    uint32_t height,
    const char *initial_slug,
    const char *cache_dir,
    const char *api_base_url
);

LfEngineHandle *lf_engine_create_android_window(
    void *android_window_ptr,
    uint32_t width,
    uint32_t height,
    const char *initial_slug,
    const char *cache_dir,
    const char *api_base_url
);

LfEngineHandle *lf_engine_create_headless(
    uint32_t width,
    uint32_t height,
    const char *initial_slug,
    const char *cache_dir,
    bool enable_network
);

void lf_engine_destroy(LfEngineHandle *handle);
void lf_string_free(char *ptr);
char *lf_engine_last_error(void);

/* Viewport & Render Loop */
void lf_engine_resize(LfEngineHandle *handle, uint32_t width, uint32_t height);
bool lf_engine_tick(LfEngineHandle *handle, float dt_secs);
bool lf_engine_render_if_needed(LfEngineHandle *handle);

/* State Snapshots & Geocoding (caller frees returned UTF-8 JSON with lf_string_free) */
char *lf_engine_snapshot_json(LfEngineHandle *handle);
char *lf_engine_search_places_json(LfEngineHandle *handle, const char *query);

/* Touch Gestures */
void lf_engine_pan_begin(LfEngineHandle *handle, float uv_x, float uv_y);
void lf_engine_pan_move(LfEngineHandle *handle, float uv_x, float uv_y, float dx_px, float dy_px);
void lf_engine_pan_end(LfEngineHandle *handle);
void lf_engine_pinch_zoom(LfEngineHandle *handle, float scale_delta);
void lf_engine_pinch_zoom_at(LfEngineHandle *handle, float scale_delta, float uv_x, float uv_y);
void lf_engine_two_finger_orbit(LfEngineHandle *handle, float dx_px, float dy_px, float rotation_delta_deg);
bool lf_engine_tap(LfEngineHandle *handle, float uv_x, float uv_y, bool enter_viewfinder);
void lf_engine_double_tap(LfEngineHandle *handle, float uv_x, float uv_y);
bool lf_engine_place_tripod_at_picked_spot(LfEngineHandle *handle);
void lf_engine_clear_picked_spot(LfEngineHandle *handle);
void lf_engine_set_device_attitude(LfEngineHandle *handle, float heading_deg, float pitch_deg);

/* Location, Camera, Lens, Time & Scene Controls */
void lf_engine_select_preset(LfEngineHandle *handle, const char *slug);
void lf_engine_select_location(
    LfEngineHandle *handle,
    const char *name,
    const char *region,
    double lat,
    double lon,
    double elev_m
);
void lf_engine_set_camera_mode(LfEngineHandle *handle, uint32_t mode);
void lf_engine_reset_north_up(LfEngineHandle *handle);
void lf_engine_set_focal_length_mm(LfEngineHandle *handle, float mm);
void lf_engine_set_local_hour(LfEngineHandle *handle, float hour);
void lf_engine_set_date(LfEngineHandle *handle, const char *date_str);
void lf_engine_step_date(LfEngineHandle *handle, int32_t delta_days);
void lf_engine_jump_sunrise(LfEngineHandle *handle);
void lf_engine_jump_sunset(LfEngineHandle *handle);
void lf_engine_jump_astro(LfEngineHandle *handle);
void lf_engine_set_timelapse(LfEngineHandle *handle, bool playing);
void lf_engine_set_surface_style(LfEngineHandle *handle, uint32_t style);
void lf_engine_set_weather_override(LfEngineHandle *handle, uint32_t override_code);
void lf_engine_set_quantile(LfEngineHandle *handle, uint32_t quantile_code);
void lf_engine_set_layers(
    LfEngineHandle *handle,
    bool show_clouds,
    bool show_light_rays,
    bool show_trails,
    bool show_trees,
    bool show_precip
);

#ifdef __cplusplus
}
#endif

#endif /* LIGHTFINDER_MOBILE_H */
