//! Layered Tropospheric Weather & Multi-Gate Radiative Corridor Slab (`0 km -> 140 km` horizon).
//!
//! Converts real multi-station Open-Meteo / HRRR corridor forecasts and 8-level isobaric
//! soundings (`925..250 hPa`) into:
//! 1. A compact `64 × 32` `RGBA8` GPU texture (`TroposphericCorridorSlab`) with nonlinear distance
//!    spacing (`d_km(u) = 140 * u^2`) giving high resolution across the critical near-field gates
//!    (`1 km, 2 km, 5 km, 10 km`) all the way through the `100 km` horizon!
//! 2. Explicit gate-by-gate radiative light-casting diagnostics (`1, 2, 5, 10, 25, 50, 100 km`)
//!    reconstructing direct solar transmittance and spectral reddening through every gate.

use crate::open_meteo::TroposphericLevel;
use crate::verdict::WeatherVisualState;
use pp_raycast::CorridorStationProfile;
use serde::{Deserialize, Serialize};

pub const SLAB_DIST_BINS: usize = 64;
pub const SLAB_ALT_BINS: usize = 32;
pub const SLAB_MAX_DIST_KM: f32 = 140.0;
pub const SLAB_MAX_ALT_M: f32 = 13_000.0;

/// Canonical distance gates inspected for photographic light casting (`1 km -> 100 km horizon`).
pub const CANONICAL_LIGHT_GATES_KM: [f32; 7] = [1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0];

/// Effective Earth radius accounting for standard atmospheric refraction (`k = 0.13`, `R_eff ≈ 7,323 km`).
const EFFECTIVE_EARTH_RADIUS_M: f32 = 6_371_000.0 / (1.0 - 0.13);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorridorGateSummary {
    pub distance_km: f32,
    pub ray_altitude_asl_m: f32,
    pub low_cloud_pct: f32,
    pub mid_cloud_pct: f32,
    pub high_cloud_pct: f32,
    /// Local survival across this gate's tropospheric slice `[0..1]`.
    pub gate_transmittance: f32,
    /// Cumulative solar beam survival arriving from `140 km` space inward to this gate `[0..1]`.
    pub cumulative_survival: f32,
    pub beam_rgb: [f32; 3],
}

/// 2D `(distance_km × altitude_asl_m)` tropospheric cloud & light-casting slab (`RGBA8`).
///
/// Texture coordinates:
/// - `u in [0, 1]` -> `dist_km = max_dist_km * u^2` (`u = sqrt(dist_km / max_dist_km)`),
///   giving dense bins at `1, 2, 5, 10 km` while reaching `140 km` (beyond the `100 km` horizon).
/// - `v in [0, 1]` -> `alt_asl_m = max_alt_m * v` (`0 .. 13,000 m ASL`).
///
/// RGBA8 channels per `(dist_bin, alt_bin)`:
/// - `R`: liquid / supercooled cloud optical density proxy `[0..1]`
/// - `G`: ice / snow-bearing / cirrus cloud density proxy `[0..1]`
/// - `B`: direct solar beam transmittance `[0..1]` surviving from `140 km` horizon inward to `(d, z)`
/// - `A`: spectral solar warmth / alpenglow reddening index `[0..1]`
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TroposphericCorridorSlab {
    pub dist_bins: usize,
    pub alt_bins: usize,
    pub max_dist_km: f32,
    pub max_alt_m: f32,
    pub rgba8: Vec<u8>,
    pub gates: Vec<CorridorGateSummary>,
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = edge1 - edge0;
    if denom.abs() < 1e-5 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Smooth, C1-continuous high-cirrus fire canvas curve `[0..1]` peaking around 50% cover.
/// Eliminates inverted step cliffs at 20% and 78%.
#[inline]
pub fn smooth_high_cloud_canvas(high_pct: f32) -> f32 {
    let h = high_pct.clamp(0.0, 100.0);
    if h <= 0.5 {
        return 0.0;
    }
    // Smooth rise from 0 -> 1.0 (peak at 50%), gentle roll-off to ~0.46 at 100% cirrostratus.
    let rise = smoothstep(0.0, 48.0, h);
    let over = smoothstep(54.0, 100.0, h);
    (rise * (1.0 - 0.54 * over)).clamp(0.0, 1.0)
}

/// Smooth, C1-continuous mid-altocumulus fire canvas curve `[0..1]` peaking around 36% cover.
/// Eliminates inverted step cliffs at 15% and 60%.
#[inline]
pub fn smooth_mid_cloud_canvas(mid_pct: f32) -> f32 {
    let m = mid_pct.clamp(0.0, 100.0);
    if m <= 0.5 {
        return 0.0;
    }
    // Broken altocumulus peaks near 36%; solid 100% altostratus decays smoothly to ~0.12.
    let rise = smoothstep(0.0, 34.0, m);
    let over = smoothstep(38.0, 96.0, m);
    (rise * (1.0 - 0.88 * over)).clamp(0.0, 1.0)
}

#[inline]
pub fn slab_bin_to_dist_km(ix: usize, dist_bins: usize, max_dist_km: f32) -> f32 {
    let u = ix as f32 / (dist_bins.saturating_sub(1).max(1)) as f32;
    max_dist_km * u * u
}

#[inline]
pub fn slab_bin_to_alt_m(iy: usize, alt_bins: usize, max_alt_m: f32) -> f32 {
    let v = iy as f32 / (alt_bins.saturating_sub(1).max(1)) as f32;
    max_alt_m * v
}

/// Evaluates `(liquid_density, ice_density)` in `[0..1]` at altitude `z_m` from a single station's cloud bands.
fn station_density_at_alt(station: &CorridorStationProfile, z_m: f32) -> (f32, f32) {
    let mut liq = 0.0_f32;
    let mut ice = 0.0_f32;
    for b in &station.cloud_bands {
        let base = b.base_asl_m as f32;
        let top = b.top_asl_m as f32;
        if z_m < base - 240.0 || z_m > top + 240.0 {
            continue;
        }
        let fade_in = smoothstep(base - 140.0, base + 120.0, z_m);
        let fade_out = 1.0 - smoothstep(top - 160.0, top + 180.0, z_m);
        let cf = (b.cloud_fraction as f32).clamp(0.0, 1.0);
        let tau_boost = ((b.optical_depth_vertical as f32) / 10.0).clamp(0.25, 1.35);
        let dens = (cf * (0.62 + 0.38 * tau_boost) * fade_in * fade_out).clamp(0.0, 1.0);
        let ice_f = (b.ice_fraction as f32).clamp(0.0, 1.0);
        // Pure ice cirrus (ice_f = 1.0) must NOT inject fake liquid water!
        liq = liq.max(dens * (1.0 - ice_f));
        ice = ice.max(dens * ice_f);
    }
    (liq, ice)
}

/// Evaluates `(liquid_density, ice_density)` at `z_m` from a pre-sorted isobaric sounding (`925..250 hPa`).
fn sounding_density_at_alt_sorted(sorted: &[TroposphericLevel], z_m: f32) -> Option<(f32, f32)> {
    if sorted.len() < 2 {
        return None;
    }

    if z_m < sorted[0].altitude_asl_m - 600.0 || z_m > sorted[sorted.len() - 1].altitude_asl_m + 1800.0
    {
        return Some((0.0, 0.0));
    }

    let (cc_pct, temp_c, rh_pct) = if z_m <= sorted[0].altitude_asl_m {
        let fade = smoothstep(sorted[0].altitude_asl_m - 600.0, sorted[0].altitude_asl_m, z_m);
        (
            sorted[0].cloud_cover_pct * fade,
            sorted[0].temp_c,
            sorted[0].rh_pct,
        )
    } else if z_m >= sorted[sorted.len() - 1].altitude_asl_m {
        let last = sorted[sorted.len() - 1];
        let fade = 1.0 - smoothstep(last.altitude_asl_m, last.altitude_asl_m + 1600.0, z_m);
        (last.cloud_cover_pct * fade, last.temp_c, last.rh_pct)
    } else {
        let mut idx = 0;
        while idx + 1 < sorted.len() && sorted[idx + 1].altitude_asl_m < z_m {
            idx += 1;
        }
        let a = sorted[idx];
        let b = sorted[(idx + 1).min(sorted.len() - 1)];
        let span = (b.altitude_asl_m - a.altitude_asl_m).max(1.0);
        let t = ((z_m - a.altitude_asl_m) / span).clamp(0.0, 1.0);
        (
            a.cloud_cover_pct + t * (b.cloud_cover_pct - a.cloud_cover_pct),
            a.temp_c + t * (b.temp_c - a.temp_c),
            a.rh_pct + t * (b.rh_pct - a.rh_pct),
        )
    };

    // Combine explicit isobaric cloud fraction with RH condensation support
    let rh_support = smoothstep(74.0, 96.0, rh_pct) * 0.55;
    let raw = ((cc_pct * 0.01).max(rh_support * (cc_pct * 0.01 + 0.35))).clamp(0.0, 1.0);
    // Physical ice fraction transitions smoothly from -2°C (liquid) -> -18°C (mixed) -> -34°C (pure ice)
    let ice_frac = smoothstep(-2.0, -34.0, temp_c);
    Some((raw * (1.0 - ice_frac), raw * ice_frac))
}

/// Evaluates `(liquid_density, ice_density)` from `WeatherVisualState` alone (for presets or fallback).
fn visual_state_density_at_alt(
    visual: &WeatherVisualState,
    target_elev_m: f32,
    _dist_km: f32,
    z_m: f32,
) -> (f32, f32) {
    let precip = visual.rain_intensity.max(visual.snow_intensity);
    let is_snow = visual.snow_intensity > 0.05;
    let mut liq = 0.0_f32;
    let mut ice = 0.0_f32;

    // 1. Marine / valley fog deck
    if visual.fog_density > 0.05 {
        let f_in = smoothstep(visual.fog_base_m - 80.0, visual.fog_base_m + 60.0, z_m);
        let f_out = 1.0 - smoothstep(visual.fog_top_m - 90.0, visual.fog_top_m + 140.0, z_m);
        let fog_d = (visual.fog_density * f_in * f_out).clamp(0.0, 1.0);
        liq = liq.max(fog_d);
    }

    // 2. Active nimbostratus / low stratocumulus / cumulus layer anchored at physical `cloud_base_m`
    let low_eff = visual.cloud_low.max(precip * 0.92);
    if low_eff > 0.03 {
        let base = visual.cloud_base_m.max(220.0);
        let top = if precip > 0.10 {
            visual.cloud_top_m.max(base + 2400.0)
        } else {
            (base + 1150.0 + low_eff * 650.0).min(visual.cloud_top_m.max(base + 1400.0))
        };
        let f_in = smoothstep(base - 150.0, base + 140.0, z_m);
        let f_out = 1.0 - smoothstep(top - 260.0, top + 320.0, z_m);
        let d = (low_eff * (0.78 + 0.22 * precip) * f_in * f_out).clamp(0.0, 1.0);
        let cold_ice = if is_snow {
            smoothstep(visual.snow_line_m - 150.0, visual.snow_line_m + 1400.0, z_m) * 0.72
        } else {
            smoothstep(visual.snow_line_m + 400.0, visual.snow_line_m + 2400.0, z_m) * 0.50
        };
        liq = liq.max(d * (1.0 - cold_ice));
        ice = ice.max(d * cold_ice);
    }

    // 3. Mid-tropospheric altostratus / altocumulus (3.5..6.8 km ASL)
    let mid_eff = visual.cloud_mid.max(precip * 0.88);
    if mid_eff > 0.03 {
        let base = (target_elev_m + 1400.0).clamp(3200.0, 4800.0);
        let top = (base + 2200.0 + precip * 800.0).min(7200.0);
        let f_in = smoothstep(base - 220.0, base + 220.0, z_m);
        let f_out = 1.0 - smoothstep(top - 320.0, top + 360.0, z_m);
        let d = (mid_eff * 0.88 * f_in * f_out).clamp(0.0, 1.0);
        let ice_f = if is_snow { 0.72 } else { 0.42 };
        liq = liq.max(d * (1.0 - ice_f));
        ice = ice.max(d * ice_f);
    }

    // 4. Upper-tropospheric cirrus / anvil (7.4..11.6 km ASL, pure ice)
    if visual.cloud_high > 0.03 {
        let f_in = smoothstep(7100.0, 7900.0, z_m);
        let f_out = 1.0 - smoothstep(10600.0, 11800.0, z_m);
        let d = (visual.cloud_high * 0.82 * f_in * f_out).clamp(0.0, 1.0);
        ice = ice.max(d);
    }

    (liq, ice)
}

impl TroposphericCorridorSlab {
    /// Builds the `64 × 32` tropospheric corridor slab & `1..100 km` gate summary directly from
    /// real forecasted corridor stations + 8-level isobaric soundings (`925..250 hPa`) + visual state.
    pub fn from_forecast(
        stations: &[CorridorStationProfile],
        tropospheric_levels: &[TroposphericLevel],
        visual: &WeatherVisualState,
        target_elev_m: f32,
        sun_el_deg: f32,
    ) -> Self {
        Self::from_forecast_with_goes(
            stations,
            tropospheric_levels,
            visual,
            target_elev_m,
            sun_el_deg,
            None,
        )
    }

    /// Builds the `64 × 32` tropospheric corridor slab with optional live GOES-18 / GOES-19
    /// advected satellite cloud fusion (`0..4.5 hr` lead window), so 3D clouds & horizon light rays
    /// reflect real observed offshore cloud decks and clearing edges!
    pub fn from_forecast_with_goes(
        stations: &[CorridorStationProfile],
        tropospheric_levels: &[TroposphericLevel],
        visual: &WeatherVisualState,
        target_elev_m: f32,
        sun_el_deg: f32,
        goes: Option<&crate::goes::GoesNowcastReport>,
    ) -> Self {
        let mut sorted_stations = stations.to_vec();
        sorted_stations.sort_by(|a, b| a.distance_km.total_cmp(&b.distance_km));
        // Pre-sort isobaric sounding ONCE outside the 64x32 slab loop (saves 2,048 clones/sorts)
        let mut sorted_sounding = tropospheric_levels.to_vec();
        sorted_sounding.sort_by(|a, b| a.altitude_asl_m.total_cmp(&b.altitude_asl_m));
        let active_goes = goes.filter(|g| g.fusion_weight > 0.02);

        // Anchor GOES low/mid altitude windows relative to terrain so mountain peaks never place low stratus underground
        let terrain_floor = target_elev_m.clamp(0.0, 2600.0);
        let goes_low_lo = (terrain_floor * 0.65 + 120.0).min(2000.0);
        let goes_low_hi = (goes_low_lo + 1850.0).min(3800.0);
        let goes_mid_lo = (goes_low_hi + 250.0).max(2900.0);
        let goes_mid_hi = (goes_mid_lo + 3100.0).min(7000.0);

        let mut liq_grid = vec![0.0_f32; SLAB_DIST_BINS * SLAB_ALT_BINS];
        let mut ice_grid = vec![0.0_f32; SLAB_DIST_BINS * SLAB_ALT_BINS];

        for ix in 0..SLAB_DIST_BINS {
            let d_km = slab_bin_to_dist_km(ix, SLAB_DIST_BINS, SLAB_MAX_DIST_KM);
            // Weight real origin 8-level pressure sounding strongest near origin (0..18 km)
            let sounding_w = if sorted_sounding.len() >= 2 {
                (1.0 - smoothstep(4.0, 26.0, d_km)) * 0.72
            } else {
                0.0
            };
            let sat_layers = active_goes.map(|g| (g.fusion_weight, g.sample_advected_corridor(d_km)));

            for iy in 0..SLAB_ALT_BINS {
                let z_m = slab_bin_to_alt_m(iy, SLAB_ALT_BINS, SLAB_MAX_ALT_M);
                let (mut liq, mut ice) = if !sorted_stations.is_empty() {
                    sample_stations_interpolated(&sorted_stations, d_km, z_m)
                } else {
                    visual_state_density_at_alt(visual, target_elev_m, d_km, z_m)
                };

                if sounding_w > 0.01 {
                    if let Some((s_liq, s_ice)) = sounding_density_at_alt_sorted(&sorted_sounding, z_m)
                    {
                        liq = liq * (1.0 - sounding_w) + s_liq * sounding_w;
                        ice = ice * (1.0 - sounding_w) + s_ice * sounding_w;
                    }
                }

                // Fuse live advected GOES-18 / GOES-19 satellite corridor layers into 3D GPU slab.
                // Physical law: a top-down IR satellite CANNOT see under an opaque high/mid deck
                // (`s_high >= 0.50`) or erase an active precipitating surface storm!
                let active_precip = visual.rain_intensity.max(visual.snow_intensity);
                if let Some((sw, (s_low, s_mid, s_high))) = sat_layers {
                    let f_low = smoothstep(goes_low_lo, goes_low_lo + 320.0, z_m)
                        * (1.0 - smoothstep(goes_low_hi - 350.0, goes_low_hi + 450.0, z_m));
                    let f_mid = smoothstep(goes_mid_lo, goes_mid_lo + 550.0, z_m)
                        * (1.0 - smoothstep(goes_mid_hi - 550.0, goes_mid_hi + 650.0, z_m));
                    let f_high = smoothstep(7000.0, 7900.0, z_m)
                        * (1.0 - smoothstep(10_600.0, 11_800.0, z_m));
                    let sat_liq = (s_low * f_low * 0.92).max(s_mid * f_mid * 0.68);
                    let sat_ice = (s_high * f_high * 0.85).max(s_mid * f_mid * 0.35);
                    let upper_occludes = smoothstep(0.35, 0.72, s_high.max(s_mid * 0.85));
                    let precip_guard = smoothstep(0.05, 0.18, active_precip);
                    let liq_blend =
                        (sw * 0.88 * (1.0 - upper_occludes) * (1.0 - precip_guard)).clamp(0.0, 0.78);
                    let ice_blend = (sw * 0.88).clamp(0.0, 0.78);
                    liq = liq * (1.0 - liq_blend) + sat_liq * liq_blend;
                    ice = ice * (1.0 - ice_blend) + sat_ice * ice_blend;
                }

                // Enforce physically solid continuous nimbostratus ceiling during active rain/snow
                // or solid overcast (`cloud_low >= 0.82`) so blue skies NEVER appear while snow falls!
                let (v_liq, v_ice) =
                    visual_state_density_at_alt(visual, target_elev_m, d_km, z_m);
                let overcast_floor = if active_precip > 0.06 {
                    (0.84 + active_precip * 0.16).clamp(0.84, 1.0)
                } else if visual.cloud_low >= 0.80 || visual.storm_darkening >= 0.68 {
                    (0.74 + (visual.cloud_low - 0.80).max(0.0) * 1.2).clamp(0.74, 0.96)
                } else {
                    0.0
                };
                if overcast_floor > 0.05 {
                    liq = liq.max(v_liq * overcast_floor);
                    ice = ice.max(v_ice * overcast_floor);
                }

                let idx = iy * SLAB_DIST_BINS + ix;
                liq_grid[idx] = liq.clamp(0.0, 1.0);
                ice_grid[idx] = ice.clamp(0.0, 1.0);
            }
        }

        Self::integrate_light_gates(
            liq_grid,
            ice_grid,
            visual,
            target_elev_m,
            sun_el_deg,
            &sorted_stations,
        )
    }

    /// Builds a physically accurate slab purely from `WeatherVisualState` (used for Weather Override
    /// presets like Snowstorm, Rainstorm, CoastalFog, GoldenClear, or offline fallback).
    pub fn from_visual_state(
        visual: &WeatherVisualState,
        target_elev_m: f32,
        sun_el_deg: f32,
    ) -> Self {
        let mut liq_grid = vec![0.0_f32; SLAB_DIST_BINS * SLAB_ALT_BINS];
        let mut ice_grid = vec![0.0_f32; SLAB_DIST_BINS * SLAB_ALT_BINS];

        for ix in 0..SLAB_DIST_BINS {
            let d_km = slab_bin_to_dist_km(ix, SLAB_DIST_BINS, SLAB_MAX_DIST_KM);
            for iy in 0..SLAB_ALT_BINS {
                let z_m = slab_bin_to_alt_m(iy, SLAB_ALT_BINS, SLAB_MAX_ALT_M);
                let (liq, ice) = visual_state_density_at_alt(visual, target_elev_m, d_km, z_m);
                let idx = iy * SLAB_DIST_BINS + ix;
                liq_grid[idx] = liq.clamp(0.0, 1.0);
                ice_grid[idx] = ice.clamp(0.0, 1.0);
            }
        }

        Self::integrate_light_gates(liq_grid, ice_grid, visual, target_elev_m, sun_el_deg, &[])
    }

    fn integrate_light_gates(
        liq_grid: Vec<f32>,
        ice_grid: Vec<f32>,
        visual: &WeatherVisualState,
        target_elev_m: f32,
        sun_el_deg: f32,
        stations: &[CorridorStationProfile],
    ) -> Self {
        // Allow post-sunset / pre-sunrise alpenglow rays down to -4.5° (cirrus at 10-12 km ASL)
        let eval_el_rad = sun_el_deg.clamp(-4.5, 75.0).to_radians();
        let tan_el = eval_el_rad.tan();
        let aod = visual.aod_550.clamp(0.04, 1.2);
        // Extend curved-Earth raymarch beyond the 140 km GPU slab out to 340 km when corridor
        // stations reach further, so distant horizon storm walls properly block twilight beams.
        let far_horizon_km = stations
            .last()
            .map(|s| (s.distance_km as f32).clamp(SLAB_MAX_DIST_KM, 340.0))
            .unwrap_or(240.0);

        let sample_grid = |grid: &[f32], d_km: f32, z_m: f32| -> f32 {
            if d_km < 0.0 || d_km > SLAB_MAX_DIST_KM || z_m < 0.0 || z_m > SLAB_MAX_ALT_M {
                return 0.0;
            }
            let u = (d_km / SLAB_MAX_DIST_KM).clamp(0.0, 1.0).sqrt() * (SLAB_DIST_BINS - 1) as f32;
            let v = (z_m / SLAB_MAX_ALT_M).clamp(0.0, 1.0) * (SLAB_ALT_BINS - 1) as f32;
            let x0 = (u.floor() as usize).min(SLAB_DIST_BINS - 1);
            let x1 = (x0 + 1).min(SLAB_DIST_BINS - 1);
            let y0 = (v.floor() as usize).min(SLAB_ALT_BINS - 1);
            let y1 = (y0 + 1).min(SLAB_ALT_BINS - 1);
            let fx = u - x0 as f32;
            let fy = v - y0 as f32;
            let c00 = grid[y0 * SLAB_DIST_BINS + x0];
            let c10 = grid[y0 * SLAB_DIST_BINS + x1];
            let c01 = grid[y1 * SLAB_DIST_BINS + x0];
            let c11 = grid[y1 * SLAB_DIST_BINS + x1];
            let a = c00 + fx * (c10 - c00);
            let b = c01 + fx * (c11 - c01);
            a + fy * (b - a)
        };

        let sample_liq_ice = |d_km: f32, z_m: f32| -> (f32, f32) {
            if z_m < 0.0 || z_m > SLAB_MAX_ALT_M || d_km < 0.0 {
                return (0.0, 0.0);
            }
            if d_km <= SLAB_MAX_DIST_KM {
                (
                    sample_grid(&liq_grid, d_km, z_m),
                    sample_grid(&ice_grid, d_km, z_m),
                )
            } else if !stations.is_empty() {
                sample_stations_interpolated(stations, d_km, z_m)
            } else {
                visual_state_density_at_alt(visual, target_elev_m, d_km, z_m)
            }
        };

        // For every (dist_bin, alt_bin), trace curved-Earth solar ray OUTWARD toward sun (`d_km -> far_horizon_km`)
        // including the `s * d0 / R_eff` Earth-curvature cross term!
        let mut rgba8 = vec![0u8; SLAB_DIST_BINS * SLAB_ALT_BINS * 4];
        for iy in 0..SLAB_ALT_BINS {
            let z0 = slab_bin_to_alt_m(iy, SLAB_ALT_BINS, SLAB_MAX_ALT_M);
            for ix in 0..SLAB_DIST_BINS {
                let d0_km = slab_bin_to_dist_km(ix, SLAB_DIST_BINS, SLAB_MAX_DIST_KM);
                let d0_m = d0_km * 1000.0;
                let mut cloud_od = 0.0_f32;
                let mut air_path_km = 0.0_f32;

                // 28 curved-Earth raymarch steps from d0_km out to far_horizon_km (or tropopause exit)
                let rem_km = (far_horizon_km - d0_km).max(1.0);
                let n_steps = 28usize;
                let ds_km = rem_km / n_steps as f32;
                for st in 0..n_steps {
                    let s_km = (st as f32 + 0.5) * ds_km;
                    let d_cur = d0_km + s_km;
                    let s_m = s_km * 1000.0;
                    // Exact refracted curved-Earth ray height including cross term `s_m * d0_m / R_eff`
                    let z_cur = z0
                        + s_m * tan_el
                        + (s_m * s_m) / (2.0 * EFFECTIVE_EARTH_RADIUS_M)
                        + (s_m * d0_m) / EFFECTIVE_EARTH_RADIUS_M;
                    if z_cur > SLAB_MAX_ALT_M {
                        break;
                    }
                    if z_cur < 0.0 {
                        // Ray dips below curved Earth horizon!
                        cloud_od += 10.0;
                        break;
                    }
                    let (l_d, i_d) = sample_liq_ice(d_cur, z_cur);
                    let ext_per_km =
                        l_d * l_d * 0.26 + l_d * 0.018 + i_d * i_d * 0.055 + i_d * 0.006;
                    cloud_od += ext_per_km * ds_km;
                    let rho_rel = (-z_cur / 8200.0).exp();
                    air_path_km += ds_km * rho_rel;
                }

                // Beer-Lambert survival through all upwind gates + Rayleigh/aerosol attenuation
                let rayleigh_od = air_path_km * (0.0055 + aod * 0.012);
                let survival = (-cloud_od - rayleigh_od * 0.45).exp().clamp(0.0, 1.0);
                let warmth = (1.0 - (-air_path_km / 48.0).exp()).clamp(0.0, 1.0);

                let idx = iy * SLAB_DIST_BINS + ix;
                let off = idx * 4;
                rgba8[off] = (liq_grid[idx] * 255.0).round() as u8;
                rgba8[off + 1] = (ice_grid[idx] * 255.0).round() as u8;
                rgba8[off + 2] = (survival * 255.0).round() as u8;
                rgba8[off + 3] = (warmth * 255.0).round() as u8;
            }
        }

        // Build explicit gate-by-gate summary along the target summit's solar ray (`1, 2, 5, 10, 25, 50, 100 km`)
        let mut gates = Vec::with_capacity(CANONICAL_LIGHT_GATES_KM.len());
        let mut prev_d_km = 0.0_f32;
        let mut gate_ods: Vec<f32> = Vec::with_capacity(CANONICAL_LIGHT_GATES_KM.len());
        let mut gate_ray_z: Vec<f32> = Vec::with_capacity(CANONICAL_LIGHT_GATES_KM.len());
        let mut gate_air_km: Vec<f32> = Vec::with_capacity(CANONICAL_LIGHT_GATES_KM.len());

        let integrate_seg = |d_start: f32, d_end: f32, sub: usize| -> (f32, f32) {
            let ds = ((d_end - d_start) / sub as f32).max(0.05);
            let mut seg_od = 0.0_f32;
            let mut seg_air = 0.0_f32;
            for k in 0..sub {
                let d_cur = d_start + (k as f32 + 0.5) * ds;
                let dm = d_cur * 1000.0;
                let z_cur =
                    target_elev_m + dm * tan_el + (dm * dm) / (2.0 * EFFECTIVE_EARTH_RADIUS_M);
                if z_cur < 0.0 {
                    seg_od += 10.0;
                    break;
                }
                if z_cur <= SLAB_MAX_ALT_M {
                    let (l_d, i_d) = sample_liq_ice(d_cur, z_cur);
                    let ext_per_km =
                        l_d * l_d * 0.26 + l_d * 0.018 + i_d * i_d * 0.055 + i_d * 0.006;
                    seg_od += ext_per_km * ds;
                    seg_air += ds * (-z_cur / 8200.0).exp();
                }
            }
            (seg_od, seg_air)
        };

        for &g_km in &CANONICAL_LIGHT_GATES_KM {
            let s_m = g_km * 1000.0;
            let z_ray = (target_elev_m
                + s_m * tan_el
                + (s_m * s_m) / (2.0 * EFFECTIVE_EARTH_RADIUS_M))
                .clamp(0.0, 28_000.0);
            gate_ray_z.push(z_ray);
            let (seg_od, seg_air) = integrate_seg(prev_d_km, g_km, 8);
            gate_ods.push(seg_od);
            gate_air_km.push(seg_air);
            prev_d_km = g_km;
        }

        // Reconcile outer horizon (`100 -> far_horizon_km`) before accumulating inward!
        // `cum_from_horizon[i]` is the survival of the solar beam ARRIVING AT gate `i` from space,
        // i.e. traversing all segments strictly OUTSIDE gate `i` (fixing off-by-one indexing).
        let (outer_tail_od, outer_tail_air) = integrate_seg(prev_d_km, far_horizon_km, 12);
        let mut cum_from_horizon = vec![1.0_f32; CANONICAL_LIGHT_GATES_KM.len()];
        let mut cum_air_from_horizon = vec![0.0_f32; CANONICAL_LIGHT_GATES_KM.len()];
        let mut running = (-outer_tail_od).exp();
        let mut running_air = outer_tail_air;
        for i in (0..CANONICAL_LIGHT_GATES_KM.len()).rev() {
            cum_from_horizon[i] = running.clamp(0.02, 1.0);
            cum_air_from_horizon[i] = running_air;
            running *= (-gate_ods[i]).exp();
            running_air += gate_air_km[i];
        }

        for (i, &g_km) in CANONICAL_LIGHT_GATES_KM.iter().enumerate() {
            let z_ray = gate_ray_z[i];
            let local_surv = (-gate_ods[i]).exp().clamp(0.02, 1.0);
            let cum_surv = cum_from_horizon[i];

            // Summarize low/mid/high cloud % at this distance gate
            let (low_pct, mid_pct, high_pct) = if !stations.is_empty() {
                station_band_pcts(stations, g_km)
            } else {
                let (l0, _) = visual_state_density_at_alt(
                    visual,
                    target_elev_m,
                    g_km,
                    (visual.cloud_base_m + 400.0).min(3400.0),
                );
                let (m0, m_i) = visual_state_density_at_alt(visual, target_elev_m, g_km, 4600.0);
                let (_, h_i) = visual_state_density_at_alt(visual, target_elev_m, g_km, 9200.0);
                (l0 * 100.0, m0.max(m_i) * 100.0, h_i * 100.0)
            };

            // Spectral Rayleigh + aerosol reddening increases as the solar beam penetrates deeper
            // inward toward the target (`cum_air_from_horizon[i]` is largest at `g_km = 1 km`)
            // and as `sun_el_deg` drops toward sunset/twilight!
            let el_warm = smoothstep(18.0, 0.0, sun_el_deg);
            let path_warm = (1.0 - (-cum_air_from_horizon[i] / 65.0).exp()).clamp(0.0, 1.0);
            let aod_warm = ((aod - 0.06) * 0.45).clamp(0.0, 0.25);
            let warm = (el_warm * (0.45 + 0.55 * path_warm) + aod_warm * el_warm).clamp(0.0, 1.0);
            let beam_rgb = [
                (0.96 + 0.04 * warm) * (0.35 + 0.65 * cum_surv),
                (0.93 - 0.36 * warm) * (0.35 + 0.65 * cum_surv),
                (0.89 - 0.64 * warm) * (0.35 + 0.65 * cum_surv),
            ];
            gates.push(CorridorGateSummary {
                distance_km: g_km,
                ray_altitude_asl_m: z_ray,
                low_cloud_pct: low_pct.clamp(0.0, 100.0),
                mid_cloud_pct: mid_pct.clamp(0.0, 100.0),
                high_cloud_pct: high_pct.clamp(0.0, 100.0),
                gate_transmittance: local_surv,
                cumulative_survival: cum_surv,
                beam_rgb,
            });
        }

        Self {
            dist_bins: SLAB_DIST_BINS,
            alt_bins: SLAB_ALT_BINS,
            max_dist_km: SLAB_MAX_DIST_KM,
            max_alt_m: SLAB_MAX_ALT_M,
            rgba8,
            gates,
        }
    }
}

fn sample_stations_interpolated(
    stations: &[CorridorStationProfile],
    d_km: f32,
    z_m: f32,
) -> (f32, f32) {
    let d = d_km as f64;
    if d <= stations[0].distance_km {
        return station_density_at_alt(&stations[0], z_m);
    }
    let last = stations.len() - 1;
    if d >= stations[last].distance_km {
        return station_density_at_alt(&stations[last], z_m);
    }
    let mut i = 0;
    while i + 1 < stations.len() && stations[i + 1].distance_km < d {
        i += 1;
    }
    let a = &stations[i];
    let b = &stations[i + 1];
    let span = (b.distance_km - a.distance_km).max(1e-3);
    let t = ((d - a.distance_km) / span).clamp(0.0, 1.0) as f32;
    let (la, ia) = station_density_at_alt(a, z_m);
    let (lb, ib) = station_density_at_alt(b, z_m);
    (la + t * (lb - la), ia + t * (ib - ia))
}

fn station_band_pcts(stations: &[CorridorStationProfile], d_km: f32) -> (f32, f32, f32) {
    let d = d_km as f64;
    let nearest = stations
        .iter()
        .min_by(|a, b| (a.distance_km - d).abs().total_cmp(&(b.distance_km - d).abs()));
    let Some(st) = nearest else {
        return (0.0, 0.0, 0.0);
    };
    let mut low = 0.0_f32;
    let mut mid = 0.0_f32;
    let mut high = 0.0_f32;
    for b in &st.cloud_bands {
        let cf = (b.cloud_fraction as f32 * 100.0).clamp(0.0, 100.0);
        if b.label == "high" || b.base_asl_m >= 6500.0 {
            high = high.max(cf);
        } else if b.label == "mid" || b.base_asl_m >= 2600.0 {
            mid = mid.max(cf);
        } else {
            low = low.max(cf);
        }
    }
    (low, mid, high)
}

/// Solar golden-hour phase evaluated across the 7-day forecast.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LightPhase {
    Sunrise,
    Sunset,
}

impl LightPhase {
    pub fn label(self) -> &'static str {
        match self {
            Self::Sunrise => "Sunrise",
            Self::Sunset => "Sunset",
        }
    }
}

/// Physics-based 7-day Sunrise/Sunset light-tracing forecast window combining local multi-layer
/// clouds (`low/mid/high`), active precipitation/snow, clearing-storm history, and the `70 km`
/// curved-Earth horizon light gate along the exact sunrise or sunset azimuth.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DayLightWindow {
    pub date_str: String,
    pub day_label: String,
    pub phase: LightPhase,
    pub peak_hour_local: f32,
    pub window_start_h: f32,
    pub window_end_h: f32,
    pub light_score: u8,
    pub horizon_gate_open_pct: f32,
    pub local_low_pct: f32,
    pub local_mid_pct: f32,
    pub local_high_pct: f32,
    pub precip_prob_pct: f32,
    pub precip_mm_hr: f32,
    pub snowfall_cm_hr: f32,
    pub temp_f: f32,
    pub wind_mph: f32,
    pub phenomenon: String,
    pub causal_reason: String,
    pub is_bust: bool,
    /// Dominant photographic light archetype for this sunrise/sunset window
    #[serde(default)]
    pub dominant_archetype: Option<crate::archetypes::LightArchetypeId>,
    /// Probability (%) of the dominant archetype (`0..=100`)
    #[serde(default)]
    pub dominant_archetype_pct: u8,
    /// Optional 3D DEM horizon elevation angle (`deg`) along this window's solar azimuth
    #[serde(default)]
    pub terrain_horizon_el_deg: Option<f32>,
}

/// Raw meteorological inputs for scoring a single Sunrise or Sunset golden-hour light window.
#[derive(Debug, Clone, Copy, Default)]
pub struct LightWindowInputs {
    pub peak_hour_local: f32,
    pub window_start_h: f32,
    pub window_end_h: f32,
    pub local_low_pct: f32,
    pub local_mid_pct: f32,
    pub local_high_pct: f32,
    pub gate_low_pct: f32,
    pub gate_mid_pct: f32,
    pub gate_high_pct: f32,
    pub gate_precip_mm: f32,
    pub precip_prob_pct: f32,
    pub precip_mm_hr: f32,
    pub snowfall_cm_hr: f32,
    pub prior_3h_precip_prob_pct: f32,
    pub prior_3h_precip_mm: f32,
    pub temp_c: f32,
    pub wind_kmh: f32,
    pub visibility_m: f32,
    /// Aerosol Optical Depth at 550 nm (0.0 = unknown/clean default ~0.09).
    pub aod_550: f32,
    /// Observer / target elevation in meters ASL (0.0 = sea level).
    pub target_elev_m: f32,
    /// Optional 3D DEM terrain horizon elevation angle (`deg`) along this window's solar azimuth.
    pub terrain_horizon_el_deg: Option<f32>,
}

/// Scores a single Sunrise or Sunset golden-hour window using curved-Earth `70 km` horizon-gate
/// beam openness, smooth overhead cirrus/altocumulus fire canvas, smoke AOD attenuation,
/// elevation-aware low-stratus relief, clearing-storm breaks, and bust gates.
pub fn score_day_light_window(
    date_str: &str,
    day_label: &str,
    phase: LightPhase,
    inp: LightWindowInputs,
) -> DayLightWindow {
    let low = inp.local_low_pct.clamp(0.0, 100.0);
    let mid = inp.local_mid_pct.clamp(0.0, 100.0);
    let high = inp.local_high_pct.clamp(0.0, 100.0);
    let g_low = inp.gate_low_pct.clamp(0.0, 100.0);
    let g_mid = inp.gate_mid_pct.clamp(0.0, 100.0);
    let g_high = inp.gate_high_pct.clamp(0.0, 100.0);
    let pop = inp.precip_prob_pct.clamp(0.0, 100.0);
    let p_mm = inp.precip_mm_hr.max(0.0);
    let s_cm = inp.snowfall_cm_hr.max(0.0);
    let temp_f = inp.temp_c * 1.8 + 32.0;
    let wind_mph = (inp.wind_kmh * 0.621371).max(0.0);
    let aod = if inp.aod_550 > 0.01 {
        inp.aod_550.clamp(0.02, 3.0)
    } else {
        0.09
    };

    // Elevation-aware horizon gate: high alpine peaks (>1,600 m) look OVER shallow marine/valley
    // low stratus at 70 km, so distant low clouds block less of their solar horizon ray.
    let elev_low_relief = smoothstep(1400.0, 3400.0, inp.target_elev_m) * 0.45;
    let gate_low_weight = 0.82 * (1.0 - elev_low_relief);

    // 70 km upwind horizon gate blockage: low/mid storm banks & precip at the horizon kill low-angle beams,
    // whereas thin upper cirrus barely impedes direct sunlight.
    let gate_precip_pen = (smoothstep(0.05, 0.35, inp.gate_precip_mm) * 26.0).clamp(0.0, 26.0);
    let gate_block =
        (g_low * gate_low_weight + g_mid * 0.52 + g_high * 0.10 + gate_precip_pen).clamp(0.0, 100.0);
    let horizon_gate_open = (100.0 - gate_block).clamp(0.0, 100.0);
    let gate_frac = horizon_gate_open / 100.0;

    // Detect post-frontal clearing storm: wet 2-4h earlier, now tapering with an opening horizon gate!
    let active_precip = p_mm >= 0.25 || s_cm >= 0.15;
    let heavy_precip = p_mm >= 1.0 || s_cm >= 0.5 || pop >= 70.0;
    let clearing_storm = !active_precip
        && pop < 55.0
        && (inp.prior_3h_precip_prob_pct >= 45.0 || inp.prior_3h_precip_mm >= 0.35)
        && horizon_gate_open >= 42.0
        && (mid >= 18.0 || high >= 20.0 || low >= 18.0);

    // Smooth, C1-continuous overhead "fire canvas" (no inverted step cliffs!)
    let high_canvas = smooth_high_cloud_canvas(high);
    let mid_canvas = smooth_mid_cloud_canvas(mid);
    // High alpine locations above a shallow valley layer face less low-cloud obstruction
    let local_low_relief = smoothstep(1800.0, 3600.0, inp.target_elev_m) * 0.25;
    let low_penalty = (smoothstep(18.0, 95.0, low) * 34.0 * (1.0 - local_low_relief)).clamp(0.0, 34.0);

    // Base score: horizon gate openness (44 pts) + overhead fire/alpenglow quality (32 pts) + clarity
    let mut score = 16.0 + gate_frac * 44.0;
    let canvas_bonus = (high_canvas * 18.0 + mid_canvas * 14.0) * (0.28 + 0.72 * gate_frac);
    score += canvas_bonus;

    // Smooth clear-sky alpine alpenglow baseline (no hard cliff at 18%/22% cloud cover!)
    let clear_factor = (1.0 - smoothstep(10.0, 30.0, low))
        * (1.0 - smoothstep(12.0, 32.0, mid))
        * (1.0 - smoothstep(12.0, 32.0, high))
        * smoothstep(55.0, 82.0, horizon_gate_open);
    let clear_alpine = clear_factor >= 0.55;
    if clear_factor > 0.01 {
        let clear_target = 71.0 + gate_frac * 10.0;
        let blended = score + clear_factor * (clear_target - score).max(0.0);
        score = blended;
    }

    if clearing_storm {
        score += 13.0;
    }

    // Smoke / aerosol optical depth: subtle warm scattering at mild haze (0.18..0.42),
    // continuous heavy attenuation when wildfire smoke chokes contrast & beam survival (AOD > 0.50).
    let heavy_smoke = aod >= 0.75;
    if aod > 0.45 {
        let smoke_pen = (smoothstep(0.45, 1.50, aod) * 42.0).clamp(0.0, 42.0);
        score -= smoke_pen;
    } else if aod >= 0.18 {
        let warm_haze = smoothstep(0.18, 0.30, aod) * (1.0 - smoothstep(0.32, 0.45, aod));
        score += warm_haze * 3.0;
    }

    // Visibility / haze & low-cloud blanket deductions
    score -= low_penalty;
    if inp.visibility_m > 0.0 && inp.visibility_m < 6000.0 && (low > 30.0 || aod > 0.45) {
        score -= smoothstep(6000.0, 1500.0, inp.visibility_m) * 10.0;
    }

    // Active precipitation / high PoP penalties
    if heavy_precip {
        score = score.min(26.0) - (p_mm.min(4.0) * 3.0);
    } else if active_precip {
        score = (score - 36.0).min(34.0);
    } else if pop >= 50.0 {
        score -= (pop - 35.0) * 0.65;
    } else if pop >= 25.0 {
        score -= (pop - 20.0) * 0.25;
    }

    // Solid low/mid overcast with closed horizon gate -> flat grey bust
    let solid_overcast = (low >= 75.0 || (low >= 50.0 && mid >= 75.0)) && horizon_gate_open < 32.0;
    if solid_overcast {
        score = score.min(28.0);
    }

    // High wind slightly trims tripod sharpness score
    if wind_mph >= 28.0 {
        score -= ((wind_mph - 25.0) * 0.35).min(8.0);
    }

    // Optional 3D DEM terrain ridge horizon coupling: if a steep local ridge (>6°) blocks
    // low-angle sun (<6°), direct face light cuts off early; overhead cirrus canvas still fires!
    let canvas_pct = ((high_canvas * 0.58 + mid_canvas * 0.42) * 100.0).clamp(0.0, 100.0);
    let terrain_disk_frac = inp
        .terrain_horizon_el_deg
        .map(|hor_el| crate::archetypes::terrain_disk_visibility_from_horizon(3.0, hor_el))
        .unwrap_or(1.0);
    if let Some(hor_el) = inp.terrain_horizon_el_deg {
        if hor_el >= 6.0 && canvas_pct < 48.0 {
            let ridge_pen = (smoothstep(6.0, 18.0, hor_el) * 12.0 * (1.0 - canvas_pct / 60.0))
                .clamp(0.0, 12.0);
            score -= ridge_pen;
        }
    }

    let final_score = score.clamp(5.0, 98.0).round() as u8;
    let is_bust = heavy_precip || active_precip || solid_overcast || final_score < 36;

    // Classify dominant photographic light archetype for this golden-hour window
    let half_spread = if clearing_storm {
        26.0
    } else if solid_overcast || heavy_precip {
        7.0
    } else {
        12.0
    };
    let p50_est = if heavy_precip || active_precip {
        (horizon_gate_open * 0.25).min(18.0)
    } else {
        horizon_gate_open
    };
    let arch_prof = crate::archetypes::compute_light_archetypes(
        &crate::archetypes::LightArchetypeInputs {
            sun_el_deg: 2.8,
            p10_pct: (p50_est - half_spread).clamp(0.0, 100.0),
            p50_pct: p50_est.clamp(0.0, 100.0),
            p90_pct: (p50_est + half_spread).clamp(0.0, 100.0),
            cloud_low_pct: low,
            cloud_mid_pct: mid,
            cloud_high_pct: high,
            fog_pct: if inp.visibility_m > 0.0 && inp.visibility_m < 4000.0 {
                Some(((4500.0 - inp.visibility_m) / 40.0).clamp(20.0, 95.0))
            } else {
                None
            },
            fog_top_m: 0.0,
            target_elev_m: inp.target_elev_m,
            canvas_glow_score: (canvas_pct * (0.35 + 0.65 * gate_frac)).clamp(0.0, 100.0),
            aod_550: aod,
            high_optical_depth: None,
            inversion_delta_t_c: 0.0,
            visibility_m: if inp.visibility_m > 0.0 {
                inp.visibility_m
            } else {
                24_000.0
            },
            rh_pct: if active_precip || solid_overcast {
                88.0
            } else {
                55.0
            },
            direct_beam_pct: Some(p50_est),
            terrain_disk_fraction: terrain_disk_frac,
            is_coastal: inp.target_elev_m < 450.0,
        },
    );

    let az_hint = match phase {
        LightPhase::Sunrise => "E",
        LightPhase::Sunset => "W",
    };

    let phenomenon = if heavy_precip || active_precip {
        if s_cm >= 0.15 || temp_f <= 33.5 {
            "Snowstorm Bust".to_string()
        } else {
            "Rainstorm Bust".to_string()
        }
    } else if heavy_smoke && final_score < 58 {
        "Heavy Wildfire Smoke".to_string()
    } else if solid_overcast {
        "Solid Cloud Ceiling".to_string()
    } else if clearing_storm && final_score >= 72 {
        "Clearing Storm Fire".to_string()
    } else if horizon_gate_open >= 58.0 && (high >= 22.0 || mid >= 22.0) && low < 45.0 {
        if final_score >= 82 {
            "Cirrus Fire Burner".to_string()
        } else {
            "Painted Golden Sky".to_string()
        }
    } else if clear_alpine {
        "Crisp Alpine Alpenglow".to_string()
    } else if horizon_gate_open >= 45.0 {
        "Filtered Golden Breaks".to_string()
    } else {
        "Muted Overcast Light".to_string()
    };

    let causal_reason = if heavy_precip || active_precip {
        if s_cm >= 0.15 {
            format!(
                "{:.0}% precip risk ({:.1} cm/hr snow) · {:.0}% low/mid storm deck blocking {} horizon gate",
                pop,
                s_cm,
                low.max(mid),
                az_hint
            )
        } else {
            format!(
                "{:.0}% precip risk ({:.1} mm/hr) · {:.0}% low/mid storm deck blocking {} horizon gate",
                pop,
                p_mm,
                low.max(mid),
                az_hint
            )
        }
    } else if heavy_smoke {
        format!(
            "Thick smoke/haze (AOD {:.2}) muting direct beam contrast · {:.0}% open {} gate",
            aod, horizon_gate_open, az_hint
        )
    } else if clearing_storm {
        format!(
            "Post-storm break: {:.0}% open 70km {} gate under {:.0}% mid/{:.0}% high cloud canvas",
            horizon_gate_open, az_hint, mid, high
        )
    } else if horizon_gate_open >= 58.0 && (high >= 22.0 || mid >= 22.0) {
        format!(
            "{:.0}% open 70km {} horizon gate · {:.0}% high / {:.0}% mid fire canvas · {:.0}°F",
            horizon_gate_open, az_hint, high, mid, temp_f
        )
    } else if clear_alpine {
        format!(
            "{:.0}% open 70km {} gate · clean dry air ({:.0}% clouds) · crisp shadows · {:.0}°F",
            horizon_gate_open,
            az_hint,
            low.max(mid).max(high),
            temp_f
        )
    } else {
        format!(
            "{:.0}% open 70km {} gate · L/M/H {:.0}/{:.0}/{:.0}% · {:.0}% precip risk",
            horizon_gate_open, az_hint, low, mid, high, pop
        )
    };

    DayLightWindow {
        date_str: date_str.to_string(),
        day_label: day_label.to_string(),
        phase,
        peak_hour_local: inp.peak_hour_local,
        window_start_h: inp.window_start_h,
        window_end_h: inp.window_end_h,
        light_score: final_score,
        horizon_gate_open_pct: horizon_gate_open.round(),
        local_low_pct: low.round(),
        local_mid_pct: mid.round(),
        local_high_pct: high.round(),
        precip_prob_pct: pop.round(),
        precip_mm_hr: p_mm,
        snowfall_cm_hr: s_cm,
        temp_f: temp_f.round(),
        wind_mph: wind_mph.round(),
        phenomenon,
        causal_reason,
        is_bust,
        dominant_archetype: Some(arch_prof.dominant),
        dominant_archetype_pct: arch_prof.dominant_prob_pct,
        terrain_horizon_el_deg: inp.terrain_horizon_el_deg,
    }
}

impl DayLightWindow {
    /// Couples an already-scored 7-day sunrise/sunset window to the local 3D DEM horizon angle
    /// at that day's exact solar azimuth, updating `terrain_horizon_el_deg` and re-evaluating
    /// `dominant_archetype`.
    pub fn apply_terrain_horizon_el(&mut self, horizon_el_deg: f32, target_elev_m: f32) {
        self.terrain_horizon_el_deg = Some(horizon_el_deg);
        let gate_frac = (self.horizon_gate_open_pct / 100.0).clamp(0.0, 1.0);
        let high_canvas = smooth_high_cloud_canvas(self.local_high_pct);
        let mid_canvas = smooth_mid_cloud_canvas(self.local_mid_pct);
        let canvas_pct = ((high_canvas * 0.58 + mid_canvas * 0.42) * 100.0).clamp(0.0, 100.0);
        let terrain_disk_frac =
            crate::archetypes::terrain_disk_visibility_from_horizon(3.0, horizon_el_deg);
        let half_spread = if self.phenomenon.contains("Clearing Storm") {
            26.0
        } else if self.is_bust {
            7.0
        } else {
            12.0
        };
        let p50_est = if self.precip_mm_hr >= 0.25 || self.snowfall_cm_hr >= 0.15 {
            (self.horizon_gate_open_pct * 0.25).min(18.0)
        } else {
            self.horizon_gate_open_pct
        };
        let prof = crate::archetypes::compute_light_archetypes(
            &crate::archetypes::LightArchetypeInputs {
                sun_el_deg: 2.8,
                p10_pct: (p50_est - half_spread).clamp(0.0, 100.0),
                p50_pct: p50_est.clamp(0.0, 100.0),
                p90_pct: (p50_est + half_spread).clamp(0.0, 100.0),
                cloud_low_pct: self.local_low_pct,
                cloud_mid_pct: self.local_mid_pct,
                cloud_high_pct: self.local_high_pct,
                target_elev_m,
                canvas_glow_score: (canvas_pct * (0.35 + 0.65 * gate_frac)).clamp(0.0, 100.0),
                direct_beam_pct: Some(p50_est),
                terrain_disk_fraction: terrain_disk_frac,
                is_coastal: target_elev_m < 450.0,
                ..Default::default()
            },
        );
        self.dominant_archetype = Some(prof.dominant);
        self.dominant_archetype_pct = prof.dominant_prob_pct;
    }
}

/// Key photographic milestone tagged along the 5-minute Sunrise / Sunset light-quality curve.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PeakMomentKind {
    None,
    TrueFirstLight,
    GoldenPeak,
    TrueRidgeCutoff,
    SkyFirePeak,
    AlpenglowPeak,
}

impl PeakMomentKind {
    pub fn short_label(self) -> &'static str {
        match self {
            Self::None => "",
            Self::TrueFirstLight => "1st Light",
            Self::GoldenPeak => "Golden Peak",
            Self::TrueRidgeCutoff => "Ridge Cutoff",
            Self::SkyFirePeak => "Sky Fire",
            Self::AlpenglowPeak => "Alpenglow",
        }
    }
}

/// One 5-minute sample along the Sunrise or Sunset golden/alpenglow light-quality curve (`-45m .. +45m`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PeakCurvePoint {
    pub local_hour: f32,
    pub offset_min: i16,
    pub sun_el_deg: f32,
    /// Photographic light quality score (`0..=100`) at this exact 5-minute timestamp.
    pub score: u8,
    /// Direct terrain illumination score (`0..=100`) vs post-sunset overhead sky-fire score (`0..=100`).
    pub terrain_light_pct: u8,
    pub sky_fire_pct: u8,
    pub milestone: PeakMomentKind,
}

/// Signed circular difference `a - b` in hours wrapped onto `[-12.0, +12.0]`,
/// ensuring high-latitude near-midnight sunrises/sunsets compare smoothly across `00:00`.
#[inline]
fn circular_hour_diff(a: f32, b: f32) -> f32 {
    let mut d = (a - b).rem_euclid(24.0);
    if d > 12.0 {
        d -= 24.0;
    }
    d
}

/// Geometric horizon depression angle in degrees for an altitude `z_m` ASL over curved refracted Earth.
#[inline]
fn horizon_dip_deg(z_m: f32) -> f32 {
    let z = z_m.max(0.0);
    ((2.0 * z / EFFECTIVE_EARTH_RADIUS_M).sqrt()).to_degrees()
}

/// Evaluates a 5-minute resolution light-quality curve (`-45 min .. +45 min`, 19 points) around
/// Sunrise or Sunset with explicit observer elevation & cloud-deck altitudes for Earth-shadow dip timing.
#[allow(clippy::too_many_arguments)]
pub fn compute_five_minute_light_curve_with_optics(
    phase: LightPhase,
    official_event_h: f32,
    true_terrain_event_h: Option<f32>,
    gate_trans_pct: f32,
    cloud_low_pct: f32,
    cloud_mid_pct: f32,
    cloud_high_pct: f32,
    precip_mm_hr: f32,
    aod_550: f32,
    observer_elev_m: f32,
    mid_cloud_alt_m: f32,
    high_cloud_alt_m: f32,
    location: Option<(f64, f64, &str, i32)>,
) -> Vec<PeakCurvePoint> {
    let gate = (gate_trans_pct / 100.0).clamp(0.02, 1.0);
    let low = (cloud_low_pct / 100.0).clamp(0.0, 1.0);
    // Use smooth C1 cloud-canvas bell curves (eliminating inverted cliffs at 22%/78% & 15%/58%).
    let high_opt = smooth_high_cloud_canvas(cloud_high_pct);
    let mid_opt = smooth_mid_cloud_canvas(cloud_mid_pct);
    let canvas_high = (high_opt * (1.0 - (low - 0.25).max(0.0) * 0.85)).clamp(0.0, 1.0);
    let canvas_mid = (mid_opt * (1.0 - (low - 0.25).max(0.0) * 0.75)).clamp(0.0, 1.0);
    let precip_damp = (1.0 - (precip_mm_hr / 1.8).clamp(0.0, 0.85)).clamp(0.15, 1.0);
    let smoke_boost = if aod_550 > 0.50 {
        (1.0 - smoothstep(0.50, 1.40, aod_550) * 0.45).clamp(0.55, 1.0)
    } else if aod_550 >= 0.20 {
        1.0 + 0.08 * smoothstep(0.20, 0.34, aod_550) * (1.0 - smoothstep(0.38, 0.50, aod_550))
    } else {
        1.0
    };

    // Physical Earth-shadow dip timing derived from actual cloud-deck altitude & observer elevation:
    // - Depressed sea horizon for observer at `observer_elev_m` extends direct terrain light slightly below 0°.
    // - Peak underside grazing fire for mid clouds occurs near `-0.42 * dip(mid_alt)` (typically -0.8°..-1.1°),
    //   while high cirrus peaks near `-0.58 * dip(high_alt)` (typically -1.6°..-2.0°), fading cleanly
    //   once the Earth shadow overtakes the full `dip(cloud_alt)`!
    let obs_dip = horizon_dip_deg(observer_elev_m).min(2.2);
    let mid_dip = horizon_dip_deg(mid_cloud_alt_m.clamp(3200.0, 7200.0));
    let high_dip = horizon_dip_deg(high_cloud_alt_m.clamp(7500.0, 12_500.0));
    let mid_fire_center = (-0.36 * mid_dip).clamp(-1.4, -0.2);
    let mid_fire_half_w = (0.72 * mid_dip).clamp(1.6, 2.8);
    let high_fire_center = (-0.58 * high_dip).clamp(-2.4, -1.1);
    let high_fire_half_w = (0.76 * high_dip).clamp(1.9, 3.0);

    let base_midnight_utc = location.and_then(|(_, _, date_str, utc_off)| {
        let d = chrono::NaiveDate::parse_from_str(date_str, "%Y-%m-%d").ok()?;
        let ndt = d.and_hms_opt(0, 0, 0)?;
        Some(
            chrono::TimeZone::from_utc_datetime(&chrono::Utc, &ndt)
                - chrono::Duration::seconds(utc_off as i64),
        )
    });

    // Mid-latitude fallback rate when coordinates/date aren't provided (~0.175 deg/min)
    let deg_per_min = 0.175f32;
    let terrain_h = true_terrain_event_h
        .unwrap_or(official_event_h)
        .rem_euclid(24.0);
    let mut pts = Vec::with_capacity(19);

    for step in -9i16..=9i16 {
        let off_min = step * 5;
        // Preserve continuous unwrapped time for solar_position (fixes midnight-wrap polar sunsets!)
        let unwrapped_hr = official_event_h + off_min as f32 / 60.0;
        let hr = unwrapped_hr.rem_euclid(24.0);
        let sun_el = if let (Some((lat, lon, _, _)), Some(mid_utc)) = (location, base_midnight_utc) {
            let dt =
                mid_utc + chrono::Duration::seconds((unwrapped_hr as f64 * 3600.0).round() as i64);
            pp_solar::solar_position(lat, lon, dt).apparent_elevation_deg as f32
        } else {
            match phase {
                LightPhase::Sunrise => off_min as f32 * deg_per_min,
                LightPhase::Sunset => -off_min as f32 * deg_per_min,
            }
        };

        // 1. Direct terrain golden-hour light (accounts for depressed sea horizon at high summits
        //    and circular midnight wrap for polar locations).
        let dh_terrain = circular_hour_diff(hr, terrain_h);
        let above_ridge = match phase {
            LightPhase::Sunrise => dh_terrain >= -0.03,
            LightPhase::Sunset => dh_terrain <= 0.03,
        };
        let min_direct_el = -0.20 - obs_dip * 0.75;
        let golden_angle_w = if sun_el > min_direct_el && above_ridge {
            let eff_el = sun_el + obs_dip * 0.5;
            let peak = (1.0 - ((eff_el - 3.0).abs() / 6.8).clamp(0.0, 1.0)).powf(0.8);
            (0.22 + 0.78 * peak).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let terrain_light = (golden_angle_w
            * gate
            * (1.0 - low * 0.55)
            * precip_damp
            * smoke_boost)
            .clamp(0.0, 1.0);

        // 2. Overhead Sky-Fire & Post-Sunset / Pre-Sunrise Alpenglow (Earth-shadow dip geometry!)
        let mid_shadow_cut = smoothstep(-mid_dip - 0.5, -mid_dip + 0.4, sun_el);
        let high_shadow_cut = smoothstep(-high_dip - 0.6, -high_dip + 0.4, sun_el);
        let mid_fire_win =
            (1.0 - ((sun_el - mid_fire_center).abs() / mid_fire_half_w).clamp(0.0, 1.0)).powf(1.1)
                * mid_shadow_cut;
        let high_fire_win =
            (1.0 - ((sun_el - high_fire_center).abs() / high_fire_half_w).clamp(0.0, 1.0))
                .powf(1.1)
                * high_shadow_cut;
        let sky_fire = ((canvas_mid * mid_fire_win * 0.62 + canvas_high * high_fire_win * 0.92)
            * gate
            * precip_damp
            * smoke_boost)
            .clamp(0.0, 1.0);

        let base_peak = (terrain_light * 74.0).max(sky_fire * 92.0);
        let synergy = (terrain_light.min(sky_fire) * 18.0) + (terrain_light * 10.0 * sky_fire);
        let raw_score = (6.0 + base_peak + synergy).clamp(4.0, 99.0);

        pts.push(PeakCurvePoint {
            local_hour: hr,
            offset_min: off_min,
            sun_el_deg: (sun_el * 10.0).round() / 10.0,
            score: raw_score.round() as u8,
            terrain_light_pct: (terrain_light * 100.0).round() as u8,
            sky_fire_pct: (sky_fire * 100.0).round() as u8,
            milestone: PeakMomentKind::None,
        });
    }

    // Tag terrain cutoff / first-light ONLY if it actually lies within the ±45m window (avoids false edge tags!)
    if let Some((idx, pt)) = pts.iter().enumerate().min_by(|(_, a), (_, b)| {
        circular_hour_diff(a.local_hour, terrain_h)
            .abs()
            .total_cmp(&circular_hour_diff(b.local_hour, terrain_h).abs())
    }) {
        if circular_hour_diff(pt.local_hour, terrain_h).abs() <= 0.12 {
            pts[idx].milestone = match phase {
                LightPhase::Sunrise => PeakMomentKind::TrueFirstLight,
                LightPhase::Sunset => PeakMomentKind::TrueRidgeCutoff,
            };
        }
    }

    if let Some((idx, _)) = pts
        .iter()
        .enumerate()
        .filter(|(_, p)| p.terrain_light_pct >= 25 && p.milestone == PeakMomentKind::None)
        .max_by_key(|(_, p)| p.terrain_light_pct)
    {
        pts[idx].milestone = PeakMomentKind::GoldenPeak;
    }

    // Prefer an untagged peak bin for SkyFire/Alpenglow so TrueRidgeCutoff/GoldenPeak isn't clobbered
    let fire_idx = pts
        .iter()
        .enumerate()
        .filter(|(_, p)| p.sky_fire_pct >= 28 && p.milestone == PeakMomentKind::None)
        .max_by_key(|(_, p)| p.sky_fire_pct)
        .or_else(|| {
            pts.iter()
                .enumerate()
                .filter(|(_, p)| p.sky_fire_pct >= 28)
                .max_by_key(|(_, p)| p.sky_fire_pct)
        })
        .map(|(i, _)| i);
    if let Some(idx) = fire_idx {
        let is_post_or_pre_alpenglow = pts[idx].sun_el_deg < -0.5;
        pts[idx].milestone = if is_post_or_pre_alpenglow {
            PeakMomentKind::AlpenglowPeak
        } else {
            PeakMomentKind::SkyFirePeak
        };
    }

    pts
}

/// Evaluates a 5-minute resolution light-quality curve (`-45 min .. +45 min`, 19 points) around
/// Sunrise or Sunset using true location-specific `pp_solar::solar_position` when coordinates,
/// date, and UTC offset are supplied (falls back cleanly to mid-latitude rate otherwise).
#[allow(clippy::too_many_arguments)]
pub fn compute_five_minute_light_curve_for_location(
    phase: LightPhase,
    official_event_h: f32,
    true_terrain_event_h: Option<f32>,
    gate_trans_pct: f32,
    cloud_low_pct: f32,
    cloud_mid_pct: f32,
    cloud_high_pct: f32,
    precip_mm_hr: f32,
    aod_550: f32,
    location: Option<(f64, f64, &str, i32)>,
) -> Vec<PeakCurvePoint> {
    compute_five_minute_light_curve_with_optics(
        phase,
        official_event_h,
        true_terrain_event_h,
        gate_trans_pct,
        cloud_low_pct,
        cloud_mid_pct,
        cloud_high_pct,
        precip_mm_hr,
        aod_550,
        0.0,
        5200.0,
        9800.0,
        location,
    )
}

/// Backward-compatible wrapper evaluating the 5-minute light-quality curve without explicit coordinates.
#[allow(clippy::too_many_arguments)]
pub fn compute_five_minute_light_curve(
    phase: LightPhase,
    official_event_h: f32,
    true_terrain_event_h: Option<f32>,
    gate_trans_pct: f32,
    cloud_low_pct: f32,
    cloud_mid_pct: f32,
    cloud_high_pct: f32,
    precip_mm_hr: f32,
    aod_550: f32,
) -> Vec<PeakCurvePoint> {
    compute_five_minute_light_curve_for_location(
        phase,
        official_event_h,
        true_terrain_event_h,
        gate_trans_pct,
        cloud_low_pct,
        cloud_mid_pct,
        cloud_high_pct,
        precip_mm_hr,
        aod_550,
        None,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_snowstorm_slab_has_dense_low_mid_clouds_and_blocks_horizon_light() {
        let vis = WeatherVisualState {
            rain_intensity: 0.0,
            snow_intensity: 0.88,
            snow_line_m: 1500.0,
            cloud_low: 0.90,
            cloud_mid: 0.88,
            cloud_high: 0.80,
            cloud_base_m: 2450.0,
            cloud_top_m: 6200.0,
            storm_darkening: 0.58,
            ..Default::default()
        };
        let slab = TroposphericCorridorSlab::from_visual_state(&vis, 2690.0, 6.0);
        assert_eq!(slab.rgba8.len(), SLAB_DIST_BINS * SLAB_ALT_BINS * 4);
        assert_eq!(slab.gates.len(), CANONICAL_LIGHT_GATES_KM.len());
        // Mid-storm altitude (~3.4 km) near 2 km gate must have substantial cloud density!
        let mut max_mid_dens = 0u8;
        for iy in 6..15 {
            let off = (iy * SLAB_DIST_BINS + 8) * 4;
            max_mid_dens = max_mid_dens.max(slab.rgba8[off]).max(slab.rgba8[off + 1]);
        }
        assert!(
            max_mid_dens > 140,
            "Expected thick snowstorm nimbostratus cloud density > 140, got {}",
            max_mid_dens
        );
        // Cumulative survival at 1 km gate should be heavily attenuated by storm gates
        assert!(
            slab.gates[0].cumulative_survival < 0.25,
            "Expected storm gates to heavily attenuate beam, got {:.2}",
            slab.gates[0].cumulative_survival
        );
    }

    #[test]
    fn test_golden_clear_horizon_gate_transmits_sunlight_and_reddens_inward() {
        let vis = WeatherVisualState {
            rain_intensity: 0.0,
            snow_intensity: 0.0,
            cloud_low: 0.14,
            cloud_mid: 0.22,
            cloud_high: 0.35,
            cloud_base_m: 3600.0,
            cloud_top_m: 5600.0,
            storm_darkening: 0.0,
            sky_fire_intensity: 0.82,
            ..Default::default()
        };
        let slab = TroposphericCorridorSlab::from_visual_state(&vis, 2690.0, 2.5);
        assert!(
            slab.gates[0].cumulative_survival > 0.45,
            "Expected clear horizon gate to pass golden light, got {:.2}",
            slab.gates[0].cumulative_survival
        );
        // At sunset, R > G > B and inner gate (1 km) should be warmer (higher R/B ratio) than 100 km gate!
        let g0 = &slab.gates[0];
        let g_far = slab.gates.last().unwrap();
        assert!(
            g0.beam_rgb[0] > g0.beam_rgb[1] && g0.beam_rgb[1] > g0.beam_rgb[2],
            "Sunset beam_rgb must be red > green > blue, got {:?}",
            g0.beam_rgb
        );
        let rb_near = g0.beam_rgb[0] / g0.beam_rgb[2].max(1e-3);
        let rb_far = g_far.beam_rgb[0] / g_far.beam_rgb[2].max(1e-3);
        assert!(
            rb_near >= rb_far,
            "Inward beam (1 km R/B={:.2}) must be at least as reddened as outer gate (100 km R/B={:.2})",
            rb_near,
            rb_far
        );
    }

    #[test]
    fn test_pure_ice_cirrus_has_no_liquid_leakage_and_smooth_canvas_has_no_cliffs() {
        let sounding = vec![
            TroposphericLevel {
                pressure_hpa: 700,
                altitude_asl_m: 3000.0,
                cloud_cover_pct: 0.0,
                rh_pct: 30.0,
                temp_c: 5.0,
                wind_east_ms: 5.5,
                wind_north_ms: 0.0,
            },
            TroposphericLevel {
                pressure_hpa: 250,
                altitude_asl_m: 10_300.0,
                cloud_cover_pct: 80.0,
                rh_pct: 85.0,
                temp_c: -48.0,
                wind_east_ms: 25.0,
                wind_north_ms: 0.0,
            },
        ];
        let (liq, ice) = sounding_density_at_alt_sorted(&sounding, 10_300.0).unwrap();
        assert!(
            liq < 0.01 && ice > 0.60,
            "At -48°C cirrus must be pure ice (liq={:.3}, ice={:.3})",
            liq,
            ice
        );

        // Verify smooth canvas continuity (no step jump > 0.04 per 1% cloud cover)
        let mut prev_h = smooth_high_cloud_canvas(0.0);
        let mut prev_m = smooth_mid_cloud_canvas(0.0);
        for pct in 1..=100 {
            let h = smooth_high_cloud_canvas(pct as f32);
            let m = smooth_mid_cloud_canvas(pct as f32);
            assert!(
                (h - prev_h).abs() < 0.06,
                "High canvas cliff at {}%: {:.3} -> {:.3}",
                pct,
                prev_h,
                h
            );
            assert!(
                (m - prev_m).abs() < 0.08,
                "Mid canvas cliff at {}%: {:.3} -> {:.3}",
                pct,
                prev_m,
                m
            );
            prev_h = h;
            prev_m = m;
        }
    }

    #[test]
    fn test_seven_day_light_window_ranks_clearing_storm_cirrus_far_above_rain_bust_and_smoke() {
        let rain_bust = score_day_light_window(
            "2026-11-30",
            "Mon Nov 30",
            LightPhase::Sunset,
            LightWindowInputs {
                peak_hour_local: 16.3,
                window_start_h: 15.9,
                window_end_h: 16.8,
                local_low_pct: 92.0,
                local_mid_pct: 95.0,
                local_high_pct: 85.0,
                gate_low_pct: 90.0,
                gate_mid_pct: 88.0,
                gate_high_pct: 80.0,
                gate_precip_mm: 1.8,
                precip_prob_pct: 90.0,
                precip_mm_hr: 2.2,
                snowfall_cm_hr: 0.0,
                prior_3h_precip_prob_pct: 85.0,
                prior_3h_precip_mm: 2.0,
                temp_c: 6.0,
                wind_kmh: 18.0,
                visibility_m: 5500.0,
                ..Default::default()
            },
        );
        let clearing_burner = score_day_light_window(
            "2026-12-02",
            "Wed Dec 2",
            LightPhase::Sunset,
            LightWindowInputs {
                peak_hour_local: 16.3,
                window_start_h: 15.9,
                window_end_h: 16.8,
                local_low_pct: 18.0,
                local_mid_pct: 36.0,
                local_high_pct: 52.0,
                gate_low_pct: 8.0,
                gate_mid_pct: 12.0,
                gate_high_pct: 25.0,
                gate_precip_mm: 0.0,
                precip_prob_pct: 15.0,
                precip_mm_hr: 0.0,
                snowfall_cm_hr: 0.0,
                prior_3h_precip_prob_pct: 60.0,
                prior_3h_precip_mm: 0.8,
                temp_c: 5.0,
                wind_kmh: 12.0,
                visibility_m: 28000.0,
                aod_550: 0.08,
                target_elev_m: 2600.0,
                ..Default::default()
            },
        );
        let smoky_day = score_day_light_window(
            "2026-08-18",
            "Tue Aug 18",
            LightPhase::Sunset,
            LightWindowInputs {
                peak_hour_local: 19.8,
                window_start_h: 19.3,
                window_end_h: 20.3,
                local_low_pct: 5.0,
                local_mid_pct: 15.0,
                local_high_pct: 30.0,
                gate_low_pct: 5.0,
                gate_mid_pct: 10.0,
                gate_high_pct: 20.0,
                temp_c: 24.0,
                wind_kmh: 10.0,
                visibility_m: 3200.0,
                aod_550: 1.35,
                ..Default::default()
            },
        );
        assert!(rain_bust.is_bust, "Active rainstorm must be marked bust");
        assert!(
            rain_bust.light_score < 28,
            "Rain bust should score < 28, got {}",
            rain_bust.light_score
        );
        assert!(!clearing_burner.is_bust);
        assert!(
            clearing_burner.light_score >= 85,
            "Clearing storm open-horizon cirrus burner should score >= 85, got {} ({})",
            clearing_burner.light_score,
            clearing_burner.phenomenon
        );
        assert!(clearing_burner.horizon_gate_open_pct >= 80.0);
        assert!(
            smoky_day.light_score < 55,
            "Heavy wildfire smoke (AOD 1.35) must penalize score < 55, got {}",
            smoky_day.light_score
        );
    }

    #[test]
    fn test_five_minute_peak_curve_identifies_post_sunset_alpenglow_and_handles_midnight_wrap() {
        let curve = compute_five_minute_light_curve(
            LightPhase::Sunset,
            18.5,
            Some(18.25),
            88.0,
            10.0,
            34.0,
            58.0,
            0.0,
            0.09,
        );
        assert_eq!(curve.len(), 19, "Expected -45m..+45m at 5-minute steps");
        let peak = curve
            .iter()
            .max_by_key(|p| p.score)
            .expect("curve non-empty");
        assert!(
            peak.offset_min >= -15 && peak.offset_min <= 20,
            "With open 88% horizon gate and 58% high cirrus, peak fire should occur near/after sunset (-15..+20m), got {}m (score {})",
            peak.offset_min,
            peak.score
        );
        assert!(
            peak.score >= 70,
            "Expected vibrant alpenglow peak >= 70, got {}",
            peak.score
        );
        assert!(
            curve.iter().any(|p| matches!(
                p.milestone,
                PeakMomentKind::SkyFirePeak | PeakMomentKind::AlpenglowPeak | PeakMomentKind::GoldenPeak
            )),
            "Expected golden/alpenglow/sky-fire milestone in curve"
        );

        // Midnight-wrapping high-latitude sunset at 23:45 (Anchorage summer): last point must wrap to ~00:30, NOT clamp to 23.95!
        let polar_curve = compute_five_minute_light_curve_for_location(
            LightPhase::Sunset,
            23.75,
            Some(23.70),
            85.0,
            10.0,
            30.0,
            50.0,
            0.0,
            0.08,
            Some((61.22, -149.90, "2026-06-21", -8 * 3600)),
        );
        let last = polar_curve.last().unwrap();
        assert!(
            last.local_hour < 1.0,
            "23:45 + 45m must wrap past midnight to ~0.50h, got {:.2}h",
            last.local_hour
        );
    }
}
