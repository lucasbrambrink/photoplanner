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
    let t = ((x - edge0) / (edge1 - edge0).max(1e-5)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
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
        liq = liq.max(dens * (1.0 - ice_f * 0.75));
        ice = ice.max(dens * ice_f);
    }
    (liq, ice)
}

/// Evaluates `(liquid_density, ice_density)` at `z_m` from real 8-level isobaric sounding (`925..250 hPa`).
fn sounding_density_at_alt(levels: &[TroposphericLevel], z_m: f32) -> Option<(f32, f32)> {
    if levels.len() < 2 {
        return None;
    }
    // Levels are ordered from 925 hPa (low alt) -> 250 hPa (high alt)
    let mut sorted = levels.to_vec();
    sorted.sort_by(|a, b| a.altitude_asl_m.total_cmp(&b.altitude_asl_m));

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
    // Physical ice fraction transitions smoothly from 0°C (liquid) -> -18°C (mixed) -> -34°C (pure ice)
    let ice_frac = smoothstep(-2.0, -32.0, temp_c);
    Some((raw * (1.0 - ice_frac * 0.72), raw * ice_frac))
}

/// Evaluates `(liquid_density, ice_density)` from `WeatherVisualState` alone (for presets or fallback).
fn visual_state_density_at_alt(
    visual: &WeatherVisualState,
    target_elev_m: f32,
    dist_km: f32,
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
        // For GoldenClear preset, open a clear horizon light gate beyond ~55 km so sunset fire streams underneath!
        let horizon_clear = if precip < 0.05 && visual.storm_darkening < 0.15 && visual.sky_fire_intensity > 0.45 {
            1.0 - 0.72 * smoothstep(38.0, 92.0, dist_km)
        } else {
            1.0
        };
        let d = (low_eff * (0.78 + 0.22 * precip) * f_in * f_out * horizon_clear).clamp(0.0, 1.0);
        let cold_ice = if is_snow {
            smoothstep(visual.snow_line_m - 150.0, visual.snow_line_m + 1400.0, z_m) * 0.65
        } else {
            smoothstep(visual.snow_line_m + 400.0, visual.snow_line_m + 2400.0, z_m) * 0.45
        };
        liq = liq.max(d * (1.0 - cold_ice * 0.55));
        ice = ice.max(d * cold_ice);
    }

    // 3. Mid-tropospheric altostratus / altocumulus (3.5..6.8 km ASL)
    let mid_eff = visual.cloud_mid.max(precip * 0.88);
    if mid_eff > 0.03 {
        let base = (target_elev_m + 1400.0).clamp(3200.0, 4800.0);
        let top = (base + 2200.0 + precip * 800.0).min(7200.0);
        let f_in = smoothstep(base - 220.0, base + 220.0, z_m);
        let f_out = 1.0 - smoothstep(top - 320.0, top + 360.0, z_m);
        let horizon_clear = if precip < 0.05 && visual.storm_darkening < 0.15 && visual.sky_fire_intensity > 0.45 {
            1.0 - 0.68 * smoothstep(45.0, 100.0, dist_km)
        } else {
            1.0
        };
        let d = (mid_eff * 0.88 * f_in * f_out * horizon_clear).clamp(0.0, 1.0);
        let ice_f = if is_snow { 0.62 } else { 0.38 };
        liq = liq.max(d * (1.0 - ice_f * 0.60));
        ice = ice.max(d * ice_f);
    }

    // 4. Upper-tropospheric cirrus / anvil (7.4..11.6 km ASL)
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
        let mut sorted_stations = stations.to_vec();
        sorted_stations.sort_by(|a, b| a.distance_km.total_cmp(&b.distance_km));

        let mut liq_grid = vec![0.0_f32; SLAB_DIST_BINS * SLAB_ALT_BINS];
        let mut ice_grid = vec![0.0_f32; SLAB_DIST_BINS * SLAB_ALT_BINS];

        for ix in 0..SLAB_DIST_BINS {
            let d_km = slab_bin_to_dist_km(ix, SLAB_DIST_BINS, SLAB_MAX_DIST_KM);
            // Weight real origin 8-level pressure sounding strongest near origin (0..18 km)
            let sounding_w = if tropospheric_levels.len() >= 2 {
                (1.0 - smoothstep(4.0, 26.0, d_km)) * 0.72
            } else {
                0.0
            };

            for iy in 0..SLAB_ALT_BINS {
                let z_m = slab_bin_to_alt_m(iy, SLAB_ALT_BINS, SLAB_MAX_ALT_M);
                let (mut liq, mut ice) = if !sorted_stations.is_empty() {
                    sample_stations_interpolated(&sorted_stations, d_km, z_m)
                } else {
                    visual_state_density_at_alt(visual, target_elev_m, d_km, z_m)
                };

                if sounding_w > 0.01 {
                    if let Some((s_liq, s_ice)) = sounding_density_at_alt(tropospheric_levels, z_m)
                    {
                        liq = liq * (1.0 - sounding_w) + s_liq * sounding_w;
                        ice = ice * (1.0 - sounding_w) + s_ice * sounding_w;
                    }
                }

                // Ensure active NWS-fused rain/snow at origin is never starved of near-field nimbostratus!
                let (v_liq, v_ice) =
                    visual_state_density_at_alt(visual, target_elev_m, d_km, z_m);
                let precip_floor_w =
                    (visual.rain_intensity.max(visual.snow_intensity) * (1.0 - smoothstep(15.0, 65.0, d_km)))
                        .clamp(0.0, 0.85);
                if precip_floor_w > 0.05 {
                    liq = liq.max(v_liq * precip_floor_w);
                    ice = ice.max(v_ice * precip_floor_w);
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
        let eval_el_rad = sun_el_deg.clamp(-1.8, 75.0).to_radians();
        let tan_el = eval_el_rad.tan();
        let aod = visual.aod_550.clamp(0.04, 0.9);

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

        // For every (dist_bin, alt_bin), trace curved-Earth solar ray OUTWARD toward sun (`d_km -> 140 km`)
        // to compute exact direct solar beam survival & Rayleigh/Chappuis reddening!
        let mut rgba8 = vec![0u8; SLAB_DIST_BINS * SLAB_ALT_BINS * 4];
        for iy in 0..SLAB_ALT_BINS {
            let z0 = slab_bin_to_alt_m(iy, SLAB_ALT_BINS, SLAB_MAX_ALT_M);
            for ix in 0..SLAB_DIST_BINS {
                let d0_km = slab_bin_to_dist_km(ix, SLAB_DIST_BINS, SLAB_MAX_DIST_KM);
                let mut cloud_od = 0.0_f32;
                let mut air_path_km = 0.0_f32;

                // 24 curved-Earth raymarch steps from d0_km out to SLAB_MAX_DIST_KM (or tropopause exit)
                let rem_km = (SLAB_MAX_DIST_KM - d0_km).max(1.0);
                let n_steps = 24usize;
                let ds_km = rem_km / n_steps as f32;
                for st in 0..n_steps {
                    let s_km = (st as f32 + 0.5) * ds_km;
                    let d_cur = d0_km + s_km;
                    let s_m = s_km * 1000.0;
                    // Refracted curved-Earth ray height
                    let z_cur = z0 + s_m * tan_el + (s_m * s_m) / (2.0 * EFFECTIVE_EARTH_RADIUS_M);
                    if z_cur > SLAB_MAX_ALT_M {
                        break;
                    }
                    if z_cur < 0.0 {
                        // Ray dips below curved Earth horizon!
                        cloud_od += 10.0;
                        break;
                    }
                    let l_d = sample_grid(&liq_grid, d_cur, z_cur);
                    let i_d = sample_grid(&ice_grid, d_cur, z_cur);
                    // Nonlinear broken-cloud gap extinction: scattered clouds (0.15-0.25) let direct
                    // golden beams pass between turrets, while overcast storm decks (0.75-0.95) block!
                    let ext_per_km =
                        l_d * l_d * 0.28 + l_d * 0.032 + i_d * i_d * 0.075 + i_d * 0.012;
                    cloud_od += ext_per_km * ds_km;
                    let rho_rel = (-z_cur / 8200.0).exp();
                    air_path_km += ds_km * rho_rel;
                }

                // Beer-Lambert survival through all upwind gates + Rayleigh/aerosol attenuation
                let rayleigh_od = air_path_km * (0.0055 + aod * 0.012);
                let survival = (-cloud_od - rayleigh_od * 0.45).exp().clamp(0.0, 1.0);
                // Spectral reddening / golden alpenglow increases with long clean low-altitude air path!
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

        for &g_km in &CANONICAL_LIGHT_GATES_KM {
            let s_m = g_km * 1000.0;
            let z_ray = (target_elev_m
                + s_m * tan_el
                + (s_m * s_m) / (2.0 * EFFECTIVE_EARTH_RADIUS_M))
                .clamp(0.0, 28_000.0);
            gate_ray_z.push(z_ray);

            // Integrate local OD strictly within `(prev_d_km .. g_km]`
            let sub = 8usize;
            let ds = ((g_km - prev_d_km) / sub as f32).max(0.05);
            let mut seg_od = 0.0_f32;
            for k in 0..sub {
                let d_cur = prev_d_km + (k as f32 + 0.5) * ds;
                let dm = d_cur * 1000.0;
                let z_cur =
                    target_elev_m + dm * tan_el + (dm * dm) / (2.0 * EFFECTIVE_EARTH_RADIUS_M);
                if (0.0..=SLAB_MAX_ALT_M).contains(&z_cur) {
                    let l_d = sample_grid(&liq_grid, d_cur, z_cur);
                    let i_d = sample_grid(&ice_grid, d_cur, z_cur);
                    let ext_per_km =
                        l_d * l_d * 0.28 + l_d * 0.032 + i_d * i_d * 0.075 + i_d * 0.012;
                    seg_od += ext_per_km * ds;
                }
            }
            gate_ods.push(seg_od);
            prev_d_km = g_km;
        }

        // Accumulate survival from outer horizon (`100 km`) inward to `1 km`!
        let mut cum_from_horizon = vec![1.0_f32; CANONICAL_LIGHT_GATES_KM.len()];
        let mut running = 1.0_f32;
        for i in (0..CANONICAL_LIGHT_GATES_KM.len()).rev() {
            running *= (-gate_ods[i]).exp();
            cum_from_horizon[i] = running.clamp(0.02, 1.0);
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

            let warm = smoothstep(20.0, 2.0, sun_el_deg) * smoothstep(2.0, 80.0, g_km);
            let beam_rgb = [
                (0.95 + 0.05 * warm) * (0.35 + 0.65 * cum_surv),
                (0.92 - 0.36 * warm) * (0.35 + 0.65 * cum_surv),
                (0.88 - 0.62 * warm) * (0.35 + 0.65 * cum_surv),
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
    fn test_golden_clear_horizon_gate_transmits_sunlight() {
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
        let slab = TroposphericCorridorSlab::from_visual_state(&vis, 2690.0, 4.5);
        assert!(
            slab.gates[0].cumulative_survival > 0.45,
            "Expected clear horizon gate to pass golden light, got {:.2}",
            slab.gates[0].cumulative_survival
        );
    }
}
