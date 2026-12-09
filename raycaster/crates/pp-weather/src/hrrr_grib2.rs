//! Zero-dependency Pure-Rust NOAA HRRR 3 km S3 `.idx` + GRIB2 Byte-Range Sounding & Grid Client.
//!
//! Fetches targeted byte ranges directly from `https://noaa-hrrr-bdp-pds.s3.amazonaws.com/`,
//! unpacks GRIB2 DRT `5.0`, `5.2`, and `5.3` (Complex Packing + 1st/2nd-order spatial differencing)
//! + Section 6 bitmaps in compiled native Rust across BOTH:
//! - `wrfsfc`: 2D surface precip/snow/wind/smoke/cloud boundaries (`PRATE`, `APCP`, `CSNOW`, `CRAIN`,
//!   `GUST`, `UGRD/VGRD`, `TMP`, `DPT`, `RH`, `HPBL`, `AOTK`, `TCOLW`, `TCOLI`, `TCDC/LCDC/MCDC/HCDC`).
//! - `wrfprs`: multi-level pressure soundings (`950, 900, 850, 750, 700, 600, 500, 400, 350, 300, 250 mb`)
//!   resolving true thermal inversions + the exact 9 stretched free-tropospheric altitude slabs (`1.2–12.5 km`).
//! - 3-Hour Bracket (`t-1h, t, t+1h`) concurrent fetch with smooth temporal interpolation.

use crate::cache;
use anyhow::{anyhow, Result};
use chrono::{DateTime, Duration as ChronoDuration, Timelike, Utc};
use pp_raycast::{HybridGrid2D, NestedAtmosphericGrid, FREE_TROPO_LAYERS, FREE_TROPO_LAYER_EDGES_M};
use pp_terrain::{meters_per_deg_lon, METERS_PER_DEG_LAT};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;

pub const HRRR_NX: usize = 1799;
pub const HRRR_NY: usize = 1059;
const HRRR_R_M: f64 = 6_371_229.0;
const HRRR_DX_M: f64 = 3_000.0;
const HRRR_S3_BASE: &str = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com";

/// Pressure levels fetched from `wrfprs` to resolve marine/valley inversions & all 9 free-troposphere slabs.
const PRS_LEVELS_MB: &[u32] = &[950, 900, 850, 750, 700, 600, 500, 400, 350, 300, 250];

fn hrrr_constants() -> (f64, f64, f64, f64, f64, f64) {
    let phi0 = 38.5_f64.to_radians();
    let lam0 = (262.5_f64 - 360.0).to_radians();
    let n = phi0.sin();
    let f = (phi0.cos() * (std::f64::consts::FRAC_PI_4 + phi0 * 0.5).tan().powf(n)) / n;
    let (x1, y1) = lcc_xy_m_raw(21.138123, 237.280472 - 360.0, lam0, n, f);
    (lam0, n, f, x1, y1, HRRR_DX_M)
}

#[inline]
fn lcc_xy_m_raw(lat_deg: f64, lon_deg: f64, lam0: f64, n: f64, f: f64) -> (f64, f64) {
    let phi = lat_deg.clamp(-80.0, 85.0).to_radians();
    let lon_norm = ((lon_deg + 180.0).rem_euclid(360.0)) - 180.0;
    let lam = lon_norm.to_radians();
    let rho = HRRR_R_M * f / (std::f64::consts::FRAC_PI_4 + phi * 0.5).tan().powf(n);
    let theta = n * (lam - lam0);
    (rho * theta.sin(), -rho * theta.cos())
}

/// Converts WGS84 `(lat, lon)` into fractional HRRR 3 km grid coordinates `(fi_east, fj_north)`.
pub fn hrrr_latlon_to_ij(lat: f64, lon: f64) -> (f64, f64) {
    let (lam0, n, f, x1, y1, dx) = hrrr_constants();
    let (x, y) = lcc_xy_m_raw(lat, lon, lam0, n, f);
    ((x - x1) / dx, (y - y1) / dx)
}

/// Rotates HRRR Lambert Conformal Conic grid-relative winds into Earth-relative `(u_east, v_north)` m/s.
pub fn rotate_hrrr_uv_to_earth(u_grid: f64, v_grid: f64, lon_deg: f64) -> (f64, f64) {
    let (lam0, n, _, _, _, _) = hrrr_constants();
    let lon_norm = ((lon_deg + 180.0).rem_euclid(360.0)) - 180.0;
    let theta = n * (lon_norm.to_radians() - lam0);
    let ct = theta.cos();
    let st = theta.sin();
    (u_grid * ct + v_grid * st, -u_grid * st + v_grid * ct)
}

/// Returns `true` when `(lat, lon)` lies inside the CONUS 3 km HRRR domain.
pub fn is_in_hrrr_conus(lat: f64, lon: f64) -> bool {
    if !(21.0..=53.0).contains(&lat) || !(-135.0..=-60.0).contains(&lon) {
        return false;
    }
    let (fi, fj) = hrrr_latlon_to_ij(lat, lon);
    fi >= 4.0 && fi <= (HRRR_NX as f64 - 5.0) && fj >= 4.0 && fj <= (HRRR_NY as f64 - 5.0)
}

/// Sundqvist (1989) relative-humidity cloud fraction parameterization matching `planner/weather/hrrr_s3.py`.
#[inline]
pub fn sundqvist_rh_cf(rh_pct: f64, rh_crit: f64) -> f64 {
    let r = (rh_pct / 100.0).clamp(0.0, 1.0);
    if r <= rh_crit {
        return 0.0;
    }
    let frac = ((1.0 - r) / (1.0 - rh_crit).max(0.02)).clamp(0.0, 1.0);
    (1.0 - frac.sqrt()).clamp(0.0, 1.0)
}

/// Decodes a single GRIB2 message (`DRT=5.0`, `5.2`, `5.3`, `5.4`, `5.41`, `5.42` + Section 6 bitmap)
/// into `(nx, ny, values)` via the unified pure-Rust decoder in `grib2_common`.
pub fn decode_grib2_message(buf: &[u8]) -> Result<(usize, usize, Vec<f32>)> {
    crate::grib2_common::decode_grib2_message(buf)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HrrrSurfaceSample {
    pub temp_c: f64,
    pub dewpoint_c: f64,
    pub rh_pct: f64,
    pub wind_u_east_ms: f64,
    pub wind_v_north_ms: f64,
    pub wind_gust_kmh: f64,
    pub precip_rate_mm_hr: f64,
    pub is_snow: bool,
    pub is_rain: bool,
    #[serde(default)]
    pub snow_depth_m: f64,
    pub aod_550: f64,
    pub bl_cloud_pct: f64,
    pub low_cloud_pct: f64,
    pub mid_cloud_pct: f64,
    pub high_cloud_pct: f64,
    pub cloud_base_m: f64,
    pub cloud_top_m: f64,
    pub pbl_agl_m: f64,
    pub has_wrfprs_sounding: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HrrrCorridorResult {
    pub cycle_tag: String,
    pub valid_utc: String,
    pub origin_surface: HrrrSurfaceSample,
    pub nested_grid: NestedAtmosphericGrid,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HrrrBracketResult {
    /// Available hours in the `t-1h, t, t+1h` golden-hour bracket
    pub bracket_hours_utc: Vec<String>,
    pub center: HrrrCorridorResult,
    pub prev: Option<HrrrCorridorResult>,
    pub next: Option<HrrrCorridorResult>,
}

fn encode_base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = chunk.get(1).copied().unwrap_or(0) as u32;
        let b2 = chunk.get(2).copied().unwrap_or(0) as u32;
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn sample_grid_bilinear(grid: &[f32], nx: usize, ny: usize, fi: f64, fj: f64, fallback: f64) -> f64 {
    if grid.len() < nx * ny || nx == 0 || ny == 0 {
        return fallback;
    }
    // Reject coordinates outside the HRRR domain instead of smearing boundary edge pixels across 380 km!
    if !fi.is_finite()
        || !fj.is_finite()
        || fi < -0.5
        || fj < -0.5
        || fi > (nx as f64 - 0.5)
        || fj > (ny as f64 - 0.5)
    {
        return fallback;
    }
    let i0 = (fi.floor() as isize).clamp(0, nx as isize - 1) as usize;
    let j0 = (fj.floor() as isize).clamp(0, ny as isize - 1) as usize;
    let i1 = (i0 + 1).min(nx - 1);
    let j1 = (j0 + 1).min(ny - 1);
    let tx = (fi - i0 as f64).clamp(0.0, 1.0);
    let ty = (fj - j0 as f64).clamp(0.0, 1.0);
    let v00 = grid[j0 * nx + i0];
    let v10 = grid[j0 * nx + i1];
    let v01 = grid[j1 * nx + i0];
    let v11 = grid[j1 * nx + i1];
    if !v00.is_finite() || !v10.is_finite() || !v01.is_finite() || !v11.is_finite() {
        for v in [v00, v10, v01, v11] {
            if v.is_finite() {
                return v as f64;
            }
        }
        return fallback;
    }
    let a = v00 as f64 * (1.0 - tx) + v10 as f64 * tx;
    let b = v01 as f64 * (1.0 - tx) + v11 as f64 * tx;
    a * (1.0 - ty) + b * ty
}

#[inline]
fn quant_u8(val: f64, max_val: f64) -> u8 {
    ((val / max_val).clamp(0.0, 1.0) * 255.0).round() as u8
}

type GridRowBuffers = (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>);

/// Builds a 2D `HybridGrid2D` fusing `wrfsfc` surface/BL fields + `wrfprs` multi-level soundings
/// into the exact 9 stretched free-tropospheric altitude slabs (`1.2–12.5 km` ASL).
fn build_hybrid_grid_2d(
    sfc_fields: &HashMap<String, (usize, usize, Vec<f32>)>,
    prs_fields: &HashMap<String, (usize, usize, Vec<f32>)>,
    origin_lat: f64,
    origin_lon: f64,
    grid_size: usize,
    span_m: f64,
) -> HybridGrid2D {
    let half = span_m * 0.5;
    let n_cells = grid_size * grid_size;
    let mut bl_rgba = vec![0u8; n_cells * 4];
    let mut sfc_rgba = vec![0u8; n_cells * 4];
    let mut layers_cf = vec![0u8; FREE_TROPO_LAYERS * n_cells];
    let mut layers_tau = vec![0u8; FREE_TROPO_LAYERS * n_cells];

    let sample_map = |map: &HashMap<String, (usize, usize, Vec<f32>)>, k: &str, fi: f64, fj: f64, def: f64| -> f64 {
        map.get(k)
            .map(|(nx, ny, g)| sample_grid_bilinear(g, *nx, *ny, fi, fj, def))
            .unwrap_or(def)
    };

    let has_prs = !prs_fields.is_empty();

    // Pre-build pressure level key strings once outside the spatial loop
    let prs_keys: Vec<(u32, String, String, String, String, String)> = PRS_LEVELS_MB
        .iter()
        .map(|&mb| {
            let lvl = format!("{} mb", mb);
            (
                mb,
                format!("HGT:{}", lvl),
                format!("TMP:{}", lvl),
                format!("RH:{}", lvl),
                format!("CLMR:{}", lvl),
                format!("CIMIXR:{}", lvl),
            )
        })
        .collect();

    // Parallelize row-by-row over grid_size using rayon (~8x faster grid assembly!)
    let row_results: Vec<GridRowBuffers> = (0..grid_size)
        .into_par_iter()
        .map(|row| {
            let mut r_bl = vec![0u8; grid_size * 4];
            let mut r_sfc = vec![0u8; grid_size * 4];
            let mut r_cf = vec![0u8; FREE_TROPO_LAYERS * grid_size];
            let mut r_tau = vec![0u8; FREE_TROPO_LAYERS * grid_size];

            let frac_y = (row as f64 + 0.5) / grid_size as f64;
            let north_m = -half + frac_y * span_m;
            let lat = origin_lat + north_m / METERS_PER_DEG_LAT;
            // Compute meters/deg longitude per row (eliminates ~23 km E-W distortion on 760 km far grid!)
            let m_per_lon = meters_per_deg_lon(lat).max(100.0);

            for col in 0..grid_size {
                let frac_x = (col as f64 + 0.5) / grid_size as f64;
                let east_m = -half + frac_x * span_m;
                let lon = origin_lon + east_m / m_per_lon;
                let (fi, fj) = hrrr_latlon_to_ij(lat, lon);

                let sfc_h = sample_map(sfc_fields, "HGT:surface", fi, fj, 0.0).clamp(0.0, 4500.0);
                let aod = sample_map(sfc_fields, "AOTK:entire atmosphere", fi, fj, 0.08).clamp(0.02, 2.0);
                let tcdc_bl = (sample_map(sfc_fields, "TCDC:boundary layer cloud layer", fi, fj, 0.0) / 100.0).clamp(0.0, 1.0);
                let lcdc = (sample_map(sfc_fields, "LCDC:low cloud layer", fi, fj, 0.0) / 100.0).clamp(0.0, 1.0);
                let mcdc = (sample_map(sfc_fields, "MCDC:middle cloud layer", fi, fj, 0.0) / 100.0).clamp(0.0, 1.0);
                let hcdc = (sample_map(sfc_fields, "HCDC:high cloud layer", fi, fj, 0.0) / 100.0).clamp(0.0, 1.0);
                let tcolw = sample_map(sfc_fields, "TCOLW:entire atmosphere", fi, fj, 0.0).clamp(0.0, 3.0);
                let tcoli = sample_map(sfc_fields, "TCOLI:entire atmosphere", fi, fj, 0.0).clamp(0.0, 2.0);
                let hpbl = sample_map(sfc_fields, "HPBL:surface", fi, fj, 900.0).clamp(120.0, 3200.0);
                let cbase = sample_map(sfc_fields, "HGT:cloud base", fi, fj, sfc_h + 250.0);
                let ctop = sample_map(sfc_fields, "HGT:cloud top", fi, fj, sfc_h + hpbl);
                let tmp2 = sample_map(sfc_fields, "TMP:2 m above ground", fi, fj, 285.0);
                let dpt2 = sample_map(sfc_fields, "DPT:2 m above ground", fi, fj, 280.0);

                let raw_bl_cf = tcdc_bl.max(lcdc * if sfc_h < 900.0 { 0.85 } else { 0.55 });
                let raw_bl_tau = (raw_bl_cf * (4.5 + tcolw * 14.0)).clamp(0.0, 30.0);
                let lcl_est = sfc_h + 125.0 * (tmp2 - dpt2).max(0.5);
                let true_bl_base = if cbase.is_finite() && cbase > sfc_h + 20.0 && cbase < sfc_h + 3500.0 {
                    cbase
                } else {
                    lcl_est
                };
                let true_bl_top = if ctop.is_finite() && ctop > true_bl_base + 120.0 && ctop < sfc_h + 4500.0 {
                    ctop
                } else {
                    (true_bl_base + 340.0 + raw_bl_cf * 420.0)
                        .min(sfc_h + hpbl.min(1800.0))
                        .max(true_bl_base + 140.0)
                };

                // `bl_rgba` encodes ASL altitudes up to 3000/3500 m (coastal/valley inversions).
                // On high alpine terrain (`true_bl_base >= 2600 m` or `sfc_h >= 2400 m`), route BL
                // cloud into the free-troposphere altitude slabs instead of clamping it underground!
                let alpine_bl_routed = sfc_h >= 2400.0 || true_bl_base >= 2600.0;
                let (bl_cf, bl_base, bl_top, bl_tau) = if alpine_bl_routed {
                    (0.0, sfc_h.min(2950.0), sfc_h.min(3480.0), 0.0)
                } else {
                    let b = true_bl_base.clamp(35.0, 2950.0);
                    let t = true_bl_top.clamp(b + 120.0, 3480.0);
                    (raw_bl_cf, b, t, raw_bl_tau)
                };

                // Only use heuristic coastal inversion fallback when wrfprs sounding is absent!
                let mut inv_k: f64 = if !has_prs && sfc_h < 900.0 && raw_bl_cf > 0.25 && (tmp2 - dpt2) < 4.0 {
                    4.2
                } else {
                    0.0
                };
                let mut slab_cf = [0.0_f64; FREE_TROPO_LAYERS];
                let mut slab_tau = [0.0_f64; FREE_TROPO_LAYERS];
                let mut slab_hit = [false; FREE_TROPO_LAYERS];

                if has_prs {
                    let mut max_warm_aloft = tmp2;
                    for (mb, kh, kt, krh, kclmr, kci) in &prs_keys {
                        let h_m = sample_map(prs_fields, kh, fi, fj, f64::NAN);
                        // Mask subterranean pressure levels (h_m < sfc_h + 40m)
                        if !h_m.is_finite() || h_m < sfc_h + 40.0 {
                            continue;
                        }
                        let t_k = sample_map(prs_fields, kt, fi, fj, tmp2 - 0.0065 * (h_m - sfc_h).max(0.0));
                        if h_m < sfc_h + 1500.0 && t_k > max_warm_aloft {
                            max_warm_aloft = t_k;
                        }
                        let rh = sample_map(prs_fields, krh, fi, fj, 0.0).clamp(0.0, 100.0);
                        let clmr = sample_map(prs_fields, kclmr, fi, fj, 0.0).max(0.0);
                        let cimixr = sample_map(prs_fields, kci, fi, fj, 0.0).max(0.0);

                        let rh_crit = if *mb >= 700 { 0.80 } else if *mb >= 500 { 0.74 } else { 0.66 };
                        let cf_rh = sundqvist_rh_cf(rh, rh_crit);
                        let cf_hydro = ((clmr * 6500.0) + (cimixr * 16000.0)).clamp(0.0, 1.0);
                        let cf_lvl = cf_rh.max(cf_hydro);
                        let rho_ratio = (*mb as f64 / 1000.0).clamp(0.22, 1.0);

                        for l in 0..FREE_TROPO_LAYERS {
                            let z0 = FREE_TROPO_LAYER_EDGES_M[l];
                            let z1 = FREE_TROPO_LAYER_EDGES_M[l + 1];
                            if h_m >= z0 - 300.0 && h_m <= z1 + 300.0 {
                                let dz_km = ((z1 - z0) / 1000.0).max(0.5);
                                let tau_lvl = ((clmr * 28_000.0 + cimixr * 11_000.0) * rho_ratio * dz_km
                                    + cf_rh * if *mb >= 600 { 2.0 } else { 0.85 })
                                    .clamp(0.0, 24.0);
                                slab_cf[l] = slab_cf[l].max(cf_lvl);
                                slab_tau[l] = slab_tau[l].max(tau_lvl);
                                slab_hit[l] = true;
                            }
                        }
                    }
                    inv_k = (max_warm_aloft - tmp2).clamp(0.0, 14.0);

                    for l in 1..(FREE_TROPO_LAYERS - 1) {
                        if !slab_hit[l] && slab_hit[l - 1] && slab_hit[l + 1] {
                            slab_cf[l] = 0.5 * (slab_cf[l - 1] + slab_cf[l + 1]);
                            slab_tau[l] = 0.5 * (slab_tau[l - 1] + slab_tau[l + 1]);
                            slab_hit[l] = true;
                        }
                    }
                }

                for l in 0..FREE_TROPO_LAYERS {
                    let z0 = FREE_TROPO_LAYER_EDGES_M[l];
                    let z1 = FREE_TROPO_LAYER_EDGES_M[l + 1];
                    let z_mid = 0.5 * (z0 + z1);
                    let (mut col_cf, mut col_tau) = if z_mid < 2600.0 {
                        (lcdc, lcdc * (3.2 + tcolw * 8.0))
                    } else if z_mid < 6000.0 {
                        (mcdc, mcdc * (2.6 + (tcolw * 5.0 + tcoli * 3.0)))
                    } else {
                        (hcdc, hcdc * (0.9 + tcoli * 4.5))
                    };
                    // Inject alpine boundary-layer clouds into overlapping free-tropospheric slabs
                    if alpine_bl_routed && raw_bl_cf > 0.02 && true_bl_top > z0 && true_bl_base < z1 {
                        col_cf = col_cf.max(raw_bl_cf);
                        col_tau = col_tau.max(raw_bl_tau * 0.75);
                    }
                    let final_cf = if has_prs && slab_hit[l] {
                        (0.72 * slab_cf[l] + 0.28 * col_cf).max(slab_cf[l] * 0.90)
                    } else {
                        col_cf
                    };
                    let final_tau = if has_prs && slab_hit[l] {
                        slab_tau[l].max(col_tau * 0.45)
                    } else {
                        col_tau
                    };
                    r_cf[l * grid_size + col] = quant_u8(final_cf, 1.0);
                    r_tau[l * grid_size + col] = ((final_tau.clamp(0.0, 25.0) / 25.0).sqrt() * 255.0).round() as u8;
                }

                let o4 = col * 4;
                r_bl[o4] = quant_u8(bl_cf, 1.0);
                r_bl[o4 + 1] = quant_u8(bl_base, 3000.0);
                r_bl[o4 + 2] = quant_u8(bl_top, 3500.0);
                r_bl[o4 + 3] = quant_u8(bl_tau, 30.0);

                r_sfc[o4] = quant_u8(sfc_h, 4500.0);
                r_sfc[o4 + 1] = quant_u8(aod, 2.0);
                r_sfc[o4 + 2] = quant_u8(inv_k, 15.0);
                r_sfc[o4 + 3] = quant_u8(if has_prs { 0.95 } else { 0.88 }, 1.0);
            }
            (r_bl, r_sfc, r_cf, r_tau)
        })
        .collect();

    for (row, (r_bl, r_sfc, r_cf, r_tau)) in row_results.into_iter().enumerate() {
        let row_off4 = row * grid_size * 4;
        bl_rgba[row_off4..row_off4 + grid_size * 4].copy_from_slice(&r_bl);
        sfc_rgba[row_off4..row_off4 + grid_size * 4].copy_from_slice(&r_sfc);
        for l in 0..FREE_TROPO_LAYERS {
            let dst = l * n_cells + row * grid_size;
            let src = l * grid_size;
            layers_cf[dst..dst + grid_size].copy_from_slice(&r_cf[src..src + grid_size]);
            layers_tau[dst..dst + grid_size].copy_from_slice(&r_tau[src..src + grid_size]);
        }
    }

    HybridGrid2D {
        grid_size,
        span_m,
        origin_lat,
        origin_lon,
        bl_rgba_b64: encode_base64(&bl_rgba),
        sfc_rgba_b64: encode_base64(&sfc_rgba),
        layers_cf_b64: encode_base64(&layers_cf),
        layers_tau_b64: encode_base64(&layers_tau),
    }
}

/// Fetches coalesced byte ranges via `grib2_common::fetch_grib2_ranges_parallel` (strict HTTP 206,
/// shared-offset sub-messages, and prefix matching for HRRR `"entire atmosphere (considered as a single layer)"`).
fn fetch_byte_ranges_parallel(
    grib_url: &str,
    entries: &[crate::grib2_common::IdxEntry],
    wanted: &[(String, String)],
) -> HashMap<String, (usize, usize, Vec<f32>)> {
    let mut specs = Vec::new();
    for (w_var, w_lvl) in wanted {
        let key = format!("{}:{}", w_var, w_lvl);
        let w_lvl_lo = w_lvl.to_ascii_lowercase();
        let found = entries
            .iter()
            .find(|e| e.var == *w_var && e.level.eq_ignore_ascii_case(w_lvl))
            .or_else(|| {
                entries.iter().find(|e| {
                    e.var == *w_var && e.level.to_ascii_lowercase().starts_with(&w_lvl_lo)
                })
            });
        if let Some(e) = found {
            specs.push(crate::grib2_common::ByteRangeSpec {
                key,
                start: e.start,
                end: e.end,
                sub_index: e.sub_index,
            });
        }
    }
    crate::grib2_common::fetch_grib2_ranges_parallel(grib_url, &specs)
        .into_iter()
        .map(|(k, f)| (k, (f.nx, f.ny, f.values)))
        .collect()
}

/// Fetches one NOAA HRRR 3 km `wrfsfc` + `wrfprs` hour from S3 targeting `valid_utc` (`+1h..+48h`).
pub fn fetch_hrrr_s3_corridor(
    lat: f64,
    lon: f64,
    valid_utc: DateTime<Utc>,
    cache_dir: &Path,
) -> Result<HrrrCorridorResult> {
    if !is_in_hrrr_conus(lat, lon) {
        return Err(anyhow!("Location outside CONUS HRRR 3 km domain"));
    }

    // Check cache BEFORE making any S3 `.idx` network probes!
    let valid_cache_key = format!(
        "hrrr_rust_v3_{}_{:.2}_{:.2}",
        valid_utc.format("%Y%m%d%H"),
        lat,
        lon
    );
    if let Some(cached) = cache::get_json::<HrrrCorridorResult>(cache_dir, &valid_cache_key, 2700) {
        return Ok(cached);
    }

    let now_utc = Utc::now();
    // Avoid f00 spin-up zeros for precip/snow rates when valid_utc <= now_utc
    let ref_utc = if valid_utc < now_utc {
        valid_utc - ChronoDuration::hours(1)
    } else {
        now_utc - ChronoDuration::minutes(75)
    };
    let agent = cache::http_client();

    type HrrrCycleSelection = (DateTime<Utc>, i64, String, String, Option<String>, String);
    let mut chosen: Option<HrrrCycleSelection> = None;
    for back_h in 0..=8 {
        let cand_run = (ref_utc - ChronoDuration::hours(back_h))
            .with_minute(0)
            .unwrap()
            .with_second(0)
            .unwrap()
            .with_nanosecond(0)
            .unwrap();
        let lead_h = ((valid_utc - cand_run).num_minutes() as f64 / 60.0).round() as i64;
        let max_lead = if cand_run.hour().is_multiple_of(6) { 48 } else { 18 };
        if !(1..=max_lead).contains(&lead_h) {
            continue;
        }
        let ymd = cand_run.format("%Y%m%d").to_string();
        let hh = format!("{:02}", cand_run.hour());
        let ff = format!("{:02}", lead_h);
        let sfc_idx_url = format!("{}/hrrr.{}/conus/hrrr.t{}z.wrfsfcf{}.grib2.idx", HRRR_S3_BASE, ymd, hh, ff);
        let sfc_grib_url = format!("{}/hrrr.{}/conus/hrrr.t{}z.wrfsfcf{}.grib2", HRRR_S3_BASE, ymd, hh, ff);
        let prs_idx_url = format!("{}/hrrr.{}/conus/hrrr.t{}z.wrfprsf{}.grib2.idx", HRRR_S3_BASE, ymd, hh, ff);
        let prs_grib_url = format!("{}/hrrr.{}/conus/hrrr.t{}z.wrfprsf{}.grib2", HRRR_S3_BASE, ymd, hh, ff);

        if let Ok(resp) = agent.get(&sfc_idx_url).call() {
            if let Ok(bytes) = cache::read_bounded(resp.into_reader(), 1024 * 1024) {
                if let Ok(sfc_idx) = String::from_utf8(bytes) {
                    if sfc_idx.len() > 200 {
                        let prs_idx = agent
                            .get(&prs_idx_url)
                            .call()
                            .ok()
                            .and_then(|r| cache::read_bounded(r.into_reader(), 2 * 1024 * 1024).ok())
                            .and_then(|b| String::from_utf8(b).ok())
                            .filter(|t| t.len() > 200);
                        chosen = Some((cand_run, lead_h, sfc_idx, sfc_grib_url, prs_idx, prs_grib_url));
                        break;
                    }
                }
            }
        }
    }

    let (run_utc, lead_h, sfc_idx_text, sfc_grib_url, prs_idx_opt, prs_grib_url) =
        chosen.ok_or_else(|| anyhow!("No HRRR S3 cycle available for {}", valid_utc))?;
    let cycle_tag = format!(
        "HRRR {} {:02}Z f{:02}",
        run_utc.format("%Y-%m-%d"),
        run_utc.hour(),
        lead_h
    );

    let sfc_entries = crate::grib2_common::parse_noaa_idx(&sfc_idx_text);
    let wanted_sfc: Vec<(String, String)> = [
        ("HGT", "surface"),
        ("TMP", "2 m above ground"),
        ("DPT", "2 m above ground"),
        ("RH", "2 m above ground"),
        ("UGRD", "10 m above ground"),
        ("VGRD", "10 m above ground"),
        ("GUST", "surface"),
        ("PRATE", "surface"),
        ("CSNOW", "surface"),
        ("CRAIN", "surface"),
        ("SNOD", "surface"),
        ("HPBL", "surface"),
        ("AOTK", "entire atmosphere"),
        ("TCOLW", "entire atmosphere"),
        ("TCOLI", "entire atmosphere"),
        ("TCDC", "boundary layer cloud layer"),
        ("LCDC", "low cloud layer"),
        ("MCDC", "middle cloud layer"),
        ("HCDC", "high cloud layer"),
        ("HGT", "cloud base"),
        ("HGT", "cloud top"),
    ]
    .iter()
    .map(|(v, l)| ((*v).to_string(), (*l).to_string()))
    .collect();

    let mut wanted_prs: Vec<(String, String)> = Vec::new();
    for &mb in PRS_LEVELS_MB {
        let lvl = format!("{} mb", mb);
        wanted_prs.push(("HGT".into(), lvl.clone()));
        wanted_prs.push(("TMP".into(), lvl.clone()));
        wanted_prs.push(("RH".into(), lvl.clone()));
        if mb >= 400 {
            wanted_prs.push(("CLMR".into(), lvl.clone()));
        }
        if mb <= 850 {
            wanted_prs.push(("CIMIXR".into(), lvl));
        }
    }

    // Fetch `wrfsfc` and `wrfprs` concurrently without starving Rayon CPU workers!
    let (sfc_fields, prs_fields) = std::thread::scope(|s| {
        let h_sfc = s.spawn(|| fetch_byte_ranges_parallel(&sfc_grib_url, &sfc_entries, &wanted_sfc));
        let h_prs = s.spawn(|| {
            if let Some(ref prs_txt) = prs_idx_opt {
                let prs_entries = crate::grib2_common::parse_noaa_idx(prs_txt);
                fetch_byte_ranges_parallel(&prs_grib_url, &prs_entries, &wanted_prs)
            } else {
                HashMap::new()
            }
        });
        (
            h_sfc.join().unwrap_or_default(),
            h_prs.join().unwrap_or_default(),
        )
    });

    if sfc_fields.is_empty() {
        return Err(anyhow!("Failed to decode HRRR wrfsfc GRIB2 byte ranges"));
    }

    let (fi, fj) = hrrr_latlon_to_ij(lat, lon);
    let sample_origin = |k: &str, def: f64| -> f64 {
        sfc_fields
            .get(k)
            .map(|(nx, ny, g)| sample_grid_bilinear(g, *nx, *ny, fi, fj, def))
            .unwrap_or(def)
    };

    let tmp_k = sample_origin("TMP:2 m above ground", 283.15);
    let dpt_k = sample_origin("DPT:2 m above ground", 278.15);
    let rh = sample_origin("RH:2 m above ground", 55.0).clamp(0.0, 100.0);
    let u_grid = sample_origin("UGRD:10 m above ground", 0.0);
    let v_grid = sample_origin("VGRD:10 m above ground", 0.0);
    let (wind_u_east_ms, wind_v_north_ms) = rotate_hrrr_uv_to_earth(u_grid, v_grid, lon);
    let gust_ms = sample_origin("GUST:surface", 4.0).max(0.0);
    let prate_mm_hr = (sample_origin("PRATE:surface", 0.0).max(0.0) * 3600.0).clamp(0.0, 120.0);
    let csnow = sample_origin("CSNOW:surface", 0.0) >= 0.5;
    let crain = sample_origin("CRAIN:surface", 0.0) >= 0.5;
    let snow_depth_m = sample_origin("SNOD:surface", 0.0).clamp(0.0, 12.0);

    let sfc_elev_m = sample_origin("HGT:surface", 0.0).clamp(-200.0, 6000.0);
    let raw_cbase_asl = sample_origin("HGT:cloud base", f64::NAN);
    let raw_ctop_asl = sample_origin("HGT:cloud top", f64::NAN);
    // HRRR `HGT:cloud base` is meters ASL with negative/unphysical sentinels when sky is clear.
    let valid_cbase_asl = if raw_cbase_asl.is_finite()
        && raw_cbase_asl > sfc_elev_m + 15.0
        && raw_cbase_asl < 15_000.0
    {
        raw_cbase_asl
    } else {
        -1.0
    };
    let valid_ctop_asl = if raw_ctop_asl.is_finite()
        && raw_ctop_asl > sfc_elev_m + 40.0
        && raw_ctop_asl < 18_000.0
    {
        raw_ctop_asl
    } else {
        -1.0
    };

    let origin_surface = HrrrSurfaceSample {
        temp_c: tmp_k - 273.15,
        dewpoint_c: dpt_k - 273.15,
        rh_pct: rh,
        wind_u_east_ms,
        wind_v_north_ms,
        wind_gust_kmh: gust_ms * 3.6,
        precip_rate_mm_hr: prate_mm_hr,
        is_snow: csnow,
        is_rain: crain,
        snow_depth_m,
        aod_550: sample_origin("AOTK:entire atmosphere", 0.08).clamp(0.02, 2.0),
        bl_cloud_pct: sample_origin("TCDC:boundary layer cloud layer", 0.0).clamp(0.0, 100.0),
        low_cloud_pct: sample_origin("LCDC:low cloud layer", 0.0).clamp(0.0, 100.0),
        mid_cloud_pct: sample_origin("MCDC:middle cloud layer", 0.0).clamp(0.0, 100.0),
        high_cloud_pct: sample_origin("HCDC:high cloud layer", 0.0).clamp(0.0, 100.0),
        cloud_base_m: if valid_cbase_asl > 0.0 {
            (valid_cbase_asl - sfc_elev_m).max(15.0)
        } else {
            -1.0
        },
        cloud_top_m: if valid_ctop_asl > 0.0 {
            (valid_ctop_asl - sfc_elev_m).max(50.0)
        } else {
            -1.0
        },
        pbl_agl_m: sample_origin("HPBL:surface", 950.0),
        has_wrfprs_sounding: !prs_fields.is_empty(),
    };

    let (near, far) = rayon::join(
        || build_hybrid_grid_2d(&sfc_fields, &prs_fields, lat, lon, 64, 120_000.0),
        || build_hybrid_grid_2d(&sfc_fields, &prs_fields, lat, lon, 128, 760_000.0),
    );

    let result = HrrrCorridorResult {
        cycle_tag,
        valid_utc: valid_utc.to_rfc3339(),
        origin_surface,
        nested_grid: NestedAtmosphericGrid {
            near: Some(near),
            far: Some(far),
        },
    };
    cache::put_json(cache_dir, &valid_cache_key, &result);
    Ok(result)
}

impl HrrrCorridorResult {
    /// Converts this 3 km HRRR result into a standardized `ModelCorridorMember` for BMA consensus,
    /// sampling the decoded 760 km `NestedAtmosphericGrid` along `sun_az_deg` (`35..220 km`) so
    /// HRRR's true 3 km horizon cloud corridor and thermal inversion feed into ensemble consensus!
    pub fn to_corridor_member_for_azimuth(
        &self,
        lead_hours: f32,
        sun_az_deg: f64,
    ) -> crate::providers::ModelCorridorMember {
        let s = &self.origin_surface;
        let low = s.low_cloud_pct.max(s.bl_cloud_pct) as f32;
        let mid = s.mid_cloud_pct as f32;
        let high = s.high_cloud_pct as f32;
        let wind_ms = (s.wind_u_east_ms.hypot(s.wind_v_north_ms)) as f32;

        let mut gate_low = low;
        let mut gate_mid = mid;
        let mut gate_high = high;
        let mut inv_strength_k: Option<f32> = None;
        let mut inv_top_asl_m: Option<f32> = None;

        // Decode `nested_grid.far` (760 km span) / `near` (120 km span) to sample solar corridor
        let sample_hybrid = |grid: &HybridGrid2D, east_m: f64, north_m: f64| -> Option<(f32, f32, f32, f32, f32)> {
            let n = grid.grid_size;
            if n == 0 || grid.span_m <= 0.0 {
                return None;
            }
            let fx = (east_m + grid.span_m * 0.5) / grid.span_m * (n as f64) - 0.5;
            let fy = (north_m + grid.span_m * 0.5) / grid.span_m * (n as f64) - 0.5;
            if fx < 0.0 || fy < 0.0 || fx > (n - 1) as f64 || fy > (n - 1) as f64 {
                return None;
            }
            let bl = pp_raycast::decode_base64_bytes(&grid.bl_rgba_b64);
            let sfc = pp_raycast::decode_base64_bytes(&grid.sfc_rgba_b64);
            let cf = pp_raycast::decode_base64_bytes(&grid.layers_cf_b64);
            let n2 = n * n;
            if bl.len() != n2 * 4 || sfc.len() != n2 * 4 || cf.len() != FREE_TROPO_LAYERS * n2 {
                return None;
            }
            let col = fx.round().clamp(0.0, (n - 1) as f64) as usize;
            let row = fy.round().clamp(0.0, (n - 1) as f64) as usize;
            let p = row * n + col;
            let bl_cf = (bl[p * 4] as f32 / 255.0) * 100.0;
            let bl_top_m = (bl[p * 4 + 2] as f32 / 255.0) * 3500.0;
            let inv_k = (sfc[p * 4 + 2] as f32 / 255.0) * 15.0;

            let mut lo = bl_cf;
            let mut mi = 0.0_f32;
            let mut hi = 0.0_f32;
            for l in 0..FREE_TROPO_LAYERS {
                let z_mid = 0.5 * (FREE_TROPO_LAYER_EDGES_M[l] + FREE_TROPO_LAYER_EDGES_M[l + 1]);
                let v = (cf[l * n2 + p] as f32 / 255.0) * 100.0;
                if z_mid < 2600.0 {
                    lo = lo.max(v);
                } else if z_mid < 6000.0 {
                    mi = mi.max(v);
                } else {
                    hi = hi.max(v);
                }
            }
            Some((lo, mi, hi, inv_k, bl_top_m))
        };

        if let Some(ref near_g) = self.nested_grid.near {
            if let Some((_, _, _, inv_k, bl_top_m)) = sample_hybrid(near_g, 0.0, 0.0) {
                if inv_k > 0.3 {
                    inv_strength_k = Some(inv_k);
                    inv_top_asl_m = Some(bl_top_m.max(300.0));
                }
            }
        }
        if let Some(ref far_g) = self.nested_grid.far {
            let az_rad = sun_az_deg.to_radians();
            let (mut s_lo, mut s_mi, mut s_hi, mut cnt) = (0.0_f32, 0.0_f32, 0.0_f32, 0usize);
            for d_km in [35.0_f64, 75.0, 125.0, 175.0, 220.0] {
                let east_m = d_km * 1000.0 * az_rad.sin();
                let north_m = d_km * 1000.0 * az_rad.cos();
                if let Some((lo, mi, hi, _, _)) = sample_hybrid(far_g, east_m, north_m) {
                    s_lo += lo;
                    s_mi += mi;
                    s_hi += hi;
                    cnt += 1;
                }
            }
            if cnt > 0 {
                let n = cnt as f32;
                gate_low = (s_lo / n).clamp(0.0, 100.0);
                gate_mid = (s_mi / n).clamp(0.0, 100.0);
                gate_high = (s_hi / n).clamp(0.0, 100.0);
            }
        }

        let ceiling_agl_m = if s.cloud_base_m > 10.0 && s.cloud_base_m < 14_000.0 {
            Some(s.cloud_base_m as f32)
        } else {
            None
        };

        crate::providers::ModelCorridorMember {
            family: crate::providers::ModelFamily::NoaaHrrr,
            model_name: format!("NOAA HRRR 3km ({})", self.cycle_tag),
            resolution_km: 3.0,
            lead_hours: lead_hours.max(0.0),
            cloud_low_pct: low.clamp(0.0, 100.0),
            cloud_mid_pct: mid.clamp(0.0, 100.0),
            cloud_high_pct: high.clamp(0.0, 100.0),
            cloud_total_pct: low.max(mid).max(high).clamp(0.0, 100.0),
            gate_low_pct: gate_low,
            gate_mid_pct: gate_mid,
            gate_high_pct: gate_high,
            precip_mm_hr: s.precip_rate_mm_hr.max(0.0) as f32,
            precip_prob_pct: None,
            snow_cm_hr: if s.is_snow {
                s.precip_rate_mm_hr as f32
            } else {
                0.0
            },
            temp_c: Some(s.temp_c as f32),
            dewpoint_c: Some(s.dewpoint_c as f32),
            wind_kmh: Some(wind_ms * 3.6),
            visibility_m: None,
            ceiling_agl_m,
            inversion_top_asl_m: inv_top_asl_m,
            inversion_strength_k: inv_strength_k,
            aod_550: Some(s.aod_550 as f32),
            dust_ugm3: None,
            ozone_du: None,
            internal_cloud_spread_pct: None,
        }
    }

    /// Back-compatible helper converting this 3 km HRRR result into a `ModelCorridorMember`.
    pub fn to_corridor_member(&self, lead_hours: f32) -> crate::providers::ModelCorridorMember {
        self.to_corridor_member_for_azimuth(lead_hours, 270.0)
    }
}

/// Fetches the full **3-hour HRRR bracket (`t-1h, t, t+1h`)** concurrently via `rayon`
/// so golden-hour scrubbing smoothly spans twilight without network stalls.
pub fn fetch_hrrr_s3_bracket(
    lat: f64,
    lon: f64,
    center_utc: DateTime<Utc>,
    cache_dir: &Path,
) -> Result<HrrrBracketResult> {
    let t_prev = center_utc - ChronoDuration::hours(1);
    let t_next = center_utc + ChronoDuration::hours(1);

    let (center_res, (prev_res, next_res)) = rayon::join(
        || fetch_hrrr_s3_corridor(lat, lon, center_utc, cache_dir),
        || {
            rayon::join(
                || fetch_hrrr_s3_corridor(lat, lon, t_prev, cache_dir).ok(),
                || fetch_hrrr_s3_corridor(lat, lon, t_next, cache_dir).ok(),
            )
        },
    );

    let center = center_res?;
    let mut hours = Vec::new();
    if let Some(ref p) = prev_res {
        hours.push(p.valid_utc.clone());
    }
    hours.push(center.valid_utc.clone());
    if let Some(ref n) = next_res {
        hours.push(n.valid_utc.clone());
    }

    Ok(HrrrBracketResult {
        bracket_hours_utc: hours,
        center,
        prev: prev_res,
        next: next_res,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hrrr_lcc_projection_yosemite() {
        assert!(is_in_hrrr_conus(37.7459, -119.5332));
        let (fi, fj) = hrrr_latlon_to_ij(37.7459, -119.5332);
        assert!(fi > 200.0 && fi < 600.0, "unexpected fi={}", fi);
        assert!(fj > 400.0 && fj < 800.0, "unexpected fj={}", fj);
        assert!(!is_in_hrrr_conus(46.0, 7.6));
    }

    #[test]
    fn test_base64_roundtrip_with_corridor() {
        let data: Vec<u8> = (0..64u8).collect();
        let b64 = encode_base64(&data);
        let decoded = pp_raycast::decode_base64_bytes(&b64);
        assert_eq!(data, decoded);
    }

    #[test]
    fn test_sundqvist_and_wind_rotation() {
        assert_eq!(sundqvist_rh_cf(60.0, 0.75), 0.0);
        assert!((sundqvist_rh_cf(100.0, 0.75) - 1.0).abs() < 1e-6);
        let (ue, vn) = rotate_hrrr_uv_to_earth(10.0, 0.0, -97.5);
        assert!((ue - 10.0).abs() < 1e-5 && vn.abs() < 1e-5);
        let (ue2, vn2) = rotate_hrrr_uv_to_earth(10.0, 0.0, -120.0);
        assert!(((ue2 * ue2 + vn2 * vn2).sqrt() - 10.0).abs() < 1e-5);
    }

    #[test]
    fn test_decode_synthetic_grib2_drt0() {
        // Build minimal valid GRIB2 DRT=5.0 message (2x2 grid, 8-bit values [0, 10, 20, 30], ref=100.0)
        let mut msg = Vec::new();
        msg.extend_from_slice(b"GRIB");
        msg.extend_from_slice(&[0u8; 12]); // rest of Sec 0
        // Sec 3 (len=38, sec=3, body[25..33] = nx=2, ny=2)
        let mut sec3 = vec![0u8; 38];
        sec3[0..4].copy_from_slice(&38u32.to_be_bytes());
        sec3[4] = 3;
        sec3[30..34].copy_from_slice(&2u32.to_be_bytes());
        sec3[34..38].copy_from_slice(&2u32.to_be_bytes());
        msg.extend_from_slice(&sec3);
        // Sec 5 (len=21, sec=5, npts=4, drt=0, ref=100.0, bscale=0, dscale=0, nbits=8)
        let mut sec5 = vec![0u8; 21];
        sec5[0..4].copy_from_slice(&21u32.to_be_bytes());
        sec5[4] = 5;
        sec5[5..9].copy_from_slice(&4u32.to_be_bytes());
        sec5[9..11].copy_from_slice(&0u16.to_be_bytes());
        sec5[11..15].copy_from_slice(&100.0f32.to_be_bytes());
        sec5[19] = 8;
        msg.extend_from_slice(&sec5);
        // Sec 7 (len=9, sec=7, data=[0, 10, 20, 30])
        let mut sec7 = vec![0u8; 9];
        sec7[0..4].copy_from_slice(&9u32.to_be_bytes());
        sec7[4] = 7;
        sec7[5..9].copy_from_slice(&[0, 10, 20, 30]);
        msg.extend_from_slice(&sec7);
        msg.extend_from_slice(b"7777");

        let (nx, ny, vals) = decode_grib2_message(&msg).expect("DRT 5.0 decode");
        assert_eq!((nx, ny), (2, 2));
        assert_eq!(vals, vec![100.0, 110.0, 120.0, 130.0]);
    }

    #[test]
    fn test_build_hybrid_grid_high_alpine_no_panic() {
        // High-altitude Sierra/Teton peak (sfc_h = 3950 m > 2800 m) must never panic in bl_base/bl_top clamp
        let mut sfc = HashMap::new();
        sfc.insert("HGT:surface".to_string(), (2, 2, vec![3950.0f32; 4]));
        sfc.insert("TMP:2 m above ground".to_string(), (2, 2, vec![270.0f32; 4]));
        sfc.insert("DPT:2 m above ground".to_string(), (2, 2, vec![265.0f32; 4]));
        sfc.insert("LCDC:low cloud layer".to_string(), (2, 2, vec![40.0f32; 4]));
        let prs = HashMap::new();
        let grid = build_hybrid_grid_2d(&sfc, &prs, 43.7412, -110.8024, 8, 60_000.0);
        assert_eq!(grid.grid_size, 8);
        assert!(!grid.bl_rgba_b64.is_empty());
        assert!(!grid.layers_cf_b64.is_empty());
    }
}
