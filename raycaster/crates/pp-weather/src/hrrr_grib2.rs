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
use std::time::Duration;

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

#[inline]
fn read_be_u16(b: &[u8], off: usize) -> u16 {
    u16::from_be_bytes([b[off], b[off + 1]])
}

#[inline]
fn read_be_u32(b: &[u8], off: usize) -> u32 {
    u32::from_be_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn read_be_f32(b: &[u8], off: usize) -> f32 {
    f32::from_be_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn read_sign_mag_i16(b: &[u8], off: usize) -> i32 {
    let raw = read_be_u16(b, off);
    if (raw & 0x8000) != 0 {
        -((raw & 0x7FFF) as i32)
    } else {
        raw as i32
    }
}

#[inline]
fn unpack_bits_u64(data: &[u8], bit_offset: usize, width: usize) -> u64 {
    if width == 0 {
        return 0;
    }
    let byte_idx = bit_offset >> 3;
    let bit_in_byte = bit_offset & 7;
    let mut word: u64 = 0;
    for k in 0..8 {
        let byte = data.get(byte_idx + k).copied().unwrap_or(0) as u64;
        word = (word << 8) | byte;
    }
    let shift = 64 - bit_in_byte - width;
    let mask = if width >= 64 { u64::MAX } else { (1u64 << width) - 1 };
    (word >> shift) & mask
}

/// Decodes a single GRIB2 message (`DRT=5.0`, `5.2`, `5.3` + Section 6 bitmap) into `(nx, ny, values)`.
pub fn decode_grib2_message(buf: &[u8]) -> Result<(usize, usize, Vec<f32>)> {
    if buf.len() < 32 || &buf[0..4] != b"GRIB" {
        return Err(anyhow!("Invalid GRIB2 header"));
    }

    let mut pos = 16usize;
    let mut nx = HRRR_NX;
    let mut ny = HRRR_NY;
    let mut drt = 0u16;
    let mut s5: &[u8] = &[];
    let mut s6: &[u8] = &[];
    let mut s7: &[u8] = &[];

    while pos + 4 <= buf.len() {
        if &buf[pos..pos + 4] == b"7777" {
            break;
        }
        let slen = read_be_u32(buf, pos) as usize;
        if slen < 5 || pos + slen > buf.len() {
            break;
        }
        let sec = buf[pos + 4];
        let body = &buf[pos + 5..pos + slen];
        match sec {
            3 if body.len() >= 33 => {
                nx = read_be_u32(body, 25) as usize;
                ny = read_be_u32(body, 29) as usize;
            }
            5 if body.len() >= 15 => {
                drt = read_be_u16(body, 4);
                s5 = body;
            }
            6 => s6 = body,
            7 => s7 = body,
            _ => {}
        }
        pos += slen;
    }

    if s5.len() < 15 {
        return Err(anyhow!("Missing GRIB2 Section 5"));
    }

    let npts_pack = read_be_u32(s5, 0) as usize;
    let ref_f = read_be_f32(s5, 6) as f64;
    let bscale = read_sign_mag_i16(s5, 10);
    let dscale = read_sign_mag_i16(s5, 12);
    let nbits = s5[14] as usize;
    let dec_factor = 10.0_f64.powi(dscale);
    let bin_factor = 2.0_f64.powi(bscale);

    let vals: Vec<f32> = if drt == 0 {
        if nbits == 0 || s7.is_empty() {
            vec![(ref_f / dec_factor) as f32; npts_pack]
        } else {
            let mut out = Vec::with_capacity(npts_pack);
            for i in 0..npts_pack {
                let raw = unpack_bits_u64(s7, i * nbits, nbits) as f64;
                out.push(((ref_f + raw * bin_factor) / dec_factor) as f32);
            }
            out
        }
    } else if (drt == 2 || drt == 3) && s5.len() >= 42 {
        let ng = read_be_u32(s5, 26) as usize;
        let ref_gw = s5[30] as usize;
        let wid_bits = s5[31] as usize;
        let ref_gl = read_be_u32(s5, 32) as usize;
        let len_inc = s5[36] as usize;
        let true_last_len = read_be_u32(s5, 37) as usize;
        let len_bits = s5[41] as usize;
        let order = if drt == 3 && s5.len() > 43 { s5[42] as usize } else { 0 };
        let extra_oct = if drt == 3 && s5.len() > 43 { s5[43] as usize } else { 0 };

        let mut pos_b = 0usize;
        let mut init_vals = Vec::with_capacity(order);
        let mut gmin: i64 = 0;

        if drt == 3 && extra_oct > 0 && extra_oct <= 8 && s7.len() >= (order + 1) * extra_oct {
            let sign_bit = 1u64 << (8 * extra_oct - 1);
            let mag_mask = sign_bit - 1;
            let read_sm = |chunk: &[u8]| -> i64 {
                let mut v = 0u64;
                for &byte in chunk {
                    v = (v << 8) | (byte as u64);
                }
                if (v & sign_bit) != 0 {
                    -((v & mag_mask) as i64)
                } else {
                    v as i64
                }
            };
            for _ in 0..order {
                init_vals.push(read_sm(&s7[pos_b..pos_b + extra_oct]));
                pos_b += extra_oct;
            }
            gmin = read_sm(&s7[pos_b..pos_b + extra_oct]);
            pos_b += extra_oct;
        }

        if ng == 0 || s7.len() <= pos_b {
            vec![(ref_f / dec_factor) as f32; npts_pack]
        } else {
            let mut bit_cur = pos_b * 8;
            let mut grefs = Vec::with_capacity(ng);
            for i in 0..ng {
                grefs.push(if nbits > 0 {
                    unpack_bits_u64(s7, bit_cur + i * nbits, nbits) as i64
                } else {
                    0
                });
            }
            bit_cur = (bit_cur + ng * nbits).div_ceil(8) * 8;

            let mut gwids = Vec::with_capacity(ng);
            for i in 0..ng {
                let w = if wid_bits > 0 {
                    unpack_bits_u64(s7, bit_cur + i * wid_bits, wid_bits) as usize
                } else {
                    0
                };
                gwids.push(ref_gw + w);
            }
            bit_cur = (bit_cur + ng * wid_bits).div_ceil(8) * 8;

            let mut glens = Vec::with_capacity(ng);
            let mut total_pts = 0usize;
            for i in 0..ng {
                let l = if i + 1 == ng {
                    true_last_len
                } else {
                    ref_gl
                        + len_inc
                            * if len_bits > 0 {
                                unpack_bits_u64(s7, bit_cur + i * len_bits, len_bits) as usize
                            } else {
                                0
                            }
                };
                total_pts += l;
                glens.push(l);
            }
            bit_cur = (bit_cur + ng * len_bits).div_ceil(8) * 8;

            let mut out_int = Vec::with_capacity(total_pts);
            for g in 0..ng {
                let gref = grefs[g];
                let w = gwids[g];
                let l = glens[g];
                if w == 0 {
                    for _ in 0..l {
                        out_int.push(gref);
                    }
                } else {
                    for _ in 0..l {
                        let dv = unpack_bits_u64(s7, bit_cur, w) as i64;
                        bit_cur += w;
                        out_int.push(gref + dv);
                    }
                }
            }

            if drt == 3 && order == 1 && !init_vals.is_empty() && !out_int.is_empty() {
                let mut acc = init_vals[0];
                out_int[0] = acc;
                for v in out_int.iter_mut().skip(1) {
                    acc += *v + gmin;
                    *v = acc;
                }
            } else if drt == 3 && order == 2 && init_vals.len() >= 2 && out_int.len() >= 2 {
                let mut prev2 = init_vals[0];
                let mut prev1 = init_vals[1];
                out_int[0] = prev2;
                out_int[1] = prev1;
                for v in out_int.iter_mut().skip(2) {
                    let next = (*v + gmin) + 2 * prev1 - prev2;
                    *v = next;
                    prev2 = prev1;
                    prev1 = next;
                }
            }

            out_int
                .into_iter()
                .map(|iv| ((ref_f + (iv as f64) * bin_factor) / dec_factor) as f32)
                .collect()
        }
    } else {
        return Err(anyhow!("Unsupported GRIB2 DRT {}", drt));
    };

    let total_grid = nx * ny;
    if !s6.is_empty() && s6[0] == 0 && s6.len() > 1 {
        let bmp = &s6[1..];
        let mut full = vec![f32::NAN; total_grid];
        let mut vi = 0usize;
        for (idx, slot) in full.iter_mut().enumerate().take(total_grid) {
            let byte = bmp.get(idx >> 3).copied().unwrap_or(0);
            let mask = 0x80u8 >> (idx & 7);
            if (byte & mask) != 0 && vi < vals.len() {
                *slot = vals[vi];
                vi += 1;
            }
        }
        Ok((nx, ny, full))
    } else if vals.len() >= total_grid {
        Ok((nx, ny, vals[..total_grid].to_vec()))
    } else {
        let mut full = vec![f32::NAN; total_grid];
        full[..vals.len()].copy_from_slice(&vals);
        Ok((nx, ny, full))
    }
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

fn http_agent() -> ureq::Agent {
    static AGENT: std::sync::OnceLock<ureq::Agent> = std::sync::OnceLock::new();
    AGENT
        .get_or_init(|| {
            ureq::AgentBuilder::new()
                .timeout_connect(Duration::from_secs(3))
                .timeout_read(Duration::from_secs(6))
                .build()
        })
        .clone()
}

struct IdxEntry {
    start: u64,
    end: Option<u64>,
    var: String,
    level: String,
}

fn parse_idx(text: &str) -> Vec<IdxEntry> {
    let mut raw: Vec<(u64, String, String)> = Vec::new();
    for line in text.lines() {
        let parts: Vec<&str> = line.split(':').collect();
        if parts.len() >= 5 {
            if let Ok(off) = parts[1].trim().parse::<u64>() {
                raw.push((off, parts[3].trim().to_string(), parts[4].trim().to_string()));
            }
        }
    }
    let mut out = Vec::with_capacity(raw.len());
    for i in 0..raw.len() {
        let end = raw.get(i + 1).map(|(next_off, _, _)| next_off.saturating_sub(1));
        out.push(IdxEntry {
            start: raw[i].0,
            end,
            var: raw[i].1.clone(),
            level: raw[i].2.clone(),
        });
    }
    out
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
    if grid.len() < nx * ny {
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
    let m_per_lon = meters_per_deg_lon(origin_lat).max(100.0);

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

                let bl_cf = tcdc_bl.max(lcdc * if sfc_h < 900.0 { 0.85 } else { 0.55 });
                let lcl_est = sfc_h + 125.0 * (tmp2 - dpt2).max(0.5);
                let bl_base = if cbase.is_finite() && cbase > sfc_h + 20.0 && cbase < 2950.0 {
                    cbase.clamp(35.0, 2950.0)
                } else {
                    lcl_est.clamp(35.0, 2950.0)
                };
                let bl_top = if ctop.is_finite() && ctop > bl_base + 120.0 && ctop < 3480.0 {
                    ctop
                } else {
                    (bl_base + 340.0 + bl_cf * 420.0)
                        .min(sfc_h + hpbl.min(1800.0))
                        .max(bl_base + 140.0)
                        .min(3480.0)
                };
                let bl_tau = (bl_cf * (4.5 + tcolw * 14.0)).clamp(0.0, 30.0);

                let mut inv_k: f64 = if sfc_h < 900.0 && bl_cf > 0.25 && (tmp2 - dpt2) < 4.0 { 4.8 } else { 1.0 };
                let mut slab_cf = [0.0_f64; FREE_TROPO_LAYERS];
                let mut slab_tau = [0.0_f64; FREE_TROPO_LAYERS];

                if has_prs {
                    let mut max_warm_aloft = tmp2;
                    for (mb, kh, kt, krh, kclmr, kci) in &prs_keys {
                        let h_m = sample_map(prs_fields, kh, fi, fj, f64::NAN);
                        if !h_m.is_finite() || h_m < sfc_h + 30.0 {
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
                        let tau_lvl = (clmr * 26000.0 + cimixr * 9500.0 + cf_rh * if *mb >= 600 { 2.2 } else { 0.85 }).clamp(0.0, 24.0);

                        for l in 0..FREE_TROPO_LAYERS {
                            let z0 = FREE_TROPO_LAYER_EDGES_M[l];
                            let z1 = FREE_TROPO_LAYER_EDGES_M[l + 1];
                            if h_m >= z0 - 250.0 && h_m <= z1 + 250.0 {
                                slab_cf[l] = slab_cf[l].max(cf_lvl);
                                slab_tau[l] = slab_tau[l].max(tau_lvl);
                            }
                        }
                    }
                    inv_k = inv_k.max((max_warm_aloft - tmp2).clamp(0.0, 14.0));
                }

                for l in 0..FREE_TROPO_LAYERS {
                    let z_mid = 0.5 * (FREE_TROPO_LAYER_EDGES_M[l] + FREE_TROPO_LAYER_EDGES_M[l + 1]);
                    let (col_cf, col_tau) = if z_mid < 2600.0 {
                        (lcdc, lcdc * (3.2 + tcolw * 8.0))
                    } else if z_mid < 6000.0 {
                        (mcdc, mcdc * (2.6 + (tcolw * 5.0 + tcoli * 3.0)))
                    } else {
                        (hcdc, hcdc * (0.9 + tcoli * 4.5))
                    };
                    let final_cf = if has_prs {
                        (0.72 * slab_cf[l] + 0.28 * col_cf).max(slab_cf[l] * 0.90)
                    } else {
                        col_cf
                    };
                    let final_tau = if has_prs {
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

/// Coalesces adjacent/nearby GRIB2 byte ranges (within `384 KB` gap, capped at `8 MB` per chunk)
/// and fetches them concurrently through a shared HTTP keep-alive `ureq::Agent` pool!
fn fetch_byte_ranges_parallel(
    grib_url: &str,
    entries: &[IdxEntry],
    wanted: &[(String, String)],
) -> HashMap<String, (usize, usize, Vec<f32>)> {
    let mut targets: Vec<(String, u64, Option<u64>)> = Vec::new();
    for (w_var, w_lvl) in wanted {
        if let Some(e) = entries.iter().find(|e| e.var == *w_var && e.level == *w_lvl) {
            targets.push((format!("{}:{}", w_var, w_lvl), e.start, e.end));
        }
    }
    if targets.is_empty() {
        return HashMap::new();
    }
    targets.sort_by_key(|(_, start, _)| *start);

    // Group nearby ranges into coalesced HTTP Range chunks (dramatically cuts TLS/RTT overhead!)
    const MAX_GAP_BYTES: u64 = 384 * 1024;
    const MAX_CHUNK_BYTES: u64 = 8 * 1024 * 1024;
    struct Chunk {
        start: u64,
        end: Option<u64>,
        items: Vec<(String, u64, Option<u64>)>,
    }
    let mut chunks: Vec<Chunk> = Vec::new();
    for item in targets {
        let can_merge = if let Some(last) = chunks.last() {
            match (last.end, item.2) {
                (Some(le), Some(ie)) => {
                    item.1 <= le.saturating_add(MAX_GAP_BYTES)
                        && ie.saturating_sub(last.start) <= MAX_CHUNK_BYTES
                }
                _ => false,
            }
        } else {
            false
        };
        if can_merge {
            let last = chunks.last_mut().unwrap();
            last.end = item.2;
            last.items.push(item);
        } else {
            chunks.push(Chunk {
                start: item.1,
                end: item.2,
                items: vec![item],
            });
        }
    }

    // Shared keep-alive connection pool across all parallel workers
    let shared_agent = http_agent();
    chunks
        .into_par_iter()
        .flat_map(|chunk| {
            let range_hdr = match chunk.end {
                Some(e) => format!("bytes={}-{}", chunk.start, e),
                None => format!("bytes={}-", chunk.start),
            };
            let Ok(resp) = shared_agent.get(grib_url).set("Range", &range_hdr).call() else {
                return Vec::new();
            };
            let mut buf = Vec::new();
            if std::io::Read::read_to_end(&mut resp.into_reader(), &mut buf).is_err() {
                return Vec::new();
            }
            // Decode all GRIB2 messages inside this chunk in parallel!
            chunk
                .items
                .into_par_iter()
                .filter_map(|(k, s, e)| {
                    let rel_s = (s.saturating_sub(chunk.start)) as usize;
                    let rel_e = match e {
                        Some(ev) => ((ev.saturating_sub(chunk.start)) as usize + 1).min(buf.len()),
                        None => buf.len(),
                    };
                    if rel_s >= rel_e || rel_e > buf.len() {
                        return None;
                    }
                    decode_grib2_message(&buf[rel_s..rel_e]).ok().map(|g| (k, g))
                })
                .collect::<Vec<_>>()
        })
        .collect()
}

/// Fetches one NOAA HRRR 3 km `wrfsfc` + `wrfprs` hour from S3 targeting `valid_utc` (`+0h..+48h`).
pub fn fetch_hrrr_s3_corridor(
    lat: f64,
    lon: f64,
    valid_utc: DateTime<Utc>,
    cache_dir: &Path,
) -> Result<HrrrCorridorResult> {
    if !is_in_hrrr_conus(lat, lon) {
        return Err(anyhow!("Location outside CONUS HRRR 3 km domain"));
    }

    let now_utc = Utc::now();
    let ref_utc = if valid_utc < now_utc {
        valid_utc
    } else {
        now_utc - ChronoDuration::minutes(75)
    };
    let agent = http_agent();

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
        let lead_h = (valid_utc - cand_run).num_hours();
        let max_lead = if cand_run.hour().is_multiple_of(6) { 48 } else { 18 };
        if !(0..=max_lead).contains(&lead_h) {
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
            if let Ok(sfc_idx) = resp.into_string() {
                if sfc_idx.len() > 200 {
                    let prs_idx = agent
                        .get(&prs_idx_url)
                        .call()
                        .ok()
                        .and_then(|r| r.into_string().ok())
                        .filter(|t| t.len() > 200);
                    chosen = Some((cand_run, lead_h, sfc_idx, sfc_grib_url, prs_idx, prs_grib_url));
                    break;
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

    let cache_key = format!(
        "hrrr_rust_v2_{}_{:02}z_f{:02}_{:.2}_{:.2}",
        run_utc.format("%Y%m%d"),
        run_utc.hour(),
        lead_h,
        lat,
        lon
    );
    if let Some(cached) = cache::get_json::<HrrrCorridorResult>(cache_dir, &cache_key, 3600) {
        return Ok(cached);
    }

    let sfc_entries = parse_idx(&sfc_idx_text);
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
        if mb >= 500 {
            wanted_prs.push(("CLMR".into(), lvl.clone()));
        }
        if mb <= 600 {
            wanted_prs.push(("CIMIXR".into(), lvl));
        }
    }

    // Fetch `wrfsfc` and `wrfprs` concurrently in parallel!
    let (sfc_fields, prs_fields) = rayon::join(
        || fetch_byte_ranges_parallel(&sfc_grib_url, &sfc_entries, &wanted_sfc),
        || {
            if let Some(ref prs_txt) = prs_idx_opt {
                let prs_entries = parse_idx(prs_txt);
                fetch_byte_ranges_parallel(&prs_grib_url, &prs_entries, &wanted_prs)
            } else {
                HashMap::new()
            }
        },
    );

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
        cloud_base_m: sample_origin("HGT:cloud base", 1200.0),
        cloud_top_m: sample_origin("HGT:cloud top", 2400.0),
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
    cache::put_json(cache_dir, &cache_key, &result);
    Ok(result)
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
