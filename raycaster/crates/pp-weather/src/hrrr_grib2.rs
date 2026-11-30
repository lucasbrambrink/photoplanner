//! Zero-dependency Pure-Rust NOAA HRRR 3 km S3 `.idx` + GRIB2 Byte-Range Sounding & Grid Client.
//!
//! Fetches targeted byte ranges directly from `https://noaa-hrrr-bdp-pds.s3.amazonaws.com/`,
//! unpacks GRIB2 DRT `5.0`, `5.2`, and `5.3` (Complex Packing + 1st/2nd-order spatial differencing)
//! + Section 6 bitmaps in compiled native Rust, and emits both:
//! 1. High-res `NestedAtmosphericGrid` (`64x64` near `+/-60 km` + `128x128` far `+/-380 km`)
//!    plugging directly in-process into `pp-raycast::corridor`.
//! 2. Native 3 km surface precip/snow/wind/smoke fields (`PRATE`, `APCP`, `CSNOW`, `CRAIN`, `GUST`, `AOTK`).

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

/// Returns `true` when `(lat, lon)` lies inside the CONUS 3 km HRRR domain.
pub fn is_in_hrrr_conus(lat: f64, lon: f64) -> bool {
    if !(21.0..=53.0).contains(&lat) || !(-135.0..=-60.0).contains(&lon) {
        return false;
    }
    let (fi, fj) = hrrr_latlon_to_ij(lat, lon);
    fi >= 4.0 && fi <= (HRRR_NX as f64 - 5.0) && fj >= 4.0 && fj <= (HRRR_NY as f64 - 5.0)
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
            bit_cur = ((bit_cur + ng * nbits + 7) / 8) * 8;

            let mut gwids = Vec::with_capacity(ng);
            for i in 0..ng {
                let w = if wid_bits > 0 {
                    unpack_bits_u64(s7, bit_cur + i * wid_bits, wid_bits) as usize
                } else {
                    0
                };
                gwids.push(ref_gw + w);
            }
            bit_cur = ((bit_cur + ng * wid_bits + 7) / 8) * 8;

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
            bit_cur = ((bit_cur + ng * len_bits + 7) / 8) * 8;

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

    // Apply Section 6 bitmap if present
    let total_grid = nx * ny;
    if !s6.is_empty() && s6[0] == 0 && s6.len() > 1 {
        let bmp = &s6[1..];
        let mut full = vec![f32::NAN; total_grid];
        let mut vi = 0usize;
        for idx in 0..total_grid {
            let byte = bmp.get(idx >> 3).copied().unwrap_or(0);
            let mask = 0x80u8 >> (idx & 7);
            if (byte & mask) != 0 && vi < vals.len() {
                full[idx] = vals[vi];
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
    pub wind_gust_kmh: f64,
    pub precip_rate_mm_hr: f64,
    pub is_snow: bool,
    pub is_rain: bool,
    pub aod_550: f64,
    pub bl_cloud_pct: f64,
    pub low_cloud_pct: f64,
    pub mid_cloud_pct: f64,
    pub high_cloud_pct: f64,
    pub cloud_base_m: f64,
    pub cloud_top_m: f64,
    pub pbl_agl_m: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HrrrCorridorResult {
    pub cycle_tag: String,
    pub valid_utc: String,
    pub origin_surface: HrrrSurfaceSample,
    pub nested_grid: NestedAtmosphericGrid,
}

fn http_agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(6))
        .timeout_read(Duration::from_secs(14))
        .build()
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
    let mut out = String::with_capacity(((bytes.len() + 2) / 3) * 4);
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

fn build_hybrid_grid_2d(
    fields: &HashMap<String, (usize, usize, Vec<f32>)>,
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

    let sample_opt = |k: &str, fi: f64, fj: f64, def: f64| -> f64 {
        fields
            .get(k)
            .map(|(nx, ny, g)| sample_grid_bilinear(g, *nx, *ny, fi, fj, def))
            .unwrap_or(def)
    };

    let m_per_lon = meters_per_deg_lon(origin_lat).max(100.0);

    for row in 0..grid_size {
        let frac_y = (row as f64 + 0.5) / grid_size as f64;
        let north_m = -half + frac_y * span_m;
        let lat = origin_lat + north_m / METERS_PER_DEG_LAT;
        for col in 0..grid_size {
            let frac_x = (col as f64 + 0.5) / grid_size as f64;
            let east_m = -half + frac_x * span_m;
            let lon = origin_lon + east_m / m_per_lon;
            let (fi, fj) = hrrr_latlon_to_ij(lat, lon);
            let cell = row * grid_size + col;

            let sfc_h = sample_opt("HGT:surface", fi, fj, 0.0).clamp(0.0, 4500.0);
            let aod = sample_opt("AOTK:entire atmosphere", fi, fj, 0.08).clamp(0.02, 2.0);
            let tcdc_bl = (sample_opt("TCDC:boundary layer cloud layer", fi, fj, 0.0) / 100.0).clamp(0.0, 1.0);
            let lcdc = (sample_opt("LCDC:low cloud layer", fi, fj, 0.0) / 100.0).clamp(0.0, 1.0);
            let mcdc = (sample_opt("MCDC:middle cloud layer", fi, fj, 0.0) / 100.0).clamp(0.0, 1.0);
            let hcdc = (sample_opt("HCDC:high cloud layer", fi, fj, 0.0) / 100.0).clamp(0.0, 1.0);
            let tcolw = sample_opt("TCOLW:entire atmosphere", fi, fj, 0.0).clamp(0.0, 3.0);
            let tcoli = sample_opt("TCOLI:entire atmosphere", fi, fj, 0.0).clamp(0.0, 2.0);
            let hpbl = sample_opt("HPBL:surface", fi, fj, 900.0).clamp(120.0, 3200.0);
            let cbase = sample_opt("HGT:cloud base", fi, fj, sfc_h + 250.0);
            let ctop = sample_opt("HGT:cloud top", fi, fj, sfc_h + hpbl);
            let tmp2 = sample_opt("TMP:2 m above ground", fi, fj, 285.0);
            let dpt2 = sample_opt("DPT:2 m above ground", fi, fj, 280.0);

            let bl_cf = tcdc_bl.max(lcdc * if sfc_h < 900.0 { 0.85 } else { 0.55 });
            let bl_base = if cbase.is_finite() && cbase > sfc_h + 20.0 && cbase < sfc_h + 2200.0 {
                cbase
            } else {
                (sfc_h + 125.0 * (tmp2 - dpt2).max(0.5)).clamp(sfc_h + 35.0, 2800.0)
            };
            let bl_top = if ctop.is_finite() && ctop > bl_base + 120.0 && ctop < 3400.0 {
                ctop
            } else {
                (bl_base + 340.0 + bl_cf * 420.0).min(sfc_h + hpbl.min(1800.0)).max(bl_base + 140.0)
            };
            let bl_tau = (bl_cf * (4.5 + tcolw * 14.0)).clamp(0.0, 30.0);
            let inv_k = if sfc_h < 900.0 && bl_cf > 0.25 && (tmp2 - dpt2) < 4.0 { 4.8 } else { 1.0 };

            let o4 = cell * 4;
            bl_rgba[o4] = quant_u8(bl_cf, 1.0);
            bl_rgba[o4 + 1] = quant_u8(bl_base, 3000.0);
            bl_rgba[o4 + 2] = quant_u8(bl_top, 3500.0);
            bl_rgba[o4 + 3] = quant_u8(bl_tau, 30.0);

            sfc_rgba[o4] = quant_u8(sfc_h, 4500.0);
            sfc_rgba[o4 + 1] = quant_u8(aod, 2.0);
            sfc_rgba[o4 + 2] = quant_u8(inv_k, 15.0);
            sfc_rgba[o4 + 3] = quant_u8(0.92, 1.0); // High resolved confidence from native 3km HRRR

            // Populate the 9 stretched free-tropospheric slabs (1.2 -> 12.5 km ASL)
            for l in 0..FREE_TROPO_LAYERS {
                let z_mid = 0.5 * (FREE_TROPO_LAYER_EDGES_M[l] + FREE_TROPO_LAYER_EDGES_M[l + 1]);
                let (cf, tau) = if z_mid < 2600.0 {
                    let c = lcdc;
                    (c, c * (3.2 + tcolw * 8.0))
                } else if z_mid < 6000.0 {
                    let c = mcdc;
                    (c, c * (2.6 + (tcolw * 5.0 + tcoli * 3.0)))
                } else {
                    let c = hcdc;
                    (c, c * (0.9 + tcoli * 4.5))
                };
                layers_cf[l * n_cells + cell] = quant_u8(cf, 1.0);
                let tau_u8 = ((tau.clamp(0.0, 25.0) / 25.0).sqrt() * 255.0).round() as u8;
                layers_tau[l * n_cells + cell] = tau_u8;
            }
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

/// Fetches the latest available operational NOAA HRRR 3 km `wrfsfc` fields from S3
/// targeting `valid_utc` (`+0h..+48h`) and returns the native 3 km surface sample + `NestedAtmosphericGrid`.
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
    // Pick the most recent HRRR cycle at least 75 minutes before `now_utc` (or `valid_utc`)
    let ref_utc = if valid_utc < now_utc {
        valid_utc
    } else {
        now_utc - ChronoDuration::minutes(75)
    };
    let agent = http_agent();

    let mut chosen: Option<(DateTime<Utc>, i64, String, String)> = None;
    for back_h in 0..=8 {
        let cand_run = (ref_utc - ChronoDuration::hours(back_h))
            .with_minute(0)
            .unwrap()
            .with_second(0)
            .unwrap()
            .with_nanosecond(0)
            .unwrap();
        let lead_h = (valid_utc - cand_run).num_hours();
        let max_lead = if cand_run.hour() % 6 == 0 { 48 } else { 18 };
        if !(0..=max_lead).contains(&lead_h) {
            continue;
        }
        let ymd = cand_run.format("%Y%m%d").to_string();
        let hh = format!("{:02}", cand_run.hour());
        let ff = format!("{:02}", lead_h);
        let idx_url = format!(
            "{}/hrrr.{}/conus/hrrr.t{}z.wrfsfcf{}.grib2.idx",
            HRRR_S3_BASE, ymd, hh, ff
        );
        let grib_url = format!(
            "{}/hrrr.{}/conus/hrrr.t{}z.wrfsfcf{}.grib2",
            HRRR_S3_BASE, ymd, hh, ff
        );
        if let Ok(resp) = agent.get(&idx_url).call() {
            if let Ok(text) = resp.into_string() {
                if text.len() > 200 {
                    chosen = Some((cand_run, lead_h, text, grib_url));
                    break;
                }
            }
        }
    }

    let (run_utc, lead_h, idx_text, grib_url) =
        chosen.ok_or_else(|| anyhow!("No HRRR S3 cycle available for {}", valid_utc))?;
    let cycle_tag = format!(
        "HRRR {} {:02}Z f{:02}",
        run_utc.format("%Y-%m-%d"),
        run_utc.hour(),
        lead_h
    );

    let cache_key = format!(
        "hrrr_rust_v1_{}_{:02}z_f{:02}_{:.2}_{:.2}",
        run_utc.format("%Y%m%d"),
        run_utc.hour(),
        lead_h,
        lat,
        lon
    );
    if let Some(cached) = cache::get_json::<HrrrCorridorResult>(cache_dir, &cache_key, 3600) {
        return Ok(cached);
    }

    let entries = parse_idx(&idx_text);
    let wanted: &[(&str, &str)] = &[
        ("HGT", "surface"),
        ("TMP", "2 m above ground"),
        ("DPT", "2 m above ground"),
        ("RH", "2 m above ground"),
        ("GUST", "surface"),
        ("PRATE", "surface"),
        ("CSNOW", "surface"),
        ("CRAIN", "surface"),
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
    ];

    let mut targets: Vec<(String, u64, Option<u64>)> = Vec::new();
    for &(w_var, w_lvl) in wanted {
        if let Some(e) = entries.iter().find(|e| e.var == w_var && e.level == w_lvl) {
            targets.push((format!("{}:{}", w_var, w_lvl), e.start, e.end));
        }
    }

    // Parallel HTTP byte-range fetch + native Rust GRIB2 decode across all wanted fields!
    let decoded: Vec<(String, (usize, usize, Vec<f32>))> = targets
        .into_par_iter()
        .filter_map(|(k, start, end)| {
            let range_hdr = match end {
                Some(e) => format!("bytes={}-{}", start, e),
                None => format!("bytes={}-", start),
            };
            let local_agent = http_agent();
            let resp = local_agent
                .get(&grib_url)
                .set("Range", &range_hdr)
                .call()
                .ok()?;
            let mut bytes = Vec::new();
            std::io::Read::read_to_end(&mut resp.into_reader(), &mut bytes).ok()?;
            let grid = decode_grib2_message(&bytes).ok()?;
            Some((k, grid))
        })
        .collect();

    if decoded.is_empty() {
        return Err(anyhow!("Failed to decode HRRR GRIB2 byte ranges"));
    }

    let fields: HashMap<String, (usize, usize, Vec<f32>)> = decoded.into_iter().collect();
    let (fi, fj) = hrrr_latlon_to_ij(lat, lon);
    let sample_origin = |k: &str, def: f64| -> f64 {
        fields
            .get(k)
            .map(|(nx, ny, g)| sample_grid_bilinear(g, *nx, *ny, fi, fj, def))
            .unwrap_or(def)
    };

    let tmp_k = sample_origin("TMP:2 m above ground", 283.15);
    let dpt_k = sample_origin("DPT:2 m above ground", 278.15);
    let rh = sample_origin("RH:2 m above ground", 55.0).clamp(0.0, 100.0);
    let gust_ms = sample_origin("GUST:surface", 4.0).max(0.0);
    // HRRR PRATE is kg/(m^2 s) == mm/s -> multiply by 3600 for mm/hr
    let prate_mm_hr = (sample_origin("PRATE:surface", 0.0).max(0.0) * 3600.0).clamp(0.0, 120.0);
    let csnow = sample_origin("CSNOW:surface", 0.0) >= 0.5;
    let crain = sample_origin("CRAIN:surface", 0.0) >= 0.5;

    let origin_surface = HrrrSurfaceSample {
        temp_c: tmp_k - 273.15,
        dewpoint_c: dpt_k - 273.15,
        rh_pct: rh,
        wind_gust_kmh: gust_ms * 3.6,
        precip_rate_mm_hr: prate_mm_hr,
        is_snow: csnow,
        is_rain: crain,
        aod_550: sample_origin("AOTK:entire atmosphere", 0.08).clamp(0.02, 2.0),
        bl_cloud_pct: sample_origin("TCDC:boundary layer cloud layer", 0.0).clamp(0.0, 100.0),
        low_cloud_pct: sample_origin("LCDC:low cloud layer", 0.0).clamp(0.0, 100.0),
        mid_cloud_pct: sample_origin("MCDC:middle cloud layer", 0.0).clamp(0.0, 100.0),
        high_cloud_pct: sample_origin("HCDC:high cloud layer", 0.0).clamp(0.0, 100.0),
        cloud_base_m: sample_origin("HGT:cloud base", 1200.0),
        cloud_top_m: sample_origin("HGT:cloud top", 2400.0),
        pbl_agl_m: sample_origin("HPBL:surface", 950.0),
    };

    let (near, far) = rayon::join(
        || build_hybrid_grid_2d(&fields, lat, lon, 64, 120_000.0),
        || build_hybrid_grid_2d(&fields, lat, lon, 128, 760_000.0),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hrrr_lcc_projection_yosemite() {
        assert!(is_in_hrrr_conus(37.7459, -119.5332));
        let (fi, fj) = hrrr_latlon_to_ij(37.7459, -119.5332);
        assert!(fi > 200.0 && fi < 600.0, "unexpected fi={}", fi);
        assert!(fj > 400.0 && fj < 800.0, "unexpected fj={}", fj);
        assert!(!is_in_hrrr_conus(46.0, 7.6)); // Matterhorn outside CONUS
    }

    #[test]
    fn test_base64_roundtrip_with_corridor() {
        let data: Vec<u8> = (0..64u8).collect();
        let b64 = encode_base64(&data);
        let decoded = pp_raycast::decode_base64_bytes(&b64);
        assert_eq!(data, decoded);
    }
}
