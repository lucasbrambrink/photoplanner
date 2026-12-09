//! Unified Pure-Rust GRIB2 Decoder, Multi-Projection Sampler & Byte-Range S3 Fetcher (`grib2_common.rs`).
//!
//! Zero C dependencies (fully portable to macOS, Linux, and iOS `pp-mobile-core`).
//! Supports:
//! - WMO GRIB2 Section 3 grid projections: Regular Lat/Lon (`3.0`), Polar Stereographic (`3.20`),
//!   Lambert Conformal Conic (`3.30`) with exact `(lat, lon) -> (i, j)` bilinear sampling.
//! - WMO GRIB2 Section 5/7 data representation templates:
//!   - `5.0` Simple packing
//!   - `5.2` Complex packing (with Missing Value Management `s5[17] = 1 | 2`)
//!   - `5.3` Complex packing + Spatial Differencing (WMO Template 7.3 **unsigned** `h1/h2` + signed `gmin` + Missing Value Management)
//!   - `5.4` IEEE 32-bit/64-bit float packing
//!   - `5.41` PNG packing (via `image` crate)
//!   - `5.42` CCSDS 121.0-B-3 Adaptive Entropy Coding (pure-Rust Rice/CCSDS decoder for ECMWF IFS/AIFS)
//! - Section 6 bitmaps, multi-field GRIB2 sub-messages, NOAA `.idx` (with shared-offset sub-messages),
//!   and ECMWF `.index` NDJSON sidecars (`_offset`, `_length`, `param`, `levtype`, `levelist`).
//! - Coalesced HTTP `206 Partial Content` byte-range fetching with strict status & size bounds.

use crate::cache;
use anyhow::{anyhow, Result};
use std::collections::HashMap;
use std::f64::consts::PI;

const MAX_GRID_POINTS: usize = 16_000_000;
const MAX_RANGE_CHUNK_BYTES: usize = 12 * 1024 * 1024;

#[inline]
pub fn read_be_u16(b: &[u8], off: usize) -> u16 {
    if off + 2 > b.len() {
        return 0;
    }
    u16::from_be_bytes([b[off], b[off + 1]])
}

#[inline]
pub fn read_be_u32(b: &[u8], off: usize) -> u32 {
    if off + 4 > b.len() {
        return 0;
    }
    u32::from_be_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
pub fn read_be_f32(b: &[u8], off: usize) -> f32 {
    if off + 4 > b.len() {
        return 0.0;
    }
    f32::from_be_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
pub fn read_sign_mag_i16(b: &[u8], off: usize) -> i32 {
    let v = read_be_u16(b, off);
    let mag = (v & 0x7FFF) as i32;
    if (v & 0x8000) != 0 {
        -mag
    } else {
        mag
    }
}

#[inline]
pub fn read_sign_mag_i32(b: &[u8], off: usize) -> i32 {
    let v = read_be_u32(b, off);
    let mag = (v & 0x7FFF_FFFF) as i32;
    if (v & 0x8000_0000) != 0 {
        -mag
    } else {
        mag
    }
}

/// Safe arbitrary-width (`0..=64` bit) big-endian bit unpacker that never panics when
/// `bit_in_byte + width > 64` (reads up to 9 bytes via `u128`).
#[inline]
pub fn unpack_bits_u64(data: &[u8], bit_offset: usize, width: usize) -> u64 {
    if width == 0 {
        return 0;
    }
    let w = width.min(64);
    let byte_idx = bit_offset >> 3;
    let bit_in_byte = bit_offset & 7;
    if byte_idx >= data.len() {
        return 0;
    }
    if bit_in_byte + w <= 64 {
        let mut word: u64 = 0;
        for k in 0..8 {
            let byte = data.get(byte_idx + k).copied().unwrap_or(0) as u64;
            word = (word << 8) | byte;
        }
        let shift = 64 - bit_in_byte - w;
        let mask = if w >= 64 { u64::MAX } else { (1u64 << w) - 1 };
        (word >> shift) & mask
    } else {
        // Crosses 8-byte boundary (e.g., bit_in_byte = 5, width = 60 -> spans 9 bytes)
        let mut word: u128 = 0;
        for k in 0..9 {
            let byte = data.get(byte_idx + k).copied().unwrap_or(0) as u128;
            word = (word << 8) | byte;
        }
        let shift = 72 - bit_in_byte - w;
        let mask: u128 = if w >= 64 {
            u64::MAX as u128
        } else {
            (1u128 << w) - 1
        };
        ((word >> shift) & mask) as u64
    }
}

/// Decoded GRIB2 Section 3 grid geometry.
#[derive(Debug, Clone)]
pub enum GridProjection {
    /// Template 3.0 Regular Latitude/Longitude (GFS, GEFS, ECMWF IFS/AIFS, ICON-Global)
    /// Template 3.0 Regular Lat/Lon (GFS, GEFS, ECMWF IFS/AIFS)
    LatLon {
        nx: usize,
        ny: usize,
        lat1_deg: f64,
        lon1_deg: f64,
        lat2_deg: f64,
        lon2_deg: f64,
        di_deg: f64,
        dj_deg: f64,
        scan_mode: u8,
    },
    /// Template 3.1 Rotated Lat/Lon (ECCC HRDPS 2.5 km)
    RotatedLatLon {
        nx: usize,
        ny: usize,
        lat1_deg: f64,
        lon1_deg: f64,
        lat2_deg: f64,
        lon2_deg: f64,
        di_deg: f64,
        dj_deg: f64,
        south_pole_lat_deg: f64,
        south_pole_lon_deg: f64,
        angle_rot_deg: f64,
        scan_mode: u8,
    },
    /// Template 3.10 Mercator (NOAA NBM Hawaii / Puerto Rico)
    Mercator {
        nx: usize,
        ny: usize,
        lat1_deg: f64,
        lon1_deg: f64,
        lad_deg: f64,
        dx_m: f64,
        dy_m: f64,
        earth_radius_m: f64,
        scan_mode: u8,
    },
    /// Template 3.30 Lambert Conformal Conic (HRRR, NAM Nest, NBM CONUS)
    LambertConformal {
        nx: usize,
        ny: usize,
        lat1_deg: f64,
        lon1_deg: f64,
        lad_deg: f64,
        lov_deg: f64,
        dx_m: f64,
        dy_m: f64,
        latin1_deg: f64,
        latin2_deg: f64,
        earth_radius_m: f64,
        scan_mode: u8,
    },
    /// Template 3.20 Polar Stereographic (NOAA NBM Alaska / Arctic / Antarctic grids)
    PolarStereographic {
        nx: usize,
        ny: usize,
        lat1_deg: f64,
        lon1_deg: f64,
        lad_deg: f64,
        lov_deg: f64,
        dx_m: f64,
        dy_m: f64,
        earth_radius_m: f64,
        south_pole: bool,
        scan_mode: u8,
    },
    /// Fallback unknown projection (dimensions only)
    Unknown { nx: usize, ny: usize },
}

impl GridProjection {
    pub fn shape(&self) -> (usize, usize) {
        match *self {
            Self::LatLon { nx, ny, .. }
            | Self::RotatedLatLon { nx, ny, .. }
            | Self::Mercator { nx, ny, .. }
            | Self::LambertConformal { nx, ny, .. }
            | Self::PolarStereographic { nx, ny, .. }
            | Self::Unknown { nx, ny } => (nx, ny),
        }
    }

    pub fn scan_mode(&self) -> u8 {
        match *self {
            Self::LatLon { scan_mode, .. }
            | Self::RotatedLatLon { scan_mode, .. }
            | Self::Mercator { scan_mode, .. }
            | Self::LambertConformal { scan_mode, .. }
            | Self::PolarStereographic { scan_mode, .. } => scan_mode,
            Self::Unknown { .. } => 0x40,
        }
    }

    pub fn is_periodic_lon(&self) -> bool {
        match *self {
            Self::LatLon {
                nx,
                lon1_deg,
                lon2_deg,
                di_deg,
                ..
            } => {
                let step = if di_deg > 0.0 {
                    di_deg
                } else if nx > 1 {
                    ((lon2_deg - lon1_deg) / (nx - 1) as f64).abs()
                } else {
                    0.0
                };
                (nx as f64 * step) >= 359.0
            }
            _ => false,
        }
    }

    /// Maps geographic `(lat_deg, lon_deg)` to continuous grid coordinates `(fi, fj)`.
    pub fn latlon_to_ij(&self, lat_deg: f64, lon_deg: f64) -> Option<(f64, f64)> {
        match *self {
            Self::LatLon {
                nx,
                ny,
                lat1_deg,
                lon1_deg,
                lat2_deg,
                lon2_deg,
                di_deg,
                dj_deg,
                scan_mode,
            } => {
                if nx < 2 || ny < 2 {
                    return None;
                }
                let lon_norm = if lon1_deg >= 0.0 && (lon2_deg > 180.0 || (lon2_deg - lon1_deg).abs() > 350.0) {
                    lon_deg.rem_euclid(360.0)
                } else {
                    let mut l = lon_deg;
                    while l < lon1_deg - 180.0 {
                        l += 360.0;
                    }
                    while l > lon1_deg + 180.0 {
                        l -= 360.0;
                    }
                    l
                };
                let step_i = if di_deg > 0.0 {
                    if (scan_mode & 0x80) != 0 { -di_deg } else { di_deg }
                } else {
                    (lon2_deg - lon1_deg) / (nx - 1) as f64
                };
                let step_j = if dj_deg > 0.0 {
                    if (scan_mode & 0x40) != 0 { dj_deg } else { -dj_deg }
                } else {
                    (lat2_deg - lat1_deg) / (ny - 1) as f64
                };
                if step_i.abs() < 1e-9 || step_j.abs() < 1e-9 {
                    return None;
                }
                let mut fi = (lon_norm - lon1_deg) / step_i;
                if (nx as f64 * step_i.abs()) >= 359.0 {
                    fi = fi.rem_euclid(nx as f64);
                }
                let fj = (lat_deg - lat1_deg) / step_j;
                Some((fi, fj))
            }
            Self::RotatedLatLon {
                nx,
                ny,
                lat1_deg,
                lon1_deg,
                lat2_deg,
                lon2_deg,
                di_deg,
                dj_deg,
                south_pole_lat_deg,
                south_pole_lon_deg,
                angle_rot_deg,
                scan_mode,
            } => {
                if nx < 2 || ny < 2 {
                    return None;
                }
                // WMO Template 3.1 geographic -> rotated spherical transformation
                let alpha = (90.0 + south_pole_lat_deg).to_radians();
                let phi = lat_deg.to_radians();
                let dlam = (lon_deg - south_pole_lon_deg).to_radians();
                let sin_phi_r = (alpha.cos() * phi.sin() - alpha.sin() * phi.cos() * dlam.cos())
                    .clamp(-1.0, 1.0);
                let rlat = sin_phi_r.asin().to_degrees();
                let y = phi.cos() * dlam.sin();
                let x = alpha.sin() * phi.sin() + alpha.cos() * phi.cos() * dlam.cos();
                let mut rlon = y.atan2(x).to_degrees() - angle_rot_deg;
                if lon1_deg >= 0.0 && (lon2_deg > 180.0 || lon1_deg > 180.0) {
                    rlon = rlon.rem_euclid(360.0);
                } else {
                    while rlon < lon1_deg - 180.0 {
                        rlon += 360.0;
                    }
                    while rlon > lon1_deg + 180.0 {
                        rlon -= 360.0;
                    }
                }
                let step_i = if di_deg > 0.0 {
                    if (scan_mode & 0x80) != 0 { -di_deg } else { di_deg }
                } else {
                    (lon2_deg - lon1_deg) / (nx - 1) as f64
                };
                let step_j = if dj_deg > 0.0 {
                    if (scan_mode & 0x40) != 0 { dj_deg } else { -dj_deg }
                } else {
                    (lat2_deg - lat1_deg) / (ny - 1) as f64
                };
                if step_i.abs() < 1e-9 || step_j.abs() < 1e-9 {
                    return None;
                }
                Some(((rlon - lon1_deg) / step_i, (rlat - lat1_deg) / step_j))
            }
            Self::Mercator {
                lat1_deg,
                lon1_deg,
                lad_deg,
                dx_m,
                dy_m,
                earth_radius_m,
                scan_mode,
                ..
            } => {
                if dx_m <= 0.0 || dy_m <= 0.0 {
                    return None;
                }
                let r_l = earth_radius_m * lad_deg.to_radians().cos().max(1e-6);
                let mut dlon = lon_deg - lon1_deg;
                while dlon > 180.0 {
                    dlon -= 360.0;
                }
                while dlon < -180.0 {
                    dlon += 360.0;
                }
                let x = r_l * dlon.to_radians();
                let merc_y = |lat_d: f64| -> f64 {
                    let phi = lat_d.clamp(-85.0, 85.0).to_radians();
                    r_l * (PI * 0.25 + 0.5 * phi).tan().max(1e-12).ln()
                };
                let y = merc_y(lat_deg) - merc_y(lat1_deg);
                let sx = if (scan_mode & 0x80) != 0 { -dx_m } else { dx_m };
                let sy = if (scan_mode & 0x40) != 0 { dy_m } else { -dy_m };
                Some((x / sx, y / sy))
            }
            Self::LambertConformal {
                lat1_deg,
                lon1_deg,
                lov_deg,
                dx_m,
                dy_m,
                latin1_deg,
                latin2_deg,
                earth_radius_m,
                scan_mode,
                ..
            } => {
                if dx_m <= 0.0 || dy_m <= 0.0 {
                    return None;
                }
                let r = earth_radius_m;
                let phi1 = latin1_deg.to_radians();
                let phi2 = latin2_deg.to_radians();
                let n = if (latin1_deg - latin2_deg).abs() < 1e-5 {
                    phi1.sin()
                } else {
                    ((phi1.cos() / phi2.cos()).ln())
                        / ((((PI * 0.25 + 0.5 * phi2).tan()) / ((PI * 0.25 + 0.5 * phi1).tan())).ln())
                };
                let f_const = (phi1.cos() * (PI * 0.25 + 0.5 * phi1).tan().powf(n)) / n;

                let proj = |lat_d: f64, lon_d: f64| -> (f64, f64) {
                    let phi = lat_d.to_radians();
                    let mut dlon = lon_d - lov_deg;
                    while dlon > 180.0 {
                        dlon -= 360.0;
                    }
                    while dlon < -180.0 {
                        dlon += 360.0;
                    }
                    let theta = n * dlon.to_radians();
                    let rho = r * f_const / (PI * 0.25 + 0.5 * phi).tan().powf(n);
                    (rho * theta.sin(), -rho * theta.cos())
                };

                let (x0, y0) = proj(lat1_deg, lon1_deg);
                let (x, y) = proj(lat_deg, lon_deg);
                let sx = if (scan_mode & 0x80) != 0 { -dx_m } else { dx_m };
                let sy = if (scan_mode & 0x40) != 0 { dy_m } else { -dy_m };
                Some(((x - x0) / sx, (y - y0) / sy))
            }
            Self::PolarStereographic {
                lat1_deg,
                lon1_deg,
                lad_deg,
                lov_deg,
                dx_m,
                dy_m,
                earth_radius_m,
                south_pole,
                scan_mode,
                ..
            } => {
                if dx_m <= 0.0 || dy_m <= 0.0 {
                    return None;
                }
                let r = earth_radius_m;
                let sign = if south_pole { -1.0 } else { 1.0 };
                let k0 = 1.0 + (sign * lad_deg).to_radians().sin();
                let proj = |lat_d: f64, lon_d: f64| -> (f64, f64) {
                    let phi = (sign * lat_d).to_radians();
                    let mut dlon = lon_d - lov_deg;
                    while dlon > 180.0 {
                        dlon -= 360.0;
                    }
                    while dlon < -180.0 {
                        dlon += 360.0;
                    }
                    let lam = dlon.to_radians();
                    let rho = r * k0 * (PI * 0.25 - 0.5 * phi).tan();
                    (rho * lam.sin(), -sign * rho * lam.cos())
                };
                let (x0, y0) = proj(lat1_deg, lon1_deg);
                let (x, y) = proj(lat_deg, lon_deg);
                let sx = if (scan_mode & 0x80) != 0 { -dx_m } else { dx_m };
                let sy = if (scan_mode & 0x40) != 0 { dy_m } else { -dy_m };
                Some(((x - x0) / sx, (y - y0) / sy))
            }
            Self::Unknown { .. } => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DecodedGrib2Field {
    pub nx: usize,
    pub ny: usize,
    pub projection: GridProjection,
    pub discipline: u8,
    pub param_cat: u8,
    pub param_num: u8,
    pub values: Vec<f32>,
}

impl DecodedGrib2Field {
    /// Bilinear interpolation at `(lat_deg, lon_deg)`, handling periodic global longitude seams cleanly.
    pub fn sample_latlon(&self, lat_deg: f64, lon_deg: f64) -> Option<f64> {
        let (fi, fj) = self.projection.latlon_to_ij(lat_deg, lon_deg)?;
        if self.projection.is_periodic_lon() {
            sample_grid_bilinear_periodic_x(&self.values, self.nx, self.ny, fi, fj)
        } else {
            sample_grid_bilinear_opt(&self.values, self.nx, self.ny, fi, fj)
        }
    }
}

pub fn sample_grid_bilinear_periodic_x(
    grid: &[f32],
    nx: usize,
    ny: usize,
    fi: f64,
    fj: f64,
) -> Option<f64> {
    if nx < 2 || ny < 2 || grid.len() < nx * ny {
        return None;
    }
    if !fi.is_finite() || !fj.is_finite() || fj < -0.5 || fj > (ny as f64 - 0.5) {
        return None;
    }
    let fi_w = fi.rem_euclid(nx as f64);
    let i0 = (fi_w.floor() as usize) % nx;
    let i1 = (i0 + 1) % nx;
    let fx = (fi_w - fi_w.floor()).clamp(0.0, 1.0);
    let j0 = (fj.floor() as isize).clamp(0, (ny - 2) as isize) as usize;
    let fy = (fj - j0 as f64).clamp(0.0, 1.0);

    let pts = [
        (grid[j0 * nx + i0] as f64, (1.0 - fx) * (1.0 - fy)),
        (grid[j0 * nx + i1] as f64, fx * (1.0 - fy)),
        (grid[(j0 + 1) * nx + i0] as f64, (1.0 - fx) * fy),
        (grid[(j0 + 1) * nx + i1] as f64, fx * fy),
    ];
    let mut wsum = 0.0;
    let mut vsum = 0.0;
    for (v, w) in pts {
        if v.is_finite() && w > 0.0 {
            vsum += v * w;
            wsum += w;
        }
    }
    if wsum > 1e-6 {
        Some(vsum / wsum)
    } else {
        None
    }
}

pub fn sample_grid_bilinear_opt(
    grid: &[f32],
    nx: usize,
    ny: usize,
    fi: f64,
    fj: f64,
) -> Option<f64> {
    if nx < 2 || ny < 2 || grid.len() < nx * ny {
        return None;
    }
    if !fi.is_finite() || !fj.is_finite() {
        return None;
    }
    if fi < -0.5 || fj < -0.5 || fi > (nx as f64 - 0.5) || fj > (ny as f64 - 0.5) {
        return None;
    }
    let i0 = (fi.floor() as isize).clamp(0, (nx - 2) as isize) as usize;
    let j0 = (fj.floor() as isize).clamp(0, (ny - 2) as isize) as usize;
    let fx = (fi - i0 as f64).clamp(0.0, 1.0);
    let fy = (fj - j0 as f64).clamp(0.0, 1.0);

    let pts = [
        (grid[j0 * nx + i0] as f64, (1.0 - fx) * (1.0 - fy)),
        (grid[j0 * nx + i0 + 1] as f64, fx * (1.0 - fy)),
        (grid[(j0 + 1) * nx + i0] as f64, (1.0 - fx) * fy),
        (grid[(j0 + 1) * nx + i0 + 1] as f64, fx * fy),
    ];
    let mut wsum = 0.0;
    let mut vsum = 0.0;
    for (v, w) in pts {
        if v.is_finite() && w > 0.0 {
            vsum += v * w;
            wsum += w;
        }
    }
    if wsum > 1e-6 {
        Some(vsum / wsum)
    } else {
        None
    }
}

fn parse_section3(body: &[u8]) -> GridProjection {
    if body.len() < 11 {
        return GridProjection::Unknown { nx: 0, ny: 0 };
    }
    let gdt = read_be_u16(body, 7);
    let shape_code = body.get(9).copied().unwrap_or(6);
    let earth_radius_m = match shape_code {
        0 => 6_367_470.0,
        1 if body.len() >= 16 => {
            // Section 3 Earth-radius scale factor is signed (octet 16 -> body[10])
            let sf = (body[10] as i8) as i32;
            let sv = read_be_u32(body, 11) as f64;
            sv * 10.0_f64.powi(-sf)
        }
        6 => 6_371_229.0,
        _ => 6_371_229.0,
    };

    match gdt {
        // Template 3.0 Regular Lat/Lon
        0 if body.len() >= 67 => {
            let nx = read_be_u32(body, 25) as usize;
            let ny = read_be_u32(body, 29) as usize;
            let lat1_deg = read_sign_mag_i32(body, 41) as f64 * 1e-6;
            let lon1_deg = read_sign_mag_i32(body, 45) as f64 * 1e-6;
            let lat2_deg = read_sign_mag_i32(body, 50) as f64 * 1e-6;
            let lon2_deg = read_sign_mag_i32(body, 54) as f64 * 1e-6;
            let di_deg = read_be_u32(body, 58) as f64 * 1e-6;
            let dj_deg = read_be_u32(body, 62) as f64 * 1e-6;
            let scan_mode = body[66];
            GridProjection::LatLon {
                nx,
                ny,
                lat1_deg,
                lon1_deg,
                lat2_deg,
                lon2_deg,
                di_deg,
                dj_deg,
                scan_mode,
            }
        }
        // Template 3.1 Rotated Lat/Lon (ECCC HRDPS 2.5 km)
        1 if body.len() >= 79 => {
            let nx = read_be_u32(body, 25) as usize;
            let ny = read_be_u32(body, 29) as usize;
            let lat1_deg = read_sign_mag_i32(body, 41) as f64 * 1e-6;
            let lon1_deg = read_sign_mag_i32(body, 45) as f64 * 1e-6;
            let lat2_deg = read_sign_mag_i32(body, 50) as f64 * 1e-6;
            let lon2_deg = read_sign_mag_i32(body, 54) as f64 * 1e-6;
            let di_deg = read_be_u32(body, 58) as f64 * 1e-6;
            let dj_deg = read_be_u32(body, 62) as f64 * 1e-6;
            let scan_mode = body[66];
            let south_pole_lat_deg = read_sign_mag_i32(body, 67) as f64 * 1e-6;
            let south_pole_lon_deg = read_sign_mag_i32(body, 71) as f64 * 1e-6;
            let angle_rot_deg = read_be_f32(body, 75) as f64;
            GridProjection::RotatedLatLon {
                nx,
                ny,
                lat1_deg,
                lon1_deg,
                lat2_deg,
                lon2_deg,
                di_deg,
                dj_deg,
                south_pole_lat_deg,
                south_pole_lon_deg,
                angle_rot_deg,
                scan_mode,
            }
        }
        // Template 3.10 Mercator (NOAA NBM Hawaii / Puerto Rico)
        10 if body.len() >= 67 => {
            let nx = read_be_u32(body, 25) as usize;
            let ny = read_be_u32(body, 29) as usize;
            let lat1_deg = read_sign_mag_i32(body, 33) as f64 * 1e-6;
            let lon1_deg = read_sign_mag_i32(body, 37) as f64 * 1e-6;
            let lad_deg = read_sign_mag_i32(body, 42) as f64 * 1e-6;
            let scan_mode = body[54];
            let dx_m = read_be_u32(body, 59) as f64 * 1e-3;
            let dy_m = read_be_u32(body, 63) as f64 * 1e-3;
            GridProjection::Mercator {
                nx,
                ny,
                lat1_deg,
                lon1_deg,
                lad_deg,
                dx_m,
                dy_m,
                earth_radius_m,
                scan_mode,
            }
        }
        // Template 3.20 Polar Stereographic
        20 if body.len() >= 60 => {
            let nx = read_be_u32(body, 25) as usize;
            let ny = read_be_u32(body, 29) as usize;
            let lat1_deg = read_sign_mag_i32(body, 33) as f64 * 1e-6;
            let lon1_deg = read_sign_mag_i32(body, 37) as f64 * 1e-6;
            let lad_deg = read_sign_mag_i32(body, 42) as f64 * 1e-6;
            let lov_deg = read_sign_mag_i32(body, 46) as f64 * 1e-6;
            let dx_m = read_be_u32(body, 50) as f64 * 1e-3;
            let dy_m = read_be_u32(body, 54) as f64 * 1e-3;
            let south_pole = (body[58] & 0x80) != 0;
            let scan_mode = body[59];
            GridProjection::PolarStereographic {
                nx,
                ny,
                lat1_deg,
                lon1_deg,
                lad_deg,
                lov_deg,
                dx_m,
                dy_m,
                earth_radius_m,
                south_pole,
                scan_mode,
            }
        }
        // Template 3.30 Lambert Conformal
        30 if body.len() >= 72 => {
            let nx = read_be_u32(body, 25) as usize;
            let ny = read_be_u32(body, 29) as usize;
            let lat1_deg = read_sign_mag_i32(body, 33) as f64 * 1e-6;
            let lon1_deg = read_sign_mag_i32(body, 37) as f64 * 1e-6;
            let lad_deg = read_sign_mag_i32(body, 42) as f64 * 1e-6;
            let lov_deg = read_sign_mag_i32(body, 46) as f64 * 1e-6;
            let dx_m = read_be_u32(body, 50) as f64 * 1e-3;
            let dy_m = read_be_u32(body, 54) as f64 * 1e-3;
            let scan_mode = body[59];
            let latin1_deg = read_sign_mag_i32(body, 60) as f64 * 1e-6;
            let latin2_deg = read_sign_mag_i32(body, 64) as f64 * 1e-6;
            GridProjection::LambertConformal {
                nx,
                ny,
                lat1_deg,
                lon1_deg,
                lad_deg,
                lov_deg,
                dx_m,
                dy_m,
                latin1_deg,
                latin2_deg,
                earth_radius_m,
                scan_mode,
            }
        }
        _ => {
            let nx = if body.len() >= 33 {
                read_be_u32(body, 25) as usize
            } else {
                0
            };
            let ny = if body.len() >= 33 {
                read_be_u32(body, 29) as usize
            } else {
                0
            };
            GridProjection::Unknown { nx, ny }
        }
    }
}

/// Pure-Rust CCSDS 121.0-B-3 Adaptive Entropy Decoder (GRIB2 Template 5.42, used by ECMWF Open Data).
/// Implements `AEC_DATA_PREPROCESS` (`0x08`), `AEC_RESTRICTED` (`0x10`), `AEC_PAD_RSI` (`0x20`),
/// reference-sample ordering after `ext` on `id == 0`, 64-block ROS segments, and Second-Extension dummy zero.
pub(crate) fn decode_ccsds_aec(
    src: &[u8],
    npts: usize,
    bits_per_sample: usize,
    block_size: usize,
    rsi: usize,
    flags: u8,
) -> Result<Vec<u32>> {
    if npts == 0 || bits_per_sample == 0 {
        return Ok(vec![0u32; npts]);
    }
    if bits_per_sample > 32 || block_size == 0 || block_size > 64 {
        return Err(anyhow!(
            "Unsupported CCSDS params: bps={} block_size={}",
            bits_per_sample,
            block_size
        ));
    }

    // WMO GRIB2 Table 5.42 / libaec flags:
    // 0x01=SIGNED, 0x02=3BYTE, 0x04=MSB, 0x08=PREPROCESS, 0x10=RESTRICTED, 0x20=PAD_RSI
    let preprocessed = (flags & 0x08) != 0;
    let restricted = (flags & 0x10) != 0;
    let pad_rsi = (flags & 0x20) != 0;
    let id_len = if restricted && bits_per_sample <= 4 {
        2
    } else if bits_per_sample <= 8 {
        3
    } else if bits_per_sample <= 16 {
        4
    } else {
        5
    };
    let uncomp_id = (1u64 << id_len) - 1;
    let rsi_blocks = rsi.max(1);

    let mut bit_pos = 0usize;
    let total_bits = src.len() * 8;
    let mut out = Vec::with_capacity(npts);
    let mut blocks_in_rsi = 0usize;
    let mut prev_sample: i64 = 0;

    let read_unary_zeros = |bp: &mut usize| -> usize {
        let mut zeros = 0usize;
        while *bp < total_bits {
            let b = unpack_bits_u64(src, *bp, 1);
            *bp += 1;
            if b == 1 {
                break;
            }
            zeros += 1;
            if zeros > 4096 {
                break;
            }
        }
        zeros
    };

    while out.len() < npts && bit_pos < total_bits {
        let rem = npts - out.len();
        let blk_n = rem.min(block_size);
        let blk_idx_in_rsi = blocks_in_rsi % rsi_blocks;
        let is_ref_block = preprocessed && (blk_idx_in_rsi == 0);
        blocks_in_rsi += 1;

        let id = unpack_bits_u64(src, bit_pos, id_len);
        bit_pos += id_len;

        let mut raw_block = Vec::with_capacity(blk_n);
        if id == 0 {
            // CCSDS 121.0-B-3: on `id == 0`, the 1-bit `ext` option flag ALWAYS precedes the
            // reference sample (if `is_ref_block`)!
            let ext = unpack_bits_u64(src, bit_pos, 1);
            bit_pos += 1;
            if is_ref_block {
                let first = unpack_bits_u64(src, bit_pos, bits_per_sample) as u32;
                bit_pos += bits_per_sample;
                raw_block.push(first);
            }
            let coded_count = blk_n - raw_block.len();
            if ext == 0 {
                // Zero-block option (CCSDS 121.0-B-3 Table 5-3):
                // zeros == 4 -> ROS (fills remainder of current 64-block segment, capped by RSI)
                // zeros < 4  -> zeros + 1 blocks (1..=4)
                // zeros >= 5 -> zeros blocks (5..=63, because 4 is reserved for ROS!)
                let zeros = read_unary_zeros(&mut bit_pos);
                let seg_rem = 64 - (blk_idx_in_rsi % 64);
                let rsi_rem = rsi_blocks - blk_idx_in_rsi;
                let max_run = seg_rem.min(rsi_rem);
                let n_zero_blocks = if zeros == 4 {
                    max_run
                } else if zeros < 4 {
                    (zeros + 1).min(max_run)
                } else {
                    zeros.min(max_run)
                };
                if is_ref_block {
                    prev_sample = raw_block[0] as i64;
                    out.push(raw_block[0]);
                    for _ in 0..coded_count {
                        out.push(prev_sample as u32);
                    }
                } else {
                    let fill = if preprocessed { prev_sample as u32 } else { 0 };
                    for _ in 0..blk_n {
                        out.push(fill);
                    }
                }
                let fill = if preprocessed { prev_sample as u32 } else { 0 };
                for _ in 1..n_zero_blocks {
                    if out.len() >= npts {
                        break;
                    }
                    let extra = (npts - out.len()).min(block_size);
                    blocks_in_rsi += 1;
                    for _ in 0..extra {
                        out.push(fill);
                    }
                }
                if pad_rsi && (blocks_in_rsi % rsi_blocks == 0) {
                    bit_pos = (bit_pos + 7) & !7;
                }
                continue;
            } else {
                // Second-Extension option: pairs of mapped values (m1, m2).
                // On a reference block (`coded_count` odd), CCSDS prepends a dummy 0 so pair 0 is `(0, delta_1)`.
                let has_dummy_zero = is_ref_block && (coded_count % 2 == 1);
                let mut pairs_emitted = 0usize;
                let mut pair_idx = 0usize;
                while pairs_emitted < coded_count {
                    let m = read_unary_zeros(&mut bit_pos);
                    let mut s = 0usize;
                    while (s + 1) * (s + 2) / 2 <= m {
                        s += 1;
                    }
                    let m2 = m - s * (s + 1) / 2;
                    let m1 = s - m2;
                    if pair_idx == 0 && has_dummy_zero {
                        // Discard dummy leading zero `m1`; emit only `m2` as delta_1
                        raw_block.push(m2 as u32);
                        pairs_emitted += 1;
                    } else {
                        raw_block.push(m1 as u32);
                        pairs_emitted += 1;
                        if pairs_emitted < coded_count {
                            raw_block.push(m2 as u32);
                            pairs_emitted += 1;
                        }
                    }
                    pair_idx += 1;
                }
            }
        } else {
            if is_ref_block {
                let first = unpack_bits_u64(src, bit_pos, bits_per_sample) as u32;
                bit_pos += bits_per_sample;
                raw_block.push(first);
            }
            let coded_count = blk_n - raw_block.len();
            if id == uncomp_id {
                for _ in 0..coded_count {
                    let v = unpack_bits_u64(src, bit_pos, bits_per_sample) as u32;
                    bit_pos += bits_per_sample;
                    raw_block.push(v);
                }
            } else {
                // Fundamental Sequence + k-bit split (k = id - 1)
                let k = (id as usize).saturating_sub(1);
                let mut fs_vals = Vec::with_capacity(coded_count);
                for _ in 0..coded_count {
                    fs_vals.push(read_unary_zeros(&mut bit_pos) as u64);
                }
                for fs in fs_vals {
                    let low = if k > 0 {
                        let v = unpack_bits_u64(src, bit_pos, k);
                        bit_pos += k;
                        v
                    } else {
                        0
                    };
                    raw_block.push(((fs << k) | low) as u32);
                }
            }
        }

        // Undo Rice/CCSDS 121.0-B-3 preprocessor (mapped delta -> original sample)
        let x_max: i64 = (1i64 << bits_per_sample) - 1;
        for (idx, &val) in raw_block.iter().enumerate() {
            if !preprocessed || (is_ref_block && idx == 0) {
                prev_sample = val as i64;
                out.push(val);
            } else {
                let theta = prev_sample.min(x_max - prev_sample);
                let delta_m = val as i64;
                let diff = if delta_m <= 2 * theta {
                    if (delta_m & 1) == 0 {
                        delta_m / 2
                    } else {
                        -(delta_m + 1) / 2
                    }
                } else if theta == prev_sample {
                    delta_m - theta
                } else {
                    theta - delta_m
                };
                prev_sample = (prev_sample + diff).clamp(0, x_max);
                out.push(prev_sample as u32);
            }
        }

        if pad_rsi && (blocks_in_rsi % rsi_blocks == 0) {
            bit_pos = (bit_pos + 7) & !7;
        }
    }

    if out.len() < npts {
        out.resize(npts, 0);
    }
    Ok(out)
}

/// Decodes ALL GRIB2 sub-messages contained inside `buf` (handles both single-field and
/// multi-field GRIB2 messages that share a single byte offset in `.idx` files).
pub fn decode_grib2_all_fields(buf: &[u8]) -> Result<Vec<DecodedGrib2Field>> {
    let mut fields = Vec::new();
    let mut msg_start = 0usize;

    while msg_start + 16 <= buf.len() {
        // Locate next "GRIB" magic
        let Some(rel) = buf[msg_start..].windows(4).position(|w| w == b"GRIB") else {
            break;
        };
        msg_start += rel;
        if msg_start + 16 > buf.len() {
            break;
        }
        let discipline = buf[msg_start + 6];
        let msg_len = u64::from_be_bytes([
            buf[msg_start + 8],
            buf[msg_start + 9],
            buf[msg_start + 10],
            buf[msg_start + 11],
            buf[msg_start + 12],
            buf[msg_start + 13],
            buf[msg_start + 14],
            buf[msg_start + 15],
        ]) as usize;
        let msg_end = if msg_len >= 16 && msg_start + msg_len <= buf.len() {
            msg_start + msg_len
        } else {
            buf.len()
        };

        let mut pos = msg_start + 16;
        let mut projection = GridProjection::Unknown { nx: 0, ny: 0 };
        let mut param_cat = 0u8;
        let mut param_num = 0u8;
        let mut s5: &[u8] = &[];
        let mut s6: &[u8] = &[];
        let mut last_bitmap: Vec<u8> = Vec::new();

        while pos + 4 <= msg_end {
            if &buf[pos..pos + 4] == b"7777" {
                pos += 4;
                break;
            }
            if pos + 5 > msg_end {
                break;
            }
            let slen = read_be_u32(buf, pos) as usize;
            if slen < 5 || pos + slen > msg_end {
                break;
            }
            let sec = buf[pos + 4];
            let body = &buf[pos + 5..pos + slen];
            match sec {
                3 => {
                    projection = parse_section3(body);
                }
                4 if body.len() >= 6 => {
                    param_cat = body[4];
                    param_num = body[5];
                }
                5 => {
                    s5 = body;
                }
                6 => {
                    s6 = body;
                    if !s6.is_empty() && s6[0] == 0 {
                        last_bitmap = s6[1..].to_vec();
                    }
                }
                7 => {
                    let bm_slice = if !s6.is_empty() && s6[0] == 254 {
                        Some(last_bitmap.as_slice())
                    } else if !s6.is_empty() && s6[0] == 0 {
                        Some(&s6[1..])
                    } else {
                        None
                    };
                    if let Ok(decoded) = decode_section5_7(&projection, s5, bm_slice, body) {
                        let (nx, ny) = projection.shape();
                        fields.push(DecodedGrib2Field {
                            nx,
                            ny,
                            projection: projection.clone(),
                            discipline,
                            param_cat,
                            param_num,
                            values: decoded,
                        });
                    }
                }
                _ => {}
            }
            pos += slen;
        }
        msg_start = msg_end.max(pos);
    }

    if fields.is_empty() {
        return Err(anyhow!("No decodable GRIB2 fields found in buffer"));
    }
    Ok(fields)
}

/// Decodes a single GRIB2 message into `(nx, ny, values)` (back-compatible helper).
pub fn decode_grib2_message(buf: &[u8]) -> Result<(usize, usize, Vec<f32>)> {
    let mut fields = decode_grib2_all_fields(buf)?;
    let f = fields.remove(0);
    Ok((f.nx, f.ny, f.values))
}

fn normalize_scan_layout(vals: Vec<f32>, nx: usize, ny: usize, scan_mode: u8) -> Vec<f32> {
    let total = nx.saturating_mul(ny);
    if vals.len() != total || total == 0 {
        return vals;
    }
    let col_major = (scan_mode & 0x20) != 0;
    let alternating = (scan_mode & 0x10) != 0;
    if !col_major && !alternating {
        return vals;
    }
    let mut out = vec![f32::NAN; total];
    if col_major {
        // Adjacent points in j direction are consecutive: storage index = i * ny + j_scan
        for i in 0..nx {
            let rev = alternating && (i & 1) == 1;
            for j_scan in 0..ny {
                let j = if rev { ny - 1 - j_scan } else { j_scan };
                out[j * nx + i] = vals[i * ny + j_scan];
            }
        }
    } else {
        // Row-major with alternating (boustrophedonic) odd rows reversed
        for j in 0..ny {
            let rev = (j & 1) == 1;
            let row_off = j * nx;
            for i_scan in 0..nx {
                let i = if rev { nx - 1 - i_scan } else { i_scan };
                out[row_off + i] = vals[row_off + i_scan];
            }
        }
    }
    out
}

fn decode_section5_7(
    projection: &GridProjection,
    s5: &[u8],
    bitmap: Option<&[u8]>,
    s7: &[u8],
) -> Result<Vec<f32>> {
    if s5.len() < 7 {
        return Err(anyhow!("Missing or truncated GRIB2 Section 5"));
    }
    let (nx, ny) = projection.shape();
    let total_grid = nx.saturating_mul(ny);
    let npts_pack = read_be_u32(s5, 0) as usize;
    if total_grid > MAX_GRID_POINTS || npts_pack > MAX_GRID_POINTS {
        return Err(anyhow!(
            "GRIB2 grid dimensions exceed safety cap ({}x{}, npts={})",
            nx,
            ny,
            npts_pack
        ));
    }

    let drt = read_be_u16(s5, 4);

    // Template 5.4: IEEE Floating Point (Section 5 body is only 7 bytes: npts(4) + drt(2) + precision(1))
    let vals: Vec<f32> = if drt == 4 {
        let prec = s5[6];
        let mut out = Vec::with_capacity(npts_pack);
        if prec == 1 {
            for i in 0..npts_pack {
                out.push(read_be_f32(s7, i * 4));
            }
        } else if prec == 2 {
            for i in 0..npts_pack {
                let off = i * 8;
                if off + 8 <= s7.len() {
                    let v = f64::from_be_bytes([
                        s7[off],
                        s7[off + 1],
                        s7[off + 2],
                        s7[off + 3],
                        s7[off + 4],
                        s7[off + 5],
                        s7[off + 6],
                        s7[off + 7],
                    ]);
                    out.push(v as f32);
                }
            }
        } else {
            return Err(anyhow!("Unsupported GRIB2 DRT 5.4 IEEE precision={}", prec));
        }
        out
    } else {
        if s5.len() < 15 {
            return Err(anyhow!(
                "Truncated GRIB2 Section 5 for DRT {} (len={})",
                drt,
                s5.len()
            ));
        }
        let ref_f = read_be_f32(s5, 6) as f64;
        let bscale = read_sign_mag_i16(s5, 10);
        let dscale = read_sign_mag_i16(s5, 12);
        let nbits = s5[14] as usize;
        if nbits > 32 {
            return Err(anyhow!("Unsupported GRIB2 nbits={}", nbits));
        }
        let dec_factor = 10.0_f64.powi(dscale);
        let bin_factor = 2.0_f64.powi(bscale);

        match drt {
            // Template 5.0: Simple Packing
            0 => {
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
            }
            // Template 5.2 & 5.3: Complex Packing (+ Spatial Differencing + Missing Value Management)
            2 | 3 if s5.len() >= 42 => {
                let mvm = s5[17]; // 0 = none, 1 = primary missing, 2 = primary + secondary missing
                let ng = read_be_u32(s5, 26) as usize;
                let ref_gw = s5[30] as usize;
                let wid_bits = s5[31] as usize;
                let ref_gl = read_be_u32(s5, 32) as usize;
                let len_inc = s5[36] as usize;
                let true_last_len = read_be_u32(s5, 37) as usize;
                let len_bits = s5[41] as usize;
                if wid_bits > 32 || len_bits > 32 || ng > MAX_GRID_POINTS {
                    return Err(anyhow!(
                        "Invalid GRIB2 DRT {} header (ng={} wid_bits={} len_bits={})",
                        drt,
                        ng,
                        wid_bits,
                        len_bits
                    ));
                }
                let order = if drt == 3 && s5.len() > 43 {
                    s5[42] as usize
                } else {
                    0
                };
                let extra_oct = if drt == 3 && s5.len() > 43 {
                    s5[43] as usize
                } else {
                    0
                };

                let mut pos_b = 0usize;
                let mut init_vals: Vec<i64> = Vec::with_capacity(order);
                let mut gmin: i64 = 0;

                if drt == 3
                    && extra_oct > 0
                    && extra_oct <= 8
                    && order <= 2
                    && s7.len() >= (order + 1) * extra_oct
                {
                    // WMO GRIB2 Template 7.3:
                    // Initial values h1 (and h2 for order=2) are UNSIGNED integers;
                    // ONLY gmin (minimum spatial difference) is sign-magnitude signed.
                    let read_unsigned = |chunk: &[u8]| -> i64 {
                        let mut v = 0u64;
                        for &byte in chunk {
                            v = (v << 8) | (byte as u64);
                        }
                        v as i64
                    };
                    let sign_bit = 1u64 << (8 * extra_oct - 1);
                    let mag_mask = sign_bit - 1;
                    let read_sign_mag = |chunk: &[u8]| -> i64 {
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
                        init_vals.push(read_unsigned(&s7[pos_b..pos_b + extra_oct]));
                        pos_b += extra_oct;
                    }
                    gmin = read_sign_mag(&s7[pos_b..pos_b + extra_oct]);
                    pos_b += extra_oct;
                }

                if ng == 0 || s7.len() <= pos_b {
                    vec![(ref_f / dec_factor) as f32; npts_pack]
                } else {
                    let d7 = &s7[pos_b..];
                    let mut cur_bit = 0usize;

                    // 1) Group reference values (nbits per group)
                    let mut grefs = Vec::with_capacity(ng);
                    let ref_miss1 = if nbits > 0 { (1u64 << nbits) - 1 } else { u64::MAX };
                    let ref_miss2 = if nbits > 1 { ref_miss1 - 1 } else { u64::MAX };
                    for _ in 0..ng {
                        grefs.push(unpack_bits_u64(d7, cur_bit, nbits));
                        cur_bit += nbits;
                    }
                    cur_bit = (cur_bit + 7) & !7;

                    // 2) Group widths
                    let mut gwids = Vec::with_capacity(ng);
                    for _ in 0..ng {
                        let w = ref_gw + unpack_bits_u64(d7, cur_bit, wid_bits) as usize;
                        if w > 32 {
                            return Err(anyhow!("GRIB2 group width exceeds 32 bits: {}", w));
                        }
                        gwids.push(w);
                        cur_bit += wid_bits;
                    }
                    cur_bit = (cur_bit + 7) & !7;

                    // 3) Group lengths (with cumulative OOM safety guard)
                    let mut glens = Vec::with_capacity(ng);
                    let mut total_glen = 0usize;
                    for g in 0..ng {
                        let raw = unpack_bits_u64(d7, cur_bit, len_bits) as usize;
                        cur_bit += len_bits;
                        let len = if g + 1 == ng {
                            true_last_len
                        } else {
                            ref_gl.saturating_add(raw.saturating_mul(len_inc))
                        };
                        total_glen = total_glen.saturating_add(len);
                        if total_glen > MAX_GRID_POINTS {
                            return Err(anyhow!(
                                "GRIB2 DRT {} cumulative group length exceeds cap ({})",
                                drt,
                                total_glen
                            ));
                        }
                        glens.push(len);
                    }
                    cur_bit = (cur_bit + 7) & !7;

                    // 4) Unpack group values with Missing Value Management (`mvm == 1 | 2`)
                    let mut unpacked: Vec<Option<i64>> = Vec::with_capacity(total_glen.max(npts_pack));
                    for g in 0..ng {
                        let gref = grefs[g];
                        let w = gwids[g];
                        let glen = glens[g];
                        let group_all_missing = mvm > 0
                            && nbits > 0
                            && (gref == ref_miss1 || (mvm == 2 && gref == ref_miss2));

                        if w == 0 {
                            if group_all_missing {
                                for _ in 0..glen {
                                    unpacked.push(None);
                                }
                            } else {
                                let val = gref as i64;
                                for _ in 0..glen {
                                    unpacked.push(Some(val));
                                }
                            }
                        } else {
                            let miss1 = (1u64 << w) - 1;
                            let miss2 = if w > 1 { miss1 - 1 } else { u64::MAX };
                            for _ in 0..glen {
                                let diff = unpack_bits_u64(d7, cur_bit, w);
                                cur_bit += w;
                                if mvm > 0 && (diff == miss1 || (mvm == 2 && diff == miss2)) {
                                    unpacked.push(None);
                                } else {
                                    unpacked.push(Some((gref + diff) as i64));
                                }
                            }
                        }
                    }

                    // 5) Reconstruct spatial differencing (DRT 5.3) skipping missing values
                    if drt == 3 && !init_vals.is_empty() {
                        if order == 1 {
                            let mut prev = init_vals[0];
                            let mut valid_idx = 0usize;
                            for slot in &mut unpacked {
                                if let Some(v) = slot {
                                    if valid_idx == 0 {
                                        *v = prev;
                                    } else {
                                        prev = prev.wrapping_add(*v + gmin);
                                        *v = prev;
                                    }
                                    valid_idx += 1;
                                }
                            }
                        } else if order == 2 && init_vals.len() >= 2 {
                            let mut p2 = init_vals[0];
                            let mut p1 = init_vals[1];
                            let mut valid_idx = 0usize;
                            for slot in &mut unpacked {
                                if let Some(v) = slot {
                                    if valid_idx == 0 {
                                        *v = p2;
                                    } else if valid_idx == 1 {
                                        *v = p1;
                                    } else {
                                        let cur = (*v + gmin)
                                            .wrapping_add(2i64.wrapping_mul(p1))
                                            .wrapping_sub(p2);
                                        p2 = p1;
                                        p1 = cur;
                                        *v = cur;
                                    }
                                    valid_idx += 1;
                                }
                            }
                        }
                    }

                    unpacked
                        .into_iter()
                        .map(|opt| match opt {
                            Some(v) => ((ref_f + (v as f64) * bin_factor) / dec_factor) as f32,
                            None => f32::NAN,
                        })
                        .collect()
                }
            }
            // Template 5.41: PNG Data Packing (via `image` crate with endian-safe pixel match)
            41 => {
                if nbits == 0 || s7.is_empty() {
                    vec![(ref_f / dec_factor) as f32; npts_pack]
                } else {
                    let img = image::load_from_memory_with_format(s7, image::ImageFormat::Png)
                        .map_err(|e| anyhow!("GRIB2 PNG decode failed: {}", e))?;
                    let mut out = Vec::with_capacity(npts_pack);
                    match img {
                        image::DynamicImage::ImageLuma8(buf) => {
                            let pixels = buf.as_raw();
                            let shift = if nbits < 8 { 8 - nbits } else { 0 };
                            for &px in pixels.iter().take(npts_pack) {
                                let raw = (px >> shift) as f64;
                                out.push(((ref_f + raw * bin_factor) / dec_factor) as f32);
                            }
                        }
                        image::DynamicImage::ImageLuma16(buf) => {
                            // `ImageLuma16` stores decoded 16-bit big-endian PNG samples in native u16!
                            let pixels = buf.as_raw();
                            for &px in pixels.iter().take(npts_pack) {
                                let raw = px as f64;
                                out.push(((ref_f + raw * bin_factor) / dec_factor) as f32);
                            }
                        }
                        image::DynamicImage::ImageRgb8(buf) => {
                            let raw_b = buf.as_raw();
                            for chunk in raw_b.chunks_exact(3).take(npts_pack) {
                                let v = ((chunk[0] as u64) << 16)
                                    | ((chunk[1] as u64) << 8)
                                    | (chunk[2] as u64);
                                out.push(((ref_f + (v as f64) * bin_factor) / dec_factor) as f32);
                            }
                        }
                        image::DynamicImage::ImageRgba8(buf) => {
                            let raw_b = buf.as_raw();
                            for chunk in raw_b.chunks_exact(4).take(npts_pack) {
                                let v = ((chunk[0] as u64) << 24)
                                    | ((chunk[1] as u64) << 16)
                                    | ((chunk[2] as u64) << 8)
                                    | (chunk[3] as u64);
                                out.push(((ref_f + (v as f64) * bin_factor) / dec_factor) as f32);
                            }
                        }
                        other => {
                            let raw_bytes = other.as_bytes();
                            for i in 0..npts_pack {
                                let raw = unpack_bits_u64(raw_bytes, i * nbits, nbits) as f64;
                                out.push(((ref_f + raw * bin_factor) / dec_factor) as f32);
                            }
                        }
                    }
                    out
                }
            }
            // Template 5.42: CCSDS / AEC (ECMWF Open Data IFS & AIFS)
            42 if s5.len() >= 20 => {
                if nbits == 0 || s7.is_empty() {
                    vec![(ref_f / dec_factor) as f32; npts_pack]
                } else {
                    let flags = s5[16];
                    let block_size = s5[17] as usize;
                    let rsi = read_be_u16(s5, 18) as usize;
                    let samples = decode_ccsds_aec(s7, npts_pack, nbits, block_size, rsi, flags)?;
                    samples
                        .into_iter()
                        .map(|raw| ((ref_f + (raw as f64) * bin_factor) / dec_factor) as f32)
                        .collect()
                }
            }
            _ => return Err(anyhow!("Unsupported GRIB2 DRT={}", drt)),
        }
    };

    // Expand Section 6 bitmap if present
    let expanded = if let Some(bm) = bitmap {
        if total_grid > 0 {
            let mut full = vec![f32::NAN; total_grid];
            let mut vi = 0usize;
            for (i, slot) in full.iter_mut().enumerate() {
                let b_idx = i >> 3;
                let bit = 7 - (i & 7);
                if b_idx < bm.len() && ((bm[b_idx] >> bit) & 1) != 0 {
                    if vi < vals.len() {
                        *slot = vals[vi];
                        vi += 1;
                    }
                }
            }
            full
        } else {
            vals
        }
    } else {
        vals
    };

    Ok(normalize_scan_layout(
        expanded,
        nx,
        ny,
        projection.scan_mode(),
    ))
}

#[derive(Debug, Clone)]
pub struct IdxEntry {
    pub start: u64,
    pub end: Option<u64>,
    pub var: String,
    pub level: String,
    pub fcst_info: String,
    /// Trailing colon-delimited metadata fields (`parts[6..]`), e.g. `prob >0.254`, `ens std dev`, `Total Aerosol`, `550 nm`.
    pub extra_meta: String,
    /// Sub-message ordinal when multiple `.idx` lines share the exact same byte offset (e.g., UGRD/VGRD).
    pub sub_index: usize,
}

/// Parses NOAA `.idx` inventory text, correctly preserving shared-offset multi-field GRIB2 sub-messages
/// and trailing field metadata (`extra_meta`).
pub fn parse_noaa_idx(text: &str) -> Vec<IdxEntry> {
    let mut raw_rows: Vec<(u64, String, String, String, String)> = Vec::new();
    for line in text.lines() {
        let parts: Vec<&str> = line.split(':').collect();
        if parts.len() >= 5 {
            if let Ok(off) = parts[1].trim().parse::<u64>() {
                let extra_meta = if parts.len() > 6 {
                    parts[6..]
                        .iter()
                        .map(|s| s.trim())
                        .filter(|s| !s.is_empty())
                        .collect::<Vec<_>>()
                        .join(":")
                } else {
                    String::new()
                };
                raw_rows.push((
                    off,
                    parts[3].trim().to_string(),
                    parts[4].trim().to_string(),
                    parts.get(5).copied().unwrap_or("").trim().to_string(),
                    extra_meta,
                ));
            }
        }
    }
    if raw_rows.is_empty() {
        return Vec::new();
    }

    let mut out = Vec::with_capacity(raw_rows.len());
    let mut i = 0usize;
    while i < raw_rows.len() {
        let start = raw_rows[i].0;
        // Find end of group sharing the exact same byte offset
        let mut j = i + 1;
        while j < raw_rows.len() && raw_rows[j].0 == start {
            j += 1;
        }
        let end = if j < raw_rows.len() && raw_rows[j].0 > start {
            Some(raw_rows[j].0 - 1)
        } else {
            None
        };
        for (sub_index, k) in (i..j).enumerate() {
            out.push(IdxEntry {
                start,
                end,
                var: raw_rows[k].1.clone(),
                level: raw_rows[k].2.clone(),
                fcst_info: raw_rows[k].3.clone(),
                extra_meta: raw_rows[k].4.clone(),
                sub_index,
            });
        }
        i = j;
    }
    out
}

/// Parses ECMWF Open Data `.index` newline-delimited JSON sidecars.
#[derive(Debug, Clone)]
pub struct EcmwfIndexEntry {
    pub offset: u64,
    pub length: u64,
    pub param: String,
    pub levtype: String,
    pub levelist: String,
}

pub fn parse_ecmwf_index(text: &str) -> Vec<EcmwfIndexEntry> {
    let mut out = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(trimmed) {
            let offset = v.get("_offset").and_then(|x| x.as_u64());
            let length = v.get("_length").and_then(|x| x.as_u64());
            let param = v.get("param").and_then(|x| x.as_str()).unwrap_or("");
            if let (Some(offset), Some(length)) = (offset, length) {
                if length > 0 && !param.is_empty() {
                    out.push(EcmwfIndexEntry {
                        offset,
                        length,
                        param: param.to_string(),
                        levtype: v
                            .get("levtype")
                            .and_then(|x| x.as_str())
                            .unwrap_or("")
                            .to_string(),
                        levelist: v
                            .get("levelist")
                            .and_then(|x| x.as_str())
                            .or_else(|| v.get("levelist").and_then(|x| x.as_i64()).map(|_| ""))
                            .unwrap_or("")
                            .to_string(),
                    });
                    if let Some(lv_num) = v.get("levelist").and_then(|x| x.as_i64()) {
                        if let Some(last) = out.last_mut() {
                            if last.levelist.is_empty() {
                                last.levelist = lv_num.to_string();
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

#[derive(Debug, Clone)]
pub struct ByteRangeSpec {
    pub key: String,
    pub start: u64,
    pub end: Option<u64>,
    pub sub_index: usize,
}

/// Coalesced parallel HTTP `206 Partial Content` byte-range fetcher with strict status & size validation.
/// Automatically decodes multi-field sub-messages cleanly via `sub_index`.
pub fn fetch_grib2_ranges_parallel(
    grib_url: &str,
    specs: &[ByteRangeSpec],
) -> HashMap<String, DecodedGrib2Field> {
    if specs.is_empty() {
        return HashMap::new();
    }
    let mut sorted = specs.to_vec();
    sorted.sort_by_key(|s| s.start);

    struct Chunk {
        start: u64,
        end: Option<u64>,
        items: Vec<ByteRangeSpec>,
    }
    let mut chunks: Vec<Chunk> = Vec::new();
    for item in sorted {
        let can_merge = if let Some(last) = chunks.last() {
            match (last.end, item.end) {
                (Some(le), Some(ie)) => {
                    let gap = item.start.saturating_sub(le);
                    let merged_end = le.max(ie);
                    gap <= 384 * 1024 && merged_end.saturating_sub(last.start) <= 8 * 1024 * 1024
                }
                _ => false,
            }
        } else {
            false
        };
        if can_merge {
            let last = chunks.last_mut().unwrap();
            if let (Some(le), Some(ie)) = (last.end, item.end) {
                last.end = Some(le.max(ie));
            }
            last.items.push(item);
        } else {
            chunks.push(Chunk {
                start: item.start,
                end: item.end,
                items: vec![item],
            });
        }
    }

    let agent = cache::http_client_bulk();
    let per_chunk: Vec<Vec<(String, DecodedGrib2Field)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = chunks
            .into_iter()
            .map(|ch| {
                let agent = agent.clone();
                scope.spawn(move || {
                    let mut decoded = Vec::new();
                    let range_hdr = match ch.end {
                        Some(e) => format!("bytes={}-{}", ch.start, e),
                        None => format!("bytes={}-", ch.start),
                    };
                    let Ok(resp) = agent.get(grib_url).set("Range", &range_hdr).call() else {
                        return decoded;
                    };
                    // Strict HTTP 206 verification (never read a 150 MB 200 OK full GRIB2 file!)
                    if resp.status() != 206 {
                        return decoded;
                    }
                    let Ok(buf) = cache::read_bounded(resp.into_reader(), MAX_RANGE_CHUNK_BYTES)
                    else {
                        return decoded;
                    };

                    // Cache decoded sub-messages per byte slice so shared-offset sub-messages decode once
                    let mut slice_cache: HashMap<(usize, usize), Vec<DecodedGrib2Field>> =
                        HashMap::new();
                    for item in ch.items {
                        let rel_s = item.start.saturating_sub(ch.start) as usize;
                        let rel_e = match item.end {
                            Some(e) => ((e - ch.start) as usize + 1).min(buf.len()),
                            None => buf.len(),
                        };
                        if rel_s >= rel_e || rel_e > buf.len() {
                            continue;
                        }
                        let fields = slice_cache
                            .entry((rel_s, rel_e))
                            .or_insert_with(|| {
                                decode_grib2_all_fields(&buf[rel_s..rel_e]).unwrap_or_default()
                            });
                        if let Some(f) = fields.get(item.sub_index) {
                            decoded.push((item.key, f.clone()));
                        }
                    }
                    decoded
                })
            })
            .collect();
        handles
            .into_iter()
            .filter_map(|h| h.join().ok())
            .collect()
    });

    let mut out = HashMap::new();
    for v in per_chunk {
        for (k, f) in v {
            out.insert(k, f);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_unpack_bits_u64_cross_64bit_boundary_no_panic() {
        // 9 bytes: test bit_offset=5, width=60 (bit_in_byte + width = 65 > 64)
        let data = [0xFFu8; 9];
        let v = unpack_bits_u64(&data, 5, 60);
        assert_eq!(v, (1u64 << 60) - 1);

        let data2 = [0x00, 0xAA, 0x55, 0xFF, 0x01, 0x02, 0x03, 0x04, 0x80];
        let v2 = unpack_bits_u64(&data2, 7, 58);
        assert!(v2 <= (1u64 << 58) - 1);
    }

    #[test]
    fn test_drt53_unsigned_init_vals_and_missing_value_management() {
        // Build a synthetic GRIB2 DRT 5.3 order-1 message where:
        // - h1 has MSB set (e.g., 150 in 1-byte unsigned = 0x96 -> previously mis-decoded as -22!)
        // - mvm = 1 (primary missing sentinel = all 1s in 4-bit diff = 15)
        // - values: [150, 152, MISSING, 149] with gmin = -3
        let mut msg = Vec::new();
        // Sec 0 (16 bytes)
        msg.extend_from_slice(b"GRIB");
        msg.extend_from_slice(&[0, 0, 0, 2]);
        msg.extend_from_slice(&0u64.to_be_bytes()); // patched later

        // Sec 3 (Template 3.0 minimal 72 bytes -> body 67 bytes, 2x2)
        let mut s3 = vec![0u8; 67];
        s3[7..9].copy_from_slice(&0u16.to_be_bytes());
        s3[25..29].copy_from_slice(&2u32.to_be_bytes());
        s3[29..33].copy_from_slice(&2u32.to_be_bytes());
        msg.extend_from_slice(&((5 + s3.len()) as u32).to_be_bytes());
        msg.push(3);
        msg.extend_from_slice(&s3);

        // Sec 5 (DRT 5.3, body 44 bytes)
        let mut s5 = vec![0u8; 44];
        s5[0..4].copy_from_slice(&4u32.to_be_bytes()); // npts_pack
        s5[4..6].copy_from_slice(&3u16.to_be_bytes()); // DRT = 5.3
        s5[6..10].copy_from_slice(&0.0_f32.to_be_bytes()); // ref = 0
        s5[10..12].copy_from_slice(&0u16.to_be_bytes()); // bscale = 0
        s5[12..14].copy_from_slice(&0u16.to_be_bytes()); // dscale = 0
        s5[14] = 8; // nbits for group ref
        s5[17] = 1; // MVM = 1 (primary missing)
        s5[26..30].copy_from_slice(&1u32.to_be_bytes()); // ng = 1
        s5[30] = 4; // ref_gw = 4
        s5[31] = 0; // wid_bits = 0
        s5[32..36].copy_from_slice(&4u32.to_be_bytes()); // ref_gl = 4
        s5[36] = 1;
        s5[37..41].copy_from_slice(&4u32.to_be_bytes()); // true_last_len = 4
        s5[41] = 0; // len_bits = 0
        s5[42] = 1; // order = 1
        s5[43] = 1; // extra_oct = 1 byte
        msg.extend_from_slice(&((5 + s5.len()) as u32).to_be_bytes());
        msg.push(5);
        msg.extend_from_slice(&s5);

        // Sec 7 body:
        // extra_oct=1: h1=150 (0x96 unsigned!), gmin=-3 (sign-mag 0x83)
        // grefs (1 group * 8 bits): 0
        // gwids: 0 bits, glens: 0 bits
        // 4 diffs of 4 bits each:
        //   slot 0: dummy 0 (overwritten by h1=150)
        //   slot 1: +2 -> stored diff = 2 - (-3) = 5
        //   slot 2: MISSING -> all-1s = 15 (0xF)
        //   slot 3: -3 -> stored diff = -3 - (-3) = 0 -> prev(152) + (0 + -3) = 149!
        let s7 = vec![
            0x96u8, // h1 = 150 unsigned!
            0x83u8, // gmin = -3 sign-magnitude
            0x00u8, // gref[0] = 0
            (0u8 << 4) | 5u8, // slot 0 = 0, slot 1 = 5
            (15u8 << 4) | 0u8, // slot 2 = MISSING (15), slot 3 = 0
        ];
        msg.extend_from_slice(&((5 + s7.len()) as u32).to_be_bytes());
        msg.push(7);
        msg.extend_from_slice(&s7);

        msg.extend_from_slice(b"7777");
        let total = msg.len() as u64;
        msg[8..16].copy_from_slice(&total.to_be_bytes());

        let (nx, ny, vals) = decode_grib2_message(&msg).expect("DRT 5.3 decode");
        assert_eq!((nx, ny), (2, 2));
        assert!((vals[0] - 150.0).abs() < 1e-4, "h1 must decode unsigned 150, got {}", vals[0]);
        assert!((vals[1] - 152.0).abs() < 1e-4, "slot 1 expected 152, got {}", vals[1]);
        assert!(vals[2].is_nan(), "slot 2 must be NaN missing sentinel, got {}", vals[2]);
        assert!((vals[3] - 149.0).abs() < 1e-4, "slot 3 expected 149 skipping NaN, got {}", vals[3]);
    }

    #[test]
    fn test_parse_noaa_idx_shared_offset_submessages() {
        let idx = "\
1:0:d=2026120300:TMP:2 m above ground:1 hour fcst:
2:1000:d=2026120300:UGRD:10 m above ground:1 hour fcst:
3:1000:d=2026120300:VGRD:10 m above ground:1 hour fcst:
4:2500:d=2026120300:AOTK:entire atmosphere (considered as a single layer):1 hour fcst:
";
        let entries = parse_noaa_idx(idx);
        assert_eq!(entries.len(), 4);
        assert_eq!(entries[1].start, 1000);
        assert_eq!(entries[1].end, Some(2499));
        assert_eq!(entries[1].sub_index, 0);
        assert_eq!(entries[2].start, 1000);
        assert_eq!(entries[2].end, Some(2499));
        assert_eq!(entries[2].sub_index, 1);
        assert_eq!(entries[3].end, None);
    }

    #[test]
    fn test_parse_ecmwf_index_ndjson() {
        let txt = r#"{"param": "lcc", "levtype": "sfc", "_offset": 12000, "_length": 45000}
{"param": "r", "levtype": "pl", "levelist": 850, "_offset": 57000, "_length": 31000}
"#;
        let entries = parse_ecmwf_index(txt);
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].param, "lcc");
        assert_eq!(entries[0].offset, 12000);
        assert_eq!(entries[1].levelist, "850");
    }

    #[test]
    fn test_parse_noaa_idx_extra_meta() {
        let idx = "\
1:0:d=2026120900:APCP:surface:1-7 hour acc fcst:prob >0.254:
2:500:d=2026120900:APCP:surface:0-1 hour acc fcst:
3:1000:d=2026120900:AOTK:entire atmosphere:3 hour fcst:Total Aerosol:550 nm:
";
        let entries = parse_noaa_idx(idx);
        assert_eq!(entries.len(), 3);
        assert_eq!(entries[0].extra_meta, "prob >0.254");
        assert_eq!(entries[1].extra_meta, "");
        assert_eq!(entries[2].extra_meta, "Total Aerosol:550 nm");
    }

    #[test]
    fn test_ccsds_aec_ros_5_blocks_and_ref_before_ext_and_se_dummy_zero() {
        // Test 1: 8-bit preprocessed stream with RSI=8, block_size=8, flags=0x08 (DATA_PREPROCESS).
        // First block is reference block with zero-block run of 5 blocks (zeros == 5 -> NOT ROS because ROS is 5 zeros + 1?
        // Wait: in CCSDS 121.0-B-3, 1->1, 01->2, 001->3, 0001->4, 00001->ROS, 000001->5, 0000001->6!
        // So 5 zeros + 1 (`000001`) MUST decode as 5 zero-blocks, NOT 6!
        // And id_bits=3 for nbits=8 -> id=000 (zero/SE), ext=0 (zero-block), then ref_sample (8 bits) = 42,
        // then unary code for 5 blocks = 5 zeros + 1 (`000001`).
        // With preproc (flags=0x08), 5 zero blocks of 8 samples each = 40 samples all equal to ref_sample=42!
        let mut bits: Vec<u8> = Vec::new();
        let push_bits = |buf: &mut Vec<u8>, val: u64, n: usize| {
            for k in (0..n).rev() {
                buf.push(((val >> k) & 1) as u8);
            }
        };
        push_bits(&mut bits, 0, 3); // id = 0
        push_bits(&mut bits, 0, 1); // ext = 0 (zero-block) — comes BEFORE ref sample!
        push_bits(&mut bits, 42, 8); // ref sample = 42
        push_bits(&mut bits, 0b000001, 6); // 5 zeros + 1 => 5 zero-blocks
        let mut bytes = vec![0u8; (bits.len() + 7) / 8];
        for (i, b) in bits.iter().enumerate() {
            bytes[i / 8] |= b << (7 - (i % 8));
        }
        let out = decode_ccsds_aec(&bytes, 40, 8, 8, 8, 0x08).expect("CCSDS zero-block decode");
        assert_eq!(out.len(), 40);
        assert!(out.iter().all(|&v| v == 42), "all 40 samples must be 42, got {:?}", &out[..8]);

        // Test 2: Second-Extension on a 1-block RSI with block_size=8 and nbits=8, preproc=0x08.
        // Remaining mapped deltas after ref sample = 7 (odd!), so CCSDS prepends a dummy 0 pair partner:
        // pairs = [(0, d1), (d2, d3), (d4, d5), (d6, d7)].
        // Choose d1=1, d2=0, d3=0, d4=0, d5=0, d6=0, d7=0:
        //   pair 0 = (0, 1): s=1, m = 1*2/2 + 1 = 2 -> unary `001`
        //   pairs 1..3 = (0, 0): s=0, m = 0 -> unary `1` each.
        // Mapped delta 1 -> signed delta = -1 (unmap_delta(1) = -1), so sample[0]=10, sample[1..8]=9!
        let mut bits2: Vec<u8> = Vec::new();
        push_bits(&mut bits2, 0, 3); // id = 0
        push_bits(&mut bits2, 1, 1); // ext = 1 (Second Extension) BEFORE ref sample
        push_bits(&mut bits2, 10, 8); // ref sample = 10
        push_bits(&mut bits2, 0b001, 3); // m=2 -> (0, 1) -> skip dummy 0, emit d1=1
        push_bits(&mut bits2, 1, 1); // (0, 0)
        push_bits(&mut bits2, 1, 1); // (0, 0)
        push_bits(&mut bits2, 1, 1); // (0, 0)
        let mut bytes2 = vec![0u8; (bits2.len() + 7) / 8];
        for (i, b) in bits2.iter().enumerate() {
            bytes2[i / 8] |= b << (7 - (i % 8));
        }
        let out2 = decode_ccsds_aec(&bytes2, 8, 8, 8, 1, 0x08).expect("CCSDS SE decode");
        assert_eq!(out2, vec![10, 9, 9, 9, 9, 9, 9, 9]);
    }

    #[test]
    fn test_rotated_latlon_mercator_and_periodic_seam_wrap() {
        // Template 3.10 Mercator roundtrip
        let merc = GridProjection::Mercator {
            nx: 100,
            ny: 100,
            lat1_deg: 20.0,
            lon1_deg: -130.0,
            lad_deg: 30.0,
            dx_m: 10_000.0,
            dy_m: 10_000.0,
            earth_radius_m: 6_371_229.0,
            scan_mode: 0x40,
        };
        let (gi, gj) = merc.latlon_to_ij(20.0, -130.0).expect("merc origin");
        assert!(gi.abs() < 1e-4 && gj.abs() < 1e-4);
        let (gi2, gj2) = merc.latlon_to_ij(21.0, -129.0).expect("merc offset");
        assert!(gi2 > 5.0 && gj2 > 5.0);

        // Template 3.1 RotatedLatLon identity when south pole = (-90, 0)
        let rot = GridProjection::RotatedLatLon {
            nx: 36,
            ny: 18,
            lat1_deg: -45.0,
            lon1_deg: -90.0,
            lat2_deg: 40.0,
            lon2_deg: 85.0,
            di_deg: 5.0,
            dj_deg: 5.0,
            south_pole_lat_deg: -90.0,
            south_pole_lon_deg: 0.0,
            angle_rot_deg: 0.0,
            scan_mode: 0x40,
        };
        let (ri, rj) = rot.latlon_to_ij(-40.0, -85.0).expect("rot identity");
        assert!((ri - 1.0).abs() < 1e-3 && (rj - 1.0).abs() < 1e-3, "got ({}, {})", ri, rj);

        // Periodic longitude seam wrap on global 0.25° grid (nx=1440, lon1=0.0, di=0.25)
        let global = GridProjection::LatLon {
            nx: 1440,
            ny: 3,
            lat1_deg: 1.0,
            lon1_deg: 0.0,
            lat2_deg: -1.0,
            lon2_deg: 359.75,
            di_deg: 0.25,
            dj_deg: 1.0,
            scan_mode: 0x00,
        };
        assert!(global.is_periodic_lon());
        let mut grid = vec![0.0_f32; 1440 * 3];
        // Set col 1439 (359.75°E) = 10.0 and col 0 (0.0°E) = 20.0 on row 1 (lat=0.0)
        grid[1 * 1440 + 1439] = 10.0;
        grid[1 * 1440 + 0] = 20.0;
        let v = sample_grid_bilinear_periodic_x(&grid, 1440, 3, 1439.5, 1.0).unwrap();
        assert!((v - 15.0).abs() < 1e-4, "expected 15.0 across 359.875°E seam, got {}", v);
    }

    #[test]
    fn test_normalize_scan_layout_boustrophedonic_and_col_major() {
        // 3x2 row-major alternating: row 0 = [1,2,3], row 1 stored reversed = [6,5,4] -> normalized [4,5,6]
        let alt = normalize_scan_layout(vec![1.0, 2.0, 3.0, 6.0, 5.0, 4.0], 3, 2, 0x10);
        assert_eq!(alt, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

        // 3x2 column-major: col0=[1,4], col1=[2,5], col2=[3,6] -> row-major [1,2,3,4,5,6]
        let col = normalize_scan_layout(vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0], 3, 2, 0x20);
        assert_eq!(col, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }
}
