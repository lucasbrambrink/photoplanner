//! Live NOAA GOES-18 (West) & GOES-19 (East) Satellite Nowcasting (`0–3.5 hr` Horizon Gate Fusion).
//!
//! Zero-key, pure-Rust real-time geostationary satellite cloud retrieval using Iowa Environmental
//! Mesonet (IEM) NOAA GOES-R Web Mercator XYZ tiles (`z=6`, ~2 km/px native ABI IR resolution):
//! - **Band 13 (`ch13`, 10.3 µm Clean Longwave IR)**: 24/7 cloud-top brightness temperature `T_10.3`,
//!   calibrated against the location's 8-level NWP temperature sounding (`925..250 hPa`) to infer
//!   physical cloud-top altitude (m ASL) and separate Low Marine Stratus vs Mid Altocumulus vs High Cirrus.
//! - **Band 7 (`ch07`, 3.9 µm Shortwave IR)**: Nighttime/twilight marine fog & low-stratus detector
//!   via Brightness Temperature Difference (`BTD = T_10.3 - T_3.9`).
//! - **Band 2 (`ch02`, 0.64 µm Red Visible)**: Daytime optical thickness & thin coastal fog albedo
//!   (normalized by solar elevation).
//! - **Semi-Lagrangian Advection & 2-Frame Optical Flow**: Tracks cloud drift across cached 5-min scans
//!   blended with NWP steering winds to project offshore cloud/clearing edges `0..3.5 hr` ahead into
//!   golden hour and fuse continuously into `ProbabilisticForecast` (`p10 / p50 / p90`) & 3D clouds!

use crate::open_meteo::TroposphericLevel;
use crate::troposphere::CANONICAL_LIGHT_GATES_KM;
use chrono::{DateTime, Utc};
use image::RgbaImage;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Grid dimension for the local `±180 km` decoded GOES satellite patch (`~2.81 km/cell`).
pub const GOES_GRID_DIM: usize = 128;
/// Half-span of the local satellite radar patch in kilometers (`360 × 360 km` total box).
pub const GOES_HALF_SPAN_KM: f32 = 180.0;
/// Web Mercator zoom level matching native GOES ABI 2 km IR resolution (`~1.93 km/px` at 38°N).
const GOES_TILE_ZOOM: u32 = 6;
/// Effective Earth radius with atmospheric refraction for curved-Earth horizon ray altitudes.
const EFFECTIVE_EARTH_RADIUS_M: f32 = 6_371_000.0 / (1.0 - 0.13);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GoesSatellite {
    /// Operational GOES-West (`137.2° W`, covers Pacific + Western US, `lon < -104°`)
    Goes18West,
    /// Operational GOES-East (`75.2° W`, covers Central + Eastern US + Atlantic, `lon >= -104°`)
    Goes19East,
}

impl GoesSatellite {
    /// Selects the optimal CONUS GOES satellite, returning `None` outside CONUS coverage.
    pub fn for_location(lat: f64, lon: f64) -> Option<Self> {
        if !(18.0..=56.0).contains(&lat) || !(-136.0..=-60.0).contains(&lon) {
            return None;
        }
        if lon < -104.0 {
            Some(Self::Goes18West)
        } else {
            Some(Self::Goes19East)
        }
    }

    pub fn short_name(self) -> &'static str {
        match self {
            Self::Goes18West => "GOES-18",
            Self::Goes19East => "GOES-19",
        }
    }

    pub fn iem_layer_prefix(self) -> &'static str {
        match self {
            Self::Goes18West => "goes_west_conus",
            Self::Goes19East => "goes_east_conus",
        }
    }

    pub fn cache_code(self) -> &'static str {
        match self {
            Self::Goes18West => "g18w",
            Self::Goes19East => "g19e",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GoesCorridorSample {
    pub distance_km: f32,
    pub lat: f64,
    pub lon: f64,
    pub cloud_top_temp_c: f32,
    pub cloud_top_alt_m: f32,
    /// Low marine stratus / coastal fog fraction (`0..1`)
    pub low_cloud_frac: f32,
    /// Mid-level altocumulus / altostratus fraction (`0..1`)
    pub mid_cloud_frac: f32,
    /// Upper-tropospheric cirrus / anvil fraction (`0..1`)
    pub high_cloud_frac: f32,
    /// Combined physical optical opacity (`0..1`)
    pub optical_opacity: f32,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct GoesMotionVector {
    /// Eastward cloud velocity (`m/s`, positive = moving East)
    pub east_ms: f32,
    /// Northward cloud velocity (`m/s`, positive = moving North)
    pub north_ms: f32,
    pub speed_mph: f32,
    /// Meteorological direction clouds are coming FROM (`deg`, 270° = from West)
    pub direction_from_deg: f32,
    /// True when calibrated via 2-frame satellite block-matching optical flow
    pub used_optical_flow: bool,
}

/// Compact decoded `128 × 128` local satellite cloud field (`±180 km` around target)
/// kept in memory on `GoesNowcastReport` so scrubbing hours re-advects in `< 0.05 ms`!
#[derive(Debug, Clone, Default)]
pub struct GoesDecodedField {
    pub dim: usize,
    pub half_span_km: f32,
    pub low: Vec<f32>,
    pub mid: Vec<f32>,
    pub high: Vec<f32>,
    pub opacity: Vec<f32>,
    pub temp_c: Vec<f32>,
    pub alt_m: Vec<f32>,
}

impl GoesDecodedField {
    /// Bilinearly samples `(low, mid, high, opacity, temp_c, alt_m)` at local offset `(east_km, north_km)`.
    pub fn sample_en(&self, east_km: f32, north_km: f32) -> (f32, f32, f32, f32, f32, f32) {
        if self.dim < 2 || self.low.len() < self.dim * self.dim {
            return (0.0, 0.0, 0.0, 0.0, 15.0, 0.0);
        }
        let d = self.dim as f32;
        let u = ((east_km + self.half_span_km) / (2.0 * self.half_span_km)).clamp(0.0, 1.0);
        // Row 0 = +north_km (North top), row dim-1 = -north_km (South bottom)
        let v = ((self.half_span_km - north_km) / (2.0 * self.half_span_km)).clamp(0.0, 1.0);
        let fx = u * (d - 1.0);
        let fy = v * (d - 1.0);
        let x0 = (fx.floor() as usize).min(self.dim - 1);
        let y0 = (fy.floor() as usize).min(self.dim - 1);
        let x1 = (x0 + 1).min(self.dim - 1);
        let y1 = (y0 + 1).min(self.dim - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;

        let bilerp = |arr: &[f32]| -> f32 {
            let a = arr[y0 * self.dim + x0];
            let b = arr[y0 * self.dim + x1];
            let c = arr[y1 * self.dim + x0];
            let e = arr[y1 * self.dim + x1];
            let top = a + (b - a) * tx;
            let bot = c + (e - c) * tx;
            top + (bot - top) * ty
        };

        (
            bilerp(&self.low),
            bilerp(&self.mid),
            bilerp(&self.high),
            bilerp(&self.opacity),
            bilerp(&self.temp_c),
            bilerp(&self.alt_m),
        )
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GoesNowcastReport {
    pub satellite: GoesSatellite,
    pub scan_utc_iso: String,
    pub scan_unix_secs: i64,
    pub scan_age_minutes: u32,
    pub origin_lat: f64,
    pub origin_lon: f64,
    pub solar_azimuth_deg: f64,
    pub solar_elevation_deg: f64,
    /// Observed overhead (`0..12 km`) cloud fractions at target hour (`%`, `0..100`)
    pub overhead_low_pct: f32,
    pub overhead_mid_pct: f32,
    pub overhead_high_pct: f32,
    /// Observed corridor (`0..140 km` along solar azimuth) at `T_now`
    pub corridor_now: Vec<GoesCorridorSample>,
    /// Semi-Lagrangian advected corridor projected to `lead_hours` ahead
    pub corridor_advected: Vec<GoesCorridorSample>,
    /// Effective satellite-observed horizon light-gate transmittance (`0..100%`) at `lead_hours`
    pub gate_transmittance_pct: f32,
    /// Distance (km) along solar azimuth to sharpest offshore cloud or clearing edge
    pub cloud_edge_distance_km: Option<f32>,
    /// `Some(true)` if clear air is advancing toward the target; `Some(false)` if cloud wall is advancing
    pub clearing_approaching: Option<bool>,
    /// Estimated minutes until the offshore cloud/clearing edge arrives at target
    pub edge_eta_minutes: Option<i32>,
    pub motion: GoesMotionVector,
    /// Lead time (`target_utc - scan_utc`) in hours
    pub lead_hours: f32,
    /// Time-decaying Bayesian fusion weight (`0.0 ..= 0.80`)
    pub fusion_weight: f32,
    /// Plain-English photographer callout summarizing what GOES sees offshore
    pub summary_line: String,
    /// Compact `128 × 128` RGBA8 live satellite radar map (`±180 km`) for HUD overlay
    #[serde(skip)]
    pub radar_rgba: Vec<u8>,
    #[serde(skip)]
    pub radar_dim: u32,
    #[serde(skip)]
    pub decoded_field: Option<GoesDecodedField>,
}

/// Smooth time-decaying Bayesian trust weight `w_sat(Δt)` for geostationary satellite nowcasting:
/// - `Δt = 0h`: `0.80` (direct live observation)
/// - `Δt = 1h`: `~0.64`
/// - `Δt = 2h`: `~0.44`
/// - `Δt = 3h`: `~0.25`
/// - `|Δt| > 4.5h`: `0.00` (clean handoff to pure 4-model NWP ensemble)
pub fn satellite_fusion_weight(lead_hours: f32) -> f32 {
    let dt = lead_hours.abs();
    if dt > 4.5 {
        return 0.0;
    }
    let w = 0.80 * (-(dt / 2.65).powf(1.55)).exp();
    // Smooth fade to exact zero between 3.8h and 4.5h
    let tail = if dt > 3.8 {
        (1.0 - (dt - 3.8) / 0.7).clamp(0.0, 1.0)
    } else {
        1.0
    };
    (w * tail).clamp(0.0, 0.80)
}

/// Converts IEM Band-13 Clean Longwave IR (`10.3 µm`) RGBA pixel into cloud-top brightness temp (°C).
///
/// IEM's `ch13` tile uses the standard NWS/AWIPS IR enhancement curve:
/// - Warm/moderate range (`+40°C` down to `-30°C`): grayscale `0` (hot/black) → `255` (cold/white)
/// - Cold convective/cirrus range (`-30°C` down to `-80°C`): color-enhanced blue → cyan → green → yellow → red → magenta
pub fn decode_iem_ch13_temp_c(rgb: [u8; 3]) -> f32 {
    let [r, g, b] = rgb;
    let max_c = r.max(g).max(b);
    let min_c = r.min(g).min(b);
    let chroma = max_c - min_c;

    if chroma <= 16 {
        let luma = (0.299 * r as f32 + 0.587 * g as f32 + 0.114 * b as f32).clamp(0.0, 255.0);
        // Pure white [250..255] in AWIPS/IEM IR LUTs represents coldest overshooting cirrus/anvil tops (-76°C),
        // not warm -30°C mid-clouds.
        if luma >= 250.0 {
            -76.0
        } else {
            40.0 - (luma / 255.0) * 70.0
        }
    } else if b >= r && b >= g {
        // Blue -> Cyan (-31°C .. -48°C): higher green = colder cyan
        let frac = (g as f32 / 255.0).clamp(0.0, 1.0);
        -31.0 - frac * 17.0
    } else if g >= r && g >= b {
        // Cyan/Green -> Yellow (-48°C .. -58°C): higher red = colder yellow
        let frac = (r as f32 / 255.0).clamp(0.0, 1.0);
        -48.0 - frac * 10.0
    } else if r >= g && r >= b && b < 110 {
        // Yellow -> Orange -> Deep Red (-58°C .. -70°C): lower green = colder red
        let frac = (1.0 - g as f32 / 255.0).clamp(0.0, 1.0);
        -58.0 - frac * 12.0
    } else {
        // Magenta / Violet overshooting tops (-70°C .. -80°C)
        -74.0
    }
}

/// Decodes IEM Band-7 (`3.9 µm` Shortwave IR) grayscale pixel into brightness temp (°C).
pub fn decode_iem_ch07_temp_c(rgb: [u8; 3]) -> f32 {
    let luma = (0.299 * rgb[0] as f32 + 0.587 * rgb[1] as f32 + 0.114 * rgb[2] as f32).clamp(0.0, 255.0);
    40.0 - (luma / 255.0) * 70.0
}

/// Estimates cloud-top altitude (m ASL) from `T_10.3` (°C) using the real 8-level NWP sounding
/// (`925..250 hPa`), handling marine thermal inversions cleanly and falling back to standard
/// atmospheric lapse rate (`6.5°C / km`) when unavailable.
pub fn temp_to_altitude_m(
    temp_c: f32,
    surface_temp_c: f32,
    surface_elev_m: f32,
    sounding: &[TroposphericLevel],
) -> f32 {
    if sounding.len() >= 2 {
        let mut sorted = sounding.to_vec();
        sorted.sort_by(|a, b| a.altitude_asl_m.total_cmp(&b.altitude_asl_m));
        if temp_c >= sorted[0].temp_c {
            let diff = (surface_temp_c - temp_c).max(0.0);
            return (surface_elev_m + diff / 0.0065).clamp(0.0, sorted[0].altitude_asl_m);
        }
        for pair in sorted.windows(2) {
            let a = pair[0];
            let b = pair[1];
            let hi_t = a.temp_c.max(b.temp_c);
            let lo_t = a.temp_c.min(b.temp_c);
            if temp_c <= hi_t && temp_c >= lo_t {
                let dt = (hi_t - lo_t).max(0.5);
                let frac = ((a.temp_c - temp_c).abs() / dt).clamp(0.0, 1.0);
                return a.altitude_asl_m + frac * (b.altitude_asl_m - a.altitude_asl_m);
            }
        }
        let top = sorted[sorted.len() - 1];
        if temp_c < top.temp_c {
            let extra_m = ((top.temp_c - temp_c) / 0.0065).min(4500.0);
            return (top.altitude_asl_m + extra_m).clamp(0.0, 14_000.0);
        }
    }
    let dt = (surface_temp_c - temp_c).max(0.0);
    (surface_elev_m + dt / 0.0065).clamp(0.0, 13_500.0)
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-5)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Physically classifies a single multi-channel GOES pixel (`ch13`, optional `ch07`, optional `ch02`)
/// into `(low_frac, mid_frac, high_frac, total_opacity, cloud_top_temp_c, cloud_top_alt_m)`.
pub fn classify_goes_pixel(
    ch13_rgb: [u8; 3],
    ch07_rgb: Option<[u8; 3]>,
    ch02_rgb: Option<[u8; 3]>,
    sun_el_deg: f32,
    surface_temp_c: f32,
    surface_elev_m: f32,
    sounding: &[TroposphericLevel],
) -> (f32, f32, f32, f32, f32, f32) {
    let t13 = decode_iem_ch13_temp_c(ch13_rgb);
    let alt_m = temp_to_altitude_m(t13, surface_temp_c, surface_elev_m, sounding);

    // 1. IR thermal contrast against expected clear-sky surface temperature
    let cooling_c = (surface_temp_c - t13).max(0.0);
    let ir_cloud = smoothstep(4.5, 16.5, cooling_c);

    // 2. Band-7 vs Band-13 Fog / Marine Stratus BTD with SMOOTH twilight solar-contamination ramp:
    // 3.9 µm solar reflection begins contaminating BTD once sun_el > 0°, so taper smoothly over -2°..+4.5°.
    let btd_night_w = 1.0 - smoothstep(-2.0, 4.5, sun_el_deg);
    let fog_btd_cloud = if btd_night_w > 0.02 {
        if let Some(rgb7) = ch07_rgb {
            let t07 = decode_iem_ch07_temp_c(rgb7);
            let btd = t13 - t07;
            smoothstep(1.8, 6.2, btd)
                * (1.0 - smoothstep(2600.0, 4200.0, alt_m))
                * btd_night_w
        } else {
            0.0
        }
    } else {
        0.0
    };

    // 3. Daytime Band-2 Visible Red Albedo (`0.64 µm`) with SMOOTH dawn/dusk ramp (+3°..+10°)
    // and snowpack/glacier masking: cold high-alpine terrain (`elev > 1500m && T_sfc < 3.5°C`)
    // has snow albedo 0.50–0.88 that must NOT be misclassified as marine stratus when IR shows clear ground!
    let vis_day_w = smoothstep(3.0, 10.0, sun_el_deg);
    let likely_snowpack_surface = surface_elev_m > 1500.0 && surface_temp_c < 3.5;
    let vis_cloud = if vis_day_w > 0.02 && !(likely_snowpack_surface && ir_cloud < 0.18) {
        if let Some(rgb2) = ch02_rgb {
            let luma = (0.299 * rgb2[0] as f32 + 0.587 * rgb2[1] as f32 + 0.114 * rgb2[2] as f32) / 255.0;
            let mu0 = sun_el_deg.to_radians().sin().clamp(0.16, 1.0);
            let norm_albedo = (luma / mu0.powf(0.45)).clamp(0.0, 1.0);
            let snow_guard = if likely_snowpack_surface { 0.48 } else { 0.32 };
            smoothstep(snow_guard, 0.68, norm_albedo) * vis_day_w
        } else {
            0.0
        }
    } else {
        0.0
    };

    let total_opacity = ir_cloud.max(fog_btd_cloud * 0.92).max(vis_cloud * 0.95).clamp(0.0, 1.0);
    if total_opacity < 0.04 {
        return (0.0, 0.0, 0.0, 0.0, t13, alt_m);
    }

    // Smooth vertical altitude partition relative to terrain elevation (AGL) so alpine low clouds
    // hovering above 2.5–3.5 km mountain peaks are classified as Low rather than Mid/High!
    let base_elev = surface_elev_m.clamp(0.0, 3500.0);
    let agl_m = (alt_m - base_elev).max(0.0);
    let w_low = 1.0 - smoothstep(1800.0, 3100.0, agl_m);
    let w_high = smoothstep(5400.0, 7600.0, alt_m);
    let w_mid = (1.0 - w_low - w_high).max(0.0);

    // If fog BTD or daytime visible sees bright warm clouds where IR barely cools, strongly favor Low Marine Stratus!
    let low_boost = (fog_btd_cloud.max(vis_cloud * (1.0 - ir_cloud)) * 0.90).clamp(0.0, 1.0);
    let low_f = (total_opacity * w_low).max(low_boost).clamp(0.0, 1.0);
    let mid_f = (total_opacity * w_mid).clamp(0.0, 1.0);
    let high_f = (total_opacity * w_high).clamp(0.0, 1.0);

    (low_f, mid_f, high_f, total_opacity, t13, alt_m)
}

/// Estimates 2D cloud-motion displacement `(dx_cells, dy_cells)` between `prev` and `curr`
/// `dim × dim` opacity grids via Normalized Cross-Correlation (NCC) over `±max_shift` cells.
/// Returns `Some((east_cells, north_cells, ncc_score))` when texture & correlation are strong.
pub fn estimate_optical_flow_shift(
    prev: &[f32],
    curr: &[f32],
    dim: usize,
    max_shift: isize,
) -> Option<(f32, f32, f32)> {
    if dim < 32 || prev.len() != dim * dim || curr.len() != dim * dim {
        return None;
    }
    let margin = (max_shift + 4).max(8) as usize;
    if dim <= margin * 2 + 8 {
        return None;
    }
    // Check that both frames have genuine cloud-edge texture (variance > 0.008)
    let stats = |g: &[f32]| -> (f32, f32) {
        let mut sum = 0.0_f64;
        let mut sum2 = 0.0_f64;
        let mut n = 0usize;
        for y in (margin..dim - margin).step_by(2) {
            for x in (margin..dim - margin).step_by(2) {
                let v = g[y * dim + x] as f64;
                sum += v;
                sum2 += v * v;
                n += 1;
            }
        }
        let mean = sum / (n.max(1) as f64);
        let var = (sum2 / (n.max(1) as f64) - mean * mean).max(0.0);
        (mean as f32, var as f32)
    };
    let (m_prev, v_prev) = stats(prev);
    let (m_curr, v_curr) = stats(curr);
    if v_prev < 0.006 || v_curr < 0.006 {
        return None;
    }

    let mut best_ncc = -1.0_f32;
    let mut best_dx = 0isize;
    let mut best_dy = 0isize;

    // Coarse search (step 2 pixels) then 3×3 fine refinement around the peak -> < 0.6 ms!
    let eval_ncc = |dx: isize, dy: isize| -> f32 {
        let mut num = 0.0_f64;
        let mut den_a = 0.0_f64;
        let mut den_b = 0.0_f64;
        for y in (margin..dim - margin).step_by(2) {
            let py = (y as isize - dy) as usize;
            for x in (margin..dim - margin).step_by(2) {
                let px = (x as isize - dx) as usize;
                let a = (prev[py * dim + px] - m_prev) as f64;
                let b = (curr[y * dim + x] - m_curr) as f64;
                num += a * b;
                den_a += a * a;
                den_b += b * b;
            }
        }
        let den = (den_a * den_b).sqrt();
        if den > 1e-6 {
            (num / den) as f32
        } else {
            -1.0
        }
    };

    for dy in (-max_shift..=max_shift).step_by(2) {
        for dx in (-max_shift..=max_shift).step_by(2) {
            let c = eval_ncc(dx, dy);
            if c > best_ncc {
                best_ncc = c;
                best_dx = dx;
                best_dy = dy;
            }
        }
    }
    let (c_dx, c_dy) = (best_dx, best_dy);
    for dy in (c_dy - 1).max(-max_shift)..=(c_dy + 1).min(max_shift) {
        for dx in (c_dx - 1).max(-max_shift)..=(c_dx + 1).min(max_shift) {
            let c = eval_ncc(dx, dy);
            if c > best_ncc {
                best_ncc = c;
                best_dx = dx;
                best_dy = dy;
            }
        }
    }

    if best_ncc < 0.52 {
        return None;
    }

    // Parabolic sub-pixel refinement in x and y
    let cx_l = eval_ncc((best_dx - 1).max(-max_shift), best_dy);
    let cx_r = eval_ncc((best_dx + 1).min(max_shift), best_dy);
    let sub_x = {
        let denom = 2.0 * (cx_l - 2.0 * best_ncc + cx_r);
        if denom.abs() > 1e-4 {
            ((cx_l - cx_r) / denom).clamp(-0.5, 0.5)
        } else {
            0.0
        }
    };
    let cy_u = eval_ncc(best_dx, (best_dy - 1).max(-max_shift));
    let cy_d = eval_ncc(best_dx, (best_dy + 1).min(max_shift));
    let sub_y = {
        let denom = 2.0 * (cy_u - 2.0 * best_ncc + cy_d);
        if denom.abs() > 1e-4 {
            ((cy_u - cy_d) / denom).clamp(-0.5, 0.5)
        } else {
            0.0
        }
    };

    let east_cells = best_dx as f32 + sub_x;
    // Image row increases Southward (+y = South), so Northward shift is `-dy`
    let north_cells = -(best_dy as f32 + sub_y);
    Some((east_cells, north_cells, best_ncc))
}

fn latlon_to_mercator_tile_px(lat: f64, lon: f64, zoom: u32) -> (u32, u32, u32, u32) {
    let n = (1u64 << zoom) as f64;
    let x_f = ((lon + 180.0) / 360.0 * n).clamp(0.0, n - 1e-6);
    let lat_r = lat.clamp(-85.0, 85.0).to_radians();
    let y_f = ((1.0 - (lat_r.tan() + 1.0 / lat_r.cos()).ln() / std::f64::consts::PI) * 0.5 * n)
        .clamp(0.0, n - 1e-6);
    let tx = x_f.floor() as u32;
    let ty = y_f.floor() as u32;
    let px = ((x_f - tx as f64) * 256.0).floor().clamp(0.0, 255.0) as u32;
    let py = ((y_f - ty as f64) * 256.0).floor().clamp(0.0, 255.0) as u32;
    (tx, ty, px, py)
}

fn offset_km_to_latlon(lat: f64, lon: f64, east_km: f64, north_km: f64) -> (f64, f64) {
    let dlat = north_km / 111.32;
    let cos_lat = lat.to_radians().cos().abs().max(0.15);
    let dlon = east_km / (111.32 * cos_lat);
    ((lat + dlat).clamp(-85.0, 85.0), (lon + dlon).clamp(-179.9, 179.9))
}

fn fetch_or_load_goes_tile(
    sat: GoesSatellite,
    channel: &str,
    tx: u32,
    ty: u32,
    bucket_5m: i64,
    cache_dir: &Path,
) -> Option<RgbaImage> {
    let dir = cache_dir.join("goes").join(sat.cache_code());
    let _ = fs::create_dir_all(&dir);
    let path = dir.join(format!("{}_z{}_{}_{}_{}.png", channel, GOES_TILE_ZOOM, tx, ty, bucket_5m));

    if let Ok(bytes) = fs::read(&path) {
        if let Ok(img) = image::load_from_memory(&bytes) {
            return Some(img.to_rgba8());
        }
    }

    let url = format!(
        "https://mesonet.agron.iastate.edu/cache/tile.py/1.0.0/{}_{}/{}/{}/{}.png",
        sat.iem_layer_prefix(),
        channel,
        GOES_TILE_ZOOM,
        tx,
        ty
    );
    let resp = crate::cache::http_client().get(&url).call().ok()?;
    if resp.status() != 200 {
        return None;
    }
    let bytes = crate::cache::read_bounded(resp.into_reader(), 2 * 1024 * 1024).ok()?;
    let img = image::load_from_memory(&bytes).ok()?.to_rgba8();
    // Atomic write so concurrent tile fetches never read torn PNG files
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    if fs::write(&tmp, &bytes).is_ok() {
        if fs::rename(&tmp, &path).is_err() {
            let _ = fs::remove_file(&tmp);
        }
    }
    Some(img)
}

type TileMap = HashMap<(u32, u32), RgbaImage>;

/// Opportunistically looks for a cached `ch13` tile set from `2..=9` buckets ago (`10..45 min`)
/// so consecutive refreshes get TRUE 2-frame satellite optical flow with zero extra network calls!
fn load_previous_ch13_tiles(
    sat: GoesSatellite,
    tiles_needed: &[(u32, u32)],
    cur_bucket_5m: i64,
    cache_dir: &Path,
) -> Option<(i64, TileMap)> {
    let dir = cache_dir.join("goes").join(sat.cache_code());
    for back in 2..=9 {
        let prev_bucket = cur_bucket_5m - back;
        let mut map = HashMap::new();
        let mut all_ok = true;
        for &(tx, ty) in tiles_needed {
            let p = dir.join(format!(
                "ch13_z{}_{}_{}_{}.png",
                GOES_TILE_ZOOM, tx, ty, prev_bucket
            ));
            if let Ok(bytes) = fs::read(&p) {
                if let Ok(im) = image::load_from_memory(&bytes) {
                    map.insert((tx, ty), im.to_rgba8());
                    continue;
                }
            }
            all_ok = false;
            break;
        }
        if all_ok && !map.is_empty() {
            return Some((back * 300, map));
        }
    }
    None
}

/// Cleans up GOES tiles older than ~2 hours so the local cache never grows unbounded.
fn prune_stale_goes_tiles(cache_dir: &Path, sat: GoesSatellite) {
    let dir = cache_dir.join("goes").join(sat.cache_code());
    let Ok(entries) = fs::read_dir(&dir) else {
        return;
    };
    let cutoff = SystemTime::now()
        .checked_sub(Duration::from_secs(7200))
        .unwrap_or(UNIX_EPOCH);
    for entry in entries.flatten() {
        if let Ok(meta) = entry.metadata() {
            if let Ok(modified) = meta.modified() {
                if modified < cutoff {
                    let _ = fs::remove_file(entry.path());
                }
            }
        }
    }
}

/// Computes steering wind vector `(east_ms, north_ms)` directly from the real 8-level NWP sounding
/// (weighted 850/700/500 hPa cloud-steering layer), falling back to scaled 10m surface wind when
/// upper-air levels are unavailable.
pub(crate) fn steering_wind_ms(
    surface_wind_kmh: f64,
    surface_wind_dir_deg: f64,
    sounding: &[TroposphericLevel],
) -> (f32, f32) {
    if !sounding.is_empty() {
        let mut u_sum = 0.0_f32;
        let mut v_sum = 0.0_f32;
        let mut w_sum = 0.0_f32;
        for lvl in sounding {
            let w = match lvl.pressure_hpa {
                850 => 0.30,
                700 => 0.45,
                600 => 0.15,
                500 => 0.25,
                _ => 0.0,
            };
            if w > 0.0 && lvl.wind_east_ms.is_finite() && lvl.wind_north_ms.is_finite() {
                u_sum += lvl.wind_east_ms * w;
                v_sum += lvl.wind_north_ms * w;
                w_sum += w;
            }
        }
        if w_sum > 0.05 {
            let e = (u_sum / w_sum).clamp(-35.0, 35.0);
            let n = (v_sum / w_sum).clamp(-35.0, 35.0);
            return (e, n);
        }
    }
    // Fallback: cloud steering layer (~850–500 hPa) moves ~1.35x faster than surface 10m wind
    let base_ms = ((surface_wind_kmh / 3.6) * 1.35).clamp(1.5, 24.0);
    let to_rad = (surface_wind_dir_deg + 180.0).to_radians();
    ((base_ms * to_rad.sin()) as f32, (base_ms * to_rad.cos()) as f32)
}

struct ProjectedCorridor {
    samples: Vec<GoesCorridorSample>,
    overhead_low_pct: f32,
    overhead_mid_pct: f32,
    overhead_high_pct: f32,
    gate_trans_pct: f32,
    edge_dist_km: Option<f32>,
    clearing_approaching: Option<bool>,
    edge_eta_min: Option<i32>,
    summary_line: String,
}

/// Evaluates `GoesCorridorSample` array along `solar_azimuth_deg` (`0..140 km`) at `lead_hours`,
/// plus horizon gate transmittance, cloud-edge distance, ETA, and plain-English callout.
#[allow(clippy::too_many_arguments)]
fn project_corridor_and_edge(
    field: &GoesDecodedField,
    origin_lat: f64,
    origin_lon: f64,
    target_elev_m: f32,
    solar_azimuth_deg: f64,
    solar_elevation_deg: f64,
    motion: GoesMotionVector,
    lead_hours: f32,
    sat: GoesSatellite,
    scan_age_min: u32,
) -> ProjectedCorridor {
    let az_rad = solar_azimuth_deg.to_radians();
    let dir_e = az_rad.sin() as f32;
    let dir_n = az_rad.cos() as f32;

    // Advection shift in km over `lead_hours`
    let shift_e_km = (motion.east_ms * lead_hours * 3.6).clamp(-155.0, 155.0);
    let shift_n_km = (motion.north_ms * lead_hours * 3.6).clamp(-155.0, 155.0);

    // Sample 15 distances spanning 0..140 km (including all canonical light gates!)
    const DISTS_KM: [f32; 15] = [
        0.0, 1.0, 2.0, 5.0, 10.0, 18.0, 25.0, 38.0, 50.0, 68.0, 85.0, 100.0, 115.0, 128.0, 140.0,
    ];
    let mut samples = Vec::with_capacity(DISTS_KM.len());
    for &d_km in &DISTS_KM {
        let gate_e = dir_e * d_km;
        let gate_n = dir_n * d_km;
        // Semi-Lagrangian back-trace: clouds arriving at `(gate_e, gate_n)` at `T + Δt`
        // started at `(gate_e - shift_e, gate_n - shift_n)` at `T_now`!
        let (low, mid, high, opac, t_c, alt_m) =
            field.sample_en(gate_e - shift_e_km, gate_n - shift_n_km);
        let (slat, slon) = offset_km_to_latlon(origin_lat, origin_lon, gate_e as f64, gate_n as f64);
        samples.push(GoesCorridorSample {
            distance_km: d_km,
            lat: slat,
            lon: slon,
            cloud_top_temp_c: t_c,
            cloud_top_alt_m: alt_m,
            low_cloud_frac: low,
            mid_cloud_frac: mid,
            high_cloud_frac: high,
            optical_opacity: opac,
        });
    }

    // Overhead (`0..10 km`) mean layer cloud fractions (%)
    let mut ov_l = 0.0_f32;
    let mut ov_m = 0.0_f32;
    let mut ov_h = 0.0_f32;
    let ov_n = 5usize; // 0, 1, 2, 5, 10 km
    for s in samples.iter().take(ov_n) {
        ov_l += s.low_cloud_frac;
        ov_m += s.mid_cloud_frac;
        ov_h += s.high_cloud_frac;
    }
    let overhead_low_pct = ((ov_l / ov_n as f32) * 100.0).clamp(0.0, 100.0);
    let overhead_mid_pct = ((ov_m / ov_n as f32) * 100.0).clamp(0.0, 100.0);
    let overhead_high_pct = ((ov_h / ov_n as f32) * 100.0).clamp(0.0, 100.0);

    // Curved-Earth solar horizon beam transmittance through the advected corridor (1..140 km)
    let eval_el = (solar_elevation_deg as f32).clamp(0.5, 45.0).to_radians();
    let tan_el = eval_el.tan();
    let mut tau_total = 0.0_f32;
    for pair in samples.windows(2) {
        let a = &pair[0];
        let b = &pair[1];
        let d_mid_km = 0.5 * (a.distance_km + b.distance_km);
        let ds_km = (b.distance_km - a.distance_km).max(0.5);
        let d_m = d_mid_km * 1000.0;
        let ray_z = target_elev_m + d_m * tan_el + (d_m * d_m) / (2.0 * EFFECTIVE_EARTH_RADIUS_M);
        if ray_z > 12_500.0 {
            continue;
        }
        let low = 0.5 * (a.low_cloud_frac + b.low_cloud_frac);
        let mid = 0.5 * (a.mid_cloud_frac + b.mid_cloud_frac);
        let high = 0.5 * (a.high_cloud_frac + b.high_cloud_frac);

        // Weight each cloud layer only where the curved solar ray actually intersects its altitude band!
        let hit_low = 1.0 - smoothstep(1800.0, 3200.0, ray_z);
        let hit_mid = smoothstep(1900.0, 3000.0, ray_z) * (1.0 - smoothstep(5500.0, 7200.0, ray_z));
        let hit_high = smoothstep(5600.0, 7400.0, ray_z) * (1.0 - smoothstep(10_800.0, 12_600.0, ray_z));
        // Weight per km along corridor (calibrated so solid low stratus over 40+ km gives tau ~ 2.5 -> ~8% trans)
        let k_ext = low * hit_low * 0.068 + mid * hit_mid * 0.036 + high * hit_high * 0.011;
        tau_total += k_ext * ds_km;
    }
    let gate_trans_pct = ((-tau_total).exp() * 100.0).clamp(2.0, 99.0);

    // Detect sharpest offshore cloud or clearing edge along `0..160 km` solar azimuth at advected `lead_hours`
    let shift_e_edge = -(motion.east_ms * lead_hours * 3.6);
    let shift_n_edge = -(motion.north_ms * lead_hours * 3.6);
    let mut edge_dist_km: Option<f32> = None;
    let mut clearing_app: Option<bool> = None;
    let mut best_grad = 0.28_f32;
    let mut prev_op = field.sample_en(shift_e_edge, shift_n_edge).3;
    for step in 1..=32 {
        let d_km = step as f32 * 5.0;
        let op = field
            .sample_en(dir_e * d_km + shift_e_edge, dir_n * d_km + shift_n_edge)
            .3;
        let diff = op - prev_op;
        if diff.abs() > best_grad {
            best_grad = diff.abs();
            edge_dist_km = Some(d_km);
            clearing_app = Some(diff < 0.0);
        }
        prev_op = op;
    }

    // Component of cloud velocity moving INWARD from the solar corridor toward the target
    let inward_ms = -(motion.east_ms * dir_e + motion.north_ms * dir_n);
    let edge_eta_min = if let Some(ed_km) = edge_dist_km {
        if inward_ms > 1.2 {
            let secs = (ed_km * 1000.0) / inward_ms;
            let mins = (secs / 60.0).round() as i32;
            if (5..=360).contains(&mins) {
                Some(mins)
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    let az_dir = crate::verdict::compass_dir(solar_azimuth_deg);
    let flow_tag = if motion.used_optical_flow {
        "sat-tracked"
    } else {
        "wind-steered"
    };
    let summary_line = match (edge_dist_km, clearing_app, edge_eta_min) {
        (Some(d), Some(true), Some(eta)) => format!(
            "{} ({}m ago): Clearing edge {:.0} km {} · arriving in ~{}m ({:.0} mph {})",
            sat.short_name(),
            scan_age_min,
            d,
            az_dir,
            eta,
            motion.speed_mph,
            flow_tag
        ),
        (Some(d), Some(false), Some(eta)) => format!(
            "{} ({}m ago): Offshore cloud bank {:.0} km {} · advancing in ~{}m ({:.0} mph {})",
            sat.short_name(),
            scan_age_min,
            d,
            az_dir,
            eta,
            motion.speed_mph,
            flow_tag
        ),
        (Some(d), Some(true), None) => format!(
            "{} ({}m ago): Horizon clearing {:.0} km {} · {:.0}% gate open ({:.0} mph {})",
            sat.short_name(),
            scan_age_min,
            d,
            az_dir,
            gate_trans_pct,
            motion.speed_mph,
            flow_tag
        ),
        (Some(d), Some(false), None) => format!(
            "{} ({}m ago): Cloud deck {:.0} km {} · {:.0}% gate open ({:.0} mph {})",
            sat.short_name(),
            scan_age_min,
            d,
            az_dir,
            gate_trans_pct,
            motion.speed_mph,
            flow_tag
        ),
        _ => {
            if gate_trans_pct >= 72.0 {
                format!(
                    "{} ({}m ago): Clear {} horizon corridor ({:.0}% open · L/M/H {:.0}/{:.0}/{:.0}%)",
                    sat.short_name(),
                    scan_age_min,
                    az_dir,
                    gate_trans_pct,
                    overhead_low_pct,
                    overhead_mid_pct,
                    overhead_high_pct
                )
            } else if overhead_low_pct >= 45.0 {
                format!(
                    "{} ({}m ago): Marine/low deck confirmed ({:.0}% low · {:.0}% {} gate)",
                    sat.short_name(),
                    scan_age_min,
                    overhead_low_pct,
                    gate_trans_pct,
                    az_dir
                )
            } else {
                format!(
                    "{} ({}m ago): {} corridor {:.0}% open · L/M/H {:.0}/{:.0}/{:.0}%",
                    sat.short_name(),
                    scan_age_min,
                    az_dir,
                    gate_trans_pct,
                    overhead_low_pct,
                    overhead_mid_pct,
                    overhead_high_pct
                )
            }
        }
    };

    ProjectedCorridor {
        samples,
        overhead_low_pct,
        overhead_mid_pct,
        overhead_high_pct,
        gate_trans_pct,
        edge_dist_km,
        clearing_approaching: clearing_app,
        edge_eta_min,
        summary_line,
    }
}

/// Builds a crisp night-mode-friendly `128 × 128` RGBA8 live satellite radar map from the decoded
/// GOES cloud field (`±180 km`) for immediate display inside the desktop HUD.
fn build_radar_rgba(field: &GoesDecodedField) -> Vec<u8> {
    let n = field.dim * field.dim;
    let mut out = vec![0u8; n * 4];
    for i in 0..n {
        let low = field.low[i];
        let mid = field.mid[i];
        let high = field.high[i];
        let op = field.opacity[i];

        // Clear sky base: deep dark slate-navy so golden solar corridor & cloud decks pop cleanly!
        let mut r = 11.0_f32;
        let mut g = 20.0_f32;
        let mut b = 36.0_f32;

        // Low marine stratus / coastal fog: cool silver-teal
        r += low * 118.0;
        g += low * 155.0;
        b += low * 168.0;

        // Mid altocumulus: bright crisp sky-blue/white
        r += mid * 155.0;
        g += mid * 178.0;
        b += mid * 212.0;

        // High cold cirrus / fire canvas: luminous violet-gold/cyan highlight!
        r += high * 220.0;
        g += high * 142.0;
        b += high * 215.0;

        // Slight overall opacity lift
        let boost = 0.72 + 0.28 * op;
        out[i * 4] = (r * boost).clamp(0.0, 255.0) as u8;
        out[i * 4 + 1] = (g * boost).clamp(0.0, 255.0) as u8;
        out[i * 4 + 2] = (b * boost).clamp(0.0, 255.0) as u8;
        out[i * 4 + 3] = 255;
    }
    out
}

impl GoesNowcastReport {
    /// Re-advects this cached GOES satellite snapshot in-memory (`< 0.05 ms`, zero network!)
    /// to any scrubbed forecast UTC timestamp and solar geometry.
    pub fn re_advect_for_time(
        &self,
        valid_utc: DateTime<Utc>,
        target_elev_m: f32,
        solar_azimuth_deg: f64,
        solar_elevation_deg: f64,
    ) -> Self {
        let lead_hours = (valid_utc.timestamp() - self.scan_unix_secs) as f32 / 3600.0;
        let fusion_weight = satellite_fusion_weight(lead_hours);
        let Some(ref field) = self.decoded_field else {
            let mut copy = self.clone();
            copy.lead_hours = lead_hours;
            copy.fusion_weight = fusion_weight;
            return copy;
        };

        let proj = project_corridor_and_edge(
            field,
            self.origin_lat,
            self.origin_lon,
            target_elev_m,
            solar_azimuth_deg,
            solar_elevation_deg,
            self.motion,
            lead_hours.clamp(-1.0, 4.5),
            self.satellite,
            self.scan_age_minutes,
        );

        let mut copy = self.clone();
        copy.solar_azimuth_deg = solar_azimuth_deg;
        copy.solar_elevation_deg = solar_elevation_deg;
        copy.overhead_low_pct = proj.overhead_low_pct;
        copy.overhead_mid_pct = proj.overhead_mid_pct;
        copy.overhead_high_pct = proj.overhead_high_pct;
        copy.corridor_advected = proj.samples;
        copy.gate_transmittance_pct = proj.gate_trans_pct;
        copy.cloud_edge_distance_km = proj.edge_dist_km;
        copy.clearing_approaching = proj.clearing_approaching;
        copy.edge_eta_minutes = proj.edge_eta_min;
        copy.lead_hours = lead_hours;
        copy.fusion_weight = fusion_weight;
        copy.summary_line = proj.summary_line;
        copy
    }

    /// Refines a GOES snapshot fetched concurrently with Tier-1 using the REAL NWP/RAOB sounding
    /// winds and surface temperature (`< 0.1 ms`, zero network!) — eliminating the previous dummy
    /// wind and empty-sounding steering error.
    #[allow(clippy::too_many_arguments)]
    pub fn refine_with_real_meteorology(
        &self,
        valid_utc: DateTime<Utc>,
        target_elev_m: f32,
        solar_azimuth_deg: f64,
        solar_elevation_deg: f64,
        surface_temp_c: f32,
        surface_wind_kmh: f64,
        surface_wind_dir_deg: f64,
        sounding: &[TroposphericLevel],
    ) -> Self {
        let mut copy = self.clone();
        let (real_e, real_n) = steering_wind_ms(surface_wind_kmh, surface_wind_dir_deg, sounding);
        let (east_ms, north_ms) = if copy.motion.used_optical_flow {
            (
                copy.motion.east_ms * 0.65 + real_e * 0.35,
                copy.motion.north_ms * 0.65 + real_n * 0.35,
            )
        } else {
            (real_e, real_n)
        };
        let spd_ms = east_ms.hypot(north_ms);
        let to_deg = east_ms.atan2(north_ms).to_degrees().rem_euclid(360.0);
        copy.motion = GoesMotionVector {
            east_ms,
            north_ms,
            speed_mph: spd_ms * 2.23694,
            direction_from_deg: (to_deg + 180.0).rem_euclid(360.0),
            used_optical_flow: copy.motion.used_optical_flow,
        };

        if let Some(ref mut field) = copy.decoded_field {
            let n = field.temp_c.len();
            let base_elev = target_elev_m.clamp(0.0, 3500.0);
            for i in 0..n {
                let t13 = field.temp_c[i];
                let alt_m = temp_to_altitude_m(t13, surface_temp_c, target_elev_m, sounding);
                let cooling_c = (surface_temp_c - t13).max(0.0);
                let ir_cloud = smoothstep(4.5, 16.5, cooling_c);
                let op = if field.opacity[i] > 0.04 {
                    ir_cloud.max(field.opacity[i] * 0.55).clamp(0.0, 1.0)
                } else {
                    ir_cloud
                };
                field.alt_m[i] = alt_m;
                field.opacity[i] = op;
                if op < 0.04 {
                    field.low[i] = 0.0;
                    field.mid[i] = 0.0;
                    field.high[i] = 0.0;
                } else {
                    let agl_m = (alt_m - base_elev).max(0.0);
                    let w_low = 1.0 - smoothstep(1800.0, 3100.0, agl_m);
                    let w_high = smoothstep(5400.0, 7600.0, alt_m);
                    let w_mid = (1.0 - w_low - w_high).max(0.0);
                    field.low[i] = (op * w_low).clamp(0.0, 1.0);
                    field.mid[i] = (op * w_mid).clamp(0.0, 1.0);
                    field.high[i] = (op * w_high).clamp(0.0, 1.0);
                }
            }
            copy.radar_rgba = build_radar_rgba(field);
        }

        copy.re_advect_for_time(valid_utc, target_elev_m, solar_azimuth_deg, solar_elevation_deg)
    }

    /// Interpolates `(low, mid, high)` cloud fractions (`0..1`) from `corridor_advected` at `dist_km`.
    pub fn sample_advected_corridor(&self, dist_km: f32) -> (f32, f32, f32) {
        if self.corridor_advected.is_empty() {
            return (
                self.overhead_low_pct * 0.01,
                self.overhead_mid_pct * 0.01,
                self.overhead_high_pct * 0.01,
            );
        }
        if dist_km <= self.corridor_advected[0].distance_km {
            let s = &self.corridor_advected[0];
            return (s.low_cloud_frac, s.mid_cloud_frac, s.high_cloud_frac);
        }
        let last = self.corridor_advected.last().unwrap();
        if dist_km >= last.distance_km {
            return (last.low_cloud_frac, last.mid_cloud_frac, last.high_cloud_frac);
        }
        for pair in self.corridor_advected.windows(2) {
            let a = &pair[0];
            let b = &pair[1];
            if dist_km >= a.distance_km && dist_km <= b.distance_km {
                let t = ((dist_km - a.distance_km) / (b.distance_km - a.distance_km).max(1e-3))
                    .clamp(0.0, 1.0);
                return (
                    a.low_cloud_frac + (b.low_cloud_frac - a.low_cloud_frac) * t,
                    a.mid_cloud_frac + (b.mid_cloud_frac - a.mid_cloud_frac) * t,
                    a.high_cloud_frac + (b.high_cloud_frac - a.high_cloud_frac) * t,
                );
            }
        }
        (last.low_cloud_frac, last.mid_cloud_frac, last.high_cloud_frac)
    }
}

/// Fetches live NOAA GOES-18 (West) or GOES-19 (East) multi-channel satellite tiles (`ch13`, `ch07`,
/// daytime `ch02`), classifies the `±180 km` cloud field using the real 8-level temperature sounding,
/// estimates motion via 2-frame optical flow + steering winds, and advects the solar horizon corridor
/// to `valid_utc` (`0..4.5 hr`). Returns `None` cleanly if outside CONUS, far in the future, or offline.
#[allow(clippy::too_many_arguments)]
pub fn fetch_goes_nowcast(
    lat: f64,
    lon: f64,
    target_elev_m: f32,
    valid_utc: DateTime<Utc>,
    solar_azimuth_deg: f64,
    solar_elevation_deg: f64,
    surface_temp_c: f32,
    surface_wind_kmh: f64,
    surface_wind_dir_deg: f64,
    sounding: &[TroposphericLevel],
    cache_dir: &Path,
) -> Option<GoesNowcastReport> {
    // In strict commercial mode, disable un-SLA'd academic IEM tiles unless explicitly opted in.
    if crate::cache::is_commercial_mode()
        && !std::env::var("PHOTOPLANNER_ALLOW_IEM_GOES")
            .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true"))
            .unwrap_or(false)
    {
        return None;
    }

    let sat = GoesSatellite::for_location(lat, lon)?;
    let now_utc = Utc::now();
    let lead_hours = (valid_utc.timestamp() - now_utc.timestamp()) as f32 / 3600.0;
    // Skip satellite fetches for dates > 18 hours away (pure NWP handles multi-day forecasts!)
    if lead_hours.abs() > 18.0 {
        return None;
    }

    let bucket_5m = now_utc.timestamp() / 300;
    let scan_unix_secs = bucket_5m * 300;
    let scan_dt = DateTime::<Utc>::from_timestamp(scan_unix_secs, 0).unwrap_or(now_utc);
    let scan_age_minutes = ((now_utc.timestamp() - scan_unix_secs).max(0) / 60) as u32;

    // Determine unique z=6 Web Mercator tiles covering the ±180 km radar box (typically 1–2 tiles!)
    let (lat_min, lon_min) = offset_km_to_latlon(lat, lon, -(GOES_HALF_SPAN_KM as f64), -(GOES_HALF_SPAN_KM as f64));
    let (lat_max, lon_max) = offset_km_to_latlon(lat, lon, GOES_HALF_SPAN_KM as f64, GOES_HALF_SPAN_KM as f64);
    let (tx0, ty0, _, _) = latlon_to_mercator_tile_px(lat_max, lon_min, GOES_TILE_ZOOM);
    let (tx1, ty1, _, _) = latlon_to_mercator_tile_px(lat_min, lon_max, GOES_TILE_ZOOM);

    let mut tiles_needed = Vec::new();
    for ty in ty0..=ty1 {
        for tx in tx0..=tx1 {
            tiles_needed.push((tx, ty));
        }
    }
    if tiles_needed.is_empty() || tiles_needed.len() > 4 {
        return None;
    }

    // Current real-time sun elevation at scan time determines whether daytime Band-2 visible is lit
    let sp_now = pp_solar::solar_position(lat, lon, now_utc);
    let use_vis = sp_now.apparent_elevation_deg > 3.0;

    // Fetch ch13, ch07, and daytime ch02 concurrently on scoped OS threads (never starves Rayon CPU pool)
    let mut jobs: Vec<(&'static str, u32, u32)> = Vec::with_capacity(tiles_needed.len() * 3);
    for &(tx, ty) in &tiles_needed {
        jobs.push(("ch13", tx, ty));
        jobs.push(("ch07", tx, ty));
        if use_vis {
            jobs.push(("ch02", tx, ty));
        }
    }

    let cache_path = PathBuf::from(cache_dir);
    let fetched: Vec<(&'static str, u32, u32, Option<RgbaImage>)> = std::thread::scope(|s| {
        let handles: Vec<_> = jobs
            .into_iter()
            .map(|(ch, tx, ty)| {
                let cp = cache_path.clone();
                s.spawn(move || {
                    let img = fetch_or_load_goes_tile(sat, ch, tx, ty, bucket_5m, &cp);
                    (ch, tx, ty, img)
                })
            })
            .collect();
        handles.into_iter().filter_map(|h| h.join().ok()).collect()
    });

    let mut ch13_map: HashMap<(u32, u32), RgbaImage> = HashMap::new();
    let mut ch07_map: HashMap<(u32, u32), RgbaImage> = HashMap::new();
    let mut ch02_map: HashMap<(u32, u32), RgbaImage> = HashMap::new();
    for (ch, tx, ty, img_opt) in fetched {
        if let Some(im) = img_opt {
            match ch {
                "ch13" => {
                    ch13_map.insert((tx, ty), im);
                }
                "ch07" => {
                    ch07_map.insert((tx, ty), im);
                }
                "ch02" => {
                    ch02_map.insert((tx, ty), im);
                }
                _ => {}
            }
        }
    }
    if ch13_map.is_empty() {
        return None;
    }

    let sample_tile = |map: &HashMap<(u32, u32), RgbaImage>, la: f64, lo: f64| -> Option<[u8; 3]> {
        let (tx, ty, px, py) = latlon_to_mercator_tile_px(la, lo, GOES_TILE_ZOOM);
        let im = map.get(&(tx, ty))?;
        let p = im.get_pixel(px.min(im.width() - 1), py.min(im.height() - 1));
        if p[3] < 16 {
            return None;
        }
        Some([p[0], p[1], p[2]])
    };

    // Decode 128×128 local multi-channel cloud field (±180 km) + matched ch13-only IR field for optical flow
    let dim = GOES_GRID_DIM;
    let mut field = GoesDecodedField {
        dim,
        half_span_km: GOES_HALF_SPAN_KM,
        low: vec![0.0; dim * dim],
        mid: vec![0.0; dim * dim],
        high: vec![0.0; dim * dim],
        opacity: vec![0.0; dim * dim],
        temp_c: vec![surface_temp_c; dim * dim],
        alt_m: vec![0.0; dim * dim],
    };
    let mut curr_ir_op = vec![0.0_f32; dim * dim];

    let sun_now_el = sp_now.apparent_elevation_deg as f32;
    for row in 0..dim {
        let north_km =
            GOES_HALF_SPAN_KM as f64 * (1.0 - 2.0 * (row as f64 / (dim - 1) as f64));
        for col in 0..dim {
            let east_km =
                GOES_HALF_SPAN_KM as f64 * (-1.0 + 2.0 * (col as f64 / (dim - 1) as f64));
            let (gla, glo) = offset_km_to_latlon(lat, lon, east_km, north_km);
            let idx = row * dim + col;
            if let Some(rgb13) = sample_tile(&ch13_map, gla, glo) {
                let rgb07 = sample_tile(&ch07_map, gla, glo);
                let rgb02 = if use_vis {
                    sample_tile(&ch02_map, gla, glo)
                } else {
                    None
                };
                let (l, m, h, op, tc, am) = classify_goes_pixel(
                    rgb13,
                    rgb07,
                    rgb02,
                    sun_now_el,
                    surface_temp_c,
                    target_elev_m,
                    sounding,
                );
                field.low[idx] = l;
                field.mid[idx] = m;
                field.high[idx] = h;
                field.opacity[idx] = op;
                field.temp_c[idx] = tc;
                field.alt_m[idx] = am;
                curr_ir_op[idx] = smoothstep(4.5, 16.5, (surface_temp_c - tc).max(0.0));
            }
        }
    }

    // Estimate cloud motion using MATCHED ch13-only IR fields AND guarding against frozen tiles
    let (mut east_ms, mut north_ms) =
        steering_wind_ms(surface_wind_kmh, surface_wind_dir_deg, sounding);
    let mut used_optical_flow = false;
    if let Some((dt_secs, prev_ch13)) =
        load_previous_ch13_tiles(sat, &tiles_needed, bucket_5m, &cache_path)
    {
        if dt_secs >= 600 {
            let mut prev_ir_op = vec![0.0_f32; dim * dim];
            let mut diff_sum = 0.0_f32;
            for row in 0..dim {
                let north_km =
                    GOES_HALF_SPAN_KM as f64 * (1.0 - 2.0 * (row as f64 / (dim - 1) as f64));
                for col in 0..dim {
                    let east_km =
                        GOES_HALF_SPAN_KM as f64 * (-1.0 + 2.0 * (col as f64 / (dim - 1) as f64));
                    let (gla, glo) = offset_km_to_latlon(lat, lon, east_km, north_km);
                    let idx = row * dim + col;
                    if let Some(rgb13) = sample_tile(&prev_ch13, gla, glo) {
                        let t13 = decode_iem_ch13_temp_c(rgb13);
                        let op = smoothstep(4.5, 16.5, (surface_temp_c - t13).max(0.0));
                        prev_ir_op[idx] = op;
                        diff_sum += (op - curr_ir_op[idx]).abs();
                    }
                }
            }
            let mean_abs_diff = diff_sum / (dim * dim) as f32;
            if mean_abs_diff > 5e-4 {
                if let Some((dx_cells, dy_cells, ncc)) =
                    estimate_optical_flow_shift(&prev_ir_op, &curr_ir_op, dim, 10)
                {
                    let km_per_cell = (2.0 * GOES_HALF_SPAN_KM) / (dim - 1) as f32;
                    let sat_e_ms = (dx_cells * km_per_cell * 1000.0) / dt_secs as f32;
                    let sat_n_ms = (dy_cells * km_per_cell * 1000.0) / dt_secs as f32;
                    let sat_spd = sat_e_ms.hypot(sat_n_ms);
                    if sat_spd <= 38.0 {
                        let w_flow = ((ncc - 0.50) * 1.8).clamp(0.35, 0.80);
                        east_ms = east_ms * (1.0 - w_flow) + sat_e_ms * w_flow;
                        north_ms = north_ms * (1.0 - w_flow) + sat_n_ms * w_flow;
                        used_optical_flow = true;
                    }
                }
            }
        }
    }

    let spd_ms = east_ms.hypot(north_ms);
    let speed_mph = spd_ms * 2.23694;
    // Meteorological FROM direction = opposite of velocity vector
    let to_deg = east_ms.atan2(north_ms).to_degrees().rem_euclid(360.0);
    let direction_from_deg = (to_deg + 180.0).rem_euclid(360.0);
    let motion = GoesMotionVector {
        east_ms,
        north_ms,
        speed_mph,
        direction_from_deg,
        used_optical_flow,
    };

    // Compute T_now corridor and advected corridor for `valid_utc`
    let proj_now = project_corridor_and_edge(
        &field,
        lat,
        lon,
        target_elev_m,
        solar_azimuth_deg,
        solar_elevation_deg,
        motion,
        0.0,
        sat,
        scan_age_minutes,
    );

    let eff_lead = (valid_utc.timestamp() - scan_unix_secs) as f32 / 3600.0;
    let fusion_weight = satellite_fusion_weight(eff_lead);
    let proj_adv = project_corridor_and_edge(
        &field,
        lat,
        lon,
        target_elev_m,
        solar_azimuth_deg,
        solar_elevation_deg,
        motion,
        eff_lead.clamp(-1.0, 4.5),
        sat,
        scan_age_minutes,
    );

    let radar_rgba = build_radar_rgba(&field);
    // Prune stale tiles occasionally without blocking
    prune_stale_goes_tiles(&cache_path, sat);

    // Silence unused import warning if canonical gates are checked only in tests/diagnostics
    let _ = CANONICAL_LIGHT_GATES_KM[0];

    Some(GoesNowcastReport {
        satellite: sat,
        scan_utc_iso: scan_dt.format("%Y-%m-%dT%H:%MZ").to_string(),
        scan_unix_secs,
        scan_age_minutes,
        origin_lat: lat,
        origin_lon: lon,
        solar_azimuth_deg,
        solar_elevation_deg,
        overhead_low_pct: proj_adv.overhead_low_pct,
        overhead_mid_pct: proj_adv.overhead_mid_pct,
        overhead_high_pct: proj_adv.overhead_high_pct,
        corridor_now: proj_now.samples,
        corridor_advected: proj_adv.samples,
        gate_transmittance_pct: proj_adv.gate_trans_pct,
        cloud_edge_distance_km: proj_adv.edge_dist_km,
        clearing_approaching: proj_adv.clearing_approaching,
        edge_eta_minutes: proj_adv.edge_eta_min,
        motion,
        lead_hours: eff_lead,
        fusion_weight,
        summary_line: proj_adv.summary_line,
        radar_rgba,
        radar_dim: dim as u32,
        decoded_field: Some(field),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_channel_ir_and_fog_classification() {
        // 1. Clear warm Pacific ocean (T13 ≈ 14°C, T07 ≈ 14°C, dark visible albedo)
        let (l_clr, m_clr, h_clr, op_clr, t_clr, _) = classify_goes_pixel(
            [95, 95, 95],       // ~14°C
            Some([95, 95, 95]), // ~14°C (BTD = 0)
            Some([34, 34, 34]), // dark ocean
            25.0,
            15.0,
            0.0,
            &[],
        );
        assert!(t_clr > 10.0 && t_clr < 18.0, "Expected ~14°C, got {}", t_clr);
        assert!(op_clr < 0.08 && l_clr < 0.08 && m_clr < 0.05 && h_clr < 0.05);

        // 2. Nighttime coastal marine fog (Karl the Fog!): T13 ≈ 11°C (barely cooler than sea),
        //    but Band 7 3.9µm reads 5°C cooler (BTD = +5°C) -> detects low stratus!
        let (l_fog, _, h_fog, op_fog, _, alt_fog) = classify_goes_pixel(
            [106, 106, 106],       // ~11°C
            Some([125, 125, 125]), // ~5.7°C -> BTD = +5.3°C!
            None,
            -4.0,
            14.0,
            0.0,
            &[],
        );
        assert!(
            l_fog > 0.65 && op_fog > 0.60,
            "Expected nighttime BTD fog detection > 0.65, got low={} op={}",
            l_fog,
            op_fog
        );
        assert!(h_fog < 0.05 && alt_fog < 1500.0);

        // 3. Cold high sunset cirrus canvas: blue/cyan color-enhanced Band 13 (~-42°C, ~8.5 km ASL!)
        let (l_ci, _, h_ci, op_ci, t_ci, alt_ci) = classify_goes_pixel(
            [0, 165, 240], // cyan cold cloud top
            None,
            None,
            4.0,
            14.0,
            0.0,
            &[],
        );
        assert!(t_ci < -35.0, "Expected cold cirrus < -35°C, got {}", t_ci);
        assert!(
            h_ci > 0.80 && l_ci < 0.10 && op_ci > 0.85 && alt_ci > 7000.0,
            "Expected high cirrus classification, got L={} H={} alt={}",
            l_ci,
            h_ci,
            alt_ci
        );
    }

    #[test]
    fn test_optical_flow_and_lagrangian_cloud_edge_advection() {
        let dim = 64usize;
        let mut prev = vec![0.0_f32; dim * dim];
        let mut curr = vec![0.0_f32; dim * dim];
        // Synthetic jagged marine-stratus edge shifting +6 cells East (+dx = 6) and +2 cells North (-dy = 2)
        for y in 0..dim {
            let wave = ((y as f32) * 0.25).sin() * 2.5;
            for x in 0..dim {
                let edge_prev = 26.0 + wave;
                prev[y * dim + x] = smoothstep(edge_prev - 2.0, edge_prev + 2.0, x as f32);
                let y_shifted = (y as f32) + 2.0;
                let wave_c = (y_shifted * 0.25).sin() * 2.5;
                curr[y * dim + x] = smoothstep(32.0 + wave_c - 2.0, 32.0 + wave_c + 2.0, x as f32);
            }
        }
        let (dx, dy, ncc) = estimate_optical_flow_shift(&prev, &curr, dim, 10)
            .expect("Expected optical flow to converge on cloud edge");
        assert!(ncc > 0.90, "Expected crisp NCC > 0.90, got {}", ncc);
        assert!(
            (dx - 6.0).abs() <= 1.0,
            "Expected ~+6.0 cell eastward drift, got {:.2}",
            dx
        );
        assert!(
            (dy - 2.0).abs() <= 1.0,
            "Expected ~+2.0 cell northward drift, got {:.2}",
            dy
        );

        // Verify semi-Lagrangian advection projects clearing edge arriving from the West (`az = 270°`)
        let mut field = GoesDecodedField {
            dim: GOES_GRID_DIM,
            half_span_km: GOES_HALF_SPAN_KM,
            low: vec![0.0; GOES_GRID_DIM * GOES_GRID_DIM],
            mid: vec![0.0; GOES_GRID_DIM * GOES_GRID_DIM],
            high: vec![0.0; GOES_GRID_DIM * GOES_GRID_DIM],
            opacity: vec![0.0; GOES_GRID_DIM * GOES_GRID_DIM],
            temp_c: vec![12.0; GOES_GRID_DIM * GOES_GRID_DIM],
            alt_m: vec![600.0; GOES_GRID_DIM * GOES_GRID_DIM],
        };
        // Cloudy over target (east_km > -40), completely CLEAR offshore west of -40 km!
        for row in 0..GOES_GRID_DIM {
            for col in 0..GOES_GRID_DIM {
                let east_km =
                    GOES_HALF_SPAN_KM * (-1.0 + 2.0 * (col as f32 / (GOES_GRID_DIM - 1) as f32));
                let cld = smoothstep(-48.0, -32.0, east_km);
                let i = row * GOES_GRID_DIM + col;
                field.low[i] = cld;
                field.opacity[i] = cld;
            }
        }
        let motion = GoesMotionVector {
            east_ms: 10.0, // 36 km/hr moving East -> clears target in ~1.1 hr!
            north_ms: 0.0,
            speed_mph: 22.4,
            direction_from_deg: 270.0,
            used_optical_flow: true,
        };
        let p_now = project_corridor_and_edge(
            &field,
            37.82,
            -122.48,
            20.0,
            270.0,
            6.0,
            motion,
            0.0,
            GoesSatellite::Goes18West,
            3,
        );
        let p_2h = project_corridor_and_edge(
            &field,
            37.82,
            -122.48,
            20.0,
            270.0,
            6.0,
            motion,
            2.0,
            GoesSatellite::Goes18West,
            3,
        );
        assert!(p_now.overhead_low_pct > 75.0, "Expected overhead cloudy now, got {}", p_now.overhead_low_pct);
        assert!(
            p_2h.overhead_low_pct < 20.0,
            "Expected clearing line to sweep past target in 2h, got {}",
            p_2h.overhead_low_pct
        );
        assert!(
            p_2h.gate_trans_pct > p_now.gate_trans_pct + 20.0,
            "Expected advected horizon gate to open significantly ({} -> {})",
            p_now.gate_trans_pct,
            p_2h.gate_trans_pct
        );
        assert!(p_now.edge_dist_km.unwrap_or(0.0) > 25.0 && p_now.edge_dist_km.unwrap_or(999.0) < 60.0);
        assert_eq!(p_now.clearing_approaching, Some(true));
        assert!(p_now.edge_eta_min.unwrap_or(0) >= 45 && p_now.edge_eta_min.unwrap_or(999) <= 95);
    }

    #[test]
    fn test_time_decay_weight_curve() {
        let w0 = satellite_fusion_weight(0.0);
        let w1 = satellite_fusion_weight(1.0);
        let w2 = satellite_fusion_weight(2.0);
        let w3 = satellite_fusion_weight(3.0);
        let w5 = satellite_fusion_weight(5.0);
        assert!((w0 - 0.80).abs() < 0.01);
        assert!(w0 > w1 && w1 > w2 && w2 > w3 && w3 > 0.15);
        assert_eq!(w5, 0.0);
    }
}
