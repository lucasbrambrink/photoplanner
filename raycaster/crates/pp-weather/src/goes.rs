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
    /// Operational GOES-West CONUS (`137.2° W`, covers Pacific + Western US, `lon < -104°`)
    Goes18West,
    /// Operational GOES-East CONUS (`75.2° W`, covers Central + Eastern US + Atlantic, `lon >= -104°`)
    Goes19East,
    /// Operational GOES-West Full-Disk (`137.2° W`, covers Alaska, Hawaii, Western Pacific, Central America)
    Goes18FullDisk,
    /// Operational GOES-East Full-Disk (`75.2° W`, covers Patagonia/Andes, South America, Canada, Caribbean, Atlantic)
    Goes19FullDisk,
    /// Global Geostationary 10.8 µm IR Mosaic (Meteosat Europe/Africa + Himawari-9 Asia/Oceania + GOES)
    GlobalGeoIr,
}

impl GoesSatellite {
    /// Selects the optimal geostationary satellite worldwide (`-65°..+65°` lat, all longitudes).
    pub fn for_location(lat: f64, lon: f64) -> Option<Self> {
        if !(-65.0..=65.0).contains(&lat) {
            return None;
        }
        // 1. High-cadence 5-min CONUS sectors (18..56°N, -136..-60°W)
        if (18.0..=56.0).contains(&lat) && (-136.0..=-60.0).contains(&lon) {
            return if lon < -104.0 {
                Some(Self::Goes18West)
            } else {
                Some(Self::Goes19East)
            };
        }
        // 2. NOAA GOES-18 / GOES-19 Full-Disk direct ABI L2 S3 sectors (10-min, 3D parallax!)
        //    Use true great-circle angle from sub-satellite point (0°, subsat_lon) so mid-latitude
        //    limb regions like New Zealand route cleanly to overhead Himawari-9 / GlobalGeoIr.
        if (-62.0..=62.0).contains(&lat) && (lon <= -15.0 || lon >= 175.0) {
            let lat_r = lat.to_radians();
            let d_g18 = ((lon - (-137.2) + 540.0).rem_euclid(360.0) - 180.0).abs();
            let d_g19 = ((lon - (-75.2) + 540.0).rem_euclid(360.0) - 180.0).abs();
            let cos_g18 = lat_r.cos() * d_g18.to_radians().cos();
            let cos_g19 = lat_r.cos() * d_g19.to_radians().cos();
            // cos(60°) = 0.50 keeps satellite viewing angle crisp (< 60° nadir-to-limb)
            if cos_g19 >= 0.45 && cos_g19 >= cos_g18 {
                return Some(Self::Goes19FullDisk);
            }
            if cos_g18 >= 0.45 {
                return Some(Self::Goes18FullDisk);
            }
        }
        // 3. Europe, Africa (Masai Mara), Asia, Japan, Australia, New Zealand -> Global Geo IR mosaic
        Some(Self::GlobalGeoIr)
    }

    pub fn short_name(self) -> &'static str {
        match self {
            Self::Goes18West => "GOES-18",
            Self::Goes19East => "GOES-19",
            Self::Goes18FullDisk => "GOES-18 FD",
            Self::Goes19FullDisk => "GOES-19 FD",
            Self::GlobalGeoIr => "Global IR",
        }
    }

    pub fn is_noaa_abi(self) -> bool {
        matches!(
            self,
            Self::Goes18West | Self::Goes19East | Self::Goes18FullDisk | Self::Goes19FullDisk
        )
    }

    pub fn abi_products(self) -> (&'static str, &'static str, &'static str) {
        match self {
            Self::Goes18FullDisk | Self::Goes19FullDisk => {
                ("ABI-L2-ACHAF", "ABI-L2-ACTPF", "ABI-L2-CODF")
            }
            _ => ("ABI-L2-ACHAC", "ABI-L2-ACTPC", "ABI-L2-CODC"),
        }
    }

    pub fn iem_layer_prefix(self) -> &'static str {
        match self {
            Self::Goes18West | Self::Goes18FullDisk => "goes_west_conus",
            Self::Goes19East | Self::Goes19FullDisk => "goes_east_conus",
            Self::GlobalGeoIr => "globalir",
        }
    }

    pub fn cache_code(self) -> &'static str {
        match self {
            Self::Goes18West => "g18w",
            Self::Goes19East => "g19e",
            Self::Goes18FullDisk => "g18f",
            Self::Goes19FullDisk => "g19f",
            Self::GlobalGeoIr => "ggeo",
        }
    }

    pub fn s3_bucket(self) -> &'static str {
        match self {
            Self::Goes18West | Self::Goes18FullDisk => "noaa-goes18",
            Self::Goes19East | Self::Goes19FullDisk => "noaa-goes19",
            Self::GlobalGeoIr => "",
        }
    }

    pub fn subsat_lon_deg(self) -> f64 {
        match self {
            Self::Goes18West | Self::Goes18FullDisk => -137.2,
            Self::Goes19East | Self::Goes19FullDisk => -75.2,
            Self::GlobalGeoIr => 0.0,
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
    /// Primary steering eastward cloud velocity (`m/s`, positive = moving East)
    pub east_ms: f32,
    /// Primary steering northward cloud velocity (`m/s`, positive = moving North)
    pub north_ms: f32,
    pub speed_mph: f32,
    /// Meteorological direction clouds are coming FROM (`deg`, 270° = from West)
    pub direction_from_deg: f32,
    /// True when calibrated via 2-frame satellite block-matching optical flow
    pub used_optical_flow: bool,
    /// Optional multi-level advection winds `(u_east_ms, v_north_ms)` for Low (925/850 hPa),
    /// Mid (700/500 hPa), and High (300/250 hPa) decks so marine stratus & jet cirrus shear independently!
    #[serde(default)]
    pub low_wind_ms: Option<(f32, f32)>,
    #[serde(default)]
    pub mid_wind_ms: Option<(f32, f32)>,
    #[serde(default)]
    pub high_wind_ms: Option<(f32, f32)>,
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
    /// True when decoded directly from NOAA GOES-18/19 ABI L2 NetCDF4 (`ACTPC`+`ACHAC`+`CODC`) with 3D parallax.
    pub is_direct_abi_l2: bool,
    /// Preserved raw Band-7 (`3.9 µm`) brightness temp (`°C`) for fallback re-classification.
    pub raw_ch07_temp_c: Vec<f32>,
    /// Preserved raw daytime Band-2 (`0.64 µm`) luma (`0..1`) for fallback re-classification.
    pub raw_ch02_luma: Vec<f32>,
    /// Scan-time solar elevation (`deg`) preserved for fallback re-classification.
    pub scan_sun_el_deg: f32,
}

impl GoesDecodedField {
    /// Bilinearly samples `(low, mid, high, opacity, temp_c, alt_m)` at local offset `(east_km, north_km)`.
    /// Also returns `in_domain` (`false` when back-traced outside `±half_span_km`) so callers can
    /// smoothly decay pinned edges instead of freezing a cloud wall indefinitely.
    pub fn sample_en_checked(&self, east_km: f32, north_km: f32) -> ((f32, f32, f32, f32, f32, f32), bool) {
        if self.dim < 2 || self.low.len() < self.dim * self.dim {
            return ((0.0, 0.0, 0.0, 0.0, 15.0, 0.0), false);
        }
        let in_domain = east_km.abs() <= self.half_span_km && north_km.abs() <= self.half_span_km;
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
            (
                bilerp(&self.low),
                bilerp(&self.mid),
                bilerp(&self.high),
                bilerp(&self.opacity),
                bilerp(&self.temp_c),
                bilerp(&self.alt_m),
            ),
            in_domain,
        )
    }

    /// Bilinearly samples `(low, mid, high, opacity, temp_c, alt_m)` at local offset `(east_km, north_km)`.
    pub fn sample_en(&self, east_km: f32, north_km: f32) -> (f32, f32, f32, f32, f32, f32) {
        self.sample_en_checked(east_km, north_km).0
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
    /// Data source tag (`"NOAA GOES ABI L2 S3"` or `"IEM GOES Tiles"`)
    #[serde(default)]
    pub data_source: String,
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
/// - `|Δt| > 4.5h`: `0.00` (clean handoff to pure multi-model NWP ensemble)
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
/// Smoothly maps grayscale `[0..255]` to `[+40°C .. -31°C]` without the previous 47.4°C cliff
/// at `luma = 250` (deep cold tops `-31°C .. -80°C` are color-enhanced in AWIPS/IEM LUTs).
pub fn decode_iem_ch13_temp_c(rgb: [u8; 3]) -> f32 {
    let [r, g, b] = rgb;
    let max_c = r.max(g).max(b);
    let min_c = r.min(g).min(b);
    let chroma = max_c - min_c;

    if chroma <= 16 {
        let luma = (0.299 * r as f32 + 0.587 * g as f32 + 0.114 * b as f32).clamp(0.0, 255.0);
        // Smooth linear mapping across grayscale warm-to-cold cloud ramp (+40°C down to -31°C),
        // with a gentle cold tail at pure white [248..255] (-31°C .. -36°C) eliminating any cliff.
        let base_t = 40.0 - (luma / 255.0) * 71.0;
        let white_tail = smoothstep(246.0, 255.0, luma) * 5.0;
        base_t - white_tail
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

/// Computes multi-level steering wind vectors `(low_850_ms, mid_700_500_ms, high_300_ms)`
/// directly from the real 8-level NWP/RAOB sounding so marine stratus, altocumulus, and jet-stream
/// cirrus advect at their own vertical shear velocities!
pub(crate) fn steering_winds_multilevel(
    surface_wind_kmh: f64,
    surface_wind_dir_deg: f64,
    sounding: &[TroposphericLevel],
) -> ((f32, f32), (f32, f32), (f32, f32)) {
    let avg_band = |weights: &[(u16, f32)]| -> Option<(f32, f32)> {
        let (mut u_s, mut v_s, mut w_s) = (0.0_f32, 0.0_f32, 0.0_f32);
        for lvl in sounding {
            for &(p_hpa, w) in weights {
                if lvl.pressure_hpa == p_hpa
                    && lvl.wind_east_ms.is_finite()
                    && lvl.wind_north_ms.is_finite()
                {
                    u_s += lvl.wind_east_ms * w;
                    v_s += lvl.wind_north_ms * w;
                    w_s += w;
                }
            }
        }
        if w_s > 0.05 {
            Some(((u_s / w_s).clamp(-45.0, 45.0), (v_s / w_s).clamp(-45.0, 45.0)))
        } else {
            None
        }
    };

    let sfc_ms = (surface_wind_kmh / 3.6).clamp(1.0, 22.0);
    let to_rad = (surface_wind_dir_deg + 180.0).to_radians();
    let sfc_u = (sfc_ms * to_rad.sin()) as f32;
    let sfc_v = (sfc_ms * to_rad.cos()) as f32;

    let mid = avg_band(&[(850, 0.25), (700, 0.45), (600, 0.15), (500, 0.25)])
        .unwrap_or(((sfc_u * 1.35).clamp(-35.0, 35.0), (sfc_v * 1.35).clamp(-35.0, 35.0)));
    let low = avg_band(&[(925, 0.50), (850, 0.50)])
        .unwrap_or(((sfc_u * 1.15).clamp(-28.0, 28.0), (sfc_v * 1.15).clamp(-28.0, 28.0)));
    let high = avg_band(&[(400, 0.20), (300, 0.50), (250, 0.30)])
        .unwrap_or(((mid.0 * 1.45).clamp(-45.0, 45.0), (mid.1 * 1.45).clamp(-45.0, 45.0)));
    (low, mid, high)
}

/// Exact WGS84 geodetic `(lat_deg, lon_deg, alt_m)` -> GOES-R ABI Fixed Grid scan angles `(x_rad, y_rad)`
/// per GOES-R PUG Vol. 3 Section 5.1.2.8.1, including full 3D **cloud-top altitude parallax**!
///
/// A cloud at `alt_m = 10,000 m` over 45°N viewed from geostationary orbit (`35,786 km`) projects
/// ~12–18 km poleward & away from the sub-satellite meridian on the ellipsoid; passing `alt_m`
/// directly into the ECEF vector `(X_s, Y_s, Z_s)` recovers the exact ABI scan angle viewing that cloud!
pub fn geodetic_to_goes_fixed_grid_rad(
    lat_deg: f64,
    lon_deg: f64,
    alt_m: f64,
    subsat_lon_deg: f64,
    h_sat_m: f64,
    r_eq_m: f64,
    r_pol_m: f64,
) -> Option<(f64, f64)> {
    let phi = lat_deg.to_radians();
    let lam = lon_deg.to_radians();
    let lam0 = subsat_lon_deg.to_radians();
    let e2 = (r_eq_m * r_eq_m - r_pol_m * r_pol_m) / (r_eq_m * r_eq_m);
    let sin_p = phi.sin();
    let cos_p = phi.cos();
    let n_curv = r_eq_m / (1.0 - e2 * sin_p * sin_p).sqrt();
    let dlam = lam - lam0;

    // 3D ECEF coordinates in the satellite-centered frame (X toward satellite sub-point)
    let x_ecef = (n_curv + alt_m) * cos_p * dlam.cos();
    let y_ecef = (n_curv + alt_m) * cos_p * dlam.sin();
    let z_ecef = (n_curv * (1.0 - e2) + alt_m) * sin_p;

    let sat_r = r_eq_m + h_sat_m;
    let sx = sat_r - x_ecef;
    let sy = -y_ecef;
    let sz = z_ecef;
    // Visibility check (must lie on Earth's limb facing the satellite)
    if sx <= 0.0 {
        return None;
    }
    let y_rad = (sz / sx.hypot(sy)).atan();
    let x_rad = (-sy / sx).atan();
    if x_rad.is_finite() && y_rad.is_finite() {
        Some((x_rad, y_rad))
    } else {
        None
    }
}

/// Parses GOES-R ABI filename scan start timestamp `sYYYYDDDHHMMSS` (e.g. `s20263431801172`) into UTC.
fn parse_goes_filename_utc(key: &str) -> Option<DateTime<Utc>> {
    let fname = key.rsplit('/').next().unwrap_or(key);
    for tok in fname.split('_') {
        if let Some(rest) = tok.strip_prefix('s') {
            if rest.len() >= 13 && rest.chars().take(13).all(|c| c.is_ascii_digit()) {
                let year: i32 = rest[0..4].parse().ok()?;
                let doy: u32 = rest[4..7].parse().ok()?;
                let hh: u32 = rest[7..9].parse().ok()?;
                let mm: u32 = rest[9..11].parse().ok()?;
                let ss: u32 = rest[11..13].parse().ok()?;
                let date = chrono::NaiveDate::from_yo_opt(year, doy)?;
                let dt = date.and_hms_opt(hh, mm, ss)?;
                return Some(DateTime::<Utc>::from_naive_utc_and_offset(dt, Utc));
            }
        }
    }
    None
}

/// Lists the newest `.nc` key in a NOAA GOES-R S3 bucket for `product` (`ABI-L2-ACHAC`, `ABI-L2-ACTPC`, `ABI-L2-CODC`).
fn find_latest_goes_s3_key(sat: GoesSatellite, product: &str, now_utc: DateTime<Utc>) -> Option<(String, DateTime<Utc>)> {
    use chrono::{Datelike, Timelike};
    let agent = crate::cache::http_client();
    for back_h in 0i64..=1 {
        let dt = now_utc - chrono::Duration::hours(back_h);
        let prefix = format!("{}/{}/{:03}/{:02}/", product, dt.year(), dt.ordinal(), dt.hour());
        let url = format!(
            "https://{}.s3.amazonaws.com/?list-type=2&prefix={}",
            sat.s3_bucket(),
            prefix
        );
        let Ok(resp) = agent.get(&url).call() else {
            continue;
        };
        if resp.status() != 200 {
            continue;
        }
        let Ok(bytes) = crate::cache::read_bounded(resp.into_reader(), 1024 * 1024) else {
            continue;
        };
        let Ok(xml) = std::str::from_utf8(&bytes) else {
            continue;
        };
        let mut best: Option<(DateTime<Utc>, String)> = None;
        let mut cursor = xml;
        while let Some(s_idx) = cursor.find("<Key>") {
            let after = &cursor[s_idx + 5..];
            let Some(e_idx) = after.find("</Key>") else {
                break;
            };
            let key = &after[..e_idx];
            if key.ends_with(".nc") {
                if let Some(scan_dt) = parse_goes_filename_utc(key) {
                    if best.as_ref().is_none_or(|(bdt, _)| scan_dt > *bdt) {
                        best = Some((scan_dt, key.to_string()));
                    }
                }
            }
            cursor = &after[e_idx + 6..];
        }
        if let Some((scan_dt, key)) = best {
            return Some((key, scan_dt));
        }
    }
    None
}

struct GoesAbiL2Grid {
    ny: usize,
    nx: usize,
    x0: f64,
    dx: f64,
    y0: f64,
    dy: f64,
    subsat_lon_deg: f64,
    h_sat_m: f64,
    r_eq_m: f64,
    r_pol_m: f64,
    values: Vec<f32>,
}

impl GoesAbiL2Grid {
    fn from_nc_bytes(bytes: &[u8], dataset_name: &str, fallback_subsat_lon: f64) -> Option<Self> {
        let h5 = crate::hdf5_mini::Hdf5File::open(bytes).ok()?;
        let x_arr = h5.read_dataset("x").ok()?.scaled_values();
        let y_arr = h5.read_dataset("y").ok()?.scaled_values();
        let ds = h5.read_dataset(dataset_name).ok()?;
        let ds_vals: Vec<f32> = ds.scaled_values().into_iter().map(|v| v as f32).collect();
        if ds.dims.len() != 2 || x_arr.len() < 2 || y_arr.len() < 2 {
            return None;
        }
        let ny = ds.dims[0];
        let nx = ds.dims[1];
        if ny != y_arr.len() || nx != x_arr.len() || ds_vals.len() < ny * nx {
            return None;
        }
        let x0 = x_arr[0];
        let dx = (x_arr[nx - 1] - x0) / ((nx - 1) as f64);
        let y0 = y_arr[0];
        let dy = (y_arr[ny - 1] - y0) / ((ny - 1) as f64);
        if dx.abs() < 1e-12 || dy.abs() < 1e-12 {
            return None;
        }
        let proj_attrs = h5
            .read_dataset_attrs("goes_imager_projection")
            .unwrap_or_default();
        let subsat_lon_deg = proj_attrs
            .get("longitude_of_projection_origin")
            .and_then(|v| v.as_f64())
            .unwrap_or(fallback_subsat_lon);
        let h_sat_m = proj_attrs
            .get("perspective_point_height")
            .and_then(|v| v.as_f64())
            .unwrap_or(35_786_023.0);
        let r_eq_m = proj_attrs
            .get("semi_major_axis")
            .and_then(|v| v.as_f64())
            .unwrap_or(6_378_137.0);
        let r_pol_m = proj_attrs
            .get("semi_minor_axis")
            .and_then(|v| v.as_f64())
            .unwrap_or(6_356_752.31414);
        Some(Self {
            ny,
            nx,
            x0,
            dx,
            y0,
            dy,
            subsat_lon_deg,
            h_sat_m,
            r_eq_m,
            r_pol_m,
            values: ds_vals,
        })
    }

    fn sample_latlon_alt(&self, lat_deg: f64, lon_deg: f64, alt_m: f64) -> Option<f32> {
        let (x_rad, y_rad) = geodetic_to_goes_fixed_grid_rad(
            lat_deg,
            lon_deg,
            alt_m,
            self.subsat_lon_deg,
            self.h_sat_m,
            self.r_eq_m,
            self.r_pol_m,
        )?;
        let fx = (x_rad - self.x0) / self.dx;
        let fy = (y_rad - self.y0) / self.dy;
        if !fx.is_finite()
            || !fy.is_finite()
            || fx < -0.5
            || fy < -0.5
            || fx > (self.nx as f64 - 0.5)
            || fy > (self.ny as f64 - 0.5)
        {
            return None;
        }
        let col = fx.round().clamp(0.0, (self.nx - 1) as f64) as usize;
        let row = fy.round().clamp(0.0, (self.ny - 1) as f64) as usize;
        let v = self.values[row * self.nx + col];
        if v.is_finite() { Some(v) } else { None }
    }
}

/// Disk-cached compact ABI L2 field for 5-min dedup & 2-frame optical flow.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedAbiL2Patch {
    scan_unix_secs: i64,
    low: Vec<f32>,
    mid: Vec<f32>,
    high: Vec<f32>,
    opacity: Vec<f32>,
    alt_m: Vec<f32>,
}

/// Fetches direct public-domain NOAA GOES-18/19 ABI L2 NetCDF4 products (`ABI-L2-ACHAC` Cloud Top
/// Height + `ABI-L2-ACTPC` Cloud Top Phase + optional daytime `ABI-L2-CODC` Optical Depth) from
/// AWS S3 using our pure-Rust `hdf5_mini` reader with 2-pass 3D cloud-top parallax correction!
fn fetch_goes_abi_l2_field(
    sat: GoesSatellite,
    lat: f64,
    lon: f64,
    target_elev_m: f32,
    surface_temp_c: f32,
    sun_now_el: f32,
    now_utc: DateTime<Utc>,
    cache_dir: &Path,
) -> Option<(GoesDecodedField, i64, Option<(i64, Vec<f32>)>)> {
    let bucket_5m = now_utc.timestamp() / 300;
    let patch_key = format!(
        "goes_abil2_v1_{}_{:.1}_{:.1}_{}",
        sat.cache_code(),
        lat,
        lon,
        bucket_5m
    );
    // Check for a recent previous ABI L2 patch (10..45 min ago) for true 2-frame optical flow!
    let load_prev_patch = |cur_scan_secs: i64| -> Option<(i64, Vec<f32>)> {
        for back in 2..=9 {
            let pk = format!(
                "goes_abil2_v1_{}_{:.1}_{:.1}_{}",
                sat.cache_code(),
                lat,
                lon,
                bucket_5m - back
            );
            if let Some(prev) = crate::cache::get_json::<CachedAbiL2Patch>(cache_dir, &pk, 3600) {
                let dt = cur_scan_secs - prev.scan_unix_secs;
                if dt >= 300 && prev.opacity.len() == GOES_GRID_DIM * GOES_GRID_DIM {
                    return Some((dt, prev.opacity));
                }
            }
        }
        None
    };

    if let Some(cached) = crate::cache::get_json::<CachedAbiL2Patch>(cache_dir, &patch_key, 420) {
        if cached.opacity.len() == GOES_GRID_DIM * GOES_GRID_DIM {
            let prev = load_prev_patch(cached.scan_unix_secs);
            let field = GoesDecodedField {
                dim: GOES_GRID_DIM,
                half_span_km: GOES_HALF_SPAN_KM,
                low: cached.low,
                mid: cached.mid,
                high: cached.high,
                opacity: cached.opacity,
                temp_c: vec![surface_temp_c; GOES_GRID_DIM * GOES_GRID_DIM],
                alt_m: cached.alt_m,
                is_direct_abi_l2: true,
                raw_ch07_temp_c: Vec::new(),
                raw_ch02_luma: Vec::new(),
                scan_sun_el_deg: sun_now_el,
            };
            return Some((field, cached.scan_unix_secs, prev));
        }
    }

    if !sat.is_noaa_abi() {
        return None;
    }
    let (prod_ht, prod_ph, prod_cod) = sat.abi_products();
    let max_nc_bytes = if matches!(
        sat,
        GoesSatellite::Goes18FullDisk | GoesSatellite::Goes19FullDisk
    ) {
        28 * 1024 * 1024
    } else {
        12 * 1024 * 1024
    };
    // Download ACHA (Cloud Top Height), ACTP (Cloud Top Phase), and daytime COD (Optical Depth)
    // concurrently from public-domain NOAA S3 (CONUS or Full-Disk)!
    let want_cod = sun_now_el > 5.0;
    let fetch_product = |product: &str, ds: &str| -> Option<(GoesAbiL2Grid, DateTime<Utc>)> {
        let (key, scan_dt) = find_latest_goes_s3_key(sat, product, now_utc)?;
        let url = format!("https://{}.s3.amazonaws.com/{}", sat.s3_bucket(), key);
        let resp = crate::cache::http_client_bulk().get(&url).call().ok()?;
        if resp.status() != 200 {
            return None;
        }
        let bytes = crate::cache::read_bounded(resp.into_reader(), max_nc_bytes).ok()?;
        let grid = GoesAbiL2Grid::from_nc_bytes(&bytes, ds, sat.subsat_lon_deg())?;
        Some((grid, scan_dt))
    };

    let (acha_opt, actp_opt, cod_opt) = std::thread::scope(|s| {
        let h_ht = s.spawn(|| fetch_product(prod_ht, "HT"));
        let h_ph = s.spawn(|| fetch_product(prod_ph, "Phase"));
        let h_cod = s.spawn(|| {
            if want_cod {
                fetch_product(prod_cod, "COD")
            } else {
                None
            }
        });
        (
            h_ht.join().ok().flatten(),
            h_ph.join().ok().flatten(),
            h_cod.join().ok().flatten(),
        )
    });

    let (ht_grid, scan_dt) = acha_opt?;
    let ph_grid = actp_opt.map(|(g, _)| g);
    let cod_grid = cod_opt.map(|(g, _)| g);
    let scan_unix_secs = scan_dt.timestamp();

    let dim = GOES_GRID_DIM;
    let mut low = vec![0.0_f32; dim * dim];
    let mut mid = vec![0.0_f32; dim * dim];
    let mut high = vec![0.0_f32; dim * dim];
    let mut opacity = vec![0.0_f32; dim * dim];
    let mut alt_m = vec![0.0_f32; dim * dim];
    let mut temp_c = vec![surface_temp_c; dim * dim];
    let base_elev = target_elev_m.clamp(0.0, 3500.0);

    for row in 0..dim {
        let north_km =
            GOES_HALF_SPAN_KM as f64 * (1.0 - 2.0 * (row as f64 / (dim - 1) as f64));
        for col in 0..dim {
            let east_km =
                GOES_HALF_SPAN_KM as f64 * (-1.0 + 2.0 * (col as f64 / (dim - 1) as f64));
            let (gla, glo) = offset_km_to_latlon(lat, lon, east_km, north_km);
            let idx = row * dim + col;

            // 2-pass 3D cloud-top parallax correction:
            // Pass 1: initial height at ellipsoid (h = 0), Pass 2: re-project true 3D cloud top!
            let h0 = ht_grid
                .sample_latlon_alt(gla, glo, 0.0)
                .filter(|&h| h >= 50.0 && h <= 20_000.0);
            let h_parallax = if let Some(h_est) = h0 {
                ht_grid
                    .sample_latlon_alt(gla, glo, h_est as f64)
                    .filter(|&h| h >= 50.0 && h <= 20_000.0)
                    .unwrap_or(h_est)
            } else {
                0.0
            };
            let phase_code = ph_grid
                .as_ref()
                .and_then(|g| g.sample_latlon_alt(gla, glo, h_parallax as f64))
                .map(|v| v.round() as i32);
            let cod_val = cod_grid
                .as_ref()
                .and_then(|g| g.sample_latlon_alt(gla, glo, h_parallax as f64))
                .filter(|&c| c >= 0.0 && c <= 160.0);

            // Clear sky if Phase==0 or neither HT nor COD sees cloud
            let is_clear = matches!(phase_code, Some(0))
                || (h_parallax <= 50.0 && cod_val.unwrap_or(0.0) < 0.25);
            if is_clear {
                continue;
            }

            let op = if let Some(tau) = cod_val {
                // Beer-Lambert optical opacity from real GOES ABI-L2-CODC optical depth
                (1.0 - (-tau * 0.42).exp()).clamp(0.08, 1.0)
            } else {
                // Nighttime / twilight opacity inferred from cloud phase (liquid/mixed opaque, thin ice softer)
                match phase_code {
                    Some(1) | Some(2) => 0.92, // liquid / supercooled stratus
                    Some(3) => 0.88,           // mixed phase
                    Some(4) => {
                        if h_parallax > 9500.0 {
                            0.62 // high cirrus
                        } else {
                            0.78
                        }
                    }
                    _ => 0.72,
                }
            };

            let agl_m = (h_parallax - base_elev).max(0.0);
            let w_low = 1.0 - smoothstep(1800.0, 3100.0, agl_m);
            let w_high = smoothstep(5400.0, 7600.0, h_parallax);
            let w_mid = (1.0 - w_low - w_high).max(0.0);

            low[idx] = (op * w_low).clamp(0.0, 1.0);
            mid[idx] = (op * w_mid).clamp(0.0, 1.0);
            high[idx] = (op * w_high).clamp(0.0, 1.0);
            opacity[idx] = op;
            alt_m[idx] = h_parallax;
            temp_c[idx] = surface_temp_c - 0.0065 * (h_parallax - target_elev_m).max(0.0);
        }
    }

    let prev = load_prev_patch(scan_unix_secs);
    let cache_rec = CachedAbiL2Patch {
        scan_unix_secs,
        low: low.clone(),
        mid: mid.clone(),
        high: high.clone(),
        opacity: opacity.clone(),
        alt_m: alt_m.clone(),
    };
    crate::cache::put_json(cache_dir, &patch_key, &cache_rec);

    let field = GoesDecodedField {
        dim,
        half_span_km: GOES_HALF_SPAN_KM,
        low,
        mid,
        high,
        opacity,
        temp_c,
        alt_m,
        is_direct_abi_l2: true,
        raw_ch07_temp_c: Vec::new(),
        raw_ch02_luma: Vec::new(),
        scan_sun_el_deg: sun_now_el,
    };
    Some((field, scan_unix_secs, prev))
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
    /// Fraction of advected corridor points that stayed inside `±GOES_HALF_SPAN_KM` (`0..1`)
    in_domain_fraction: f32,
}

/// Evaluates `GoesCorridorSample` array along `solar_azimuth_deg` (`0..140 km`) at `lead_hours`,
/// using **multi-level sheared advection** (925/850 low vs 700/500 mid vs 300/250 high winds),
/// alpine-aware ASL/AGL ray intersection, and smooth boundary pinning decay!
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

    // Multi-level advection shifts (km) over `lead_hours`
    let (low_u, low_v) = motion.low_wind_ms.unwrap_or((motion.east_ms, motion.north_ms));
    let (mid_u, mid_v) = motion.mid_wind_ms.unwrap_or((motion.east_ms, motion.north_ms));
    let (high_u, high_v) = motion.high_wind_ms.unwrap_or((motion.east_ms, motion.north_ms));

    let shift_low_e = low_u * lead_hours * 3.6;
    let shift_low_n = low_v * lead_hours * 3.6;
    let shift_mid_e = mid_u * lead_hours * 3.6;
    let shift_mid_n = mid_v * lead_hours * 3.6;
    let shift_high_e = high_u * lead_hours * 3.6;
    let shift_high_n = high_v * lead_hours * 3.6;

    // Sample 15 distances spanning 0..140 km (including all canonical light gates!)
    const DISTS_KM: [f32; 15] = [
        0.0, 1.0, 2.0, 5.0, 10.0, 18.0, 25.0, 38.0, 50.0, 68.0, 85.0, 100.0, 115.0, 128.0, 140.0,
    ];
    let mut samples = Vec::with_capacity(DISTS_KM.len());
    let mut in_domain_cnt = 0usize;
    for &d_km in &DISTS_KM {
        let gate_e = dir_e * d_km;
        let gate_n = dir_n * d_km;
        // Semi-Lagrangian back-trace independently for Low / Mid / High vertical layers!
        let (s_low, in_l) = field.sample_en_checked(gate_e - shift_low_e, gate_n - shift_low_n);
        let (s_mid, in_m) = field.sample_en_checked(gate_e - shift_mid_e, gate_n - shift_mid_n);
        let (s_high, in_h) = field.sample_en_checked(gate_e - shift_high_e, gate_n - shift_high_n);
        if in_l || in_m || in_h {
            in_domain_cnt += 1;
        }
        let low = s_low.0;
        let mid = s_mid.1;
        let high = s_high.2;
        let opac = (1.0 - (1.0 - low) * (1.0 - mid) * (1.0 - high))
            .max(s_mid.3 * 0.5)
            .clamp(0.0, 1.0);
        let t_c = s_mid.4;
        let alt_m = s_high.5.max(s_mid.5).max(s_low.5);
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
    let in_domain_fraction = (in_domain_cnt as f32 / DISTS_KM.len() as f32).clamp(0.0, 1.0);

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
    // With alpine-aware AGL low-cloud height band so 3 km summits don't erase low clouds!
    let eval_el = (solar_elevation_deg as f32).clamp(0.5, 45.0).to_radians();
    let tan_el = eval_el.tan();
    let low_band_top_m = (target_elev_m.clamp(0.0, 3500.0) + 2400.0).max(2400.0);
    let mid_band_top_m = (low_band_top_m + 3400.0).max(6200.0);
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

        // Weight each cloud layer where the curved solar ray intersects its terrain-aware altitude band
        let hit_low = 1.0 - smoothstep(low_band_top_m - 600.0, low_band_top_m + 800.0, ray_z);
        let hit_mid = smoothstep(low_band_top_m - 500.0, low_band_top_m + 600.0, ray_z)
            * (1.0 - smoothstep(mid_band_top_m - 700.0, mid_band_top_m + 1000.0, ray_z));
        let hit_high = smoothstep(5600.0, 7400.0, ray_z)
            * (1.0 - smoothstep(10_800.0, 12_600.0, ray_z));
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
        let (s_pt, in_dom) = field.sample_en_checked(dir_e * d_km + shift_e_edge, dir_n * d_km + shift_n_edge);
        if !in_dom {
            break;
        }
        let op = s_pt.3;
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
        in_domain_fraction,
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
        let base_w = satellite_fusion_weight(lead_hours);
        let Some(ref field) = self.decoded_field else {
            let mut copy = self.clone();
            copy.lead_hours = lead_hours;
            copy.fusion_weight = base_w;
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
        // Smoothly decay fusion weight when advected parcels exit the ±180 km domain
        let domain_decay = (0.35 + 0.65 * proj.in_domain_fraction).clamp(0.25, 1.0);
        let fusion_weight = (base_w * domain_decay).clamp(0.0, 0.80);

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
    /// winds (multi-level 925/850, 700/500, 300/250 hPa) and surface temperature (`< 0.1 ms`, zero network!):
    /// - Preserves direct NOAA GOES ABI L2 (`ACHAC`/`ACTPC`/`CODC`) retrievals intact (never overwriting them with crude IR-only math!).
    /// - Preserves raw Band-7 (`3.9 µm`) & Band-2 (`0.64 µm`) channels on IEM fallback.
    /// - Re-computes BOTH `corridor_now` AND `corridor_advected` with the refined field and multi-level winds!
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
        let (low_w, mid_w, high_w) =
            steering_winds_multilevel(surface_wind_kmh, surface_wind_dir_deg, sounding);
        let (east_ms, north_ms) = if copy.motion.used_optical_flow {
            (
                copy.motion.east_ms * 0.65 + mid_w.0 * 0.35,
                copy.motion.north_ms * 0.65 + mid_w.1 * 0.35,
            )
        } else {
            mid_w
        };
        let spd_ms = east_ms.hypot(north_ms);
        let to_deg = east_ms.atan2(north_ms).to_degrees().rem_euclid(360.0);
        copy.motion = GoesMotionVector {
            east_ms,
            north_ms,
            speed_mph: spd_ms * 2.23694,
            direction_from_deg: (to_deg + 180.0).rem_euclid(360.0),
            used_optical_flow: copy.motion.used_optical_flow,
            low_wind_ms: Some(low_w),
            mid_wind_ms: Some((east_ms, north_ms)),
            high_wind_ms: Some(high_w),
        };

        if let Some(ref mut field) = copy.decoded_field {
            if !field.is_direct_abi_l2 {
                // Re-classify IEM fallback using preserved Band-7 & Band-2 channels + real sounding!
                let n = field.temp_c.len();
                let base_elev = target_elev_m.clamp(0.0, 3500.0);
                let sun_el = field.scan_sun_el_deg;
                let btd_night_w = 1.0 - smoothstep(-2.0, 4.5, sun_el);
                let vis_day_w = smoothstep(3.0, 10.0, sun_el);
                let likely_snowpack = target_elev_m > 1500.0 && surface_temp_c < 3.5;
                let mu0 = sun_el.to_radians().sin().clamp(0.16, 1.0);
                for i in 0..n {
                    let t13 = field.temp_c[i];
                    let alt_m = temp_to_altitude_m(t13, surface_temp_c, target_elev_m, sounding);
                    let cooling_c = (surface_temp_c - t13).max(0.0);
                    let ir_cloud = smoothstep(4.5, 16.5, cooling_c);

                    let fog_btd_cloud = if btd_night_w > 0.02 && i < field.raw_ch07_temp_c.len() {
                        let t07 = field.raw_ch07_temp_c[i];
                        if t07.is_finite() {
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
                    let vis_cloud = if vis_day_w > 0.02
                        && !(likely_snowpack && ir_cloud < 0.18)
                        && i < field.raw_ch02_luma.len()
                    {
                        let luma = field.raw_ch02_luma[i];
                        if luma.is_finite() && luma >= 0.0 {
                            let norm_albedo = (luma / mu0.powf(0.45)).clamp(0.0, 1.0);
                            let snow_guard = if likely_snowpack { 0.48 } else { 0.32 };
                            smoothstep(snow_guard, 0.68, norm_albedo) * vis_day_w
                        } else {
                            0.0
                        }
                    } else {
                        0.0
                    };

                    let op = ir_cloud
                        .max(fog_btd_cloud * 0.92)
                        .max(vis_cloud * 0.95)
                        .clamp(0.0, 1.0);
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
                        let low_boost =
                            (fog_btd_cloud.max(vis_cloud * (1.0 - ir_cloud)) * 0.90).clamp(0.0, 1.0);
                        field.low[i] = (op * w_low).max(low_boost).clamp(0.0, 1.0);
                        field.mid[i] = (op * w_mid).clamp(0.0, 1.0);
                        field.high[i] = (op * w_high).clamp(0.0, 1.0);
                    }
                }
                copy.radar_rgba = build_radar_rgba(field);
            }
            // Refresh `corridor_now` (`lead = 0`) with the refined field and solar azimuth too!
            let proj_now = project_corridor_and_edge(
                field,
                copy.origin_lat,
                copy.origin_lon,
                target_elev_m,
                solar_azimuth_deg,
                solar_elevation_deg,
                copy.motion,
                0.0,
                copy.satellite,
                copy.scan_age_minutes,
            );
            copy.corridor_now = proj_now.samples;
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

    /// Packs the decoded satellite patch (`128 x 128`, row 0 = North, row dim-1 = South)
    /// into an RGBA8 GPU texture `(R=low, G=mid, B=high, A=optical_opacity)` along with
    /// `(dim, half_span_km)` for real-time 3D cloud-shadow projection and terrain radar overlay.
    pub fn gpu_cloud_mask_rgba8(&self) -> Option<(u32, f32, Vec<u8>)> {
        let f = self.decoded_field.as_ref()?;
        let n = f.dim * f.dim;
        if f.dim < 2 || f.opacity.len() != n || f.low.len() != n || f.mid.len() != n || f.high.len() != n {
            return None;
        }
        let mut rgba = Vec::with_capacity(n * 4);
        for i in 0..n {
            rgba.push((f.low[i].clamp(0.0, 1.0) * 255.0).round() as u8);
            rgba.push((f.mid[i].clamp(0.0, 1.0) * 255.0).round() as u8);
            rgba.push((f.high[i].clamp(0.0, 1.0) * 255.0).round() as u8);
            rgba.push((f.opacity[i].clamp(0.0, 1.0) * 255.0).round() as u8);
        }
        Some((f.dim as u32, f.half_span_km, rgba))
    }

    /// Returns the semi-Lagrangian cloud displacement `(east_m, north_m)` from the satellite scan
    /// timestamp to `self.lead_hours`, clamped cleanly to `±160 km`.
    pub fn advection_offset_m(&self) -> (f32, f32) {
        let dt_s = self.lead_hours.clamp(-1.0, 4.5) * 3600.0;
        let de = (self.motion.east_ms * dt_s).clamp(-160_000.0, 160_000.0);
        let dn = (self.motion.north_ms * dt_s).clamp(-160_000.0, 160_000.0);
        (de, dn)
    }
}

/// Fetches live NOAA GOES-18 (West) or GOES-19 (East) nowcast:
/// 1. **Primary (100% Commercial-Safe US Public Domain)**: Direct AWS S3 NOAA GOES-18/19 ABI L2
///    NetCDF4 (`ABI-L2-ACHAC` Cloud Top Height + `ABI-L2-ACTPC` Cloud Top Phase + daytime
///    `ABI-L2-CODC` Optical Depth) decoded in pure Rust via `hdf5_mini` with exact 3D cloud-top
///    parallax correction and multi-level sheared advection!
/// 2. **Fallback (Non-Commercial Dev / Opt-In)**: IEM GOES XYZ tiles (`ch13`/`ch07`/`ch02`).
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
    let sat = GoesSatellite::for_location(lat, lon)?;
    let now_utc = Utc::now();
    let lead_hours = (valid_utc.timestamp() - now_utc.timestamp()) as f32 / 3600.0;
    // Skip satellite fetches for dates > 18 hours away (pure NWP handles multi-day forecasts!)
    if lead_hours.abs() > 18.0 {
        return None;
    }

    let sp_now = pp_solar::solar_position(lat, lon, now_utc);
    let sun_now_el = sp_now.apparent_elevation_deg as f32;
    let (low_w, mid_w, high_w) =
        steering_winds_multilevel(surface_wind_kmh, surface_wind_dir_deg, sounding);

    // 1. Primary: Direct public-domain NOAA GOES-18/19 ABI L2 S3 (commercial-safe everywhere!)
    if let Some((field, scan_unix_secs, prev_opt)) = fetch_goes_abi_l2_field(
        sat,
        lat,
        lon,
        target_elev_m,
        surface_temp_c,
        sun_now_el,
        now_utc,
        cache_dir,
    ) {
        let scan_dt = DateTime::<Utc>::from_timestamp(scan_unix_secs, 0).unwrap_or(now_utc);
        let scan_age_minutes = ((now_utc.timestamp() - scan_unix_secs).max(0) / 60) as u32;
        let (mut east_ms, mut north_ms) = mid_w;
        let mut used_optical_flow = false;
        if let Some((dt_secs, prev_op)) = prev_opt {
            if let Some((dx_cells, dy_cells, ncc)) =
                estimate_optical_flow_shift(&prev_op, &field.opacity, field.dim, 10)
            {
                let km_per_cell = (2.0 * GOES_HALF_SPAN_KM) / (field.dim - 1) as f32;
                let sat_e_ms = (dx_cells * km_per_cell * 1000.0) / dt_secs as f32;
                let sat_n_ms = (dy_cells * km_per_cell * 1000.0) / dt_secs as f32;
                if sat_e_ms.hypot(sat_n_ms) <= 38.0 {
                    let w_flow = ((ncc - 0.50) * 1.8).clamp(0.35, 0.80);
                    east_ms = east_ms * (1.0 - w_flow) + sat_e_ms * w_flow;
                    north_ms = north_ms * (1.0 - w_flow) + sat_n_ms * w_flow;
                    used_optical_flow = true;
                }
            }
        }
        let spd_ms = east_ms.hypot(north_ms);
        let to_deg = east_ms.atan2(north_ms).to_degrees().rem_euclid(360.0);
        let motion = GoesMotionVector {
            east_ms,
            north_ms,
            speed_mph: spd_ms * 2.23694,
            direction_from_deg: (to_deg + 180.0).rem_euclid(360.0),
            used_optical_flow,
            low_wind_ms: Some(low_w),
            mid_wind_ms: Some((east_ms, north_ms)),
            high_wind_ms: Some(high_w),
        };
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
        let domain_decay = (0.35 + 0.65 * proj_adv.in_domain_fraction).clamp(0.25, 1.0);
        let fusion_weight = (satellite_fusion_weight(eff_lead) * domain_decay).clamp(0.0, 0.80);
        let radar_rgba = build_radar_rgba(&field);
        return Some(GoesNowcastReport {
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
            data_source: "NOAA GOES ABI L2 S3".to_string(),
            radar_rgba,
            radar_dim: field.dim as u32,
            decoded_field: Some(field),
        });
    }

    // 1b. Worldwide Geostationary 10.8 µm IR Mosaic (Meteosat Europe/Africa, Himawari-9 Asia/NZ,
    //     and GOES Full-Disk fallback via UW-Madison SSEC RealEarth globalir) with 2-frame optical flow!
    if sat == GoesSatellite::GlobalGeoIr
        || matches!(
            sat,
            GoesSatellite::Goes18FullDisk | GoesSatellite::Goes19FullDisk
        )
    {
        if let Some((field, scan_unix_secs, prev_opt, source_label)) = fetch_global_geo_ir_field(
            lat,
            lon,
            target_elev_m,
            surface_temp_c,
            sun_now_el,
            sounding,
            cache_dir,
        ) {
            let scan_dt = DateTime::<Utc>::from_timestamp(scan_unix_secs, 0).unwrap_or(now_utc);
            let scan_age_minutes = ((now_utc.timestamp() - scan_unix_secs).max(0) / 60) as u32;
            let (mut east_ms, mut north_ms) = mid_w;
            let mut used_optical_flow = false;
            if let Some((dt_secs, prev_op)) = prev_opt {
                if let Some((dx_cells, dy_cells, ncc)) =
                    estimate_optical_flow_shift(&prev_op, &field.opacity, field.dim, 12)
                {
                    let km_per_cell = (2.0 * GOES_HALF_SPAN_KM) / (field.dim - 1) as f32;
                    let sat_e_ms = (dx_cells * km_per_cell * 1000.0) / dt_secs as f32;
                    let sat_n_ms = (dy_cells * km_per_cell * 1000.0) / dt_secs as f32;
                    if sat_e_ms.hypot(sat_n_ms) <= 38.0 {
                        let w_flow = ((ncc - 0.50) * 1.8).clamp(0.30, 0.72);
                        east_ms = east_ms * (1.0 - w_flow) + sat_e_ms * w_flow;
                        north_ms = north_ms * (1.0 - w_flow) + sat_n_ms * w_flow;
                        used_optical_flow = true;
                    }
                }
            }
            let spd_ms = east_ms.hypot(north_ms);
            let to_deg = east_ms.atan2(north_ms).to_degrees().rem_euclid(360.0);
            let motion = GoesMotionVector {
                east_ms,
                north_ms,
                speed_mph: spd_ms * 2.23694,
                direction_from_deg: (to_deg + 180.0).rem_euclid(360.0),
                used_optical_flow,
                low_wind_ms: Some(low_w),
                mid_wind_ms: Some((east_ms, north_ms)),
                high_wind_ms: Some(high_w),
            };
            let proj_now = project_corridor_and_edge(
                &field,
                lat,
                lon,
                target_elev_m,
                solar_azimuth_deg,
                solar_elevation_deg,
                motion,
                0.0,
                GoesSatellite::GlobalGeoIr,
                scan_age_minutes,
            );
            let eff_lead = (valid_utc.timestamp() - scan_unix_secs) as f32 / 3600.0;
            let proj_adv = project_corridor_and_edge(
                &field,
                lat,
                lon,
                target_elev_m,
                solar_azimuth_deg,
                solar_elevation_deg,
                motion,
                eff_lead.clamp(-1.0, 4.5),
                GoesSatellite::GlobalGeoIr,
                scan_age_minutes,
            );
            let domain_decay = (0.35 + 0.65 * proj_adv.in_domain_fraction).clamp(0.25, 1.0);
            // Hourly mosaic carries a slightly softer max weight (0.68) than 5-min ABI L2 (0.80)
            let fusion_weight =
                (satellite_fusion_weight(eff_lead) * 0.85 * domain_decay).clamp(0.0, 0.68);
            let radar_rgba = build_radar_rgba(&field);
            return Some(GoesNowcastReport {
                satellite: GoesSatellite::GlobalGeoIr,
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
                data_source: source_label,
                radar_rgba,
                radar_dim: field.dim as u32,
                decoded_field: Some(field),
            });
        }
        return None;
    }

    // 2. Fallback: IEM GOES CONUS tiles (disabled in strict commercial mode unless explicitly opted in)
    if crate::cache::is_commercial_mode()
        && !std::env::var("PHOTOPLANNER_ALLOW_IEM_GOES")
            .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true"))
            .unwrap_or(false)
    {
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

    let use_vis = sp_now.apparent_elevation_deg > 3.0;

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
        is_direct_abi_l2: false,
        raw_ch07_temp_c: vec![f32::NAN; dim * dim],
        raw_ch02_luma: vec![f32::NAN; dim * dim],
        scan_sun_el_deg: sun_now_el,
    };
    let mut curr_ir_op = vec![0.0_f32; dim * dim];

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
                if let Some(r7) = rgb07 {
                    field.raw_ch07_temp_c[idx] = decode_iem_ch07_temp_c(r7);
                }
                if let Some(r2) = rgb02 {
                    field.raw_ch02_luma[idx] =
                        (0.299 * r2[0] as f32 + 0.587 * r2[1] as f32 + 0.114 * r2[2] as f32) / 255.0;
                }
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

    let (mut east_ms, mut north_ms) = mid_w;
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
    let to_deg = east_ms.atan2(north_ms).to_degrees().rem_euclid(360.0);
    let direction_from_deg = (to_deg + 180.0).rem_euclid(360.0);
    let motion = GoesMotionVector {
        east_ms,
        north_ms,
        speed_mph,
        direction_from_deg,
        used_optical_flow,
        low_wind_ms: Some(low_w),
        mid_wind_ms: Some((east_ms, north_ms)),
        high_wind_ms: Some(high_w),
    };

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
    let domain_decay = (0.35 + 0.65 * proj_adv.in_domain_fraction).clamp(0.25, 1.0);
    let fusion_weight = (satellite_fusion_weight(eff_lead) * domain_decay).clamp(0.0, 0.80);

    let radar_rgba = build_radar_rgba(&field);
    prune_stale_goes_tiles(&cache_path, sat);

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
        data_source: "IEM GOES Tiles".to_string(),
        radar_rgba,
        radar_dim: dim as u32,
        decoded_field: Some(field),
    })
}

/// Parses a UW-Madison SSEC RealEarth timestamp like `"20261214.030000"` into UTC.
fn parse_realearth_ts(ts: &str) -> Option<DateTime<Utc>> {
    let (dpart, tpart) = ts.split_once('.')?;
    if dpart.len() != 8 || tpart.len() != 6 {
        return None;
    }
    let y: i32 = dpart[0..4].parse().ok()?;
    let m: u32 = dpart[4..6].parse().ok()?;
    let d: u32 = dpart[6..8].parse().ok()?;
    let hh: u32 = tpart[0..2].parse().ok()?;
    let mm: u32 = tpart[2..4].parse().ok()?;
    let ss: u32 = tpart[4..6].parse().ok()?;
    let nd = chrono::NaiveDate::from_ymd_opt(y, m, d)?;
    let nt = chrono::NaiveTime::from_hms_opt(hh, mm, ss)?;
    Some(DateTime::<Utc>::from_naive_utc_and_offset(
        chrono::NaiveDateTime::new(nd, nt),
        Utc,
    ))
}

fn global_geo_ir_source_label(lon: f64) -> String {
    if (-25.0..=68.0).contains(&lon) {
        "Global Geo IR (Meteosat / SSEC)".to_string()
    } else if (80.0..=178.0).contains(&lon) {
        "Global Geo IR (Himawari-9 / SSEC)".to_string()
    } else {
        "Global Geo IR (SSEC Mosaic)".to_string()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedRealEarthTimes {
    times: Vec<String>,
}

/// Fetches global 4 km geostationary 10.8 µm IR mosaic tiles (`z=5`, Meteosat + Himawari-9 + GOES)
/// from UW-Madison SSEC RealEarth for both the newest scan and the preceding scan (for 2-frame
/// satellite optical flow anywhere on Earth between -65° and +65° latitude!).
fn fetch_global_geo_ir_field(
    lat: f64,
    lon: f64,
    target_elev_m: f32,
    surface_temp_c: f32,
    sun_now_el: f32,
    sounding: &[TroposphericLevel],
    cache_dir: &Path,
) -> Option<(GoesDecodedField, i64, Option<(i64, Vec<f32>)>, String)> {
    const GLOBAL_IR_ZOOM: u32 = 5;

    // 1. Fetch & cache available globalir scan timestamps (15-min TTL)
    let times = if let Some(cached) =
        crate::cache::get_json::<CachedRealEarthTimes>(cache_dir, "realearth_globalir_times_v1", 900)
    {
        cached.times
    } else {
        let resp = crate::cache::http_client_bulk()
            .get("https://realearth.ssec.wisc.edu/api/times?products=globalir")
            .call()
            .ok()?;
        if resp.status() != 200 {
            return None;
        }
        let body = crate::cache::read_bounded(resp.into_reader(), 512 * 1024).ok()?;
        let val: serde_json::Value = serde_json::from_slice(&body).ok()?;
        let arr = val.get("globalir")?.as_array()?;
        let parsed: Vec<String> = arr
            .iter()
            .filter_map(|v| v.as_str().map(|s| s.to_string()))
            .collect();
        if parsed.is_empty() {
            return None;
        }
        let _ = crate::cache::put_json(
            cache_dir,
            "realearth_globalir_times_v1",
            &CachedRealEarthTimes {
                times: parsed.clone(),
            },
        );
        parsed
    };

    let latest_ts = times.last()?.clone();
    let latest_dt = parse_realearth_ts(&latest_ts)?;
    let scan_unix_secs = latest_dt.timestamp();
    // Reject stale mosaic frames older than 4 hours
    if (Utc::now().timestamp() - scan_unix_secs).abs() > 4 * 3600 {
        return None;
    }
    let prev_ts_opt = if times.len() >= 2 {
        let p = &times[times.len() - 2];
        parse_realearth_ts(p).and_then(|pdt| {
            let dt = scan_unix_secs - pdt.timestamp();
            if (900..=7200).contains(&dt) {
                Some((p.clone(), dt))
            } else {
                None
            }
        })
    } else {
        None
    };

    // 2. Determine z=5 Web Mercator tiles covering ±180 km box (usually 1-2 tiles)
    let (lat_min, lon_min) = offset_km_to_latlon(
        lat,
        lon,
        -(GOES_HALF_SPAN_KM as f64),
        -(GOES_HALF_SPAN_KM as f64),
    );
    let (lat_max, lon_max) =
        offset_km_to_latlon(lat, lon, GOES_HALF_SPAN_KM as f64, GOES_HALF_SPAN_KM as f64);
    let (tx0, ty0, _, _) = latlon_to_mercator_tile_px(lat_max, lon_min, GLOBAL_IR_ZOOM);
    let (tx1, ty1, _, _) = latlon_to_mercator_tile_px(lat_min, lon_max, GLOBAL_IR_ZOOM);
    let mut tiles_needed = Vec::new();
    for ty in ty0..=ty1 {
        for tx in tx0..=tx1 {
            tiles_needed.push((tx, ty));
        }
    }
    if tiles_needed.is_empty() || tiles_needed.len() > 4 {
        return None;
    }

    let fetch_tile = |ts: &str, tx: u32, ty: u32| -> Option<RgbaImage> {
        let (dp, tp) = ts.split_once('.')?;
        let dir = cache_dir.join("goes_tiles");
        let _ = fs::create_dir_all(&dir);
        let path = dir.join(format!("globalir_{}_{}_z{}_{}_{}.png", dp, tp, GLOBAL_IR_ZOOM, tx, ty));
        if let Ok(bytes) = fs::read(&path) {
            if let Ok(im) = image::load_from_memory(&bytes) {
                return Some(im.to_rgba8());
            }
        }
        let url = format!(
            "https://realearth.ssec.wisc.edu/tiles/globalir/{}/{}/{}/{}/{}.png",
            dp, tp, GLOBAL_IR_ZOOM, tx, ty
        );
        let resp = crate::cache::http_client_bulk().get(&url).call().ok()?;
        if resp.status() != 200 {
            return None;
        }
        let bytes = crate::cache::read_bounded(resp.into_reader(), 1024 * 1024).ok()?;
        let _ = fs::write(&path, &bytes);
        image::load_from_memory(&bytes).ok().map(|im| im.to_rgba8())
    };

    let prev_ts_str = prev_ts_opt.as_ref().map(|(s, _)| s.clone());
    let (curr_map, prev_map) = std::thread::scope(|s| {
        let mut curr_h = Vec::new();
        let mut prev_h = Vec::new();
        for &(tx, ty) in &tiles_needed {
            let lt = latest_ts.clone();
            curr_h.push(s.spawn(move || ((tx, ty), fetch_tile(&lt, tx, ty))));
            if let Some(ref pt) = prev_ts_str {
                let ptc = pt.clone();
                prev_h.push(s.spawn(move || ((tx, ty), fetch_tile(&ptc, tx, ty))));
            }
        }
        let mut cm = HashMap::new();
        for h in curr_h {
            if let Ok((k, Some(im))) = h.join() {
                cm.insert(k, im);
            }
        }
        let mut pm = HashMap::new();
        for h in prev_h {
            if let Ok((k, Some(im))) = h.join() {
                pm.insert(k, im);
            }
        }
        (cm, pm)
    });

    if curr_map.is_empty() {
        return None;
    }

    let sample_tile = |map: &HashMap<(u32, u32), RgbaImage>, la: f64, lo: f64| -> Option<[u8; 3]> {
        let (tx, ty, px, py) = latlon_to_mercator_tile_px(la, lo, GLOBAL_IR_ZOOM);
        let im = map.get(&(tx, ty))?;
        let p = im.get_pixel(px.min(im.width() - 1), py.min(im.height() - 1));
        if p[3] < 16 {
            return None;
        }
        Some([p[0], p[1], p[2]])
    };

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
        is_direct_abi_l2: false,
        raw_ch07_temp_c: vec![f32::NAN; dim * dim],
        raw_ch02_luma: vec![f32::NAN; dim * dim],
        scan_sun_el_deg: sun_now_el,
    };
    let mut prev_op = if prev_map.is_empty() {
        Vec::new()
    } else {
        vec![0.0_f32; dim * dim]
    };

    for row in 0..dim {
        let north_km =
            GOES_HALF_SPAN_KM as f64 * (1.0 - 2.0 * (row as f64 / (dim - 1) as f64));
        for col in 0..dim {
            let east_km =
                GOES_HALF_SPAN_KM as f64 * (-1.0 + 2.0 * (col as f64 / (dim - 1) as f64));
            let (gla, glo) = offset_km_to_latlon(lat, lon, east_km, north_km);
            let idx = row * dim + col;
            if let Some(rgb) = sample_tile(&curr_map, gla, glo) {
                let (l, m, h, op, t13, alt_m) = classify_goes_pixel(
                    rgb,
                    None,
                    None,
                    sun_now_el,
                    surface_temp_c,
                    target_elev_m,
                    sounding,
                );
                field.low[idx] = l;
                field.mid[idx] = m;
                field.high[idx] = h;
                field.opacity[idx] = op;
                field.temp_c[idx] = t13;
                field.alt_m[idx] = alt_m;
            }
            if !prev_op.is_empty() {
                if let Some(rgb_p) = sample_tile(&prev_map, gla, glo) {
                    let (_, _, _, op_p, _, _) = classify_goes_pixel(
                        rgb_p,
                        None,
                        None,
                        sun_now_el,
                        surface_temp_c,
                        target_elev_m,
                        sounding,
                    );
                    prev_op[idx] = op_p;
                }
            }
        }
    }

    let prev_opt = match (prev_ts_opt, prev_op.is_empty()) {
        (Some((_, dt)), false) => Some((dt, prev_op)),
        _ => None,
    };
    Some((field, scan_unix_secs, prev_opt, global_geo_ir_source_label(lon)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_global_satellite_selection_and_realearth_timestamp_parse() {
        assert_eq!(GoesSatellite::for_location(37.7456, -119.5383), Some(GoesSatellite::Goes18West));
        assert_eq!(GoesSatellite::for_location(40.7128, -74.0060), Some(GoesSatellite::Goes19East));
        assert_eq!(GoesSatellite::for_location(-50.9423, -73.4068), Some(GoesSatellite::Goes19FullDisk));
        assert_eq!(GoesSatellite::for_location(20.7097, -156.2533), Some(GoesSatellite::Goes18FullDisk));
        assert_eq!(GoesSatellite::for_location(-1.4061, 35.1019), Some(GoesSatellite::GlobalGeoIr));
        assert_eq!(GoesSatellite::for_location(46.6003, 11.7244), Some(GoesSatellite::GlobalGeoIr));
        assert_eq!(GoesSatellite::for_location(-45.0312, 168.6626), Some(GoesSatellite::GlobalGeoIr));
        assert_eq!(GoesSatellite::for_location(78.22, 15.65), None);

        let dt = parse_realearth_ts("20261214.030000").expect("valid realearth ts");
        assert_eq!(dt.format("%Y-%m-%dT%H:%M:%S").to_string(), "2026-12-14T03:00:00");
        assert!(global_geo_ir_source_label(35.1).contains("Meteosat"));
        assert!(global_geo_ir_source_label(138.7).contains("Himawari-9"));
    }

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
            ..Default::default()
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
            ..Default::default()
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
    fn test_goes_3d_parallax_filename_and_ir_continuity() {
        // 1. 3D GOES-R Fixed Grid parallax at 45°N, -122°W viewed from GOES-18 (-137.2°W):
        // A 10 km high cirrus cloud projects higher in scan angle (larger y_rad & x_rad) than ground!
        let (x0, y0) = geodetic_to_goes_fixed_grid_rad(
            45.0, -122.0, 0.0, -137.2, 35_786_023.0, 6_378_137.0, 6_356_752.31414,
        )
        .unwrap();
        let (x10, y10) = geodetic_to_goes_fixed_grid_rad(
            45.0, -122.0, 10_000.0, -137.2, 35_786_023.0, 6_378_137.0, 6_356_752.31414,
        )
        .unwrap();
        assert!(y10 > y0 + 1.5e-4, "10 km cloud at 45N must shift poleward in scan angle (y0={y0}, y10={y10})");
        assert!(x10 > x0 + 5e-5, "10 km cloud east of sub-sat must shift eastward in scan angle (x0={x0}, x10={x10})");

        // 2. GOES filename UTC parsing
        let dt = parse_goes_filename_utc(
            "ABI-L2-ACHAC/2026/343/18/OR_ABI-L2-ACHAC-M6_G18_s20263431801172_e20263431803545_c20263431806110.nc",
        )
        .expect("parse GOES scan timestamp");
        assert_eq!(dt.format("%Y-%m-%dT%H:%M:%S").to_string(), "2026-12-09T18:01:17");

        // 3. IR grayscale continuity across luma=249..251 (previously jumped 47.4°C!)
        let t249 = decode_iem_ch13_temp_c([249, 249, 249]);
        let t251 = decode_iem_ch13_temp_c([251, 251, 251]);
        assert!(
            (t249 - t251).abs() < 3.0,
            "IR curve must be continuous across luma=250 (got {} vs {})",
            t249,
            t251
        );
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
