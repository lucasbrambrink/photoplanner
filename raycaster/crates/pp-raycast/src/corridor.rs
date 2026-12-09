//! Full-Corridor (`0–380 km`) Curved-Earth Refractive, Spectral & 3D Stochastic Cloud Ray Integrator.
//!
//! Solves the radiative transfer and topographic + cloud occlusion problem along the full
//! solar line-of-sight from the upper troposphere / stratosphere (`~380 km` ground range)
//! down to a target landmark, viewpoint, or overhead cloud deck:
//!
//! 1. **Curved-Earth + Thermal-Inversion Refraction (`z_ray(s)`)**:
//!    Tracks true ray altitude above mean sea level and local slant angle `alpha_local(s)`
//!    accounting for Earth curvature (`R = 6371 km`) and lapse-rate/inversion-modulated
//!    horizontal refraction (`k = 0.08..0.50`).
//! 2. **Hybrid 1m LiDAR + Far-Field 30m SRTM Solar-Disk Horizon Gate (`0–220 km`)**:
//!    Evaluates finite `0.533°` solar-disk limb visibility across near-field notches and
//!    distant mountain ranges (plus analytical spherical ocean limb beyond `220 km`).
//! 3. **6-Band Spectral Molecular, Stratospheric Chappuis Ozone & CAMS Mie Aerosol Extinction**:
//!    Integrates `[450, 500, 550, 590, 630, 675] nm` optical depth through height-resolved
//!    Rayleigh air density, `14–32 km` Chappuis ozone absorption (`500–650 nm`, essential for
//!    true alpine rose/magenta twilight), and inversion-trapped boundary-layer aerosols.
//! 4. **Altitude-Exact 3D Stochastic Cloud-Chord & Grazing Side-Wall Projection**:
//!    Evaluates cloud bands *only* at the exact distances `s` where `z_ray(s)` intersects
//!    `[base_asl_m, top_asl_m]` (so a `2,693 m` Half Dome sunset ray passes cleanly above a
//!    `600 m` Central Valley Tule fog bank at `75 km`, while properly intersecting `9 km`
//!    Pacific cirrus at `280 km`). Computes Markov/Poisson clear-beam survival probability
//!    `P_clear`, Delta-Eddington cloudy-core transmission, bimodal `P10 / P50 / P90` quantiles,
//!    dominant blocker attribution, overhead cloud-canvas fire, and a compact 2D `(azimuth x altitude)`
//!    `CorridorRadiativeLut` (`180 x 32` RGBA8) for real-time WebGL2 terrain & volumetric rendering.

use crate::cast_horizon_ray;
use pp_terrain::{
    earth_curvature_refraction_drop_custom_m, meters_per_deg_lon, ElevationSurface, HybridTerrain,
    EARTH_RADIUS_M, METERS_PER_DEG_LAT,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// 6-band visible wavelengths in nanometers: Blue (450), Cyan (500), Green (550), Amber (590), Orange-Red (630), Deep Red (675).
pub const SPECTRAL_WAVELENGTHS_NM: [f64; 6] = [450.0, 500.0, 550.0, 590.0, 630.0, 675.0];

/// Sea-level (`1013.25 hPa`) vertical Rayleigh molecular optical depth at `SPECTRAL_WAVELENGTHS_NM`.
pub const TAU_RAYLEIGH_VERTICAL: [f64; 6] = [0.2210, 0.1435, 0.0970, 0.0730, 0.0558, 0.0422];

/// Vertical stratospheric ozone Chappuis-band optical depth per `300 DU` at `SPECTRAL_WAVELENGTHS_NM`.
pub const TAU_OZONE_300DU_VERTICAL: [f64; 6] = [0.0012, 0.0095, 0.0265, 0.0368, 0.0285, 0.0125];

/// Solar angular semi-diameter in degrees (`~16 arcminutes`).
pub const SOLAR_SEMIDIAMETER_DEG: f64 = 0.2665;

/// Default maximum ground range integrated along the solar corridor (`380 km`).
pub const DEFAULT_MAX_CORRIDOR_KM: f64 = 380.0;

/// Default start distance (`4,600 m`) for the WebGL2 far-corridor LUT so local `9 km x 9 km` (`±4.5 km`)
/// DEM & local volumetric fluid shadows are never double-counted.
pub const DEFAULT_LUT_START_DISTANCE_M: f64 = 4_600.0;

/// Maximum altitude encoded in `CorridorRadiativeLut` (`12,500 m` ASL).
pub const LUT_MAX_ALTITUDE_ASL_M: f64 = 12_500.0;

/// Non-linear altitude gamma `z = LUT_MAX_ALTITUDE_ASL_M * v^1.6` concentrating precision in `0–4,500 m`.
pub const LUT_ALTITUDE_GAMMA: f64 = 1.6;

/// Encodes far-field horizon elevation angle `[-6°, +26°]` into `[0.0, 1.0]` for LUT alpha channel.
pub const LUT_HORIZON_MIN_DEG: f64 = -6.0;
pub const LUT_HORIZON_SPAN_DEG: f64 = 32.0;

/// Altitude-resolved cloud layer at a corridor station.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CloudLayerBand {
    /// Layer identifier (`"fog"`, `"low"`, `"mid"`, `"high"`, `"convective"`).
    pub label: String,
    /// Cloud base altitude in meters above mean sea level (ASL).
    pub base_asl_m: f64,
    /// Cloud top altitude in meters above mean sea level (ASL).
    pub top_asl_m: f64,
    /// Fractional horizontal cloud cover in `[0.0, 1.0]`.
    pub cloud_fraction: f64,
    /// Mean vertical optical depth (`tau_perp`) averaged over the grid box (`0.0` = infer physically from thickness & phase).
    #[serde(default)]
    pub optical_depth_vertical: f64,
    /// 3D cellular vertical-to-horizontal aspect ratio `H / D` (`~0.06` stratus/fog, `~0.18` altocumulus, `~0.85` cumulus).
    #[serde(default = "default_aspect_ratio")]
    pub aspect_ratio_h_over_d: f64,
    /// Characteristic horizontal chord scale of individual cloud elements in km (`~1.8` cumulus, `~12.0` stratiform/cirrus).
    #[serde(default = "default_cell_km")]
    pub characteristic_cell_km: f64,
    /// Ice-phase fraction `[0.0 = liquid droplets, 1.0 = cirrus ice crystals]`.
    #[serde(default)]
    pub ice_fraction: f64,
}

fn default_aspect_ratio() -> f64 {
    0.22
}

fn default_cell_km() -> f64 {
    6.0
}

impl CloudLayerBand {
    /// Effective vertical optical depth inside cloudy cores (`tau_in_cloud`).
    #[inline]
    pub fn in_cloud_vertical_tau(&self) -> f64 {
        let c = self.cloud_fraction.clamp(0.0, 1.0);
        if c <= 1e-4 {
            return 0.0;
        }
        let dz_m = (self.top_asl_m - self.base_asl_m).max(60.0);
        if self.optical_depth_vertical > 0.0 {
            // Grid-mean optical depth divided by cloud fraction yields physical in-cloud core tau
            (self.optical_depth_vertical / c.max(0.12)).clamp(0.08, 120.0)
        } else {
            // Physical extinction coefficient (m^-1): dense liquid stratus/cumulus ~0.018/m, mixed ~0.006/m, ice cirrus ~0.0009/m
            let beta_vis = (1.0 - self.ice_fraction) * 0.014 + self.ice_fraction * 0.0011;
            (dz_m * beta_vis * (0.35 + 0.65 * c)).clamp(0.12, 95.0)
        }
    }
}

/// Atmospheric thermodynamic, aerosol, and cloud state at one distance station along a solar corridor.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorridorStationProfile {
    /// Ground distance from the target landmark in km (`0.0 ..= 380.0`).
    pub distance_km: f64,
    /// Optional compass bearing (`0..360°`) of this station from origin (allows multi-sector sunrise + sunset states).
    #[serde(default)]
    pub azimuth_deg: Option<f64>,
    pub lat: f64,
    pub lon: f64,
    #[serde(default)]
    pub surface_elevation_m: f64,
    #[serde(default = "default_surface_temp_c")]
    pub surface_temp_c: f64,
    #[serde(default = "default_surface_pressure_hpa")]
    pub surface_pressure_hpa: f64,
    /// Free-tropospheric environmental lapse rate in `K / km` (standard `6.5`).
    #[serde(default = "default_lapse_rate")]
    pub lapse_rate_k_km: f64,
    /// Base of thermal inversion in meters ASL (`0.0` if none).
    #[serde(default)]
    pub inversion_base_asl_m: f64,
    /// Top of thermal inversion in meters ASL (`0.0` if none).
    #[serde(default)]
    pub inversion_top_asl_m: f64,
    /// Temperature jump `+Delta T` (Kelvin) across `[inversion_base_asl_m, inversion_top_asl_m]`.
    #[serde(default)]
    pub inversion_strength_k: f64,
    /// Planetary boundary layer top in meters ASL.
    #[serde(default = "default_pbl_top_m")]
    pub boundary_layer_top_asl_m: f64,
    /// Column Aerosol Optical Depth at `550 nm` (CAMS / HRRR smoke, haze, marine salt).
    #[serde(default = "default_aod_550")]
    pub aod_550nm: f64,
    /// Angstrom wavelength exponent (`~0.5` coarse sea salt/dust, `~1.4` fine urban/wildfire smoke).
    #[serde(default = "default_angstrom")]
    pub angstrom_exponent: f64,
    /// Aerosol exponential scale height in meters above surface (`~1,500 m`).
    #[serde(default = "default_aerosol_scale_m")]
    pub aerosol_scale_height_m: f64,
    /// Aerosol single-scattering albedo at 550 nm (`~0.985` marine salt, `~0.90` dust, `~0.83` black-carbon wildfire smoke).
    #[serde(default = "default_aerosol_ssa")]
    pub aerosol_ssa: f64,
    /// Total ozone column in Dobson Units (`~300 DU`).
    #[serde(default = "default_ozone_du")]
    pub ozone_du: f64,
    /// Altitude-resolved cloud & fog bands at this station.
    #[serde(default)]
    pub cloud_bands: Vec<CloudLayerBand>,
}

fn default_surface_temp_c() -> f64 {
    14.0
}
fn default_surface_pressure_hpa() -> f64 {
    1013.25
}
fn default_lapse_rate() -> f64 {
    6.5
}
fn default_pbl_top_m() -> f64 {
    2_200.0
}
fn default_aod_550() -> f64 {
    0.08
}
fn default_angstrom() -> f64 {
    1.25
}
fn default_aerosol_scale_m() -> f64 {
    1_650.0
}
fn default_aerosol_ssa() -> f64 {
    0.94
}
fn default_ozone_du() -> f64 {
    300.0
}

/// Canonical 9 stretched free-tropospheric altitude slab edges (`1.2 km -> 12.5 km` ASL)
/// shared bit-for-bit with Python `hrrr_s3.FREE_TROPO_LAYER_EDGES_M`.
pub const FREE_TROPO_LAYERS: usize = 9;
pub const FREE_TROPO_LAYER_EDGES_M: [f64; 10] = [
    1200.0, 1800.0, 2500.0, 3400.0, 4500.0, 5800.0, 7200.0, 8800.0, 10500.0, 12500.0,
];
const FREE_TROPO_ICE_FRAC: [f64; 9] = [0.0, 0.05, 0.12, 0.25, 0.45, 0.72, 0.90, 0.98, 1.0];
const FREE_TROPO_CELL_KM: [f64; 9] = [3.5, 4.2, 6.2, 7.8, 9.2, 11.0, 13.0, 14.0, 15.0];

/// Zero-dependency standard Base64 decoder for compact binary atmospheric grids.
pub fn decode_base64_bytes(input: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity((input.len() * 3) / 4);
    let mut buf: u32 = 0;
    let mut bits: u32 = 0;
    for b in input.bytes() {
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' | b'\n' | b'\r' | b' ' | b'\t' => continue,
            _ => continue,
        };
        buf = (buf << 6) | (val as u32);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xff) as u8);
        }
    }
    out
}

/// Compact 2D hybrid-column atmospheric grid (`N x N`, Row 0 = South, Col 0 = West):
/// - `bl_rgba_b64`: `N*N*4` bytes `[bl_cf/1, bl_base/3000m, bl_top/3500m, bl_tau/30]`
/// - `sfc_rgba_b64`: `N*N*4` bytes `[sfc_elev/4500m, aod_550/2, inv_strength/15K, resolved_conf/1]`
/// - `layers_cf_b64`: `9*N*N` bytes (layer-major) cloud fraction `[0..1]` per free-troposphere slab
/// - `layers_tau_b64`: `9*N*N` bytes (layer-major) vertical optical depth `25 * (u8/255)^2` per slab
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HybridGrid2D {
    pub grid_size: usize,
    pub span_m: f64,
    pub origin_lat: f64,
    pub origin_lon: f64,
    pub bl_rgba_b64: String,
    pub sfc_rgba_b64: String,
    pub layers_cf_b64: String,
    pub layers_tau_b64: String,
}

/// Nested 2D multi-layer atmospheric grid (`near` ~2 km/px @ +/-60 km + `far` ~6 km/px @ +/-380 km).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NestedAtmosphericGrid {
    #[serde(default)]
    pub near: Option<HybridGrid2D>,
    #[serde(default)]
    pub far: Option<HybridGrid2D>,
}

#[derive(Debug, Clone)]
struct DecodedGrid2D {
    grid_size: usize,
    span_m: f64,
    bl_rgba: Vec<u8>,
    sfc_rgba: Vec<u8>,
    layers_cf: Vec<u8>,
    layers_tau: Vec<u8>,
}

#[derive(Debug, Clone)]
struct DecodedNestedGrid {
    near: Option<DecodedGrid2D>,
    far: Option<DecodedGrid2D>,
}

#[derive(Debug, Clone, Copy)]
struct SampledHybridColumn {
    bl_cf: f64,
    bl_base_m: f64,
    bl_top_m: f64,
    bl_tau: f64,
    sfc_elev_m: f64,
    aod_550: f64,
    inv_strength_k: f64,
    resolved_conf: f64,
    layers_cf: [f64; FREE_TROPO_LAYERS],
    layers_tau: [f64; FREE_TROPO_LAYERS],
}

impl DecodedGrid2D {
    fn from_wire(w: &HybridGrid2D) -> Option<Self> {
        let n = w.grid_size;
        if n < 2 || w.span_m <= 1000.0 {
            return None;
        }
        let n2 = n * n;
        let bl_rgba = decode_base64_bytes(&w.bl_rgba_b64);
        let sfc_rgba = decode_base64_bytes(&w.sfc_rgba_b64);
        let layers_cf = decode_base64_bytes(&w.layers_cf_b64);
        let layers_tau = decode_base64_bytes(&w.layers_tau_b64);
        if bl_rgba.len() != n2 * 4
            || sfc_rgba.len() != n2 * 4
            || layers_cf.len() != n2 * FREE_TROPO_LAYERS
            || layers_tau.len() != n2 * FREE_TROPO_LAYERS
        {
            return None;
        }
        Some(Self {
            grid_size: n,
            span_m: w.span_m,
            bl_rgba,
            sfc_rgba,
            layers_cf,
            layers_tau,
        })
    }

    #[inline]
    fn sample(&self, east_m: f64, north_m: f64) -> SampledHybridColumn {
        let n = self.grid_size;
        let n_f = n as f64;
        let half = 0.5 * self.span_m;
        // Cell centers lie at u = (i + 0.5) / N - 0.5 => continuous index fx = ((x + half) / span) * N - 0.5
        let fx = (((east_m + half) / self.span_m) * n_f - 0.5).clamp(0.0, n_f - 1.0001);
        let fy = (((north_m + half) / self.span_m) * n_f - 0.5).clamp(0.0, n_f - 1.0001);
        let i0 = fx.floor() as usize;
        let j0 = fy.floor() as usize;
        let i1 = (i0 + 1).min(n - 1);
        let j1 = (j0 + 1).min(n - 1);
        let tx = fx - i0 as f64;
        let ty = fy - j0 as f64;

        let w00 = (1.0 - tx) * (1.0 - ty);
        let w10 = tx * (1.0 - ty);
        let w01 = (1.0 - tx) * ty;
        let w11 = tx * ty;

        let p00 = j0 * n + i0;
        let p10 = j0 * n + i1;
        let p01 = j1 * n + i0;
        let p11 = j1 * n + i1;

        let bilerp4 = |buf: &[u8], ch: usize| -> f64 {
            let v00 = buf[p00 * 4 + ch] as f64;
            let v10 = buf[p10 * 4 + ch] as f64;
            let v01 = buf[p01 * 4 + ch] as f64;
            let v11 = buf[p11 * 4 + ch] as f64;
            (w00 * v00 + w10 * v10 + w01 * v01 + w11 * v11) / 255.0
        };

        let bl_cf = bilerp4(&self.bl_rgba, 0);
        let bl_base_m = bilerp4(&self.bl_rgba, 1) * 3000.0;
        let bl_top_m = (bilerp4(&self.bl_rgba, 2) * 3500.0).max(bl_base_m + 60.0);
        let bl_tau = bilerp4(&self.bl_rgba, 3) * 30.0;

        let sfc_elev_m = bilerp4(&self.sfc_rgba, 0) * 4500.0;
        let aod_550 = (bilerp4(&self.sfc_rgba, 1) * 2.0).clamp(0.01, 2.5);
        let inv_strength_k = bilerp4(&self.sfc_rgba, 2) * 15.0;
        let resolved_conf = bilerp4(&self.sfc_rgba, 3);

        let n2 = n * n;
        let mut layers_cf = [0.0_f64; FREE_TROPO_LAYERS];
        let mut layers_tau = [0.0_f64; FREE_TROPO_LAYERS];
        for k in 0..FREE_TROPO_LAYERS {
            let base = k * n2;
            let c00 = self.layers_cf[base + p00] as f64;
            let c10 = self.layers_cf[base + p10] as f64;
            let c01 = self.layers_cf[base + p01] as f64;
            let c11 = self.layers_cf[base + p11] as f64;
            layers_cf[k] = ((w00 * c00 + w10 * c10 + w01 * c01 + w11 * c11) / 255.0).clamp(0.0, 1.0);

            let t00 = (self.layers_tau[base + p00] as f64) / 255.0;
            let t10 = (self.layers_tau[base + p10] as f64) / 255.0;
            let t01 = (self.layers_tau[base + p01] as f64) / 255.0;
            let t11 = (self.layers_tau[base + p11] as f64) / 255.0;
            let tau_val =
                25.0 * (w00 * t00 * t00 + w10 * t10 * t10 + w01 * t01 * t01 + w11 * t11 * t11);
            layers_tau[k] = tau_val.clamp(0.0, 25.0);
        }

        SampledHybridColumn {
            bl_cf,
            bl_base_m,
            bl_top_m,
            bl_tau,
            sfc_elev_m,
            aod_550,
            inv_strength_k,
            resolved_conf,
            layers_cf,
            layers_tau,
        }
    }
}

impl DecodedNestedGrid {
    fn from_wire(w: &NestedAtmosphericGrid) -> Option<Self> {
        let near = w.near.as_ref().and_then(DecodedGrid2D::from_wire);
        let far = w.far.as_ref().and_then(DecodedGrid2D::from_wire);
        if near.is_none() && far.is_none() {
            return None;
        }
        Some(Self { near, far })
    }

    #[inline]
    fn sample(&self, east_m: f64, north_m: f64) -> SampledHybridColumn {
        match (&self.near, &self.far) {
            (Some(near), Some(far)) => {
                let half_near = 0.5 * near.span_m;
                let edge_dist = half_near - east_m.abs().max(north_m.abs());
                if edge_dist >= 5_000.0 {
                    near.sample(east_m, north_m)
                } else if edge_dist <= 0.0 {
                    far.sample(east_m, north_m)
                } else {
                    let a = (edge_dist / 5_000.0).clamp(0.0, 1.0);
                    let cn = near.sample(east_m, north_m);
                    let cf = far.sample(east_m, north_m);
                    let mut l_cf = [0.0_f64; FREE_TROPO_LAYERS];
                    let mut l_tau = [0.0_f64; FREE_TROPO_LAYERS];
                    for k in 0..FREE_TROPO_LAYERS {
                        l_cf[k] = a * cn.layers_cf[k] + (1.0 - a) * cf.layers_cf[k];
                        l_tau[k] = a * cn.layers_tau[k] + (1.0 - a) * cf.layers_tau[k];
                    }
                    SampledHybridColumn {
                        bl_cf: a * cn.bl_cf + (1.0 - a) * cf.bl_cf,
                        bl_base_m: a * cn.bl_base_m + (1.0 - a) * cf.bl_base_m,
                        bl_top_m: a * cn.bl_top_m + (1.0 - a) * cf.bl_top_m,
                        bl_tau: a * cn.bl_tau + (1.0 - a) * cf.bl_tau,
                        sfc_elev_m: a * cn.sfc_elev_m + (1.0 - a) * cf.sfc_elev_m,
                        aod_550: a * cn.aod_550 + (1.0 - a) * cf.aod_550,
                        inv_strength_k: a * cn.inv_strength_k + (1.0 - a) * cf.inv_strength_k,
                        resolved_conf: a * cn.resolved_conf + (1.0 - a) * cf.resolved_conf,
                        layers_cf: l_cf,
                        layers_tau: l_tau,
                    }
                }
            }
            (Some(near), None) => near.sample(east_m, north_m),
            (None, Some(far)) => far.sample(east_m, north_m),
            (None, None) => unreachable!(),
        }
    }
}

/// Complete `0–380 km` atmospheric corridor state around a target landmark.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AtmosphericCorridorState {
    /// Primary solar corridor azimuth (`0..360°`) for single-corridor profiles.
    pub azimuth_center_deg: f64,
    /// Maximum corridor integration range in km (`default = 380.0`).
    #[serde(default = "default_max_corridor_km")]
    pub max_corridor_km: f64,
    /// Ordered or multi-sector stations from `0 km` out to `320–380 km`.
    pub stations: Vec<CorridorStationProfile>,
    /// Optional nested 2D multi-layer grid (`±60 km @ ~2 km/px` + `±380 km @ ~6 km/px`) from HRRR + GOES.
    #[serde(default)]
    pub nested_grid: Option<NestedAtmosphericGrid>,
}

fn default_max_corridor_km() -> f64 {
    DEFAULT_MAX_CORRIDOR_KM
}

#[derive(Debug, Clone)]
struct InterpolatedPointState {
    surface_elevation_m: f64,
    surface_temp_k: f64,
    surface_pressure_hpa: f64,
    lapse_rate_k_km: f64,
    inversion_base_asl_m: f64,
    inversion_top_asl_m: f64,
    inversion_strength_k: f64,
    boundary_layer_top_asl_m: f64,
    aod_550nm: f64,
    angstrom_exponent: f64,
    aerosol_scale_height_m: f64,
    aerosol_ssa: f64,
    ozone_du: f64,
}

impl AtmosphericCorridorState {
    /// Clean standard US-atmosphere clear-sky corridor for baseline testing or clear forecasts.
    pub fn clear_standard(origin_lat: f64, origin_lon: f64, origin_elev_m: f64, sun_az_deg: f64) -> Self {
        Self {
            azimuth_center_deg: sun_az_deg,
            max_corridor_km: DEFAULT_MAX_CORRIDOR_KM,
            stations: vec![CorridorStationProfile {
                distance_km: 0.0,
                azimuth_deg: Some(sun_az_deg),
                lat: origin_lat,
                lon: origin_lon,
                surface_elevation_m: origin_elev_m,
                surface_temp_c: 15.0 - 0.0065 * origin_elev_m,
                surface_pressure_hpa: 1013.25 * (1.0 - 2.25577e-5 * origin_elev_m).powf(5.25588),
                lapse_rate_k_km: 6.5,
                inversion_base_asl_m: 0.0,
                inversion_top_asl_m: 0.0,
                inversion_strength_k: 0.0,
                boundary_layer_top_asl_m: (origin_elev_m + 1_600.0).max(2_000.0),
                aod_550nm: 0.07,
                angstrom_exponent: 1.3,
                aerosol_scale_height_m: 1_600.0,
                aerosol_ssa: 0.94,
                ozone_du: 300.0,
                cloud_bands: Vec::new(),
            }],
            nested_grid: None,
        }
    }

    /// Computes normalized station weights for a query `(distance_km, ray_azimuth_deg)`.
    /// Supports both 1D single-azimuth corridors and multi-sector (e.g. sunrise + sunset) station sets.
    fn station_weights(&self, distance_km: f64, ray_azimuth_deg: f64, out: &mut [f64]) {
        let n = self.stations.len();
        if n == 0 {
            return;
        }
        if n == 1 {
            out[0] = 1.0;
            return;
        }

        // Angular alignment factor: at distance 0 km, all sectors share the local origin column;
        // further out along a ray, stations matching `ray_azimuth_deg` dominate smoothly.
        let dist_sector_blend = (distance_km / 25.0).clamp(0.0, 1.0);
        let mut sum_w = 0.0;

        for (i, st) in self.stations.iter().enumerate() {
            let st_az = st.azimuth_deg.unwrap_or(self.azimuth_center_deg);
            let mut d_az = (ray_azimuth_deg - st_az).rem_euclid(360.0);
            if d_az > 180.0 {
                d_az = 360.0 - d_az;
            }
            // Cosine-Gaussian directional kernel (sigma ~ 55 deg far out, isotropic near origin)
            let az_w = (1.0 - dist_sector_blend)
                + dist_sector_blend * (-(d_az * d_az) / (2.0 * 58.0 * 58.0)).exp().max(0.04);

            // Piecewise-tight distance Gaussian kernel adapting to station spacing
            // (tighter when 12+ backoff stations are provided vs legacy 6-station grid)
            let sigma_km = if n >= 12 {
                (6.0 + 0.14 * distance_km).max(5.5)
            } else {
                (10.0 + 0.28 * distance_km).max(8.0)
            };
            let dd = distance_km - st.distance_km;
            let dist_w = (-(dd * dd) / (2.0 * sigma_km * sigma_km)).exp() + 1e-6;

            let w = az_w * dist_w;
            out[i] = w;
            sum_w += w;
        }

        if sum_w > 0.0 {
            let inv = 1.0 / sum_w;
            for w in out.iter_mut().take(n) {
                *w *= inv;
            }
        } else {
            out[0] = 1.0;
        }
    }

    fn interpolate_continuous(&self, weights: &[f64]) -> InterpolatedPointState {
        if self.stations.is_empty() {
            return InterpolatedPointState {
                surface_elevation_m: 0.0,
                surface_temp_k: 288.15,
                surface_pressure_hpa: 1013.25,
                lapse_rate_k_km: 6.5,
                inversion_base_asl_m: 0.0,
                inversion_top_asl_m: 0.0,
                inversion_strength_k: 0.0,
                boundary_layer_top_asl_m: 2_000.0,
                aod_550nm: 0.08,
                angstrom_exponent: 1.25,
                aerosol_scale_height_m: 1_650.0,
                aerosol_ssa: 0.94,
                ozone_du: 300.0,
            };
        }

        let mut surf_z = 0.0;
        let mut temp_k = 0.0;
        let mut press = 0.0;
        let mut lapse = 0.0;
        let mut inv_base = 0.0;
        let mut inv_top = 0.0;
        let mut inv_str = 0.0;
        let mut pbl = 0.0;
        let mut aod = 0.0;
        let mut ang = 0.0;
        let mut h_aer = 0.0;
        let mut ssa = 0.0;
        let mut oz = 0.0;

        for (st, &w) in self.stations.iter().zip(weights.iter()) {
            if w <= 1e-6 {
                continue;
            }
            surf_z += w * st.surface_elevation_m;
            temp_k += w * (st.surface_temp_c + 273.15);
            press += w * st.surface_pressure_hpa;
            lapse += w * st.lapse_rate_k_km;
            inv_base += w * st.inversion_base_asl_m;
            inv_top += w * st.inversion_top_asl_m;
            inv_str += w * st.inversion_strength_k;
            pbl += w * st.boundary_layer_top_asl_m;
            aod += w * st.aod_550nm;
            ang += w * st.angstrom_exponent;
            h_aer += w * st.aerosol_scale_height_m;
            ssa += w * st.aerosol_ssa;
            oz += w * st.ozone_du;
        }

        InterpolatedPointState {
            surface_elevation_m: surf_z,
            surface_temp_k: temp_k.max(210.0),
            surface_pressure_hpa: press.clamp(250.0, 1060.0),
            lapse_rate_k_km: lapse.clamp(0.0, 9.8),
            inversion_base_asl_m: inv_base,
            inversion_top_asl_m: inv_top,
            inversion_strength_k: inv_str.max(0.0),
            boundary_layer_top_asl_m: pbl.max(surf_z + 300.0),
            aod_550nm: aod.clamp(0.005, 4.0),
            angstrom_exponent: ang.clamp(0.1, 2.4),
            aerosol_scale_height_m: h_aer.clamp(400.0, 4500.0),
            aerosol_ssa: ssa.clamp(0.75, 0.995),
            ozone_du: oz.clamp(0.0, 600.0),
        }
    }

    /// Effective horizontal refraction coefficient `k` along the lower troposphere.
    #[inline]
    pub fn effective_refraction_k(&self, ray_azimuth_deg: f64, origin_asl_m: f64) -> f64 {
        if self.stations.is_empty() {
            return 0.135;
        }
        let mut weights = vec![0.0; self.stations.len()];
        self.station_weights(20.0, ray_azimuth_deg, &mut weights);
        let st = self.interpolate_continuous(&weights);

        // Standard dT/dz = -6.5 K/km at sea level (288.15 K, 1013.25 hPa) -> k = 0.135.
        // Geodetic sensitivity dk/d(dT/dz) = 503 * P / T^2 * 1e-3 (includes 1/T^2 cold-air amplification).
        let mut dtdz_k_km = -st.lapse_rate_k_km;
        if st.inversion_strength_k > 0.2 && st.inversion_top_asl_m > st.inversion_base_asl_m + 40.0 {
            let inv_dz_km = ((st.inversion_top_asl_m - st.inversion_base_asl_m) / 1000.0).max(0.08);
            let center_m = 0.5 * (st.inversion_base_asl_m + st.inversion_top_asl_m);
            let half_w = 0.75 * (st.inversion_top_asl_m - st.inversion_base_asl_m) + 350.0;
            let prox = (-((origin_asl_m - center_m) / half_w).powi(2)).exp();
            dtdz_k_km += prox * (st.inversion_strength_k / inv_dz_km + st.lapse_rate_k_km);
        }
        let t_scale = (288.15 / st.surface_temp_k.clamp(210.0, 335.0)).powi(2);
        let p_scale = (st.surface_pressure_hpa / 1013.25).clamp(0.35, 1.08) * t_scale;
        ((0.135 + 0.0061 * (dtdz_k_km + 6.5)) * p_scale).clamp(0.07, 0.48)
    }
}

/// Diagnostic summary of a range slice along the `0–380 km` corridor.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorridorRaySegmentDiag {
    pub range_start_km: f64,
    pub range_end_km: f64,
    pub mean_ray_altitude_asl_m: f64,
    pub clear_beam_survival: f64,
    pub segment_cloud_hit_prob: f64,
    pub aerosol_optical_depth_550: f64,
    pub status_note: String,
}

/// Identifies the single physical feature responsible for the largest beam loss along the corridor.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorridorBlockerAttribution {
    /// `"terrain"`, `"fog"`, `"low"`, `"mid"`, `"high"`, or `"aerosol_haze"`.
    pub blocker_type: String,
    pub distance_km: f64,
    pub altitude_asl_m: f64,
    pub beam_loss_pct: f64,
    pub summary: String,
}

/// Continuous 10 km-increment distance-vs-altitude cross-section slice along the `0–380 km` solar ray.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorridorCrossSectionSample {
    pub distance_km: f64,
    pub ray_altitude_asl_m: f64,
    pub terrain_asl_m: f64,
    pub bl_top_asl_m: f64,
    pub bl_cf: f64,
    pub low_cf: f64,
    pub mid_cf: f64,
    pub high_cf: f64,
    pub ray_cloud_cf: f64,
    pub cumulative_survival: f64,
    pub beam_rgb: [f32; 3],
}

/// Full radiative & stochastic diagnostic for a single Sun-to-Target ray (`0–380 km`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorridorRayResult {
    pub origin_lat: f64,
    pub origin_lon: f64,
    pub origin_asl_m: f64,
    pub sun_azimuth_deg: f64,
    pub sun_elevation_deg: f64,
    pub refraction_k: f64,
    pub terrain_horizon_deg: f64,
    pub far_field_horizon_deg: f64,
    pub terrain_occluder_km: f64,
    /// Fraction `[0.0, 1.0]` of the `0.533°` solar disk clearing the hybrid `1m + SRTM` horizon.
    pub terrain_disk_visibility: f64,
    /// Clear-sky (Rayleigh + Chappuis Ozone + CAMS Mie Aerosol) spectral RGB transmittance `[0..1]`.
    pub clear_sky_rgb: [f32; 3],
    /// Expected full-corridor spectral RGB transmittance `[0..1]` (including terrain disk & stochastic clouds).
    pub expected_beam_rgb: [f32; 3],
    /// Probability `[0.0, 1.0]` of an unobstructed direct beam through both terrain and 3D cloud gaps.
    pub direct_beam_probability: f64,
    /// Bimodal distribution quantiles of broadband direct solar transmittance `[0.0, 1.0]`.
    pub transmittance_p10: f64,
    pub transmittance_p50: f64,
    pub transmittance_p90: f64,
    pub transmittance_expected: f64,
    /// Correlated color temperature (Kelvin) of the surviving direct solar beam (`1850 K .. 5800 K`).
    pub beam_color_kelvin: f64,
    /// Chappuis ozone green-suppression index `[0.0, 1.0]` driving alpine rose/magenta twilight hues.
    pub chappuis_rose_index: f64,
    pub total_rayleigh_od_550: f64,
    pub total_ozone_od_590: f64,
    pub total_aerosol_od_550: f64,
    pub dominant_blocker: Option<CorridorBlockerAttribution>,
    pub segments: Vec<CorridorRaySegmentDiag>,
    /// True when this ray was integrated through the nested 2D multi-layer grid (`near 2 km + far 6 km`).
    #[serde(default)]
    pub used_nested_grid: bool,
    /// Continuous ~10 km resolution cross-section (`0..380 km`) along the refracted ray.
    #[serde(default)]
    pub cross_section: Vec<CorridorCrossSectionSample>,
}

/// Illumination of local overhead cloud decks (`low`, `mid`, `high`) traced independently along the `0–380 km` corridor.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OverheadDeckGlow {
    pub band: String,
    pub deck_altitude_asl_m: f64,
    pub local_cloud_fraction: f64,
    pub corridor_direct_prob: f64,
    pub corridor_transmittance: f64,
    pub underlit_rgb: [f32; 3],
    pub color_kelvin: f64,
    pub canvas_glow_score: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OverheadCanvasReport {
    pub decks: Vec<OverheadDeckGlow>,
    pub composite_canvas_score: f64,
    pub dominant_glow_band: String,
}

/// Directional sky-dome cloud fire score at one `(compass_sector, ring_km)` patch of the sky.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkyDomeSectorGlow {
    pub sector: String,
    pub azimuth_deg: f64,
    pub ring_km: f64,
    pub dominant_band: String,
    pub deck_altitude_asl_m: f64,
    pub cloud_fraction: f64,
    pub primary_fire_score: f64,
    pub alpenglow_fire_score: f64,
    pub primary_rgb: [f32; 3],
    pub alpenglow_rgb: [f32; 3],
    pub alpenglow_kelvin: f64,
}

/// Multi-sector (`8 azimuths x 2 rings [30, 80 km] + 0 km zenith`) directional sky-dome fire forecast.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkyDomeFireReport {
    pub sectors: Vec<SkyDomeSectorGlow>,
    pub best_direction: String,
    pub best_fire_score: f64,
    pub alpenglow_best_direction: String,
    pub alpenglow_best_score: f64,
    pub alpenglow_eval_el_deg: f64,
    pub used_nested_grid: bool,
}

/// Compact 2D `(azimuth_bins x altitude_bins)` Look-Up Table (`RGBA8`) consumed by WebGL2 shaders:
/// - `R, G, B`: Far-corridor (`4.6 km -> 380 km`) expected spectral transmittance `(T_R, T_G, T_B)` at `(az, z_asl)`.
/// - `A`: Far-field SRTM + curved-Earth horizon elevation angle `H_far(az, z_asl)` encoded linearly from `[-6°, +26°]` into `[0, 255]`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorridorRadiativeLut {
    pub az_bins: usize,
    pub alt_bins: usize,
    pub start_distance_m: f64,
    pub max_altitude_asl_m: f64,
    pub altitude_gamma: f64,
    pub horizon_min_deg: f64,
    pub horizon_span_deg: f64,
    pub sun_elevation_deg: f64,
    /// Row-major (`alt_idx * az_bins + az_idx`) packed `RGBA8` (`len = az_bins * alt_bins * 4`).
    pub rgba8: Vec<u8>,
}

impl CorridorRadiativeLut {
    #[inline]
    pub fn bin_to_altitude_m(alt_idx: usize, alt_bins: usize) -> f64 {
        if alt_bins <= 1 {
            return 0.0;
        }
        let v = (alt_idx as f64) / ((alt_bins - 1) as f64);
        LUT_MAX_ALTITUDE_ASL_M * v.powf(LUT_ALTITUDE_GAMMA)
    }

    #[inline]
    pub fn altitude_m_to_v(z_asl_m: f64) -> f64 {
        (z_asl_m / LUT_MAX_ALTITUDE_ASL_M)
            .clamp(0.0, 1.0)
            .powf(1.0 / LUT_ALTITUDE_GAMMA)
    }

    #[inline]
    pub fn encode_horizon_u8(horizon_deg: f64) -> u8 {
        let norm = ((horizon_deg - LUT_HORIZON_MIN_DEG) / LUT_HORIZON_SPAN_DEG).clamp(0.0, 1.0);
        (norm * 255.0).round() as u8
    }

    #[inline]
    pub fn decode_horizon_deg(byte_val: u8) -> f64 {
        LUT_HORIZON_MIN_DEG + (byte_val as f64 / 255.0) * LUT_HORIZON_SPAN_DEG
    }

    /// Bilinearly samples `(T_R, T_G, T_B, H_far_deg)` at `(azimuth_deg, z_asl_m)`.
    pub fn sample(&self, azimuth_deg: f64, z_asl_m: f64) -> ([f32; 3], f64) {
        let u = (azimuth_deg.rem_euclid(360.0) / 360.0) * (self.az_bins as f64);
        let u0 = (u.floor() as usize) % self.az_bins;
        let u1 = (u0 + 1) % self.az_bins;
        let du = (u - u.floor()) as f32;

        let v = Self::altitude_m_to_v(z_asl_m) * ((self.alt_bins - 1) as f64);
        let v0 = (v.floor() as usize).min(self.alt_bins - 1);
        let v1 = (v0 + 1).min(self.alt_bins - 1);
        let dv = (v - v0 as f64) as f32;

        let fetch = |iu: usize, iv: usize| -> [f32; 4] {
            let off = (iv * self.az_bins + iu) * 4;
            [
                self.rgba8[off] as f32 / 255.0,
                self.rgba8[off + 1] as f32 / 255.0,
                self.rgba8[off + 2] as f32 / 255.0,
                self.rgba8[off + 3] as f32 / 255.0,
            ]
        };

        let c00 = fetch(u0, v0);
        let c10 = fetch(u1, v0);
        let c01 = fetch(u0, v1);
        let c11 = fetch(u1, v1);

        let mut out = [0.0_f32; 4];
        for k in 0..4 {
            let a = c00[k] * (1.0 - du) + c10[k] * du;
            let b = c01[k] * (1.0 - du) + c11[k] * du;
            out[k] = a * (1.0 - dv) + b * dv;
        }
        let h_deg = LUT_HORIZON_MIN_DEG + (out[3] as f64) * LUT_HORIZON_SPAN_DEG;
        ([out[0], out[1], out[2]], h_deg)
    }

    /// Encodes the raw `RGBA8` buffer as standard Base64 for compact JSON API responses (`23 KB -> 30.7 KB`).
    pub fn to_base64(&self) -> String {
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let bytes = &self.rgba8;
        let mut out = String::with_capacity((bytes.len() + 2) / 3 * 4);
        let mut i = 0;
        while i + 3 <= bytes.len() {
            let n = ((bytes[i] as u32) << 16) | ((bytes[i + 1] as u32) << 8) | (bytes[i + 2] as u32);
            out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
            out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
            out.push(TABLE[(n & 0x3f) as usize] as char);
            i += 3;
        }
        let rem = bytes.len() - i;
        if rem == 1 {
            let n = (bytes[i] as u32) << 16;
            out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
            out.push('=');
            out.push('=');
        } else if rem == 2 {
            let n = ((bytes[i] as u32) << 16) | ((bytes[i + 1] as u32) << 8);
            out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
            out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
            out.push('=');
        }
        out
    }
}

/// Smooth circular-segment visibility fraction `[0.0, 1.0]` of the `0.533°` solar disk above `horizon_deg`.
#[inline]
pub fn solar_disk_visibility_fraction(sun_center_el_deg: f64, horizon_deg: f64) -> f64 {
    let r = SOLAR_SEMIDIAMETER_DEG;
    let delta = sun_center_el_deg - horizon_deg;
    if delta <= -r {
        0.0
    } else if delta >= r {
        1.0
    } else {
        // Exact area fraction of a unit circle above horizontal cut y = u = -delta / r in [-1, 1]:
        // u = -1 (delta = +r, full disk above) -> acos(-1) = PI -> 1.0
        // u =  0 (delta =  0, half disk above) -> acos(0)  = PI/2 -> 0.5
        // u = +1 (delta = -r, disk below)      -> acos(1)  = 0 -> 0.0
        let u = (-delta / r).clamp(-1.0, 1.0);
        let area_above = u.acos() - u * (1.0 - u * u).max(0.0).sqrt();
        (area_above / std::f64::consts::PI).clamp(0.0, 1.0)
    }
}

/// Converts 6-band spectral transmittance `[450, 500, 550, 590, 630, 675 nm]` to linear sRGB `[R, G, B]`,
/// broadband photopic transmittance, correlated color temperature (Kelvin), and Chappuis rose index.
fn spectral6_to_rgb_and_kelvin(trans: &[f64; 6]) -> ([f32; 3], f64, f64, f64) {
    // CIE-weighted conversion from narrow visible bands to linear sRGB direct sunlight tint
    let r = (0.18 * trans[3] + 0.47 * trans[4] + 0.35 * trans[5]).clamp(0.0, 1.0);
    let g = (0.20 * trans[1] + 0.58 * trans[2] + 0.22 * trans[3]).clamp(0.0, 1.0);
    let b = (0.76 * trans[0] + 0.24 * trans[1]).clamp(0.0, 1.0);

    let photopic = (0.06 * trans[0]
        + 0.14 * trans[1]
        + 0.36 * trans[2]
        + 0.24 * trans[3]
        + 0.13 * trans[4]
        + 0.07 * trans[5])
        .clamp(0.0, 1.0);

    // McCamy / Planckian chromaticity mapping from R/B spectral transmission ratio (5780 K exo-atmospheric sun)
    // Continuous across r -> 0: at rb_ratio = 0.005, 1695 + 4085 * 0.005^0.62 ≈ 1848 K matching the 1850 K fallback.
    let kelvin = if r <= 1e-5 {
        1850.0
    } else {
        let rb_ratio = (b / r.max(1e-5)).clamp(0.005, 1.15);
        (1695.0 + 4085.0 * rb_ratio.powf(0.62)).clamp(1800.0, 5850.0)
    };

    // Chappuis rose index measures continuum-subtracted 590 nm Chappuis ozone absorption trough depth
    // using 3-band continuum weights (-0.227 @ 500 nm, +0.982 @ 550 nm, +0.245 @ 675 nm) that
    // cancel BOTH Rayleigh (lambda^-4) and Mie aerosol (lambda^-alpha) extinction simultaneously,
    // so ozone_du = 0 yields ~0.0 regardless of haze/airmass while 300 DU low-sun ozone yields 0..1.
    let chappuis_rose =
        if trans[1] > 1.0e-12 && trans[2] > 1.0e-10 && trans[3] > 1.0e-10 && trans[5] > 1.0e-9 {
            let chappuis_trough = -0.227 * trans[1].ln() + 0.982 * trans[2].ln()
                + 0.245 * trans[5].ln()
                - trans[3].ln();
            ((chappuis_trough - 0.012) / 0.22).clamp(0.0, 1.0)
        } else {
            0.0
        };

    ([r as f32, g as f32, b as f32], photopic, kelvin, chappuis_rose)
}

/// Quantile of a bimodal direct/cloudy-core radiative distribution with gap probability `p_clear`
/// and cloudy-core transmission `t_cloudy` (modeled with spatial sub-grid partial-limb variance).
fn bimodal_corridor_quantile(p_clear: f64, t_cloudy: f64, q: f64) -> f64 {
    let p_clear = p_clear.clamp(0.0, 1.0);
    let p_blocked = 1.0 - p_clear;
    let t_low = t_cloudy.clamp(0.0, 1.0);
    let q = q.clamp(0.0, 1.0);

    if p_clear >= 0.995 {
        return 1.0;
    }
    if p_clear <= 0.005 {
        return t_low;
    }

    // Sub-grid penumbra transition (up to 9% of probability mass sits on cloud-edge partial solar limbs)
    let edge_mass = 0.36 * p_clear * p_blocked;
    let core_blocked = (p_blocked - 0.5 * edge_mass).max(0.0);
    let core_clear_start = (core_blocked + edge_mass).min(1.0);
    // Guarantee t_low <= clear_floor <= 1.0 for all t_low (including thin cirrus t_low > 0.92)
    let clear_floor = 0.92 + 0.08 * t_low;

    if q <= core_blocked {
        let frac = if core_blocked > 1e-6 {
            q / core_blocked
        } else {
            0.5
        };
        t_low * (0.65 + 0.35 * frac)
    } else if q < core_clear_start {
        let frac = (q - core_blocked) / edge_mass.max(1e-6);
        t_low + (clear_floor - t_low) * frac
    } else {
        let frac = (q - core_clear_start) / (1.0 - core_clear_start).max(1e-6);
        clear_floor + (1.0 - clear_floor) * frac
    }
}

/// Casts only the far-field (`start_dist_m .. max_dist_m`) SRTM curved-Earth horizon across all `alt_bins`
/// altitudes simultaneously in a single radial terrain walk along `azimuth_deg`.
pub fn cast_far_field_multi_alt_horizon(
    terrain: &HybridTerrain,
    origin_lat: f64,
    origin_lon: f64,
    azimuth_deg: f64,
    refraction_k: f64,
    start_dist_m: f64,
    max_dist_m: f64,
    altitudes_asl_m: &[f64],
    out_horizon_deg: &mut [f64],
) {
    assert_eq!(altitudes_asl_m.len(), out_horizon_deg.len());
    let n_alt = altitudes_asl_m.len();
    let k = refraction_k.clamp(0.05, 0.55);

    // Initialize with analytical sea-level curved-Earth limb depression so downward rays from
    // high clouds (e.g. 9,000 m ASL) never shine through the solid ocean sphere beyond max_dist_m.
    let mut max_slopes = vec![0.0_f64; n_alt];
    for i in 0..n_alt {
        let z0 = altitudes_asl_m[i].max(0.0);
        max_slopes[i] = -((2.0 * z0 * (1.0 - k)) / EARTH_RADIUS_M).sqrt();
    }

    let az_rad = azimuth_deg.to_radians();
    let dir_east = az_rad.sin();
    let dir_north = az_rad.cos();
    let m_per_lat = METERS_PER_DEG_LAT;
    let m_per_lon = meters_per_deg_lon(origin_lat).max(1.0);

    let mut d = start_dist_m.max(500.0);
    while d <= max_dist_m {
        let lat = origin_lat + (d * dir_north) / m_per_lat;
        let lon = origin_lon + (d * dir_east) / m_per_lon;
        let z_srtm = terrain.far_srtm.elevation_m(lat, lon);
        let drop = earth_curvature_refraction_drop_custom_m(d, k);
        let z_eff = z_srtm - drop;
        let inv_d = 1.0 / d;

        for i in 0..n_alt {
            let slope = (z_eff - altitudes_asl_m[i]) * inv_d;
            if slope > max_slopes[i] {
                max_slopes[i] = slope;
            }
        }

        if d < 12_000.0 {
            d += 25.0;
        } else if d < 40_000.0 {
            d += 50.0;
        } else if d < 100_000.0 {
            d += 90.0;
        } else {
            d += 150.0;
        }
    }

    for i in 0..n_alt {
        out_horizon_deg[i] = max_slopes[i].atan().to_degrees();
    }
}

/// Core internal integrator for atmospheric + cloud optical transport along `[start_dist_m, max_dist_m]`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn integrate_atmospheric_corridor_range(
    corridor: &AtmosphericCorridorState,
    decoded_grid: Option<&DecodedNestedGrid>,
    ray_offset_east_m: f64,
    ray_offset_north_m: f64,
    terrain_origin: Option<(&HybridTerrain, f64, f64)>,
    origin_asl_m: f64,
    ray_azimuth_deg: f64,
    ray_elevation_deg: f64,
    refraction_k: f64,
    start_dist_m: f64,
    max_dist_m: f64,
    collect_diagnostics: bool,
) -> (
    [f64; 6], // clear_sky_trans
    [f64; 6], // expected_cloud_plus_sky_trans
    f64,      // p_clear_cloud
    f64,      // t_cloudy_core_550
    f64,      // rayleigh_od_550
    f64,      // ozone_od_590
    f64,      // aerosol_od_550
    Option<CorridorBlockerAttribution>,
    Vec<CorridorRaySegmentDiag>,
    Vec<CorridorCrossSectionSample>,
) {
    let n_stations = corridor.stations.len();
    let mut weights = vec![0.0_f64; n_stations.max(1)];

    let az_rad = ray_azimuth_deg.to_radians();
    let dir_east = az_rad.sin();
    let dir_north = az_rad.cos();
    let offset_along_ray_m = ray_offset_east_m * dir_east + ray_offset_north_m * dir_north;

    let alpha0_rad = ray_elevation_deg.clamp(-5.0, 89.5).to_radians();
    let tan_alpha0 = alpha0_rad.tan();
    const K_STD: f64 = 0.135;
    let k_sfc = refraction_k.clamp(0.05, 0.55);
    let k_base = k_sfc.min(K_STD);
    let k_excess = (k_sfc - K_STD).max(0.0);
    let r_eff_init = EARTH_RADIUS_M / (1.0 - k_sfc);

    let mut tau_mol_aer = [0.0_f64; 6];
    let mut tau_rayleigh_550 = 0.0_f64;
    let mut tau_ozone_590 = 0.0_f64;
    let mut tau_aerosol_550 = 0.0_f64;

    // Separate thin/ice (cirrus) vs thick/liquid (fog/low/mid) cloud regimes to avoid
    // Jensen's inequality collapse when 90% thin cirrus overlies 10% broken cumulus.
    let mut sum_hazard_thin = 0.0_f64;
    let mut sum_uncond_tau_thin = 0.0_f64;
    let mut sum_single_tau_thin = 0.0_f64;
    let mut max_cf_thin = 0.0_f64;

    let mut sum_hazard_thick = 0.0_f64;
    let mut sum_uncond_tau_thick = 0.0_f64;
    let mut sum_single_tau_thick = 0.0_f64;
    let mut max_cf_thick = 0.0_f64;

    // Cumulative slant airmass budgets per band (replaces buggy per-step clamp)
    let mut bl_airmass_used = 0.0_f64;
    let mut slab_airmass_used = [0.0_f64; FREE_TROPO_LAYERS];
    let mut st_band_airmass_used = [0.0_f64; 4]; // 0=fog, 1=low, 2=mid, 3=high

    // Initial inversion lid estimate from origin station for k_local ducting decay
    let mut inv_lid_for_k_m = 1_200.0_f64;
    if !corridor.stations.is_empty() {
        corridor.station_weights(0.0, ray_azimuth_deg, &mut weights);
        let st0 = corridor.interpolate_continuous(&weights);
        if st0.inversion_strength_k > 0.3 && st0.inversion_top_asl_m > st0.surface_elevation_m + 50.0 {
            inv_lid_for_k_m = st0.inversion_top_asl_m.clamp(250.0, 4_500.0);
        }
    }

    let mut worst_cloud_score = 0.0_f64;
    let mut worst_cloud_blocker: Option<(String, f64, f64, f64)> = None;
    let mut worst_aer_score = 0.0_f64;
    let mut worst_aer_blocker: Option<(String, f64, f64, f64)> = None;
    let mut max_col_aod_550 = 0.0_f64;

    // Track adjacent free-troposphere slab transitions for gentle vertical overlap correlation
    let mut active_slab_k: Option<usize> = None;
    let mut active_slab_max_cf = 0.0_f64;
    let mut prev_adj_slab_cf = 0.0_f64;
    let mut prev_adj_slab_dz = 1_500.0_f64;

    // 6 diagnostic range buckets: [0-5, 5-25, 25-65, 65-130, 130-230, 230-380] km
    let seg_bounds_km: [(f64, f64); 6] = [
        (0.0, 5.0),
        (5.0, 25.0),
        (25.0, 65.0),
        (65.0, 130.0),
        (130.0, 230.0),
        (230.0, 380.0),
    ];
    let mut seg_alt_sum = [0.0_f64; 6];
    let mut seg_steps = [0usize; 6];
    let mut seg_hazard = [0.0_f64; 6];
    let mut seg_aer_od = [0.0_f64; 6];
    let mut seg_under_fog_margin_m = [f64::NEG_INFINITY; 6];

    // Continuous 10 km cross-section sampling (`0, 10, 20, ..., 380 km`) when diagnostics requested
    let mut cross_section: Vec<CorridorCrossSectionSample> = if collect_diagnostics {
        Vec::with_capacity(40)
    } else {
        Vec::new()
    };
    let mut next_cs_km = 0.0_f64;
    let m_per_lat = METERS_PER_DEG_LAT;
    let m_per_lon_origin = terrain_origin
        .map(|(_, olat, _)| meters_per_deg_lon(olat).max(1.0))
        .unwrap_or(111_000.0);

    // Helper: Gamma-weighted heterogeneous direct transmission + two-stream Eddington diffuse skyglow
    let cloudy_regime_trans = |tau_raw: f64, g_asym: f64, cloud_frac: f64| -> f64 {
        if tau_raw <= 1e-6 {
            return 1.0;
        }
        // Cahalan/Oreopoulos Gamma heterogeneity: broken clouds (nu ~ 2.4) transmit substantially
        // more sunlight through thin patches than homogeneous plane-parallel sheets (nu ~ 7.0).
        let nu = 2.4 + 4.6 * ((cloud_frac - 0.55) / 0.45).clamp(0.0, 1.0);
        let tau_de = tau_raw * (1.0 - g_asym * g_asym);
        let t_direct_het = (1.0 + tau_de / nu).powf(-nu);
        // Conservative two-stream Eddington diffuse transmittance
        let t_diff = 1.0 / (1.0 + 0.75 * (1.0 - g_asym) * tau_raw);
        let diff_couple = (0.16 + 0.16 * ((g_asym - 0.74) / 0.14).clamp(0.0, 1.0)).clamp(0.16, 0.32);
        (t_direct_het * (1.0 - diff_couple) + t_diff * diff_couple).clamp(0.0, 1.0)
    };

    let combine_two_regime_cloud_trans = |h_thin: f64,
                                          u_tau_thin: f64,
                                          s_tau_thin: f64,
                                          cf_thin: f64,
                                          h_thick: f64,
                                          u_tau_thick: f64,
                                          s_tau_thick: f64,
                                          cf_thick: f64|
     -> (f64, f64, f64) {
        let p_clear_thin = (-h_thin).exp().clamp(0.0, 1.0);
        let t_thin = if p_clear_thin < 0.998 && u_tau_thin > 0.0 {
            let single_floor = if h_thin > 1e-6 {
                (0.45 * (s_tau_thin / h_thin)).max(0.05)
            } else {
                0.05
            };
            let mean_tau = (u_tau_thin / (1.0 - p_clear_thin).max(0.01)).clamp(single_floor, 60.0);
            // Hexagonal cirrus asymmetry g ≈ 0.78 (1 - g^2 ≈ 0.39)
            cloudy_regime_trans(mean_tau, 0.78, cf_thin)
        } else {
            1.0
        };
        let exp_thin = p_clear_thin + (1.0 - p_clear_thin) * t_thin;

        let p_clear_thick = (-h_thick).exp().clamp(0.0, 1.0);
        let t_thick = if p_clear_thick < 0.998 && u_tau_thick > 0.0 {
            let single_floor = if h_thick > 1e-6 {
                (0.45 * (s_tau_thick / h_thick)).max(0.08)
            } else {
                0.08
            };
            let mean_tau = (u_tau_thick / (1.0 - p_clear_thick).max(0.01)).clamp(single_floor, 180.0);
            // Liquid water droplet asymmetry g ≈ 0.85 (1 - g^2 ≈ 0.28)
            cloudy_regime_trans(mean_tau, 0.85, cf_thick)
        } else {
            1.0
        };
        let exp_thick = p_clear_thick + (1.0 - p_clear_thick) * t_thick;

        let p_clear_all = (p_clear_thin * p_clear_thick).clamp(0.0, 1.0);
        let exp_all = (exp_thin * exp_thick).clamp(0.0, 1.0);
        let t_cloudy_eff = if p_clear_all < 0.998 {
            ((exp_all - p_clear_all) / (1.0 - p_clear_all).max(1e-4)).clamp(0.0, 1.0)
        } else {
            1.0
        };
        (p_clear_all, t_cloudy_eff, exp_all)
    };

    // Extend molecular Rayleigh + stratospheric Chappuis ozone (15-42 km ASL) past the tropospheric
    // cloud corridor `max_dist_m` until the curved-Earth ray exits `z_ray_m > 45_000 m`
    // (1,250 km ensures `-2.5°` post-sunset cirrus rays traverse the full far-side Chappuis ozone layer).
    let atmo_limit_m = max_dist_m.max(1_250_000.0);
    let abs_tan0 = tan_alpha0.abs().max(0.01);

    let mut s_m = start_dist_m.max(0.0);
    let mut z_cur_m = origin_asl_m + s_m * tan_alpha0 + (s_m * s_m) / (2.0 * r_eff_init);
    let mut slope_cur = tan_alpha0 + s_m / r_eff_init;
    let mut hit_earth = z_cur_m < -150.0;

    while !hit_earth && s_m < atmo_limit_m {
        let in_weather_corridor = s_m < max_dist_m;
        let base_ds_m: f64 = if !in_weather_corridor {
            8_000.0
        } else if s_m < 10_000.0 {
            250.0
        } else if s_m < 40_000.0 {
            600.0
        } else if s_m < 120_000.0 {
            1_250.0
        } else {
            2_500.0
        };
        let max_dz_m: f64 = if in_weather_corridor { 250.0 } else { 900.0 };
        let ds_m = base_ds_m.min(max_dz_m / abs_tan0).max(2.0);

        let step_end_m = if in_weather_corridor {
            (s_m + ds_m).min(max_dist_m)
        } else {
            (s_m + ds_m).min(atmo_limit_m)
        };
        let step_horiz_m = step_end_m - s_m;
        let s_mid_m = s_m + 0.5 * step_horiz_m;
        s_m = step_end_m;
        if step_horiz_m <= 0.0 {
            break;
        }

        // Height-dependent curved-Earth + refracted ray kinematics:
        // Honors low high-altitude `k_base < 0.135` AND anchors inversion ducting (`k_excess`)
        // to the real observed/modeled `inv_lid_for_k_m` instead of a hardcoded 1,200 m lid.
        let k_local = (k_base * (-z_cur_m.max(0.0) / 8_434.0).exp()
            + k_excess * (-(z_cur_m - inv_lid_for_k_m).max(0.0) / 1_000.0).exp())
        .clamp(0.0, 0.55);
        let inv_r_eff = (1.0 - k_local) / EARTH_RADIUS_M;
        let z_ray_m = z_cur_m
            + 0.5 * step_horiz_m * slope_cur
            + 0.125 * step_horiz_m * step_horiz_m * inv_r_eff;
        let dz_ds = slope_cur + 0.5 * step_horiz_m * inv_r_eff;
        z_cur_m += step_horiz_m * slope_cur + 0.5 * step_horiz_m * step_horiz_m * inv_r_eff;
        slope_cur += step_horiz_m * inv_r_eff;

        if z_ray_m > 45_000.0 {
            // Above stratospheric ozone layer; negligible remaining optical depth
            break;
        }
        if z_ray_m < -150.0 {
            // Below solid Earth/ocean surface
            hit_earth = true;
            break;
        }

        let dz_step_m = (step_horiz_m * dz_ds).abs();
        let ds_path_m = (step_horiz_m * step_horiz_m + dz_step_m * dz_step_m).sqrt();

        let s_km = s_mid_m * 0.001;
        // Account for displaced sky-dome patch offset along the solar azimuth in station lookup
        let station_query_km = ((s_mid_m + offset_along_ray_m).max(0.0) * 0.001)
            .min(max_dist_m * 0.001);
        corridor.station_weights(station_query_km, ray_azimuth_deg, &mut weights);
        let mut st = corridor.interpolate_continuous(&weights);

        let sampled_col = if in_weather_corridor {
            decoded_grid.map(|g| {
                let em = ray_offset_east_m + s_mid_m * dir_east;
                let nm = ray_offset_north_m + s_mid_m * dir_north;
                g.sample(em, nm)
            })
        } else {
            None
        };

        if let Some(col) = sampled_col {
            let orig_sfc_elev_m = st.surface_elevation_m;
            st.surface_elevation_m = col.sfc_elev_m;
            let dz_sfc = col.sfc_elev_m - orig_sfc_elev_m;
            if dz_sfc.abs() > 1.0 {
                st.surface_pressure_hpa =
                    (st.surface_pressure_hpa * (-dz_sfc / 8_434.0).exp()).clamp(450.0, 1060.0);
                st.surface_temp_k =
                    (st.surface_temp_k - st.lapse_rate_k_km * 0.001 * dz_sfc).clamp(216.65, 330.0);
            }
            st.aod_550nm = col.aod_550;
            if col.inv_strength_k > 0.3 {
                st.inversion_strength_k = col.inv_strength_k;
                st.inversion_base_asl_m = col.bl_base_m;
                st.inversion_top_asl_m = col.bl_top_m;
                inv_lid_for_k_m = col.bl_top_m.clamp(250.0, 4_500.0);
            }
        }

        // 1. Exact hydrostatic Rayleigh molecular scattering (troposphere + isothermal stratosphere)
        const G0: f64 = 9.80665;
        const R_DRY: f64 = 287.058;
        const H_RAYLEIGH_0: f64 = R_DRY * 288.15 / G0;
        let agl_signed_m = z_ray_m - st.surface_elevation_m;
        let agl_m = agl_signed_m.max(0.0);
        let agl_hydro_m = agl_signed_m.max(-2_500.0);
        let lapse_m = st.lapse_rate_k_km * 0.001;
        let p_sfc = st.surface_pressure_hpa;
        let t_sfc = st.surface_temp_k;
        let rho_rel = if lapse_m.abs() >= 1e-4 {
            let z_trop = ((t_sfc - 216.65) / lapse_m).clamp(0.0, 11_000.0);
            let alpha = G0 / (R_DRY * lapse_m);
            if agl_hydro_m <= z_trop {
                let t_local = (t_sfc - lapse_m * agl_hydro_m).clamp(210.0, 340.0);
                let t_ratio = (t_local / t_sfc).clamp(0.4, 1.5);
                (p_sfc / 1013.25) * (288.15 / t_sfc) * t_ratio.powf(alpha - 1.0)
            } else {
                let t_trop = (t_sfc - lapse_m * z_trop).max(210.0);
                let p_trop = p_sfc * (t_trop / t_sfc).clamp(0.4, 1.5).powf(alpha);
                let h_trop = R_DRY * t_trop / G0;
                (p_trop / 1013.25) * (288.15 / t_trop) * (-(agl_hydro_m - z_trop) / h_trop).exp()
            }
        } else {
            let h_iso = R_DRY * t_sfc / G0;
            (p_sfc / 1013.25) * (288.15 / t_sfc) * (-agl_hydro_m / h_iso).exp()
        };
        let d_rayleigh_base = (ds_path_m / H_RAYLEIGH_0) * rho_rel.clamp(0.0, 1.35);

        // 2. Stratospheric Chappuis ozone absorption (12-36 km Gaussian centered at 22.5 km)
        let oz_z0 = 22_500.0;
        let oz_sigma = 5_200.0;
        let oz_gauss = (-(z_ray_m - oz_z0).powi(2) / (2.0 * oz_sigma * oz_sigma)).exp()
            / (2.50662827 * oz_sigma);
        let d_ozone_scale = ds_path_m * oz_gauss * (st.ozone_du / 300.0);

        // 3. CAMS / Boundary-Layer Mie aerosol extinction with Single-Scattering Albedo (SSA)
        //    Clean marine salt (SSA ~ 0.985) preserves forward-scattered solar aureole brightness,
        //    while absorbing wildfire black carbon (SSA ~ 0.82) strongly attenuates & browns the beam.
        let h_aer = st.aerosol_scale_height_m;
        let z_step_lo = z_ray_m - 0.5 * dz_step_m;
        let (lid_asl, w_below, w_above) = if st.inversion_strength_k > 0.5
            && st.inversion_top_asl_m > st.surface_elevation_m
        {
            (
                st.inversion_top_asl_m,
                1.0 + (0.22 * st.inversion_strength_k).min(1.4),
                0.22,
            )
        } else {
            (st.boundary_layer_top_asl_m + 600.0, 1.0, 0.35)
        };
        let lid_agl = (lid_asl - st.surface_elevation_m).max(0.0);
        let f_above = (-lid_agl / h_aer).exp();
        let norm = (w_below * (1.0 - f_above) + w_above * f_above).max(0.05);
        let f_step_below = if dz_step_m > 1e-3 {
            ((lid_asl - z_step_lo) / dz_step_m).clamp(0.0, 1.0)
        } else if z_ray_m <= lid_asl {
            1.0
        } else {
            0.0
        };
        let inv_trap = (f_step_below * w_below + (1.0 - f_step_below) * w_above) / norm;
        let beta_aer_550 = (st.aod_550nm / h_aer) * (-agl_m / h_aer).exp() * inv_trap;
        let d_aer_550 = ds_path_m * beta_aer_550;

        // Forward-scattering aureole credit scales with SSA (marine 0.985 -> 0.78x ext, black-carbon 0.82 -> 1.06x ext)
        let ssa_ext_factor = (1.0 - 0.24 * (st.aerosol_ssa - 0.85) / 0.14).clamp(0.76, 1.12);

        tau_rayleigh_550 += TAU_RAYLEIGH_VERTICAL[2] * d_rayleigh_base;
        tau_ozone_590 += TAU_OZONE_300DU_VERTICAL[3] * d_ozone_scale;
        tau_aerosol_550 += d_aer_550;

        for b in 0..6 {
            let wl_ratio = SPECTRAL_WAVELENGTHS_NM[b] / 550.0;
            let d_aer_b = d_aer_550 * wl_ratio.powf(-st.angstrom_exponent) * ssa_ext_factor;
            tau_mol_aer[b] += TAU_RAYLEIGH_VERTICAL[b] * d_rayleigh_base
                + TAU_OZONE_300DU_VERTICAL[b] * d_ozone_scale
                + d_aer_b;
        }

        let step_km = (step_horiz_m * 0.001).max(0.25);

        if in_weather_corridor {
            if st.aod_550nm > max_col_aod_550 {
                max_col_aod_550 = st.aod_550nm;
            }
            let aer_density = d_aer_550 / step_km;
            if st.aod_550nm > 0.22 && aer_density > 0.012 && aer_density > worst_aer_score {
                worst_aer_score = aer_density;
                worst_aer_blocker = Some(("aerosol_haze".to_string(), s_km, z_ray_m, aer_density));
            }
        }

        if !in_weather_corridor {
            continue;
        }

        // 4. Altitude-exact 3D stochastic cloud-chord & grazing turret side-wall hazard
        let mut step_hazard = 0.0_f64;
        let mut step_ray_cloud_cf = 0.0_f64;

        if let Some(col) = sampled_col {
            // 4A. Nested 2D Hybrid-Column Cloud Integration (sharp BL fog/stratus + 9 free-tropo slabs)
            let resolved_porosity_scale = 1.0 + 0.35 * col.resolved_conf;

            // Boundary-layer fog/stratus band
            let mut bl_active_cf = 0.0_f64;
            let bl_c = col.bl_cf.clamp(0.0, 0.992);
            if bl_c > 0.005 && col.bl_top_m > col.bl_base_m + 10.0 {
                if z_ray_m >= col.bl_base_m && z_ray_m <= col.bl_top_m {
                    bl_active_cf = bl_c;
                    step_ray_cloud_cf = step_ray_cloud_cf.max(bl_c);
                    let h_band = (col.bl_top_m - col.bl_base_m).max(80.0);
                    let base_cell_km = if bl_c > 0.65 { 14.0 } else { 5.5 };
                    let cell_d_m = (base_cell_km * 1000.0 * resolved_porosity_scale).max(350.0);
                    let neg_ln_clear = -(1.0 - bl_c).max(0.012).ln();
                    let du_vert = (dz_step_m / h_band) * neg_ln_clear;
                    let du_grazing = (step_horiz_m / cell_d_m) * neg_ln_clear * (1.0 - 0.50 * bl_c);
                    let d_lambda = (du_vert * du_vert + du_grazing * du_grazing).sqrt();

                    let tau_core_vert = if col.bl_tau > 0.0 {
                        (col.bl_tau / bl_c.max(0.12)).clamp(0.15, 90.0)
                    } else {
                        (h_band * 0.014 * (0.35 + 0.65 * bl_c)).clamp(0.15, 90.0)
                    };
                    // Cumulative slant airmass budget cap (max 6.5 across entire BL traversal)
                    let max_slant_airmass = 6.5;
                    let rem_am = (max_slant_airmass - bl_airmass_used).max(0.0);
                    let eff_band_frac = (ds_path_m / h_band).min(rem_am);
                    bl_airmass_used += eff_band_frac;
                    let d_uncond_tau = bl_c * tau_core_vert * eff_band_frac;

                    step_hazard += d_lambda;
                    sum_hazard_thick += d_lambda;
                    sum_uncond_tau_thick += d_uncond_tau;
                    sum_single_tau_thick += d_lambda * tau_core_vert;
                    max_cf_thick = max_cf_thick.max(bl_c);

                    let loss_weight = d_lambda * (1.0 - (-tau_core_vert * 0.45).exp());
                    let loss_density = loss_weight / step_km;
                    if loss_density > worst_cloud_score {
                        worst_cloud_score = loss_density;
                        worst_cloud_blocker = Some(("fog".to_string(), s_km, z_ray_m, loss_density));
                    }
                } else if collect_diagnostics && bl_c > 0.25 && z_ray_m > col.bl_top_m {
                    let margin = z_ray_m - col.bl_top_m;
                    for (si, &(lo, hi)) in seg_bounds_km.iter().enumerate() {
                        if s_km >= lo && s_km < hi && margin > seg_under_fog_margin_m[si] {
                            seg_under_fog_margin_m[si] = margin;
                        }
                    }
                }
            }

            // Active free-tropospheric altitude slab (`1.2..12.5 km` ASL)
            if z_ray_m >= FREE_TROPO_LAYER_EDGES_M[0]
                && z_ray_m < FREE_TROPO_LAYER_EDGES_M[FREE_TROPO_LAYERS]
            {
                let mut slab_k = 0usize;
                while slab_k + 1 < FREE_TROPO_LAYERS
                    && z_ray_m >= FREE_TROPO_LAYER_EDGES_M[slab_k + 1]
                {
                    slab_k += 1;
                }
                let raw_c = col.layers_cf[slab_k].clamp(0.0, 0.992);
                let bl_overlaps_slab = slab_k <= 2 && z_ray_m <= col.bl_top_m && bl_active_cf > 0.005;
                let c = if bl_overlaps_slab {
                    (raw_c - bl_active_cf).max(0.0)
                } else {
                    raw_c
                };

                if active_slab_k != Some(slab_k) {
                    if let Some(prev_k) = active_slab_k {
                        if prev_k.abs_diff(slab_k) == 1 {
                            prev_adj_slab_cf = active_slab_max_cf;
                            let h_prev = FREE_TROPO_LAYER_EDGES_M[prev_k + 1]
                                - FREE_TROPO_LAYER_EDGES_M[prev_k];
                            let h_cur = FREE_TROPO_LAYER_EDGES_M[slab_k + 1]
                                - FREE_TROPO_LAYER_EDGES_M[slab_k];
                            prev_adj_slab_dz = 0.5 * (h_prev + h_cur);
                        } else {
                            prev_adj_slab_cf = 0.0;
                        }
                    }
                    active_slab_k = Some(slab_k);
                    active_slab_max_cf = 0.0;
                }
                active_slab_max_cf = active_slab_max_cf.max(raw_c.max(bl_active_cf));

                if c > 0.005 {
                    step_ray_cloud_cf = step_ray_cloud_cf.max(raw_c);
                    let h_band = (FREE_TROPO_LAYER_EDGES_M[slab_k + 1]
                        - FREE_TROPO_LAYER_EDGES_M[slab_k])
                        .max(120.0);
                    let ice = FREE_TROPO_ICE_FRAC[slab_k];
                    let cell_d_m =
                        (FREE_TROPO_CELL_KM[slab_k] * 1000.0 * resolved_porosity_scale).max(350.0);

                    let alpha_corr = (-prev_adj_slab_dz / 2_000.0).exp().clamp(0.0, 0.70);
                    let overlap_ratio = (prev_adj_slab_cf / c.max(1e-4)).min(1.0);
                    let vert_corr = (1.0 - alpha_corr * overlap_ratio).clamp(0.25, 1.0);
                    let grazing_corr = (1.0 - 0.35 * alpha_corr * overlap_ratio).clamp(0.65, 1.0);

                    let neg_ln_clear = -(1.0 - c).max(0.012).ln();
                    let du_vert = (dz_step_m / h_band) * neg_ln_clear * vert_corr;
                    let du_grazing =
                        (step_horiz_m / cell_d_m) * neg_ln_clear * (1.0 - 0.50 * c) * grazing_corr;
                    let d_lambda = (du_vert * du_vert + du_grazing * du_grazing).sqrt();

                    // Cumulative slant airmass cap per slab (liquid 6.5, cirrus 3.8)
                    let max_slant_airmass = 6.5 * (1.0 - ice) + 3.8 * ice;
                    let rem_am = (max_slant_airmass - slab_airmass_used[slab_k]).max(0.0);
                    let eff_band_frac = (ds_path_m / h_band).min(rem_am);
                    slab_airmass_used[slab_k] += eff_band_frac;

                    let grid_tau = if bl_overlaps_slab && raw_c > 1e-4 {
                        col.layers_tau[slab_k] * (c / raw_c)
                    } else {
                        col.layers_tau[slab_k]
                    };
                    let tau_core_vert = if grid_tau > 0.0 {
                        let denom_c = if bl_overlaps_slab {
                            raw_c.max(0.12)
                        } else {
                            c.max(0.12)
                        };
                        (col.layers_tau[slab_k] / denom_c).clamp(0.08, 95.0)
                    } else {
                        let beta_vis = (1.0 - ice) * 0.012 + ice * 0.0011;
                        (h_band * beta_vis * (0.35 + 0.65 * raw_c)).clamp(0.10, 95.0)
                    };
                    let d_uncond_tau = c * tau_core_vert * eff_band_frac;

                    step_hazard += d_lambda;
                    if ice >= 0.5 {
                        sum_hazard_thin += d_lambda;
                        sum_uncond_tau_thin += d_uncond_tau;
                        sum_single_tau_thin += d_lambda * tau_core_vert;
                        max_cf_thin = max_cf_thin.max(c);
                    } else {
                        sum_hazard_thick += d_lambda;
                        sum_uncond_tau_thick += d_uncond_tau;
                        sum_single_tau_thick += d_lambda * tau_core_vert;
                        max_cf_thick = max_cf_thick.max(c);
                    }

                    let loss_weight = d_lambda * (1.0 - (-tau_core_vert * 0.45).exp());
                    let loss_density = loss_weight / step_km;
                    if loss_density > worst_cloud_score {
                        worst_cloud_score = loss_density;
                        let lbl = if slab_k <= 1 {
                            "low"
                        } else if slab_k <= 4 {
                            "mid"
                        } else {
                            "high"
                        };
                        worst_cloud_blocker = Some((lbl.to_string(), s_km, z_ray_m, loss_density));
                    }
                }
            } else {
                active_slab_k = None;
                active_slab_max_cf = 0.0;
                prev_adj_slab_cf = 0.0;
            }
        } else {
            // 4B. Station-based Fallback: interpolate cloud_fraction BEFORE applying -ln(1 - c)
            // across 4 canonical bands (fog, low, mid, high) to prevent >3x edge hazard inflation!
            let mut b_cf = [0.0_f64; 4];
            let mut b_h = [0.0_f64; 4];
            let mut b_cell = [0.0_f64; 4];
            let mut b_tau = [0.0_f64; 4];
            let mut b_ice = [0.0_f64; 4];
            let mut b_w = [0.0_f64; 4];

            for (st_idx, station) in corridor.stations.iter().enumerate() {
                let w_st = weights[st_idx];
                if w_st < 0.02 {
                    continue;
                }
                for band in &station.cloud_bands {
                    let c = band.cloud_fraction.clamp(0.0, 0.992);
                    if c <= 0.005 || band.top_asl_m <= band.base_asl_m + 10.0 {
                        continue;
                    }
                    let b_idx = if band.label == "fog" {
                        0
                    } else if band.label == "low" || band.base_asl_m < 3_000.0 {
                        1
                    } else if band.label == "mid" || band.base_asl_m < 6_800.0 {
                        2
                    } else {
                        3
                    };
                    if z_ray_m >= band.base_asl_m && z_ray_m <= band.top_asl_m {
                        let h_band = (band.top_asl_m - band.base_asl_m).max(80.0);
                        let cell_d_m = (band.characteristic_cell_km.max(0.25) * 1000.0)
                            .min((h_band / band.aspect_ratio_h_over_d.max(0.03)).max(250.0));
                        b_cf[b_idx] += w_st * c;
                        b_h[b_idx] += w_st * c * h_band;
                        b_cell[b_idx] += w_st * c * cell_d_m;
                        b_tau[b_idx] += w_st * c * band.in_cloud_vertical_tau();
                        b_ice[b_idx] += w_st * c * band.ice_fraction;
                        b_w[b_idx] += w_st * c;
                    } else if collect_diagnostics
                        && (b_idx == 0 || b_idx == 1)
                        && c > 0.25
                        && z_ray_m > band.top_asl_m
                    {
                        let margin = z_ray_m - band.top_asl_m;
                        for (si, &(lo, hi)) in seg_bounds_km.iter().enumerate() {
                            if s_km >= lo && s_km < hi && margin > seg_under_fog_margin_m[si] {
                                seg_under_fog_margin_m[si] = margin;
                            }
                        }
                    }
                }
            }

            let band_labels = ["fog", "low", "mid", "high"];
            for b_idx in 0..4 {
                let c = b_cf[b_idx].clamp(0.0, 0.992);
                if c <= 0.005 || b_w[b_idx] <= 1e-6 {
                    continue;
                }
                step_ray_cloud_cf = step_ray_cloud_cf.max(c);
                let h_band = (b_h[b_idx] / b_w[b_idx]).max(80.0);
                let cell_d_m = (b_cell[b_idx] / b_w[b_idx]).max(250.0);
                let tau_core_vert = (b_tau[b_idx] / b_w[b_idx]).clamp(0.08, 95.0);
                let ice = (b_ice[b_idx] / b_w[b_idx]).clamp(0.0, 1.0);

                let neg_ln_clear = -(1.0 - c).max(0.012).ln();
                let du_vert = (dz_step_m / h_band) * neg_ln_clear;
                let du_grazing = (step_horiz_m / cell_d_m) * neg_ln_clear * (1.0 - 0.50 * c);
                let d_lambda = (du_vert * du_vert + du_grazing * du_grazing).sqrt();

                let max_slant_airmass = 6.5 * (1.0 - ice) + 3.8 * ice;
                let rem_am = (max_slant_airmass - st_band_airmass_used[b_idx]).max(0.0);
                let eff_band_frac = (ds_path_m / h_band).min(rem_am);
                st_band_airmass_used[b_idx] += eff_band_frac;
                let d_uncond_tau = c * tau_core_vert * eff_band_frac;

                step_hazard += d_lambda;
                if ice >= 0.5 {
                    sum_hazard_thin += d_lambda;
                    sum_uncond_tau_thin += d_uncond_tau;
                    sum_single_tau_thin += d_lambda * tau_core_vert;
                    max_cf_thin = max_cf_thin.max(c);
                } else {
                    sum_hazard_thick += d_lambda;
                    sum_uncond_tau_thick += d_uncond_tau;
                    sum_single_tau_thick += d_lambda * tau_core_vert;
                    max_cf_thick = max_cf_thick.max(c);
                }

                let loss_weight = d_lambda * (1.0 - (-tau_core_vert * 0.45).exp());
                let loss_density = loss_weight / step_km;
                if loss_density > worst_cloud_score {
                    worst_cloud_score = loss_density;
                    worst_cloud_blocker =
                        Some((band_labels[b_idx].to_string(), s_km, z_ray_m, loss_density));
                }
            }
        }

        if collect_diagnostics {
            for (si, &(lo, hi)) in seg_bounds_km.iter().enumerate() {
                if s_km >= lo && s_km < hi {
                    seg_alt_sum[si] += z_ray_m;
                    seg_steps[si] += 1;
                    seg_hazard[si] += step_hazard;
                    seg_aer_od[si] += d_aer_550;
                    break;
                }
            }

            if s_km >= next_cs_km && next_cs_km <= max_dist_m * 0.001 + 0.1 {
                let terr_z = if let Some((terr, olat, olon)) = terrain_origin {
                    let qlat = olat + (ray_offset_north_m + s_mid_m * dir_north) / m_per_lat;
                    let qlon = olon + (ray_offset_east_m + s_mid_m * dir_east) / m_per_lon_origin;
                    if s_mid_m < 5_000.0 {
                        terr.elevation_m(qlat, qlon)
                    } else {
                        terr.far_srtm.elevation_m(qlat, qlon)
                    }
                } else {
                    st.surface_elevation_m
                };

                let (bl_top, bl_cf_v, low_cf_v, mid_cf_v, high_cf_v) = if let Some(col) = sampled_col
                {
                    let lo = col.layers_cf[0].max(col.layers_cf[1]).max(col.bl_cf);
                    let mi = col.layers_cf[2]
                        .max(col.layers_cf[3])
                        .max(col.layers_cf[4]);
                    let hi = col.layers_cf[5]
                        .max(col.layers_cf[6])
                        .max(col.layers_cf[7])
                        .max(col.layers_cf[8]);
                    (col.bl_top_m, col.bl_cf, lo, mi, hi)
                } else {
                    let mut bl_t = st.inversion_top_asl_m;
                    let mut bl_c = 0.0_f64;
                    let mut lo_c = 0.0_f64;
                    let mut mi_c = 0.0_f64;
                    let mut hi_c = 0.0_f64;
                    for (si_idx, station) in corridor.stations.iter().enumerate() {
                        let w_s = weights[si_idx];
                        if w_s < 0.02 {
                            continue;
                        }
                        for b in &station.cloud_bands {
                            let cf = b.cloud_fraction.clamp(0.0, 1.0);
                            if b.label == "fog" {
                                bl_c += w_s * cf;
                                bl_t = bl_t.max(b.top_asl_m);
                            } else if b.label == "low" || b.base_asl_m < 3_000.0 {
                                lo_c += w_s * cf;
                            } else if b.label == "mid" || b.base_asl_m < 6_800.0 {
                                mi_c += w_s * cf;
                            } else {
                                hi_c += w_s * cf;
                            }
                        }
                    }
                    (bl_t, bl_c.min(1.0), lo_c.max(bl_c).min(1.0), mi_c.min(1.0), hi_c.min(1.0))
                };

                let (cum_p, _, cum_t_cloud) = combine_two_regime_cloud_trans(
                    sum_hazard_thin,
                    sum_uncond_tau_thin,
                    sum_single_tau_thin,
                    max_cf_thin,
                    sum_hazard_thick,
                    sum_uncond_tau_thick,
                    sum_single_tau_thick,
                    max_cf_thick,
                );
                let mut cur_spec = [0.0_f64; 6];
                for b in 0..6 {
                    cur_spec[b] = (-tau_mol_aer[b]).exp().clamp(0.0, 1.0) * cum_t_cloud;
                }
                let (cur_rgb, _, _, _) = spectral6_to_rgb_and_kelvin(&cur_spec);

                cross_section.push(CorridorCrossSectionSample {
                    distance_km: (s_km * 10.0).round() / 10.0,
                    ray_altitude_asl_m: z_ray_m.round(),
                    terrain_asl_m: terr_z.max(0.0).round(),
                    bl_top_asl_m: bl_top.round(),
                    bl_cf: (bl_cf_v * 1000.0).round() / 1000.0,
                    low_cf: (low_cf_v * 1000.0).round() / 1000.0,
                    mid_cf: (mid_cf_v * 1000.0).round() / 1000.0,
                    high_cf: (high_cf_v * 1000.0).round() / 1000.0,
                    ray_cloud_cf: (step_ray_cloud_cf * 1000.0).round() / 1000.0,
                    cumulative_survival: (cum_p * 1000.0).round() / 1000.0,
                    beam_rgb: cur_rgb,
                });
                next_cs_km = (s_km / 10.0).floor() * 10.0 + 10.0;
            }
        }
    }

    let (p_clear_cloud, t_cloudy_core, expected_cloud_trans, clear_sky_trans, expected_total_trans) =
        if hit_earth {
            (0.0, 0.0, 0.0, [0.0_f64; 6], [0.0_f64; 6])
        } else {
            let (p_clear, t_cloudy, exp_cloud) = combine_two_regime_cloud_trans(
                sum_hazard_thin,
                sum_uncond_tau_thin,
                sum_single_tau_thin,
                max_cf_thin,
                sum_hazard_thick,
                sum_uncond_tau_thick,
                sum_single_tau_thick,
                max_cf_thick,
            );

            let mut clear_trans = [0.0_f64; 6];
            let mut exp_trans = [0.0_f64; 6];
            for b in 0..6 {
                let ts = (-tau_mol_aer[b]).exp().clamp(0.0, 1.0);
                clear_trans[b] = ts;
                exp_trans[b] = ts * exp_cloud;
            }
            (p_clear, t_cloudy, exp_cloud, clear_trans, exp_trans)
        };

    let cloud_loss_pct = (1.0 - expected_cloud_trans) * 100.0;
    let aer_excess_loss_pct =
        (1.0 - (-3.0 * (max_col_aod_550 - 0.065).max(0.0)).exp()) * 100.0;
    let chosen_blocker = if cloud_loss_pct >= aer_excess_loss_pct || worst_aer_blocker.is_none() {
        worst_cloud_blocker.map(|(k, d, a, _)| (k, d, a, cloud_loss_pct))
    } else {
        worst_aer_blocker.map(|(k, d, a, _)| (k, d, a, aer_excess_loss_pct))
    };

    let blocker_attr = chosen_blocker.and_then(|(kind, dist_km, alt_m, loss_pct)| {
        if loss_pct < 6.0 {
            None
        } else {
            let summary = if kind == "aerosol_haze" {
                format!(
                    "Boundary-layer haze/smoke around {:.0} km ({:.0} m ASL, -{:.0}% beam)",
                    dist_km, alt_m, loss_pct
                )
            } else {
                format!(
                    "{} cloud deck at {:.0} km ({:.0} m ASL, -{:.0}% beam)",
                    kind.to_uppercase(),
                    dist_km,
                    alt_m,
                    loss_pct
                )
            };
            Some(CorridorBlockerAttribution {
                blocker_type: kind,
                distance_km: (dist_km * 10.0).round() / 10.0,
                altitude_asl_m: alt_m.round(),
                beam_loss_pct: (loss_pct * 10.0).round() / 10.0,
                summary,
            })
        }
    });

    let mut segments = Vec::new();
    if collect_diagnostics {
        let mut cum_hazard = 0.0_f64;
        for (si, &(lo, hi)) in seg_bounds_km.iter().enumerate() {
            if seg_steps[si] == 0 {
                continue;
            }
            cum_hazard += seg_hazard[si];
            let seg_hit = (1.0 - (-seg_hazard[si]).exp()).clamp(0.0, 1.0);
            let mean_alt = seg_alt_sum[si] / (seg_steps[si] as f64);
            let status_note = if seg_hit > 0.35 {
                format!(
                    "Ray ({:.0} m ASL) intersects cloud band ({:.0}% chord hit)",
                    mean_alt,
                    seg_hit * 100.0
                )
            } else if seg_under_fog_margin_m[si] > 50.0 {
                format!(
                    "Ray ({:.0} m ASL) clears underlying fog/low deck (+{:.0} m margin)",
                    mean_alt, seg_under_fog_margin_m[si]
                )
            } else {
                format!("Clear corridor aloft ({:.0} m ASL)", mean_alt)
            };
            segments.push(CorridorRaySegmentDiag {
                range_start_km: lo,
                range_end_km: hi,
                mean_ray_altitude_asl_m: mean_alt.round(),
                clear_beam_survival: ((-cum_hazard).exp() * 1000.0).round() / 1000.0,
                segment_cloud_hit_prob: (seg_hit * 1000.0).round() / 1000.0,
                aerosol_optical_depth_550: (seg_aer_od[si] * 1000.0).round() / 1000.0,
                status_note,
            });
        }
    }

    (
        clear_sky_trans,
        expected_total_trans,
        p_clear_cloud,
        t_cloudy_core,
        tau_rayleigh_550,
        tau_ozone_590,
        tau_aerosol_550,
        blocker_attr,
        segments,
        cross_section,
    )
}

#[allow(clippy::too_many_arguments)]
fn evaluate_corridor_ray_with_decoded(
    terrain: &HybridTerrain,
    corridor: &AtmosphericCorridorState,
    decoded_grid: Option<&DecodedNestedGrid>,
    ray_offset_east_m: f64,
    ray_offset_north_m: f64,
    origin_lat: f64,
    origin_lon: f64,
    origin_asl_m: f64,
    sun_azimuth_deg: f64,
    sun_elevation_deg: f64,
    collect_diagnostics: bool,
) -> CorridorRayResult {
    let ground_asl_m = terrain.elevation_m(origin_lat, origin_lon);
    let origin_asl_m = origin_asl_m.max(ground_asl_m + 1.8);
    let refraction_k = corridor.effective_refraction_k(sun_azimuth_deg, origin_asl_m);
    let max_terrain_m = 200_000.0;

    // 1. Hybrid 1m + SRTM near-field horizon (<= 12 km) + dynamic refraction_k far-field horizon (12..200 km)
    let near_only = cast_horizon_ray(
        terrain,
        origin_lat,
        origin_lon,
        origin_asl_m,
        sun_azimuth_deg,
        DEFAULT_LUT_START_DISTANCE_M,
    );
    let mut far_h = [0.0_f64; 1];
    cast_far_field_multi_alt_horizon(
        terrain,
        origin_lat,
        origin_lon,
        sun_azimuth_deg,
        refraction_k,
        DEFAULT_LUT_START_DISTANCE_M,
        max_terrain_m,
        &[origin_asl_m],
        &mut far_h,
    );

    let effective_horizon_deg = near_only.horizon_elevation_deg.max(far_h[0]);
    let disk_vis = solar_disk_visibility_fraction(sun_elevation_deg, effective_horizon_deg);

    // 2. Integrate molecular + ozone + aerosol + 3D stochastic clouds out to 380 km
    let max_corridor_m = corridor.max_corridor_km.clamp(40.0, 420.0) * 1000.0;
    let (
        clear_sky_trans,
        expected_atmo_trans,
        p_clear_cloud,
        t_cloudy_core,
        rayleigh_od,
        ozone_od,
        aerosol_od,
        atmo_blocker,
        segments,
        cross_section,
    ) = integrate_atmospheric_corridor_range(
        corridor,
        decoded_grid,
        ray_offset_east_m,
        ray_offset_north_m,
        if collect_diagnostics {
            Some((terrain, origin_lat, origin_lon))
        } else {
            None
        },
        origin_asl_m,
        sun_azimuth_deg,
        sun_elevation_deg,
        refraction_k,
        0.0,
        max_corridor_m,
        collect_diagnostics,
    );

    let (clear_rgb, clear_photopic, _, _) = spectral6_to_rgb_and_kelvin(&clear_sky_trans);
    let mut full_trans = [0.0_f64; 6];
    for b in 0..6 {
        full_trans[b] = expected_atmo_trans[b] * disk_vis;
    }
    let (expected_rgb, expected_photopic, kelvin, rose_idx) =
        spectral6_to_rgb_and_kelvin(&full_trans);

    let det_factor = disk_vis * clear_photopic;
    let t_p10 = det_factor * bimodal_corridor_quantile(p_clear_cloud, t_cloudy_core, 0.10);
    let t_p50 = det_factor * bimodal_corridor_quantile(p_clear_cloud, t_cloudy_core, 0.50);
    let t_p90 = det_factor * bimodal_corridor_quantile(p_clear_cloud, t_cloudy_core, 0.90);

    let far_wins = far_h[0] > near_only.horizon_elevation_deg + 1e-4;
    let dominant_blocker = if disk_vis < 0.5 {
        if far_wins {
            Some(CorridorBlockerAttribution {
                blocker_type: "terrain".to_string(),
                distance_km: 45.0,
                altitude_asl_m: origin_asl_m + 45_000.0 * effective_horizon_deg.to_radians().tan(),
                beam_loss_pct: ((1.0 - disk_vis) * 1000.0).round() / 10.0,
                summary: format!(
                    "Distant topographic horizon ({:.2}°, far-field ridge) blocks {:.0}% of solar disk",
                    effective_horizon_deg,
                    (1.0 - disk_vis) * 100.0
                ),
            })
        } else {
            let dist_km = near_only.occluder_distance_m * 0.001;
            Some(CorridorBlockerAttribution {
                blocker_type: "terrain".to_string(),
                distance_km: (dist_km * 10.0).round() / 10.0,
                altitude_asl_m: near_only.occluder_height_m,
                beam_loss_pct: ((1.0 - disk_vis) * 1000.0).round() / 10.0,
                summary: format!(
                    "Topographic horizon ({:.2}°) at {:.1} km ({:.0} m ASL) blocks {:.0}% of solar disk",
                    effective_horizon_deg,
                    dist_km,
                    near_only.occluder_height_m,
                    (1.0 - disk_vis) * 100.0
                ),
            })
        }
    } else {
        atmo_blocker
    };

    CorridorRayResult {
        origin_lat,
        origin_lon,
        origin_asl_m: (origin_asl_m * 10.0).round() / 10.0,
        sun_azimuth_deg: (sun_azimuth_deg * 100.0).round() / 100.0,
        sun_elevation_deg: (sun_elevation_deg * 100.0).round() / 100.0,
        refraction_k: (refraction_k * 1000.0).round() / 1000.0,
        terrain_horizon_deg: (effective_horizon_deg * 1000.0).round() / 1000.0,
        far_field_horizon_deg: (far_h[0] * 1000.0).round() / 1000.0,
        terrain_occluder_km: if far_wins {
            45.0
        } else {
            (near_only.occluder_distance_m * 0.01).round() / 10.0
        },
        terrain_disk_visibility: (disk_vis * 1000.0).round() / 1000.0,
        clear_sky_rgb: clear_rgb,
        expected_beam_rgb: expected_rgb,
        direct_beam_probability: disk_vis * p_clear_cloud,
        transmittance_p10: t_p10,
        transmittance_p50: t_p50,
        transmittance_p90: t_p90,
        transmittance_expected: expected_photopic,
        beam_color_kelvin: kelvin.round(),
        chappuis_rose_index: (rose_idx * 1000.0).round() / 1000.0,
        total_rayleigh_od_550: (rayleigh_od * 1000.0).round() / 1000.0,
        total_ozone_od_590: (ozone_od * 1000.0).round() / 1000.0,
        total_aerosol_od_550: (aerosol_od * 1000.0).round() / 1000.0,
        dominant_blocker,
        segments,
        used_nested_grid: decoded_grid.is_some(),
        cross_section,
    }
}

/// Evaluates the full `0–380 km` Sun-to-Target corridor ray from `(origin_lat, origin_lon, origin_asl_m)`.
pub fn evaluate_corridor_ray(
    terrain: &HybridTerrain,
    corridor: &AtmosphericCorridorState,
    origin_lat: f64,
    origin_lon: f64,
    origin_asl_m: f64,
    sun_azimuth_deg: f64,
    sun_elevation_deg: f64,
) -> CorridorRayResult {
    let decoded = corridor
        .nested_grid
        .as_ref()
        .and_then(DecodedNestedGrid::from_wire);
    evaluate_corridor_ray_with_decoded(
        terrain,
        corridor,
        decoded.as_ref(),
        0.0,
        0.0,
        origin_lat,
        origin_lon,
        origin_asl_m,
        sun_azimuth_deg,
        sun_elevation_deg,
        true,
    )
}

#[inline]
fn score_cloud_deck_glow(
    local_frac: f64,
    deck_tau: f64,
    ice_fraction: f64,
    cos_scatter: f64,
    sun_elevation_deg: f64,
    ray: &CorridorRayResult,
) -> f64 {
    let coverage_bell = if local_frac < 0.03 {
        0.0
    } else if local_frac <= 0.55 {
        (local_frac / 0.55).powf(0.75)
    } else {
        (1.0 - (local_frac - 0.55) / 0.65).clamp(0.28, 1.0)
    };
    let tau = deck_tau.clamp(0.02, 80.0);
    let tau_rise = 1.0 - (-tau / 0.45).exp();
    let tau_dark = 1.0 - 0.42 * ((tau - 14.0) / 36.0).clamp(0.0, 1.0);
    let phase_bonus = 1.0 + 0.08 * ice_fraction.clamp(0.0, 1.0);
    let scat_factor = (0.88 + 0.20 * (0.5 * (cos_scatter.clamp(-1.0, 1.0) + 1.0))).clamp(0.84, 1.12);
    let micro_factor = (tau_rise * tau_dark * phase_bonus * scat_factor).clamp(0.15, 1.18);

    let warmth_factor = (1.0 + 0.35 * ((4200.0 - ray.beam_color_kelvin) / 2000.0).clamp(0.0, 1.0)
        + 0.22 * ray.chappuis_rose_index)
        .min(1.45);
    let red_warm_beam = (ray.expected_beam_rgb[0] as f64).max(ray.transmittance_expected);
    let twilight_sky_ref =
        0.020 + 0.45 * ((sun_elevation_deg + 2.8) / 8.8).clamp(0.0, 1.0).powi(2);
    let beam_contrast = (red_warm_beam / twilight_sky_ref).clamp(0.0, 1.0);
    (74.0 * coverage_bell * micro_factor * beam_contrast * warmth_factor).clamp(0.0, 100.0)
}

/// Evaluates whether local overhead `low`, `mid`, and `high` cloud decks above `(origin_lat, origin_lon)`
/// receive direct underlit golden/crimson corridor sunlight from `[0..380 km]` (including post-sunset cloud fire!).
pub fn evaluate_overhead_cloud_canvas(
    terrain: &HybridTerrain,
    corridor: &AtmosphericCorridorState,
    origin_lat: f64,
    origin_lon: f64,
    sun_azimuth_deg: f64,
    sun_elevation_deg: f64,
) -> OverheadCanvasReport {
    let decoded = corridor
        .nested_grid
        .as_ref()
        .and_then(DecodedNestedGrid::from_wire);
    let ground_z = terrain.elevation_m(origin_lat, origin_lon);
    let mut weights = vec![0.0_f64; corridor.stations.len().max(1)];
    corridor.station_weights(0.0, sun_azimuth_deg, &mut weights);

    let origin_col = decoded.as_ref().map(|g| g.sample(0.0, 0.0));

    // Extract representative local cloud bases & fractions for low / mid / high
    let targets = [
        ("low", (ground_z + 900.0).max(1_800.0)),
        ("mid", (ground_z + 2_400.0).max(4_400.0)),
        ("high", 8_400.0),
    ];

    let mut decks = Vec::with_capacity(3);
    let mut best_score = 0.0_f64;
    let mut best_band = "none".to_string();

    for (name, default_base_m) in targets {
        let (local_frac, deck_z, deck_tau, deck_ice) = if let Some(col) = origin_col {
            let range = match name {
                "low" => 0..2,
                "mid" => 2..5,
                _ => 5..9,
            };
            let mut max_cf = 0.0_f64;
            let mut base_z = default_base_m;
            let mut tau = if name == "high" { 1.4 } else if name == "mid" { 4.5 } else { 10.0 };
            let mut ice = if name == "high" { 1.0 } else if name == "mid" { 0.35 } else { 0.0 };
            for k in range {
                if col.layers_cf[k] > max_cf {
                    max_cf = col.layers_cf[k];
                    base_z = FREE_TROPO_LAYER_EDGES_M[k];
                    if col.layers_tau[k] > 0.01 {
                        tau = (col.layers_tau[k] / col.layers_cf[k].max(0.12)).clamp(0.1, 60.0);
                    }
                    ice = FREE_TROPO_ICE_FRAC[k];
                }
            }
            let mut used_bl = false;
            if name == "low" && col.bl_base_m > ground_z + 60.0 && col.bl_cf > max_cf {
                max_cf = col.bl_cf;
                base_z = col.bl_base_m;
                if col.bl_tau > 0.01 {
                    tau = (col.bl_tau / col.bl_cf.max(0.12)).clamp(0.15, 60.0);
                }
                ice = 0.0;
                used_bl = true;
            }
            let min_deck_z = if used_bl {
                ground_z + 60.0
            } else {
                ground_z + 150.0
            };
            (max_cf.clamp(0.0, 1.0), base_z.max(min_deck_z), tau, ice)
        } else {
            let mut frac_sum = 0.0_f64;
            let mut base_sum = 0.0_f64;
            let mut tau_sum = 0.0_f64;
            let mut ice_sum = 0.0_f64;
            let mut w_sum = 0.0_f64;

            for (i, st) in corridor.stations.iter().enumerate() {
                let w = weights[i];
                if w < 0.05 {
                    continue;
                }
                for b in &st.cloud_bands {
                    let matches = match name {
                        "low" => b.label == "low" || (b.base_asl_m < 3_400.0 && b.label != "fog"),
                        "mid" => {
                            b.label == "mid" || (b.base_asl_m >= 3_400.0 && b.base_asl_m < 6_800.0)
                        }
                        _ => b.label == "high" || b.base_asl_m >= 6_800.0,
                    };
                    if matches {
                        frac_sum += w * b.cloud_fraction.clamp(0.0, 1.0);
                        base_sum += w * b.base_asl_m;
                        tau_sum += w * b.in_cloud_vertical_tau();
                        ice_sum += w * b.ice_fraction;
                        w_sum += w;
                    }
                }
            }

            let lf = if w_sum > 0.0 {
                (frac_sum / w_sum).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let dz = if w_sum > 0.0 {
                (base_sum / w_sum).max(ground_z + 150.0)
            } else {
                default_base_m
            };
            let tau = if w_sum > 0.0 {
                (tau_sum / w_sum).clamp(0.1, 60.0)
            } else if name == "high" {
                1.4
            } else {
                4.5
            };
            let ice = if w_sum > 0.0 {
                (ice_sum / w_sum).clamp(0.0, 1.0)
            } else if name == "high" {
                1.0
            } else {
                0.2
            };
            (lf, dz, tau, ice)
        };

        // Observer-to-cloud line-of-sight attenuation: thick low/fog clouds strictly below
        // `deck_z - 300 m` obscure the viewer's upward sightline to an elevated mid/high canvas.
        let lower_obstruction = if let Some(col) = origin_col {
            let mut obs = 0.0_f64;
            if col.bl_cf > 0.05 && col.bl_base_m < deck_z - 300.0 && col.bl_top_m > ground_z + 10.0
            {
                obs = 1.0 - (1.0 - obs) * (1.0 - col.bl_cf.clamp(0.0, 1.0));
            }
            if name != "low" {
                for k in 0..2 {
                    if FREE_TROPO_LAYER_EDGES_M[k] < deck_z - 300.0
                        && FREE_TROPO_LAYER_EDGES_M[k + 1] > ground_z + 10.0
                        && col.layers_cf[k] > 0.05
                    {
                        obs = 1.0 - (1.0 - obs) * (1.0 - col.layers_cf[k].clamp(0.0, 1.0));
                    }
                }
            }
            obs.clamp(0.0, 1.0)
        } else {
            let mut obs_sum = 0.0_f64;
            let mut obs_w_sum = 0.0_f64;
            for (i, st) in corridor.stations.iter().enumerate() {
                let w = weights[i];
                if w < 0.05 {
                    continue;
                }
                let mut st_obs = 0.0_f64;
                for b in &st.cloud_bands {
                    let is_lower_blocker = if name == "low" {
                        b.label == "fog"
                    } else {
                        b.label == "fog" || b.label == "low" || b.base_asl_m < 3_400.0
                    };
                    if is_lower_blocker
                        && b.base_asl_m < deck_z - 300.0
                        && b.top_asl_m > ground_z + 10.0
                        && b.cloud_fraction > 0.05
                    {
                        st_obs = 1.0 - (1.0 - st_obs) * (1.0 - b.cloud_fraction.clamp(0.0, 1.0));
                    }
                }
                obs_sum += w * st_obs;
                obs_w_sum += w;
            }
            if obs_w_sum > 0.0 {
                (obs_sum / obs_w_sum).clamp(0.0, 1.0)
            } else {
                0.0
            }
        };

        // Illuminate the cloud deck's underside from just below `base_asl_m` so the ray
        // does not march horizontally through the target deck's own interior above the viewer.
        let underside_ray_z = (deck_z - 40.0).max(ground_z + 20.0);

        let ray = evaluate_corridor_ray_with_decoded(
            terrain,
            corridor,
            decoded.as_ref(),
            0.0,
            0.0,
            origin_lat,
            origin_lon,
            underside_ray_z,
            sun_azimuth_deg,
            sun_elevation_deg,
            false,
        );

        let los_factor = (1.0 - lower_obstruction).clamp(0.0, 1.0).powf(1.20);
        let glow_score =
            score_cloud_deck_glow(local_frac, deck_tau, deck_ice, 0.2, sun_elevation_deg, &ray)
                * los_factor;

        if glow_score > best_score {
            best_score = glow_score;
            best_band = name.to_string();
        }

        decks.push(OverheadDeckGlow {
            band: name.to_string(),
            deck_altitude_asl_m: deck_z.round(),
            local_cloud_fraction: (local_frac * 1000.0).round() / 1000.0,
            corridor_direct_prob: ray.direct_beam_probability,
            corridor_transmittance: ray.transmittance_expected,
            underlit_rgb: ray.expected_beam_rgb,
            color_kelvin: ray.beam_color_kelvin,
            canvas_glow_score: (glow_score * 10.0).round() / 10.0,
        });
    }

    // Weighted combination of best deck + secondary textural layer
    let mut sorted_scores: Vec<f64> = decks.iter().map(|d| d.canvas_glow_score).collect();
    sorted_scores.sort_by(|a, b| b.partial_cmp(a).unwrap());
    let composite = (sorted_scores.first().copied().unwrap_or(0.0) * 0.82
        + sorted_scores.get(1).copied().unwrap_or(0.0) * 0.18)
        .clamp(0.0, 100.0);

    OverheadCanvasReport {
        decks,
        composite_canvas_score: (composite * 10.0).round() / 10.0,
        dominant_glow_band: best_band,
    }
}

/// Evaluates directional sky-dome cloud fire across 8 compass azimuths × 2 range rings (`30 km`, `80 km`)
/// plus `0 km` overhead zenith, at both the primary sun elevation and post-sunset alpenglow (`-1.8°`).
pub fn evaluate_sky_dome_fire(
    terrain: &HybridTerrain,
    corridor: &AtmosphericCorridorState,
    origin_lat: f64,
    origin_lon: f64,
    sun_azimuth_deg: f64,
    sun_elevation_deg: f64,
) -> SkyDomeFireReport {
    let decoded = corridor
        .nested_grid
        .as_ref()
        .and_then(DecodedNestedGrid::from_wire);
    let m_per_lat = METERS_PER_DEG_LAT;
    let m_per_lon = meters_per_deg_lon(origin_lat).max(1.0);
    let obs_ground_z = terrain.elevation_m(origin_lat, origin_lon);
    let origin_col = decoded.as_ref().map(|g| g.sample(0.0, 0.0));
    let mut origin_weights = vec![0.0_f64; corridor.stations.len().max(1)];
    corridor.station_weights(0.0, sun_azimuth_deg, &mut origin_weights);
    let sun_az_rad = sun_azimuth_deg.to_radians();
    let sun_dir_east = sun_az_rad.sin();
    let sun_dir_north = sun_az_rad.cos();

    let alpenglow_el_deg = if sun_elevation_deg > -0.5 {
        -1.8
    } else {
        sun_elevation_deg.clamp(-3.5, -0.5)
    };

    let compass: [(&str, f64); 8] = [
        ("N", 0.0),
        ("NE", 45.0),
        ("E", 90.0),
        ("SE", 135.0),
        ("S", 180.0),
        ("SW", 225.0),
        ("W", 270.0),
        ("NW", 315.0),
    ];

    let mut targets: Vec<(&str, f64, f64)> = Vec::with_capacity(17);
    targets.push(("ZENITH", sun_azimuth_deg, 0.0));
    for &(lbl, az) in &compass {
        targets.push((lbl, az, 30.0));
        targets.push((lbl, az, 80.0));
    }

    let sectors: Vec<SkyDomeSectorGlow> = targets
        .into_par_iter()
        .map(|(sec_lbl, sec_az, ring_km)| {
            let rad = sec_az.to_radians();
            let east_m = ring_km * 1000.0 * rad.sin();
            let north_m = ring_km * 1000.0 * rad.cos();
            let p_lat = origin_lat + north_m / m_per_lat;
            let p_lon = origin_lon + east_m / m_per_lon;
            let ground_z = terrain.elevation_m(p_lat, p_lon);

            // Identify dominant mid/high cloud canvas + optical depth at `(east_m, north_m)`
            let (dom_band, deck_z, cf, deck_tau, deck_ice) = if let Some(ref g) = decoded {
                let col = g.sample(east_m, north_m);
                let mut best_k = 7usize;
                let mut best_cf = 0.0_f64;
                let mut best_rank_val = 0.0_f64;
                for k in 2..FREE_TROPO_LAYERS {
                    let rank_val = col.layers_cf[k] * if k >= 5 { 1.12 } else { 1.0 };
                    if rank_val > best_rank_val {
                        best_rank_val = rank_val;
                        best_cf = col.layers_cf[k];
                        best_k = k;
                    }
                }
                let lbl = if best_k >= 5 { "high" } else { "mid" };
                let z_base = FREE_TROPO_LAYER_EDGES_M[best_k].max(ground_z + 400.0);
                let tau = if col.layers_tau[best_k] > 0.01 {
                    (col.layers_tau[best_k] / col.layers_cf[best_k].max(0.12)).clamp(0.1, 60.0)
                } else if best_k >= 5 {
                    1.4
                } else {
                    4.5
                };
                (lbl.to_string(), z_base, best_cf.clamp(0.0, 1.0), tau, FREE_TROPO_ICE_FRAC[best_k])
            } else {
                let mut weights = vec![0.0_f64; corridor.stations.len().max(1)];
                corridor.station_weights(ring_km, sec_az, &mut weights);
                let mut hi_cf = 0.0;
                let mut hi_z_sum = 0.0;
                let mut hi_tau_sum = 0.0;
                let mut hi_w_sum = 0.0;
                let mut mi_cf = 0.0;
                let mut mi_z_sum = 0.0;
                let mut mi_tau_sum = 0.0;
                let mut mi_w_sum = 0.0;
                for (i, st) in corridor.stations.iter().enumerate() {
                    let w = weights[i];
                    if w < 0.03 {
                        continue;
                    }
                    for b in &st.cloud_bands {
                        let cf_b = b.cloud_fraction.clamp(0.0, 1.0);
                        if b.label == "high" || b.base_asl_m >= 6_800.0 {
                            let wb = w * cf_b.max(0.01);
                            hi_cf += w * cf_b;
                            hi_z_sum += wb * b.base_asl_m;
                            hi_tau_sum += wb * b.in_cloud_vertical_tau();
                            hi_w_sum += wb;
                        } else if b.label == "mid" || b.base_asl_m >= 3_400.0 {
                            let wb = w * cf_b.max(0.01);
                            mi_cf += w * cf_b;
                            mi_z_sum += wb * b.base_asl_m;
                            mi_tau_sum += wb * b.in_cloud_vertical_tau();
                            mi_w_sum += wb;
                        }
                    }
                }
                let hi_z = if hi_w_sum > 0.0 { hi_z_sum / hi_w_sum } else { 8_600.0 };
                let hi_tau = if hi_w_sum > 0.0 { hi_tau_sum / hi_w_sum } else { 1.4 };
                let mi_z = if mi_w_sum > 0.0 { mi_z_sum / mi_w_sum } else { 4_600.0 };
                let mi_tau = if mi_w_sum > 0.0 { mi_tau_sum / mi_w_sum } else { 4.5 };
                if hi_cf * 1.12 >= mi_cf {
                    ("high".to_string(), hi_z.max(ground_z + 400.0), hi_cf.clamp(0.0, 1.0), hi_tau, 1.0)
                } else {
                    ("mid".to_string(), mi_z.max(ground_z + 400.0), mi_cf.clamp(0.0, 1.0), mi_tau, 0.35)
                }
            };

            // Curved-Earth local solar elevation shift at displaced `(east_m, north_m)` ring patch:
            // Displacing `proj_m > 0` toward the sun tilts local zenith toward the sun, raising local
            // solar elevation by `+(proj_m / EARTH_RADIUS_M)`; displacing away lowers it.
            let proj_m = east_m * sun_dir_east + north_m * sun_dir_north;
            let delta_el_deg = (proj_m / EARTH_RADIUS_M).to_degrees();
            let patch_prim_el_deg = sun_elevation_deg + delta_el_deg;
            let patch_alp_el_deg = alpenglow_el_deg + delta_el_deg;

            // Observer-side low/fog obstruction along the sightline (check both origin & halfway slant)
            let obs_lower_obstruction = if let Some(col) = origin_col {
                let mid_col = decoded.as_ref().map(|g| g.sample(east_m * 0.35, north_m * 0.35)).unwrap_or(col);
                let mut obs = 0.0_f64;
                for sample in [col, mid_col] {
                    let mut s_obs = 0.0_f64;
                    if sample.bl_cf > 0.05
                        && sample.bl_base_m < deck_z - 300.0
                        && sample.bl_top_m > obs_ground_z + 10.0
                    {
                        s_obs = 1.0 - (1.0 - s_obs) * (1.0 - sample.bl_cf.clamp(0.0, 1.0));
                    }
                    for k in 0..2 {
                        if FREE_TROPO_LAYER_EDGES_M[k] < deck_z - 300.0
                            && FREE_TROPO_LAYER_EDGES_M[k + 1] > obs_ground_z + 10.0
                            && sample.layers_cf[k] > 0.05
                        {
                            s_obs = 1.0 - (1.0 - s_obs) * (1.0 - sample.layers_cf[k].clamp(0.0, 1.0));
                        }
                    }
                    obs = obs.max(s_obs);
                }
                obs.clamp(0.0, 1.0)
            } else {
                let mut obs_sum = 0.0_f64;
                let mut obs_w_sum = 0.0_f64;
                for (i, st) in corridor.stations.iter().enumerate() {
                    let w = origin_weights[i];
                    if w < 0.05 {
                        continue;
                    }
                    let mut st_obs = 0.0_f64;
                    for b in &st.cloud_bands {
                        if (b.label == "fog" || b.label == "low" || b.base_asl_m < 3_400.0)
                            && b.base_asl_m < deck_z - 300.0
                            && b.top_asl_m > obs_ground_z + 10.0
                            && b.cloud_fraction > 0.05
                        {
                            st_obs =
                                1.0 - (1.0 - st_obs) * (1.0 - b.cloud_fraction.clamp(0.0, 1.0));
                        }
                    }
                    obs_sum += w * st_obs;
                    obs_w_sum += w;
                }
                if obs_w_sum > 0.0 {
                    (obs_sum / obs_w_sum).clamp(0.0, 1.0)
                } else {
                    0.0
                }
            };
            let obs_los_factor = (1.0 - obs_lower_obstruction).clamp(0.0, 1.0).powf(1.20);
            let cos_scatter = if ring_km <= 0.1 {
                0.2
            } else {
                ((sec_az - sun_azimuth_deg).to_radians()).cos()
            };

            let underside_z = (deck_z - 40.0).max(ground_z + 80.0);
            let r_prim = evaluate_corridor_ray_with_decoded(
                terrain,
                corridor,
                decoded.as_ref(),
                east_m,
                north_m,
                p_lat,
                p_lon,
                underside_z,
                sun_azimuth_deg,
                patch_prim_el_deg,
                false,
            );
            let r_alp = evaluate_corridor_ray_with_decoded(
                terrain,
                corridor,
                decoded.as_ref(),
                east_m,
                north_m,
                p_lat,
                p_lon,
                underside_z,
                sun_azimuth_deg,
                patch_alp_el_deg,
                false,
            );

            let s_prim = score_cloud_deck_glow(cf, deck_tau, deck_ice, cos_scatter, sun_elevation_deg, &r_prim)
                * obs_los_factor;
            let s_alp = score_cloud_deck_glow(cf, deck_tau, deck_ice, cos_scatter, alpenglow_el_deg, &r_alp)
                * obs_los_factor;

            SkyDomeSectorGlow {
                sector: sec_lbl.to_string(),
                azimuth_deg: sec_az,
                ring_km,
                dominant_band: dom_band,
                deck_altitude_asl_m: deck_z.round(),
                cloud_fraction: (cf * 1000.0).round() / 1000.0,
                primary_fire_score: (s_prim * 10.0).round() / 10.0,
                alpenglow_fire_score: (s_alp * 10.0).round() / 10.0,
                primary_rgb: r_prim.expected_beam_rgb,
                alpenglow_rgb: r_alp.expected_beam_rgb,
                alpenglow_kelvin: r_alp.beam_color_kelvin,
            }
        })
        .collect();

    let mut best_dir = "ZENITH".to_string();
    let mut best_s = 0.0_f64;
    let mut alp_dir = "ZENITH".to_string();
    let mut alp_s = 0.0_f64;
    for s in &sectors {
        if s.primary_fire_score > best_s {
            best_s = s.primary_fire_score;
            best_dir = if s.ring_km > 0.0 {
                format!("{} ({:.0} km)", s.sector, s.ring_km)
            } else {
                "Overhead".to_string()
            };
        }
        if s.alpenglow_fire_score > alp_s {
            alp_s = s.alpenglow_fire_score;
            alp_dir = if s.ring_km > 0.0 {
                format!("{} ({:.0} km)", s.sector, s.ring_km)
            } else {
                "Overhead".to_string()
            };
        }
    }

    SkyDomeFireReport {
        sectors,
        best_direction: best_dir,
        best_fire_score: (best_s * 10.0).round() / 10.0,
        alpenglow_best_direction: alp_dir,
        alpenglow_best_score: (alp_s * 10.0).round() / 10.0,
        alpenglow_eval_el_deg: alpenglow_el_deg,
        used_nested_grid: decoded.is_some(),
    }
}

/// CPU (`rayon`) generator for the `az_bins x alt_bins` `CorridorRadiativeLut` (`4.6 km -> 380 km`).
pub fn compute_corridor_radiative_lut_cpu(
    terrain: &HybridTerrain,
    corridor: &AtmosphericCorridorState,
    origin_lat: f64,
    origin_lon: f64,
    sun_elevation_deg: f64,
    az_bins: usize,
    alt_bins: usize,
) -> CorridorRadiativeLut {
    let az_bins = az_bins.max(16);
    let alt_bins = alt_bins.max(8);
    let start_dist_m = DEFAULT_LUT_START_DISTANCE_M;
    let max_terrain_m = 200_000.0;
    let max_corridor_m = corridor.max_corridor_km.clamp(40.0, 420.0) * 1000.0;
    // Clamp radiative angle floor slightly (-2.6°) so upper-altitude cloud bins receive true twilight transmittance
    let lut_el_deg = sun_elevation_deg.clamp(-2.8, 89.0);

    let decoded_grid = corridor
        .nested_grid
        .as_ref()
        .and_then(DecodedNestedGrid::from_wire);

    let altitudes: Vec<f64> = (0..alt_bins)
        .map(|iv| CorridorRadiativeLut::bin_to_altitude_m(iv, alt_bins))
        .collect();

    // Parallel sweep over azimuth columns: each azimuth walks SRTM once for all `alt_bins` horizons,
    // then integrates `alt_bins` curved-Earth atmospheric+cloud rays from `4.6 km -> 380 km`.
    let cols: Vec<Vec<[u8; 4]>> = (0..az_bins)
        .into_par_iter()
        .map(|iu| {
            let az_deg = (iu as f64) * 360.0 / (az_bins as f64);
            let k_ref = corridor.effective_refraction_k(az_deg, 2_000.0);
            let mut far_horizons = vec![0.0_f64; alt_bins];
            cast_far_field_multi_alt_horizon(
                terrain,
                origin_lat,
                origin_lon,
                az_deg,
                k_ref,
                start_dist_m,
                max_terrain_m,
                &altitudes,
                &mut far_horizons,
            );

            let mut col = Vec::with_capacity(alt_bins);
            for iv in 0..alt_bins {
                let z_asl = altitudes[iv];
                let (_, expected_trans, _, _, _, _, _, _, _, _) =
                    integrate_atmospheric_corridor_range(
                        corridor,
                        decoded_grid.as_ref(),
                        0.0,
                        0.0,
                        None,
                        z_asl,
                        az_deg,
                        lut_el_deg,
                        k_ref,
                        start_dist_m,
                        max_corridor_m,
                        false,
                    );
                let (rgb, _, _, _) = spectral6_to_rgb_and_kelvin(&expected_trans);
                col.push([
                    (rgb[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                    (rgb[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                    (rgb[2].clamp(0.0, 1.0) * 255.0).round() as u8,
                    CorridorRadiativeLut::encode_horizon_u8(far_horizons[iv]),
                ]);
            }
            col
        })
        .collect();

    let mut rgba8 = vec![0u8; az_bins * alt_bins * 4];
    for iu in 0..az_bins {
        for iv in 0..alt_bins {
            let off = (iv * az_bins + iu) * 4;
            rgba8[off..off + 4].copy_from_slice(&cols[iu][iv]);
        }
    }

    CorridorRadiativeLut {
        az_bins,
        alt_bins,
        start_distance_m: start_dist_m,
        max_altitude_asl_m: LUT_MAX_ALTITUDE_ASL_M,
        altitude_gamma: LUT_ALTITUDE_GAMMA,
        horizon_min_deg: LUT_HORIZON_MIN_DEG,
        horizon_span_deg: LUT_HORIZON_SPAN_DEG,
        sun_elevation_deg,
        rgba8,
    }
}

/// Computes the `CorridorRadiativeLut` (`180 x 32` RGBA8).
/// Routes nested 2D-grid states through the parallel `rayon` CPU integrator for exact
/// Linux <-> macOS parity, while keeping Apple Silicon Metal GPU active for station-only fallback.
pub fn compute_corridor_radiative_lut(
    terrain: &HybridTerrain,
    corridor: &AtmosphericCorridorState,
    origin_lat: f64,
    origin_lon: f64,
    sun_elevation_deg: f64,
    az_bins: usize,
    alt_bins: usize,
) -> CorridorRadiativeLut {
    #[cfg(target_os = "macos")]
    {
        if corridor.nested_grid.is_none() {
            if let Some(lut) = crate::gpu_metal::dispatch_corridor_lut_gpu(
                terrain,
                corridor,
                origin_lat,
                origin_lon,
                sun_elevation_deg,
                az_bins,
                alt_bins,
            ) {
                return lut;
            }
        }
    }
    compute_corridor_radiative_lut_cpu(
        terrain,
        corridor,
        origin_lat,
        origin_lon,
        sun_elevation_deg,
        az_bins,
        alt_bins,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use pp_terrain::SrtmCache;

    fn flat_sea_terrain() -> HybridTerrain {
        HybridTerrain::new(None, SrtmCache::new(Vec::new()))
    }

    #[test]
    fn test_half_dome_ray_clears_central_valley_tule_fog() {
        // Half Dome summit (~2,693 m ASL) looking WSW (252°) at sunset (sun_el = +0.5°).
        // A dense Central Valley Tule fog bank (0..650 m ASL, cloud_fraction = 0.98, tau = 35)
        // sits 80 km away. Because of Half Dome's elevation + Earth curvature, z_ray(80 km) > 3,700 m ASL!
        // Meanwhile, Yosemite Valley floor or a low foothill at 350 m ASL looking at 0.0° into a nearby
        // 15 km fog bank DOES intersect the fog and gets heavily blocked.
        let terrain = flat_sea_terrain();
        let state = AtmosphericCorridorState {
            azimuth_center_deg: 252.0,
            max_corridor_km: 360.0,
            stations: vec![
                CorridorStationProfile {
                    distance_km: 0.0,
                    azimuth_deg: Some(252.0),
                    lat: 37.7459,
                    lon: -119.5332,
                    surface_elevation_m: 2000.0,
                    surface_temp_c: 10.0,
                    surface_pressure_hpa: 800.0,
                    lapse_rate_k_km: 6.5,
                    inversion_base_asl_m: 0.0,
                    inversion_top_asl_m: 0.0,
                    inversion_strength_k: 0.0,
                    boundary_layer_top_asl_m: 2800.0,
                    aod_550nm: 0.05,
                    angstrom_exponent: 1.3,
                    aerosol_scale_height_m: 1600.0,
                    aerosol_ssa: 0.94,
                    ozone_du: 300.0,
                    cloud_bands: vec![],
                },
                CorridorStationProfile {
                    distance_km: 80.0,
                    azimuth_deg: Some(252.0),
                    lat: 37.50,
                    lon: -120.40,
                    surface_elevation_m: 60.0,
                    surface_temp_c: 8.0,
                    surface_pressure_hpa: 1016.0,
                    lapse_rate_k_km: 5.5,
                    inversion_base_asl_m: 100.0,
                    inversion_top_asl_m: 700.0,
                    inversion_strength_k: 6.0,
                    boundary_layer_top_asl_m: 750.0,
                    aod_550nm: 0.12,
                    angstrom_exponent: 1.3,
                    aerosol_scale_height_m: 1200.0,
                    aerosol_ssa: 0.94,
                    ozone_du: 300.0,
                    cloud_bands: vec![CloudLayerBand {
                        label: "fog".to_string(),
                        base_asl_m: 50.0,
                        top_asl_m: 650.0,
                        cloud_fraction: 0.98,
                        optical_depth_vertical: 35.0,
                        aspect_ratio_h_over_d: 0.05,
                        characteristic_cell_km: 25.0,
                        ice_fraction: 0.0,
                    }],
                },
            ],
            nested_grid: None,
        };

        let hd_res = evaluate_corridor_ray(&terrain, &state, 37.7459, -119.5332, 2693.0, 252.0, 0.6);
        assert!(
            hd_res.direct_beam_probability > 0.95,
            "Half Dome summit ray must pass cleanly above 650m Central Valley Tule fog! Got prob={}",
            hd_res.direct_beam_probability
        );
        assert!(
            hd_res.segments.iter().any(|s| s.status_note.contains("clears underlying fog")),
            "Expected segment diagnostic confirming ray clears underlying fog: {:?}",
            hd_res.segments
        );
    }

    #[test]
    fn test_distant_pacific_cirrus_and_cumulus_grazing_aspect_ratio() {
        let terrain = flat_sea_terrain();

        // Case 1: Offshore Pacific high cirrus shield at 260 km (8,500..10,800 m ASL)
        // A 0.3° ray from Half Dome (2,693 m) reaches z_ray(260 km) ≈ 2693 + 1360 + 4560 = 8,613 m -> enters cirrus!
        let mut cirrus_state = AtmosphericCorridorState::clear_standard(37.7459, -119.5332, 2693.0, 252.0);
        cirrus_state.stations.push(CorridorStationProfile {
            distance_km: 260.0,
            azimuth_deg: Some(252.0),
            lat: 37.0,
            lon: -122.4,
            surface_elevation_m: 0.0,
            surface_temp_c: 14.0,
            surface_pressure_hpa: 1015.0,
            lapse_rate_k_km: 6.5,
            inversion_base_asl_m: 0.0,
            inversion_top_asl_m: 0.0,
            inversion_strength_k: 0.0,
            boundary_layer_top_asl_m: 1200.0,
            aod_550nm: 0.06,
            angstrom_exponent: 0.8,
            aerosol_scale_height_m: 1500.0,
            aerosol_ssa: 0.94,
            ozone_du: 310.0,
            cloud_bands: vec![CloudLayerBand {
                label: "high".to_string(),
                base_asl_m: 7_500.0,
                top_asl_m: 11_200.0,
                cloud_fraction: 0.85,
                optical_depth_vertical: 2.2,
                aspect_ratio_h_over_d: 0.12,
                characteristic_cell_km: 15.0,
                ice_fraction: 1.0,
            }],
        });

        let clear_res = evaluate_corridor_ray(
            &terrain,
            &AtmosphericCorridorState::clear_standard(37.7459, -119.5332, 2693.0, 252.0),
            37.7459,
            -119.5332,
            2693.0,
            252.0,
            0.35,
        );
        let cir_res = evaluate_corridor_ray(&terrain, &cirrus_state, 37.7459, -119.5332, 2693.0, 252.0, 0.35);

        assert!(
            cir_res.transmittance_expected < clear_res.transmittance_expected * 0.78,
            "260 km offshore cirrus must attenuate low-angle sunset ray: cirrus={} vs clear={}",
            cir_res.transmittance_expected,
            clear_res.transmittance_expected
        );
        // Chappuis + Rayleigh reddening at 0.35° must produce warm low-Kelvin alpenglow (< 3000 K)
        assert!(
            clear_res.beam_color_kelvin < 3000.0 && clear_res.chappuis_rose_index > 0.08,
            "Expected warm twilight Kelvin + Chappuis rose index, got K={} rose={}",
            clear_res.beam_color_kelvin,
            clear_res.chappuis_rose_index
        );

        // Case 2: Grazing 35% cumulus turrets (small cell_km = 1.2 km, tall aspect) block more direct rays
        // along a shallow chord than wide flat sheets of identical 35% cloud fraction (cell_km = 22 km).
        let make_mid_state = |aspect: f64, cell_km: f64| AtmosphericCorridorState {
            azimuth_center_deg: 252.0,
            max_corridor_km: 200.0,
            stations: vec![CorridorStationProfile {
                distance_km: 25.0,
                azimuth_deg: Some(252.0),
                lat: 37.7,
                lon: -119.8,
                surface_elevation_m: 1500.0,
                surface_temp_c: 12.0,
                surface_pressure_hpa: 850.0,
                lapse_rate_k_km: 6.5,
                inversion_base_asl_m: 0.0,
                inversion_top_asl_m: 0.0,
                inversion_strength_k: 0.0,
                boundary_layer_top_asl_m: 3200.0,
                aod_550nm: 0.06,
                angstrom_exponent: 1.2,
                aerosol_scale_height_m: 1500.0,
                aerosol_ssa: 0.94,
                    ozone_du: 300.0,
                cloud_bands: vec![CloudLayerBand {
                    label: "mid".to_string(),
                    base_asl_m: 2_600.0,
                    top_asl_m: 4_200.0,
                    cloud_fraction: 0.35,
                    optical_depth_vertical: 12.0,
                    aspect_ratio_h_over_d: aspect,
                    characteristic_cell_km: cell_km,
                    ice_fraction: 0.2,
                }],
            }],
            nested_grid: None,
        };

        let cum_res = evaluate_corridor_ray(&terrain, &make_mid_state(1.1, 1.2), 37.7459, -119.5332, 2693.0, 252.0, 1.2);
        let strat_res = evaluate_corridor_ray(&terrain, &make_mid_state(0.06, 22.0), 37.7459, -119.5332, 2693.0, 252.0, 1.2);
        assert!(
            cum_res.direct_beam_probability < strat_res.direct_beam_probability,
            "Tall cellular turrets must have lower grazing gap survival than flat wide sheets: cum={} vs strat={}",
            cum_res.direct_beam_probability,
            strat_res.direct_beam_probability
        );
        // Bimodal spread check: P90 > P10 on broken 35% deck
        assert!(strat_res.transmittance_p90 > strat_res.transmittance_p10 * 2.0);
    }

    #[test]
    fn test_corridor_radiative_lut_and_post_sunset_cloud_canvas() {
        let terrain = flat_sea_terrain();
        let mut state = AtmosphericCorridorState::clear_standard(37.7459, -119.5332, 1200.0, 252.0);
        state.stations[0].cloud_bands.push(CloudLayerBand {
            label: "high".to_string(),
            base_asl_m: 8_200.0,
            top_asl_m: 9_800.0,
            cloud_fraction: 0.48,
            optical_depth_vertical: 1.5,
            aspect_ratio_h_over_d: 0.14,
            characteristic_cell_km: 10.0,
            ice_fraction: 1.0,
        });

        // At sun_elevation = -1.6° (below the -1.28° sea-limb upper-disk limit for 1,200 m ground!),
        // ground direct beam is 0, while the 8,500 m overhead cloud canvas (-2.70° limb) STILL receives crimson corridor sunlight!
        let ground_ray = evaluate_corridor_ray(&terrain, &state, 37.7459, -119.5332, 1200.0, 252.0, -1.6);
        let canvas = evaluate_overhead_cloud_canvas(&terrain, &state, 37.7459, -119.5332, 252.0, -1.6);
        assert_eq!(ground_ray.terrain_disk_visibility, 0.0);
        assert!(
            canvas.composite_canvas_score > 25.0 && canvas.dominant_glow_band == "high",
            "Post-sunset (-1.6°) 8.2km overhead cirrus must still catch underlit twilight fire: {:?}",
            canvas
        );

        let lut = compute_corridor_radiative_lut(&terrain, &state, 37.7459, -119.5332, 1.5, 90, 16);
        assert_eq!(lut.rgba8.len(), 90 * 16 * 4);
        let (rgb_low, h_low) = lut.sample(252.0, 500.0);
        let (rgb_high, h_high) = lut.sample(252.0, 9_000.0);
        assert!(rgb_high[0] >= rgb_low[0], "Higher altitude has less Rayleigh/aerosol attenuation");
        assert!(h_high < h_low, "Higher altitude has lower (more negative) sea-horizon depression angle");
    }

    #[test]
    fn test_rayleigh_high_elevation_no_double_counting() {
        let terrain = flat_sea_terrain();
        let elev_m = 3_000.0;
        let p_sfc_hpa = 1013.25 * (-elev_m / 8_434.0_f64).exp();
        let state = AtmosphericCorridorState {
            azimuth_center_deg: 270.0,
            max_corridor_km: 50.0,
            stations: vec![CorridorStationProfile {
                distance_km: 0.0,
                azimuth_deg: Some(270.0),
                lat: 37.7,
                lon: -119.5,
                surface_elevation_m: elev_m,
                surface_temp_c: 15.0,
                surface_pressure_hpa: p_sfc_hpa,
                lapse_rate_k_km: 0.0,
                inversion_base_asl_m: 0.0,
                inversion_top_asl_m: 0.0,
                inversion_strength_k: 0.0,
                boundary_layer_top_asl_m: 5_000.0,
                aod_550nm: 0.005,
                angstrom_exponent: 1.2,
                aerosol_scale_height_m: 1_600.0,
                aerosol_ssa: 0.94,
                    ozone_du: 300.0,
                cloud_bands: vec![],
            }],
            nested_grid: None,
        };

        let res = evaluate_corridor_ray(&terrain, &state, 37.7, -119.5, elev_m, 270.0, 89.0);
        let expected_rayleigh_550 = TAU_RAYLEIGH_VERTICAL[2] * (p_sfc_hpa / 1013.25);
        let rel_err = (res.total_rayleigh_od_550 - expected_rayleigh_550).abs() / expected_rayleigh_550;
        assert!(
            rel_err < 0.05,
            "High-elevation Rayleigh OD double-counted: got {:.4}, expected {:.4} (rel_err={:.3})",
            res.total_rayleigh_od_550,
            expected_rayleigh_550,
            rel_err
        );
    }

    #[test]
    fn test_conservative_aerosol_inversion_column_integral() {
        let terrain = flat_sea_terrain();
        let aod_target = 0.28;
        let state = AtmosphericCorridorState {
            azimuth_center_deg: 270.0,
            max_corridor_km: 50.0,
            stations: vec![CorridorStationProfile {
                distance_km: 0.0,
                azimuth_deg: Some(270.0),
                lat: 37.8,
                lon: -122.5,
                surface_elevation_m: 0.0,
                surface_temp_c: 15.0,
                surface_pressure_hpa: 1013.25,
                lapse_rate_k_km: 6.5,
                inversion_base_asl_m: 250.0,
                inversion_top_asl_m: 550.0,
                inversion_strength_k: 6.5,
                boundary_layer_top_asl_m: 550.0,
                aod_550nm: aod_target,
                angstrom_exponent: 1.2,
                aerosol_scale_height_m: 1_500.0,
                aerosol_ssa: 0.94,
                    ozone_du: 300.0,
                cloud_bands: vec![],
            }],
            nested_grid: None,
        };

        let res = evaluate_corridor_ray(&terrain, &state, 37.8, -122.5, 0.0, 270.0, 89.0);
        let rel_err = (res.total_aerosol_od_550 - aod_target).abs() / aod_target;
        assert!(
            rel_err < 0.06,
            "Inversion-trapped aerosol column integral must conserve AOD: got {:.4}, expected {:.4}",
            res.total_aerosol_od_550,
            aod_target
        );
    }

    #[test]
    fn test_stratospheric_refraction_decays_aloft() {
        let terrain = flat_sea_terrain();
        let st_std = AtmosphericCorridorState::clear_standard(37.8, -122.5, 100.0, 270.0);
        let mut st_inv = st_std.clone();
        // Strong marine thermal inversion driving surface refraction_k ~ 0.45
        st_inv.stations[0].inversion_base_asl_m = 100.0;
        st_inv.stations[0].inversion_top_asl_m = 450.0;
        st_inv.stations[0].inversion_strength_k = 8.5;

        let r_std = evaluate_corridor_ray(&terrain, &st_std, 37.8, -122.5, 100.0, 270.0, 1.5);
        let r_inv = evaluate_corridor_ray(&terrain, &st_inv, 37.8, -122.5, 100.0, 270.0, 1.5);
        let oz_rel_diff =
            (r_inv.total_ozone_od_590 - r_std.total_ozone_od_590).abs() / r_std.total_ozone_od_590.max(1e-6);
        assert!(
            oz_rel_diff < 0.08,
            "Surface inversion ducting should not distort stratospheric ozone OD: std={:.4} vs inv={:.4} (diff={:.3})",
            r_std.total_ozone_od_590,
            r_inv.total_ozone_od_590,
            oz_rel_diff
        );
    }

    #[test]
    fn test_overhead_cloud_canvas_does_not_self_attenuate() {
        let terrain = flat_sea_terrain();
        let mut state = AtmosphericCorridorState::clear_standard(37.75, -119.53, 1200.0, 270.0);
        state.stations[0].cloud_bands.push(CloudLayerBand {
            label: "mid".to_string(),
            base_asl_m: 4_500.0,
            top_asl_m: 5_800.0,
            cloud_fraction: 0.70,
            optical_depth_vertical: 14.0,
            aspect_ratio_h_over_d: 0.15,
            characteristic_cell_km: 12.0,
            ice_fraction: 0.3,
        });
        let mut far_clear = AtmosphericCorridorState::clear_standard(37.75, -120.8, 200.0, 270.0)
            .stations
            .pop()
            .unwrap();
        far_clear.distance_km = 120.0;
        state.stations.push(far_clear);

        let canvas = evaluate_overhead_cloud_canvas(&terrain, &state, 37.75, -119.53, 270.0, -0.2);
        let mid_deck = canvas.decks.iter().find(|d| d.band == "mid").unwrap();
        let inside_deck_ray =
            evaluate_corridor_ray(&terrain, &state, 37.75, -119.53, 4_500.0 + 0.20 * 1_300.0, 270.0, -0.2);
        assert!(
            mid_deck.corridor_direct_prob > inside_deck_ray.direct_beam_probability * 2.0
                && mid_deck.corridor_direct_prob > 0.40
                && mid_deck.canvas_glow_score > 45.0,
            "Mid cloud deck underside should not self-attenuate vs inside-deck ray ({:.3}): {:?}",
            inside_deck_ray.direct_beam_probability,
            mid_deck
        );
    }

    #[test]
    fn test_solar_disk_visibility_fraction_monotonic_and_exact() {
        let h = 1.09;
        assert_eq!(solar_disk_visibility_fraction(h - 0.50, h), 0.0);
        assert_eq!(solar_disk_visibility_fraction(h + 0.50, h), 1.0);
        assert!((solar_disk_visibility_fraction(h, h) - 0.5).abs() < 1e-9);

        // Sun center +0.15 deg ABOVE horizon (Desert Rock Jan 18 sunrise geometry) must be ~84% visible, NOT ~16%!
        let vis_above = solar_disk_visibility_fraction(1.24, 1.09);
        assert!(
            vis_above > 0.80 && vis_above < 0.88,
            "Sun +0.15 deg above horizon should be ~84% visible, got {:.4}",
            vis_above
        );
        // Symmetric check: -0.15 deg below horizon must sum to 1.0 with +0.15 deg above
        let vis_below = solar_disk_visibility_fraction(0.94, 1.09);
        assert!((vis_above + vis_below - 1.0).abs() < 1e-9);

        // Strictly monotonic increasing across [-0.30, +0.30]
        let mut prev = -1.0;
        for step in -30..=30 {
            let el = h + (step as f64) * 0.01;
            let v = solar_disk_visibility_fraction(el, h);
            assert!(v >= prev - 1e-12, "Visibility decreased at el={}: {} < {}", el, v, prev);
            prev = v;
        }
    }

    fn encode_b64_test(bytes: &[u8]) -> String {
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::with_capacity((bytes.len() + 2) / 3 * 4);
        let mut i = 0;
        while i + 3 <= bytes.len() {
            let n = ((bytes[i] as u32) << 16) | ((bytes[i + 1] as u32) << 8) | (bytes[i + 2] as u32);
            out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
            out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
            out.push(TABLE[(n & 0x3f) as usize] as char);
            i += 3;
        }
        let rem = bytes.len() - i;
        if rem == 1 {
            let n = (bytes[i] as u32) << 16;
            out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
            out.push('=');
            out.push('=');
        } else if rem == 2 {
            let n = ((bytes[i] as u32) << 16) | ((bytes[i + 1] as u32) << 8);
            out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
            out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
            out.push('=');
        }
        out
    }

    #[test]
    fn test_nested_2d_grid_azimuth_isolation_cross_section_and_sky_dome() {
        let terrain = flat_sea_terrain();
        let n: usize = 32;
        let span_m = 760_000.0;
        let n2 = n * n;

        let mut bl_rgba = vec![0u8; n2 * 4];
        let mut sfc_rgba = vec![0u8; n2 * 4];
        let mut layers_cf = vec![0u8; n2 * FREE_TROPO_LAYERS];
        let mut layers_tau = vec![0u8; n2 * FREE_TROPO_LAYERS];

        for row in 0..n {
            let north_km = (((row as f64) + 0.5) / (n as f64) - 0.5) * 760.0;
            for col in 0..n {
                let east_km = (((col as f64) + 0.5) / (n as f64) - 0.5) * 760.0;
                let p = row * n + col;
                // Surface metadata: 0m elev, 0.06 AOD, 0 K inv, 1.0 resolved confidence
                sfc_rgba[p * 4] = 0;
                sfc_rgba[p * 4 + 1] = ((0.06 / 2.0) * 255.0) as u8;
                sfc_rgba[p * 4 + 2] = 0;
                sfc_rgba[p * 4 + 3] = 255;

                // Place a sharp mid-level storm wall (`slab 3: 3.4..4.5 km`) ONLY due West (`east_km in -220..-120, |north_km| < 50`)
                if (-220.0..=-120.0).contains(&east_km) && north_km.abs() < 50.0 {
                    layers_cf[3 * n2 + p] = 245; // ~96% cloud cover
                    layers_tau[3 * n2 + p] = 180; // thick opaque mid deck
                }
                // Place high cirrus canvas (`slab 7: 8.8..10.5 km`) ONLY in the East sky (`east_km in 10..120`)
                if (10.0..=120.0).contains(&east_km) && north_km.abs() < 120.0 {
                    layers_cf[7 * n2 + p] = 135; // ~53% ideal cirrus canvas
                    layers_tau[7 * n2 + p] = 52; // ~1.0 thin cirrus optical depth
                }
                bl_rgba[p * 4 + 2] = 30;
            }
        }

        let far_wire = HybridGrid2D {
            grid_size: n,
            span_m,
            origin_lat: 37.8,
            origin_lon: -122.5,
            bl_rgba_b64: encode_b64_test(&bl_rgba),
            sfc_rgba_b64: encode_b64_test(&sfc_rgba),
            layers_cf_b64: encode_b64_test(&layers_cf),
            layers_tau_b64: encode_b64_test(&layers_tau),
        };

        let mut state = AtmosphericCorridorState::clear_standard(37.8, -122.5, 50.0, 270.0);
        state.nested_grid = Some(NestedAtmosphericGrid {
            near: None,
            far: Some(far_wire),
        });

        // Due West (270°) at 1.0° elevation hits z_ray(160 km) ≈ 4.5 km -> squarely blocked by the localized west wall!
        let r_west = evaluate_corridor_ray(&terrain, &state, 37.8, -122.5, 50.0, 270.0, 0.9);
        // Southwest (225°) at 0.9° elevation misses the narrow west wall cleanly!
        let r_sw = evaluate_corridor_ray(&terrain, &state, 37.8, -122.5, 50.0, 225.0, 0.9);

        assert!(r_west.used_nested_grid, "Expected ray to use nested 2D grid");
        assert!(
            r_west.direct_beam_probability < 0.25 && r_sw.direct_beam_probability > 0.90,
            "Localized 2D cloud wall at 270° must block West ({:.3}) without smearing into 225° SW ({:.3})",
            r_west.direct_beam_probability,
            r_sw.direct_beam_probability
        );
        assert!(
            r_west.cross_section.len() >= 15,
            "Expected dense ~10 km continuous cross-section samples, got {}",
            r_west.cross_section.len()
        );

        // Directional sky-dome fire at sunset (sun_az = 270°, sun_el = 0.5°):
        // Eastern cirrus (80 km E, 8.8 km ASL) should show significantly higher alpenglow fire than Western clear sky!
        let dome = evaluate_sky_dome_fire(&terrain, &state, 37.8, -122.5, 270.0, 0.5);
        assert!(dome.used_nested_grid);
        assert_eq!(dome.sectors.len(), 17);
        let east_80 = dome
            .sectors
            .iter()
            .find(|s| s.sector == "E" && (s.ring_km - 80.0).abs() < 1.0)
            .unwrap();
        let west_80 = dome
            .sectors
            .iter()
            .find(|s| s.sector == "W" && (s.ring_km - 80.0).abs() < 1.0)
            .unwrap();
        assert!(
            east_80.alpenglow_fire_score > west_80.alpenglow_fire_score + 20.0,
            "Eastern cirrus canvas must ignite far brighter than clear West sky: E={:.1} vs W={:.1}",
            east_80.alpenglow_fire_score,
            west_80.alpenglow_fire_score
        );
    }

    #[test]
    fn test_hydrostatic_rayleigh_conservation_standard_lapse_and_nested_grid_pressure() {
        let terrain = flat_sea_terrain();

        // 1. Standard 6.5 K/km troposphere + isothermal stratosphere at sea level and at 3,000 m
        for &(elev_m, temp_c, p_sfc) in &[
            (0.0_f64, 15.0_f64, 1013.25_f64),
            (3_000.0_f64, -4.5_f64, 701.1_f64),
        ] {
            let mut state = AtmosphericCorridorState::clear_standard(37.7, -119.5, elev_m, 270.0);
            state.max_corridor_km = 50.0;
            state.stations[0].surface_temp_c = temp_c;
            state.stations[0].surface_pressure_hpa = p_sfc;
            state.stations[0].lapse_rate_k_km = 6.5;
            state.stations[0].aod_550nm = 0.005;

            let res = evaluate_corridor_ray(&terrain, &state, 37.7, -119.5, elev_m, 270.0, 89.0);
            let expected = TAU_RAYLEIGH_VERTICAL[2] * (p_sfc / 1013.25);
            let rel_err = (res.total_rayleigh_od_550 - expected).abs() / expected;
            assert!(
                rel_err < 0.025,
                "Hydrostatic Rayleigh OD with lapse=6.5 K/km at {:.0} m must conserve P_sfc/P_0: got {:.5}, expected {:.5} (rel_err={:.4})",
                elev_m,
                res.total_rayleigh_od_550,
                expected,
                rel_err
            );
        }

        // 2. Nested-grid ridge elevation overwrites station surface_elevation_m -> pressure must adjust barometrically
        let n: usize = 4;
        let n2 = n * n;
        let bl_rgba = vec![0u8; n2 * 4];
        let mut sfc_rgba = vec![0u8; n2 * 4];
        let layers_cf = vec![0u8; n2 * FREE_TROPO_LAYERS];
        let layers_tau = vec![0u8; n2 * FREE_TROPO_LAYERS];
        let ridge_elev_m = 3_000.0_f64;
        let elev_u8 = ((ridge_elev_m / 4500.0) * 255.0).round() as u8;
        for p in 0..n2 {
            sfc_rgba[p * 4] = elev_u8;
            sfc_rgba[p * 4 + 1] = 1; // minimal AOD
            sfc_rgba[p * 4 + 3] = 255;
        }
        let mut grid_state = AtmosphericCorridorState::clear_standard(37.7, -119.5, 0.0, 270.0);
        grid_state.max_corridor_km = 50.0;
        grid_state.stations[0].surface_elevation_m = 0.0;
        grid_state.stations[0].surface_pressure_hpa = 1013.25;
        grid_state.stations[0].surface_temp_c = 15.0;
        grid_state.stations[0].lapse_rate_k_km = 6.5;
        grid_state.nested_grid = Some(NestedAtmosphericGrid {
            near: None,
            far: Some(HybridGrid2D {
                grid_size: n,
                span_m: 200_000.0,
                origin_lat: 37.7,
                origin_lon: -119.5,
                bl_rgba_b64: encode_b64_test(&bl_rgba),
                sfc_rgba_b64: encode_b64_test(&sfc_rgba),
                layers_cf_b64: encode_b64_test(&layers_cf),
                layers_tau_b64: encode_b64_test(&layers_tau),
            }),
        });
        let ridge_res = evaluate_corridor_ray(
            &terrain,
            &grid_state,
            37.7,
            -119.5,
            ridge_elev_m,
            270.0,
            89.0,
        );
        let expected_ridge_od = TAU_RAYLEIGH_VERTICAL[2] * (-ridge_elev_m / 8_434.0).exp();
        let rel_err = (ridge_res.total_rayleigh_od_550 - expected_ridge_od).abs() / expected_ridge_od;
        assert!(
            rel_err < 0.035,
            "Nested-grid ridge surface pressure must adjust barometrically for elev overwrite: got {:.5}, expected {:.5}",
            ridge_res.total_rayleigh_od_550,
            expected_ridge_od
        );
    }

    #[test]
    fn test_bimodal_corridor_quantile_strict_monotonicity_including_thin_cirrus() {
        let p_clears = [0.0, 0.01, 0.10, 0.35, 0.50, 0.75, 0.90, 0.98, 1.0];
        let t_cloudies = [0.0, 0.05, 0.40, 0.85, 0.92, 0.96, 0.99, 1.0];

        // Explicit regression check for thin cirrus t_cloudy = 0.96, p_clear = 0.90
        let q10 = bimodal_corridor_quantile(0.90, 0.96, 0.10);
        let q50 = bimodal_corridor_quantile(0.90, 0.96, 0.50);
        let q90 = bimodal_corridor_quantile(0.90, 0.96, 0.90);
        assert!(
            q10 <= q50 && q50 <= q90 && q90 <= 1.0,
            "Thin cirrus quantile inversion for (p_clear=0.90, t_cloudy=0.96): q10={:.5}, q50={:.5}, q90={:.5}",
            q10,
            q50,
            q90
        );

        // Exhaustive grid monotonicity check across q in [0, 1]
        for &pc in &p_clears {
            for &tc in &t_cloudies {
                let mut prev = -1.0_f64;
                for step in 0..=100 {
                    let q = step as f64 / 100.0;
                    let val = bimodal_corridor_quantile(pc, tc, q);
                    assert!(
                        val >= prev - 1e-12 && val <= 1.0 + 1e-12,
                        "Quantile decreased at p_clear={}, t_cloudy={}, q={}: {} < {}",
                        pc,
                        tc,
                        q,
                        val,
                        prev
                    );
                    prev = val;
                }
            }
        }
    }

    #[test]
    fn test_earth_impacting_negative_elevation_ray_returns_zero_transmittance() {
        let terrain = flat_sea_terrain();
        let state = AtmosphericCorridorState::clear_standard(37.8, -122.5, 0.0, 270.0);

        // Ray launched downward (-2.5°) from 50 m ASL impacts solid Earth immediately (< -150 m)
        let (clear_t, exp_t, p_clear, _, _, _, _, _, _, _) = integrate_atmospheric_corridor_range(
            &state,
            None,
            0.0,
            0.0,
            None,
            50.0,
            270.0,
            -2.5,
            0.135,
            0.0,
            380_000.0,
            false,
        );
        assert_eq!(p_clear, 0.0, "Earth-impacting ray must have zero p_clear");
        for b in 0..6 {
            assert_eq!(clear_t[b], 0.0, "Earth-impacting ray clear_t[{}] must be 0", b);
            assert_eq!(exp_t[b], 0.0, "Earth-impacting ray exp_t[{}] must be 0", b);
        }

        // Also verify LUT at -2.5° writes zero RGB for sea-level altitude bin (iv = 0, z = 0 m)
        // while high-altitude bin (z = 12,500 m) still receives twilight transmittance!
        let lut = compute_corridor_radiative_lut_cpu(&terrain, &state, 37.8, -122.5, -2.5, 32, 16);
        let (rgb_ground, _) = lut.sample(270.0, 0.0);
        let (rgb_high, _) = lut.sample(270.0, 12_500.0);
        assert!(
            rgb_ground[0] == 0.0 && rgb_ground[1] == 0.0 && rgb_ground[2] == 0.0,
            "Underground LUT bin at -2.5° must have zero RGB, got {:?}",
            rgb_ground
        );
        assert!(
            rgb_high[0] > 0.05,
            "12.5 km cirrus LUT bin at -2.5° should still catch twilight sunlight, got {:?}",
            rgb_high
        );
    }

    #[test]
    fn test_bl_and_free_tropo_overlap_no_double_counting() {
        let terrain = flat_sea_terrain();
        let n: usize = 8;
        let n2 = n * n;

        let build_grid_state = |include_dup_slab0: bool| -> AtmosphericCorridorState {
            let mut bl_rgba = vec![0u8; n2 * 4];
            let mut sfc_rgba = vec![0u8; n2 * 4];
            let mut layers_cf = vec![0u8; n2 * FREE_TROPO_LAYERS];
            let mut layers_tau = vec![0u8; n2 * FREE_TROPO_LAYERS];

            for p in 0..n2 {
                sfc_rgba[p * 4] = ((1000.0 / 4500.0) * 255.0) as u8;
                sfc_rgba[p * 4 + 1] = ((0.06 / 2.0) * 255.0) as u8;
                sfc_rgba[p * 4 + 3] = 255;

                // BL cloud deck spanning 1,200..2,200 m ASL (overlaps slab 0 [1200..1800] & slab 1 [1800..2500])
                bl_rgba[p * 4] = (0.50 * 255.0) as u8; // 50% cf
                bl_rgba[p * 4 + 1] = ((1200.0 / 3000.0) * 255.0) as u8;
                bl_rgba[p * 4 + 2] = ((2200.0 / 3500.0) * 255.0) as u8;
                bl_rgba[p * 4 + 3] = ((6.0 / 30.0) * 255.0) as u8;

                if include_dup_slab0 {
                    // Identical 50% cloud duplicated in free-tropo slabs 0 & 1
                    layers_cf[0 * n2 + p] = (0.50 * 255.0) as u8;
                    layers_tau[0 * n2 + p] = ((6.0_f64 / 25.0).sqrt() * 255.0) as u8;
                    layers_cf[1 * n2 + p] = (0.50 * 255.0) as u8;
                    layers_tau[1 * n2 + p] = ((6.0_f64 / 25.0).sqrt() * 255.0) as u8;
                }
            }

            let mut state = AtmosphericCorridorState::clear_standard(37.7, -119.5, 1000.0, 270.0);
            state.max_corridor_km = 80.0;
            state.nested_grid = Some(NestedAtmosphericGrid {
                near: None,
                far: Some(HybridGrid2D {
                    grid_size: n,
                    span_m: 200_000.0,
                    origin_lat: 37.7,
                    origin_lon: -119.5,
                    bl_rgba_b64: encode_b64_test(&bl_rgba),
                    sfc_rgba_b64: encode_b64_test(&sfc_rgba),
                    layers_cf_b64: encode_b64_test(&layers_cf),
                    layers_tau_b64: encode_b64_test(&layers_tau),
                }),
            });
            state
        };

        let bl_only = evaluate_corridor_ray(
            &terrain,
            &build_grid_state(false),
            37.7,
            -119.5,
            1100.0,
            270.0,
            25.0,
        );
        let bl_plus_dup = evaluate_corridor_ray(
            &terrain,
            &build_grid_state(true),
            37.7,
            -119.5,
            1100.0,
            270.0,
            25.0,
        );

        // Inside 1200..2200 m BL band, slab 0 (1200..1800) must not double-count; only slab 1 above 2200..2500 adds excess.
        // Without overlap deduplication, direct_beam_probability would drop by >50% relative to bl_only.
        assert!(
            bl_plus_dup.direct_beam_probability > bl_only.direct_beam_probability * 0.65,
            "BL + free-tropo overlap was double-counted: bl_only={:.4}, bl_plus_dup={:.4}",
            bl_only.direct_beam_probability,
            bl_plus_dup.direct_beam_probability
        );
    }

    #[test]
    fn test_chappuis_rose_index_zero_without_ozone_and_positive_with_300du() {
        let terrain = flat_sea_terrain();
        let mut st_no_oz = AtmosphericCorridorState::clear_standard(37.75, -119.53, 2693.0, 252.0);
        st_no_oz.stations[0].ozone_du = 0.0;
        let st_300_oz = AtmosphericCorridorState::clear_standard(37.75, -119.53, 2693.0, 252.0);

        let r_no_oz = evaluate_corridor_ray(&terrain, &st_no_oz, 37.75, -119.53, 2693.0, 252.0, 0.35);
        let r_300_oz = evaluate_corridor_ray(&terrain, &st_300_oz, 37.75, -119.53, 2693.0, 252.0, 0.35);

        assert!(
            r_no_oz.total_ozone_od_590 < 1e-6 && r_no_oz.chappuis_rose_index <= 0.02,
            "Zero ozone must produce ~0 Chappuis rose index: od={:.4}, rose={:.4}",
            r_no_oz.total_ozone_od_590,
            r_no_oz.chappuis_rose_index
        );
        assert!(
            r_300_oz.chappuis_rose_index > 0.15,
            "300 DU ozone at 0.35° sunset must produce clear positive Chappuis rose index: got {:.4}",
            r_300_oz.chappuis_rose_index
        );

        // Continuity check for beam_color_kelvin near r -> 0
        let (_, _, k_zero, _) = spectral6_to_rgb_and_kelvin(&[0.0; 6]);
        let (_, _, k_deep_red, _) =
            spectral6_to_rgb_and_kelvin(&[1e-6, 1e-6, 1e-5, 2e-4, 5e-4, 1e-3]);
        assert!(
            (k_zero - k_deep_red).abs() < 40.0,
            "beam_color_kelvin should be continuous near r -> 0: zero={} vs deep_red={}",
            k_zero,
            k_deep_red
        );
    }

    #[test]
    fn test_curved_earth_solar_elevation_shift_in_sky_dome_fire() {
        let terrain = flat_sea_terrain();
        // Symmetric mid-level cloud canvas (`slab 4: 4.5..5.8 km ASL`, horizon depression ≈ -2.01°)
        // covering ±110 km around the observer, with a clear far horizon (> 110 km).
        // At sunset due West (270°) with observer sun_el = -2.1°:
        // - West 80 km patch (toward sun) gets +0.72° curved-Earth shift -> local sun_el = -1.38° (ABOVE horizon, lit!)
        // - East 80 km patch (away from sun) gets -0.72° curved-Earth shift -> local sun_el = -2.82° (BELOW horizon, dark!)
        let n: usize = 32;
        let span_m = 760_000.0;
        let n2 = n * n;
        let bl_rgba = vec![0u8; n2 * 4];
        let mut sfc_rgba = vec![0u8; n2 * 4];
        let mut layers_cf = vec![0u8; n2 * FREE_TROPO_LAYERS];
        let mut layers_tau = vec![0u8; n2 * FREE_TROPO_LAYERS];
        for row in 0..n {
            let north_km = (((row as f64) + 0.5) / (n as f64) - 0.5) * 760.0;
            for col in 0..n {
                let east_km = (((col as f64) + 0.5) / (n as f64) - 0.5) * 760.0;
                let p = row * n + col;
                sfc_rgba[p * 4] = 0;
                sfc_rgba[p * 4 + 1] = ((0.05 / 2.0) * 255.0) as u8;
                sfc_rgba[p * 4 + 3] = 255;
                if east_km.abs() <= 110.0 && north_km.abs() <= 110.0 {
                    layers_cf[4 * n2 + p] = 120; // ~47% mid cloud canvas
                    layers_tau[4 * n2 + p] = 56; // ~1.2 optical depth
                }
            }
        }
        let mut grid_state = AtmosphericCorridorState::clear_standard(37.8, -122.5, 0.0, 270.0);
        grid_state.nested_grid = Some(NestedAtmosphericGrid {
            near: None,
            far: Some(HybridGrid2D {
                grid_size: n,
                span_m,
                origin_lat: 37.8,
                origin_lon: -122.5,
                bl_rgba_b64: encode_b64_test(&bl_rgba),
                sfc_rgba_b64: encode_b64_test(&sfc_rgba),
                layers_cf_b64: encode_b64_test(&layers_cf),
                layers_tau_b64: encode_b64_test(&layers_tau),
            }),
        });

        let dome = evaluate_sky_dome_fire(&terrain, &grid_state, 37.8, -122.5, 270.0, -2.1);
        let west_80 = dome
            .sectors
            .iter()
            .find(|s| s.sector == "W" && (s.ring_km - 80.0).abs() < 1.0)
            .unwrap();
        let east_80 = dome
            .sectors
            .iter()
            .find(|s| s.sector == "E" && (s.ring_km - 80.0).abs() < 1.0)
            .unwrap();

        assert!(
            west_80.primary_fire_score > east_80.primary_fire_score + 20.0
                && east_80.primary_fire_score < 5.0,
            "At -2.1° sunset on a symmetric 4.5 km deck, 80 km West (+0.72° shift) must remain lit while 80 km East (-0.72° shift) enters Earth's shadow: W={:.1} vs E={:.1}",
            west_80.primary_fire_score,
            east_80.primary_fire_score
        );

        // Also verify observer-to-cloud lower-deck obstruction attenuates elevated canvas when fog sits below
        let mut st_state = AtmosphericCorridorState::clear_standard(37.8, -122.5, 0.0, 270.0);
        st_state.stations[0].cloud_bands.push(CloudLayerBand {
            label: "mid".to_string(),
            base_asl_m: 4_200.0,
            top_asl_m: 5_000.0,
            cloud_fraction: 0.45,
            optical_depth_vertical: 2.0,
            aspect_ratio_h_over_d: 0.14,
            characteristic_cell_km: 12.0,
            ice_fraction: 0.5,
        });
        let mut far_clear = AtmosphericCorridorState::clear_standard(37.8, -124.0, 0.0, 270.0)
            .stations
            .pop()
            .unwrap();
        far_clear.distance_km = 140.0;
        st_state.stations.push(far_clear);

        let clear_low_canvas =
            evaluate_overhead_cloud_canvas(&terrain, &st_state, 37.8, -122.5, 270.0, -0.5);
        let mut foggy_state = st_state.clone();
        foggy_state.stations[0].cloud_bands.push(CloudLayerBand {
            label: "fog".to_string(),
            base_asl_m: 50.0,
            top_asl_m: 500.0,
            cloud_fraction: 0.95,
            optical_depth_vertical: 25.0,
            aspect_ratio_h_over_d: 0.05,
            characteristic_cell_km: 20.0,
            ice_fraction: 0.0,
        });
        let foggy_canvas =
            evaluate_overhead_cloud_canvas(&terrain, &foggy_state, 37.8, -122.5, 270.0, -0.5);
        let clear_mid = clear_low_canvas.decks.iter().find(|d| d.band == "mid").unwrap();
        let foggy_mid = foggy_canvas.decks.iter().find(|d| d.band == "mid").unwrap();
        assert!(
            foggy_mid.canvas_glow_score < clear_mid.canvas_glow_score * 0.45,
            "Thick low fog between observer and 4.2 km mid deck must attenuate perceived canvas glow: foggy={:.1} vs clear={:.1}",
            foggy_mid.canvas_glow_score,
            clear_mid.canvas_glow_score
        );
    }

    #[test]
    fn test_refraction_k_physical_sensitivity_no_mild_inversion_saturation() {
        let mut state = AtmosphericCorridorState::clear_standard(37.8, -122.5, 100.0, 270.0);
        let k_std = state.effective_refraction_k(270.0, 100.0);
        assert!(
            (k_std - 0.135).abs() < 0.01,
            "Sea-level standard lapse k should be ~0.135, got {:.4}",
            k_std
        );

        // Mild 4 K inversion across 500 m should gently increase k without saturating at 0.36
        state.stations[0].inversion_base_asl_m = 50.0;
        state.stations[0].inversion_top_asl_m = 550.0;
        state.stations[0].inversion_strength_k = 4.0;
        let k_mild = state.effective_refraction_k(270.0, 200.0);
        assert!(
            k_mild > k_std + 0.03 && k_mild < 0.30,
            "Mild inversion should increase refraction gently without saturating: k_std={:.4}, k_mild={:.4}",
            k_std,
            k_mild
        );
    }
}
