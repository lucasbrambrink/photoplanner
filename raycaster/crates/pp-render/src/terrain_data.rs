//! High-resolution in-process DEM heightmap, LiDAR normal/curvature/AO builder,
//! and satellite-guided 3D conifer forest scatterer for `pp-render`.

use crate::imagery::{fetch_nested_imagery, NestedImageryAtlases};
use crate::mesh::TreeInstance;
use pp_terrain::{
    meters_per_deg_lon, ElevationSurface, HybridTerrain, SrtmCache, METERS_PER_DEG_LAT,
};
use rayon::prelude::*;
use std::path::{Path, PathBuf};

pub const HEIGHTMAP_RES: u32 = 1024;
pub const DEFAULT_TERRAIN_SPAN_M: f64 = 28_000.0;

pub struct TerrainSceneData {
    pub origin_lat: f64,
    pub origin_lon: f64,
    pub span_m: f64,
    pub height_res: u32,
    /// `height_res * height_res` row-major f32 elevations in meters ASL (row 0 = South, col 0 = West)
    pub heights_m: Vec<f32>,
    /// `height_res * height_res * 4` RGBA8: `R=nx*0.5+0.5`, `G=ny*0.5+0.5`, `B=cavity_ao`, `A=forest_density`
    pub detail_rgba: Vec<u8>,
    pub min_elev_m: f32,
    pub max_elev_m: f32,
    pub center_elev_m: f32,
    pub imagery: NestedImageryAtlases,
    pub trees: Vec<TreeInstance>,
}

impl TerrainSceneData {
    /// Bilinearly samples elevation (m ASL) at scene local `(east_m, north_m)`.
    pub fn sample_elev_m(&self, east_m: f64, north_m: f64) -> f32 {
        let half = self.span_m * 0.5;
        let u = ((east_m + half) / self.span_m).clamp(0.0, 0.9999);
        let v = ((north_m + half) / self.span_m).clamp(0.0, 0.9999);
        let n = self.height_res as usize;
        let fx = u * (n - 1) as f64;
        let fy = v * (n - 1) as f64;
        let x0 = (fx.floor() as usize).min(n - 1);
        let y0 = (fy.floor() as usize).min(n - 1);
        let x1 = (x0 + 1).min(n - 1);
        let y1 = (y0 + 1).min(n - 1);
        let tx = (fx - x0 as f64) as f32;
        let ty = (fy - y0 as f64) as f32;
        let h00 = self.heights_m[y0 * n + x0];
        let h10 = self.heights_m[y0 * n + x1];
        let h01 = self.heights_m[y1 * n + x0];
        let h11 = self.heights_m[y1 * n + x1];
        let a = h00 * (1.0 - tx) + h10 * tx;
        let b = h01 * (1.0 - tx) + h11 * tx;
        a * (1.0 - ty) + b * ty
    }
}

/// Resolves default SRTM cache directory matching existing PhotoPlanner layout.
pub fn default_srtm_cache_dir() -> PathBuf {
    let repo_cache = PathBuf::from("data/srtm_cache");
    if repo_cache.exists() {
        return repo_cache;
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home)
            .join(".cache")
            .join("photoplanner")
            .join("srtm");
    }
    repo_cache
}

/// Builds a `HybridTerrain` backed by local + AWS Skadi SRTM tiles (and optional 1m 3DEP).
pub fn open_terrain_for_location(lat: f64, lon: f64, span_m: f64, srtm_dir: &Path) -> HybridTerrain {
    let mut srtm = SrtmCache::with_aws_skadi_cache(vec![srtm_dir.to_path_buf()], srtm_dir.to_path_buf());
    let deg_pad = (span_m / METERS_PER_DEG_LAT) * 0.75 + 0.25;
    srtm.preload_bbox(lat - deg_pad, lon - deg_pad * 1.4, lat + deg_pad, lon + deg_pad * 1.4);
    HybridTerrain::new(None, srtm)
}

#[inline]
fn hash_u32(mut x: u32) -> f32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846ca68b);
    x ^= x >> 16;
    (x as f32) / (u32::MAX as f32)
}

/// Builds the complete `1024x1024` terrain heightmap, LiDAR-grade normal/curvature/AO detail map,
/// nested multi-resolution satellite imagery atlases, and ~42,000 GPU-instanced 3D conifer trees.
pub fn build_terrain_scene_data(
    origin_lat: f64,
    origin_lon: f64,
    span_m: f64,
    terrain: &HybridTerrain,
    imagery_cache_dir: &Path,
) -> TerrainSceneData {
    let res = HEIGHTMAP_RES as usize;
    let half = span_m * 0.5;
    let m_per_lon = meters_per_deg_lon(origin_lat).max(100.0);

    // Fetch multi-resolution satellite imagery concurrently while sampling the 1024x1024 DEM!
    let (heights_m, imagery) = rayon::join(
        || {
            let mut heights = vec![0.0f32; res * res];
            heights.par_chunks_mut(res).enumerate().for_each(|(row, row_slice)| {
                let v = (row as f64 + 0.5) / res as f64;
                let north_m = -half + v * span_m;
                let lat = origin_lat + north_m / METERS_PER_DEG_LAT;
                for col in 0..res {
                    let u = (col as f64 + 0.5) / res as f64;
                    let east_m = -half + u * span_m;
                    let lon = origin_lon + east_m / m_per_lon;
                    let z = terrain.elevation_m(lat, lon);
                    row_slice[col] = if z.is_finite() { z as f32 } else { 0.0 };
                }
            });
            heights
        },
        || fetch_nested_imagery(origin_lat, origin_lon, span_m, imagery_cache_dir),
    );

    let mut min_elev = f32::INFINITY;
    let mut max_elev = f32::NEG_INFINITY;
    for &h in &heights_m {
        if h < min_elev {
            min_elev = h;
        }
        if h > max_elev {
            max_elev = h;
        }
    }
    if !min_elev.is_finite() {
        min_elev = 0.0;
        max_elev = 1000.0;
    }
    let center_elev_m = heights_m[(res / 2) * res + (res / 2)];
    let cell_m = (span_m / res as f64) as f32;

    // Estimate regional treeline from latitude (Sierra ~3100m, Tetons ~2950m, Rainier ~2100m, Coast ~1200m)
    let treeline_m: f32 = (3950.0 - (origin_lat.abs() as f32 - 30.0).max(0.0) * 95.0).clamp(1650.0, 3450.0);

    // Compute high-res surface normals, multi-scale curvature/cavity AO, and forest suitability mask
    let mut detail_rgba = vec![0u8; res * res * 4];
    let near_half = imagery.near_span_m * 0.5;
    let near_res = imagery.near_res as usize;
    let wide_res = imagery.wide_res as usize;

    detail_rgba
        .par_chunks_mut(res * 4)
        .enumerate()
        .for_each(|(row, row_buf)| {
            let y0 = row.saturating_sub(1);
            let y1 = (row + 1).min(res - 1);
            let y_r3_m = row.saturating_sub(4);
            let y_r3_p = (row + 4).min(res - 1);
            let y_r9_m = row.saturating_sub(12);
            let y_r9_p = (row + 12).min(res - 1);
            let north_m = -half + ((row as f64 + 0.5) / res as f64) * span_m;

            for col in 0..res {
                let x0 = col.saturating_sub(1);
                let x1 = (col + 1).min(res - 1);
                let x_r3_m = col.saturating_sub(4);
                let x_r3_p = (col + 4).min(res - 1);
                let x_r9_m = col.saturating_sub(12);
                let x_r9_p = (col + 12).min(res - 1);

                let hc = heights_m[row * res + col];
                let hl = heights_m[row * res + x0];
                let hr = heights_m[row * res + x1];
                let hd = heights_m[y0 * res + col];
                let hu = heights_m[y1 * res + col];

                let dz_dx = (hr - hl) / (2.0 * cell_m);
                let dz_dy = (hu - hd) / (2.0 * cell_m);
                let inv_len = 1.0 / (dz_dx * dz_dx + dz_dy * dz_dy + 1.0).sqrt();
                let nx = -dz_dx * inv_len;
                let ny = -dz_dy * inv_len;
                let nz = inv_len;

                // Multi-radius topographic openness / cavity AO
                let avg_near = 0.25
                    * (heights_m[row * res + x_r3_m]
                        + heights_m[row * res + x_r3_p]
                        + heights_m[y_r3_m * res + col]
                        + heights_m[y_r3_p * res + col]);
                let avg_far = 0.25
                    * (heights_m[row * res + x_r9_m]
                        + heights_m[row * res + x_r9_p]
                        + heights_m[y_r9_m * res + col]
                        + heights_m[y_r9_p * res + col]);
                let lap_near = (hc - avg_near) / (cell_m * 4.0);
                let lap_far = (hc - avg_far) / (cell_m * 12.0);
                let cavity_ao = (0.86 + lap_near * 0.58 + lap_far * 0.34).clamp(0.28, 1.15);

                // Forest suitability from imagery greenness + slope + elevation
                let east_m = -half + ((col as f64 + 0.5) / res as f64) * span_m;
                let green_sig = if east_m.abs() < near_half && north_m.abs() < near_half {
                    let nu = ((east_m + near_half) / imagery.near_span_m).clamp(0.0, 0.9999);
                    let nv = ((north_m + near_half) / imagery.near_span_m).clamp(0.0, 0.9999);
                    let px = (nu * near_res as f64) as usize;
                    let py = (nv * near_res as f64) as usize;
                    imagery.near_rgba[(py * near_res + px) * 4 + 3] as f32 / 255.0
                } else {
                    let wu = (col * wide_res / res).min(wide_res - 1);
                    let wv = (row * wide_res / res).min(wide_res - 1);
                    imagery.wide_rgba[(wv * wide_res + wu) * 4 + 3] as f32 / 255.0
                };

                let slope = (1.0 - nz).max(0.0);
                let slope_ok = ((0.18 - slope) / 0.14).clamp(0.0, 1.0); // fades out sharply above ~32 deg cliffs
                let elev_ok = if hc <= 4.0 {
                    0.0
                } else {
                    ((treeline_m - hc) / 480.0).clamp(0.0, 1.0)
                };
                let forest_density = if imagery.has_live_imagery {
                    (green_sig * 1.45 * slope_ok * elev_ok).clamp(0.0, 1.0)
                } else {
                    (0.75 * slope_ok * elev_ok).clamp(0.0, 1.0)
                };

                let o4 = col * 4;
                row_buf[o4] = ((nx * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                row_buf[o4 + 1] = ((ny * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                row_buf[o4 + 2] = ((cavity_ao / 1.15).clamp(0.0, 1.0) * 255.0).round() as u8;
                row_buf[o4 + 3] = (forest_density * 255.0).round() as u8;
            }
        });

    // Scatter up to ~44,000 GPU-instanced 3D conifers concentrated within +/-8.5 km of the target massif
    let mut trees = Vec::with_capacity(44_000);
    let forest_span_m = (span_m * 0.62).min(17_000.0);
    let forest_half = forest_span_m * 0.5;
    let grid_side = 270usize;
    let step_m = forest_span_m / grid_side as f64;

    for gy in 0..grid_side {
        for gx in 0..grid_side {
            let seed = ((gy as u32) << 12) ^ (gx as u32).wrapping_mul(2654435761);
            let jx = (hash_u32(seed) - 0.5) as f64 * step_m * 0.92;
            let jy = (hash_u32(seed.wrapping_add(17)) - 0.5) as f64 * step_m * 0.92;
            let east_m = -forest_half + (gx as f64 + 0.5) * step_m + jx;
            let north_m = -forest_half + (gy as f64 + 0.5) * step_m + jy;

            let u = ((east_m + half) / span_m).clamp(0.0, 0.9999);
            let v = ((north_m + half) / span_m).clamp(0.0, 0.9999);
            let col = (u * (res - 1) as f64) as usize;
            let row = (v * (res - 1) as f64) as usize;
            let fd = detail_rgba[(row * res + col) * 4 + 3] as f32 / 255.0;
            if fd < 0.24 {
                continue;
            }
            let keep_roll = hash_u32(seed.wrapping_add(53));
            if keep_roll > fd * 1.12 {
                continue;
            }
            let elev = heights_m[row * res + col];
            if elev <= 5.0 || elev > treeline_m {
                continue;
            }
            // Taller old-growth pines in lower valleys, shorter krummholz near treeline
            let alt_scale = (1.0 - ((elev - (treeline_m - 600.0)).max(0.0) / 700.0) * 0.52).clamp(0.45, 1.0);
            let h_m = (18.0 + hash_u32(seed.wrapping_add(97)) * 22.0) * alt_scale;
            let rot = hash_u32(seed.wrapping_add(131)) * std::f32::consts::TAU;
            let width_ratio = 0.85 + hash_u32(seed.wrapping_add(173)) * 0.42;
            let hue_jitter = hash_u32(seed.wrapping_add(211)) - 0.5;

            trees.push(TreeInstance {
                // Sink trunk 1.5m into slope so trees never float on steeper terrain
                world_pos: [east_m as f32, elev - 1.5, -north_m as f32],
                height_m: h_m,
                params: [rot, width_ratio, hue_jitter, fd],
            });
            if trees.len() >= 48_000 {
                break;
            }
        }
        if trees.len() >= 48_000 {
            break;
        }
    }

    TerrainSceneData {
        origin_lat,
        origin_lon,
        span_m,
        height_res: HEIGHTMAP_RES,
        heights_m,
        detail_rgba,
        min_elev_m: min_elev,
        max_elev_m: max_elev,
        center_elev_m,
        imagery,
        trees,
    }
}
