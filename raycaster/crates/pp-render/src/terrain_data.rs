//! High-resolution in-process DEM heightmap, LiDAR normal/curvature/AO builder,
//! and satellite-guided 3D conifer forest scatterer for `pp-render`.

use crate::imagery::{fetch_nested_imagery, NestedImageryAtlases, ATLAS_RES, NEAR_IMAGERY_SPAN_M};
use crate::mesh::{TrailVertex, TreeInstance};
use crate::tiles::{choose_elevation_zoom, choose_imagery_zooms, TilePyramidCache};
use chrono::{NaiveDate, TimeZone, Utc};
use glam::Vec3;
use pp_solar::solar_position;
use pp_terrain::{
    meters_per_deg_lon, ElevationSurface, HybridTerrain, MaxMipmapGrid1m, SrtmCache,
    METERS_PER_DEG_LAT,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub const HEIGHTMAP_RES: u32 = 1024;
pub const DEFAULT_TERRAIN_SPAN_M: f64 = 28_000.0;

#[derive(Debug, Clone, Copy)]
pub struct TerrainHit {
    pub east_m: f32,
    pub elev_m: f32,
    pub north_m: f32,
    pub lat: f64,
    pub lon: f64,
    pub slope_deg: f32,
}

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
    /// Builds a lightweight headless DEM-only `TerrainSceneData` (zero imagery downloads, zero trees)
    /// for fast server-side 3D horizon rings, vantage scanning, and per-minute light scripts (`< 15 ms`).
    pub fn from_elevation_fn<F>(
        origin_lat: f64,
        origin_lon: f64,
        span_m: f64,
        height_res: u32,
        elev_fn: F,
    ) -> Self
    where
        F: Fn(f64, f64) -> f64 + Sync,
    {
        let res = height_res.max(32) as usize;
        let half = span_m * 0.5;
        let m_per_lon = meters_per_deg_lon(origin_lat).max(100.0);
        let mut heights_m = vec![0.0f32; res * res];
        heights_m
            .par_chunks_mut(res)
            .enumerate()
            .for_each(|(row, row_slice)| {
                let v = row as f64 / (res - 1) as f64;
                let north_m = -half + v * span_m;
                let lat = origin_lat + north_m / METERS_PER_DEG_LAT;
                for (col, cell) in row_slice.iter_mut().enumerate().take(res) {
                    let u = col as f64 / (res - 1) as f64;
                    let east_m = -half + u * span_m;
                    let lon = origin_lon + east_m / m_per_lon;
                    let z = elev_fn(lat, lon);
                    *cell = if z.is_finite() { z as f32 } else { 0.0 };
                }
            });
        let mut min_elev_m = f32::INFINITY;
        let mut max_elev_m = f32::NEG_INFINITY;
        for &z in &heights_m {
            if z < min_elev_m {
                min_elev_m = z;
            }
            if z > max_elev_m {
                max_elev_m = z;
            }
        }
        if !min_elev_m.is_finite() {
            min_elev_m = 0.0;
            max_elev_m = 0.0;
        }
        let center_elev_m = heights_m[(res / 2) * res + (res / 2)];
        Self {
            origin_lat,
            origin_lon,
            span_m,
            height_res: res as u32,
            heights_m,
            detail_rgba: Vec::new(),
            min_elev_m,
            max_elev_m,
            center_elev_m,
            imagery: NestedImageryAtlases {
                near_rgba: vec![0u8; 4],
                wide_rgba: vec![0u8; 4],
                near_res: 1,
                wide_res: 1,
                near_span_m: 4000.0,
                wide_span_m: span_m,
                has_live_imagery: false,
            },
            trees: Vec::new(),
        }
    }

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

    /// Fast ray-heightmap intersection in scene coordinates (`+X East, +Y Up, +Z South = -North`).
    pub fn raycast_world(&self, ray_origin: Vec3, ray_dir: Vec3) -> Option<TerrainHit> {
        let half = (self.span_m * 0.5) as f32;
        let mut t = 15.0_f32;
        let mut prev_t = t;
        let mut prev_above = true;

        while t < 48_000.0 {
            let p = ray_origin + ray_dir * t;
            let east = p.x;
            let north = -p.z;
            if east.abs() <= half && north.abs() <= half {
                let ground = self.sample_elev_m(east as f64, north as f64);
                let above = p.y > ground;
                if !above && prev_above {
                    // Binary search refinement (10 iterations -> sub-meter hit precision!)
                    let mut lo = prev_t;
                    let mut hi = t;
                    for _ in 0..10 {
                        let mid = 0.5 * (lo + hi);
                        let pm = ray_origin + ray_dir * mid;
                        let gm = self.sample_elev_m(pm.x as f64, (-pm.z) as f64);
                        if pm.y > gm {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    let ph = ray_origin + ray_dir * hi;
                    let eh = ph.x as f64;
                    let nh = (-ph.z) as f64;
                    let gh = self.sample_elev_m(eh, nh);
                    let gx = self.sample_elev_m(eh + 18.0, nh) - self.sample_elev_m(eh - 18.0, nh);
                    let gy = self.sample_elev_m(eh, nh + 18.0) - self.sample_elev_m(eh, nh - 18.0);
                    let slope_deg = ((gx * gx + gy * gy).sqrt() / 36.0).atan().to_degrees();
                    let lat = self.origin_lat + nh / METERS_PER_DEG_LAT;
                    let lon = self.origin_lon + eh / meters_per_deg_lon(self.origin_lat).max(100.0);
                    return Some(TerrainHit {
                        east_m: ph.x,
                        elev_m: gh,
                        north_m: -ph.z,
                        lat,
                        lon,
                        slope_deg,
                    });
                }
                prev_above = above;
            }
            prev_t = t;
            t += (t * 0.012).clamp(18.0, 260.0);
        }
        None
    }

    /// Converts geographic `[lon, lat]` GPS trail polylines into crisp ground-draped 3D ribbons,
    /// preserving real switchback geometry while guarding against artificial jump segments.
    #[allow(clippy::type_complexity)]
    pub fn build_trail_ribbons(&self, routes: &[(Vec<[f64; 2]>, [f32; 4], f32)]) -> Vec<TrailVertex> {
        let mut verts = Vec::new();
        let half = self.span_m * 0.5;
        let m_per_lon = meters_per_deg_lon(self.origin_lat).max(100.0);

        for (coords, color, half_width_m) in routes {
            if coords.len() < 2 {
                continue;
            }
            let mut pts: Vec<Vec3> = Vec::new();
            for win in coords.windows(2) {
                let e0 = (win[0][0] - self.origin_lon) * m_per_lon;
                let n0 = (win[0][1] - self.origin_lat) * METERS_PER_DEG_LAT;
                let e1 = (win[1][0] - self.origin_lon) * m_per_lon;
                let n1 = (win[1][1] - self.origin_lat) * METERS_PER_DEG_LAT;
                let seg_len = ((e1 - e0).powi(2) + (n1 - n0).powi(2)).sqrt();
                if seg_len < 1.5 {
                    continue;
                }
                // Guard against drawing accidental straight-line canyon jumps
                if seg_len > 220.0 {
                    // Flush current run and start a clean disconnected sub-segment
                    emit_ribbon_run(&pts, *color, *half_width_m, &mut verts);
                    pts.clear();
                    continue;
                }
                let steps = (seg_len / 16.0).ceil().clamp(1.0, 16.0) as usize;
                let start_k = usize::from(!pts.is_empty());
                let sample_r = (self.span_m / self.height_res.max(1) as f64).clamp(10.0, 24.0) * 0.65;
                for k in start_k..=steps {
                    let t = k as f64 / steps as f64;
                    let east = e0 + (e1 - e0) * t;
                    let north = n0 + (n1 - n0) * t;
                    if east.abs() <= half * 0.96 && north.abs() <= half * 0.96 {
                        // Sample center + 4 neighbors so ribbons never clip under steep 50–70° cliff walls
                        let z_c = self.sample_elev_m(east, north);
                        let z_n = self.sample_elev_m(east, north + sample_r);
                        let z_s = self.sample_elev_m(east, north - sample_r);
                        let z_e = self.sample_elev_m(east + sample_r, north);
                        let z_w = self.sample_elev_m(east - sample_r, north);
                        let elev = z_c.max(z_n).max(z_s).max(z_e).max(z_w) + 9.0;
                        pts.push(Vec3::new(east as f32, elev, -north as f32));
                    } else if !pts.is_empty() {
                        emit_ribbon_run(&pts, *color, *half_width_m, &mut verts);
                        pts.clear();
                    }
                }
            }
            emit_ribbon_run(&pts, *color, *half_width_m, &mut verts);
        }
        verts
    }

    /// Converts geographic `[lon, lat]` trail polylines with **per-vertex RGBA color & width**
    /// into smoothly interpolated ground-draped 3D ribbons (for lighting-spectrum & visibility shading!).
    pub fn build_colored_trail_ribbons(&self, routes: &[ColoredTrailInput]) -> Vec<TrailVertex> {
        let mut verts = Vec::new();
        let half = self.span_m * 0.5;
        let m_per_lon = meters_per_deg_lon(self.origin_lat).max(100.0);
        let sample_r = (self.span_m / self.height_res.max(1) as f64).clamp(10.0, 24.0) * 0.65;

        for route in routes {
            if route.points.len() < 2 {
                continue;
            }
            let mut pts: Vec<(Vec3, [f32; 4], f32)> = Vec::new();
            for win in route.points.windows(2) {
                let (c0, col0, w0) = win[0];
                let (c1, col1, w1) = win[1];
                let e0 = (c0[0] - self.origin_lon) * m_per_lon;
                let n0 = (c0[1] - self.origin_lat) * METERS_PER_DEG_LAT;
                let e1 = (c1[0] - self.origin_lon) * m_per_lon;
                let n1 = (c1[1] - self.origin_lat) * METERS_PER_DEG_LAT;
                let seg_len = ((e1 - e0).powi(2) + (n1 - n0).powi(2)).sqrt();
                if seg_len < 1.5 {
                    continue;
                }
                if seg_len > 220.0 {
                    emit_colored_ribbon_run(&pts, &mut verts);
                    pts.clear();
                    continue;
                }
                let steps = (seg_len / 16.0).ceil().clamp(1.0, 16.0) as usize;
                let start_k = usize::from(!pts.is_empty());
                for k in start_k..=steps {
                    let t = k as f64 / steps as f64;
                    let tf = t as f32;
                    let east = e0 + (e1 - e0) * t;
                    let north = n0 + (n1 - n0) * t;
                    if east.abs() <= half * 0.96 && north.abs() <= half * 0.96 {
                        let z_c = self.sample_elev_m(east, north);
                        let z_n = self.sample_elev_m(east, north + sample_r);
                        let z_s = self.sample_elev_m(east, north - sample_r);
                        let z_e = self.sample_elev_m(east + sample_r, north);
                        let z_w = self.sample_elev_m(east - sample_r, north);
                        let elev = z_c.max(z_n).max(z_s).max(z_e).max(z_w) + 9.0;
                        let col = [
                            col0[0] + (col1[0] - col0[0]) * tf,
                            col0[1] + (col1[1] - col0[1]) * tf,
                            col0[2] + (col1[2] - col0[2]) * tf,
                            col0[3] + (col1[3] - col0[3]) * tf,
                        ];
                        let w = w0 + (w1 - w0) * tf;
                        pts.push((Vec3::new(east as f32, elev, -north as f32), col, w));
                    } else if !pts.is_empty() {
                        emit_colored_ribbon_run(&pts, &mut verts);
                        pts.clear();
                    }
                }
            }
            emit_colored_ribbon_run(&pts, &mut verts);
        }
        verts
    }

    /// Evaluates subject visibility / viewpoint quality `[0.0 ..= 1.0]` from `(vantage_lat, vantage_lon)`
    /// to `(target_lat, target_lon)` using 3 terrain-elevation rays (summit crown, upper face, mid-face).
    /// Returns `0.0` when completely blocked by intervening ridges, scaling smoothly to `1.0` for
    /// commanding, unobstructed views at ideal photography distance.
    pub fn subject_visibility_score(
        &self,
        vantage_lat: f64,
        vantage_lon: f64,
        target_lat: f64,
        target_lon: f64,
    ) -> f32 {
        let m_per_lon = meters_per_deg_lon(self.origin_lat).max(100.0);
        let ve = (vantage_lon - self.origin_lon) * m_per_lon;
        let vn = (vantage_lat - self.origin_lat) * METERS_PER_DEG_LAT;
        let te = (target_lon - self.origin_lon) * m_per_lon;
        let tn = (target_lat - self.origin_lat) * METERS_PER_DEG_LAT;

        let half = self.span_m * 0.49;
        if ve.abs() > half || vn.abs() > half || te.abs() > half || tn.abs() > half {
            return 0.0;
        }
        let dist_m = (te - ve).hypot(tn - vn);
        if dist_m < 140.0 {
            return 0.25; // Standing right on the subject itself
        }

        let vz = self.sample_elev_m(ve, vn) + 2.0;
        let tz = self.sample_elev_m(te, tn);
        let steps = (dist_m / 110.0).ceil().clamp(14.0, 44.0) as usize;

        // Cast 3 vertical face rays: crown (+8 m), upper face (-45 m), mid-face (-110 m)
        let target_offsets = [8.0_f32, -45.0_f32, -110.0_f32];
        let mut clear_rays = 0.0_f32;
        for (ray_i, off_m) in target_offsets.iter().enumerate() {
            let ray_tz = tz + off_m;
            let mut blocked = false;
            // Skip very close to origin (k=0) and target peak body itself (last 4%)
            let end_k = ((steps as f32) * 0.94).floor().max(2.0) as usize;
            for k in 1..end_k {
                let frac = k as f64 / steps as f64;
                let e = ve + (te - ve) * frac;
                let n = vn + (tn - vn) * frac;
                let ray_z = vz + (ray_tz - vz) * frac as f32;
                let terr_z = self.sample_elev_m(e, n);
                // Small 3 m DEM tolerance so micro-bumps don't falsely block clear ridges
                if terr_z > ray_z + 3.0 {
                    blocked = true;
                    break;
                }
            }
            if !blocked {
                clear_rays += match ray_i {
                    0 => 0.46, // Summit crown clear
                    1 => 0.34, // Upper granite face clear
                    _ => 0.20, // Full lower-to-mid face clear
                };
            }
        }
        if clear_rays <= 0.01 {
            return 0.0;
        }

        // Mild framing-distance weight: best between 0.6 km and 10 km, gentle roll-off beyond 14 km
        let dist_km = (dist_m / 1000.0) as f32;
        let dist_factor = if dist_km < 0.6 {
            (0.65 + 0.35 * (dist_km / 0.6)).clamp(0.55, 1.0)
        } else if dist_km <= 10.5 {
            1.0
        } else {
            (1.0 - (dist_km - 10.5) * 0.04).clamp(0.55, 1.0)
        };
        (clear_rays * dist_factor).clamp(0.0, 1.0)
    }

    /// Computes an instant 64-point 3D Line-of-Sight elevation profile directly on the loaded
    /// `TerrainSceneData` heightmap (works anywhere in all 50 US states in `<0.2 ms`!).
    pub fn raycast_point_to_point_los(
        &self,
        v_lat: f64,
        v_lon: f64,
        t_lat: f64,
        t_lon: f64,
        samples: usize,
    ) -> FastLosProfile {
        let m_per_lon = meters_per_deg_lon(self.origin_lat).max(100.0);
        let ve = (v_lon - self.origin_lon) * m_per_lon;
        let vn = (v_lat - self.origin_lat) * METERS_PER_DEG_LAT;
        let te = (t_lon - self.origin_lon) * m_per_lon;
        let tn = (t_lat - self.origin_lat) * METERS_PER_DEG_LAT;

        let de = te - ve;
        let dn = tn - vn;
        let dist_m = de.hypot(dn).max(1.0);
        let dist_mi = dist_m / 1609.344;
        let bearing_deg = de.atan2(dn).to_degrees().rem_euclid(360.0);

        let vz = self.sample_elev_m(ve, vn) + 2.0;
        let tz = self.sample_elev_m(te, tn) + 4.0;
        let n_pts = samples.clamp(16, 128);

        let mut profile_64 = Vec::with_capacity(n_pts);
        let mut max_obs_m = 0.0_f32;
        let mut obs_dist_mi: Option<f64> = None;

        for i in 0..n_pts {
            let frac = i as f64 / (n_pts - 1) as f64;
            let e = ve + de * frac;
            let n = vn + dn * frac;
            let terr_m = self.sample_elev_m(e, n);
            let ray_m = vz + (tz - vz) * frac as f32;
            let d_mi = (dist_mi * frac) as f32;
            profile_64.push((d_mi, terr_m * 3.28084, ray_m * 3.28084));
            if i > 0 && frac < 0.95 {
                let over = terr_m - ray_m;
                if over > max_obs_m {
                    max_obs_m = over;
                    obs_dist_mi = Some(dist_mi * frac);
                }
            }
        }

        let vis_frac = self.subject_visibility_score(v_lat, v_lon, t_lat, t_lon);
        let is_visible = max_obs_m <= 3.5;

        FastLosProfile {
            is_visible,
            visibility_fraction: if is_visible { vis_frac.max(0.45) } else { 0.0 },
            distance_miles: dist_mi,
            bearing_deg,
            max_obstruction_ft: (max_obs_m.max(0.0) as f64) * 3.28084,
            obstruction_dist_miles: if is_visible { None } else { obs_dist_mi },
            profile_64,
        }
    }

    /// Casts a fast 3D terrain shadow ray from `(lat, lon)` toward `(sun_az_deg, sun_el_deg)`.
    /// Returns `Some(dist_m)` of the first ridge blocking the solar beam, or `None` if sunlit.
    pub fn shadow_ridge_hit_m(
        &self,
        lat: f64,
        lon: f64,
        sun_az_deg: f32,
        sun_el_deg: f32,
    ) -> Option<f32> {
        if sun_el_deg <= 0.1 {
            return Some(0.0);
        }
        let m_per_lon = meters_per_deg_lon(self.origin_lat).max(100.0);
        let e0 = (lon - self.origin_lon) * m_per_lon;
        let n0 = (lat - self.origin_lat) * METERS_PER_DEG_LAT;
        let z0 = self.sample_elev_m(e0, n0) + 6.0;

        let az_rad = (sun_az_deg as f64).to_radians();
        let dir_e = az_rad.sin();
        let dir_n = az_rad.cos();
        let tan_el = (sun_el_deg as f64).to_radians().tan() as f32;
        let half = self.span_m * 0.48;

        let mut dist = 90.0_f64;
        while dist <= 13_500.0 {
            let e = e0 + dir_e * dist;
            let n = n0 + dir_n * dist;
            if e.abs() > half || n.abs() > half {
                break;
            }
            let ray_z = z0 + (dist as f32) * tan_el;
            let terr_z = self.sample_elev_m(e, n);
            if terr_z > ray_z + 4.0 {
                return Some(dist as f32);
            }
            dist += (dist * 0.12).clamp(90.0, 420.0);
        }
        None
    }

    /// Casts a fast 3D terrain shadow ray from `(lat, lon)` toward the sun `(sun_az_deg, sun_el_deg)`
    /// to test whether surrounding peaks/ridges shadow that point at that time of day.
    pub fn is_point_sunlit(&self, lat: f64, lon: f64, sun_az_deg: f32, sun_el_deg: f32) -> bool {
        sun_el_deg > 0.1 && self.shadow_ridge_hit_m(lat, lon, sun_az_deg, sun_el_deg).is_none()
    }

    /// Computes a full 360-degree DEM horizon elevation ring (`1°` azimuth bins `0..360°`)
    /// from `(lat, lon)` with curved-Earth refraction drop (`R_eff = 7,323 km`) in `< 2 ms`.
    /// Each bin stores the maximum terrain horizon elevation angle in degrees along that azimuth.
    pub fn compute_horizon_ring_360(&self, lat: f64, lon: f64) -> Vec<f32> {
        const R_EFF_M: f64 = 6_371_000.0 / (1.0 - 0.13);
        let m_per_lon = meters_per_deg_lon(self.origin_lat).max(100.0);
        let e0 = (lon - self.origin_lon) * m_per_lon;
        let n0 = (lat - self.origin_lat) * METERS_PER_DEG_LAT;
        let z0 = self.sample_elev_m(e0, n0) as f64 + 2.0;
        let half = self.span_m * 0.48;
        let max_dist = (self.span_m * 0.48).min(28_000.0);

        let mut ring = vec![-2.0_f32; 360];
        for az_deg in 0..360usize {
            let az_rad = (az_deg as f64).to_radians();
            let dir_e = az_rad.sin();
            let dir_n = az_rad.cos();
            let mut max_el = -2.0_f64;
            let mut dist = 60.0_f64;
            while dist <= max_dist {
                let e = e0 + dir_e * dist;
                let n = n0 + dir_n * dist;
                if e.abs() > half || n.abs() > half {
                    break;
                }
                let terr_z = self.sample_elev_m(e, n) as f64;
                let curv_drop = (dist * dist) / (2.0 * R_EFF_M);
                let el_deg = ((terr_z - z0 - curv_drop) / dist).atan().to_degrees();
                if el_deg > max_el {
                    max_el = el_deg;
                }
                dist += (dist * 0.08).clamp(50.0, 320.0);
            }
            ring[az_deg] = max_el.clamp(-4.0, 80.0) as f32;
        }
        ring
    }
}

/// Smooth visible fraction `[0.0 ..= 1.0]` of the solar disk (`±0.267°` radius) above a
/// terrain horizon elevation angle (`deg`).
#[inline]
pub fn terrain_disk_visibility(sun_el_deg: f32, horizon_el_deg: f32) -> f32 {
    const SOLAR_RADIUS_DEG: f32 = 0.267;
    let t = ((sun_el_deg - (horizon_el_deg - SOLAR_RADIUS_DEG)) / (2.0 * SOLAR_RADIUS_DEG))
        .clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// 3D surface-normal lighting analysis of the camera-facing side of a mountain/cliff subject
/// as seen from a candidate tripod vantage point.
#[derive(Debug, Clone, Copy)]
pub struct SubjectFaceLight {
    /// `[0.0 ..= 1.0]` how strongly visible cliff/ridge facets catch sculptural 15°–42° raking sidelight
    pub facing_raking_score: f32,
    /// `[0.0 ..= 1.0]` flat head-on frontlight index (high = washed-out rock micro-texture)
    pub frontlit_flatness: f32,
    /// `[0.0 ..= 1.0]` fraction of the camera-facing subject patch receiving direct sunlight (not ridge-shadowed)
    pub lit_face_fraction: f32,
    /// Mean terrain slope (`deg`) across the visible subject patch (`> 30°` = sheer cliff/wall)
    pub mean_face_slope_deg: f32,
    /// Concise photographic descriptor of the 3D subject-face illumination
    pub light_angle_label: &'static str,
}

/// Off-trail 3D terrain vantage candidate discovered by scanning the loaded DEM heightmap
/// (provides global coverage on backcountry ridges, Alps, Patagonia, Iceland, and safari plains
/// even where OSM has zero hiking trails).
#[derive(Debug, Clone)]
pub struct TerrainVantageCandidate {
    pub label: String,
    pub lat: f64,
    pub lon: f64,
    pub elev_m: f32,
    pub slope_deg: f32,
    pub prominence_m: f32,
    pub visibility_fraction: f32,
    pub dist_to_subject_mi: f64,
    pub bearing_from_subject_deg: f32,
}

impl TerrainSceneData {
    /// Computes the unit 3D terrain surface normal `[nx_east, ny_north, nz_up]` and local slope
    /// angle (`deg`) at `(east_m, north_m)` via central finite differences on the loaded DEM.
    pub fn sample_normal_and_slope(&self, east_m: f64, north_m: f64) -> ([f32; 3], f32) {
        let step = (self.span_m / self.height_res.max(16) as f64).clamp(18.0, 65.0);
        let z_w = self.sample_elev_m(east_m - step, north_m) as f64;
        let z_e = self.sample_elev_m(east_m + step, north_m) as f64;
        let z_s = self.sample_elev_m(east_m, north_m - step) as f64;
        let z_n = self.sample_elev_m(east_m, north_m + step) as f64;
        let dz_de = (z_e - z_w) / (2.0 * step);
        let dz_dn = (z_n - z_s) / (2.0 * step);
        let nx = -dz_de;
        let ny = -dz_dn;
        let nz = 1.0_f64;
        let len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-6);
        let normal = [(nx / len) as f32, (ny / len) as f32, (nz / len) as f32];
        let slope_deg = (dz_de.hypot(dz_dn)).atan().to_degrees() as f32;
        (normal, slope_deg)
    }

    /// Evaluates true 3D surface-normal raking sidelight, frontlight flatness, and direct ridge
    /// illumination across a 7-point patch on the camera-facing side of `(target_lat, target_lon)`
    /// as viewed from `(vantage_lat, vantage_lon)` under sun `(sun_az_deg, sun_el_deg)`.
    pub fn evaluate_subject_face_lighting(
        &self,
        vantage_lat: f64,
        vantage_lon: f64,
        target_lat: f64,
        target_lon: f64,
        sun_az_deg: f32,
        sun_el_deg: f32,
    ) -> SubjectFaceLight {
        let m_per_lon = meters_per_deg_lon(self.origin_lat).max(100.0);
        let ve = (vantage_lon - self.origin_lon) * m_per_lon;
        let vn = (vantage_lat - self.origin_lat) * METERS_PER_DEG_LAT;
        let te = (target_lon - self.origin_lon) * m_per_lon;
        let tn = (target_lat - self.origin_lat) * METERS_PER_DEG_LAT;

        let to_cam_e = ve - te;
        let to_cam_n = vn - tn;
        let cam_dist = to_cam_e.hypot(to_cam_n).max(1.0);
        let dir_cam_e = to_cam_e / cam_dist;
        let dir_cam_n = to_cam_n / cam_dist;
        // Lateral axis perpendicular to camera sightline
        let right_e = dir_cam_n;
        let right_n = -dir_cam_e;

        let az_rad = (sun_az_deg as f64).to_radians();
        let el_rad = (sun_el_deg as f64).to_radians();
        let sun_e = (el_rad.cos() * az_rad.sin()) as f32;
        let sun_n = (el_rad.cos() * az_rad.cos()) as f32;
        let sun_u = el_rad.sin() as f32;
        let sun_horiz_dot_cam =
            (az_rad.sin() * dir_cam_e + az_rad.cos() * dir_cam_n).clamp(-1.0, 1.0) as f32;

        // 7-point patch biased onto the camera-facing flank of the subject peak/cliff
        let patch_offsets_m: [(f64, f64); 7] = [
            (0.0, 0.0),
            (110.0, 0.0),
            (240.0, 0.0),
            (140.0, -140.0),
            (140.0, 140.0),
            (260.0, -180.0),
            (260.0, 180.0),
        ];

        let mut sum_w = 0.0_f32;
        let mut sum_raking = 0.0_f32;
        let mut sum_flat = 0.0_f32;
        let mut sum_lit = 0.0_f32;
        let mut sum_slope = 0.0_f32;
        let mut n_samples = 0.0_f32;

        let half = self.span_m * 0.48;
        let vz = self.sample_elev_m(ve, vn);
        for (fwd_m, lat_m) in patch_offsets_m {
            // Don't march past the camera itself for close-up subjects
            let f_clamped = fwd_m.min(cam_dist * 0.35);
            let pe = te + dir_cam_e * f_clamped + right_e * lat_m;
            let pn = tn + dir_cam_n * f_clamped + right_n * lat_m;
            if pe.abs() > half || pn.abs() > half {
                continue;
            }
            let pz = self.sample_elev_m(pe, pn);
            let (nrm, slope_deg) = self.sample_normal_and_slope(pe, pn);
            sum_slope += slope_deg;
            n_samples += 1.0;

            let p_lat = self.origin_lat + pn / METERS_PER_DEG_LAT;
            let p_lon = self.origin_lon + pe / m_per_lon;
            let sunlit = sun_el_deg > 0.05
                && self
                    .shadow_ridge_hit_m(p_lat, p_lon, sun_az_deg, sun_el_deg)
                    .is_none();

            // Unit vector from surface patch point toward camera
            let vc_e = (ve - pe) as f32;
            let vc_n = (vn - pn) as f32;
            let vc_u = (vz + 2.0 - pz) as f32;
            let vc_len = (vc_e * vc_e + vc_n * vc_n + vc_u * vc_u).sqrt().max(1.0);
            let ndotv =
                (nrm[0] * (vc_e / vc_len) + nrm[1] * (vc_n / vc_len) + nrm[2] * (vc_u / vc_len))
                    .clamp(0.0, 1.0);

            // Emphasize steep camera-facing walls when present; keep gentle domes non-zero
            let face_w = (0.25 + 0.75 * ndotv) * (0.55 + 0.45 * (slope_deg / 35.0).clamp(0.0, 1.0));
            let ndotl = (nrm[0] * sun_e + nrm[1] * sun_n + nrm[2] * sun_u).clamp(0.0, 1.0);

            // Sculptural raking light peaks for grazing 15°..45° incidence (ndotl ~ 0.16..0.68)
            // with strong side-angle separation from camera sightline (not dead-flat frontlight).
            let grazing_bell = if sunlit && ndotl > 0.04 {
                let rise = ((ndotl - 0.04) / 0.22).clamp(0.0, 1.0);
                let fall = 1.0 - ((ndotl - 0.64) / 0.34).clamp(0.0, 1.0);
                let side_sculpt = 1.0 - 0.42 * sun_horiz_dot_cam.max(0.0).powi(2);
                (rise * fall * side_sculpt).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let flat_front = if sunlit {
                (((ndotl - 0.68) / 0.28).clamp(0.0, 1.0))
                    * ((sun_horiz_dot_cam - 0.50) / 0.50).clamp(0.0, 1.0)
            } else {
                0.0
            };

            sum_w += face_w;
            sum_raking += face_w * grazing_bell;
            sum_flat += face_w * flat_front;
            sum_lit += face_w * if sunlit && ndotl > 0.03 { 1.0 } else { 0.0 };
        }

        let norm = sum_w.max(1e-4);
        let facing_raking_score = (sum_raking / norm).clamp(0.0, 1.0);
        let frontlit_flatness = (sum_flat / norm).clamp(0.0, 1.0);
        let lit_face_fraction = (sum_lit / norm).clamp(0.0, 1.0);
        let mean_face_slope_deg = if n_samples > 0.0 {
            sum_slope / n_samples
        } else {
            0.0
        };

        let light_angle_label = if sun_el_deg <= -0.5 {
            "Twilight Ambient"
        } else if lit_face_fraction < 0.20 {
            if sun_horiz_dot_cam < -0.45 {
                "Backlit Silhouette"
            } else {
                "Ridge-Shadowed Face"
            }
        } else if facing_raking_score >= 0.58 {
            "3D Raking Sidelight"
        } else if facing_raking_score >= 0.36 && frontlit_flatness < 0.45 {
            "Sculpted 3/4 Light"
        } else if frontlit_flatness >= 0.45 {
            "Flat Front-Lit"
        } else if sun_horiz_dot_cam < -0.35 {
            "Backlit Rim"
        } else {
            "Warm Side-Front Light"
        };

        SubjectFaceLight {
            facing_raking_score,
            frontlit_flatness,
            lit_face_fraction,
            mean_face_slope_deg,
            light_angle_label,
        }
    }

    /// Scans the loaded 3D DEM heightmap around `(target_lat, target_lon)` on a 24-azimuth × 7-radius
    /// polar grid (`< 4 ms`) to discover safe, non-cliff (`slope <= 26°`), unobstructed 3D terrain
    /// vantages with local prominence — enabling global "Where to Stand" even with zero OSM trails.
    pub fn scan_terrain_vantages(
        &self,
        target_lat: f64,
        target_lon: f64,
        max_candidates: usize,
    ) -> Vec<TerrainVantageCandidate> {
        let m_per_lon = meters_per_deg_lon(self.origin_lat).max(100.0);
        let te = (target_lon - self.origin_lon) * m_per_lon;
        let tn = (target_lat - self.origin_lat) * METERS_PER_DEG_LAT;
        let half = self.span_m * 0.44;
        let max_r = (self.span_m * 0.42).min(9_500.0);
        let radii_m: [f64; 7] = [
            550.0,
            1_050.0,
            1_800.0,
            2_900.0,
            4_300.0,
            6_200.0,
            8_400.0,
        ];

        let mut raw: Vec<TerrainVantageCandidate> = Vec::with_capacity(96);
        for &r_m in &radii_m {
            if r_m > max_r {
                continue;
            }
            for sector in 0..24usize {
                let brg_deg = sector as f64 * 15.0;
                let brg_rad = brg_deg.to_radians();
                let ve = te + brg_rad.sin() * r_m;
                let vn = tn + brg_rad.cos() * r_m;
                if ve.abs() > half || vn.abs() > half {
                    continue;
                }
                let elev_m = self.sample_elev_m(ve, vn);
                // Skip open ocean / sea-level water
                if elev_m <= 2.5 {
                    continue;
                }
                let (_, slope_deg) = self.sample_normal_and_slope(ve, vn);
                // Reject dangerous steep cliffs & near-vertical walls
                if slope_deg > 26.0 {
                    continue;
                }
                let v_lat = self.origin_lat + vn / METERS_PER_DEG_LAT;
                let v_lon = self.origin_lon + ve / m_per_lon;
                let vis = self.subject_visibility_score(v_lat, v_lon, target_lat, target_lon);
                if vis < 0.40 {
                    continue;
                }

                // Local 4-point prominence (ridge/shoulder vs basin/gully)
                let ring_r = 220.0;
                let avg_ring = 0.25
                    * (self.sample_elev_m(ve + ring_r, vn)
                        + self.sample_elev_m(ve - ring_r, vn)
                        + self.sample_elev_m(ve, vn + ring_r)
                        + self.sample_elev_m(ve, vn - ring_r));
                let prominence_m = elev_m - avg_ring;

                let compass = match (((brg_deg + 22.5) / 45.0).floor() as usize) % 8 {
                    0 => "N",
                    1 => "NE",
                    2 => "E",
                    3 => "SE",
                    4 => "S",
                    5 => "SW",
                    6 => "W",
                    _ => "NW",
                };
                let geom_noun = if prominence_m >= 18.0 {
                    "Ridge Overlook"
                } else if prominence_m >= 4.0 {
                    "Shoulder Bench"
                } else if prominence_m <= -15.0 {
                    "Valley Floor"
                } else {
                    "Open Slope"
                };
                let dist_mi = r_m / 1609.344;
                raw.push(TerrainVantageCandidate {
                    label: format!("{} {} ({:.1} mi)", compass, geom_noun, dist_mi),
                    lat: v_lat,
                    lon: v_lon,
                    elev_m,
                    slope_deg,
                    prominence_m,
                    visibility_fraction: vis,
                    dist_to_subject_mi: dist_mi,
                    bearing_from_subject_deg: brg_deg as f32,
                });
            }
        }

        // Keep highest-visibility, prominent, walkable candidates with angular diversity
        raw.sort_by(|a, b| {
            let sa = a.visibility_fraction * 40.0 + a.prominence_m.clamp(-20.0, 60.0) * 0.25
                - a.slope_deg * 0.35;
            let sb = b.visibility_fraction * 40.0 + b.prominence_m.clamp(-20.0, 60.0) * 0.25
                - b.slope_deg * 0.35;
            sb.total_cmp(&sa)
        });
        raw.truncate(max_candidates.max(1));
        raw
    }

    /// Computes hyper-local **True First Light** & **True Light Cutoff** for `(lat, lon)` on `date_str`
    /// by raycasting the 3D terrain DEM against the exact solar path (6-min coarse + 1-min fine, `< 0.8 ms`).
    pub fn compute_light_cutoff(
        &self,
        lat: f64,
        lon: f64,
        date_str: &str,
        utc_offset_secs: Option<i32>,
        current_local_hour: f32,
    ) -> TerrainLightCutoff {
        let naive = NaiveDate::parse_from_str(date_str, "%Y-%m-%d")
            .unwrap_or_else(|_| Utc::now().date_naive());
        let offset_s = utc_offset_secs.unwrap_or_else(|| ((lon / 15.0).round() as i32) * 3600);
        let base_utc = Utc.from_utc_datetime(&naive.and_hms_opt(0, 0, 0).unwrap());

        let sun_at_min = |mins: i32| -> (f32, f32) {
            let dt = base_utc + chrono::Duration::seconds(mins as i64 * 60 - offset_s as i64);
            let sp = solar_position(lat, lon, dt);
            (sp.azimuth_deg as f32, sp.apparent_elevation_deg as f32)
        };

        // 1. Morning scan (03:30 .. 12:30): Official flat-horizon sunrise + True terrain first light
        let mut official_sr_min: Option<i32> = None;
        let mut true_sr_min: Option<i32> = None;
        let mut sr_ridge_az: Option<f32> = None;
        let mut sr_ridge_dist_mi: Option<f32> = None;

        let mut prev_el = sun_at_min(210).1;
        let mut prev_lit = false;
        let mut m = 216;
        while m <= 750 {
            let (az, el) = sun_at_min(m);
            if official_sr_min.is_none() && prev_el <= 0.0 && el > 0.0 {
                // Fine 1-minute scan in [m-6 .. m]
                for fm in (m - 6)..=m {
                    if sun_at_min(fm).1 > 0.0 {
                        official_sr_min = Some(fm);
                        break;
                    }
                }
            }
            let lit = self.is_point_sunlit(lat, lon, az, el);
            if true_sr_min.is_none() && !prev_lit && lit {
                for fm in (m - 6)..=m {
                    let (faz, fel) = sun_at_min(fm);
                    if self.is_point_sunlit(lat, lon, faz, fel) {
                        true_sr_min = Some(fm);
                        let (blk_az, blk_el) = sun_at_min((fm - 2).max(210));
                        if blk_el > 0.15 {
                            if let Some(dm) = self.shadow_ridge_hit_m(lat, lon, blk_az, blk_el) {
                                if dm > 10.0 {
                                    sr_ridge_az = Some(blk_az);
                                    sr_ridge_dist_mi = Some(dm / 1609.344);
                                }
                            }
                        }
                        break;
                    }
                }
            }
            prev_el = el;
            prev_lit = lit;
            m += 6;
        }

        // 2. Afternoon/evening scan (12:30 .. 22:30): True terrain cutoff + Official flat-horizon sunset
        let mut official_ss_min: Option<i32> = None;
        let mut true_ss_min: Option<i32> = None;
        let mut ss_ridge_az: Option<f32> = None;
        let mut ss_ridge_dist_mi: Option<f32> = None;

        let (az0, el0) = sun_at_min(750);
        let mut prev_el_pm = el0;
        let mut prev_lit_pm = self.is_point_sunlit(lat, lon, az0, el0);
        let mut pm = 756;
        while pm <= 1350 {
            let (az, el) = sun_at_min(pm);
            let lit = self.is_point_sunlit(lat, lon, az, el);
            if prev_lit_pm && !lit {
                // Keep the *last* true->false transition before sunset (handles brief narrow rock spires)
                for fm in (pm - 6)..=pm {
                    let (faz, fel) = sun_at_min(fm);
                    if !self.is_point_sunlit(lat, lon, faz, fel) {
                        true_ss_min = Some(fm);
                        let (blk_az, blk_el) = sun_at_min(fm + 2);
                        if blk_el > 0.15 {
                            if let Some(dm) = self.shadow_ridge_hit_m(lat, lon, blk_az, blk_el) {
                                if dm > 10.0 {
                                    ss_ridge_az = Some(blk_az);
                                    ss_ridge_dist_mi = Some(dm / 1609.344);
                                }
                            }
                        } else {
                            ss_ridge_az = None;
                            ss_ridge_dist_mi = None;
                        }
                        break;
                    }
                }
            }
            if official_ss_min.is_none() && prev_el_pm >= 0.0 && el < 0.0 {
                for fm in (pm - 6)..=pm {
                    if sun_at_min(fm).1 < 0.0 {
                        official_ss_min = Some(fm);
                        break;
                    }
                }
            }
            prev_el_pm = el;
            prev_lit_pm = lit;
            pm += 6;
        }

        let sunrise_delay_min = match (official_sr_min, true_sr_min) {
            (Some(off), Some(tr)) => (tr - off).max(0),
            _ => 0,
        };
        let sunset_early_min = match (official_ss_min, true_ss_min) {
            (Some(off), Some(tr)) => (off - tr).max(0),
            _ => 0,
        };

        let cur_min = (current_local_hour.rem_euclid(24.0) * 60.0).round() as i32;
        let (c_az, c_el) = sun_at_min(cur_min);
        let sunlit_now = self.is_point_sunlit(lat, lon, c_az, c_el);

        TerrainLightCutoff {
            official_sunrise_h: official_sr_min.map(|v| v as f32 / 60.0),
            official_sunset_h: official_ss_min.map(|v| v as f32 / 60.0),
            true_first_light_h: true_sr_min.map(|v| v as f32 / 60.0),
            true_cutoff_h: true_ss_min.map(|v| v as f32 / 60.0),
            sunrise_delay_min,
            sunset_early_min,
            sunrise_ridge_az_deg: sr_ridge_az,
            sunrise_ridge_dist_mi: sr_ridge_dist_mi,
            sunset_ridge_az_deg: ss_ridge_az,
            sunset_ridge_dist_mi: ss_ridge_dist_mi,
            sunlit_now,
        }
    }

    /// Computes a per-minute 3D **"Light Script"** for the camera-facing flank of `(target_lat, target_lon)`
    /// as seen from `(vantage_lat, vantage_lon)` on `date_str`.
    ///
    /// Combines 3D DEM shadow raycasting, grazing surface-normal raking light (`evaluate_subject_face_lighting`),
    /// astronomical dawn/dusk blue hour, and post-cutoff cirrus alpenglow into clickable chronological beats
    /// (`< 3 ms` via 6-min coarse + 1-min edge refinement).
    pub fn compute_subject_light_script(
        &self,
        vantage_lat: f64,
        vantage_lon: f64,
        target_lat: f64,
        target_lon: f64,
        date_str: &str,
        utc_offset_secs: Option<i32>,
        cirrus_alpenglow_likely: bool,
    ) -> SubjectLightScript {
        let naive = NaiveDate::parse_from_str(date_str, "%Y-%m-%d")
            .unwrap_or_else(|_| Utc::now().date_naive());
        let offset_s = utc_offset_secs.unwrap_or_else(|| ((target_lon / 15.0).round() as i32) * 3600);
        let base_utc = Utc.from_utc_datetime(&naive.and_hms_opt(0, 0, 0).unwrap());

        let sun_at_min = |mins: i32| -> (f32, f32) {
            let dt = base_utc + chrono::Duration::seconds(mins as i64 * 60 - offset_s as i64);
            let sp = solar_position(target_lat, target_lon, dt);
            (sp.azimuth_deg as f32, sp.apparent_elevation_deg as f32)
        };

        let eval_min = |mins: i32| -> (f32, f32, SubjectFaceLight) {
            let (az, el) = sun_at_min(mins);
            if el <= -0.35 {
                let dark = SubjectFaceLight {
                    facing_raking_score: 0.0,
                    frontlit_flatness: 0.0,
                    lit_face_fraction: 0.0,
                    mean_face_slope_deg: 0.0,
                    light_angle_label: "Below Horizon",
                };
                return (az, el, dark);
            }
            let fl = self.evaluate_subject_face_lighting(
                vantage_lat,
                vantage_lon,
                target_lat,
                target_lon,
                az,
                el,
            );
            (az, el, fl)
        };

        let mut dawn_blue_min: Option<i32> = None;
        let mut dusk_blue_min: Option<i32> = None;
        let mut official_sr_min: Option<i32> = None;
        let mut official_ss_min: Option<i32> = None;
        let mut first_light_min: Option<i32> = None;
        let mut last_light_min: Option<i32> = None;
        let mut east_ridge_el_deg = 0.0_f32;
        let mut west_ridge_el_deg = 0.0_f32;

        // Track morning (before solar noon) and afternoon (after solar noon) raking light peaks
        let mut solar_noon_min = 720_i32;
        let mut max_sun_el = -90.0_f32;
        for m in (600..=900).step_by(6) {
            let (_, el) = sun_at_min(m);
            if el > max_sun_el {
                max_sun_el = el;
                solar_noon_min = m;
            }
        }

        let mut am_best: Option<(i32, f32, SubjectFaceLight)> = None;
        let mut pm_best: Option<(i32, f32, SubjectFaceLight)> = None;

        let mut prev_el = sun_at_min(180).1;
        let mut prev_lit = false;
        let mut m = 186;
        while m <= 1410 {
            let (_az, el, fl) = eval_min(m);
            let lit = fl.lit_face_fraction >= 0.22;

            // Civil dawn blue hour (~ -4.0 deg rising)
            if dawn_blue_min.is_none() && prev_el <= -4.0 && el > -4.0 {
                dawn_blue_min = Some(m - 3);
            }
            // Official geometric sunrise
            if official_sr_min.is_none() && prev_el <= 0.0 && el > 0.0 {
                for fm in (m - 6)..=m {
                    if sun_at_min(fm).1 > 0.0 {
                        official_sr_min = Some(fm);
                        break;
                    }
                }
            }
            // Official geometric sunset
            if m > solar_noon_min && official_ss_min.is_none() && prev_el >= 0.0 && el < 0.0 {
                for fm in (m - 6)..=m {
                    if sun_at_min(fm).1 < 0.0 {
                        official_ss_min = Some((fm - 1).max(m - 6));
                        break;
                    }
                }
            }
            // Civil dusk blue hour (~ -4.2 deg setting)
            if m > solar_noon_min && dusk_blue_min.is_none() && prev_el >= -4.2 && el < -4.2 {
                dusk_blue_min = Some(m - 3);
            }

            // First direct sunlight hitting the subject's camera-facing 3D flank (1-min refine)
            if first_light_min.is_none() && !prev_lit && lit {
                for fm in (m - 6)..=m {
                    let (_, fel, ffl) = eval_min(fm);
                    if ffl.lit_face_fraction >= 0.22 {
                        first_light_min = Some(fm);
                        east_ridge_el_deg = fel.max(0.0);
                        break;
                    }
                }
            }

            // Last direct sunlight leaving the subject's camera-facing 3D flank (1-min refine)
            if m > solar_noon_min && prev_lit && !lit {
                for fm in (m - 6)..=m {
                    let (_, fel, ffl) = eval_min(fm);
                    if ffl.lit_face_fraction < 0.22 {
                        last_light_min = Some((fm - 1).max(m - 6));
                        west_ridge_el_deg = fel.max(0.0);
                        break;
                    }
                }
            }

            // Track best low-angle raking windows (< 38 deg solar elevation)
            if lit && el > 0.2 && el <= 38.0 {
                let score = fl.facing_raking_score * 0.72 + fl.lit_face_fraction * 0.28
                    - fl.frontlit_flatness * 0.18;
                if m < solar_noon_min {
                    if am_best.as_ref().is_none_or(|b| score > b.1) {
                        am_best = Some((m, score, fl.clone()));
                    }
                } else if pm_best.as_ref().is_none_or(|b| score > b.1) {
                    pm_best = Some((m, score, fl.clone()));
                }
            }

            prev_el = el;
            prev_lit = lit;
            m += 6;
        }

        // Refine AM and PM raking peaks to 2-minute precision within ±6 min
        if let Some((best_m, mut best_s, mut best_fl)) = am_best {
            let mut best_min = best_m;
            for fm in (best_m - 6).max(180)..=(best_m + 6).min(solar_noon_min) {
                let (_, el, fl) = eval_min(fm);
                if fl.lit_face_fraction >= 0.22 && el > 0.2 && el <= 38.0 {
                    let s = fl.facing_raking_score * 0.72 + fl.lit_face_fraction * 0.28
                        - fl.frontlit_flatness * 0.18;
                    if s > best_s {
                        best_s = s;
                        best_min = fm;
                        best_fl = fl;
                    }
                }
            }
            am_best = Some((best_min, best_s, best_fl));
        }
        if let Some((best_m, mut best_s, mut best_fl)) = pm_best {
            let mut best_min = best_m;
            for fm in (best_m - 6).max(solar_noon_min)..=(best_m + 6).min(1410) {
                let (_, el, fl) = eval_min(fm);
                if fl.lit_face_fraction >= 0.22 && el > 0.2 && el <= 38.0 {
                    let s = fl.facing_raking_score * 0.72 + fl.lit_face_fraction * 0.28
                        - fl.frontlit_flatness * 0.18;
                    if s > best_s {
                        best_s = s;
                        best_min = fm;
                        best_fl = fl;
                    }
                }
            }
            pm_best = Some((best_min, best_s, best_fl));
        }

        let post_cutoff_alpenglow_min = if cirrus_alpenglow_likely || west_ridge_el_deg >= 1.5 {
            official_ss_min.map(|ss| (ss + 14).min(1435))
        } else {
            None
        };

        let mut moments: Vec<LightScriptMoment> = Vec::with_capacity(7);
        if let Some(bm) = dawn_blue_min {
            let (_, el) = sun_at_min(bm);
            moments.push(LightScriptMoment {
                label: "Blue Hr Dawn".to_string(),
                local_hour: bm as f32 / 60.0,
                solar_el_deg: el,
                raking_pct: 0,
                lit_face_pct: 0,
                detail: "Cool cobalt twilight — ideal for balanced reflections & silhouettes"
                    .to_string(),
                rgb: [99, 102, 241],
            });
        }
        if let Some(flm) = first_light_min {
            let (_, el, fl) = eval_min(flm);
            let delay_m = official_sr_min.map(|sr| (flm - sr).max(0)).unwrap_or(0);
            let detail = if delay_m >= 3 {
                format!(
                    "Clears {:.1}° E ridge (+{}m after flat sunrise) · {}",
                    east_ridge_el_deg, delay_m, fl.light_angle_label
                )
            } else {
                format!("First direct light strikes subject face ({})", fl.light_angle_label)
            };
            moments.push(LightScriptMoment {
                label: "First Light".to_string(),
                local_hour: flm as f32 / 60.0,
                solar_el_deg: el,
                raking_pct: (fl.facing_raking_score * 100.0).round().clamp(0.0, 100.0) as u8,
                lit_face_pct: (fl.lit_face_fraction * 100.0).round().clamp(0.0, 100.0) as u8,
                detail,
                rgb: [251, 191, 36],
            });
        }
        if let Some((am_m, _, ref fl)) = am_best {
            let (_, el) = sun_at_min(am_m);
            let rpct = (fl.facing_raking_score * 100.0).round().clamp(0.0, 100.0) as u8;
            if rpct >= 28 {
                moments.push(LightScriptMoment {
                    label: "AM Rake Peak".to_string(),
                    local_hour: am_m as f32 / 60.0,
                    solar_el_deg: el,
                    raking_pct: rpct,
                    lit_face_pct: (fl.lit_face_fraction * 100.0).round().clamp(0.0, 100.0) as u8,
                    detail: format!(
                        "{} at {:.1}° sun el — {}% 3D relief texture across face",
                        fl.light_angle_label, el, rpct
                    ),
                    rgb: [245, 158, 11],
                });
            }
        }
        if let Some((pm_m, _, ref fl)) = pm_best {
            let (_, el) = sun_at_min(pm_m);
            let rpct = (fl.facing_raking_score * 100.0).round().clamp(0.0, 100.0) as u8;
            if rpct >= 28 {
                moments.push(LightScriptMoment {
                    label: "PM Rake Peak".to_string(),
                    local_hour: pm_m as f32 / 60.0,
                    solar_el_deg: el,
                    raking_pct: rpct,
                    lit_face_pct: (fl.lit_face_fraction * 100.0).round().clamp(0.0, 100.0) as u8,
                    detail: format!(
                        "{} at {:.1}° sun el — {}% 3D relief texture across face",
                        fl.light_angle_label, el, rpct
                    ),
                    rgb: [249, 115, 22],
                });
            }
        }
        if let Some(llm) = last_light_min {
            let (_, el, fl) = eval_min(llm);
            let early_m = official_ss_min.map(|ss| (ss - llm).max(0)).unwrap_or(0);
            let detail = if early_m >= 3 {
                format!(
                    "Western ridge ({:.1}°) cuts direct sun {}m before official sunset",
                    west_ridge_el_deg, early_m
                )
            } else {
                "Last warm grazing rays leave the upper subject face".to_string()
            };
            moments.push(LightScriptMoment {
                label: "Ridge Cutoff".to_string(),
                local_hour: llm as f32 / 60.0,
                solar_el_deg: el,
                raking_pct: (fl.facing_raking_score * 100.0).round().clamp(0.0, 100.0) as u8,
                lit_face_pct: (fl.lit_face_fraction * 100.0).round().clamp(0.0, 100.0) as u8,
                detail,
                rgb: [244, 63, 94],
            });
        }
        if let Some(am) = post_cutoff_alpenglow_min {
            let (_, el) = sun_at_min(am);
            moments.push(LightScriptMoment {
                label: "Alpenglow".to_string(),
                local_hour: am as f32 / 60.0,
                solar_el_deg: el,
                raking_pct: 0,
                lit_face_pct: 0,
                detail: if cirrus_alpenglow_likely {
                    "Overhead cirrus lights up magenta-crimson ~14m after sunset — stay on tripod!"
                        .to_string()
                } else {
                    "Belt of Venus & indirect high-sky alpenglow after local ridge shadow"
                        .to_string()
                },
                rgb: [236, 72, 153],
            });
        }
        if let Some(dm) = dusk_blue_min {
            let (_, el) = sun_at_min(dm);
            moments.push(LightScriptMoment {
                label: "Blue Hr Dusk".to_string(),
                local_hour: dm as f32 / 60.0,
                solar_el_deg: el,
                raking_pct: 0,
                lit_face_pct: 0,
                detail: "Deep twilight shadow balance — pack headlamp for return".to_string(),
                rgb: [129, 140, 248],
            });
        }

        moments.sort_by(|a, b| a.local_hour.total_cmp(&b.local_hour));

        let fmt_hm = |h: f32| -> String {
            let total_m = (h.rem_euclid(24.0) * 60.0).round() as u32;
            let hh = (total_m / 60) % 24;
            let mm = total_m % 60;
            let suffix = if hh >= 12 { "PM" } else { "AM" };
            let h12 = match hh % 12 {
                0 => 12,
                v => v,
            };
            format!("{h12}:{mm:02} {suffix}")
        };

        let first_light_h = first_light_min.map(|v| v as f32 / 60.0);
        let last_direct_light_h = last_light_min.map(|v| v as f32 / 60.0);
        let morning_raking_peak_h = am_best.as_ref().map(|v| v.0 as f32 / 60.0);
        let morning_raking_pct = am_best
            .as_ref()
            .map(|v| (v.2.facing_raking_score * 100.0).round().clamp(0.0, 100.0) as u8)
            .unwrap_or(0);
        let afternoon_raking_peak_h = pm_best.as_ref().map(|v| v.0 as f32 / 60.0);
        let afternoon_raking_pct = pm_best
            .as_ref()
            .map(|v| (v.2.facing_raking_score * 100.0).round().clamp(0.0, 100.0) as u8)
            .unwrap_or(0);
        let post_cutoff_alpenglow_h = post_cutoff_alpenglow_min.map(|v| v as f32 / 60.0);

        let summary = match (first_light_h, last_direct_light_h) {
            (Some(fl), Some(ll)) => format!(
                "Face lit {} -> {} · Best 3D rake: AM {}% / PM {}%",
                fmt_hm(fl),
                fmt_hm(ll),
                morning_raking_pct,
                afternoon_raking_pct
            ),
            (Some(fl), None) => format!("First direct light hits face at {}", fmt_hm(fl)),
            (None, Some(ll)) => format!("Last direct light leaves face at {}", fmt_hm(ll)),
            (None, None) => "Subject face stays in indirect/ambient light today".to_string(),
        };

        SubjectLightScript {
            date_str: date_str.to_string(),
            first_light_h,
            morning_raking_peak_h,
            morning_raking_pct,
            afternoon_raking_peak_h,
            afternoon_raking_pct,
            last_direct_light_h,
            post_cutoff_alpenglow_h,
            east_ridge_el_deg,
            west_ridge_el_deg,
            summary,
            moments,
        }
    }
}

/// One chronological 3D lighting beat for the active subject face & vantage.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LightScriptMoment {
    pub label: String,
    pub local_hour: f32,
    pub solar_el_deg: f32,
    pub raking_pct: u8,
    pub lit_face_pct: u8,
    pub detail: String,
    pub rgb: [u8; 3],
}

/// Minute-accurate 3D terrain-coupled light schedule for a specific `(vantage -> subject)` pair.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubjectLightScript {
    pub date_str: String,
    pub first_light_h: Option<f32>,
    pub morning_raking_peak_h: Option<f32>,
    pub morning_raking_pct: u8,
    pub afternoon_raking_peak_h: Option<f32>,
    pub afternoon_raking_pct: u8,
    pub last_direct_light_h: Option<f32>,
    pub post_cutoff_alpenglow_h: Option<f32>,
    pub east_ridge_el_deg: f32,
    pub west_ridge_el_deg: f32,
    pub summary: String,
    pub moments: Vec<LightScriptMoment>,
}

/// Hyper-local 3D terrain obstruction sunrise/sunset timing for any point on the loaded DEM.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TerrainLightCutoff {
    /// Flat-horizon official sunrise in local clock hours `[0..24)`
    pub official_sunrise_h: Option<f32>,
    /// Flat-horizon official sunset in local clock hours `[0..24)`
    pub official_sunset_h: Option<f32>,
    /// True 3D terrain first direct sunlight in local clock hours `[0..24)`
    pub true_first_light_h: Option<f32>,
    /// True 3D terrain last direct sunlight cutoff in local clock hours `[0..24)`
    pub true_cutoff_h: Option<f32>,
    /// Minutes after official sunrise until direct sun clears the eastern terrain
    pub sunrise_delay_min: i32,
    /// Minutes before official sunset when direct sun dips behind the western terrain
    pub sunset_early_min: i32,
    pub sunrise_ridge_az_deg: Option<f32>,
    pub sunrise_ridge_dist_mi: Option<f32>,
    pub sunset_ridge_az_deg: Option<f32>,
    pub sunset_ridge_dist_mi: Option<f32>,
    pub sunlit_now: bool,
}

/// Per-vertex colored & variable-width trail polyline input for `build_colored_trail_ribbons`.
#[derive(Debug, Clone)]
pub struct ColoredTrailInput {
    /// `([lon, lat], rgba, half_width_m)`
    pub points: Vec<([f64; 2], [f32; 4], f32)>,
}

/// Instant heightmap 3D Line-of-Sight profile result.
#[derive(Debug, Clone)]
pub struct FastLosProfile {
    pub is_visible: bool,
    pub visibility_fraction: f32,
    pub distance_miles: f64,
    pub bearing_deg: f64,
    pub max_obstruction_ft: f64,
    pub obstruction_dist_miles: Option<f64>,
    /// `(distance_mi, terrain_elev_ft, sightline_ray_ft)`
    pub profile_64: Vec<(f32, f32, f32)>,
}

fn emit_colored_ribbon_run(pts: &[(Vec3, [f32; 4], f32)], verts: &mut Vec<TrailVertex>) {
    if pts.len() < 2 {
        return;
    }
    for seg in pts.windows(2) {
        let (a, col_a, wa) = seg[0];
        let (b, col_b, wb) = seg[1];
        let d = b - a;
        let horiz = Vec3::new(d.x, 0.0, d.z);
        if horiz.length_squared() < 1.0 {
            continue;
        }
        let dir_side = Vec3::Y.cross(horiz).normalize();
        let sa = dir_side * wa;
        let sb = dir_side * wb;
        let a0 = a - sa;
        let a1 = a + sa;
        let b0 = b - sb;
        let b1 = b + sb;
        verts.extend_from_slice(&[
            TrailVertex { pos: a0.to_array(), color: col_a },
            TrailVertex { pos: b0.to_array(), color: col_b },
            TrailVertex { pos: b1.to_array(), color: col_b },
            TrailVertex { pos: a0.to_array(), color: col_a },
            TrailVertex { pos: b1.to_array(), color: col_b },
            TrailVertex { pos: a1.to_array(), color: col_a },
        ]);
    }
}

fn emit_ribbon_run(pts: &[Vec3], color: [f32; 4], half_width_m: f32, verts: &mut Vec<TrailVertex>) {
    if pts.len() < 2 {
        return;
    }
    for seg in pts.windows(2) {
        let a = seg[0];
        let b = seg[1];
        let d = b - a;
        let horiz = Vec3::new(d.x, 0.0, d.z);
        if horiz.length_squared() < 1.0 {
            continue;
        }
        let side = Vec3::Y.cross(horiz).normalize() * half_width_m;
        let a0 = a - side;
        let a1 = a + side;
        let b0 = b - side;
        let b1 = b + side;
        verts.extend_from_slice(&[
            TrailVertex { pos: a0.to_array(), color },
            TrailVertex { pos: b0.to_array(), color },
            TrailVertex { pos: b1.to_array(), color },
            TrailVertex { pos: a0.to_array(), color },
            TrailVertex { pos: b1.to_array(), color },
            TrailVertex { pos: a1.to_array(), color },
        ]);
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

pub fn default_3dep_cache_dir() -> PathBuf {
    let repo_cache = PathBuf::from("data/3dep_cache");
    if repo_cache.exists() {
        return repo_cache;
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home)
            .join(".cache")
            .join("photoplanner")
            .join("3dep");
    }
    repo_cache
}

/// Builds a `HybridTerrain` backed by local + AWS Skadi SRTM tiles AND real USGS 3DEP 1m LiDAR
/// (`2000m x 2000m` core over the target landmark in CONUS, auto-cached to disk!).
pub fn open_terrain_for_location(lat: f64, lon: f64, span_m: f64, srtm_dir: &Path) -> HybridTerrain {
    let mut srtm = SrtmCache::with_aws_skadi_cache(vec![srtm_dir.to_path_buf()], srtm_dir.to_path_buf());
    let deg_pad = (span_m / METERS_PER_DEG_LAT) * 0.75 + 0.25;
    srtm.preload_bbox(lat - deg_pad, lon - deg_pad * 1.4, lat + deg_pad, lon + deg_pad * 1.4);

    // Fetch real 1m USGS 3DEP LiDAR over the central 2 km x 2 km massif for US landmarks!
    let near_1m = if (24.0..=50.0).contains(&lat) && (-126.0..=-66.0).contains(&lon) {
        let dep_dir = default_3dep_cache_dir();
        Some(MaxMipmapGrid1m::fetch_or_load_3dep_1m(
            &dep_dir,
            &srtm,
            lat,
            lon,
            2000,
            2000,
        ))
    } else {
        None
    };

    HybridTerrain::new(near_1m, srtm)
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

/// Builds a seamless `1024×1024` terrain heightmap, LiDAR-grade normal/cavity-AO map, nested
/// satellite imagery, and GPU-instanced 3D conifers directly from the **XYZ Tile Pyramid**
/// (`AWS Terrarium 10m` + `USGS NAIP / ESRI` — or custom Cloudflare R2 URL!).
///
/// Optionally blends a 1 m USGS 3DEP LiDAR core over the central massif when zoomed in (`span_m <= 36 km`).
pub fn build_streamed_terrain_scene_data(
    origin_lat: f64,
    origin_lon: f64,
    span_m: f64,
    tile_cache: &TilePyramidCache,
    fallback_terrain: Option<&HybridTerrain>,
) -> TerrainSceneData {
    let res = HEIGHTMAP_RES as usize;
    let elev_zoom = choose_elevation_zoom(span_m);
    let (near_zoom, wide_zoom) = choose_imagery_zooms(span_m);
    let near_span = (span_m * 0.16).clamp(NEAR_IMAGERY_SPAN_M, 14_000.0);

    let ((mut heights_m, elev_ok), ((near_rgba, near_ok), (wide_rgba, wide_ok))) = rayon::join(
        || tile_cache.sample_heightmap_grid(origin_lat, origin_lon, span_m, res, elev_zoom),
        || {
            rayon::join(
                || tile_cache.stitch_imagery_atlas(origin_lat, origin_lon, near_span, ATLAS_RES, near_zoom),
                || tile_cache.stitch_imagery_atlas(origin_lat, origin_lon, span_m, ATLAS_RES, wide_zoom),
            )
        },
    );

    // If completely offline and tile pyramid has no cached tiles for this patch, fall back to HybridTerrain
    if !elev_ok {
        if let Some(terr) = fallback_terrain {
            let half = span_m * 0.5;
            let m_per_lon = meters_per_deg_lon(origin_lat).max(100.0);
            heights_m.par_chunks_mut(res).enumerate().for_each(|(row, row_slice)| {
                let v = (row as f64 + 0.5) / res as f64;
                let north_m = -half + v * span_m;
                let lat = origin_lat + north_m / METERS_PER_DEG_LAT;
                for (col, cell) in row_slice.iter_mut().enumerate().take(res) {
                    let u = (col as f64 + 0.5) / res as f64;
                    let east_m = -half + u * span_m;
                    let lon = origin_lon + east_m / m_per_lon;
                    let z = terr.elevation_m(lat, lon);
                    *cell = if z.is_finite() { z as f32 } else { 0.0 };
                }
            });
        }
    } else if span_m <= 36_000.0 {
        // Blend high-res 1 m 3DEP LiDAR core seamlessly over the central 2 km when available!
        if let Some(terr) = fallback_terrain {
            if terr.near_1m.is_some() {
                let half = span_m * 0.5;
                let m_per_lon = meters_per_deg_lon(origin_lat).max(100.0);
                heights_m.par_chunks_mut(res).enumerate().for_each(|(row, row_slice)| {
                    let north_m = -half + ((row as f64 + 0.5) / res as f64) * span_m;
                    if north_m.abs() > 1100.0 {
                        return;
                    }
                    let lat = origin_lat + north_m / METERS_PER_DEG_LAT;
                    for (col, cell) in row_slice.iter_mut().enumerate().take(res) {
                        let east_m = -half + ((col as f64 + 0.5) / res as f64) * span_m;
                        if east_m.abs() > 1100.0 {
                            continue;
                        }
                        let lon = origin_lon + east_m / m_per_lon;
                        let z = terr.elevation_m(lat, lon) as f32;
                        if z.is_finite() && (z - *cell).abs() < 250.0 {
                            let edge = ((east_m.abs().max(north_m.abs()) - 850.0) / 250.0).clamp(0.0, 1.0) as f32;
                            *cell = z * (1.0 - edge) + *cell * edge;
                        }
                    }
                });
            }
        }
    }

    let imagery = NestedImageryAtlases {
        near_rgba,
        near_res: ATLAS_RES,
        near_span_m: near_span,
        wide_rgba,
        wide_res: ATLAS_RES,
        wide_span_m: span_m,
        has_live_imagery: near_ok || wide_ok,
    };

    finalize_terrain_scene_data(origin_lat, origin_lon, span_m, heights_m, imagery)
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
                for (col, cell) in row_slice.iter_mut().enumerate().take(res) {
                    let u = (col as f64 + 0.5) / res as f64;
                    let east_m = -half + u * span_m;
                    let lon = origin_lon + east_m / m_per_lon;
                    let z = terrain.elevation_m(lat, lon);
                    *cell = if z.is_finite() { z as f32 } else { 0.0 };
                }
            });
            heights
        },
        || fetch_nested_imagery(origin_lat, origin_lon, span_m, imagery_cache_dir),
    );

    finalize_terrain_scene_data(origin_lat, origin_lon, span_m, heights_m, imagery)
}

fn finalize_terrain_scene_data(
    origin_lat: f64,
    origin_lon: f64,
    span_m: f64,
    heights_m: Vec<f32>,
    imagery: NestedImageryAtlases,
) -> TerrainSceneData {
    let res = HEIGHTMAP_RES as usize;
    let half = span_m * 0.5;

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_terrain_light_cutoff_detects_west_ridge_early_sunset() {
        let res = 128u32;
        let span_m = 20_000.0_f64;
        let mut heights = vec![1200.0_f32; (res * res) as usize];
        // Build a steep 2,400 m western ridge wall ~2.5 km west of the valley floor center!
        for r in 0..res as usize {
            for c in 0..res as usize {
                let east_m = ((c as f64 / (res - 1) as f64) - 0.5) * span_m;
                if east_m < -1_800.0 && east_m > -4_200.0 {
                    heights[r * res as usize + c] = 2_450.0;
                }
            }
        }
        let scene = TerrainSceneData {
            origin_lat: 37.7456,
            origin_lon: -119.5383,
            span_m,
            height_res: res,
            heights_m: heights,
            detail_rgba: vec![0u8; (res * res * 4) as usize],
            min_elev_m: 1200.0,
            max_elev_m: 2450.0,
            center_elev_m: 1200.0,
            imagery: NestedImageryAtlases {
                near_rgba: vec![0u8; 4],
                wide_rgba: vec![0u8; 4],
                near_res: 1,
                wide_res: 1,
                near_span_m: 4000.0,
                wide_span_m: 20_000.0,
                has_live_imagery: false,
            },
            trees: Vec::new(),
        };

        let cutoff = scene.compute_light_cutoff(
            37.7456,
            -119.5383,
            "2026-06-21",
            Some(-7 * 3600),
            12.0,
        );
        assert!(cutoff.sunlit_now, "Valley center should be sunlit at noon");
        let off_ss = cutoff.official_sunset_h.expect("official sunset");
        let true_ss = cutoff.true_cutoff_h.expect("true terrain cutoff");
        assert!(
            true_ss < off_ss && cutoff.sunset_early_min >= 45,
            "Expected steep 1250m western ridge 2km away to cut off sunlight >=45 min early; got off={:.2}h, true={:.2}h, early={}m",
            off_ss,
            true_ss,
            cutoff.sunset_early_min
        );
        let r_az = cutoff.sunset_ridge_az_deg.expect("western ridge azimuth");
        assert!(
            (240.0..=320.0).contains(&r_az),
            "Expected blocking ridge in western sky, got az={:.1}°",
            r_az
        );
        assert!(
            cutoff.sunset_ridge_dist_mi.unwrap_or(0.0) > 0.5,
            "Expected realistic ridge distance in miles"
        );

        let ring = scene.compute_horizon_ring_360(37.7456, -119.5383);
        assert_eq!(ring.len(), 360);
        // Due west (270 deg) hits the 1,250 m wall ~2 km away -> >20 deg elevation angle!
        assert!(
            ring[270] > 20.0,
            "Expected steep western ridge in horizon ring, got {:.2}°",
            ring[270]
        );
        // Due east (90 deg) is flat valley floor -> near 0 deg
        assert!(
            ring[90] < 1.0,
            "Expected flat eastern horizon, got {:.2}°",
            ring[90]
        );

        // Smooth disk visibility monotonicity across ±0.267 deg solar radius
        let v_below = terrain_disk_visibility(10.0, 11.0);
        let v_edge = terrain_disk_visibility(11.0, 11.0);
        let v_above = terrain_disk_visibility(12.0, 11.0);
        assert!(v_below <= 1e-5, "Sun below ridge should be 0.0, got {v_below}");
        assert!(
            (v_edge - 0.5).abs() < 0.05,
            "Sun centered on ridge should be ~0.5, got {v_edge}"
        );
        assert!(
            (v_above - 1.0).abs() < 1e-5,
            "Sun above ridge should be 1.0, got {v_above}"
        );
    }

    #[test]
    fn test_subject_face_raking_light_and_terrain_vantage_scanner() {
        let res = 128u32;
        let span_m = 16_000.0_f64;
        let mut heights = vec![1400.0_f32; (res * res) as usize];
        // Build a prominent conical alpine peak at the center (elev 2,400 m, radius ~900 m)
        // plus a walkable scenic ridge bench 2.5 km south (elev 1,650 m).
        for r in 0..res as usize {
            for c in 0..res as usize {
                let east = ((c as f64 / (res - 1) as f64) - 0.5) * span_m;
                let north = (0.5 - (r as f64 / (res - 1) as f64)) * span_m;
                let d_peak = east.hypot(north);
                let mut h = 1400.0_f64;
                if d_peak < 1_100.0 {
                    h += 1_000.0 * (1.0 - d_peak / 1_100.0).powf(1.2);
                }
                let d_bench = east.hypot(north + 2_500.0);
                if d_bench < 900.0 {
                    h = h.max(1400.0 + 260.0 * (1.0 - d_bench / 900.0));
                }
                heights[r * res as usize + c] = h as f32;
            }
        }
        let scene = TerrainSceneData {
            origin_lat: 37.7456,
            origin_lon: -119.5383,
            span_m,
            height_res: res,
            heights_m: heights,
            detail_rgba: vec![0u8; (res * res * 4) as usize],
            min_elev_m: 1400.0,
            max_elev_m: 2400.0,
            center_elev_m: 2400.0,
            imagery: NestedImageryAtlases {
                near_rgba: vec![0u8; 4],
                wide_rgba: vec![0u8; 4],
                near_res: 1,
                wide_res: 1,
                near_span_m: 4000.0,
                wide_span_m: span_m,
                has_live_imagery: false,
            },
            trees: Vec::new(),
        };

        // Camera 2.5 km due south looking north at the peak under low western sunset (az=270, el=8) -> true 90-deg sidelight!
        let south_lat = 37.7456 - 2_500.0 / METERS_PER_DEG_LAT;
        let side_light = scene.evaluate_subject_face_lighting(
            south_lat,
            -119.5383,
            37.7456,
            -119.5383,
            270.0,
            8.0,
        );
        // Camera 2.5 km due west looking east with sun directly behind camera (az=270, el=38) -> flat front-lit!
        let m_per_lon = meters_per_deg_lon(37.7456);
        let west_lon = -119.5383 - 2_500.0 / m_per_lon;
        let flat_front = scene.evaluate_subject_face_lighting(
            37.7456,
            west_lon,
            37.7456,
            -119.5383,
            270.0,
            38.0,
        );
        assert!(
            side_light.lit_face_fraction > 0.5,
            "South vantage should see sunlit peak face: {side_light:?}"
        );
        assert!(
            side_light.facing_raking_score > flat_front.facing_raking_score + 0.10,
            "90-deg low sunset sidelight should outscore flat front-lit midday: side={side_light:?} flat={flat_front:?}"
        );

        let vantages = scene.scan_terrain_vantages(37.7456, -119.5383, 24);
        assert!(!vantages.is_empty(), "Scanner should discover walkable 3D vantages");
        assert!(
            vantages.iter().all(|v| v.slope_deg <= 26.0 && v.visibility_fraction >= 0.40),
            "All scanned vantages must respect cliff slope & LOS gates"
        );
    }

    #[test]
    fn test_subject_light_script_detects_ridge_delayed_first_light_and_early_cutoff() {
        let res = 128u32;
        let span_m = 20_000.0f64;
        let half = (span_m * 0.5) as f32;
        let mut h = vec![1200.0f32; (res * res) as usize];
        for r in 0..res as usize {
            let n = half - (r as f32 / (res - 1) as f32) * span_m as f32;
            for c in 0..res as usize {
                let e = -half + (c as f32 / (res - 1) as f32) * span_m as f32;
                let dist = (e * e + n * n).sqrt();
                // Central peak (500 m tall) flanked by a tall eastern wall and tall western wall
                let peak = 500.0 * (-((dist / 700.0).powi(2))).exp();
                let east_wall = if e > 2_800.0 && e < 4_800.0 { 1150.0 } else { 0.0 };
                let west_wall = if e < -2_800.0 && e > -4_800.0 { 1150.0 } else { 0.0 };
                h[r * res as usize + c] = 1200.0 + peak + east_wall + west_wall;
            }
        }
        let scene = TerrainSceneData {
            origin_lat: 37.7456,
            origin_lon: -119.5383,
            span_m,
            height_res: res,
            heights_m: h,
            detail_rgba: vec![0u8; (res * res * 4) as usize],
            min_elev_m: 1200.0,
            max_elev_m: 2350.0,
            center_elev_m: 1700.0,
            imagery: NestedImageryAtlases {
                near_rgba: vec![0u8; 4],
                wide_rgba: vec![0u8; 4],
                near_res: 1,
                wide_res: 1,
                near_span_m: 4000.0,
                wide_span_m: span_m,
                has_live_imagery: false,
            },
            trees: Vec::new(),
        };

        let south_lat = 37.7456 - 2_200.0 / METERS_PER_DEG_LAT;
        let script = scene.compute_subject_light_script(
            south_lat,
            -119.5383,
            37.7456,
            -119.5383,
            "2026-06-21",
            Some(-7 * 3600),
            true,
        );
        assert!(script.first_light_h.is_some(), "Should find first direct light");
        assert!(script.last_direct_light_h.is_some(), "Should find last direct light cutoff");
        assert!(
            script.east_ridge_el_deg >= 3.0 && script.west_ridge_el_deg >= 3.0,
            "Tall E/W walls should delay first light and cut off sunset early: E={:.1}° W={:.1}°",
            script.east_ridge_el_deg,
            script.west_ridge_el_deg
        );
        assert!(
            script.post_cutoff_alpenglow_h.is_some(),
            "Cirrus alpenglow moment should be present"
        );
        assert!(
            script.moments.windows(2).all(|w| w[0].local_hour <= w[1].local_hour),
            "Light script moments must be strictly chronological"
        );
    }
}
