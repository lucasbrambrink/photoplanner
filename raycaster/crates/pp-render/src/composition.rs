//! Open-Ended 3D Photographic Composition Light Cones (`20–400 mm` Nested Focal Frustums).
//!
//! Allows a photographer to pick ANY Tripod Origin `O` (e.g. click on a trail) and ANY Aim Point `T`
//! (e.g. 2-finger click / right-click anywhere in the landscape) and immediately visualize:
//! 1. **1 or 3 Nested 3D Light Cones** (default `20mm / 35mm / 70mm`, configurable continuously
//!    from `20 mm` to `400 mm` full-frame 35mm equivalent) that **STOP EXACTLY where each ray hits terrain**.
//! 2. **GPU Visible Ground Footprint Parameters** packed into `SceneUniforms` so `terrain.wgsl`
//!    and `landmarks.wgsl` paint the exact 2D camera slice projected onto visible 3D terrain
//!    (automatically masked behind foreground ridges via 3D GPU LOS raymarching!).

use crate::mesh::TrailVertex;
use crate::terrain_data::TerrainSceneData;
use glam::Vec3;

/// Full-frame 35mm sensor dimensions (`36 mm × 24 mm`, 3:2 aspect ratio).
pub const SENSOR_HALF_W_MM: f32 = 18.0;
pub const SENSOR_HALF_H_MM: f32 = 12.0;

pub type CompositionUniformPack = ([f32; 4], [f32; 4], [f32; 4], [f32; 4], [f32; 4]);

/// Standard photographic nested focal-length trio presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LensTrioPreset {
    Wide20_35_70,
    Mid35_70_135,
    Tele70_200_400,
}

impl LensTrioPreset {
    pub fn focals_mm(self) -> [f32; 3] {
        match self {
            Self::Wide20_35_70 => [20.0, 35.0, 70.0],
            Self::Mid35_70_135 => [35.0, 70.0, 135.0],
            Self::Tele70_200_400 => [70.0, 200.0, 400.0],
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Wide20_35_70 => "20 / 35 / 70",
            Self::Mid35_70_135 => "35 / 70 / 135",
            Self::Tele70_200_400 => "70 / 200 / 400",
        }
    }
}

/// Distinct visual color coding for the 3 nested focal-length cones (Outer Wide -> Mid -> Inner Tight).
pub const NESTED_CONE_COLORS_RGB: [[f32; 3]; 3] = [
    [0.22, 0.74, 0.97], // Outer / Wide (e.g. 20mm): Cyan
    [0.98, 0.75, 0.14], // Middle (e.g. 35mm): Warm Gold / Amber
    [0.98, 0.44, 0.52], // Inner / Tight (e.g. 70mm): Coral / Rose
];

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompositionCone {
    /// Photographer tripod eye world position `[east_m, elev_m + 1.65, -north_m]`
    pub origin_world: Vec3,
    /// Aimed target world position `[east_m, elev_m, -north_m]`
    pub target_world: Vec3,
    pub origin_lat: f64,
    pub origin_lon: f64,
    pub origin_elev_m: f32,
    pub target_lat: f64,
    pub target_lon: f64,
    pub target_elev_m: f32,
    /// Primary configured full-frame focal length (`20.0 ..= 400.0` mm)
    pub focal_mm: f32,
    /// Show 3 nested focal-length cones simultaneously (`true` by default: e.g. `20/35/70mm`)
    pub show_nested: bool,
    /// Strictly ascending 3 nested focal lengths `[wide, mid, tight]` in mm
    pub nested_focals_mm: [f32; 3],
    /// Index (`0`, `1`, or `2`) of `focal_mm` inside `nested_focals_mm`
    pub primary_idx: u8,
    /// Maximum cone projection reach in meters (automatically covers terrain through & past target)
    pub max_range_m: f32,
}

#[derive(Debug, Clone)]
pub struct CompositionTelemetry {
    pub distance_m: f32,
    pub bearing_deg: f32,
    pub pitch_deg: f32,
    pub hfov_deg: f32,
    pub vfov_deg: f32,
    pub frame_width_at_target_m: f32,
    pub frame_height_at_target_m: f32,
    pub sun_rel_angle_deg: f32,
    pub light_label: &'static str,
    pub visible_ground_pct: f32,
    pub target_los_clear: bool,
}

impl CompositionCone {
    #[allow(clippy::too_many_arguments)]
    pub fn from_points(
        origin_world: Vec3,
        target_world: Vec3,
        origin_lat: f64,
        origin_lon: f64,
        origin_elev_m: f32,
        target_lat: f64,
        target_lon: f64,
        target_elev_m: f32,
        focal_mm: f32,
        show_nested: bool,
        nested_focals_mm: [f32; 3],
        primary_idx: u8,
    ) -> Self {
        let eye = Vec3::new(origin_world.x, origin_elev_m + 1.65, origin_world.z);
        let dist = (target_world - eye).length().max(25.0);
        // Extend cone reach comfortably past the clicked aim point so background ridges inside the
        // frame are also painted when visible, while capping neatly at 16 km.
        let max_range_m = (dist * 1.45).clamp(1800.0, 16_000.0);
        let mut cone = Self {
            origin_world: eye,
            target_world,
            origin_lat,
            origin_lon,
            origin_elev_m,
            target_lat,
            target_lon,
            target_elev_m,
            focal_mm: focal_mm.clamp(20.0, 400.0),
            show_nested,
            nested_focals_mm,
            primary_idx: primary_idx.min(2),
            max_range_m,
        };
        cone.normalize_focals();
        cone
    }

    /// Updates primary focal length (`20..=400 mm`) while keeping `nested_focals_mm` cleanly sorted.
    pub fn set_focal_mm(&mut self, mm: f32) {
        let f = mm.clamp(20.0, 400.0);
        self.focal_mm = f;
        // If close to an existing nested slot, snap primary index to that slot cleanly
        for (i, &nf) in self.nested_focals_mm.iter().enumerate() {
            if (nf - f).abs() <= 2.5 {
                self.nested_focals_mm[i] = f;
                self.primary_idx = i as u8;
                self.normalize_focals();
                return;
            }
        }
        // Otherwise construct a harmonious photography trio bracketing `f`
        if f <= 26.0 {
            self.nested_focals_mm = [f, 35.0, 70.0];
            self.primary_idx = 0;
        } else if f >= 250.0 {
            self.nested_focals_mm = [70.0, 135.0, f];
            self.primary_idx = 2;
        } else {
            let wide = snap_nice_focal((f * 0.54).clamp(20.0, f - 8.0));
            let tight = snap_nice_focal((f * 1.90).clamp(f + 12.0, 400.0));
            self.nested_focals_mm = [wide, f, tight];
            self.primary_idx = 1;
        }
        self.normalize_focals();
    }

    pub fn apply_trio_preset(&mut self, preset: LensTrioPreset) {
        self.nested_focals_mm = preset.focals_mm();
        self.show_nested = true;
        self.primary_idx = 1;
        self.focal_mm = self.nested_focals_mm[1];
    }

    fn normalize_focals(&mut self) {
        for f in &mut self.nested_focals_mm {
            *f = f.clamp(20.0, 400.0);
        }
        // Ensure strictly ascending order (`wide < mid < tight`)
        if self.nested_focals_mm[1] <= self.nested_focals_mm[0] + 2.0 {
            self.nested_focals_mm[1] = (self.nested_focals_mm[0] + 10.0).min(390.0);
        }
        if self.nested_focals_mm[2] <= self.nested_focals_mm[1] + 2.0 {
            self.nested_focals_mm[2] = (self.nested_focals_mm[1] + 15.0).min(400.0);
        }
    }

    /// Returns `(forward, right, up)` right-handed orthonormal camera basis aiming `origin -> target`.
    pub fn camera_basis(&self) -> (Vec3, Vec3, Vec3) {
        let delta = self.target_world - self.origin_world;
        let forward = if delta.length_squared() > 1e-4 {
            delta.normalize()
        } else {
            Vec3::new(0.0, 0.0, -1.0)
        };
        let world_up = if forward.y.abs() > 0.96 { Vec3::Z } else { Vec3::Y };
        let right = forward.cross(world_up).normalize();
        let up = right.cross(forward).normalize();
        (forward, right, up)
    }

    /// Packs the 5 `vec4<f32>` uniform blocks consumed by `terrain.wgsl` and `landmarks.wgsl`.
    pub fn gpu_uniform_pack(&self) -> CompositionUniformPack {
        let (fwd, right, up) = self.camera_basis();
        let target_dist = (self.target_world - self.origin_world).length().max(20.0);
        let focals = if self.show_nested {
            [
                self.nested_focals_mm[0],
                self.nested_focals_mm[1],
                self.nested_focals_mm[2],
                self.primary_idx as f32,
            ]
        } else {
            [self.focal_mm, self.focal_mm, self.focal_mm, 0.0]
        };
        (
            [self.origin_world.x, self.origin_world.y, self.origin_world.z, 1.0],
            [fwd.x, fwd.y, fwd.z, self.max_range_m],
            [right.x, right.y, right.z, target_dist],
            [up.x, up.y, up.z, if self.show_nested { 3.0 } else { 1.0 }],
            focals,
        )
    }

    /// Computes live photographer composition telemetry (distance, bearing, pitch, FOV, solar light angle,
    /// and ground visibility % sampled across the primary 3:2 frame).
    pub fn compute_telemetry(
        &self,
        scene: &TerrainSceneData,
        sun_az_deg: f32,
        sun_el_deg: f32,
    ) -> CompositionTelemetry {
        let delta = self.target_world - self.origin_world;
        let distance_m = delta.length().max(1.0);
        let horiz = (delta.x * delta.x + delta.z * delta.z).sqrt().max(1.0);
        let pitch_deg = (delta.y / horiz).atan().to_degrees();
        // World coords: +X East, -Z North -> azimuth clockwise from North = atan2(East, North)
        let bearing_deg = delta.x.atan2(-delta.z).to_degrees().rem_euclid(360.0);

        let f = self.focal_mm.clamp(20.0, 400.0);
        let hx = SENSOR_HALF_W_MM / f;
        let hy = SENSOR_HALF_H_MM / f;
        let hfov_deg = 2.0 * hx.atan().to_degrees();
        let vfov_deg = 2.0 * hy.atan().to_degrees();
        let frame_width_at_target_m = 2.0 * distance_m * hx;
        let frame_height_at_target_m = 2.0 * distance_m * hy;

        // Angle between camera look bearing and sun azimuth:
        // ~180° = sun behind photographer (Front-Lit subject!), ~90° = Side-Lit, ~0° = Backlit!
        let mut diff = (sun_az_deg - bearing_deg).rem_euclid(360.0);
        if diff > 180.0 {
            diff = 360.0 - diff;
        }
        let light_label = if sun_el_deg <= -1.0 {
            "Blue Hour / Twilight"
        } else if diff >= 125.0 {
            "Front-Lit Alpenglow"
        } else if diff >= 55.0 {
            "Side-Lit Relief"
        } else {
            "Backlit / Rim Light"
        };

        // Sample 5x5 grid inside the primary 3:2 frame to report how much hits visible ground vs sky
        let (fwd, right, up) = self.camera_basis();
        let mut ground_hits = 0u32;
        let total_samples = 25u32;
        for iy in 0..5 {
            let vy = -0.8 + (iy as f32) * 0.4;
            for ix in 0..5 {
                let vx = -0.8 + (ix as f32) * 0.4;
                let dir = (fwd + right * (vx * hx) + up * (vy * hy)).normalize();
                if raycast_terrain_clipped(scene, self.origin_world, dir, self.max_range_m).1 {
                    ground_hits += 1;
                }
            }
        }
        let visible_ground_pct = (ground_hits as f32 / total_samples as f32) * 100.0;

        // Check direct LOS from origin to target
        let (t_hit, did_hit) = raycast_terrain_clipped(scene, self.origin_world, fwd, distance_m);
        let target_los_clear = !did_hit || t_hit >= distance_m * 0.94;

        CompositionTelemetry {
            distance_m,
            bearing_deg,
            pitch_deg,
            hfov_deg,
            vfov_deg,
            frame_width_at_target_m,
            frame_height_at_target_m,
            sun_rel_angle_deg: diff,
            light_label,
            visible_ground_pct,
            target_los_clear,
        }
    }
}

fn snap_nice_focal(mm: f32) -> f32 {
    const STANDARD: [f32; 11] = [20.0, 24.0, 28.0, 35.0, 50.0, 70.0, 85.0, 105.0, 135.0, 200.0, 400.0];
    let mut best = mm.round();
    let mut best_d = 999.0;
    for &s in &STANDARD {
        let d = (s - mm).abs();
        if d < best_d && d <= 7.0 {
            best = s;
            best_d = d;
        }
    }
    best.clamp(20.0, 400.0)
}

/// Raycasts from `origin` along `dir` up to `max_dist`, returning `(hit_dist_m, hit_ground)`.
/// Stops cleanly on the exact terrain surface (with binary refinement) so cones NEVER pierce underground!
pub fn raycast_terrain_clipped(
    scene: &TerrainSceneData,
    origin: Vec3,
    dir: Vec3,
    max_dist: f32,
) -> (f32, bool) {
    if let Some(hit) = scene.raycast_world(origin, dir) {
        let p_hit = Vec3::new(hit.east_m, hit.elev_m, -hit.north_m);
        let d = (p_hit - origin).length();
        if d <= max_dist && d >= 8.0 {
            return (d, true);
        }
    }
    (max_dist, false)
}

/// Builds the 3D terrain-clipped nested focal-length light cone geometry (`TrailVertex` triangles)
/// for rendering in Pass 3 (depth-tested, alpha-blended, depth-write OFF).
///
/// Every perimeter ray of each frustum is raycast against the exact 3D terrain heightfield so:
/// - Frustum walls & corner rays **STOP EXACTLY where they hit the ground**,
/// - A crisp glowing **ground-strike perimeter ribbon** traces the 3D curve where the cone hits hills,
/// - 1 or 3 nested focal lengths (`20mm / 35mm / 70mm`, etc.) render harmoniously without clutter!
pub fn build_composition_cone_mesh(
    cone: &CompositionCone,
    scene: &TerrainSceneData,
) -> Vec<TrailVertex> {
    let mut verts = Vec::with_capacity(4096);
    let (fwd, right, up) = cone.camera_basis();
    let origin = cone.origin_world;

    // Determine which focal lengths to render (outer -> inner)
    let active_cones: Vec<(usize, f32, bool)> = if cone.show_nested {
        (0..3)
            .map(|i| (i, cone.nested_focals_mm[i], i as u8 == cone.primary_idx))
            .collect()
    } else {
        vec![(cone.primary_idx.min(2) as usize, cone.focal_mm, true)]
    };

    // Build perimeter sample coordinates `(sx, sy)` in `[-1, 1]^2` around the 3:2 frame (80 rays!)
    let mut perim_uv: Vec<(f32, f32)> = Vec::with_capacity(80);
    let mut corner_indices = [0usize; 4];
    let n_horiz = 24usize;
    let n_vert = 16usize;

    // Top edge: left -> right (`sy = +1`)
    corner_indices[0] = perim_uv.len();
    for i in 0..n_horiz {
        let t = i as f32 / n_horiz as f32;
        perim_uv.push((-1.0 + 2.0 * t, 1.0));
    }
    // Right edge: top -> bottom (`sx = +1`)
    corner_indices[1] = perim_uv.len();
    for i in 0..n_vert {
        let t = i as f32 / n_vert as f32;
        perim_uv.push((1.0, 1.0 - 2.0 * t));
    }
    // Bottom edge: right -> left (`sy = -1`)
    corner_indices[2] = perim_uv.len();
    for i in 0..n_horiz {
        let t = i as f32 / n_horiz as f32;
        perim_uv.push((1.0 - 2.0 * t, -1.0));
    }
    // Left edge: bottom -> top (`sx = -1`)
    corner_indices[3] = perim_uv.len();
    for i in 0..n_vert {
        let t = i as f32 / n_vert as f32;
        perim_uv.push((-1.0, -1.0 + 2.0 * t));
    }

    let n_perim = perim_uv.len();
    let target_dist = (cone.target_world - origin).length().max(50.0);

    for (slot_idx, f_mm, is_primary) in active_cones {
        let rgb = NESTED_CONE_COLORS_RGB[slot_idx.min(2)];
        let hx = SENSOR_HALF_W_MM / f_mm.clamp(20.0, 400.0);
        let hy = SENSOR_HALF_H_MM / f_mm.clamp(20.0, 400.0);

        let mut end_pts = Vec::with_capacity(n_perim);
        let mut hit_flags = Vec::with_capacity(n_perim);

        for &(sx, sy) in &perim_uv {
            let dir = (fwd + right * (sx * hx) + up * (sy * hy)).normalize();
            let plane_max_d = cone.max_range_m / dir.dot(fwd).max(0.25);
            let (d_hit, did_hit) = raycast_terrain_clipped(scene, origin, dir, plane_max_d);
            let mut p_end = origin + dir * d_hit;
            if did_hit {
                // Lift ground-strike point slightly (+2.5 m) so perimeter rim reads cleanly above DEM
                p_end.y += 2.5;
            }
            end_pts.push(p_end);
            hit_flags.push(did_hit);
        }

        // 1. Translucent Volumetric Frustum Walls (clipped cleanly where every ray hits the ground!)
        let wall_a_origin = if is_primary { 0.14 } else { 0.08 };
        let wall_a_ground = if is_primary { 0.065 } else { 0.032 };
        let wall_a_sky = 0.015;
        let col_o = [rgb[0], rgb[1], rgb[2], wall_a_origin];

        for i in 0..n_perim {
            let j = (i + 1) % n_perim;
            let p0 = end_pts[i];
            let p1 = end_pts[j];
            // Skip giant wall stretches across sharp ridge depth discontinuities so walls don't bridge canyons
            let d0 = (p0 - origin).length();
            let d1 = (p1 - origin).length();
            let jump = (d0 - d1).abs() / d0.max(d1).max(1.0);
            if jump > 0.35 {
                continue;
            }
            let a0 = if hit_flags[i] { wall_a_ground } else { wall_a_sky };
            let a1 = if hit_flags[j] { wall_a_ground } else { wall_a_sky };
            let c0 = [rgb[0], rgb[1], rgb[2], a0];
            let c1 = [rgb[0], rgb[1], rgb[2], a1];
            verts.push(TrailVertex { pos: origin.to_array(), color: col_o });
            verts.push(TrailVertex { pos: p0.to_array(), color: c0 });
            verts.push(TrailVertex { pos: p1.to_array(), color: c1 });
        }

        // 2. Crisp Glowing 4 Corner Frustum Edge Rays (stop right at terrain!)
        let edge_w = (target_dist * 0.0022).clamp(3.0, 14.0) * if is_primary { 1.25 } else { 0.85 };
        let edge_alpha = if is_primary { 0.88 } else { 0.62 };
        for &ci in &corner_indices {
            let p_end = end_pts[ci];
            let end_a = if hit_flags[ci] { edge_alpha } else { edge_alpha * 0.25 };
            push_3d_beam_ribbon(
                &mut verts,
                origin,
                p_end,
                edge_w,
                [rgb[0], rgb[1], rgb[2], edge_alpha],
                [rgb[0], rgb[1], rgb[2], end_a],
            );
        }

        // 3. Crisp Ground-Strike Perimeter Outline Curve (traces the 3D slice where the cone hits ground!)
        let rim_w = (target_dist * 0.0032).clamp(4.5, 22.0) * if is_primary { 1.25 } else { 0.85 };
        let rim_alpha = if is_primary { 0.92 } else { 0.68 };
        for i in 0..n_perim {
            let j = (i + 1) % n_perim;
            let p0 = end_pts[i];
            let p1 = end_pts[j];
            let seg_len = (p1 - p0).length();
            let d_avg = 0.5 * ((p0 - origin).length() + (p1 - origin).length());
            // Only connect smooth continuous segments (avoid connecting across ridge/sky discontinuities!)
            if seg_len > d_avg * 0.26 {
                continue;
            }
            let a = if hit_flags[i] && hit_flags[j] {
                rim_alpha
            } else {
                rim_alpha * 0.28
            };
            push_3d_beam_ribbon(
                &mut verts,
                p0,
                p1,
                rim_w,
                [rgb[0], rgb[1], rgb[2], a],
                [rgb[0], rgb[1], rgb[2], a],
            );
        }
    }

    // 4. Center Aim Line (`O -> T`) + Tripod Beacon Pin (`O`) + Aim Target Ring (`T`)
    let (t_hit, did_hit) = raycast_terrain_clipped(scene, origin, fwd, target_dist);
    let aim_end = if did_hit {
        origin + fwd * t_hit + Vec3::Y * 2.5
    } else {
        cone.target_world + Vec3::Y * 2.5
    };
    let axis_w = (target_dist * 0.0018).clamp(2.5, 11.0);
    push_3d_beam_ribbon(
        &mut verts,
        origin,
        aim_end,
        axis_w,
        [1.0, 1.0, 1.0, 0.78],
        [0.99, 0.88, 0.28, 0.85],
    );

    // Tripod Vertical Beacon Pin at `origin`
    let pin_h = (target_dist * 0.025).clamp(22.0, 140.0);
    let pin_w = (pin_h * 0.075).clamp(2.2, 9.0);
    let pin_base = Vec3::new(origin.x, cone.origin_elev_m, origin.z);
    push_3d_beam_ribbon(
        &mut verts,
        pin_base,
        pin_base + Vec3::Y * pin_h,
        pin_w,
        [0.20, 0.85, 0.65, 0.95],
        [1.0, 1.0, 1.0, 0.95],
    );

    // Target Crosshair Ring at `target_world`
    let ring_r = (target_dist * 0.014).clamp(16.0, 90.0);
    let ring_c = cone.target_world + Vec3::Y * 4.0;
    let ring_segs = 24usize;
    let ring_col = [0.99, 0.88, 0.28, 0.95];
    for i in 0..ring_segs {
        let a0 = (i as f32 / ring_segs as f32) * std::f32::consts::TAU;
        let a1 = ((i + 1) as f32 / ring_segs as f32) * std::f32::consts::TAU;
        let p0 = ring_c + Vec3::new(a0.cos() * ring_r, 0.0, a0.sin() * ring_r);
        let p1 = ring_c + Vec3::new(a1.cos() * ring_r, 0.0, a1.sin() * ring_r);
        push_3d_beam_ribbon(&mut verts, p0, p1, (ring_r * 0.14).clamp(2.5, 10.0), ring_col, ring_col);
    }

    verts
}

/// Emits two orthogonal crossed ribbons along `p0 -> p1` so beams read crisply from ANY camera angle!
fn push_3d_beam_ribbon(
    verts: &mut Vec<TrailVertex>,
    p0: Vec3,
    p1: Vec3,
    half_width: f32,
    col0: [f32; 4],
    col1: [f32; 4],
) {
    let seg = p1 - p0;
    if seg.length_squared() < 1e-3 {
        return;
    }
    let dir = seg.normalize();
    let ref_up = if dir.y.abs() > 0.94 { Vec3::X } else { Vec3::Y };
    let side_a = dir.cross(ref_up).normalize() * half_width;
    let side_b = dir.cross(side_a).normalize() * half_width;

    for side in [side_a, side_b] {
        let v0 = TrailVertex { pos: (p0 - side).to_array(), color: col0 };
        let v1 = TrailVertex { pos: (p0 + side).to_array(), color: col0 };
        let v2 = TrailVertex { pos: (p1 + side).to_array(), color: col1 };
        let v3 = TrailVertex { pos: (p1 - side).to_array(), color: col1 };
        verts.extend_from_slice(&[v0, v1, v2, v0, v2, v3]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_ridge_scene() -> TerrainSceneData {
        // 64x64 grid across 4000 m with a sharp 500 m ridge right across North = +600 m
        let res = 64u32;
        let mut h = vec![0.0_f32; (res * res) as usize];
        for row in 0..res {
            let v = row as f32 / (res - 1) as f32;
            let north_m = (v - 0.5) * 4000.0;
            let ridge = 500.0 * (-((north_m - 600.0) / 140.0).powi(2)).exp();
            for col in 0..res {
                h[(row * res + col) as usize] = 100.0 + ridge;
            }
        }
        TerrainSceneData {
            origin_lat: 37.8,
            origin_lon: -122.4,
            span_m: 4000.0,
            height_res: res,
            heights_m: h,
            detail_rgba: vec![128; (res * res * 4) as usize],
            min_elev_m: 100.0,
            max_elev_m: 600.0,
            center_elev_m: 100.0,
            imagery: crate::imagery::NestedImageryAtlases {
                near_rgba: vec![128; 16 * 4],
                near_res: 4,
                near_span_m: 1500.0,
                wide_rgba: vec![128; 16 * 4],
                wide_res: 4,
                wide_span_m: 4000.0,
                has_live_imagery: false,
            },
            trees: Vec::new(),
        }
    }

    #[test]
    fn test_composition_cone_stops_at_ridge_and_brackets_focal_lengths() {
        let sc = synthetic_ridge_scene();
        // Tripod south of the ridge (`north = -400 m`, `z = +400 m`) aiming north across the ridge!
        let origin = Vec3::new(0.0, 140.0, 400.0);
        let target = Vec3::new(0.0, 450.0, -600.0);
        let mut cone = CompositionCone::from_points(
            origin,
            target,
            37.796,
            -122.4,
            140.0,
            37.805,
            -122.4,
            450.0,
            35.0,
            true,
            [20.0, 35.0, 70.0],
            1,
        );

        let verts = build_composition_cone_mesh(&cone, &sc);
        assert!(
            verts.len() > 600,
            "Expected substantial 3D nested light cone mesh, got {}",
            verts.len()
        );
        // Verify horizontal level ray stops on the 500 m ridge around ~900-1050 m instead of piercing 4000 m!
        let (d_hit, did_hit) =
            raycast_terrain_clipped(&sc, cone.origin_world, Vec3::new(0.0, 0.05, -0.9987).normalize(), 3500.0);
        assert!(did_hit, "Expected level ray to strike the synthetic ridge");
        assert!(
            d_hit > 700.0 && d_hit < 1150.0,
            "Expected cone ray to stop cleanly on ridge (~950 m), got {:.1} m",
            d_hit
        );

        // Verify continuous focal length slider maintains strictly ascending nested trio
        cone.set_focal_mm(135.0);
        assert_eq!(cone.focal_mm, 135.0);
        assert!(cone.nested_focals_mm[0] < cone.nested_focals_mm[1]);
        assert!(cone.nested_focals_mm[1] < cone.nested_focals_mm[2]);
    }
}
