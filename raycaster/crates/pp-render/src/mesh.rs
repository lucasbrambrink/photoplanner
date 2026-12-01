//! Geometry generators for `pp-render`:
//! 1. **Radially-warped Concentric Terrain Mesh** (`512x512` vertices): concentrates `~14 m`
//!    vertex density around the target monolith while stretching seamlessly to `28 km` with zero T-junctions.
//! 2. **3D Multi-Tier Conifer Tree Mesh**: 3 stacked pine/fir bough tiers + trunk with baked vertex AO.
//! 3. **GPU-Instanced 3D Rain/Snow Quad Mesh** & **3D Trail Ribbon** builder.

use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct TerrainVertex {
    /// Normalized world-domain UV in `[0.0, 1.0]` (0 = West/South, 1 = East/North)
    pub uv: [f32; 2],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct TreeVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    /// `0.0` = bark trunk, `0.2..1.0` = pine foliage height/tip AO factor
    pub foliage_ao: f32,
    pub snow_mask: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct TreeInstance {
    /// World ENU-mapped position: `[east_m, elev_m, -north_m]`
    pub world_pos: [f32; 3],
    /// Height scale in meters (`12..34 m`)
    pub height_m: f32,
    /// Rotation radians, width ratio, color hue jitter, unused
    pub params: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct TrailVertex {
    pub pos: [f32; 3],
    pub color: [f32; 4],
}

/// Parametric vertex for the 100% GPU-evaluated 3D Light-Ray Vector Field & Shadow-Boundary system.
/// Uploaded once at renderer startup; updates in O(1) CPU time when scrubbing sun elevation/azimuth.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct LightRayVertex {
    /// Primary spatial parameter (`lat_frac` in valley lattice, or `lat_off_m` in hero monolith slices)
    pub a: f32,
    /// Secondary spatial parameter (`d_frac` in valley lattice, or `prev_lat_off_m` for connected hero sheets)
    pub b: f32,
    /// Element kind (`0..=9`):
    /// 0=valley grazing ray, 1=valley vector arrowhead, 2=valley incoming feeder, 3=valley light curtain,
    /// 4=valley terminator cap, 5=hero grazing ray, 6=hero arrowhead, 7=hero grazing sheet,
    /// 8=hero silhouette rim, 9=hero ground shadow terminator
    pub kind: f32,
    /// Element-local quad/triangle coordinates: `[longitudinal_t, lateral_side, aux]`
    pub corner: [f32; 3],
}

/// Builds a seamless `N x N` radially-concentrated terrain mesh (`uv` in `[0, 1]^2`).
/// Uses `f(t) = sign(t) * (0.34 * |t| + 0.66 * t^2)` for `t in [-1, 1]`, giving ~3x finer
/// vertex spacing over the central mountain massif with zero LOD seams or cracks.
pub fn build_warped_terrain_mesh(grid_n: u32) -> (Vec<TerrainVertex>, Vec<u32>) {
    let n = grid_n.max(16);
    let mut verts = Vec::with_capacity((n * n) as usize);
    let warp = |t: f32| -> f32 {
        let a = t.abs();
        t.signum() * (0.34 * a + 0.66 * a * a)
    };
    let denom = (n - 1) as f32;
    for row in 0..n {
        let ty = (row as f32 / denom) * 2.0 - 1.0;
        let v = warp(ty) * 0.5 + 0.5;
        for col in 0..n {
            let tx = (col as f32 / denom) * 2.0 - 1.0;
            let u = warp(tx) * 0.5 + 0.5;
            verts.push(TerrainVertex { uv: [u, v] });
        }
    }

    let mut indices = Vec::with_capacity(((n - 1) * (n - 1) * 6) as usize);
    for row in 0..(n - 1) {
        for col in 0..(n - 1) {
            let i00 = row * n + col;
            let i10 = i00 + 1;
            let i01 = i00 + n;
            let i11 = i01 + 1;
            // Counter-clockwise when viewed from +Y (above) in X=East, Y=Up, Z=-North coordinates
            indices.push(i00);
            indices.push(i10);
            indices.push(i11);
            indices.push(i00);
            indices.push(i11);
            indices.push(i01);
        }
    }
    (verts, indices)
}

/// Builds a detailed 5-tier scalloped 3D Sierra/Alpine conifer mesh (unit height `0..1`, radius `~0.35`).
/// Alternates protruding bough tips and recessed branch valleys around each tier with downward droop
/// so foreground trees in Ground Viewfinder mode look organic and feathered rather than smooth cones!
pub fn build_conifer_mesh() -> (Vec<TreeVertex>, Vec<u32>) {
    let mut verts = Vec::new();
    let mut idx = Vec::new();

    // Tapered dark bark trunk (0.0 -> 0.40)
    {
        let sides = 6usize;
        let base_v = verts.len() as u32;
        for s in 0..=sides {
            let ang = (s as f32 / sides as f32) * std::f32::consts::TAU;
            let (sa, ca) = ang.sin_cos();
            let nrm = [ca, 0.12, sa];
            verts.push(TreeVertex {
                pos: [ca * 0.056, 0.0, sa * 0.056],
                normal: nrm,
                foliage_ao: 0.0,
                snow_mask: 0.0,
            });
            verts.push(TreeVertex {
                pos: [ca * 0.026, 0.42, sa * 0.026],
                normal: nrm,
                foliage_ao: 0.0,
                snow_mask: 0.0,
            });
        }
        for s in 0..sides as u32 {
            let a = base_v + s * 2;
            idx.extend_from_slice(&[a, a + 2, a + 1, a + 1, a + 2, a + 3]);
        }
    }

    // Helper: adds a scalloped multi-bough conifer tier with alternating branch tips & inner valleys
    let mut add_bough_tier = |y_bot: f32,
                              y_top: f32,
                              r_bot: f32,
                              r_top: f32,
                              ao_bot: f32,
                              ao_top: f32,
                              snow_top: f32,
                              lobes: usize,
                              phase_rad: f32| {
        let segs = lobes * 2;
        let base_v = verts.len() as u32;
        for s in 0..=segs {
            let ang = (s as f32 / segs as f32) * std::f32::consts::TAU + phase_rad;
            let (sa, ca) = ang.sin_cos();
            let is_tip = s % 2 == 0;
            // Branch tips flare outward & droop slightly downward; valleys tuck inward for organic silhouette!
            let r_mod = if is_tip { 1.14 } else { 0.74 };
            let y_droop = if is_tip { -0.028 * (r_bot / 0.34) } else { 0.014 };
            let rb = r_bot * r_mod;
            let rt = r_top * (0.88 + 0.12 * r_mod);
            let yb = (y_bot + y_droop).max(0.06);
            let slope_len = ((rb - rt).powi(2) + (y_top - yb).powi(2)).sqrt().max(0.001);
            let ny = (rb - rt) / slope_len;
            let nr = (y_top - yb) / slope_len;
            let nrm = [ca * nr, ny, sa * nr];
            let tip_ao_boost = if is_tip { 1.06 } else { 0.78 };
            verts.push(TreeVertex {
                pos: [ca * rb, yb, sa * rb],
                normal: nrm,
                foliage_ao: (ao_bot * tip_ao_boost).clamp(0.08, 1.0),
                snow_mask: snow_top * if is_tip { 0.58 } else { 0.24 },
            });
            verts.push(TreeVertex {
                pos: [ca * rt, y_top, sa * rt],
                normal: nrm,
                foliage_ao: (ao_top * tip_ao_boost).clamp(0.12, 1.0),
                snow_mask: snow_top,
            });
        }
        for s in 0..segs as u32 {
            let a = base_v + s * 2;
            idx.extend_from_slice(&[a, a + 2, a + 1, a + 1, a + 2, a + 3]);
        }
    };

    // 5 staggered overlapping bough tiers (rotated phase per tier for lush 360° silhouette!)
    add_bough_tier(0.14, 0.42, 0.34, 0.14, 0.34, 0.70, 0.62, 5, 0.00);
    add_bough_tier(0.32, 0.58, 0.30, 0.12, 0.44, 0.78, 0.74, 5, 0.62);
    add_bough_tier(0.49, 0.74, 0.24, 0.09, 0.54, 0.86, 0.86, 5, 1.24);
    add_bough_tier(0.65, 0.88, 0.17, 0.05, 0.66, 0.94, 0.95, 4, 0.40);
    add_bough_tier(0.79, 1.00, 0.10, 0.004, 0.78, 1.00, 1.00, 4, 1.15);

    (verts, idx)
}

/// Builds the static GPU vertex buffer for the 3D Light-Ray Vector Field & Shadow-Boundary system.
/// Includes:
/// 1. Full-park `37 x 33` solar-aligned shadow-casting ridge vector lattice (incoming sunward rays,
///    grazing shadow-boundary beams, directional vector arrowheads, translucent shadow-boundary curtains,
///    and ground shadow-terminator markers).
/// 2. `41`-slice Hero Monolith grazing sheet, silhouette rim ribbon, and ground shadow terminator curve.
pub fn build_light_ray_field_mesh() -> Vec<LightRayVertex> {
    let mut verts = Vec::with_capacity(42_500);

    let push_quad = |out: &mut Vec<LightRayVertex>, a: f32, b: f32, kind: f32, aux: f32| {
        let v00 = LightRayVertex { a, b, kind, corner: [0.0, -1.0, aux] };
        let v01 = LightRayVertex { a, b, kind, corner: [0.0, 1.0, aux] };
        let v10 = LightRayVertex { a, b, kind, corner: [1.0, -1.0, aux] };
        let v11 = LightRayVertex { a, b, kind, corner: [1.0, 1.0, aux] };
        out.extend_from_slice(&[v00, v10, v11, v00, v11, v01]);
    };

    // Single sharp directional vector arrowhead triangle:
    // corner.x = 1.0 (tip), 0.0 (rear wings); corner.y = 0.0 (tip), -1.0/+1.0 (wings); corner.z = position frac
    let push_arrow = |out: &mut Vec<LightRayVertex>, a: f32, b: f32, kind: f32, pos_frac: f32| {
        out.push(LightRayVertex { a, b, kind, corner: [1.0, 0.0, pos_frac] });
        out.push(LightRayVertex { a, b, kind, corner: [0.0, -1.0, pos_frac] });
        out.push(LightRayVertex { a, b, kind, corner: [0.0, 1.0, pos_frac] });
    };

    // 1. Full-Park 41 x 35 Solar-Aligned Ridge Shadow-Casting Vector Field
    let half_lanes: i32 = 20;
    let d_steps: i32 = 35;
    for lane in -half_lanes..=half_lanes {
        let lat_frac = (lane as f32 / half_lanes as f32) * 0.92;
        for s in 1..=d_steps {
            let d_frac = -0.92 + (s as f32 / (d_steps as f32 + 1.0)) * 1.84;

            // Kind 3: Vertical shadow-boundary light curtain
            push_quad(&mut verts, lat_frac, d_frac, 3.0, 0.0);
            // Kind 2: Sunward incoming light-ray vector shaft arriving onto the ridge crest
            push_quad(&mut verts, lat_frac, d_frac, 2.0, 0.0);
            // Kind 0: Grazing shadow-boundary ray beam (ridge crest -> leeward terrain shadow landing)
            push_quad(&mut verts, lat_frac, d_frac, 0.0, 0.0);
            // Kind 1: Sleek directional vector chevrons (1 incoming, 2 spaced along grazing shadow ray)
            push_arrow(&mut verts, lat_frac, d_frac, 1.0, -0.58);
            push_arrow(&mut verts, lat_frac, d_frac, 1.0, 0.36);
            push_arrow(&mut verts, lat_frac, d_frac, 1.0, 0.74);
            // Kind 4: Ground shadow-terminator impact marker at leeward landing
            push_quad(&mut verts, lat_frac, d_frac, 4.0, 0.0);
        }
    }

    // 2. Hero Massif / Monolith Grazing Curtain, Rim & Shadow Terminator (41 slices across +/-1260 m)
    let n_slices: i32 = 41;
    let slice_span_m: f32 = 2520.0;
    let mut prev_lat: Option<f32> = None;
    for i in 0..n_slices {
        let lat_off = -slice_span_m * 0.5 + (i as f32 / (n_slices - 1) as f32) * slice_span_m;
        if let Some(p_lat) = prev_lat {
            // Kind 7: Continuous translucent golden grazing light sheet from monolith crest -> ground shadow
            push_quad(&mut verts, lat_off, p_lat, 7.0, 0.0);
            // Kind 8: Glowing peak silhouette rim ribbon along the shadow-casting ridge
            push_quad(&mut verts, lat_off, p_lat, 8.0, 0.0);
            // Kind 9: Glowing ground shadow terminator ribbon where the monolith's shadow lands
            push_quad(&mut verts, lat_off, p_lat, 9.0, 0.0);
        }
        if i % 4 == 0 {
            // Kind 5: Hero grazing light-ray beam (aux=0: leeward shadow ray, aux=1: sunward feeder)
            push_quad(&mut verts, lat_off, 0.0, 5.0, 1.0);
            push_quad(&mut verts, lat_off, 0.0, 5.0, 0.0);
            // Kind 6: Sleek hero directional vector chevrons
            push_arrow(&mut verts, lat_off, 0.0, 6.0, -0.55);
            push_arrow(&mut verts, lat_off, 0.0, 6.0, 0.45);
        }
        prev_lat = Some(lat_off);
    }

    verts
}
