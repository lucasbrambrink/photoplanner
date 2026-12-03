// 3D Light-Ray Vector Field & Shadow-Boundary WGSL Shader
// 100% GPU-evaluated from t_height + 96-step t_shadow + 380 km t_corridor_lut:
// 1. Full-Park Shadow-Casting Ridge Vector Field (incoming sunward rays, grazing shadow-boundary beams,
//    directional vector arrowheads, translucent shadow-boundary curtains, and terminator landing markers).
// 2. Hero Massif / Monolith Continuous Grazing Sheet, Silhouette Rim Ribbon, and Ground Shadow Terminator.

struct SceneUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,      // xyz = eye, w = time_sec
    sun_dir: vec4<f32>,         // xyz = normalized sun dir (+X East, +Y Up, +Z South), w = sun_el_deg
    sun_beam_rgb: vec4<f32>,    // rgb = corridor beam color, w = direct_transmittance
    terrain_params: vec4<f32>,  // x = span_m, y = near_span_m, z = min_elev_m, w = max_elev_m
    weather_a: vec4<f32>,
    weather_b: vec4<f32>,
    fog_params: vec4<f32>,
    wind_storm: vec4<f32>,      // x=wind_e, y=wind_n, z=storm_darkening, w=sky_fire
    render_flags: vec4<f32>,    // x=style, y=shadow_depth, z=has_imagery, w=has_corridor_lut
    ray_params: vec4<f32>,      // x=ray_opacity, y=cloud_domain_m, z=cloud_z_base_m, w=cloud_z_top_m
    cloud_params: vec4<f32>,    // x=cloud_base_m, y=cloud_top_m, z=has_corridor_slab, w=slab_max_dist_km
};

@group(0) @binding(0) var<uniform> u: SceneUniforms;
@group(0) @binding(1) var t_height: texture_2d<f32>;
@group(0) @binding(5) var s_linear: sampler;
@group(0) @binding(6) var t_shadow: texture_2d<f32>;
@group(0) @binding(7) var t_corridor_lut: texture_2d<f32>;
@group(0) @binding(8) var t_corridor_slab: texture_2d<f32>;

struct VsIn {
    @location(0) a: f32,
    @location(1) b: f32,
    @location(2) kind: f32,
    @location(3) corner: vec3<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) uv: vec2<f32>,     // x = longitudinal [0..1], y = lateral [-1..1]
    @location(2) mode: f32,         // 0=beam ribbon, 1=arrowhead, 2=curtain/sheet, 3=terminator diamond
};

fn cull_vert() -> VsOut {
    var out: VsOut;
    out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    out.color = vec4<f32>(0.0);
    out.uv = vec2<f32>(0.0);
    out.mode = 0.0;
    return out;
}

fn world_to_uv(xz: vec2<f32>) -> vec2<f32> {
    let span = u.terrain_params.x;
    let half = span * 0.5;
    return vec2<f32>((xz.x + half) / span, (-xz.y + half) / span);
}

// Returns (elev_m, inside_flag 0.0 or 1.0)
fn sample_elev(xz: vec2<f32>) -> vec2<f32> {
    let uv = world_to_uv(xz);
    if (uv.x < 0.004 || uv.x > 0.996 || uv.y < 0.004 || uv.y > 0.996) {
        return vec2<f32>(0.0, 0.0);
    }
    let dims = vec2<f32>(textureDimensions(t_height, 0));
    let p = uv * (dims - vec2<f32>(1.0));
    let i0 = vec2<i32>(floor(p));
    let i1 = min(i0 + vec2<i32>(1, 1), vec2<i32>(dims) - vec2<i32>(1, 1));
    let f = fract(p);
    let h00 = textureLoad(t_height, i0, 0).r;
    let h10 = textureLoad(t_height, vec2<i32>(i1.x, i0.y), 0).r;
    let h01 = textureLoad(t_height, vec2<i32>(i0.x, i1.y), 0).r;
    let h11 = textureLoad(t_height, i1, 0).r;
    let h = mix(mix(h00, h10, f.x), mix(h01, h11, f.x), f.y);
    return vec2<f32>(h, 1.0);
}

// O(1) lookup against the 96-step precomputed compute shadow map (checks crest + 28m sunward to avoid self-grazing)
fn sample_crest_lit(xz: vec2<f32>, sun_horiz: vec2<f32>) -> f32 {
    let uv0 = world_to_uv(xz);
    if (uv0.x < 0.006 || uv0.x > 0.994 || uv0.y < 0.006 || uv0.y > 0.994) {
        return 0.0;
    }
    let s0 = textureSampleLevel(t_shadow, s_linear, uv0, 0.0).r;
    let uv1 = world_to_uv(xz + sun_horiz * 28.0);
    let s1 = textureSampleLevel(t_shadow, s_linear, clamp(uv1, vec2<f32>(0.005), vec2<f32>(0.995)), 0.0).r;
    return max(s0, s1);
}

// Marches leeward along prop_horiz descending at tan_el until terrain impact (with 4-step bisection!)
// Returns vec4(end_pos.xyz, end_dist_m)
fn march_leeward(crest: vec3<f32>, prop_horiz: vec2<f32>, tan_el: f32, max_dist: f32) -> vec4<f32> {
    let n_steps = 36;
    let step_m = max_dist / f32(n_steps);
    var prev_d = 0.0;
    for (var m = 1; m <= n_steps; m = m + 1) {
        let md = f32(m) * step_m;
        let mxz = crest.xz + prop_horiz * md;
        let my = crest.y - md * tan_el;
        let s = sample_elev(mxz);
        if (s.y < 0.5) {
            return vec4<f32>(mxz.x, my, mxz.y, md);
        }
        if (my <= s.x + 2.0) {
            // 4-step binary bisection for exact shadow-boundary landing on terrain
            var lo = prev_d;
            var hi = md;
            for (var b = 0; b < 4; b = b + 1) {
                let mid = 0.5 * (lo + hi);
                let bxz = crest.xz + prop_horiz * mid;
                let by = crest.y - mid * tan_el;
                let bs = sample_elev(bxz);
                if (bs.y > 0.5 && by <= bs.x + 2.0) {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            let hit_xz = crest.xz + prop_horiz * hi;
            let hit_y = sample_elev(hit_xz).x + 4.5;
            return vec4<f32>(hit_xz.x, hit_y, hit_xz.y, hi);
        }
        prev_d = md;
    }
    let end_xz = crest.xz + prop_horiz * max_dist;
    return vec4<f32>(end_xz.x, crest.y - max_dist * tan_el, end_xz.y, max_dist);
}

fn billboard_side(dir_in: vec3<f32>, pt: vec3<f32>) -> vec3<f32> {
    let dir = normalize(dir_in + vec3<f32>(1e-5, 0.0, 0.0));
    let to_cam = normalize(u.camera_pos.xyz - pt + vec3<f32>(0.0, 1e-5, 0.0));
    let s = cross(dir, to_cam);
    if (length(s) < 1e-3) {
        return normalize(cross(dir, vec3<f32>(0.0, 1.0, 0.0) + vec3<f32>(0.01, 0.0, 0.0)));
    }
    return normalize(s);
}

struct HeroSlice {
    crest: vec3<f32>,
    lee_end: vec3<f32>,
    dist: f32,
    lit: f32,
};

fn solve_hero_slice(lat_off: f32, prop_horiz: vec2<f32>, sun_horiz: vec2<f32>, right_xz: vec2<f32>, tan_el: f32) -> HeroSlice {
    var best_score = -1e9;
    var best_xz = right_xz * lat_off;
    var best_y = u.terrain_params.z;

    // Scan +-960 m along sun propagation axis through the hero massif to lock onto exact silhouette crest
    for (var i = -18; i <= 18; i = i + 1) {
        let d = f32(i) * 52.0;
        let sxz = right_xz * lat_off + prop_horiz * d;
        let s = sample_elev(sxz);
        if (s.y > 0.5) {
            let rel = s.x + d * tan_el;
            if (rel > best_score) {
                best_score = rel;
                best_xz = sxz;
                best_y = s.x;
            }
        }
    }

    let crest = vec3<f32>(best_xz.x, best_y + 7.0, best_xz.y);
    let lit = sample_crest_lit(best_xz, sun_horiz);
    let max_d = clamp(u.terrain_params.x * 0.30, 4200.0, 7500.0);
    let hit = march_leeward(crest, prop_horiz, tan_el, max_d);

    var res: HeroSlice;
    res.crest = crest;
    res.lee_end = hit.xyz;
    res.dist = hit.w;
    res.lit = lit;
    return res;
}

@vertex
fn vs_main(in: VsIn) -> VsOut {
    let opacity_scale = u.ray_params.x;
    if (opacity_scale <= 0.01) {
        return cull_vert();
    }

    let sun_dir = normalize(u.sun_dir.xyz);
    let sun_el_deg = u.sun_dir.w;
    if (sun_dir.y <= 0.008 || sun_el_deg < 0.25) {
        return cull_vert();
    }

    let prop_dir = -sun_dir;
    let horiz_len = max(0.05, length(sun_dir.xz));
    let sun_horiz = sun_dir.xz / horiz_len;
    let prop_horiz = -sun_horiz;
    let right_xz = vec2<f32>(-prop_horiz.y, prop_horiz.x);
    let tan_el = clamp(sun_dir.y / horiz_len, 0.008, 2.2);

    // Physical beam palette coupled to solar elevation + 1..100 km tropospheric corridor gates!
    let golden = smoothstep(24.0, 3.0, sun_el_deg);
    let blue_hr = smoothstep(3.5, 0.4, sun_el_deg);
    let storm = u.wind_storm.z;
    let precip_amt = max(u.weather_a.x, u.weather_a.y);
    let low_mid_cld = clamp(u.weather_b.x * 0.88 + u.weather_b.y * 0.72, 0.0, 1.0);
    var beam_trans = u.sun_beam_rgb.w;
    var gate_warm = 0.35;
    if (u.cloud_params.z > 0.5) {
        let peak_v = clamp(u.terrain_params.w / 13000.0, 0.02, 0.98);
        // Sample 1 km gate (u ≈ 0.085) which already integrates cumulative survival from 100 km horizon!
        let slab_s = textureSampleLevel(t_corridor_slab, s_linear, vec2<f32>(0.085, peak_v), 0.0);
        beam_trans = min(mix(beam_trans, slab_s.b, 0.72), max(slab_s.b, beam_trans * 0.55));
        gate_warm = slab_s.a;
    }
    let gate_closed = 1.0 - clamp(beam_trans * 1.15, 0.0, 1.0);
    let overcast_scatter = clamp(
        max(storm, max(precip_amt * 0.88, low_mid_cld * (0.35 + 0.65 * gate_closed))),
        0.0,
        1.0,
    );
    let collimated_beam = clamp(
        beam_trans * (1.0 - overcast_scatter * 0.88) * (1.0 - precip_amt * 0.75),
        0.0,
        1.0,
    );
    // In thick snow/overcast (<10% collimated beam), light is scattered omnidirectionally — no crisp laser rays!
    let weather_vis = smoothstep(0.06, 0.48, collimated_beam);
    if (weather_vis < 0.01) {
        return cull_vert();
    }

    let clear_gold = mix(vec3<f32>(1.0, 0.90, 0.56), vec3<f32>(1.0, 0.66, 0.18), clamp(golden * (0.7 + 0.5 * gate_warm), 0.0, 1.0));
    let alpenglow = mix(clear_gold, vec3<f32>(1.0, 0.44, 0.24), blue_hr * 0.72);
    let beam_tint = mix(vec3<f32>(1.0), clamp(u.sun_beam_rgb.rgb * 1.35, vec3<f32>(0.55), vec3<f32>(1.25)), 0.45);
    let storm_col = vec3<f32>(0.68, 0.78, 0.92);
    let ray_col = mix(alpenglow * beam_tint, storm_col, overcast_scatter * 0.75);
    let rim_col = mix(vec3<f32>(1.0, 0.88, 0.34), vec3<f32>(0.76, 0.85, 0.98), overcast_scatter * 0.70);
    let term_col = mix(vec3<f32>(1.0, 0.54, 0.14), vec3<f32>(0.58, 0.72, 0.94), overcast_scatter * 0.70);

    let kind = i32(round(in.kind));
    let span = u.terrain_params.x;

    // =========================================================================
    // LAYER A: FULL-PARK SHADOW-CASTING RIDGE VECTOR FIELD (kinds 0..=4)
    // =========================================================================
    if (kind <= 4) {
        let half_span = span * 0.44;
        let lat_off = in.a * half_span;
        let d = in.b * half_span;
        let step_d = (half_span * 1.80) / 34.0;

        let p_c  = right_xz * lat_off + prop_horiz * d;
        let p_m1 = right_xz * lat_off + prop_horiz * (d - step_d);
        let p_p1 = right_xz * lat_off + prop_horiz * (d + step_d);
        let p_p2 = right_xz * lat_off + prop_horiz * (d + 2.0 * step_d);

        let s_c  = sample_elev(p_c);
        let s_m1 = sample_elev(p_m1);
        let s_p1 = sample_elev(p_p1);
        let s_p2 = sample_elev(p_p2);

        let r_c  = s_c.x  + d * tan_el;
        let r_m1 = s_m1.x + (d - step_d) * tan_el;
        let r_p1 = s_p1.x + (d + step_d) * tan_el;
        let r_p2 = s_p2.x + (d + 2.0 * step_d) * tan_el;

        let is_crest = (s_c.y > 0.5) && (s_p1.y > 0.5)
            && (r_c > r_m1 + 1.5)
            && (r_c > r_p1 + 7.0)
            && ((s_p2.y < 0.5) || (r_c > r_p2 + 12.0))
            && ((s_c.x - s_p1.x) > 14.0);
        if (!is_crest) {
            return cull_vert();
        }

        // Refine crest lock onto the exact sharpest ridge point within +-0.45 * step_d
        var best_r = r_c;
        var best_xz = p_c;
        var best_y = s_c.x;
        for (var k = -2; k <= 2; k = k + 1) {
            let dk = d + f32(k) * (step_d * 0.22);
            let qxz = right_xz * lat_off + prop_horiz * dk;
            let qs = sample_elev(qxz);
            let qr = qs.x + dk * tan_el;
            if (qs.y > 0.5 && qr > best_r) {
                best_r = qr;
                best_xz = qxz;
                best_y = qs.x;
            }
        }

        // Verify this ridge crest actually receives direct sunlight via O(1) compute shadow map
        let crest_lit = sample_crest_lit(best_xz, sun_horiz);
        if (crest_lit < 0.30) {
            return cull_vert();
        }

        let crest = vec3<f32>(best_xz.x, best_y + 6.0, best_xz.y);
        let max_ray_d = clamp(span * 0.34, 3800.0, 9600.0);
        let hit = march_leeward(crest, prop_horiz, tan_el, max_ray_d);
        let end_pos = hit.xyz;
        let end_dist = hit.w;
        if (end_dist < 280.0) {
            return cull_vert();
        }

        // Subtle distance fade so distant mountain clutter stays atmospheric
        let mid_pt = 0.5 * (crest + end_pos);
        let cam_dist = length(mid_pt - u.camera_pos.xyz);
        let near_fade = smoothstep(140.0, 520.0, cam_dist);
        let far_fade = smoothstep(23000.0, 5500.0, cam_dist);
        let vis = crest_lit * weather_vis * opacity_scale * near_fade * (0.26 + 0.74 * far_fade);

        let ray_vec = end_pos - crest;
        let ray_len = max(length(ray_vec), 1.0);
        let ray_dir = ray_vec / ray_len;

        var world_pt = crest;
        var col = ray_col;
        var alpha = 0.0;
        var uv = vec2<f32>(in.corner.x, in.corner.y);
        var mode = 0.0;

        if (kind == 0) {
            // Grazing shadow-boundary ray beam (crest -> leeward terminator)
            let p_along = mix(crest, end_pos, in.corner.x);
            let p_dist = length(p_along - u.camera_pos.xyz);
            let pt_near = smoothstep(120.0, 480.0, p_dist);
            let half_w = clamp(p_dist * 0.00145, 4.0, 14.5);
            let side = billboard_side(ray_dir, p_along);
            world_pt = p_along + side * (in.corner.y * half_w);
            col = mix(rim_col, ray_col, in.corner.x * 0.72);
            alpha = mix(0.38, 0.20, in.corner.x) * vis * pt_near;
            mode = 0.0;
        } else if (kind == 1) {
            // Sleek directional vector chevron pointing along prop_dir (-sun_dir)
            let frac = in.corner.z;
            let is_feeder = frac < 0.0;
            let feeder_len = min(end_dist * 0.38, 1650.0);
            let feeder_start = crest + sun_dir * feeder_len;
            let seg_a = select(crest, feeder_start, is_feeder);
            let seg_b = select(end_pos, crest, is_feeder);
            let f_abs = abs(frac);
            let center = mix(seg_a, seg_b, f_abs);
            let to_cam_vec = u.camera_pos.xyz - center;
            let p_dist = length(to_cam_vec);
            let dir_a = normalize(seg_b - seg_a);
            // Fade out cleanly if camera looks nearly parallel to the ray (prevents wide wedges in Viewfinder)
            let view_align = abs(dot(dir_a, to_cam_vec / max(p_dist, 1.0)));
            let angle_fade = 1.0 - smoothstep(0.66, 0.88, view_align);
            let pt_near = smoothstep(180.0, 560.0, p_dist);
            let arrow_len = clamp(p_dist * 0.0115, 22.0, 82.0);
            let arrow_w = arrow_len * 0.38;
            let side = billboard_side(dir_a, center);
            world_pt = center + dir_a * ((in.corner.x - 0.5) * arrow_len) + side * (in.corner.y * arrow_w);
            col = select(rim_col, ray_col, is_feeder);
            alpha = select(0.64, 0.28, is_feeder) * vis * angle_fade * pt_near;
            uv = vec2<f32>(in.corner.x, in.corner.y);
            mode = 1.0;
        } else if (kind == 2) {
            // Incoming sunward feeder vector arriving onto crest
            let feeder_len = min(end_dist * 0.38, 1650.0);
            let feeder_start = crest + sun_dir * feeder_len;
            let p_along = mix(feeder_start, crest, in.corner.x);
            let p_dist = length(p_along - u.camera_pos.xyz);
            let pt_near = smoothstep(220.0, 720.0, p_dist);
            let half_w = clamp(p_dist * 0.00115, 3.0, 11.0);
            let side = billboard_side(prop_dir, p_along);
            world_pt = p_along + side * (in.corner.y * half_w);
            col = ray_col;
            alpha = smoothstep(0.0, 0.88, in.corner.x) * 0.16 * vis * pt_near;
            mode = 0.0;
        } else if (kind == 3) {
            // Subtle vertical shadow-boundary light curtain separating sunlit air above from umbra below
            let ribbon_h = clamp(span * 0.0030, 52.0, 96.0);
            let base_pt = mix(crest, end_pos, in.corner.x);
            let top_off = mix(ribbon_h, ribbon_h * 0.45, in.corner.x);
            let v_t = in.corner.y * 0.5 + 0.5;
            world_pt = base_pt + vec3<f32>(0.0, v_t * top_off, 0.0);
            col = ray_col;
            alpha = (1.0 - v_t) * mix(0.055, 0.022, in.corner.x) * vis;
            uv = vec2<f32>(in.corner.x, v_t);
            mode = 2.0;
        } else {
            // Kind 4: Ground shadow-terminator landing marker at end_pos
            let p_dist = length(end_pos - u.camera_pos.xyz);
            let pt_near = smoothstep(140.0, 450.0, p_dist);
            let sz = clamp(p_dist * 0.0040, 10.0, 36.0);
            let to_cam = normalize(u.camera_pos.xyz - end_pos + vec3<f32>(0.0, 1e-5, 0.0));
            let s_r = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), to_cam) + vec3<f32>(1e-4, 0.0, 0.0));
            let s_u = normalize(cross(to_cam, s_r));
            let lx = in.corner.x * 2.0 - 1.0;
            let ly = in.corner.y;
            world_pt = end_pos + s_r * (lx * sz) + s_u * (ly * sz);
            col = term_col;
            alpha = 0.36 * vis * pt_near;
            uv = vec2<f32>(lx, ly);
            mode = 3.0;
        }

        var out: VsOut;
        out.clip_pos = u.view_proj * vec4<f32>(world_pt, 1.0);
        out.color = vec4<f32>(col, alpha);
        out.uv = uv;
        out.mode = mode;
        return out;
    }

    // =========================================================================
    // LAYER B: HERO MONOLITH GRAZING SHEET, RIM & SHADOW TERMINATOR (kinds 5..=9)
    // =========================================================================
    let s_curr = solve_hero_slice(in.a, prop_horiz, sun_horiz, right_xz, tan_el);
    if (s_curr.lit < 0.22 || s_curr.dist < 160.0) {
        return cull_vert();
    }

    let hero_vis = s_curr.lit * weather_vis * opacity_scale;
    var world_pt = s_curr.crest;
    var col = ray_col;
    var alpha = 0.0;
    var uv = vec2<f32>(in.corner.x, in.corner.y);
    var mode = 0.0;

    if (kind == 5) {
        // Hero grazing ray beam (aux == 1.0: sunward feeder, aux == 0.0: leeward shadow ray)
        let is_feeder = in.corner.z > 0.5;
        let feeder_start = s_curr.crest + sun_dir * 2200.0;
        let p0 = select(s_curr.crest, feeder_start, is_feeder);
        let p1 = select(s_curr.lee_end, s_curr.crest, is_feeder);
        let p_along = mix(p0, p1, in.corner.x);
        let p_dist = length(p_along - u.camera_pos.xyz);
        let near_fade = smoothstep(200.0, 700.0, p_dist);
        let half_w = clamp(p_dist * select(0.0017, 0.0012, is_feeder), 4.5, 16.0);
        let side = billboard_side(p1 - p0, p_along);
        world_pt = p_along + side * (in.corner.y * half_w);
        col = select(rim_col, ray_col, is_feeder);
        alpha = select(mix(0.42, 0.24, in.corner.x), smoothstep(0.0, 0.88, in.corner.x) * 0.16, is_feeder) * hero_vis * near_fade;
        mode = 0.0;
    } else if (kind == 6) {
        // Sleek hero directional vector chevrons
        let frac = in.corner.z;
        let is_feeder = frac < 0.0;
        let feeder_start = s_curr.crest + sun_dir * 2200.0;
        let p0 = select(s_curr.crest, feeder_start, is_feeder);
        let p1 = select(s_curr.lee_end, s_curr.crest, is_feeder);
        let center = mix(p0, p1, abs(frac));
        let to_cam_vec = u.camera_pos.xyz - center;
        let p_dist = length(to_cam_vec);
        let dir_a = normalize(p1 - p0);
        let view_align = abs(dot(dir_a, to_cam_vec / max(p_dist, 1.0)));
        let angle_fade = 1.0 - smoothstep(0.66, 0.88, view_align);
        let near_fade = smoothstep(200.0, 620.0, p_dist);
        let arrow_len = clamp(p_dist * 0.013, 26.0, 92.0);
        let arrow_w = arrow_len * 0.38;
        let side = billboard_side(dir_a, center);
        world_pt = center + dir_a * ((in.corner.x - 0.5) * arrow_len) + side * (in.corner.y * arrow_w);
        col = select(rim_col, ray_col, is_feeder);
        alpha = select(0.70, 0.28, is_feeder) * hero_vis * angle_fade * near_fade;
        mode = 1.0;
    } else {
        // Connected ribbons/sheets between slice `in.b` (prev_lat) and `in.a` (curr_lat)
        let s_prev = solve_hero_slice(in.b, prop_horiz, sun_horiz, right_xz, tan_el);
        if (s_prev.lit < 0.22 || s_prev.dist < 160.0) {
            return cull_vert();
        }
        // Prevent giant ribbon jumps across sudden cliff discontinuities (> 1200 m jump)
        if (length(s_curr.crest - s_prev.crest) > 1200.0) {
            return cull_vert();
        }

        if (kind == 7) {
            // Continuous translucent golden grazing light sheet from monolith silhouette -> shadow floor
            let use_curr = in.corner.y > 0.0;
            let c_pt = select(s_prev.crest, s_curr.crest, use_curr);
            let e_pt = select(s_prev.lee_end, s_curr.lee_end, use_curr);
            world_pt = mix(c_pt, e_pt, in.corner.x);
            let p_dist = length(world_pt - u.camera_pos.xyz);
            let near_fade = smoothstep(140.0, 480.0, p_dist);
            col = ray_col;
            alpha = mix(0.068, 0.030, in.corner.x) * hero_vis * near_fade;
            uv = vec2<f32>(in.corner.x, 0.5);
            mode = 2.0;
        } else if (kind == 8) {
            // Glowing peak silhouette rim ribbon along the hero ridge crest
            let p_along = mix(s_prev.crest, s_curr.crest, in.corner.x);
            let p_dist = length(p_along - u.camera_pos.xyz);
            let half_w = clamp(p_dist * 0.0019, 4.5, 15.0);
            let side = billboard_side(s_curr.crest - s_prev.crest, p_along);
            world_pt = p_along + side * (in.corner.y * half_w);
            col = rim_col;
            alpha = 0.58 * hero_vis * smoothstep(80.0, 260.0, p_dist);
            mode = 0.0;
        } else {
            // Kind 9: Glowing ground shadow terminator ribbon where hero shadow lands!
            if (length(s_curr.lee_end - s_prev.lee_end) > 2200.0) {
                return cull_vert();
            }
            let p_along = mix(s_prev.lee_end, s_curr.lee_end, in.corner.x);
            let p_dist = length(p_along - u.camera_pos.xyz);
            let half_w = clamp(p_dist * 0.0022, 5.5, 18.0);
            let side = billboard_side(s_curr.lee_end - s_prev.lee_end, p_along);
            world_pt = p_along + side * (in.corner.y * half_w);
            col = term_col;
            alpha = 0.58 * hero_vis * smoothstep(80.0, 260.0, p_dist);
            mode = 0.0;
        }
    }

    var out: VsOut;
    out.clip_pos = u.view_proj * vec4<f32>(world_pt, 1.0);
    out.color = vec4<f32>(col, alpha);
    out.uv = uv;
    out.mode = mode;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    if (in.color.a <= 0.002) {
        discard;
    }

    var a = in.color.a;
    var rgb = in.color.rgb;
    let t = u.camera_pos.w;

    if (in.mode < 0.5) {
        // Soft luminous beam ribbon with anti-aliased core + subtle traveling photon pulses
        let edge = exp(-4.2 * in.uv.y * in.uv.y);
        let core_boost = exp(-14.0 * in.uv.y * in.uv.y);
        let pulse = 0.88 + 0.12 * sin(in.uv.x * 22.0 - t * 3.4);
        a *= edge * pulse;
        rgb = mix(rgb, vec3<f32>(1.0, 0.96, 0.82), core_boost * 0.28);
    } else if (in.mode < 1.5) {
        // Sleek V-notched scientific vector chevron (`>`)
        let notch_line = 0.30 * (1.0 - abs(in.uv.y));
        if (in.uv.x < notch_line) {
            discard;
        }
        let edge_soft = smoothstep(notch_line, notch_line + 0.14, in.uv.x);
        let tip_glow = smoothstep(0.15, 0.92, in.uv.x);
        rgb = mix(rgb, vec3<f32>(1.0, 0.96, 0.80), tip_glow * 0.32);
        a *= edge_soft;
    } else if (in.mode < 2.5) {
        // Translucent shadow-boundary light curtain / hero grazing sheet
        let soft_ends = smoothstep(0.0, 0.06, in.uv.x) * (1.0 - smoothstep(0.92, 1.0, in.uv.x));
        a *= soft_ends;
    } else {
        // Glowing diamond landing marker at ground shadow terminator
        let d = abs(in.uv.x) + abs(in.uv.y);
        let ring = smoothstep(1.0, 0.25, d);
        let core = smoothstep(0.42, 0.0, d);
        a *= ring;
        rgb = mix(rgb, vec3<f32>(1.0, 0.94, 0.74), core * 0.48);
    }

    if (a <= 0.002) {
        discard;
    }
    let lin_rgb = pow(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.4)), vec3<f32>(2.0)) * 1.18;
    return vec4<f32>(lin_rgb, a);
}
