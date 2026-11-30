// Half-Resolution Depth-Aware 3D Volumetric Fluid Cloud Raymarch & Composite Shader (`clouds.wgsl`)
// Samples `pp-atmosphere::FluidAtmosphere` 64x64x48 3D RGBA8 volume + 64x64x64 Worley/Perlin detail noise
// + hardware terrain Depth32Float buffer + 380 km CorridorRadiativeLut for physically accurate sunset fire!

struct SceneUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,      // xyz = eye, w = time_sec
    sun_dir: vec4<f32>,         // xyz = normalized sun dir (+X East, +Y Up, +Z South), w = sun_el_deg
    sun_beam_rgb: vec4<f32>,    // rgb = corridor beam color, w = direct_transmittance
    terrain_params: vec4<f32>,  // x = span_m, y = near_span_m, z = min_elev_m, w = max_elev_m
    weather_a: vec4<f32>,
    weather_b: vec4<f32>,       // x = cloud_low, y = cloud_mid, z = cloud_high, w = snow_cover
    fog_params: vec4<f32>,
    wind_storm: vec4<f32>,      // x = wind_e, y = wind_n, z = storm_darkening, w = sky_fire
    render_flags: vec4<f32>,    // x = style, y = shadow_depth, z = has_imagery, w = has_corridor_lut
    ray_params: vec4<f32>,      // x = ray_opacity, y = cloud_domain_m, z = cloud_z_base_m, w = cloud_z_top_m
};

// Group 0 for half-res raymarch pass
@group(0) @binding(0) var<uniform> u: SceneUniforms;
@group(0) @binding(1) var t_cloud_vol: texture_3d<f32>;
@group(0) @binding(2) var t_detail_noise: texture_3d<f32>;
@group(0) @binding(3) var t_depth: texture_depth_2d;
@group(0) @binding(4) var t_corridor_lut: texture_2d<f32>;
@group(0) @binding(5) var s_linear: sampler;
@group(0) @binding(6) var s_repeat: sampler;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid << 1u) & 2u);
    let y = f32(vid & 2u);
    var out: VsOut;
    out.clip_pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

// Analytical inverse of pp-atmosphere stretched vertical grid:
// z(s) = z_base + span * (0.26 * s + 0.74 * s^2)
fn alt_to_s(z_m: f32, z_base: f32, z_top: f32) -> f32 {
    let span = max(z_top - z_base, 1000.0);
    let zeta = clamp((z_m - z_base) / span, 0.0, 1.0);
    let disc = 0.26 * 0.26 + 4.0 * 0.74 * zeta;
    return clamp((-0.26 + sqrt(disc)) / (2.0 * 0.74), 0.0, 1.0);
}

fn hg_phase(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = max(0.05, 1.0 + g2 - 2.0 * g * cos_theta);
    return (1.0 - g2) / (4.0 * 3.14159265 * pow(denom, 1.5));
}

fn ign(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(0.06711056 * p.x + 0.00583715 * p.y));
}

fn intersect_aabb(ro: vec3<f32>, rd: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>) -> vec2<f32> {
    let inv_d = 1.0 / (rd + vec3<f32>(1e-6));
    let t0 = (bmin - ro) * inv_d;
    let t1 = (bmax - ro) * inv_d;
    let tmin_v = min(t0, t1);
    let tmax_v = max(t0, t1);
    let t_enter = max(max(tmin_v.x, tmin_v.y), tmin_v.z);
    let t_exit = min(min(tmax_v.x, tmax_v.y), tmax_v.z);
    return vec2<f32>(t_enter, t_exit);
}

// Returns vec2(liquid_density, ice_density) in [0..1]
fn sample_cloud_density(p: vec3<f32>, domain_xy: f32, z_base: f32, z_top: f32) -> vec2<f32> {
    let half = domain_xy * 0.5;
    let u_x = (p.x + half) / domain_xy;
    let u_y = (-p.z + half) / domain_xy;
    if (u_x <= 0.005 || u_x >= 0.995 || u_y <= 0.005 || u_y >= 0.995 || p.y <= z_base || p.y >= z_top) {
        return vec2<f32>(0.0);
    }

    // Soft horizontal domain edge taper so clouds never show hard box walls
    let edge = smoothstep(0.0, 0.14, min(min(u_x, 1.0 - u_x), min(u_y, 1.0 - u_y)));
    let s_z = alt_to_s(p.y, z_base, z_top);
    let vol = textureSampleLevel(t_cloud_vol, s_linear, vec3<f32>(u_x, u_y, s_z), 0.0);

    let liq_raw = vol.r;
    let ice_raw = vol.g;
    if (liq_raw + ice_raw < 0.025) {
        return vec2<f32>(0.0);
    }

    // Advected 3D Worley/Perlin detail erosion for billowy cumulus & feathery cirrus
    let drift = vec3<f32>(u.wind_storm.x, 0.0, -u.wind_storm.y) * (u.camera_pos.w * 2.5);
    let det_coord = (p + drift) * vec3<f32>(0.00028, 0.00052, 0.00028);
    let det = textureSampleLevel(t_detail_noise, s_repeat, det_coord, 0.0);
    let fbm = det.r * 0.60 + det.g * 0.28 + det.b * 0.12;

    let liq = max(0.0, liq_raw - (1.0 - fbm) * 0.30 * (1.0 - liq_raw * 0.55)) * edge;
    let ice = max(0.0, ice_raw - (1.0 - det.g) * 0.26) * edge;
    return vec2<f32>(liq, ice);
}

@fragment
fn fs_raymarch(in: VsOut) -> @location(0) vec4<f32> {
    let domain_xy = u.ray_params.y;
    let z_base = u.ray_params.z;
    let z_top = u.ray_params.w;
    if (domain_xy < 500.0) {
        return vec4<f32>(0.0);
    }

    // Reconstruct world ray
    let ndc = vec2<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
    let p_near_h = u.inv_view_proj * vec4<f32>(ndc, 0.0, 1.0);
    let p_far_h = u.inv_view_proj * vec4<f32>(ndc, 1.0, 1.0);
    let p_near = p_near_h.xyz / p_near_h.w;
    let p_far = p_far_h.xyz / p_far_h.w;
    let ro = u.camera_pos.xyz;
    let rd = normalize(p_far - p_near);

    // Sample hardware terrain depth at full-res 2x coordinate (taking max distance across 2x2 neighborhood?
    // Actually use center pixel so sharp ridge silhouettes never bleed!)
    let d_dims = textureDimensions(t_depth, 0);
    let d_coord = clamp(
        vec2<i32>(in.uv * vec2<f32>(d_dims)),
        vec2<i32>(0),
        vec2<i32>(d_dims) - vec2<i32>(1),
    );
    let hw_depth = textureLoad(t_depth, d_coord, 0);
    var max_dist = 42000.0;
    if (hw_depth < 0.99992) {
        let hit_h = u.inv_view_proj * vec4<f32>(ndc, hw_depth, 1.0);
        let hit_world = hit_h.xyz / hit_h.w;
        max_dist = length(hit_world - ro);
    }

    let half = domain_xy * 0.5;
    let bmin = vec3<f32>(-half, z_base, -half);
    let bmax = vec3<f32>(half, z_top, half);
    let hit_box = intersect_aabb(ro, rd, bmin, bmax);
    let t_start = max(hit_box.x, 90.0);
    let t_end = min(hit_box.y, max_dist);
    if (t_end <= t_start + 40.0) {
        return vec4<f32>(0.0);
    }

    let sun_dir = normalize(u.sun_dir.xyz);
    let sun_el = u.sun_dir.w;
    let golden = smoothstep(22.0, 2.0, sun_el);
    let day_fac = smoothstep(-5.5, 2.5, sun_el);
    let storm = u.wind_storm.z;
    let cos_th = dot(rd, sun_dir);
    let phase = mix(hg_phase(cos_th, -0.22), hg_phase(cos_th, 0.62), 0.72);

    // Live CorridorRadiativeLut + solar palette
    var sun_col = mix(vec3<f32>(1.0, 0.95, 0.88), vec3<f32>(1.0, 0.52, 0.20), golden);
    let beam_tint = mix(vec3<f32>(1.0), clamp(u.sun_beam_rgb.rgb * 1.4, vec3<f32>(0.45), vec3<f32>(1.35)), 0.55);
    sun_col *= beam_tint * (1.0 - storm * 0.62) * day_fac;

    let sky_amb_top = mix(vec3<f32>(0.36, 0.50, 0.74), vec3<f32>(0.24, 0.28, 0.42), storm) * (0.14 + 0.86 * day_fac);
    let sky_amb_bot = mix(vec3<f32>(0.18, 0.22, 0.34), vec3<f32>(0.42, 0.26, 0.22), golden * (1.0 - storm * 0.7)) * (0.12 + 0.88 * day_fac);

    let n_steps = 36;
    let dt = (t_end - t_start) / f32(n_steps);
    let jitter = ign(in.clip_pos.xy) * dt;

    var trans = 1.0;
    var accum = vec3<f32>(0.0);

    for (var i = 0; i < n_steps; i = i + 1) {
        if (trans < 0.03) {
            break;
        }
        let t = t_start + (f32(i) + 0.25) * dt + jitter * 0.75;
        if (t >= t_end) {
            break;
        }
        let p = ro + rd * t;
        let dens = sample_cloud_density(p, domain_xy, z_base, z_top);
        let sigma = dens.x * 0.0021 + dens.y * 0.00055;
        if (sigma > 0.00003) {
            // 3-step sun-direction self-shadowing (Beer-Lambert + multi-scatter powder approximation)
            var sun_od = 0.0;
            for (var s = 1; s <= 3; s = s + 1) {
                let sd = f32(s) * 260.0;
                let sp = p + sun_dir * sd;
                let sdens = sample_cloud_density(sp, domain_xy, z_base, z_top);
                sun_od += (sdens.x * 0.0020 + sdens.y * 0.0005) * 260.0;
            }
            let beer = exp(-sun_od);
            let multi_scatter = exp(-sun_od * 0.28) * 0.48;
            let powder = 1.0 - 0.55 * exp(-sigma * dt * 2.4);
            let sun_vis = max(beer, multi_scatter) * powder;

            // Height-based ambient gradient + warm sunset underside bounce
            let h_frac = clamp((p.y - z_base) / max(z_top - z_base, 1000.0), 0.0, 1.0);
            var amb = mix(sky_amb_bot, sky_amb_top, smoothstep(0.05, 0.70, h_frac));

            // Optional CorridorRadiativeLut alpenglow fire on mid/high clouds!
            var lut_boost = vec3<f32>(1.0);
            if (u.render_flags.w > 0.5 && p.y > 2200.0) {
                let sun_az = atan2(sun_dir.x, -sun_dir.z);
                let lut_u = fract(sun_az / 6.2831853 + 1.0);
                let lut_v = clamp(p.y / 12000.0, 0.02, 0.98);
                let ls = textureSampleLevel(t_corridor_lut, s_linear, vec2<f32>(lut_u, lut_v), 0.0);
                lut_boost = mix(vec3<f32>(1.0), clamp(ls.rgb * 1.6, vec3<f32>(0.5), vec3<f32>(1.6)), 0.48);
            }

            let lit = sun_col * lut_boost * sun_vis * (0.45 + 3.8 * phase) + amb * (0.72 + 0.28 * dens.y);
            let step_trans = exp(-sigma * dt);
            let scatter = lit * (1.0 - step_trans);
            accum += trans * scatter;
            trans *= step_trans;
        }
    }

    let raw_alpha = clamp(1.0 - trans, 0.0, 1.0);
    let alpha = clamp(raw_alpha * 0.90, 0.0, 0.90);
    if (alpha < 0.004) {
        return vec4<f32>(0.0);
    }
    // Unpremultiply so straight-alpha ALPHA_BLENDING composites without dark fringes!
    let straight_rad = accum / max(raw_alpha, 0.004);
    // Filmic tone-map & linear -> sRGB encode matching terrain.wgsl / sky.wgsl
    let mapped = straight_rad / (vec3<f32>(1.0) + straight_rad * 0.72);
    let srgb = pow(clamp(mapped, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
    return vec4<f32>(srgb, alpha);
}
