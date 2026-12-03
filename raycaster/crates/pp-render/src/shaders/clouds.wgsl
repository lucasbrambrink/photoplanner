// Half-Resolution Depth-Aware Curved-Earth 3D Tropospheric Cloud Raymarcher (`clouds.wgsl`)
//
// Features:
// 1. Exact curved-Earth atmospheric sphere intersection (`0..130 km`, zero horizon seam!).
// 2. Near-Field 3D Navier-Stokes Fluid Core (`t_cloud_vol`) seamlessly merged with the
//    Mid-to-Horizon Tropospheric Corridor Slab (`t_corridor_slab`, 1 km -> 100 km horizon gates!).
// 3. Smooth multi-scale sculptural 3D clouds (zero salt-and-pepper dithering), dramatic backlit
//    silver linings, fiery sunset underlighting through open horizon gates, and brooding
//    textured nimbostratus ceilings during rain & snow storms!

struct SceneUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,      // xyz = eye, w = time_sec
    sun_dir: vec4<f32>,         // xyz = normalized sun dir (+X East, +Y Up, +Z South), w = sun_el_deg
    sun_beam_rgb: vec4<f32>,    // rgb = corridor beam color, w = direct_transmittance
    terrain_params: vec4<f32>,  // x = span_m, y = near_span_m, z = min_elev_m, w = max_elev_m
    weather_a: vec4<f32>,       // x = rain, y = snow, z = snow_line_m, w = wetness
    weather_b: vec4<f32>,       // x = cloud_low, y = cloud_mid, z = cloud_high, w = snow_cover
    fog_params: vec4<f32>,      // x = fog_base, y = fog_top, z = fog_density, w = aod_550
    wind_storm: vec4<f32>,      // x = wind_e, y = wind_n, z = storm_darkening, w = sky_fire
    render_flags: vec4<f32>,    // x = style, y = shadow_depth, z = has_imagery, w = has_corridor_lut
    ray_params: vec4<f32>,      // x = ray_opacity, y = cloud_domain_m, z = cloud_z_base_m, w = cloud_z_top_m
    cloud_params: vec4<f32>,    // x = cloud_base_m, y = cloud_top_m, z = has_corridor_slab, w = slab_max_dist_km
    comp_origin: vec4<f32>,
    comp_forward: vec4<f32>,
    comp_right: vec4<f32>,
    comp_up: vec4<f32>,
    comp_focals: vec4<f32>,
    sky_fire_color: vec4<f32>,  // rgb = SkyDomeFireReport peak fire RGB, w = fire_boost [0..1]
};

// Group 0 for half-res raymarch pass
@group(0) @binding(0) var<uniform> u: SceneUniforms;
@group(0) @binding(1) var t_cloud_vol: texture_3d<f32>;
@group(0) @binding(2) var t_detail_noise: texture_3d<f32>;
@group(0) @binding(3) var t_depth: texture_depth_2d;
@group(0) @binding(4) var t_corridor_lut: texture_2d<f32>;
@group(0) @binding(5) var s_linear: sampler;
@group(0) @binding(6) var s_repeat: sampler;
@group(0) @binding(7) var t_corridor_slab: texture_2d<f32>;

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

const EARTH_RADIUS_M: f32 = 6371000.0;
const SLAB_MAX_ALT_M: f32 = 13000.0;

// Analytical inverse of pp-atmosphere stretched vertical grid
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

// Smooth 2D value noise for crisp large-scale mesoscale cloud banks (zero grid tiling!)
fn hash21(p: vec2<f32>) -> f32 {
    let p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
    let d = dot(p3, p3.yzx + vec3<f32>(33.33));
    return fract((p3.x + p3.y) * d);
}

fn vnoise2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let s = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(hash21(i), hash21(i + vec2<f32>(1.0, 0.0)), s.x),
        mix(hash21(i + vec2<f32>(0.0, 1.0)), hash21(i + vec2<f32>(1.0, 1.0)), s.x),
        s.y,
    );
}

fn fbm2(p_in: vec2<f32>) -> f32 {
    var p = p_in;
    var acc = 0.0;
    var amp = 0.54;
    for (var i = 0; i < 4; i = i + 1) {
        acc += amp * vnoise2(p);
        p = mat2x2<f32>(1.65, 1.18, -1.18, 1.65) * p + vec2<f32>(3.7, 2.1);
        amp *= 0.48;
    }
    return acc;
}

// Curved-Earth true altitude ASL at world position `p`:
// Earth curves downward by `r^2 / (2*R)` so constant-altitude tropospheric layers dip naturally toward the horizon!
fn world_to_curved_asl(p: vec3<f32>) -> f32 {
    let r2 = dot(p.xz, p.xz);
    return p.y + r2 / (2.0 * EARTH_RADIUS_M);
}

// Continuous curved-Earth sphere intersection: solves `|ro + (0,R,0) + rd*t|^2 = (R + alt)^2`
// Returns positive hit distance `t` (or `-1.0` if no forward hit). Zero branch discontinuity at `rd.y == 0`!
fn hit_curved_alt_shell(ro: vec3<f32>, rd: vec3<f32>, alt_m: f32) -> vec2<f32> {
    let oc = ro + vec3<f32>(0.0, EARTH_RADIUS_M, 0.0);
    let rad = EARTH_RADIUS_M + alt_m;
    let b = dot(oc, rd);
    // Numerically stable formulation: `c = |ro|^2 + 2*R*ro.y - 2*R*alt - alt^2`
    let c = dot(ro, ro) + 2.0 * EARTH_RADIUS_M * (ro.y - alt_m) - alt_m * alt_m;
    let disc = b * b - c;
    if (disc < 0.0) {
        return vec2<f32>(-1.0, -1.0);
    }
    let s = sqrt(disc);
    return vec2<f32>(-b - s, -b + s);
}

// Samples the 64x32 tropospheric corridor slab at curved-Earth `(p, z_asl)`.
// Returns vec4(liq_density, ice_density, gate_beam_survival, gate_warmth)
fn sample_corridor_slab(p: vec3<f32>, z_asl: f32, sun_horiz: vec2<f32>) -> vec4<f32> {
    if (u.cloud_params.z < 0.5 || z_asl <= 20.0 || z_asl >= SLAB_MAX_ALT_M) {
        return vec4<f32>(0.0, 0.0, u.sun_beam_rgb.w, 0.35);
    }
    let max_d_km = max(u.cloud_params.w, 40.0);
    let along_sun_km = max(dot(p.xz, sun_horiz), 0.0) * 0.001;
    let radial_km = length(p.xz) * 0.001;
    let eff_d_km = mix(radial_km * 0.72, along_sun_km, 0.65);
    let u_s = sqrt(clamp(eff_d_km / max_d_km, 0.0, 1.0));
    let v_s = clamp(z_asl / SLAB_MAX_ALT_M, 0.0, 1.0);
    return textureSampleLevel(t_corridor_slab, s_linear, vec2<f32>(u_s, v_s), 0.0);
}

// Samples unified 3D tropospheric cloud density at world point `p`:
// Returns vec4(liquid_density, ice_density, gate_survival, gate_warmth)
fn sample_tropospheric_cloud(
    p: vec3<f32>,
    domain_xy: f32,
    z_base: f32,
    z_top: f32,
    sun_horiz: vec2<f32>,
    detail_pass: bool,
) -> vec4<f32> {
    let z_asl = world_to_curved_asl(p);
    if (z_asl < 20.0 || z_asl > 12200.0) {
        return vec4<f32>(0.0, 0.0, 1.0, 0.3);
    }

    let slab = sample_corridor_slab(p, z_asl, sun_horiz);
    var liq_macro = slab.r;
    var ice_macro = slab.g;

    // Near-field 3D Navier-Stokes FluidAtmosphere core (wraps mountain peaks & valley floors!)
    if (domain_xy > 500.0) {
        let half = domain_xy * 0.5;
        let u_x = (p.x + half) / domain_xy;
        let u_y = (-p.z + half) / domain_xy;
        if (u_x > 0.004 && u_x < 0.996 && u_y > 0.004 && u_y < 0.996 && z_asl > z_base && z_asl < z_top) {
            let edge = smoothstep(0.0, 0.22, min(min(u_x, 1.0 - u_x), min(u_y, 1.0 - u_y)));
            let s_z = alt_to_s(z_asl, z_base, z_top);
            let vol = textureSampleLevel(t_cloud_vol, s_linear, vec3<f32>(u_x, u_y, s_z), 0.0);
            // Let near-field fluid dynamics sculpt real orographic structure while honoring solid storm ceilings!
            let active_storm = clamp(max(u.wind_storm.z, max(u.weather_a.x, u.weather_a.y) * 1.4), 0.0, 1.0);
            let storm_floor = max(smoothstep(0.50, 0.88, max(slab.r, slab.g)) * 0.72, active_storm * 0.92);
            liq_macro = mix(liq_macro, max(vol.r, slab.r * storm_floor), edge * 0.65);
            ice_macro = mix(ice_macro, max(vol.g, slab.g * storm_floor), edge * 0.65);
        }
    }

    if (liq_macro + ice_macro < 0.025) {
        return vec4<f32>(0.0, 0.0, slab.b, slab.a);
    }

    let r_horiz = length(p.xz);
    let far_fade = 1.0 - smoothstep(72000.0, 122000.0, r_horiz);

    // Smooth mesoscale cloud banks (8-22 km synoptic waves) + soft 3D Worley billow sculpting!
    // Never uses high-frequency peppery noise so clouds look cinematic, soft, and sculptural.
    let drift = vec3<f32>(u.wind_storm.x, 0.0, -u.wind_storm.y) * (u.camera_pos.w * 2.0);
    let p_adv = p + drift;

    // Distinct mesoscale cloud banks & clear sky corridors via smooth 2D fbm
    let bank_uv = p_adv.xz * 0.000058 + vec2<f32>(z_asl * 0.000045, -z_asl * 0.00003);
    let bank_n = fbm2(bank_uv);
    // Mid-tropospheric altocumulus wave bands (`3.6..6.8 km ASL`) aligned gently with wind shear
    let mid_band = smoothstep(3200.0, 4400.0, z_asl) * (1.0 - smoothstep(6200.0, 7600.0, z_asl));
    let alto_uv = p_adv.xz * vec2<f32>(0.000046, 0.000105) + vec2<f32>(bank_n * 0.42, -bank_n * 0.25);
    let alto_n = fbm2(alto_uv);

    // Soft 3D Worley/Perlin volumetric turret billow
    var billow = bank_n;
    if (detail_pass) {
        let w_scale = select(
            vec3<f32>(0.000085, 0.00022, 0.000085),
            vec3<f32>(0.000055, 0.00018, 0.000095),
            z_asl > 6800.0,
        );
        let w_s = textureSampleLevel(t_detail_noise, s_repeat, p_adv * w_scale, 0.0);
        billow = w_s.r * 0.62 + w_s.g * 0.28 + w_s.b * 0.10;
    }

    let shape = mix(bank_n, alto_n, mid_band * 0.55) * 0.60 + billow * 0.40;

    // Marine fog & overcast nimbostratus ceilings keep continuous unbroken coverage (zero blue holes!)
    let is_fog = smoothstep(u.fog_params.y + 180.0, u.fog_params.y - 60.0, z_asl) * smoothstep(0.25, 0.65, u.fog_params.z);
    let precip_overcast = clamp(max(u.weather_a.x, u.weather_a.y) * 2.2 + smoothstep(0.68, 0.92, u.wind_storm.z), 0.0, 1.0);
    let base_erode = mix(0.68, 0.20, smoothstep(0.25, 0.85, liq_macro));
    let liq_erode_amp = mix(mix(base_erode, 0.07, precip_overcast), 0.09, is_fog);
    let liq_raw = clamp((liq_macro - (1.0 - shape) * liq_erode_amp) / max(1.0 - liq_erode_amp * 0.60, 0.25), 0.0, 1.0);
    // Sculptural contrast curve separates billowy turrets cleanly from open sky
    let liq = smoothstep(0.04, 0.72, liq_raw) * far_fade;

    // Upper-tropospheric cirrus forms sweeping jet-sheared streaks & feathery mares' tails
    let cirrus_uv = p_adv.xz * vec2<f32>(0.000075, 0.000028) + vec2<f32>(bank_n * 0.65, -bank_n * 0.35);
    let cirrus_streak = fbm2(cirrus_uv);
    let ice_shape = mix(shape, cirrus_streak * 0.72 + billow * 0.28, smoothstep(6200.0, 8000.0, z_asl));
    let ice_erode_amp = mix(0.60, 0.25, smoothstep(0.25, 0.88, ice_macro));
    let ice_raw = clamp((ice_macro - (1.0 - ice_shape) * ice_erode_amp) / max(1.0 - ice_erode_amp * 0.58, 0.25), 0.0, 1.0);
    let ice = smoothstep(0.05, 0.76, ice_raw) * far_fade;

    return vec4<f32>(liq, ice, slab.b, slab.a);
}

@fragment
fn fs_raymarch(in: VsOut) -> @location(0) vec4<f32> {
    let domain_xy = u.ray_params.y;
    let z_base = u.ray_params.z;
    let z_top = u.ray_params.w;
    if (domain_xy < 500.0 && u.cloud_params.z < 0.5) {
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

    // Hardware terrain depth for crisp mountain silhouettes cutting through/under clouds
    let d_dims = textureDimensions(t_depth, 0);
    let d_coord = clamp(
        vec2<i32>(in.uv * vec2<f32>(d_dims)),
        vec2<i32>(0),
        vec2<i32>(d_dims) - vec2<i32>(1),
    );
    let hw_depth = textureLoad(t_depth, d_coord, 0);
    var max_dist = 128000.0;
    if (hw_depth < 0.99992) {
        let hit_h = u.inv_view_proj * vec4<f32>(ndc, hw_depth, 1.0);
        let hit_world = hit_h.xyz / hit_h.w;
        max_dist = min(length(hit_world - ro), 128000.0);
    }

    // Continuous curved-Earth tropospheric shell bounds (`[0 .. 12.2 km ASL]`): ZERO horizon seam!
    let top_hit = hit_curved_alt_shell(ro, rd, 12200.0);
    var t_start = 160.0;
    var t_end = max_dist;
    if (top_hit.y > 0.0) {
        t_end = min(t_end, top_hit.y);
    } else {
        return vec4<f32>(0.0);
    }
    // If looking downward toward sea level with no terrain hit, stop cleanly at curved sea-level shell
    let sea_hit = hit_curved_alt_shell(ro, rd, 0.0);
    if (sea_hit.x > 160.0) {
        t_end = min(t_end, sea_hit.x);
    }

    // Tighten start distance smoothly (no rd.y branch!) when camera sits below lowest cloud/fog base
    let has_fog = u.fog_params.z > 0.05;
    let lowest_deck = select(u.cloud_params.x, min(u.cloud_params.x, u.fog_params.x), has_fog);
    if (ro.y < lowest_deck - 240.0) {
        let base_hit = hit_curved_alt_shell(ro, rd, lowest_deck - 220.0);
        if (base_hit.y > t_start && base_hit.y < t_end) {
            t_start = base_hit.y;
        }
    }

    if (t_end <= t_start + 40.0) {
        return vec4<f32>(0.0);
    }

    let sun_dir = normalize(u.sun_dir.xyz);
    let sun_horiz = normalize(sun_dir.xz + vec2<f32>(1e-5, 0.0));
    let sun_el = u.sun_dir.w;
    let golden = smoothstep(20.0, 1.5, sun_el);
    let twilight = smoothstep(-7.0, 1.0, sun_el) * (1.0 - smoothstep(1.0, 6.0, sun_el));
    let day_fac = smoothstep(-5.5, 2.5, sun_el);
    let low_sun_dim = smoothstep(-2.0, 14.0, sun_el);
    let storm = u.wind_storm.z;
    let precip = max(u.weather_a.x, u.weather_a.y);
    let low_mid_cld = clamp(u.weather_b.x * 0.88 + u.weather_b.y * 0.72, 0.0, 1.0);
    let gate_closed = 1.0 - clamp(u.sun_beam_rgb.w * 1.15, 0.0, 1.0);
    let overcast = clamp(
        max(storm, max(precip * 0.88, low_mid_cld * (0.35 + 0.65 * gate_closed))),
        0.0,
        1.0,
    );
    let warm_beam_fac = golden * clamp(u.sun_beam_rgb.w * 1.25, 0.0, 1.0) * (1.0 - overcast * 0.90);
    let cos_th = dot(rd, sun_dir);
    let phase = mix(hg_phase(cos_th, -0.28), hg_phase(cos_th, 0.72), 0.74);

    var base_sun_col = mix(vec3<f32>(1.0, 0.96, 0.90), vec3<f32>(1.0, 0.44, 0.15), warm_beam_fac);
    let beam_tint = mix(vec3<f32>(1.0), clamp(u.sun_beam_rgb.rgb * 1.35, vec3<f32>(0.45), vec3<f32>(1.35)), 0.48);
    base_sun_col *= beam_tint * day_fac * (1.0 - overcast * 0.72);

    // High-contrast volumetric hemisphere shading: luminous sunlit tops vs neutral brooding storm bases!
    let winter_dim = clamp(precip * 0.85 + (1.0 - low_sun_dim) * 0.55, 0.0, 1.0);
    let storm_top_col = mix(vec3<f32>(0.36, 0.375, 0.395), vec3<f32>(0.21, 0.22, 0.235), winter_dim);
    let storm_bot_col = mix(vec3<f32>(0.115, 0.122, 0.132), vec3<f32>(0.072, 0.077, 0.085), winter_dim);
    let sky_amb_top = mix(vec3<f32>(0.48, 0.62, 0.86), storm_top_col, overcast)
        * (0.14 + 0.86 * day_fac);
    let sky_amb_bot = mix(
        mix(vec3<f32>(0.16, 0.21, 0.34), vec3<f32>(0.58, 0.26, 0.18), (warm_beam_fac + twilight * 0.55 * (1.0 - overcast))),
        storm_bot_col,
        overcast,
    ) * (0.12 + 0.88 * day_fac);

    // Horizon aerial perspective color (exact match to sky.wgsl & terrain.wgsl)
    let sun_az_align = clamp(dot(normalize(rd.xz + vec2<f32>(1e-5)), sun_horiz) * 0.5 + 0.5, 0.0, 1.0);
    let horiz_clear = mix(vec3<f32>(0.34, 0.48, 0.72), vec3<f32>(0.96, 0.52, 0.22), warm_beam_fac * (0.28 + 0.72 * pow(sun_az_align, 1.6)));
    let storm_horiz = mix(vec3<f32>(0.215, 0.222, 0.232), vec3<f32>(0.138, 0.144, 0.154), winter_dim) * (0.18 + 0.82 * day_fac);
    let horiz_haze = mix(
        horiz_clear * (0.14 + 0.86 * day_fac),
        storm_horiz,
        smoothstep(0.0, 0.88, overcast),
    );

    // When an elevated 3D orbit camera sits ABOVE the storm cloud base looking DOWN at terrain
    // (`hw_depth < 0.99992`), gently thin the overhead cloud ceiling in front of the mountain
    // (preserving valley fog below `fog_top` at 100% and sky/horizon clouds at 100%!) so the
    // snow-dusted dark terrain stays dramatic and readable instead of a flat grey top-down wall!
    let hit_terrain = hw_depth < 0.99992;
    let cam_above_ceiling = smoothstep(u.cloud_params.x - 100.0, u.cloud_params.x + 650.0, ro.y)
        * smoothstep(-0.02, -0.18, rd.y);

    // 72 adaptive curved-Earth raymarch steps + low-discrepancy R2 jitter (butter-smooth cirrus & billows!)
    let n_steps = 72;
    let span = t_end - t_start;
    let j = fract(ign(in.clip_pos.xy) + 0.38196601 * fract(u.camera_pos.w * 0.1));

    var trans = 1.0;
    var accum = vec3<f32>(0.0);

    for (var i = 0; i < n_steps; i = i + 1) {
        if (trans < 0.015) {
            break;
        }
        let f0 = f32(i) / f32(n_steps);
        let f1 = f32(i + 1) / f32(n_steps);
        let fm = mix(f0, f1, 0.20 + 0.60 * j);
        let t0 = t_start + span * (0.30 * f0 + 0.70 * f0 * f0);
        let t1 = t_start + span * (0.30 * f1 + 0.70 * f1 * f1);
        let t = t_start + span * (0.30 * fm + 0.70 * fm * fm);
        let dt = max(t1 - t0, 16.0);

        let p = ro + rd * t;
        let sample = sample_tropospheric_cloud(p, domain_xy, z_base, z_top, sun_horiz, true);
        // Gentle near-camera clear zone (180..880 m) prevents flat grey soup if camera grazes a cloud base!
        let near_cam_fade = smoothstep(180.0, 880.0, t);
        let p_asl = world_to_curved_asl(p);
        let is_low_fog_layer = select(0.0, smoothstep(u.fog_params.y + 180.0, u.fog_params.y - 40.0, p_asl), has_fog);
        let orbit_cutaway = select(
            1.0,
            mix(1.0, mix(0.16, 1.0, is_low_fog_layer), cam_above_ceiling * smoothstep(u.cloud_params.x - 180.0, u.cloud_params.x + 280.0, p_asl)),
            hit_terrain,
        );
        // Smooth far-horizon fade eliminates any horizontal fog-shelf seam over coastal oceans!
        let far_horizon_fade = 1.0 - smoothstep(55000.0, 118000.0, t) * (0.35 + 0.55 * is_low_fog_layer);
        let liq = sample.x * near_cam_fade * orbit_cutaway * far_horizon_fade;
        let ice = sample.y * near_cam_fade * orbit_cutaway * far_horizon_fade;

        let sigma = liq * 0.0029 + ice * 0.00095;
        if (sigma > 0.000018) {
            // 4-step sun-direction self-shadowing + Wrenninge 2-octave multiple scattering!
            var sun_od = 0.0;
            let step_sun = clamp(dt * 0.68, 210.0, 1050.0);
            for (var s = 1; s <= 4; s = s + 1) {
                let sd = f32(s) * step_sun;
                let sp = p + sun_dir * sd;
                let s_val = sample_tropospheric_cloud(sp, domain_xy, z_base, z_top, sun_horiz, false);
                sun_od += (s_val.x * 0.0029 + s_val.y * 0.0009) * step_sun;
            }
            let beer_oct1 = exp(-sun_od * 1.18);
            let beer_oct2 = exp(-sun_od * 0.34) * 0.52;
            let beer_oct3 = exp(-sun_od * 0.11) * 0.22;
            let powder = 1.0 - 0.56 * exp(-sigma * dt * 2.8);
            // Real upwind 100 km -> ... -> 1 km corridor gate survival (collapses to ~0.04 in closed storms!)
            let gate_surv = mix(0.04, 1.0, sample.z);
            let phase_oct1 = mix(hg_phase(cos_th, -0.26), hg_phase(cos_th, 0.78), 0.78);
            let phase_oct2 = mix(hg_phase(cos_th, -0.14), hg_phase(cos_th, 0.42), 0.65);
            let direct_scatter = (beer_oct1 * (0.45 + 3.9 * phase_oct1)
                + beer_oct2 * (0.52 + 1.8 * phase_oct2)
                + beer_oct3 * 0.48)
                * powder
                * gate_surv;

            let z_asl = p_asl;
            let deck_h = clamp((z_asl - u.cloud_params.x) / max(u.cloud_params.y - u.cloud_params.x, 1400.0), 0.0, 1.0);
            var amb = mix(sky_amb_bot, sky_amb_top, smoothstep(0.06, 0.78, deck_h));

            // Corridor gate spectral warmth + optional 360-deg CorridorRadiativeLut alpenglow
            let gate_warm = sample.w * sample.z * (golden + twilight * 0.85) * (1.0 - overcast * 0.90);
            var fire_tint = mix(vec3<f32>(1.0), vec3<f32>(1.46, 0.62, 0.24), clamp(gate_warm * 0.92, 0.0, 1.0));
            if (u.render_flags.w > 0.5 && z_asl > 2000.0 && overcast < 0.75) {
                let sun_az = atan2(sun_dir.x, -sun_dir.z);
                let lut_u = fract(sun_az / 6.2831853 + 1.0);
                let lut_v = pow(clamp(z_asl / 12500.0, 0.0, 1.0), 1.0 / 1.6);
                let ls = textureSampleLevel(t_corridor_lut, s_linear, vec2<f32>(lut_u, lut_v), 0.0);
                fire_tint *= mix(vec3<f32>(1.0), clamp(ls.rgb * 1.55, vec3<f32>(0.45), vec3<f32>(1.55)), 0.45 * (1.0 - overcast));
            }

            // Fiery sunset/alpenglow underlighting synced to SkyDomeFireReport ONLY when 100 km gate is open!
            let cirrus_fire_boost = smoothstep(6200.0, 9500.0, z_asl) * 0.58;
            let fire_boost = clamp(max(u.wind_storm.w, u.sky_fire_color.w), 0.0, 1.0);
            let fire_rgb = clamp(u.sky_fire_color.rgb, vec3<f32>(0.25), vec3<f32>(1.45));
            let under_fire = ((1.0 - deck_h * 0.82) + cirrus_fire_boost)
                * smoothstep(0.22, 0.90, sample.z)
                * (golden * 0.85 + twilight * 1.05)
                * (1.0 - overcast * 0.95);
            let under_base = mix(vec3<f32>(1.36, 0.48, 0.18), vec3<f32>(1.42, 0.34, 0.24), cirrus_fire_boost);
            let under_col = mix(under_base, fire_rgb * 1.48, clamp(u.sky_fire_color.w * 0.65, 0.0, 0.65))
                * under_fire
                * (0.45 + 0.72 * fire_boost);

            let lit = base_sun_col * fire_tint * direct_scatter
                + amb * (0.76 + 0.24 * ice)
                + under_col;

            // Smooth atmospheric aerial perspective into the distant horizon
            let dist_haze = 1.0 - exp(-t * (0.0000080 + u.fog_params.w * 0.000024 + overcast * 0.000022));
            let shaded = mix(lit, horiz_haze, clamp(dist_haze * 0.86, 0.0, 0.92));

            let step_trans = exp(-sigma * dt);
            accum += trans * shaded * (1.0 - step_trans);
            trans *= step_trans;
        }
    }

    let raw_alpha = clamp(1.0 - trans, 0.0, 1.0);
    let alpha = clamp(raw_alpha * 0.95, 0.0, 0.95);
    if (alpha < 0.004) {
        return vec4<f32>(0.0);
    }
    let straight_rad = max(accum / max(raw_alpha, 0.004), vec3<f32>(0.0));
    // Output premultiplied linear HDR radiance into Rgba16Float so half-res denoising & HDR bloom preserve fiery cloud rims!
    return vec4<f32>(straight_rad * alpha, alpha);
}
