// Photorealistic Rayleigh + Mie Atmospheric Sky Dome, Alpine Cobalt Zenith,
// Directional Solar Golden-Hour Glow, Sculpted Volumetric-Feel Clouds & Exact sRGB Encoding.

struct SceneUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    sun_dir: vec4<f32>,
    sun_beam_rgb: vec4<f32>,
    terrain_params: vec4<f32>,
    weather_a: vec4<f32>,
    weather_b: vec4<f32>,
    fog_params: vec4<f32>,
    wind_storm: vec4<f32>,
    render_flags: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SceneUniforms;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    var out: VsOut;
    out.ndc = pos[vid];
    out.clip_pos = vec4<f32>(pos[vid], 0.9999, 1.0);
    return out;
}

fn hash21(p: vec2<f32>) -> f32 {
    let h = dot(p, vec2<f32>(127.1, 311.7));
    return fract(sin(h) * 43758.5453123);
}

fn noise2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let s = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(hash21(i), hash21(i + vec2<f32>(1.0, 0.0)), s.x),
        mix(hash21(i + vec2<f32>(0.0, 1.0)), hash21(i + vec2<f32>(1.0, 1.0)), s.x),
        s.y,
    );
}

fn fbm(p_in: vec2<f32>) -> f32 {
    var p = p_in;
    var acc = 0.0;
    var amp = 0.52;
    for (var i = 0; i < 5; i = i + 1) {
        acc += amp * noise2(p);
        p = mat2x2<f32>(1.62, 1.22, -1.22, 1.62) * p + vec2<f32>(4.1, 2.7);
        amp *= 0.50;
    }
    return acc;
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    return pow(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let far_clip = u.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0);
    let world_far = far_clip.xyz / far_clip.w;
    let dir = normalize(world_far - u.camera_pos.xyz);

    let sun_dir = normalize(u.sun_dir.xyz);
    let sun_el = u.sun_dir.w;
    let golden = smoothstep(-4.0, 2.5, sun_el) * (1.0 - smoothstep(8.0, 20.0, sun_el));
    let twilight = smoothstep(-9.0, -1.0, sun_el) * (1.0 - smoothstep(0.5, 5.5, sun_el));
    let day_fac = smoothstep(-4.5, 6.5, sun_el);
    let storm = u.wind_storm.z;
    let fire = u.wind_storm.w;

    let up = max(dir.y, 0.0);
    let cos_sun = max(dot(dir, sun_dir), 0.0);
    // Azimuthal alignment with sun (keeps golden warmth concentrated toward the sun, cool cobalt opposite!)
    let sun_az_align = clamp(dot(normalize(dir.xz + vec2<f32>(1e-5)), normalize(sun_dir.xz + vec2<f32>(1e-5))) * 0.5 + 0.5, 0.0, 1.0);

    // Rich deep alpine cobalt zenith (never washes into flat muddy pink!)
    let zenith_day = vec3<f32>(0.045, 0.145, 0.42);
    let zenith_gold = vec3<f32>(0.032, 0.095, 0.30);
    let zenith_night = vec3<f32>(0.008, 0.015, 0.042);
    var zenith = mix(zenith_night, mix(zenith_day, zenith_gold, golden * 0.65 + twilight * 0.8), day_fac);

    // Horizon transitions smoothly from cool misty blue away from sun -> luminous peach-gold near sun
    let horiz_cool = vec3<f32>(0.34, 0.48, 0.72);
    let horiz_warm = mix(vec3<f32>(0.96, 0.52, 0.22), vec3<f32>(1.00, 0.36, 0.18), fire * 0.7);
    let horiz_day_gold = mix(horiz_cool, horiz_warm, golden * (0.28 + 0.72 * pow(sun_az_align, 1.6)));
    let horiz_twi = mix(vec3<f32>(0.18, 0.16, 0.34), vec3<f32>(0.62, 0.22, 0.28), sun_az_align);
    var horizon = mix(vec3<f32>(0.02, 0.03, 0.06), horiz_day_gold, day_fac);
    horizon = mix(horizon, horiz_twi, twilight * 0.65);

    // Storm sky turns deep dramatic brooding slate-blue
    let storm_zenith = vec3<f32>(0.045, 0.062, 0.095) * (0.25 + 0.75 * day_fac);
    let storm_horiz = vec3<f32>(0.135, 0.160, 0.205) * (0.28 + 0.72 * day_fac);
    zenith = mix(zenith, storm_zenith, storm * 0.88);
    horizon = mix(horizon, storm_horiz, storm * 0.90);

    // Crisp Rayleigh horizon curve: concentrates warm band low near horizon, preserves cobalt overhead
    let h_curve = pow(1.0 - up, 4.4);
    var sky = mix(zenith, horizon, h_curve);

    // Subtle Belt of Venus rose-lavender glow low on the anti-solar horizon during golden hour
    let anti_sun = clamp(1.0 - sun_az_align, 0.0, 1.0);
    let venus_band = smoothstep(0.0, 0.08, up) * (1.0 - smoothstep(0.08, 0.28, up)) * pow(anti_sun, 1.5);
    sky += vec3<f32>(0.34, 0.14, 0.24) * venus_band * (golden * 0.38 + twilight * 0.55) * (1.0 - storm * 0.88);

    // Mie forward-scattering solar aureole & crisp sun disc
    let mie_wide = pow(cos_sun, 6.0) * (0.24 + 0.52 * golden) * (1.0 - storm * 0.82);
    let mie_core = pow(cos_sun, 128.0) * 1.15 * (1.0 - storm * 0.92);
    let sun_disc = smoothstep(0.99978, 0.99993, dot(dir, sun_dir)) * 6.0 * (1.0 - storm * 0.96) * u.sun_beam_rgb.w;
    let sun_col = mix(vec3<f32>(1.0, 0.95, 0.85), vec3<f32>(1.0, 0.56, 0.18), golden * 0.88 + twilight * 0.9);
    sky += sun_col * (mie_wide * 0.55 + mie_core * 0.88 + sun_disc) * day_fac;

    // Multi-layer high cirrus + mid altocumulus clouds lit dramatically from below!
    if (dir.y > 0.006) {
        let wind_drift = vec2<f32>(u.wind_storm.x, -u.wind_storm.y) * u.camera_pos.w * 0.00018;
        let inv_y = 1.0 / (dir.y + 0.065);
        let horiz_fade = smoothstep(0.006, 0.14, dir.y);

        // High cirrus mares' tails catching fiery alpenglow
        let c_high = u.weather_b.z;
        if (c_high > 0.03) {
            let p_hi = dir.xz * inv_y * 1.25 + wind_drift * 1.8;
            let warp = fbm(p_hi * 1.3);
            let streak = fbm(p_hi * vec2<f32>(2.1, 0.72) + vec2<f32>(warp * 0.85, -warp * 0.35));
            let mask_hi = smoothstep(0.66 - c_high * 0.42, 0.86 - c_high * 0.22, streak) * horiz_fade;
            let lit_hi = mix(
                vec3<f32>(0.90, 0.93, 0.98) * (0.25 + 0.75 * day_fac),
                mix(vec3<f32>(1.0, 0.58, 0.24), vec3<f32>(1.0, 0.28, 0.22), fire * 0.70 + twilight * 0.55),
                clamp(golden * 0.90 + twilight * 0.90, 0.0, 1.0),
            );
            let final_hi = mix(lit_hi, vec3<f32>(0.16, 0.19, 0.24) * (0.35 + 0.65 * day_fac), storm * 0.84);
            sky = mix(sky, final_hi, mask_hi * 0.74);
        }

        // Mid/Low sculpted altocumulus & storm cloud deck
        let c_mid = max(u.weather_b.y, u.weather_b.x * 0.88);
        if (c_mid > 0.03 || storm > 0.12) {
            let cov = clamp(max(c_mid, storm * 0.96), 0.0, 1.0);
            let p_mid = dir.xz * inv_y * 0.76 + wind_drift * 0.9 + vec2<f32>(3.4, -1.9);
            let n_base = fbm(p_mid);
            let n_detail = fbm(p_mid * 2.8 + vec2<f32>(n_base * 0.85));
            let density = smoothstep(0.64 - cov * 0.50, 0.90 - cov * 0.30, n_base * 0.70 + n_detail * 0.30) * horiz_fade;

            let under_glow = (0.30 + 0.70 * pow(cos_sun, 2.0)) * (1.0 - storm * 0.85);
            let base_dark = mix(vec3<f32>(0.14, 0.18, 0.28), vec3<f32>(0.065, 0.082, 0.115), storm) * (0.22 + 0.78 * day_fac);
            let base_lit = mix(
                vec3<f32>(0.90, 0.93, 0.98) * (0.35 + 0.65 * day_fac),
                mix(vec3<f32>(1.0, 0.62, 0.26), vec3<f32>(1.0, 0.30, 0.18), fire * 0.60),
                clamp(golden * 0.92 + twilight * 0.75, 0.0, 1.0),
            );
            let cloud_col = mix(base_dark, base_lit, clamp(under_glow * (1.0 - n_detail * 0.42), 0.0, 1.0));
            sky = mix(sky, cloud_col, density * (0.70 + 0.28 * storm));
        }
    } else {
        // Below horizon smoothly continues the horizon color (exact match to terrain ocean edge fade)
        sky = horizon;
    }

    // Filmic ACES tonemap + exact linear->sRGB gamma encode
    let mapped = clamp((sky * (2.51 * sky + 0.03)) / (sky * (2.43 * sky + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(linear_to_srgb(mapped), 1.0);
}
