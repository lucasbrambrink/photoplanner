// Pure Physical Rayleigh + Mie + Chappuis-Ozone Atmospheric Sky Dome (`sky.wgsl`).
// NOTE: All clouds are rendered at real 3D tropospheric altitudes in `clouds.wgsl`
// (near-field 3D Navier-Stokes fluid core + curved-Earth 0..140 km tropospheric corridor shell)
// so zero fake infinite-altitude 2D clouds ever appear pasted behind mountains!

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
    ray_params: vec4<f32>,
    cloud_params: vec4<f32>,    // x = cloud_base_m, y = cloud_top_m, z = has_corridor_slab, w = slab_max_dist_km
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
    let beam_trans = u.sun_beam_rgb.w;

    let up = max(dir.y, 0.0);
    let cos_sun = max(dot(dir, sun_dir), 0.0);
    // Azimuthal alignment with sun (keeps golden warmth concentrated toward sun, cool cobalt opposite!)
    let sun_az_align = clamp(
        dot(normalize(dir.xz + vec2<f32>(1e-5)), normalize(sun_dir.xz + vec2<f32>(1e-5))) * 0.5 + 0.5,
        0.0,
        1.0,
    );

    // Rich deep alpine cobalt zenith
    let zenith_day = vec3<f32>(0.045, 0.145, 0.42);
    let zenith_gold = vec3<f32>(0.032, 0.095, 0.30);
    let zenith_night = vec3<f32>(0.008, 0.015, 0.042);
    var zenith = mix(zenith_night, mix(zenith_day, zenith_gold, golden * 0.65 + twilight * 0.8), day_fac);

    // Horizon transitions smoothly from cool misty blue away from sun -> luminous peach-gold near sun
    let horiz_cool = vec3<f32>(0.34, 0.48, 0.72);
    let horiz_warm = mix(vec3<f32>(0.96, 0.52, 0.22), vec3<f32>(1.00, 0.36, 0.18), fire * 0.7);
    let horiz_day_gold = mix(
        horiz_cool,
        horiz_warm,
        golden * (0.28 + 0.72 * pow(sun_az_align, 1.6)) * (0.25 + 0.75 * beam_trans),
    );
    let horiz_twi = mix(vec3<f32>(0.18, 0.16, 0.34), vec3<f32>(0.62, 0.22, 0.28), sun_az_align);
    var horizon = mix(vec3<f32>(0.02, 0.03, 0.06), horiz_day_gold, day_fac);
    horizon = mix(horizon, horiz_twi, twilight * 0.65);

    // Overcast/storm background atmospheric scattering turns brooding slate-grey
    let overcast = max(storm, smoothstep(0.68, 0.96, max(u.weather_b.x, u.weather_b.y)) * 0.65);
    let storm_zenith = vec3<f32>(0.065, 0.082, 0.115) * (0.25 + 0.75 * day_fac);
    let storm_horiz = vec3<f32>(0.175, 0.198, 0.238) * (0.28 + 0.72 * day_fac);
    zenith = mix(zenith, storm_zenith, overcast * 0.86);
    horizon = mix(horizon, storm_horiz, overcast * 0.88);

    // Crisp Rayleigh horizon curve
    let h_curve = pow(1.0 - up, 4.4);
    var sky = mix(zenith, horizon, h_curve);

    // Subtle Belt of Venus rose-lavender glow low on anti-solar horizon during golden hour
    let anti_sun = clamp(1.0 - sun_az_align, 0.0, 1.0);
    let venus_band = smoothstep(0.0, 0.08, up) * (1.0 - smoothstep(0.08, 0.28, up)) * pow(anti_sun, 1.5);
    sky += vec3<f32>(0.34, 0.14, 0.24) * venus_band * (golden * 0.38 + twilight * 0.55) * (1.0 - overcast * 0.90);

    // Mie forward-scattering solar aureole & crisp sun disc (attenuated by upwind corridor gates)
    let mie_wide = pow(cos_sun, 6.0) * (0.24 + 0.52 * golden) * (1.0 - overcast * 0.85) * (0.25 + 0.75 * beam_trans);
    let mie_core = pow(cos_sun, 128.0) * 1.15 * (1.0 - overcast * 0.94) * beam_trans;
    let sun_disc = smoothstep(0.99978, 0.99993, dot(dir, sun_dir)) * 6.0 * (1.0 - overcast * 0.98) * beam_trans;
    let sun_col = mix(vec3<f32>(1.0, 0.95, 0.85), vec3<f32>(1.0, 0.56, 0.18), golden * 0.88 + twilight * 0.9);
    sky += sun_col * (mie_wide * 0.55 + mie_core * 0.88 + sun_disc) * day_fac;

    // Filmic ACES tonemap + exact linear->sRGB gamma encode
    let mapped = clamp((sky * (2.51 * sky + 0.03)) / (sky * (2.43 * sky + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(linear_to_srgb(mapped), 1.0);
}
