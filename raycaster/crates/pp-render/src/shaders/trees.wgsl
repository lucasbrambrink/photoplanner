// GPU-Instanced 3D Multi-Tier Alpine Conifer Forest Shader (v4 — O(1) Compute Shadow Map!)
// Uses single bilinear lookup into precomputed 96-step shadow map -> ~10x faster tree shading!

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
@group(0) @binding(1) var t_shadow: texture_2d<f32>;
@group(0) @binding(2) var s_linear: sampler;

struct VsIn {
    @location(0) local_pos: vec3<f32>,
    @location(1) local_normal: vec3<f32>,
    @location(2) foliage_ao: f32,
    @location(3) snow_mask: f32,
    @location(4) inst_pos: vec3<f32>,
    @location(5) inst_height: f32,
    @location(6) inst_params: vec4<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) foliage_ao: f32,
    @location(3) snow_mask: f32,
    @location(4) hue_jitter: f32,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    let h = in.inst_height;
    let w = h * in.inst_params.y;
    let rot = in.inst_params.x;
    let c = cos(rot);
    let s = sin(rot);

    let wind_t = u.camera_pos.w * 1.8 + in.inst_pos.x * 0.04 + in.inst_pos.z * 0.03;
    let sway_amt = sin(wind_t) * 0.055 * in.local_pos.y * in.local_pos.y;
    let sway = vec3<f32>(u.wind_storm.x * sway_amt, 0.0, -u.wind_storm.y * sway_amt);

    let rx = in.local_pos.x * c - in.local_pos.z * s;
    let rz = in.local_pos.x * s + in.local_pos.z * c;
    let world_pos = in.inst_pos + vec3<f32>(rx * w, in.local_pos.y * h, rz * w) + sway;

    let nx = in.local_normal.x * c - in.local_normal.z * s;
    let nz = in.local_normal.x * s + in.local_normal.z * c;
    let world_normal = normalize(vec3<f32>(nx, in.local_normal.y, nz));

    var out: VsOut;
    out.world_pos = world_pos;
    out.world_normal = world_normal;
    out.foliage_ao = in.foliage_ao;
    out.snow_mask = in.snow_mask;
    out.hue_jitter = in.inst_params.z;
    out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    return out;
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    return pow(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let cam_dist = length(u.camera_pos.xyz - in.world_pos);
    if (cam_dist > 11500.0) {
        discard;
    }

    let sun_dir = normalize(u.sun_dir.xyz);
    let sun_el = u.sun_dir.w;
    let day_fac = smoothstep(-3.5, 5.5, sun_el);
    let low_sun_dim = smoothstep(-2.0, 14.0, sun_el);
    let golden = smoothstep(-2.0, 3.0, sun_el) * (1.0 - smoothstep(9.0, 22.0, sun_el));
    let storm = u.wind_storm.z;
    let beam_trans = u.sun_beam_rgb.w;
    let wetness = u.weather_a.w;
    let precip_amt = max(u.weather_a.x, u.weather_a.y);
    let low_mid_cld = clamp(u.weather_b.x * 0.88 + u.weather_b.y * 0.72, 0.0, 1.0);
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
    let warm_beam_fac = golden * clamp(beam_trans * 1.25, 0.0, 1.0) * (1.0 - overcast_scatter * 0.92);

    let bark_col = vec3<f32>(0.052, 0.036, 0.024);
    let pine_base = vec3<f32>(0.024 + in.hue_jitter * 0.014, 0.068 + in.hue_jitter * 0.020, 0.030);
    let is_foliage = step(0.05, in.foliage_ao);
    var albedo = mix(bark_col, pine_base * (0.45 + 0.72 * in.foliage_ao), is_foliage);
    albedo *= mix(1.0, 0.65, wetness);

    let snow_line = u.weather_a.z;
    let snow_int = u.weather_a.y;
    let snow_amt = clamp(
        (smoothstep(snow_line - 220.0 - snow_int * 380.0, snow_line + 200.0, in.world_pos.y) + snow_int * 0.58)
            * in.snow_mask
            * u.weather_b.w
            * 1.25,
        0.0,
        0.85,
    );
    albedo = mix(albedo, vec3<f32>(0.76, 0.82, 0.90), snow_amt);

    // O(1) lookup into precomputed 96-step compute shadow map!
    let span = u.terrain_params.x;
    let half = span * 0.5;
    let s_uv = clamp(vec2<f32>((in.world_pos.x + half) / span, (-in.world_pos.z + half) / span), vec2<f32>(0.002), vec2<f32>(0.998));
    let shadow = textureSample(t_shadow, s_linear, s_uv).r;

    let N = normalize(in.world_normal);
    let ndotl = max(dot(N, sun_dir), 0.0);
    let view_dir = normalize(u.camera_pos.xyz - in.world_pos);
    let backlit = pow(max(dot(-view_dir, sun_dir), 0.0), 3.2);
    let rim = backlit * is_foliage * (0.28 + 0.42 * in.foliage_ao) * (1.0 + 0.65 * warm_beam_fac);

    let sun_col = mix(vec3<f32>(1.0, 0.95, 0.86), vec3<f32>(1.0, 0.54, 0.19), warm_beam_fac * 0.86);
    let direct_str = (2.58 + 0.45 * golden) * collimated_beam * day_fac;
    let direct = sun_col * (ndotl + rim) * shadow * direct_str;

    let shadow_depth = clamp(u.render_flags.y, 0.6, 1.6);
    let storm_dome = mix(
        vec3<f32>(0.32, 0.37, 0.46),
        vec3<f32>(0.21, 0.25, 0.34),
        clamp(precip_amt * 0.85 + (1.0 - low_sun_dim) * 0.45, 0.0, 1.0),
    );
    let umbra_tint = mix(vec3<f32>(0.11, 0.18, 0.36), storm_dome, overcast_scatter);
    let clear_amb = (0.13 / shadow_depth) * (0.14 + 0.86 * day_fac);
    let overcast_amb = mix(0.68, 0.44, clamp(precip_amt * 0.72 + (1.0 - low_sun_dim) * 0.50, 0.0, 1.0))
        * (0.12 + 0.88 * day_fac);
    let ambient = umbra_tint * (0.18 + 0.34 * in.foliage_ao) * mix(clear_amb, overcast_amb, overcast_scatter);

    var color = albedo * (ambient + direct);
    let sharp_sh = (1.0 - shadow) * clamp(collimated_beam * 1.35, 0.0, 1.0) * day_fac;
    color *= mix(1.0, 0.58, sharp_sh);

    let fog_dens = u.fog_params.z;
    if (fog_dens > 0.02) {
        let in_fog = smoothstep(u.fog_params.y + 95.0, u.fog_params.y - 85.0, in.world_pos.y)
            * smoothstep(u.fog_params.x - 180.0, u.fog_params.x + 40.0, in.world_pos.y);
        let fog_col = mix(vec3<f32>(0.14, 0.18, 0.24) * (0.22 + 0.78 * day_fac), vec3<f32>(0.88, 0.54, 0.30), warm_beam_fac * 0.60 * shadow);
        color = mix(color, fog_col, clamp(in_fog * fog_dens * 0.85, 0.0, 0.90));
    }

    let ray_dir = normalize(in.world_pos - u.camera_pos.xyz);
    let sun_az_align = clamp(dot(normalize(ray_dir.xz + vec2<f32>(1e-5)), normalize(sun_dir.xz + vec2<f32>(1e-5))) * 0.5 + 0.5, 0.0, 1.0);
    let haze_k = (0.000014 + u.fog_params.w * 0.000062 + overcast_scatter * 0.000024 + u.weather_a.x * 0.000022 + u.weather_a.y * 0.000032);
    let haze = 1.0 - exp(-cam_dist * haze_k);
    let haze_clear = mix(vec3<f32>(0.34, 0.48, 0.72), vec3<f32>(0.96, 0.52, 0.22), warm_beam_fac * (0.28 + 0.72 * pow(sun_az_align, 1.6))) * (0.14 + 0.86 * day_fac);
    let storm_mist = mix(vec3<f32>(0.135, 0.160, 0.205), vec3<f32>(0.082, 0.100, 0.138), clamp(precip_amt * 0.85 + (1.0 - low_sun_dim) * 0.55, 0.0, 1.0))
        * (0.18 + 0.82 * day_fac);
    let haze_col = mix(haze_clear, storm_mist, overcast_scatter * 0.95);
    color = mix(color, haze_col, clamp(haze * mix(0.78, 0.82, overcast_scatter), 0.0, 0.84));

    let mapped = clamp((color * (2.51 * color + 0.03)) / (color * (2.43 * color + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(linear_to_srgb(mapped), 1.0);
}
