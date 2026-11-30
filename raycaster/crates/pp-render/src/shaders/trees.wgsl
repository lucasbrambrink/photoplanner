// GPU-Instanced 3D Multi-Tier Alpine Conifer Forest Shader (v2 Polished)
// Matches terrain umbra, valley fog sea, snow-dusted canopies, and exact linear->sRGB gamma!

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
@group(0) @binding(1) var t_height: texture_2d<f32>;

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

fn sample_height_m(uv: vec2<f32>) -> f32 {
    let dims = vec2<f32>(textureDimensions(t_height, 0));
    let p = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)) * (dims - vec2<f32>(1.0));
    let i0 = vec2<i32>(floor(p));
    return textureLoad(t_height, i0, 0).r;
}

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

fn fast_terrain_shadow(world_pos: vec3<f32>, sun_dir: vec3<f32>) -> f32 {
    if (sun_dir.y <= 0.005) {
        return 0.0;
    }
    let span = u.terrain_params.x;
    let half = span * 0.5;
    let horiz = vec2<f32>(sun_dir.x, -sun_dir.z);
    let horiz_len = length(horiz);
    if (horiz_len < 1e-4) {
        return 1.0;
    }
    let dir_en = horiz / horiz_len;
    let slope_per_m = sun_dir.y / horiz_len;
    var dist_m = 40.0;
    var step_m = 40.0;
    for (var i = 0; i < 26; i = i + 1) {
        let uv = vec2<f32>((world_pos.x + dir_en.x * dist_m + half) / span, (-world_pos.z + dir_en.y * dist_m + half) / span);
        if (uv.x < 0.005 || uv.x > 0.995 || uv.y < 0.005 || uv.y > 0.995) {
            break;
        }
        let h_s = sample_height_m(uv);
        let ray_z = world_pos.y + slope_per_m * dist_m;
        if (h_s > ray_z + 2.0) {
            return 0.0;
        }
        step_m = min(step_m * 1.18, 520.0);
        dist_m += step_m;
    }
    return 1.0;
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
    let day_fac = smoothstep(-3.5, 5.0, sun_el);
    let golden = smoothstep(-2.0, 3.0, sun_el) * (1.0 - smoothstep(9.0, 22.0, sun_el));
    let storm = u.wind_storm.z;
    let beam_trans = u.sun_beam_rgb.w;
    let wetness = u.weather_a.w;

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

    let N = normalize(in.world_normal);
    let shadow = fast_terrain_shadow(in.world_pos, sun_dir);
    let ndotl = max(dot(N, sun_dir), 0.0);
    let view_dir = normalize(u.camera_pos.xyz - in.world_pos);
    let rim = pow(max(dot(-view_dir, sun_dir), 0.0), 4.0) * is_foliage * 0.35;

    let sun_col = mix(vec3<f32>(1.0, 0.95, 0.86), vec3<f32>(1.0, 0.54, 0.19), golden * 0.86);
    let direct_str = (2.55 + 0.45 * golden) * (0.22 + 0.78 * beam_trans) * (1.0 - storm * 0.78) * day_fac;
    let direct = sun_col * (ndotl + rim) * shadow * direct_str;

    let shadow_depth = clamp(u.render_flags.y, 0.6, 1.6);
    let umbra_tint = mix(vec3<f32>(0.11, 0.18, 0.36), vec3<f32>(0.16, 0.19, 0.24), storm * 0.78);
    let ambient = umbra_tint * (0.16 + 0.28 * in.foliage_ao) * (0.13 / shadow_depth) * (0.14 + 0.86 * day_fac);

    var color = albedo * (ambient + direct);
    color *= mix(1.0, 0.58, (1.0 - shadow) * (1.0 - storm * 0.72) * day_fac);

    // Match valley fog sea cleanly (using both fog_base and fog_top)
    let fog_dens = u.fog_params.z;
    if (fog_dens > 0.02) {
        let in_fog = smoothstep(u.fog_params.y + 95.0, u.fog_params.y - 85.0, in.world_pos.y)
            * smoothstep(u.fog_params.x - 180.0, u.fog_params.x + 40.0, in.world_pos.y);
        let fog_col = mix(vec3<f32>(0.22, 0.27, 0.36) * (0.25 + 0.75 * day_fac), vec3<f32>(0.88, 0.54, 0.30), golden * 0.60 * shadow * (1.0 - storm * 0.88));
        color = mix(color, fog_col, clamp(in_fog * fog_dens * 0.85, 0.0, 0.90));
    }

    let ray_dir = normalize(in.world_pos - u.camera_pos.xyz);
    let sun_az_align = clamp(dot(normalize(ray_dir.xz + vec2<f32>(1e-5)), normalize(sun_dir.xz + vec2<f32>(1e-5))) * 0.5 + 0.5, 0.0, 1.0);
    let haze_k = (0.000014 + u.fog_params.w * 0.000072 + storm * 0.000052 + u.weather_a.x * 0.000032 + u.weather_a.y * 0.000045);
    let haze = 1.0 - exp(-cam_dist * haze_k);
    let haze_clear = mix(vec3<f32>(0.34, 0.48, 0.72), vec3<f32>(0.96, 0.52, 0.22), golden * (0.28 + 0.72 * pow(sun_az_align, 1.6))) * (0.14 + 0.86 * day_fac);
    let haze_col = mix(haze_clear, vec3<f32>(0.135, 0.160, 0.205) * (0.28 + 0.72 * day_fac), storm * 0.90);
    color = mix(color, haze_col, clamp(haze * 0.78, 0.0, 0.85));

    let mapped = clamp((color * (2.51 * color + 0.03)) / (color * (2.43 * color + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(linear_to_srgb(mapped), 1.0);
}
