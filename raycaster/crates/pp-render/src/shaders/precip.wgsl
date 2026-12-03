// Refined Camera-Centered 3D GPU Rain Streaks & Soft Multi-Scale Snowflakes Shader (v2 Polished)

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
    cloud_params: vec4<f32>,    // x = cloud_base_m, y = cloud_top_m, z = has_slab, w = max_dist_km
};

@group(0) @binding(0) var<uniform> u: SceneUniforms;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) quad_uv: vec2<f32>,
    @location(1) kind_alpha: vec2<f32>,
};

fn hash11(n: f32) -> f32 {
    return fract(sin(n * 127.1 + 311.7) * 43758.5453123);
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VsOut {
    let rain_int = u.weather_a.x;
    let snow_int = u.weather_a.y;
    let total_int = max(rain_int, snow_int);
    var out: VsOut;

    let fi = f32(iid);
    let r0 = hash11(fi * 1.13 + 0.7);
    let r1 = hash11(fi * 2.41 + 11.3);
    let r2 = hash11(fi * 3.77 + 29.1);
    let r3 = hash11(fi * 5.03 + 53.9);

    if (total_int < 0.03 || r3 > total_int) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.quad_uv = vec2<f32>(0.0);
        out.kind_alpha = vec2<f32>(0.0);
        return out;
    }

    let is_snow = select(0.0, 1.0, snow_int > rain_int || (snow_int > 0.1 && r2 < snow_int / max(rain_int + snow_int, 0.01)));
    let box_xz = select(115.0, 130.0, is_snow > 0.5);
    let box_y = select(70.0, 82.0, is_snow > 0.5);

    let t = u.camera_pos.w;
    let fall_speed = select(24.0 + r0 * 10.0, 2.2 + r0 * 1.8, is_snow > 0.5);
    let wind_e = u.wind_storm.x * select(0.50, 0.42, is_snow > 0.5);
    let wind_s = -u.wind_storm.y * select(0.50, 0.42, is_snow > 0.5);

    let swirl_x = select(0.0, sin(t * 1.8 + fi * 0.7) * 2.2, is_snow > 0.5);
    let swirl_z = select(0.0, cos(t * 1.4 + fi * 1.1) * 2.2, is_snow > 0.5);

    let base_x = r0 * box_xz + wind_e * t + swirl_x;
    let base_y = r1 * box_y - fall_speed * t;
    let base_z = r2 * box_xz + wind_s * t + swirl_z;

    let rel_x = fract((base_x - u.camera_pos.x) / box_xz) * box_xz - box_xz * 0.5;
    let rel_y = fract((base_y - u.camera_pos.y) / box_y) * box_y - box_y * 0.5;
    let rel_z = fract((base_z - u.camera_pos.z) / box_xz) * box_xz - box_xz * 0.5;
    let center = u.camera_pos.xyz + vec3<f32>(rel_x, rel_y, rel_z);

    // Physical cloud-base ceiling: rain & snow ONLY exist inside/below the nimbostratus cloud base!
    // If the camera orbits above the cloud deck, particles vanish cleanly instead of falling from clear sky.
    let cloud_ceiling_m = u.cloud_params.x + 260.0;
    let below_cloud = select(
        1.0,
        1.0 - smoothstep(cloud_ceiling_m - 180.0, cloud_ceiling_m + 140.0, center.y),
        u.cloud_params.x > 100.0,
    );
    if (below_cloud < 0.02) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.quad_uv = vec2<f32>(0.0);
        out.kind_alpha = vec2<f32>(0.0);
        return out;
    }

    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0,  1.0),
    );
    let c = corners[vid % 6u];

    let view_vec = normalize(u.camera_pos.xyz - center);
    let vel_dir = normalize(vec3<f32>(wind_e, -fall_speed, wind_s));
    let up_axis = select(vel_dir, vec3<f32>(0.0, 1.0, 0.0), is_snow > 0.5);
    let right_axis = normalize(cross(up_axis, view_vec));
    let bill_up = select(vel_dir, normalize(cross(view_vec, right_axis)), is_snow > 0.5);

    // Finer, photographic rain needles & varied delicate snowflakes
    let half_w = select(0.019 + r1 * 0.011, 0.075 + r1 * 0.105, is_snow > 0.5);
    let half_h = select(1.25 + r0 * 0.90, half_w, is_snow > 0.5);
    let world_p = center + right_axis * (c.x * half_w) + bill_up * (c.y * half_h);

    let dist = length(center - u.camera_pos.xyz);
    let dist_fade = smoothstep(7.0, 18.0, dist) * (1.0 - smoothstep(box_xz * 0.34, box_xz * 0.50, dist));

    out.clip_pos = u.view_proj * vec4<f32>(world_p, 1.0);
    out.quad_uv = c;
    out.kind_alpha = vec2<f32>(is_snow, dist_fade * total_int * below_cloud);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let is_snow = in.kind_alpha.x;
    let base_alpha = in.kind_alpha.y;
    if (base_alpha < 0.01) {
        discard;
    }

    let sun_el = u.sun_dir.w;
    let day_fac = smoothstep(-3.0, 5.5, sun_el);
    let low_sun_dim = smoothstep(-2.0, 14.0, sun_el);
    let golden = smoothstep(-1.0, 4.0, sun_el) * (1.0 - smoothstep(10.0, 22.0, sun_el));
    let beam_trans = u.sun_beam_rgb.w;
    let storm = u.wind_storm.z;
    let precip_amt = max(u.weather_a.x, u.weather_a.y);
    let overcast = clamp(max(storm, precip_amt * 0.85), 0.0, 1.0);
    let warm_fac = golden * clamp(beam_trans * 1.2, 0.0, 1.0) * (1.0 - overcast * 0.92);
    let dim_winter = mix(1.0, mix(0.72, 0.44, 1.0 - low_sun_dim), overcast);

    if (is_snow > 0.5) {
        let d = length(in.quad_uv);
        let mask = smoothstep(1.0, 0.15, d);
        if (mask < 0.02) {
            discard;
        }
        let col = mix(vec3<f32>(0.76, 0.82, 0.90), vec3<f32>(1.0, 0.88, 0.76), warm_fac * 0.45) * (0.35 + 0.65 * day_fac) * dim_winter;
        return vec4<f32>(pow(max(col, vec3<f32>(0.0)), vec3<f32>(2.2)), mask * base_alpha * 0.62);
    } else {
        let x_mask = smoothstep(1.0, 0.10, abs(in.quad_uv.x));
        let y_mask = smoothstep(1.0, 0.0, abs(in.quad_uv.y));
        let mask = x_mask * y_mask;
        if (mask < 0.02) {
            discard;
        }
        let col = mix(vec3<f32>(0.66, 0.74, 0.84), vec3<f32>(1.0, 0.86, 0.72), warm_fac * 0.40) * (0.35 + 0.65 * day_fac) * dim_winter;
        return vec4<f32>(pow(max(col, vec3<f32>(0.0)), vec3<f32>(2.2)), mask * base_alpha * 0.40);
    }
}
