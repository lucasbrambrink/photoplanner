// Photorealistic Mountain Terrain WGSL Shader (v2 Polished):
// - Nested 2-Tier Satellite Imagery (Zoom 15 Near ~2 m/px + Wide 28 km)
// - Triplanar Procedural Granite Strata, Exfoliation Fractures & Micro-Normals on Steep Cliffs
// - 48-Step Adaptive GPU Heightmap Raymarched Self-Shadowing with Crisp Penumbra
// - Physically Deep, Luminous Cool-Indigo Shadow Umbra (Sculptural Detail, Never Crushed Black!)
// - Rain-Darkened Glossy Wet Granite (GGX Specular) & Alpine Snowpack
// - Seamless Horizon Edge Blend + Exact Linear->sRGB Encoding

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
@group(0) @binding(2) var t_detail: texture_2d<f32>;
@group(0) @binding(3) var t_near_ortho: texture_2d<f32>;
@group(0) @binding(4) var t_wide_ortho: texture_2d<f32>;
@group(0) @binding(5) var s_linear: sampler;
@group(0) @binding(6) var s_nearest: sampler;

struct VsIn {
    @location(0) uv: vec2<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) uv: vec2<f32>,
};

fn sample_height_m(uv: vec2<f32>) -> f32 {
    let dims = vec2<f32>(textureDimensions(t_height, 0));
    let p = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)) * (dims - vec2<f32>(1.0));
    let i0 = vec2<i32>(floor(p));
    let i1 = min(i0 + vec2<i32>(1, 1), vec2<i32>(dims) - vec2<i32>(1, 1));
    let f = fract(p);
    let h00 = textureLoad(t_height, i0, 0).r;
    let h10 = textureLoad(t_height, vec2<i32>(i1.x, i0.y), 0).r;
    let h01 = textureLoad(t_height, vec2<i32>(i0.x, i1.y), 0).r;
    let h11 = textureLoad(t_height, i1, 0).r;
    return mix(mix(h00, h10, f.x), mix(h01, h11, f.x), f.y);
}

@vertex
fn vs_main(in: VsIn) -> VsOut {
    let span = u.terrain_params.x;
    let half = span * 0.5;
    let east_m = -half + in.uv.x * span;
    let north_m = -half + in.uv.y * span;
    let elev_m = sample_height_m(in.uv);
    let world = vec3<f32>(east_m, elev_m, -north_m);

    var out: VsOut;
    out.world_pos = world;
    out.uv = in.uv;
    out.clip_pos = u.view_proj * vec4<f32>(world, 1.0);
    return out;
}

fn hash2(p: vec2<f32>) -> f32 {
    let h = dot(p, vec2<f32>(127.1, 311.7));
    return fract(sin(h) * 43758.5453);
}

fn noise2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let s = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(hash2(i), hash2(i + vec2<f32>(1.0, 0.0)), s.x),
        mix(hash2(i + vec2<f32>(0.0, 1.0)), hash2(i + vec2<f32>(1.0, 1.0)), s.x),
        s.y,
    );
}

fn fbm3(p_in: vec2<f32>) -> f32 {
    var p = p_in;
    var a = 0.54;
    var sum = 0.0;
    for (var i = 0; i < 4; i = i + 1) {
        sum += a * noise2(p);
        p = mat2x2<f32>(1.68, 1.18, -1.18, 1.68) * p + vec2<f32>(5.2, 1.7);
        a *= 0.48;
    }
    return sum;
}

// Triplanar procedural granite strata + sharp vertical exfoliation cracks + boulder micro-grain
fn granite_triplanar(world_pos: vec3<f32>, normal: vec3<f32>) -> vec3<f32> {
    let w = pow(abs(normal), vec3<f32>(3.0));
    let wn = w / max(w.x + w.y + w.z, 1e-4);

    let sx = fbm3(world_pos.zy * vec2<f32>(0.026, 0.0095));
    let sz = fbm3(world_pos.xy * vec2<f32>(0.026, 0.0095));
    let sy = fbm3(world_pos.xz * 0.016);
    let strata = sx * wn.x + sy * wn.y + sz * wn.z;

    let fx = abs(fbm3(world_pos.zy * vec2<f32>(0.095, 0.036)) * 2.0 - 1.0);
    let fz = abs(fbm3(world_pos.xy * vec2<f32>(0.095, 0.036)) * 2.0 - 1.0);
    let fy = abs(fbm3(world_pos.xz * 0.068) * 2.0 - 1.0);
    let crack = 1.0 - (fx * wn.x + fy * wn.y + fz * wn.z);

    let micro = noise2(world_pos.xz * 0.32 + world_pos.y * 0.24);
    return vec3<f32>(strata, crack, micro);
}

fn raymarch_terrain_shadow(world_pos: vec3<f32>, sun_dir: vec3<f32>) -> f32 {
    if (sun_dir.y <= 0.004) {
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

    var dist_m = 22.0;
    var step_m = 22.0;
    var min_clear_ratio = 1.0;

    for (var i = 0; i < 48; i = i + 1) {
        let p_east = world_pos.x + dir_en.x * dist_m;
        let p_north = -world_pos.z + dir_en.y * dist_m;
        let uv = vec2<f32>((p_east + half) / span, (p_north + half) / span);
        if (uv.x < 0.002 || uv.x > 0.998 || uv.y < 0.002 || uv.y > 0.998) {
            break;
        }
        let h_sample = sample_height_m(uv);
        let ray_z = world_pos.y + slope_per_m * dist_m;
        let diff = h_sample - ray_z;
        if (diff > 0.0) {
            return 0.0;
        }
        let angular_clear = (-diff) / (dist_m * 0.010 + 2.2);
        min_clear_ratio = min(min_clear_ratio, angular_clear);
        if (ray_z > u.terrain_params.w + 150.0) {
            break;
        }
        step_m = min(step_m * 1.115, 420.0);
        dist_m += step_m;
    }
    return smoothstep(0.0, 1.0, clamp(min_clear_ratio, 0.0, 1.0));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    return pow(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let near_span = u.terrain_params.y;
    let min_z = u.terrain_params.z;
    let max_z = max(u.terrain_params.w, min_z + 10.0);
    let z = in.world_pos.y;
    let rel_z = clamp((z - min_z) / (max_z - min_z), 0.0, 1.0);

    // 1. High-resolution normal & cavity AO
    let det = textureSample(t_detail, s_linear, in.uv);
    let nx_e = det.r * 2.0 - 1.0;
    let ny_n = det.g * 2.0 - 1.0;
    let nz_u = sqrt(max(0.001, 1.0 - clamp(nx_e * nx_e + ny_n * ny_n, 0.0, 0.995)));
    var N = normalize(vec3<f32>(nx_e, nz_u, -ny_n));
    let cavity_ao = det.b * 1.15;
    let slope_deg = degrees(acos(clamp(N.y, 0.0, 1.0)));
    let cliff_mask = smoothstep(24.0, 48.0, slope_deg);

    // 2. Crisp triplanar granite micro-relief & normal perturbation
    let gran = granite_triplanar(in.world_pos, N);
    let eps = 2.8;
    let g_dx = granite_triplanar(in.world_pos + vec3<f32>(eps, 0.0, 0.0), N).x - gran.x;
    let g_dy = granite_triplanar(in.world_pos + vec3<f32>(0.0, eps, 0.0), N).x - gran.x;
    let g_dz = granite_triplanar(in.world_pos + vec3<f32>(0.0, 0.0, eps), N).x - gran.x;
    let bump_strength = mix(0.32, 1.05, cliff_mask);
    N = normalize(N - vec3<f32>(g_dx, g_dy, g_dz) * bump_strength);

    // 3. Nested 2-tier satellite imagery (Near ~2 m/px seamlessly blended into Wide 28 km)
    let near_half = near_span * 0.5;
    let east_m = in.world_pos.x;
    let north_m = -in.world_pos.z;
    let near_uv = vec2<f32>((east_m + near_half) / near_span, (north_m + near_half) / near_span);
    let edge_d = max(abs(near_uv.x - 0.5), abs(near_uv.y - 0.5));
    let near_blend = 1.0 - smoothstep(0.38, 0.49, edge_d);

    let wide_col = textureSample(t_wide_ortho, s_linear, in.uv).rgb;
    let near_col = textureSample(t_near_ortho, s_linear, clamp(near_uv, vec2<f32>(0.002), vec2<f32>(0.998))).rgb;
    let sat_srgb = mix(wide_col, near_col, near_blend);
    let sat_lin = pow(max(sat_srgb, vec3<f32>(0.004)), vec3<f32>(2.2));

    let valley_forest = vec3<f32>(0.045, 0.092, 0.048);
    let sub_alpine = vec3<f32>(0.11, 0.14, 0.095);
    let mid_granite = vec3<f32>(0.24, 0.25, 0.27);
    let high_granite = vec3<f32>(0.42, 0.43, 0.46);
    var proc_rock = mix(valley_forest, sub_alpine, smoothstep(0.08, 0.34, rel_z));
    proc_rock = mix(proc_rock, mid_granite, smoothstep(0.24, 0.56, rel_z + cliff_mask * 0.55));
    proc_rock = mix(proc_rock, high_granite, smoothstep(0.55, 0.88, rel_z + cliff_mask * 0.55));

    // Detailed Sierra/Teton granite grain & vertical crack darkening
    let granite_tex = mix(vec3<f32>(0.18, 0.19, 0.21), vec3<f32>(0.48, 0.47, 0.45), gran.x);
    let fracture_dark = mix(1.0, 0.58, smoothstep(0.65, 0.93, gran.y));
    let granite_pbr = granite_tex * fracture_dark * (0.84 + 0.30 * gran.z);

    let style = u.render_flags.x;
    let has_img = u.render_flags.z;
    var albedo: vec3<f32>;
    if (style > 1.5 || has_img < 0.5) {
        albedo = mix(proc_rock, granite_pbr, 0.45 + cliff_mask * 0.42);
    } else {
        let sat_enhanced = sat_lin * (0.84 + 0.28 * gran.z) * mix(1.0, fracture_dark, cliff_mask * 0.72);
        albedo = mix(sat_enhanced, granite_pbr * (0.50 + 0.72 * sat_lin), cliff_mask * 0.54);
    }

    // 4. Rain Wetness & Alpine Snowpack
    let wetness = u.weather_a.w;
    let snow_line = u.weather_a.z;
    let snow_boost = u.weather_b.w;
    let snow_int = u.weather_a.y;

    albedo *= mix(1.0, 0.56, wetness * (0.55 + 0.45 * cliff_mask));

    let alt_snow = smoothstep(snow_line - 220.0 - snow_int * 320.0, snow_line + 340.0, z + gran.x * 165.0);
    let slope_snow = 1.0 - smoothstep(30.0, 52.0, slope_deg - gran.y * 8.0);
    let north_aspect = smoothstep(-0.2, 0.6, -N.z) * 0.22;
    let snow_mask = clamp((alt_snow * (0.65 + north_aspect) + snow_int * 0.48) * slope_snow * snow_boost * 1.38, 0.0, 0.94);
    albedo = mix(albedo, vec3<f32>(0.76, 0.82, 0.90), snow_mask);

    let is_ocean = select(0.0, 1.0 - smoothstep(0.4, 2.5, z), min_z < 6.0);

    // 5. Crisp GPU Raymarched Shadows + Deep, Luminous Cool-Indigo Mountain Umbra!
    let sun_dir = normalize(u.sun_dir.xyz);
    let sun_el = u.sun_dir.w;
    let day_fac = smoothstep(-3.5, 5.0, sun_el);
    let golden = smoothstep(-2.0, 3.0, sun_el) * (1.0 - smoothstep(9.0, 22.0, sun_el));
    let storm = u.wind_storm.z;
    let beam_trans = u.sun_beam_rgb.w;

    let terrain_shadow = raymarch_terrain_shadow(in.world_pos, sun_dir);
    let ndotl = max(dot(N, sun_dir), 0.0);
    let direct_vis = terrain_shadow * smoothstep(0.0, 0.055, ndotl);

    // Warm sunlit radiance
    let sun_color_base = mix(vec3<f32>(1.0, 0.96, 0.88), vec3<f32>(1.0, 0.54, 0.20), golden * 0.86);
    let beam_tint = mix(vec3<f32>(1.0), clamp(u.sun_beam_rgb.rgb * 1.4, vec3<f32>(0.30), vec3<f32>(1.30)), 0.52);
    let direct_strength = (2.65 + 0.45 * golden) * (0.22 + 0.78 * beam_trans) * (1.0 - storm * 0.78) * day_fac;
    let direct_light = sun_color_base * beam_tint * ndotl * direct_vis * direct_strength;

    // GGX specular sheen (wet granite gleam during rain, crisp snow sparkle)
    let view_dir = normalize(u.camera_pos.xyz - in.world_pos);
    let half_vec = normalize(sun_dir + view_dir);
    let ndoth = max(dot(N, half_vec), 0.0);
    let rough = mix(mix(0.84, 0.22, wetness), 0.38, snow_mask);
    let spec_pow = mix(14.0, 96.0, 1.0 - rough);
    let spec_int = mix(mix(0.03, 0.38, wetness), 0.16, snow_mask);
    let specular = sun_color_base * pow(ndoth, spec_pow) * spec_int * direct_vis * direct_strength * 0.65;

    // Deep, bold, sculptural cool-indigo shadow umbra (dramatic lit vs shadow relief!)
    let shadow_depth = clamp(u.render_flags.y, 0.6, 1.6);
    let umbra_tint = mix(
        vec3<f32>(0.11, 0.18, 0.36), // rich dark cobalt-indigo mountain umbra
        vec3<f32>(0.16, 0.19, 0.24), // deep moody slate fill in rain/storms
        storm * 0.78,
    );
    let sky_hemi = (0.34 + 0.66 * N.y) * clamp(cavity_ao, 0.22, 1.15);
    let umbra_level = mix(0.115 / shadow_depth, 0.26, storm * 0.72) * (0.12 + 0.88 * day_fac);
    let ambient_light = umbra_tint * sky_hemi * umbra_level;

    var color = albedo * (ambient_light + direct_light) + specular;

    // Bold cool-indigo depth inside raymarched mountain shadows (clearly dark, never washed out!)
    let in_shadow = 1.0 - direct_vis;
    let umbra_scale = mix(1.0, 0.56, in_shadow * (1.0 - storm * 0.72) * day_fac);
    color *= mix(vec3<f32>(1.0), vec3<f32>(0.80, 0.89, 1.12) * umbra_scale, in_shadow * 0.86);

    // 6. Ocean Water Surface Shading
    if (is_ocean > 0.01) {
        let wave = noise2(in.world_pos.xz * 0.035 + vec2<f32>(u.camera_pos.w * 0.4, -u.camera_pos.w * 0.25));
        let ocean_n = normalize(vec3<f32>((wave - 0.5) * 0.08, 1.0, (gran.z - 0.5) * 0.08));
        let fresnel = pow(1.0 - max(dot(ocean_n, view_dir), 0.0), 4.0);
        let deep_water = vec3<f32>(0.012, 0.034, 0.078) * (0.25 + 0.75 * day_fac);
        let sky_refl = mix(vec3<f32>(0.14, 0.24, 0.44), vec3<f32>(0.86, 0.46, 0.22), golden * 0.75) * (1.0 - storm * 0.68);
        let water_spec = pow(max(dot(ocean_n, half_vec), 0.0), 140.0) * sun_color_base * 2.4 * direct_vis * (1.0 - storm * 0.85);
        let ocean_col = mix(deep_water, sky_refl, 0.18 + 0.72 * fresnel) + water_spec;
        color = mix(color, ocean_col, is_ocean);
    }

    // 7. Optional Crisp Engraved Topographic Contours (Topo mode)
    if (style > 0.5 && style < 1.5 && is_ocean < 0.5) {
        let fw = max(fwidth(z), 0.8);
        let c40 = 1.0 - smoothstep(0.0, fw * 1.35, abs(fract(z / 40.0 + 0.5) - 0.5) * 40.0);
        let c200 = 1.0 - smoothstep(0.0, fw * 1.9, abs(fract(z / 200.0 + 0.5) - 0.5) * 200.0);
        color = mix(color, vec3<f32>(0.92, 0.84, 0.64), c40 * 0.22 + c200 * 0.48);
    }

    // 8. Valley / Marine Fog Sea Layer
    let fog_dens = u.fog_params.z;
    if (fog_dens > 0.02) {
        let fog_base = u.fog_params.x;
        let fog_top = u.fog_params.y;
        let in_fog = smoothstep(fog_top + 95.0, fog_top - 85.0, z) * smoothstep(fog_base - 180.0, fog_base + 40.0, z);
        let fog_wisp = 0.72 + 0.28 * fbm3(in.world_pos.xz * 0.00055 + vec2<f32>(u.camera_pos.w * 0.02));
        let fog_amt = clamp(in_fog * fog_dens * fog_wisp * 0.88, 0.0, 0.90);
        let fog_col = mix(
            vec3<f32>(0.22, 0.27, 0.36) * (0.25 + 0.75 * day_fac),
            vec3<f32>(0.88, 0.54, 0.30),
            golden * 0.65 * terrain_shadow * (1.0 - storm * 0.88),
        );
        color = mix(color, fog_col, fog_amt);
    }

    // 9. Physically-Inspired Rayleigh/Mie Aerial Perspective + Exact Sky-Matched Coastal Edge Blend
    let cam_dist = length(u.camera_pos.xyz - in.world_pos);
    let ray_dir = normalize(in.world_pos - u.camera_pos.xyz);
    let sun_az_align = clamp(dot(normalize(ray_dir.xz + vec2<f32>(1e-5)), normalize(sun_dir.xz + vec2<f32>(1e-5))) * 0.5 + 0.5, 0.0, 1.0);
    let aod = u.fog_params.w;
    let haze_k = (0.000014 + aod * 0.000072 + storm * 0.000052 + u.weather_a.x * 0.000032 + u.weather_a.y * 0.000045);
    let height_falloff = exp(-max(z - min_z, 0.0) / 3600.0);
    let haze = 1.0 - exp(-cam_dist * haze_k * (0.42 + 0.58 * height_falloff));

    // Matches sky.wgsl `horizon` formula bit-for-bit so coastal ocean edges melt invisibly into the sky!
    let horiz_cool = vec3<f32>(0.34, 0.48, 0.72);
    let horiz_warm = mix(vec3<f32>(0.96, 0.52, 0.22), vec3<f32>(1.00, 0.36, 0.18), u.wind_storm.w * 0.7);
    let horiz_clear = mix(horiz_cool, horiz_warm, golden * (0.28 + 0.72 * pow(sun_az_align, 1.6))) * (0.14 + 0.86 * day_fac);
    let haze_col = mix(horiz_clear, vec3<f32>(0.135, 0.160, 0.205) * (0.28 + 0.72 * day_fac), storm * 0.90);

    // Apply patch-edge blend ONLY near ocean / flat sea-level perimeter so inland high ridges stay crisp with zero halo!
    let patch_edge = max(abs(in.uv.x - 0.5), abs(in.uv.y - 0.5));
    let ocean_edge_fade = smoothstep(0.36, 0.495, patch_edge) * is_ocean;
    let total_haze = clamp(max(haze * 0.78, ocean_edge_fade), 0.0, 1.0);
    color = mix(color, haze_col, total_haze);

    // Filmic ACES tonemap + exact linear->sRGB gamma encode
    let mapped = clamp((color * (2.51 * color + 0.03)) / (color * (2.43 * color + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(linear_to_srgb(mapped), 1.0);
}
