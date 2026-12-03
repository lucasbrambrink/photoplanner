// Photorealistic 3D City Features & Architectural Landmarks Shader (`landmarks.wgsl`)
// Renders Golden Gate Bridge, SF Skyline Icons, and extruded real OSM buildings using the exact
// same direct-vs-diffuse radiative transfer, shadow map, marine fog, and aerial perspective model!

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
    cloud_params: vec4<f32>,
    comp_origin: vec4<f32>,   // xyz = tripod eye world pos, w = active (>0.5)
    comp_forward: vec4<f32>,  // xyz = normalized aim forward, w = max_range_m
    comp_right: vec4<f32>,    // xyz = normalized camera right, w = target_dist_m
    comp_up: vec4<f32>,       // xyz = normalized camera up, w = num_cones (1 or 3)
    comp_focals: vec4<f32>,   // x = wide_mm, y = mid_mm, z = tight_mm, w = primary_idx
};

@group(0) @binding(0) var<uniform> u: SceneUniforms;
@group(0) @binding(5) var s_linear: sampler;
@group(0) @binding(6) var t_shadow: texture_2d<f32>;
@group(0) @binding(7) var t_corridor_lut: texture_2d<f32>;
@group(0) @binding(8) var t_corridor_slab: texture_2d<f32>;

struct VsIn {
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>, // rgb = linear albedo, a = material gloss (0=matte, 0.5=steel, 0.95=glass)
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) uv: vec2<f32>,
};

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    return pow(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
}

@vertex
fn vs_main(in: VsIn) -> VsOut {
    let span = u.terrain_params.x;
    let half = span * 0.5;
    let uv = vec2<f32>((in.world_pos.x + half) / span, (-in.world_pos.z + half) / span);

    var out: VsOut;
    out.clip_pos = u.view_proj * vec4<f32>(in.world_pos, 1.0);
    out.world_pos = in.world_pos;
    out.normal = normalize(in.normal);
    out.color = in.color;
    out.uv = uv;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let N = normalize(in.normal);
    let z = in.world_pos.y;
    let min_z = u.terrain_params.z;
    let cam_dist = length(u.camera_pos.xyz - in.world_pos);
    let view_dir = normalize(u.camera_pos.xyz - in.world_pos);

    var albedo = in.color.rgb;
    let mat_gloss = clamp(in.color.a, 0.0, 1.0);

    // Subtle architectural floor-band window rhythm on tall glass/concrete vertical facades
    let is_wall = 1.0 - smoothstep(0.55, 0.92, abs(N.y));
    if (is_wall > 0.2 && mat_gloss > 0.20) {
        let floor_band = smoothstep(0.25, 0.52, abs(fract(z * 0.26) - 0.5) * 2.0);
        let mullion = smoothstep(0.15, 0.45, abs(fract((in.world_pos.x + in.world_pos.z) * 0.14) - 0.5) * 2.0);
        let glass_mod = mix(0.76, 1.12, floor_band * (0.72 + 0.28 * mullion));
        albedo *= mix(1.0, glass_mod, is_wall * smoothstep(0.20, 0.85, mat_gloss));
    }

    // Wetness darkening in rain
    let wetness = u.weather_a.w;
    albedo *= mix(1.0, 0.72, wetness * 0.65);

    // Physical Direct vs Cloud-Scattered Diffuse Radiative Transfer (exact sync with terrain.wgsl)
    let sun_dir = normalize(u.sun_dir.xyz);
    let sun_el = u.sun_dir.w;
    let day_fac = smoothstep(-3.5, 5.5, sun_el);
    let low_sun_dim = smoothstep(-2.0, 14.0, sun_el);
    let golden = smoothstep(-2.0, 3.0, sun_el) * (1.0 - smoothstep(9.0, 22.0, sun_el));
    let storm = u.wind_storm.z;
    let precip_amt = max(u.weather_a.x, u.weather_a.y);
    let low_mid_cld = clamp(u.weather_b.x * 0.88 + u.weather_b.y * 0.72, 0.0, 1.0);

    var beam_trans = u.sun_beam_rgb.w;
    var beam_tint = mix(vec3<f32>(1.0), clamp(u.sun_beam_rgb.rgb * 1.4, vec3<f32>(0.30), vec3<f32>(1.30)), 0.52);

    if (u.render_flags.w > 0.5) {
        let az_deg = (degrees(atan2(sun_dir.x, -sun_dir.z)) + 360.0) % 360.0;
        let lut_u = az_deg / 360.0;
        let lut_v = pow(clamp(z / 12500.0, 0.0, 1.0), 1.0 / 1.6);
        let lut_s = textureSample(t_corridor_lut, s_linear, vec2<f32>(lut_u, lut_v));
        let lut_luma = clamp(dot(lut_s.rgb, vec3<f32>(0.55, 0.33, 0.12)), 0.02, 1.25);
        beam_trans = mix(beam_trans, clamp(lut_luma * 1.10, 0.01, 1.0), 0.52);
        beam_tint = mix(beam_tint, clamp(lut_s.rgb / max(lut_luma, 0.08), vec3<f32>(0.45), vec3<f32>(1.35)), 0.45);
    }

    if (u.cloud_params.z > 0.5) {
        let sun_horiz = normalize(sun_dir.xz + vec2<f32>(1e-5, 0.0));
        let along_sun_km = max(dot(in.world_pos.xz, sun_horiz), 0.0) * 0.001;
        let slab_u = sqrt(clamp(along_sun_km / max(u.cloud_params.w, 40.0), 0.0, 1.0));
        let slab_v = clamp(z / 13000.0, 0.0, 1.0);
        let slab_s = textureSample(t_corridor_slab, s_linear, vec2<f32>(slab_u, slab_v));
        beam_trans = min(mix(beam_trans, slab_s.b, 0.72), max(slab_s.b, beam_trans * 0.55));
        let warm_tint = mix(vec3<f32>(1.0), vec3<f32>(1.24, 0.74, 0.44), slab_s.a * golden * beam_trans);
        beam_tint = mix(beam_tint, beam_tint * warm_tint, 0.58);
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

    // Tall spires/towers rising above ground clear local valley terrain shadows!
    let terrain_shadow = textureSample(t_shadow, s_linear, clamp(in.uv, vec2<f32>(0.002), vec2<f32>(0.998))).r;
    let spire_clear = smoothstep(55.0, 155.0, z - min_z);
    let shadow_vis = max(terrain_shadow, spire_clear * 0.85);

    let ndotl = max(dot(N, sun_dir), 0.0);
    let direct_vis = shadow_vis * smoothstep(0.0, 0.05, ndotl);
    let warm_beam_fac = golden * clamp(beam_trans * 1.25, 0.0, 1.0) * (1.0 - overcast_scatter * 0.92);
    let sun_col = mix(vec3<f32>(1.0, 0.96, 0.88), vec3<f32>(1.0, 0.50, 0.16), warm_beam_fac * 0.90);
    let direct = sun_col * beam_tint * ndotl * direct_vis * (2.65 + 0.55 * golden) * collimated_beam * day_fac;

    // Painted steel & glass skyscraper golden-hour specular reflections!
    let half_vec = normalize(sun_dir + view_dir);
    let ndoth = max(dot(N, half_vec), 0.0);
    let fresnel = pow(1.0 - max(dot(N, view_dir), 0.0), 4.0);
    let spec_pow = mix(18.0, 96.0, mat_gloss);
    let spec_int = mix(0.04, 0.72, mat_gloss);
    let specular = sun_col * pow(ndoth, spec_pow) * spec_int * direct_vis * collimated_beam * day_fac * 2.2;

    // Sky reflection on glass skyscrapers (warm sunset sky vs cool overcast sky!)
    let sky_refl_col = mix(
        mix(vec3<f32>(0.22, 0.34, 0.56), vec3<f32>(0.96, 0.52, 0.22), warm_beam_fac * 0.85),
        vec3<f32>(0.16, 0.19, 0.25),
        overcast_scatter * 0.92,
    ) * (0.18 + 0.82 * day_fac);
    let glass_refl = sky_refl_col * (0.14 + 0.72 * fresnel) * smoothstep(0.45, 0.95, mat_gloss) * is_wall;

    // Diffuse sky hemisphere / cloud dome ambient
    let shadow_depth = clamp(u.render_flags.y, 0.6, 1.6);
    let storm_dome = mix(
        vec3<f32>(0.32, 0.37, 0.46),
        vec3<f32>(0.21, 0.25, 0.34),
        clamp(precip_amt * 0.85 + (1.0 - low_sun_dim) * 0.45, 0.0, 1.0),
    );
    let clear_amb_col = mix(vec3<f32>(0.16, 0.24, 0.44), vec3<f32>(0.38, 0.26, 0.28), warm_beam_fac * 0.48);
    let amb_tint = mix(clear_amb_col, storm_dome, overcast_scatter);
    let sky_hemi = 0.48 + 0.52 * max(N.y, -0.15);
    let clear_amb_lvl = (0.18 / shadow_depth) * (0.16 + 0.84 * day_fac);
    let overcast_amb_lvl = mix(0.68, 0.44, clamp(precip_amt * 0.72 + (1.0 - low_sun_dim) * 0.50, 0.0, 1.0))
        * (0.14 + 0.86 * day_fac);
    let ambient = amb_tint * sky_hemi * mix(clear_amb_lvl, overcast_amb_lvl, overcast_scatter);

    // Subtle warm golden city/bridge beacon glow after sunset / blue hour!
    let night_fac = 1.0 - smoothstep(-2.5, 4.5, sun_el);
    let bridge_beacon = smoothstep(0.35, 0.65, in.color.r) * (1.0 - smoothstep(0.20, 0.45, in.color.g)) * smoothstep(180.0, 224.0, z);
    let window_glow = smoothstep(0.55, 0.95, mat_gloss) * is_wall * fract(sin(floor(z * 0.25) * 12.9898 + floor(in.world_pos.x * 0.12) * 78.233) * 43758.5453);
    let emissive = vec3<f32>(1.0, 0.68, 0.30) * (window_glow * 0.55 + bridge_beacon * 1.65) * night_fac;

    var color = albedo * (ambient + direct) + specular + glass_refl + emissive;

    // Marine / Valley Fog Sea (wraps naturally around Golden Gate Bridge bases while towers poke above!)
    let fog_dens = u.fog_params.z;
    if (fog_dens > 0.02) {
        let fog_base = u.fog_params.x;
        let fog_top = u.fog_params.y;
        let in_fog = smoothstep(fog_top + 85.0, fog_top - 75.0, z) * smoothstep(fog_base - 180.0, fog_base + 30.0, z);
        let fog_amt = clamp(in_fog * fog_dens * 0.88, 0.0, 0.90);
        let fog_col = mix(
            vec3<f32>(0.14, 0.18, 0.24) * (0.22 + 0.78 * day_fac),
            vec3<f32>(0.88, 0.54, 0.30),
            warm_beam_fac * 0.65 * shadow_vis,
        );
        color = mix(color, fog_col, fog_amt);
    }

    // Subtle highlight when a city landmark falls inside the active Composition Frustum!
    if (u.comp_origin.w > 0.5) {
        let V = in.world_pos - u.comp_origin.xyz;
        let z_cam = dot(V, u.comp_forward.xyz);
        if (z_cam > 15.0 && z_cam < u.comp_forward.w) {
            let nx = abs(dot(V, u.comp_right.xyz) / z_cam);
            let ny = abs(dot(V, u.comp_up.xyz) / z_cam);
            let hx0 = 18.0 / max(u.comp_focals.x, 12.0);
            let hy0 = 12.0 / max(u.comp_focals.x, 12.0);
            if (nx <= hx0 && ny <= hy0) {
                var tint = select(vec3<f32>(0.98, 0.75, 0.14), vec3<f32>(0.22, 0.74, 0.97), u.comp_up.w > 1.5);
                var w_t = select(0.18, 0.14, u.comp_up.w > 1.5);
                if (u.comp_up.w > 1.5) {
                    let hx1 = 18.0 / max(u.comp_focals.y, 12.0);
                    let hy1 = 12.0 / max(u.comp_focals.y, 12.0);
                    if (nx <= hx1 && ny <= hy1) {
                        tint = vec3<f32>(0.98, 0.75, 0.14);
                        w_t = 0.18;
                    }
                    let hx2 = 18.0 / max(u.comp_focals.z, 12.0);
                    let hy2 = 12.0 / max(u.comp_focals.z, 12.0);
                    if (nx <= hx2 && ny <= hy2) {
                        tint = vec3<f32>(0.98, 0.44, 0.52);
                        w_t = 0.22;
                    }
                }
                color = mix(color, tint, w_t);
            }
        }
    }

    // Aerial Perspective & Storm Mist (exact match to terrain.wgsl)
    let ray_dir = normalize(in.world_pos - u.camera_pos.xyz);
    let sun_az_align = clamp(dot(normalize(ray_dir.xz + vec2<f32>(1e-5)), normalize(sun_dir.xz + vec2<f32>(1e-5))) * 0.5 + 0.5, 0.0, 1.0);
    let aod = u.fog_params.w;
    let haze_k = (0.000014 + aod * 0.000062 + overcast_scatter * 0.000024 + u.weather_a.x * 0.000022 + u.weather_a.y * 0.000032);
    let h0 = max(u.camera_pos.y - min_z, 0.0) / 2400.0;
    let h1 = max(z - min_z, 0.0) / 2400.0;
    let dh = h1 - h0;
    let height_integ = select(exp(-h0), (exp(-h0) - exp(-h1)) / dh, abs(dh) > 0.01);
    let haze = 1.0 - exp(-cam_dist * haze_k * (0.42 + 0.58 * height_integ));

    let horiz_cool = vec3<f32>(0.34, 0.48, 0.72);
    let horiz_warm = mix(vec3<f32>(0.96, 0.52, 0.22), vec3<f32>(1.00, 0.36, 0.18), u.wind_storm.w * 0.7);
    let cos_sun_h = max(dot(ray_dir, sun_dir), 0.0);
    let mie_wide_h = pow(cos_sun_h, 6.0) * (0.24 + 0.52 * golden) * collimated_beam;
    let sun_col_h = mix(vec3<f32>(1.0, 0.95, 0.85), vec3<f32>(1.0, 0.56, 0.18), warm_beam_fac * 0.88);
    let horiz_clear = (mix(horiz_cool, horiz_warm, warm_beam_fac * (0.28 + 0.72 * pow(sun_az_align, 1.6))) + sun_col_h * mie_wide_h * 0.55) * (0.14 + 0.86 * day_fac);
    let storm_mist = mix(vec3<f32>(0.135, 0.160, 0.205), vec3<f32>(0.082, 0.100, 0.138), clamp(precip_amt * 0.85 + (1.0 - low_sun_dim) * 0.55, 0.0, 1.0))
        * (0.18 + 0.82 * day_fac);
    let haze_col = mix(horiz_clear, storm_mist, overcast_scatter * 0.95);
    color = mix(color, haze_col, clamp(haze * mix(0.84, 0.86, overcast_scatter), 0.0, 0.90));

    // Output pure linear HDR radiance (AgX tonemap + bloom + FXAA run in post_process.wgsl!)
    return vec4<f32>(max(color, vec3<f32>(0.0)), 1.0);
}
