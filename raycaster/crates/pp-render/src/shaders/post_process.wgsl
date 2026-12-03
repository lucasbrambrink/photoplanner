// Cinematic HDR Post-Processing Pipeline (`post_process.wgsl`):
// 1. Quarter-Res HDR Bright-Pass + Screen-Space Crepuscular God Rays (`fs_bloom_godrays`)
// 2. Quarter-Res Separable 9-Tap Dual-Sigma Gaussian Blur (`fs_blur_h`, `fs_blur_v`)
// 3. Full-Res HDR Bloom + God-Ray Composite + Blender AgX Filmic Tonemapping +
//    Single-Pass Edge-Directed FXAA + Optical Vignette + Anti-Banding Dither (`fs_composite`)

struct SceneUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,      // xyz = eye, w = time_sec
    sun_dir: vec4<f32>,         // xyz = normalized sun dir, w = sun_el_deg
    sun_beam_rgb: vec4<f32>,    // rgb = corridor beam color, w = direct_transmittance
    terrain_params: vec4<f32>,  // x = span_m, y = near_span_m, z = min_elev_m, w = max_elev_m
    weather_a: vec4<f32>,       // x = rain, y = snow, z = snow_line_m, w = wetness
    weather_b: vec4<f32>,       // x = cloud_low, y = cloud_mid, z = cloud_high, w = snow_cover
    fog_params: vec4<f32>,      // x = fog_base, y = fog_top, z = fog_density, w = aod_550
    wind_storm: vec4<f32>,      // x = wind_e, y = wind_n, z = storm_darkening, w = sky_fire
    render_flags: vec4<f32>,    // x = style, y = shadow_depth, z = has_imagery, w = has_corridor_lut
    ray_params: vec4<f32>,
    cloud_params: vec4<f32>,
    comp_origin: vec4<f32>,
    comp_forward: vec4<f32>,
    comp_right: vec4<f32>,
    comp_up: vec4<f32>,
    comp_focals: vec4<f32>,
    sky_fire_color: vec4<f32>,  // rgb = SkyDomeFireReport alpenglow RGB, w = fire_boost [0..1]
    moon_dir: vec4<f32>,
    gal_center: vec4<f32>,
    gal_east: vec4<f32>,
    gal_north: vec4<f32>,
};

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

// -----------------------------------------------------------------------------
// PASS A: Quarter-Res HDR Bright Pass + Screen-Space Crepuscular God Rays
// -----------------------------------------------------------------------------
@group(0) @binding(0) var<uniform> u_bg: SceneUniforms;
@group(0) @binding(1) var t_hdr_bg: texture_2d<f32>;
@group(0) @binding(2) var t_depth_bg: texture_depth_2d;
@group(0) @binding(3) var s_lin_bg: sampler;

fn ign_dither(px: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(px, vec2<f32>(0.06711056, 0.00583715))));
}

fn soft_threshold_hdr(c_in: vec3<f32>, threshold: f32, knee: f32) -> vec3<f32> {
    let c = min(max(c_in, vec3<f32>(0.0)), vec3<f32>(14.0));
    let br = max(c.r, max(c.g, c.b));
    let soft = clamp(br - threshold + knee, 0.0, 2.0 * knee);
    let soft_term = (soft * soft) / max(4.0 * knee, 1e-4);
    let contrib = max(br - threshold, soft_term) / max(br, 1e-4);
    return c * contrib;
}

@fragment
fn fs_bloom_godrays(in: VsOut) -> @location(0) vec4<f32> {
    let hdr_dims = vec2<f32>(textureDimensions(t_hdr_bg, 0));
    let texel = vec2<f32>(1.0) / max(hdr_dims, vec2<f32>(1.0));

    // 4-tap box downsample suppresses sub-pixel specular glitter fireflies cleanly
    let s0 = textureSampleLevel(t_hdr_bg, s_lin_bg, in.uv + vec2<f32>(-texel.x, -texel.y), 0.0).rgb;
    let s1 = textureSampleLevel(t_hdr_bg, s_lin_bg, in.uv + vec2<f32>( texel.x, -texel.y), 0.0).rgb;
    let s2 = textureSampleLevel(t_hdr_bg, s_lin_bg, in.uv + vec2<f32>(-texel.x,  texel.y), 0.0).rgb;
    let s3 = textureSampleLevel(t_hdr_bg, s_lin_bg, in.uv + vec2<f32>( texel.x,  texel.y), 0.0).rgb;

    let sun_el = u_bg.sun_dir.w;
    let night_vis = smoothstep(-2.0, -11.0, sun_el);
    // Slightly lower bloom threshold at night so bright stars, Moon & bridge beacons shimmer delicately
    let thresh = mix(1.02, 0.72, night_vis);
    let knee = mix(0.48, 0.32, night_vis);
    let b0 = soft_threshold_hdr(s0, thresh, knee);
    let b1 = soft_threshold_hdr(s1, thresh, knee);
    let b2 = soft_threshold_hdr(s2, thresh, knee);
    let b3 = soft_threshold_hdr(s3, thresh, knee);
    let bloom_rgb = (b0 + b1 + b2 + b3) * 0.25;

    // Screen-Space Crepuscular God Rays (radial depth-occlusion march toward projected sun)
    var god_ray = 0.0;
    let storm = u_bg.wind_storm.z;
    let precip_amt = max(u_bg.weather_a.x, u_bg.weather_a.y);
    let low_mid_cld = clamp(u_bg.weather_b.x * 0.88 + u_bg.weather_b.y * 0.72, 0.0, 1.0);
    let beam_trans = u_bg.sun_beam_rgb.w;
    let gate_closed = 1.0 - clamp(beam_trans * 1.15, 0.0, 1.0);
    let overcast = clamp(max(storm, max(precip_amt * 0.88, low_mid_cld * (0.35 + 0.65 * gate_closed))), 0.0, 1.0);
    let collimated = clamp(beam_trans * (1.0 - overcast * 0.88) * (1.0 - precip_amt * 0.75), 0.0, 1.0);
    let day_god = smoothstep(-3.0, 2.5, sun_el) * collimated;

    if (day_god > 0.05) {
        let sun_dir = normalize(u_bg.sun_dir.xyz);
        let far_sun = u_bg.camera_pos.xyz + sun_dir * 80000.0;
        let sun_clip = u_bg.view_proj * vec4<f32>(far_sun, 1.0);
        if (sun_clip.w > 0.1) {
            let sun_ndc = sun_clip.xy / sun_clip.w;
            let sun_uv = vec2<f32>(sun_ndc.x * 0.5 + 0.5, 0.5 - sun_ndc.y * 0.5);
            // Smoothly fade god rays if sun moves well off-screen
            let off_dist = max(abs(sun_uv.x - 0.5), abs(sun_uv.y - 0.5));
            let screen_vis = 1.0 - smoothstep(0.55, 1.35, off_dist);
            if (screen_vis > 0.01) {
                // Reconstruct pixel world ray for Mie forward-scattering cone alignment
                let ndc = vec2<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
                let p_far = u_bg.inv_view_proj * vec4<f32>(ndc, 1.0, 1.0);
                let ray_dir = normalize(p_far.xyz / p_far.w - u_bg.camera_pos.xyz);
                let cos_sun = max(dot(ray_dir, sun_dir), 0.0);
                let mie_cone = pow(cos_sun, 3.5);

                if (mie_cone > 0.02) {
                    let depth_dims = vec2<i32>(textureDimensions(t_depth_bg, 0));
                    let max_coord = depth_dims - vec2<i32>(1, 1);
                    let jitter = ign_dither(in.clip_pos.xy);
                    let delta = (sun_uv - in.uv) * (0.90 / 24.0);
                    var cur_uv = in.uv + delta * jitter;
                    var illum = 1.0;
                    var accum = 0.0;
                    for (var i = 0; i < 24; i = i + 1) {
                        cur_uv += delta;
                        if (cur_uv.x < 0.0 || cur_uv.x > 1.0 || cur_uv.y < 0.0 || cur_uv.y > 1.0) {
                            break;
                        }
                        let c_px = clamp(vec2<i32>(cur_uv * vec2<f32>(depth_dims)), vec2<i32>(0), max_coord);
                        let d = textureLoad(t_depth_bg, c_px, 0);
                        // Sky pixels (`d >= 0.99985`) transmit golden shafts; ridges & bridge towers occlude them!
                        let sky_open = select(0.0, 1.0, d >= 0.99985);
                        accum += sky_open * illum;
                        illum *= 0.935;
                    }
                    let radial = accum / 14.5;
                    let low_sun_boost = 0.55 + 0.75 * smoothstep(28.0, 2.0, sun_el);
                    god_ray = clamp(radial * mie_cone * screen_vis * day_god * low_sun_boost, 0.0, 1.6);
                }
            }
        }
    }

    return vec4<f32>(bloom_rgb, god_ray);
}

// -----------------------------------------------------------------------------
// PASS B & C: Quarter-Res Separable 9-Tap Gaussian Blur (Horizontal & Vertical)
// -----------------------------------------------------------------------------
@group(0) @binding(0) var t_blur_src: texture_2d<f32>;
@group(0) @binding(1) var s_blur_lin: sampler;

fn blur_1d(uv: vec2<f32>, step_uv: vec2<f32>) -> vec4<f32> {
    // Smooth wide-kernel Gaussian weights (symmetric 9-tap, sum = 1.0)
    var acc = textureSampleLevel(t_blur_src, s_blur_lin, uv, 0.0) * 0.204164;
    acc += (textureSampleLevel(t_blur_src, s_blur_lin, uv + step_uv * 1.407333, 0.0)
          + textureSampleLevel(t_blur_src, s_blur_lin, uv - step_uv * 1.407333, 0.0)) * 0.304005;
    acc += (textureSampleLevel(t_blur_src, s_blur_lin, uv + step_uv * 3.294215, 0.0)
          + textureSampleLevel(t_blur_src, s_blur_lin, uv - step_uv * 3.294215, 0.0)) * 0.093913;
    return acc;
}

@fragment
fn fs_blur_h(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(t_blur_src, 0));
    let step_uv = vec2<f32>(1.0 / max(dims.x, 1.0), 0.0);
    return blur_1d(in.uv, step_uv);
}

@fragment
fn fs_blur_v(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(t_blur_src, 0));
    let step_uv = vec2<f32>(0.0, 1.0 / max(dims.y, 1.0));
    return blur_1d(in.uv, step_uv);
}

// -----------------------------------------------------------------------------
// PASS D: Full-Res AgX Filmic Tonemap + HDR Bloom + God Rays + Single-Pass FXAA
// -----------------------------------------------------------------------------
@group(0) @binding(0) var<uniform> u_c: SceneUniforms;
@group(0) @binding(1) var t_hdr_c: texture_2d<f32>;
@group(0) @binding(2) var t_bloom_c: texture_2d<f32>;
@group(0) @binding(3) var s_lin_c: sampler;

// Blender 4.0 / Troy Sobotka AgX Filmic Tone Mapping (natural golden sunset highlights, zero salmon/neon clipping!)
fn agx_default_contrast_approx(x: vec3<f32>) -> vec3<f32> {
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * x4 * x2
        - 40.14 * x4 * x
        + 31.96 * x4
        - 6.868 * x2 * x
        + 0.4298 * x2
        + 0.1191 * x
        - 0.00232;
}

fn agx_tonemap_srgb(col_in: vec3<f32>) -> vec3<f32> {
    // AgX inset matrix (column-major WGSL mat3x3)
    let agx_mat = mat3x3<f32>(
        vec3<f32>(0.842479062253094,  0.0423282422610123, 0.0423756549057051),
        vec3<f32>(0.0784335999999992, 0.878468636469772,  0.0784336),
        vec3<f32>(0.0792237451477643, 0.0791661274605434, 0.879142973793104),
    );
    // AgX outset matrix
    let agx_mat_inv = mat3x3<f32>(
        vec3<f32>( 1.19687900512017,  -0.0528968517574562, -0.0529716355144438),
        vec3<f32>(-0.0980208811401368, 1.15190312990417,   -0.0980434501171241),
        vec3<f32>(-0.0990297440797205, -0.0989611768448433, 1.15107367264116),
    );

    let min_ev = -12.47393;
    let max_ev = 4.026069;

    // Photographic exposure metering (lifts midtones ~0.45 stops to match golden-hour sunlit landscapes while keeping night velvety)
    var val = max(col_in * 1.62, vec3<f32>(1e-6));
    val = agx_mat * val;
    val = clamp(log2(max(val, vec3<f32>(1e-6))), vec3<f32>(min_ev), vec3<f32>(max_ev));
    val = (val - min_ev) / (max_ev - min_ev);
    val = agx_default_contrast_approx(val);
    val = clamp(agx_mat_inv * val, vec3<f32>(0.0), vec3<f32>(1.0));

    // AgX "Punchy" photographic look: crisp micro-contrast & rich sunset/alpenglow saturation without crushing hills
    let luma = dot(val, vec3<f32>(0.2126, 0.7152, 0.0722));
    val = pow(val, vec3<f32>(1.06));
    val = clamp(vec3<f32>(luma) + 1.18 * (val - vec3<f32>(luma)), vec3<f32>(0.0), vec3<f32>(1.0));
    return val;
}

fn srgb_luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.299, 0.587, 0.114));
}

fn shade_pixel(uv: vec2<f32>, bloom_add: vec3<f32>) -> vec3<f32> {
    let hdr = textureSampleLevel(t_hdr_c, s_lin_c, uv, 0.0).rgb;
    return agx_tonemap_srgb(hdr + bloom_add);
}

@fragment
fn fs_composite(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(t_hdr_c, 0));
    let rcp = vec2<f32>(1.0) / max(dims, vec2<f32>(1.0));

    let sun_el = u_c.sun_dir.w;
    let night_vis = smoothstep(-2.0, -11.0, sun_el);
    let golden = smoothstep(-2.5, 3.0, sun_el) * (1.0 - smoothstep(10.0, 24.0, sun_el));

    // Sample wide blurred HDR bloom (rgb) + smooth crepuscular god-ray shafts (a)
    let bg = textureSampleLevel(t_bloom_c, s_lin_c, in.uv, 0.0);
    let bloom_strength = mix(0.28, 0.36, night_vis);
    let fire_rgb = clamp(u_c.sky_fire_color.rgb, vec3<f32>(0.35), vec3<f32>(1.35));
    let god_base = mix(vec3<f32>(1.0, 0.93, 0.80), vec3<f32>(1.0, 0.58, 0.24), golden * 0.85);
    let god_col = mix(god_base, fire_rgb, clamp(u_c.sky_fire_color.w * 0.45, 0.0, 0.45));
    let bloom_add = bg.rgb * bloom_strength + god_col * (bg.a * 0.36);

    // Single-Pass Edge-Directed FXAA on AgX sRGB output (crisp Golden Gate cables & ridges!)
    let rgb_m = shade_pixel(in.uv, bloom_add);
    let rgb_nw = shade_pixel(in.uv + vec2<f32>(-rcp.x, -rcp.y), bloom_add);
    let rgb_ne = shade_pixel(in.uv + vec2<f32>( rcp.x, -rcp.y), bloom_add);
    let rgb_sw = shade_pixel(in.uv + vec2<f32>(-rcp.x,  rcp.y), bloom_add);
    let rgb_se = shade_pixel(in.uv + vec2<f32>( rcp.x,  rcp.y), bloom_add);

    let l_m = srgb_luma(rgb_m);
    let l_nw = srgb_luma(rgb_nw);
    let l_ne = srgb_luma(rgb_ne);
    let l_sw = srgb_luma(rgb_sw);
    let l_se = srgb_luma(rgb_se);

    let l_min = min(l_m, min(min(l_nw, l_ne), min(l_sw, l_se)));
    let l_max = max(l_m, max(max(l_nw, l_ne), max(l_sw, l_se)));
    let l_range = l_max - l_min;

    var final_rgb = rgb_m;
    if (l_range > max(0.055, l_max * 0.125)) {
        var dir = vec2<f32>(
            -((l_nw + l_ne) - (l_sw + l_se)),
             ((l_nw + l_sw) - (l_ne + l_se)),
        );
        let dir_reduce = max((l_nw + l_ne + l_sw + l_se) * 0.03125, 1.0 / 128.0);
        let rcp_dir_min = 1.0 / (min(abs(dir.x), abs(dir.y)) + dir_reduce);
        dir = clamp(dir * rcp_dir_min, vec2<f32>(-6.0), vec2<f32>(6.0)) * rcp;

        let rgb_a = 0.5 * (
            shade_pixel(in.uv + dir * (1.0 / 3.0 - 0.5), bloom_add)
          + shade_pixel(in.uv + dir * (2.0 / 3.0 - 0.5), bloom_add)
        );
        let rgb_b = rgb_a * 0.5 + 0.25 * (
            shade_pixel(in.uv + dir * -0.5, bloom_add)
          + shade_pixel(in.uv + dir *  0.5, bloom_add)
        );
        let l_b = srgb_luma(rgb_b);
        final_rgb = select(rgb_b, rgb_a, l_b < l_min || l_b > l_max);
    }

    // Subtle photographic corner vignette (restrained so HUD & wide landscapes stay luminous)
    let vig_p = in.uv * 2.0 - vec2<f32>(1.0);
    let vig = 1.0 - 0.10 * smoothstep(0.55, 1.65, dot(vig_p, vig_p));
    final_rgb *= vig;

    // Anti-banding triangular dither (±0.45 LSB in 8-bit sRGB) for silky twilight sky gradients
    let dither = (ign_dither(in.clip_pos.xy) - 0.5) * (0.9 / 255.0);
    return vec4<f32>(clamp(final_rgb + vec3<f32>(dither), vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
