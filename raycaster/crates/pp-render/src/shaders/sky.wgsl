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
    comp_origin: vec4<f32>,
    comp_forward: vec4<f32>,
    comp_right: vec4<f32>,
    comp_up: vec4<f32>,
    comp_focals: vec4<f32>,
    sky_fire_color: vec4<f32>,  // rgb = SkyDomeFireReport fire/alpenglow RGB, w = fire_boost [0..1]
    moon_dir: vec4<f32>,        // xyz = normalized moon dir, w = illuminated_fraction [0..1]
    gal_center: vec4<f32>,      // xyz = Sagittarius A* (l=0, b=0) world dir
    gal_east: vec4<f32>,        // xyz = Cygnus (l=+90, b=0) world dir
    gal_north: vec4<f32>,       // xyz = North Galactic Pole (b=+90) world dir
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

// 3D celestial-sphere hash & value noise (locked to Galactic coordinates -> ZERO camera-pan swimming!)
fn hash31(p: vec3<f32>) -> f32 {
    var p3 = fract(p * 0.1031);
    p3 += dot(p3, p3.yzx + vec3<f32>(33.33));
    return fract((p3.x + p3.y) * p3.z);
}

fn hash33(p: vec3<f32>) -> vec3<f32> {
    var p3 = fract(p * vec3<f32>(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yxz + vec3<f32>(33.33));
    return fract((p3.xxy + p3.yxx) * p3.zyx);
}

fn vnoise3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u3 = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(
            mix(hash31(i + vec3<f32>(0.0, 0.0, 0.0)), hash31(i + vec3<f32>(1.0, 0.0, 0.0)), u3.x),
            mix(hash31(i + vec3<f32>(0.0, 1.0, 0.0)), hash31(i + vec3<f32>(1.0, 1.0, 0.0)), u3.x),
            u3.y,
        ),
        mix(
            mix(hash31(i + vec3<f32>(0.0, 0.0, 1.0)), hash31(i + vec3<f32>(1.0, 0.0, 1.0)), u3.x),
            mix(hash31(i + vec3<f32>(0.0, 1.0, 1.0)), hash31(i + vec3<f32>(1.0, 1.0, 1.0)), u3.x),
            u3.y,
        ),
        u3.z,
    );
}

fn fbm3_sky(p_in: vec3<f32>) -> f32 {
    var p = p_in;
    var acc = 0.0;
    var amp = 0.52;
    for (var i = 0; i < 5; i = i + 1) {
        acc += amp * vnoise3(p);
        p = p * 2.07 + vec3<f32>(13.1, 7.7, 5.3);
        amp *= 0.50;
    }
    return acc;
}

// Crisp single-layer 3D Voronoi starfield on the celestial sphere with Planck blackbody star colors
fn star_layer(g_dir: vec3<f32>, cell_scale: f32, threshold: f32, brightness: f32, radius: f32) -> vec3<f32> {
    let p = g_dir * cell_scale;
    let id = floor(p);
    let f = fract(p);
    let rnd = hash33(id);
    if (rnd.x < threshold) {
        return vec3<f32>(0.0);
    }
    let center = vec3<f32>(0.18) + rnd * 0.64;
    let d = length(f - center);
    let core = exp(-(d * d) / max(radius * radius, 0.0004));
    // Power-law stellar magnitude distribution (a few dazzling 1st-mag stars, many faint pinpoint stars)
    let mag_u = (rnd.x - threshold) / max(1.0 - threshold, 0.01);
    let mag = pow(mag_u, 2.8) * brightness;
    // Realistic star temperature palette: blue-white O/B -> crisp white A/F -> warm golden K/M
    let temp = rnd.y;
    var star_col = mix(vec3<f32>(0.68, 0.82, 1.0), vec3<f32>(1.0, 0.98, 0.94), smoothstep(0.0, 0.58, temp));
    star_col = mix(star_col, vec3<f32>(1.0, 0.78, 0.52), smoothstep(0.58, 1.0, temp));
    return star_col * core * mag;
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
    let low_sun_dim = smoothstep(-2.0, 14.0, sun_el);
    let storm = u.wind_storm.z;
    let fire = max(u.wind_storm.w, u.sky_fire_color.w);
    let fire_rgb = clamp(u.sky_fire_color.rgb, vec3<f32>(0.25), vec3<f32>(1.35));
    let beam_trans = u.sun_beam_rgb.w;
    let precip_amt = max(u.weather_a.x, u.weather_a.y);
    let low_mid_cld = clamp(u.weather_b.x * 0.88 + u.weather_b.y * 0.72, 0.0, 1.0);
    let gate_closed = 1.0 - clamp(beam_trans * 1.15, 0.0, 1.0);
    let overcast = clamp(
        max(storm, max(precip_amt * 0.88, low_mid_cld * (0.35 + 0.65 * gate_closed))),
        0.0,
        1.0,
    );
    let warm_beam_fac = golden * clamp(beam_trans * 1.25, 0.0, 1.0) * (1.0 - overcast * 0.92);

    let up = max(dir.y, 0.0);
    let cos_sun = max(dot(dir, sun_dir), 0.0);
    // Azimuthal alignment with sun (keeps golden warmth concentrated toward sun, cool cobalt opposite!)
    let sun_az_align = clamp(
        dot(normalize(dir.xz + vec2<f32>(1e-5)), normalize(sun_dir.xz + vec2<f32>(1e-5))) * 0.5 + 0.5,
        0.0,
        1.0,
    );

    // Rich deep alpine cobalt zenith (darkens cleanly into astronomical midnight indigo)
    let zenith_day = vec3<f32>(0.045, 0.145, 0.42);
    let zenith_gold = vec3<f32>(0.032, 0.095, 0.30);
    let zenith_night = vec3<f32>(0.005, 0.010, 0.026);
    var zenith = mix(zenith_night, mix(zenith_day, zenith_gold, warm_beam_fac * 0.65 + twilight * 0.8), day_fac);

    // Horizon transitions smoothly from cool misty blue away from sun -> luminous peach/crimson fire when gate is open!
    let horiz_cool = vec3<f32>(0.34, 0.48, 0.72);
    let horiz_warm_base = mix(vec3<f32>(0.96, 0.52, 0.22), vec3<f32>(1.00, 0.36, 0.18), fire * 0.7);
    let horiz_warm = mix(horiz_warm_base, fire_rgb * 1.05, clamp(u.sky_fire_color.w * 0.52, 0.0, 0.52));
    let horiz_day_gold = mix(
        horiz_cool,
        horiz_warm,
        warm_beam_fac * (0.28 + 0.72 * pow(sun_az_align, 1.6)),
    );
    let horiz_twi = mix(vec3<f32>(0.18, 0.16, 0.34), mix(vec3<f32>(0.62, 0.22, 0.28), fire_rgb * 0.82, u.sky_fire_color.w * 0.48), sun_az_align * clamp(beam_trans * 1.3, 0.0, 1.0));
    var horizon = mix(vec3<f32>(0.012, 0.020, 0.044), horiz_day_gold, day_fac);
    horizon = mix(horizon, horiz_twi, twilight * 0.65 * (1.0 - overcast * 0.85));

    // Overcast/storm background atmospheric scattering turns true neutral cool winter cloud-deck grey
    // (zero cobalt Rayleigh blue leaking through snowstorms or 100% overcast ceilings!)
    let winter_dim = clamp(precip_amt * 0.85 + (1.0 - low_sun_dim) * 0.55, 0.0, 1.0);
    let storm_zenith = mix(vec3<f32>(0.118, 0.124, 0.134), vec3<f32>(0.068, 0.072, 0.080), winter_dim) * (0.18 + 0.82 * day_fac);
    let storm_horiz = mix(vec3<f32>(0.215, 0.222, 0.232), vec3<f32>(0.138, 0.144, 0.154), winter_dim) * (0.18 + 0.82 * day_fac);
    let overcast_full = smoothstep(0.0, 0.88, overcast);
    zenith = mix(zenith, storm_zenith, overcast_full);
    horizon = mix(horizon, storm_horiz, overcast_full);

    // Crisp Rayleigh horizon curve
    let h_curve = pow(1.0 - up, 4.4);
    var sky = mix(zenith, horizon, h_curve);

    // Subtle Belt of Venus rose-lavender glow + deep slate-indigo Earth's Shadow rising opposite sunset!
    let anti_sun = clamp(1.0 - sun_az_align, 0.0, 1.0);
    let earth_shadow = (1.0 - smoothstep(0.015, 0.095, up)) * pow(anti_sun, 1.8) * (golden * 0.45 + twilight * 0.95) * (1.0 - overcast * 0.95);
    sky = mix(sky, vec3<f32>(0.028, 0.044, 0.105) * (0.25 + 0.75 * day_fac), clamp(earth_shadow * 0.75, 0.0, 0.75));
    let venus_band = smoothstep(0.03, 0.11, up) * (1.0 - smoothstep(0.11, 0.30, up)) * pow(anti_sun, 1.5);
    let venus_col = mix(vec3<f32>(0.38, 0.15, 0.26), fire_rgb * vec3<f32>(0.62, 0.34, 0.56), u.sky_fire_color.w * 0.55);
    sky += venus_col * venus_band * (warm_beam_fac * 0.42 + twilight * 0.55 * (1.0 - overcast)) * (1.0 - overcast * 0.95);

    // Mie forward-scattering solar aureole & HDR sun disc (blooms naturally in post_process.wgsl!)
    let collimated = clamp(beam_trans * (1.0 - overcast * 0.90), 0.0, 1.0);
    let mie_wide = pow(cos_sun, 6.0) * (0.24 + 0.52 * golden) * collimated;
    let mie_core = pow(cos_sun, 128.0) * 1.25 * collimated * (1.0 - overcast * 0.95);
    let sun_disc = smoothstep(0.99978, 0.99993, dot(dir, sun_dir)) * 10.5 * collimated * (1.0 - overcast * 0.98);
    let sun_col = mix(vec3<f32>(1.0, 0.95, 0.85), vec3<f32>(1.0, 0.56, 0.18), warm_beam_fac * 0.88 + twilight * 0.9 * (1.0 - overcast));
    sky += sun_col * (mie_wide * 0.55 + mie_core * 0.95 + sun_disc) * day_fac;

    // -------------------------------------------------------------------------
    // Astronomically Exact Night Sky: Milky Way Core, Great Rift Dust Lanes,
    // 3D Starfield, Subtle Airglow & Phase-Lit Moon Disc!
    // -------------------------------------------------------------------------
    let night_vis = smoothstep(-2.5, -12.5, sun_el);
    let clear_sky = 1.0 - clamp(overcast * 0.92 + u.weather_b.z * 0.18, 0.0, 0.96);
    let horizon_ext = smoothstep(-0.02, 0.15, dir.y);

    // Physical lunar sky-wash & real phase-lit Moon disc (visible from late golden hour through night)
    let moon_vec = normalize(u.moon_dir.xyz + vec3<f32>(0.0, 1e-6, 0.0));
    let moon_illum = clamp(u.moon_dir.w, 0.0, 1.0);
    let moon_up = smoothstep(-0.02, 0.10, moon_vec.y);
    let moon_wash = moon_up * moon_illum * (1.0 - overcast * 0.65);

    if (night_vis > 0.01 && dir.y > -0.02) {
        // Transform world ray into exact Galactic coordinates (gx=l0/Core, gy=l+90/Cygnus, gz=NGP)
        let gx = dot(dir, u.gal_center.xyz);
        let gy = dot(dir, u.gal_east.xyz);
        let gz = dot(dir, u.gal_north.xyz);
        let g_dir = normalize(vec3<f32>(gx, gy, gz));
        let gal_lat = asin(clamp(g_dir.z, -1.0, 1.0));   // [-pi/2, +pi/2]
        let gal_lon = atan2(g_dir.y, g_dir.x);            // [-pi, +pi], 0 = Sagittarius A* Core

        // Subtle green-teal natural atmospheric airglow near low dark horizons
        let airglow_band = smoothstep(0.01, 0.09, dir.y) * (1.0 - smoothstep(0.10, 0.34, dir.y));
        sky += vec3<f32>(0.008, 0.022, 0.018) * airglow_band * night_vis * clear_sky * (1.0 - moon_wash * 0.5);

        // Soft lunar sky-dome wash (bright Moon gently raises background blue & dims faint Milky Way dust)
        let cos_moon = max(dot(dir, moon_vec), 0.0);
        sky += vec3<f32>(0.016, 0.024, 0.045) * moon_wash * night_vis * (0.35 + 0.65 * pow(cos_moon, 2.0));

        // 1. Milky Way Galactic Plane + Sagittarius A* Bulge + Cygnus/Carina Star Clouds
        let mw_darkness = clamp(1.0 - moon_wash * 0.68, 0.22, 1.0);
        let plane_broad = exp(-(gal_lat * gal_lat) / 0.056);
        let plane_spine = exp(-(gal_lat * gal_lat) / 0.011);
        // Core bulge centered at Sagittarius A* (gal_lon = 0, gal_lat = 0)
        let core_lon = exp(-(gal_lon * gal_lon) / 0.30);
        let core_bulge = core_lon * exp(-(gal_lat * gal_lat) / 0.022);
        // Secondary Cygnus star cloud (l ≈ +1.30 rad / +75°) and Carina (l ≈ -1.22 rad / -70°)
        let cyg_d = gal_lon - 1.30;
        let car_d = gal_lon + 1.22;
        let arm_clouds = 0.56 * exp(-(cyg_d * cyg_d) / 0.42) + 0.48 * exp(-(car_d * car_d) / 0.40);
        let lon_profile = 0.30 + 0.88 * core_lon + arm_clouds;

        // Multi-scale billowing stellar clouds & crisp dark Great Rift / Dark Horse dust lanes
        let cloud_n = fbm3_sky(g_dir * 5.2 + vec3<f32>(1.7, -2.3, 0.9));
        let detail_n = fbm3_sky(g_dir * 15.5 - vec3<f32>(4.1, 2.8, 1.4));
        let rift_n = fbm3_sky(g_dir * 8.4 + vec3<f32>(0.0, gal_lat * 5.5, 2.4));
        let dust_fine = fbm3_sky(g_dir * 19.0 + vec3<f32>(2.9, -1.7, 3.8));
        // Great Rift dark dust lane hugs the galactic equator (`|b| < 4.5°`), strongest near Core -> Cygnus
        let rift_offset = (rift_n - 0.5) * 0.078 + (dust_fine - 0.5) * 0.022;
        let rift_band = exp(-((gal_lat - rift_offset) * (gal_lat - rift_offset)) / 0.0019);
        let rift_mask = smoothstep(0.32, 0.68, rift_n * 0.72 + dust_fine * 0.28)
            * rift_band
            * (0.62 + 0.38 * smoothstep(-0.6, 1.5, gal_lon));
        // Secondary Dark Horse / Pipe Nebula silhouette flanking the Galactic Core
        let dark_horse = exp(-(((gal_lat - 0.062) * (gal_lat - 0.062)) / 0.0014 + ((gal_lon - 0.08) * (gal_lon - 0.08)) / 0.045))
            * smoothstep(0.36, 0.66, dust_fine);
        let dust_trans = 1.0 - clamp(rift_mask * 0.92 + dark_horse * 0.74, 0.0, 0.92);

        // Photorealistic Milky Way color palette: deep indigo halo -> golden-amber core -> subtle H-alpha rose
        let outer_halo_col = vec3<f32>(0.085, 0.125, 0.22) * plane_broad * (0.48 + 0.78 * cloud_n) * lon_profile;
        let star_cloud_col = mix(vec3<f32>(0.36, 0.44, 0.60), vec3<f32>(0.90, 0.60, 0.34), core_lon * 0.86)
            * plane_spine * (0.38 + 1.08 * cloud_n * detail_n * 1.48) * lon_profile;
        let core_glow_col = vec3<f32>(0.96, 0.62, 0.32) * core_bulge * (0.55 + 0.85 * detail_n);
        let h_alpha = vec3<f32>(0.68, 0.14, 0.28) * core_bulge * smoothstep(0.55, 0.79, detail_n) * 0.30;

        let milky_way = (outer_halo_col * 0.38 * mix(1.0, dust_trans, 0.68)
            + (star_cloud_col * 0.30 + core_glow_col * 0.30 + h_alpha) * dust_trans)
            * night_vis * clear_sky * horizon_ext * mw_darkness;
        sky += milky_way;

        // 2. Three-tier 3D Celestial-Sphere Starfield (denser along the Milky Way band, crisp through dust gaps!)
        let mw_star_boost = 1.0 + plane_broad * 1.85 * (0.35 + 0.65 * dust_trans);
        let stars_bright = star_layer(g_dir, 58.0, 0.905, 2.25, 0.068);
        let stars_med = star_layer(g_dir, 128.0, 0.86 - plane_broad * 0.09, 1.05 * mw_star_boost, 0.088);
        let stars_fine = star_layer(g_dir, 240.0, 0.82 - plane_spine * 0.13, 0.54 * mw_star_boost, 0.105);
        let star_vis = night_vis * clear_sky * smoothstep(-0.01, 0.11, dir.y);
        sky += (stars_bright + (stars_med + stars_fine) * (0.45 + 0.55 * mw_darkness)) * star_vis;
    }

    // 3. Real Phase-Lit Moon Disc & Lunar Aureole (renders whenever Moon is above horizon!)
    if (moon_vec.y > -0.02 && moon_illum > 0.02 && clear_sky > 0.08) {
        let cos_m = dot(dir, moon_vec);
        // Slightly magnified photographic 0.58° lunar angular radius so Moon reads crisply on wide lenses
        let moon_ang_cos = 0.999935;
        let moon_aureole = pow(max(cos_m, 0.0), 48.0) * 0.18 * moon_illum * (0.25 + 0.75 * night_vis) * clear_sky;
        let moon_glow = pow(max(cos_m, 0.0), 650.0) * 0.65 * moon_illum * (0.25 + 0.75 * night_vis) * clear_sky;
        sky += vec3<f32>(0.76, 0.83, 0.96) * (moon_aureole + moon_glow);
        if (cos_m > moon_ang_cos - 0.00004) {
            let disc = smoothstep(moon_ang_cos - 0.000035, moon_ang_cos + 0.00001, cos_m);
            // Subtle lunar maria shading + phase limb brightness
            let maria = 0.78 + 0.22 * vnoise3(dir * 95.0);
            let lit_moon = vec3<f32>(0.94, 0.95, 0.98) * maria * (0.35 + 0.65 * moon_illum);
            let moon_strength = mix(0.32, 2.45, night_vis + twilight * 0.6);
            sky = mix(sky, lit_moon * moon_strength, disc * clear_sky);
        }
    }

    // 4. Seamless Infinite Coastal Ocean Plane (eliminates square 28 km sea-level patch corners!)
    // Active whenever the terrain has sea-level ocean (`min_elev_m < 6.0`) and camera looks below geometric horizon.
    let min_z = u.terrain_params.z;
    if (min_z < 6.0 && u.camera_pos.y > 1.0) {
        // Exact curved-Earth geometric horizon dip angle: sin(dip) ≈ sqrt(2*h / R_earth)
        let h_cam = max(u.camera_pos.y, 1.0);
        let horizon_dip = -sqrt(2.0 * h_cam / 6371000.0);
        if (dir.y < horizon_dip) {
            let t_sea = clamp(-h_cam / min(dir.y, -0.0004), 50.0, 220000.0);
            let hit_xz = u.camera_pos.xz + dir.xz * t_sea;
            let wt = u.camera_pos.w;

            // Organic multi-octave rotated FBM wave gradients (ZERO periodic parallel stripes!)
            let d_fade = 1.0 - smoothstep(8000.0, 58000.0, t_sea) * 0.80;
            let p_a = hit_xz * 0.0042 + vec2<f32>(wt * 0.14, -wt * 0.09);
            let p_b = mat2x2<f32>(0.80, -0.60, 0.60, 0.80) * (hit_xz * 0.0115) + vec2<f32>(-wt * 0.22, wt * 0.16);
            let e_w = 0.18;
            let h0_a = vnoise3(vec3<f32>(p_a, wt * 0.06));
            let hx_a = vnoise3(vec3<f32>(p_a + vec2<f32>(e_w, 0.0), wt * 0.06));
            let hz_a = vnoise3(vec3<f32>(p_a + vec2<f32>(0.0, e_w), wt * 0.06));
            let h0_b = vnoise3(vec3<f32>(p_b, -wt * 0.09));
            let hx_b = vnoise3(vec3<f32>(p_b + vec2<f32>(e_w, 0.0), -wt * 0.09));
            let hz_b = vnoise3(vec3<f32>(p_b + vec2<f32>(0.0, e_w), -wt * 0.09));
            let gx = ((hx_a - h0_a) * 0.22 + (hx_b - h0_b) * 0.16) * d_fade;
            let gz = ((hz_a - h0_a) * 0.22 + (hz_b - h0_b) * 0.16) * d_fade;
            let ocean_n = normalize(vec3<f32>(gx, 1.0, gz));

            let view_dir = -dir;
            let ndotv = max(dot(ocean_n, view_dir), 0.0);
            let fresnel = 0.03 + 0.97 * pow(1.0 - ndotv, 5.0);

            let deep_col = vec3<f32>(0.008, 0.028, 0.064) * (0.18 + 0.82 * day_fac) * (1.0 - overcast * 0.42);
            let refl_dir = reflect(dir, ocean_n);
            let refl_sun_az = clamp(
                dot(normalize(refl_dir.xz + vec2<f32>(1e-5)), normalize(sun_dir.xz + vec2<f32>(1e-5))) * 0.5 + 0.5,
                0.0,
                1.0,
            );
            let sky_refl_clear = mix(
                vec3<f32>(0.09, 0.21, 0.44),
                horiz_warm,
                warm_beam_fac * (0.26 + 0.74 * pow(refl_sun_az, 1.7)),
            );
            let sky_refl = mix(sky_refl_clear, storm_horiz * 0.92, overcast * 0.92) * (0.15 + 0.85 * day_fac);

            let half_v = normalize(sun_dir + view_dir);
            let ndoth = max(dot(ocean_n, half_v), 0.0);
            let spec_tight = pow(ndoth, 340.0) * 6.5;
            let spec_broad = pow(ndoth, 32.0) * 0.48 * (0.5 + 0.5 * warm_beam_fac);
            let beam_tint = mix(vec3<f32>(1.0), clamp(u.sun_beam_rgb.rgb * 1.4, vec3<f32>(0.30), vec3<f32>(1.30)), 0.52);
            let water_spec = (spec_tight + spec_broad) * sun_col * beam_tint * collimated * day_fac;

            var sea_col = mix(deep_col, sky_refl, clamp(0.14 + 0.82 * fresnel, 0.0, 0.96)) + water_spec;

            // Exact matching atmospheric aerial perspective into the curved horizon
            let aod = u.fog_params.w;
            let haze_k = 0.000014 + aod * 0.000062 + overcast * 0.000024 + u.weather_a.x * 0.000022 + u.weather_a.y * 0.000032;
            let h_cam_s = h_cam / 2400.0;
            let height_integ = select(1.0, (1.0 - exp(-h_cam_s)) / h_cam_s, h_cam_s > 0.01);
            let sea_haze = 1.0 - exp(-t_sea * haze_k * (0.42 + 0.58 * height_integ));
            let horiz_clear_h = (mix(horiz_cool, horiz_warm, warm_beam_fac * (0.28 + 0.72 * pow(sun_az_align, 1.6))) + sun_col * mie_wide * 0.55) * (0.14 + 0.86 * day_fac);
            let haze_col = mix(horiz_clear_h, storm_horiz, overcast * 0.95);
            // Soft feather right at the curved horizon line so sea melts invisibly into sky
            let horiz_feather = smoothstep(horizon_dip, horizon_dip - 0.0045, dir.y);
            sea_col = mix(sea_col, haze_col, clamp(sea_haze * mix(0.84, 0.86, overcast), 0.0, 0.94));
            sky = mix(sky, sea_col, horiz_feather);
        }
    }

    // Output pure linear HDR radiance (tonemapped + bloomed + FXAA'd in post_process.wgsl!)
    return vec4<f32>(max(sky, vec3<f32>(0.0)), 1.0);
}
