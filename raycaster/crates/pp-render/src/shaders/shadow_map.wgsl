// High-Precision 96-Step GPU Compute Terrain Shadow Map (`1024x1024` Rgba8Unorm)
// Runs ONLY when sun direction or terrain changes — turning per-frame terrain & 35k-tree
// shadowing into a single O(1) bilinear texture lookup (~10x FPS boost during orbit/pan!).

struct ShadowUniforms {
    sun_dir: vec4<f32>,        // xyz = normalized sun dir (+X East, +Y Up, +Z South), w = sun_el_deg
    terrain_params: vec4<f32>, // x = span_m, y = near_span_m, z = min_elev_m, w = max_elev_m
};

@group(0) @binding(0) var<uniform> su: ShadowUniforms;
@group(0) @binding(1) var t_height: texture_2d<f32>;
@group(0) @binding(2) var out_shadow: texture_storage_2d<rgba8unorm, write>;

fn sample_height_bilinear(uv: vec2<f32>, dims: vec2<f32>) -> f32 {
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

@compute @workgroup_size(16, 16, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims_u = textureDimensions(t_height, 0);
    if (gid.x >= dims_u.x || gid.y >= dims_u.y) {
        return;
    }

    let sun_dir = normalize(su.sun_dir.xyz);
    if (sun_dir.y <= 0.002) {
        textureStore(out_shadow, vec2<i32>(gid.xy), vec4<f32>(0.0, 0.0, 1.0, 1.0));
        return;
    }

    let dims = vec2<f32>(dims_u);
    let uv0 = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / dims;
    let span = su.terrain_params.x;
    let half = span * 0.5;
    let east0 = -half + uv0.x * span;
    let north0 = -half + uv0.y * span;
    let z0 = textureLoad(t_height, vec2<i32>(gid.xy), 0).r;

    let horiz = vec2<f32>(sun_dir.x, -sun_dir.z);
    let horiz_len = length(horiz);
    if (horiz_len < 1e-4) {
        textureStore(out_shadow, vec2<i32>(gid.xy), vec4<f32>(1.0, 0.0, 1.0, 1.0));
        return;
    }

    let dir_en = horiz / horiz_len;
    let slope_per_m = sun_dir.y / horiz_len;
    let max_z = su.terrain_params.w + 180.0;

    // 96 adaptive steps with ultra-fine near spacing (14 m -> 320 m) for razor-sharp ridge & notch shadows
    var dist_m = 14.0;
    var step_m = 14.0;
    var min_clear_ratio = 1.0;
    var blocked = false;
    var grazing = 0.0;

    for (var i = 0; i < 96; i = i + 1) {
        let p_east = east0 + dir_en.x * dist_m;
        let p_north = north0 + dir_en.y * dist_m;
        let uv = vec2<f32>((p_east + half) / span, (p_north + half) / span);
        if (uv.x < 0.001 || uv.x > 0.999 || uv.y < 0.001 || uv.y > 0.999) {
            break;
        }
        let h_sample = sample_height_bilinear(uv, dims);
        let ray_z = z0 + slope_per_m * dist_m;
        let diff = h_sample - ray_z;
        if (diff > 0.0) {
            blocked = true;
            break;
        }
        // Physical 0.533 deg solar disc angular penumbra (~0.0093 rad)
        let angular_clear = (-diff) / (dist_m * 0.0095 + 1.8);
        if (angular_clear < min_clear_ratio) {
            min_clear_ratio = angular_clear;
            if (dist_m > 60.0 && (-diff) < 35.0) {
                grazing = max(grazing, 1.0 - smoothstep(0.0, 35.0, -diff));
            }
        }
        if (ray_z > max_z) {
            break;
        }
        step_m = min(step_m * 1.062, 320.0);
        dist_m += step_m;
    }

    let lit = select(smoothstep(0.0, 1.0, clamp(min_clear_ratio, 0.0, 1.0)), 0.0, blocked);
    let edge_glow = select(grazing * lit, 0.0, blocked);
    textureStore(out_shadow, vec2<i32>(gid.xy), vec4<f32>(lit, edge_glow, 1.0, 1.0));
}
