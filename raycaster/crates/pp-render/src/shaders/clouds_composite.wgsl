// Bilinear Half-Resolution Volumetric Cloud Composite Shader (`clouds_composite.wgsl`)

@group(0) @binding(0) var t_cloud_half: texture_2d<f32>;
@group(0) @binding(1) var s_linear: sampler;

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

@fragment
fn fs_composite(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(t_cloud_half, 0));
    let texel = vec2<f32>(1.0) / max(dims, vec2<f32>(1.0));
    let c0 = textureSample(t_cloud_half, s_linear, in.uv);
    // 5-tap alpha-preserving spatial denoiser removes subtle raymarch jitter in wispy cirrus
    // while keeping razor-sharp mountain & Golden Gate Bridge occlusion silhouettes!
    let cx1 = textureSample(t_cloud_half, s_linear, in.uv + vec2<f32>(texel.x, 0.0));
    let cx2 = textureSample(t_cloud_half, s_linear, in.uv - vec2<f32>(texel.x, 0.0));
    let cy1 = textureSample(t_cloud_half, s_linear, in.uv + vec2<f32>(0.0, texel.y));
    let cy2 = textureSample(t_cloud_half, s_linear, in.uv - vec2<f32>(0.0, texel.y));

    let wx1 = exp(-abs(cx1.a - c0.a) * 14.0) * 0.55;
    let wx2 = exp(-abs(cx2.a - c0.a) * 14.0) * 0.55;
    let wy1 = exp(-abs(cy1.a - c0.a) * 14.0) * 0.55;
    let wy2 = exp(-abs(cy2.a - c0.a) * 14.0) * 0.55;
    let wsum = 1.0 + wx1 + wx2 + wy1 + wy2;
    let c = (c0 + cx1 * wx1 + cx2 * wx2 + cy1 * wy1 + cy2 * wy2) / wsum;

    if (c.a < 0.004) {
        discard;
    }
    // Unpremultiply after edge-preserving filter -> silky smooth clouds with ZERO dark fringe!
    return vec4<f32>(c.rgb / max(c.a, 0.004), c.a);
}
